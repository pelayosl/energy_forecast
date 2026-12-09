"""Contract tests of `POST /pipeline/run` (ARCHITECTURE §4.2): the daily run that GitHub Actions triggers (D3).

The route runs a real `PipelineService` over the fakes of `tests/fakes.py`; `/pipeline/status` reads the same run log,
so a run made through the API is checked where the dashboard and the operator look for it.
"""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from energy_forecast.api import dependencies
from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_monitoring_service, get_pipeline_service
from energy_forecast.api.schemas import PipelineRunResponse, WeatherHour
from energy_forecast.config import Settings
from energy_forecast.domain.schema import TIME_COLUMN, WEATHER_COLUMNS
from energy_forecast.domain.errors import PipelineAlreadyRunningError
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.ingestion import IngestionService
from energy_forecast.services.monitoring import MonitoringService
from energy_forecast.services.pipeline import PipelineService
from energy_forecast.services.training import TrainingService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import (
    FakeDatasetSource,
    FakeModelStore,
    FakeWeatherForecastClient,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
    InMemoryRejectedObservationRepository,
    TickingClock,
)

pytestmark = pytest.mark.usefixtures("restore_root_logger")

TEST_TOKEN = "test.pipeline.value-0123456789"  # not a real secret: only these tests use it
AUTH = {"Authorization": f"Bearer {TEST_TOKEN}"}
MODEL_VERSION = "hgb-test-v1"


@pytest.fixture
def runs() -> InMemoryPipelineRunRepository:
    return InMemoryPipelineRunRepository(clock=TickingClock())


@pytest.fixture
def pipeline_service(hourly_observations, weather_forecast_24h, small_trained_model, runs) -> PipelineService:
    """The real orchestration over fakes: a model already exists, so `train=auto` does not train (and `always`
    fails, because the fake dataset is too short to train on)."""
    observations, predictions = InMemoryObservationRepository(), InMemoryPredictionRepository()
    store = FakeModelStore(StoredModel(model=small_trained_model, version=MODEL_VERSION, metrics={}))
    return PipelineService(
        ingestion=IngestionService(FakeDatasetSource(hourly_observations), observations, runs, InMemoryRejectedObservationRepository()),
        training=TrainingService(observations, store, runs),
        forecasting=ForecastService(
            observations, FakeWeatherForecastClient(weather_forecast_24h), store, predictions, runs
        ),
        model_store=store,
    )


def make_client(pipeline_service, runs, token: str | None = TEST_TOKEN) -> TestClient:
    app = create_app(Settings(_env_file=None, pipeline_token=token))
    app.dependency_overrides[get_pipeline_service] = lambda: pipeline_service
    monitoring = MonitoringService(
        InMemoryObservationRepository(), InMemoryPredictionRepository(), FakeModelStore(), runs, InMemoryRejectedObservationRepository()
    )
    app.dependency_overrides[get_monitoring_service] = lambda: monitoring
    return TestClient(app)


@pytest.fixture
def client(pipeline_service, runs) -> TestClient:
    return make_client(pipeline_service, runs)


def assert_error(response, status_code: int, code: str) -> None:
    assert response.status_code == status_code
    error = response.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == response.headers["X-Request-ID"]


def run_kinds(runs) -> list[tuple[str, str]]:
    return sorted((run["kind"], run["status"]) for run in runs.recent(limit=100))


# --- success


def test_run_returns_the_summary_and_appears_in_the_pipeline_status(client, runs):
    response = client.post("/pipeline/run", headers=AUTH)

    assert response.status_code == 200
    body = PipelineRunResponse.model_validate(response.json())  # the JSON is the documented contract
    assert set(response.json()) == {"ingestion", "trained_model_version", "forecast"}
    assert body.ingestion.rows_written > 0
    assert body.trained_model_version is None  # a model existed: `auto` kept it
    assert len(body.forecast.predictions) == 24
    assert body.forecast.model_version == MODEL_VERSION
    assert body.forecast.explanation  # mock provider by default

    status = client.get("/pipeline/status").json()
    assert status["last"]["ingest"]["status"] == "ok"
    assert status["last"]["forecast"]["status"] == "ok"
    assert status["last"]["train"] is None


def test_run_without_explanation(client):
    response = client.post("/pipeline/run", headers=AUTH, json={"explain": False})

    assert response.status_code == 200
    assert response.json()["forecast"]["explanation"] is None


# --- weather sent by the operator (step 6.0c)


def weather_rows(first_hour, hours: int) -> list[dict]:
    """What `forecast_from_here` sends: hourly rows, `time_utc` as ISO 8601 with offset."""
    return [{"time_utc": (first_hour + timedelta(hours=i)).isoformat(), "temperature_2m": 18.0,
             "relative_humidity_2m": 55.0, "wind_speed_10m": 12.0, "shortwave_radiation": 0.0, "precipitation": 0.0}
            for i in range(hours)]


def test_the_weather_rows_have_the_weather_columns():
    assert list(WeatherHour.model_fields) == [TIME_COLUMN, *WEATHER_COLUMNS]


def test_run_with_provided_weather_uses_it(client):
    # A wider window than 24 h: the run ingests first, so the origin can move forward
    body = {"weather": weather_rows(FORECAST_ORIGIN - timedelta(hours=5), 72)}

    response = client.post("/pipeline/run", headers=AUTH, json=body)

    assert response.status_code == 200
    assert response.json()["forecast"]["weather_source"] == "provided"


def test_provided_weather_that_misses_the_origin_is_422_and_the_forecast_is_recorded(client, runs):
    body = {"weather": weather_rows(FORECAST_ORIGIN + timedelta(hours=3), 48)}

    response = client.post("/pipeline/run", headers=AUTH, json=body)

    assert_error(response, 422, "validation_error")
    assert "does not cover" in response.json()["error"]["message"]  # the operator can tell what to fix
    assert run_kinds(runs) == [("forecast", "error"), ("ingest", "ok")]


@pytest.mark.parametrize("weather", [
    weather_rows(FORECAST_ORIGIN, 23),                                      # fewer than 24 hours
    weather_rows(FORECAST_ORIGIN, 169),                                     # more than a week
    weather_rows(FORECAST_ORIGIN + timedelta(minutes=30), 24),              # not on the hour
    [{**row, "snow": 1.0} for row in weather_rows(FORECAST_ORIGIN, 24)],    # unknown column
    [{k: v for k, v in row.items() if k != "precipitation"} for row in weather_rows(FORECAST_ORIGIN, 24)],
    weather_rows(FORECAST_ORIGIN, 30) + weather_rows(FORECAST_ORIGIN + timedelta(hours=29), 1),  # hour sent twice
], ids=["too-few", "too-many", "half-hour", "unknown-column", "missing-column", "repeated-hour"])
def test_invalid_provided_weather_is_422_and_runs_nothing(client, runs, weather):
    response = client.post("/pipeline/run", headers=AUTH, json={"weather": weather})

    assert_error(response, 422, "validation_error")
    assert runs.recent() == []


def test_provided_weather_needs_the_token(client, runs):
    response = client.post("/pipeline/run", json={"weather": weather_rows(FORECAST_ORIGIN, 24)})

    assert_error(response, 401, "unauthorized")
    assert runs.recent() == []


def test_a_failing_step_answers_its_usual_error_and_is_recorded(client, runs):
    response = client.post("/pipeline/run", headers=AUTH, json={"train": "always"})  # too little data to train

    assert_error(response, 422, "insufficient_history")
    assert run_kinds(runs) == [("ingest", "ok"), ("train", "error")]


@pytest.mark.parametrize("body", [{"train": "sometimes"}, {"explian": False}, {"explain": "maybe"}])
def test_invalid_body_is_422_and_runs_nothing(client, runs, body):
    response = client.post("/pipeline/run", headers=AUTH, json=body)

    assert_error(response, 422, "validation_error")
    assert runs.recent() == []


# --- one run at a time


class BusyPipeline:
    def run(self, **kwargs):
        raise PipelineAlreadyRunningError("A pipeline run is already in progress")


def test_a_run_while_another_is_in_progress_is_409(runs):
    client = make_client(BusyPipeline(), runs)

    response = client.post("/pipeline/run", headers=AUTH)

    assert_error(response, 409, "pipeline_running")


# --- token


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong-token"}, {"Authorization": f"Basic {TEST_TOKEN}"}, {"Authorization": "Bearer"}],
    ids=["missing", "wrong", "other-scheme", "empty"],
)
def test_without_the_right_token_it_is_401_and_runs_nothing(client, runs, headers):
    response = client.post("/pipeline/run", headers=headers)

    assert_error(response, 401, "unauthorized")
    assert runs.recent() == []


def test_without_a_configured_token_the_endpoint_is_disabled(pipeline_service, runs):
    client = make_client(pipeline_service, runs, token=None)

    response = client.post("/pipeline/run", headers=AUTH)

    assert_error(response, 503, "pipeline_run_disabled")
    assert "PIPELINE_TOKEN" in response.json()["error"]["message"]
    assert runs.recent() == []


def test_the_token_never_reaches_the_response_or_the_logs(client, capsys):
    client.post("/pipeline/run", headers=AUTH)
    wrong = client.post("/pipeline/run", headers={"Authorization": "Bearer guessed-token-value-42"})

    logs = capsys.readouterr()
    for text in (logs.out, logs.err, wrong.text):
        assert TEST_TOKEN not in text
        assert "guessed-token-value-42" not in text


def test_the_pipeline_service_is_built_once(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None, database_url=f"sqlite:///{(tmp_path / 'energy.db').as_posix()}",
        model_path=tmp_path / "model.joblib", reports_dir=tmp_path / "reports",
        dataset_path=str(tmp_path / "missing.csv"), pipeline_token=TEST_TOKEN,
    )
    builds = []
    real_build = dependencies.build_pipeline_service

    def counting_build(received: Settings, *rest) -> PipelineService:
        builds.append(received)
        return real_build(received, *rest)

    monkeypatch.setattr(dependencies, "build_pipeline_service", counting_build)
    client = TestClient(create_app(settings))

    # The real service fails at `ingest` (no CSV): 502 from its DataLoadError, no network used
    first = client.post("/pipeline/run", headers=AUTH)
    second = client.post("/pipeline/run", headers=AUTH)

    assert_error(first, 502, "dataset_unavailable")
    assert "missing.csv" not in first.text  # the path stays in the server log
    assert second.status_code == 502
    assert len(builds) == 1  # one engine for the life of the app, not one per run
