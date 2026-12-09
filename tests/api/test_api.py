"""Contract tests of `/health` and `/forecast` (ARCHITECTURE §4.2).

The routes run a real `ForecastService` over the fakes of `tests/fakes.py` (injected with `dependency_overrides`),
so the domain errors reach the API exactly as in production, without database or network.
"""

from datetime import timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError as SettingsValidationError

from energy_forecast.api import dependencies
from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_forecast_service
from energy_forecast.config import Settings
from energy_forecast.domain.errors import ExternalServiceError
from energy_forecast.domain.models import Forecast
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.forecast import FALLBACK_PROVIDER, ForecastService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import (
    FailingAIClient,
    FakeModelStore,
    FakeWeatherForecastClient,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
)

pytestmark = pytest.mark.usefixtures("restore_root_logger")

MODEL_VERSION = "hgb-test-v1"
SAVED_METRICS = {"best_model": "hgb", "metrics": {"hgb": {"mae": 640.4, "rmse": 930.0, "mape": 2.3}}}
# An origin with enough history before it and observations after it (FORECAST_ORIGIN is the last hour)
EARLIER_ORIGIN = FORECAST_ORIGIN.to_pydatetime() - timedelta(hours=24)


@pytest.fixture
def observations(hourly_observations) -> InMemoryObservationRepository:
    repository = InMemoryObservationRepository()
    repository.upsert(validate_observations(hourly_observations)[0])
    return repository


@pytest.fixture
def store(small_trained_model) -> FakeModelStore:
    return FakeModelStore(StoredModel(model=small_trained_model, version=MODEL_VERSION, metrics=SAVED_METRICS))


@pytest.fixture
def weather(weather_forecast_24h) -> FakeWeatherForecastClient:
    return FakeWeatherForecastClient(weather_forecast_24h)


def _client(service: ForecastService) -> TestClient:
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_forecast_service] = lambda: service
    return TestClient(app)


@pytest.fixture
def client(observations, weather, store) -> TestClient:
    service = ForecastService(
        observations, weather, store, InMemoryPredictionRepository(), InMemoryPipelineRunRepository()
    )
    return _client(service)


# --- /forecast: success


def test_forecast_contract(client):
    response = client.post("/forecast", json={})

    assert response.status_code == 200
    forecast = Forecast.model_validate(response.json())
    assert forecast.origin == FORECAST_ORIGIN
    assert forecast.model_version == MODEL_VERSION
    assert forecast.explanation
    assert forecast.provider == "mock"


def test_forecast_without_a_body_uses_the_defaults(client):
    response = client.post("/forecast")

    assert response.status_code == 200
    assert response.json()["explanation"]


def test_forecast_uses_the_given_origin(client, weather):
    response = client.post("/forecast", json={"origin": EARLIER_ORIGIN.isoformat()})

    assert response.status_code == 200
    assert weather.origins == [EARLIER_ORIGIN]
    assert Forecast.model_validate(response.json()).origin == EARLIER_ORIGIN


def test_naive_origin_is_taken_as_utc(client, weather):
    naive = EARLIER_ORIGIN.replace(tzinfo=None)

    response = client.post("/forecast", json={"origin": naive.isoformat()})

    assert response.status_code == 200
    assert weather.origins == [EARLIER_ORIGIN]
    assert weather.origins[0].tzinfo is not None


def test_origin_with_an_offset_is_converted_to_utc(client, weather):
    madrid_time = EARLIER_ORIGIN.astimezone(timezone(timedelta(hours=1)))

    response = client.post("/forecast", json={"origin": madrid_time.isoformat()})

    assert response.status_code == 200
    assert weather.origins == [EARLIER_ORIGIN]
    assert weather.origins[0].utcoffset() == timedelta(0)


def test_forecast_without_explanation(client):
    response = client.post("/forecast", json={"explain": False})

    assert response.status_code == 200
    body = response.json()
    assert body["explanation"] is None
    assert body["provider"] is None


def test_ai_provider_failure_falls_back_to_the_mock(observations, weather, store):
    service = ForecastService(
        observations, weather, store, InMemoryPredictionRepository(), InMemoryPipelineRunRepository(),
        ai_client=FailingAIClient(),
    )

    response = _client(service).post("/forecast", json={})

    assert response.status_code == 200
    assert response.json()["provider"] == FALLBACK_PROVIDER


# --- /forecast: errors


@pytest.mark.parametrize(
    "payload",
    [
        {"origin": "2025-01-08T10:30:00+00:00"},  # not on the hour
        {"origin": "not a date"},
        {"origin": "3000-01-01T00:00:00+00:00"},  # pandas cannot hold it: must not become a 500
        {"origin": "0001-01-01T00:00:00+01:00"},  # converting it to UTC overflows
        {"origin": "1999-12-31T23:00:00+00:00"},
        {"explian": False},  # typo: unknown fields are rejected, not ignored
        {"explain": "maybe"},
    ],
)
def test_invalid_request_returns_422(client, weather, payload):
    response = client.post("/forecast", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert weather.origins == []  # rejected before reaching the service


def test_forecast_without_enough_history_returns_422(weather, store):
    service = ForecastService(
        InMemoryObservationRepository(), weather, store, InMemoryPredictionRepository(),
        InMemoryPipelineRunRepository(),
    )

    response = _client(service).post("/forecast", json={})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "insufficient_history"
    assert "ingest" in error["message"]


def test_forecast_without_a_model_returns_503(observations, weather):
    service = ForecastService(
        observations, weather, FakeModelStore(), InMemoryPredictionRepository(), InMemoryPipelineRunRepository()
    )

    response = _client(service).post("/forecast", json={})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    assert weather.origins == []


def test_the_forecast_says_where_its_weather_came_from(client):
    # Step 6.0b contract: `weather_source` is part of the response
    assert client.post("/forecast", json={}).json()["weather_source"] == "open-meteo"


def test_weather_service_failure_falls_back_to_last_weeks_weather(observations, store):
    failing_weather = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 429: quota"))
    service = ForecastService(
        observations, failing_weather, store, InMemoryPredictionRepository(), InMemoryPipelineRunRepository()
    )

    response = _client(service).post("/forecast", json={})

    assert response.status_code == 200
    assert response.json()["weather_source"] == "fallback"


@pytest.mark.usefixtures("no_weather_fallback")
def test_weather_service_failure_without_fallback_returns_502(observations, store):
    failing_weather = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 500: boom"))
    service = ForecastService(
        observations, failing_weather, store, InMemoryPredictionRepository(), InMemoryPipelineRunRepository()
    )

    response = _client(service).post("/forecast", json={})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_error"
    assert "boom" not in response.text


def test_openapi_documents_the_error_responses(client):
    operation = client.get("/openapi.json").json()["paths"]["/forecast"]["post"]

    for status_code in ("422", "500", "502", "503", "504"):
        schema = operation["responses"][status_code]["content"]["application/json"]["schema"]
        assert schema["$ref"].endswith("/ErrorResponse")


# --- app wiring


def test_create_app_fails_at_startup_with_invalid_settings(monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # never read the developer's .env
    monkeypatch.setenv("AI_PROVIDER", "not-a-provider")

    with pytest.raises(SettingsValidationError):
        create_app()


def test_the_forecast_service_is_built_once_on_first_use(tmp_path, monkeypatch):
    database = tmp_path / "energy.db"
    settings = Settings(
        _env_file=None, database_url=f"sqlite:///{database.as_posix()}", model_path=tmp_path / "model.joblib",
        reports_dir=tmp_path / "reports",
    )
    builds = []

    def counting_build(received: Settings, *rest) -> ForecastService:
        builds.append(received)
        return real_build(received, *rest)

    real_build = dependencies.build_forecast_service
    monkeypatch.setattr(dependencies, "build_forecast_service", counting_build)
    client = TestClient(create_app(settings))

    assert client.get("/health").status_code == 200
    # Creating the app or calling /health never creates the database (/health reads it read-only) nor builds
    # the forecast service
    assert builds == []
    assert not database.exists()

    # No model file: the real service fails with 503 before calling Open-Meteo, so no network is used
    first = client.post("/forecast", json={})
    second = client.post("/forecast", json={})

    assert (first.status_code, second.status_code) == (503, 503)
    assert builds == [settings]  # built once, from the settings given to `create_app`
    assert database.exists()
