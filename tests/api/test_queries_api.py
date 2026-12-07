"""Contract tests of `/forecast/latest`, `/history` and `/model` (ARCHITECTURE §4.2).

The forecast and query services share the same in-memory repositories, as in production they share the database,
so a `POST /forecast` is visible to the read endpoints.
"""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_forecast_service, get_query_service
from energy_forecast.config import Settings
from energy_forecast.domain.models import Forecast, ModelMetrics, TrainingResult
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.queries import ForecastQueryService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import (
    FakeModelStore,
    FakeWeatherForecastClient,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
)

pytestmark = pytest.mark.usefixtures("restore_root_logger")

LAST_OBSERVATION = FORECAST_ORIGIN.to_pydatetime()
TRAINING_RESULT = TrainingResult(
    model_version="hgb-test-v1",
    best_model="hgb",
    validation_metrics={"hgb": ModelMetrics(mae=700.0, rmse=950.0, mape=2.5)},
    metrics={"hgb": ModelMetrics(mae=640.4, rmse=930.0, mape=2.3)},
    mae_by_hour={hour: 600.0 for hour in range(24)},
    train_start=datetime(2015, 1, 1, tzinfo=timezone.utc),
    train_end=datetime(2024, 12, 31, tzinfo=timezone.utc),
    test_start=datetime(2025, 1, 1, tzinfo=timezone.utc),
    test_end=datetime(2025, 12, 31, tzinfo=timezone.utc),
    features=("load_lag_24h",),
)


@pytest.fixture
def observations(hourly_observations) -> InMemoryObservationRepository:
    repository = InMemoryObservationRepository()
    repository.upsert(validate_observations(hourly_observations)[0])
    return repository


@pytest.fixture
def predictions() -> InMemoryPredictionRepository:
    return InMemoryPredictionRepository()


@pytest.fixture
def store(small_trained_model) -> FakeModelStore:
    metrics = TRAINING_RESULT.model_dump(mode="json")
    return FakeModelStore(StoredModel(model=small_trained_model, version="hgb-test-v1", metrics=metrics))


def _client(observations, predictions, store, weather=None) -> TestClient:
    app = create_app(Settings(_env_file=None))
    forecast_service = ForecastService(
        observations, weather, store, predictions, InMemoryPipelineRunRepository()
    )
    query_service = ForecastQueryService(observations, predictions, store)
    app.dependency_overrides[get_forecast_service] = lambda: forecast_service
    app.dependency_overrides[get_query_service] = lambda: query_service
    return TestClient(app)


@pytest.fixture
def client(observations, predictions, store, weather_forecast_24h) -> TestClient:
    return _client(observations, predictions, store, FakeWeatherForecastClient(weather_forecast_24h))


# --- /forecast/latest


def test_latest_forecast_before_any_forecast_is_404(client):
    response = client.get("/forecast/latest")

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "forecast_not_found"
    assert "POST /forecast" in error["message"]


def test_latest_forecast_is_what_post_forecast_returned(client):
    created = client.post("/forecast", json={}).json()

    response = client.get("/forecast/latest")

    assert response.status_code == 200
    assert response.json() == created
    assert Forecast.model_validate(response.json()).explanation  # stored with its explanation


# --- /history


def test_history_default_window(client):
    response = client.get("/history")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"start", "end", "hours"}
    assert datetime.fromisoformat(body["end"]) == LAST_OBSERVATION
    assert len(body["hours"]) == 7 * 24 + 1
    assert set(body["hours"][0]) == {"time_utc", "load_mw", "predicted_mw"}


def test_history_shows_predictions_next_to_real_demand(client):
    client.post("/forecast", json={"origin": (LAST_OBSERVATION - timedelta(hours=24)).isoformat()})

    response = client.get("/history", params={"start": (LAST_OBSERVATION - timedelta(hours=2)).isoformat(),
                                               "end": LAST_OBSERVATION.isoformat()})

    hours = response.json()["hours"]
    assert len(hours) == 3
    assert all(hour["load_mw"] is not None and hour["predicted_mw"] is not None for hour in hours)


def test_history_naive_dates_are_utc(client):
    naive_end = LAST_OBSERVATION.replace(tzinfo=None)

    response = client.get("/history", params={"start": (naive_end - timedelta(hours=1)).isoformat(),
                                               "end": naive_end.isoformat()})

    assert response.status_code == 200
    assert datetime.fromisoformat(response.json()["end"]) == LAST_OBSERVATION


@pytest.mark.parametrize(
    ("params", "fragment"),
    [
        ({"start": "2025-01-10T00:00:00Z", "end": "2025-01-09T00:00:00Z"}, "start"),
        ({"start": "2025-01-01T00:00:00Z", "end": "2025-02-15T00:00:00Z"}, "31 days"),
        ({"start": "not a date"}, "query.start"),
        ({"end": "3000-01-01T00:00:00Z"}, "query.end"),
    ],
)
def test_invalid_history_ranges_are_422(client, params, fragment):
    response = client.get("/history", params=params)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert fragment in error["message"]


# --- /model


def test_model_returns_the_training_result_of_the_stored_model(client):
    response = client.get("/model")

    assert response.status_code == 200
    assert TrainingResult.model_validate(response.json()) == TRAINING_RESULT


def test_model_without_a_trained_model_is_503(observations, predictions):
    response = _client(observations, predictions, FakeModelStore()).get("/model")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"


def test_model_with_incomplete_metrics_is_503_retrain(observations, predictions):
    store = FakeModelStore(StoredModel(model=DummyRegressor(), version="old", metrics={"best_model": "hgb"}))

    response = _client(observations, predictions, store).get("/model")

    assert response.status_code == 503  # same fix as "no model": retrain
    assert response.json()["error"]["code"] == "model_unavailable"


# --- OpenAPI


def test_openapi_lists_the_read_endpoints_with_their_errors(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert "404" in paths["/forecast/latest"]["get"]["responses"]
    assert "422" in paths["/history"]["get"]["responses"]
    assert "503" in paths["/model"]["get"]["responses"]
