"""Contract tests of `GET /metrics` (ARCHITECTURE §4.2)."""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_monitoring_service
from energy_forecast.config import Settings
from energy_forecast.domain.models import Forecast, HourlyPrediction, LiveMetrics
from energy_forecast.domain.schema import HORIZON_HOURS, TARGET_COLUMN, TIME_COLUMN
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.monitoring import MonitoringService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import (
    FakeModelStore,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
    InMemoryRejectedObservationRepository,
)

pytestmark = pytest.mark.usefixtures("restore_root_logger")

LAST_OBSERVATION = FORECAST_ORIGIN.to_pydatetime()
SAVED_METRICS = {"best_model": "hgb", "metrics": {"hgb": {"mae": 50.0, "rmse": 70.0, "mape": 0.2}}}
FIELDS = {"start", "end", "days", "verified_hours", "metrics", "mae_by_hour", "test_mae_mw", "mae_ratio", "drift",
          "current_model_verified_hours", "current_model_mae_mw",
          "model_versions"}


@pytest.fixture
def validated_observations(hourly_observations):
    return validate_observations(hourly_observations)[0]


@pytest.fixture
def predictions() -> InMemoryPredictionRepository:
    return InMemoryPredictionRepository()


@pytest.fixture
def client(validated_observations, predictions, small_trained_model) -> TestClient:
    observations = InMemoryObservationRepository()
    observations.upsert(validated_observations)
    store = FakeModelStore(StoredModel(model=small_trained_model, version="hgb-test-v1", metrics=SAVED_METRICS))
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_monitoring_service] = lambda: MonitoringService(
        observations, predictions, store, InMemoryPipelineRunRepository(), InMemoryRejectedObservationRepository()
    )
    return TestClient(app)


def save_verified_forecast(predictions, validated_observations, error_mw: float = 100.0) -> None:
    real = validated_observations.set_index(TIME_COLUMN)[TARGET_COLUMN]
    origin = LAST_OBSERVATION - timedelta(hours=HORIZON_HOURS)
    predictions.save(Forecast(
        origin=origin,
        predictions=tuple(
            HourlyPrediction(time_utc=time, predicted_mw=float(real[time]) + error_mw)
            for time in (origin + timedelta(hours=offset) for offset in range(1, HORIZON_HOURS + 1))
        ),
        model_version="hgb-test-v1",
    ))


def test_metrics_after_a_verified_forecast(client, predictions, validated_observations):
    save_verified_forecast(predictions, validated_observations)

    response = client.get("/metrics")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == FIELDS
    LiveMetrics.model_validate(body)  # the JSON is the documented contract
    assert body["days"] == 7
    assert body["verified_hours"] == HORIZON_HOURS
    assert body["metrics"]["mae"] == pytest.approx(100.0)
    assert body["test_mae_mw"] == 50.0
    assert body["mae_ratio"] == pytest.approx(2.0)
    assert body["drift"] is True
    assert body["model_versions"] == ["hgb-test-v1"]
    assert len(body["mae_by_hour"]) == HORIZON_HOURS  # one key per local hour, as strings in JSON
    assert body["end"] == LAST_OBSERVATION.isoformat().replace("+00:00", "Z")


def test_metrics_with_nothing_to_verify_is_200_with_nulls(client):
    response = client.get("/metrics", params={"days": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["verified_hours"] == 0
    assert body["days"] == 3
    assert (body["metrics"], body["mae_by_hour"], body["mae_ratio"]) == (None, None, None)
    assert body["test_mae_mw"] == 50.0


@pytest.mark.parametrize("days", ["0", "91", "abc", "1.5"])
def test_invalid_days_is_422(client, days):
    response = client.get("/metrics", params={"days": days})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert "days" in error["message"]


def test_openapi_documents_metrics(client):
    operation = client.get("/openapi.json").json()["paths"]["/metrics"]["get"]

    assert operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/LiveMetrics")
    assert {"422", "500"} <= set(operation["responses"])
    [days] = operation["parameters"]
    assert (days["name"], days["schema"]["minimum"], days["schema"]["maximum"]) == ("days", 1, 90)
