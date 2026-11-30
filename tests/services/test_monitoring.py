"""`MonitoringService`: live error of the stored forecasts, with in-memory repositories (known errors → known MAE)."""

from datetime import datetime, timedelta, timezone

import pytest

from energy_forecast.domain.errors import ValidationError
from energy_forecast.domain.models import Forecast, HourlyPrediction
from energy_forecast.domain.schema import HORIZON_HOURS, TARGET_COLUMN, TIME_COLUMN
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.monitoring import DEFAULT_DAYS, MAX_DAYS, MonitoringService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import FakeModelStore, InMemoryObservationRepository, InMemoryPredictionRepository

LAST_OBSERVATION = FORECAST_ORIGIN.to_pydatetime()
SAVED_METRICS = {"best_model": "hgb", "metrics": {"hgb": {"mae": 50.0, "rmse": 70.0, "mape": 0.2}}}


@pytest.fixture
def validated_observations(hourly_observations):
    return validate_observations(hourly_observations)[0]


@pytest.fixture
def real(validated_observations):
    return validated_observations.set_index(TIME_COLUMN)[TARGET_COLUMN]


@pytest.fixture
def observations(validated_observations) -> InMemoryObservationRepository:
    repository = InMemoryObservationRepository()
    repository.upsert(validated_observations)
    return repository


@pytest.fixture
def predictions() -> InMemoryPredictionRepository:
    return InMemoryPredictionRepository()


@pytest.fixture
def store(small_trained_model) -> FakeModelStore:
    return FakeModelStore(StoredModel(model=small_trained_model, version="hgb-test-v1", metrics=SAVED_METRICS))


@pytest.fixture
def service(observations, predictions, store) -> MonitoringService:
    return MonitoringService(observations, predictions, store)


def forecast_off_by(real, origin: datetime, error_mw: float, version: str = "hgb-test-v1") -> Forecast:
    """24 predictions that miss the real demand by exactly `error_mw` (the real one where known, else 30 000)."""
    return Forecast(
        origin=origin,
        predictions=tuple(
            HourlyPrediction(
                time_utc=origin + timedelta(hours=offset),
                predicted_mw=float(real.get(origin + timedelta(hours=offset), 30_000.0)) + error_mw,
            )
            for offset in range(1, HORIZON_HOURS + 1)
        ),
        model_version=version,
    )


def test_live_error_of_a_verified_forecast(service, predictions, real):
    predictions.save(forecast_off_by(real, LAST_OBSERVATION - timedelta(hours=HORIZON_HOURS), 100.0))

    result = service.error_metrics()

    assert result.verified_hours == HORIZON_HOURS
    assert result.metrics.mae == pytest.approx(100.0)
    assert result.metrics.rmse == pytest.approx(100.0)
    assert result.test_mae_mw == 50.0
    assert result.mae_ratio == pytest.approx(2.0)
    assert result.model_versions == ("hgb-test-v1",)


def test_window_ends_at_the_last_known_demand_and_spans_whole_days(service):
    result = service.error_metrics(days=2)

    assert result.end == LAST_OBSERVATION
    assert result.start == LAST_OBSERVATION - timedelta(days=2) + timedelta(hours=1)  # exactly 48 hours
    assert result.days == 2


def test_default_window_is_a_week(service):
    result = service.error_metrics()

    assert DEFAULT_DAYS == 7
    assert result.end - result.start == timedelta(days=7) - timedelta(hours=1)


def test_future_hours_are_not_verified_yet(service, predictions, real):
    predictions.save(forecast_off_by(real, LAST_OBSERVATION, 100.0))  # all 24 hours after the last observation

    result = service.error_metrics()

    assert result.verified_hours == 0
    assert result.metrics is None


def test_predictions_before_the_window_are_left_out(service, predictions, real):
    old_origin = LAST_OBSERVATION - timedelta(hours=2 * HORIZON_HOURS)
    predictions.save(forecast_off_by(real, old_origin, 900.0))
    predictions.save(forecast_off_by(real, LAST_OBSERVATION - timedelta(hours=HORIZON_HOURS), 100.0))

    result = service.error_metrics(days=1)

    assert result.verified_hours == HORIZON_HOURS
    assert result.metrics.mae == pytest.approx(100.0)


def test_a_rerun_counts_once_with_its_latest_values(service, predictions, real):
    origin = LAST_OBSERVATION - timedelta(hours=HORIZON_HOURS)
    predictions.save(forecast_off_by(real, origin, 900.0, version="hgb-old"))
    predictions.save(forecast_off_by(real, origin, 100.0, version="hgb-new"))

    result = service.error_metrics()

    assert result.verified_hours == HORIZON_HOURS
    assert result.metrics.mae == pytest.approx(100.0)
    assert result.model_versions == ("hgb-new",)


def test_without_a_model_live_metrics_still_work(observations, predictions, real):
    predictions.save(forecast_off_by(real, LAST_OBSERVATION - timedelta(hours=HORIZON_HOURS), 100.0))

    result = MonitoringService(observations, predictions, FakeModelStore()).error_metrics()

    assert result.metrics.mae == pytest.approx(100.0)
    assert result.test_mae_mw is None and result.mae_ratio is None


def test_without_observations_nothing_is_verified(predictions, store):
    result = MonitoringService(InMemoryObservationRepository(), predictions, store).error_metrics()

    assert result.verified_hours == 0
    assert result.end.tzinfo is not None and result.end <= datetime.now(timezone.utc)


@pytest.mark.parametrize("days", [0, -1, MAX_DAYS + 1])
def test_days_outside_the_allowed_range_are_rejected(service, days):
    with pytest.raises(ValidationError, match="days"):
        service.error_metrics(days=days)
