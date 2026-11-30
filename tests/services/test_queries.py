"""`ForecastQueryService`: read-only use cases behind `/forecast/latest`, `/history` and `/model`."""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from energy_forecast.domain.errors import ModelNotFoundError, ValidationError
from energy_forecast.domain.models import Forecast, HourlyPrediction, ModelMetrics, TrainingResult
from energy_forecast.domain.schema import HORIZON_HOURS, TARGET_COLUMN, TIME_COLUMN
from energy_forecast.domain.validator import validate_observations
from energy_forecast.services.queries import DEFAULT_HISTORY_WINDOW, MAX_HISTORY_WINDOW, ForecastQueryService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import FakeModelStore, InMemoryObservationRepository, InMemoryPredictionRepository

LAST_OBSERVATION = FORECAST_ORIGIN.to_pydatetime()


def make_forecast(origin: datetime, base_mw: float = 30_000.0) -> Forecast:
    return Forecast(
        origin=origin,
        predictions=tuple(
            HourlyPrediction(time_utc=origin + timedelta(hours=hour), predicted_mw=base_mw + hour)
            for hour in range(1, HORIZON_HOURS + 1)
        ),
        model_version="hgb-test-v1",
    )


@pytest.fixture
def validated_observations(hourly_observations):
    return validate_observations(hourly_observations)[0]


@pytest.fixture
def observations(validated_observations) -> InMemoryObservationRepository:
    repository = InMemoryObservationRepository()
    repository.upsert(validated_observations)
    return repository


@pytest.fixture
def predictions() -> InMemoryPredictionRepository:
    return InMemoryPredictionRepository()


@pytest.fixture
def service(observations, predictions) -> ForecastQueryService:
    return ForecastQueryService(observations, predictions, FakeModelStore())


# --- latest forecast


def test_latest_forecast_is_the_last_stored_one(service, predictions):
    assert service.latest_forecast() is None

    predictions.save(make_forecast(LAST_OBSERVATION - timedelta(hours=1)))
    newest = make_forecast(LAST_OBSERVATION)
    predictions.save(newest)

    assert service.latest_forecast() == newest


# --- history


def test_history_puts_real_demand_and_predictions_side_by_side(service, predictions, validated_observations):
    origin = LAST_OBSERVATION - timedelta(hours=HORIZON_HOURS)
    predictions.save(make_forecast(origin))

    history = service.history(origin + timedelta(hours=1), LAST_OBSERVATION)

    assert len(history.hours) == HORIZON_HOURS
    real = validated_observations.set_index(TIME_COLUMN)[TARGET_COLUMN]
    for hour_number, hour in enumerate(history.hours, start=1):
        assert hour.time_utc == origin + timedelta(hours=hour_number)
        assert hour.load_mw == pytest.approx(real[hour.time_utc])
        assert hour.predicted_mw == pytest.approx(30_000.0 + hour_number)


def test_history_keeps_the_most_recent_prediction_of_each_hour(service, predictions):
    origin = LAST_OBSERVATION - timedelta(hours=HORIZON_HOURS)
    predictions.save(make_forecast(origin, base_mw=30_000.0))
    predictions.save(make_forecast(origin, base_mw=40_000.0))  # a rerun of the same origin

    history = service.history(origin + timedelta(hours=1), origin + timedelta(hours=3))

    assert [hour.predicted_mw for hour in history.hours] == [40_001.0, 40_002.0, 40_003.0]


def test_history_prefers_the_shortest_lead_time_even_if_saved_earlier(service, predictions):
    late_origin = LAST_OBSERVATION - timedelta(hours=2)
    predictions.save(make_forecast(late_origin, base_mw=40_000.0))  # 1 h ahead of the target hour
    predictions.save(make_forecast(late_origin - timedelta(hours=22), base_mw=30_000.0))  # 23 h ahead, saved later

    [hour] = service.history(late_origin + timedelta(hours=1), late_origin + timedelta(hours=1)).hours

    assert hour.predicted_mw == 40_001.0


def test_history_includes_future_hours_that_only_have_a_prediction(service, predictions):
    predictions.save(make_forecast(LAST_OBSERVATION))

    history = service.history(LAST_OBSERVATION, LAST_OBSERVATION + timedelta(hours=2))

    assert [(hour.load_mw is not None, hour.predicted_mw is not None) for hour in history.hours] == [
        (True, False),  # the origin: real demand, nothing predicted for it
        (False, True),
        (False, True),
    ]


def test_unknown_demand_is_none_not_nan(predictions, validated_observations):
    frame = validated_observations.copy()
    missing_hour = frame[TIME_COLUMN].iloc[-2]
    frame.loc[frame.index[-2], TARGET_COLUMN] = np.nan
    observations = InMemoryObservationRepository()
    observations.upsert(frame)
    service = ForecastQueryService(observations, predictions, FakeModelStore())

    history = service.history(missing_hour, missing_hour)

    [hour] = history.hours
    assert hour.load_mw is None
    assert not (isinstance(hour.load_mw, float) and math.isnan(hour.load_mw))


def test_default_window_is_the_week_before_the_last_observation(service):
    history = service.history()

    assert history.end == LAST_OBSERVATION
    assert history.start == LAST_OBSERVATION - DEFAULT_HISTORY_WINDOW
    assert len(history.hours) == DEFAULT_HISTORY_WINDOW // timedelta(hours=1) + 1


def test_only_start_given_ends_at_the_last_observation(service):
    start = LAST_OBSERVATION - timedelta(hours=5)

    history = service.history(start=start)

    assert (history.start, history.end) == (start, LAST_OBSERVATION)
    assert len(history.hours) == 6


def test_history_of_an_empty_database_is_empty():
    service = ForecastQueryService(InMemoryObservationRepository(), InMemoryPredictionRepository(), FakeModelStore())

    history = service.history()

    assert history.hours == ()
    assert history.end.utcoffset() == timedelta(0)
    assert (history.end.minute, history.end.second, history.end.microsecond) == (0, 0, 0)


def test_start_after_end_is_rejected(service):
    with pytest.raises(ValidationError, match="start"):
        service.history(LAST_OBSERVATION, LAST_OBSERVATION - timedelta(hours=1))


def test_window_longer_than_the_maximum_is_rejected(service):
    with pytest.raises(ValidationError, match="31 days"):
        service.history(LAST_OBSERVATION - MAX_HISTORY_WINDOW - timedelta(hours=1), LAST_OBSERVATION)


def test_window_of_exactly_the_maximum_is_accepted(service):
    history = service.history(LAST_OBSERVATION - MAX_HISTORY_WINDOW, LAST_OBSERVATION)

    assert history.start == LAST_OBSERVATION - MAX_HISTORY_WINDOW


# --- model


def test_model_info_comes_from_the_stored_model():
    store = FakeModelStore()
    result = TrainingResult(
        model_version="ignored-the-store-assigns-it",
        best_model="hgb",
        validation_metrics={"hgb": ModelMetrics(mae=700.0, rmse=950.0, mape=2.5)},
        metrics={"hgb": ModelMetrics(mae=640.4, rmse=930.0, mape=2.3), "ridge": ModelMetrics(mae=900, rmse=1200, mape=3)},
        mae_by_hour={hour: 600.0 + hour for hour in range(24)},
        train_start=datetime(2015, 1, 1, tzinfo=timezone.utc),
        train_end=datetime(2024, 12, 31, tzinfo=timezone.utc),
        test_start=datetime(2025, 1, 1, tzinfo=timezone.utc),
        test_end=datetime(2025, 12, 31, tzinfo=timezone.utc),
        features=("load_lag_24h", "temperature_2m"),
    )
    store.save(DummyRegressor(), "hgb", result.model_dump(exclude={"model_version"}))

    info = ForecastQueryService(InMemoryObservationRepository(), InMemoryPredictionRepository(), store).model_info()

    assert info == result.model_copy(update={"model_version": "hgb-test-v1"})


def test_model_info_without_a_model_raises():
    service = ForecastQueryService(InMemoryObservationRepository(), InMemoryPredictionRepository(), FakeModelStore())

    with pytest.raises(ModelNotFoundError):
        service.model_info()
