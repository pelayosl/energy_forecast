"""`MonitoringService`: live error of the stored forecasts, with in-memory repositories (known errors → known MAE)."""

from datetime import datetime, timedelta, timezone

import pytest

from energy_forecast.domain.errors import ValidationError
from energy_forecast.domain.models import Forecast, HourlyPrediction
from energy_forecast.domain.schema import HORIZON_HOURS, TARGET_COLUMN, TIME_COLUMN
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.monitoring import DEFAULT_DAYS, DEFAULT_RUNS, MAX_DAYS, MAX_RUNS, MonitoringService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import (
    FakeModelStore,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
    InMemoryRejectedObservationRepository,
    TickingClock,
)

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
def runs() -> InMemoryPipelineRunRepository:
    return InMemoryPipelineRunRepository(clock=TickingClock())


@pytest.fixture
def rejected() -> InMemoryRejectedObservationRepository:
    return InMemoryRejectedObservationRepository()


@pytest.fixture
def service(observations, predictions, store, runs, rejected) -> MonitoringService:
    return MonitoringService(observations, predictions, store, runs, rejected)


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
    assert result.drift is True  # 24 verified hours of the current model at 2 × the test MAE
    assert result.current_model_verified_hours == HORIZON_HOURS


def test_drift_ignores_the_hours_of_a_previous_model(observations, predictions, real, small_trained_model):
    predictions.save(forecast_off_by(real, LAST_OBSERVATION - timedelta(hours=HORIZON_HOURS), 100.0, "hgb-old"))
    retrained = FakeModelStore(StoredModel(model=small_trained_model, version="hgb-new", metrics=SAVED_METRICS))

    result = MonitoringService(observations, predictions, retrained, InMemoryPipelineRunRepository(),
                               InMemoryRejectedObservationRepository()).error_metrics()

    assert result.mae_ratio == pytest.approx(2.0)  # the window still shows the old model's error
    assert (result.current_model_verified_hours, result.drift) == (0, None)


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

    result = MonitoringService(observations, predictions, FakeModelStore(), InMemoryPipelineRunRepository(),
                               InMemoryRejectedObservationRepository()).error_metrics()

    assert result.metrics.mae == pytest.approx(100.0)
    assert result.test_mae_mw is None and result.mae_ratio is None


def test_without_observations_nothing_is_verified(predictions, store):
    result = MonitoringService(InMemoryObservationRepository(), predictions, store, InMemoryPipelineRunRepository(),
                               InMemoryRejectedObservationRepository()).error_metrics()

    assert result.verified_hours == 0
    assert result.end.tzinfo is not None and result.end <= datetime.now(timezone.utc)


@pytest.mark.parametrize("days", [0, -1, MAX_DAYS + 1])
def test_days_outside_the_allowed_range_are_rejected(service, days):
    with pytest.raises(ValidationError, match="days"):
        service.error_metrics(days=days)


# ---------------------------------------------------------------- pipeline status


def finished_run(runs, kind: str, status: str = "ok", error: str | None = None) -> str:
    run_id = runs.start(kind)
    runs.finish(run_id, status, rows=10, error=error)
    return run_id


def test_pipeline_status_without_runs(service):
    status = service.pipeline_status()

    assert status.last == {"ingest": None, "train": None, "forecast": None}
    assert status.runs == ()


def test_pipeline_status_shows_the_last_run_of_each_kind(service, runs):
    finished_run(runs, "ingest")
    latest_ingest = finished_run(runs, "ingest")
    failed_train = finished_run(runs, "train", status="error", error="ModelNotFoundError: no data")

    status = service.pipeline_status()

    assert status.last["ingest"].run_id == latest_ingest
    assert status.last["train"].run_id == failed_train
    assert status.last["train"].status == "error"
    assert status.last["train"].error == "ModelNotFoundError"  # only the type: the message stays in the logs
    assert status.last["forecast"] is None
    assert [run.run_id for run in status.runs] == [failed_train, latest_ingest, "run-1"]


@pytest.mark.parametrize("stored, shown", [
    (r"FileNotFoundError: [Errno 2] No such file or directory: 'C:\Users\someone\data\x.csv'",
     "FileNotFoundError"),
    ("SchemaError: missing columns: load_mw", "SchemaError"),
    ("sqlalchemy.exc.OperationalError: (sqlite3.OperationalError) unable to open database file", "OperationalError"),
    (r"C:\secret\path has no type", "error"),
    ("", "error"),
])
def test_pipeline_status_shows_only_the_error_type(service, runs, stored, shown):
    finished_run(runs, "ingest", status="error", error=stored)

    assert service.pipeline_status().last["ingest"].error == shown


def test_pipeline_status_filters_the_list_but_not_the_last_runs(service, runs):
    finished_run(runs, "ingest")
    forecast = finished_run(runs, "forecast")

    status = service.pipeline_status(kind="forecast", limit=1)

    assert [run.run_id for run in status.runs] == [forecast]
    assert status.last["ingest"] is not None


def test_pipeline_status_default_limit(service, runs):
    for _ in range(DEFAULT_RUNS + 1):
        finished_run(runs, "forecast")

    assert len(service.pipeline_status().runs) == DEFAULT_RUNS


@pytest.mark.parametrize("limit", [0, MAX_RUNS + 1])
def test_pipeline_status_limit_outside_the_allowed_range_is_rejected(service, limit):
    with pytest.raises(ValidationError, match="limit"):
        service.pipeline_status(limit=limit)


def test_pipeline_status_unknown_kind_is_rejected(service):
    with pytest.raises(ValidationError, match="kind"):
        service.pipeline_status(kind="explain")


def test_pipeline_status_counts_the_rejected_rows_of_each_ingest(service, runs, rejected, invalid_observations):
    quarantined = validate_observations(invalid_observations)[1]
    older_ingest = finished_run(runs, "ingest")
    rejected.save(older_ingest, quarantined)
    clean_ingest = finished_run(runs, "ingest")
    train = finished_run(runs, "train")

    status = service.pipeline_status()

    counts = {run.run_id: run.rows_rejected for run in status.runs}
    assert counts == {older_ingest: 3, clean_ingest: 0, train: 0}
    assert status.last["ingest"].rows_rejected == 0  # the latest ingest was clean
    assert status.last["train"].rows_rejected == 0
