"""`HealthService`: each check of `/health` forced to `ok` and to `degraded`, with in-memory dependencies."""

from datetime import datetime, timedelta, timezone

import pytest

from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.ai_status import AIStatusRecorder
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.health import STALE_AFTER, STUCK_AFTER, HealthService
from tests.fakes import FakeModelStore, InMemoryObservationRepository, InMemoryPipelineRunRepository

NOW = datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc)
SECRET_PATH = r"C:\Users\someone\energy_forecast\models\model.joblib"


class Clock:
    """Settable clock shared by the run repository, the AI recorder and the service."""

    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class Broken:
    """Any dependency whose every method raises, with a message that must not reach the response."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise OSError(f"cannot open {SECRET_PATH}")
        return fail


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def observations(hourly_observations) -> InMemoryObservationRepository:
    repository = InMemoryObservationRepository()
    repository.upsert(validate_observations(hourly_observations)[0])
    return repository


@pytest.fixture
def store(small_trained_model) -> FakeModelStore:
    return FakeModelStore(StoredModel(model=small_trained_model, version="hgb-test-v1", metrics={}))


@pytest.fixture
def runs(clock) -> InMemoryPipelineRunRepository:
    return InMemoryPipelineRunRepository(clock=clock)


@pytest.fixture
def ai_status(clock) -> AIStatusRecorder:
    return AIStatusRecorder(clock=clock)


def make_service(observations, store, runs, ai_status, clock, provider: str = "mock") -> HealthService:
    return HealthService(observations, store, runs, ai_status, ai_provider=provider, clock=clock)


@pytest.fixture
def service(observations, store, runs, ai_status, clock) -> HealthService:
    return make_service(observations, store, runs, ai_status, clock)


def finished_run(runs, clock, kind: str, hours_ago: float = 1, status: str = "ok", error: str | None = None) -> None:
    clock.now = NOW - timedelta(hours=hours_ago)
    run_id = runs.start(kind)
    runs.finish(run_id, status, rows=1, error=error)
    clock.now = NOW


def test_everything_ok(service, runs, clock, ai_status):
    finished_run(runs, clock, "ingest", hours_ago=3)
    finished_run(runs, clock, "forecast", hours_ago=2)
    ai_status.record(ok=True)

    report = service.report()

    assert report.status == "ok"
    checks = report.checks
    assert [checks.model.status, checks.database.status, checks.last_pipeline_run.status,
            checks.ai_provider.status] == ["ok"] * 4
    assert "hgb-test-v1" in checks.model.detail
    assert "forecast" in checks.last_pipeline_run.detail


# ---------------------------------------------------------------- model


def test_no_model_is_degraded(observations, runs, ai_status, clock):
    finished_run(runs, clock, "ingest")

    report = make_service(observations, FakeModelStore(), runs, ai_status, clock).report()

    assert report.status == "degraded"
    assert report.checks.model.status == "degraded"
    assert "train" in report.checks.model.detail


def test_a_model_that_cannot_be_loaded_is_degraded_without_details(observations, runs, ai_status, clock):
    report = make_service(observations, Broken(), runs, ai_status, clock).report()

    assert report.checks.model.status == "degraded"
    assert "someone" not in report.model_dump_json()


# ---------------------------------------------------------------- database


def test_no_observations_is_degraded(store, runs, ai_status, clock):
    report = make_service(InMemoryObservationRepository(), store, runs, ai_status, clock).report()

    assert report.checks.database.status == "degraded"
    assert "ingest" in report.checks.database.detail


def test_an_unreachable_database_is_degraded_without_details(store, runs, ai_status, clock):
    report = make_service(Broken(), store, runs, ai_status, clock).report()

    assert report.checks.database.status == "degraded"
    assert "someone" not in report.model_dump_json()


# ---------------------------------------------------------------- last pipeline run


def test_never_run_is_degraded(service):
    check = service.report().checks.last_pipeline_run

    assert check.status == "degraded"
    assert "never" in check.detail


def test_a_failed_latest_run_is_degraded_with_only_the_error_type(service, runs, clock):
    finished_run(runs, clock, "ingest", hours_ago=2, status="error", error=f"FileNotFoundError: {SECRET_PATH}")

    check = service.report().checks.last_pipeline_run

    assert check.status == "degraded"
    assert "ingest" in check.detail and "FileNotFoundError" in check.detail
    assert "someone" not in check.detail


def test_a_failed_run_of_one_kind_is_not_hidden_by_a_later_run_of_another(service, runs, clock):
    finished_run(runs, clock, "ingest", hours_ago=3, status="error", error="SchemaError: missing columns")
    finished_run(runs, clock, "forecast", hours_ago=1)

    assert service.report().checks.last_pipeline_run.status == "degraded"


def test_a_failure_fixed_by_a_later_run_of_the_same_kind_is_ok(service, runs, clock):
    finished_run(runs, clock, "ingest", hours_ago=3, status="error", error="SchemaError: missing columns")
    finished_run(runs, clock, "ingest", hours_ago=1)

    assert service.report().checks.last_pipeline_run.status == "ok"


def test_no_run_for_too_long_is_degraded(service, runs, clock):
    hours = STALE_AFTER / timedelta(hours=1) + 1
    finished_run(runs, clock, "forecast", hours_ago=hours)

    check = service.report().checks.last_pipeline_run

    assert check.status == "degraded"
    assert str(int(hours)) in check.detail


def test_an_old_train_does_not_matter_if_another_run_is_recent(service, runs, clock):
    finished_run(runs, clock, "train", hours_ago=24 * 30)
    finished_run(runs, clock, "forecast", hours_ago=1)

    assert service.report().checks.last_pipeline_run.status == "ok"


def test_a_run_stuck_in_running_is_degraded(service, runs, clock):
    clock.now = NOW - STUCK_AFTER - timedelta(minutes=1)
    runs.start("train")
    clock.now = NOW

    check = service.report().checks.last_pipeline_run

    assert check.status == "degraded"
    assert "train" in check.detail and "running" in check.detail


def test_a_run_in_progress_is_ok(service, runs, clock):
    clock.now = NOW - timedelta(minutes=10)
    runs.start("ingest")
    clock.now = NOW

    assert service.report().checks.last_pipeline_run.status == "ok"


def test_an_unreadable_run_log_is_degraded(observations, store, ai_status, clock):
    report = make_service(observations, store, Broken(), ai_status, clock).report()

    assert report.checks.last_pipeline_run.status == "degraded"
    assert "someone" not in report.model_dump_json()


# ---------------------------------------------------------------- AI provider


def test_no_ai_call_yet_is_ok(observations, store, runs, ai_status, clock):
    check = make_service(observations, store, runs, ai_status, clock, provider="nvidia").report().checks.ai_provider

    assert check.status == "ok"
    assert "nvidia" in check.detail and "no" in check.detail


def test_a_failed_last_ai_call_is_degraded(service, ai_status):
    ai_status.record(ok=False, error_type="ExternalTimeoutError")

    check = service.report().checks.ai_provider

    assert check.status == "degraded"
    assert "ExternalTimeoutError" in check.detail


def test_a_successful_ai_call_after_a_failure_is_ok(service, ai_status):
    ai_status.record(ok=False, error_type="ExternalServiceError")
    ai_status.record(ok=True)

    assert service.report().checks.ai_provider.status == "ok"
