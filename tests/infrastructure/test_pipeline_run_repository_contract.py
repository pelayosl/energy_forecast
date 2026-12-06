"""Contract tests: `SqlPipelineRunRepository` and `InMemoryPipelineRunRepository` must behave the same way."""

import pytest

from energy_forecast.infrastructure.db import create_db_engine, init_schema
from energy_forecast.infrastructure.repositories import SqlPipelineRunRepository
from tests.fakes import InMemoryPipelineRunRepository, TickingClock

RUN_FIELDS = {"run_id", "kind", "status", "started_at", "finished_at", "rows", "error"}


@pytest.fixture(params=["sql", "memory"])
def repo(request, tmp_path):
    if request.param == "memory":
        yield InMemoryPipelineRunRepository(clock=TickingClock())
        return
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'energy.db').as_posix()}")
    init_schema(engine)
    yield SqlPipelineRunRepository(engine, clock=TickingClock())
    engine.dispose()


def run(repo, kind: str, status: str = "ok", rows: int = 0, error: str | None = None) -> str:
    run_id = repo.start(kind)
    repo.finish(run_id, status, rows=rows, error=error)
    return run_id


def test_get_returns_every_field_with_utc_times(repo):
    run_id = run(repo, "ingest", rows=384)

    stored = repo.get(run_id)

    assert set(stored) == RUN_FIELDS
    assert stored["kind"] == "ingest"
    assert stored["status"] == "ok"
    assert stored["rows"] == 384
    assert stored["error"] is None
    assert stored["started_at"].tzinfo is not None
    assert stored["finished_at"] > stored["started_at"]


def test_recent_is_newest_first(repo):
    first = run(repo, "ingest")
    second = run(repo, "train")
    third = run(repo, "forecast")

    assert [stored["run_id"] for stored in repo.recent()] == [third, second, first]


def test_recent_filters_by_kind(repo):
    run(repo, "ingest")
    forecast = run(repo, "forecast")
    run(repo, "train")
    latest_forecast = run(repo, "forecast")

    assert [stored["run_id"] for stored in repo.recent("forecast")] == [latest_forecast, forecast]


def test_recent_respects_the_limit(repo):
    run_ids = [run(repo, "forecast") for _ in range(5)]

    assert [stored["run_id"] for stored in repo.recent(limit=2)] == run_ids[:-3:-1]


def test_recent_includes_running_and_failed_runs(repo):
    run(repo, "train", status="error", error="SchemaError: missing columns")
    running = repo.start("ingest")

    latest, failed = repo.recent()

    assert latest["run_id"] == running
    assert latest["status"] == "running"
    assert latest["finished_at"] is None
    assert failed["status"] == "error"
    assert failed["error"] == "SchemaError: missing columns"
    assert set(latest) == set(failed) == RUN_FIELDS


def test_recent_without_runs_is_empty(repo):
    assert repo.recent() == []
    assert repo.recent("train") == []


def test_recent_rejects_an_unknown_kind(repo):
    with pytest.raises(ValueError):
        repo.recent("explain")


@pytest.mark.parametrize("limit", [0, -1])
def test_recent_rejects_a_limit_below_one(repo, limit):
    with pytest.raises(ValueError):
        repo.recent(limit=limit)
