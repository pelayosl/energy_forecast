"""Contract tests: `SqlRejectedObservationRepository` and `InMemoryRejectedObservationRepository` must behave the
same way (the quarantine of step 4.4)."""

import pandas as pd
import pytest

from energy_forecast.domain.validator import REJECTION_REASON_COLUMN, validate_observations
from energy_forecast.infrastructure.db import create_db_engine, init_schema
from energy_forecast.infrastructure.repositories import SqlRejectedObservationRepository
from tests.conftest import DUPLICATED_ROWS, INVALID_FLAG_ROW
from tests.fakes import InMemoryRejectedObservationRepository

ROW_FIELDS = {"row_index", "rejection_reason", "raw"}


@pytest.fixture(params=["sql", "memory"])
def repo(request, tmp_path):
    if request.param == "memory":
        yield InMemoryRejectedObservationRepository()
        return
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'energy.db').as_posix()}")
    init_schema(engine)
    yield SqlRejectedObservationRepository(engine)
    engine.dispose()


@pytest.fixture
def rejected(invalid_observations) -> pd.DataFrame:
    return validate_observations(invalid_observations)[1]


def test_save_keeps_the_original_row_and_its_reason(repo, rejected, invalid_observations):
    written = repo.save("run-1", rejected)

    stored = repo.for_run("run-1")
    assert written == len(rejected) == 3
    assert [row["row_index"] for row in stored] == sorted([*DUPLICATED_ROWS, INVALID_FLAG_ROW])
    assert all(set(row) == ROW_FIELDS for row in stored)
    by_index = {row["row_index"]: row for row in stored}
    assert by_index[INVALID_FLAG_ROW]["rejection_reason"] == "invalid_flag"
    assert by_index[DUPLICATED_ROWS[0]]["rejection_reason"] == "duplicated_time_utc"
    raw = by_index[INVALID_FLAG_ROW]["raw"]
    assert set(raw) == set(invalid_observations.columns)  # every source column, not the reason
    assert raw["is_holiday"] == 2


def test_raw_values_are_kept_unparsed_and_missing_ones_are_null(repo, hourly_observations):
    frame = hourly_observations.head(2).astype(object)
    frame.loc[0, "time_utc"] = "2024-13-45T99:00"
    frame.loc[0, "load_mw"] = float("nan")
    frame.loc[1, "is_holiday"] = "yes"
    rejected = validate_observations(frame)[1]

    repo.save("run-1", rejected)

    first, second = repo.for_run("run-1")
    assert first["rejection_reason"] == "invalid_time_utc"
    assert first["raw"]["time_utc"] == "2024-13-45T99:00"
    assert first["raw"]["load_mw"] is None
    assert second["raw"]["is_holiday"] == "yes"


def test_raw_numbers_are_kept_exactly(repo, rejected):
    rejected = rejected.copy()
    first, second = rejected.index[:2]
    rejected.loc[first, "load_mw"] = 0.1234567890123456
    rejected.loc[second, "load_mw"] = float("inf")

    repo.save("run-1", rejected)

    stored = {row["row_index"]: row["raw"] for row in repo.for_run("run-1")}
    assert stored[first]["load_mw"] == 0.1234567890123456  # no rounding
    assert stored[second]["load_mw"] == "inf"  # not null: it was not a missing value


def test_each_run_keeps_its_own_rows(repo, rejected):
    repo.save("run-1", rejected)
    repo.save("run-2", rejected.head(1))

    assert len(repo.for_run("run-1")) == 3
    assert len(repo.for_run("run-2")) == 1


def test_count_by_run_gives_every_requested_run(repo, rejected):
    repo.save("run-1", rejected)
    repo.save("run-2", rejected.head(1))

    assert repo.count_by_run(["run-1", "run-2", "run-3"]) == {"run-1": 3, "run-2": 1, "run-3": 0}
    assert repo.count_by_run([]) == {}


def test_saving_nothing_writes_nothing(repo, rejected):
    assert repo.save("run-1", rejected.iloc[0:0]) == 0
    assert repo.for_run("run-1") == []
    assert repo.count_by_run(["run-1"]) == {"run-1": 0}


def test_save_needs_the_rejection_reason(repo, rejected):
    with pytest.raises(KeyError):
        repo.save("run-1", rejected.drop(columns=[REJECTION_REASON_COLUMN]))
