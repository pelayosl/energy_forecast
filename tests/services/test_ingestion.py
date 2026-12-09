"""Tests for `IngestionService` with fakes (no database, no files)."""

import logging

import pandas as pd
import pytest

from energy_forecast.domain.errors import DataLoadError, SchemaError
from energy_forecast.services.ingestion import IngestionService, dataset_fingerprint
from tests.conftest import DUPLICATED_ROWS, INVALID_FLAG_ROW
from tests.fakes import (
    FakeDatasetSource,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryRejectedObservationRepository,
)


def build_service(source: FakeDatasetSource, rejected=None):
    observations = InMemoryObservationRepository()
    runs = InMemoryPipelineRunRepository()
    rejected = rejected if rejected is not None else InMemoryRejectedObservationRepository()
    return IngestionService(source, observations, runs, rejected), observations, runs


class FailingRejectedRepository(InMemoryRejectedObservationRepository):
    def save(self, run_id, rejected):
        raise OSError("disk full")


def test_ingestion_writes_valid_rows_and_reports(invalid_observations):
    # Arrange: 3 rows are rejected (duplicated time x2 + invalid flag)
    service, observations, runs = build_service(FakeDatasetSource(invalid_observations))

    # Act
    report = service.run()

    # Assert
    assert report.rows_in == len(invalid_observations)
    assert report.rows_rejected == 3
    assert report.rows_valid == len(invalid_observations) - 3
    assert report.rows_written == report.rows_valid
    assert len(observations.range()) == report.rows_valid
    run = runs.get("run-1")
    assert {key: run[key] for key in ("run_id", "kind", "status", "rows", "error")} == {
        "run_id": "run-1", "kind": "ingest", "status": "ok", "rows": report.rows_written, "error": None
    }
    assert run["finished_at"] >= run["started_at"]


def test_ingestion_is_idempotent(hourly_observations):
    service, observations, _ = build_service(FakeDatasetSource(hourly_observations))

    service.run()
    service.run()

    assert len(observations.range()) == len(hourly_observations)


def test_ingestion_records_failed_run_on_schema_error(hourly_observations):
    service, observations, runs = build_service(FakeDatasetSource(hourly_observations.drop(columns=["load_mw"])))

    with pytest.raises(SchemaError):
        service.run()

    run = runs.get("run-1")
    assert run["status"] == "error"
    assert run["error"].startswith("SchemaError")
    assert observations.range().empty


def test_ingestion_records_failed_run_on_load_error():
    service, _, runs = build_service(FakeDatasetSource(error=DataLoadError("File not found: x.csv")))

    with pytest.raises(DataLoadError):
        service.run()

    assert runs.get("run-1")["status"] == "error"
    assert "x.csv" in runs.get("run-1")["error"]


def test_ingestion_logs_rejected_rows_by_reason(invalid_observations, caplog):
    service, _, _ = build_service(FakeDatasetSource(invalid_observations))

    with caplog.at_level(logging.INFO, logger="energy_forecast"):
        service.run()

    assert "read=384 valid=381 rejected=3 written=381" in caplog.text
    assert "'duplicated_time_utc': 2" in caplog.text
    assert "'invalid_flag': 1" in caplog.text


def test_ingestion_quarantines_the_rejected_rows_under_its_run(invalid_observations):
    rejected = InMemoryRejectedObservationRepository()
    service, _, _ = build_service(FakeDatasetSource(invalid_observations), rejected)

    service.run()

    stored = rejected.for_run("run-1")
    assert [row["row_index"] for row in stored] == sorted([*DUPLICATED_ROWS, INVALID_FLAG_ROW])
    assert [row["rejection_reason"] for row in stored] == ["duplicated_time_utc", "duplicated_time_utc", "invalid_flag"]


def test_reingesting_quarantines_the_rows_again_under_the_new_run(invalid_observations):
    rejected = InMemoryRejectedObservationRepository()
    service, observations, _ = build_service(FakeDatasetSource(invalid_observations), rejected)

    service.run()
    service.run()

    assert rejected.count_by_run(["run-1", "run-2"]) == {"run-1": 3, "run-2": 3}  # append per run (user decision)
    assert len(observations.range()) == len(invalid_observations) - 3


def test_clean_data_quarantines_nothing(hourly_observations):
    rejected = InMemoryRejectedObservationRepository()
    service, _, _ = build_service(FakeDatasetSource(hourly_observations), rejected)

    service.run()

    assert rejected.for_run("run-1") == []


def test_a_failed_quarantine_fails_the_run_before_writing(invalid_observations):
    service, observations, runs = build_service(FakeDatasetSource(invalid_observations), FailingRejectedRepository())

    with pytest.raises(OSError):
        service.run()

    assert runs.get("run-1")["status"] == "error"
    assert observations.range().empty  # nothing written: the run either keeps everything or nothing changes


def test_ingestion_logs_a_fingerprint_of_the_source(hourly_observations, caplog):
    """`dataset-latest` is overwritten daily (step 6.4): the log says which content each run read."""
    changed = hourly_observations.copy()
    changed.loc[5, "load_mw"] += 1

    assert dataset_fingerprint(hourly_observations) == dataset_fingerprint(hourly_observations.copy())
    assert dataset_fingerprint(changed) != dataset_fingerprint(hourly_observations)
    assert len(dataset_fingerprint(hourly_observations)) == 16

    service, _, _ = build_service(FakeDatasetSource(hourly_observations))
    with caplog.at_level(logging.INFO, logger="energy_forecast"):
        service.run()

    assert f"fingerprint={dataset_fingerprint(hourly_observations)} from=" in caplog.text


def test_the_logged_range_is_the_earliest_and_latest_valid_hour(hourly_observations, caplog):
    """The source need not be sorted: the range is not its first and last rows."""
    shuffled = hourly_observations.iloc[::-1].reset_index(drop=True)
    service, _, _ = build_service(FakeDatasetSource(shuffled))

    with caplog.at_level(logging.INFO, logger="energy_forecast"):
        service.run()

    times = pd.to_datetime(hourly_observations["time_utc"], utc=True)
    assert f"from={times.min().isoformat()} to={times.max().isoformat()}" in caplog.text
