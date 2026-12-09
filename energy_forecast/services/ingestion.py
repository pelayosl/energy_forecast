"""Use case: load the dsia-dataset CSV, validate it, store it in the database and quarantine the rejected rows."""

import hashlib

import pandas as pd

from energy_forecast.domain.models import IngestionReport
from energy_forecast.domain.schema import TIME_COLUMN
from energy_forecast.domain.validator import REJECTION_REASON_COLUMN, validate_observations
from energy_forecast.infrastructure.dataset_source import DatasetSource
from energy_forecast.infrastructure.repositories import (
    ObservationRepository,
    PipelineRunRepository,
    RejectedObservationRepository,
)
from energy_forecast.logging_config import get_logger

logger = get_logger("ingestion")


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """16 hex characters that change whenever any value, column or row order of the source changes.

    The deployed source, dsia-dataset's `dataset-latest`, is overwritten every day, so the ingest log records
    which content each run read (step 6.4). A hash of the parsed rows, not of the file's bytes: the source only
    hands over a DataFrame.
    """
    row_hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    columns = ",".join(map(str, frame.columns)).encode()
    return hashlib.sha256(columns + row_hashes.tobytes()).hexdigest()[:16]


class IngestionService:
    """Orchestrates `DatasetSource.read` → `validate_observations` → `RejectedObservationRepository.save`
    (quarantine) → `ObservationRepository.upsert`."""

    def __init__(
        self,
        source: DatasetSource,
        observations: ObservationRepository,
        runs: PipelineRunRepository,
        rejected: RejectedObservationRepository,
    ) -> None:
        self._source = source
        self._observations = observations
        self._runs = runs
        self._rejected = rejected

    def run(self) -> IngestionReport:
        """Runs the whole ingestion and returns its report.

        The run is recorded in `pipeline_runs` and its rejected rows are quarantined under its `run_id`, before the
        valid ones are written: if the quarantine cannot be saved, no observation changes. Re-ingesting is the way to
        reprocess (the upsert is idempotent; rows still wrong upstream are quarantined again under the new run).
        On any error the run is marked as `error` and the exception is re-raised, so the caller (CLI or API) decides
        the exit code / HTTP status.
        """
        run_id = self._runs.start("ingest")
        logger.info("Ingestion started (run %s)", run_id)
        try:
            raw = self._source.read()
            fingerprint = dataset_fingerprint(raw)
            observations, rejected = validate_observations(raw)
            self._rejected.save(run_id, rejected)
            written = self._observations.upsert(observations)
        except Exception as exc:
            self._runs.finish(run_id, "error", error=f"{type(exc).__name__}: {exc}")
            logger.error("Ingestion failed (run %s): %s", run_id, exc)
            raise

        self._runs.finish(run_id, "ok", rows=written)
        report = IngestionReport(
            rows_in=len(raw),
            rows_valid=len(observations),
            rows_rejected=len(rejected),
            rows_written=written,
        )
        logger.info(
            "Ingestion finished (run %s): read=%s valid=%s rejected=%s written=%s",
            run_id, report.rows_in, report.rows_valid, report.rows_rejected, report.rows_written,
        )
        times = observations[TIME_COLUMN]
        first, last = (times.min().isoformat(), times.max().isoformat()) if len(times) else (None, None)
        logger.info("Ingested source (run %s): fingerprint=%s from=%s to=%s", run_id, fingerprint, first, last)
        if not rejected.empty:
            reasons = rejected[REJECTION_REASON_COLUMN].value_counts().to_dict()
            logger.warning("Rejected rows by reason: %s", reasons)
        return report
