"""Use cases: live error of the stored forecasts against the real demand ingested afterwards (`/metrics`) and
the latest pipeline runs (`/pipeline/status`)."""

import re
from datetime import datetime, timedelta, timezone
from typing import Any

from energy_forecast.domain.errors import ModelNotFoundError, ValidationError
from energy_forecast.domain.evaluation import best_model_test_mae
from energy_forecast.domain.models import LiveMetrics, PipelineRun, PipelineStatus
from energy_forecast.domain.monitoring import live_metrics
from energy_forecast.domain.schema import TARGET_COLUMN, TIME_COLUMN
from energy_forecast.infrastructure.model_store import ModelStore
from energy_forecast.infrastructure.repositories import (
    RUN_KINDS,
    ObservationRepository,
    PipelineRunRepository,
    PredictionRepository,
    RejectedObservationRepository,
)

DEFAULT_DAYS = 7
MAX_DAYS = 90  # 2160 hours: a quarter of daily runs, still one cheap query
DEFAULT_RUNS = 20
MAX_RUNS = 100
_ERROR_TYPE = re.compile(r"(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)")  # optionally dotted Python name


def public_error(error: str) -> str:
    """Only the exception type of a stored `<Type>: <message>` (`error` if there is none).

    Messages can carry local paths or internal details (e.g. the path of a missing CSV) and the API has no
    authentication; the full text stays in the database and in the logs, which name the same `run_id`.
    """
    match = _ERROR_TYPE.fullmatch(error.split(": ", 1)[0].strip())
    return match.group(1) if match else "error"


def _public_run(run: dict[str, Any], rows_rejected: int) -> PipelineRun:
    """The run as the API shows it: `error` keeps only the exception type."""
    error = None if run["error"] is None else public_error(run["error"])
    return PipelineRun(**{**run, "error": error, "rows_rejected": rows_rejected})


def _now_on_the_hour() -> datetime:
    return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


class MonitoringService:
    """Compares what was forecast with what happened and reports the pipeline runs; never calls an external
    service."""

    def __init__(
        self,
        observations: ObservationRepository,
        predictions: PredictionRepository,
        model_store: ModelStore,
        runs: PipelineRunRepository,
        rejected: RejectedObservationRepository,
    ) -> None:
        self._observations = observations
        self._predictions = predictions
        self._model_store = model_store
        self._runs = runs
        self._rejected = rejected

    def error_metrics(self, days: int = DEFAULT_DAYS) -> LiveMetrics:
        """Error over the last `days` whole days (`days` × 24 hours) up to the last hour with known demand: later
        hours cannot be verified yet. `ValidationError` if `days` is not between 1 and `MAX_DAYS`.

        Works without a trained model (then without the test MAE reference): monitoring past forecasts must not
        depend on the current model.
        """
        if not 1 <= days <= MAX_DAYS:
            raise ValidationError(f"days must be between 1 and {MAX_DAYS}, got {days}")
        end = self._observations.latest_time() or _now_on_the_hour()
        start = end - timedelta(days=days) + timedelta(hours=1)

        real = self._observations.range(start, end).set_index(TIME_COLUMN)[TARGET_COLUMN]
        version, test_mae = self._current_model()
        return live_metrics(
            real, self._predictions.between(start, end), start=start, end=end, days=days,
            test_mae_mw=test_mae, current_model_version=version,
        )

    def pipeline_status(self, kind: str | None = None, limit: int = DEFAULT_RUNS) -> PipelineStatus:
        """The last run of each kind, whatever its kind filter, and the latest `limit` runs (of `kind`, if given),
        newest first. `ValidationError` for an unknown `kind` or a `limit` outside 1..`MAX_RUNS`."""
        if kind is not None and kind not in RUN_KINDS:
            raise ValidationError(f"kind must be one of {', '.join(RUN_KINDS)}, got '{kind}'")
        if not 1 <= limit <= MAX_RUNS:
            raise ValidationError(f"limit must be between 1 and {MAX_RUNS}, got {limit}")
        last = {run_kind: found[0] if (found := self._runs.recent(run_kind, limit=1)) else None
                for run_kind in RUN_KINDS}
        runs = self._runs.recent(kind, limit=limit)
        ingest_ids = list(dict.fromkeys(
            run["run_id"] for run in [*runs, *last.values()] if run is not None and run["kind"] == "ingest"
        ))
        rejected = self._rejected.count_by_run(ingest_ids)  # one query for every ingest shown

        def public(run: dict[str, Any]) -> PipelineRun:
            return _public_run(run, rejected.get(run["run_id"], 0))

        return PipelineStatus(
            last={run_kind: None if run is None else public(run) for run_kind, run in last.items()},
            runs=tuple(public(run) for run in runs),
        )

    def _current_model(self) -> tuple[str | None, float | None]:
        """Version and test MAE of the saved model, `(None, None)` without one."""
        try:
            stored = self._model_store.load()
        except ModelNotFoundError:
            return None, None
        return stored.version, best_model_test_mae(stored.metrics)
