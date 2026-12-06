"""Use case: actionable `/health`. Five cheap checks of known state; never calls Open-Meteo or the AI provider.

Every check catches its own errors: `/health` always answers, and says which part is wrong. Details are short fixed
texts (at most an exception type), never raw messages, which can hold local paths: the endpoint is public.
"""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from energy_forecast.domain.errors import ModelNotFoundError
from energy_forecast.domain.models import HealthCheck, HealthChecks, HealthReport
from energy_forecast.domain.monitoring import DRIFT_FACTOR, MIN_DRIFT_HOURS
from energy_forecast.infrastructure.ai_status import AIStatus
from energy_forecast.infrastructure.model_store import ModelStore
from energy_forecast.infrastructure.repositories import RUN_KINDS, ObservationRepository, PipelineRunRepository
from energy_forecast.logging_config import get_logger
from energy_forecast.services.monitoring import DEFAULT_DAYS, MonitoringService, public_error

logger = get_logger("health")

STALE_AFTER = timedelta(hours=36)  # a daily pipeline plus 12 h of slack
STUCK_AFTER = timedelta(hours=2)  # longer than any run takes: the process was killed before finishing the run
DRIFT_DAYS = DEFAULT_DAYS  # the `/metrics` default window (7 days), so both report the same drift
DATABASE_UNAVAILABLE = "database unavailable or not initialised"


def _ok(detail: str) -> HealthCheck:
    return HealthCheck(status="ok", detail=detail)


def _degraded(detail: str) -> HealthCheck:
    return HealthCheck(status="degraded", detail=detail)


def _hours(delta: timedelta) -> str:
    return f"{max(int(delta / timedelta(hours=1)), 0)} h"  # a clock slightly behind the database gives no "-0 h"


class HealthService:
    def __init__(
        self,
        observations: ObservationRepository,
        model_store: ModelStore,
        runs: PipelineRunRepository,
        ai_status: AIStatus,
        ai_provider: str,
        monitoring: MonitoringService,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._observations = observations
        self._model_store = model_store
        self._runs = runs
        self._ai_status = ai_status
        self._ai_provider = ai_provider
        self._monitoring = monitoring
        self._clock = clock

    def report(self) -> HealthReport:
        database = self._guarded("database", self._database, DATABASE_UNAVAILABLE)
        checks = HealthChecks(
            model=self._guarded("model", self._model, "the model could not be loaded"),
            database=database,
            last_pipeline_run=self._guarded("last_pipeline_run", self._last_pipeline_run, "run log unavailable"),
            ai_provider=self._guarded("ai_provider", self._ai, "AI status unavailable"),
            # Without a readable database there is nothing to judge: `database` already reports it, once
            drift=_ok("no verdict: the database cannot be read") if database.detail == DATABASE_UNAVAILABLE
            else self._guarded("drift", self._drift, "live error could not be computed"),
        )
        all_checks = (checks.model, checks.database, checks.last_pipeline_run, checks.ai_provider, checks.drift)
        degraded = any(check.status == "degraded" for check in all_checks)
        return HealthReport(status="degraded" if degraded else "ok", checks=checks)

    @staticmethod
    def _guarded(name: str, check: Callable[[], HealthCheck], failure: str) -> HealthCheck:
        try:
            return check()
        except Exception:
            logger.exception("Health check '%s' failed", name)  # the cause stays in the server log
            return _degraded(failure)

    def _model(self) -> HealthCheck:
        try:
            return _ok(f"model {self._model_store.load().version} loaded")
        except ModelNotFoundError:
            return _degraded("no usable model (missing or unreadable): run train")

    def _database(self) -> HealthCheck:
        latest = self._observations.latest_time()
        if latest is None:
            return _degraded("no observations: run ingest")
        return _ok(f"demand known up to {latest.isoformat()}")

    def _last_pipeline_run(self) -> HealthCheck:
        now = self._clock()
        last = [found[0] for kind in RUN_KINDS if (found := self._runs.recent(kind, limit=1))]
        if not last:
            return _degraded("the pipeline has never run")

        for run in last:
            if run["status"] == "error":
                return _degraded(f"last {run['kind']} failed ({public_error(run['error'])})")
            if run["status"] == "running" and now - run["started_at"] > STUCK_AFTER:
                return _degraded(f"{run['kind']} stuck in running for {_hours(now - run['started_at'])}")

        newest = max(last, key=lambda run: run["started_at"])
        age = now - newest["started_at"]
        if age > STALE_AFTER:
            return _degraded(f"no pipeline run for {_hours(age)} (last: {newest['kind']})")
        return _ok(f"last run: {newest['kind']} {newest['status']}, {_hours(age)} ago")

    def _ai(self) -> HealthCheck:
        last = self._ai_status.last
        if last is None:
            return _ok(f"provider {self._ai_provider}: no AI call since the API started")
        when = last.at.isoformat()
        if last.ok:
            return _ok(f"provider {self._ai_provider}: last call ok at {when}")
        return _degraded(f"provider {self._ai_provider}: last call failed ({last.error_type}) at {when}")

    def _drift(self) -> HealthCheck:
        metrics = self._monitoring.error_metrics(DRIFT_DAYS)
        hours = f"{metrics.current_model_verified_hours} h of the current model verified in {DRIFT_DAYS} days"
        if metrics.drift is None:
            if not metrics.test_mae_mw:  # missing or zero, as in `is_drift`
                return _ok("no test MAE to compare with")
            return _ok(f"not enough data: {hours} ({MIN_DRIFT_HOURS} needed)")
        live, test = metrics.current_model_mae_mw, metrics.test_mae_mw
        ratio = live / test
        if metrics.drift:
            return _degraded(f"live MAE {live:.1f} MW is above {DRIFT_FACTOR} × test MAE {test:.1f} MW "
                             f"(ratio {ratio:.2f}, {hours}): retrain or check the data")
        return _ok(f"live MAE {ratio:.2f} × test MAE ({live:.1f} vs {test:.1f} MW, {hours})")
