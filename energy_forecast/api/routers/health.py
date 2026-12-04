"""`GET /health`: is the service alive, and if something is wrong, what?"""

from datetime import datetime, timezone

from fastapi import APIRouter

from energy_forecast import __version__
from energy_forecast.api.dependencies import HealthServiceDep
from energy_forecast.api.schemas import HealthResponse

router = APIRouter(tags=["ops"])


@router.get("/health")
def health(service: HealthServiceDep) -> HealthResponse:
    """Always 200. `status` is `degraded` if any check is: `model` (loadable), `database` (readable, with data),
    `last_pipeline_run` (none failed, none stuck, one in the last 36 h) and `ai_provider` (last AI call of this
    process). Only known state: never calls Open-Meteo or the AI provider."""
    report = service.report()
    return HealthResponse(status=report.status, version=__version__, ts=datetime.now(timezone.utc),
                          checks=report.checks)
