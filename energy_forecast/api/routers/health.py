"""`GET /health`: is the service alive?"""

from datetime import datetime, timezone

from fastapi import APIRouter

from energy_forecast import __version__
from energy_forecast.api.schemas import HealthResponse

router = APIRouter(tags=["ops"])


@router.get("/health")
def health() -> HealthResponse:
    """Immediate answer, without touching the database, the model or the AI provider (checks come in step 2.3)."""
    return HealthResponse(status="ok", version=__version__, ts=datetime.now(timezone.utc))
