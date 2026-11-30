"""`GET /metrics`: live error of the stored forecasts against the real demand, next to the model's test error."""

from typing import Annotated

from fastapi import APIRouter, Query

from energy_forecast.api.dependencies import MonitoringServiceDep
from energy_forecast.api.schemas import ErrorResponse
from energy_forecast.domain.models import LiveMetrics
from energy_forecast.services.monitoring import DEFAULT_DAYS, MAX_DAYS

router = APIRouter(tags=["ops"])


@router.get(
    "/metrics",
    responses={422: {"model": ErrorResponse, "description": f"`days` is not an integer between 1 and {MAX_DAYS}"},
               500: {"model": ErrorResponse, "description": "Unexpected error"}},
)
def metrics(
    service: MonitoringServiceDep,
    days: Annotated[int, Query(ge=1, le=MAX_DAYS, description="Whole days up to the last hour with known demand")]
    = DEFAULT_DAYS,
) -> LiveMetrics:
    """MAE / RMSE / MAPE, MAE by local hour and live MAE / test MAE of the verified hours (stored prediction and
    known real demand). With nothing verified yet: 200 with `verified_hours: 0` and nulls. No external calls."""
    return service.error_metrics(days)
