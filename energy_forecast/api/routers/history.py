"""`GET /history`: hourly real demand next to what was predicted for it."""

from typing import Annotated

from fastapi import APIRouter, Query

from energy_forecast.api.dependencies import QueryServiceDep
from energy_forecast.api.schemas import ErrorResponse, UtcDatetime
from energy_forecast.domain.models import History

router = APIRouter(tags=["history"])


@router.get(
    "/history",
    responses={422: {"model": ErrorResponse, "description": "Invalid dates, start after end or window over 31 days"},
               500: {"model": ErrorResponse, "description": "Unexpected error"}},
)
def history(
    service: QueryServiceDep,
    start: Annotated[UtcDatetime | None, Query(description="Inclusive; default: a week before `end`")] = None,
    end: Annotated[UtcDatetime | None, Query(description="Inclusive; default: the last hour with known demand")] = None,
) -> History:
    """At most 31 days. When several forecasts predicted the same hour, the most recent one is shown."""
    return service.history(start, end)
