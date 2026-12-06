"""`GET /pipeline/status`: the latest ingest / train / forecast runs, read from the run log."""

from typing import Annotated

from fastapi import APIRouter, Query

from energy_forecast.api.dependencies import MonitoringServiceDep
from energy_forecast.api.schemas import ErrorResponse
from energy_forecast.domain.models import PipelineStatus, RunKind
from energy_forecast.services.monitoring import DEFAULT_RUNS, MAX_RUNS

router = APIRouter(tags=["ops"])


@router.get(
    "/pipeline/status",
    responses={422: {"model": ErrorResponse, "description": f"Unknown `kind` or `limit` not between 1 and {MAX_RUNS}"},
               500: {"model": ErrorResponse, "description": "Unexpected error"}},
)
def pipeline_status(
    service: MonitoringServiceDep,
    kind: Annotated[RunKind | None, Query(description="Only list runs of this kind")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_RUNS, description="How many runs to list")] = DEFAULT_RUNS,
) -> PipelineStatus:
    """The last run of each kind (`null` if it never ran; not affected by `kind`) and the latest `limit` runs,
    newest first, with status, rows and the error of failed runs. Runs still in progress show `running`."""
    return service.pipeline_status(kind, limit)
