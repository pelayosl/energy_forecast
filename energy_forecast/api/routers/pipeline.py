"""`GET /pipeline/status`: the latest ingest / train / forecast runs, read from the run log.
`POST /pipeline/run`: the scheduled run (D3), protected by `PIPELINE_TOKEN`."""

from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, Query

from energy_forecast.api.dependencies import MonitoringServiceDep, PipelineServiceDep, require_pipeline_token
from energy_forecast.api.schemas import ErrorResponse, PipelineRunRequest, PipelineRunResponse
from energy_forecast.domain.models import PipelineStatus, RunKind
from energy_forecast.services.monitoring import DEFAULT_RUNS, MAX_RUNS

router = APIRouter(tags=["ops"])


@router.post(
    "/pipeline/run",
    dependencies=[Depends(require_pipeline_token)],
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid bearer token"},
        409: {"model": ErrorResponse, "description": "A run is already in progress (`pipeline_running`)"},
        422: {"model": ErrorResponse,
              "description": "Invalid body, invalid dataset, not enough history, or `weather` that misses an hour"},
        500: {"model": ErrorResponse, "description": "Unexpected error"},
        502: {"model": ErrorResponse, "description": "The dataset or the weather forecast service failed"},
        503: {"model": ErrorResponse,
              "description": "`PIPELINE_TOKEN` not configured (`pipeline_run_disabled`) or no trained model"},
        504: {"model": ErrorResponse, "description": "An external service did not answer in time"},
    },
)
def run_pipeline(service: PipelineServiceDep, request: PipelineRunRequest | None = None) -> PipelineRunResponse:
    """Runs `ingest` → `train` (when needed) → `forecast` and waits for it (seconds): the caller (the daily
    GitHub Actions job) gets the result, or the failing step's usual error. Every step is recorded in
    `pipeline_runs` (see `GET /pipeline/status`). One run at a time per process. With `weather` (step 6.0c),
    the forecast uses it instead of calling Open-Meteo."""
    request = request or PipelineRunRequest()
    weather = None if request.weather is None else pd.DataFrame([hour.model_dump() for hour in request.weather])
    result = service.run(train=request.train, explain=request.explain, weather=weather)
    return PipelineRunResponse(
        ingestion=result.ingestion,
        trained_model_version=result.training.model_version if result.training else None,
        forecast=result.forecast,
    )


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
