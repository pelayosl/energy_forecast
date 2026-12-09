"""`POST /explain`: a new AI explanation for a stored forecast, without the silent fallback of `/forecast`."""

from fastapi import APIRouter, Depends

from energy_forecast.api.dependencies import ForecastServiceDep, limit_paid_calls
from energy_forecast.api.schemas import ErrorResponse, ExplainRequest, ExplainResponse

router = APIRouter(tags=["forecast"])

ERROR_RESPONSES = {
    404: {"model": ErrorResponse, "description": "No stored forecast (for that origin)"},
    409: {"model": ErrorResponse, "description": "The forecast was stored before summaries were saved"},
    422: {"model": ErrorResponse, "description": "Invalid request"},
    429: {"model": ErrorResponse, "description": "Over the shared budget of POST /forecast and /explain (`rate_limited`)"},
    500: {"model": ErrorResponse, "description": "Unexpected error"},
    502: {"model": ErrorResponse, "description": "The AI provider failed"},
    504: {"model": ErrorResponse, "description": "The AI provider did not answer in time"},
}


@router.post("/explain", responses=ERROR_RESPONSES, dependencies=[Depends(limit_paid_calls)])
def explain(service: ForecastServiceDep, request: ExplainRequest | None = None) -> ExplainResponse:
    """Explains the stored forecast for `origin` (default: the latest) and stores the new text.

    A provider failure is an error here, not a mock text, so it can be seen (and demoed); the stored explanation
    is only replaced when the new one succeeds.
    """
    forecast = service.explain((request or ExplainRequest()).origin)
    return ExplainResponse(
        origin=forecast.origin, explanation=forecast.explanation, provider=forecast.provider, ai_model=forecast.ai_model
    )
