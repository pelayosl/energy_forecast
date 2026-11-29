"""`POST /forecast`: 24 h forecast (the same `ForecastService` as the CLI)."""

from fastapi import APIRouter

from energy_forecast.api.dependencies import ForecastServiceDep
from energy_forecast.api.schemas import ErrorResponse, ForecastRequest
from energy_forecast.domain.models import Forecast

router = APIRouter(tags=["forecast"])

ERROR_RESPONSES = {
    422: {"model": ErrorResponse, "description": "Invalid request or not enough history before the origin"},
    500: {"model": ErrorResponse, "description": "Unexpected error"},
    502: {"model": ErrorResponse, "description": "The weather forecast service failed"},
    503: {"model": ErrorResponse, "description": "No trained model"},
    504: {"model": ErrorResponse, "description": "An external service did not answer in time"},
}


@router.post("/forecast", responses=ERROR_RESPONSES)
def forecast(service: ForecastServiceDep, request: ForecastRequest | None = None) -> Forecast:
    """Predicts the 24 hours after `origin` and explains them; an empty body means the defaults.

    No logic here: domain errors are translated by the handlers in `api/errors.py`. A failing AI provider never
    fails the request: the response says `provider: "mock-fallback"`.
    """
    request = request or ForecastRequest()
    return service.forecast(request.origin, request.explain)
