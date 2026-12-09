"""`POST /forecast`: 24 h forecast (the same `ForecastService` as the CLI); `GET /forecast/latest`: the last one."""

from fastapi import APIRouter, Depends

from energy_forecast.api.dependencies import ForecastServiceDep, QueryServiceDep, limit_paid_calls
from energy_forecast.api.schemas import ErrorResponse, ForecastRequest
from energy_forecast.domain.errors import ForecastNotFoundError
from energy_forecast.domain.models import Forecast

router = APIRouter(prefix="/forecast", tags=["forecast"])

ERROR_RESPONSES = {
    422: {"model": ErrorResponse,
          "description": "Invalid request, not enough history before the origin, or an origin outside the window "
                         "Open-Meteo serves (`origin_out_of_range`)"},
    429: {"model": ErrorResponse, "description": "Over the shared budget of POST /forecast and /explain (`rate_limited`)"},
    500: {"model": ErrorResponse, "description": "Unexpected error"},
    502: {"model": ErrorResponse, "description": "The weather forecast service failed"},
    503: {"model": ErrorResponse, "description": "No trained model"},
    504: {"model": ErrorResponse, "description": "An external service did not answer in time"},
}


@router.post("", responses=ERROR_RESPONSES, dependencies=[Depends(limit_paid_calls)])
def forecast(service: ForecastServiceDep, request: ForecastRequest | None = None) -> Forecast:
    """Predicts the 24 hours after `origin`, explains them and stores both; an empty body means the defaults.

    No logic here: domain errors are translated by the handlers in `api/errors.py`. A failing AI provider never
    fails the request: the response says `provider: "mock-fallback"`.
    """
    request = request or ForecastRequest()
    return service.forecast(request.origin, request.explain)


@router.get(
    "/latest",
    responses={404: {"model": ErrorResponse, "description": "No forecast stored yet"},
               500: {"model": ErrorResponse, "description": "Unexpected error"}},
)
def latest_forecast(service: QueryServiceDep) -> Forecast:
    """The last stored forecast with the explanation it was given; no recompute, no external calls.

    What the dashboard shows by default: cheap, and it keeps working when Open-Meteo or the AI provider are down.
    """
    forecast = service.latest_forecast()
    if forecast is None:
        raise ForecastNotFoundError("No forecast has been stored yet: run POST /forecast or the pipeline")
    return forecast
