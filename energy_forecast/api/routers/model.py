"""`GET /model`: the model card of the saved model."""

from fastapi import APIRouter

from energy_forecast.api.dependencies import QueryServiceDep
from energy_forecast.api.schemas import ErrorResponse
from energy_forecast.domain.models import TrainingResult

router = APIRouter(tags=["model"])


@router.get(
    "/model",
    responses={503: {"model": ErrorResponse, "description": "No trained model"},
               500: {"model": ErrorResponse, "description": "Unexpected error"}},
)
def model_info(service: QueryServiceDep) -> TrainingResult:
    """Version, test metrics per model, MAE by hour, training and test periods and features of the saved model."""
    return service.model_info()
