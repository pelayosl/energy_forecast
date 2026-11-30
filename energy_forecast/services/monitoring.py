"""Use case: live error of the stored forecasts against the real demand ingested afterwards (`/metrics`)."""

from datetime import datetime, timedelta, timezone

from energy_forecast.domain.errors import ModelNotFoundError, ValidationError
from energy_forecast.domain.evaluation import best_model_test_mae
from energy_forecast.domain.models import LiveMetrics
from energy_forecast.domain.monitoring import live_metrics
from energy_forecast.domain.schema import TARGET_COLUMN, TIME_COLUMN
from energy_forecast.infrastructure.model_store import ModelStore
from energy_forecast.infrastructure.repositories import ObservationRepository, PredictionRepository

DEFAULT_DAYS = 7
MAX_DAYS = 90  # 2160 hours: a quarter of daily runs, still one cheap query


def _now_on_the_hour() -> datetime:
    return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


class MonitoringService:
    """Compares what was forecast with what happened; never calls an external service."""

    def __init__(
        self, observations: ObservationRepository, predictions: PredictionRepository, model_store: ModelStore
    ) -> None:
        self._observations = observations
        self._predictions = predictions
        self._model_store = model_store

    def error_metrics(self, days: int = DEFAULT_DAYS) -> LiveMetrics:
        """Error over the last `days` whole days (`days` × 24 hours) up to the last hour with known demand: later
        hours cannot be verified yet. `ValidationError` if `days` is not between 1 and `MAX_DAYS`.

        Works without a trained model (then without the test MAE reference): monitoring past forecasts must not
        depend on the current model.
        """
        if not 1 <= days <= MAX_DAYS:
            raise ValidationError(f"days must be between 1 and {MAX_DAYS}, got {days}")
        end = self._observations.latest_time() or _now_on_the_hour()
        start = end - timedelta(days=days) + timedelta(hours=1)

        real = self._observations.range(start, end).set_index(TIME_COLUMN)[TARGET_COLUMN]
        return live_metrics(
            real, self._predictions.between(start, end), start=start, end=end, days=days,
            test_mae_mw=self._test_mae(),
        )

    def _test_mae(self) -> float | None:
        try:
            return best_model_test_mae(self._model_store.load().metrics)
        except ModelNotFoundError:
            return None
