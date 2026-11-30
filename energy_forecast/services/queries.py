"""Read-only use cases for the API: the latest forecast, real demand vs predictions, and the model card.

Nothing here writes or calls an external service, so these endpoints keep working when Open-Meteo or the AI
provider are down.
"""

from datetime import datetime, timedelta, timezone

import pandas as pd
from pydantic import ValidationError as PydanticValidationError

from energy_forecast.domain.errors import ModelNotFoundError, ValidationError
from energy_forecast.domain.models import Forecast, History, HistoryHour, TrainingResult
from energy_forecast.domain.schema import TARGET_COLUMN, TIME_COLUMN
from energy_forecast.infrastructure.model_store import ModelStore
from energy_forecast.infrastructure.repositories import ObservationRepository, PredictionRepository

DEFAULT_HISTORY_WINDOW = timedelta(days=7)
# 31 days × 24 h = 744 rows: enough for a monthly chart, small enough for one response
MAX_HISTORY_WINDOW = timedelta(days=31)


def _now_on_the_hour() -> datetime:
    return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


class ForecastQueryService:
    def __init__(
        self, observations: ObservationRepository, predictions: PredictionRepository, model_store: ModelStore
    ) -> None:
        self._observations = observations
        self._predictions = predictions
        self._model_store = model_store

    def latest_forecast(self) -> Forecast | None:
        """The last saved forecast, with the explanation it was given (`None` if there is none yet)."""
        return self._predictions.latest()

    def history(self, start: datetime | None = None, end: datetime | None = None) -> History:
        """Real demand and the most recent prediction per hour (the shortest lead time) in `[start, end]`.

        `end` defaults to the last hour with known demand (now, if there is none) and `start` to a week before
        `end`. Raises `ValidationError` if `start > end` or the window is longer than `MAX_HISTORY_WINDOW`.
        """
        end = end if end is not None else (self._observations.latest_time() or _now_on_the_hour())
        start = start if start is not None else end - DEFAULT_HISTORY_WINDOW
        if start > end:
            raise ValidationError(f"start ({start.isoformat()}) must not be after end ({end.isoformat()})")
        if end - start > MAX_HISTORY_WINDOW:
            raise ValidationError(f"The window cannot be longer than {MAX_HISTORY_WINDOW.days} days")

        real = self._observations.range(start, end).set_index(TIME_COLUMN)[TARGET_COLUMN].rename("load_mw")
        predicted = (
            self._predictions.between(start, end)
            # Latest origin = shortest lead time; for reruns of the same origin, the one saved last
            .sort_values(["origin", "created_at"], kind="stable")
            .drop_duplicates("target_time_utc", keep="last")
            .set_index("target_time_utc")["predicted_mw"]
        )
        hours = pd.concat([real, predicted], axis=1).sort_index()
        # NaN (demand unknown, no prediction) → None, the JSON null of the contract
        hours = hours.astype(object).where(hours.notna(), None)
        return History(
            start=start,
            end=end,
            hours=tuple(
                HistoryHour(time_utc=time.to_pydatetime(), load_mw=row.load_mw, predicted_mw=row.predicted_mw)
                for time, row in hours.iterrows()
            ),
        )

    def model_info(self) -> TrainingResult:
        """Metrics and training periods of the saved model.

        `ModelNotFoundError` if there is none, or if its metrics are incomplete (e.g. saved by an older `train`):
        either way the fix is to retrain.
        """
        stored = self._model_store.load()
        try:
            return TrainingResult.model_validate(
                {field: value for field, value in stored.metrics.items() if field in TrainingResult.model_fields}
            )
        except PydanticValidationError as exc:
            raise ModelNotFoundError(
                f"Model {stored.version} has incomplete training metrics ({exc.error_count()} errors): retrain it"
            ) from exc
