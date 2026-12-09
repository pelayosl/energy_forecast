"""Use case: the whole batch pipeline, `ingest` → `train` (when needed) → `forecast`, stopping at the first failure.

Shared by the `pipeline` and `bootstrap_data` CLIs and, from step 4.3, by the API's scheduled run, so the order of
the steps and the training policy live in one place and not in any interface.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar, get_args

import pandas as pd

from energy_forecast.domain.errors import PipelineAlreadyRunningError
from energy_forecast.domain.models import Forecast, IngestionReport, TrainingResult, TrainPolicy
from energy_forecast.infrastructure.model_store import ModelStore
from energy_forecast.logging_config import get_logger
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.ingestion import IngestionService
from energy_forecast.services.training import TrainingService

logger = get_logger("pipeline")

TRAIN_POLICIES: tuple[str, ...] = get_args(TrainPolicy)

T = TypeVar("T")


@dataclass(frozen=True)
class PipelineResult:
    """What each step returned; `None` for a step that did not run."""
    ingestion: IngestionReport
    training: TrainingResult | None
    forecast: Forecast | None


class PipelineService:
    """Runs the step services in order. Each step records its own run in `pipeline_runs`; on a failure this service
    re-raises that step's original error, so the caller maps it to an exit code or an HTTP status as it would for
    the step on its own."""

    def __init__(
        self,
        ingestion: IngestionService,
        training: TrainingService,
        forecasting: ForecastService,
        model_store: ModelStore,
    ) -> None:
        self._ingestion = ingestion
        self._training = training
        self._forecasting = forecasting
        self._model_store = model_store
        # One run at a time per service instance (the API builds one per process): two runs at once would ingest
        # and train over each other. Separate processes (a CLI next to the API) are not covered.
        self._running = threading.Lock()

    def run(self, train: TrainPolicy = "auto", forecast: bool = True, explain: bool = True,
            weather: pd.DataFrame | None = None) -> PipelineResult:
        """`forecast=False` stops after training (the deploy build: no call to Open-Meteo); `explain=False` makes
        the forecast without the AI explanation; `weather` replaces Open-Meteo in the forecast (step 6.0c, see
        `ForecastService.forecast`). `PipelineAlreadyRunningError` if a run is in progress."""
        if train not in TRAIN_POLICIES:
            raise ValueError(f"Unknown training policy '{train}', expected one of {TRAIN_POLICIES}")
        if not self._running.acquire(blocking=False):
            raise PipelineAlreadyRunningError("A pipeline run is already in progress: wait for it to finish")
        try:
            return self._run(train, forecast, explain, weather)
        finally:
            self._running.release()

    def _run(self, train: TrainPolicy, forecast: bool, explain: bool, weather: pd.DataFrame | None) -> PipelineResult:
        names = ["ingest"]
        if train == "always" or (train == "auto" and not self._model_store.exists()):
            names.append("train")
        if forecast:
            names.append("forecast")

        logger.info("Pipeline started: %s", " -> ".join(names))
        started = time.perf_counter()
        ingestion = self._step("ingest", self._ingestion.run)
        training = self._step("train", self._training.train) if "train" in names else None
        result = (
            self._step("forecast", lambda: self._forecasting.forecast(explain=explain, weather=weather))
            if forecast else None
        )
        logger.info("Pipeline finished in %.1f s", time.perf_counter() - started)
        return PipelineResult(ingestion=ingestion, training=training, forecast=result)

    @staticmethod
    def _step(name: str, call: Callable[[], T]) -> T:
        started = time.perf_counter()
        try:
            result = call()
        except Exception:
            logger.error("Pipeline stopped: step '%s' failed", name)
            raise
        logger.info("Step '%s' finished in %.1f s", name, time.perf_counter() - started)
        return result
