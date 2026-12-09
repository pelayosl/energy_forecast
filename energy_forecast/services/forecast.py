"""Use case: 24 h forecast with explanation. Used by the `forecast` CLI (Project II) and the API (Project III)."""

from datetime import datetime

import pandas as pd

from energy_forecast.domain.errors import (
    ExternalServiceError,
    ForecastNotFoundError,
    InsufficientHistoryError,
    SummaryNotStoredError,
)
from energy_forecast.domain.evaluation import best_model_test_mae
from energy_forecast.domain.features import build_inference_frame, check_history
from energy_forecast.domain.models import Forecast, ForecastSummary, WeatherSource
from energy_forecast.domain.predictor import predict_forecast
from energy_forecast.domain.provided_weather import weather_for_origin
from energy_forecast.domain.schema import MIN_HISTORY_HOURS
from energy_forecast.domain.summary import summarize_forecast
from energy_forecast.domain.weather_fallback import weather_from_last_week
from energy_forecast.infrastructure.ai_client import AIClient, MockClient
from energy_forecast.infrastructure.model_store import ModelStore
from energy_forecast.infrastructure.repositories import (
    ObservationRepository,
    PipelineRunRepository,
    PredictionRepository,
)
from energy_forecast.infrastructure.weather_client import WeatherForecastClient
from energy_forecast.logging_config import get_logger

logger = get_logger("forecast")

FALLBACK_PROVIDER = "mock-fallback"


class ForecastService:
    """Orchestrates history + weather forecast → features → model → summary → AI explanation → database."""

    def __init__(
        self,
        observations: ObservationRepository,
        weather: WeatherForecastClient,
        model_store: ModelStore,
        predictions: PredictionRepository,
        runs: PipelineRunRepository,
        ai_client: AIClient | None = None,
    ) -> None:
        self._observations = observations
        self._weather = weather
        self._model_store = model_store
        self._predictions = predictions
        self._runs = runs
        self._ai_client = ai_client if ai_client is not None else MockClient()

    def forecast(self, origin: datetime | None = None, explain: bool = True,
                 weather: pd.DataFrame | None = None) -> Forecast:
        """Predicts the 24 hours after `origin` (by default, the last hour with known demand), adds the AI
        explanation if `explain`, and saves the result once: predictions, explanation and the summary the
        explanation is written from, together, so `/forecast/latest` never shows a half-written run and `/explain`
        can write a new text later from the same figures. The summary is saved even without explanation.

        The run is recorded in `pipeline_runs`. On any error it is marked as `error` and the exception is
        re-raised: `ModelNotFoundError` (no trained model), `InsufficientHistoryError` (not enough history
        before `origin`, checked before the weather is requested), `OriginOutOfRangeError` (no weather forecast
        served for that origin), `ExternalServiceError` / `ExternalTimeoutError` (weather forecast unavailable and
        the observed weather of a week earlier incomplete), `ValueError` (invalid origin).
        If Open-Meteo fails, the forecast uses the observed weather of a week earlier (`weather_source="fallback"`).
        `weather` (step 6.0c: `time_utc` + `WEATHER_COLUMNS`, at least the 24 hours after the origin) replaces
        Open-Meteo, which is not called (`weather_source="provided"`); `ValidationError` if it misses an hour.
        A failure of the AI provider never fails the forecast: the mock explanation is used instead.
        """
        run_id = self._runs.start("forecast")
        try:
            forecast, summary = self._predict(origin, summary_required=explain, provided_weather=weather)
            if explain:  # then the summary exists (required above)
                forecast = self._explain_with_fallback(forecast, summary)
            # Saved after the explanation: an AI failure cannot lose the predictions (it falls back to the mock)
            self._predictions.save(forecast, summary)
        except Exception as exc:
            self._runs.finish(run_id, "error", error=f"{type(exc).__name__}: {exc}")
            logger.error("Forecast failed (run %s): %s", run_id, exc)
            raise

        self._runs.finish(run_id, "ok", rows=len(forecast.predictions))
        logger.info("Forecast finished (run %s): origin %s, model %s, explanation by %s",
                    run_id, forecast.origin.isoformat(), forecast.model_version, forecast.provider)
        return forecast

    def explain(self, origin: datetime | None = None) -> Forecast:
        """New explanation for an already stored forecast (by default, the latest), which replaces its stored one.

        It is written from the summary stored with the forecast, so no external service but the AI provider is
        called and the text describes the figures the model actually used. Unlike `forecast`, there is **no
        fallback to the mock**: an AI failure (`ExternalServiceError`, or `ExternalTimeoutError`) is raised and the
        stored explanation is kept. `ForecastNotFoundError` if there is no stored forecast for `origin`;
        `SummaryNotStoredError` if it was saved before summaries were stored.
        """
        saved = self._predictions.latest_run(origin)
        if saved is None:
            raise ForecastNotFoundError(
                "No forecast has been stored yet: run POST /forecast first" if origin is None
                else f"No stored forecast for origin {origin.isoformat()}"
            )
        if saved.summary is None:
            raise SummaryNotStoredError(
                f"The forecast for origin {saved.forecast.origin.isoformat()} was stored before summaries were saved: "
                "run POST /forecast again to explain it"
            )

        text = self._ai_client.explain(saved.summary)
        provider, ai_model = self._ai_client.name, self._ai_client.model
        self._predictions.save_explanation(saved.run_id, text, provider, ai_model)
        logger.info("Explanation replaced (forecast run %s, origin %s) by %s",
                    saved.run_id, saved.forecast.origin.isoformat(), provider)
        return saved.forecast.model_copy(update={"explanation": text, "provider": provider, "ai_model": ai_model})

    def _predict(self, origin: datetime | None, summary_required: bool,
                 provided_weather: pd.DataFrame | None = None) -> tuple[Forecast, ForecastSummary | None]:
        """The forecast and its summary. Without `summary_required` (no explanation asked for), a summary that
        cannot be built (e.g. no forecast temperature) is logged and left out instead of failing the forecast."""
        # The model first: it is local and cheap, so a missing model fails before calling Open-Meteo
        stored = self._model_store.load()
        if origin is None:
            origin = self._observations.latest_time()
            if origin is None:
                raise InsufficientHistoryError("There are no observations in the database: run `ingest` first")
        logger.info("Forecast started: origin %s, model %s", origin.isoformat(), stored.version)

        history = self._observations.last_hours(MIN_HISTORY_HOURS, until=origin)
        # Before Open-Meteo: missing history is the caller's 422, and must not hide behind a weather failure
        check_history(history, origin)
        if provided_weather is not None:
            weather_forecast, weather_source = weather_for_origin(provided_weather, origin), "provided"
        else:
            weather_forecast, weather_source = self._weather_for(history, origin)
        features = build_inference_frame(history, weather_forecast, origin)
        forecast = predict_forecast(stored.model, features, origin, stored.version)
        forecast = forecast.model_copy(update={"weather_source": weather_source})
        # The figures the explanation will quote, from the same history, weather and model as the prediction
        try:
            summary = summarize_forecast(forecast, history, weather_forecast, best_model_test_mae(stored.metrics))
            summary = summary.model_copy(update={"weather_source": weather_source})
        except ValueError as exc:
            if summary_required:
                raise
            logger.warning("Forecast for %s saved without summary (it cannot be explained later): %s",
                           origin.isoformat(), exc)
            summary = None
        return forecast, summary

    def _weather_for(self, history: pd.DataFrame, origin: datetime) -> tuple[pd.DataFrame, WeatherSource]:
        """Open-Meteo's forecast; if Open-Meteo fails (quota, outage, timeout), the observed weather of a week
        earlier. An origin Open-Meteo does not serve is the caller's error, so it is raised, not hidden. If the
        week-earlier weather is incomplete too, Open-Meteo's error is raised."""
        try:
            return self._weather.next_hours(origin), "open-meteo"
        except ExternalServiceError as exc:  # `OriginOutOfRangeError` is a `ValidationError`: not caught
            try:
                weather = weather_from_last_week(history, origin)
            except ValueError as fallback_error:
                logger.error("Open-Meteo failed and there is no fallback weather: %s", fallback_error)
                raise exc from None
            logger.warning("Open-Meteo failed (%s): forecasting %s with the observed weather of a week earlier",
                           exc, origin.isoformat())
            return weather, "fallback"

    def _explain_with_fallback(self, forecast: Forecast, summary: ForecastSummary) -> Forecast:
        """Adds `explanation`, `provider` and `ai_model`; if the AI provider fails, uses the mock (§13)."""
        try:
            text = self._ai_client.explain(summary)
            provider, ai_model = self._ai_client.name, self._ai_client.model
        except ExternalServiceError as exc:
            logger.warning("AI provider '%s' failed, using the mock explanation: %s", self._ai_client.name, exc)
            text = MockClient().explain(summary)
            provider, ai_model = FALLBACK_PROVIDER, None
        return forecast.model_copy(update={"explanation": text, "provider": provider, "ai_model": ai_model})
