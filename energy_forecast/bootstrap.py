"""Composition root: the only place where concrete implementations are chosen from `Settings`.

CLIs and the API request their services from here, so no other layer knows concrete infrastructure classes.
"""

from typing import Any

from sqlalchemy.engine import Engine

from energy_forecast.config import Settings
from energy_forecast.infrastructure.ai_client import AIClient, get_client
from energy_forecast.infrastructure.ai_status import AIStatusRecorder, RecordingAIClient
from energy_forecast.infrastructure.dataset_source import CsvDatasetSource
from energy_forecast.infrastructure.db import create_db_engine, init_schema
from energy_forecast.infrastructure.model_store import JoblibModelStore
from energy_forecast.infrastructure.repositories import (
    SqlObservationRepository,
    SqlPipelineRunRepository,
    SqlPredictionRepository,
    SqlRejectedObservationRepository,
)
from energy_forecast.infrastructure.weather_client import OpenMeteoForecastClient
from energy_forecast.logging_config import get_logger
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.health import HealthService
from energy_forecast.services.ingestion import IngestionService
from energy_forecast.services.monitoring import MonitoringService
from energy_forecast.services.pipeline import PipelineService
from energy_forecast.services.queries import ForecastQueryService
from energy_forecast.services.training import TrainingService

logger = get_logger("bootstrap")

METRICS_FILE_NAME = "metrics.json"


def _database(settings: Settings) -> Engine:
    """Engine for `DATABASE_URL`, with the schema created if needed."""
    engine = create_db_engine(settings.database_url)
    init_schema(engine)
    return engine


def build_ingestion_service(settings: Settings) -> IngestionService:
    """`CsvDatasetSource(settings.dataset_path)` + SQL repositories (with the quarantine of rejected rows)."""
    engine = _database(settings)
    return IngestionService(
        source=CsvDatasetSource(settings.dataset_path),
        observations=SqlObservationRepository(engine),
        runs=SqlPipelineRunRepository(engine),
        rejected=SqlRejectedObservationRepository(engine),
    )


def _model_store(settings: Settings) -> JoblibModelStore:
    return JoblibModelStore(settings.model_path, settings.reports_dir / METRICS_FILE_NAME)


def build_training_service(settings: Settings) -> TrainingService:
    """SQL repositories + `JoblibModelStore(settings.model_path, settings.reports_dir / "metrics.json")`."""
    engine = _database(settings)
    return TrainingService(
        observations=SqlObservationRepository(engine),
        model_store=_model_store(settings),
        runs=SqlPipelineRunRepository(engine),
    )


def _ai_client(settings: Settings, ai_status: AIStatusRecorder | None) -> AIClient:
    client = get_client(settings)
    return client if ai_status is None else RecordingAIClient(client, ai_status)


def build_weather_client() -> OpenMeteoForecastClient:
    """Open-Meteo's forecast, for `forecast_from_here` (step 6.0c), which has no settings nor database."""
    return OpenMeteoForecastClient()


def build_forecast_service(settings: Settings, ai_status: AIStatusRecorder | None = None) -> ForecastService:
    """SQL repositories + `OpenMeteoForecastClient` + `JoblibModelStore` + `get_client(settings)`; with
    `ai_status` (the API), every AI call outcome is recorded there for `/health`."""
    engine = _database(settings)
    return ForecastService(
        observations=SqlObservationRepository(engine),
        weather=OpenMeteoForecastClient(),
        model_store=_model_store(settings),
        predictions=SqlPredictionRepository(engine),
        runs=SqlPipelineRunRepository(engine),
        ai_client=_ai_client(settings, ai_status),
    )


def build_pipeline_service(settings: Settings, ai_status: AIStatusRecorder | None = None) -> PipelineService:
    """The three step services (as `build_ingestion_service`, `build_training_service` and `build_forecast_service`
    build them, over one engine) + the `JoblibModelStore` for the "is there a model?" check."""
    engine = _database(settings)
    observations = SqlObservationRepository(engine)
    runs = SqlPipelineRunRepository(engine)
    model_store = _model_store(settings)
    return PipelineService(
        ingestion=IngestionService(
            CsvDatasetSource(settings.dataset_path), observations, runs, SqlRejectedObservationRepository(engine)
        ),
        training=TrainingService(observations, model_store, runs),
        forecasting=ForecastService(
            observations=observations,
            weather=OpenMeteoForecastClient(),
            model_store=model_store,
            predictions=SqlPredictionRepository(engine),
            runs=runs,
            ai_client=_ai_client(settings, ai_status),
        ),
        model_store=model_store,
    )


def build_query_service(settings: Settings) -> ForecastQueryService:
    """SQL repositories + `JoblibModelStore`: read-only, no external clients."""
    engine = _database(settings)
    return ForecastQueryService(
        observations=SqlObservationRepository(engine),
        predictions=SqlPredictionRepository(engine),
        model_store=_model_store(settings),
    )


def build_monitoring_service(settings: Settings) -> MonitoringService:
    """SQL repositories + `JoblibModelStore` (only for the test MAE reference): no external clients."""
    engine = _database(settings)
    return MonitoringService(
        observations=SqlObservationRepository(engine),
        predictions=SqlPredictionRepository(engine),
        model_store=_model_store(settings),
        runs=SqlPipelineRunRepository(engine),
        rejected=SqlRejectedObservationRepository(engine),
    )


def build_ai_status() -> AIStatusRecorder:
    """The API's record of its last AI call: shared by the AI client (writes) and `/health` (reads)."""
    return AIStatusRecorder()


class _Unavailable:
    """Stands in for a repository whose database could not even be set up: every call raises that error, which
    the health check reports as `degraded` (so `/health` still answers 200)."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def __getattr__(self, name: str) -> Any:
        def fail(*args: Any, **kwargs: Any) -> Any:
            raise self._error
        return fail


def build_health_service(settings: Settings, ai_status: AIStatusRecorder) -> HealthService:
    """SQL repositories over a **read-only** engine + `JoblibModelStore` + the API's `AIStatusRecorder`, and a
    `MonitoringService` over the same objects for the drift check.

    `/health` never changes the database: it creates neither the SQLite file nor the schema, so a database that
    does not exist yet, or a bad `DATABASE_URL`, is reported as a degraded check instead of an error.
    """
    try:
        engine = create_db_engine(settings.database_url, read_only=True)
        observations: Any = SqlObservationRepository(engine)
        predictions: Any = SqlPredictionRepository(engine)
        runs: Any = SqlPipelineRunRepository(engine)
        rejected: Any = SqlRejectedObservationRepository(engine)
    except Exception as exc:
        logger.exception("Database engine for /health could not be created")
        observations = predictions = runs = rejected = _Unavailable(exc)
    model_store = _model_store(settings)
    return HealthService(
        observations=observations,
        model_store=model_store,
        runs=runs,
        ai_status=ai_status,
        ai_provider=settings.ai_provider,
        monitoring=MonitoringService(observations, predictions, model_store, runs, rejected),  # the drift check
    )
