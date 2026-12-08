"""The real app over in-memory fakes, and API clients for it, shared by the dashboard tests."""

import httpx
import pytest
from fastapi.testclient import TestClient

from dashboard.api_client import DEFAULT_API_URL, ApiClient
from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import (
    get_forecast_service,
    get_health_service,
    get_monitoring_service,
    get_query_service,
)
from energy_forecast.config import Settings
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.ai_status import AIStatusRecorder, RecordingAIClient
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.health import HealthService
from energy_forecast.services.monitoring import MonitoringService
from energy_forecast.services.queries import ForecastQueryService
from tests.api.test_queries_api import TRAINING_RESULT
from tests.fakes import (
    FakeAIClient,
    FakeModelStore,
    FakeWeatherForecastClient,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
    InMemoryRejectedObservationRepository,
)


def build_app(observations, store, weather, ai_client=None):
    """The real app with every service built over the same in-memory repositories."""
    predictions, runs, ai_status = InMemoryPredictionRepository(), InMemoryPipelineRunRepository(), AIStatusRecorder()
    # Wrapped as in `bootstrap`, so `/health` sees the outcome of each AI call
    ai_client = RecordingAIClient(ai_client or FakeAIClient("Explained."), ai_status)
    forecast = ForecastService(observations, weather, store, predictions, runs, ai_client=ai_client)
    monitoring = MonitoringService(observations, predictions, store, runs, InMemoryRejectedObservationRepository())
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_forecast_service] = lambda: forecast
    app.dependency_overrides[get_query_service] = lambda: ForecastQueryService(observations, predictions, store)
    app.dependency_overrides[get_monitoring_service] = lambda: monitoring
    app.dependency_overrides[get_health_service] = lambda: HealthService(
        observations, store, runs, ai_status, ai_provider="mock", monitoring=monitoring
    )
    return app


def mock_client(handler) -> ApiClient:
    return ApiClient(httpx.Client(transport=httpx.MockTransport(handler), base_url=DEFAULT_API_URL))


@pytest.fixture
def observations(hourly_observations) -> InMemoryObservationRepository:
    repository = InMemoryObservationRepository()
    repository.upsert(validate_observations(hourly_observations)[0])
    return repository


@pytest.fixture
def store(small_trained_model) -> FakeModelStore:
    metrics = TRAINING_RESULT.model_dump(mode="json")
    return FakeModelStore(StoredModel(model=small_trained_model, version="hgb-test-v1", metrics=metrics))


@pytest.fixture
def weather(weather_forecast_24h) -> FakeWeatherForecastClient:
    return FakeWeatherForecastClient(weather_forecast_24h)


@pytest.fixture
def http(observations, store, weather) -> TestClient:
    return TestClient(build_app(observations, store, weather))


@pytest.fixture
def client(http) -> ApiClient:
    return ApiClient(http)
