"""Contract tests of `POST /explain` (ARCHITECTURE §4.2).

Unlike `/forecast`, `/explain` never falls back to the mock: a provider failure must be visible (502 / 504), so
the controlled-failure demo shows it. The stored explanation is only replaced when the new one succeeds.
"""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_forecast_service, get_query_service
from energy_forecast.config import Settings
from energy_forecast.domain.errors import ExternalServiceError, ExternalTimeoutError
from energy_forecast.domain.models import Forecast
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.queries import ForecastQueryService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import (
    FakeAIClient,
    FakeModelStore,
    FakeWeatherForecastClient,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
)

pytestmark = pytest.mark.usefixtures("restore_root_logger")

LAST_OBSERVATION = FORECAST_ORIGIN.to_pydatetime()


class _FailingAIClient:
    name = "nvidia"
    model = "fake/model"

    def __init__(self, error: Exception) -> None:
        self._error = error

    def explain(self, summary):
        raise self._error


@pytest.fixture
def observations(hourly_observations) -> InMemoryObservationRepository:
    repository = InMemoryObservationRepository()
    repository.upsert(validate_observations(hourly_observations)[0])
    return repository


@pytest.fixture
def predictions() -> InMemoryPredictionRepository:
    return InMemoryPredictionRepository()


@pytest.fixture
def store(small_trained_model) -> FakeModelStore:
    return FakeModelStore(StoredModel(model=small_trained_model, version="hgb-test-v1", metrics={}))


@pytest.fixture
def weather(weather_forecast_24h) -> FakeWeatherForecastClient:
    return FakeWeatherForecastClient(weather_forecast_24h)


def _client(observations, predictions, store, weather, ai_client) -> TestClient:
    app = create_app(Settings(_env_file=None))
    forecast_service = ForecastService(
        observations, weather, store, predictions, InMemoryPipelineRunRepository(), ai_client=ai_client
    )
    app.dependency_overrides[get_forecast_service] = lambda: forecast_service
    app.dependency_overrides[get_query_service] = lambda: ForecastQueryService(observations, predictions, store)
    return TestClient(app)


@pytest.fixture
def client(observations, predictions, store, weather) -> TestClient:
    return _client(observations, predictions, store, weather, FakeAIClient("New explanation."))


def test_explain_the_latest_forecast(client):
    client.post("/forecast", json={"explain": False})

    response = client.post("/explain")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "origin": LAST_OBSERVATION.isoformat().replace("+00:00", "Z"),
        "explanation": "New explanation.",
        "provider": "nvidia",
        "ai_model": "fake/model",
    }
    assert client.get("/forecast/latest").json()["explanation"] == "New explanation."


def test_explain_a_given_origin(client):
    earlier = LAST_OBSERVATION - timedelta(hours=24)
    client.post("/forecast", json={"origin": earlier.isoformat(), "explain": False})
    client.post("/forecast", json={"explain": False})

    response = client.post("/explain", json={"origin": earlier.isoformat()})

    assert response.status_code == 200
    assert response.json()["origin"].startswith(earlier.strftime("%Y-%m-%dT%H"))
    assert client.get("/forecast/latest").json()["explanation"] is None  # the newer one was not touched


def test_explain_without_a_stored_forecast_is_404(client):
    response = client.post("/explain", json={})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "forecast_not_found"


@pytest.mark.parametrize(
    "payload",
    [{"origin": "2025-01-08T10:30:00Z"}, {"origin": "3000-01-01T00:00:00Z"}, {"forecast": {"origin": "x"}}],
)
def test_invalid_explain_request_is_422(client, payload):
    response = client.post("/explain", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


@pytest.mark.parametrize(
    ("error", "status_code", "code"),
    [
        (ExternalServiceError("NVIDIA API request failed (HTTP 401)"), 502, "upstream_error"),
        (ExternalTimeoutError("NVIDIA API did not answer in 30 s"), 504, "upstream_timeout"),
    ],
)
def test_provider_failure_is_visible_and_keeps_the_stored_text(
    observations, predictions, store, weather, error, status_code, code
):
    _client(observations, predictions, store, weather, FakeAIClient("Old explanation.")).post("/forecast", json={})
    failing = _client(observations, predictions, store, weather, _FailingAIClient(error))

    response = failing.post("/explain")

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert failing.get("/forecast/latest").json()["explanation"] == "Old explanation."


def test_openapi_documents_explain(client):
    responses = client.get("/openapi.json").json()["paths"]["/explain"]["post"]["responses"]

    assert {"200", "404", "409", "422", "500", "502", "504"} <= set(responses)


def test_a_forecast_stored_without_a_summary_is_409(client, predictions):
    stored = client.post("/forecast", json={"explain": False}).json()
    predictions.save(Forecast.model_validate(stored))  # like a run saved before summaries were stored

    response = client.post("/explain")

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "summary_not_stored"
    assert "POST /forecast" in error["message"]


def test_explain_does_not_need_open_meteo(observations, predictions, store, weather):
    _client(observations, predictions, store, weather, FakeAIClient()).post("/forecast", json={"explain": False})
    no_weather = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 500"))

    response = _client(observations, predictions, store, no_weather, FakeAIClient("Text.")).post("/explain")

    assert response.status_code == 200
    assert no_weather.origins == []
