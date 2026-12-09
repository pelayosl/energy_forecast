"""Robustness of the API against failing dependencies (step 1.4, course E2E II B2).

`AI_MOCK_MODE` provokes AI provider failures without network or keys, through the same path as production:
environment → `Settings` → `get_client` → `ForecastService`. `/forecast` must survive them (`mock-fallback`);
`/explain` must show them (502 / 504). Weather failures and bad origins are checked with the fake client.
"""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_forecast_service, get_query_service
from energy_forecast.config import Settings
from energy_forecast.domain.errors import ExternalServiceError, ExternalTimeoutError, OriginOutOfRangeError
from energy_forecast.domain.schema import HORIZON_HOURS, MIN_HISTORY_HOURS
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.ai_client import get_client
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.forecast import FALLBACK_PROVIDER, ForecastService
from energy_forecast.services.queries import ForecastQueryService
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import (
    FakeModelStore,
    FakeWeatherForecastClient,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
)

pytestmark = pytest.mark.usefixtures("restore_root_logger")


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


def _client(observations, predictions, store, weather) -> TestClient:
    """The app with its settings from the environment; only storage and Open-Meteo are fakes, the AI client is
    the one `get_client` picks from those settings, as `bootstrap` does."""
    app = create_app(Settings(_env_file=None))
    service = ForecastService(observations, weather, store, predictions, InMemoryPipelineRunRepository(),
                              ai_client=get_client(app.state.settings))
    app.dependency_overrides[get_forecast_service] = lambda: service
    app.dependency_overrides[get_query_service] = lambda: ForecastQueryService(observations, predictions, store)
    return TestClient(app)


@pytest.fixture
def make_client(monkeypatch, observations, predictions, store, weather):
    def make(mode: str | None, weather_client: FakeWeatherForecastClient | None = None) -> TestClient:
        monkeypatch.delenv("AI_PROVIDER", raising=False)
        if mode is None:
            monkeypatch.delenv("AI_MOCK_MODE", raising=False)
        else:
            monkeypatch.setenv("AI_MOCK_MODE", mode)
        return _client(observations, predictions, store, weather_client or weather)
    return make


# ---------------------------------------------------------------- AI provider failures (AI_MOCK_MODE)


@pytest.mark.parametrize(
    ("mode", "provider"),
    [(None, "mock"), ("ok", "mock"), ("down", FALLBACK_PROVIDER), ("timeout", FALLBACK_PROVIDER)],
    ids=["unset", "ok", "down", "timeout"],
)
def test_forecast_survives_the_ai_provider(make_client, mode, provider):
    response = make_client(mode).post("/forecast", json={})

    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == HORIZON_HOURS
    assert body["provider"] == provider
    assert body["explanation"]


@pytest.mark.parametrize(
    ("mode", "status_code", "code"),
    [("down", 502, "upstream_error"), ("timeout", 504, "upstream_timeout")],
)
def test_explain_shows_the_ai_failure_with_one_env_var(make_client, capsys, mode, status_code, code):
    client = make_client(mode)
    stored = client.post("/forecast", json={}).json()  # falls back to the mock text

    response = client.post("/explain")

    assert response.status_code == status_code
    error = response.json()["error"]
    assert error["code"] == code
    assert "AI_MOCK_MODE" not in error["message"]  # 5xx: fixed text for the client…
    # …and the cause in the API log (stdout), findable by the request_id the client got
    log_lines = capsys.readouterr().out.splitlines()
    assert any(f"request_id={error['request_id']}" in line and f"AI_MOCK_MODE={mode}" in line for line in log_lines)
    assert client.get("/forecast/latest").json()["explanation"] == stored["explanation"]


def test_explain_works_again_when_the_provider_recovers(make_client):
    make_client("down").post("/forecast", json={})

    response = make_client("ok").post("/explain")

    assert response.status_code == 200
    assert response.json()["provider"] == "mock"


# ---------------------------------------------------------------- weather and history


@pytest.mark.parametrize(
    ("error", "status_code", "code"),
    [
        (ExternalServiceError("Open-Meteo answered 503"), 502, "upstream_error"),
        (ExternalTimeoutError("Open-Meteo did not answer within 10 s"), 504, "upstream_timeout"),
        (OriginOutOfRangeError("Open-Meteo only serves …"), 422, "origin_out_of_range"),
    ],
    ids=["down", "timeout", "origin-out-of-range"],
)
@pytest.mark.usefixtures("no_weather_fallback")  # step 6.0b: these errors only reach the client without it
def test_forecast_weather_failures(make_client, predictions, error, status_code, code):
    response = make_client(None, FakeWeatherForecastClient(error=error)).post("/forecast", json={})

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert predictions.saved == []


def test_origin_out_of_range_tells_the_client_what_to_fix(make_client):
    message = "Open-Meteo only serves weather forecasts for target hours from 2026-08-13T00:00Z to 2026-11-27T23:00Z"
    weather = FakeWeatherForecastClient(error=OriginOutOfRangeError(message))

    response = make_client(None, weather).post("/forecast", json={})

    assert response.json()["error"]["message"] == message  # a 4xx keeps the domain message


def test_insufficient_history_is_422_without_calling_open_meteo(make_client, weather):
    too_early = (FORECAST_ORIGIN - timedelta(hours=MIN_HISTORY_HOURS)).isoformat()

    response = make_client(None).post("/forecast", json={"origin": too_early})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "insufficient_history"
    assert weather.origins == []
