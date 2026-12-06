"""Contract tests of `dashboard/api_client.py`, the dashboard's only data source.

`TestClient` is an `httpx.Client`, so most tests run the client against the real app (with the in-memory fakes
of `tests/fakes.py`): if a route or schema changes, these tests break. `httpx.MockTransport` covers what the app
cannot produce: bodies that are not the error contract, timeouts and refused connections.
"""

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from dashboard.api_client import (
    DEFAULT_API_URL,
    USER_AGENT,
    ApiClient,
    ApiClientError,
    ApiError,
    ApiUnavailableError,
)
from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import (
    get_forecast_service,
    get_health_service,
    get_monitoring_service,
    get_query_service,
)
from energy_forecast.api.schemas import ExplainResponse, HealthResponse
from energy_forecast.config import Settings
from energy_forecast.domain.models import Forecast, History, LiveMetrics, PipelineStatus, TrainingResult
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.ai_status import AIStatusRecorder
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.health import HealthService
from energy_forecast.services.monitoring import MonitoringService
from energy_forecast.services.queries import ForecastQueryService
from tests.api.test_queries_api import TRAINING_RESULT
from tests.conftest import FORECAST_ORIGIN
from tests.fakes import (
    FakeAIClient,
    FakeModelStore,
    FakeWeatherForecastClient,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
)

pytestmark = [
    pytest.mark.usefixtures("restore_root_logger"),
    # `TestClient` ignores per-request timeouts and warns; the timeouts are tested with a `MockTransport`
    pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument with the TestClient"),
]

LAST_OBSERVATION = FORECAST_ORIGIN.to_pydatetime()


def _app(observations, store, weather):
    """The real app with every service built over the same in-memory repositories."""
    predictions, runs, ai_status = InMemoryPredictionRepository(), InMemoryPipelineRunRepository(), AIStatusRecorder()
    forecast = ForecastService(observations, weather, store, predictions, runs, ai_client=FakeAIClient("Explained."))
    monitoring = MonitoringService(observations, predictions, store, runs)
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_forecast_service] = lambda: forecast
    app.dependency_overrides[get_query_service] = lambda: ForecastQueryService(observations, predictions, store)
    app.dependency_overrides[get_monitoring_service] = lambda: monitoring
    app.dependency_overrides[get_health_service] = lambda: HealthService(
        observations, store, runs, ai_status, ai_provider="mock", monitoring=monitoring
    )
    return app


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
    return TestClient(_app(observations, store, weather))


@pytest.fixture
def client(http) -> ApiClient:
    return ApiClient(http)


def _mock_client(handler) -> ApiClient:
    return ApiClient(httpx.Client(transport=httpx.MockTransport(handler), base_url=DEFAULT_API_URL))


# --- Every endpoint, against the real app ------------------------------------------------------------------------


def test_health(client):
    health = client.health()

    assert isinstance(health, HealthResponse)
    assert health.status in {"ok", "degraded"}
    assert set(health.checks.model_dump()) == {"model", "database", "last_pipeline_run", "ai_provider", "drift"}


def test_latest_forecast_is_none_before_any_forecast(client):
    assert client.latest_forecast() is None


def test_forecast_then_latest_and_explain(client):
    created = client.forecast()

    assert isinstance(created, Forecast)
    assert created.origin == LAST_OBSERVATION
    assert created.explanation == "Explained."
    assert client.latest_forecast() == created

    explained = client.explain()
    assert isinstance(explained, ExplainResponse)
    assert explained.origin == created.origin
    assert explained.explanation == "Explained."


def test_forecast_sends_origin_and_explain(client):
    origin = LAST_OBSERVATION - timedelta(hours=24)

    created = client.forecast(origin=origin, explain=False)

    assert created.origin == origin
    assert created.explanation is None


def test_history_sends_the_window(client):
    start = LAST_OBSERVATION - timedelta(days=2)

    history = client.history(start=start, end=LAST_OBSERVATION)

    assert isinstance(history, History)
    assert history.start == start
    assert history.end == LAST_OBSERVATION
    assert len(history.hours) == 49


def test_metrics_with_nothing_verified(client):
    metrics = client.metrics(days=3)

    assert isinstance(metrics, LiveMetrics)
    assert metrics.verified_hours == 0


def test_model(client):
    assert client.model() == TRAINING_RESULT
    assert isinstance(client.model(), TrainingResult)


def test_pipeline_status_after_a_forecast(client):
    client.forecast(explain=False)

    status = client.pipeline_status(kind="forecast", limit=5)

    assert isinstance(status, PipelineStatus)
    assert [run.kind for run in status.runs] == ["forecast"]
    assert status.last["forecast"].status == "ok"


# --- Errors from the real app ------------------------------------------------------------------------------------


def test_api_error_carries_code_message_and_request_id(client):
    with pytest.raises(ApiError) as excinfo:
        client.metrics(days=0)

    error = excinfo.value
    assert error.status_code == 422
    assert error.code == "validation_error"
    assert "days" in error.message
    assert len(error.request_id) == 32  # the id the client sent, echoed by the API


def test_explain_without_a_stored_forecast_is_404(client):
    with pytest.raises(ApiError) as excinfo:
        client.explain()

    assert excinfo.value.status_code == 404
    assert excinfo.value.code == "not_found"


def test_model_without_a_trained_model_is_503(observations, weather):
    client = ApiClient(TestClient(_app(observations, FakeModelStore(), weather)))

    with pytest.raises(ApiError) as excinfo:
        client.model()

    assert excinfo.value.status_code == 503


def test_each_request_sends_a_new_request_id_and_the_dashboard_user_agent():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "none",
                                                   "request_id": request.headers["X-Request-ID"]}})

    client = _mock_client(handler)
    client.latest_forecast()
    client.latest_forecast()

    assert [request.headers["User-Agent"] for request in seen] == [USER_AGENT] * 2
    assert seen[0].headers["X-Request-ID"] != seen[1].headers["X-Request-ID"]


def test_the_access_log_shows_the_dashboard_request_id(http, caplog):
    caplog.set_level("INFO", logger="energy_forecast.api")
    with pytest.raises(ApiError) as excinfo:
        ApiClient(http).explain()

    assert f"request_id={excinfo.value.request_id}" in caplog.text


# --- What the app cannot produce ---------------------------------------------------------------------------------


def test_an_error_body_that_is_not_the_contract_keeps_status_and_text():
    client = _mock_client(lambda request: httpx.Response(502, text="Bad Gateway from the proxy"))

    with pytest.raises(ApiError) as excinfo:
        client.health()

    error = excinfo.value
    assert error.status_code == 502
    assert error.code == "http_502"
    assert error.message == "Bad Gateway from the proxy"
    assert error.request_id  # the one the client sent


def test_a_404_that_is_not_the_api_is_an_error_not_an_empty_state():
    """A wrong `API_URL` (another service, a path prefix) must not look like "no forecast yet"."""
    client = _mock_client(lambda request: httpx.Response(404, text="<html>Not Found</html>"))

    with pytest.raises(ApiError) as excinfo:
        client.latest_forecast()

    assert excinfo.value.code == "http_404"


def test_a_redirect_is_an_error_that_names_the_target():
    """e.g. `http://` on Render, which redirects to `https://`: fix `API_URL` instead of parsing the redirect."""
    client = _mock_client(lambda request: httpx.Response(
        301, headers={"Location": "https://api.example.com/health"}))

    with pytest.raises(ApiError) as excinfo:
        client.health()

    assert excinfo.value.code == "redirect"
    assert "https://api.example.com/health" in excinfo.value.message


def test_a_2xx_body_that_does_not_match_the_schema_is_an_api_error():
    client = _mock_client(lambda request: httpx.Response(200, json={"status": "ok"}))

    with pytest.raises(ApiError) as excinfo:
        client.health()

    assert excinfo.value.code == "invalid_response"


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"),
                                   httpx.DecodingError("bad gzip")])
def test_network_failures_are_api_unavailable(error):
    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    with pytest.raises(ApiUnavailableError) as excinfo:
        _mock_client(handler).health()

    assert isinstance(excinfo.value, ApiClientError)
    assert excinfo.value.request_id
    assert DEFAULT_API_URL in excinfo.value.message


@pytest.mark.parametrize("call", [
    lambda client: client.forecast(origin=datetime(2026, 10, 8, 12)),
    lambda client: client.explain(origin=datetime(2026, 10, 8, 12)),
    lambda client: client.history(start=datetime(2026, 10, 1)),
    lambda client: client.history(end=datetime(2026, 10, 8)),
])
def test_naive_datetimes_are_rejected_before_any_request(call):
    """The API reads a naive datetime as UTC; the dashboard works in local time, so it must say which."""
    client = _mock_client(lambda request: pytest.fail("no request expected"))

    with pytest.raises(ValueError, match="timezone"):
        call(client)


def test_long_calls_get_a_longer_timeout_than_reads():
    timeouts = {}

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts[request.url.path] = request.extensions["timeout"]["read"]
        return httpx.Response(503, json={"error": {"code": "x", "message": "y", "request_id": "z"}})

    client = _mock_client(handler)
    for call in (client.health, client.forecast, client.explain):
        with pytest.raises(ApiError):
            call()

    assert timeouts["/forecast"] == timeouts["/explain"] > timeouts["/health"]


# --- Configuration -----------------------------------------------------------------------------------------------


def test_from_env_reads_api_url(monkeypatch):
    monkeypatch.setenv("API_URL", "https://api.example.com/")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=_health_json())

    ApiClient.from_env(transport=httpx.MockTransport(handler)).health()

    assert str(seen[0].url) == "https://api.example.com/health"


def test_from_env_defaults_to_localhost(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)

    assert ApiClient.from_env().base_url == DEFAULT_API_URL


def test_from_env_with_an_empty_api_url_uses_the_default(monkeypatch):
    monkeypatch.setenv("API_URL", "")

    assert ApiClient.from_env().base_url == DEFAULT_API_URL


def test_from_env_rejects_a_url_without_scheme(monkeypatch):
    monkeypatch.setenv("API_URL", "localhost:8000")

    with pytest.raises(ValueError, match="API_URL"):
        ApiClient.from_env()


def _health_json() -> str:
    check = {"status": "ok", "detail": "fine"}
    return json.dumps({"status": "ok", "version": "0.1.0", "ts": datetime.now(timezone.utc).isoformat(),
                       "checks": {name: check for name in ("model", "database", "last_pipeline_run",
                                                           "ai_provider", "drift")}})
