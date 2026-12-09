"""Tests for `scripts/smoke_test.py` (step 5.3).

The script only uses the standard library and is not part of the package, so it is loaded from its path. Its HTTP
layer is a `fetch` function: here it is backed by a `TestClient` over the real app (with in-memory fakes, as in the
dashboard tests), or by canned responses for the contract and wake-up cases.
"""

import http.client
import http.server
import importlib.util
import threading
import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from energy_forecast.domain.errors import ExternalServiceError
from energy_forecast.config import PROJECT_DIR
from tests.dashboard.conftest import build_app
from tests.fakes import FakeModelStore, FakeWeatherForecastClient

SCRIPT = PROJECT_DIR / "scripts" / "smoke_test.py"
_spec = importlib.util.spec_from_file_location("smoke_test", SCRIPT)
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

pytestmark = pytest.mark.usefixtures("restore_root_logger")

ORIGIN = datetime(2026, 12, 8, 15, tzinfo=timezone.utc)


def app_fetch(http: TestClient):
    """`fetch` over the real app: same status, headers and body bytes as over the network."""
    def fetch(method: str, path: str, body: dict | None, timeout: float):
        response = http.request(method, path, json=body)
        return smoke.make_response(response.status_code, response.headers, response.content)
    return fetch


def canned(responses: dict):
    """`fetch` that answers each (method, path) with a fixed status and JSON body."""
    def fetch(method: str, path: str, body: dict | None, timeout: float):
        status, payload = responses[(method, path)]
        return smoke.make_response(status, {"X-Request-ID": f"rid-{path}"}, json.dumps(payload).encode())
    return fetch


def forecast_body(hours: int = 24) -> dict:
    return {
        "origin": ORIGIN.isoformat(),
        "predictions": [{"time_utc": (ORIGIN + timedelta(hours=h)).isoformat(), "predicted_mw": 28_000.0}
                        for h in range(1, hours + 1)],
        "model_version": "hgb-test-v1",
        "provider": "mock",
    }


HEALTH_OK = {"status": "ok", "version": "0.1.0", "checks": {"model": {"status": "ok", "detail": "loaded"},
                                                            "database": {"status": "ok", "detail": "ok"}}}
METRICS_OK = {"days": 7, "verified_hours": 0, "test_mae_mw": 635.0, "drift": None}


def run(fetch, capsys, **kwargs) -> tuple[int, str]:
    code = smoke.run(fetch, sleep=lambda seconds: None, **kwargs)
    return code, capsys.readouterr().out


# ---------------------------------------------------------------- against the real app


@pytest.fixture
def healthy_app(hourly_observations, small_trained_model, weather_forecast_24h):
    from energy_forecast.domain.validator import validate_observations
    from energy_forecast.infrastructure.model_store import StoredModel
    from tests.api.test_queries_api import TRAINING_RESULT
    from tests.fakes import InMemoryObservationRepository

    observations = InMemoryObservationRepository()
    observations.upsert(validate_observations(hourly_observations)[0])
    store = FakeModelStore(StoredModel(model=small_trained_model, version="hgb-test-v1",
                                       metrics=TRAINING_RESULT.model_dump(mode="json")))
    return observations, store, FakeWeatherForecastClient(weather_forecast_24h)


def test_a_healthy_api_passes_and_reports_other_degraded_checks_as_warnings(healthy_app, capsys):
    # Arrange: no pipeline run recorded, so `last_pipeline_run` is degraded (not a deploy failure)
    http = TestClient(build_app(*healthy_app))

    # Act
    code, out = run(app_fetch(http), capsys)

    # Assert
    assert code == 0
    assert "PASS health" in out and "PASS forecast" in out and "PASS metrics" in out
    assert "WARN last_pipeline_run" in out
    assert "request_id" in out  # every line can be found in the API log


def test_an_api_without_a_model_fails_with_the_error_body(healthy_app, capsys):
    # Arrange
    observations, _, weather = healthy_app
    http = TestClient(build_app(observations, FakeModelStore(), weather))

    # Act
    code, out = run(app_fetch(http), capsys)

    # Assert: health says why, and the forecast shows the API's error code and request id
    assert code == 1
    assert "FAIL health" in out and "model" in out
    assert "FAIL forecast" in out and "model_unavailable" in out and "request_id" in out


def test_a_failing_weather_service_fails_the_forecast_check(healthy_app, capsys):
    # Arrange
    observations, store, _ = healthy_app
    weather = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo is down"))
    http = TestClient(build_app(observations, store, weather))

    # Act
    code, out = run(app_fetch(http), capsys)

    # Assert
    assert code == 1
    assert "PASS health" in out
    assert "FAIL forecast" in out and "HTTP 502" in out


# ---------------------------------------------------------------- contracts (canned responses)


@pytest.mark.parametrize(
    ("broken", "reason"),
    [
        (forecast_body(hours=23), "24 predictions"),
        ({**forecast_body(), "model_version": ""}, "model_version"),
        ({**forecast_body(), "predictions": forecast_body()["predictions"][::-1]}, "consecutive"),
        ({**forecast_body(), "predictions": [{**p, "predicted_mw": -1.0} for p in forecast_body()["predictions"]]},
         "predicted_mw"),
    ],
)
def test_a_forecast_that_breaks_the_contract_fails(broken, reason, capsys):
    # Arrange
    fetch = canned({("GET", "/health"): (200, HEALTH_OK), ("POST", "/forecast"): (200, broken),
                    ("GET", "/metrics"): (200, METRICS_OK)})

    # Act
    code, out = run(fetch, capsys)

    # Assert
    assert code == 1
    assert "FAIL forecast" in out and reason in out


def test_metrics_without_the_model_test_error_fail(capsys):
    # Arrange
    fetch = canned({("GET", "/health"): (200, HEALTH_OK), ("POST", "/forecast"): (200, forecast_body()),
                    ("GET", "/metrics"): (200, {**METRICS_OK, "test_mae_mw": None})})

    # Act
    code, out = run(fetch, capsys)

    # Assert
    assert code == 1
    assert "PASS forecast" in out and "FAIL metrics" in out and "test_mae_mw" in out


# ---------------------------------------------------------------- waking a sleeping instance


def test_wake_retries_until_health_answers(capsys):
    # Arrange: a cold start answers 502 twice, then 200
    answers = iter([(502, {}), (502, {}), (200, HEALTH_OK)])
    responses = {("POST", "/forecast"): (200, forecast_body()), ("GET", "/metrics"): (200, METRICS_OK)}

    def fetch(method, path, body, timeout):
        if path == "/health":
            status, payload = next(answers)
            return smoke.make_response(status, {}, json.dumps(payload).encode())
        return canned(responses)(method, path, body, timeout)

    # Act
    code, out = run(fetch, capsys)

    # Assert
    assert code == 0
    assert "PASS wake" in out


def test_wake_gives_up_after_its_timeout_and_runs_nothing_else(capsys):
    # Arrange: the instance never answers; the clock advances 10 s per attempt
    now = [0.0]
    calls = []

    def fetch(method, path, body, timeout):
        calls.append(path)
        now[0] += 10
        raise ConnectionError("connection refused")

    # Act
    code, out = run(fetch, capsys, wake_timeout=30, clock=lambda: now[0])

    # Assert
    assert code == 1
    assert "FAIL wake" in out and "connection refused" in out
    assert set(calls) == {"/health"}


# ---------------------------------------------------------------- command line


@pytest.mark.parametrize("argv", [[], ["not-a-url"], ["ftp://example.com"]])
def test_bad_usage_exits_2(argv):
    with pytest.raises(SystemExit) as exit_info:
        smoke.main(argv)
    assert exit_info.value.code == 2


def test_a_boolean_test_mae_fails(capsys):
    # Arrange: `bool` is an `int` subclass, so `true` must be rejected explicitly
    fetch = canned({("GET", "/health"): (200, HEALTH_OK), ("POST", "/forecast"): (200, forecast_body()),
                    ("GET", "/metrics"): (200, {**METRICS_OK, "test_mae_mw": True})})

    # Act
    code, out = run(fetch, capsys)

    # Assert
    assert code == 1 and "FAIL metrics" in out


def test_the_expected_version_passes_when_it_is_the_live_one(capsys):
    fetch = canned({("GET", "/health"): (200, HEALTH_OK), ("POST", "/forecast"): (200, forecast_body()),
                    ("GET", "/metrics"): (200, METRICS_OK)})

    code, out = run(fetch, capsys, expect_version=HEALTH_OK["version"])

    assert code == 0 and "PASS health" in out


def test_another_live_version_fails_the_health_check(capsys):
    # Arrange: right after a push the old deploy is still live; without this check its Smoke OK would look like the
    # new release's
    fetch = canned({("GET", "/health"): (200, HEALTH_OK), ("POST", "/forecast"): (200, forecast_body()),
                    ("GET", "/metrics"): (200, METRICS_OK)})

    # Act
    code, out = run(fetch, capsys, expect_version="9.9.9")

    # Assert
    assert code == 1
    assert f"FAIL health: version {HEALTH_OK['version']} is live, expected 9.9.9" in out


def test_main_passes_the_expected_version(monkeypatch):
    seen = {}
    monkeypatch.setattr(smoke, "run", lambda fetch, **kwargs: seen.update(kwargs) or 0)

    assert smoke.main(["https://api.example", "--expect-version", "0.9.0rc1"]) == 0
    assert seen["expect_version"] == "0.9.0rc1"


def test_wake_never_waits_past_its_timeout(capsys):
    # Arrange: each attempt takes 8 s; the retry delay must be cut to the time left
    now, sleeps = [0.0], []

    def fetch(method, path, body, timeout):
        now[0] += 8
        raise ConnectionError("refused")

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    # Act
    code = smoke.run(fetch, wake_timeout=20, sleep=sleep, clock=lambda: now[0])

    # Assert: attempts at 0 and 13 s, then 20 s is reached without waiting past it
    assert code == 1
    assert now[0] <= 21
    assert sleeps and all(seconds > 0 for seconds in sleeps)


@pytest.mark.parametrize("value", ["0", "-5", "abc"])
def test_a_wake_timeout_that_is_not_positive_is_bad_usage(value):
    with pytest.raises(SystemExit) as exit_info:
        smoke.main(["http://localhost:8000", "--wake-timeout", value])
    assert exit_info.value.code == 2


# ---------------------------------------------------------------- the network layer (urllib)


class _Handler(http.server.BaseHTTPRequestHandler):
    """Answers like Render's edge in front of an `http://` URL: a permanent redirect to `https://`."""

    def do_GET(self):
        self._redirect()

    def do_POST(self):
        self._redirect()

    def _redirect(self):
        self.send_response(308)
        self.send_header("Location", "https://example.invalid" + self.path)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def redirecting_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_a_redirect_is_reported_with_its_target_instead_of_followed(redirecting_server):
    # Arrange
    fetch = smoke.urllib_fetch(redirecting_server)

    # Act: urllib would turn a redirected POST into a GET (or refuse it); the script must not follow it
    response = fetch("POST", "/forecast", {}, 5)

    # Assert
    assert response.status == 308
    assert "https://example.invalid/forecast" in smoke.describe(response)


def test_a_broken_http_answer_is_a_connection_error(monkeypatch):
    # Arrange: a connection closed mid-body raises `http.client.IncompleteRead`, which is not an OSError
    def urlopen(*args, **kwargs):
        raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(smoke, "_open", urlopen)

    # Act / Assert: the wake loop and the checks catch OSError, so it must arrive as one
    with pytest.raises(OSError):
        smoke.urllib_fetch("http://localhost:1")("GET", "/health", None, 5)
