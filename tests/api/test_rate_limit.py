"""Rate limit of the paid endpoints, `POST /forecast` and `POST /explain` (step 6.4, ARCHITECTURE §4.2).

Both call Open-Meteo and the paid AI provider without a token, so one shared budget per API process caps them;
above it, 429 `rate_limited` with the uniform error body and a `Retry-After` header.
"""

import pytest
from fastapi.testclient import TestClient

from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_forecast_service
from energy_forecast.api.rate_limit import PAID_CALLS_PER_MINUTE, RateLimiter
from energy_forecast.config import Settings
from energy_forecast.domain.errors import ForecastNotFoundError

pytestmark = pytest.mark.usefixtures("restore_root_logger")


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _NothingStored:
    """Every call reaches the service and fails cheaply: the limiter runs before it either way."""

    def forecast(self, origin, explain):
        raise ForecastNotFoundError("nothing stored")

    def explain(self, origin):
        raise ForecastNotFoundError("nothing stored")


def _client(limiter: RateLimiter, tmp_path) -> TestClient:
    """Settings in `tmp_path`: `/health` reads the database and the model, never the developer's real ones."""
    app = create_app(Settings(_env_file=None, database_url=f"sqlite:///{(tmp_path / 'energy.db').as_posix()}",
                              model_path=tmp_path / "model.joblib", reports_dir=tmp_path / "reports"))
    app.state.paid_call_limiter = limiter
    app.dependency_overrides[get_forecast_service] = lambda: _NothingStored()
    return TestClient(app)


def test_the_limiter_allows_max_calls_per_window_and_says_when_to_retry():
    clock = _Clock()
    limiter = RateLimiter(max_calls=2, window_s=60, clock=clock)
    assert limiter.acquire() is None
    clock.now += 10
    assert limiter.acquire() is None
    assert limiter.acquire() == pytest.approx(50)  # the first call leaves the window 50 s later
    clock.now += 50
    assert limiter.acquire() is None


def test_a_refused_call_does_not_use_the_budget():
    clock = _Clock()
    limiter = RateLimiter(max_calls=1, window_s=60, clock=clock)
    assert limiter.acquire() is None
    for _ in range(5):
        assert limiter.acquire() is not None
    clock.now += 60
    assert limiter.acquire() is None


def test_both_paid_endpoints_share_one_budget_and_answer_429(tmp_path):
    client = _client(RateLimiter(max_calls=2, window_s=60, clock=_Clock()), tmp_path)
    assert client.post("/forecast").status_code == 404
    assert client.post("/explain").status_code == 404

    refused = client.post("/forecast")
    assert refused.status_code == 429
    error = refused.json()["error"]
    assert error["code"] == "rate_limited"
    assert error["request_id"] == refused.headers["X-Request-ID"]
    assert refused.headers["Retry-After"] == "60"
    assert client.post("/explain").status_code == 429


def test_reads_and_the_token_protected_run_are_not_limited(tmp_path):
    client = _client(RateLimiter(max_calls=1, window_s=60, clock=_Clock()), tmp_path)
    client.post("/forecast")
    assert client.post("/forecast").status_code == 429
    assert client.get("/health").status_code != 429
    assert client.post("/pipeline/run").status_code != 429  # 503: no PIPELINE_TOKEN configured


def test_the_app_starts_with_the_documented_budget():
    app = create_app(Settings(_env_file=None))
    assert app.state.paid_call_limiter.max_calls == PAID_CALLS_PER_MINUTE == 6
    assert app.state.paid_call_limiter.window_s == 60
