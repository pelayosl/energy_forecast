"""`forecast_from_here` (step 6.0c): fetch the weather from this machine's IP and send it to the deployed run.

No network: the HTTP session and the Open-Meteo client are fakes.
"""

from datetime import timedelta

import pandas as pd
import pytest

from energy_forecast.cli import EXIT_FAILURE, EXIT_INPUT_ERROR, EXIT_OK, forecast_from_here
from energy_forecast.domain.errors import ExternalServiceError, OriginOutOfRangeError
from energy_forecast.domain.schema import WEATHER_COLUMNS
from tests.fakes import FakeWeatherForecastClient

pytestmark = pytest.mark.usefixtures("restore_root_logger")

URL = "https://api.example"
TOKEN = "test.pipeline.value-0123456789"  # not a real secret: only these tests use it
LAST_KNOWN = pd.Timestamp("2026-12-08T23:00:00Z")
NOW = pd.Timestamp("2026-12-09T14:25:00Z").to_pydatetime()  # the usual case: the data ends yesterday at 23:00
FORECAST = {"origin": "2026-12-09T23:00:00Z", "weather_source": "provided", "model_version": "hgb-x",
            "predictions": [{"time_utc": "2026-12-10T00:00:00Z", "predicted_mw": 28_000.0}] * 24}


class FakeResponse:
    def __init__(self, status_code: int, body: dict) -> None:
        self.status_code, self._body = status_code, body

    def json(self) -> dict:
        return self._body


class FakeHttp:
    """`requests.Session`-like: answers by (method, path) and records every call."""

    def __init__(self, answers: dict) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str, dict]] = []

    def _answer(self, method, url, **kwargs):
        path = url.removeprefix(URL)
        self.calls.append((method, path, kwargs))
        answer = self.answers[(method, path)]
        if isinstance(answer, Exception):
            raise answer
        return FakeResponse(*answer)

    def get(self, url, **kwargs):
        return self._answer("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self._answer("POST", url, **kwargs)


def answers(run=(200, {"ingestion": {}, "trained_model_version": None, "forecast": FORECAST})) -> dict:
    return {("GET", "/health"): (200, {"status": "ok"}),
            ("GET", "/history"): (200, {"start": "2026-12-01T23:00:00Z", "end": LAST_KNOWN.isoformat(), "hours": []}),
            ("POST", "/pipeline/run"): run}


@pytest.fixture
def weather() -> FakeWeatherForecastClient:
    hours = 7 * 24  # the most the API accepts
    return FakeWeatherForecastClient(pd.DataFrame({column: [10.0] * hours for column in WEATHER_COLUMNS}))


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setenv("PIPELINE_TOKEN", TOKEN)


def run_cli(http, weather, argv=(URL,)) -> int:
    return forecast_from_here.main(list(argv), http=http, weather_client=weather, sleep=lambda s: None,
                                   now=lambda: NOW)


def test_it_sends_the_weather_after_the_last_known_hour_with_the_token(token, weather, capsys):
    http = FakeHttp(answers())

    assert run_cli(http, weather) == EXIT_OK

    assert weather.origins == [LAST_KNOWN]
    method, path, kwargs = http.calls[-1]
    assert (method, path) == ("POST", "/pipeline/run")
    assert kwargs["headers"] == {"Authorization": f"Bearer {TOKEN}"}
    rows = kwargs["json"]["weather"]
    assert pd.Timestamp(rows[0]["time_utc"]) == LAST_KNOWN + timedelta(hours=1)
    # A margin: the run ingests first, so its origin can move up to now, and it needs 24 hours after it
    assert pd.Timestamp(rows[-1]["time_utc"]) >= pd.Timestamp(NOW) + timedelta(hours=24)
    assert set(rows[0]) == {"time_utc", *WEATHER_COLUMNS}
    out = capsys.readouterr().out
    assert "provided" in out and "2026-12-09T23:00" in out
    assert TOKEN not in out


@pytest.mark.parametrize("lag_hours", [0, 15, 24 * 3, 24 * 5, 24 * 30])
def test_the_window_covers_every_origin_the_run_can_reach_within_the_api_limit(lag_hours):
    after = pd.Timestamp(NOW).floor("h").to_pydatetime() - timedelta(hours=lag_hours)

    start, hours = forecast_from_here.weather_window(after, NOW)

    assert 24 <= hours <= 7 * 24  # `PipelineRunRequest.weather` limits
    end = start + timedelta(hours=hours)
    assert end >= pd.Timestamp(NOW).floor("h").to_pydatetime() + timedelta(hours=24)  # origin up to now
    if lag_hours <= 120:
        assert start == after  # ... and from the last hour the API knows (no new data)


def test_deployed_data_older_than_the_window_stops_before_calling_open_meteo(token, weather, capsys):
    # The run could not reach a recent origin: the API would answer 422 after a whole ingest, every time
    stale = {**answers(), ("GET", "/history"): (200, {"start": "2026-11-20T00:00:00Z", "end": "2026-12-02T23:00:00Z",
                                                      "hours": []})}
    http = FakeHttp(stale)

    assert run_cli(http, weather) == EXIT_FAILURE

    assert weather.origins == []
    assert ("POST", "/pipeline/run") not in [(m, p) for m, p, _ in http.calls]
    assert "2026-12-02" in capsys.readouterr().err


def test_open_meteo_refusing_the_hours_exits_1_with_a_message(token, capsys):
    http = FakeHttp(answers())
    out_of_range = FakeWeatherForecastClient(error=OriginOutOfRangeError("Open-Meteo only serves the last 92 days"))

    assert run_cli(http, out_of_range) == EXIT_FAILURE

    assert "92 days" in capsys.readouterr().err


def test_a_trailing_slash_in_the_url_is_ignored(token, weather):
    http = FakeHttp(answers())

    assert run_cli(http, weather, argv=(URL + "/",)) == EXIT_OK


def test_without_the_token_it_exits_2_and_calls_nothing(monkeypatch, weather, capsys):
    monkeypatch.delenv("PIPELINE_TOKEN", raising=False)
    http = FakeHttp(answers())

    assert run_cli(http, weather) == EXIT_INPUT_ERROR

    assert http.calls == [] and weather.origins == []
    assert "PIPELINE_TOKEN" in capsys.readouterr().err


def test_open_meteo_failing_here_too_exits_1_without_running_the_pipeline(token):
    http = FakeHttp(answers())
    down = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 429"))

    assert run_cli(http, down) == EXIT_FAILURE

    assert ("POST", "/pipeline/run") not in [(m, p) for m, p, _ in http.calls]


def test_an_api_error_exits_1_with_its_message(token, weather, capsys):
    error = {"error": {"code": "validation_error", "message": "The weather sent does not cover …", "request_id": "r"}}
    http = FakeHttp(answers(run=(422, error)))

    assert run_cli(http, weather) == EXIT_FAILURE

    assert "validation_error" in capsys.readouterr().err


def test_an_api_that_never_wakes_up_exits_1(token, weather, monkeypatch):
    http = FakeHttp({("GET", "/health"): ConnectionError("refused")})
    ticks = iter(range(0, 10_000, 30))
    monkeypatch.setattr(forecast_from_here.time, "monotonic", lambda: next(ticks))

    assert run_cli(http, weather) == EXIT_FAILURE

    assert weather.origins == []
