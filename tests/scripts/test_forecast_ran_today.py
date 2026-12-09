"""`scripts/forecast_ran_today.py` (step 6.0): the 08:00 UTC retry of `daily-pipeline` runs only when the 05:00 run
left no successful forecast that day (e.g. Open-Meteo's daily quota)."""

import importlib.util
import json
from datetime import date

import pytest

from energy_forecast.config import PROJECT_DIR

SCRIPTS = PROJECT_DIR / "scripts"


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))  # it reuses smoke_test.py, as when run as `python scripts/...`
    spec = importlib.util.spec_from_file_location("forecast_ran_today", SCRIPTS / "forecast_ran_today.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TODAY = date(2026, 12, 10)


def status(*forecasts: dict) -> dict:
    """`GET /pipeline/status?kind=forecast`: the runs newest first; `last` is the newest one."""
    return {"last": {"ingest": None, "train": None, "forecast": forecasts[0] if forecasts else None},
            "runs": list(forecasts)}


def run(started_at: str, outcome: str = "ok") -> dict:
    return {"run_id": "r1", "kind": "forecast", "status": outcome, "started_at": started_at,
            "finished_at": started_at, "rows": 24, "rows_rejected": 0, "error": None}


@pytest.mark.parametrize(
    ("forecasts", "expected"),
    [
        ([run("2026-12-10T05:01:12Z")], True),                # the 05:00 run worked: no retry
        ([run("2026-12-10T05:01:12Z", "failed")], False),      # it failed (e.g. Open-Meteo 429)
        ([run("2026-12-09T05:01:12Z")], False),                # the last success was yesterday (today's ingest failed)
        ([run("2026-12-10T05:01:12Z", "running")], False),
        ([], False),                                           # never forecast
        # a later failed attempt (e.g. POST /forecast from /docs on a spent quota) does not undo the 05:00 success
        ([run("2026-12-10T07:00:00Z", "failed"), run("2026-12-10T05:01:12Z")], True),
    ],
)
def test_any_successful_forecast_started_today_counts(check, forecasts, expected):
    assert check.ran_today(status(*forecasts), TODAY) is expected


def make_fetch(check, answers: dict):
    import smoke_test  # on sys.path through the `check` fixture

    def fetch(method, path, body, timeout):
        code, payload = answers[(method, path)]
        return smoke_test.make_response(code, {}, json.dumps(payload).encode())
    return fetch


HEALTH = (200, {"status": "ok", "version": "x", "checks": {}})
STATUS_PATH = "/pipeline/status?kind=forecast&limit=100"  # every forecast run of the day, not only the last


def test_main_exits_0_when_today_is_done_and_says_so(check, monkeypatch, capsys):
    answers = {("GET", "/health"): HEALTH, ("GET", STATUS_PATH): (200, status(run("2026-12-10T05:01:12Z"))),
               ("GET", "/forecast/latest"): (200, {"origin": "2026-12-10T00:00:00Z", "weather_source": "open-meteo"})}
    monkeypatch.setattr(check, "urllib_fetch", lambda base_url: make_fetch(check, answers))

    code = check.main(["https://api.example"], today=TODAY)

    assert code == 0
    assert "already" in capsys.readouterr().out


def test_a_forecast_made_with_last_weeks_weather_is_retried(check, monkeypatch, capsys):
    # Step 6.0b: the fallback is a safety net; the retry tries to replace it with Open-Meteo's forecast
    answers = {("GET", "/health"): HEALTH, ("GET", STATUS_PATH): (200, status(run("2026-12-10T05:01:12Z"))),
               ("GET", "/forecast/latest"): (200, {"origin": "2026-12-10T00:00:00Z", "weather_source": "fallback"})}
    monkeypatch.setattr(check, "urllib_fetch", lambda base_url: make_fetch(check, answers))

    assert check.main(["https://api.example"], today=TODAY) == 1
    assert "last week's weather" in capsys.readouterr().out


def test_a_forecast_with_weather_sent_by_the_operator_is_not_retried(check, monkeypatch):
    # Step 6.0c: `forecast_from_here` replaced the fallback with Open-Meteo's forecast fetched elsewhere
    answers = {("GET", "/health"): HEALTH, ("GET", STATUS_PATH): (200, status(run("2026-12-10T05:01:12Z"))),
               ("GET", "/forecast/latest"): (200, {"origin": "2026-12-10T00:00:00Z", "weather_source": "provided"})}
    monkeypatch.setattr(check, "urllib_fetch", lambda base_url: make_fetch(check, answers))

    assert check.main(["https://api.example"], today=TODAY) == 0


def test_an_api_from_before_the_weather_source_counts_as_open_meteo(check, monkeypatch):
    # Rolling out 6.0b: the workflow on `main` may run before Render serves the new API
    answers = {("GET", "/health"): HEALTH, ("GET", STATUS_PATH): (200, status(run("2026-12-10T05:01:12Z"))),
               ("GET", "/forecast/latest"): (200, {"origin": "2026-12-10T04:00:00Z"})}
    monkeypatch.setattr(check, "urllib_fetch", lambda base_url: make_fetch(check, answers))

    assert check.main(["https://api.example"], today=TODAY) == 0


def test_an_old_forecast_made_today_is_retried(check, monkeypatch, capsys):
    # `POST /forecast` (no token) can store a forecast for any origin: one from 9 days ago is not today's forecast
    answers = {("GET", "/health"): HEALTH, ("GET", STATUS_PATH): (200, status(run("2026-12-10T05:01:12Z"))),
               ("GET", "/forecast/latest"): (200, {"origin": "2026-12-01T00:00:00Z", "weather_source": "open-meteo"})}
    monkeypatch.setattr(check, "urllib_fetch", lambda base_url: make_fetch(check, answers))

    assert check.main(["https://api.example"], today=TODAY) == 1
    assert "2026-12-01" in capsys.readouterr().out


def test_main_exits_1_when_the_pipeline_must_run(check, monkeypatch, capsys):
    answers = {("GET", "/health"): HEALTH, ("GET", STATUS_PATH): (200, status(run("2026-12-09T05:01:12Z")))}
    monkeypatch.setattr(check, "urllib_fetch", lambda base_url: make_fetch(check, answers))

    assert check.main(["https://api.example"], today=TODAY) == 1


def test_an_api_that_does_not_answer_means_run_the_pipeline(check, monkeypatch, capsys):
    # The pipeline run then reports the real failure; skipping would hide it
    answers = {("GET", "/health"): HEALTH, ("GET", STATUS_PATH): (503, {"error": {"code": "x"}})}
    monkeypatch.setattr(check, "urllib_fetch", lambda base_url: make_fetch(check, answers))

    assert check.main(["https://api.example"], today=TODAY) == 1
