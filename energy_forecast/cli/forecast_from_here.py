"""Forecast on the deployed API with weather fetched from this machine (step 6.0c).

Usage: PIPELINE_TOKEN=... python -m energy_forecast.cli.forecast_from_here https://<api>.onrender.com

Open-Meteo limits requests per IP and day, and Render's outbound IP is shared, so on some days the deployed API gets
no weather forecast and stores a forecast made with last week's weather (`weather_source="fallback"`, step 6.0b).
This command fetches Open-Meteo's forecast from **this** machine's IP with the project's own client and sends it to
`POST /pipeline/run`; the new forecast (`weather_source="provided"`) is the newest one, so it is the one the dashboard
shows from then on.

`PIPELINE_TOKEN` is read from the environment of this shell only (never from `.env`, which holds the local
settings): the deployed API's token, the same value as the GitHub secret.

Exit codes: 0 ok · 2 no `PIPELINE_TOKEN` · 1 the API, or Open-Meteo from here, failed.
"""

import argparse
import os
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import requests

from energy_forecast.bootstrap import build_weather_client
from energy_forecast.cli import EXIT_FAILURE, EXIT_INPUT_ERROR, EXIT_OK
from energy_forecast.domain.errors import ExternalServiceError, ValidationError
from energy_forecast.infrastructure.weather_client import WeatherForecastClient
from energy_forecast.logging_config import setup_logging

TOKEN_VARIABLE = "PIPELINE_TOKEN"
# The run ingests before forecasting, so its origin can move past the last hour the API knows now, up to the last
# hour of the published CSV (never after now). The window goes from that last known hour (at most `MAX_LAG` back, so
# it fits the API's 168-hour limit) to `AHEAD` after now; the API takes the 24 hours after its own origin.
MAX_LAG = timedelta(hours=120)
AHEAD = timedelta(hours=48)
WAKE_TIMEOUT_S = 300  # Render's free plan takes about a minute to wake up
WAKE_ATTEMPT_TIMEOUT_S = 30
WAKE_PAUSE_S = 10
READ_TIMEOUT_S = 60
RUN_TIMEOUT_S = 600  # ingest + (maybe) train + forecast + explanation, and the API waits for it


class ApiError(Exception):
    """The API answered with an error, or not at all."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the deployed pipeline with Open-Meteo's forecast fetched from this machine's IP.")
    parser.add_argument("base_url", help="Base URL of the deployed API, e.g. https://<api>.onrender.com")
    return parser.parse_args(argv)


def wake(http, base_url: str, sleep: Callable[[float], None]) -> None:
    """GET /health until it answers 200 or `WAKE_TIMEOUT_S` pass."""
    deadline = time.monotonic() + WAKE_TIMEOUT_S
    while True:
        try:
            if http.get(f"{base_url}/health", timeout=WAKE_ATTEMPT_TIMEOUT_S).status_code == 200:
                return
            problem = "not 200 yet"
        except (requests.RequestException, OSError) as exc:
            problem = str(exc)
        if time.monotonic() >= deadline:
            raise ApiError(f"the API did not wake up in {WAKE_TIMEOUT_S} s ({problem})")
        sleep(WAKE_PAUSE_S)


def last_known_hour(http, base_url: str) -> datetime:
    """The end of `GET /history`'s default window: the last hour with known demand in the deployed database."""
    response = http.get(f"{base_url}/history", timeout=READ_TIMEOUT_S)
    return datetime.fromisoformat(_body(response, "GET /history")["end"])


def weather_window(after: datetime, now: datetime) -> tuple[datetime, int]:
    """`(start, hours)`: Open-Meteo's forecast from `start + 1 h` covers any origin the run can reach, from `after`
    (the last hour the API knows now, at most `MAX_LAG` before `now`) to `now`, plus its 24 hours."""
    now = now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = max(after, now - MAX_LAG)
    return start, int((now + AHEAD - start) / timedelta(hours=1))


def weather_rows(weather: WeatherForecastClient, after: datetime, now: datetime) -> list[dict]:
    """Open-Meteo's forecast for `weather_window(after, now)`, as `WeatherHour` rows of the API."""
    start, hours = weather_window(after, now)
    frame = weather.next_hours(start, hours=hours)
    frame["time_utc"] = frame["time_utc"].map(lambda moment: moment.isoformat())
    return frame.to_dict(orient="records")


def run_pipeline(http, base_url: str, token: str, rows: list[dict]) -> dict:
    response = http.post(f"{base_url}/pipeline/run", json={"weather": rows},
                         headers={"Authorization": f"Bearer {token}"}, timeout=RUN_TIMEOUT_S)
    return _body(response, "POST /pipeline/run")["forecast"]


def _body(response, what: str) -> dict:
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code != 200:
        error = body.get("error", {}) if isinstance(body, dict) else {}
        raise ApiError(f"{what} answered {response.status_code}: {error.get('code', '?')}: "
                       f"{error.get('message', 'no error body')}")
    return body


def main(argv: list[str] | None = None, http=None, weather_client: WeatherForecastClient | None = None,
         sleep: Callable[[float], None] = time.sleep, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
         ) -> int:
    args = parse_args(argv)
    token = os.environ.get(TOKEN_VARIABLE)
    if not token:
        print(f"Set {TOKEN_VARIABLE} in this shell to the deployed API's token (the GitHub secret's value)",
              file=sys.stderr)
        return EXIT_INPUT_ERROR
    setup_logging("INFO")
    base_url = args.base_url.rstrip("/")
    http = http if http is not None else requests.Session()
    weather = weather_client if weather_client is not None else build_weather_client()

    try:
        wake(http, base_url, sleep)
        after = last_known_hour(http, base_url)
        if after < now() - MAX_LAG:
            raise ApiError(f"the deployed data ends at {after.isoformat()}, more than {MAX_LAG.days} days ago: the run "
                           "would forecast from there, outside the weather sent. Fix the daily dataset first")
        rows = weather_rows(weather, after, now())
        print(f"Sending {len(rows)} hours of Open-Meteo's forecast from {rows[0]['time_utc']} to {base_url} ...")
        forecast = run_pipeline(http, base_url, token, rows)
    except ExternalServiceError as exc:
        print(f"Open-Meteo failed from this machine too: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except ValidationError as exc:  # `OriginOutOfRangeError`: the deployed data is older than Open-Meteo's window
        print(f"Open-Meteo does not serve the hours this forecast needs: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except (ApiError, requests.RequestException, KeyError, TypeError, ValueError) as exc:
        print(f"The deployed pipeline failed: {exc}", file=sys.stderr)
        return EXIT_FAILURE

    print(f"Forecast stored: origin {forecast['origin']}, model {forecast['model_version']}, "
          f"weather_source {forecast['weather_source']}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
