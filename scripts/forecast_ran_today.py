"""Did the deployed API store a successful forecast today (UTC)? Used by the 08:00 UTC retry of `daily-pipeline`.

Usage: python scripts/forecast_ran_today.py BASE_URL
   e.g. python scripts/forecast_ran_today.py https://<api>.onrender.com

Exit code: 0 yes, so the retry is skipped · anything else: run the pipeline. That includes an API that does not
answer: the pipeline run then reports the real failure instead of a skipped job hiding it.

Step 6.0: Open-Meteo limits Render's shared outbound IP per day, so the 05:00 run can fail on its quota; the retry
gives the dashboard a forecast that day. Step 6.0b: a forecast made with last week's weather (Open-Meteo failed)
counts as not done, so the retry tries to replace it with one made with Open-Meteo's forecast.
Standard library only, like `smoke_test.py` (whose wake-up it reuses).
"""

import argparse
import sys
import time
from datetime import date, datetime, timezone

from smoke_test import STALE_AFTER, TIMEOUT_S, WAKE_TIMEOUT_S, CheckFailed, expect_200, urllib_fetch, wake


STATUS_PATH = "/pipeline/status?kind=forecast&limit=100"  # the API's maximum: every forecast run of a day
FALLBACK = "fallback"  # `Forecast.weather_source` when Open-Meteo failed (step 6.0b)


def ran_today(status: dict, today: date) -> bool:
    """`True` if any forecast run listed by `GET /pipeline/status` succeeded and started on `today` (UTC).

    Any, not only the last: a later failed attempt (e.g. `POST /forecast` on a spent quota) does not undo it.
    """
    return any(run["kind"] == "forecast" and run["status"] == "ok"
               and datetime.fromisoformat(run["started_at"]).astimezone(timezone.utc).date() == today
               for run in status["runs"])


def main(argv: list[str] | None = None, today: date | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exit 0 if the API stored a successful forecast today (UTC).")
    parser.add_argument("base_url", help="Base URL of the API, e.g. https://<api>.onrender.com")
    args = parser.parse_args(argv)
    today = today or datetime.now(timezone.utc).date()
    fetch = urllib_fetch(args.base_url.rstrip("/"))
    try:
        wake(fetch, WAKE_TIMEOUT_S, time.sleep, time.monotonic)
        status = expect_200(fetch("GET", STATUS_PATH, None, TIMEOUT_S))
        done = ran_today(status, today)
        # The latest stored forecast, not today's run: it is the one the dashboard shows (the newest run wins).
        # `.get`: an API from before step 6.0b has no `weather_source`, and all its forecasts used Open-Meteo
        latest = expect_200(fetch("GET", "/forecast/latest", None, TIMEOUT_S)) if done else {}
        fallback = latest.get("weather_source") == FALLBACK
        # `POST /forecast` (no token) stores a forecast for any origin: an old one run today is not today's forecast
        origin = datetime.fromisoformat(latest["origin"]).astimezone(timezone.utc).date() if done else today
        stale = today - origin > STALE_AFTER
    except (CheckFailed, OSError, KeyError, TypeError, ValueError) as error:
        print(f"Could not read the API ({error}): run the pipeline")
        return 1
    if stale:
        print(f"The latest stored forecast starts on {origin}, older than {STALE_AFTER.days} days: run the pipeline")
        return 1
    if fallback:
        print(f"Today's forecast ({today}) used last week's weather (Open-Meteo failed): run the pipeline again")
        return 1
    if done:
        print(f"A forecast already succeeded today ({today}): nothing to retry")
        return 0
    print(f"No successful forecast today ({today}): run the pipeline")
    return 1


if __name__ == "__main__":
    sys.exit(main())
