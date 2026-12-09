"""Smoke test of a running API: is this deploy usable? (step 5.3)

Usage: python scripts/smoke_test.py BASE_URL [--wake-timeout SECONDS] [--expect-version VERSION]
   e.g. python scripts/smoke_test.py https://<api>.onrender.com

Checks, in order (each line printed with the call's request_id, to find it in the API log):
  wake      GET /health until it answers 200 (a free Render instance takes ~1 min to wake up; same ~5 min
            budget as scripts/trigger_pipeline.sh)
  health    the `model` and `database` checks are ok; any other degraded check (no recent pipeline run, drift,
            AI provider) is only a warning: the deploy works, its data or its dependencies need attention
  forecast  GET /forecast/latest: 200 and the `Forecast` contract (24 consecutive hours from origin + 1 h,
            MW >= 0, a model version) of the stored forecast (the daily pipeline makes it). Read-only: it never calls
            Open-Meteo, which limits Render's shared IP per day, nor the paid AI provider (step 6.0)
  metrics   GET /metrics: 200, the `LiveMetrics` keys and the model's test MAE

Exit code: 0 every check passed · 1 a check failed · 2 bad usage. Standard library only, so it runs on a bare CI
runner or any Python 3.11+ without installing the project.
"""

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple
from urllib.parse import urlparse

HORIZON_HOURS = 24  # `domain.schema.HORIZON_HOURS`, copied so the script needs no dependency
REQUIRED_CHECKS = ("model", "database")  # a deploy without these is broken; the other checks only warn
WAKE_TIMEOUT_S = 300  # as scripts/trigger_pipeline.sh: a slow cold start must not fail a working deploy
WAKE_ATTEMPT_TIMEOUT_S = 30
WAKE_RETRY_DELAY_S = 5
TIMEOUT_S = 30
STALE_AFTER = timedelta(days=2)  # the dataset lags ~1 day: an older forecast means the daily pipeline is failing
USER_AGENT = "energy-forecast-smoke/1"


class Response(NamedTuple):
    status: int
    headers: dict[str, str]  # lower-case names
    body: Any  # parsed JSON, or `None` if the body is not JSON


# method, path, JSON body (or None), timeout in seconds -> Response; raises OSError when there is no answer
Fetch = Callable[[str, str, dict | None, float], Response]


class CheckFailed(Exception):
    """A check found the deploy unusable; the message says why."""


def make_response(status: int, headers, content: bytes) -> Response:
    try:
        body = json.loads(content) if content else None
    except ValueError:
        body = None
    return Response(status, {name.lower(): value for name, value in headers.items()}, body)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is reported, never followed: urllib would turn a redirected POST into a GET (301/302) or refuse
    it (307/308), so an `http://` URL in front of an `https://` service would fail with a misleading error."""

    def redirect_request(self, *args, **kwargs):
        return None  # the 3xx arrives as an `HTTPError`, i.e. as a response with its `Location`


_open = urllib.request.build_opener(_NoRedirect).open


def urllib_fetch(base_url: str) -> Fetch:
    """`Fetch` over the network. HTTP errors and redirects are responses (their body or `Location` says why); no
    answer, or a broken one, raises OSError."""
    def fetch(method: str, path: str, body: dict | None, timeout: float) -> Response:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            base_url + path, data=data, method=method,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                     **({"Content-Type": "application/json"} if data is not None else {})},
        )
        try:
            with _open(request, timeout=timeout) as answer:
                return make_response(answer.status, answer.headers, answer.read())
        except urllib.error.HTTPError as error:
            return make_response(error.code, error.headers, error.read())
        except http.client.HTTPException as error:  # e.g. a connection closed mid-body: not an OSError
            raise ConnectionError(f"broken HTTP answer ({type(error).__name__}: {error})") from error
    return fetch


def request_id(response: Response) -> str:
    error = response.body.get("error") if isinstance(response.body, dict) else None
    if isinstance(error, dict) and error.get("request_id"):
        return error["request_id"]
    return response.headers.get("x-request-id", "-")


def describe(response: Response) -> str:
    """`HTTP 503 model_unavailable: message (request_id ...)`: what the API said, to search in its log."""
    if 300 <= response.status < 400 and response.headers.get("location"):
        return f"HTTP {response.status} redirect to {response.headers['location']}: use that address as BASE_URL"
    error = response.body.get("error") if isinstance(response.body, dict) else None
    if isinstance(error, dict):
        return f"HTTP {response.status} {error.get('code')}: {error.get('message')} (request_id {request_id(response)})"
    return f"HTTP {response.status} (request_id {request_id(response)})"


def expect_200(response: Response) -> dict:
    if response.status != 200 or not isinstance(response.body, dict):
        raise CheckFailed(describe(response))
    return response.body


def wake(fetch: Fetch, timeout: float, sleep: Callable[[float], None],
         clock: Callable[[], float]) -> tuple[Response, str]:
    """GET /health until it answers 200 or `timeout` seconds pass."""
    start = clock()
    attempts, last = 0, "no attempt"
    while (remaining := timeout - (clock() - start)) > 0:
        attempts += 1
        try:
            response = fetch("GET", "/health", None, min(WAKE_ATTEMPT_TIMEOUT_S, remaining))
        except OSError as error:
            last = f"no answer ({error})"
        else:
            if response.status == 200:
                return response, f"/health answered after {attempts} attempt(s), {clock() - start:.0f} s"
            last = describe(response)
        if (left := timeout - (clock() - start)) > 0:  # never wait past the deadline
            sleep(min(WAKE_RETRY_DELAY_S, left))
    raise CheckFailed(f"/health did not answer 200 within {timeout:.0f} s ({attempts} attempts); last: {last}")


def check_health(response: Response, expect_version: str | None = None) -> tuple[str, list[str]]:
    body = expect_200(response)
    if expect_version is not None and body["version"] != expect_version:
        # Render keeps the old deploy live while the new one builds: its health says nothing about the new release
        raise CheckFailed(f"version {body['version']} is live, expected {expect_version} (is the new deploy live yet?)")
    checks = body["checks"]
    for name in REQUIRED_CHECKS:
        if checks[name]["status"] != "ok":
            raise CheckFailed(f"check '{name}' is {checks[name]['status']}: {checks[name].get('detail')}")
    warnings = [f"{name}: {check.get('detail')}" for name, check in checks.items()
                if name not in REQUIRED_CHECKS and check.get("status") != "ok"]
    return f"status {body['status']}, version {body['version']} (request_id {request_id(response)})", warnings


def check_forecast(response: Response, now: datetime) -> tuple[str, list[str]]:
    body = expect_200(response)
    predictions = body["predictions"]
    if len(predictions) != HORIZON_HOURS:
        raise CheckFailed(f"expected {HORIZON_HOURS} predictions, got {len(predictions)}")
    if not isinstance(body.get("model_version"), str) or not body["model_version"]:
        raise CheckFailed("model_version is missing or empty")
    origin = datetime.fromisoformat(body["origin"])
    for hour, prediction in enumerate(predictions, start=1):
        if datetime.fromisoformat(prediction["time_utc"]) != origin + timedelta(hours=hour):
            raise CheckFailed(f"predictions are not consecutive hours from origin + 1 h (index {hour - 1})")
        value = prediction["predicted_mw"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise CheckFailed(f"predicted_mw must be a number >= 0, got {value!r} (index {hour - 1})")
    warnings = []
    age = now - origin
    if age > STALE_AFTER:  # a warning, not a failure: Open-Meteo may be refusing Render's IP, the deploy can be fine
        warnings.append(f"forecast: the stored forecast starts at {body['origin']}, {age.days} days ago "
                        "(is the daily pipeline failing?)")
    return (f"{HORIZON_HOURS} h from {body['origin']}, model {body['model_version']}, "
            f"provider {body.get('provider')} (request_id {request_id(response)})"), warnings


def check_metrics(response: Response) -> str:
    body = expect_200(response)
    missing = {"days", "verified_hours", "test_mae_mw", "drift"} - body.keys()
    if missing:
        raise CheckFailed(f"missing keys: {sorted(missing)}")
    value = body["test_mae_mw"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckFailed(f"test_mae_mw must be a number (the model's test MAE), got {body['test_mae_mw']!r}")
    return (f"{body['verified_hours']} verified hours in {body['days']} days, test MAE {body['test_mae_mw']:.0f} MW, "
            f"drift {body['drift']} (request_id {request_id(response)})")


def run(fetch: Fetch, wake_timeout: float = WAKE_TIMEOUT_S, sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic, expect_version: str | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """Runs every check and prints one line each; 0 if all passed, 1 otherwise.

    `expect_version`: the health check also fails unless `/health` reports this version (after a release).
    """
    failures = 0

    def report(name: str, check: Callable[[], str]) -> None:
        nonlocal failures
        try:
            print(f"PASS {name}: {check()}")
        except CheckFailed as error:
            failures += 1
            print(f"FAIL {name}: {error}")
        except OSError as error:
            failures += 1
            print(f"FAIL {name}: no answer ({error})")
        except (KeyError, TypeError, ValueError, AttributeError) as error:  # a body that breaks the contract
            failures += 1
            print(f"FAIL {name}: unexpected body ({type(error).__name__}: {error})")

    try:
        health, waited = wake(fetch, wake_timeout, sleep, clock)
    except CheckFailed as error:
        print(f"FAIL wake: {error}")
        print("Smoke FAILED: the API never answered")
        return 1
    print(f"PASS wake: {waited}")

    def health_check() -> str:
        summary, warnings = check_health(health, expect_version)
        for warning in warnings:
            print(f"WARN {warning}")
        return summary

    report("health", health_check)
    def forecast_check() -> str:
        summary, warnings = check_forecast(fetch("GET", "/forecast/latest", None, TIMEOUT_S), now())
        for warning in warnings:
            print(f"WARN {warning}")
        return summary

    report("forecast", forecast_check)
    report("metrics", lambda: check_metrics(fetch("GET", "/metrics", None, TIMEOUT_S)))
    print("Smoke OK" if failures == 0 else f"Smoke FAILED: {failures} check(s)")
    return 0 if failures == 0 else 1


def positive_seconds(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test of a running Energy Forecast API.")
    parser.add_argument("base_url", help="Base URL of the API, e.g. https://<api>.onrender.com")
    parser.add_argument("--wake-timeout", type=positive_seconds, default=WAKE_TIMEOUT_S,
                        help=f"Seconds to wait for /health to answer (default {WAKE_TIMEOUT_S}).")
    parser.add_argument("--expect-version", metavar="VERSION",
                        help="Fail unless /health reports this version, e.g. 0.9.0rc1 (checks a release is live).")
    args = parser.parse_args(argv)
    url = urlparse(args.base_url)
    if url.scheme not in ("http", "https") or not url.netloc:
        parser.error(f"BASE_URL must start with http:// or https://, got {args.base_url!r}")
    return run(urllib_fetch(args.base_url.rstrip("/")), wake_timeout=args.wake_timeout,
               expect_version=args.expect_version)


if __name__ == "__main__":
    sys.exit(main())
