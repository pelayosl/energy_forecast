"""HTTP client of the API: the dashboard's only data source (ARCHITECTURE §2).

It returns the same Pydantic contracts the API serves (`energy_forecast.domain.models`, `energy_forecast.api.schemas`),
so the two cannot drift apart. Every failure is an `ApiClientError` with the `request_id` of the call: the
dashboard shows it, and the same id is in the API's access log (`X-Request-ID` is sent by the client).
"""

import os
import uuid
from datetime import datetime
from typing import Any, Self, TypeVar

import httpx
from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from energy_forecast import __version__
from energy_forecast.api.schemas import ExplainResponse, HealthResponse
from energy_forecast.domain.models import Forecast, History, LiveMetrics, PipelineStatus, RunKind, TrainingResult

DEFAULT_API_URL = "http://localhost:8000"
USER_AGENT = f"energy-forecast-dashboard/{__version__}"
REQUEST_ID_HEADER = "X-Request-ID"
# Reads only touch the API's database; `/forecast` and `/explain` also wait for Open-Meteo and the AI provider
# Plain values, not `httpx.Timeout`: the `TestClient` is an `httpx2.Client`, which rejects httpx objects (2.18+)
Timeout = float | tuple[float, float, float, float]  # seconds, or (connect, read, write, pool)
READ_TIMEOUT: Timeout = 10.0
LONG_TIMEOUT: Timeout = (10.0, 60.0, 60.0, 60.0)
# A free Render service sleeps after 15 idle minutes and takes ~20-60 s to boot; Render's proxy holds the request
WAKE_TIMEOUT: Timeout = 90.0
MAX_ERROR_TEXT = 200  # of a non-JSON error body (e.g. a proxy page)

Contract = TypeVar("Contract", bound=BaseModel)


class ApiClientError(Exception):
    """Any failed call; `request_id` matches the API's access-log line (when the request reached it)."""

    def __init__(self, message: str, request_id: str) -> None:
        super().__init__(message)
        self.message = message
        self.request_id = request_id


class ApiError(ApiClientError):
    """The API answered with an error (or with a body that is not its contract)."""

    def __init__(self, status_code: int, code: str, message: str, request_id: str) -> None:
        super().__init__(message, request_id)
        self.status_code = status_code
        self.code = code  # stable, e.g. `insufficient_history`: branch on it, not on `message`


class ApiUnavailableError(ApiClientError):
    """No answer: connection refused, DNS failure or timeout (e.g. a Render service still waking up)."""


class ApiClient:
    """One method per endpoint (ARCHITECTURE §4.2). Takes any `httpx.Client` with a `base_url`, so tests can pass
    FastAPI's `TestClient` and run against the real app."""

    def __init__(self, http: httpx.Client) -> None:
        self._http = http

    @classmethod
    def from_env(cls, transport: httpx.BaseTransport | None = None) -> Self:
        """`API_URL` from the environment (default: the local API). `transport` is for tests."""
        url = (os.environ.get("API_URL") or DEFAULT_API_URL).rstrip("/")  # set but empty = the default
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"API_URL must start with http:// or https://, got {url!r}")
        try:
            client = httpx.Client(base_url=url, transport=transport)
            client.build_request("GET", "/")  # an invalid port or host only fails when a URL is built
        except httpx.InvalidURL as exc:
            raise ValueError(f"API_URL is not a valid URL ({exc}): {url!r}") from exc
        return cls(client)

    @property
    def base_url(self) -> str:
        return str(self._http.base_url).rstrip("/")

    def close(self) -> None:
        self._http.close()

    # --- Product -----------------------------------------------------------------------------------------------

    def latest_forecast(self) -> Forecast | None:
        """The last stored forecast; `None` if there is none yet (normal on a fresh deploy)."""
        try:
            return self._call("GET", "/forecast/latest", Forecast)
        except ApiError as error:
            if error.status_code == 404 and error.code == "forecast_not_found":  # not a route 404 or a wrong URL
                return None
            raise

    def forecast(self, origin: datetime | None = None, explain: bool = True) -> Forecast:
        """Runs a new forecast (default origin: the last hour with known demand) and stores it.

        Not used by the pages since step 6.0 (they only read stored forecasts: Open-Meteo limits Render's shared IP);
        kept for the tests, which store a forecast through the real API before opening the app."""
        body: dict[str, Any] = {"explain": explain}
        if origin is not None:
            body["origin"] = _iso(origin)
        return self._call("POST", "/forecast", Forecast, json=body, timeout=LONG_TIMEOUT)

    def explain(self, origin: datetime | None = None) -> ExplainResponse:
        """A new AI explanation of a stored forecast (default: the latest); no mock fallback, errors are raised."""
        body = {} if origin is None else {"origin": _iso(origin)}
        return self._call("POST", "/explain", ExplainResponse, json=body, timeout=LONG_TIMEOUT)

    def history(self, start: datetime | None = None, end: datetime | None = None) -> History:
        """Real demand and stored predictions per hour (at most 31 days; the API's defaults: the last week)."""
        params = {name: _iso(value) for name, value in (("start", start), ("end", end)) if value is not None}
        return self._call("GET", "/history", History, params=params)

    # --- Operations --------------------------------------------------------------------------------------------

    def health(self) -> HealthResponse:
        return self._call("GET", "/health", HealthResponse)

    def wake(self) -> HealthResponse:
        """`/health` with time for a sleeping Render service to boot (the dashboard calls it before its reads)."""
        return self._call("GET", "/health", HealthResponse, timeout=WAKE_TIMEOUT)

    def metrics(self, days: int = 7) -> LiveMetrics:
        return self._call("GET", "/metrics", LiveMetrics, params={"days": days})

    def model(self) -> TrainingResult:
        return self._call("GET", "/model", TrainingResult)

    def pipeline_status(self, kind: RunKind | None = None, limit: int = 20) -> PipelineStatus:
        params: dict[str, Any] = {"limit": limit}
        if kind is not None:
            params["kind"] = kind
        return self._call("GET", "/pipeline/status", PipelineStatus, params=params)

    # --- Transport ---------------------------------------------------------------------------------------------

    def _call(self, method: str, path: str, contract: type[Contract], *, timeout: Timeout = READ_TIMEOUT,
              **kwargs: Any) -> Contract:
        request_id = uuid.uuid4().hex
        headers = {REQUEST_ID_HEADER: request_id, "User-Agent": USER_AGENT}
        try:
            response = self._http.request(method, path, headers=headers, timeout=timeout, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiUnavailableError(f"The API at {self.base_url} did not answer in time ({path}); if it was "
                                      "asleep on Render, it may still be starting: reload in a minute",
                                      request_id) from exc
        except httpx.RequestError as exc:  # connection, protocol or body decoding failures
            raise ApiUnavailableError(f"Cannot reach the API at {self.base_url} ({type(exc).__name__})",
                                      request_id) from exc

        request_id = response.headers.get(REQUEST_ID_HEADER, request_id)
        if response.is_redirect:  # not followed: a redirected POST would turn into a GET
            location = response.headers.get("Location", "?")
            raise ApiError(response.status_code, "redirect",
                           f"{path} redirects to {location}: set API_URL to the final address", request_id)
        if response.is_error:
            raise _error_from(response, request_id)
        try:
            return contract.model_validate_json(response.content)
        except PydanticValidationError as exc:
            raise ApiError(response.status_code, "invalid_response",
                           f"{path} answered a body that is not a {contract.__name__}", request_id) from exc


def _iso(value: datetime) -> str:
    """The API reads a naive datetime as UTC; the dashboard thinks in local time, so it must always say which."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{value} has no timezone: pass an aware datetime (UTC or Europe/Madrid)")
    return value.isoformat()


def _error_from(response: httpx.Response, request_id: str) -> ApiError:
    """The API's error body `{"error": {code, message, request_id}}`, or the status and text of anything else."""
    try:
        detail = response.json()["error"]
        return ApiError(response.status_code, str(detail["code"]), str(detail["message"]),
                        str(detail.get("request_id") or request_id))
    except (ValueError, KeyError, TypeError):
        text = response.text.strip()[:MAX_ERROR_TEXT] or response.reason_phrase
        return ApiError(response.status_code, f"http_{response.status_code}", text, request_id)
