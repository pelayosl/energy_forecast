"""Weather forecast for the next hours (Open-Meteo forecast API).

The model is trained with the national weather of dsia-dataset: a population-weighted mean of 5 cities.
The forecast is aggregated in exactly the same way, so the model receives comparable values.

Open-Meteo serves forecasts from about 3 months in the past to about 15 days ahead (checked on 2026-11-30: dates
from today - 93 days to today + 15 days). An origin outside that window is the caller's mistake, not an upstream
failure: it raises `OriginOutOfRangeError` (422 in the API) before any request, and Open-Meteo's own "out of allowed
range" 400 is mapped to the same error in case its window shrinks below ours. Timeouts raise
`ExternalTimeoutError` (504); any other failure `ExternalServiceError` (502).
"""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import NewConnectionError
from urllib3.exceptions import TimeoutError as Urllib3TimeoutError
from urllib3.util.retry import Retry

from energy_forecast.domain.errors import ExternalServiceError, ExternalTimeoutError, OriginOutOfRangeError
from energy_forecast.domain.schema import HORIZON_HOURS, TIME_COLUMN, WEATHER_COLUMNS
from energy_forecast.logging_config import get_logger

logger = get_logger("weather_client")

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT_S = 10
RETRIES = 3  # connection errors and 5xx, with exponential backoff (never 429: see `_default_session`)
HOUR_FORMAT = "%Y-%m-%dT%H:%M"  # format of `start_hour` / `end_hour` and of the `time` of the response
# Target hours we ask for: from today - PAST_DAYS (00:00 UTC) to the end of today + FUTURE_DAYS - 1. One day narrower
# on each side than the dates Open-Meteo served (today - 93 to today + 15), because its window moves when it
# updates, not at our midnight.
PAST_DAYS = 92
FUTURE_DAYS = 15
OUT_OF_RANGE_REASON = "out of allowed range"  # text of Open-Meteo's 400 for dates outside its window

# Same cities and weights as dsia-dataset
CITIES = {
    "Madrid": {"latitude": 40.42, "longitude": -3.70, "weight": 0.30},
    "Barcelona": {"latitude": 41.39, "longitude": 2.17, "weight": 0.25},
    "Valencia": {"latitude": 39.47, "longitude": -0.38, "weight": 0.15},
    "Sevilla": {"latitude": 37.39, "longitude": -5.98, "weight": 0.15},
    "Bilbao": {"latitude": 43.26, "longitude": -2.93, "weight": 0.15},
}


class WeatherForecastClient(Protocol):
    """Weather forecast provider abstraction."""
    def next_hours(self, origin: datetime, hours: int = HORIZON_HOURS) -> pd.DataFrame:
        """National weather forecast for `origin + 1 h ... origin + hours` (`time_utc` + `WEATHER_COLUMNS`)."""


def _target_hours(origin: datetime, hours: int) -> pd.DatetimeIndex:
    timestamp = pd.Timestamp(origin)
    if timestamp.tzinfo is None:
        raise ValueError("origin must be timezone-aware")
    if hours <= 0:
        raise ValueError("hours must be positive")
    timestamp = timestamp.tz_convert("UTC")
    if timestamp != timestamp.floor("h"):
        raise ValueError(f"origin must be on the hour, got {timestamp.isoformat()}")
    return pd.date_range(timestamp + pd.Timedelta(hours=1), periods=hours, freq="h", name=TIME_COLUMN)


def _is_timeout(exc: requests.RequestException) -> bool:
    """With retries mounted, a read timeout arrives as a `requests.ConnectionError` wrapping
    `MaxRetryError(reason=ReadTimeoutError)`, not as `requests.Timeout`; a timeout while reading the body, as a
    `ConnectionError` wrapping the `ReadTimeoutError` itself. In urllib3 `NewConnectionError` (refused, DNS failure)
    subclasses `ConnectTimeoutError`, so it is excluded, as `requests` does: that host is unreachable, not slow."""
    if isinstance(exc, requests.Timeout):
        return True
    wrapped = exc.args[0] if exc.args else None
    cause = getattr(wrapped, "reason", wrapped)  # `MaxRetryError` → its reason; a bare urllib3 error → itself
    return isinstance(cause, Urllib3TimeoutError) and not isinstance(cause, NewConnectionError)


def _default_session() -> requests.Session:
    # 429 is not retried and `Retry-After` is ignored: urllib3 sleeps for it with no upper bound, so a rate limit
    # (common from shared cloud IPs, as on Render) hung /forecast for minutes; it fails at once with its reason
    retry = Retry(total=RETRIES, backoff_factor=1, status_forcelist=(500, 502, 503, 504), allowed_methods=["GET"],
                  respect_retry_after_header=False)
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)  # same policy for any URL (tests use a local http server)
    return session


class OpenMeteoForecastClient:
    """Open-Meteo client: forecast per city (one request for all of them) and population-weighted mean."""

    def __init__(
        self,
        timeout_s: float = REQUEST_TIMEOUT_S,
        session: requests.Session | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._timeout_s = timeout_s
        self._session = session if session is not None else _default_session()
        self._clock = clock  # injectable: the served window depends on today's date

    def next_hours(self, origin: datetime, hours: int = HORIZON_HOURS) -> pd.DataFrame:
        """Raises `OriginOutOfRangeError` if the target hours fall outside the window Open-Meteo serves (checked
        before any request), `ExternalTimeoutError` on timeouts and `ExternalServiceError` on HTTP errors or
        incomplete responses."""
        target = _target_hours(origin, hours)
        self._check_window(target)
        payload = self._request(target)
        try:
            city_frames = self._parse(payload, target)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:  # a shape `_parse` does not check itself
            raise ExternalServiceError(f"Open-Meteo answer could not be read ({type(exc).__name__}: {exc})") from exc
        weights = pd.Series({city: values["weight"] for city, values in CITIES.items()})
        national = sum(frame * (weights[city] / weights.sum()) for city, frame in city_frames.items())
        logger.info("Weather forecast received for %s - %s", target[0].isoformat(), target[-1].isoformat())
        return national.reset_index()[[TIME_COLUMN, *WEATHER_COLUMNS]]

    def _check_window(self, target: pd.DatetimeIndex) -> None:
        now = pd.Timestamp(self._clock())
        today = (now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")).floor("D")  # naive = UTC
        first = today - pd.Timedelta(days=PAST_DAYS)
        last = today + pd.Timedelta(days=FUTURE_DAYS) - pd.Timedelta(hours=1)
        if target[0] < first or target[-1] > last:
            raise OriginOutOfRangeError(
                f"Open-Meteo only serves weather forecasts for target hours from {first:%Y-%m-%dT%H:%MZ} to "
                f"{last:%Y-%m-%dT%H:%MZ}; the origin {(target[0] - pd.Timedelta(hours=1)).isoformat()} is outside "
                "that window: use a recent origin (or update the dataset if the latest data is that old)"
            )

    def _request(self, target: pd.DatetimeIndex) -> Any:
        params = {
            "latitude": ",".join(str(city["latitude"]) for city in CITIES.values()),
            "longitude": ",".join(str(city["longitude"]) for city in CITIES.values()),
            "hourly": ",".join(WEATHER_COLUMNS),
            "timezone": "UTC",
            "start_hour": target[0].strftime(HOUR_FORMAT),
            "end_hour": target[-1].strftime(HOUR_FORMAT),
        }
        try:
            response = self._session.get(FORECAST_URL, params=params, timeout=self._timeout_s)
        except requests.RequestException as exc:
            if _is_timeout(exc):
                raise ExternalTimeoutError(
                    f"Open-Meteo did not answer within {self._timeout_s:g} s per attempt ({RETRIES} retries): {exc}"
                ) from exc
            raise ExternalServiceError(f"Open-Meteo could not be reached: {exc}") from exc
        if not response.ok:
            reason = self._reason(response)
            if response.status_code == 400 and OUT_OF_RANGE_REASON in reason:
                raise OriginOutOfRangeError(f"Open-Meteo cannot serve these hours: {reason}")
            raise ExternalServiceError(f"Open-Meteo answered {response.status_code}: {reason}")
        try:
            return response.json()
        except ValueError as exc:
            raise ExternalServiceError("Open-Meteo answered with invalid JSON") from exc

    @staticmethod
    def _reason(response: requests.Response) -> str:
        try:
            return str(response.json().get("reason", response.text))
        except ValueError:
            return response.text[:200]

    @staticmethod
    def _parse(payload: Any, target: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
        """One DataFrame per city indexed by `time_utc`, with every target hour and no NaN."""
        locations = payload if isinstance(payload, list) else [payload]
        if len(locations) != len(CITIES):
            raise ExternalServiceError(f"Open-Meteo returned {len(locations)} locations, expected {len(CITIES)}")

        frames = {}
        # The API returns locations in the same order as CITIES.values(), so we can zip them together
        for city, location in zip(CITIES, locations):
            hourly = location.get("hourly", {}) if isinstance(location, dict) else {}
            missing_columns = [column for column in ["time", *WEATHER_COLUMNS] if column not in hourly]
            if missing_columns:
                raise ExternalServiceError(f"Open-Meteo response for {city} misses {missing_columns}")
            index = pd.to_datetime(hourly["time"], format=HOUR_FORMAT).tz_localize("UTC").rename(TIME_COLUMN)
            frame = pd.DataFrame(
                {column: pd.to_numeric(pd.Series(hourly[column]), errors="coerce").to_numpy() for column in WEATHER_COLUMNS},
                index=index,
            )
            frame = frame[~frame.index.duplicated()].reindex(target)
            if frame.isna().any().any():
                hours_with_gaps = int(frame.isna().any(axis=1).sum())
                raise ExternalServiceError(f"Open-Meteo forecast for {city} is incomplete ({hours_with_gaps} hours)")
            frames[city] = frame
        return frames
