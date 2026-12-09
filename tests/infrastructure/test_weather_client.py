"""Tests of `infrastructure.weather_client` with a fake HTTP session (no network).

The real API was checked by hand (step 3.1); `test_open_meteo_real_request` repeats that check and is
marked `integration`, so CI skips it.
"""

from datetime import datetime, timedelta, timezone

import http.server
import threading
import time

import pandas as pd
import pytest
import requests
from urllib3.exceptions import MaxRetryError, NameResolutionError, NewConnectionError, ReadTimeoutError

from energy_forecast.domain.errors import ExternalServiceError, ExternalTimeoutError, OriginOutOfRangeError
from energy_forecast.domain.schema import HORIZON_HOURS, WEATHER_COLUMNS
from energy_forecast.infrastructure.weather_client import CITIES, FORECAST_URL, OpenMeteoForecastClient
from tests.fakes import FakeWeatherForecastClient

ORIGIN = datetime(2026, 11, 12, 0, 0, tzinfo=timezone.utc)
# Fixed clock: the served window moves with "now", so tests must not depend on the real date
NOW = datetime(2026, 11, 13, 5, 30, tzinfo=timezone.utc)
# With NOW on 2026-11-13: first target hour 2026-08-13 00:00 (92 days back), last 2026-11-27 23:00 (15 days ahead)
EARLIEST_ORIGIN = datetime(2026, 8, 12, 23, 0, tzinfo=timezone.utc)
LATEST_ORIGIN = datetime(2026, 11, 26, 23, 0, tzinfo=timezone.utc)
CITY_TEMPERATURES = {"Madrid": 10.0, "Barcelona": 20.0, "Valencia": 30.0, "Sevilla": 40.0, "Bilbao": 0.0}
# 0.30·10 + 0.25·20 + 0.15·30 + 0.15·40 + 0.15·0 = 18.5
EXPECTED_TEMPERATURE = 18.5


def city_payload(temperature: float, origin: datetime = ORIGIN, hours: int = HORIZON_HOURS) -> dict:
    """One location of the Open-Meteo answer, as the API returns it with `timezone=UTC`."""
    times = pd.date_range(origin + timedelta(hours=1), periods=hours, freq="h")
    hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
    for column in WEATHER_COLUMNS:
        hourly[column] = [1.0] * hours
    hourly["temperature_2m"] = [temperature] * hours
    return {"latitude": 0.0, "longitude": 0.0, "hourly": hourly}


def full_payload(origin: datetime = ORIGIN) -> list[dict]:
    return [city_payload(CITY_TEMPERATURES[city], origin) for city in CITIES]


class FakeResponse:
    def __init__(self, payload=None, status_code: int = 200, text: str = "") -> None:
        self._payload = payload
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


class FakeSession:
    """Records the requests and returns `response`, or raises `error`."""

    def __init__(self, response: FakeResponse | None = None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error
        self.requests: list[tuple[str, dict, float]] = []

    def get(self, url, params=None, timeout=None):
        self.requests.append((url, params, timeout))
        if self._error is not None:
            raise self._error
        return self._response


def client_with(response: FakeResponse | None = None, error: Exception | None = None):
    session = FakeSession(response, error)
    return OpenMeteoForecastClient(timeout_s=5, session=session, clock=lambda: NOW), session


# ---------------------------------------------------------------- happy path


def test_next_hours_returns_24_hours_after_origin():
    client, _ = client_with(FakeResponse(full_payload()))

    forecast = client.next_hours(ORIGIN)

    assert list(forecast.columns) == ["time_utc", *WEATHER_COLUMNS]
    assert len(forecast) == HORIZON_HOURS
    assert forecast["time_utc"].iloc[0] == pd.Timestamp(ORIGIN) + pd.Timedelta(hours=1)
    assert forecast["time_utc"].iloc[-1] == pd.Timestamp(ORIGIN) + pd.Timedelta(hours=HORIZON_HOURS)
    assert str(forecast["time_utc"].dt.tz) == "UTC"


def test_next_hours_is_the_population_weighted_mean_of_the_cities():
    client, _ = client_with(FakeResponse(full_payload()))

    forecast = client.next_hours(ORIGIN)

    assert forecast["temperature_2m"].tolist() == pytest.approx([EXPECTED_TEMPERATURE] * HORIZON_HOURS)
    assert forecast["wind_speed_10m"].tolist() == pytest.approx([1.0] * HORIZON_HOURS)


def test_request_asks_for_every_city_and_the_exact_hours_in_utc():
    client, session = client_with(FakeResponse(full_payload()))

    client.next_hours(ORIGIN)

    url, params, timeout = session.requests[0]
    assert url == FORECAST_URL
    assert timeout == 5
    assert len(params["latitude"].split(",")) == len(CITIES)
    assert params["hourly"].split(",") == WEATHER_COLUMNS
    assert params["timezone"] == "UTC"
    assert (params["start_hour"], params["end_hour"]) == ("2026-11-12T01:00", "2026-11-13T00:00")


def test_origin_in_another_timezone_is_converted_to_utc():
    madrid = timezone(timedelta(hours=1))
    client, session = client_with(FakeResponse(full_payload()))

    client.next_hours(datetime(2026, 11, 12, 1, 0, tzinfo=madrid))  # = 00:00 UTC

    assert session.requests[0][1]["start_hour"] == "2026-11-12T01:00"


def test_extra_hours_in_the_answer_are_ignored():
    payload = [city_payload(CITY_TEMPERATURES[city], origin=ORIGIN - timedelta(hours=5), hours=40) for city in CITIES]
    client, _ = client_with(FakeResponse(payload))

    forecast = client.next_hours(ORIGIN)

    assert len(forecast) == HORIZON_HOURS
    assert forecast["time_utc"].iloc[0] == pd.Timestamp(ORIGIN) + pd.Timedelta(hours=1)


# ---------------------------------------------------------------- errors


def test_network_errors_raise_external_service_error():
    """Timeouts are a subclass with their own message and status: `test_timeouts_raise_external_timeout_error`."""
    client, _ = client_with(error=requests.ConnectionError("no route to host"))

    with pytest.raises(ExternalServiceError, match="could not be reached"):
        client.next_hours(ORIGIN)


def test_http_error_includes_open_meteo_reason():
    reason = {"error": True, "reason": "Cannot initialize WeatherVariable from invalid String value"}
    client, _ = client_with(FakeResponse(reason, status_code=400))

    with pytest.raises(ExternalServiceError, match="400: Cannot initialize WeatherVariable"):
        client.next_hours(ORIGIN)


def test_server_error_without_json_raises():
    client, _ = client_with(FakeResponse(None, status_code=503, text="Service Unavailable"))

    with pytest.raises(ExternalServiceError, match="503: Service Unavailable"):
        client.next_hours(ORIGIN)


def test_invalid_json_raises():
    client, _ = client_with(FakeResponse(None, status_code=200))

    with pytest.raises(ExternalServiceError, match="invalid JSON"):
        client.next_hours(ORIGIN)


def test_missing_city_raises():
    client, _ = client_with(FakeResponse(full_payload()[:-1]))

    with pytest.raises(ExternalServiceError, match="4 locations, expected 5"):
        client.next_hours(ORIGIN)


def test_missing_variable_raises():
    payload = full_payload()
    del payload[2]["hourly"]["precipitation"]
    client, _ = client_with(FakeResponse(payload))

    with pytest.raises(ExternalServiceError, match=r"Valencia misses \['precipitation'\]"):
        client.next_hours(ORIGIN)


def test_missing_hours_raise():
    payload = full_payload()
    payload[0] = city_payload(10.0, hours=20)
    client, _ = client_with(FakeResponse(payload))

    with pytest.raises(ExternalServiceError, match="Madrid is incomplete"):
        client.next_hours(ORIGIN)


def test_null_values_raise():
    payload = full_payload()
    payload[1]["hourly"]["shortwave_radiation"][3] = None
    client, _ = client_with(FakeResponse(payload))

    with pytest.raises(ExternalServiceError, match="Barcelona is incomplete"):
        client.next_hours(ORIGIN)


@pytest.mark.parametrize("change", [
    lambda payload: payload[0]["hourly"].update(time=["2026-11-13 10h"] * HORIZON_HOURS),   # unknown time format
    lambda payload: payload[2]["hourly"].update(temperature_2m=["warm"] * HORIZON_HOURS),  # not a number
    lambda payload: payload[3].update(hourly="nothing"),                                   # not an object
], ids=["time-format", "not-a-number", "not-an-object"])
def test_a_malformed_answer_is_an_external_service_error(change):
    # Step 6.0b: any answer the client cannot read must reach the fallback, not end the run with a 500
    payload = full_payload()
    change(payload)
    client, _ = client_with(FakeResponse(payload))

    with pytest.raises(ExternalServiceError):
        client.next_hours(ORIGIN)


@pytest.mark.parametrize(
    "origin",
    [datetime(2026, 11, 12, 0, 0), ORIGIN + timedelta(minutes=30)],
    ids=["naive", "not-on-the-hour"],
)
def test_invalid_origin_raises_before_any_request(origin):
    client, session = client_with(FakeResponse(full_payload()))

    with pytest.raises(ValueError, match="origin"):
        client.next_hours(origin)

    assert session.requests == []


# ---------------------------------------------------------------- timeouts (504) vs other failures (502)


def _retried_read_timeout() -> requests.ConnectionError:
    """What `requests` raises for a read timeout once urllib3 retries are mounted (checked against a silent
    socket): a `ConnectionError` wrapping `MaxRetryError(reason=ReadTimeoutError)`, not a `requests.Timeout`."""
    reason = ReadTimeoutError(None, FORECAST_URL, "Read timed out. (read timeout=5)")
    return requests.ConnectionError(MaxRetryError(None, FORECAST_URL, reason=reason))


def _body_read_timeout() -> requests.ConnectionError:
    """A timeout while reading the body (`iter_content`): the `ReadTimeoutError` itself, no `MaxRetryError`."""
    return requests.ConnectionError(ReadTimeoutError(None, FORECAST_URL, "Read timed out."))


def _unreachable(reason) -> requests.ConnectionError:
    return requests.ConnectionError(MaxRetryError(None, FORECAST_URL, reason=reason))


@pytest.mark.parametrize(
    "error",
    [requests.Timeout("read timed out"), requests.ConnectTimeout("connect timed out"), _retried_read_timeout(),
     _body_read_timeout()],
    ids=["timeout", "connect-timeout", "read-timeout-after-retries", "body-read-timeout"],
)
def test_timeouts_raise_external_timeout_error(error):
    client, _ = client_with(error=error)

    with pytest.raises(ExternalTimeoutError, match="did not answer within 5 s"):
        client.next_hours(ORIGIN)


@pytest.mark.parametrize(
    "error",
    [requests.ConnectionError("no route to host"),
     # urllib3 makes these subclasses of `ConnectTimeoutError`: still "unreachable", not "slow" (checked on 2.8)
     _unreachable(NewConnectionError(None, "Failed to establish a new connection: [Errno 111] refused")),
     _unreachable(NameResolutionError("api.open-meteo.com", None, OSError("getaddrinfo failed")))],
    ids=["plain", "refused", "dns-failure"],
)
def test_a_connection_error_is_not_a_timeout(error):
    client, _ = client_with(error=error)

    with pytest.raises(ExternalServiceError) as raised:
        client.next_hours(ORIGIN)

    assert not isinstance(raised.value, ExternalTimeoutError)


# ---------------------------------------------------------------- window that Open-Meteo serves (422, not 502)


@pytest.mark.parametrize(
    "origin",
    [EARLIEST_ORIGIN - timedelta(hours=1), datetime(2024, 1, 1, tzinfo=timezone.utc),
     LATEST_ORIGIN + timedelta(hours=1)],
    ids=["one-hour-too-old", "years-old", "too-far-ahead"],
)
def test_origin_outside_the_served_window_raises_before_any_request(origin):
    client, session = client_with(FakeResponse(full_payload()))

    with pytest.raises(OriginOutOfRangeError, match="2026-08-13T00:00.*2026-11-27T23:00"):
        client.next_hours(origin)

    assert session.requests == []


@pytest.mark.parametrize("origin", [EARLIEST_ORIGIN, LATEST_ORIGIN], ids=["earliest", "latest"])
def test_origins_at_the_edges_of_the_window_are_requested(origin):
    client, session = client_with(FakeResponse(full_payload(origin)))

    forecast = client.next_hours(origin)

    assert len(forecast) == HORIZON_HOURS
    assert len(session.requests) == 1


def test_a_naive_clock_is_read_as_utc():
    session = FakeSession(FakeResponse(full_payload()))
    client = OpenMeteoForecastClient(session=session, clock=lambda: NOW.replace(tzinfo=None))

    assert len(client.next_hours(ORIGIN)) == HORIZON_HOURS
    with pytest.raises(OriginOutOfRangeError):
        client.next_hours(EARLIEST_ORIGIN - timedelta(hours=1))


def test_open_meteo_out_of_range_answer_is_an_origin_error():
    """Safety net if Open-Meteo's window shrinks below ours: its 400 means the origin, not a broken upstream."""
    reason = "Parameter 'start_hour' is out of allowed range from 2026-08-29 to 2026-12-15"
    client, _ = client_with(FakeResponse({"error": True, "reason": reason}, status_code=400))

    with pytest.raises(OriginOutOfRangeError, match="out of allowed range"):
        client.next_hours(ORIGIN)


def test_other_open_meteo_client_errors_stay_upstream_errors():
    client, _ = client_with(FakeResponse({"error": True, "reason": "Cannot initialize WeatherVariable"}, 400))

    with pytest.raises(ExternalServiceError) as raised:
        client.next_hours(ORIGIN)

    assert not isinstance(raised.value, OriginOutOfRangeError)


# ---------------------------------------------------------------- fake


def test_fake_moves_the_fixed_values_to_the_requested_hours(weather_forecast_24h):
    fake = FakeWeatherForecastClient(weather_forecast_24h)

    forecast = fake.next_hours(ORIGIN)

    assert list(forecast.columns) == ["time_utc", *WEATHER_COLUMNS]
    assert forecast["time_utc"].iloc[0] == pd.Timestamp(ORIGIN) + pd.Timedelta(hours=1)
    assert forecast["temperature_2m"].tolist() == weather_forecast_24h["temperature_2m"].tolist()
    assert fake.origins == [ORIGIN]


def test_fake_can_simulate_a_failure():
    fake = FakeWeatherForecastClient(error=ExternalServiceError("down"))

    with pytest.raises(ExternalServiceError):
        fake.next_hours(ORIGIN)


# ---------------------------------------------------------------- real API


@pytest.mark.integration
def test_open_meteo_real_request():
    origin = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    forecast = OpenMeteoForecastClient().next_hours(origin)

    assert len(forecast) == HORIZON_HOURS
    assert forecast[WEATHER_COLUMNS].notna().all().all()
    assert forecast["temperature_2m"].between(-20, 50).all()


# ---------------------------------------------------------------- rate limits (found in the first Render deploy)


class _RateLimitedOpenMeteo(http.server.BaseHTTPRequestHandler):
    """Open-Meteo from a shared cloud IP: 429 with a long `Retry-After`. Counts the requests it receives."""
    requests_seen = 0

    def do_GET(self):
        type(self).requests_seen += 1
        body = b'{"error": true, "reason": "Hourly API request limit exceeded. Please try again in the next hour."}'
        self.send_response(429)
        self.send_header("Retry-After", "8")  # short, so a client that still honours it fails the test in seconds
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def rate_limited_url(monkeypatch):
    _RateLimitedOpenMeteo.requests_seen = 0
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RateLimitedOpenMeteo)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # The real session (retries included) against a local server instead of api.open-meteo.com
    monkeypatch.setattr("energy_forecast.infrastructure.weather_client.FORECAST_URL",
                        f"http://127.0.0.1:{server.server_port}/v1/forecast")
    yield
    server.shutdown()
    server.server_close()


def test_a_rate_limit_fails_at_once_with_its_reason_instead_of_waiting_for_retry_after(rate_limited_url):
    # Arrange: on Render, urllib3 slept for the 429's `Retry-After` (no upper bound), so /forecast hung for minutes
    client = OpenMeteoForecastClient(clock=lambda: ORIGIN + timedelta(hours=1))
    started = time.monotonic()

    # Act
    with pytest.raises(ExternalServiceError) as error:
        client.next_hours(ORIGIN)

    # Assert: one request, no sleep, and the reason says which limit was hit
    assert time.monotonic() - started < 5
    assert _RateLimitedOpenMeteo.requests_seen == 1
    assert "429" in str(error.value) and "Hourly API request limit exceeded" in str(error.value)
