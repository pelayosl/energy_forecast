"""Error contract of the API (DEVELOPMENT_PLAN §3, ARCHITECTURE §4.2).

Every error answers `{"error": {"code", "message", "request_id"}}`, the `request_id` is also in the
`X-Request-ID` header and in the one access-log line per request, and 5xx responses never expose internals.
A test-only router raises each error, so these tests do not depend on the real endpoints.
"""

import logging

import pytest
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

from energy_forecast.api.app import create_app
from energy_forecast.api.errors import AppError
from energy_forecast.config import Settings
from energy_forecast.domain.errors import (
    ExternalServiceError,
    ExternalTimeoutError,
    ForecastNotFoundError,
    InsufficientHistoryError,
    ModelNotFoundError,
    SchemaError,
    ValidationError,
)

pytestmark = pytest.mark.usefixtures("restore_root_logger")

SECRET = "nvapi-not-a-real-key-0123456789abcdef"
INTERNAL_DETAIL = f"https://integrate.api.nvidia.com refused key {SECRET}"

ERRORS: dict[str, Exception] = {
    "insufficient_history": InsufficientHistoryError("There are no observations in the database: run `ingest` first"),
    "validation": ValidationError("load_mw must be >= 0"),
    "schema": SchemaError("Missing columns: ['load_mw']"),
    "forecast_not_found": ForecastNotFoundError("No forecast stored for origin 2026-10-08T00:00:00+00:00"),
    "model_not_found": ModelNotFoundError(f"No model at C:/models/model.joblib ({INTERNAL_DETAIL})"),
    "external_service": ExternalServiceError(f"NVIDIA API request failed: {INTERNAL_DETAIL}"),
    "external_timeout": ExternalTimeoutError(f"Open-Meteo timed out: {INTERNAL_DETAIL}"),
    "app_error": AppError(409, "pipeline_running", "A pipeline run is already in progress"),
    "http_500": HTTPException(500, detail=f"database locked: {INTERNAL_DETAIL}"),
    "http_dict_detail": HTTPException(400, detail={"field": "origin"}),
    "unexpected": RuntimeError(f"boom: {INTERNAL_DETAIL}"),
}


class Payload(BaseModel):
    value: int


class WidePayload(BaseModel):
    a: int
    b: int
    c: int
    d: int


def _test_router() -> APIRouter:
    router = APIRouter(prefix="/test")

    @router.get("/ok")
    def ok() -> dict[str, bool]:
        return {"ok": True}

    @router.get("/raise/{name}")
    def raise_error(name: str) -> dict[str, bool]:
        raise ERRORS[name]

    @router.post("/echo")
    def echo(payload: Payload) -> Payload:
        return payload

    @router.post("/wide")
    def wide(payload: WidePayload) -> WidePayload:
        return payload

    @router.get("/broken-stream")
    def broken_stream() -> StreamingResponse:
        def chunks():
            yield b"first chunk"
            raise RuntimeError("failed mid-stream")

        return StreamingResponse(chunks())

    return router


@pytest.fixture
def client() -> TestClient:
    # Built in the fixture: `create_app` configures logging, and pytest re-attaches `caplog` after setup.
    app = create_app(Settings(_env_file=None))
    app.include_router(_test_router())
    # `raise_server_exceptions` stays on: an error that escaped the app's own handling would fail the test.
    return TestClient(app)


def _assert_error_body(response, code: str) -> dict:
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]
    return body["error"]


@pytest.mark.parametrize(
    ("name", "status_code", "code"),
    [
        ("insufficient_history", 422, "insufficient_history"),
        ("validation", 422, "validation_error"),
        ("schema", 422, "validation_error"),  # subclass of ValidationError
        ("forecast_not_found", 404, "forecast_not_found"),  # not the route 404 `not_found`
    ],
)
def test_client_errors_keep_the_domain_message(client, name, status_code, code):
    response = client.get(f"/test/raise/{name}")

    assert response.status_code == status_code
    error = _assert_error_body(response, code)
    assert error["message"] == str(ERRORS[name])


@pytest.mark.parametrize(
    ("name", "status_code", "code"),
    [
        ("model_not_found", 503, "model_unavailable"),
        ("external_service", 502, "upstream_error"),
        ("external_timeout", 504, "upstream_timeout"),  # subclass of ExternalServiceError, own code
        ("unexpected", 500, "internal_error"),
        ("http_500", 500, "http_500"),  # framework-style errors follow the same 5xx rule
    ],
)
def test_server_errors_hide_internal_details(client, name, status_code, code):
    response = client.get(f"/test/raise/{name}")

    assert response.status_code == status_code
    _assert_error_body(response, code)
    for leaked in (SECRET, "nvidia.com", "model.joblib", "boom", "Traceback"):
        assert leaked not in response.text


def test_app_error_uses_its_own_status_code_and_message(client):
    response = client.get("/test/raise/app_error")

    assert response.status_code == 409
    error = _assert_error_body(response, "pipeline_running")
    assert error["message"] == "A pipeline run is already in progress"


def test_non_string_http_detail_is_sent_as_json(client):
    response = client.get("/test/raise/http_dict_detail")

    assert response.status_code == 400
    error = _assert_error_body(response, "http_400")
    assert error["message"] == '{"field": "origin"}'


def test_invalid_request_body_is_422_with_the_field_in_the_message(client):
    response = client.post("/test/echo", json={"value": "not a number"})

    assert response.status_code == 422
    error = _assert_error_body(response, "validation_error")
    assert "body.value" in error["message"]


def test_validation_message_lists_the_first_errors_only(client):
    response = client.post("/test/wide", json={})

    error = _assert_error_body(response, "validation_error")
    assert error["message"].count("Field required") == 3
    assert error["message"].endswith("(+1 more)")


def test_malformed_json_is_422(client):
    response = client.post("/test/echo", content=b"{not json", headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    _assert_error_body(response, "validation_error")


def test_unknown_route_is_404_with_the_uniform_body(client):
    response = client.get("/does-not-exist")

    assert response.status_code == 404
    _assert_error_body(response, "not_found")


def test_wrong_method_is_405_and_keeps_the_allow_header(client):
    response = client.delete("/test/ok")

    assert response.status_code == 405
    _assert_error_body(response, "method_not_allowed")
    assert "GET" in response.headers["Allow"]


def test_successful_responses_also_carry_a_request_id(client):
    response = client.get("/test/ok")

    assert response.status_code == 200
    assert response.headers["X-Request-ID"]


def test_each_request_gets_a_different_request_id(client):
    first = client.get("/test/ok").headers["X-Request-ID"]
    second = client.get("/test/ok").headers["X-Request-ID"]

    assert first != second


def test_valid_incoming_request_id_is_reused(client):
    response = client.get("/test/raise/validation", headers={"X-Request-ID": "dashboard-1234.abc_DEF"})

    assert response.headers["X-Request-ID"] == "dashboard-1234.abc_DEF"
    assert response.json()["error"]["request_id"] == "dashboard-1234.abc_DEF"


@pytest.mark.parametrize("incoming", ["a" * 65, "has space", "semi;colon", "event=fake status=200", ""])
def test_unsafe_incoming_request_id_is_replaced(client, incoming):
    response = client.get("/test/ok", headers={"X-Request-ID": incoming})

    request_id = response.headers["X-Request-ID"]
    assert request_id
    assert request_id != incoming


def _access_log_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("event=request ")]


def test_one_access_log_line_per_request(client, caplog):
    caplog.set_level(logging.INFO, logger="energy_forecast")

    response = client.get("/test/ok")

    [line] = _access_log_lines(caplog)
    assert "method=GET" in line
    assert "path=/test/ok" in line
    assert "status=200" in line
    assert "latency_ms=" in line
    assert f"request_id={response.headers['X-Request-ID']}" in line


def test_path_cannot_forge_log_lines_or_fields(client, caplog):
    caplog.set_level(logging.INFO, logger="energy_forecast")

    client.get("/x%0Aevent=request method=POST path=/admin status=200")

    [line] = _access_log_lines(caplog)
    assert "\n" not in line
    assert line.count("status=") == 1
    assert "path=/x%0Aevent%3Drequest%20method%3DPOST" in line


def test_unexpected_error_is_logged_with_its_request_id_and_traceback(client, caplog):
    caplog.set_level(logging.INFO, logger="energy_forecast")

    response = client.get("/test/raise/unexpected")

    request_id = response.headers["X-Request-ID"]
    [line] = _access_log_lines(caplog)
    assert "status=500" in line
    [error] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert request_id in error.getMessage()
    assert error.exc_info is not None  # the traceback goes to the log, not to the client


def test_error_after_the_response_started_is_not_answered_twice(client, caplog):
    caplog.set_level(logging.INFO, logger="energy_forecast")

    # The status line is already sent, so there is no clean 500 to give: the error reaches the server
    with pytest.raises(RuntimeError, match="failed mid-stream"):
        client.get("/test/broken-stream")

    [line] = _access_log_lines(caplog)
    assert "status=200" in line
    assert any(r.levelno == logging.ERROR for r in caplog.records)


def test_server_errors_log_the_real_cause_with_the_request_id(client, caplog):
    caplog.set_level(logging.INFO, logger="energy_forecast")

    response = client.get("/test/raise/external_service")

    [error] = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert response.headers["X-Request-ID"] in error.getMessage()
    assert "NVIDIA API request failed" in error.getMessage()


def test_logs_never_contain_headers_or_query_strings(client, caplog):
    caplog.set_level(logging.DEBUG, logger="energy_forecast")

    client.get(
        f"/test/ok?token={SECRET}",
        headers={"Authorization": f"Bearer {SECRET}", "X-Api-Key": SECRET},
    )

    # Only the app's loggers: the test client (httpx) logs the full URL it requested on its own side
    app_messages = [r.getMessage() for r in caplog.records if r.name.startswith("energy_forecast")]
    assert _access_log_lines(caplog)
    assert not any(SECRET in message for message in app_messages)


@pytest.mark.parametrize("user_agent, logged", [
    ("energy-forecast-dashboard/0.1.0", "energy-forecast-dashboard/0.1.0"),
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/140.0", "Mozilla/5.0"),  # only the first token
    ("x=y status=200", "-"),  # `=` could forge a field: not logged
    ("sk-live-4f9a8b7c6d5e", "-"),  # not a product/version: could be a secret pasted in the wrong header
    ("testclient", "-"),
    ("a" * 65, "-"),  # too long to be a client name
    ("", "-"),
])
def test_access_log_names_the_client_from_the_user_agent(client, caplog, user_agent, logged):
    """Evidence of who called (e.g. the dashboard), without logging a header as a whole (ARCHITECTURE §4.2)."""
    caplog.set_level(logging.INFO, logger="energy_forecast")

    client.get("/test/ok", headers={"User-Agent": user_agent})

    [line] = _access_log_lines(caplog)
    assert line.endswith(f" client={logged}")
    assert line.count("=") == 7  # event method path status latency_ms request_id client
