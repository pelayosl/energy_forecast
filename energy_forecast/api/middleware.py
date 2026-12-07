"""Request context: `request_id`, one access-log line per request and the 500 for unexpected errors.

Plain ASGI middleware instead of `BaseHTTPMiddleware`: it sees every response, including the 500 it builds
itself. A catch-all `Exception` handler would run outside the user middleware, so that 500 would have no
`X-Request-ID` header and no access-log line.
"""

import re
import time
import uuid
from urllib.parse import quote

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from energy_forecast.api.errors import INTERNAL_ERROR_CODE, INTERNAL_ERROR_MESSAGE, error_response
from energy_forecast.logging_config import get_logger

logger = get_logger("api")

REQUEST_ID_HEADER = "X-Request-ID"
# An incoming id is reused only if it cannot forge log lines (no spaces, `=`, `;` or newlines)
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
# The client is named by the first token of its User-Agent (`energy-forecast-dashboard/0.1.0`, `curl/8.7.1`,
# `Mozilla/5.0`), never the whole header. Only a `product/version` shape is logged, anything else as `-`: it
# cannot forge a field, and a secret pasted into the wrong header is not written out
_SAFE_CLIENT = re.compile(r"[A-Za-z][A-Za-z0-9._-]{0,47}/[A-Za-z0-9._-]{1,16}")


def _loggable_path(scope: Scope) -> str:
    """Percent-encodes the decoded path again, so `%0A`, spaces or `=` cannot forge log lines or fields."""
    return quote(scope["path"], safe="/:@!$&'()*+,;")


def _client_name(scope: Scope) -> str:
    tokens = (Headers(scope=scope).get("user-agent") or "").split(maxsplit=1)
    return tokens[0] if tokens and _SAFE_CLIENT.fullmatch(tokens[0]) else "-"


def _incoming_request_id(scope: Scope) -> str | None:
    value = Headers(scope=scope).get(REQUEST_ID_HEADER)
    return value if value is not None and _SAFE_REQUEST_ID.fullmatch(value) else None


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _incoming_request_id(scope) or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id  # read as `request.state.request_id`
        path = _loggable_path(scope)
        client = _client_name(scope)
        started = time.perf_counter()
        status_code: int | None = None  # stays None if no response was sent (e.g. the client disconnected)

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            logger.exception("event=unhandled_error method=%s path=%s request_id=%s",
                             scope["method"], path, request_id)
            if status_code is not None:
                raise  # part of the body is already sent: let the server close the connection
            response = error_response(request_id, 500, INTERNAL_ERROR_CODE, INTERNAL_ERROR_MESSAGE)
            await response(scope, receive, send_with_request_id)
        finally:
            # Method, path and the client's name: never whole headers (Authorization), query strings or bodies
            latency_ms = (time.perf_counter() - started) * 1000
            logger.info("event=request method=%s path=%s status=%s latency_ms=%.1f request_id=%s client=%s",
                        scope["method"], path, status_code if status_code is not None else "-", latency_ms,
                        request_id, client)
