"""Error contract of the API: every error answers `ErrorResponse` (ARCHITECTURE §4.2).

Domain exceptions are translated here, so routes never catch them. Client errors (4xx) keep the exception's
message because it tells the caller what to fix; server errors (5xx) answer a fixed message and the real cause
is logged with the `request_id`. Unexpected exceptions become a 500 in `RequestContextMiddleware`.
"""

import json
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from energy_forecast.api.schemas import ErrorDetail, ErrorResponse
from energy_forecast.domain.errors import (
    DataLoadError,
    ExternalServiceError,
    ExternalTimeoutError,
    ForecastNotFoundError,
    InsufficientHistoryError,
    ModelNotFoundError,
    OriginOutOfRangeError,
    PipelineAlreadyRunningError,
    SummaryNotStoredError,
    ValidationError,
)
from energy_forecast.logging_config import get_logger

logger = get_logger("api")

INTERNAL_ERROR_CODE = "internal_error"
INTERNAL_ERROR_MESSAGE = "Unexpected error; report the request_id"
# Shown in validation messages; the rest is dropped to keep the body short
MAX_VALIDATION_ERRORS = 3

_HTTP_ERROR_CODES = {404: "not_found", 405: "method_not_allowed"}


class AppError(Exception):
    """Error raised by the API layer itself (e.g. 404 nothing stored yet, 401 bad token, 429 rate limited)."""

    def __init__(
        self, status_code: int, code: str, message: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers


@dataclass(frozen=True)
class _DomainErrorMapping:
    status_code: int
    code: str
    public_message: str | None  # None: the exception's own message is safe and useful to show


# Starlette picks the handler of the closest class in the exception's MRO, so subclasses
# (`SchemaError`) inherit their parent's mapping unless listed themselves.
DOMAIN_ERRORS: dict[type[Exception], _DomainErrorMapping] = {
    ValidationError: _DomainErrorMapping(422, "validation_error", None),
    OriginOutOfRangeError: _DomainErrorMapping(422, "origin_out_of_range", None),
    InsufficientHistoryError: _DomainErrorMapping(422, "insufficient_history", None),
    ForecastNotFoundError: _DomainErrorMapping(404, "forecast_not_found", None),
    SummaryNotStoredError: _DomainErrorMapping(409, "summary_not_stored", None),
    PipelineAlreadyRunningError: _DomainErrorMapping(409, "pipeline_running", None),
    # The dataset (path or URL) is an upstream of the API: its message may hold paths, so it stays in the log
    DataLoadError: _DomainErrorMapping(502, "dataset_unavailable", "The dataset could not be read"),
    ModelNotFoundError: _DomainErrorMapping(503, "model_unavailable", "No trained model is available"),
    ExternalServiceError: _DomainErrorMapping(502, "upstream_error", "An external service failed"),
    ExternalTimeoutError: _DomainErrorMapping(504, "upstream_timeout", "An external service did not answer in time"),
}


def error_response(
    request_id: str, status_code: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, request_id=request_id))
    return JSONResponse(body.model_dump(), status_code=status_code, headers=headers)


def request_id_of(request: Request) -> str:
    """Set by `RequestContextMiddleware` before any route or handler runs."""
    return request.state.request_id


async def _domain_error_handler(request: Request, exc: Exception) -> JSONResponse:
    mapping = next(DOMAIN_ERRORS[cls] for cls in type(exc).__mro__ if cls in DOMAIN_ERRORS)
    request_id = request_id_of(request)
    if mapping.public_message is None:
        message = str(exc)
    else:
        message = mapping.public_message
        logger.error("event=error code=%s request_id=%s cause=%s: %s",
                     mapping.code, request_id, type(exc).__name__, exc)
    return error_response(request_id, mapping.status_code, mapping.code, message)


async def _app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    return error_response(request_id_of(request), exc.status_code, exc.code, exc.message, headers=exc.headers)


async def _request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    parts = [f"{'.'.join(str(item) for item in error['loc'])}: {error['msg']}" for error in errors]
    message = "; ".join(parts[:MAX_VALIDATION_ERRORS])
    if len(parts) > MAX_VALIDATION_ERRORS:
        message += f" (+{len(parts) - MAX_VALIDATION_ERRORS} more)"
    return error_response(request_id_of(request), 422, "validation_error", message)


async def _http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Errors raised by the framework itself (unknown route, wrong method) get the same body.

    `AppError` messages are written for clients; an `HTTPException` detail may not be, so a 5xx one is logged
    and replaced by the fixed message, like the domain errors.
    """
    request_id = request_id_of(request)
    code = _HTTP_ERROR_CODES.get(exc.status_code, f"http_{exc.status_code}")
    detail = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail)
    if exc.status_code >= 500:
        logger.error("event=error code=%s request_id=%s cause=HTTPException: %s", code, request_id, detail)
        detail = INTERNAL_ERROR_MESSAGE
    return error_response(request_id, exc.status_code, code, detail, headers=exc.headers)


def register_error_handlers(app: FastAPI) -> None:
    for error_class in DOMAIN_ERRORS:
        app.add_exception_handler(error_class, _domain_error_handler)
    app.add_exception_handler(AppError, _app_error_handler)
    app.add_exception_handler(RequestValidationError, _request_validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)
