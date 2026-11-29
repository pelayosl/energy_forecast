"""Contratos HTTP propios de la API. La respuesta de `/forecast` reutiliza `domain.models.Forecast` (§7)."""

from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    ts: datetime


class ForecastRequest(BaseModel):
    origin: datetime | None = None
    explain: bool = True


class ErrorDetail(BaseModel):
    code: str  # stable, machine-readable (e.g. `insufficient_history`): clients branch on it, not on `message`
    message: str  # for people; 5xx errors give a fixed text, the real cause stays in the server log
    request_id: str  # same value as the `X-Request-ID` header and the access-log line


class ErrorResponse(BaseModel):
    """Body of every error response (ARCHITECTURE §4.2)."""

    error: ErrorDetail


# TODO (P. III): esquemas de `/history`, `/metrics` y `/pipeline/status`.
