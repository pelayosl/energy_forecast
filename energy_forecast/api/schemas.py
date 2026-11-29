"""HTTP contracts of the API. The `/forecast` response reuses `domain.models.Forecast` (ARCHITECTURE §4.2)."""

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, field_validator

# Outside these years pandas cannot hold the timestamps (and `astimezone` overflows near year 1): a 422, not a 500.
# Generous on purpose: the data window itself is checked by the service (`insufficient_history`).
MIN_ORIGIN_YEAR = 2000
MAX_ORIGIN_YEAR = 2100


class HealthResponse(BaseModel):
    status: str
    version: str
    ts: datetime


class ForecastRequest(BaseModel):
    # Unknown fields are a 422: a typo such as `explian` must not be silently ignored
    model_config = ConfigDict(extra="forbid")

    origin: datetime | None = None  # last known hour; `None` = the last hour with demand in the database
    explain: bool = True

    @field_validator("origin")
    @classmethod
    def origin_on_the_hour_in_utc(cls, origin: datetime | None) -> datetime | None:
        """Same rule as the `forecast` CLI: without a timezone it is UTC. Checked in UTC, so `+05:30` is caught."""
        if origin is None:
            return None
        if not MIN_ORIGIN_YEAR <= origin.year <= MAX_ORIGIN_YEAR:  # before converting: it can overflow
            raise ValueError(f"origin must be between the years {MIN_ORIGIN_YEAR} and {MAX_ORIGIN_YEAR}")
        origin = origin.replace(tzinfo=timezone.utc) if origin.tzinfo is None else origin.astimezone(timezone.utc)
        if (origin.minute, origin.second, origin.microsecond) != (0, 0, 0):
            raise ValueError("origin must be on the hour (in UTC)")
        return origin


class ErrorDetail(BaseModel):
    code: str  # stable, machine-readable (e.g. `insufficient_history`): clients branch on it, not on `message`
    message: str  # for people; 5xx errors give a fixed text, the real cause stays in the server log
    request_id: str  # same value as the `X-Request-ID` header and the access-log line


class ErrorResponse(BaseModel):
    """Body of every error response (ARCHITECTURE §4.2)."""

    error: ErrorDetail


# TODO (P. III): esquemas de `/history`, `/metrics` y `/pipeline/status`.
