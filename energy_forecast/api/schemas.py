"""HTTP contracts of the API (ARCHITECTURE §4.2).

Responses that already are domain contracts reuse them: `Forecast` (`/forecast`, `/forecast/latest`), `History`
(`/history`) and `TrainingResult` (`/model`).
"""

from datetime import datetime, timezone
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, field_validator

# Outside these years pandas cannot hold the timestamps (and `astimezone` overflows near year 1): a 422, not a 500.
# Generous on purpose: the data window itself is checked by the services (`insufficient_history`, `/history` limits).
MIN_YEAR = 2000
MAX_YEAR = 2100


def _to_utc(value: datetime) -> datetime:
    """Without a timezone it is UTC (as in the database and the `forecast` CLI); with one, converted to UTC."""
    if not MIN_YEAR <= value.year <= MAX_YEAR:  # before converting: it can overflow
        raise ValueError(f"must be between the years {MIN_YEAR} and {MAX_YEAR}")
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


# Every datetime the API receives, in the body or the query string
UtcDatetime = Annotated[datetime, AfterValidator(_to_utc)]


class HealthResponse(BaseModel):
    status: str
    version: str
    ts: datetime


class ForecastRequest(BaseModel):
    # Unknown fields are a 422: a typo such as `explian` must not be silently ignored
    model_config = ConfigDict(extra="forbid")

    origin: UtcDatetime | None = None  # last known hour; `None` = the last hour with demand in the database
    explain: bool = True

    @field_validator("origin")
    @classmethod
    def origin_on_the_hour(cls, origin: datetime | None) -> datetime | None:
        """Checked once in UTC (`UtcDatetime` runs first), so `10:00+05:30` is caught."""
        if origin is not None and (origin.minute, origin.second, origin.microsecond) != (0, 0, 0):
            raise ValueError("origin must be on the hour (in UTC)")
        return origin


class ErrorDetail(BaseModel):
    code: str  # stable, machine-readable (e.g. `insufficient_history`): clients branch on it, not on `message`
    message: str  # for people; 5xx errors give a fixed text, the real cause stays in the server log
    request_id: str  # same value as the `X-Request-ID` header and the access-log line


class ErrorResponse(BaseModel):
    """Body of every error response (ARCHITECTURE §4.2)."""

    error: ErrorDetail


# TODO (2.1, 2.2): schemas of `/metrics` and `/pipeline/status`.
