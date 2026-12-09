"""HTTP contracts of the API (ARCHITECTURE §4.2).

Responses that already are domain contracts reuse them: `Forecast` (`/forecast`, `/forecast/latest`, and inside
`/pipeline/run`), `History` (`/history`) and `TrainingResult` (`/model`).
"""

from datetime import datetime, timezone
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from energy_forecast.domain.models import CheckStatus, Forecast, HealthChecks, IngestionReport, TrainPolicy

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
    """Always 200: a `degraded` service keeps serving (Render must not restart it); `checks` say what is wrong."""
    status: CheckStatus  # `degraded` if any check is
    version: str
    ts: datetime
    checks: HealthChecks


def _on_the_hour(origin: datetime) -> datetime:
    """Checked in UTC (after `_to_utc`), so `10:00+05:30` is caught."""
    if (origin.minute, origin.second, origin.microsecond) != (0, 0, 0):
        raise ValueError("must be on the hour (in UTC)")
    return origin


# An hour of the data (a forecast origin, a weather row): UTC and on the hour
UtcHour = Annotated[UtcDatetime, AfterValidator(_on_the_hour)]
Origin = UtcHour


class ForecastRequest(BaseModel):
    # Unknown fields are a 422: a typo such as `explian` must not be silently ignored
    model_config = ConfigDict(extra="forbid")

    origin: Origin | None = None  # last known hour; `None` = the last hour with demand in the database
    explain: bool = True


class ExplainRequest(BaseModel):
    """Only an origin: the forecast to explain is always the stored one, never numbers sent by the client."""
    model_config = ConfigDict(extra="forbid")

    origin: Origin | None = None  # `None` = the latest stored forecast


class ExplainResponse(BaseModel):
    origin: datetime  # which stored forecast was explained (useful when the request had no origin)
    explanation: str
    provider: str
    ai_model: str | None


MAX_WEATHER_HOURS = 7 * 24  # far more than `forecast_from_here` sends; bounds the body


class WeatherHour(BaseModel):
    """One hour of Open-Meteo's national weather forecast, as `WeatherForecastClient.next_hours` returns it."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    time_utc: UtcHour
    temperature_2m: float
    relative_humidity_2m: float
    wind_speed_10m: float
    shortwave_radiation: float
    precipitation: float


def _hours_once(weather: list[WeatherHour]) -> list[WeatherHour]:
    """Checked here, before the run ingests anything: which value of a repeated hour is right is unknown."""
    seen: set[datetime] = set()
    for hour in weather:
        if hour.time_utc in seen:
            raise ValueError(f"the hour {hour.time_utc.isoformat()} appears more than once")
        seen.add(hour.time_utc)
    return weather


class PipelineRunRequest(BaseModel):
    """Options of the scheduled run; an empty body means the defaults (as the daily workflow sends it)."""
    model_config = ConfigDict(extra="forbid")

    train: TrainPolicy = "auto"  # auto: only if there is no model · always · never
    explain: bool = True
    # Step 6.0c: Open-Meteo's forecast fetched from another IP (`forecast_from_here`) when Render's is refused. It
    # replaces the call to Open-Meteo; it must cover the 24 hours after the origin the run reaches after ingesting.
    weather: Annotated[list[WeatherHour], AfterValidator(_hours_once)] | None = Field(
        default=None, min_length=24, max_length=MAX_WEATHER_HOURS)


class PipelineRunResponse(BaseModel):
    """What the run did: the same contracts as the steps on their own."""
    ingestion: IngestionReport
    trained_model_version: str | None  # `null`: no training this run (the existing model was kept)
    forecast: Forecast


class ErrorDetail(BaseModel):
    code: str  # stable, machine-readable (e.g. `insufficient_history`): clients branch on it, not on `message`
    message: str  # for people; 5xx errors give a fixed text, the real cause stays in the server log
    request_id: str  # same value as the `X-Request-ID` header and the access-log line


class ErrorResponse(BaseModel):
    """Body of every error response (ARCHITECTURE §4.2)."""

    error: ErrorDetail

