"""Domain contracts (Pydantic) that cross layers and are serialized to JSON."""

from datetime import datetime, timedelta
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from energy_forecast.domain.schema import HORIZON_HOURS


class DomainModel(BaseModel):
    """Common base: immutable, with no undeclared extra fields."""
    # `protected_namespaces=()` allows fields such as `model_version` without Pydantic warnings
    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())


# Where the forecast's weather came from: Open-Meteo's forecast; the observed weather of a week earlier when
# Open-Meteo was unavailable (step 6.0b, `domain/weather_fallback.py`); or Open-Meteo's forecast sent by the operator
# with `POST /pipeline/run`, fetched from another IP (step 6.0c, `domain/provided_weather.py`)
WeatherSource = Literal["open-meteo", "fallback", "provided"]


class HourlyPrediction(DomainModel):
    """Demand prediction for a target hour."""
    time_utc: datetime
    predicted_mw: float = Field(ge=0)


class Forecast(DomainModel):
    """24 h forecast from an origin. Same shape in `reports/forecast_<date>.json` and in `/forecast`."""
    origin: datetime
    predictions: tuple[HourlyPrediction, ...] = Field(min_length=HORIZON_HOURS, max_length=HORIZON_HOURS)
    model_version: str
    explanation: str | None = None
    provider: str | None = None
    ai_model: str | None = None
    # `None` only for forecasts stored before step 6.0b (all of them made with Open-Meteo)
    weather_source: WeatherSource | None = None

    @model_validator(mode="after")
    def _check_consecutive_utc_hours(self) -> Self:
        """UTC-aware datetimes and predictions in consecutive hours starting at `origin + 1 h`."""
        for label, value in (("origin", self.origin),
                             *((f"predictions[{i}].time_utc", p.time_utc) for i, p in enumerate(self.predictions))):
            if value.tzinfo is None or value.utcoffset() != timedelta(0):
                raise ValueError(f"{label} must be in UTC")
        for i, prediction in enumerate(self.predictions, start=1):
            expected = self.origin + timedelta(hours=i)
            if prediction.time_utc != expected:
                raise ValueError(
                    f"predictions[{i - 1}].time_utc must be {expected.isoformat()}, "
                    f"got {prediction.time_utc.isoformat()}"
                )
        return self


class HistoryHour(DomainModel):
    """Real demand and prediction for one UTC hour; either can be unknown (`None`)."""
    time_utc: datetime
    load_mw: float | None
    predicted_mw: float | None = Field(default=None, ge=0)


class History(DomainModel):
    """Hourly real demand next to the most recent prediction for each hour, between `start` and `end` (inclusive).

    `hours` has every stored observation hour (its demand may be unknown) plus the hours that only have a
    prediction (the future ones), in order.
    """
    start: datetime
    end: datetime
    hours: tuple[HistoryHour, ...]


class ForecastSummary(DomainModel):
    """Forecast data already computed by the domain; the LLM only writes them up.

    Times are in Madrid local time. The 24 hours usually span two local days: `is_holiday` / `is_weekend`
    are true if some hour of the period falls on a national holiday / weekend.
    `change_vs_last_week_pct` is `None` when the demand of the same hours a week earlier is unknown, and
    `model_mae_mw` when the saved model has no test metrics. `weather_source="fallback"`: the temperature is the one
    observed a week earlier, not a forecast.
    """
    period_start_local: datetime
    period_end_local: datetime
    peak_time_local: datetime
    peak_mw: float = Field(ge=0)
    valley_time_local: datetime
    valley_mw: float = Field(ge=0)
    mean_mw: float = Field(ge=0)
    change_vs_last_week_pct: float | None
    mean_temperature_c: float
    is_holiday: bool
    is_weekend: bool
    model_mae_mw: float | None = Field(default=None, ge=0)
    # Default for summaries stored before step 6.0b, all of them made with Open-Meteo
    weather_source: WeatherSource = "open-meteo"


class IngestionReport(DomainModel):
    """Result of an ingestion."""
    rows_in: int = Field(ge=0)
    rows_valid: int = Field(ge=0)
    rows_rejected: int = Field(ge=0)
    rows_written: int = Field(ge=0)


class ModelMetrics(DomainModel):
    """Metrics of a model on a set of hours (MAE and RMSE in MW, MAPE in %)."""
    mae: float = Field(ge=0)
    rmse: float = Field(ge=0)
    mape: float = Field(ge=0)


class TrainingResult(DomainModel):
    """Result of a training run: metrics per model and version of the persisted model.

    `best_model` is chosen by `validation_metrics` (fitted on train); `metrics` are the test metrics of each
    model fitted on train + validation, which is the persisted one. The test set is not used to choose.
    """
    model_version: str
    best_model: str
    validation_metrics: dict[str, ModelMetrics]
    metrics: dict[str, ModelMetrics]
    mae_by_hour: dict[int, float]
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    features: tuple[str, ...]


class LiveMetrics(DomainModel):
    """Error of the stored forecasts against the real demand ingested afterwards, over `[start, end]` (`/metrics`).

    Only "verified" hours count: those with a stored prediction (the most recent one per hour, as in `History`) and
    known real demand. With none yet, `metrics`, `mae_by_hour` and `mae_ratio` are `None`: not an error.
    `test_mae_mw` is the test MAE of the saved model (`None` without a model); `mae_ratio` = live MAE / test MAE.
    `model_versions` lists the models behind the verified hours, oldest first: after a retrain the window can mix
    several, and the last one is the most recent. `drift`: live MAE > 1.5 × test MAE over the hours of this window
    predicted by the **current** model (`current_model_*`); `None` without a test MAE or with fewer than 24 such hours
    (`domain.monitoring.is_drift`).
    """
    start: datetime
    end: datetime
    days: int = Field(ge=1)
    verified_hours: int = Field(ge=0)
    metrics: ModelMetrics | None
    mae_by_hour: dict[int, float] | None  # local hour (0-23) → MAE, only the hours with verified predictions
    test_mae_mw: float | None = Field(ge=0)
    mae_ratio: float | None = Field(ge=0)
    model_versions: tuple[str, ...]
    current_model_verified_hours: int = Field(ge=0)
    current_model_mae_mw: float | None = Field(ge=0)
    drift: bool | None


RunKind = Literal["ingest", "train", "forecast"]
RunStatus = Literal["running", "ok", "error"]
# When a pipeline run trains: auto = only if there is no model yet (training is the slow step) · always · never
TrainPolicy = Literal["auto", "always", "never"]


class PipelineRun(DomainModel):
    """One row of the run log (`pipeline_runs`), as the API shows it. `finished_at` is `None` while `running`;
    `error` is only the exception type of a failed run (e.g. `FileNotFoundError`; its message, which can hold local
    paths, stays in the database and the logs) and `None` otherwise. `rows_rejected`: rows an ingest quarantined
    (`rejected_observations`); 0 for train / forecast runs."""
    run_id: str
    kind: RunKind
    status: RunStatus
    started_at: datetime
    finished_at: datetime | None
    rows: int = Field(ge=0)
    rows_rejected: int = Field(default=0, ge=0)
    error: str | None


CheckStatus = Literal["ok", "degraded"]


class HealthCheck(DomainModel):
    """One check of `/health`. `detail` is a short fixed text for people (never a raw error message or a path)."""
    status: CheckStatus
    detail: str


class HealthChecks(DomainModel):
    model: HealthCheck
    database: HealthCheck
    last_pipeline_run: HealthCheck
    ai_provider: HealthCheck
    drift: HealthCheck


class HealthReport(DomainModel):
    """`degraded` if any check is."""
    status: CheckStatus
    checks: HealthChecks


class PipelineStatus(DomainModel):
    """`/pipeline/status`: the last run of each kind (`None` if it never ran) and the latest runs, newest first."""
    last: dict[RunKind, PipelineRun | None]
    runs: tuple[PipelineRun, ...]
