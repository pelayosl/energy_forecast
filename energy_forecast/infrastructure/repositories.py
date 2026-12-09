"""Own persistence repositories: observations, predictions, pipeline runs and the quarantine of rejected rows."""

import json
import math
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol, get_args

import pandas as pd
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import Table, func, select, update
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Engine

from energy_forecast.domain.models import Forecast, ForecastSummary, HourlyPrediction, RunKind
from energy_forecast.domain.schema import (
    FLAG_COLUMNS,
    LOCAL_TIMEZONE,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    WEATHER_COLUMNS,
)
from energy_forecast.domain.validator import REJECTION_REASON_COLUMN
from energy_forecast.infrastructure.db import (
    forecast_summaries,
    forecast_weather_sources,
    forecasts,
    observations,
    pipeline_runs,
    predictions,
    rejected_observations,
)
from energy_forecast.logging_config import get_logger

logger = get_logger("repositories")

STORED_OBSERVATION_COLUMNS = [TIME_COLUMN, TARGET_COLUMN, *WEATHER_COLUMNS, *FLAG_COLUMNS]
PREDICTION_COLUMNS = ["run_id", "created_at", "origin", "target_time_utc", "predicted_mw", "model_version"]

RUN_KINDS: tuple[str, ...] = get_args(RunKind)
RUN_STATUS_RUNNING = "running"
RUN_FINAL_STATUSES = ("ok", "error")


class ObservationRepository(Protocol):
    """Hourly load and weather history (source of truth after ingestion)."""
    def upsert(self, observations: pd.DataFrame) -> int:
        """Inserts or updates by `time_utc`; returns the rows written."""

    def range(self, start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
        """Observations between `start` and `end` (both inclusive), sorted by `time_utc`."""

    def last_hours(self, hours: int, until: datetime | None = None) -> pd.DataFrame:
        """The last `hours` hours up to `until` (by default, the latest one with known load)."""

    def latest_time(self) -> datetime | None:
        """Latest `time_utc` with known load, or `None` if there is no data."""


class PredictionRepository(Protocol):
    """Issued forecasts, for history and monitoring."""
    def save(self, forecast: Forecast, summary: ForecastSummary | None = None) -> str:
        """Saves the 24 predictions, their explanation and the summary it is written from; returns the `run_id`."""

    def between(self, start: datetime, end: datetime) -> pd.DataFrame:
        """Predictions whose `target_time_utc` falls between `start` and `end` (both inclusive)."""

    def save_explanation(self, run_id: str, explanation: str, provider: str, ai_model: str | None) -> None:
        """Stores (or replaces) the explanation of a saved run; `ValueError` if the run does not exist."""

    def latest(self) -> Forecast | None:
        """The most recently saved run, with its explanation if it has one; `None` if there are no runs."""

    def latest_run(self, origin: datetime | None = None) -> "SavedForecast | None":
        """Like `latest`, plus its `run_id`; with `origin`, the most recent run of that origin."""


@dataclass(frozen=True)
class SavedForecast:
    """A stored run: its `run_id` (to update its explanation), the forecast as stored and its summary
    (`None` for runs saved before summaries were stored)."""
    run_id: str
    forecast: Forecast
    summary: ForecastSummary | None = None


class PipelineRunRepository(Protocol):
    """Log of ingestion, training and forecast runs."""
    def start(self, kind: str) -> str:
        """Records the start of a run; returns its `run_id`."""

    def finish(self, run_id: str, status: str, rows: int = 0, error: str | None = None) -> None:
        """Marks the run as finished (`ok` or `error`)."""

    def get(self, run_id: str) -> dict[str, Any] | None:
        """Returns the run as a dict, or `None` if it does not exist."""

    def recent(self, kind: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """The latest `limit` runs (of `kind`, if given), newest `started_at` first (runs with the same `started_at`
        in no particular order), as `get` returns them. `ValueError` for an unknown `kind` or `limit` < 1."""


class RejectedObservationRepository(Protocol):
    """Quarantine of the rows an ingestion rejected (step 4.4). Append-only: one set of rows per ingest run."""
    def save(self, run_id: str, rejected: pd.DataFrame) -> int:
        """Stores the `rejected` frame of `validate_observations` under `run_id`; returns the rows written.
        `KeyError` if it has no `rejection_reason` column."""

    def for_run(self, run_id: str) -> list[dict[str, Any]]:
        """The quarantined rows of a run by `row_index`: `{"row_index", "rejection_reason", "raw"}`, where `raw` is
        the original row (column → value as the source read it, `None` for a missing one, `"inf"` for infinity)."""

    def count_by_run(self, run_ids: Sequence[str]) -> dict[str, int]:
        """Quarantined rows of each given run (0 if it has none)."""


def _raw_value(value: Any) -> Any:
    """A source value → JSON without losing it: missing → `null`, ±inf → `"inf"` / `"-inf"` (JSON has no infinity),
    timestamps → ISO 8601 text, numpy scalars → Python numbers (floats keep every digit)."""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    if hasattr(value, "item"):  # numpy scalar
        value = value.item()
    if isinstance(value, float) and math.isinf(value):
        return str(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def rejected_records(rejected: pd.DataFrame) -> list[dict[str, Any]]:
    """`rejected` frame → `{"row_index", "rejection_reason", "raw"}` records, `raw` as JSON text. Shared with the
    in-memory fake, so both store exactly the same thing.

    `row_index` is the frame index: `validate_observations` sets it to the row's 0-based position in the source.
    `raw` holds every source column except the reason, with the values as the source read them (for a CSV, after
    pandas inferred the column types).
    """
    columns = [column for column in rejected.columns if column != REJECTION_REASON_COLUMN]
    return [
        {
            "row_index": int(index),
            "rejection_reason": str(row[REJECTION_REASON_COLUMN]),
            "raw": json.dumps({str(column): _raw_value(row[column]) for column in columns}, default=str),
        }
        for index, row in rejected.iterrows()
    ]


def _to_db_time(value: datetime) -> datetime:
    """tz-aware → naive UTC, as stored in the database. Naive values are assumed to be UTC already."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp.to_pydatetime()


def _from_db_time(value: datetime | None) -> datetime | None:
    """Naive UTC read from the database → tz-aware UTC."""
    return None if value is None else value.replace(tzinfo=timezone.utc)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def check_recent_arguments(kind: str | None, limit: int) -> None:
    """Shared by every `PipelineRunRepository.recent`, so they all reject the same arguments."""
    if kind is not None and kind not in RUN_KINDS:
        raise ValueError(f"Unknown run kind '{kind}', expected one of {RUN_KINDS}")
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")


def _upsert_statement(engine: Engine, table: Table, key_columns: list[str]):
    """`INSERT ... ON CONFLICT DO UPDATE` for SQLite and Postgres (both share the same SQLAlchemy API)."""
    dialects = {"sqlite": sqlite, "postgresql": postgresql}
    dialect = dialects.get(engine.dialect.name)
    if dialect is None:
        raise NotImplementedError(f"Upsert not supported for database '{engine.dialect.name}'")
    statement = dialect.insert(table)
    updated = {column.name: statement.excluded[column.name] for column in table.columns if column.name not in key_columns}
    return statement.on_conflict_do_update(index_elements=key_columns, set_=updated)


class SqlObservationRepository:
    """`ObservationRepository` over SQL."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def upsert(self, observations_frame: pd.DataFrame) -> int:
        """Idempotent write by `time_utc`: running the same ingestion twice does not duplicate rows.

        Expects the output of `validate_observations` (`time_local` is ignored: it is derived on read).
        """
        if observations_frame.empty:
            return 0
        frame = observations_frame[STORED_OBSERVATION_COLUMNS].copy()
        frame[TIME_COLUMN] = pd.to_datetime(frame[TIME_COLUMN], utc=True).dt.tz_localize(None)
        # NaN → None (SQL NULL); `to_dict` turns numpy scalars into native Python types
        records = frame.astype(object).where(frame.notna(), None).to_dict("records")

        with self._engine.begin() as connection:
            connection.execute(_upsert_statement(self._engine, observations, [TIME_COLUMN]), records)
        return len(records)

    def range(self, start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
        """Same columns and types as the output of `validate_observations`."""
        statement = select(observations).order_by(observations.c[TIME_COLUMN])
        if start is not None:
            statement = statement.where(observations.c[TIME_COLUMN] >= _to_db_time(start))
        if end is not None:
            statement = statement.where(observations.c[TIME_COLUMN] <= _to_db_time(end))

        with self._engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        return self._to_observation_frame(rows)

    def last_hours(self, hours: int, until: datetime | None = None) -> pd.DataFrame:
        """`hours` hourly slots ending at `until` (inclusive). Empty if there is no data."""
        if hours <= 0:
            raise ValueError("hours must be positive")
        until = until if until is not None else self.latest_time()
        if until is None:
            return self._to_observation_frame([])
        return self.range(start=until - timedelta(hours=hours - 1), end=until)

    def latest_time(self) -> datetime | None:
        statement = select(func.max(observations.c[TIME_COLUMN])).where(observations.c[TARGET_COLUMN].is_not(None))
        with self._engine.connect() as connection:
            return _from_db_time(connection.execute(statement).scalar_one())

    @staticmethod
    def _to_observation_frame(rows) -> pd.DataFrame:
        """Database rows → DataFrame with the same columns and types as `validate_observations`."""
        frame = pd.DataFrame(rows, columns=STORED_OBSERVATION_COLUMNS)
        frame[TIME_COLUMN] = pd.to_datetime(frame[TIME_COLUMN], utc=True)
        frame["time_local"] = frame[TIME_COLUMN].dt.tz_convert(LOCAL_TIMEZONE)
        frame[[TARGET_COLUMN, *WEATHER_COLUMNS]] = frame[[TARGET_COLUMN, *WEATHER_COLUMNS]].astype(float)
        frame[FLAG_COLUMNS] = frame[FLAG_COLUMNS].astype(int)
        return frame[REQUIRED_COLUMNS]


class SqlPredictionRepository:
    """`PredictionRepository` over SQL."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save(self, forecast: Forecast, summary: ForecastSummary | None = None) -> str:
        """`created_at` is strictly increasing, so "the latest run" is never a tie (the Windows clock of
        Python 3.12 ticks every ~16 ms, and two quick saves could otherwise get the same timestamp)."""
        run_id = uuid.uuid4().hex
        with self._engine.begin() as connection:  # one transaction: never predictions without their run
            previous = connection.execute(select(func.max(predictions.c.created_at))).scalar_one()
            created_at = _to_db_time(_now_utc())
            if previous is not None and created_at <= previous:
                created_at = previous + timedelta(microseconds=1)
            connection.execute(predictions.insert(), [
                {
                    "run_id": run_id,
                    "target_time_utc": _to_db_time(prediction.time_utc),
                    "created_at": created_at,
                    "origin": _to_db_time(forecast.origin),
                    "predicted_mw": prediction.predicted_mw,
                    "model_version": forecast.model_version,
                }
                for prediction in forecast.predictions
            ])
            connection.execute(forecasts.insert().values(
                run_id=run_id,
                origin=_to_db_time(forecast.origin),
                created_at=created_at,
                model_version=forecast.model_version,
                explanation=forecast.explanation,
                provider=forecast.provider,
                ai_model=forecast.ai_model,
            ))
            if forecast.weather_source is not None:
                connection.execute(forecast_weather_sources.insert().values(
                    run_id=run_id, weather_source=forecast.weather_source
                ))
            if summary is not None:
                connection.execute(forecast_summaries.insert().values(
                    run_id=run_id, summary=summary.model_dump_json()
                ))
        return run_id

    def save_explanation(self, run_id: str, explanation: str, provider: str, ai_model: str | None) -> None:
        text = {"explanation": explanation, "provider": provider, "ai_model": ai_model}
        with self._engine.begin() as connection:
            updated = connection.execute(update(forecasts).where(forecasts.c.run_id == run_id).values(**text))
            if updated.rowcount:
                return
            # A run saved before the `forecasts` table existed: create its row from the predictions
            first = connection.execute(
                select(predictions.c.origin, predictions.c.created_at, predictions.c.model_version)
                .where(predictions.c.run_id == run_id)
                .limit(1)
            ).first()
            if first is None:
                raise ValueError(f"Unknown run_id '{run_id}'")
            connection.execute(forecasts.insert().values(run_id=run_id, **first._asdict(), **text))

    def latest(self) -> Forecast | None:
        saved = self.latest_run()
        return None if saved is None else saved.forecast

    def latest_run(self, origin: datetime | None = None) -> SavedForecast | None:
        """The run is taken from `predictions`, so runs saved before the `forecasts` table existed are found too."""
        latest = select(predictions.c.run_id)
        if origin is not None:
            latest = latest.where(predictions.c.origin == _to_db_time(origin))
        latest = latest.order_by(predictions.c.created_at.desc(), predictions.c.run_id.desc()).limit(1)
        statement = (
            select(predictions, forecasts.c.explanation, forecasts.c.provider, forecasts.c.ai_model,
                   forecast_summaries.c.summary, forecast_weather_sources.c.weather_source)
            .outerjoin(forecasts, forecasts.c.run_id == predictions.c.run_id)
            .outerjoin(forecast_summaries, forecast_summaries.c.run_id == predictions.c.run_id)
            .outerjoin(forecast_weather_sources, forecast_weather_sources.c.run_id == predictions.c.run_id)
            .where(predictions.c.run_id == latest.scalar_subquery())
            .order_by(predictions.c.target_time_utc)
        )
        with self._engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        if not rows:
            return None
        first = rows[0]
        forecast = Forecast(
            origin=_from_db_time(first["origin"]),
            predictions=tuple(
                HourlyPrediction(time_utc=_from_db_time(row["target_time_utc"]), predicted_mw=row["predicted_mw"])
                for row in rows
            ),
            model_version=first["model_version"],
            explanation=first["explanation"],
            provider=first["provider"],
            ai_model=first["ai_model"],
            weather_source=first["weather_source"],
        )
        return SavedForecast(run_id=first["run_id"], forecast=forecast, summary=self._read_summary(first))

    @staticmethod
    def _read_summary(row) -> ForecastSummary | None:
        """A summary stored with an older shape of `ForecastSummary` is read as missing (`/explain` then answers
        409), so a contract change never breaks reading the forecast itself (`/forecast/latest`)."""
        if row["summary"] is None:
            return None
        try:
            return ForecastSummary.model_validate_json(row["summary"])
        except PydanticValidationError as exc:
            logger.warning("Stored summary of run %s no longer matches ForecastSummary (%d errors): ignored",
                           row["run_id"], exc.error_count())
            return None

    def between(self, start: datetime, end: datetime) -> pd.DataFrame:
        """Used by monitoring (Project III) and `/history`. Datetimes are returned as tz-aware UTC."""
        statement = (
            select(predictions)
            .where(predictions.c.target_time_utc.between(_to_db_time(start), _to_db_time(end)))
            .order_by(predictions.c.created_at, predictions.c.target_time_utc)
        )
        with self._engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()

        frame = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
        for column in ("created_at", "origin", "target_time_utc"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        frame["predicted_mw"] = frame["predicted_mw"].astype(float)
        return frame


class SqlPipelineRunRepository:
    """`PipelineRunRepository` over SQL. `clock` gives the start/finish times (tests pass a fake one)."""

    def __init__(self, engine: Engine, clock: Callable[[], datetime] = _now_utc) -> None:
        self._engine = engine
        self._clock = clock

    def start(self, kind: str) -> str:
        if kind not in RUN_KINDS:
            raise ValueError(f"Unknown run kind '{kind}', expected one of {RUN_KINDS}")
        run_id = uuid.uuid4().hex
        with self._engine.begin() as connection:
            connection.execute(
                pipeline_runs.insert().values(
                    run_id=run_id,
                    kind=kind,
                    status=RUN_STATUS_RUNNING,
                    started_at=_to_db_time(self._clock()),
                    rows=0,
                )
            )
        return run_id

    def finish(self, run_id: str, status: str, rows: int = 0, error: str | None = None) -> None:
        if status not in RUN_FINAL_STATUSES:
            raise ValueError(f"Unknown run status '{status}', expected one of {RUN_FINAL_STATUSES}")
        statement = (
            update(pipeline_runs)
            .where(pipeline_runs.c.run_id == run_id)
            .values(status=status, finished_at=_to_db_time(self._clock()), rows=rows, error=error)
        )
        with self._engine.begin() as connection:
            if connection.execute(statement).rowcount == 0:
                raise ValueError(f"Unknown run_id '{run_id}'")

    def get(self, run_id: str) -> dict[str, Any] | None:
        statement = select(pipeline_runs).where(pipeline_runs.c.run_id == run_id)
        with self._engine.connect() as connection:
            row = connection.execute(statement).mappings().first()
        return None if row is None else self._run(row)

    def recent(self, kind: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        check_recent_arguments(kind, limit)
        statement = select(pipeline_runs).order_by(pipeline_runs.c.started_at.desc()).limit(limit)
        if kind is not None:
            statement = statement.where(pipeline_runs.c.kind == kind)
        with self._engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        return [self._run(row) for row in rows]

    @staticmethod
    def _run(row) -> dict[str, Any]:
        run = dict(row)
        run["started_at"] = _from_db_time(run["started_at"])
        run["finished_at"] = _from_db_time(run["finished_at"])
        return run


class SqlRejectedObservationRepository:
    """`RejectedObservationRepository` over SQL."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save(self, run_id: str, rejected: pd.DataFrame) -> int:
        records = [{"run_id": run_id, **record} for record in rejected_records(rejected)]
        if not records:
            return 0
        with self._engine.begin() as connection:
            connection.execute(rejected_observations.insert(), records)
        return len(records)

    def for_run(self, run_id: str) -> list[dict[str, Any]]:
        table = rejected_observations
        statement = (
            select(table.c.row_index, table.c.rejection_reason, table.c.raw)
            .where(table.c.run_id == run_id)
            .order_by(table.c.row_index, table.c.id)
        )
        with self._engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        return [{**row, "raw": json.loads(row["raw"])} for row in rows]

    def count_by_run(self, run_ids: Sequence[str]) -> dict[str, int]:
        if not run_ids:
            return {}
        table = rejected_observations
        statement = (
            select(table.c.run_id, func.count())
            .where(table.c.run_id.in_(list(run_ids)))
            .group_by(table.c.run_id)
        )
        with self._engine.connect() as connection:
            found = {run_id: count for run_id, count in connection.execute(statement)}
        return {run_id: found.get(run_id, 0) for run_id in run_ids}
