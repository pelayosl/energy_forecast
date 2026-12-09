"""Database connection and schema (SQLAlchemy Core).

Datetimes are stored as naive UTC (`DateTime` without timezone) so the same schema works in SQLite,
which has no timezone type, and in Postgres. The repositories convert them back to tz-aware UTC.
"""

import sqlite3
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, Integer, MetaData, String, Table, Text, create_engine, make_url
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool

from energy_forecast.domain.schema import FLAG_COLUMNS, TARGET_COLUMN, TIME_COLUMN, WEATHER_COLUMNS

OBSERVATIONS_TABLE = "observations"
PREDICTIONS_TABLE = "predictions"
PIPELINE_RUNS_TABLE = "pipeline_runs"
FORECASTS_TABLE = "forecasts"
FORECAST_SUMMARIES_TABLE = "forecast_summaries"
FORECAST_WEATHER_SOURCES_TABLE = "forecast_weather_sources"
REJECTED_OBSERVATIONS_TABLE = "rejected_observations"

metadata = MetaData()

# One row per hour. `time_local` is not stored: it is derived from `time_utc` when reading.
observations = Table(
    OBSERVATIONS_TABLE,
    metadata,
    Column(TIME_COLUMN, DateTime, primary_key=True),
    Column(TARGET_COLUMN, Float, nullable=True),  # NaN (blackout, out of range) is stored as NULL
    *[Column(column, Float, nullable=True) for column in WEATHER_COLUMNS],
    *[Column(column, Integer, nullable=False) for column in FLAG_COLUMNS],
)

# One row per predicted hour; the 24 rows of a forecast share `run_id`.
predictions = Table(
    PREDICTIONS_TABLE,
    metadata,
    Column("run_id", String(32), primary_key=True),
    Column("target_time_utc", DateTime, primary_key=True),
    Column("created_at", DateTime, nullable=False),
    Column("origin", DateTime, nullable=False),
    Column("predicted_mw", Float, nullable=False),
    Column("model_version", String(64), nullable=False),
)

# One row per forecast run (same `run_id` as its 24 `predictions` rows): what the forecast said besides the
# numbers. Added in Project III; runs saved before it have predictions but no row here (read as no explanation).
forecasts = Table(
    FORECASTS_TABLE,
    metadata,
    Column("run_id", String(32), primary_key=True),
    Column("origin", DateTime, nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("model_version", String(64), nullable=False),
    Column("explanation", Text, nullable=True),
    # Text, not String(n): both come from configuration, and Postgres would reject a longer model id
    Column("provider", Text, nullable=True),
    Column("ai_model", Text, nullable=True),
)

# The `ForecastSummary` each run was explained from (JSON), so `/explain` can write a new text from the same
# figures without calling Open-Meteo again. Its own table (not a column of `forecasts`): `init_schema` creates
# missing tables but cannot add columns to the `forecasts` table that existing databases already have.
forecast_summaries = Table(
    FORECAST_SUMMARIES_TABLE,
    metadata,
    Column("run_id", String(32), primary_key=True),
    Column("summary", Text, nullable=False),
)

# Where each forecast's weather came from (step 6.0b): "open-meteo", "fallback" (the observed weather of a week
# earlier) or "provided" (sent with `POST /pipeline/run`, step 6.0c). Its own table for the same reason as `forecast_summaries`; runs saved before 6.0b have no row.
forecast_weather_sources = Table(
    FORECAST_WEATHER_SOURCES_TABLE,
    metadata,
    Column("run_id", String(32), primary_key=True),
    Column("weather_source", String(16), nullable=False),
)

# Quarantine (step 4.4): the rows an ingestion rejected, as they came from the source. Append-only: each ingest
# re-reads the whole CSV, so a row still wrong upstream is quarantined again under the new `run_id`.
rejected_observations = Table(
    REJECTED_OBSERVATIONS_TABLE,
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(32), nullable=False, index=True),  # the ingest run of `pipeline_runs`
    Column("row_index", Integer, nullable=False),  # 0-based position of the row in the source (header excluded)
    Column("rejection_reason", String(32), nullable=False),
    Column("raw", Text, nullable=False),  # the original row as JSON: its values may not fit typed columns
)

pipeline_runs = Table(
    PIPELINE_RUNS_TABLE,
    metadata,
    Column("run_id", String(32), primary_key=True),
    Column("kind", String(16), nullable=False),
    Column("status", String(16), nullable=False),
    Column("started_at", DateTime, nullable=False),
    Column("finished_at", DateTime, nullable=True),
    Column("rows", Integer, nullable=False, default=0),
    Column("error", Text, nullable=True),
)


POSTGRES_BACKENDS = ("postgresql", "postgres")
POSTGRES_DRIVER = "psycopg"  # psycopg 3 (`requirements.txt`)


def create_db_engine(database_url: str, read_only: bool = False) -> Engine:
    """Creates the engine from `DATABASE_URL`: SQLite locally, Postgres (Neon) when deployed (step 5.4b).

    For a SQLite file, its folder is created if it does not exist, and connections are not pooled (`NullPool`):
    each one is closed when released, so no open file handles are left behind if the engine is never
    disposed (e.g. in a CLI). Opening a SQLite connection is cheap.

    `read_only` (for `/health`): a SQLite file is opened in `mode=ro` and nothing is created, neither the folder
    nor the file, so connecting fails if the database does not exist yet. Other databases are not changed.

    Postgres URLs without a driver use psycopg 3, and connections are checked before use (`pool_pre_ping`).
    """
    url = make_url(database_url)
    if url.get_backend_name() == "sqlite" and url.database not in (None, "", ":memory:"):
        path = Path(url.database).resolve()
        if read_only:
            return create_engine(
                "sqlite://", poolclass=NullPool,
                creator=lambda: sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, check_same_thread=False),
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, poolclass=NullPool) # NullPool closes the connection when released
    if url.get_backend_name() in POSTGRES_BACKENDS:
        # `postgresql://` / `postgres://` (as Neon and most providers give it) → the installed psycopg 3 driver.
        # SQLAlchemy only knows `postgresql`, so the `postgres` alias is renamed even with an explicit driver.
        driver = url.get_driver_name() if "+" in url.drivername else POSTGRES_DRIVER
        url = url.set(drivername=f"postgresql+{driver}")
        # A free Postgres (Neon) suspends when idle and drops open connections: test each one on checkout.
        # Bounded pool (well under Neon's limit) with a short wait: a busy pool fails in 10 s instead of 30 s
        return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5, pool_timeout=10)
    return create_engine(url)


def init_schema(engine: Engine) -> None:
    """Creates the tables if they do not exist (safe to call more than once)."""
    metadata.create_all(engine)
