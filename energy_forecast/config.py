"""Application configuration"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

PROJECT_DIR = Path(__file__).parents[1]
SQLITE_PREFIX = "sqlite:///"
# `DATASET_PATH` values that are read as URLs (the same ones `CsvDatasetSource` accepts), not as local paths
DATASET_URL_PREFIXES = ("http://", "https://", "file://")
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"  # D13
AIMockMode = Literal["ok", "down", "timeout"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
# Other names `logging` accepts for the same levels
_LOG_LEVEL_ALIASES = {"WARN": "WARNING", "FATAL": "CRITICAL"}


class Settings(BaseSettings):
    """Immutable configuration.
    Secrets (`NVIDIA_API_KEY`) only come from environment or `.env`, never in code.
    """
    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env", env_file_encoding="utf-8", frozen=True, extra="ignore",
        # Validation errors would print the raw input (every field, secrets included, before `SecretStr` masks
        # them) in CLI output, build logs and startup tracebacks; the message alone says what is wrong
        hide_input_in_errors=True,
    )

    dataset_path: str = "data/energy_weather_es_hourly.csv"
    # `repr=False`: a Postgres URL carries the password (Neon); it is still read normally where it is needed
    database_url: str = Field(default="sqlite:///data/energy.db", repr=False)
    model_path: Path = Path("models/model.joblib")
    reports_dir: Path = Path("reports")
    ai_provider: Literal["mock", "nvidia"] = "mock"
    # Only with the mock provider: `down` / `timeout` make it fail, to demo and test the failure paths without network
    ai_mock_mode: AIMockMode = "ok"
    # `SecretStr`: the key is shown as '**********' in reprs, logs and errors; `.get_secret_value()` reads it
    nvidia_api_key: SecretStr | None = None
    nvidia_model: str = DEFAULT_NVIDIA_MODEL
    log_level: LogLevel = "INFO"
    # Bearer token of `POST /pipeline/run` (the scheduled run, D3); unset or blank = the endpoint is disabled
    pipeline_token: SecretStr | None = None

    @field_validator("pipeline_token", mode="before")
    @classmethod
    def clean_token(cls, value: object) -> object:
        """Stripped, since HTTP strips the header value too (a pasted trailing newline would never match);
        `PIPELINE_TOKEN=` (as in `.env.example`) means "not configured", never an empty token to match."""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def upper_log_level(cls, value: object) -> object:
        """`LOG_LEVEL=info` works too; an unknown level fails here (exit 2), not in `logging` (a traceback)."""
        if not isinstance(value, str):
            return value
        level = value.strip().upper()
        return _LOG_LEVEL_ALIASES.get(level, level)

    # Field validators run before the model is frozen, so they can return a transformed value.
    @field_validator("model_path", "reports_dir")
    @classmethod
    def resolve_path(cls, path: Path) -> Path:
        """Relative paths are resolved against `PROJECT_DIR`; absolute paths are kept."""
        return path if path.is_absolute() else PROJECT_DIR / path

    @field_validator("dataset_path")
    @classmethod
    def resolve_dataset_path(cls, location: str) -> str:
        """Same as `resolve_path`, but URLs are kept as they are."""
        if location.startswith(DATASET_URL_PREFIXES) or Path(location).is_absolute():
            return location
        return str(PROJECT_DIR / location)

    @field_validator("database_url")
    @classmethod
    def resolve_sqlite_path(cls, url: str) -> str:
        """Only relative SQLite URLs are rewritten; other databases (e.g. Postgres) are kept."""
        if not url.startswith(SQLITE_PREFIX):
            return url
        if make_url(url).database in (None, "", ":memory:"):  # in-memory: no file to resolve
            return url
        db_path = Path(url.removeprefix(SQLITE_PREFIX))
        if db_path.is_absolute():
            return url
        return f"{SQLITE_PREFIX}{(PROJECT_DIR / db_path).as_posix()}"

    # Mode "after" receives the already validated instance (`self`)
    @model_validator(mode="after")
    def check_nvidia_config(self) -> Self:
        """The real NVIDIA provider (D13) needs an API key and a model id."""
        if self.ai_provider == "nvidia":
            if self.nvidia_api_key is None or not self.nvidia_api_key.get_secret_value().strip():
                raise ValueError("NVIDIA_API_KEY is required when ai_provider is 'nvidia'")
            if not self.nvidia_model.strip():
                raise ValueError("NVIDIA_MODEL is required when ai_provider is 'nvidia'")
        return self


def load_settings() -> Settings:
    """Returns the application's configuration (single source of truth)."""
    return Settings()
