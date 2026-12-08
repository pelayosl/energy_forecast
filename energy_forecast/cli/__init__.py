"""Pipeline CLIs: `ingest`, `train`, `forecast`, plus `pipeline` and `bootstrap_data`, which chain them."""

import logging
import sys

from pydantic import ValidationError as ConfigError

from energy_forecast.config import Settings, load_settings
from energy_forecast.domain.errors import (
    DataLoadError,
    ExternalServiceError,
    InsufficientHistoryError,
    ModelNotFoundError,
    ValidationError,
)

# Exit codes
EXIT_OK = 0
EXIT_FAILURE = 1        # system or external service failure
EXIT_INPUT_ERROR = 2    # bad input: missing file, invalid schema, no trained model

# Errors caused by the input (data, model, origin), not by the system: fixing them needs other input, not a retry
INPUT_ERRORS = (DataLoadError, ValidationError, InsufficientHistoryError, ModelNotFoundError)


def exit_code_for(error: Exception, logger: logging.Logger) -> int:
    """Logs `error` and returns its exit code: 2 for an input error, 1 for an external service or anything else
    (only the unexpected ones get a traceback)."""
    if isinstance(error, INPUT_ERRORS):
        logger.error("Invalid input: %s", error)
        return EXIT_INPUT_ERROR
    if isinstance(error, ExternalServiceError):
        logger.error("External service unavailable: %s", error)
        return EXIT_FAILURE
    logger.error("Unexpected error", exc_info=error)
    return EXIT_FAILURE


def load_cli_settings() -> Settings | None:
    """`load_settings()`, or `None` after printing the error if the configuration is invalid (→ exit 2).

    It is printed to stderr because logging is not configured yet: its level comes from the settings.
    """
    try:
        return load_settings()
    except ConfigError as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return None
