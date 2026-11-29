"""Common logging configuration for CLIs and API."""

import logging
import re
from pathlib import Path
from typing import TextIO

# Example: 026-11-10 09:30:01,123 | INFO | energy_forecast.train | Model trained
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
REDACTED = "[REDACTED]"
# NVIDIA keys, bearer tokens and `key=value` pairs whose name looks secret (api_key, token, secret, password)
_SECRET_PATTERNS = (
    re.compile(r"nvapi-[A-Za-z0-9_-]+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)[\"']?\s*[=:]\s*[\"']?)[^\s\"'&,;)]+"),
)


def redact(text: str) -> str:
    """Hides key-like values; the safety net if a provider error ever echoes a credential."""
    text = _SECRET_PATTERNS[0].sub(REDACTED, text)
    for pattern in _SECRET_PATTERNS[1:]:
        text = pattern.sub(rf"\1{REDACTED}", text)  # keeps the name or `Bearer `, hides the value
    return text


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def setup_logging(level: str = "INFO", log_file: Path | None = None, stream: TextIO | None = None) -> None:
    """Sets up logging configuration for the application.
    Args:
        level (str): Logging level (e.g., "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL").
        log_file (Path | None): Optional path to a log file. If provided, logs will be written
        to this file in addition to the console.
        stream (TextIO | None): Stream of the console handler; `None` means stderr (the CLIs).
            The API passes `sys.stdout`.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler(stream)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    formatter = RedactingFormatter(LOG_FORMAT)
    for handler in handlers:
        handler.setFormatter(formatter)
    # force=True removes any existing logging configuration and applies the new one.
    # `basicConfig` keeps a handler's formatter when it already has one.
    logging.basicConfig(level=level, handlers=handlers, force=True)



def get_logger(name: str) -> logging.Logger:
    """Returns a named logger under the `energy_forecast` namespace."""
    return logging.getLogger(f"energy_forecast.{name}")
