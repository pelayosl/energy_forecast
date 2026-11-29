"""Tests for `logging_config`."""

import io
import logging

import pytest

from energy_forecast.logging_config import LOG_FORMAT, get_logger, redact, setup_logging


pytestmark = pytest.mark.usefixtures("restore_root_logger")


def test_sets_level_and_format():
    setup_logging("DEBUG")

    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert root.handlers[0].formatter._fmt == LOG_FORMAT


def test_calling_twice_does_not_duplicate_handlers():
    setup_logging()
    setup_logging()

    assert len(logging.getLogger().handlers) == 1


def test_writes_to_log_file_creating_its_folder(tmp_path):
    log_file = tmp_path / "logs" / "run.log"

    setup_logging(log_file=log_file)
    get_logger("test").info("hello log")
    for handler in logging.getLogger().handlers:
        handler.flush()

    content = log_file.read_text(encoding="utf-8")
    assert "INFO | energy_forecast.test | hello log" in content


def test_invalid_level_raises():
    with pytest.raises(ValueError):
        setup_logging("NOT_A_LEVEL")


def test_get_logger_uses_project_namespace():
    assert get_logger("train").name == "energy_forecast.train"


def test_console_handler_writes_to_the_given_stream():
    stream = io.StringIO()

    setup_logging(stream=stream)
    get_logger("test").info("to the stream")

    assert "INFO | energy_forecast.test | to the stream" in stream.getvalue()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("key nvapi-abcDEF_123-xyz rejected", "key [REDACTED] rejected"),
        ("Authorization: Bearer abc.def-123", "Authorization: Bearer [REDACTED]"),
        ("GET /x?api_key=abc123&page=2", "GET /x?api_key=[REDACTED]&page=2"),
        ("{'token': 'abc123'}", "{'token': '[REDACTED]'}"),
        ("PIPELINE_TOKEN=abc123 secret: s3cr3t", "PIPELINE_TOKEN=[REDACTED] secret: [REDACTED]"),
        ("no secrets here: tokens are counted", "no secrets here: tokens are counted"),
    ],
)
def test_redact_hides_key_like_values(raw, expected):
    assert redact(raw) == expected


def test_log_lines_and_tracebacks_are_redacted():
    stream = io.StringIO()
    setup_logging(stream=stream)

    try:
        raise RuntimeError("provider refused nvapi-real-looking-key-123")
    except RuntimeError:
        get_logger("test").exception("call failed with Bearer abc.def")

    output = stream.getvalue()
    assert "nvapi-real-looking-key-123" not in output
    assert "abc.def" not in output
    assert "Traceback" in output  # only the values are hidden, not the traceback
