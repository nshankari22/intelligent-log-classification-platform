from __future__ import annotations

import json
import logging

import pytest
import structlog

from logclf.core.logging import configure_logging, get_logger, truncate


@pytest.fixture(autouse=True)
def _reset_structlog() -> None:
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()


def test_json_output_includes_context_and_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json_output=True)
    structlog.contextvars.bind_contextvars(request_id="req-123")

    get_logger("test").info("classified", route="ml", latency_ms=12.5)

    line = capsys.readouterr().err.strip().splitlines()[-1]
    event = json.loads(line)
    assert event["event"] == "classified"
    assert event["route"] == "ml"
    assert event["request_id"] == "req-123"
    assert event["level"] == "info"
    assert "timestamp" in event


def test_stdlib_loggers_use_the_same_format(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json_output=True)
    logging.getLogger("uvicorn.error").info("server started")
    event = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert event["event"] == "server started"
    assert event["logger"] == "uvicorn.error"


def test_level_filtering(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING", json_output=True)
    get_logger("test").info("hidden")
    get_logger("test").warning("shown")
    output = capsys.readouterr().err
    assert "hidden" not in output
    assert "shown" in output


def test_invalid_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid log level"):
        configure_logging("LOUD")


@pytest.mark.parametrize(
    ("text", "limit", "expected"),
    [
        ("short", 10, "short"),
        ("exactly10!", 10, "exactly10!"),
        ("a" * 15, 10, "aaaaaaaaaa...(+5 chars)"),
        ("anything", 0, ""),
    ],
)
def test_truncate(text: str, limit: int, expected: str) -> None:
    assert truncate(text, limit) == expected
