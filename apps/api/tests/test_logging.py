"""Tests for structured JSON logging utilities."""

import json
import logging
import sys
from unittest.mock import patch

import pytest

from apps.api.langgraph_helper.util.logging import (
    JsonFormatter,
    get_logger,
    setup_logging,
)


class TestJsonFormatter:
    """Tests for the JsonFormatter class."""

    def _make_record(
        self,
        msg: str = "test message",
        level: int = logging.INFO,
        name: str = "test.logger",
        **kwargs: object,
    ) -> logging.LogRecord:
        record = logging.LogRecord(
            name=name,
            level=level,
            pathname="test.py",
            lineno=42,
            msg=msg,
            args=(),
            exc_info=None,
        )
        for k, v in kwargs.items():
            setattr(record, k, v)
        return record

    def test_outputs_valid_json(self) -> None:
        """Formatted output should be valid JSON."""
        formatter = JsonFormatter()
        record = self._make_record()
        output = formatter.format(record)
        parsed = json.loads(output)
        assert isinstance(parsed, dict)

    def test_contains_timestamp(self) -> None:
        """Output should contain an ISO-format timestamp."""
        formatter = JsonFormatter()
        record = self._make_record()
        parsed = json.loads(formatter.format(record))
        assert "timestamp" in parsed
        assert "T" in parsed["timestamp"]  # ISO format check

    def test_contains_level(self) -> None:
        """Output should contain the log level name."""
        formatter = JsonFormatter()
        record = self._make_record(level=logging.WARNING)
        parsed = json.loads(formatter.format(record))
        assert parsed["level"] == "WARNING"

    def test_contains_logger_name(self) -> None:
        """Output should contain the logger name."""
        formatter = JsonFormatter()
        record = self._make_record(name="my.module")
        parsed = json.loads(formatter.format(record))
        assert parsed["logger"] == "my.module"

    def test_contains_message(self) -> None:
        """Output should contain the log message."""
        formatter = JsonFormatter()
        record = self._make_record(msg="hello world")
        parsed = json.loads(formatter.format(record))
        assert parsed["message"] == "hello world"

    def test_contains_module_and_function(self) -> None:
        """Output should contain module and function info."""
        formatter = JsonFormatter()
        record = self._make_record()
        record.funcName = "my_func"
        parsed = json.loads(formatter.format(record))
        assert "module" in parsed
        assert parsed["function"] == "my_func"

    def test_contains_line_number(self) -> None:
        """Output should contain the line number."""
        formatter = JsonFormatter()
        record = self._make_record()
        parsed = json.loads(formatter.format(record))
        assert parsed["line"] == 42

    def test_extra_fields_merged(self) -> None:
        """Extra dict fields should be merged into JSON output."""
        formatter = JsonFormatter()
        record = self._make_record(mode="offline", duration_ms=123.4)
        parsed = json.loads(formatter.format(record))
        assert parsed["mode"] == "offline"
        assert parsed["duration_ms"] == 123.4

    def test_request_id_included_when_set(self) -> None:
        """request_id should appear when ContextVar is set."""
        formatter = JsonFormatter()
        from apps.api.langgraph_helper.util.request_context import request_id_var

        token = request_id_var.set("abc-123")
        try:
            record = self._make_record()
            parsed = json.loads(formatter.format(record))
            assert parsed["request_id"] == "abc-123"
        finally:
            request_id_var.reset(token)

    def test_request_id_null_when_not_set(self) -> None:
        """request_id should be null when ContextVar is not set."""
        formatter = JsonFormatter()
        from apps.api.langgraph_helper.util.request_context import request_id_var

        request_id_var.set(None)
        record = self._make_record()
        parsed = json.loads(formatter.format(record))
        assert parsed["request_id"] is None

    def test_exception_info_included(self) -> None:
        """Exception traceback should be included as exc_info string."""
        formatter = JsonFormatter()
        try:
            raise ValueError("test error")
        except ValueError:
            record = self._make_record()
            record.exc_info = sys.exc_info()
        parsed = json.loads(formatter.format(record))
        assert "exc_info" in parsed
        assert "ValueError" in parsed["exc_info"]
        assert "test error" in parsed["exc_info"]

    def test_no_exception_info_when_none(self) -> None:
        """exc_info should not appear when there is no exception."""
        formatter = JsonFormatter()
        record = self._make_record()
        parsed = json.loads(formatter.format(record))
        assert "exc_info" not in parsed

    def test_format_args_applied(self) -> None:
        """printf-style args should be applied to message."""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Hello %s, count=%d",
            args=("world", 42),
            exc_info=None,
        )
        parsed = json.loads(formatter.format(record))
        assert parsed["message"] == "Hello world, count=42"


class TestSetupLogging:
    """Tests for the setup_logging function."""

    def test_configures_root_logger(self) -> None:
        """setup_logging should add a handler to the root logger."""
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        try:
            setup_logging("INFO")
            assert any(
                isinstance(h.formatter, JsonFormatter) for h in root.handlers
            )
        finally:
            root.handlers = original_handlers

    def test_sets_log_level(self) -> None:
        """setup_logging should set the root logger level."""
        root = logging.getLogger()
        original_level = root.level
        original_handlers = root.handlers[:]
        try:
            setup_logging("DEBUG")
            assert root.level == logging.DEBUG
        finally:
            root.level = original_level
            root.handlers = original_handlers

    def test_suppresses_noisy_third_party_loggers(self) -> None:
        """Third-party loggers should be set to WARNING."""
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        try:
            setup_logging("INFO")
            assert logging.getLogger("uvicorn.access").level >= logging.WARNING
            assert logging.getLogger("httpx").level >= logging.WARNING
            assert logging.getLogger("httpcore").level >= logging.WARNING
        finally:
            root.handlers = original_handlers

    def test_disables_uvicorn_access_logger(self) -> None:
        """uvicorn.access logger should be disabled."""
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        try:
            setup_logging("INFO")
            assert logging.getLogger("uvicorn.access").disabled
        finally:
            root.handlers = original_handlers

    def test_idempotent(self) -> None:
        """Calling setup_logging twice should not duplicate handlers."""
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        try:
            setup_logging("INFO")
            count_after_first = len(root.handlers)
            setup_logging("INFO")
            assert len(root.handlers) == count_after_first
        finally:
            root.handlers = original_handlers


class TestGetLogger:
    """Tests for the get_logger convenience function."""

    def test_returns_logger_instance(self) -> None:
        """get_logger should return a logging.Logger."""
        result = get_logger("test.module")
        assert isinstance(result, logging.Logger)

    def test_returns_named_logger(self) -> None:
        """get_logger should return a logger with the given name."""
        result = get_logger("my.custom.logger")
        assert result.name == "my.custom.logger"
