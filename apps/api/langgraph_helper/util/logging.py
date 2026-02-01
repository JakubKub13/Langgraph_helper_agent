"""Structured JSON logging utilities.

Provides a ``JsonFormatter`` that outputs one JSON object per log line
and a ``setup_logging`` function that configures the root logger.

All existing ``logging.getLogger(__name__)`` calls throughout the
codebase automatically get JSON output once ``setup_logging()`` is
called at application startup.
"""

import json
import logging
import sys
import traceback
from datetime import UTC, datetime

from apps.api.langgraph_helper.util.request_context import get_request_id

# Standard LogRecord attributes that should NOT be merged as extras
_STANDARD_ATTRS = frozenset({
    "name", "msg", "args", "created", "relativeCreated", "exc_info",
    "exc_text", "stack_info", "lineno", "funcName", "pathname",
    "filename", "module", "levelno", "levelname", "thread",
    "threadName", "process", "processName", "msecs", "message",
    "taskName",
})


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects.

    Standard fields: ``timestamp``, ``level``, ``logger``, ``message``,
    ``module``, ``function``, ``line``, ``request_id``.

    Any extra attributes set on the LogRecord (via ``extra={}`` kwarg)
    are merged into the JSON output.  Exception tracebacks are included
    as an ``exc_info`` string field.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format a LogRecord as a JSON string."""
        # Apply printf-style formatting to the message
        message = record.getMessage()

        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "request_id": get_request_id(),
        }

        # Merge extra attributes (anything not in standard LogRecord fields)
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and key not in payload:
                payload[key] = value

        # Include exception traceback if present
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc_info"] = "".join(
                traceback.format_exception(*record.exc_info)
            )

        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger with JSON formatting.

    Idempotent: calling multiple times will not duplicate handlers.
    Suppresses noisy third-party loggers and disables uvicorn's
    built-in access log (replaced by our request logging middleware).

    Args:
        level: Log level name (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    root = logging.getLogger()

    # Avoid duplicate handlers on repeated calls
    if any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        return

    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)

    # Suppress noisy third-party loggers
    for name in ("uvicorn.access", "httpx", "httpcore", "qdrant_client"):
        logging.getLogger(name).setLevel(logging.WARNING)

    # Disable uvicorn access logger (replaced by RequestLoggingMiddleware)
    logging.getLogger("uvicorn.access").disabled = True

    # Redirect uvicorn.error to use our handler
    uv_error = logging.getLogger("uvicorn.error")
    uv_error.handlers.clear()
    uv_error.propagate = True

    uv_logger = logging.getLogger("uvicorn")
    uv_logger.handlers.clear()
    uv_logger.propagate = True


def get_logger(name: str) -> logging.Logger:
    """Get a named logger.

    Convenience wrapper around ``logging.getLogger``.

    Args:
        name: Logger name (typically ``__name__``).

    Returns:
        A ``logging.Logger`` instance.
    """
    return logging.getLogger(name)
