"""HTTP request/response logging middleware.

Logs request completion with method, path, status code, and duration.
Configurable path exclusions to suppress noisy health-check logs.
"""

import logging
import time

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("apps.api.middleware.request")

_DEFAULT_EXCLUDE: frozenset[str] = frozenset({"/health"})


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every HTTP request with timing and status information.

    Uses INFO for 2xx/3xx, WARNING for 4xx, and ERROR for 5xx.
    Paths listed in ``exclude_paths`` are silently skipped.

    Args:
        app: The ASGI application.
        exclude_paths: Set of URL paths to exclude from logging.
    """

    def __init__(
        self,
        app: object,
        exclude_paths: frozenset[str] | None = None,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.exclude_paths = exclude_paths if exclude_paths is not None else _DEFAULT_EXCLUDE

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Process the request and log completion details."""
        if request.url.path in self.exclude_paths:
            return await call_next(request)

        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        status = response.status_code
        method = request.method
        path = request.url.path

        extra = {
            "method": method,
            "path": path,
            "status_code": status,
            "duration_ms": duration_ms,
        }

        msg = "%s %s %d %.2fms"
        args = (method, path, status, duration_ms)

        if status >= 500:
            logger.error(msg, *args, extra=extra)
        elif status >= 400:
            logger.warning(msg, *args, extra=extra)
        else:
            logger.info(msg, *args, extra=extra)

        return response
