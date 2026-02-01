"""Request ID middleware and context variable for request correlation.

Provides a ``ContextVar`` that holds the current request ID and a
Starlette middleware that sets it on every incoming HTTP request.
The JSON formatter reads the ContextVar to include ``request_id``
in every log line emitted during that request.
"""

import uuid
from contextvars import ContextVar

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_REQUEST_ID_HEADER = "X-Request-Id"


def get_request_id() -> str | None:
    """Read the current request ID from the context variable.

    Returns:
        The request ID string, or None if not in a request context.
    """
    return request_id_var.get()


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Assign a unique request ID to every HTTP request.

    If the client sends an ``X-Request-Id`` header, its value is reused
    (useful for distributed tracing passthrough).  Otherwise a new UUID
    is generated.

    The ID is stored in a ``ContextVar`` so any code running during the
    request can access it, and is included in the response headers.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Process the request with a request ID context."""
        incoming_id = request.headers.get(_REQUEST_ID_HEADER)
        rid = incoming_id if incoming_id else uuid.uuid4().hex

        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
            response.headers[_REQUEST_ID_HEADER] = rid
            return response
        finally:
            request_id_var.reset(token)
