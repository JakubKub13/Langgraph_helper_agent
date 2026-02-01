"""Tests for request/response logging middleware."""

import json
import logging

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from apps.api.langgraph_helper.util.request_context import RequestIdMiddleware
from apps.api.langgraph_helper.util.request_logging import RequestLoggingMiddleware


def _make_app(
    *, exclude_paths: frozenset[str] | None = None
) -> Starlette:
    """Create a minimal Starlette app with logging middleware."""

    async def ok(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def error(request: Request) -> Response:
        return Response(status_code=500, content="Internal error")

    async def not_found(request: Request) -> Response:
        return Response(status_code=404, content="Not found")

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "healthy"})

    app = Starlette(
        routes=[
            Route("/ok", ok),
            Route("/error", error),
            Route("/not-found", not_found),
            Route("/health", health),
        ]
    )
    app.add_middleware(
        RequestLoggingMiddleware,
        exclude_paths=exclude_paths or frozenset({"/health"}),
    )
    app.add_middleware(RequestIdMiddleware)
    return app


@pytest.fixture
def app() -> Starlette:
    return _make_app()


class TestRequestLoggingMiddleware:
    """Tests for request/response logging middleware."""

    @pytest.mark.asyncio
    async def test_logs_request_completion(
        self, app: Starlette, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Should log a message when request completes."""
        transport = ASGITransport(app=app)
        with caplog.at_level(logging.INFO):
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                await c.get("/ok")

        assert any("GET /ok" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_logs_method_and_path(
        self, app: Starlette, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Log record should contain method and path extras."""
        transport = ASGITransport(app=app)
        with caplog.at_level(logging.INFO):
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                await c.get("/ok")

        records = [r for r in caplog.records if "GET /ok" in r.message]
        assert len(records) >= 1
        record = records[0]
        assert getattr(record, "method", None) == "GET"
        assert getattr(record, "path", None) == "/ok"

    @pytest.mark.asyncio
    async def test_logs_status_code(
        self, app: Starlette, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Log record should contain status_code extra."""
        transport = ASGITransport(app=app)
        with caplog.at_level(logging.INFO):
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                await c.get("/ok")

        records = [r for r in caplog.records if "GET /ok" in r.message]
        assert len(records) >= 1
        assert getattr(records[0], "status_code", None) == 200

    @pytest.mark.asyncio
    async def test_logs_duration_ms(
        self, app: Starlette, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Log record should contain a positive duration_ms."""
        transport = ASGITransport(app=app)
        with caplog.at_level(logging.INFO):
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                await c.get("/ok")

        records = [r for r in caplog.records if "GET /ok" in r.message]
        assert len(records) >= 1
        duration = getattr(records[0], "duration_ms", None)
        assert duration is not None
        assert duration >= 0

    @pytest.mark.asyncio
    async def test_4xx_logs_at_warning(
        self, app: Starlette, caplog: pytest.LogCaptureFixture
    ) -> None:
        """4xx responses should be logged at WARNING level."""
        transport = ASGITransport(app=app)
        with caplog.at_level(logging.DEBUG):
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                await c.get("/not-found")

        records = [r for r in caplog.records if "/not-found" in r.message]
        assert len(records) >= 1
        assert records[0].levelno == logging.WARNING

    @pytest.mark.asyncio
    async def test_5xx_logs_at_error(
        self, app: Starlette, caplog: pytest.LogCaptureFixture
    ) -> None:
        """5xx responses should be logged at ERROR level."""
        transport = ASGITransport(app=app)
        with caplog.at_level(logging.DEBUG):
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                await c.get("/error")

        records = [r for r in caplog.records if "/error" in r.message]
        assert len(records) >= 1
        assert records[0].levelno == logging.ERROR

    @pytest.mark.asyncio
    async def test_health_endpoint_excluded(
        self, app: Starlette, caplog: pytest.LogCaptureFixture
    ) -> None:
        """/health should not produce log output from our middleware."""
        transport = ASGITransport(app=app)
        with caplog.at_level(logging.DEBUG):
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                await c.get("/health")

        # Only check records from our middleware logger, not httpx internals
        records = [
            r for r in caplog.records
            if r.name == "apps.api.middleware.request" and "/health" in r.message
        ]
        assert len(records) == 0

    @pytest.mark.asyncio
    async def test_no_request_body_in_logs(
        self, app: Starlette, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Request body content should never appear in log records."""
        transport = ASGITransport(app=app)
        with caplog.at_level(logging.DEBUG):
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                await c.get("/ok")

        for record in caplog.records:
            assert not hasattr(record, "body")
