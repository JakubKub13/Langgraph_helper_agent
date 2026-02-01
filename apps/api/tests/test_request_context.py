"""Tests for request ID middleware and context variable."""

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from apps.api.langgraph_helper.util.request_context import (
    RequestIdMiddleware,
    get_request_id,
    request_id_var,
)


def _make_app() -> Starlette:
    """Create a minimal Starlette app with RequestIdMiddleware."""

    async def echo_request_id(request: Request) -> JSONResponse:
        return JSONResponse({"request_id": get_request_id()})

    app = Starlette(routes=[Route("/echo", echo_request_id)])
    app.add_middleware(RequestIdMiddleware)
    return app


@pytest.fixture
def app() -> Starlette:
    return _make_app()


class TestRequestIdVar:
    """Tests for the request_id ContextVar."""

    def test_get_request_id_returns_none_outside_request(self) -> None:
        """get_request_id should return None when not in a request context."""
        request_id_var.set(None)
        assert get_request_id() is None

    def test_get_request_id_returns_value_when_set(self) -> None:
        """get_request_id should return the value when ContextVar is set."""
        token = request_id_var.set("test-id-123")
        try:
            assert get_request_id() == "test-id-123"
        finally:
            request_id_var.reset(token)


class TestRequestIdMiddleware:
    """Tests for the RequestIdMiddleware."""

    @pytest.mark.asyncio
    async def test_generates_unique_id_per_request(self, app: Starlette) -> None:
        """Each request should get a unique request ID."""
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp1 = await client.get("/echo")
            resp2 = await client.get("/echo")

        id1 = resp1.json()["request_id"]
        id2 = resp2.json()["request_id"]
        assert id1 is not None
        assert id2 is not None
        assert id1 != id2

    @pytest.mark.asyncio
    async def test_includes_x_request_id_response_header(self, app: Starlette) -> None:
        """Response should include X-Request-Id header."""
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/echo")

        assert "x-request-id" in resp.headers
        assert len(resp.headers["x-request-id"]) > 0

    @pytest.mark.asyncio
    async def test_response_header_matches_context_var(self, app: Starlette) -> None:
        """X-Request-Id header should match the ContextVar value seen by the endpoint."""
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/echo")

        header_id = resp.headers["x-request-id"]
        body_id = resp.json()["request_id"]
        assert header_id == body_id

    @pytest.mark.asyncio
    async def test_respects_incoming_x_request_id_header(self, app: Starlette) -> None:
        """Middleware should use the incoming X-Request-Id if provided."""
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(
                "/echo", headers={"X-Request-Id": "external-trace-id"}
            )

        assert resp.json()["request_id"] == "external-trace-id"
        assert resp.headers["x-request-id"] == "external-trace-id"

    @pytest.mark.asyncio
    async def test_context_var_reset_after_request(self, app: Starlette) -> None:
        """ContextVar should be reset to None after request completes."""
        request_id_var.set(None)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await client.get("/echo")

        # After the request, the ContextVar should be reset
        assert get_request_id() is None
