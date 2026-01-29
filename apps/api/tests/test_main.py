"""Tests for FastAPI main application."""

import logging

import pytest
from httpx import AsyncClient


class TestAppSetup:
    """Test FastAPI app configuration."""

    def test_app_exists(self, env_with_required_vars: None) -> None:
        """FastAPI app should be importable."""
        from apps.api.main import app

        assert app is not None

    def test_app_has_title(self, env_with_required_vars: None) -> None:
        """App should have correct title."""
        from apps.api.main import app

        assert app.title == "LangGraph Helper Agent"

    def test_app_has_version(self, env_with_required_vars: None) -> None:
        """App should have version set."""
        from apps.api.main import app

        assert app.version == "0.1.0"


class TestHealthEndpoint:
    """Test health check endpoint."""

    @pytest.mark.asyncio
    async def test_health_endpoint_returns_200(
        self, test_client: AsyncClient
    ) -> None:
        """GET /health should return 200 OK."""
        response = await test_client.get("/health")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_health_endpoint_returns_healthy_status(
        self, test_client: AsyncClient
    ) -> None:
        """GET /health should return healthy status."""
        response = await test_client.get("/health")
        data = response.json()
        assert data["status"] == "healthy"

    @pytest.mark.asyncio
    async def test_health_endpoint_returns_json(
        self, test_client: AsyncClient
    ) -> None:
        """GET /health should return JSON content type."""
        response = await test_client.get("/health")
        assert response.headers["content-type"] == "application/json"


class TestCORSMiddleware:
    """Test CORS middleware configuration."""

    @pytest.mark.asyncio
    async def test_cors_allows_configured_origin(
        self, test_client: AsyncClient
    ) -> None:
        """CORS should allow requests from configured origins."""
        response = await test_client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"

    @pytest.mark.asyncio
    async def test_cors_includes_allow_credentials(
        self, test_client: AsyncClient
    ) -> None:
        """CORS should include allow-credentials header."""
        response = await test_client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.headers.get("access-control-allow-credentials") == "true"

    @pytest.mark.asyncio
    async def test_cors_allows_all_methods(
        self, test_client: AsyncClient
    ) -> None:
        """CORS should allow all HTTP methods."""
        response = await test_client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        allow_methods = response.headers.get("access-control-allow-methods", "")
        assert "POST" in allow_methods or "*" in allow_methods

    @pytest.mark.asyncio
    async def test_cors_with_custom_origin(self, env_with_required_vars: None) -> None:
        """CORS should use configured custom origins from settings."""
        import os

        from httpx import ASGITransport, AsyncClient

        from apps.api.langgraph_helper.settings import get_settings

        # Clear cache and set custom origin
        get_settings.cache_clear()
        os.environ["CORS_ORIGINS"] = "http://example.com,http://custom.com"

        # Must reimport app to pick up new settings
        import importlib

        import apps.api.main

        importlib.reload(apps.api.main)
        app = apps.api.main.app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.options(
                "/health",
                headers={
                    "Origin": "http://custom.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert response.headers.get("access-control-allow-origin") == "http://custom.com"

        # Cleanup: reload with default settings
        get_settings.cache_clear()
        os.environ["CORS_ORIGINS"] = "http://localhost:3000"
        importlib.reload(apps.api.main)


class TestLifespan:
    """Test lifespan events."""

    @pytest.mark.asyncio
    async def test_lifespan_startup_logs(
        self, env_with_required_vars: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Startup should log initialization message."""
        from apps.api.main import app, lifespan

        with caplog.at_level(logging.INFO):
            async with lifespan(app):
                pass

        assert any("Starting" in record.message for record in caplog.records)

    @pytest.mark.asyncio
    async def test_lifespan_shutdown_logs(
        self, env_with_required_vars: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Shutdown should log shutdown message."""
        from apps.api.main import app, lifespan

        with caplog.at_level(logging.INFO):
            async with lifespan(app):
                pass

        assert any("Shutting down" in record.message for record in caplog.records)

    @pytest.mark.asyncio
    async def test_lifespan_logs_mode(
        self, env_with_required_vars: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Startup should log the configured mode."""
        from apps.api.main import app, lifespan

        with caplog.at_level(logging.INFO):
            async with lifespan(app):
                pass

        assert any("offline" in record.message.lower() for record in caplog.records)
