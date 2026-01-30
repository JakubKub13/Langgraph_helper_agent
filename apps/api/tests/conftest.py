"""Shared test fixtures for the API test suite."""

import os
from collections.abc import AsyncGenerator, Generator

import pytest
from httpx import ASGITransport, AsyncClient


@pytest.fixture(autouse=True)
def clean_env() -> Generator[None, None, None]:
    """Clean environment variables before and after each test."""
    # Store original env
    original_env = os.environ.copy()

    # Clear relevant env vars before test
    env_vars_to_clear = [
        "GEMINI_API_KEY",
        "ADMIN_TOKEN",
        "AGENT_MODE",
        "EMBEDDING_PROVIDER",
        "QDRANT_URL",
        "QDRANT_COLLECTION",
        "CORS_ORIGINS",
        "TAVILY_API_KEY",
        "EMBEDDING_MODEL",
    ]
    for var in env_vars_to_clear:
        os.environ.pop(var, None)

    # Clear caches before test
    from apps.api.langgraph_helper.embeddings import get_embeddings
    from apps.api.langgraph_helper.llm import get_llm
    from apps.api.langgraph_helper.settings import get_settings

    get_settings.cache_clear()
    get_llm.cache_clear()
    get_embeddings.cache_clear()

    yield

    # Clear caches after test
    get_settings.cache_clear()
    get_llm.cache_clear()
    get_embeddings.cache_clear()

    # Restore original env after test
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def env_with_required_vars() -> Generator[None, None, None]:
    """Set up environment with required variables."""
    os.environ["GEMINI_API_KEY"] = "test-gemini-key"
    os.environ["ADMIN_TOKEN"] = "test-admin-token"
    yield


@pytest.fixture
async def test_client(
    env_with_required_vars: None,
) -> AsyncGenerator[AsyncClient, None]:
    """Create async test client for FastAPI app."""
    from apps.api.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
