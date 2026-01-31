"""Shared test fixtures for the API test suite."""

import os
from collections.abc import AsyncGenerator, Generator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient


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
        "DATA_DIR",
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

    # Reset docs router in-memory state
    from apps.api.routers.docs import _reset_sync_state

    _reset_sync_state()

    yield

    # Clear caches after test
    get_settings.cache_clear()
    get_llm.cache_clear()
    get_embeddings.cache_clear()

    # Reset docs router state after test
    _reset_sync_state()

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


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """Create a temporary output directory for download tests."""
    output = tmp_path / "raw"
    output.mkdir()
    return output


class FakeEmbeddings(Embeddings):
    """Deterministic fake embeddings for testing.

    Returns vectors of a fixed dimension based on text hash.
    Tracks calls for assertion in tests.
    """

    def __init__(self, dimension: int = 768) -> None:
        self.dimension = dimension
        self.embed_documents_calls: list[list[str]] = []
        self.embed_query_calls: list[str] = []

    def _deterministic_vector(self, text: str) -> list[float]:
        """Generate a deterministic vector from text hash."""
        h = hash(text) & 0xFFFFFFFF
        return [((h * (i + 1)) % 10000) / 10000.0 for i in range(self.dimension)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents, tracking calls."""
        self.embed_documents_calls.append(texts)
        return [self._deterministic_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query, tracking calls."""
        self.embed_query_calls.append(text)
        return self._deterministic_vector(text)


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    """Fake embeddings returning deterministic 768-dim vectors."""
    return FakeEmbeddings(dimension=768)


@pytest.fixture
def qdrant_memory_client() -> Generator[QdrantClient, None, None]:
    """In-memory Qdrant client for testing."""
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def sample_windows() -> list:
    """Sample SentenceWindow objects for testing."""
    from apps.api.langgraph_helper.ingest.window_builder import SentenceWindow

    sentences = [
        "LangGraph is a framework for building agents.",
        "It uses a StateGraph to define the workflow.",
        "Nodes process state and return partial updates.",
        "Edges connect nodes in the graph.",
        "Conditional edges route based on state values.",
    ]
    return [
        SentenceWindow(
            sentence=s,
            window_context=f"Before. {s} After.",
            sentence_index=i,
            source_url="https://example.com/docs",
            doc_id="test-doc-001",
            heading="Getting Started",
        )
        for i, s in enumerate(sentences)
    ]
