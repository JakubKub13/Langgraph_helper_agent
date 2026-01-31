"""Tests for the ingestion pipeline orchestrator.

Tests ingest_documents() with an in-memory Qdrant client and fake embeddings.
"""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from apps.api.langgraph_helper.ingest.download import DownloadResult
from apps.api.langgraph_helper.ingest.pipeline import (
    VECTOR_DIM,
    _make_doc_id,
    ingest_documents,
)
from apps.api.tests.conftest import FakeEmbeddings

COLLECTION = "test_ingest"


@pytest.fixture
def qdrant_client() -> QdrantClient:
    """In-memory Qdrant client for pipeline tests."""
    client = QdrantClient(":memory:")
    yield client  # type: ignore[misc]
    client.close()


@pytest.fixture
def embeddings() -> FakeEmbeddings:
    """Fake embeddings returning deterministic 768-dim vectors."""
    return FakeEmbeddings(dimension=VECTOR_DIM)


def _write_doc(tmp_path: Path, filename: str, content: str) -> str:
    """Write a doc file and return its path as a string."""
    file_path = tmp_path / filename
    file_path.write_text(content, encoding="utf-8")
    return str(file_path)


def _make_result(
    tmp_path: Path,
    *,
    source: str = "langgraph",
    doc_type: str = "llms.txt",
    content: str = "LangGraph is a framework. It uses StateGraph. Nodes process state.",
    success: bool = True,
    file_path: str | None = None,
) -> DownloadResult:
    """Create a DownloadResult with a real file on disk."""
    if success and file_path is None:
        filename = f"{source}_{doc_type}"
        file_path = _write_doc(tmp_path, filename, content)

    return DownloadResult(
        url=f"https://example.com/{source}/{doc_type}",
        source=source,  # type: ignore[arg-type]
        doc_type=doc_type,  # type: ignore[arg-type]
        file_path=file_path,
        sha256="abc123",
        fetched_at="2025-01-01T00:00:00+00:00",
        success=success,
        error=None if success else "download failed",
    )


class TestMakeDocId:
    """Test doc_id generation from DownloadResult."""

    def test_generates_source_colon_doctype(self, tmp_path: Path) -> None:
        result = _make_result(tmp_path, source="langgraph", doc_type="llms.txt")
        assert _make_doc_id(result) == "langgraph:llms.txt"

    def test_different_source(self, tmp_path: Path) -> None:
        result = _make_result(tmp_path, source="langchain", doc_type="llms-full.txt")
        assert _make_doc_id(result) == "langchain:llms-full.txt"


class TestIngestDocumentsHappyPath:
    """Test successful ingestion of documents."""

    def test_indexes_successful_download(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Successful download results in points indexed to Qdrant."""
        results = [_make_result(tmp_path)]
        count = ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert count > 0

        # Verify collection was created
        assert qdrant_client.collection_exists(COLLECTION)

        # Verify points exist in Qdrant
        info = qdrant_client.get_collection(COLLECTION)
        assert info.points_count == count

    def test_returns_total_point_count(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Return value matches the number of points in Qdrant."""
        results = [_make_result(tmp_path)]
        count = ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        info = qdrant_client.get_collection(COLLECTION)
        assert info.points_count == count

    def test_indexes_multiple_documents(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Multiple successful downloads are all indexed."""
        results = [
            _make_result(tmp_path, source="langgraph", doc_type="llms.txt"),
            _make_result(
                tmp_path,
                source="langchain",
                doc_type="llms.txt",
                content="LangChain is a framework. It connects to LLMs. Chains compose operations.",
            ),
        ]
        count = ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert count > 0

        info = qdrant_client.get_collection(COLLECTION)
        assert info.points_count == count

    def test_points_have_window_context(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Indexed points contain window_context in payload."""
        results = [_make_result(tmp_path)]
        ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        points = qdrant_client.scroll(COLLECTION, limit=100)[0]
        assert len(points) > 0
        for point in points:
            assert "window_context" in point.payload
            assert "sentence" in point.payload
            assert "source_url" in point.payload
            assert "doc_id" in point.payload

    def test_points_have_correct_doc_id(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Indexed points have the expected doc_id."""
        results = [_make_result(tmp_path, source="langgraph", doc_type="llms.txt")]
        ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        points = qdrant_client.scroll(COLLECTION, limit=100)[0]
        for point in points:
            assert point.payload["doc_id"] == "langgraph:llms.txt"


class TestIngestDocumentsSkips:
    """Test that ingestion correctly skips invalid inputs."""

    def test_skips_failed_downloads(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Failed downloads (success=False) are not indexed."""
        results = [_make_result(tmp_path, success=False)]
        count = ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert count == 0

    def test_skips_missing_file_path(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Downloads with no file_path are not indexed."""
        result = DownloadResult(
            url="https://example.com/doc.txt",
            source="langgraph",
            doc_type="llms.txt",
            file_path=None,
            success=True,
        )
        count = ingest_documents(
            [result],
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert count == 0

    def test_handles_empty_results(
        self, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Empty results list returns 0 and does not fail."""
        count = ingest_documents(
            [],
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert count == 0

    def test_skips_empty_file(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Files with no content are skipped."""
        results = [_make_result(tmp_path, content="")]
        count = ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert count == 0

    def test_skips_nonexistent_file(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Files that don't exist on disk are skipped gracefully."""
        result = DownloadResult(
            url="https://example.com/doc.txt",
            source="langgraph",
            doc_type="llms.txt",
            file_path="/nonexistent/path/doc.txt",
            success=True,
        )
        count = ingest_documents(
            [result],
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert count == 0


class TestIngestDocumentsDeduplication:
    """Test that re-ingestion deletes old points before indexing."""

    def test_delete_before_reindex_prevents_duplicates(
        self, tmp_path: Path, qdrant_client: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Running ingestion twice with same doc_id does not duplicate points."""
        results = [_make_result(tmp_path)]

        first_count = ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )

        # Re-ingest same document
        second_count = ingest_documents(
            results,
            client=qdrant_client,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )

        assert first_count == second_count

        # Total points should equal one ingestion, not doubled
        info = qdrant_client.get_collection(COLLECTION)
        assert info.points_count == second_count
