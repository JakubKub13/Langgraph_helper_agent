"""Tests for Qdrant indexer module.

TDD: Tests written FIRST, implementation follows.
Epic 3.4: Qdrant Indexing
"""

import uuid
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from apps.api.langgraph_helper.ingest.indexer import (
    delete_by_doc_id,
    ensure_collection,
    index_windows,
)
from apps.api.langgraph_helper.ingest.window_builder import SentenceWindow
from apps.api.tests.conftest import FakeEmbeddings

COLLECTION = "test_collection"
VECTOR_DIM = 768


def _make_windows(count: int, doc_id: str = "doc-001") -> list[SentenceWindow]:
    """Helper to create N SentenceWindow objects."""
    return [
        SentenceWindow(
            sentence=f"Sentence number {i} about LangGraph.",
            window_context=f"Before {i}. Sentence number {i} about LangGraph. After {i}.",
            sentence_index=i,
            source_url=f"https://example.com/doc/{doc_id}",
            doc_id=doc_id,
            heading=f"Section {i}" if i % 2 == 0 else None,
        )
        for i in range(count)
    ]


def _setup_collection(client: QdrantClient) -> None:
    """Create test collection with correct vector size."""
    ensure_collection(client, COLLECTION, vector_size=VECTOR_DIM)


# ---------------------------------------------------------------------------
# TestEnsureCollection (9 tests — already passing)
# ---------------------------------------------------------------------------


class TestEnsureCollection:
    """Tests for ensure_collection() function."""

    def test_creates_collection_when_not_exists(self, qdrant_memory_client: QdrantClient) -> None:
        """Collection should be created if it does not exist."""
        ensure_collection(qdrant_memory_client, "test_collection", vector_size=768)

        assert qdrant_memory_client.collection_exists("test_collection")

    def test_created_collection_uses_cosine_distance(
        self, qdrant_memory_client: QdrantClient
    ) -> None:
        """Created collection must use cosine distance metric."""
        ensure_collection(qdrant_memory_client, "test_collection", vector_size=768)

        info = qdrant_memory_client.get_collection("test_collection")
        vectors_config = info.config.params.vectors
        assert vectors_config.distance == Distance.COSINE  # type: ignore[union-attr]

    def test_created_collection_has_correct_vector_size(
        self, qdrant_memory_client: QdrantClient
    ) -> None:
        """Created collection must have the specified vector dimensions."""
        ensure_collection(qdrant_memory_client, "test_collection", vector_size=768)

        info = qdrant_memory_client.get_collection("test_collection")
        vectors_config = info.config.params.vectors
        assert vectors_config.size == 768  # type: ignore[union-attr]

    def test_does_not_recreate_existing_collection(
        self, qdrant_memory_client: QdrantClient
    ) -> None:
        """Calling ensure_collection twice should not error or recreate."""
        ensure_collection(qdrant_memory_client, "test_collection", vector_size=768)
        ensure_collection(qdrant_memory_client, "test_collection", vector_size=768)

        assert qdrant_memory_client.collection_exists("test_collection")

    def test_existing_collection_matching_size_succeeds(
        self, qdrant_memory_client: QdrantClient
    ) -> None:
        """Existing collection with matching vector size should not raise."""
        qdrant_memory_client.create_collection(
            "test_collection",
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        )

        # Should not raise
        ensure_collection(qdrant_memory_client, "test_collection", vector_size=768)

    def test_existing_collection_mismatched_size_raises_value_error(
        self, qdrant_memory_client: QdrantClient
    ) -> None:
        """Existing collection with different vector size should raise ValueError."""
        qdrant_memory_client.create_collection(
            "test_collection",
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

        with pytest.raises(ValueError, match="vector size mismatch"):
            ensure_collection(qdrant_memory_client, "test_collection", vector_size=768)

    def test_accepts_various_vector_sizes(self, qdrant_memory_client: QdrantClient) -> None:
        """Should work with different embedding dimensions."""
        for i, size in enumerate([384, 768, 1536]):
            name = f"collection_{i}"
            ensure_collection(qdrant_memory_client, name, vector_size=size)

            info = qdrant_memory_client.get_collection(name)
            vectors_config = info.config.params.vectors
            assert vectors_config.size == size  # type: ignore[union-attr]

    def test_collection_name_parameter_used(self, qdrant_memory_client: QdrantClient) -> None:
        """Custom collection name should be respected, not hardcoded."""
        ensure_collection(qdrant_memory_client, "my_custom_name", vector_size=768)

        assert qdrant_memory_client.collection_exists("my_custom_name")
        assert not qdrant_memory_client.collection_exists("langgraph_docs")

    def test_returns_none(self, qdrant_memory_client: QdrantClient) -> None:
        """Function should return None (void)."""
        result = ensure_collection(qdrant_memory_client, "test_collection", vector_size=768)

        assert result is None


# ---------------------------------------------------------------------------
# TestIndexWindows — Payload and basic behavior (15 tests)
# ---------------------------------------------------------------------------


class TestIndexWindows:
    """Tests for index_windows() function — payload, IDs, counts."""

    def test_returns_count_of_indexed_points(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """Should return the number of windows indexed."""
        _setup_collection(qdrant_memory_client)

        result = index_windows(
            sample_windows, COLLECTION, fake_embeddings, client=qdrant_memory_client
        )

        assert result == len(sample_windows)

    def test_empty_list_returns_zero(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Empty input should return 0 without error."""
        _setup_collection(qdrant_memory_client)

        result = index_windows([], COLLECTION, fake_embeddings, client=qdrant_memory_client)

        assert result == 0

    def test_single_window_indexed(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """One window should produce one point in Qdrant."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        count = qdrant_memory_client.count(COLLECTION).count
        assert count == 1

    def test_payload_contains_all_required_fields(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Each indexed point must have all 6 required payload fields."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=1)[0]
        payload = points[0].payload
        assert payload is not None
        required = {
            "sentence",
            "window_context",
            "source_url",
            "heading",
            "doc_id",
            "sentence_index",
        }
        assert required.issubset(set(payload.keys()))

    def test_payload_sentence_matches_input(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """payload['sentence'] must equal SentenceWindow.sentence."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=1)[0]
        assert points[0].payload["sentence"] == windows[0].sentence  # type: ignore[index]

    def test_payload_window_context_matches_input(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """payload['window_context'] must equal SentenceWindow.window_context."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=1)[0]
        assert points[0].payload["window_context"] == windows[0].window_context  # type: ignore[index]

    def test_payload_source_url_matches_input(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """payload['source_url'] must equal SentenceWindow.source_url."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=1)[0]
        assert points[0].payload["source_url"] == windows[0].source_url  # type: ignore[index]

    def test_payload_doc_id_matches_input(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """payload['doc_id'] must equal SentenceWindow.doc_id."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=1)[0]
        assert points[0].payload["doc_id"] == windows[0].doc_id  # type: ignore[index]

    def test_payload_sentence_index_matches_input(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """payload['sentence_index'] must equal SentenceWindow.sentence_index."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=1)[0]
        assert points[0].payload["sentence_index"] == windows[0].sentence_index  # type: ignore[index]

    def test_payload_heading_matches_input(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """payload['heading'] must match SentenceWindow.heading (including None)."""
        _setup_collection(qdrant_memory_client)
        # index=0 has heading "Section 0", index=1 has None
        windows = _make_windows(2)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=10)[0]
        payloads = {p.payload["sentence_index"]: p.payload for p in points}  # type: ignore[index]
        assert payloads[0]["heading"] == "Section 0"
        assert payloads[1]["heading"] is None

    def test_embeds_sentences_not_window_context(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """CRITICAL: embed_documents must be called with sentences, NOT window_context."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(3)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        expected_sentences = [w.sentence for w in windows]
        assert len(fake_embeddings.embed_documents_calls) >= 1
        actual = fake_embeddings.embed_documents_calls[0]
        assert actual == expected_sentences

    def test_point_ids_are_valid_uuids(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Each indexed point must have a UUID-format string ID."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(3)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=10)[0]
        for point in points:
            # Should not raise ValueError
            uuid.UUID(str(point.id))

    def test_point_ids_are_unique(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """No duplicate IDs across indexed points."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(5)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=10)[0]
        ids = [str(p.id) for p in points]
        assert len(ids) == len(set(ids))

    def test_vectors_proportional_to_embedding_output(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Stored vectors must be proportional to embed_documents output.

        Qdrant L2-normalizes vectors for cosine distance, so we verify
        direction (cosine similarity ≈ 1.0) rather than exact values.
        """
        import math

        _setup_collection(qdrant_memory_client)
        windows = _make_windows(2)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        # Recompute expected embeddings
        expected_vectors = fake_embeddings.embed_documents([w.sentence for w in windows])

        points = qdrant_memory_client.scroll(COLLECTION, limit=10, with_vectors=True)[0]
        points.sort(key=lambda p: p.payload["sentence_index"])  # type: ignore[index]
        for point, expected in zip(points, expected_vectors, strict=True):
            stored = point.vector
            assert isinstance(stored, list)
            assert len(stored) == len(expected)
            # Cosine similarity should be ~1.0 (same direction)
            dot = sum(a * b for a, b in zip(stored, expected, strict=True))
            mag_s = math.sqrt(sum(a * a for a in stored))
            mag_e = math.sqrt(sum(b * b for b in expected))
            cosine_sim = dot / (mag_s * mag_e)
            assert cosine_sim == pytest.approx(1.0, abs=1e-6)

    def test_multiple_windows_all_indexed(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """5 windows should produce 5 points in the collection."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(5)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        count = qdrant_memory_client.count(COLLECTION).count
        assert count == 5


# ---------------------------------------------------------------------------
# TestIndexWindowsBatching (7 tests)
# ---------------------------------------------------------------------------


class TestIndexWindowsBatching:
    """Tests for batch upsert behavior of index_windows()."""

    def test_default_batch_size_is_100(self) -> None:
        """Default batch_size parameter should be 100."""
        import inspect

        sig = inspect.signature(index_windows)
        assert sig.parameters["batch_size"].default == 100

    def test_batch_upsert_with_exactly_100(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """100 windows should be indexed without error."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(100)

        result = index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        assert result == 100
        assert qdrant_memory_client.count(COLLECTION).count == 100

    def test_batch_upsert_with_101_windows(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """101 windows should be split into 2 batches (100 + 1)."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(101)

        with patch.object(
            qdrant_memory_client, "upsert", wraps=qdrant_memory_client.upsert
        ) as mock_upsert:
            index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

            assert mock_upsert.call_count == 2

        assert qdrant_memory_client.count(COLLECTION).count == 101

    def test_batch_upsert_with_250_windows(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """250 windows should be split into 3 batches (100+100+50)."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(250)

        with patch.object(
            qdrant_memory_client, "upsert", wraps=qdrant_memory_client.upsert
        ) as mock_upsert:
            index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

            assert mock_upsert.call_count == 3

        assert qdrant_memory_client.count(COLLECTION).count == 250

    def test_batch_size_1_calls_upsert_per_point(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """batch_size=1 should call upsert once per window."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(5)

        with patch.object(
            qdrant_memory_client, "upsert", wraps=qdrant_memory_client.upsert
        ) as mock_upsert:
            index_windows(
                windows,
                COLLECTION,
                fake_embeddings,
                client=qdrant_memory_client,
                batch_size=1,
            )

            assert mock_upsert.call_count == 5

    def test_custom_batch_size_50(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """batch_size=50 with 120 windows: 3 upserts (50+50+20)."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(120)

        with patch.object(
            qdrant_memory_client, "upsert", wraps=qdrant_memory_client.upsert
        ) as mock_upsert:
            index_windows(
                windows,
                COLLECTION,
                fake_embeddings,
                client=qdrant_memory_client,
                batch_size=50,
            )

            assert mock_upsert.call_count == 3

    def test_all_points_present_after_batched_upsert(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """After batched upsert, total points should equal input count."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(250)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        assert qdrant_memory_client.count(COLLECTION).count == 250


# ---------------------------------------------------------------------------
# TestIndexWindowsEmbeddingInteraction (3 tests)
# ---------------------------------------------------------------------------


class TestIndexWindowsEmbeddingInteraction:
    """Tests verifying correct embedding API usage."""

    def test_embed_documents_called_once(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """embed_documents should be called exactly once with all sentences."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(5)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        assert len(fake_embeddings.embed_documents_calls) == 1

    def test_embed_documents_receives_sentences_in_order(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """The list passed to embed_documents must match sentences in order."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(3)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        expected = [w.sentence for w in windows]
        actual = fake_embeddings.embed_documents_calls[0]
        assert actual == expected

    def test_embedding_dimension_matches_collection(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Stored vector dimension must match the embeddings output dimension."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        points = qdrant_memory_client.scroll(COLLECTION, limit=1, with_vectors=True)[0]
        vector = points[0].vector
        assert isinstance(vector, list)
        assert len(vector) == fake_embeddings.dimension


# ---------------------------------------------------------------------------
# TestDeleteByDocId (5 tests)
# ---------------------------------------------------------------------------


class TestDeleteByDocId:
    """Tests for delete_by_doc_id() function."""

    def test_deletes_points_with_matching_doc_id(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """After delete, no points with that doc_id should remain."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(5, doc_id="to-delete")
        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)
        assert qdrant_memory_client.count(COLLECTION).count == 5

        delete_by_doc_id(qdrant_memory_client, COLLECTION, doc_id="to-delete")

        assert qdrant_memory_client.count(COLLECTION).count == 0

    def test_does_not_delete_points_with_different_doc_id(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Points with other doc_id values must remain after delete."""
        _setup_collection(qdrant_memory_client)
        keep = _make_windows(3, doc_id="keep-me")
        remove = _make_windows(2, doc_id="remove-me")
        index_windows(keep, COLLECTION, fake_embeddings, client=qdrant_memory_client)
        index_windows(remove, COLLECTION, fake_embeddings, client=qdrant_memory_client)
        assert qdrant_memory_client.count(COLLECTION).count == 5

        delete_by_doc_id(qdrant_memory_client, COLLECTION, doc_id="remove-me")

        assert qdrant_memory_client.count(COLLECTION).count == 3
        points = qdrant_memory_client.scroll(COLLECTION, limit=10)[0]
        for p in points:
            assert p.payload is not None
            assert p.payload["doc_id"] == "keep-me"

    def test_delete_nonexistent_doc_id_succeeds(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Deleting a doc_id with no matching points should not raise."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(3, doc_id="existing")
        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        # Should not raise
        delete_by_doc_id(qdrant_memory_client, COLLECTION, doc_id="nonexistent")

        assert qdrant_memory_client.count(COLLECTION).count == 3

    def test_returns_none(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Function should return None."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(1, doc_id="test")
        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        result = delete_by_doc_id(qdrant_memory_client, COLLECTION, doc_id="test")

        assert result is None

    def test_delete_from_empty_collection_succeeds(
        self,
        qdrant_memory_client: QdrantClient,
    ) -> None:
        """Deleting from an empty collection should not error."""
        _setup_collection(qdrant_memory_client)

        # Should not raise
        delete_by_doc_id(qdrant_memory_client, COLLECTION, doc_id="anything")


# ---------------------------------------------------------------------------
# TestIndexerIntegration (5 tests) — CRITICAL RAG contract verification
# ---------------------------------------------------------------------------


class TestIndexerIntegration:
    """Integration tests verifying the full Sentence Window RAG contract.

    CRITICAL: These tests verify that window_context (NOT just sentence)
    is stored in the Qdrant payload and can be retrieved.
    """

    def test_full_pipeline_split_build_index(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """split_into_sentences -> build_windows -> index_windows produces correct count."""
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )
        from apps.api.langgraph_helper.ingest.window_builder import build_windows

        _setup_collection(qdrant_memory_client)

        text = (
            "LangGraph is a framework for building agents. "
            "It uses a StateGraph to define workflows. "
            "Nodes process state and return partial updates. "
            "Edges connect nodes in the graph. "
            "Conditional edges route based on state values."
        )
        sentences = split_into_sentences(text)
        windows = build_windows(sentences, source_url="https://example.com", doc_id="pipeline-test")

        result = index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        assert result == len(windows)
        assert qdrant_memory_client.count(COLLECTION).count == len(windows)

    def test_index_then_delete_then_reindex(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Index doc, delete it, re-index — final count should be correct."""
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(5, doc_id="reindex-doc")

        # Index
        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)
        assert qdrant_memory_client.count(COLLECTION).count == 5

        # Delete
        delete_by_doc_id(qdrant_memory_client, COLLECTION, doc_id="reindex-doc")
        assert qdrant_memory_client.count(COLLECTION).count == 0

        # Re-index
        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)
        assert qdrant_memory_client.count(COLLECTION).count == 5

    def test_index_two_documents_delete_one(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Index two docs; delete one; only the other remains."""
        _setup_collection(qdrant_memory_client)
        doc_a = _make_windows(3, doc_id="doc-A")
        doc_b = _make_windows(4, doc_id="doc-B")

        index_windows(doc_a, COLLECTION, fake_embeddings, client=qdrant_memory_client)
        index_windows(doc_b, COLLECTION, fake_embeddings, client=qdrant_memory_client)
        assert qdrant_memory_client.count(COLLECTION).count == 7

        delete_by_doc_id(qdrant_memory_client, COLLECTION, doc_id="doc-A")

        assert qdrant_memory_client.count(COLLECTION).count == 4
        points = qdrant_memory_client.scroll(COLLECTION, limit=10)[0]
        for p in points:
            assert p.payload is not None
            assert p.payload["doc_id"] == "doc-B"

    def test_indexed_payloads_support_retrieval_contract(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """CRITICAL: Retrieved points must have window_context (not just sentence)
        and source_url — validating the Sentence Window RAG contract.

        The LLM must receive window_context (2 before + 3 after),
        NOT the matched sentence alone.
        """
        _setup_collection(qdrant_memory_client)
        windows = _make_windows(5)

        index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        # Simulate retrieval: scroll all points
        points = qdrant_memory_client.scroll(COLLECTION, limit=10)[0]
        for point in points:
            payload = point.payload
            assert payload is not None

            # CRITICAL: window_context must exist and differ from sentence
            assert "window_context" in payload
            assert "sentence" in payload
            assert payload["window_context"] != payload["sentence"]
            assert len(payload["window_context"]) > len(payload["sentence"])

            # Source URL must exist for citations
            assert "source_url" in payload
            assert payload["source_url"].startswith("https://")

            # doc_id must exist for filtering/deletion
            assert "doc_id" in payload
            assert payload["doc_id"]

    def test_ensure_collection_then_index_end_to_end(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """ensure_collection + index_windows full flow; collection has correct points."""
        # Start from scratch — no pre-existing collection
        assert not qdrant_memory_client.collection_exists(COLLECTION)

        ensure_collection(qdrant_memory_client, COLLECTION, vector_size=VECTOR_DIM)
        assert qdrant_memory_client.collection_exists(COLLECTION)

        windows = _make_windows(3)
        count = index_windows(windows, COLLECTION, fake_embeddings, client=qdrant_memory_client)

        assert count == 3
        assert qdrant_memory_client.count(COLLECTION).count == 3

        # Verify payload completeness
        points = qdrant_memory_client.scroll(COLLECTION, limit=10)[0]
        for p in points:
            assert p.payload is not None
            assert set(p.payload.keys()) >= {
                "sentence",
                "window_context",
                "source_url",
                "heading",
                "doc_id",
                "sentence_index",
            }
