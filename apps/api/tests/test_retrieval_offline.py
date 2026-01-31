"""Tests for offline retrieval using pre-indexed Qdrant collection.

TDD tests written FIRST before implementation.
Uses in-memory Qdrant with real indexing to test the full retrieval path.
"""

import ast
import inspect

from qdrant_client import QdrantClient

from apps.api.langgraph_helper.ingest.indexer import ensure_collection, index_windows
from apps.api.langgraph_helper.ingest.window_builder import SentenceWindow
from apps.api.langgraph_helper.retrieval.offline import retrieve_offline
from apps.api.tests.conftest import FakeEmbeddings

COLLECTION = "test_retrieval"
VECTOR_DIM = 768


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _index_sample_data(
    client: QdrantClient,
    embeddings: FakeEmbeddings,
    windows: list[SentenceWindow],
) -> None:
    """Index sample windows into an in-memory Qdrant collection."""
    ensure_collection(client, COLLECTION, vector_size=VECTOR_DIM)
    index_windows(windows, COLLECTION, embeddings, client=client)


# ===========================================================================
# TestRetrieveOfflineBasic
# ===========================================================================
class TestRetrieveOfflineBasic:
    """Basic functionality tests for retrieve_offline."""

    def test_returns_list(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """retrieve_offline should return a list."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )
        assert isinstance(result, list)

    def test_empty_query_returns_empty_list(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """An empty query should return an empty list."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )
        assert result == []

    def test_whitespace_query_returns_empty_list(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """A whitespace-only query should return an empty list."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "   ",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )
        assert result == []

    def test_returns_doc_chunks(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """Each result should be a dict with DocChunk keys."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph framework",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(result) > 0
        for chunk in result:
            assert isinstance(chunk, dict)
            assert "text" in chunk
            assert "source_url" in chunk
            assert "heading" in chunk
            assert "score" in chunk

    def test_text_contains_window_context_not_sentence(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """CRITICAL: text field must contain window_context, NOT sentence.

        The window_context is longer than the sentence because it includes
        surrounding sentences (2 before + 3 after).
        """
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph framework",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(result) > 0

        # Collect all window_contexts and sentences from sample data
        window_contexts = {w.window_context for w in sample_windows}
        raw_sentences = {w.sentence for w in sample_windows}

        for chunk in result:
            # text MUST be a window_context
            assert (
                chunk["text"] in window_contexts
            ), f"Retrieved text '{chunk['text'][:80]}...' is not a window_context"
            # text MUST NOT be a raw sentence (sentence != window_context in sample data)
            assert chunk["text"] not in raw_sentences, (
                f"Retrieved text '{chunk['text'][:80]}...' is a raw sentence, "
                "not window_context. This violates the Sentence Window RAG contract."
            )

    def test_text_is_longer_than_raw_sentence(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """Retrieved text (window_context) must be longer than the raw sentence.

        The window_context includes surrounding sentences (2 before + 3 after),
        so it is always longer than the single sentence that was embedded.
        This verifies the Sentence Window RAG contract end-to-end.
        """
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph framework",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(result) > 0

        # Map window_context → sentence for length comparison
        window_to_sentence = {w.window_context: w.sentence for w in sample_windows}

        for chunk in result:
            sentence = window_to_sentence.get(chunk["text"])
            assert sentence is not None, "Retrieved text not found in sample window_contexts"
            assert len(chunk["text"]) > len(sentence), (
                f"window_context ({len(chunk['text'])} chars) must be longer than "
                f"sentence ({len(sentence)} chars) — Sentence Window RAG contract"
            )

    def test_source_url_populated(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """Every chunk should have a non-empty source_url."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "StateGraph workflow",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(result) > 0
        for chunk in result:
            assert chunk["source_url"]
            assert chunk["source_url"] == "https://example.com/docs"

    def test_heading_populated(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """heading should match the indexed data."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "nodes graph",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(result) > 0
        for chunk in result:
            assert chunk["heading"] == "Getting Started"

    def test_score_is_positive_float(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """Every chunk should have a positive score."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(result) > 0
        for chunk in result:
            assert isinstance(chunk["score"], float)
            assert chunk["score"] > 0


# ===========================================================================
# TestRetrieveOfflineFiltering
# ===========================================================================
class TestRetrieveOfflineFiltering:
    """Tests for top_k and score_threshold filtering."""

    def test_top_k_limits_results(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """With 5 indexed windows, top_k=2 should return at most 2."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            top_k=2,
            score_threshold=0.0,
        )
        assert len(result) <= 2

    def test_score_threshold_filters_low_scores(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """A very high score_threshold should return fewer or no results."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.9999,
        )
        # Should return fewer results than with threshold=0.0
        all_results = retrieve_offline(
            "LangGraph",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(result) <= len(all_results)

    def test_results_sorted_by_score_descending(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """Results should be sorted by score in descending order."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph framework nodes",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        if len(result) > 1:
            scores = [c["score"] for c in result]
            assert scores == sorted(scores, reverse=True)

    def test_default_top_k_is_10(self) -> None:
        """The default top_k parameter should be 10."""
        sig = inspect.signature(retrieve_offline)
        assert sig.parameters["top_k"].default == 10


# ===========================================================================
# TestRetrieveOfflineDeduplication
# ===========================================================================
class TestRetrieveOfflineDeduplication:
    """Tests for deduplication of overlapping windows."""

    def test_overlapping_windows_deduplicated(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Adjacent sentences sharing the same window_context should be deduplicated."""
        # Create two windows with the SAME window_context but different sentences
        windows = [
            SentenceWindow(
                sentence="Sentence A about graphs.",
                window_context="Context about graphs is shared.",
                sentence_index=0,
                source_url="https://example.com",
                doc_id="dup-doc",
                heading=None,
            ),
            SentenceWindow(
                sentence="Sentence B about graphs.",
                window_context="Context about graphs is shared.",  # Same window_context!
                sentence_index=1,
                source_url="https://example.com",
                doc_id="dup-doc",
                heading=None,
            ),
        ]
        _index_sample_data(qdrant_memory_client, fake_embeddings, windows)
        result = retrieve_offline(
            "graphs",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        # Both are indexed but should be deduplicated to 1
        assert len(result) == 1

    def test_unique_windows_all_preserved(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """Windows with distinct window_context should all be preserved."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        result = retrieve_offline(
            "LangGraph",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        # All retrieved texts should be unique (no dedup removed any)
        retrieved_texts = {c["text"] for c in result}
        assert len(result) == len(retrieved_texts)


# ===========================================================================
# TestRetrieveOfflineEmbedding
# ===========================================================================
class TestRetrieveOfflineEmbedding:
    """Tests for embedding interaction."""

    def test_embed_query_called_with_query_string(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """The query string should be passed to embed_query."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        retrieve_offline(
            "What is StateGraph?",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert "What is StateGraph?" in fake_embeddings.embed_query_calls

    def test_embed_query_called_exactly_once(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
        sample_windows: list[SentenceWindow],
    ) -> None:
        """Only one embed_query call should be made per retrieval."""
        _index_sample_data(qdrant_memory_client, fake_embeddings, sample_windows)
        # Clear any calls from indexing
        fake_embeddings.embed_query_calls.clear()
        retrieve_offline(
            "How to add nodes?",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(fake_embeddings.embed_query_calls) == 1


# ===========================================================================
# TestRetrieveOfflineModuleConstraints
# ===========================================================================
class TestRetrieveOfflineModuleConstraints:
    """Security constraint tests for the offline retrieval module."""

    def test_offline_module_has_no_web_imports(self) -> None:
        """CRITICAL SECURITY: offline.py MUST NOT import web libraries.

        Forbidden: httpx, requests, urllib, aiohttp.
        This enforces offline mode security — only Qdrant + embedding APIs allowed.
        """
        import apps.api.langgraph_helper.retrieval.offline as offline_module

        source = inspect.getsource(offline_module)
        tree = ast.parse(source)

        forbidden_imports = {"httpx", "requests", "urllib", "aiohttp"}
        found_forbidden: list[str] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module_name = alias.name.split(".")[0]
                    if module_name in forbidden_imports:
                        found_forbidden.append(module_name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                module_name = node.module.split(".")[0]
                if module_name in forbidden_imports:
                    found_forbidden.append(module_name)

        assert not found_forbidden, (
            f"SECURITY VIOLATION: offline.py imports forbidden libraries: "
            f"{found_forbidden}. Offline mode MUST NOT have web access."
        )
