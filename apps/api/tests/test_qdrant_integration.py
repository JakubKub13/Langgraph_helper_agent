"""Integration tests with real Qdrant (in-memory) and mocked LLM.

These tests exercise the full retrieval pipeline using a real Qdrant
in-memory client.  Documents are indexed with Sentence Window RAG,
then queried to verify:

- window_context is returned (NOT sentence)
- Citations are extracted from context metadata
- The full retrieve → generate pipeline works end-to-end
- The graph can be invoked with real Qdrant retrieval

The LLM (generate_response) is ALWAYS mocked to avoid requiring
a Gemini API key.
"""

from unittest.mock import AsyncMock, patch

import pytest
from qdrant_client import QdrantClient

from apps.api.langgraph_helper.ingest.indexer import ensure_collection, index_windows
from apps.api.langgraph_helper.ingest.window_builder import SentenceWindow
from apps.api.langgraph_helper.nodes.generate import generate_answer_node
from apps.api.langgraph_helper.retrieval.offline import retrieve_offline
from apps.api.langgraph_helper.state import AgentState
from apps.api.tests.conftest import FakeEmbeddings

# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
COLLECTION = "test_integration"
VECTOR_DIM = 768

# Realistic sentence windows: 5 sentences from a mock LangGraph doc
_SENTENCES = [
    "LangGraph is a library for building stateful agents.",
    "It uses a StateGraph to define the workflow.",
    "Nodes process state and return partial updates.",
    "Edges connect nodes and define execution order.",
    "Conditional edges route execution based on state values.",
]

_SOURCE_URL = "https://docs.example.com/langgraph/guide"
_DOC_ID = "integration-test-doc"
_HEADING = "LangGraph Overview"


def _build_test_windows() -> list[SentenceWindow]:
    """Build SentenceWindow objects with realistic window_context."""
    windows: list[SentenceWindow] = []
    for i, sentence in enumerate(_SENTENCES):
        start = max(0, i - 2)
        end = min(len(_SENTENCES), i + 4)
        window_context = " ".join(_SENTENCES[start:end])
        windows.append(
            SentenceWindow(
                sentence=sentence,
                window_context=window_context,
                sentence_index=i,
                source_url=_SOURCE_URL,
                doc_id=_DOC_ID,
                heading=_HEADING,
            )
        )
    return windows


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def embeddings() -> FakeEmbeddings:
    """Deterministic fake embeddings (768-dim)."""
    return FakeEmbeddings(dimension=VECTOR_DIM)


@pytest.fixture
def qdrant(embeddings: FakeEmbeddings) -> QdrantClient:
    """In-memory Qdrant client with indexed test windows."""
    client = QdrantClient(":memory:")
    ensure_collection(client, COLLECTION, VECTOR_DIM)
    windows = _build_test_windows()
    index_windows(windows, COLLECTION, embeddings, client=client)
    yield client  # type: ignore[misc]
    client.close()


# ===========================================================================
# TestIndexAndRetrievePipeline
# ===========================================================================
class TestIndexAndRetrievePipeline:
    """Tests for the index → retrieve pipeline with real Qdrant."""

    def test_retrieval_returns_results(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Querying indexed collection should return non-empty results."""
        results = retrieve_offline(
            "What is StateGraph?",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert len(results) > 0

    def test_retrieval_returns_doc_chunks(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Each result should be a DocChunk with required fields."""
        results = retrieve_offline(
            "StateGraph workflow",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        for chunk in results:
            assert "text" in chunk
            assert "source_url" in chunk
            assert "heading" in chunk
            assert "score" in chunk

    def test_retrieval_returns_window_context_not_sentence(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Retrieved text should be window_context (multi-sentence), NOT a single sentence."""
        results = retrieve_offline(
            "StateGraph",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert len(results) > 0
        for chunk in results:
            # window_context contains multiple sentences (joined by space)
            # It should be LONGER than any individual sentence
            assert len(chunk["text"]) > len(min(_SENTENCES, key=len))
            # Verify it's not exactly one of the original sentences
            assert chunk["text"] not in _SENTENCES

    def test_retrieval_returns_correct_source_url(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Retrieved chunks should have the source_url from indexing."""
        results = retrieve_offline(
            "LangGraph agents",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        for chunk in results:
            assert chunk["source_url"] == _SOURCE_URL

    def test_retrieval_returns_correct_heading(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Retrieved chunks should have the heading from indexing."""
        results = retrieve_offline(
            "nodes and edges",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        for chunk in results:
            assert chunk["heading"] == _HEADING

    def test_retrieval_scores_are_positive(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Scores should be positive floats."""
        results = retrieve_offline(
            "LangGraph",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        for chunk in results:
            assert isinstance(chunk["score"], float)
            assert chunk["score"] > 0

    def test_retrieval_respects_top_k(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """top_k should limit number of results."""
        results = retrieve_offline(
            "LangGraph",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
            top_k=2,
            score_threshold=0.0,
        )
        assert len(results) <= 2

    def test_retrieval_deduplicates_overlapping_windows(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Overlapping windows with identical text should be deduplicated."""
        results = retrieve_offline(
            "LangGraph",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
            top_k=10,
            score_threshold=0.0,
        )
        texts = [r["text"] for r in results]
        # No duplicate text entries
        assert len(texts) == len(set(texts))

    def test_empty_query_returns_empty(
        self, qdrant: QdrantClient, embeddings: FakeEmbeddings
    ) -> None:
        """Empty query should return empty results."""
        results = retrieve_offline(
            "",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert results == []


# ===========================================================================
# TestRetrieveToGeneratePipeline
# ===========================================================================
class TestRetrieveToGeneratePipeline:
    """Tests for the full retrieve → generate pipeline with real Qdrant."""

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_generate_receives_window_context_from_retrieval(
        self,
        mock_gen: AsyncMock,
        qdrant: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """generate_response should receive window_context in context, not sentence."""
        mock_gen.return_value = {"answer": "Mocked answer.", "citations": []}

        # Step 1: Real retrieval from Qdrant
        chunks = retrieve_offline(
            "What is StateGraph?",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )
        assert len(chunks) > 0

        # Step 2: Feed into generate_answer_node
        state = AgentState(
            mode="offline",
            question="What is StateGraph?",
            messages=[{"role": "user", "content": "What is StateGraph?"}],
            context=chunks,
            answer="",
            citations=[],
            errors=[],
        )
        await generate_answer_node(state)

        # Step 3: Verify context passed to LLM is window_context
        call_kwargs = mock_gen.call_args.kwargs
        for ctx in call_kwargs["context"]:
            # Context text should be multi-sentence window, not a single sentence
            assert ctx["text"] not in _SENTENCES

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_pipeline_returns_answer_and_citations(
        self,
        mock_gen: AsyncMock,
        qdrant: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Full pipeline should return answer from LLM and citations from context."""
        mock_gen.return_value = {
            "answer": "StateGraph defines workflows. [Source: https://docs.example.com/langgraph/guide]",
            "citations": [{"source_url": _SOURCE_URL}],
        }

        chunks = retrieve_offline(
            "StateGraph workflow",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )

        state = AgentState(
            mode="offline",
            question="What is a StateGraph?",
            messages=[{"role": "user", "content": "What is a StateGraph?"}],
            context=chunks,
            answer="",
            citations=[],
            errors=[],
        )
        result = await generate_answer_node(state)

        assert "StateGraph" in result["answer"]
        assert len(result["citations"]) >= 1
        urls = {c["source_url"] for c in result["citations"]}
        assert _SOURCE_URL in urls

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_pipeline_enriches_citations_with_heading(
        self,
        mock_gen: AsyncMock,
        qdrant: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Citations should be enriched with title from context heading metadata."""
        mock_gen.return_value = {
            "answer": "Answer. [Source: https://docs.example.com/langgraph/guide]",
            "citations": [{"source_url": _SOURCE_URL}],
        }

        chunks = retrieve_offline(
            "LangGraph agents",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
        )

        state = AgentState(
            mode="offline",
            question="What is LangGraph?",
            messages=[{"role": "user", "content": "What is LangGraph?"}],
            context=chunks,
            answer="",
            citations=[],
            errors=[],
        )
        result = await generate_answer_node(state)

        # Find the LLM-cited citation
        matching = [c for c in result["citations"] if c["source_url"] == _SOURCE_URL]
        assert len(matching) >= 1
        assert matching[0].get("title") == _HEADING

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_pipeline_context_citations_when_llm_returns_none(
        self,
        mock_gen: AsyncMock,
        qdrant: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Even when LLM returns no citations, context metadata should provide them."""
        mock_gen.return_value = {
            "answer": "LangGraph is great for building agents.",
            "citations": [],
        }

        chunks = retrieve_offline(
            "LangGraph",
            client=qdrant,
            embeddings=embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        assert len(chunks) > 0

        state = AgentState(
            mode="offline",
            question="What is LangGraph?",
            messages=[{"role": "user", "content": "What is LangGraph?"}],
            context=chunks,
            answer="",
            citations=[],
            errors=[],
        )
        result = await generate_answer_node(state)

        # Context-derived citations should still appear
        assert len(result["citations"]) >= 1
        assert result["citations"][0]["source_url"] == _SOURCE_URL


# ===========================================================================
# TestFullGraphWithRealQdrant
# ===========================================================================
class TestFullGraphWithRealQdrant:
    """Tests for the full LangGraph StateGraph with real Qdrant retrieval."""

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_graph_offline_with_real_qdrant(
        self,
        mock_gen: AsyncMock,
        qdrant: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Full graph invocation with real Qdrant retrieval in offline mode."""
        mock_gen.return_value = {
            "answer": "LangGraph uses StateGraph. [Source: https://docs.example.com/langgraph/guide]",
            "citations": [{"source_url": _SOURCE_URL}],
        }

        from apps.api.langgraph_helper.graph import app

        # Patch the node dependencies to use our in-memory Qdrant
        with (
            patch("apps.api.langgraph_helper.nodes.retrieve.get_settings") as mock_settings,
            patch(
                "apps.api.langgraph_helper.nodes.retrieve.QdrantClient",
                return_value=qdrant,
            ),
            patch(
                "apps.api.langgraph_helper.nodes.retrieve.get_embeddings",
                return_value=embeddings,
            ),
        ):
            mock_settings.return_value.qdrant_url = "http://localhost:6333"
            mock_settings.return_value.qdrant_collection = COLLECTION

            initial_state = {
                "mode": "offline",
                "question": "",
                "messages": [{"role": "user", "content": "What is a StateGraph?"}],
                "context": [],
                "answer": "",
                "citations": [],
                "errors": [],
            }

            result = await app.ainvoke(initial_state)

        assert result["answer"] != ""
        assert "StateGraph" in result["answer"]
        assert len(result["citations"]) >= 1
        assert result["errors"] == []

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_graph_retrieves_window_context_not_sentence(
        self,
        mock_gen: AsyncMock,
        qdrant: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Verify the graph passes window_context (not sentence) to the LLM."""
        mock_gen.return_value = {"answer": "Answer.", "citations": []}

        from apps.api.langgraph_helper.graph import app

        with (
            patch("apps.api.langgraph_helper.nodes.retrieve.get_settings") as mock_settings,
            patch(
                "apps.api.langgraph_helper.nodes.retrieve.QdrantClient",
                return_value=qdrant,
            ),
            patch(
                "apps.api.langgraph_helper.nodes.retrieve.get_embeddings",
                return_value=embeddings,
            ),
        ):
            mock_settings.return_value.qdrant_url = "http://localhost:6333"
            mock_settings.return_value.qdrant_collection = COLLECTION

            initial_state = {
                "mode": "offline",
                "question": "",
                "messages": [{"role": "user", "content": "How do nodes work?"}],
                "context": [],
                "answer": "",
                "citations": [],
                "errors": [],
            }

            result = await app.ainvoke(initial_state)

        assert result is not None  # Graph completed

        # The context passed to generate_response should be window_context
        call_kwargs = mock_gen.call_args.kwargs
        for ctx in call_kwargs["context"]:
            # Window context is multi-sentence; not a bare sentence
            assert ctx["text"] not in _SENTENCES

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_graph_extracts_question_from_messages(
        self,
        mock_gen: AsyncMock,
        qdrant: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Graph should extract the last user message as the question."""
        mock_gen.return_value = {"answer": "Answer.", "citations": []}

        from apps.api.langgraph_helper.graph import app

        with (
            patch("apps.api.langgraph_helper.nodes.retrieve.get_settings") as mock_settings,
            patch(
                "apps.api.langgraph_helper.nodes.retrieve.QdrantClient",
                return_value=qdrant,
            ),
            patch(
                "apps.api.langgraph_helper.nodes.retrieve.get_embeddings",
                return_value=embeddings,
            ),
        ):
            mock_settings.return_value.qdrant_url = "http://localhost:6333"
            mock_settings.return_value.qdrant_collection = COLLECTION

            initial_state = {
                "mode": "offline",
                "question": "",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi!"},
                    {"role": "user", "content": "What is a StateGraph?"},
                ],
                "context": [],
                "answer": "",
                "citations": [],
                "errors": [],
            }

            result = await app.ainvoke(initial_state)

        assert result["question"] == "What is a StateGraph?"

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_graph_state_complete_after_execution(
        self,
        mock_gen: AsyncMock,
        qdrant: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """All AgentState fields should be present after graph execution."""
        mock_gen.return_value = {"answer": "Answer.", "citations": []}

        from apps.api.langgraph_helper.graph import app

        with (
            patch("apps.api.langgraph_helper.nodes.retrieve.get_settings") as mock_settings,
            patch(
                "apps.api.langgraph_helper.nodes.retrieve.QdrantClient",
                return_value=qdrant,
            ),
            patch(
                "apps.api.langgraph_helper.nodes.retrieve.get_embeddings",
                return_value=embeddings,
            ),
        ):
            mock_settings.return_value.qdrant_url = "http://localhost:6333"
            mock_settings.return_value.qdrant_collection = COLLECTION

            initial_state = {
                "mode": "offline",
                "question": "",
                "messages": [{"role": "user", "content": "What is LangGraph?"}],
                "context": [],
                "answer": "",
                "citations": [],
                "errors": [],
            }

            result = await app.ainvoke(initial_state)

        assert "mode" in result
        assert "question" in result
        assert "messages" in result
        assert "context" in result
        assert "answer" in result
        assert "citations" in result
        assert "errors" in result
        assert result["mode"] == "offline"
        assert isinstance(result["context"], list)
        assert len(result["context"]) > 0  # Real Qdrant should return results


# ===========================================================================
# TestMultiSourceRetrieval
# ===========================================================================
class TestMultiSourceRetrieval:
    """Tests for retrieval across multiple source documents."""

    @pytest.fixture
    def qdrant_multi_source(self, embeddings: FakeEmbeddings) -> QdrantClient:
        """In-memory Qdrant with windows from two different sources."""
        client = QdrantClient(":memory:")
        ensure_collection(client, COLLECTION, VECTOR_DIM)

        # Source 1: LangGraph docs
        windows_1 = [
            SentenceWindow(
                sentence="LangGraph is a framework for building agents.",
                window_context="LangGraph is a framework for building agents. It uses StateGraph.",
                sentence_index=0,
                source_url="https://docs.example.com/langgraph",
                doc_id="doc-langgraph",
                heading="LangGraph Intro",
            ),
            SentenceWindow(
                sentence="It uses StateGraph to define workflows.",
                window_context="LangGraph is a framework. It uses StateGraph to define workflows. Nodes process state.",
                sentence_index=1,
                source_url="https://docs.example.com/langgraph",
                doc_id="doc-langgraph",
                heading="LangGraph Intro",
            ),
        ]

        # Source 2: LangChain docs
        windows_2 = [
            SentenceWindow(
                sentence="LangChain provides tools for building LLM apps.",
                window_context="LangChain provides tools for building LLM apps. It includes chains and agents.",
                sentence_index=0,
                source_url="https://docs.example.com/langchain",
                doc_id="doc-langchain",
                heading="LangChain Overview",
            ),
        ]

        index_windows(windows_1, COLLECTION, embeddings, client=client)
        index_windows(windows_2, COLLECTION, embeddings, client=client)

        yield client  # type: ignore[misc]
        client.close()

    def test_retrieval_returns_chunks_from_multiple_sources(
        self,
        qdrant_multi_source: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Retrieval should return chunks from different source documents."""
        results = retrieve_offline(
            "building agents and LLM apps",
            client=qdrant_multi_source,
            embeddings=embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )
        urls = {r["source_url"] for r in results}
        # Should find results from both sources
        assert len(urls) >= 2

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_citations_include_all_retrieved_sources(
        self,
        mock_gen: AsyncMock,
        qdrant_multi_source: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Citations should include all unique source_urls from retrieved context."""
        mock_gen.return_value = {
            "answer": "Answer about agents.",
            "citations": [],  # LLM returns no citations
        }

        chunks = retrieve_offline(
            "building agents and LLM apps",
            client=qdrant_multi_source,
            embeddings=embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )

        state = AgentState(
            mode="offline",
            question="How to build agents?",
            messages=[{"role": "user", "content": "How to build agents?"}],
            context=chunks,
            answer="",
            citations=[],
            errors=[],
        )
        result = await generate_answer_node(state)

        citation_urls = {c["source_url"] for c in result["citations"]}
        context_urls = {c["source_url"] for c in chunks}
        # All context source URLs should appear in citations
        assert context_urls.issubset(citation_urls)

    @patch(
        "apps.api.langgraph_helper.nodes.generate.generate_response",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_multi_source_citations_have_correct_titles(
        self,
        mock_gen: AsyncMock,
        qdrant_multi_source: QdrantClient,
        embeddings: FakeEmbeddings,
    ) -> None:
        """Each citation should have the correct title from its source heading."""
        mock_gen.return_value = {
            "answer": "Answer.",
            "citations": [
                {"source_url": "https://docs.example.com/langgraph"},
            ],
        }

        chunks = retrieve_offline(
            "building agents and LLM apps",
            client=qdrant_multi_source,
            embeddings=embeddings,
            collection_name=COLLECTION,
            score_threshold=0.0,
        )

        state = AgentState(
            mode="offline",
            question="How to build agents?",
            messages=[{"role": "user", "content": "How to build agents?"}],
            context=chunks,
            answer="",
            citations=[],
            errors=[],
        )
        result = await generate_answer_node(state)

        title_by_url = {c["source_url"]: c.get("title") for c in result["citations"]}
        assert title_by_url.get("https://docs.example.com/langgraph") == "LangGraph Intro"
        assert title_by_url.get("https://docs.example.com/langchain") == "LangChain Overview"
