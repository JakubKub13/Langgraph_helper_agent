"""Tests for generate_answer_node function.

TDD tests for the real LLM-backed generate_answer_node.
All tests mock generate_response to isolate node logic from LLM.
"""

import copy
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from apps.api.langgraph_helper.nodes.generate import (
    _build_retrieval_error_message,
    _enrich_citations,
    _extract_context_citations,
    _merge_citations,
    _messages_to_dicts,
    generate_answer_node,
)
from apps.api.langgraph_helper.state import AgentState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_state(
    question: str = "What is LangGraph?",
    context: list[dict] | None = None,
    messages: list | None = None,
    errors: list[str] | None = None,
) -> AgentState:
    return AgentState(
        mode="offline",
        question=question,
        messages=messages or [{"role": "user", "content": question}],
        context=context or [],
        answer="",
        citations=[],
        errors=errors or [],
    )


def _sample_context() -> list[dict]:
    return [
        {
            "text": "LangGraph is a framework for building agents. It uses StateGraph.",
            "source_url": "https://example.com/docs",
            "heading": "Getting Started",
            "score": 0.9,
        },
        {
            "text": "Nodes process state and return partial updates.",
            "source_url": "https://example.com/nodes",
            "heading": "Nodes",
            "score": 0.8,
        },
    ]


def _mock_generate_response_result(
    answer: str = "LangGraph is a framework. [Source: https://example.com/docs]",
    citations: list[dict] | None = None,
) -> dict:
    return {
        "answer": answer,
        "citations": citations or [{"source_url": "https://example.com/docs"}],
    }


# ===========================================================================
# TestMessagesToDicts
# ===========================================================================
class TestMessagesToDicts:
    """Tests for _messages_to_dicts helper."""

    def test_converts_human_message(self) -> None:
        """HumanMessage should convert to role='user' dict."""
        msgs = [HumanMessage(content="Hello")]
        result = _messages_to_dicts(msgs)
        assert result == [{"role": "user", "content": "Hello"}]

    def test_converts_ai_message(self) -> None:
        """AIMessage should convert to role='assistant' dict."""
        msgs = [AIMessage(content="Hi there")]
        result = _messages_to_dicts(msgs)
        assert result == [{"role": "assistant", "content": "Hi there"}]

    def test_converts_system_message(self) -> None:
        """SystemMessage should convert to role='system' dict."""
        msgs = [SystemMessage(content="You are helpful")]
        result = _messages_to_dicts(msgs)
        assert result == [{"role": "system", "content": "You are helpful"}]

    def test_passes_through_dicts(self) -> None:
        """Plain dicts should pass through unchanged."""
        msgs = [{"role": "user", "content": "Hello"}]
        result = _messages_to_dicts(msgs)
        assert result == [{"role": "user", "content": "Hello"}]

    def test_handles_mixed_types(self) -> None:
        """Mixed LangChain messages and dicts should all convert."""
        msgs = [
            HumanMessage(content="Q1"),
            AIMessage(content="A1"),
            {"role": "user", "content": "Q2"},
        ]
        result = _messages_to_dicts(msgs)
        assert result == [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ]

    def test_empty_list(self) -> None:
        """Empty list should return empty list."""
        assert _messages_to_dicts([]) == []


# ===========================================================================
# TestEnrichCitations
# ===========================================================================
class TestEnrichCitations:
    """Tests for _enrich_citations helper."""

    def test_adds_title_from_context_heading(self) -> None:
        """Citation matching a context source_url should get heading as title."""
        citations = [{"source_url": "https://example.com/docs"}]
        context = [
            {
                "text": "Some text.",
                "source_url": "https://example.com/docs",
                "heading": "Getting Started",
                "score": 0.9,
            }
        ]
        result = _enrich_citations(citations, context)
        assert result[0]["title"] == "Getting Started"

    def test_no_match_leaves_title_none(self) -> None:
        """Citation with no matching context should have title=None."""
        citations = [{"source_url": "https://other.com/page"}]
        context = _sample_context()
        result = _enrich_citations(citations, context)
        assert result[0].get("title") is None

    def test_deduplicates_context_urls(self) -> None:
        """When multiple context items share a URL, use first heading."""
        citations = [{"source_url": "https://example.com/docs"}]
        context = [
            {
                "text": "First.",
                "source_url": "https://example.com/docs",
                "heading": "First Heading",
                "score": 0.9,
            },
            {
                "text": "Second.",
                "source_url": "https://example.com/docs",
                "heading": "Second Heading",
                "score": 0.8,
            },
        ]
        result = _enrich_citations(citations, context)
        assert result[0]["title"] == "First Heading"

    def test_handles_empty_citations(self) -> None:
        """Empty citations list should return empty list."""
        assert _enrich_citations([], _sample_context()) == []

    def test_handles_empty_context(self) -> None:
        """Empty context should return citations with no title."""
        citations = [{"source_url": "https://example.com/docs"}]
        result = _enrich_citations(citations, [])
        assert result[0].get("title") is None

    def test_handles_none_heading(self) -> None:
        """Context item with heading=None should set title=None."""
        citations = [{"source_url": "https://example.com/docs"}]
        context = [
            {
                "text": "Text.",
                "source_url": "https://example.com/docs",
                "heading": None,
                "score": 0.9,
            }
        ]
        result = _enrich_citations(citations, context)
        assert result[0].get("title") is None

    def test_preserves_existing_citation_fields(self) -> None:
        """Enrichment should not remove existing citation fields."""
        citations = [{"source_url": "https://example.com/docs", "line_range": "1-5"}]
        context = [
            {
                "text": "Text.",
                "source_url": "https://example.com/docs",
                "heading": "Intro",
                "score": 0.9,
            }
        ]
        result = _enrich_citations(citations, context)
        assert result[0]["source_url"] == "https://example.com/docs"
        assert result[0]["line_range"] == "1-5"
        assert result[0]["title"] == "Intro"


# ===========================================================================
# TestExtractContextCitations
# ===========================================================================
class TestExtractContextCitations:
    """Tests for _extract_context_citations helper."""

    def test_extracts_citations_from_context_items(self) -> None:
        """Each unique source_url in context should produce a citation."""
        context = _sample_context()
        result = _extract_context_citations(context)
        urls = {c["source_url"] for c in result}
        assert urls == {"https://example.com/docs", "https://example.com/nodes"}

    def test_includes_title_from_heading(self) -> None:
        """Citation title should come from context heading."""
        context = [
            {
                "text": "Some text.",
                "source_url": "https://example.com/docs",
                "heading": "Getting Started",
                "score": 0.9,
            }
        ]
        result = _extract_context_citations(context)
        assert result[0]["title"] == "Getting Started"

    def test_deduplicates_by_source_url(self) -> None:
        """Multiple context items with same source_url produce one citation."""
        context = [
            {
                "text": "First sentence.",
                "source_url": "https://example.com/docs",
                "heading": "First Heading",
                "score": 0.9,
            },
            {
                "text": "Second sentence.",
                "source_url": "https://example.com/docs",
                "heading": "Second Heading",
                "score": 0.8,
            },
        ]
        result = _extract_context_citations(context)
        assert len(result) == 1
        assert result[0]["source_url"] == "https://example.com/docs"

    def test_uses_first_heading_for_deduplication(self) -> None:
        """When deduplicating, keep the heading from the first (highest-score) item."""
        context = [
            {
                "text": "First.",
                "source_url": "https://example.com/docs",
                "heading": "Primary Heading",
                "score": 0.95,
            },
            {
                "text": "Second.",
                "source_url": "https://example.com/docs",
                "heading": "Other Heading",
                "score": 0.7,
            },
        ]
        result = _extract_context_citations(context)
        assert result[0]["title"] == "Primary Heading"

    def test_handles_none_heading(self) -> None:
        """Context with heading=None should produce citation with title=None."""
        context = [
            {
                "text": "Text.",
                "source_url": "https://example.com/docs",
                "heading": None,
                "score": 0.9,
            }
        ]
        result = _extract_context_citations(context)
        assert result[0].get("title") is None

    def test_handles_empty_context(self) -> None:
        """Empty context should return empty citations list."""
        assert _extract_context_citations([]) == []

    def test_skips_items_without_source_url(self) -> None:
        """Context items missing source_url should be skipped."""
        context = [
            {"text": "No URL.", "heading": "Test", "score": 0.9},
            {
                "text": "Has URL.",
                "source_url": "https://example.com/docs",
                "heading": "Test",
                "score": 0.8,
            },
        ]
        result = _extract_context_citations(context)
        assert len(result) == 1
        assert result[0]["source_url"] == "https://example.com/docs"

    def test_skips_items_with_empty_source_url(self) -> None:
        """Context items with empty string source_url should be skipped."""
        context = [
            {
                "text": "Empty URL.",
                "source_url": "",
                "heading": "Test",
                "score": 0.9,
            },
        ]
        result = _extract_context_citations(context)
        assert result == []


# ===========================================================================
# TestMergeCitations
# ===========================================================================
class TestMergeCitations:
    """Tests for _merge_citations helper."""

    def test_llm_citations_appear_first(self) -> None:
        """LLM-parsed citations should appear before context citations."""
        llm_citations = [{"source_url": "https://example.com/docs", "title": "Docs"}]
        context_citations = [{"source_url": "https://example.com/nodes", "title": "Nodes"}]
        result = _merge_citations(llm_citations, context_citations)
        assert result[0]["source_url"] == "https://example.com/docs"
        assert result[1]["source_url"] == "https://example.com/nodes"

    def test_deduplicates_by_source_url(self) -> None:
        """Same source_url in both lists should appear only once (LLM version wins)."""
        llm_citations = [{"source_url": "https://example.com/docs", "title": "LLM Title"}]
        context_citations = [{"source_url": "https://example.com/docs", "title": "Context Title"}]
        result = _merge_citations(llm_citations, context_citations)
        assert len(result) == 1
        assert result[0]["title"] == "LLM Title"

    def test_adds_context_only_citations(self) -> None:
        """Context citations not in LLM citations should be appended."""
        llm_citations = [{"source_url": "https://example.com/docs"}]
        context_citations = [
            {"source_url": "https://example.com/docs"},
            {"source_url": "https://example.com/nodes", "title": "Nodes"},
        ]
        result = _merge_citations(llm_citations, context_citations)
        assert len(result) == 2

    def test_empty_llm_citations_returns_context_citations(self) -> None:
        """When LLM returns no citations, should use context-based citations."""
        context_citations = [{"source_url": "https://example.com/docs", "title": "Docs"}]
        result = _merge_citations([], context_citations)
        assert len(result) == 1
        assert result[0]["source_url"] == "https://example.com/docs"

    def test_empty_context_citations_returns_llm_citations(self) -> None:
        """When no context citations, should return only LLM citations."""
        llm_citations = [{"source_url": "https://example.com/docs"}]
        result = _merge_citations(llm_citations, [])
        assert len(result) == 1

    def test_both_empty_returns_empty(self) -> None:
        """Both empty should return empty list."""
        assert _merge_citations([], []) == []

    def test_preserves_llm_citation_extra_fields(self) -> None:
        """LLM citation extra fields (like line_range) should be preserved."""
        llm_citations = [{"source_url": "https://example.com/docs", "line_range": "1-10"}]
        result = _merge_citations(llm_citations, [])
        assert result[0]["line_range"] == "1-10"


# ===========================================================================
# TestGenerateAnswerNode
# ===========================================================================
class TestGenerateAnswerNode:
    """Tests for generate_answer_node with mocked generate_response."""

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_calls_generate_response_with_correct_args(self, mock_gen: AsyncMock) -> None:
        """Node should call generate_response with question, context, and messages."""
        mock_gen.return_value = _mock_generate_response_result()
        context = _sample_context()
        state = _make_state(
            question="What is LangGraph?",
            context=context,
        )

        await generate_answer_node(state)

        mock_gen.assert_awaited_once()
        call_kwargs = mock_gen.call_args.kwargs
        assert call_kwargs["question"] == "What is LangGraph?"
        assert call_kwargs["context"] == context

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_returns_answer_from_generate_response(self, mock_gen: AsyncMock) -> None:
        """Node should return the answer from generate_response."""
        mock_gen.return_value = _mock_generate_response_result(answer="LangGraph builds agents.")
        state = _make_state(context=_sample_context())

        result = await generate_answer_node(state)

        assert result["answer"] == "LangGraph builds agents."

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_returns_citations_from_generate_response(self, mock_gen: AsyncMock) -> None:
        """Node should return LLM citation in merged results."""
        mock_gen.return_value = _mock_generate_response_result(
            citations=[{"source_url": "https://example.com/docs"}]
        )
        state = _make_state(context=_sample_context())

        result = await generate_answer_node(state)

        # LLM citation present; context-only citation also merged in
        urls = {c["source_url"] for c in result["citations"]}
        assert "https://example.com/docs" in urls

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_enriches_citations_with_heading_as_title(self, mock_gen: AsyncMock) -> None:
        """Citations matching context source_url should get heading as title."""
        mock_gen.return_value = _mock_generate_response_result(
            citations=[{"source_url": "https://example.com/docs"}]
        )
        state = _make_state(context=_sample_context())

        result = await generate_answer_node(state)

        assert result["citations"][0]["title"] == "Getting Started"

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_citations_without_matching_context_have_no_title(
        self, mock_gen: AsyncMock
    ) -> None:
        """Citations with no matching context should have title=None."""
        mock_gen.return_value = _mock_generate_response_result(
            citations=[{"source_url": "https://unmatched.com/page"}]
        )
        state = _make_state(context=_sample_context())

        result = await generate_answer_node(state)

        assert result["citations"][0].get("title") is None

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_returns_partial_update_with_answer_and_citations(
        self, mock_gen: AsyncMock
    ) -> None:
        """Result should only contain 'answer' and 'citations' keys."""
        mock_gen.return_value = _mock_generate_response_result()
        state = _make_state(context=_sample_context())

        result = await generate_answer_node(state)

        assert set(result.keys()) == {"answer", "citations"}

    @pytest.mark.asyncio
    async def test_skips_llm_call_when_errors_exist(self) -> None:
        """When errors exist in state, should return error message without LLM call."""
        state = _make_state(errors=["Retrieval failed: connection timeout"])

        result = await generate_answer_node(state)

        assert "unavailable" in result["answer"].lower() or "error" in result["answer"].lower()
        assert result["citations"] == []

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_empty_context_offline_suggests_online_mode(self, mock_gen: AsyncMock) -> None:
        """In offline mode with empty context, should suggest online mode."""
        state = _make_state(context=[], question="What is LangGraph?")

        result = await generate_answer_node(state)

        assert "online" in result["answer"].lower()
        assert result["citations"] == []
        mock_gen.assert_not_awaited()

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_empty_context_online_still_calls_llm(self, mock_gen: AsyncMock) -> None:
        """In online mode with empty context, should still call LLM."""
        mock_gen.return_value = {"answer": "Some answer", "citations": []}
        state = AgentState(
            mode="online",
            question="What is LangGraph?",
            messages=[{"role": "user", "content": "What is LangGraph?"}],
            context=[],
            answer="",
            citations=[],
            errors=[],
        )

        result = await generate_answer_node(state)

        mock_gen.assert_awaited_once()
        assert result["answer"] == "Some answer"

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_llm_error_does_not_attach_context_citations(self, mock_gen: AsyncMock) -> None:
        """When LLM returns an error, context citations should NOT be attached."""
        mock_gen.return_value = {
            "answer": "The service is experiencing too many requests.",
            "citations": [],
            "is_error": True,
        }
        state = _make_state(context=_sample_context())

        result = await generate_answer_node(state)

        assert result["citations"] == []
        assert "too many requests" in result["answer"].lower()

    @pytest.mark.asyncio
    async def test_qdrant_connection_error_gives_friendly_message(self) -> None:
        """Qdrant connection errors should produce a knowledge-base message."""
        state = _make_state(errors=["Qdrant connection error: Connection refused"])

        result = await generate_answer_node(state)

        assert "knowledge base" in result["answer"].lower()
        assert "unavailable" in result["answer"].lower()

    @pytest.mark.asyncio
    async def test_collection_not_found_suggests_sync(self) -> None:
        """Collection not found should suggest syncing docs."""
        state = _make_state(errors=["Collection not found error: Collection 'xyz' not found"])

        result = await generate_answer_node(state)

        assert "sync" in result["answer"].lower()

    @pytest.mark.asyncio
    async def test_embedding_error_gives_friendly_message(self) -> None:
        """Embedding API errors should produce a service message."""
        state = _make_state(errors=["Embedding API error: 429 quota exceeded"])

        result = await generate_answer_node(state)

        assert "embedding" in result["answer"].lower()
        assert "unavailable" in result["answer"].lower()

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_does_not_call_generate_response_when_errors_exist(
        self, mock_gen: AsyncMock
    ) -> None:
        """generate_response should NOT be called when errors are present."""
        state = _make_state(errors=["Prior error"])

        await generate_answer_node(state)

        mock_gen.assert_not_awaited()

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_does_not_mutate_input_state(self, mock_gen: AsyncMock) -> None:
        """Node should not mutate the input state."""
        mock_gen.return_value = _mock_generate_response_result()
        state = _make_state(context=_sample_context())
        original = copy.deepcopy(state)

        await generate_answer_node(state)

        assert state == original

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_passes_conversation_history(self, mock_gen: AsyncMock) -> None:
        """Messages from state should be passed to generate_response."""
        mock_gen.return_value = _mock_generate_response_result()
        state = _make_state(
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "What is LangGraph?"},
            ],
            context=_sample_context(),
        )

        await generate_answer_node(state)

        call_kwargs = mock_gen.call_args.kwargs
        messages = call_kwargs["messages"]
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[2]["content"] == "What is LangGraph?"

    @pytest.mark.asyncio
    async def test_handles_empty_context_offline_suggests_online(self) -> None:
        """In offline mode with empty context, should suggest online mode."""
        state = _make_state(context=[])

        result = await generate_answer_node(state)

        assert "online" in result["answer"].lower()
        assert result["citations"] == []

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_converts_langchain_messages_to_dicts(self, mock_gen: AsyncMock) -> None:
        """LangChain message objects from add_messages should be converted to dicts."""
        mock_gen.return_value = _mock_generate_response_result()
        state = _make_state(
            messages=[
                HumanMessage(content="Hello"),
                AIMessage(content="Hi!"),
                HumanMessage(content="What is LangGraph?"),
            ],
            context=_sample_context(),
        )

        await generate_answer_node(state)

        call_kwargs = mock_gen.call_args.kwargs
        messages = call_kwargs["messages"]
        # Should be dicts, not LangChain message objects
        for msg in messages:
            assert isinstance(msg, dict)
            assert "role" in msg
            assert "content" in msg

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_merges_llm_and_context_citations(self, mock_gen: AsyncMock) -> None:
        """Citations should include both LLM-parsed and context-derived sources."""
        # LLM only cites one URL, but context has two different sources
        mock_gen.return_value = _mock_generate_response_result(
            citations=[{"source_url": "https://example.com/docs"}]
        )
        state = _make_state(context=_sample_context())

        result = await generate_answer_node(state)

        urls = {c["source_url"] for c in result["citations"]}
        # Should include both LLM-cited URL and context-only URL
        assert "https://example.com/docs" in urls
        assert "https://example.com/nodes" in urls

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_llm_citations_appear_before_context_only_citations(
        self, mock_gen: AsyncMock
    ) -> None:
        """LLM-cited sources should appear before context-only sources."""
        mock_gen.return_value = _mock_generate_response_result(
            citations=[{"source_url": "https://example.com/nodes"}]
        )
        # Context has docs first (higher score), nodes second
        state = _make_state(context=_sample_context())

        result = await generate_answer_node(state)

        # LLM citation (nodes) should come first, then context-only (docs)
        assert result["citations"][0]["source_url"] == "https://example.com/nodes"
        assert result["citations"][1]["source_url"] == "https://example.com/docs"

    @patch("apps.api.langgraph_helper.nodes.generate.generate_response", new_callable=AsyncMock)
    @pytest.mark.asyncio
    async def test_context_only_citations_get_title_from_heading(self, mock_gen: AsyncMock) -> None:
        """Context-derived citations should include title from heading metadata."""
        mock_gen.return_value = _mock_generate_response_result(
            citations=[]  # LLM returns no citations
        )
        context = [
            {
                "text": "Some text.",
                "source_url": "https://example.com/docs",
                "heading": "Getting Started",
                "score": 0.9,
            },
        ]
        state = _make_state(context=context)

        result = await generate_answer_node(state)

        assert len(result["citations"]) == 1
        assert result["citations"][0]["source_url"] == "https://example.com/docs"
        assert result["citations"][0]["title"] == "Getting Started"


# ===========================================================================
# TestBuildRetrievalErrorMessage
# ===========================================================================
class TestBuildRetrievalErrorMessage:
    """Tests for _build_retrieval_error_message helper."""

    def test_connection_error_message(self) -> None:
        """Connection errors should mention knowledge base unavailability."""
        msg = _build_retrieval_error_message(["Qdrant connection error: refused"])
        assert "knowledge base" in msg.lower()
        assert "unavailable" in msg.lower()

    def test_collection_not_found_message(self) -> None:
        """Collection not found should suggest syncing docs."""
        msg = _build_retrieval_error_message(["Collection not found error: xyz"])
        assert "sync" in msg.lower()

    def test_embedding_error_message(self) -> None:
        """Embedding errors should mention embedding service."""
        msg = _build_retrieval_error_message(["Embedding API error: 429"])
        assert "embedding" in msg.lower()

    def test_generic_error_message(self) -> None:
        """Unrecognised errors should return generic message."""
        msg = _build_retrieval_error_message(["Retrieval failed: unknown"])
        assert "error" in msg.lower()

    def test_uses_first_matching_category(self) -> None:
        """When multiple errors exist, use the first categorised one."""
        msg = _build_retrieval_error_message([
            "Qdrant connection error: refused",
            "Embedding API error: 429",
        ])
        assert "knowledge base" in msg.lower()
