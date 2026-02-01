"""Integration tests for the full LangGraph StateGraph.

These tests verify end-to-end behavior of the graph with various scenarios.
All tests use @pytest.mark.asyncio and await app.ainvoke() for async execution.

The offline/online retrieve nodes are mocked to avoid requiring a running
Qdrant instance.  The generate_response function is mocked to avoid
requiring a real Gemini API key.  This isolates graph wiring from
external dependencies.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.api.langgraph_helper.graph import app
from apps.api.langgraph_helper.state import create_initial_state
from apps.api.models.chat import ChatMessage, ChatRequest

# Standard mocked LLM response used across integration tests
_MOCK_LLM_ANSWER = (
    "LangGraph is a framework for building agents. [Source: https://example.com/docs]"
)
_MOCK_LLM_CITATIONS = [{"source_url": "https://example.com/docs"}]


_MOCK_CONTEXT = [
    {
        "text": "LangGraph is a framework for building agents.",
        "source_url": "https://example.com/docs",
        "heading": "Getting Started",
        "score": 0.9,
    },
]


@pytest.fixture(autouse=True)
def _mock_external_deps():
    """Mock retrieval and LLM so graph tests don't need Qdrant or Gemini."""
    with (
        patch(
            "apps.api.langgraph_helper.nodes.retrieve.retrieve_offline",
            return_value=_MOCK_CONTEXT,
        ),
        patch("apps.api.langgraph_helper.nodes.retrieve.get_settings") as mock_settings,
        patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings"),
        patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient"),
        patch(
            "apps.api.langgraph_helper.nodes.generate.generate_response",
            new_callable=AsyncMock,
            return_value={
                "answer": _MOCK_LLM_ANSWER,
                "citations": _MOCK_LLM_CITATIONS,
            },
        ),
    ):
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        yield


class TestGraphFullFlowOffline:
    """Integration tests for offline mode full graph flow."""

    @pytest.mark.asyncio
    async def test_graph_full_flow_offline_returns_answer(self) -> None:
        """Full offline flow returns LLM-generated answer.

        The graph should:
        1. Route to retrieve_offline_node
        2. Pass through generate_answer_node (calls mocked LLM)
        3. Pass through finalize_node
        4. Return the mocked answer
        """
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

        assert result["answer"] == _MOCK_LLM_ANSWER


class TestGraphFullFlowOnline:
    """Integration tests for online mode full graph flow."""

    @pytest.mark.asyncio
    async def test_graph_full_flow_online_returns_answer(self) -> None:
        """Full online flow returns LLM-generated answer.

        The graph should:
        1. Route to retrieve_online_node
        2. Pass through generate_answer_node (calls mocked LLM)
        3. Pass through finalize_node
        4. Return the mocked answer
        """
        initial_state = {
            "mode": "online",
            "question": "",
            "messages": [{"role": "user", "content": "What is LangGraph?"}],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = await app.ainvoke(initial_state)

        assert result["answer"] == _MOCK_LLM_ANSWER


class TestGraphConversationHistory:
    """Integration tests for multi-turn conversation handling."""

    @pytest.mark.asyncio
    async def test_graph_full_flow_with_conversation_history(self) -> None:
        """Graph handles multi-turn conversations correctly.

        The graph should process messages with conversation history
        containing user, assistant, and user messages, and still
        return a valid result.
        """
        initial_state = {
            "mode": "offline",
            "question": "",
            "messages": [
                {"role": "user", "content": "Hello, I have a question."},
                {"role": "assistant", "content": "Sure, how can I help you?"},
                {"role": "user", "content": "What is a StateGraph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = await app.ainvoke(initial_state)

        assert result is not None
        assert "answer" in result
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    @pytest.mark.asyncio
    async def test_graph_full_flow_extracts_last_user_question(self) -> None:
        """With multiple user messages, extracts the last one as question.

        When there are multiple user messages in the history, the graph
        should extract the LAST user message as the current question.
        """
        initial_state = {
            "mode": "offline",
            "question": "",
            "messages": [
                {"role": "user", "content": "First question about nodes"},
                {"role": "assistant", "content": "Nodes are..."},
                {"role": "user", "content": "Second question about edges"},
                {"role": "assistant", "content": "Edges are..."},
                {"role": "user", "content": "Final question about StateGraph"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = await app.ainvoke(initial_state)

        # The route_mode_node should extract the last user message
        assert result["question"] == "Final question about StateGraph"


class TestGraphModePreservation:
    """Integration tests for mode preservation through graph execution."""

    @pytest.mark.asyncio
    async def test_graph_full_flow_preserves_mode_offline(self) -> None:
        """Mode 'offline' is preserved through graph execution."""
        initial_state = {
            "mode": "offline",
            "question": "",
            "messages": [{"role": "user", "content": "Test question"}],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = await app.ainvoke(initial_state)

        assert result["mode"] == "offline"

    @pytest.mark.asyncio
    async def test_graph_full_flow_preserves_mode_online(self) -> None:
        """Mode 'online' is preserved through graph execution."""
        initial_state = {
            "mode": "online",
            "question": "",
            "messages": [{"role": "user", "content": "Test question"}],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = await app.ainvoke(initial_state)

        assert result["mode"] == "online"


class TestGraphBehavior:
    """Integration tests for graph behavior with real LLM node."""

    @pytest.mark.asyncio
    async def test_graph_returns_context_from_retrieval(self) -> None:
        """Context is populated by retrieve node."""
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

        # Retrieval is mocked to return _MOCK_CONTEXT
        assert len(result["context"]) == 1

    @pytest.mark.asyncio
    async def test_graph_returns_citations_from_llm(self) -> None:
        """Citations are returned from the LLM-generated response."""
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

        # Mocked LLM returns citations
        assert len(result["citations"]) == 1
        assert result["citations"][0]["source_url"] == "https://example.com/docs"


class TestGraphStateCompleteness:
    """Integration tests for state completeness after graph execution."""

    @pytest.mark.asyncio
    async def test_graph_state_contains_all_fields_after_execution(self) -> None:
        """All AgentState fields present in result after execution."""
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

    @pytest.mark.asyncio
    async def test_graph_state_fields_have_correct_types(self) -> None:
        """All AgentState fields have correct types after execution."""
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

        assert result["mode"] in ("offline", "online")
        assert isinstance(result["question"], str)
        assert isinstance(result["messages"], list)
        assert isinstance(result["context"], list)
        assert isinstance(result["answer"], str)
        assert isinstance(result["citations"], list)
        assert isinstance(result["errors"], list)


class TestGraphWithCreateInitialState:
    """Integration tests using create_initial_state helper function."""

    @pytest.mark.asyncio
    async def test_graph_with_create_initial_state_offline(self) -> None:
        """Graph works correctly with state created via create_initial_state."""
        request = ChatRequest(
            mode="offline",
            messages=[
                ChatMessage(role="user", content="What is LangGraph?"),
            ],
        )

        initial_state = create_initial_state(request)
        result = await app.ainvoke(initial_state)

        assert result["answer"] == _MOCK_LLM_ANSWER
        assert result["mode"] == "offline"

    @pytest.mark.asyncio
    async def test_graph_with_create_initial_state_online(self) -> None:
        """Graph works correctly with online mode state from create_initial_state."""
        request = ChatRequest(
            mode="online",
            messages=[
                ChatMessage(role="user", content="What is LangGraph?"),
            ],
        )

        initial_state = create_initial_state(request)
        result = await app.ainvoke(initial_state)

        assert result["answer"] == _MOCK_LLM_ANSWER
        assert result["mode"] == "online"

    @pytest.mark.asyncio
    async def test_create_initial_state_extracts_question_correctly(self) -> None:
        """create_initial_state extracts question from last user message."""
        request = ChatRequest(
            mode="offline",
            messages=[
                ChatMessage(role="user", content="First question"),
                ChatMessage(role="assistant", content="First answer"),
                ChatMessage(role="user", content="Second question"),
            ],
        )

        initial_state = create_initial_state(request)

        assert initial_state["question"] == "Second question"

    @pytest.mark.asyncio
    async def test_graph_with_multi_turn_create_initial_state(self) -> None:
        """Graph handles multi-turn conversation from create_initial_state."""
        request = ChatRequest(
            mode="offline",
            messages=[
                ChatMessage(role="system", content="You are a helpful assistant."),
                ChatMessage(role="user", content="Hello"),
                ChatMessage(role="assistant", content="Hi there!"),
                ChatMessage(role="user", content="What is a node in LangGraph?"),
            ],
        )

        initial_state = create_initial_state(request)
        result = await app.ainvoke(initial_state)

        assert result["answer"] == _MOCK_LLM_ANSWER
        assert result["question"] == "What is a node in LangGraph?"


class TestGraphErrorHandling:
    """Integration tests for error handling scenarios."""

    @pytest.mark.asyncio
    async def test_graph_with_empty_question_still_works(self) -> None:
        """Graph handles empty question gracefully."""
        initial_state = {
            "mode": "offline",
            "question": "",
            "messages": [{"role": "system", "content": "System prompt only"}],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = await app.ainvoke(initial_state)

        assert result is not None
        assert "answer" in result

    @pytest.mark.asyncio
    async def test_graph_preserves_empty_errors_list(self) -> None:
        """Graph preserves empty errors list when no errors occur."""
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

        assert result["errors"] == []
