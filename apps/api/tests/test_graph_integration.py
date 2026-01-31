"""Integration tests for the full LangGraph StateGraph.

These tests verify end-to-end behavior of the graph with various scenarios.
All tests use @pytest.mark.asyncio and await app.ainvoke() for async execution.

The offline retrieve node is mocked to avoid requiring a running Qdrant
instance.  This isolates graph wiring from external dependencies.
"""

from unittest.mock import patch

import pytest

from apps.api.langgraph_helper.graph import app
from apps.api.langgraph_helper.state import create_initial_state
from apps.api.models.chat import ChatMessage, ChatRequest


@pytest.fixture(autouse=True)
def _mock_offline_retrieval():
    """Mock the offline retrieval so graph tests don't need Qdrant."""
    with (
        patch(
            "apps.api.langgraph_helper.nodes.retrieve.retrieve_offline",
            return_value=[],
        ),
        patch("apps.api.langgraph_helper.nodes.retrieve.get_settings") as mock_settings,
        patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings"),
        patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient"),
    ):
        from unittest.mock import MagicMock

        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        yield


class TestGraphFullFlowOffline:
    """Integration tests for offline mode full graph flow."""

    @pytest.mark.asyncio
    async def test_graph_full_flow_offline_returns_placeholder_answer(self) -> None:
        """Full offline flow returns expected placeholder answer.

        The graph should:
        1. Route to retrieve_offline_node
        2. Pass through generate_answer_node (returns placeholder)
        3. Pass through finalize_node
        4. Return 'placeholder answer' as the answer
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

        assert result["answer"] == "placeholder answer"


class TestGraphFullFlowOnline:
    """Integration tests for online mode full graph flow."""

    @pytest.mark.asyncio
    async def test_graph_full_flow_online_returns_placeholder_answer(self) -> None:
        """Full online flow returns expected placeholder answer.

        The graph should:
        1. Route to retrieve_online_node
        2. Pass through generate_answer_node (returns placeholder)
        3. Pass through finalize_node
        4. Return 'placeholder answer' as the answer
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

        assert result["answer"] == "placeholder answer"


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

        # Should complete successfully with multi-turn history
        assert result is not None
        assert "answer" in result
        assert result["answer"] == "placeholder answer"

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
        """Mode 'offline' is preserved through graph execution.

        The mode field should remain unchanged after graph execution.
        """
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
        """Mode 'online' is preserved through graph execution.

        The mode field should remain unchanged after graph execution.
        """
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


class TestGraphPlaceholderBehavior:
    """Integration tests for placeholder behavior in current implementation."""

    @pytest.mark.asyncio
    async def test_graph_full_flow_returns_empty_context_placeholder(self) -> None:
        """Context is empty in placeholder implementation.

        The current placeholder retrieve nodes return empty context.
        This verifies that behavior is consistent.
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

        assert result["context"] == []

    @pytest.mark.asyncio
    async def test_graph_full_flow_returns_empty_citations_placeholder(self) -> None:
        """Citations are empty in placeholder implementation.

        The current placeholder generate node returns empty citations.
        This verifies that behavior is consistent.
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

        assert result["citations"] == []


class TestGraphStateCompleteness:
    """Integration tests for state completeness after graph execution."""

    @pytest.mark.asyncio
    async def test_graph_state_contains_all_fields_after_execution(self) -> None:
        """All AgentState fields present in result after execution.

        The result should contain all fields defined in AgentState:
        - mode
        - question
        - messages
        - context
        - answer
        - citations
        - errors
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

        # Verify all AgentState fields are present
        assert "mode" in result
        assert "question" in result
        assert "messages" in result
        assert "context" in result
        assert "answer" in result
        assert "citations" in result
        assert "errors" in result

    @pytest.mark.asyncio
    async def test_graph_state_fields_have_correct_types(self) -> None:
        """All AgentState fields have correct types after execution.

        Verify type correctness of each field in the result.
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

        # Verify field types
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
        """Graph works correctly with state created via create_initial_state.

        Verify that the helper function creates valid initial state
        that the graph can process successfully.
        """
        request = ChatRequest(
            mode="offline",
            messages=[
                ChatMessage(role="user", content="What is LangGraph?"),
            ],
        )

        initial_state = create_initial_state(request)
        result = await app.ainvoke(initial_state)

        assert result["answer"] == "placeholder answer"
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

        assert result["answer"] == "placeholder answer"
        assert result["mode"] == "online"

    @pytest.mark.asyncio
    async def test_create_initial_state_extracts_question_correctly(self) -> None:
        """create_initial_state extracts question from last user message.

        When using create_initial_state, it should pre-populate the question
        field with the last user message content.
        """
        request = ChatRequest(
            mode="offline",
            messages=[
                ChatMessage(role="user", content="First question"),
                ChatMessage(role="assistant", content="First answer"),
                ChatMessage(role="user", content="Second question"),
            ],
        )

        initial_state = create_initial_state(request)

        # create_initial_state should extract the last user message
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

        assert result["answer"] == "placeholder answer"
        # The question should be extracted (either by create_initial_state or route_mode_node)
        assert result["question"] == "What is a node in LangGraph?"


class TestGraphErrorHandling:
    """Integration tests for error handling scenarios."""

    @pytest.mark.asyncio
    async def test_graph_with_empty_question_still_works(self) -> None:
        """Graph handles empty question gracefully.

        When no user message exists or question is empty, the graph
        should still complete without crashing.
        """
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

        # Should complete successfully even with empty question
        assert result is not None
        assert "answer" in result

    @pytest.mark.asyncio
    async def test_graph_preserves_empty_errors_list(self) -> None:
        """Graph preserves empty errors list when no errors occur.

        Under normal execution, the errors list should remain empty.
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

        assert result["errors"] == []
