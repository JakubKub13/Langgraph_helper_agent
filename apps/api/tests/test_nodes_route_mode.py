"""Tests for route_mode_node and mode_router functions.

TDD tests written FIRST before implementation.
"""


from apps.api.langgraph_helper.nodes.route_mode import mode_router, route_mode_node
from apps.api.langgraph_helper.state import AgentState


class TestRouteModeNode:
    """Test suite for route_mode_node function."""

    def test_route_mode_node_extracts_question_from_last_user_message(self) -> None:
        """route_mode_node should extract the question from the last user message."""
        state: AgentState = {
            "mode": "offline",
            "question": "",
            "messages": [
                {"role": "user", "content": "What is LangGraph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = route_mode_node(state)

        assert result["question"] == "What is LangGraph?"

    def test_route_mode_node_returns_partial_update(self) -> None:
        """route_mode_node should return a partial update dict with only 'question' key."""
        state: AgentState = {
            "mode": "offline",
            "question": "",
            "messages": [
                {"role": "user", "content": "How do I add nodes?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = route_mode_node(state)

        # Should only have "question" key - partial update pattern
        assert list(result.keys()) == ["question"]
        assert isinstance(result, dict)

    def test_route_mode_node_handles_multiple_user_messages(self) -> None:
        """route_mode_node should extract question from the LAST user message."""
        state: AgentState = {
            "mode": "online",
            "question": "",
            "messages": [
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Second question"},
                {"role": "assistant", "content": "Second answer"},
                {"role": "user", "content": "Third and final question"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = route_mode_node(state)

        assert result["question"] == "Third and final question"

    def test_route_mode_node_handles_no_user_messages(self) -> None:
        """route_mode_node should return empty string when no user messages exist."""
        state: AgentState = {
            "mode": "offline",
            "question": "",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "assistant", "content": "Hello!"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = route_mode_node(state)

        assert result["question"] == ""


class TestModeRouter:
    """Test suite for mode_router function."""

    def test_mode_router_returns_offline_when_mode_is_offline(self) -> None:
        """mode_router should return 'offline' when state mode is 'offline'."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is StateGraph?",
            "messages": [],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = mode_router(state)

        assert result == "offline"

    def test_mode_router_returns_online_when_mode_is_online(self) -> None:
        """mode_router should return 'online' when state mode is 'online'."""
        state: AgentState = {
            "mode": "online",
            "question": "Search the web for LangGraph tutorials",
            "messages": [],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = mode_router(state)

        assert result == "online"
