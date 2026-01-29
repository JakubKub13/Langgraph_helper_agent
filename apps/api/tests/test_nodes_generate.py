"""Tests for generate_answer_node function.

TDD tests written FIRST before implementation.
"""

import copy

from apps.api.langgraph_helper.nodes.generate import generate_answer_node
from apps.api.langgraph_helper.state import AgentState


class TestGenerateAnswerNode:
    """Test suite for generate_answer_node function."""

    def test_generate_answer_node_returns_answer_key(self) -> None:
        """generate_answer_node should return a dict containing 'answer' key."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is LangGraph?",
            "messages": [
                {"role": "user", "content": "What is LangGraph?"},
            ],
            "context": [{"text": "LangGraph is a library.", "source_url": "http://example.com"}],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = generate_answer_node(state)

        assert "answer" in result
        assert isinstance(result["answer"], str)

    def test_generate_answer_node_returns_citations_key(self) -> None:
        """generate_answer_node should return a dict containing 'citations' key."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is StateGraph?",
            "messages": [
                {"role": "user", "content": "What is StateGraph?"},
            ],
            "context": [{"text": "StateGraph is a graph.", "source_url": "http://example.com"}],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = generate_answer_node(state)

        assert "citations" in result
        assert isinstance(result["citations"], list)

    def test_generate_answer_node_returns_partial_update(self) -> None:
        """generate_answer_node should return partial update with only answer and citations keys."""
        state: AgentState = {
            "mode": "offline",
            "question": "How do I add nodes?",
            "messages": [
                {"role": "user", "content": "How do I add nodes?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = generate_answer_node(state)

        # Should only have "answer" and "citations" keys - partial update pattern
        assert set(result.keys()) == {"answer", "citations"}
        assert isinstance(result, dict)

    def test_generate_answer_node_placeholder_returns_placeholder_answer(self) -> None:
        """generate_answer_node placeholder should return 'placeholder answer'."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is LangChain?",
            "messages": [
                {"role": "user", "content": "What is LangChain?"},
            ],
            "context": [{"text": "LangChain context.", "source_url": "http://example.com"}],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = generate_answer_node(state)

        assert result["answer"] == "placeholder answer"
        assert result["citations"] == []

    def test_generate_answer_node_returns_error_message_when_errors_exist(self) -> None:
        """generate_answer_node should return error message when errors present in state."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is LangGraph?",
            "messages": [
                {"role": "user", "content": "What is LangGraph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": ["Retrieval failed: connection timeout"],
        }

        result = generate_answer_node(state)

        assert "answer" in result
        assert "error" in result["answer"].lower() or "encountered" in result["answer"].lower()
        assert result["citations"] == []

    def test_generate_answer_node_does_not_mutate_input_state(self) -> None:
        """generate_answer_node should not mutate the input state."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is LangGraph?",
            "messages": [
                {"role": "user", "content": "What is LangGraph?"},
            ],
            "context": [{"text": "Some context.", "source_url": "http://example.com"}],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        # Deep copy to compare later
        original_state = copy.deepcopy(state)

        generate_answer_node(state)

        # State should not be mutated
        assert state == original_state
