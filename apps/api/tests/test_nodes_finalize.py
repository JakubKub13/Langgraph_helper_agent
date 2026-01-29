"""Tests for finalize_node function.

TDD tests written FIRST before implementation.
"""

import copy

from apps.api.langgraph_helper.nodes.finalize import finalize_node
from apps.api.langgraph_helper.state import AgentState


class TestFinalizeNode:
    """Test suite for finalize_node function."""

    def test_finalize_node_returns_dict(self) -> None:
        """finalize_node should return a dict type."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is LangGraph?",
            "messages": [
                {"role": "user", "content": "What is LangGraph?"},
            ],
            "context": [{"text": "LangGraph is a framework"}],
            "answer": "LangGraph is a framework for building agents.",
            "citations": [{"source_url": "https://example.com"}],
            "errors": [],
        }

        result = finalize_node(state)

        assert isinstance(result, dict)

    def test_finalize_node_returns_empty_dict(self) -> None:
        """finalize_node should return an empty dict (passthrough behavior)."""
        state: AgentState = {
            "mode": "online",
            "question": "How do I add nodes?",
            "messages": [
                {"role": "user", "content": "How do I add nodes?"},
            ],
            "context": [{"text": "Use add_node() method"}],
            "answer": "Use the add_node() method on your StateGraph.",
            "citations": [{"source_url": "https://docs.example.com"}],
            "errors": [],
        }

        result = finalize_node(state)

        assert result == {}
        assert len(result) == 0

    def test_finalize_node_does_not_mutate_input_state(self) -> None:
        """finalize_node should not mutate the input state."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is StateGraph?",
            "messages": [
                {"role": "user", "content": "What is StateGraph?"},
                {"role": "assistant", "content": "StateGraph is..."},
            ],
            "context": [{"text": "StateGraph manages state transitions"}],
            "answer": "StateGraph is a core component of LangGraph.",
            "citations": [{"source_url": "https://langgraph.com"}],
            "errors": ["previous error"],
        }

        # Deep copy to compare after function call
        original_state = copy.deepcopy(state)

        finalize_node(state)

        # State should be unchanged
        assert state == original_state
