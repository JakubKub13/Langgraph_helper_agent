"""Tests for retrieve nodes (offline and online).

TDD tests written FIRST before implementation.
Tests the placeholder implementations that return empty context.
"""

import copy

from apps.api.langgraph_helper.nodes.retrieve import (
    retrieve_offline_node,
    retrieve_online_node,
)
from apps.api.langgraph_helper.state import AgentState


class TestRetrieveOfflineNode:
    """Test suite for retrieve_offline_node placeholder function."""

    def test_retrieve_offline_node_returns_context_key(self) -> None:
        """retrieve_offline_node should return a dict containing 'context' key."""
        state: AgentState = {
            "mode": "offline",
            "question": "What is StateGraph?",
            "messages": [
                {"role": "user", "content": "What is StateGraph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = retrieve_offline_node(state)

        assert "context" in result
        assert isinstance(result["context"], list)

    def test_retrieve_offline_node_returns_empty_context_list(self) -> None:
        """retrieve_offline_node placeholder should return empty context list.

        This is placeholder behavior - actual Qdrant retrieval comes in Phase 3.
        """
        state: AgentState = {
            "mode": "offline",
            "question": "How do I add nodes to a graph?",
            "messages": [
                {"role": "user", "content": "How do I add nodes to a graph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = retrieve_offline_node(state)

        assert result["context"] == []

    def test_retrieve_offline_node_returns_partial_update(self) -> None:
        """retrieve_offline_node should return partial update (only context key).

        Nodes in LangGraph return PARTIAL updates (dict), NOT full state.
        """
        state: AgentState = {
            "mode": "offline",
            "question": "What is LangGraph?",
            "messages": [
                {"role": "user", "content": "What is LangGraph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = retrieve_offline_node(state)

        # Should only have "context" key - partial update pattern
        assert list(result.keys()) == ["context"]
        assert isinstance(result, dict)

    def test_retrieve_offline_node_does_not_mutate_input_state(self) -> None:
        """retrieve_offline_node should not mutate the input state.

        LangGraph nodes should return new data, not modify state in place.
        """
        state: AgentState = {
            "mode": "offline",
            "question": "Test question",
            "messages": [
                {"role": "user", "content": "Test question"},
            ],
            "context": [{"existing": "context"}],  # Pre-existing context
            "answer": "existing answer",
            "citations": [{"url": "http://example.com"}],
            "errors": ["existing error"],
        }

        # Deep copy to compare later
        state_before = copy.deepcopy(state)

        retrieve_offline_node(state)

        # Original state should be unchanged
        assert state == state_before


class TestRetrieveModuleConstraints:
    """Tests for offline mode constraints on retrieve module."""

    def test_retrieve_module_does_not_import_web_libraries(self) -> None:
        """retrieve module MUST NOT import httpx, requests, urllib, or aiohttp.

        This is a CRITICAL security constraint for offline mode.
        """
        import ast
        import inspect

        import apps.api.langgraph_helper.nodes.retrieve as retrieve_module

        # Get the source code of the module
        source = inspect.getsource(retrieve_module)

        # Parse the source to find imports
        tree = ast.parse(source)

        forbidden_imports = {"httpx", "requests", "urllib", "aiohttp"}
        found_forbidden = []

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
            f"SECURITY VIOLATION: retrieve module imports forbidden libraries: "
            f"{found_forbidden}. Offline mode MUST NOT have web access."
        )


class TestRetrieveOnlineNode:
    """Test suite for retrieve_online_node placeholder function."""

    def test_retrieve_online_node_returns_context_key(self) -> None:
        """retrieve_online_node should return a dict containing 'context' key."""
        state: AgentState = {
            "mode": "online",
            "question": "What is StateGraph?",
            "messages": [
                {"role": "user", "content": "What is StateGraph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = retrieve_online_node(state)

        assert "context" in result
        assert isinstance(result["context"], list)

    def test_retrieve_online_node_returns_empty_context_list(self) -> None:
        """retrieve_online_node placeholder should return empty context list.

        This is placeholder behavior - actual web search + Qdrant retrieval
        will be implemented in Phase 3.
        """
        state: AgentState = {
            "mode": "online",
            "question": "How do I add nodes to a graph?",
            "messages": [
                {"role": "user", "content": "How do I add nodes to a graph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = retrieve_online_node(state)

        assert result["context"] == []

    def test_retrieve_online_node_returns_partial_update(self) -> None:
        """retrieve_online_node should return partial update (only context key).

        Nodes in LangGraph return PARTIAL updates (dict), NOT full state.
        """
        state: AgentState = {
            "mode": "online",
            "question": "What is LangGraph?",
            "messages": [
                {"role": "user", "content": "What is LangGraph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = retrieve_online_node(state)

        # Should only have "context" key - partial update pattern
        assert list(result.keys()) == ["context"]
        assert isinstance(result, dict)

    def test_retrieve_online_node_does_not_mutate_input_state(self) -> None:
        """retrieve_online_node should not mutate the input state.

        LangGraph nodes should return new data, not modify state in place.
        """
        state: AgentState = {
            "mode": "online",
            "question": "Test question",
            "messages": [
                {"role": "user", "content": "Test question"},
            ],
            "context": [{"existing": "context"}],  # Pre-existing context
            "answer": "existing answer",
            "citations": [{"url": "http://example.com"}],
            "errors": ["existing error"],
        }

        # Deep copy to compare later
        state_before = copy.deepcopy(state)

        retrieve_online_node(state)

        # Original state should be unchanged
        assert state == state_before
