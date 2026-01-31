"""Tests for retrieve nodes (offline and online).

Tests for retrieve_offline_node use mocking to isolate the node logic
from the actual retrieval function.  TestRetrieveModuleConstraints and
TestRetrieveOnlineNode are kept from the original placeholder tests.
"""

import copy
from unittest.mock import MagicMock, patch

from apps.api.langgraph_helper.nodes.retrieve import (
    retrieve_offline_node,
    retrieve_online_node,
)
from apps.api.langgraph_helper.state import AgentState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_state(
    question: str = "What is StateGraph?",
    errors: list[str] | None = None,
) -> AgentState:
    return AgentState(
        mode="offline",
        question=question,
        messages=[{"role": "user", "content": question}],
        context=[],
        answer="",
        citations=[],
        errors=errors or [],
    )


def _sample_chunks() -> list[dict]:
    return [
        {
            "text": "LangGraph is a framework. It uses StateGraph.",
            "source_url": "https://example.com/docs",
            "heading": "Getting Started",
            "score": 0.9,
        },
        {
            "text": "Nodes process state and return partial updates.",
            "source_url": "https://example.com/docs",
            "heading": "Nodes",
            "score": 0.8,
        },
        {
            "text": "Edges connect nodes in the graph.",
            "source_url": "https://example.com/docs",
            "heading": "Edges",
            "score": 0.7,
        },
    ]


# ===========================================================================
# TestRetrieveOfflineNode
# ===========================================================================
class TestRetrieveOfflineNode:
    """Test suite for retrieve_offline_node with mocked retrieval."""

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_returns_context_key_with_doc_chunks(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """retrieve_offline_node should return context with DocChunks."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.return_value = _sample_chunks()

        result = retrieve_offline_node(_make_state())

        assert "context" in result
        assert isinstance(result["context"], list)
        assert len(result["context"]) == 3

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_context_items_have_expected_keys(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """Each context item should have text, source_url, heading, score."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.return_value = _sample_chunks()

        result = retrieve_offline_node(_make_state())

        for item in result["context"]:
            assert "text" in item
            assert "source_url" in item
            assert "heading" in item
            assert "score" in item

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_passes_question_from_state(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """The node should pass state['question'] to retrieve_offline."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.return_value = []

        retrieve_offline_node(_make_state(question="How to add nodes?"))

        mock_retrieve.assert_called_once()
        call_args = mock_retrieve.call_args
        assert call_args[0][0] == "How to add nodes?"

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_returns_partial_update_on_success(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """On success, result should only contain 'context' key (partial update)."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.return_value = _sample_chunks()

        result = retrieve_offline_node(_make_state())

        assert set(result.keys()) == {"context"}

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_does_not_mutate_input_state(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """The node should not mutate the input state."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.return_value = _sample_chunks()

        state = _make_state()
        state_before = copy.deepcopy(state)

        retrieve_offline_node(state)

        assert state == state_before

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_error_returns_empty_context_and_appends_error(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """On exception, node should return empty context and add error."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.side_effect = RuntimeError("Qdrant connection refused")

        result = retrieve_offline_node(_make_state())

        assert result["context"] == []
        assert "errors" in result
        assert len(result["errors"]) == 1
        assert "Qdrant connection refused" in result["errors"][0]

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_error_preserves_existing_errors(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """New errors should be appended to existing errors."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.side_effect = RuntimeError("Search failed")

        state = _make_state(errors=["prior error"])
        result = retrieve_offline_node(state)

        assert len(result["errors"]) == 2
        assert result["errors"][0] == "prior error"
        assert "Search failed" in result["errors"][1]

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_error_does_not_mutate_original_errors_list(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """The original state['errors'] list should not be modified."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.side_effect = RuntimeError("Boom")

        original_errors = ["existing"]
        state = _make_state(errors=original_errors)

        retrieve_offline_node(state)

        # Original list should still have exactly 1 item
        assert original_errors == ["existing"]

    @patch("apps.api.langgraph_helper.nodes.retrieve.retrieve_offline")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.get_settings")
    @patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient")
    def test_empty_question_delegates_to_retrieve_offline(
        self,
        mock_qdrant_cls: MagicMock,
        mock_settings: MagicMock,
        mock_embeddings: MagicMock,
        mock_retrieve: MagicMock,
    ) -> None:
        """Even an empty question should be passed to retrieve_offline."""
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        mock_retrieve.return_value = []

        retrieve_offline_node(_make_state(question=""))

        mock_retrieve.assert_called_once()
        call_args = mock_retrieve.call_args
        assert call_args[0][0] == ""


# ===========================================================================
# TestRetrieveModuleConstraints — KEPT AS-IS
# ===========================================================================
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
            f"SECURITY VIOLATION: retrieve module imports forbidden libraries: "
            f"{found_forbidden}. Offline mode MUST NOT have web access."
        )


# ===========================================================================
# TestRetrieveOnlineNode — KEPT AS-IS (placeholder)
# ===========================================================================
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
        """retrieve_online_node placeholder should return empty context list."""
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
        """retrieve_online_node should return partial update (only context key)."""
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

        assert list(result.keys()) == ["context"]
        assert isinstance(result, dict)

    def test_retrieve_online_node_does_not_mutate_input_state(self) -> None:
        """retrieve_online_node should not mutate the input state."""
        state: AgentState = {
            "mode": "online",
            "question": "Test question",
            "messages": [
                {"role": "user", "content": "Test question"},
            ],
            "context": [{"existing": "context"}],
            "answer": "existing answer",
            "citations": [{"url": "http://example.com"}],
            "errors": ["existing error"],
        }

        state_before = copy.deepcopy(state)

        retrieve_online_node(state)

        assert state == state_before
