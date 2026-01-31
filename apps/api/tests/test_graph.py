"""Tests for the LangGraph StateGraph assembly in graph.py.

These tests verify graph structure, import, and basic invocation.
External dependencies (Qdrant, Gemini) are mocked via autouse fixture.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _mock_external_deps():
    """Mock retrieval and LLM so graph tests don't need Qdrant or Gemini."""
    with (
        patch(
            "apps.api.langgraph_helper.nodes.retrieve.retrieve_offline",
            return_value=[],
        ),
        patch("apps.api.langgraph_helper.nodes.retrieve.get_settings") as mock_settings,
        patch("apps.api.langgraph_helper.nodes.retrieve.get_embeddings"),
        patch("apps.api.langgraph_helper.nodes.retrieve.QdrantClient"),
        patch(
            "apps.api.langgraph_helper.nodes.generate.generate_response",
            new_callable=AsyncMock,
            return_value={
                "answer": "Mocked answer.",
                "citations": [],
            },
        ),
    ):
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        yield


class TestGraphImport:
    """Tests for graph module import and attributes."""

    def test_graph_can_be_imported(self) -> None:
        """Graph module should be importable without errors."""
        from apps.api.langgraph_helper import graph

        assert graph is not None

    def test_graph_has_app_attribute(self) -> None:
        """Graph module should export a compiled 'app' attribute."""
        from apps.api.langgraph_helper import graph

        assert hasattr(graph, "app")
        assert graph.app is not None

    def test_graph_app_is_compiled(self) -> None:
        """Graph app should be a compiled graph with invoke method."""
        from apps.api.langgraph_helper.graph import app

        assert hasattr(app, "invoke")
        assert hasattr(app, "ainvoke")
        assert callable(app.invoke)
        assert callable(app.ainvoke)


class TestGraphInvocation:
    """Tests for graph invocation with different modes."""

    @pytest.mark.asyncio
    async def test_graph_invoke_offline_mode(self) -> None:
        """Graph should successfully invoke with offline mode."""
        from apps.api.langgraph_helper.graph import app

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

        assert result is not None
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_graph_invoke_online_mode(self) -> None:
        """Graph should successfully invoke with online mode."""
        from apps.api.langgraph_helper.graph import app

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

        assert result is not None
        assert isinstance(result, dict)


class TestGraphOutput:
    """Tests for graph output fields."""

    @pytest.mark.asyncio
    async def test_graph_returns_answer_field(self) -> None:
        """Graph should return a result with 'answer' field."""
        from apps.api.langgraph_helper.graph import app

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

        assert "answer" in result
        assert isinstance(result["answer"], str)

    @pytest.mark.asyncio
    async def test_graph_returns_citations_field(self) -> None:
        """Graph should return a result with 'citations' field."""
        from apps.api.langgraph_helper.graph import app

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

        assert "citations" in result
        assert isinstance(result["citations"], list)

    @pytest.mark.asyncio
    async def test_graph_extracts_question_from_messages(self) -> None:
        """Graph should extract question from the last user message."""
        from apps.api.langgraph_helper.graph import app

        initial_state = {
            "mode": "offline",
            "question": "",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "What is StateGraph?"},
            ],
            "context": [],
            "answer": "",
            "citations": [],
            "errors": [],
        }

        result = await app.ainvoke(initial_state)

        assert result["question"] == "What is StateGraph?"
