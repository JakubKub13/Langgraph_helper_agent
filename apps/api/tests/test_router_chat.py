"""Tests for POST /chat endpoint."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient

from apps.api.models.chat import ChatResponse


@pytest.fixture(autouse=True)
def _mock_external_deps():
    """Mock retrieval and LLM so chat tests don't need Qdrant or Gemini."""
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
                "answer": "Mocked LLM answer.",
                "citations": [],
            },
        ),
    ):
        mock_settings.return_value = MagicMock(
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
        )
        yield


class TestChatEndpointExists:
    """Test that the /chat route is registered."""

    @pytest.mark.asyncio
    async def test_post_chat_returns_non_404(self, test_client: AsyncClient) -> None:
        """POST /chat should return a non-404 status code (route exists)."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code != 404


class TestChatEndpointHappyPath:
    """Test successful chat requests."""

    @pytest.mark.asyncio
    async def test_returns_200_with_valid_request(self, test_client: AsyncClient) -> None:
        """POST /chat with valid request should return 200."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "user", "content": "What is StateGraph?"}],
            },
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_returns_json_content_type(self, test_client: AsyncClient) -> None:
        """POST /chat response should be JSON."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.headers["content-type"] == "application/json"

    @pytest.mark.asyncio
    async def test_response_has_answer_field(self, test_client: AsyncClient) -> None:
        """Response JSON should contain 'answer' string."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        data = response.json()
        assert "answer" in data
        assert isinstance(data["answer"], str)

    @pytest.mark.asyncio
    async def test_response_has_citations_field(self, test_client: AsyncClient) -> None:
        """Response JSON should contain 'citations' list."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        data = response.json()
        assert "citations" in data
        assert isinstance(data["citations"], list)

    @pytest.mark.asyncio
    async def test_offline_mode_returns_answer(self, test_client: AsyncClient) -> None:
        """Offline mode request should return a non-empty answer."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "user", "content": "What is LangGraph?"}],
            },
        )
        data = response.json()
        assert len(data["answer"]) > 0

    @pytest.mark.asyncio
    async def test_online_mode_returns_answer(self, test_client: AsyncClient) -> None:
        """Online mode request should return a non-empty answer."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "online",
                "messages": [{"role": "user", "content": "What is LangGraph?"}],
            },
        )
        data = response.json()
        assert len(data["answer"]) > 0

    @pytest.mark.asyncio
    async def test_response_matches_chat_response_schema(self, test_client: AsyncClient) -> None:
        """Response should be deserializable into ChatResponse model."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        data = response.json()
        parsed = ChatResponse(**data)
        assert parsed.answer is not None
        assert isinstance(parsed.citations, list)


class TestChatEndpointConversationHistory:
    """Test chat with multi-turn conversation history."""

    @pytest.mark.asyncio
    async def test_multi_turn_history(self, test_client: AsyncClient) -> None:
        """Multi-turn conversation history should return 200."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [
                    {"role": "user", "content": "What is LangGraph?"},
                    {"role": "assistant", "content": "LangGraph is a framework."},
                    {"role": "user", "content": "How do I add nodes?"},
                ],
            },
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_system_message_in_history(self, test_client: AsyncClient) -> None:
        """System message in history should not cause error."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Hello"},
                ],
            },
        )
        assert response.status_code == 200


class TestChatEndpointInputValidation:
    """Test input validation returns 422."""

    @pytest.mark.asyncio
    async def test_rejects_invalid_mode(self, test_client: AsyncClient) -> None:
        """Invalid mode value should return 422."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "invalid",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_rejects_empty_messages(self, test_client: AsyncClient) -> None:
        """Empty messages list should return 422."""
        response = await test_client.post(
            "/chat",
            json={"mode": "offline", "messages": []},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_rejects_missing_messages(self, test_client: AsyncClient) -> None:
        """Missing messages field should return 422."""
        response = await test_client.post(
            "/chat",
            json={"mode": "offline"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_rejects_missing_mode(self, test_client: AsyncClient) -> None:
        """Missing mode field should return 422."""
        response = await test_client.post(
            "/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_rejects_invalid_role(self, test_client: AsyncClient) -> None:
        """Invalid message role should return 422."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "invalid_role", "content": "Hello"}],
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_rejects_oversized_content(self, test_client: AsyncClient) -> None:
        """Message content over 10,000 chars should return 422."""
        response = await test_client.post(
            "/chat",
            json={
                "mode": "offline",
                "messages": [{"role": "user", "content": "x" * 10001}],
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_rejects_too_many_messages(self, test_client: AsyncClient) -> None:
        """More than 100 messages should return 422."""
        messages = [{"role": "user", "content": f"msg {i}"} for i in range(101)]
        response = await test_client.post(
            "/chat",
            json={"mode": "offline", "messages": messages},
        )
        assert response.status_code == 422


class TestChatEndpointErrorHandling:
    """Test error handling when graph fails."""

    @pytest.mark.asyncio
    async def test_returns_500_on_graph_error(self, test_client: AsyncClient) -> None:
        """When graph.ainvoke raises an exception, endpoint should return 500."""
        with patch(
            "apps.api.routers.chat.langgraph_app.ainvoke",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Graph failed"),
        ):
            response = await test_client.post(
                "/chat",
                json={
                    "mode": "offline",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
        assert response.status_code == 500

    @pytest.mark.asyncio
    async def test_500_response_has_detail_field(self, test_client: AsyncClient) -> None:
        """500 response should have a 'detail' field with user-friendly message."""
        with patch(
            "apps.api.routers.chat.langgraph_app.ainvoke",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Graph failed"),
        ):
            response = await test_client.post(
                "/chat",
                json={
                    "mode": "offline",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
        data = response.json()
        assert "detail" in data
        assert isinstance(data["detail"], str)


class TestChatEndpointCitationMapping:
    """Test citation mapping from graph state to response."""

    @pytest.mark.asyncio
    async def test_maps_citations_from_graph_state(self, test_client: AsyncClient) -> None:
        """When graph returns citations, they should appear in the response."""
        mock_result = {
            "answer": "LangGraph is a framework.",
            "citations": [
                {"source_url": "https://docs.example.com/langgraph"},
                {"source_url": "https://docs.example.com/guide"},
            ],
            "errors": [],
        }
        with patch(
            "apps.api.routers.chat.langgraph_app.ainvoke",
            new_callable=AsyncMock,
            return_value=mock_result,
        ):
            response = await test_client.post(
                "/chat",
                json={
                    "mode": "offline",
                    "messages": [{"role": "user", "content": "What is LangGraph?"}],
                },
            )
        data = response.json()
        assert len(data["citations"]) == 2

    @pytest.mark.asyncio
    async def test_citation_has_source_url(self, test_client: AsyncClient) -> None:
        """Each citation in response should have source_url field."""
        mock_result = {
            "answer": "Answer.",
            "citations": [
                {"source_url": "https://docs.example.com/langgraph"},
            ],
            "errors": [],
        }
        with patch(
            "apps.api.routers.chat.langgraph_app.ainvoke",
            new_callable=AsyncMock,
            return_value=mock_result,
        ):
            response = await test_client.post(
                "/chat",
                json={
                    "mode": "offline",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
        data = response.json()
        assert data["citations"][0]["source_url"] == "https://docs.example.com/langgraph"

    @pytest.mark.asyncio
    async def test_citation_optional_fields_default_to_null(self, test_client: AsyncClient) -> None:
        """Citation title and line_range should default to null when not provided."""
        mock_result = {
            "answer": "Answer.",
            "citations": [
                {"source_url": "https://docs.example.com/langgraph"},
            ],
            "errors": [],
        }
        with patch(
            "apps.api.routers.chat.langgraph_app.ainvoke",
            new_callable=AsyncMock,
            return_value=mock_result,
        ):
            response = await test_client.post(
                "/chat",
                json={
                    "mode": "offline",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
        data = response.json()
        citation = data["citations"][0]
        assert citation["title"] is None
        assert citation["line_range"] is None
