"""Tests for ChatMessage Pydantic model."""

import pytest
from pydantic import ValidationError


class TestChatMessageValidRoles:
    """Test ChatMessage accepts valid role values."""

    def test_valid_user_message(self) -> None:
        """ChatMessage should accept 'user' role with valid content."""
        from apps.api.models.chat import ChatMessage

        message = ChatMessage(role="user", content="Hello, how are you?")

        assert message.role == "user"
        assert message.content == "Hello, how are you?"

    def test_valid_assistant_message(self) -> None:
        """ChatMessage should accept 'assistant' role with valid content."""
        from apps.api.models.chat import ChatMessage

        message = ChatMessage(role="assistant", content="I am doing well, thank you!")

        assert message.role == "assistant"
        assert message.content == "I am doing well, thank you!"

    def test_valid_system_message(self) -> None:
        """ChatMessage should accept 'system' role with valid content."""
        from apps.api.models.chat import ChatMessage

        message = ChatMessage(role="system", content="You are a helpful assistant.")

        assert message.role == "system"
        assert message.content == "You are a helpful assistant."


class TestChatMessageInvalidRole:
    """Test ChatMessage rejects invalid role values."""

    def test_rejects_invalid_role(self) -> None:
        """ChatMessage should reject role values not in ['system', 'user', 'assistant']."""
        from apps.api.models.chat import ChatMessage

        with pytest.raises(ValidationError) as exc_info:
            ChatMessage(role="invalid_role", content="Some content")

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("role",) for e in errors)


class TestChatMessageContentValidation:
    """Test ChatMessage content field validation."""

    def test_content_max_length_enforced(self) -> None:
        """ChatMessage should reject content exceeding 10,000 characters."""
        from apps.api.models.chat import ChatMessage

        # Create content that exceeds 10,000 characters
        long_content = "x" * 10001

        with pytest.raises(ValidationError) as exc_info:
            ChatMessage(role="user", content=long_content)

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("content",) for e in errors)

    def test_empty_content_allowed(self) -> None:
        """ChatMessage should accept empty string content."""
        from apps.api.models.chat import ChatMessage

        message = ChatMessage(role="user", content="")

        assert message.content == ""

    def test_content_at_max_length_allowed(self) -> None:
        """ChatMessage should accept content exactly at 10,000 characters."""
        from apps.api.models.chat import ChatMessage

        # Create content exactly at the limit
        max_content = "x" * 10000

        message = ChatMessage(role="user", content=max_content)

        assert len(message.content) == 10000


class TestChatRoleTypeAlias:
    """Test ChatRole type alias is properly defined."""

    def test_chat_role_can_be_imported(self) -> None:
        """ChatRole type alias should be importable from models.chat."""
        from apps.api.models.chat import ChatRole

        assert ChatRole is not None


class TestChatModeTypeAlias:
    """Test ChatMode type alias is properly defined."""

    def test_chat_mode_can_be_imported(self) -> None:
        """ChatMode type alias should be importable from models.chat."""
        from apps.api.models.chat import ChatMode

        assert ChatMode is not None


class TestChatRequestValidModes:
    """Test ChatRequest accepts valid mode values."""

    def test_valid_offline_request(self) -> None:
        """ChatRequest should accept 'offline' mode with valid messages."""
        from apps.api.models.chat import ChatMessage, ChatRequest

        messages = [ChatMessage(role="user", content="Hello")]
        request = ChatRequest(mode="offline", messages=messages)

        assert request.mode == "offline"
        assert len(request.messages) == 1
        assert request.messages[0].role == "user"
        assert request.messages[0].content == "Hello"

    def test_valid_online_request(self) -> None:
        """ChatRequest should accept 'online' mode with valid messages."""
        from apps.api.models.chat import ChatMessage, ChatRequest

        messages = [ChatMessage(role="user", content="Search for LangGraph")]
        request = ChatRequest(mode="online", messages=messages)

        assert request.mode == "online"
        assert len(request.messages) == 1


class TestChatRequestInvalidMode:
    """Test ChatRequest rejects invalid mode values."""

    def test_rejects_invalid_mode(self) -> None:
        """ChatRequest should reject mode values not in ['offline', 'online']."""
        from apps.api.models.chat import ChatMessage, ChatRequest

        messages = [ChatMessage(role="user", content="Hello")]

        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(mode="invalid_mode", messages=messages)

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("mode",) for e in errors)


class TestChatRequestMessagesValidation:
    """Test ChatRequest messages field validation."""

    def test_messages_list_required(self) -> None:
        """ChatRequest should require messages field."""
        from apps.api.models.chat import ChatRequest

        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(mode="offline")  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("messages",) for e in errors)

    def test_messages_min_length_enforced(self) -> None:
        """ChatRequest should require at least 1 message."""
        from apps.api.models.chat import ChatRequest

        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(mode="offline", messages=[])

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("messages",) for e in errors)

    def test_empty_messages_rejected(self) -> None:
        """ChatRequest should reject empty messages list."""
        from apps.api.models.chat import ChatRequest

        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(mode="online", messages=[])

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("messages",) for e in errors)

    def test_messages_max_length_enforced(self) -> None:
        """ChatRequest should reject more than 100 messages."""
        from apps.api.models.chat import ChatMessage, ChatRequest

        # Create 101 messages (exceeds max of 100)
        messages = [
            ChatMessage(role="user", content=f"Message {i}") for i in range(101)
        ]

        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(mode="offline", messages=messages)

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("messages",) for e in errors)

    def test_messages_at_max_length_allowed(self) -> None:
        """ChatRequest should accept exactly 100 messages."""
        from apps.api.models.chat import ChatMessage, ChatRequest

        # Create exactly 100 messages (at the limit)
        messages = [
            ChatMessage(role="user", content=f"Message {i}") for i in range(100)
        ]

        request = ChatRequest(mode="offline", messages=messages)

        assert len(request.messages) == 100


class TestChatRequestSerialization:
    """Test ChatRequest serialization matches TypeScript interface."""

    def test_serialization_matches_typescript(self) -> None:
        """ChatRequest serialization should match TypeScript ChatRequest interface."""
        from apps.api.models.chat import ChatMessage, ChatRequest

        messages = [
            ChatMessage(role="user", content="What is LangGraph?"),
            ChatMessage(role="assistant", content="LangGraph is a framework..."),
        ]
        request = ChatRequest(mode="offline", messages=messages)

        # Serialize to dict (like JSON serialization)
        data = request.model_dump()

        # Verify structure matches TypeScript interface
        assert "mode" in data
        assert "messages" in data
        assert data["mode"] == "offline"
        assert isinstance(data["messages"], list)
        assert len(data["messages"]) == 2

        # Verify message structure
        assert data["messages"][0]["role"] == "user"
        assert data["messages"][0]["content"] == "What is LangGraph?"
        assert data["messages"][1]["role"] == "assistant"
        assert data["messages"][1]["content"] == "LangGraph is a framework..."


class TestCitationValidFields:
    """Test Citation model with valid field values."""

    def test_valid_citation_with_all_fields(self) -> None:
        """Citation should accept all fields: source_url, title, and line_range."""
        from apps.api.models.chat import Citation

        citation = Citation(
            source_url="https://langchain.com/docs/langgraph",
            title="LangGraph Documentation",
            line_range="10-25",
        )

        assert citation.source_url == "https://langchain.com/docs/langgraph"
        assert citation.title == "LangGraph Documentation"
        assert citation.line_range == "10-25"

    def test_valid_citation_url_only(self) -> None:
        """Citation should accept only source_url with optional fields as None."""
        from apps.api.models.chat import Citation

        citation = Citation(source_url="https://example.com/page")

        assert citation.source_url == "https://example.com/page"
        assert citation.title is None
        assert citation.line_range is None


class TestCitationRequiredFields:
    """Test Citation model required field validation."""

    def test_citation_source_url_required(self) -> None:
        """Citation should require source_url field."""
        from apps.api.models.chat import Citation

        with pytest.raises(ValidationError) as exc_info:
            Citation()  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("source_url",) for e in errors)


class TestCitationOptionalFields:
    """Test Citation model optional field behavior."""

    def test_citation_optional_title(self) -> None:
        """Citation should allow title to be None or omitted."""
        from apps.api.models.chat import Citation

        # Explicitly set to None
        citation1 = Citation(source_url="https://example.com", title=None)
        assert citation1.title is None

        # Omitted entirely
        citation2 = Citation(source_url="https://example.com")
        assert citation2.title is None

    def test_citation_optional_line_range(self) -> None:
        """Citation should allow line_range to be None or omitted."""
        from apps.api.models.chat import Citation

        # Explicitly set to None
        citation1 = Citation(source_url="https://example.com", line_range=None)
        assert citation1.line_range is None

        # Omitted entirely
        citation2 = Citation(source_url="https://example.com")
        assert citation2.line_range is None


class TestCitationSerialization:
    """Test Citation serialization matches TypeScript interface."""

    def test_citation_serialization_matches_typescript(self) -> None:
        """Citation serialization should match TypeScript Citation interface."""
        from apps.api.models.chat import Citation

        citation = Citation(
            source_url="https://docs.langchain.com/langgraph",
            title="StateGraph API",
            line_range="1-10",
        )

        data = citation.model_dump()

        # Verify structure matches TypeScript interface
        assert "source_url" in data
        assert data["source_url"] == "https://docs.langchain.com/langgraph"
        assert "title" in data
        assert data["title"] == "StateGraph API"
        assert "line_range" in data
        assert data["line_range"] == "1-10"


class TestChatResponseValidFields:
    """Test ChatResponse model with valid field values."""

    def test_valid_response_with_citations(self) -> None:
        """ChatResponse should accept answer with list of citations."""
        from apps.api.models.chat import ChatResponse, Citation

        citations = [
            Citation(
                source_url="https://example.com/doc1",
                title="Doc 1",
                line_range="1-5",
            ),
            Citation(
                source_url="https://example.com/doc2",
                title="Doc 2",
            ),
        ]
        response = ChatResponse(
            answer="LangGraph is a framework for building stateful agents.",
            citations=citations,
        )

        assert response.answer == "LangGraph is a framework for building stateful agents."
        assert len(response.citations) == 2
        assert response.citations[0].source_url == "https://example.com/doc1"
        assert response.citations[1].title == "Doc 2"

    def test_valid_response_empty_citations(self) -> None:
        """ChatResponse should accept answer with empty citations list."""
        from apps.api.models.chat import ChatResponse

        response = ChatResponse(answer="No sources found.", citations=[])

        assert response.answer == "No sources found."
        assert response.citations == []
        assert len(response.citations) == 0


class TestChatResponseRequiredFields:
    """Test ChatResponse model required field validation."""

    def test_response_answer_required(self) -> None:
        """ChatResponse should require answer field."""
        from apps.api.models.chat import ChatResponse

        with pytest.raises(ValidationError) as exc_info:
            ChatResponse(citations=[])  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("answer",) for e in errors)


class TestChatResponseDefaultValues:
    """Test ChatResponse model default values."""

    def test_response_citations_default_empty(self) -> None:
        """ChatResponse should default citations to empty list if not provided."""
        from apps.api.models.chat import ChatResponse

        response = ChatResponse(answer="A simple answer without citations.")

        assert response.citations == []
        assert isinstance(response.citations, list)


class TestChatResponseSerialization:
    """Test ChatResponse serialization matches TypeScript interface."""

    def test_response_serialization_matches_typescript(self) -> None:
        """ChatResponse serialization should match TypeScript ChatResponse interface."""
        from apps.api.models.chat import ChatResponse, Citation

        citations = [
            Citation(
                source_url="https://langchain.com/docs",
                title="LangChain Docs",
                line_range="50-60",
            )
        ]
        response = ChatResponse(
            answer="LangGraph enables building complex agent workflows.",
            citations=citations,
        )

        data = response.model_dump()

        # Verify structure matches TypeScript interface
        assert "answer" in data
        assert data["answer"] == "LangGraph enables building complex agent workflows."
        assert "citations" in data
        assert isinstance(data["citations"], list)
        assert len(data["citations"]) == 1

        # Verify nested citation structure
        citation_data = data["citations"][0]
        assert citation_data["source_url"] == "https://langchain.com/docs"
        assert citation_data["title"] == "LangChain Docs"
        assert citation_data["line_range"] == "50-60"
