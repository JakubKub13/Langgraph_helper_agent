"""Tests for AgentState TypedDict definition."""

from typing import get_type_hints

from apps.api.langgraph_helper.state import AgentState, create_initial_state
from apps.api.models.chat import ChatMessage, ChatRequest


class TestAgentStateDefinition:
    """Test AgentState TypedDict has correct fields and types."""

    def test_agent_state_has_mode_field(self) -> None:
        """AgentState must have 'mode' field with Literal['offline', 'online'] type."""
        hints = get_type_hints(AgentState)
        assert "mode" in hints
        # Check that it's a Literal type with correct values
        mode_type = hints["mode"]
        assert hasattr(mode_type, "__args__")
        assert set(mode_type.__args__) == {"offline", "online"}

    def test_agent_state_has_question_field(self) -> None:
        """AgentState must have 'question' field with str type."""
        hints = get_type_hints(AgentState)
        assert "question" in hints
        assert hints["question"] is str

    def test_agent_state_has_messages_field(self) -> None:
        """AgentState must have 'messages' field as Annotated[list, add_messages]."""
        hints = get_type_hints(AgentState, include_extras=True)
        assert "messages" in hints
        # Check it's an Annotated type containing list
        messages_type = hints["messages"]
        assert hasattr(messages_type, "__origin__")
        # Annotated type has __origin__ pointing to the base type
        assert messages_type.__origin__ is list or (hasattr(messages_type, "__metadata__"))

    def test_agent_state_has_context_field(self) -> None:
        """AgentState must have 'context' field with list[dict] type."""
        hints = get_type_hints(AgentState)
        assert "context" in hints
        context_type = hints["context"]
        assert hasattr(context_type, "__origin__")
        assert context_type.__origin__ is list

    def test_agent_state_has_answer_field(self) -> None:
        """AgentState must have 'answer' field with str type."""
        hints = get_type_hints(AgentState)
        assert "answer" in hints
        assert hints["answer"] is str

    def test_agent_state_has_citations_field(self) -> None:
        """AgentState must have 'citations' field with list[dict] type."""
        hints = get_type_hints(AgentState)
        assert "citations" in hints
        citations_type = hints["citations"]
        assert hasattr(citations_type, "__origin__")
        assert citations_type.__origin__ is list

    def test_agent_state_has_errors_field(self) -> None:
        """AgentState must have 'errors' field with list[str] type."""
        hints = get_type_hints(AgentState)
        assert "errors" in hints
        errors_type = hints["errors"]
        assert hasattr(errors_type, "__origin__")
        assert errors_type.__origin__ is list

    def test_agent_state_is_typed_dict(self) -> None:
        """AgentState must be a TypedDict."""
        # TypedDict classes have __required_keys__ and __optional_keys__
        assert hasattr(AgentState, "__required_keys__")
        assert hasattr(AgentState, "__optional_keys__")

    def test_agent_state_all_fields_required(self) -> None:
        """All AgentState fields should be required (not optional)."""
        required_fields = {
            "mode",
            "question",
            "messages",
            "context",
            "answer",
            "citations",
            "errors",
        }
        assert AgentState.__required_keys__ == required_fields


class TestCreateInitialState:
    """Test create_initial_state helper function."""

    def test_create_initial_state_from_chat_request(self) -> None:
        """create_initial_state should construct valid AgentState from ChatRequest."""
        request = ChatRequest(
            mode="offline",
            messages=[ChatMessage(role="user", content="What is LangGraph?")],
        )

        state = create_initial_state(request)

        assert state["mode"] == "offline"
        assert state["question"] == "What is LangGraph?"
        assert len(state["messages"]) == 1
        assert state["messages"][0]["role"] == "user"
        assert state["messages"][0]["content"] == "What is LangGraph?"

    def test_create_initial_state_online_mode(self) -> None:
        """create_initial_state should handle online mode."""
        request = ChatRequest(
            mode="online",
            messages=[ChatMessage(role="user", content="Search for LangChain docs")],
        )

        state = create_initial_state(request)

        assert state["mode"] == "online"
        assert state["question"] == "Search for LangChain docs"

    def test_create_initial_state_sets_empty_context(self) -> None:
        """create_initial_state should initialize context as empty list."""
        request = ChatRequest(
            mode="offline",
            messages=[ChatMessage(role="user", content="Hello")],
        )

        state = create_initial_state(request)

        assert state["context"] == []
        assert isinstance(state["context"], list)

    def test_create_initial_state_sets_empty_answer(self) -> None:
        """create_initial_state should initialize answer as empty string."""
        request = ChatRequest(
            mode="offline",
            messages=[ChatMessage(role="user", content="Hello")],
        )

        state = create_initial_state(request)

        assert state["answer"] == ""
        assert isinstance(state["answer"], str)

    def test_create_initial_state_sets_empty_citations(self) -> None:
        """create_initial_state should initialize citations as empty list."""
        request = ChatRequest(
            mode="offline",
            messages=[ChatMessage(role="user", content="Hello")],
        )

        state = create_initial_state(request)

        assert state["citations"] == []
        assert isinstance(state["citations"], list)

    def test_create_initial_state_sets_empty_errors(self) -> None:
        """create_initial_state should initialize errors as empty list."""
        request = ChatRequest(
            mode="offline",
            messages=[ChatMessage(role="user", content="Hello")],
        )

        state = create_initial_state(request)

        assert state["errors"] == []
        assert isinstance(state["errors"], list)

    def test_create_initial_state_extracts_question_from_last_user_message(
        self,
    ) -> None:
        """create_initial_state should extract question from the last user message."""
        request = ChatRequest(
            mode="offline",
            messages=[
                ChatMessage(role="user", content="First question"),
                ChatMessage(role="assistant", content="First answer"),
                ChatMessage(role="user", content="Second question"),
            ],
        )

        state = create_initial_state(request)

        # Question should be the last user message
        assert state["question"] == "Second question"

    def test_create_initial_state_preserves_all_messages(self) -> None:
        """create_initial_state should preserve all messages in conversation."""
        request = ChatRequest(
            mode="offline",
            messages=[
                ChatMessage(role="system", content="You are helpful"),
                ChatMessage(role="user", content="Hello"),
                ChatMessage(role="assistant", content="Hi there"),
                ChatMessage(role="user", content="Bye"),
            ],
        )

        state = create_initial_state(request)

        assert len(state["messages"]) == 4
        assert state["messages"][0]["role"] == "system"
        assert state["messages"][1]["role"] == "user"
        assert state["messages"][2]["role"] == "assistant"
        assert state["messages"][3]["role"] == "user"

    def test_create_initial_state_returns_dict(self) -> None:
        """create_initial_state should return a dict (compatible with AgentState)."""
        request = ChatRequest(
            mode="offline",
            messages=[ChatMessage(role="user", content="Test")],
        )

        state = create_initial_state(request)

        # Should be a dict that matches AgentState structure
        assert isinstance(state, dict)
        assert set(state.keys()) == {
            "mode",
            "question",
            "messages",
            "context",
            "answer",
            "citations",
            "errors",
        }
