"""AgentState TypedDict definition for LangGraph StateGraph."""

from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages

from apps.api.models.chat import ChatRequest


class AgentState(TypedDict):
    """State definition for the LangGraph helper agent.

    This TypedDict defines all fields used in the agent's StateGraph.
    LangGraph uses this to manage state transitions between nodes.

    Attributes:
        mode: The chat mode ('offline' for Qdrant-only, 'online' for web access)
        question: The current user question extracted from messages
        messages: Conversation history, auto-accumulated via add_messages reducer
        context: Retrieved document contexts from Qdrant/web
        answer: The generated answer text
        citations: List of citation dictionaries for sources
        errors: List of error messages encountered during processing
    """

    # Input fields
    mode: Literal["offline", "online"]
    question: str
    messages: Annotated[list, add_messages]

    # Intermediate fields
    context: list[dict]

    # Output fields
    answer: str
    citations: list[dict]

    # Tracking fields
    errors: list[str]


def create_initial_state(request: ChatRequest) -> dict:
    """Create initial AgentState from a ChatRequest.

    Extracts the question from the last user message and initializes
    all state fields with appropriate defaults.

    Args:
        request: The incoming chat request with mode and messages

    Returns:
        A dict compatible with AgentState containing initialized fields
    """
    # Extract question from the last user message
    question = ""
    for message in reversed(request.messages):
        if message.role == "user":
            question = message.content
            break

    # Convert Pydantic messages to dicts for LangGraph
    messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]

    return {
        "mode": request.mode,
        "question": question,
        "messages": messages,
        "context": [],
        "answer": "",
        "citations": [],
        "errors": [],
    }
