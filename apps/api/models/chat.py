"""Chat-related Pydantic models."""

from typing import Literal

from pydantic import BaseModel, Field

# Type alias for chat roles matching TypeScript ChatRole type
ChatRole = Literal["system", "user", "assistant"]

# Type alias for chat modes matching TypeScript ChatMode type
ChatMode = Literal["offline", "online"]


class ChatMessage(BaseModel):
    """A single chat message.

    Attributes:
        role: The role of the message sender ('system', 'user', or 'assistant')
        content: The message content (max 10,000 characters)
    """

    role: ChatRole
    content: str = Field(max_length=10000)


class ChatRequest(BaseModel):
    """A chat request containing mode and messages.

    Attributes:
        mode: The chat mode ('offline' for Qdrant-only, 'online' for web access)
        messages: List of chat messages (min 1, max 100)
    """

    mode: ChatMode
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)


class Citation(BaseModel):
    """A citation referencing a source document.

    Attributes:
        source_url: The URL of the source document (required)
        title: Optional title of the source document
        line_range: Optional line range within the source (e.g., "10-25")
    """

    source_url: str
    title: str | None = None
    line_range: str | None = None


class ChatResponse(BaseModel):
    """A chat response containing an answer and citations.

    Attributes:
        answer: The generated answer text (required)
        citations: List of citations for the answer (defaults to empty list)
    """

    answer: str
    citations: list[Citation] = Field(default_factory=list)
