"""Pydantic models for the API."""

from apps.api.models.chat import (
    ChatMessage,
    ChatMode,
    ChatRequest,
    ChatResponse,
    ChatRole,
    Citation,
)
from apps.api.models.docs import (
    DocsSource,
    DocsSourceDocType,
    DocsSourceName,
    DocsStatusResponse,
    DocsSyncStartResponse,
    DocsSyncState,
    DocsSyncStatusResponse,
)

__all__ = [
    # Chat models
    "ChatMessage",
    "ChatMode",
    "ChatRequest",
    "ChatResponse",
    "ChatRole",
    "Citation",
    # Docs models
    "DocsSource",
    "DocsSourceDocType",
    "DocsSourceName",
    "DocsStatusResponse",
    "DocsSyncStartResponse",
    "DocsSyncState",
    "DocsSyncStatusResponse",
]
