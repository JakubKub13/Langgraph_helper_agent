"""Retrieve nodes for LangGraph StateGraph.

This module provides:
- retrieve_offline_node: Retrieves context from Qdrant (Sentence Window RAG)
- retrieve_online_node: Retrieves context via web search + Qdrant (async)
- _classify_retrieval_error: Categorise exceptions for user-friendly messages

CRITICAL: This module MUST NOT directly import httpx, requests, urllib,
or aiohttp.  Web access is delegated to the ``retrieval.online`` module.
Only Qdrant client and LLM/Embedding APIs are allowed as direct imports.
"""

import logging

from qdrant_client import QdrantClient

from apps.api.langgraph_helper.embeddings import get_embeddings
from apps.api.langgraph_helper.retrieval.offline import retrieve_offline
from apps.api.langgraph_helper.retrieval.online import retrieve_online
from apps.api.langgraph_helper.settings import get_settings
from apps.api.langgraph_helper.state import AgentState

logger = logging.getLogger(__name__)


def _classify_retrieval_error(exc: Exception) -> str:
    """Classify a retrieval exception into a categorised error string.

    The prefix (e.g. ``Qdrant connection error:``) allows
    ``generate_answer_node`` to produce targeted user-facing messages.

    Args:
        exc: The exception that occurred during retrieval.

    Returns:
        A categorised error string.
    """
    exc_type = type(exc).__name__
    exc_str = str(exc).lower()

    # Qdrant connection / network errors
    if "connect" in exc_str or "refused" in exc_str or "unreachable" in exc_str:
        return f"Qdrant connection error: {exc}"
    if "timeout" in exc_str or "timed out" in exc_str:
        return f"Qdrant connection error: {exc}"

    # Qdrant collection not found
    if "not found" in exc_str and "collection" in exc_str:
        return f"Collection not found error: {exc}"

    # Embedding API errors (Google API / rate limit)
    if exc_type in ("ResourceExhausted", "GoogleAPIError", "ServiceUnavailable"):
        return f"Embedding API error: {exc}"
    if "embed" in exc_str or "429" in exc_str or "quota" in exc_str:
        return f"Embedding API error: {exc}"

    return f"Retrieval failed: {exc}"


def retrieve_offline_node(state: AgentState) -> dict:
    """Retrieve context from Qdrant vector database.

    Resolves dependencies (QdrantClient, Embeddings, Settings) internally
    and delegates to :func:`retrieve_offline` for the actual search.

    On error, appends a categorised error message to state errors and
    returns empty context.  The generate_answer_node will detect errors
    and return an appropriate user-facing message.

    Args:
        state: Current graph state containing question and mode.

    Returns:
        Partial state update dict with ``context`` key.
        On error, also includes ``errors`` key with appended message.
    """
    try:
        settings = get_settings()
        client = QdrantClient(url=settings.qdrant_url)
        embeddings = get_embeddings()

        chunks = retrieve_offline(
            state["question"],
            client=client,
            embeddings=embeddings,
            collection_name=settings.qdrant_collection,
        )

        return {"context": chunks}
    except Exception as e:
        logger.error(
            "Offline retrieval failed",
            extra={
                "mode": "offline",
                "error_type": type(e).__name__,
                "question_length": len(state.get("question", "")),
            },
            exc_info=True,
        )
        errors = list(state.get("errors") or [])
        errors.append(_classify_retrieval_error(e))
        return {"context": [], "errors": errors}


async def retrieve_online_node(state: AgentState) -> dict:
    """Retrieve context via web search and Qdrant vector database.

    Resolves dependencies (QdrantClient, Embeddings, Settings) internally
    and delegates to the async :func:`retrieve_online` function, which
    orchestrates web search, page fetching, dynamic indexing, and Qdrant
    retrieval.

    On error, appends a categorised error message to state errors and
    returns empty context.  The generate_answer_node will detect errors
    and return an appropriate user-facing message.

    Args:
        state: Current graph state containing question and mode.

    Returns:
        Partial state update dict with ``context`` key.
        On error, also includes ``errors`` key with appended message.
    """
    try:
        settings = get_settings()
        client = QdrantClient(url=settings.qdrant_url)
        embeddings = get_embeddings()

        chunks = await retrieve_online(
            state["question"],
            client=client,
            embeddings=embeddings,
            collection_name=settings.qdrant_collection,
        )

        return {"context": chunks}
    except Exception as e:
        logger.error(
            "Online retrieval failed",
            extra={
                "mode": "online",
                "error_type": type(e).__name__,
                "question_length": len(state.get("question", "")),
            },
            exc_info=True,
        )
        errors = list(state.get("errors") or [])
        errors.append(_classify_retrieval_error(e))
        return {"context": [], "errors": errors}
