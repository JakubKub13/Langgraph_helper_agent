"""Retrieve nodes for LangGraph StateGraph.

This module provides:
- retrieve_offline_node: Retrieves context from Qdrant (placeholder)
- retrieve_online_node: Retrieves context via web search + Qdrant (placeholder)

CRITICAL: The offline node MUST NOT import httpx, requests, urllib, or aiohttp.
Only Qdrant and LLM/Embedding APIs are allowed for offline mode.
The online node WILL eventually be allowed to use web libraries (Phase 3).
"""

from apps.api.langgraph_helper.state import AgentState


def retrieve_offline_node(state: AgentState) -> dict:  # noqa: ARG001
    """Retrieve context from Qdrant vector database.

    PLACEHOLDER IMPLEMENTATION - Returns empty context.
    Actual Qdrant retrieval will be implemented in Phase 3.

    Nodes return PARTIAL updates (dict), NOT full state.
    LangGraph merges the returned dict into the current state.

    Args:
        state: Current graph state containing question and mode

    Returns:
        Dict with "context" key containing list of retrieved contexts.
        Currently returns empty list as placeholder.
    """
    # Placeholder: actual Qdrant retrieval comes in Phase 3
    return {"context": []}


def retrieve_online_node(state: AgentState) -> dict:  # noqa: ARG001
    """Retrieve context via web search and Qdrant vector database.

    PLACEHOLDER IMPLEMENTATION - Returns empty context.
    Actual web search + Qdrant retrieval will be implemented in Phase 3.

    Online mode WILL be allowed to:
    - Perform web searches (DuckDuckGo/Tavily)
    - Fetch web pages
    - Dynamically index to Qdrant
    - Query Qdrant

    Nodes return PARTIAL updates (dict), NOT full state.
    LangGraph merges the returned dict into the current state.

    Args:
        state: Current graph state containing question and mode

    Returns:
        Dict with "context" key containing list of retrieved contexts.
        Currently returns empty list as placeholder.
    """
    # Placeholder: actual web search + Qdrant retrieval comes in Phase 3
    return {"context": []}
