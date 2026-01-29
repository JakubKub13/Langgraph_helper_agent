"""Route mode node and router for LangGraph StateGraph.

This module provides:
- route_mode_node: Extracts the question from the last user message
- mode_router: Returns routing key based on agent mode (offline/online)
"""

from apps.api.langgraph_helper.state import AgentState


def route_mode_node(state: AgentState) -> dict:
    """Extract the question from the last user message.

    Nodes return PARTIAL updates (dict), NOT full state.
    LangGraph merges the returned dict into the current state.

    Handles both dict messages and LangChain message objects (HumanMessage, etc.)
    since add_messages reducer converts dicts to LangChain message objects.

    Args:
        state: Current graph state containing messages

    Returns:
        Dict with "question" key containing the extracted question,
        or empty string if no user messages exist
    """
    question = ""

    # Iterate in reverse to find the last user message
    for message in reversed(state["messages"]):
        # Handle both dict format and LangChain message objects
        if isinstance(message, dict):
            role = message.get("role")
            content = message.get("content", "")
        else:
            # LangChain message objects have type attribute for role
            role = getattr(message, "type", None)
            content = getattr(message, "content", "")

        # Check for user/human role (dict uses "user", LangChain uses "human")
        if role in ("user", "human"):
            question = content
            break

    return {"question": question}


def mode_router(state: AgentState) -> str:
    """Return routing key based on agent mode.

    Router functions return STRING keys for conditional edges.
    Used with graph.add_conditional_edges() to route to appropriate
    retrieval node (offline or online).

    Args:
        state: Current graph state containing mode

    Returns:
        "offline" or "online" based on state["mode"]
    """
    return state["mode"]
