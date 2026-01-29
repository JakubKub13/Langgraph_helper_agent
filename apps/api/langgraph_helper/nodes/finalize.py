"""Finalize node for LangGraph StateGraph.

This module provides the finalize_node which serves as a terminal
passthrough node before END in the graph.
"""

from apps.api.langgraph_helper.state import AgentState


def finalize_node(state: AgentState) -> dict:  # noqa: ARG001
    """Passthrough node that returns empty dict.

    This node serves as a terminal node before END in the StateGraph.
    It does not modify state - it simply passes through to allow
    the graph to reach its END node cleanly.

    Nodes return PARTIAL updates (dict), NOT full state.
    Since this is a passthrough, it returns an empty dict.

    Args:
        state: Current graph state (not modified)

    Returns:
        Empty dict {} - no state updates needed
    """
    return {}
