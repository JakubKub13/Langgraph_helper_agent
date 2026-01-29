"""Generate answer node for LangGraph StateGraph.

This module provides:
- generate_answer_node: Placeholder node that returns mock answer and empty citations
  (actual LLM generation will be implemented later)
"""

from apps.api.langgraph_helper.state import AgentState


def generate_answer_node(state: AgentState) -> dict:
    """Generate an answer based on retrieved context.

    This is a PLACEHOLDER implementation that returns a mock answer.
    Actual LLM generation will be implemented later.

    Nodes return PARTIAL updates (dict), NOT full state.
    LangGraph merges the returned dict into the current state.

    Args:
        state: Current graph state containing context and question

    Returns:
        Dict with "answer" and "citations" keys.
        - If errors exist in state, returns error message.
        - Otherwise, returns placeholder answer with empty citations.
    """
    # Check for errors in state - if errors exist, return error message
    if state.get("errors"):
        return {
            "answer": "I encountered an error retrieving information.",
            "citations": [],
        }

    # Placeholder implementation - actual LLM generation will be added later
    return {
        "answer": "placeholder answer",
        "citations": [],
    }
