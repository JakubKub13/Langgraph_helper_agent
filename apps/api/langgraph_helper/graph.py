"""LangGraph StateGraph definition for the helper agent.

This module assembles the LangGraph StateGraph with all nodes and edges.
Graph structure:
    route_mode -> [conditional: mode_router]
                     |
        "offline" -> retrieve_offline -> generate_answer -> finalize -> END
        "online"  -> retrieve_online  -> generate_answer -> finalize -> END
"""

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from apps.api.langgraph_helper.nodes.finalize import finalize_node
from apps.api.langgraph_helper.nodes.generate import generate_answer_node
from apps.api.langgraph_helper.nodes.retrieve import (
    retrieve_offline_node,
    retrieve_online_node,
)
from apps.api.langgraph_helper.nodes.route_mode import mode_router, route_mode_node
from apps.api.langgraph_helper.state import AgentState


def build_graph() -> CompiledStateGraph:
    """Build and return the StateGraph for the helper agent.

    Returns:
        A compiled StateGraph ready for invocation.
    """
    # Create the graph with AgentState as the state type
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("route_mode", route_mode_node)
    graph.add_node("retrieve_offline", retrieve_offline_node)
    graph.add_node("retrieve_online", retrieve_online_node)
    graph.add_node("generate_answer", generate_answer_node)
    graph.add_node("finalize", finalize_node)

    # Set entry point
    graph.set_entry_point("route_mode")

    # Add conditional edges for mode routing
    graph.add_conditional_edges(
        "route_mode",
        mode_router,
        {"offline": "retrieve_offline", "online": "retrieve_online"},
    )

    # Add linear edges
    graph.add_edge("retrieve_offline", "generate_answer")
    graph.add_edge("retrieve_online", "generate_answer")
    graph.add_edge("generate_answer", "finalize")
    graph.add_edge("finalize", END)

    # Compile and return
    return graph.compile()


# Compiled graph app exported for use
app = build_graph()
