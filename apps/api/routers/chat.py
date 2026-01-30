"""Chat endpoint for LangGraph Helper Agent."""

import logging

from fastapi import APIRouter, HTTPException

from apps.api.langgraph_helper.graph import app as langgraph_app
from apps.api.langgraph_helper.state import create_initial_state
from apps.api.models.chat import ChatRequest, ChatResponse, Citation

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Process a chat request through the LangGraph agent.

    Converts the incoming ChatRequest to an AgentState, invokes the
    LangGraph StateGraph, and maps the result to a ChatResponse.

    Args:
        request: The chat request with mode and messages.

    Returns:
        ChatResponse with answer and citations.

    Raises:
        HTTPException: 500 if the graph encounters an error.
    """
    initial_state = create_initial_state(request)

    try:
        result = await langgraph_app.ainvoke(initial_state)
    except Exception as exc:
        logger.exception("Graph invocation failed for question: %s", initial_state.get("question"))
        raise HTTPException(
            status_code=500,
            detail="An error occurred processing your request. Please try again.",
        ) from exc

    citations = [Citation(**c) for c in result.get("citations", [])]

    return ChatResponse(
        answer=result["answer"],
        citations=citations,
    )
