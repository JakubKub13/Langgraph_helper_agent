"""Chat endpoint for LangGraph Helper Agent."""

import asyncio
import logging
import time

from fastapi import APIRouter, HTTPException

from apps.api.langgraph_helper.graph import app as langgraph_app
from apps.api.langgraph_helper.state import create_initial_state
from apps.api.models.chat import ChatRequest, ChatResponse, Citation

logger = logging.getLogger(__name__)

router = APIRouter()

# Maximum time the graph may run before being cancelled.
_GRAPH_TIMEOUT_SECONDS = 120.0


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
        HTTPException: 500 on unexpected errors, 503 on service errors,
            504 on timeout.
    """
    initial_state = create_initial_state(request)
    question = initial_state.get("question", "")
    mode = request.mode
    start = time.perf_counter()

    try:
        result = await asyncio.wait_for(
            langgraph_app.ainvoke(initial_state),
            timeout=_GRAPH_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.error(
            "Graph timed out after %ss",
            _GRAPH_TIMEOUT_SECONDS,
            extra={"mode": mode, "question_length": len(question)},
        )
        raise HTTPException(
            status_code=504,
            detail="The request timed out. Please try again.",
        )
    except ConnectionError as exc:
        logger.exception(
            "Service connection error",
            extra={"mode": mode, "error_type": type(exc).__name__},
        )
        raise HTTPException(
            status_code=503,
            detail="A required service is currently unavailable. Please try again.",
        ) from exc
    except Exception as exc:
        logger.exception(
            "Graph invocation failed",
            extra={"mode": mode, "error_type": type(exc).__name__},
        )
        raise HTTPException(
            status_code=500,
            detail="An error occurred processing your request. Please try again.",
        ) from exc

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    citations = [Citation(**c) for c in result.get("citations", [])]

    logger.info(
        "Chat completed",
        extra={
            "mode": mode,
            "duration_ms": duration_ms,
            "question_length": len(question),
            "citation_count": len(citations),
        },
    )

    return ChatResponse(
        answer=result["answer"],
        citations=citations,
    )
