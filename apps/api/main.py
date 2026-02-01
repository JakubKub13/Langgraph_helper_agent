"""FastAPI application entry point for LangGraph Helper Agent."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from apps.api.langgraph_helper.settings import get_settings
from apps.api.langgraph_helper.util.logging import setup_logging
from apps.api.langgraph_helper.util.request_context import RequestIdMiddleware
from apps.api.langgraph_helper.util.request_logging import RequestLoggingMiddleware
from apps.api.routers.chat import router as chat_router
from apps.api.routers.docs import router as docs_router

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application lifespan events.

    Handles startup and shutdown of the FastAPI application.
    """
    settings = get_settings()

    # Startup
    logger.info(
        "Starting LangGraph Helper Agent API",
        extra={"mode": settings.agent_mode, "version": app.version},
    )

    yield

    # Shutdown
    logger.info("Shutting down LangGraph Helper Agent API")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application instance.
    """
    settings = get_settings()

    # Configure structured JSON logging before anything else
    setup_logging(settings.log_level)

    app = FastAPI(
        title="LangGraph Helper Agent",
        description="A production-ready helper agent for LangGraph/LangChain questions with citations.",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Add middlewares (order matters: outermost first)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-Id"],
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(RequestIdMiddleware)

    # Include routers
    app.include_router(chat_router)
    app.include_router(docs_router)

    @app.get("/health", response_model=HealthResponse)
    async def health_check() -> HealthResponse:
        """Check API health status.

        Returns:
            HealthResponse with status "healthy"
        """
        return HealthResponse(status="healthy")

    return app


# Create the application instance
app = create_app()
