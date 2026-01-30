"""Embedding strategy with Gemini default and local fallback.

This module provides:
- get_embeddings: Cached factory for LangChain Embeddings instances
- _create_gemini_embeddings: Creates GoogleGenerativeAIEmbeddings
- _create_local_embeddings: Creates HuggingFaceEmbeddings (optional dep)

The SAME embedding model MUST be used for both indexing and querying.
Caching via @lru_cache ensures this constraint is enforced.
"""

import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr

from apps.api.langgraph_helper.settings import get_settings

logger = logging.getLogger(__name__)

# Default models
DEFAULT_GEMINI_MODEL = "text-embedding-004"
DEFAULT_LOCAL_MODEL = "all-MiniLM-L6-v2"


def _create_gemini_embeddings(model: str, api_key: str) -> Embeddings:
    """Create a Gemini embedding client.

    Args:
        model: The Gemini embedding model name.
        api_key: The Gemini API key.

    Returns:
        A configured GoogleGenerativeAIEmbeddings instance.
    """
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=SecretStr(api_key),
    )


def _create_local_embeddings(model: str) -> Embeddings:
    """Create a local HuggingFace embedding client.

    Requires the optional langchain-huggingface package.

    Args:
        model: The HuggingFace model name.

    Returns:
        A configured HuggingFaceEmbeddings instance.

    Raises:
        ImportError: If langchain-huggingface is not installed.
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        raise ImportError(
            "Local embeddings require langchain-huggingface. "
            "Install with: pip install langchain-huggingface sentence-transformers"
        ) from None

    return HuggingFaceEmbeddings(model_name=model)


@lru_cache
def get_embeddings() -> Embeddings:
    """Create and cache the embeddings client.

    Uses the EMBEDDING_PROVIDER setting to determine which provider to use:
    - "gemini" (default): Google Gemini text-embedding-004
    - "local": HuggingFace all-MiniLM-L6-v2 (requires optional deps)

    The result is cached via @lru_cache to guarantee the SAME embedding
    model is used for both indexing and querying (critical RAG constraint).

    Returns:
        A configured LangChain Embeddings instance.

    Raises:
        ImportError: If local provider is selected but dependencies are missing.
        ValueError: If an unknown provider is configured.
    """
    settings = get_settings()
    provider = settings.embedding_provider

    if provider == "gemini":
        logger.info("Using Gemini embeddings with model: %s", settings.embedding_model)
        return _create_gemini_embeddings(
            model=settings.embedding_model,
            api_key=settings.gemini_api_key.get_secret_value(),
        )

    if provider == "local":
        logger.info("Using local HuggingFace embeddings with model: %s", DEFAULT_LOCAL_MODEL)
        return _create_local_embeddings(model=DEFAULT_LOCAL_MODEL)

    raise ValueError(f"Unknown embedding provider: '{provider}'. " f"Must be 'gemini' or 'local'.")
