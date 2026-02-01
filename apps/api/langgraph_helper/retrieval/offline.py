"""Offline retrieval using pre-indexed Qdrant collection.

Queries Qdrant with an embedded user question and returns
``window_context`` (NOT the matched sentence) as rich LLM context.
Uses the Sentence Window RAG pattern.

SECURITY: This module MUST NOT import httpx, requests, urllib, or aiohttp.
Only Qdrant client and LangChain embedding APIs are allowed.
"""

import logging

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from apps.api.langgraph_helper.retrieval.common import DocChunk, deduplicate_chunks

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 10
DEFAULT_SCORE_THRESHOLD = 0.3


def retrieve_offline(
    query: str,
    *,
    client: QdrantClient,
    embeddings: Embeddings,
    collection_name: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> list[DocChunk]:
    """Retrieve relevant document chunks from Qdrant.

    Embeds the query, searches Qdrant for the top-k most similar
    sentences, and returns the **window_context** (NOT the sentence)
    as :class:`DocChunk` objects.

    Args:
        query: The user's question to search for.
        client: Qdrant client instance (injected for testability).
        embeddings: LangChain-compatible embeddings instance.
        collection_name: Name of the Qdrant collection to search.
        top_k: Maximum number of results to return.
        score_threshold: Minimum similarity score to include.

    Returns:
        Deduplicated list of DocChunk objects sorted by score descending.
        Returns empty list if query is empty or no results meet threshold.
    """
    if not query or not query.strip():
        return []

    # 1. Embed the query using the same model as indexing
    query_vector = embeddings.embed_query(query)

    # 2. Search Qdrant for nearest sentence embeddings
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        score_threshold=score_threshold,
    )

    # 3. Map ScoredPoint → DocChunk — return window_context, NOT sentence
    chunks: list[DocChunk] = [
        DocChunk(
            text=point.payload["window_context"],
            source_url=point.payload.get("source_url", "unknown"),
            heading=point.payload.get("heading"),
            score=point.score,
        )
        for point in response.points
        if point.payload
    ]

    logger.debug(
        "Retrieved %d chunks from Qdrant",
        len(chunks),
        extra={
            "collection": collection_name,
            "result_count": len(chunks),
            "top_k": top_k,
            "score_threshold": score_threshold,
        },
    )

    # 4. Deduplicate overlapping windows
    return deduplicate_chunks(chunks)
