"""Online retrieval using web search, fetch, and Qdrant.

Combines DuckDuckGo web search with existing Qdrant-indexed content.
Fetched pages are dynamically indexed using the Sentence Window RAG pipeline.

This module provides:
- retrieve_online: Full orchestration — search, fetch, index, retrieve
- extract_text_from_html: HTML-to-text extraction via BeautifulSoup
- fetch_and_extract: Async page fetching with safety limits
- dynamic_index: Index fetched pages to Qdrant via Sentence Window pipeline
- make_web_doc_id: Generate deterministic doc_id for web content
- FetchedPage: TypedDict for fetched page data
"""

import asyncio
import hashlib
import logging
from typing import TypedDict

import httpx
from bs4 import BeautifulSoup
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from apps.api.langgraph_helper.ingest.indexer import (
    delete_by_doc_id,
    ensure_collection,
    index_windows,
)
from apps.api.langgraph_helper.ingest.sentence_splitter import split_into_sentences
from apps.api.langgraph_helper.ingest.window_builder import build_windows
from apps.api.langgraph_helper.retrieval.common import DocChunk
from apps.api.langgraph_helper.retrieval.offline import retrieve_offline
from apps.api.langgraph_helper.retrieval.web_search import SearchResult, search_web
from apps.api.langgraph_helper.util.http import fetch_page

logger = logging.getLogger(__name__)

# Safety limits
MAX_PAGES = 5
PER_PAGE_TIMEOUT_SECONDS = 10
MAX_TEXT_LENGTH = 50_000  # 50KB truncation
VECTOR_DIM = 768

# Web content doc_id prefix for Qdrant (allows cleanup/filtering)
WEB_DOC_ID_PREFIX = "web:"


class FetchedPage(TypedDict):
    """A fetched and extracted web page.

    Attributes:
        url: The page URL (from search result).
        title: The page title (from search result).
        text: Extracted plain text content (HTML tags removed).
    """

    url: str
    title: str
    text: str


def extract_text_from_html(html: str) -> str:
    """Extract readable text from HTML using BeautifulSoup.

    Removes script, style, nav, footer, and header tags before
    extracting text.  Returns space-separated, stripped text.

    Args:
        html: Raw HTML string.

    Returns:
        Cleaned plain text with tags removed.
    """
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


async def fetch_and_extract(
    search_results: list[SearchResult],
    *,
    max_pages: int = MAX_PAGES,
    timeout_seconds: float = PER_PAGE_TIMEOUT_SECONDS,
) -> list[FetchedPage]:
    """Fetch web pages and extract text content.

    Fetches up to ``max_pages`` URLs from search results, extracts
    visible text using BeautifulSoup, and returns structured pages.
    Individual fetch failures are logged and skipped — they do not
    block other pages from being processed.

    Args:
        search_results: Search results containing URLs to fetch.
        max_pages: Maximum number of pages to fetch (default 5).
        timeout_seconds: Per-page timeout in seconds (default 10).

    Returns:
        List of FetchedPage dicts with extracted text.
        Pages with empty text after extraction are excluded.
    """
    if not search_results:
        return []

    timeout = httpx.Timeout(
        connect=timeout_seconds,
        read=timeout_seconds,
        write=timeout_seconds,
        pool=timeout_seconds,
    )

    async def _fetch_one(result: SearchResult) -> FetchedPage | None:
        """Fetch and extract a single page; return None on failure."""
        try:
            raw_html = await fetch_page(result["url"], timeout=timeout)
            text = extract_text_from_html(raw_html)

            if not text:
                logger.debug("Skipping %s: empty text after extraction", result["url"])
                return None

            if len(text) > MAX_TEXT_LENGTH:
                text = text[:MAX_TEXT_LENGTH]

            return FetchedPage(url=result["url"], title=result["title"], text=text)

        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError) as e:
            logger.warning("Failed to fetch %s: %s", result["url"], e)
            return None
        except Exception:
            logger.warning("Unexpected error fetching %s", result["url"], exc_info=True)
            return None

    # Fetch all pages concurrently
    results = await asyncio.gather(*[_fetch_one(r) for r in search_results[:max_pages]])
    pages = [p for p in results if p is not None]

    logger.debug(
        "Fetched %d/%d pages",
        len(pages),
        min(len(search_results), max_pages),
        extra={"pages_fetched": len(pages), "pages_attempted": min(len(search_results), max_pages)},
    )
    return pages


def make_web_doc_id(url: str) -> str:
    """Generate a deterministic doc_id for web content.

    Uses SHA256 of the URL truncated to 12 hex characters, prefixed
    with ``web:`` to distinguish from pre-indexed documentation.

    Args:
        url: The source URL.

    Returns:
        Deterministic doc_id string like ``web:a1b2c3d4e5f6``.
    """
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"{WEB_DOC_ID_PREFIX}{url_hash}"


def dynamic_index(
    pages: list[FetchedPage],
    *,
    client: QdrantClient,
    embeddings: Embeddings,
    collection_name: str,
) -> int:
    """Index fetched web pages to Qdrant using the Sentence Window RAG pipeline.

    For each page:

    1. Generate a deterministic ``doc_id`` from the URL.
    2. Delete any existing points with that ``doc_id`` (prevents duplicates).
    3. Split text into sentences.
    4. Build sentence windows (2 before + 3 after).
    5. Ensure the Qdrant collection exists.
    6. Index windows with embedded sentences.

    Args:
        pages: Fetched pages to index.
        client: Qdrant client instance.
        embeddings: LangChain-compatible embeddings instance.
        collection_name: Target Qdrant collection name.

    Returns:
        Total number of points indexed across all pages.
    """
    if not pages:
        return 0

    # Ensure collection exists once before processing all pages
    ensure_collection(client, collection_name, vector_size=VECTOR_DIM)

    total_indexed = 0

    for page in pages:
        doc_id = make_web_doc_id(page["url"])

        # Split text into sentences
        sentences = split_into_sentences(page["text"])
        if not sentences:
            logger.debug("Skipping %s: no sentences extracted", page["url"])
            continue

        # Build sentence windows
        windows = build_windows(
            sentences,
            source_url=page["url"],
            doc_id=doc_id,
            heading=page["title"],
        )
        if not windows:
            continue

        # Clean up old version and re-index
        delete_by_doc_id(client, collection_name, doc_id=doc_id)

        count = index_windows(
            windows,
            collection_name,
            embeddings,
            client=client,
        )
        total_indexed += count

        logger.info(
            "Dynamically indexed windows",
            extra={
                "window_count": count,
                "doc_id": doc_id,
                "source_url": page["url"],
            },
        )

    return total_indexed


async def retrieve_online(
    query: str,
    *,
    client: QdrantClient,
    embeddings: Embeddings,
    collection_name: str,
    top_k: int = 10,
    score_threshold: float = 0.3,
) -> list[DocChunk]:
    """Retrieve relevant chunks by combining web search with Qdrant.

    Orchestrates the full online retrieval pipeline:

    1. Search the web via DuckDuckGo.
    2. Fetch and extract text from top results.
    3. Dynamically index fetched pages into Qdrant using
       the Sentence Window RAG pipeline.
    4. Query Qdrant (now containing both pre-indexed and web content).
    5. Deduplicate overlapping windows.

    Web search and fetch failures are handled gracefully — the function
    falls back to pre-indexed Qdrant content if the web pipeline fails.

    Args:
        query: The user's question to search for.
        client: Qdrant client instance.
        embeddings: LangChain-compatible embeddings instance.
        collection_name: Target Qdrant collection name.
        top_k: Maximum number of results to return.
        score_threshold: Minimum similarity score to include.

    Returns:
        Deduplicated list of DocChunk objects sorted by score descending.
        Returns empty list if query is empty.
    """
    if not query or not query.strip():
        return []

    # 1. Web search + fetch + dynamic index (tolerant of failures)
    try:
        search_results = await search_web(query)

        if search_results:
            pages = await fetch_and_extract(search_results)

            if pages:
                await asyncio.to_thread(
                    dynamic_index,
                    pages,
                    client=client,
                    embeddings=embeddings,
                    collection_name=collection_name,
                )
    except Exception:
        logger.warning(
            "Web search/fetch/index failed for query: %s",
            query,
            exc_info=True,
        )

    # 2. Search all Qdrant content (pre-indexed + dynamically indexed web)
    # retrieve_offline already deduplicates, so no extra dedup needed
    return await asyncio.to_thread(
        retrieve_offline,
        query,
        client=client,
        embeddings=embeddings,
        collection_name=collection_name,
        top_k=top_k,
        score_threshold=score_threshold,
    )
