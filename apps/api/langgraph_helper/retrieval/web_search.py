"""Web search using DuckDuckGo (free, no API key required).

Provides a thin async wrapper around duckduckgo-search's AsyncDDGS
for use in online retrieval mode.  Returns structured SearchResult
dicts with url, title, and snippet fields.

Gracefully handles errors — returns empty list on failure.
"""

import logging
from typing import TypedDict

from duckduckgo_search import AsyncDDGS

logger = logging.getLogger(__name__)

MAX_RESULTS = 5


class SearchResult(TypedDict):
    """A single web search result.

    Attributes:
        url: The result page URL.
        title: The result title/heading.
        snippet: A short text excerpt from the page.
    """

    url: str
    title: str
    snippet: str


async def search_web(
    query: str,
    *,
    max_results: int = MAX_RESULTS,
) -> list[SearchResult]:
    """Search the web using DuckDuckGo and return structured results.

    Returns an empty list if the query is empty/whitespace or if the
    search fails for any reason.  Errors are logged as warnings.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (default 5).

    Returns:
        List of SearchResult dicts with url, title, and snippet fields.
        Results with missing or empty URLs are filtered out.
    """
    if not query or not query.strip():
        return []

    try:
        async with AsyncDDGS() as ddgs:
            raw = await ddgs.atext(query, max_results=max_results)

        return [
            SearchResult(
                url=r["href"],
                title=r["title"],
                snippet=r["body"],
            )
            for r in raw
            if r.get("href")
        ]
    except Exception:
        logger.warning("Web search failed for query: %s", query, exc_info=True)
        return []
