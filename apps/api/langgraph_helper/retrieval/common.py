"""Common types and utilities for retrieval.

Provides the shared DocChunk type used across offline and online
retrieval, plus deduplication for overlapping sentence windows.
"""

import logging
from typing import TypedDict

logger = logging.getLogger(__name__)


class DocChunk(TypedDict):
    """A retrieved document chunk with metadata.

    The ``text`` field holds the **window_context** (2 before + self +
    3 after sentences), NOT the matched sentence.  This is the core
    Sentence Window RAG contract: embed small (sentence), return rich
    (window) context to the LLM.

    Attributes:
        text: The window_context returned to the LLM.
        source_url: Document source URL for citation generation.
        heading: Optional section heading for additional context.
        score: Similarity score from vector search (higher is better).
    """

    text: str
    source_url: str
    heading: str | None
    score: float


def deduplicate_chunks(chunks: list[DocChunk]) -> list[DocChunk]:
    """Remove duplicate chunks by normalised text, keeping the highest score.

    When multiple sentences from the same window region are retrieved,
    their ``window_context`` values may overlap or be identical.  This
    function deduplicates by hashing the stripped, lower-cased text and
    retaining only the first (highest-scored) occurrence.

    Args:
        chunks: List of DocChunk objects, possibly with duplicate text.

    Returns:
        Deduplicated list sorted by score descending.
    """
    if not chunks:
        return []

    # Sort by score descending so first occurrence wins
    sorted_chunks = sorted(chunks, key=lambda c: c["score"], reverse=True)

    seen: set[str] = set()
    result: list[DocChunk] = []

    for chunk in sorted_chunks:
        key = chunk["text"].strip().lower()
        if key not in seen:
            seen.add(key)
            result.append(chunk)

    return result
