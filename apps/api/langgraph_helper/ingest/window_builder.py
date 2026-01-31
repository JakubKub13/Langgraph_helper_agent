"""Build sentence windows with surrounding context for Sentence Window RAG.

Each sentence is paired with a window of surrounding sentences
(2 before + 3 after by default) to provide rich context for the LLM
while keeping the embedded unit small and precise.
"""

import logging

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

WINDOW_BEFORE = 2
WINDOW_AFTER = 3


class SentenceWindow(BaseModel):
    """A single sentence with its surrounding context window.

    Attributes:
        sentence: The individual sentence (will be embedded for retrieval).
        window_context: Expanded context — 2 before + self + 3 after
            sentences joined by spaces (returned to LLM).
        sentence_index: Zero-based position in the source document.
        source_url: URL of the source document (for citations).
        doc_id: Document identifier (for filtering/deletion in Qdrant).
        heading: Optional section heading the sentence belongs to.
    """

    model_config = ConfigDict(frozen=True)

    sentence: str = Field(min_length=1)
    window_context: str = Field(min_length=1)
    sentence_index: int = Field(ge=0)
    source_url: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    heading: str | None = None


def build_window_context(
    sentences: list[str],
    index: int,
    *,
    window_before: int = WINDOW_BEFORE,
    window_after: int = WINDOW_AFTER,
) -> str:
    """Build a context window around the sentence at the given index.

    Joins surrounding sentences with spaces.  Clamps at document
    boundaries so the first sentences get fewer "before" and the
    last sentences get fewer "after".

    Args:
        sentences: Ordered list of sentences from a document.
        index: Zero-based position of the target sentence.
        window_before: Number of sentences to include before.
        window_after: Number of sentences to include after.

    Returns:
        Space-joined string of sentences in the window.

    Raises:
        ValueError: If *sentences* is empty, *index* is negative,
            or *index* is out of range.
    """
    if not sentences:
        raise ValueError("sentences must not be empty")
    if index < 0:
        raise ValueError("index must be non-negative")
    if index >= len(sentences):
        raise ValueError(f"index {index} out of range for {len(sentences)} sentences")

    start = max(0, index - window_before)
    end = min(len(sentences), index + window_after + 1)
    return " ".join(sentences[start:end])


def build_windows(
    sentences: list[str],
    *,
    source_url: str,
    doc_id: str,
    heading: str | None = None,
    window_before: int = WINDOW_BEFORE,
    window_after: int = WINDOW_AFTER,
) -> list[SentenceWindow]:
    """Build sentence windows for every sentence in the document.

    For each sentence, creates a :class:`SentenceWindow` containing
    the sentence itself and a surrounding context window.

    Args:
        sentences: Ordered list of sentences (output of
            :func:`split_into_sentences`).
        source_url: URL of the source document (for citations).
        doc_id: Document identifier (for Qdrant filtering/deletion).
        heading: Optional section heading for all windows.
        window_before: Sentences to include before each target.
        window_after: Sentences to include after each target.

    Returns:
        List of :class:`SentenceWindow` instances, one per sentence.
    """
    if not sentences:
        return []

    windows: list[SentenceWindow] = []
    for i, sentence in enumerate(sentences):
        context = build_window_context(
            sentences, i, window_before=window_before, window_after=window_after
        )
        windows.append(
            SentenceWindow(
                sentence=sentence,
                window_context=context,
                sentence_index=i,
                source_url=source_url,
                doc_id=doc_id,
                heading=heading,
            )
        )

    logger.debug(
        "Built %d windows (before=%d, after=%d)",
        len(windows),
        window_before,
        window_after,
    )
    return windows
