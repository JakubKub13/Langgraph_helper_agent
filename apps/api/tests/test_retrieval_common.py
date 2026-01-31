"""Tests for retrieval common types and utilities.

TDD tests written FIRST before implementation.
Covers DocChunk TypedDict and deduplicate_chunks() function.
"""

from typing import get_type_hints

from apps.api.langgraph_helper.retrieval.common import DocChunk, deduplicate_chunks


# ---------------------------------------------------------------------------
# Helper to build DocChunk instances concisely
# ---------------------------------------------------------------------------
def _chunk(
    text: str = "default text",
    source_url: str = "https://example.com",
    heading: str | None = "Default Heading",
    score: float = 0.5,
) -> DocChunk:
    return DocChunk(text=text, source_url=source_url, heading=heading, score=score)


# ===========================================================================
# TestDocChunk
# ===========================================================================
class TestDocChunk:
    """Tests for the DocChunk TypedDict."""

    def test_doc_chunk_is_typed_dict(self) -> None:
        """DocChunk should be a TypedDict subclass."""
        assert issubclass(DocChunk, dict)
        # TypedDict classes have __annotations__ with declared fields
        assert hasattr(DocChunk, "__annotations__")

    def test_doc_chunk_has_required_fields(self) -> None:
        """DocChunk must define text, source_url, heading, score."""
        hints = get_type_hints(DocChunk)
        assert "text" in hints
        assert "source_url" in hints
        assert "heading" in hints
        assert "score" in hints

    def test_doc_chunk_is_plain_dict_at_runtime(self) -> None:
        """DocChunk instances must be plain dicts at runtime.

        Critical: AgentState.context is typed as list[dict], so DocChunks
        must be dicts without requiring conversion.
        """
        chunk = _chunk()
        assert isinstance(chunk, dict)

    def test_doc_chunk_text_field_holds_window_context(self) -> None:
        """The text field should store the window_context string."""
        window_context = "Before sentence 1. Target sentence. After sentence 1. After sentence 2."
        chunk = _chunk(text=window_context)
        assert chunk["text"] == window_context

    def test_doc_chunk_heading_can_be_none(self) -> None:
        """heading should accept None for documents without headings."""
        chunk = _chunk(heading=None)
        assert chunk["heading"] is None


# ===========================================================================
# TestDeduplicateChunks
# ===========================================================================
class TestDeduplicateChunks:
    """Tests for the deduplicate_chunks function."""

    def test_empty_list_returns_empty(self) -> None:
        """deduplicate_chunks([]) should return []."""
        result = deduplicate_chunks([])
        assert result == []

    def test_single_chunk_returned_as_is(self) -> None:
        """A single chunk should pass through unchanged."""
        chunk = _chunk(text="Only one")
        result = deduplicate_chunks([chunk])
        assert len(result) == 1
        assert result[0]["text"] == "Only one"

    def test_no_duplicates_all_preserved(self) -> None:
        """Three chunks with different text should all be preserved."""
        chunks = [
            _chunk(text="Alpha", score=0.9),
            _chunk(text="Beta", score=0.8),
            _chunk(text="Gamma", score=0.7),
        ]
        result = deduplicate_chunks(chunks)
        assert len(result) == 3

    def test_exact_duplicate_text_keeps_highest_score(self) -> None:
        """When two chunks have identical text, keep the highest-scored one."""
        chunks = [
            _chunk(text="Same text", score=0.7, source_url="http://low.com"),
            _chunk(text="Same text", score=0.9, source_url="http://high.com"),
        ]
        result = deduplicate_chunks(chunks)
        assert len(result) == 1
        assert result[0]["score"] == 0.9

    def test_whitespace_difference_treated_as_duplicate(self) -> None:
        """Chunks with whitespace-only differences should be deduplicated."""
        chunks = [
            _chunk(text="  foo  ", score=0.8),
            _chunk(text="foo", score=0.6),
        ]
        result = deduplicate_chunks(chunks)
        assert len(result) == 1
        assert result[0]["score"] == 0.8

    def test_case_difference_treated_as_duplicate(self) -> None:
        """Chunks differing only in case should be deduplicated."""
        chunks = [
            _chunk(text="Foo Bar", score=0.7),
            _chunk(text="foo bar", score=0.9),
        ]
        result = deduplicate_chunks(chunks)
        assert len(result) == 1
        assert result[0]["score"] == 0.9

    def test_different_text_not_deduplicated(self) -> None:
        """Chunks with different text should both be preserved."""
        chunks = [
            _chunk(text="LangGraph is a framework.", score=0.8),
            _chunk(text="Qdrant stores vectors.", score=0.7),
        ]
        result = deduplicate_chunks(chunks)
        assert len(result) == 2

    def test_result_sorted_by_score_descending(self) -> None:
        """Results should be sorted by score in descending order."""
        chunks = [
            _chunk(text="Low", score=0.5),
            _chunk(text="High", score=0.9),
            _chunk(text="Mid", score=0.7),
        ]
        result = deduplicate_chunks(chunks)
        scores = [c["score"] for c in result]
        assert scores == sorted(scores, reverse=True)

    def test_duplicate_keeps_metadata_of_highest_score(self) -> None:
        """When deduplicating, preserve metadata from the highest-scored entry."""
        chunks = [
            _chunk(text="Same", score=0.6, source_url="http://low.com", heading="Low"),
            _chunk(text="Same", score=0.9, source_url="http://high.com", heading="High"),
        ]
        result = deduplicate_chunks(chunks)
        assert len(result) == 1
        assert result[0]["source_url"] == "http://high.com"
        assert result[0]["heading"] == "High"

    def test_multiple_duplicates_mixed(self) -> None:
        """Mix of duplicates and unique chunks: 5 in, 3 unique out."""
        chunks = [
            _chunk(text="Alpha", score=0.9),
            _chunk(text="Beta", score=0.8),
            _chunk(text="Alpha", score=0.7),  # dup of Alpha
            _chunk(text="Gamma", score=0.6),
            _chunk(text="Beta", score=0.5),  # dup of Beta
        ]
        result = deduplicate_chunks(chunks)
        assert len(result) == 3
        texts = {c["text"] for c in result}
        assert texts == {"Alpha", "Beta", "Gamma"}
