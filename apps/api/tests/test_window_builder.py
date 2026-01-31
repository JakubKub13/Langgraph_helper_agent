"""Tests for window builder module.

TDD RED Phase: Tests written FIRST before implementation.
"""

import pytest
from pydantic import BaseModel, ValidationError

from apps.api.langgraph_helper.ingest.window_builder import (
    WINDOW_AFTER,
    WINDOW_BEFORE,
    SentenceWindow,
    build_window_context,
    build_windows,
)

# ── TestSentenceWindowModel ──────────────────────────────────────────


class TestSentenceWindowModel:
    """Tests for the SentenceWindow Pydantic model."""

    def test_is_pydantic_base_model(self) -> None:
        assert issubclass(SentenceWindow, BaseModel)

    def test_creates_with_all_required_fields(self) -> None:
        window = SentenceWindow(
            sentence="LangGraph is a framework.",
            window_context="LangGraph is a framework. It supports state machines.",
            sentence_index=0,
            source_url="https://langchain-ai.github.io/langgraph/",
            doc_id="langgraph_llms.txt",
        )
        assert window.sentence == "LangGraph is a framework."
        assert window.window_context == "LangGraph is a framework. It supports state machines."
        assert window.sentence_index == 0
        assert window.source_url == "https://langchain-ai.github.io/langgraph/"
        assert window.doc_id == "langgraph_llms.txt"

    def test_heading_defaults_to_none(self) -> None:
        window = SentenceWindow(
            sentence="Test sentence.",
            window_context="Test sentence. Another one.",
            sentence_index=0,
            source_url="https://example.com",
            doc_id="doc1",
        )
        assert window.heading is None

    def test_heading_accepts_string(self) -> None:
        window = SentenceWindow(
            sentence="Test sentence.",
            window_context="Test sentence. Another one.",
            sentence_index=0,
            source_url="https://example.com",
            doc_id="doc1",
            heading="## Getting Started",
        )
        assert window.heading == "## Getting Started"

    def test_sentence_index_must_be_non_negative(self) -> None:
        with pytest.raises(ValidationError):
            SentenceWindow(
                sentence="Test.",
                window_context="Test. More.",
                sentence_index=-1,
                source_url="https://example.com",
                doc_id="doc1",
            )

    def test_sentence_index_zero_is_valid(self) -> None:
        window = SentenceWindow(
            sentence="First sentence.",
            window_context="First sentence. Second.",
            sentence_index=0,
            source_url="https://example.com",
            doc_id="doc1",
        )
        assert window.sentence_index == 0

    def test_source_url_required(self) -> None:
        with pytest.raises(ValidationError):
            SentenceWindow(
                sentence="Test.",
                window_context="Test. More.",
                sentence_index=0,
                doc_id="doc1",
            )  # type: ignore[call-arg]

    def test_doc_id_required(self) -> None:
        with pytest.raises(ValidationError):
            SentenceWindow(
                sentence="Test.",
                window_context="Test. More.",
                sentence_index=0,
                source_url="https://example.com",
            )  # type: ignore[call-arg]

    def test_sentence_required(self) -> None:
        with pytest.raises(ValidationError):
            SentenceWindow(
                window_context="Test. More.",
                sentence_index=0,
                source_url="https://example.com",
                doc_id="doc1",
            )  # type: ignore[call-arg]

    def test_window_context_required(self) -> None:
        with pytest.raises(ValidationError):
            SentenceWindow(
                sentence="Test.",
                sentence_index=0,
                source_url="https://example.com",
                doc_id="doc1",
            )  # type: ignore[call-arg]

    def test_frozen_model(self) -> None:
        window = SentenceWindow(
            sentence="Test.",
            window_context="Test. More.",
            sentence_index=0,
            source_url="https://example.com",
            doc_id="doc1",
        )
        with pytest.raises(ValidationError):
            window.sentence = "Modified."  # type: ignore[misc]


# ── Shared test data ─────────────────────────────────────────────────

TEN_SENTENCES = [f"Sentence {i}." for i in range(10)]


# ── TestBuildWindowContext ───────────────────────────────────────────


class TestBuildWindowContext:
    """Tests for the build_window_context() helper."""

    def test_middle_of_document(self) -> None:
        # Index 5: window = sentences[3:9] (2 before + self + 3 after)
        result = build_window_context(TEN_SENTENCES, 5)
        expected = " ".join(TEN_SENTENCES[3:9])
        assert result == expected

    def test_first_sentence_no_before(self) -> None:
        # Index 0: window = sentences[0:4] (0 before + self + 3 after)
        result = build_window_context(TEN_SENTENCES, 0)
        expected = " ".join(TEN_SENTENCES[0:4])
        assert result == expected

    def test_second_sentence_one_before(self) -> None:
        # Index 1: window = sentences[0:5] (1 before + self + 3 after)
        result = build_window_context(TEN_SENTENCES, 1)
        expected = " ".join(TEN_SENTENCES[0:5])
        assert result == expected

    def test_last_sentence_no_after(self) -> None:
        # Index 9: window = sentences[7:10] (2 before + self + 0 after)
        result = build_window_context(TEN_SENTENCES, 9)
        expected = " ".join(TEN_SENTENCES[7:10])
        assert result == expected

    def test_second_to_last_one_after(self) -> None:
        # Index 8: window = sentences[6:10] (2 before + self + 1 after)
        result = build_window_context(TEN_SENTENCES, 8)
        expected = " ".join(TEN_SENTENCES[6:10])
        assert result == expected

    def test_single_sentence_document(self) -> None:
        result = build_window_context(["Only sentence."], 0)
        assert result == "Only sentence."

    def test_two_sentence_document_first(self) -> None:
        sents = ["First.", "Second."]
        result = build_window_context(sents, 0)
        assert result == "First. Second."

    def test_two_sentence_document_second(self) -> None:
        sents = ["First.", "Second."]
        result = build_window_context(sents, 1)
        assert result == "First. Second."

    def test_three_sentence_document_middle(self) -> None:
        sents = ["A.", "B.", "C."]
        result = build_window_context(sents, 1)
        assert result == "A. B. C."

    def test_window_context_is_space_joined(self) -> None:
        sents = ["Alpha.", "Beta.", "Gamma.", "Delta.", "Epsilon."]
        result = build_window_context(sents, 2)
        assert result == " ".join(sents)

    def test_custom_window_before(self) -> None:
        # Index 5, window_before=1: sentences[4:9]
        result = build_window_context(TEN_SENTENCES, 5, window_before=1)
        expected = " ".join(TEN_SENTENCES[4:9])
        assert result == expected

    def test_custom_window_after(self) -> None:
        # Index 5, window_after=1: sentences[3:7]
        result = build_window_context(TEN_SENTENCES, 5, window_after=1)
        expected = " ".join(TEN_SENTENCES[3:7])
        assert result == expected

    def test_custom_window_zero_before(self) -> None:
        # Index 5, window_before=0: sentences[5:9]
        result = build_window_context(TEN_SENTENCES, 5, window_before=0)
        expected = " ".join(TEN_SENTENCES[5:9])
        assert result == expected

    def test_custom_window_zero_after(self) -> None:
        # Index 5, window_after=0: sentences[3:6]
        result = build_window_context(TEN_SENTENCES, 5, window_after=0)
        expected = " ".join(TEN_SENTENCES[3:6])
        assert result == expected

    def test_index_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            build_window_context(["A.", "B."], 2)

    def test_negative_index_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            build_window_context(["A.", "B."], -1)

    def test_empty_sentences_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            build_window_context([], 0)

    def test_returns_string(self) -> None:
        result = build_window_context(["A.", "B.", "C."], 1)
        assert isinstance(result, str)

    def test_window_includes_self(self) -> None:
        result = build_window_context(TEN_SENTENCES, 4)
        assert "Sentence 4." in result

    def test_constants_have_expected_values(self) -> None:
        assert WINDOW_BEFORE == 2
        assert WINDOW_AFTER == 3


# ── TestBuildWindows ─────────────────────────────────────────────────


class TestBuildWindows:
    """Tests for the build_windows() main function."""

    # ── Basic behavior ──

    def test_returns_list_of_sentence_windows(self) -> None:
        result = build_windows(
            ["A.", "B.", "C."],
            source_url="https://example.com",
            doc_id="doc1",
        )
        assert isinstance(result, list)
        assert all(isinstance(w, SentenceWindow) for w in result)

    def test_one_window_per_sentence(self) -> None:
        sents = ["A.", "B.", "C.", "D.", "E."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert len(result) == 5

    def test_sentence_field_matches_input(self) -> None:
        sents = ["First sentence.", "Second sentence.", "Third sentence."]
        result = build_windows(sents, source_url="u", doc_id="d")
        for i, w in enumerate(result):
            assert w.sentence == sents[i]

    def test_sentence_index_sequential(self) -> None:
        sents = ["A.", "B.", "C.", "D."]
        result = build_windows(sents, source_url="u", doc_id="d")
        for i, w in enumerate(result):
            assert w.sentence_index == i

    def test_source_url_propagated(self) -> None:
        result = build_windows(
            ["A.", "B."],
            source_url="https://langchain.com/docs",
            doc_id="d",
        )
        assert all(w.source_url == "https://langchain.com/docs" for w in result)

    def test_doc_id_propagated(self) -> None:
        result = build_windows(
            ["A.", "B."],
            source_url="u",
            doc_id="langgraph_llms-full.txt",
        )
        assert all(w.doc_id == "langgraph_llms-full.txt" for w in result)

    def test_heading_propagated(self) -> None:
        result = build_windows(
            ["A.", "B."],
            source_url="u",
            doc_id="d",
            heading="## Quickstart",
        )
        assert all(w.heading == "## Quickstart" for w in result)

    # ── Window context correctness ──

    def test_middle_window_has_full_context(self) -> None:
        result = build_windows(TEN_SENTENCES, source_url="u", doc_id="d")
        # Index 5: sentences[3:9]
        expected = " ".join(TEN_SENTENCES[3:9])
        assert result[5].window_context == expected

    def test_first_window_clamps_before(self) -> None:
        result = build_windows(TEN_SENTENCES, source_url="u", doc_id="d")
        # Index 0: sentences[0:4]
        expected = " ".join(TEN_SENTENCES[0:4])
        assert result[0].window_context == expected

    def test_last_window_clamps_after(self) -> None:
        result = build_windows(TEN_SENTENCES, source_url="u", doc_id="d")
        # Index 9: sentences[7:10]
        expected = " ".join(TEN_SENTENCES[7:10])
        assert result[9].window_context == expected

    def test_window_context_contains_sentence(self) -> None:
        result = build_windows(TEN_SENTENCES, source_url="u", doc_id="d")
        for w in result:
            assert w.sentence in w.window_context

    def test_window_context_longer_than_sentence(self) -> None:
        sents = ["Short one.", "Another sentence here.", "Third is here too."]
        result = build_windows(sents, source_url="u", doc_id="d")
        for w in result:
            assert len(w.window_context) >= len(w.sentence)

    def test_adjacent_windows_overlap(self) -> None:
        result = build_windows(TEN_SENTENCES, source_url="u", doc_id="d")
        # Windows at index 3 and 4 should share some sentences
        ctx_3 = result[3].window_context
        ctx_4 = result[4].window_context
        # Sentence 3 and 4 should be in both windows
        assert "Sentence 3." in ctx_3
        assert "Sentence 3." in ctx_4
        assert "Sentence 4." in ctx_3
        assert "Sentence 4." in ctx_4

    def test_window_boundaries_exact_8_sentences(self) -> None:
        sents = [f"S{i}." for i in range(8)]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Index 0: [0:4]
        assert result[0].window_context == " ".join(sents[0:4])
        # Index 1: [0:5]
        assert result[1].window_context == " ".join(sents[0:5])
        # Index 2: [0:6]
        assert result[2].window_context == " ".join(sents[0:6])
        # Index 3: [1:7]
        assert result[3].window_context == " ".join(sents[1:7])
        # Index 4: [2:8]
        assert result[4].window_context == " ".join(sents[2:8])
        # Index 5: [3:8]
        assert result[5].window_context == " ".join(sents[3:8])
        # Index 6: [4:8]
        assert result[6].window_context == " ".join(sents[4:8])
        # Index 7: [5:8]
        assert result[7].window_context == " ".join(sents[5:8])

    def test_custom_window_sizes(self) -> None:
        sents = [f"S{i}." for i in range(8)]
        result = build_windows(
            sents,
            source_url="u",
            doc_id="d",
            window_before=1,
            window_after=1,
        )
        # Index 3: [2:5] — 1 before + self + 1 after
        assert result[3].window_context == " ".join(sents[2:5])

    # ── Edge cases ──

    def test_empty_sentences_returns_empty(self) -> None:
        result = build_windows([], source_url="u", doc_id="d")
        assert result == []

    def test_single_sentence(self) -> None:
        result = build_windows(["Only one."], source_url="u", doc_id="d")
        assert len(result) == 1
        assert result[0].sentence == "Only one."
        assert result[0].window_context == "Only one."

    def test_two_sentences(self) -> None:
        result = build_windows(["A.", "B."], source_url="u", doc_id="d")
        assert len(result) == 2
        # Both windows contain both sentences
        assert result[0].window_context == "A. B."
        assert result[1].window_context == "A. B."

    def test_heading_none_by_default(self) -> None:
        result = build_windows(["A."], source_url="u", doc_id="d")
        assert result[0].heading is None

    def test_preserves_sentence_whitespace(self) -> None:
        sents = ["Contains  double  spaces.", "Normal sentence."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[0].sentence == "Contains  double  spaces."

    def test_code_block_as_sentence(self) -> None:
        code = "```python\nprint('hello')\n```"
        sents = ["Before code.", code, "After code."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[1].sentence == code
        assert code in result[1].window_context

    def test_large_document_performance(self) -> None:
        sents = [f"Sentence number {i} in a very long document." for i in range(10_000)]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert len(result) == 10_000

    def test_different_doc_ids_produce_different_results(self) -> None:
        sents = ["A.", "B."]
        r1 = build_windows(sents, source_url="u", doc_id="doc_alpha")
        r2 = build_windows(sents, source_url="u", doc_id="doc_beta")
        assert r1[0].doc_id == "doc_alpha"
        assert r2[0].doc_id == "doc_beta"


# ── TestWindowBuilderIntegration ─────────────────────────────────────


class TestWindowBuilderIntegration:
    """Integration tests: split_into_sentences() -> build_windows()."""

    def test_pipeline_with_prose_document(self) -> None:
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )

        text = (
            "LangGraph is a framework for building stateful agents. "
            "It uses a graph-based approach. "
            "Each node in the graph performs a specific task. "
            "Edges connect nodes to define the flow."
        )
        sentences = split_into_sentences(text)
        result = build_windows(sentences, source_url="https://lg.dev", doc_id="test")
        assert len(result) == len(sentences)
        assert all(isinstance(w, SentenceWindow) for w in result)

    def test_pipeline_with_code_blocks(self) -> None:
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )

        text = (
            "Here is a code example.\n\n"
            "```python\nfrom langgraph.graph import StateGraph\n```\n\n"
            "The code above shows an import statement."
        )
        sentences = split_into_sentences(text)
        result = build_windows(sentences, source_url="u", doc_id="d")
        assert len(result) == len(sentences)
        # Code block should appear as a sentence in at least one window
        code_windows = [w for w in result if "StateGraph" in w.window_context]
        assert len(code_windows) > 0

    def test_pipeline_with_markdown_headings(self) -> None:
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )

        text = "# Getting Started\n\nInstall the package first. Then configure it."
        sentences = split_into_sentences(text)
        result = build_windows(sentences, source_url="u", doc_id="d")
        assert len(result) == len(sentences)

    def test_pipeline_produces_valid_models(self) -> None:
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )

        text = "First sentence here. Second sentence here. Third sentence here."
        sentences = split_into_sentences(text)
        result = build_windows(sentences, source_url="https://x.com", doc_id="abc")
        for w in result:
            # Re-validate through Pydantic — should not raise
            SentenceWindow.model_validate(w.model_dump())

    def test_pipeline_window_context_richer_than_sentence(self) -> None:
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )

        text = (
            "Alpha sentence. Beta sentence. "
            "Gamma sentence. Delta sentence. "
            "Epsilon sentence. Zeta sentence."
        )
        sentences = split_into_sentences(text)
        assert len(sentences) >= 3  # Ensure enough for window expansion
        result = build_windows(sentences, source_url="u", doc_id="d")
        # Middle windows should have context longer than the sentence alone
        mid = len(result) // 2
        assert len(result[mid].window_context) > len(result[mid].sentence)


# ── TestDocumentStartEdgeCases ───────────────────────────────────────


class TestDocumentStartEdgeCases:
    """Tests for window behaviour at the START of a document."""

    def test_gradual_expansion_first_three_indices(self) -> None:
        """Windows at indices 0, 1, 2 progressively grow as more 'before' context becomes available."""
        sents = [f"S{i}." for i in range(10)]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Index 0: only self + 3 after = 4 sentences
        assert result[0].window_context.count(".") == 4
        # Index 1: 1 before + self + 3 after = 5 sentences
        assert result[1].window_context.count(".") == 5
        # Index 2: full window (2 before + self + 3 after) = 6 sentences
        assert result[2].window_context.count(".") == 6

    def test_index_zero_starts_at_sentence_zero(self) -> None:
        """Window for the first sentence must start at the beginning — no negative indexing."""
        sents = ["Alpha.", "Beta.", "Gamma.", "Delta.", "Epsilon."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[0].window_context.startswith("Alpha.")

    def test_index_zero_window_never_has_before_context(self) -> None:
        """The first sentence's window should contain self + after only."""
        sents = ["First.", "Second.", "Third.", "Fourth.", "Fifth."]
        ctx = build_window_context(sents, 0)
        # Should be exactly sentences 0-3
        assert ctx == "First. Second. Third. Fourth."

    def test_three_sentence_doc_all_positions(self) -> None:
        """In a 3-sentence doc, every window contains all 3 sentences."""
        sents = ["A.", "B.", "C."]
        result = build_windows(sents, source_url="u", doc_id="d")
        for w in result:
            assert "A." in w.window_context
            assert "B." in w.window_context
            assert "C." in w.window_context

    def test_four_sentence_doc_start(self) -> None:
        """In a 4-sentence doc, index 0 gets all 4 sentences (self + 3 after)."""
        sents = ["A.", "B.", "C.", "D."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[0].window_context == "A. B. C. D."

    def test_five_sentence_doc_index_two_is_first_full_window(self) -> None:
        """Index 2 is the first position that gets a full 6-sentence window
        in a doc long enough (here 5 sentences, so window is capped to 5)."""
        sents = ["A.", "B.", "C.", "D.", "E."]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Index 2: [0:6] clamped to [0:5] = all 5
        assert result[2].window_context == " ".join(sents)

    def test_six_sentence_doc_first_full_window_at_index_two(self) -> None:
        """In a 6-sentence doc, index 2 is the first with a complete
        2-before + self + 3-after = 6 sentence window."""
        sents = [f"S{i}." for i in range(6)]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Index 2: [0:6] = all 6 — the first full window
        assert result[2].window_context == " ".join(sents)
        # Index 1: [0:5] = only 5 (not full)
        assert result[1].window_context == " ".join(sents[0:5])

    def test_start_with_heading_sentence(self) -> None:
        """Heading as the first sentence still gets windowed correctly."""
        sents = [
            "# StateGraph Overview",
            "StateGraph is the core class.",
            "It manages state transitions.",
            "Nodes are added to the graph.",
            "Edges connect the nodes.",
        ]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[0].sentence == "# StateGraph Overview"
        assert result[0].window_context == " ".join(sents[0:4])

    def test_start_with_code_block(self) -> None:
        """Code block as the first sentence gets full after-context."""
        code = "```python\nfrom langgraph.graph import StateGraph\n```"
        sents = [code, "Import the class first.", "Then create a graph.", "Add nodes."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[0].sentence == code
        assert result[0].window_context == " ".join(sents)


# ── TestDocumentEndEdgeCases ─────────────────────────────────────────


class TestDocumentEndEdgeCases:
    """Tests for window behaviour at the END of a document."""

    def test_gradual_shrinkage_last_three_indices(self) -> None:
        """Windows at the last 3 indices progressively shrink as 'after' context runs out."""
        sents = [f"S{i}." for i in range(10)]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Index 7 (third from last): 2 before + self + 2 after = 5
        assert result[7].window_context.count(".") == 5
        # Index 8 (second from last): 2 before + self + 1 after = 4
        assert result[8].window_context.count(".") == 4
        # Index 9 (last): 2 before + self + 0 after = 3
        assert result[9].window_context.count(".") == 3

    def test_last_sentence_ends_at_document_end(self) -> None:
        """Window for the last sentence must end at the document boundary."""
        sents = ["Alpha.", "Beta.", "Gamma.", "Delta.", "Epsilon."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[-1].window_context.endswith("Epsilon.")

    def test_last_sentence_window_never_has_after_context(self) -> None:
        """The last sentence's window should contain before + self only."""
        sents = ["First.", "Second.", "Third.", "Fourth.", "Fifth."]
        ctx = build_window_context(sents, 4)
        assert ctx == "Third. Fourth. Fifth."

    def test_four_sentence_doc_end(self) -> None:
        """In a 4-sentence doc, last index gets 2 before + self = 3 sentences."""
        sents = ["A.", "B.", "C.", "D."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[3].window_context == "B. C. D."

    def test_last_full_window_position(self) -> None:
        """In a 10-sentence doc, index 6 is the last position with a full
        6-sentence window (2 before + self + 3 after = indices 4..9)."""
        result = build_windows(TEN_SENTENCES, source_url="u", doc_id="d")
        # Index 6: [4:10] = 6 sentences — last full window
        assert result[6].window_context == " ".join(TEN_SENTENCES[4:10])
        # Index 7: [5:10] = 5 sentences — not full
        assert result[7].window_context == " ".join(TEN_SENTENCES[5:10])

    def test_end_with_code_block(self) -> None:
        """Code block as the last sentence gets full before-context."""
        code = "```python\ngraph.compile()\n```"
        sents = ["Define nodes.", "Add edges.", "Then compile.", code]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[-1].sentence == code
        assert result[-1].window_context == "Add edges. Then compile. " + code

    def test_end_with_short_sentence(self) -> None:
        """Short final sentence still gets windowed normally."""
        sents = ["Introduction to the concept.", "Details follow.", "More info.", "See docs."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[-1].sentence == "See docs."
        assert result[-1].window_context == "Details follow. More info. See docs."

    def test_window_size_count_across_full_document(self) -> None:
        """Verify the window sentence-count for every position in an 8-sentence doc.

        Expected sizes: 4, 5, 6, 6, 6, 5, 4, 3
        (Counting sentences in each window.)
        """
        sents = [f"S{i}." for i in range(8)]
        result = build_windows(sents, source_url="u", doc_id="d")
        expected_sizes = [4, 5, 6, 6, 6, 5, 4, 3]
        actual_sizes = [w.window_context.count(".") for w in result]
        assert actual_sizes == expected_sizes


# ── TestSmallDocumentBoundaries ──────────────────────────────────────


class TestSmallDocumentBoundaries:
    """Tests for documents smaller than the window size (< 6 sentences)."""

    def test_one_sentence_window_equals_sentence(self) -> None:
        result = build_windows(["Solo."], source_url="u", doc_id="d")
        assert result[0].window_context == result[0].sentence

    def test_two_sentences_both_windows_identical(self) -> None:
        result = build_windows(["A.", "B."], source_url="u", doc_id="d")
        assert result[0].window_context == result[1].window_context == "A. B."

    def test_three_sentences_all_windows_contain_all(self) -> None:
        sents = ["X.", "Y.", "Z."]
        result = build_windows(sents, source_url="u", doc_id="d")
        full = " ".join(sents)
        for w in result:
            assert w.window_context == full

    def test_four_sentences_window_sizes(self) -> None:
        sents = ["A.", "B.", "C.", "D."]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Index 0: [0:4]=4, Index 1: [0:4]=4 (clamped both sides)
        # Index 2: [0:4]=4, Index 3: [1:4]=3
        assert result[0].window_context == "A. B. C. D."
        assert result[1].window_context == "A. B. C. D."
        assert result[2].window_context == "A. B. C. D."
        assert result[3].window_context == "B. C. D."

    def test_five_sentences_window_sizes(self) -> None:
        sents = ["A.", "B.", "C.", "D.", "E."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[0].window_context == "A. B. C. D."  # [0:4]
        assert result[1].window_context == "A. B. C. D. E."  # [0:5]
        assert result[2].window_context == "A. B. C. D. E."  # [0:5] clamped
        assert result[3].window_context == "B. C. D. E."  # [1:5]
        assert result[4].window_context == "C. D. E."  # [2:5]


# ── TestWindowExpansionOverlap ───────────────────────────────────────


class TestWindowExpansionOverlap:
    """Verify that expanded windows overlap correctly across consecutive positions.

    The core value of Sentence Window RAG is that nearby sentences share
    overlapping context.  These tests ensure the overlap pattern is correct.
    """

    def test_consecutive_windows_share_sentences(self) -> None:
        """Windows at index i and i+1 must share at least some sentences."""
        sents = [f"S{i}." for i in range(10)]
        result = build_windows(sents, source_url="u", doc_id="d")
        for i in range(len(result) - 1):
            ctx_i = set(result[i].window_context.split(" "))
            ctx_next = set(result[i + 1].window_context.split(" "))
            assert ctx_i & ctx_next, f"No overlap between windows {i} and {i + 1}"

    def test_overlap_count_in_middle(self) -> None:
        """Two adjacent middle windows (full size) overlap by 5 of 6 sentences.

        Window at i: [i-2, i-1, i, i+1, i+2, i+3]
        Window at i+1: [i-1, i, i+1, i+2, i+3, i+4]
        Overlap: [i-1, i, i+1, i+2, i+3] = 5 shared sentences.
        """
        sents = [f"S{i}." for i in range(12)]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Index 5: [3:9], Index 6: [4:10] — overlap is [4:9] = 5 sentences
        ctx5_parts = result[5].window_context.split(" ")
        ctx6_parts = result[6].window_context.split(" ")
        overlap = set(ctx5_parts) & set(ctx6_parts)
        assert len(overlap) == 5

    def test_window_shifts_by_one_sentence(self) -> None:
        """Each consecutive window shifts by exactly 1 sentence in the middle."""
        sents = [f"S{i}." for i in range(12)]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Middle region: indices 2..8 all have full windows
        for i in range(3, 8):
            # Current window starts at i-2, next starts at i-1
            assert result[i].window_context.startswith(f"S{i - 2}.")
            assert result[i + 1].window_context.startswith(f"S{i - 1}.")

    def test_no_duplicate_sentences_within_single_window(self) -> None:
        """A single window should never contain the same sentence twice."""
        sents = [f"Unique sentence {i} here." for i in range(10)]
        result = build_windows(sents, source_url="u", doc_id="d")
        for w in result:
            # Split by the separator and check no duplicates
            parts = w.window_context.split("Unique sentence ")
            # parts[0] is empty string, parts[1:] are "N here. ..." fragments
            ids = [p.split(" ")[0] for p in parts if p]
            assert len(ids) == len(set(ids)), f"Duplicate in window: {ids}"


# ── TestWindowExpansionContent ───────────────────────────────────────


class TestWindowExpansionContent:
    """Verify window expansion with realistic mixed-content documents."""

    def test_prose_with_code_block_in_window(self) -> None:
        """A code block in the window must be preserved intact."""
        code = "```python\ngraph = StateGraph(AgentState)\ngraph.add_node('retrieve', retrieve_node)\n```"
        sents = [
            "LangGraph uses a graph-based architecture.",
            "You define nodes for each step.",
            code,
            "Each node receives the current state.",
            "Edges connect the nodes.",
            "The graph is compiled before use.",
        ]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Window for code block (index 2): [0:6] = all 6 sentences
        assert code in result[2].window_context
        # Window for sentence after code (index 3): [1:7 clamped to 1:6]
        assert code in result[3].window_context

    def test_heading_in_window_provides_section_context(self) -> None:
        """A heading within the window gives the LLM section awareness."""
        sents = [
            "# Retrieval Strategies",
            "There are two retrieval modes.",
            "Offline mode uses Qdrant only.",
            "Online mode adds web search.",
            "Both modes use Sentence Window RAG.",
        ]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Window for "Offline mode" (index 2) should include heading
        assert "# Retrieval Strategies" in result[2].window_context
        # Window for "Both modes" (index 4) should NOT include heading
        # since heading is at index 0, which is more than 2 before index 4
        assert "# Retrieval Strategies" not in result[4].window_context

    def test_mixed_heading_prose_code(self) -> None:
        """Mixed content types within one window are joined correctly."""
        sents = [
            "## Quick Start",
            "Install the package with pip.",
            "```bash\npip install langgraph\n```",
            "Then import it in your code.",
            "Create a graph instance next.",
        ]
        result = build_windows(sents, source_url="u", doc_id="d")
        # Index 2 (code block): window = [0:6 clamped to 0:5] = all
        ctx = result[2].window_context
        assert "## Quick Start" in ctx
        assert "pip install langgraph" in ctx
        assert "Then import it" in ctx

    def test_very_long_sentence_in_window(self) -> None:
        """A very long sentence still gets included in windows normally."""
        long_sent = (
            "This is a very detailed explanation of how " + "the system works " * 50 + "correctly."
        )
        sents = ["Short intro.", "Setup step.", long_sent, "Next step.", "Conclusion."]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert result[2].sentence == long_sent
        assert long_sent in result[2].window_context
        # Adjacent windows also contain it
        assert long_sent in result[1].window_context
        assert long_sent in result[3].window_context

    def test_many_short_sentences_get_windowed(self) -> None:
        """Many short sentences each get their own expanded window."""
        sents = [
            "Install.",
            "Import.",
            "Configure.",
            "Create graph.",
            "Add nodes.",
            "Add edges.",
            "Compile.",
            "Invoke.",
            "Get result.",
            "Done.",
        ]
        result = build_windows(sents, source_url="u", doc_id="d")
        assert len(result) == 10
        # Middle window (index 5) should be richer than its sentence
        assert len(result[5].window_context) > len(result[5].sentence)
        # Each sentence is still individually accessible
        for i, w in enumerate(result):
            assert w.sentence == sents[i]


# ── TestWindowExpansionRealDocuments ─────────────────────────────────


class TestWindowExpansionRealDocuments:
    """Integration tests with realistic LangGraph documentation content."""

    def test_tutorial_section_windows(self) -> None:
        """Full pipeline: split a tutorial section, then build windows."""
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )

        text = (
            "## How to use RemoteGraph\n\n"
            "RemoteGraph is an interface that allows you to interact with "
            "your LangGraph Platform deployment as if it were a regular, "
            "locally-defined LangGraph graph. "
            "This guide shows you how you can initialize a RemoteGraph "
            "and interact with it.\n\n"
            "When initializing a RemoteGraph, you must always specify the "
            "name of the graph you want to interact with. "
            "You must also provide a valid LangSmith API key.\n\n"
            "```python\n"
            "from langgraph.pregel.remote import RemoteGraph\n\n"
            "url = 'https://example.com'\n"
            "remote_graph = RemoteGraph('agent', url=url)\n"
            "```\n\n"
            "After initialization, you can invoke the graph with any valid input."
        )
        sentences = split_into_sentences(text)
        result = build_windows(
            sentences,
            source_url="https://langchain-ai.github.io/langgraph/how-tos/remote-graph/",
            doc_id="langgraph_llms-full.txt",
            heading="## How to use RemoteGraph",
        )
        assert len(result) == len(sentences)
        assert all(w.heading == "## How to use RemoteGraph" for w in result)
        assert all(
            w.source_url == "https://langchain-ai.github.io/langgraph/how-tos/remote-graph/"
            for w in result
        )
        # Code block should be in at least one window
        code_in_windows = [w for w in result if "RemoteGraph" in w.window_context]
        assert len(code_in_windows) >= 2

    def test_api_reference_windows(self) -> None:
        """API reference with class/method docs produces correct windows."""
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )

        text = (
            "## StateGraph\n\n"
            "StateGraph is the main class for building LangGraph applications. "
            "It manages the state machine that powers your agent. "
            "You create a StateGraph by passing a state schema. "
            "Then you add nodes and edges to define the flow. "
            "Finally, you compile the graph for execution.\n\n"
            "```python\n"
            "from langgraph.graph import StateGraph, END\n\n"
            "graph = StateGraph(AgentState)\n"
            "graph.add_node('retrieve', retrieve_fn)\n"
            "graph.add_edge('retrieve', 'generate')\n"
            "app = graph.compile()\n"
            "```"
        )
        sentences = split_into_sentences(text)
        result = build_windows(
            sentences,
            source_url="https://langchain-ai.github.io/langgraph/reference/",
            doc_id="langgraph_llms-full.txt",
        )
        assert len(result) == len(sentences)
        # Every window's context should be longer than the sentence
        for w in result:
            assert len(w.window_context) >= len(w.sentence)

    def test_window_expansion_provides_rag_context(self) -> None:
        """The core RAG contract: window_context is richer than sentence alone.

        For a document with >= 6 sentences, middle windows must contain
        exactly 6 sentences (2 before + self + 3 after).
        """
        from apps.api.langgraph_helper.ingest.sentence_splitter import (
            split_into_sentences,
        )

        text = (
            "Sentence Window RAG embeds individual sentences for precise matching. "
            "Each sentence is paired with surrounding context. "
            "The context includes two sentences before the target. "
            "It also includes three sentences after the target. "
            "This creates a sliding window across the document. "
            "The window provides rich context for the language model. "
            "Retrieval matches the sentence but returns the full window. "
            "This approach gives better results than fixed-size chunking."
        )
        sentences = split_into_sentences(text)
        assert len(sentences) >= 6
        result = build_windows(sentences, source_url="u", doc_id="d")
        # Middle window should have 6 sentences worth of context
        mid = len(result) // 2
        mid_ctx = result[mid].window_context
        mid_sent = result[mid].sentence
        # Context must be strictly longer than the sentence
        assert len(mid_ctx) > len(mid_sent) * 2
        # Sentence must be a substring of its context
        assert mid_sent in mid_ctx
