"""Tests for sentence splitter module.

TDD RED Phase: Tests written FIRST before implementation.
"""

from apps.api.langgraph_helper.ingest.sentence_splitter import (
    extract_code_blocks,
    split_into_sentences,
)

# ── Constants for real-world test samples ────────────────────────────

LLMS_TXT_SAMPLE = (
    "# Guides\n\n"
    "- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/index/): "
    "This page provides an overview of the LangGraph project.\n"
    "- [LangGraph Quickstart Guide](https://langchain-ai.github.io/langgraph/agents/): "
    "This quickstart guide provides step-by-step instructions for using LangGraph."
)

LLMS_FULL_TXT_SAMPLE = (
    "# How to interact with the deployment using RemoteGraph\n\n"
    '!!! info "Prerequisites"\n\n'
    "    - [LangGraph Platform](../concepts/langgraph_platform.md)\n"
    "    - [LangGraph Server](../concepts/langgraph_server.md)\n\n"
    "`RemoteGraph` is an interface that allows you to interact with your "
    "LangGraph Platform deployment as if it were a regular, locally-defined "
    "LangGraph graph. This guide shows you how you can initialize a "
    "`RemoteGraph` and interact with it.\n\n"
    "## Initializing the graph\n\n"
    "When initializing a `RemoteGraph`, you must always specify:\n\n"
    "- `name`: the name of the graph you want to interact with.\n"
    "- `api_key`: a valid LangSmith API key.\n\n"
    "```python\n"
    "from langgraph.pregel.remote import RemoteGraph\n\n"
    "url = <DEPLOYMENT_URL>\n"
    'graph_name = "agent"\n'
    "remote_graph = RemoteGraph(graph_name, url=url)\n"
    "```"
)

# ── split_into_sentences tests ───────────────────────────────────────


class TestSplitIntoSentences:
    """Test split_into_sentences main function."""

    def test_basic_paragraph(self) -> None:
        """Should split a simple paragraph into sentences."""
        text = "This is sentence one. This is sentence two. And a third."
        result = split_into_sentences(text)
        assert len(result) == 3

    def test_multiple_paragraphs(self) -> None:
        """Should handle text with multiple paragraphs separated by newlines."""
        text = "First paragraph sentence.\n\nSecond paragraph sentence."
        result = split_into_sentences(text)
        assert len(result) == 2

    def test_filters_empty_strings(self) -> None:
        """Should not include empty or whitespace-only strings."""
        text = "A real sentence here.\n\n\n\nAnother real sentence here."
        result = split_into_sentences(text)
        assert all(s.strip() for s in result)

    def test_strips_whitespace(self) -> None:
        """Each returned sentence should be stripped of leading/trailing whitespace."""
        text = "  Leading space sentence.   Trailing space sentence.  "
        result = split_into_sentences(text)
        for s in result:
            assert s == s.strip()

    def test_preserves_order(self) -> None:
        """Sentences should be returned in document order."""
        text = "Alpha comes first. Beta comes second. Gamma comes third."
        result = split_into_sentences(text)
        assert result[0].startswith("Alpha")
        assert result[1].startswith("Beta")
        assert result[2].startswith("Gamma")

    def test_handles_abbreviations(self) -> None:
        """NLTK should handle common abbreviations without false splits."""
        text = "Dr. Smith went to Washington. He arrived at 3 p.m."
        result = split_into_sentences(text)
        assert len(result) == 2

    def test_handles_urls_in_text(self) -> None:
        """Dots in URLs should not cause extra sentence breaks."""
        text = "Visit https://langchain-ai.github.io/langgraph for docs. It is very helpful."
        result = split_into_sentences(text)
        assert len(result) == 2
        assert "langchain-ai.github.io" in result[0]

    def test_min_length_filters_short_fragments(self) -> None:
        """Sentences shorter than min_length should be excluded."""
        text = "OK. This is a longer sentence that should be kept."
        result = split_into_sentences(text, min_length=10)
        assert all(len(s) >= 10 for s in result)

    def test_min_length_zero_keeps_all(self) -> None:
        """With min_length=0, all non-empty sentences are kept including short ones."""
        text = "Yes. This is a longer sentence. No."
        result = split_into_sentences(text, min_length=0)
        # min_length=0 should keep even short fragments
        assert any(len(s) < 10 for s in result)

    def test_empty_string_returns_empty_list(self) -> None:
        """Empty input should return empty list."""
        assert split_into_sentences("") == []

    def test_whitespace_only_returns_empty_list(self) -> None:
        """Whitespace-only input should return empty list."""
        assert split_into_sentences("   \n\n  \t  ") == []

    def test_single_sentence(self) -> None:
        """A single sentence should return a list with one element."""
        result = split_into_sentences("Just one sentence here.")
        assert len(result) == 1

    def test_returns_list_of_strings(self) -> None:
        """Return type should be list[str]."""
        result = split_into_sentences("Hello world. Goodbye world.")
        assert isinstance(result, list)
        assert all(isinstance(s, str) for s in result)

    def test_markdown_heading_preserved(self) -> None:
        """Markdown headings should appear as entries in the result."""
        text = "# Main Title\n\nThis is the first paragraph."
        result = split_into_sentences(text, min_length=0)
        assert any("Main Title" in s for s in result)

    def test_bullet_points_become_sentences(self) -> None:
        """Markdown bullet points should be treated as individual entries."""
        text = (
            "Features include:\n"
            "- Fast retrieval from vector stores.\n"
            "- Low latency for real-time queries.\n"
            "- High accuracy with sentence embeddings."
        )
        result = split_into_sentences(text, min_length=0)
        assert len(result) >= 3

    def test_default_min_length_is_10(self) -> None:
        """Default min_length should be 10 characters."""
        text = "OK. This is a longer sentence that stays."
        result_default = split_into_sentences(text)
        result_explicit = split_into_sentences(text, min_length=10)
        assert result_default == result_explicit


# ── Code block handling tests ────────────────────────────────────────


class TestCodeBlockHandling:
    """Test that fenced code blocks are handled correctly."""

    def test_code_block_preserved_as_single_unit(self) -> None:
        """A fenced code block should appear as one entry, not split on dots."""
        text = (
            "Here is an example:\n\n"
            "```python\n"
            "x = obj.method()\n"
            "y = x.value\n"
            "```\n\n"
            "That was the example."
        )
        result = split_into_sentences(text, min_length=0)
        code_entries = [s for s in result if "obj.method" in s]
        assert len(code_entries) == 1

    def test_multiple_code_blocks_preserved(self) -> None:
        """Multiple code blocks should each be preserved as single units."""
        text = "First block:\n\n```python\na.b()\n```\n\nSecond block:\n\n```python\nc.d()\n```"
        result = split_into_sentences(text, min_length=0)
        code_a = [s for s in result if "a.b()" in s]
        code_c = [s for s in result if "c.d()" in s]
        assert len(code_a) == 1
        assert len(code_c) == 1

    def test_code_block_dots_not_split(self) -> None:
        """Periods inside code blocks must not create sentence boundaries."""
        text = "Example:\n\n```python\nresult = client.search()\nresult.payload.get('key')\n```"
        result = split_into_sentences(text, min_length=0)
        payload_entries = [s for s in result if "payload" in s]
        client_entries = [s for s in result if "client.search" in s]
        # Both should be in the SAME entry (the code block)
        assert len(payload_entries) == 1
        assert len(client_entries) == 1

    def test_prose_around_code_block_still_split(self) -> None:
        """Prose text before and after code blocks should still be split normally."""
        text = (
            "First sentence here. Second sentence here.\n\n"
            "```python\nx = 1\n```\n\n"
            "Third sentence here. Fourth sentence here."
        )
        result = split_into_sentences(text, min_length=0)
        assert any("First sentence" in s for s in result)
        assert any("Second sentence" in s for s in result)
        assert any("Third sentence" in s for s in result)
        assert any("Fourth sentence" in s for s in result)

    def test_code_block_without_language(self) -> None:
        """Code blocks without language specifier should also be preserved."""
        text = "Example:\n\n```\nsome.code.here()\n```\n\nDone."
        result = split_into_sentences(text, min_length=0)
        code_entries = [s for s in result if "some.code" in s]
        assert len(code_entries) == 1


# ── extract_code_blocks tests ───────────────────────────────────────


class TestExtractCodeBlocks:
    """Test extract_code_blocks helper function."""

    def test_no_code_blocks(self) -> None:
        """Text without code blocks should be returned unchanged."""
        text = "No code here. Just text."
        cleaned, blocks = extract_code_blocks(text)
        assert blocks == []
        assert "No code here" in cleaned

    def test_single_code_block_extracted(self) -> None:
        """A single code block should be extracted and replaced."""
        text = "Before.\n\n```python\nx = 1\n```\n\nAfter."
        cleaned, blocks = extract_code_blocks(text)
        assert len(blocks) == 1
        assert "x = 1" in blocks[0]
        assert "x = 1" not in cleaned

    def test_multiple_code_blocks_extracted(self) -> None:
        """Multiple code blocks should all be extracted."""
        text = "A.\n\n```python\nx = 1\n```\n\nB.\n\n```js\ny = 2\n```"
        cleaned, blocks = extract_code_blocks(text)
        assert len(blocks) == 2

    def test_placeholder_format(self) -> None:
        """Placeholders should follow __CODE_BLOCK_{index}__ format."""
        text = "Text.\n\n```python\nx = 1\n```\n\nMore."
        cleaned, _ = extract_code_blocks(text)
        assert "__CODE_BLOCK_0__" in cleaned

    def test_code_block_content_preserved(self) -> None:
        """Extracted code block should contain the full fenced block."""
        text = "Intro.\n\n```python\nresult = client.search()\nprint(result)\n```\n\nEnd."
        _, blocks = extract_code_blocks(text)
        assert "client.search()" in blocks[0]
        assert "print(result)" in blocks[0]

    def test_returns_tuple(self) -> None:
        """Should return a tuple of (str, list[str])."""
        cleaned, blocks = extract_code_blocks("Hello world.")
        assert isinstance(cleaned, str)
        assert isinstance(blocks, list)

    def test_tilde_fenced_block_extracted(self) -> None:
        """Tilde-fenced code blocks (~~~) should also be extracted."""
        text = "Before.\n\n~~~python\nx = obj.method()\n~~~\n\nAfter."
        cleaned, blocks = extract_code_blocks(text)
        assert len(blocks) == 1
        assert "obj.method" in blocks[0]
        assert "obj.method" not in cleaned


# ── Edge case: short sentences ───────────────────────────────────────


class TestShortSentenceEdgeCases:
    """Test edge cases for very short or unusual sentences."""

    def test_only_heading(self) -> None:
        """Text that is only a heading should return it if it meets min_length."""
        result = split_into_sentences("# API Reference", min_length=0)
        assert len(result) >= 1
        assert any("API Reference" in s for s in result)

    def test_multiple_heading_levels(self) -> None:
        """Multiple heading levels should each appear in the output."""
        text = "# Main Title\n\n## Section One\n\n### Subsection A\n\nContent here."
        result = split_into_sentences(text, min_length=0)
        assert any("Main Title" in s for s in result)
        assert any("Section One" in s for s in result)
        assert any("Content here" in s for s in result)

    def test_consecutive_headings(self) -> None:
        """Consecutive headings without prose should all be preserved."""
        text = "# Title\n\n## Overview\n\n## Features"
        result = split_into_sentences(text, min_length=0)
        assert len(result) >= 2

    def test_short_inline_code_reference(self) -> None:
        """Sentences with inline backtick code should not be corrupted."""
        text = "`RemoteGraph` is an interface. It allows you to interact."
        result = split_into_sentences(text, min_length=0)
        assert any("`RemoteGraph`" in s for s in result)

    def test_dots_in_inline_code(self) -> None:
        """Dots inside inline backtick code should not cause splits."""
        text = "Use `client.search()` to query. Then process the results."
        result = split_into_sentences(text, min_length=0)
        # "client.search()" should stay within its sentence
        code_entries = [s for s in result if "client.search()" in s]
        assert len(code_entries) == 1

    def test_single_word_not_included_at_default_min(self) -> None:
        """A single short word by itself should be filtered by default min_length."""
        text = "Yes. This is a complete sentence that should remain."
        result = split_into_sentences(text)
        # "Yes." is 4 chars, should be filtered at min_length=10
        assert all(len(s) >= 10 for s in result)

    def test_unicode_content(self) -> None:
        """Unicode characters should be handled correctly."""
        text = "LangGraph unterstützt Agenten. Das ist sehr nützlich."
        result = split_into_sentences(text)
        assert len(result) >= 1
        assert any("unterstützt" in s for s in result)

    def test_very_long_single_line(self) -> None:
        """A very long single sentence should be returned as one entry."""
        long_sentence = "This is a " + "very " * 200 + "long sentence."
        result = split_into_sentences(long_sentence)
        assert len(result) == 1
        assert len(result[0]) > 1000


# ── Edge case: code blocks ───────────────────────────────────────────


class TestCodeBlockEdgeCases:
    """Test edge cases for fenced code block handling."""

    def test_tilde_fenced_block_preserved(self) -> None:
        """Tilde-fenced code blocks should be preserved as single units."""
        text = "Example:\n\n~~~python\nresult = obj.value\nprint(result)\n~~~\n\nDone."
        result = split_into_sentences(text, min_length=0)
        code_entries = [s for s in result if "obj.value" in s]
        assert len(code_entries) == 1

    def test_code_block_at_start_of_text(self) -> None:
        """A code block at the very start should still be preserved."""
        text = "```python\nimport langgraph\n```\n\nThis is the introduction."
        result = split_into_sentences(text, min_length=0)
        code_entries = [s for s in result if "import langgraph" in s]
        assert len(code_entries) == 1

    def test_code_block_at_end_of_text(self) -> None:
        """A code block at the very end should still be preserved."""
        text = "Here is the final example:\n\n```python\nresult = graph.compile()\n```"
        result = split_into_sentences(text, min_length=0)
        code_entries = [s for s in result if "graph.compile" in s]
        assert len(code_entries) == 1

    def test_empty_code_block(self) -> None:
        """An empty code block should not cause errors."""
        text = "Before.\n\n```python\n\n```\n\nAfter."
        result = split_into_sentences(text, min_length=0)
        # Should not crash; prose should still be present
        assert any("Before" in s for s in result)
        assert any("After" in s for s in result)

    def test_text_is_only_code_block(self) -> None:
        """Text that is entirely a code block should return at least one entry."""
        text = "```python\nfrom langgraph.graph import StateGraph\ngraph = StateGraph()\n```"
        result = split_into_sentences(text, min_length=0)
        assert len(result) >= 1
        assert any("StateGraph" in s for s in result)

    def test_code_block_with_many_dots(self) -> None:
        """Code block with chained method calls should be one unit."""
        text = (
            "Chain example:\n\n"
            "```python\n"
            "result = (\n"
            "    client.get(url)\n"
            "    .json()\n"
            "    .data\n"
            "    .items()\n"
            ")\n"
            "```"
        )
        result = split_into_sentences(text, min_length=0)
        # All chain calls should be in the same entry
        chain_entries = [s for s in result if ".json()" in s and ".items()" in s]
        assert len(chain_entries) == 1

    def test_adjacent_code_blocks(self) -> None:
        """Two code blocks separated by minimal text should both be preserved."""
        text = "```python\na = 1\n```\n\n```python\nb = 2\n```"
        result = split_into_sentences(text, min_length=0)
        a_entries = [s for s in result if "a = 1" in s]
        b_entries = [s for s in result if "b = 2" in s]
        assert len(a_entries) == 1
        assert len(b_entries) == 1


# ── Edge case: bullet points and lists ───────────────────────────────


class TestBulletPointEdgeCases:
    """Test edge cases for bullet points and list formatting."""

    def test_numbered_list(self) -> None:
        """Numbered list items should be treated as individual sentences."""
        text = (
            "Steps to follow:\n"
            "1. Install the package.\n"
            "2. Configure the settings.\n"
            "3. Run the application."
        )
        result = split_into_sentences(text, min_length=0)
        assert len(result) >= 3

    def test_star_bullets(self) -> None:
        """Star-style bullet points should be handled."""
        text = "Features:\n* Fast vector search.\n* Real-time streaming.\n* Citation support."
        result = split_into_sentences(text, min_length=0)
        assert len(result) >= 3

    def test_bullets_without_trailing_period(self) -> None:
        """Bullet points without periods should still be kept if long enough."""
        text = "Requirements:\n- Python 3.11 or later\n- Docker installed\n- A valid API key"
        result = split_into_sentences(text, min_length=0)
        assert len(result) >= 2

    def test_nested_bullets(self) -> None:
        """Nested bullets should not crash the splitter."""
        text = "Topics:\n- Main topic one.\n  - Subtopic A.\n  - Subtopic B.\n- Main topic two."
        result = split_into_sentences(text, min_length=0)
        assert len(result) >= 2

    def test_bullets_with_inline_code(self) -> None:
        """Bullet points containing inline code should preserve it."""
        text = (
            "Parameters:\n"
            "- `name`: the graph name.\n"
            "- `api_key`: a valid API key.\n"
            "- `url`: the deployment URL."
        )
        result = split_into_sentences(text, min_length=0)
        assert any("`name`" in s for s in result)

    def test_mixed_bullets_and_prose(self) -> None:
        """Mix of prose paragraphs and bullet lists should both be split."""
        text = (
            "LangGraph supports multiple features.\n\n"
            "Key features include:\n"
            "- State management.\n"
            "- Mode routing.\n\n"
            "These features enable powerful workflows."
        )
        result = split_into_sentences(text, min_length=0)
        assert any("multiple features" in s for s in result)
        assert any("State management" in s for s in result)
        assert any("powerful workflows" in s for s in result)


# ── Edge case: markdown formatting ───────────────────────────────────


class TestMarkdownEdgeCases:
    """Test edge cases for various markdown formatting."""

    def test_blockquote(self) -> None:
        """Blockquoted text should be preserved."""
        text = "> This is a blockquote sentence. It has two parts."
        result = split_into_sentences(text, min_length=0)
        assert any("blockquote" in s for s in result)

    def test_admonition_block(self) -> None:
        """Admonition markers from mkdocs should not corrupt output."""
        text = (
            '!!! info "Prerequisites"\n\n'
            "    - LangGraph Platform\n"
            "    - LangGraph Server\n\n"
            "This is regular text after the admonition."
        )
        result = split_into_sentences(text, min_length=0)
        assert any("regular text" in s for s in result)

    def test_horizontal_rule_not_sentence(self) -> None:
        """Horizontal rules (---) should be filtered out by min_length."""
        text = "First section.\n\n---\n\nSecond section."
        result = split_into_sentences(text)
        # "---" is 3 chars, filtered at default min_length=10
        assert all(s != "---" for s in result)

    def test_bold_and_italic_preserved(self) -> None:
        """Bold and italic markdown should be preserved in output."""
        text = "This is **bold** text. This is *italic* text."
        result = split_into_sentences(text, min_length=0)
        assert any("**bold**" in s for s in result)
        assert any("*italic*" in s for s in result)

    def test_link_in_text(self) -> None:
        """Markdown links should be preserved intact."""
        text = (
            "[LangGraph Docs](https://langchain-ai.github.io/langgraph) "
            "provides full documentation. See also the API reference."
        )
        result = split_into_sentences(text, min_length=0)
        assert any("langchain-ai.github.io" in s for s in result)


# ── Real document format tests ───────────────────────────────────────


class TestRealDocumentFormats:
    """Test with samples from actual llms.txt document formats."""

    def test_llms_txt_sample(self) -> None:
        """llms.txt format: heading + bullet list entries with URLs."""
        result = split_into_sentences(LLMS_TXT_SAMPLE, min_length=0)
        # Should have at least the heading and the two bullet entries
        assert len(result) >= 2
        assert any("Guides" in s for s in result)
        assert any("LangGraph Documentation" in s for s in result)

    def test_llms_full_txt_sample(self) -> None:
        """llms-full.txt format: headings, prose, admonitions, code blocks."""
        result = split_into_sentences(LLMS_FULL_TXT_SAMPLE, min_length=0)
        # Should have multiple sentences
        assert len(result) >= 3
        # Heading preserved
        assert any("RemoteGraph" in s for s in result)
        # Code block preserved as a unit
        code_entries = [s for s in result if "from langgraph" in s]
        assert len(code_entries) >= 1
        # Code block should also contain other lines from the same block
        assert any("from langgraph" in s and "RemoteGraph(" in s for s in result)

    def test_llms_full_txt_code_block_not_split(self) -> None:
        """Code block in real document should not be split on dots."""
        result = split_into_sentences(LLMS_FULL_TXT_SAMPLE, min_length=0)
        # The code block contains RemoteGraph(graph_name, url=url)
        # This should be in the same entry as "import RemoteGraph"
        for s in result:
            if "import RemoteGraph" in s or "from langgraph" in s:
                assert "RemoteGraph(" in s, f"Code block was split: {s!r}"

    def test_llms_full_txt_prose_split(self) -> None:
        """Prose sentences in real document should be properly split."""
        result = split_into_sentences(LLMS_FULL_TXT_SAMPLE, min_length=0)
        # "RemoteGraph is an interface..." and "This guide shows you..."
        # should be separate sentences
        interface_entries = [s for s in result if "is an interface" in s]
        guide_entries = [s for s in result if "This guide shows" in s]
        assert len(interface_entries) >= 1
        assert len(guide_entries) >= 1


# ── Document format: YAML front matter ──────────────────────────────


YAML_FRONTMATTER_DOC = (
    "---\n"
    "path: concepts/stategraph.md\n"
    "---\n\n"
    "# StateGraph\n\n"
    "StateGraph is the core abstraction in LangGraph. "
    "It allows you to define a directed graph of nodes and edges. "
    "Each node represents a computation step.\n\n"
    "## Creating a Graph\n\n"
    "To create a graph, import `StateGraph` from `langgraph.graph`. "
    "Then define your state type and add nodes.\n\n"
    "```python\n"
    "from langgraph.graph import StateGraph\n"
    "graph = StateGraph(MyState)\n"
    "```"
)


class TestYamlFrontmatterFormat:
    """Test splitting documents with YAML front matter headers."""

    def test_frontmatter_doc_does_not_crash(self) -> None:
        """Documents with YAML front matter should not cause errors."""
        result = split_into_sentences(YAML_FRONTMATTER_DOC, min_length=0)
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_frontmatter_heading_preserved(self) -> None:
        """Heading after front matter should be preserved."""
        result = split_into_sentences(YAML_FRONTMATTER_DOC, min_length=0)
        assert any("StateGraph" in s for s in result)

    def test_frontmatter_prose_split(self) -> None:
        """Prose after front matter should be split into sentences."""
        result = split_into_sentences(YAML_FRONTMATTER_DOC, min_length=0)
        assert any("core abstraction" in s for s in result)
        assert any("directed graph" in s for s in result)

    def test_frontmatter_code_block_intact(self) -> None:
        """Code block after front matter should be a single unit."""
        result = split_into_sentences(YAML_FRONTMATTER_DOC, min_length=0)
        code_entries = [s for s in result if "StateGraph(MyState)" in s]
        assert len(code_entries) == 1

    def test_frontmatter_delimiters_filtered(self) -> None:
        """The --- delimiters should be filtered out by min_length."""
        result = split_into_sentences(YAML_FRONTMATTER_DOC)
        assert all(s.strip() != "---" for s in result)


# ── Document format: API reference ──────────────────────────────────


API_REFERENCE_DOC = (
    "# qdrant_client.QdrantClient\n\n"
    "```python\n"
    "class QdrantClient(\n"
    "    location: str | None = None,\n"
    "    url: str | None = None,\n"
    "    port: int = 6333,\n"
    "    grpc_port: int = 6334,\n"
    ")\n"
    "```\n\n"
    "Main client for interfacing with Qdrant. "
    "Provides methods for collection management and point operations.\n\n"
    "## Methods\n\n"
    "### search\n\n"
    "```python\n"
    "def search(\n"
    "    collection_name: str,\n"
    "    query_vector: list[float],\n"
    "    limit: int = 10,\n"
    ") -> list[ScoredPoint]\n"
    "```\n\n"
    "Search for the closest vectors. "
    "Returns a list of `ScoredPoint` objects with payload and score. "
    "The score represents the distance metric value.\n\n"
    "### upsert\n\n"
    "```python\n"
    "def upsert(\n"
    "    collection_name: str,\n"
    "    points: list[PointStruct],\n"
    ") -> UpdateResult\n"
    "```\n\n"
    "Insert or update points in a collection. "
    "If a point with the same ID already exists, it will be overwritten."
)


class TestApiReferenceFormat:
    """Test splitting API reference documentation."""

    def test_api_ref_multiple_code_blocks(self) -> None:
        """API reference with multiple code blocks should preserve each."""
        result = split_into_sentences(API_REFERENCE_DOC, min_length=0)
        class_entries = [s for s in result if "QdrantClient(" in s]
        search_entries = [s for s in result if "def search(" in s]
        upsert_entries = [s for s in result if "def upsert(" in s]
        assert len(class_entries) >= 1
        assert len(search_entries) >= 1
        assert len(upsert_entries) >= 1

    def test_api_ref_method_headings_preserved(self) -> None:
        """Method heading levels (###) should be preserved."""
        result = split_into_sentences(API_REFERENCE_DOC, min_length=0)
        assert any("search" in s for s in result)
        assert any("upsert" in s for s in result)

    def test_api_ref_description_sentences_split(self) -> None:
        """Description paragraphs should be properly sentence-split."""
        result = split_into_sentences(API_REFERENCE_DOC, min_length=0)
        assert any("closest vectors" in s for s in result)
        assert any("ScoredPoint" in s for s in result)

    def test_api_ref_code_block_parameters_not_split(self) -> None:
        """Parameters inside code blocks should not be split into sentences."""
        result = split_into_sentences(API_REFERENCE_DOC, min_length=0)
        # collection_name and query_vector should be in the same entry
        for s in result:
            if "def search(" in s:
                assert "collection_name" in s
                assert "query_vector" in s
                break
        else:
            raise AssertionError("search code block not found")

    def test_api_ref_inline_code_in_prose(self) -> None:
        """Inline code references like `ScoredPoint` should be preserved."""
        result = split_into_sentences(API_REFERENCE_DOC, min_length=0)
        scored_entries = [s for s in result if "`ScoredPoint`" in s]
        assert len(scored_entries) >= 1


# ── Document format: tutorial with numbered steps ───────────────────


TUTORIAL_DOC = (
    "# Getting Started with LangGraph\n\n"
    "This tutorial walks you through building your first agent. "
    "By the end, you will have a working conversational agent.\n\n"
    "## Prerequisites\n\n"
    "Before you begin, make sure you have:\n\n"
    "- Python 3.11 or later installed\n"
    "- A Google Gemini API key\n"
    "- Docker and Docker Compose installed\n\n"
    "## Step 1: Install Dependencies\n\n"
    "First, install the required packages using pip:\n\n"
    "```bash\n"
    "pip install langgraph langchain-google-genai\n"
    "```\n\n"
    "This installs LangGraph and the Google Gemini integration. "
    'You can verify the installation by running `python -c "import langgraph"`.\n\n'
    "## Step 2: Define State\n\n"
    "LangGraph uses a TypedDict to define the state schema. "
    "All nodes in the graph share this state.\n\n"
    "```python\n"
    "from typing import TypedDict\n\n"
    "class AgentState(TypedDict):\n"
    "    messages: list[dict]\n"
    "    answer: str\n"
    "```\n\n"
    "## Step 3: Build the Graph\n\n"
    "Now create the StateGraph and add your nodes:\n\n"
    "```python\n"
    "from langgraph.graph import StateGraph, END\n\n"
    "graph = StateGraph(AgentState)\n"
    'graph.add_node("generate", generate_node)\n'
    'graph.set_entry_point("generate")\n'
    'graph.add_edge("generate", END)\n'
    "app = graph.compile()\n"
    "```\n\n"
    "That's it! You now have a working LangGraph agent."
)


class TestTutorialFormat:
    """Test splitting tutorial-style documents with steps."""

    def test_tutorial_heading_count(self) -> None:
        """Tutorial headings (## Step N) should each be a separate entry."""
        result = split_into_sentences(TUTORIAL_DOC, min_length=0)
        step_headings = [s for s in result if s.startswith("## Step")]
        assert len(step_headings) == 3

    def test_tutorial_prerequisites_as_bullets(self) -> None:
        """Prerequisite bullet points should be individual entries."""
        result = split_into_sentences(TUTORIAL_DOC, min_length=0)
        assert any("Python 3.11" in s for s in result)
        assert any("Gemini API key" in s for s in result)
        assert any("Docker" in s for s in result)

    def test_tutorial_code_blocks_count(self) -> None:
        """Tutorial should have 3 code blocks, each preserved as one unit."""
        result = split_into_sentences(TUTORIAL_DOC, min_length=0)
        pip_entries = [s for s in result if "pip install" in s]
        typedef_entries = [s for s in result if "class AgentState" in s]
        graph_entries = [s for s in result if "graph.compile()" in s]
        assert len(pip_entries) == 1
        assert len(typedef_entries) == 1
        assert len(graph_entries) == 1

    def test_tutorial_prose_split_correctly(self) -> None:
        """Multi-sentence prose paragraphs should be split."""
        result = split_into_sentences(TUTORIAL_DOC, min_length=0)
        # "This tutorial walks you..." and "By the end..." are separate sentences
        assert any("tutorial walks" in s for s in result)
        assert any("By the end" in s for s in result)

    def test_tutorial_inline_code_preserved(self) -> None:
        """Inline code in prose should not be corrupted."""
        result = split_into_sentences(TUTORIAL_DOC, min_length=0)
        assert any('`python -c "import langgraph"`' in s for s in result)

    def test_tutorial_total_entries_reasonable(self) -> None:
        """Total sentence count should be reasonable for a document this size."""
        result = split_into_sentences(TUTORIAL_DOC, min_length=0)
        # Should be between 15 and 40 entries (headings + bullets + prose + code)
        assert 15 <= len(result) <= 40, f"Got {len(result)} entries"


# ── Document format: dense prose (concepts) ─────────────────────────


CONCEPTS_DOC = (
    "# Understanding Sentence Window RAG\n\n"
    "Sentence Window RAG is an advanced retrieval strategy that improves "
    "upon traditional chunking approaches. Instead of splitting documents "
    "into fixed-size chunks, it uses natural sentence boundaries. This "
    "produces more precise embeddings because each embedded unit is a "
    "complete thought.\n\n"
    "The key insight is the separation of what you embed from what you "
    "retrieve. You embed individual sentences for precise matching. "
    "However, you return an expanded window of surrounding context to "
    "the language model. This window typically includes 2 sentences "
    "before and 3 sentences after the matched sentence.\n\n"
    "Traditional chunking has several problems. First, chunk boundaries "
    "often cut through the middle of a thought. Second, large chunks "
    "dilute the embedding signal. Third, fixed-size chunks ignore "
    "document structure entirely. Sentence Window RAG solves all three "
    "by respecting natural language boundaries.\n\n"
    "Consider a query about StateGraph. With traditional chunking, the "
    "best match might be a 500-token chunk that mentions StateGraph "
    "once among many unrelated topics. With Sentence Window RAG, the "
    "best match is the exact sentence that describes StateGraph, and "
    "the returned context includes the surrounding explanation."
)


class TestDenseProseFormat:
    """Test splitting dense conceptual prose with multiple paragraphs."""

    def test_dense_prose_sentence_count(self) -> None:
        """Dense prose should produce many sentences."""
        result = split_into_sentences(CONCEPTS_DOC, min_length=0)
        # 4 paragraphs with ~3-5 sentences each + 1 heading = ~15-20+
        assert len(result) >= 14

    def test_dense_prose_no_merged_paragraphs(self) -> None:
        """Sentences from different paragraphs should not be merged."""
        result = split_into_sentences(CONCEPTS_DOC, min_length=0)
        # No single entry should contain text from two different paragraphs
        for s in result:
            assert not ("complete thought" in s and "key insight" in s), f"Paragraphs merged: {s!r}"

    def test_dense_prose_each_sentence_standalone(self) -> None:
        """Each result entry should be a single sentence or heading."""
        result = split_into_sentences(CONCEPTS_DOC, min_length=0)
        for s in result:
            if s.startswith("#"):
                continue  # Headings are fine
            # A sentence shouldn't have more than ~2 period-terminated clauses
            # (abbreviations like "e.g." can cause false positives, so be lenient)
            period_count = s.count(". ")
            assert period_count <= 2, f"Possible merged sentences: {s!r}"

    def test_dense_prose_heading_first(self) -> None:
        """The heading should appear as the first entry."""
        result = split_into_sentences(CONCEPTS_DOC, min_length=0)
        assert result[0].startswith("# Understanding")

    def test_dense_prose_specific_sentences(self) -> None:
        """Specific sentences should appear individually in the output."""
        result = split_into_sentences(CONCEPTS_DOC, min_length=0)
        assert any("separation of what you embed" in s for s in result)
        assert any("embed individual sentences" in s for s in result)
        assert any("Traditional chunking has several problems" in s for s in result)


# ── Document format: table-heavy markdown ───────────────────────────


TABLE_DOC = (
    "# Configuration Reference\n\n"
    "The following settings control the behavior of the agent.\n\n"
    "| Setting | Default | Description |\n"
    "|---------|---------|-------------|\n"
    "| AGENT_MODE | offline | Controls web access |\n"
    "| QDRANT_URL | http://qdrant:6333 | Vector DB endpoint |\n"
    "| EMBEDDING_MODEL | text-embedding-004 | Gemini model name |\n\n"
    "All settings can be overridden via environment variables. "
    "See the `.env.example` file for a complete list.\n\n"
    "## Embedding Models\n\n"
    "We support the following embedding models:\n\n"
    "| Model | Dimensions | Provider |\n"
    "|-------|-----------|----------|\n"
    "| text-embedding-004 | 768 | Google Gemini |\n"
    "| all-MiniLM-L6-v2 | 384 | HuggingFace |\n\n"
    "Choose the model that best fits your latency requirements."
)


class TestTableFormat:
    """Test splitting documents containing markdown tables."""

    def test_table_doc_does_not_crash(self) -> None:
        """Documents with tables should not cause errors."""
        result = split_into_sentences(TABLE_DOC, min_length=0)
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_table_heading_preserved(self) -> None:
        """Headings around tables should be preserved."""
        result = split_into_sentences(TABLE_DOC, min_length=0)
        assert any("Configuration Reference" in s for s in result)
        assert any("Embedding Models" in s for s in result)

    def test_table_prose_around_table_split(self) -> None:
        """Prose before and after tables should be split normally."""
        result = split_into_sentences(TABLE_DOC, min_length=0)
        assert any("behavior of the agent" in s for s in result)
        assert any("environment variables" in s for s in result)
        assert any("latency requirements" in s for s in result)

    def test_table_rows_present(self) -> None:
        """Table rows should appear in the output (as prose lines)."""
        result = split_into_sentences(TABLE_DOC, min_length=0)
        # At least some table content should be captured
        all_text = " ".join(result)
        assert "AGENT_MODE" in all_text or "offline" in all_text


# ── Document format: mixed multi-section ────────────────────────────


MULTI_SECTION_DOC = (
    "---\n"
    "how-tos/remote-graph.md\n"
    "---\n\n"
    "# How to Use RemoteGraph\n\n"
    "`RemoteGraph` lets you interact with remote deployments. "
    "It wraps a LangGraph API endpoint.\n\n"
    "## Setup\n\n"
    "Install the SDK:\n\n"
    "```bash\n"
    "pip install langgraph-sdk\n"
    "```\n\n"
    "## Usage\n\n"
    "Create a `RemoteGraph` instance:\n\n"
    "```python\n"
    "from langgraph.pregel.remote import RemoteGraph\n\n"
    'graph = RemoteGraph("agent", url="http://localhost:8000")\n'
    'result = await graph.ainvoke({"messages": [{"role": "user", "content": "hello"}]})\n'
    "```\n\n"
    "The `ainvoke` method sends a request to the remote server. "
    "It returns the final state of the graph execution.\n\n"
    "## Error Handling\n\n"
    "If the remote server is unreachable, a `ConnectionError` is raised. "
    "Always wrap remote calls in try/except blocks:\n\n"
    "```python\n"
    "try:\n"
    "    result = await graph.ainvoke(state)\n"
    "except ConnectionError as e:\n"
    '    logger.error(f"Remote call failed: {e}")\n'
    "```\n\n"
    '!!! warning "Timeouts"\n\n'
    "    Remote calls default to a 60-second timeout.\n"
    "    Configure via `timeout` parameter.\n\n"
    "For more details, see the [API Reference](https://docs.example.com)."
)


class TestMultiSectionFormat:
    """Test splitting a realistic multi-section document."""

    def test_multi_section_all_headings(self) -> None:
        """All section headings should appear in output."""
        result = split_into_sentences(MULTI_SECTION_DOC, min_length=0)
        assert any("How to Use RemoteGraph" in s for s in result)
        assert any("Setup" in s for s in result)
        assert any("Usage" in s for s in result)
        assert any("Error Handling" in s for s in result)

    def test_multi_section_code_blocks_intact(self) -> None:
        """All code blocks should be preserved as single units."""
        result = split_into_sentences(MULTI_SECTION_DOC, min_length=0)
        pip_entries = [s for s in result if "pip install langgraph-sdk" in s]
        remote_entries = [s for s in result if "RemoteGraph(" in s and "ainvoke" in s]
        except_entries = [s for s in result if "except ConnectionError" in s]
        assert len(pip_entries) == 1
        assert len(remote_entries) == 1
        assert len(except_entries) == 1

    def test_multi_section_prose_sentences(self) -> None:
        """Prose paragraphs should be properly split."""
        result = split_into_sentences(MULTI_SECTION_DOC, min_length=0)
        assert any("interact with remote" in s for s in result)
        assert any("sends a request" in s for s in result)
        assert any("ConnectionError" in s and "unreachable" in s for s in result)

    def test_multi_section_admonition_present(self) -> None:
        """Admonition content should be captured."""
        result = split_into_sentences(MULTI_SECTION_DOC, min_length=0)
        all_text = " ".join(result)
        assert "timeout" in all_text.lower()

    def test_multi_section_link_preserved(self) -> None:
        """Markdown link at the end should be preserved."""
        result = split_into_sentences(MULTI_SECTION_DOC, min_length=0)
        assert any("API Reference" in s for s in result)

    def test_multi_section_frontmatter_filtered(self) -> None:
        """YAML front matter --- lines should be filtered by min_length."""
        result = split_into_sentences(MULTI_SECTION_DOC)
        assert all(s.strip() != "---" for s in result)

    def test_multi_section_order_preserved(self) -> None:
        """Content should appear in document order."""
        result = split_into_sentences(MULTI_SECTION_DOC, min_length=0)
        # Find positions of key elements
        setup_idx = next(i for i, s in enumerate(result) if "Setup" in s and s.startswith("#"))
        usage_idx = next(i for i, s in enumerate(result) if "Usage" in s and s.startswith("#"))
        error_idx = next(i for i, s in enumerate(result) if "Error Handling" in s)
        assert setup_idx < usage_idx < error_idx


# ── Document format: llms.txt URL-heavy listing ─────────────────────


LLMS_TXT_LARGE_SAMPLE = (
    "# LangGraph\n\n"
    "> LangGraph is a library for building stateful, multi-actor "
    "applications with LLMs.\n\n"
    "## Guides\n\n"
    "- [Quick Start](https://langchain-ai.github.io/langgraph/agents/): "
    "Build your first agent with LangGraph.\n"
    "- [Concepts](https://langchain-ai.github.io/langgraph/concepts/): "
    "Core concepts including StateGraph, nodes, and edges.\n"
    "- [How-to Guides](https://langchain-ai.github.io/langgraph/how-tos/): "
    "Practical guides for common tasks.\n"
    "- [API Reference](https://langchain-ai.github.io/langgraph/reference/): "
    "Complete API documentation.\n\n"
    "## Tutorials\n\n"
    "- [Chat Agent](https://langchain-ai.github.io/langgraph/tutorials/chat/): "
    "Build a conversational chat agent.\n"
    "- [RAG Agent](https://langchain-ai.github.io/langgraph/tutorials/rag/): "
    "Build a retrieval-augmented generation agent.\n"
    "- [Multi-Agent](https://langchain-ai.github.io/langgraph/tutorials/multi/): "
    "Build a multi-agent collaboration system."
)


class TestLlmsTxtLargeFormat:
    """Test splitting an llms.txt style document with many URL entries."""

    def test_llms_txt_heading_preserved(self) -> None:
        """Top-level and section headings should be preserved."""
        result = split_into_sentences(LLMS_TXT_LARGE_SAMPLE, min_length=0)
        assert any(s.strip() == "# LangGraph" for s in result)
        assert any("Guides" in s for s in result)
        assert any("Tutorials" in s for s in result)

    def test_llms_txt_blockquote_preserved(self) -> None:
        """The blockquote description should be captured."""
        result = split_into_sentences(LLMS_TXT_LARGE_SAMPLE, min_length=0)
        assert any("stateful, multi-actor" in s for s in result)

    def test_llms_txt_bullet_entries_separate(self) -> None:
        """Each bullet entry should be an individual sentence."""
        result = split_into_sentences(LLMS_TXT_LARGE_SAMPLE, min_length=0)
        assert any("Quick Start" in s for s in result)
        assert any("API Reference" in s for s in result)
        assert any("Chat Agent" in s for s in result)
        assert any("Multi-Agent" in s for s in result)

    def test_llms_txt_urls_intact(self) -> None:
        """URLs inside markdown links should not be corrupted."""
        result = split_into_sentences(LLMS_TXT_LARGE_SAMPLE, min_length=0)
        all_text = " ".join(result)
        assert "langchain-ai.github.io/langgraph/agents/" in all_text
        assert "langchain-ai.github.io/langgraph/reference/" in all_text

    def test_llms_txt_no_empty_entries(self) -> None:
        """No empty or whitespace-only entries should be returned."""
        result = split_into_sentences(LLMS_TXT_LARGE_SAMPLE, min_length=0)
        for s in result:
            assert s.strip(), f"Empty entry found: {s!r}"


# ── Document format: version/changelog ──────────────────────────────


CHANGELOG_DOC = (
    "# Changelog\n\n"
    "## v0.2.0 (2024-12-15)\n\n"
    "Major release with breaking changes.\n\n"
    "### Features\n\n"
    "- Added `RemoteGraph` for interacting with deployed graphs.\n"
    "- Support for async streaming via `astream_events`.\n"
    "- New `interrupt` primitive for human-in-the-loop workflows.\n\n"
    "### Breaking Changes\n\n"
    "- Removed deprecated `MessageGraph` class.\n"
    "- Changed `add_node` signature to require `str` name.\n\n"
    "### Bug Fixes\n\n"
    "- Fixed race condition in parallel node execution (Issue #1234).\n"
    "- Fixed memory leak when using `MemorySaver` with large states.\n\n"
    "## v0.1.0 (2024-10-01)\n\n"
    "Initial release of LangGraph.\n\n"
    "- Core `StateGraph` abstraction.\n"
    "- Built-in `MemorySaver` checkpoint system.\n"
    "- Support for conditional edges and routing."
)


class TestChangelogFormat:
    """Test splitting changelog/release notes documents."""

    def test_changelog_version_headings(self) -> None:
        """Version headings should be preserved as entries."""
        result = split_into_sentences(CHANGELOG_DOC, min_length=0)
        assert any("v0.2.0" in s for s in result)
        assert any("v0.1.0" in s for s in result)

    def test_changelog_category_headings(self) -> None:
        """Category headings (Features, Bug Fixes) should be preserved."""
        result = split_into_sentences(CHANGELOG_DOC, min_length=0)
        assert any("Features" in s for s in result)
        assert any("Breaking Changes" in s for s in result)
        assert any("Bug Fixes" in s for s in result)

    def test_changelog_bullet_items_separate(self) -> None:
        """Each changelog bullet should be a separate entry."""
        result = split_into_sentences(CHANGELOG_DOC, min_length=0)
        assert any("RemoteGraph" in s for s in result)
        assert any("astream_events" in s for s in result)
        assert any("MessageGraph" in s for s in result)
        assert any("race condition" in s for s in result)

    def test_changelog_issue_reference_preserved(self) -> None:
        """Issue references like (#1234) should be preserved."""
        result = split_into_sentences(CHANGELOG_DOC, min_length=0)
        assert any("#1234" in s for s in result)

    def test_changelog_version_numbers_not_split(self) -> None:
        """Version numbers like v0.2.0 should not cause sentence splits."""
        result = split_into_sentences(CHANGELOG_DOC, min_length=0)
        # v0.2.0 should stay in its heading, not be split on dots
        version_entries = [s for s in result if "v0.2.0" in s]
        assert len(version_entries) >= 1
        # The full heading should be intact
        assert any("v0.2.0 (2024-12-15)" in s for s in result)
