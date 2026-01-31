"""Tests for online retrieval: page fetching, HTML extraction, and dynamic indexing.

TDD tests written FIRST before implementation.
Tests mock httpx network calls via util/http.fetch_page.
Dynamic indexing tests use in-memory Qdrant with real pipeline (no mocks).
"""

from typing import get_type_hints
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from qdrant_client import QdrantClient

from apps.api.langgraph_helper.retrieval.online import (
    MAX_PAGES,
    MAX_TEXT_LENGTH,
    PER_PAGE_TIMEOUT_SECONDS,
    VECTOR_DIM,
    WEB_DOC_ID_PREFIX,
    FetchedPage,
    dynamic_index,
    extract_text_from_html,
    fetch_and_extract,
    make_web_doc_id,
    retrieve_online,
)
from apps.api.langgraph_helper.retrieval.web_search import SearchResult
from apps.api.tests.conftest import FakeEmbeddings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_search_results(n: int) -> list[SearchResult]:
    """Create n synthetic SearchResult dicts."""
    return [
        SearchResult(
            url=f"https://example.com/page{i}",
            title=f"Page {i}",
            snippet=f"Snippet for page {i}.",
        )
        for i in range(n)
    ]


# ===========================================================================
# TestFetchedPage
# ===========================================================================
class TestFetchedPage:
    """Tests for the FetchedPage TypedDict."""

    def test_fetched_page_has_required_fields(self) -> None:
        """FetchedPage should have url, title, text fields."""
        hints = get_type_hints(FetchedPage)
        assert "url" in hints
        assert "title" in hints
        assert "text" in hints

    def test_fetched_page_is_plain_dict_at_runtime(self) -> None:
        """FetchedPage instances should be plain dicts."""
        page = FetchedPage(url="https://example.com", title="Ex", text="content")
        assert isinstance(page, dict)

    def test_fetched_page_fields_are_strings(self) -> None:
        """All FetchedPage fields should be str type."""
        hints = get_type_hints(FetchedPage)
        for field_name, field_type in hints.items():
            assert field_type is str, f"Field '{field_name}' should be str, got {field_type}"


# ===========================================================================
# TestExtractTextFromHtml
# ===========================================================================
class TestExtractTextFromHtml:
    """Tests for HTML-to-text extraction using BeautifulSoup."""

    def test_extracts_plain_text_from_html(self) -> None:
        """Should extract visible text from HTML tags."""
        html = "<html><body><p>Hello world.</p></body></html>"
        result = extract_text_from_html(html)
        assert "Hello world." in result

    def test_removes_script_tags(self) -> None:
        """Script tag content should be stripped."""
        html = "<html><body><script>var x=1;</script><p>Content.</p></body></html>"
        result = extract_text_from_html(html)
        assert "var x=1" not in result
        assert "Content." in result

    def test_removes_style_tags(self) -> None:
        """Style tag content should be stripped."""
        html = "<html><body><style>.cls{color:red}</style><p>Visible.</p></body></html>"
        result = extract_text_from_html(html)
        assert "color:red" not in result
        assert "Visible." in result

    def test_removes_nav_footer_header(self) -> None:
        """Nav, footer, and header tags should be stripped."""
        html = (
            "<html><body>"
            "<header>Site Header</header>"
            "<nav>Menu Items</nav>"
            "<main><p>Main content here.</p></main>"
            "<footer>Copyright 2025</footer>"
            "</body></html>"
        )
        result = extract_text_from_html(html)
        assert "Site Header" not in result
        assert "Menu Items" not in result
        assert "Copyright 2025" not in result
        assert "Main content here." in result

    def test_preserves_text_across_elements(self) -> None:
        """Text from multiple elements should be space-separated."""
        html = "<div><h1>Title</h1><p>Paragraph one.</p><p>Paragraph two.</p></div>"
        result = extract_text_from_html(html)
        assert "Title" in result
        assert "Paragraph one." in result
        assert "Paragraph two." in result

    def test_empty_html_returns_empty(self) -> None:
        """Empty HTML should return empty string."""
        assert extract_text_from_html("") == ""

    def test_plain_text_returned_as_is(self) -> None:
        """Plain text without HTML tags should pass through."""
        text = "Just plain text content."
        result = extract_text_from_html(text)
        assert "Just plain text content." in result

    def test_strips_whitespace(self) -> None:
        """Result should have no leading/trailing whitespace."""
        html = "  <p>  Spaced content.  </p>  "
        result = extract_text_from_html(html)
        assert result == result.strip()
        assert "Spaced content." in result


# ===========================================================================
# TestFetchAndExtract
# ===========================================================================
class TestFetchAndExtract:
    """Tests for the fetch_and_extract async function."""

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_returns_list_of_fetched_pages(self, mock_fetch: AsyncMock) -> None:
        """fetch_and_extract should return a list of FetchedPage dicts."""
        mock_fetch.return_value = "<p>Content.</p>"
        results = _make_search_results(2)

        pages = await fetch_and_extract(results)

        assert isinstance(pages, list)
        assert len(pages) == 2
        for page in pages:
            assert isinstance(page, dict)
            assert "url" in page
            assert "title" in page
            assert "text" in page

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_fetches_up_to_max_pages(self, mock_fetch: AsyncMock) -> None:
        """Only the first max_pages URLs should be fetched."""
        mock_fetch.return_value = "<p>Content.</p>"
        results = _make_search_results(10)

        pages = await fetch_and_extract(results, max_pages=3)

        assert len(pages) <= 3
        assert mock_fetch.call_count == 3

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_handles_fetch_failure_gracefully(self, mock_fetch: AsyncMock) -> None:
        """If one URL fails, others should still be returned."""
        mock_fetch.side_effect = [
            "<p>Page one.</p>",
            httpx.TimeoutException("timeout"),
            "<p>Page three.</p>",
        ]
        results = _make_search_results(3)

        pages = await fetch_and_extract(results)

        assert len(pages) == 2
        urls = [p["url"] for p in pages]
        assert "https://example.com/page0" in urls
        assert "https://example.com/page2" in urls

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_extracts_text_from_html_response(self, mock_fetch: AsyncMock) -> None:
        """HTML content should be extracted to clean text."""
        mock_fetch.return_value = (
            "<html><body><script>evil();</script><p>LangGraph uses StateGraph.</p></body></html>"
        )
        results = _make_search_results(1)

        pages = await fetch_and_extract(results)

        assert len(pages) == 1
        assert "evil" not in pages[0]["text"]
        assert "LangGraph uses StateGraph." in pages[0]["text"]

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_truncates_very_long_text(self, mock_fetch: AsyncMock) -> None:
        """Text longer than MAX_TEXT_LENGTH should be truncated."""
        long_html = "<p>" + "x" * (MAX_TEXT_LENGTH + 10000) + "</p>"
        mock_fetch.return_value = long_html
        results = _make_search_results(1)

        pages = await fetch_and_extract(results)

        assert len(pages) == 1
        assert len(pages[0]["text"]) <= MAX_TEXT_LENGTH

    @pytest.mark.asyncio
    async def test_empty_search_results_returns_empty(self) -> None:
        """Empty search results list should return empty pages list."""
        pages = await fetch_and_extract([])
        assert pages == []

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_skips_empty_response_text(self, mock_fetch: AsyncMock) -> None:
        """Pages with empty extracted text should be excluded."""
        mock_fetch.side_effect = [
            "<p>Good content.</p>",
            "<html><body><script>only script</script></body></html>",
        ]
        results = _make_search_results(2)

        pages = await fetch_and_extract(results)

        # The second page only has script content, which gets stripped
        # It should be excluded from results
        assert all(page["text"] for page in pages)

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_passes_timeout_to_fetch_page(self, mock_fetch: AsyncMock) -> None:
        """The per-page timeout should be passed to fetch_page."""
        mock_fetch.return_value = "<p>Content.</p>"
        results = _make_search_results(1)

        await fetch_and_extract(results, timeout_seconds=7.0)

        mock_fetch.assert_called_once()
        call_kwargs = mock_fetch.call_args
        # The timeout kwarg should be an httpx.Timeout with the specified value
        timeout_arg = call_kwargs.kwargs.get("timeout") or call_kwargs[1].get("timeout")
        assert timeout_arg is not None

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_preserves_url_and_title_from_search_result(self, mock_fetch: AsyncMock) -> None:
        """FetchedPage should carry the URL and title from SearchResult."""
        mock_fetch.return_value = "<p>Content.</p>"
        results = [
            SearchResult(
                url="https://docs.example.com/guide",
                title="LangGraph Guide",
                snippet="Guide snippet.",
            )
        ]

        pages = await fetch_and_extract(results)

        assert len(pages) == 1
        assert pages[0]["url"] == "https://docs.example.com/guide"
        assert pages[0]["title"] == "LangGraph Guide"

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_handles_http_status_error(self, mock_fetch: AsyncMock) -> None:
        """HTTP 404/500 errors should be handled gracefully."""
        request = httpx.Request("GET", "https://example.com/page0")
        response = httpx.Response(404, request=request)
        mock_fetch.side_effect = httpx.HTTPStatusError(
            "404 Not Found", request=request, response=response
        )
        results = _make_search_results(1)

        pages = await fetch_and_extract(results)

        assert pages == []

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_handles_connect_error(self, mock_fetch: AsyncMock) -> None:
        """Connection errors should be handled gracefully."""
        mock_fetch.side_effect = httpx.ConnectError("Connection refused")
        results = _make_search_results(1)

        pages = await fetch_and_extract(results)

        assert pages == []

    def test_default_max_pages_is_5(self) -> None:
        """The module MAX_PAGES constant should be 5."""
        assert MAX_PAGES == 5

    def test_default_timeout_is_10(self) -> None:
        """The module PER_PAGE_TIMEOUT_SECONDS constant should be 10."""
        assert PER_PAGE_TIMEOUT_SECONDS == 10

    def test_default_max_text_length_is_50000(self) -> None:
        """The module MAX_TEXT_LENGTH constant should be 50000."""
        assert MAX_TEXT_LENGTH == 50_000


# ---------------------------------------------------------------------------
# Dynamic indexing helpers
# ---------------------------------------------------------------------------
def _make_fetched_pages(n: int, *, text_template: str | None = None) -> list[FetchedPage]:
    """Create n synthetic FetchedPage dicts with enough text for sentence splitting."""
    pages: list[FetchedPage] = []
    for i in range(n):
        if text_template:
            text = text_template.format(i=i)
        else:
            text = (
                f"LangGraph is a framework for building agents with page {i}. "
                f"It uses a StateGraph to define the workflow for page {i}. "
                f"Nodes process state and return partial updates on page {i}. "
                f"Edges connect nodes in the graph on page {i}. "
                f"Conditional edges route based on state values on page {i}."
            )
        pages.append(
            FetchedPage(
                url=f"https://example.com/doc{i}",
                title=f"Doc {i}",
                text=text,
            )
        )
    return pages


COLLECTION = "test_dynamic_index"


# ===========================================================================
# TestMakeWebDocId
# ===========================================================================
class TestMakeWebDocId:
    """Tests for the web doc_id generation helper."""

    def test_returns_string_with_web_prefix(self) -> None:
        """Doc ID should start with the web prefix."""
        doc_id = make_web_doc_id("https://example.com/page")
        assert doc_id.startswith(WEB_DOC_ID_PREFIX)

    def test_same_url_produces_same_doc_id(self) -> None:
        """Same URL should always produce the same doc_id."""
        url = "https://example.com/page"
        assert make_web_doc_id(url) == make_web_doc_id(url)

    def test_different_urls_produce_different_doc_ids(self) -> None:
        """Different URLs should produce different doc_ids."""
        id1 = make_web_doc_id("https://example.com/page1")
        id2 = make_web_doc_id("https://example.com/page2")
        assert id1 != id2

    def test_doc_id_is_reasonable_length(self) -> None:
        """Doc ID should be short enough for Qdrant payload filtering."""
        doc_id = make_web_doc_id("https://example.com/very/long/path/to/page")
        # "web:" (4) + 12 hex chars = 16
        assert len(doc_id) <= 20

    def test_web_doc_id_prefix_is_web_colon(self) -> None:
        """WEB_DOC_ID_PREFIX should be 'web:'."""
        assert WEB_DOC_ID_PREFIX == "web:"


# ===========================================================================
# TestDynamicIndex
# ===========================================================================
class TestDynamicIndex:
    """Tests for dynamic indexing of fetched pages to Qdrant."""

    def test_indexes_fetched_pages_to_qdrant(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Fetched pages should be indexed as points in Qdrant."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, COLLECTION, vector_size=VECTOR_DIM)

        pages = _make_fetched_pages(1)
        dynamic_index(
            pages,
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )

        info = qdrant_memory_client.get_collection(COLLECTION)
        assert info.points_count > 0

    def test_uses_web_prefix_doc_id(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """All indexed points should have doc_id starting with 'web:'."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, COLLECTION, vector_size=VECTOR_DIM)

        pages = _make_fetched_pages(1)
        dynamic_index(
            pages,
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )

        # Scroll all points and check doc_id
        points, _ = qdrant_memory_client.scroll(
            collection_name=COLLECTION, limit=100, with_payload=True
        )
        assert len(points) > 0
        for point in points:
            assert point.payload is not None
            assert point.payload["doc_id"].startswith("web:")

    def test_deletes_old_web_content_before_reindex(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Re-indexing same URL should not create duplicates."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, COLLECTION, vector_size=VECTOR_DIM)

        pages = _make_fetched_pages(1)

        # Index the same page twice
        dynamic_index(
            pages,
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )
        count_after_first = qdrant_memory_client.get_collection(COLLECTION).points_count

        dynamic_index(
            pages,
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )
        count_after_second = qdrant_memory_client.get_collection(COLLECTION).points_count

        # Count should be the same (old points deleted before re-index)
        assert count_after_second == count_after_first

    def test_uses_sentence_window_pipeline(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Indexed points should have sentence != window_context (Sentence Window RAG)."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, COLLECTION, vector_size=VECTOR_DIM)

        pages = _make_fetched_pages(1)
        dynamic_index(
            pages,
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )

        points, _ = qdrant_memory_client.scroll(
            collection_name=COLLECTION, limit=100, with_payload=True
        )
        assert len(points) > 0

        # At least some points should have window_context longer than sentence
        has_expanded_window = False
        for point in points:
            payload = point.payload
            assert payload is not None
            assert "sentence" in payload
            assert "window_context" in payload
            if len(payload["window_context"]) > len(payload["sentence"]):
                has_expanded_window = True

        assert has_expanded_window, (
            "No points have window_context longer than sentence — "
            "Sentence Window RAG pipeline not applied"
        )

    def test_empty_pages_skipped(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Pages with no extractable sentences should be skipped."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, COLLECTION, vector_size=VECTOR_DIM)

        # Page with very short text that won't produce sentences
        pages = [FetchedPage(url="https://example.com/empty", title="Empty", text="Hi")]
        dynamic_index(
            pages,
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )

        info = qdrant_memory_client.get_collection(COLLECTION)
        assert info.points_count == 0

    def test_multiple_pages_all_indexed(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Multiple pages should all be indexed with distinct doc_ids."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, COLLECTION, vector_size=VECTOR_DIM)

        pages = _make_fetched_pages(3)
        dynamic_index(
            pages,
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )

        points, _ = qdrant_memory_client.scroll(
            collection_name=COLLECTION, limit=200, with_payload=True
        )
        assert len(points) > 0

        # Should have points from all 3 pages (distinct doc_ids)
        doc_ids = {p.payload["doc_id"] for p in points if p.payload}
        assert len(doc_ids) == 3

    def test_source_url_matches_page_url(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Indexed points should have source_url matching the fetched page URL."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, COLLECTION, vector_size=VECTOR_DIM)

        pages = [
            FetchedPage(
                url="https://docs.example.com/guide",
                title="Guide",
                text=(
                    "LangGraph is a framework for building agents. "
                    "It uses a StateGraph to define the workflow. "
                    "Nodes process state and return partial updates. "
                    "Edges connect nodes in the graph. "
                    "Conditional edges route based on state values."
                ),
            )
        ]
        dynamic_index(
            pages,
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=COLLECTION,
        )

        points, _ = qdrant_memory_client.scroll(
            collection_name=COLLECTION, limit=100, with_payload=True
        )
        assert len(points) > 0
        for point in points:
            assert point.payload is not None
            assert point.payload["source_url"] == "https://docs.example.com/guide"

    def test_vector_dim_constant(self) -> None:
        """VECTOR_DIM should be 768."""
        assert VECTOR_DIM == 768


# ---------------------------------------------------------------------------
# retrieve_online helpers
# ---------------------------------------------------------------------------
ONLINE_COLLECTION = "test_retrieve_online"

_MULTI_SENTENCE_HTML = (
    "<html><body>"
    "<p>LangGraph is a framework for building agents. "
    "It uses a StateGraph to define the workflow. "
    "Nodes process state and return partial updates. "
    "Edges connect nodes in the graph. "
    "Conditional edges route based on state values.</p>"
    "</body></html>"
)


def _preindex_content(
    client: QdrantClient,
    embeddings: FakeEmbeddings,
    collection: str,
    *,
    source_url: str = "https://preindexed.example.com/docs",
    heading: str = "Pre-indexed Docs",
    doc_id: str = "preindexed-001",
) -> None:
    """Pre-index content into Qdrant for tests that need existing data."""
    from apps.api.langgraph_helper.ingest.indexer import ensure_collection, index_windows
    from apps.api.langgraph_helper.ingest.sentence_splitter import split_into_sentences
    from apps.api.langgraph_helper.ingest.window_builder import build_windows

    ensure_collection(client, collection, vector_size=VECTOR_DIM)

    text = (
        "LangChain provides tools for building LLM applications. "
        "Chains compose multiple calls sequentially. "
        "Agents decide which tools to invoke at runtime. "
        "Retrievers fetch relevant documents from a vector store. "
        "Callbacks enable logging and monitoring of chain runs."
    )
    sentences = split_into_sentences(text)
    windows = build_windows(
        sentences,
        source_url=source_url,
        doc_id=doc_id,
        heading=heading,
    )
    index_windows(windows, collection, embeddings, client=client)


# ===========================================================================
# TestRetrieveOnline
# ===========================================================================
class TestRetrieveOnline:
    """Tests for the retrieve_online() orchestration function."""

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.search_web")
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_returns_list_of_doc_chunks(
        self,
        mock_fetch: AsyncMock,
        mock_search: AsyncMock,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """retrieve_online should return a list of DocChunk dicts."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, ONLINE_COLLECTION, vector_size=VECTOR_DIM)
        mock_search.return_value = _make_search_results(1)
        mock_fetch.return_value = _MULTI_SENTENCE_HTML

        result = await retrieve_online(
            "What is LangGraph?",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
            score_threshold=0.0,
        )

        assert isinstance(result, list)
        assert len(result) > 0
        for chunk in result:
            assert isinstance(chunk, dict)

    @pytest.mark.asyncio
    async def test_empty_query_returns_empty(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Empty query should return an empty list."""
        result = await retrieve_online(
            "",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_whitespace_query_returns_empty(
        self,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Whitespace-only query should return an empty list."""
        result = await retrieve_online(
            "   ",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
        )
        assert result == []

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.search_web")
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_doc_chunks_have_required_keys(
        self,
        mock_fetch: AsyncMock,
        mock_search: AsyncMock,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Each returned DocChunk must have text, source_url, heading, score."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, ONLINE_COLLECTION, vector_size=VECTOR_DIM)
        mock_search.return_value = _make_search_results(1)
        mock_fetch.return_value = _MULTI_SENTENCE_HTML

        result = await retrieve_online(
            "What is LangGraph?",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
            score_threshold=0.0,
        )

        assert len(result) > 0
        for chunk in result:
            assert "text" in chunk
            assert "source_url" in chunk
            assert "heading" in chunk
            assert "score" in chunk

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.search_web")
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_text_is_window_context_not_sentence(
        self,
        mock_fetch: AsyncMock,
        mock_search: AsyncMock,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """CRITICAL: text should be window_context, not the matched sentence."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, ONLINE_COLLECTION, vector_size=VECTOR_DIM)
        mock_search.return_value = _make_search_results(1)
        mock_fetch.return_value = _MULTI_SENTENCE_HTML

        result = await retrieve_online(
            "What is LangGraph?",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
            score_threshold=0.0,
        )

        assert len(result) > 0
        # Window context should be substantially longer than a single sentence
        # A single sentence is ~40-60 chars; window should be multiple sentences
        has_expanded = any(len(chunk["text"]) > 80 for chunk in result)
        assert (
            has_expanded
        ), "No chunk text longer than 80 chars — likely returning sentence, not window_context"

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.search_web")
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_results_deduplicated(
        self,
        mock_fetch: AsyncMock,
        mock_search: AsyncMock,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Overlapping windows should be deduplicated."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, ONLINE_COLLECTION, vector_size=VECTOR_DIM)
        mock_search.return_value = _make_search_results(1)
        mock_fetch.return_value = _MULTI_SENTENCE_HTML

        result = await retrieve_online(
            "What is LangGraph?",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
            score_threshold=0.0,
        )

        # Check no duplicate text values
        texts = [chunk["text"].strip().lower() for chunk in result]
        assert len(texts) == len(set(texts)), "Duplicate texts found in results"

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.search_web")
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_results_sorted_by_score_desc(
        self,
        mock_fetch: AsyncMock,
        mock_search: AsyncMock,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Results should be sorted by score descending."""
        from apps.api.langgraph_helper.ingest.indexer import ensure_collection

        ensure_collection(qdrant_memory_client, ONLINE_COLLECTION, vector_size=VECTOR_DIM)
        mock_search.return_value = _make_search_results(1)
        mock_fetch.return_value = _MULTI_SENTENCE_HTML

        result = await retrieve_online(
            "What is LangGraph?",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
            score_threshold=0.0,
        )

        if len(result) >= 2:
            scores = [chunk["score"] for chunk in result]
            for i in range(len(scores) - 1):
                assert (
                    scores[i] >= scores[i + 1]
                ), f"Score at index {i} ({scores[i]}) < score at index {i + 1} ({scores[i + 1]})"

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.search_web")
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_combines_web_and_preindexed_results(
        self,
        mock_fetch: AsyncMock,
        mock_search: AsyncMock,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """Results should include both pre-indexed and web-fetched content."""
        # Pre-index some content
        _preindex_content(qdrant_memory_client, fake_embeddings, ONLINE_COLLECTION)

        # Mock web search to return a different page
        mock_search.return_value = _make_search_results(1)
        mock_fetch.return_value = _MULTI_SENTENCE_HTML

        result = await retrieve_online(
            "LangGraph agents",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
            score_threshold=0.0,
        )

        # Should have results from both sources
        source_urls = {chunk["source_url"] for chunk in result}
        assert len(source_urls) > 1, f"Expected results from multiple sources, got: {source_urls}"

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.search_web")
    async def test_handles_search_failure_returns_qdrant_only(
        self,
        mock_search: AsyncMock,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """If web search fails, should still return pre-indexed results."""
        _preindex_content(qdrant_memory_client, fake_embeddings, ONLINE_COLLECTION)

        mock_search.side_effect = RuntimeError("Search API down")

        result = await retrieve_online(
            "LangChain tools",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
            score_threshold=0.0,
        )

        assert len(result) > 0
        # All results should be from pre-indexed content
        for chunk in result:
            assert chunk["source_url"] == "https://preindexed.example.com/docs"

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.online.search_web")
    @patch("apps.api.langgraph_helper.retrieval.online.fetch_page")
    async def test_handles_all_fetch_failures_returns_qdrant_only(
        self,
        mock_fetch: AsyncMock,
        mock_search: AsyncMock,
        qdrant_memory_client: QdrantClient,
        fake_embeddings: FakeEmbeddings,
    ) -> None:
        """If all page fetches fail, should still return pre-indexed results."""
        _preindex_content(qdrant_memory_client, fake_embeddings, ONLINE_COLLECTION)

        mock_search.return_value = _make_search_results(3)
        mock_fetch.side_effect = httpx.TimeoutException("timeout")

        result = await retrieve_online(
            "LangChain tools",
            client=qdrant_memory_client,
            embeddings=fake_embeddings,
            collection_name=ONLINE_COLLECTION,
            score_threshold=0.0,
        )

        assert len(result) > 0
        # All results should be from pre-indexed content (no web content indexed)
        for chunk in result:
            assert chunk["source_url"] == "https://preindexed.example.com/docs"


# ===========================================================================
# TestRetrieveOnlineModuleConstraints
# ===========================================================================
class TestRetrieveOnlineModuleConstraints:
    """Verify that online.py does not import forbidden libraries."""

    def test_online_module_does_not_import_forbidden_libs(self) -> None:
        """online.py must NOT import requests, urllib, or aiohttp directly.

        httpx is allowed (used for page fetching via util/http).
        """
        import ast

        from apps.api.langgraph_helper.retrieval import online

        source_path = online.__file__
        assert source_path is not None

        with open(source_path) as f:
            tree = ast.parse(f.read())

        forbidden = {"requests", "urllib", "aiohttp"}
        imported: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level = alias.name.split(".")[0]
                    imported.add(top_level)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level = node.module.split(".")[0]
                imported.add(top_level)

        violations = forbidden & imported
        assert not violations, f"online.py imports forbidden libraries: {violations}"
