"""Tests for DuckDuckGo web search wrapper.

TDD tests written FIRST before implementation.
All tests mock AsyncDDGS to avoid real network calls.
"""

import inspect
from typing import get_type_hints
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.api.langgraph_helper.retrieval.web_search import (
    MAX_RESULTS,
    SearchResult,
    search_web,
)


# ===========================================================================
# TestSearchResult
# ===========================================================================
class TestSearchResult:
    """Tests for the SearchResult TypedDict."""

    def test_search_result_has_required_fields(self) -> None:
        """SearchResult should have url, title, snippet fields."""
        hints = get_type_hints(SearchResult)
        assert "url" in hints
        assert "title" in hints
        assert "snippet" in hints

    def test_search_result_is_plain_dict_at_runtime(self) -> None:
        """SearchResult instances should be plain dicts at runtime."""
        result = SearchResult(
            url="https://example.com",
            title="Example",
            snippet="A test snippet.",
        )
        assert isinstance(result, dict)

    def test_search_result_all_fields_are_strings(self) -> None:
        """All SearchResult fields should be str type."""
        hints = get_type_hints(SearchResult)
        for field_name, field_type in hints.items():
            assert field_type is str, f"Field '{field_name}' should be str, got {field_type}"


# ===========================================================================
# TestSearchWeb
# ===========================================================================
class TestSearchWeb:
    """Tests for the search_web async function."""

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.web_search.AsyncDDGS")
    async def test_returns_list_of_search_results(self, mock_ddgs_cls: MagicMock) -> None:
        """search_web should return a list of SearchResult dicts."""
        mock_instance = AsyncMock()
        mock_instance.atext = AsyncMock(
            return_value=[
                {
                    "title": "LangGraph Docs",
                    "href": "https://example.com",
                    "body": "About LangGraph.",
                },
            ]
        )
        mock_ddgs_cls.return_value.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_ddgs_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await search_web("LangGraph")

        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], dict)

    @pytest.mark.asyncio
    async def test_empty_query_returns_empty(self) -> None:
        """An empty query should return an empty list without calling DuckDuckGo."""
        result = await search_web("")
        assert result == []

    @pytest.mark.asyncio
    async def test_whitespace_query_returns_empty(self) -> None:
        """A whitespace-only query should return an empty list."""
        result = await search_web("   ")
        assert result == []

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.web_search.AsyncDDGS")
    async def test_max_results_limits_output(self, mock_ddgs_cls: MagicMock) -> None:
        """max_results parameter should be passed to DuckDuckGo."""
        mock_instance = AsyncMock()
        mock_instance.atext = AsyncMock(return_value=[])
        mock_ddgs_cls.return_value.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_ddgs_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        await search_web("test query", max_results=3)

        mock_instance.atext.assert_called_once_with("test query", max_results=3)

    def test_default_max_results_is_5(self) -> None:
        """The default max_results should be 5."""
        sig = inspect.signature(search_web)
        assert sig.parameters["max_results"].default == MAX_RESULTS
        assert MAX_RESULTS == 5

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.web_search.AsyncDDGS")
    async def test_maps_ddg_response_correctly(self, mock_ddgs_cls: MagicMock) -> None:
        """DuckDuckGo href→url, title→title, body→snippet mapping."""
        mock_instance = AsyncMock()
        mock_instance.atext = AsyncMock(
            return_value=[
                {
                    "title": "StateGraph Guide",
                    "href": "https://docs.example.com/stategraph",
                    "body": "Learn about StateGraph workflows.",
                },
            ]
        )
        mock_ddgs_cls.return_value.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_ddgs_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await search_web("StateGraph")

        assert len(result) == 1
        assert result[0]["url"] == "https://docs.example.com/stategraph"
        assert result[0]["title"] == "StateGraph Guide"
        assert result[0]["snippet"] == "Learn about StateGraph workflows."

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.web_search.AsyncDDGS")
    async def test_handles_ddg_exception_gracefully(self, mock_ddgs_cls: MagicMock) -> None:
        """DuckDuckGo errors should return [] and log a warning."""
        mock_instance = AsyncMock()
        mock_instance.atext = AsyncMock(side_effect=RuntimeError("Network error"))
        mock_ddgs_cls.return_value.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_ddgs_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await search_web("LangGraph")

        assert result == []

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.web_search.AsyncDDGS")
    async def test_filters_results_with_empty_url(self, mock_ddgs_cls: MagicMock) -> None:
        """Results with missing or empty href should be filtered out."""
        mock_instance = AsyncMock()
        mock_instance.atext = AsyncMock(
            return_value=[
                {"title": "Good", "href": "https://example.com", "body": "Valid result."},
                {"title": "No URL", "href": "", "body": "Missing URL."},
                {"title": "None URL", "body": "No href key at all."},
            ]
        )
        mock_ddgs_cls.return_value.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_ddgs_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await search_web("test")

        assert len(result) == 1
        assert result[0]["url"] == "https://example.com"

    @pytest.mark.asyncio
    @patch("apps.api.langgraph_helper.retrieval.web_search.AsyncDDGS")
    async def test_multiple_results_all_mapped(self, mock_ddgs_cls: MagicMock) -> None:
        """Multiple valid results should all be mapped and returned."""
        mock_instance = AsyncMock()
        mock_instance.atext = AsyncMock(
            return_value=[
                {"title": "Result 1", "href": "https://example.com/1", "body": "First result."},
                {"title": "Result 2", "href": "https://example.com/2", "body": "Second result."},
                {"title": "Result 3", "href": "https://example.com/3", "body": "Third result."},
            ]
        )
        mock_ddgs_cls.return_value.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_ddgs_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await search_web("LangGraph")

        assert len(result) == 3
        urls = [r["url"] for r in result]
        assert urls == [
            "https://example.com/1",
            "https://example.com/2",
            "https://example.com/3",
        ]
