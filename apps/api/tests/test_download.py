"""Tests for document download module.

TDD RED Phase: Tests written FIRST before implementation.
"""

import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from apps.api.langgraph_helper.ingest.download import (
    DOCS_SOURCE_URLS,
    DownloadResult,
    _build_filename,
    download_all_docs,
    download_doc,
)
from apps.api.langgraph_helper.util.hashing import compute_sha256

# ── DownloadResult model tests ──────────────────────────────────────


class TestDownloadResultModel:
    """Test DownloadResult Pydantic model."""

    def test_success_fields_populated(self) -> None:
        """DownloadResult success should have file_path, sha256, fetched_at."""
        result = DownloadResult(
            url="https://example.com/doc.txt",
            source="langgraph",
            doc_type="llms.txt",
            file_path="/tmp/langgraph_llms.txt",
            sha256="abc123",
            fetched_at="2025-01-01T00:00:00+00:00",
            success=True,
        )
        assert result.success is True
        assert result.file_path == "/tmp/langgraph_llms.txt"
        assert result.sha256 == "abc123"
        assert result.fetched_at is not None
        assert result.error is None

    def test_failure_fields_populated(self) -> None:
        """DownloadResult failure should have success=False and error message."""
        result = DownloadResult(
            url="https://example.com/doc.txt",
            source="langgraph",
            doc_type="llms.txt",
            success=False,
            error="HTTP 404 Not Found",
        )
        assert result.success is False
        assert result.error == "HTTP 404 Not Found"
        assert result.file_path is None
        assert result.sha256 is None

    def test_model_serialization(self) -> None:
        """DownloadResult should round-trip through model_dump."""
        result = DownloadResult(
            url="https://example.com/doc.txt",
            source="langchain",
            doc_type="llms-full.txt",
            file_path="/tmp/langchain_llms-full.txt",
            sha256="def456",
            fetched_at="2025-01-01T00:00:00+00:00",
        )
        dumped = result.model_dump()
        restored = DownloadResult(**dumped)
        assert restored == result


# ── _build_filename tests ───────────────────────────────────────────


class TestBuildFilename:
    """Test _build_filename helper."""

    def test_langgraph_llms_txt(self) -> None:
        """Should return 'langgraph_llms.txt'."""
        assert _build_filename("langgraph", "llms.txt") == "langgraph_llms.txt"

    def test_langchain_llms_full_txt(self) -> None:
        """Should return 'langchain_llms-full.txt'."""
        assert _build_filename("langchain", "llms-full.txt") == "langchain_llms-full.txt"

    def test_langgraph_llms_full_txt(self) -> None:
        """Should return 'langgraph_llms-full.txt'."""
        assert _build_filename("langgraph", "llms-full.txt") == "langgraph_llms-full.txt"

    def test_langchain_llms_txt(self) -> None:
        """Should return 'langchain_llms.txt'."""
        assert _build_filename("langchain", "llms.txt") == "langchain_llms.txt"


# ── compute_sha256 tests ───────────────────────────────────────────


class TestComputeSha256:
    """Test compute_sha256 utility (from util.hashing)."""

    def test_known_hash(self) -> None:
        """Should compute correct SHA256 for known input."""
        content = b"Hello, world!"
        expected = hashlib.sha256(content).hexdigest()
        assert compute_sha256(content) == expected

    def test_empty_bytes(self) -> None:
        """Should compute SHA256 for empty bytes."""
        expected = hashlib.sha256(b"").hexdigest()
        assert compute_sha256(b"") == expected


# ── DOCS_SOURCE_URLS tests ─────────────────────────────────────────


class TestDocsSourceUrls:
    """Test DOCS_SOURCE_URLS constant."""

    def test_all_four_sources_present(self) -> None:
        """Should have 4 entries for all source/doc_type combinations."""
        assert len(DOCS_SOURCE_URLS) == 4

    def test_langgraph_llms_txt_url(self) -> None:
        """langgraph llms.txt should point to the official docs URL."""
        url = DOCS_SOURCE_URLS[("langgraph", "llms.txt")]
        assert "langchain-ai.github.io/langgraph" in url
        assert url.endswith("llms.txt")

    def test_langchain_llms_txt_url(self) -> None:
        """langchain llms.txt should point to the official docs URL."""
        url = DOCS_SOURCE_URLS[("langchain", "llms.txt")]
        assert "python.langchain.com" in url
        assert url.endswith("llms.txt")

    def test_langgraph_llms_full_txt_url(self) -> None:
        """langgraph llms-full.txt should point to the official docs URL."""
        url = DOCS_SOURCE_URLS[("langgraph", "llms-full.txt")]
        assert "langchain-ai.github.io/langgraph" in url
        assert url.endswith("llms-full.txt")

    def test_langchain_llms_full_txt_url(self) -> None:
        """langchain llms-full.txt should point to the official docs URL."""
        url = DOCS_SOURCE_URLS[("langchain", "llms-full.txt")]
        assert "python.langchain.com" in url
        assert url.endswith("llms-full.txt")


# ── download_doc tests ──────────────────────────────────────────────


class TestDownloadDoc:
    """Test download_doc async function."""

    @pytest.mark.asyncio
    async def test_saves_file_to_output_dir(self, tmp_output_dir: Path) -> None:
        """download_doc should save fetched content to output_dir/{source}_{doc_type}."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"# LangGraph Documentation\nSome content here."

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        assert result.success is True
        saved_file = tmp_output_dir / "langgraph_llms.txt"
        assert saved_file.exists()

    @pytest.mark.asyncio
    async def test_file_content_matches_response(self, tmp_output_dir: Path) -> None:
        """Saved file content should match the HTTP response content."""
        content = b"# Full documentation content"
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = content

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        saved_file = tmp_output_dir / "langgraph_llms.txt"
        assert saved_file.read_bytes() == content

    @pytest.mark.asyncio
    async def test_returns_correct_sha256(self, tmp_output_dir: Path) -> None:
        """DownloadResult sha256 should match hashlib.sha256 of the content."""
        content = b"Some documentation text"
        expected_sha = hashlib.sha256(content).hexdigest()

        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = content

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        assert result.sha256 == expected_sha

    @pytest.mark.asyncio
    async def test_returns_fetched_at_iso_timestamp(self, tmp_output_dir: Path) -> None:
        """DownloadResult fetched_at should be a valid ISO timestamp."""
        from datetime import datetime

        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"content"

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        assert result.fetched_at is not None
        # Should parse as valid ISO timestamp
        parsed = datetime.fromisoformat(result.fetched_at)
        assert parsed.tzinfo is not None  # Should be timezone-aware

    @pytest.mark.asyncio
    async def test_returns_correct_file_path(self, tmp_output_dir: Path) -> None:
        """DownloadResult file_path should point to the saved file."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"content"

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            result = await download_doc("langchain", "llms-full.txt", output_dir=tmp_output_dir)

        assert result.file_path is not None
        assert Path(result.file_path).name == "langchain_llms-full.txt"
        assert Path(result.file_path).exists()

    @pytest.mark.asyncio
    async def test_creates_output_dir_if_missing(self, tmp_path: Path) -> None:
        """download_doc should create the output directory if it does not exist."""
        nonexistent_dir = tmp_path / "new" / "nested" / "dir"
        assert not nonexistent_dir.exists()

        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"content"

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=nonexistent_dir)

        assert result.success is True
        assert nonexistent_dir.exists()

    @pytest.mark.asyncio
    async def test_handles_http_error(self, tmp_output_dir: Path) -> None:
        """download_doc should return success=False on HTTP errors."""
        mock_err_response = MagicMock(spec=httpx.Response)
        mock_err_response.status_code = 404

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            side_effect=httpx.HTTPStatusError(
                "Not Found",
                request=MagicMock(spec=httpx.Request),
                response=mock_err_response,
            ),
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        assert result.success is False
        assert result.error is not None
        assert "404" in result.error

    @pytest.mark.asyncio
    async def test_handles_timeout_error(self, tmp_output_dir: Path) -> None:
        """download_doc should return success=False on timeout."""
        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            side_effect=httpx.TimeoutException("Connection timed out"),
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        assert result.success is False
        assert result.error is not None
        assert "Timeout" in result.error

    @pytest.mark.asyncio
    async def test_handles_connect_error(self, tmp_output_dir: Path) -> None:
        """download_doc should return success=False on connection error."""
        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            side_effect=httpx.ConnectError("Connection refused"),
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        assert result.success is False
        assert result.error is not None
        assert "Connection" in result.error

    @pytest.mark.asyncio
    async def test_handles_filesystem_error(self, tmp_output_dir: Path) -> None:
        """download_doc should return success=False on file write errors."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"content"

        with (
            patch(
                "apps.api.langgraph_helper.ingest.download.safe_fetch",
                new_callable=AsyncMock,
                return_value=mock_response,
            ),
            patch(
                "apps.api.langgraph_helper.ingest.download.Path.write_bytes",
                side_effect=OSError("Disk full"),
            ),
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        assert result.success is False
        assert result.error is not None
        assert "File system error" in result.error

    @pytest.mark.asyncio
    async def test_unknown_source_returns_failure(self, tmp_output_dir: Path) -> None:
        """download_doc should return success=False for unknown source/doc_type pair."""
        # Provide a valid Literal type but remove it from the URL mapping
        with patch.dict(
            "apps.api.langgraph_helper.ingest.download.DOCS_SOURCE_URLS",
            clear=True,
        ):
            result = await download_doc("langgraph", "llms.txt", output_dir=tmp_output_dir)

        assert result.success is False
        assert result.error is not None
        assert "No known URL" in result.error

    @pytest.mark.asyncio
    async def test_returns_correct_source_and_doc_type(self, tmp_output_dir: Path) -> None:
        """DownloadResult should have the correct source and doc_type."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"content"

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            result = await download_doc("langchain", "llms-full.txt", output_dir=tmp_output_dir)

        assert result.source == "langchain"
        assert result.doc_type == "llms-full.txt"
        assert result.url != ""


# ── download_all_docs tests ─────────────────────────────────────────


class TestDownloadAllDocs:
    """Test download_all_docs async function."""

    @pytest.mark.asyncio
    async def test_downloads_all_four_sources(self, tmp_output_dir: Path) -> None:
        """download_all_docs should return 4 DownloadResults for all source URLs."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"doc content"

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            results = await download_all_docs(output_dir=tmp_output_dir)

        assert len(results) == 4
        assert all(isinstance(r, DownloadResult) for r in results)

    @pytest.mark.asyncio
    async def test_returns_results_for_all_sources(self, tmp_output_dir: Path) -> None:
        """Each result should have the correct source and doc_type."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"doc content"

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            results = await download_all_docs(output_dir=tmp_output_dir)

        source_pairs = {(r.source, r.doc_type) for r in results}
        expected = set(DOCS_SOURCE_URLS.keys())
        assert source_pairs == expected

    @pytest.mark.asyncio
    async def test_continues_on_individual_failure(self, tmp_output_dir: Path) -> None:
        """One failing download should not block the others."""
        call_count = 0

        async def mock_safe_fetch(url: str, **kwargs: object) -> MagicMock:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                mock_err_resp = MagicMock(spec=httpx.Response)
                mock_err_resp.status_code = 500
                raise httpx.HTTPStatusError(
                    "Server Error",
                    request=MagicMock(spec=httpx.Request),
                    response=mock_err_resp,
                )
            mock_resp = MagicMock(spec=httpx.Response)
            mock_resp.content = b"doc content"
            return mock_resp

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            side_effect=mock_safe_fetch,
        ):
            results = await download_all_docs(output_dir=tmp_output_dir)

        assert len(results) == 4
        failed = [r for r in results if not r.success]
        succeeded = [r for r in results if r.success]
        assert len(failed) == 1
        assert len(succeeded) == 3

    @pytest.mark.asyncio
    async def test_all_failures_returns_all_failed(self, tmp_output_dir: Path) -> None:
        """If all downloads fail, return 4 failed DownloadResults."""
        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            side_effect=httpx.TimeoutException("Timeout"),
        ):
            results = await download_all_docs(output_dir=tmp_output_dir)

        assert len(results) == 4
        assert all(not r.success for r in results)
        assert all(r.error is not None for r in results)

    @pytest.mark.asyncio
    async def test_all_success_returns_all_succeeded(self, tmp_output_dir: Path) -> None:
        """If all downloads succeed, all results should have success=True."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"doc content"

        with patch(
            "apps.api.langgraph_helper.ingest.download.safe_fetch",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            results = await download_all_docs(output_dir=tmp_output_dir)

        assert all(r.success for r in results)
        assert all(r.file_path is not None for r in results)
        assert all(r.sha256 is not None for r in results)
