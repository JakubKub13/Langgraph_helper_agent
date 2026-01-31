"""Tests for HTTP utilities.

TDD RED Phase: Tests written FIRST before implementation.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from apps.api.langgraph_helper.util.http import (
    DEFAULT_TIMEOUT,
    SSRFError,
    fetch_page,
    safe_fetch,
    validate_url,
)

MOCK_HTTP = "apps.api.langgraph_helper.util.http.httpx.AsyncClient"


# ── safe_fetch tests ────────────────────────────────────────────────


class TestSafeFetch:
    """Test suite for safe_fetch() function."""

    @pytest.mark.asyncio
    async def test_returns_response_on_success(self) -> None:
        """safe_fetch should return the httpx.Response on a successful GET."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {"content-length": "1234"}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await safe_fetch("https://example.com/doc.txt")

        assert result is mock_response
        mock_client.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_raises_on_4xx_status(self) -> None:
        """safe_fetch should propagate HTTPStatusError on 4xx responses."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Not Found",
            request=MagicMock(spec=httpx.Request),
            response=mock_response,
        )
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            with pytest.raises(httpx.HTTPStatusError):
                await safe_fetch("https://example.com/missing.txt")

    @pytest.mark.asyncio
    async def test_raises_on_5xx_status(self) -> None:
        """safe_fetch should propagate HTTPStatusError on 5xx responses."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Internal Server Error",
            request=MagicMock(spec=httpx.Request),
            response=mock_response,
        )
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            with pytest.raises(httpx.HTTPStatusError):
                await safe_fetch("https://example.com/error")

    @pytest.mark.asyncio
    async def test_raises_on_timeout(self) -> None:
        """safe_fetch should propagate TimeoutException on timeout."""
        mock_client = AsyncMock()
        mock_client.get.side_effect = httpx.TimeoutException("Connection timed out")

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            with pytest.raises(httpx.TimeoutException):
                await safe_fetch("https://example.com/slow")

    @pytest.mark.asyncio
    async def test_raises_on_connect_error(self) -> None:
        """safe_fetch should propagate ConnectError on connection failure."""
        mock_client = AsyncMock()
        mock_client.get.side_effect = httpx.ConnectError("Connection refused")

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            with pytest.raises(httpx.ConnectError):
                await safe_fetch("https://example.com/down")

    @pytest.mark.asyncio
    async def test_uses_default_timeout(self) -> None:
        """safe_fetch should use DEFAULT_TIMEOUT when no timeout is given."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            await safe_fetch("https://example.com/doc.txt")
            mock_cls.assert_called_once_with(timeout=DEFAULT_TIMEOUT, follow_redirects=True)

    @pytest.mark.asyncio
    async def test_accepts_custom_timeout(self) -> None:
        """safe_fetch should use a custom timeout when provided."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        custom_timeout = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            await safe_fetch("https://example.com/doc.txt", timeout=custom_timeout)
            mock_cls.assert_called_once_with(timeout=custom_timeout, follow_redirects=True)

    @pytest.mark.asyncio
    async def test_passes_headers_to_client(self) -> None:
        """safe_fetch should forward custom headers to the GET request."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        custom_headers = {"Authorization": "Bearer token123"}

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            await safe_fetch("https://example.com/doc.txt", headers=custom_headers)
            mock_client.get.assert_called_once_with(
                "https://example.com/doc.txt",
                headers=custom_headers,
            )

    @pytest.mark.asyncio
    async def test_follows_redirects(self) -> None:
        """safe_fetch should create client with follow_redirects=True."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            await safe_fetch("https://example.com/redirect")
            mock_cls.assert_called_once_with(timeout=DEFAULT_TIMEOUT, follow_redirects=True)


# ── fetch_page tests ────────────────────────────────────────────────


class TestFetchPage:
    """Test suite for fetch_page() function with mocked HTTP responses."""

    @pytest.mark.asyncio
    async def test_returns_text_content(self) -> None:
        """fetch_page should return the response text content as a string."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "Hello, this is page content."
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {"content-length": "27"}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await fetch_page("https://example.com/page")

        assert result == "Hello, this is page content."

    @pytest.mark.asyncio
    async def test_returns_string_type(self) -> None:
        """fetch_page should always return a str."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "some text"
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await fetch_page("https://example.com/page")

        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_handles_empty_response(self) -> None:
        """fetch_page should return empty string for empty response body."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = ""
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await fetch_page("https://example.com/empty")

        assert result == ""

    @pytest.mark.asyncio
    async def test_strips_leading_trailing_whitespace(self) -> None:
        """fetch_page should strip leading and trailing whitespace."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "  \n  page content here  \n\n  "
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await fetch_page("https://example.com/whitespace")

        assert result == "page content here"

    @pytest.mark.asyncio
    async def test_raises_on_4xx_status(self) -> None:
        """fetch_page should propagate HTTPStatusError on 4xx."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Not Found",
            request=MagicMock(spec=httpx.Request),
            response=mock_response,
        )
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            with pytest.raises(httpx.HTTPStatusError):
                await fetch_page("https://example.com/missing")

    @pytest.mark.asyncio
    async def test_raises_on_5xx_status(self) -> None:
        """fetch_page should propagate HTTPStatusError on 5xx."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server Error",
            request=MagicMock(spec=httpx.Request),
            response=mock_response,
        )
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            with pytest.raises(httpx.HTTPStatusError):
                await fetch_page("https://example.com/error")

    @pytest.mark.asyncio
    async def test_raises_on_timeout(self) -> None:
        """fetch_page should propagate TimeoutException on timeout."""
        mock_client = AsyncMock()
        mock_client.get.side_effect = httpx.TimeoutException("Timed out")

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            with pytest.raises(httpx.TimeoutException):
                await fetch_page("https://example.com/slow")

    @pytest.mark.asyncio
    async def test_raises_on_connect_error(self) -> None:
        """fetch_page should propagate ConnectError on connection failure."""
        mock_client = AsyncMock()
        mock_client.get.side_effect = httpx.ConnectError("Connection refused")

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            with pytest.raises(httpx.ConnectError):
                await fetch_page("https://example.com/down")

    @pytest.mark.asyncio
    async def test_uses_default_timeout(self) -> None:
        """fetch_page without explicit timeout should use DEFAULT_TIMEOUT."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "content"
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            await fetch_page("https://example.com/page")
            mock_cls.assert_called_once_with(timeout=DEFAULT_TIMEOUT, follow_redirects=True)

    @pytest.mark.asyncio
    async def test_accepts_custom_timeout(self) -> None:
        """fetch_page should accept a custom timeout value."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "content"
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        custom = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            await fetch_page("https://example.com/page", timeout=custom)
            mock_cls.assert_called_once_with(timeout=custom, follow_redirects=True)

    @pytest.mark.asyncio
    async def test_multiline_html_returns_text(self) -> None:
        """fetch_page with HTML content should return the raw text (no stripping)."""
        html = "<html><body><h1>Title</h1><p>Content</p></body></html>"
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = html
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await fetch_page("https://example.com/page.html")

        # fetch_page returns stripped text; HTML stripping is a separate concern
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_large_response_body(self) -> None:
        """fetch_page should handle large response bodies."""
        large_text = "A" * 100_000
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = large_text
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await fetch_page("https://example.com/large")

        assert len(result) == 100_000

    @pytest.mark.asyncio
    async def test_calls_get_with_url(self) -> None:
        """fetch_page should call GET on the provided URL."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "content"
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}

        mock_client = AsyncMock()
        mock_client.get.return_value = mock_response

        url = "https://example.com/specific-page"

        with patch(MOCK_HTTP) as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            await fetch_page(url)
            mock_client.get.assert_called_once_with(url, headers={})


# ── SSRF Protection tests ──────────────────────────────────────────


class TestValidateUrl:
    """Test suite for SSRF URL validation."""

    def test_allows_public_https_url(self) -> None:
        """Standard HTTPS URLs should pass validation."""
        validate_url("https://docs.langchain.com/guide")

    def test_allows_public_http_url(self) -> None:
        """Standard HTTP URLs should pass validation."""
        validate_url("http://example.com/page")

    def test_blocks_localhost(self) -> None:
        """localhost URLs should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://localhost:8000/admin")

    def test_blocks_localhost_127(self) -> None:
        """127.x.x.x addresses should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://127.0.0.1/secret")

    def test_blocks_127_variants(self) -> None:
        """All 127.0.0.0/8 addresses should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://127.0.0.2/secret")

    def test_blocks_10_private_range(self) -> None:
        """10.x.x.x addresses should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://10.0.0.1/internal")

    def test_blocks_172_16_private_range(self) -> None:
        """172.16-31.x.x addresses should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://172.16.0.1/internal")

    def test_blocks_172_31_private_range(self) -> None:
        """172.31.x.x should also be blocked."""
        with pytest.raises(SSRFError):
            validate_url("http://172.31.255.255/internal")

    def test_allows_172_32(self) -> None:
        """172.32.x.x is NOT private and should be allowed."""
        validate_url("http://172.32.0.1/public")

    def test_blocks_192_168_private_range(self) -> None:
        """192.168.x.x addresses should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://192.168.1.1/router")

    def test_blocks_link_local_169_254(self) -> None:
        """169.254.x.x (link-local / cloud metadata) should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://169.254.169.254/latest/meta-data/")

    def test_blocks_hostname_without_dot(self) -> None:
        """Single-word hostnames (e.g., 'qdrant') should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://qdrant:6333/collections")

    def test_blocks_internal_docker_hostname(self) -> None:
        """Docker internal hostnames should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://api:8000/health")

    def test_blocks_0_0_0_0(self) -> None:
        """0.0.0.0 should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("http://0.0.0.0/admin")

    def test_blocks_empty_url(self) -> None:
        """Empty URL should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("")

    def test_blocks_non_http_scheme(self) -> None:
        """Non-HTTP schemes (file://, ftp://) should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("file:///etc/passwd")

    def test_blocks_ftp_scheme(self) -> None:
        """FTP scheme should be rejected."""
        with pytest.raises(SSRFError):
            validate_url("ftp://internal.server/data")

    def test_allows_url_with_path_and_query(self) -> None:
        """URLs with paths and query params should be allowed if host is public."""
        validate_url("https://example.com/search?q=langgraph&page=1")

    def test_allows_url_with_port(self) -> None:
        """Public URLs with non-standard ports should be allowed."""
        validate_url("https://docs.example.com:8443/guide")


class TestSafeFetchSSRF:
    """Test that safe_fetch integrates SSRF validation."""

    @pytest.mark.asyncio
    async def test_safe_fetch_rejects_private_url(self) -> None:
        """safe_fetch should raise SSRFError for private IPs."""
        with pytest.raises(SSRFError):
            await safe_fetch("http://169.254.169.254/latest/meta-data/")

    @pytest.mark.asyncio
    async def test_safe_fetch_rejects_localhost(self) -> None:
        """safe_fetch should raise SSRFError for localhost."""
        with pytest.raises(SSRFError):
            await safe_fetch("http://localhost:6333/collections")

    @pytest.mark.asyncio
    async def test_fetch_page_rejects_private_url(self) -> None:
        """fetch_page should raise SSRFError for private IPs."""
        with pytest.raises(SSRFError):
            await fetch_page("http://10.0.0.1/internal")
