"""HTTP utilities with timeouts, allowlists, and SSRF protection."""

import ipaddress
import logging
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(connect=30.0, read=60.0, write=30.0, pool=30.0)

_ALLOWED_SCHEMES = {"http", "https"}


class SSRFError(ValueError):
    """Raised when a URL targets a private or internal network address."""


def validate_url(url: str) -> None:
    """Validate a URL against SSRF attacks.

    Rejects URLs targeting:
    - Private IP ranges (10.x, 172.16-31.x, 192.168.x, 127.x)
    - Link-local addresses (169.254.x)
    - Loopback and unspecified addresses (0.0.0.0)
    - Internal hostnames without dots (e.g., 'qdrant', 'api')
    - localhost
    - Non-HTTP schemes (file://, ftp://)

    Args:
        url: The URL to validate.

    Raises:
        SSRFError: If the URL targets an internal or private address.
    """
    if not url:
        raise SSRFError("Empty URL")

    parsed = urlparse(url)

    # Scheme check
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(f"Disallowed URL scheme: {parsed.scheme!r}")

    hostname = parsed.hostname
    if not hostname:
        raise SSRFError("No hostname in URL")

    # Block localhost explicitly
    if hostname == "localhost":
        raise SSRFError(f"Blocked internal hostname: {hostname!r}")

    # Block hostnames without dots (internal Docker/service names like 'qdrant', 'api')
    if "." not in hostname:
        raise SSRFError(f"Blocked internal hostname (no dots): {hostname!r}")

    # Check if hostname is an IP address and block private/reserved ranges
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        # Not an IP address — hostname is fine (has dots, not localhost)
        return

    if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
        raise SSRFError(f"Blocked private/reserved IP: {hostname}")


async def safe_fetch(
    url: str,
    *,
    timeout: httpx.Timeout | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """Fetch a URL with timeout and error logging.

    Makes an async HTTP GET request with sensible defaults for timeout
    and error handling. All HTTP fetching in the application should
    use this function to ensure consistent behavior.

    Args:
        url: The URL to fetch.
        timeout: Optional custom timeout. Defaults to DEFAULT_TIMEOUT.
        headers: Optional additional headers.

    Returns:
        The httpx.Response object.

    Raises:
        SSRFError: If the URL targets a private or internal network address.
        httpx.HTTPStatusError: If the response status indicates an error (4xx/5xx).
        httpx.TimeoutException: If the request times out.
        httpx.ConnectError: If the connection fails.
    """
    validate_url(url)
    effective_timeout = timeout or DEFAULT_TIMEOUT
    async with httpx.AsyncClient(timeout=effective_timeout, follow_redirects=True) as client:
        logger.info("Fetching URL: %s", url)
        response = await client.get(url, headers=headers or {})
        response.raise_for_status()
        logger.info(
            "Fetched %s: status=%d, content_length=%s",
            url,
            response.status_code,
            response.headers.get("content-length", "unknown"),
        )
        return response


async def fetch_page(
    url: str,
    *,
    timeout: httpx.Timeout | None = None,
) -> str:
    """Fetch a web page and return its text content.

    Makes an async HTTP GET request and returns the response body as
    a stripped string. Error handling (HTTP status, timeout, connection)
    is delegated to the underlying ``safe_fetch`` call.

    Args:
        url: The URL to fetch.
        timeout: Optional custom timeout. Defaults to DEFAULT_TIMEOUT.

    Returns:
        The response text content, stripped of leading/trailing whitespace.

    Raises:
        SSRFError: If the URL targets a private or internal network address.
        httpx.HTTPStatusError: If the response status indicates an error (4xx/5xx).
        httpx.TimeoutException: If the request times out.
        httpx.ConnectError: If the connection fails.
    """
    response = await safe_fetch(url, timeout=timeout)
    return response.text.strip()
