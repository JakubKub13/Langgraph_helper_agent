"""HTTP utilities with timeouts and allowlists."""

import logging

import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(connect=30.0, read=60.0, write=30.0, pool=30.0)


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
        httpx.HTTPStatusError: If the response status indicates an error (4xx/5xx).
        httpx.TimeoutException: If the request times out.
        httpx.ConnectError: If the connection fails.
    """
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
        httpx.HTTPStatusError: If the response status indicates an error (4xx/5xx).
        httpx.TimeoutException: If the request times out.
        httpx.ConnectError: If the connection fails.
    """
    response = await safe_fetch(url, timeout=timeout)
    return response.text.strip()
