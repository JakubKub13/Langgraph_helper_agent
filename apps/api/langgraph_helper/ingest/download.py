"""Download llms.txt documentation files."""

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel

from apps.api.langgraph_helper.settings import get_settings
from apps.api.langgraph_helper.util.hashing import compute_sha256
from apps.api.langgraph_helper.util.http import safe_fetch
from apps.api.models.docs import DocsSourceDocType, DocsSourceName

logger = logging.getLogger(__name__)


# ── Well-known documentation source URLs ────────────────────────────

DOCS_SOURCE_URLS: dict[tuple[DocsSourceName, DocsSourceDocType], str] = {
    ("langgraph", "llms.txt"): "https://langchain-ai.github.io/langgraph/llms.txt",
    ("langgraph", "llms-full.txt"): ("https://langchain-ai.github.io/langgraph/llms-full.txt"),
    ("langchain", "llms.txt"): "https://python.langchain.com/llms.txt",
    ("langchain", "llms-full.txt"): "https://python.langchain.com/llms-full.txt",
}


# ── Result model ────────────────────────────────────────────────────


class DownloadResult(BaseModel):
    """Result of downloading a single documentation file.

    Attributes:
        url: The source URL that was fetched.
        source: The documentation source name.
        doc_type: The document type.
        file_path: Absolute path to the saved file (None if failed).
        sha256: SHA256 hex digest of the file content (None if failed).
        fetched_at: ISO timestamp when the download completed (None if failed).
        success: Whether the download succeeded.
        error: Error message if the download failed.
    """

    url: str
    source: DocsSourceName
    doc_type: DocsSourceDocType
    file_path: str | None = None
    sha256: str | None = None
    fetched_at: str | None = None
    success: bool = True
    error: str | None = None


# ── Helpers ─────────────────────────────────────────────────────────


def _build_filename(source: DocsSourceName, doc_type: DocsSourceDocType) -> str:
    """Build the local filename for a given source and doc type.

    Args:
        source: Documentation source ('langgraph' or 'langchain').
        doc_type: Document type ('llms.txt' or 'llms-full.txt').

    Returns:
        Filename string like 'langgraph_llms.txt'.
    """
    return f"{source}_{doc_type}"


def _get_raw_dir() -> Path:
    """Get the path to the data/raw directory from settings.

    Returns:
        Path to the raw data directory.
    """
    settings = get_settings()
    return Path(settings.data_dir) / "raw"


# ── Public API ──────────────────────────────────────────────────────


async def download_doc(
    source: DocsSourceName,
    doc_type: DocsSourceDocType,
    *,
    output_dir: Path | None = None,
) -> DownloadResult:
    """Download a single documentation file and save it to the output directory.

    Fetches the document from the well-known URL for the given source and
    doc_type, saves it to ``output_dir/{source}_{doc_type}``, and returns a
    structured result with the file path, SHA256 hash, and timestamp.

    Args:
        source: The documentation source ('langgraph' or 'langchain').
        doc_type: The document type ('llms.txt' or 'llms-full.txt').
        output_dir: Directory to save the file. Defaults to settings.data_dir/raw.

    Returns:
        DownloadResult with file_path, sha256, and fetched_at on success,
        or success=False and error message on failure.
    """
    url = DOCS_SOURCE_URLS.get((source, doc_type))
    if url is None:
        return DownloadResult(
            url="",
            source=source,
            doc_type=doc_type,
            success=False,
            error=f"No known URL for source={source}, doc_type={doc_type}",
        )

    resolved_dir = output_dir or _get_raw_dir()

    try:
        response = await safe_fetch(url)
        content = response.content

        resolved_dir.mkdir(parents=True, exist_ok=True)
        filename = _build_filename(source, doc_type)
        file_path = resolved_dir / filename
        file_path.write_bytes(content)

        sha256 = compute_sha256(content)
        fetched_at = datetime.now(UTC).isoformat()

        logger.info(
            "Downloaded %s to %s (sha256=%s, bytes=%d)",
            url,
            file_path,
            sha256[:12],
            len(content),
        )

        return DownloadResult(
            url=url,
            source=source,
            doc_type=doc_type,
            file_path=str(file_path),
            sha256=sha256,
            fetched_at=fetched_at,
        )

    except httpx.HTTPStatusError as e:
        error_msg = f"HTTP {e.response.status_code} fetching {url}"
        logger.error(error_msg)
        return DownloadResult(
            url=url, source=source, doc_type=doc_type, success=False, error=error_msg
        )
    except httpx.TimeoutException:
        error_msg = f"Timeout fetching {url}"
        logger.error(error_msg)
        return DownloadResult(
            url=url, source=source, doc_type=doc_type, success=False, error=error_msg
        )
    except httpx.ConnectError as e:
        error_msg = f"Connection error fetching {url}: {e}"
        logger.error(error_msg)
        return DownloadResult(
            url=url, source=source, doc_type=doc_type, success=False, error=error_msg
        )
    except OSError as e:
        error_msg = f"File system error saving {url}: {e}"
        logger.error(error_msg)
        return DownloadResult(
            url=url, source=source, doc_type=doc_type, success=False, error=error_msg
        )


async def download_all_docs(
    *,
    output_dir: Path | None = None,
) -> list[DownloadResult]:
    """Download all known documentation files concurrently.

    Fetches all entries from DOCS_SOURCE_URLS in parallel using asyncio.gather.
    Individual failures do not block other downloads.

    Args:
        output_dir: Directory to save files. Defaults to settings.data_dir/raw.

    Returns:
        List of DownloadResult for each source, including failures.
    """
    tasks = [
        download_doc(source, doc_type, output_dir=output_dir)
        for (source, doc_type) in DOCS_SOURCE_URLS
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    download_results: list[DownloadResult] = []
    source_keys = list(DOCS_SOURCE_URLS.keys())

    for i, result in enumerate(results):
        if isinstance(result, DownloadResult):
            download_results.append(result)
        elif isinstance(result, BaseException):
            source, doc_type = source_keys[i]
            url = DOCS_SOURCE_URLS[(source, doc_type)]
            logger.error("Unexpected error downloading %s: %s", url, result)
            download_results.append(
                DownloadResult(
                    url=url,
                    source=source,
                    doc_type=doc_type,
                    success=False,
                    error=f"Unexpected error: {result}",
                )
            )

    succeeded = sum(1 for r in download_results if r.success)
    logger.info("Download complete: %d/%d succeeded", succeeded, len(download_results))

    return download_results
