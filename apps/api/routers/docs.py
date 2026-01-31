"""Documentation sync endpoints for LangGraph Helper Agent."""

import logging
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Header, HTTPException
from qdrant_client import QdrantClient

from apps.api.langgraph_helper.embeddings import get_embeddings
from apps.api.langgraph_helper.ingest.download import (
    DownloadResult,
    download_all_docs,
)
from apps.api.langgraph_helper.ingest.pipeline import ingest_documents
from apps.api.langgraph_helper.settings import get_settings
from apps.api.models.docs import (
    DocsSource,
    DocsStatusResponse,
    DocsSyncStartResponse,
    DocsSyncState,
    DocsSyncStatusResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/docs", tags=["docs"])


# ── In-memory sync job store ────────────────────────────────────────


class _SyncJob:
    """Internal sync job tracking."""

    __slots__ = ("job_id", "state", "error", "results", "started_at", "completed_at")

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.state: DocsSyncState = "running"
        self.error: str | None = None
        self.results: list[DownloadResult] = []
        self.started_at: str = datetime.now(UTC).isoformat()
        self.completed_at: str | None = None


_sync_jobs: dict[str, _SyncJob] = {}
_last_sync_sources: list[DocsSource] = []
_last_synced_at: str | None = None


def _reset_sync_state() -> None:
    """Reset all in-memory sync state. Used for testing."""
    _sync_jobs.clear()
    _last_sync_sources.clear()
    global _last_synced_at  # noqa: PLW0603
    _last_synced_at = None


# ── Helper ──────────────────────────────────────────────────────────


def _verify_admin_token(token: str) -> None:
    """Verify the admin token matches the configured value.

    Args:
        token: The token from the X-Admin-Token header.

    Raises:
        HTTPException: 403 if the token is invalid.
    """
    settings = get_settings()
    if token != settings.admin_token.get_secret_value():
        raise HTTPException(status_code=403, detail="Invalid admin token")


def _results_to_sources(results: list[DownloadResult]) -> list[DocsSource]:
    """Convert successful DownloadResults to DocsSource models.

    Args:
        results: List of download results (may include failures).

    Returns:
        List of DocsSource models for successful downloads only.
    """
    return [
        DocsSource(
            source=r.source,
            url=r.url,
            doc_type=r.doc_type,
            fetched_at=r.fetched_at,
            sha256=r.sha256,
        )
        for r in results
        if r.success
    ]


# ── Endpoints ───────────────────────────────────────────────────────


@router.post("/sync", response_model=DocsSyncStartResponse)
async def sync_docs(
    x_admin_token: str = Header(..., alias="X-Admin-Token"),
) -> DocsSyncStartResponse:
    """Trigger documentation sync from LangGraph and LangChain sources.

    Downloads all known llms.txt and llms-full.txt files concurrently.
    Protected by admin token.

    Args:
        x_admin_token: Admin authentication token from X-Admin-Token header.

    Returns:
        DocsSyncStartResponse with started=True and job_id.

    Raises:
        HTTPException: 403 if the admin token is invalid.
    """
    _verify_admin_token(x_admin_token)

    job_id = str(uuid.uuid4())
    job = _SyncJob(job_id)
    _sync_jobs[job_id] = job

    global _last_synced_at, _last_sync_sources  # noqa: PLW0603

    try:
        results = await download_all_docs()
        job.results = results
        job.state = "done"
        job.completed_at = datetime.now(UTC).isoformat()

        _last_sync_sources.clear()
        _last_sync_sources.extend(_results_to_sources(results))
        _last_synced_at = job.completed_at

        succeeded = sum(1 for r in results if r.success)
        logger.info("Sync job %s completed: %d/%d succeeded", job_id, succeeded, len(results))

        # Index downloaded documents to Qdrant
        if succeeded > 0:
            settings = get_settings()
            qdrant_client = QdrantClient(settings.qdrant_url)
            embeddings = get_embeddings()
            indexed = ingest_documents(
                results,
                client=qdrant_client,
                embeddings=embeddings,
                collection_name=settings.qdrant_collection,
            )
            logger.info("Sync job %s indexed %d points to Qdrant", job_id, indexed)

    except Exception as exc:
        job.state = "failed"
        job.error = str(exc)
        job.completed_at = datetime.now(UTC).isoformat()
        logger.exception("Sync job %s failed", job_id)

    return DocsSyncStartResponse(started=True, job_id=job_id)


@router.get("/sync/{job_id}", response_model=DocsSyncStatusResponse)
async def get_sync_status(job_id: str) -> DocsSyncStatusResponse:
    """Poll the status of a sync job.

    Args:
        job_id: The job ID returned by POST /docs/sync.

    Returns:
        DocsSyncStatusResponse with current state.

    Raises:
        HTTPException: 404 if the job ID is not found.
    """
    job = _sync_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Sync job {job_id} not found")

    return DocsSyncStatusResponse(
        job_id=job.job_id,
        state=job.state,
        error=job.error,
    )


@router.get("/status", response_model=DocsStatusResponse)
async def get_docs_status() -> DocsStatusResponse:
    """Check the current documentation sync status.

    Returns the last sync timestamp and the list of sources from
    the most recent successful sync operation.

    Returns:
        DocsStatusResponse with last_synced_at and sources list.
    """
    return DocsStatusResponse(
        last_synced_at=_last_synced_at,
        sources=list(_last_sync_sources),
    )
