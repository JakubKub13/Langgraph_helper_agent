"""Docs sync related Pydantic models."""

from typing import Literal

from pydantic import BaseModel

# Type alias for docs source names matching TypeScript DocsSourceName type
DocsSourceName = Literal["langgraph", "langchain"]

# Type alias for docs source document types matching TypeScript DocsSourceDocType type
DocsSourceDocType = Literal["llms.txt", "llms-full.txt"]

# Type alias for sync states matching TypeScript DocsSyncState type
DocsSyncState = Literal["running", "done", "failed"]


class DocsSource(BaseModel):
    """A documentation source entry.

    Attributes:
        source: The source name ('langgraph' or 'langchain')
        url: The URL of the documentation source
        doc_type: The document type ('llms.txt' or 'llms-full.txt')
        fetched_at: Optional ISO timestamp when the source was fetched
        sha256: Optional SHA256 hash of the fetched content
    """

    source: DocsSourceName
    url: str
    doc_type: DocsSourceDocType
    fetched_at: str | None = None
    sha256: str | None = None


class DocsStatusResponse(BaseModel):
    """Response for docs status endpoint.

    Attributes:
        last_synced_at: ISO timestamp of last sync, or null if never synced
        sources: List of documentation sources
        manifest_sha: Optional SHA hash of the manifest file
    """

    last_synced_at: str | None = None
    sources: list[DocsSource]
    manifest_sha: str | None = None


class DocsSyncStartResponse(BaseModel):
    """Response when starting a docs sync operation.

    Attributes:
        started: Whether the sync was successfully started
        job_id: Unique identifier for the sync job
    """

    started: bool
    job_id: str


class DocsSyncStatusResponse(BaseModel):
    """Response for checking sync job status.

    Attributes:
        job_id: Unique identifier for the sync job
        state: Current state of the sync ('running', 'done', or 'failed')
        error: Optional error message if the sync failed
    """

    job_id: str
    state: DocsSyncState
    error: str | None = None
