"""Tests for docs sync endpoints.

TDD RED Phase: Tests written FIRST before implementation.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from httpx import AsyncClient

from apps.api.langgraph_helper.ingest.download import DownloadResult

# Patch target for ingestion pipeline (called after successful downloads)
_INGEST_PATCH = "apps.api.routers.docs.ingest_documents"

# ── POST /docs/sync tests ───────────────────────────────────────────


class TestDocsSyncEndpointExists:
    """Test that the /docs/sync route is registered."""

    @pytest.mark.asyncio
    async def test_post_docs_sync_returns_non_404(self, test_client: AsyncClient) -> None:
        """POST /docs/sync should return a non-404 status code (route exists)."""
        response = await test_client.post(
            "/docs/sync",
            headers={"X-Admin-Token": "test-admin-token"},
        )
        assert response.status_code != 404


class TestDocsSyncAdminAuth:
    """Test admin token protection on POST /docs/sync."""

    @pytest.mark.asyncio
    async def test_rejects_missing_admin_token(self, test_client: AsyncClient) -> None:
        """POST /docs/sync without X-Admin-Token should return 422."""
        response = await test_client.post("/docs/sync")
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_rejects_invalid_admin_token(self, test_client: AsyncClient) -> None:
        """POST /docs/sync with wrong token should return 403."""
        response = await test_client.post(
            "/docs/sync",
            headers={"X-Admin-Token": "wrong-token"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_accepts_valid_admin_token(self, test_client: AsyncClient) -> None:
        """POST /docs/sync with correct token should not return 403."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = b"doc content"

        with (
            patch(
                "apps.api.routers.docs.download_all_docs",
                new_callable=AsyncMock,
                return_value=[
                    DownloadResult(
                        url="https://example.com/doc.txt",
                        source="langgraph",
                        doc_type="llms.txt",
                        file_path="/tmp/langgraph_llms.txt",
                        sha256="abc123",
                        fetched_at="2025-01-01T00:00:00+00:00",
                    ),
                ],
            ),
            patch(_INGEST_PATCH, return_value=0),
        ):
            response = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )
        assert response.status_code != 403


class TestDocsSyncHappyPath:
    """Test successful sync operations."""

    @pytest.mark.asyncio
    async def test_returns_started_true(self, test_client: AsyncClient) -> None:
        """POST /docs/sync should return started=true."""
        with patch(
            "apps.api.routers.docs.download_all_docs",
            new_callable=AsyncMock,
            return_value=[],
        ):
            response = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )
        data = response.json()
        assert data["started"] is True

    @pytest.mark.asyncio
    async def test_returns_job_id(self, test_client: AsyncClient) -> None:
        """POST /docs/sync should return a non-empty job_id."""
        with patch(
            "apps.api.routers.docs.download_all_docs",
            new_callable=AsyncMock,
            return_value=[],
        ):
            response = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )
        data = response.json()
        assert "job_id" in data
        assert isinstance(data["job_id"], str)
        assert len(data["job_id"]) > 0

    @pytest.mark.asyncio
    async def test_returns_200(self, test_client: AsyncClient) -> None:
        """POST /docs/sync with valid token should return 200."""
        with patch(
            "apps.api.routers.docs.download_all_docs",
            new_callable=AsyncMock,
            return_value=[],
        ):
            response = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )
        assert response.status_code == 200


# ── GET /docs/sync/{job_id} tests ───────────────────────────────────


class TestDocsSyncStatusEndpoint:
    """Test GET /docs/sync/{job_id} for polling sync progress."""

    @pytest.mark.asyncio
    async def test_unknown_job_returns_404(self, test_client: AsyncClient) -> None:
        """GET /docs/sync/{job_id} with unknown ID should return 404."""
        response = await test_client.get("/docs/sync/nonexistent-job-id")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_route_exists_for_known_job(self, test_client: AsyncClient) -> None:
        """GET /docs/sync/{job_id} should return 200 for a real job."""
        with patch(
            "apps.api.routers.docs.download_all_docs",
            new_callable=AsyncMock,
            return_value=[],
        ):
            sync_resp = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )
        job_id = sync_resp.json()["job_id"]
        response = await test_client.get(f"/docs/sync/{job_id}")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_known_job_returns_status(self, test_client: AsyncClient) -> None:
        """After starting a sync, polling should return job status."""
        with patch(
            "apps.api.routers.docs.download_all_docs",
            new_callable=AsyncMock,
            return_value=[],
        ):
            sync_response = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )
        job_id = sync_response.json()["job_id"]

        status_response = await test_client.get(f"/docs/sync/{job_id}")
        assert status_response.status_code == 200
        data = status_response.json()
        assert data["job_id"] == job_id
        assert data["state"] in ("running", "done", "failed")

    @pytest.mark.asyncio
    async def test_completed_job_returns_done(self, test_client: AsyncClient) -> None:
        """After sync completes, status should be 'done'."""
        mock_results = [
            DownloadResult(
                url="https://example.com/doc.txt",
                source="langgraph",
                doc_type="llms.txt",
                file_path="/tmp/langgraph_llms.txt",
                sha256="abc123",
                fetched_at="2025-01-01T00:00:00+00:00",
            ),
        ]

        with (
            patch(
                "apps.api.routers.docs.download_all_docs",
                new_callable=AsyncMock,
                return_value=mock_results,
            ),
            patch(_INGEST_PATCH, return_value=0),
        ):
            sync_response = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )
        job_id = sync_response.json()["job_id"]

        status_response = await test_client.get(f"/docs/sync/{job_id}")
        data = status_response.json()
        assert data["state"] == "done"
        assert data["error"] is None

    @pytest.mark.asyncio
    async def test_failed_job_returns_failed_state(self, test_client: AsyncClient) -> None:
        """When download_all_docs raises, job state should be 'failed'."""
        with patch(
            "apps.api.routers.docs.download_all_docs",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Network down"),
        ):
            sync_response = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )
        job_id = sync_response.json()["job_id"]

        status_response = await test_client.get(f"/docs/sync/{job_id}")
        data = status_response.json()
        assert data["state"] == "failed"
        assert data["error"] is not None


# ── GET /docs/status tests ──────────────────────────────────────────


class TestDocsStatusEndpoint:
    """Test GET /docs/status for checking current sync state."""

    @pytest.mark.asyncio
    async def test_returns_non_404(self, test_client: AsyncClient) -> None:
        """GET /docs/status route should exist."""
        response = await test_client.get("/docs/status")
        assert response.status_code != 404

    @pytest.mark.asyncio
    async def test_returns_200(self, test_client: AsyncClient) -> None:
        """GET /docs/status should return 200."""
        response = await test_client.get("/docs/status")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_has_sources_field(self, test_client: AsyncClient) -> None:
        """GET /docs/status should return a sources list."""
        response = await test_client.get("/docs/status")
        data = response.json()
        assert "sources" in data
        assert isinstance(data["sources"], list)

    @pytest.mark.asyncio
    async def test_has_last_synced_at_field(self, test_client: AsyncClient) -> None:
        """GET /docs/status should return last_synced_at (null if never synced)."""
        response = await test_client.get("/docs/status")
        data = response.json()
        assert "last_synced_at" in data

    @pytest.mark.asyncio
    async def test_no_sync_returns_null_timestamp(self, test_client: AsyncClient) -> None:
        """If no sync has happened, last_synced_at should be null."""
        response = await test_client.get("/docs/status")
        data = response.json()
        assert data["last_synced_at"] is None

    @pytest.mark.asyncio
    async def test_after_sync_returns_sources(self, test_client: AsyncClient) -> None:
        """After a successful sync, sources should include download results."""
        mock_results = [
            DownloadResult(
                url="https://langchain-ai.github.io/langgraph/llms.txt",
                source="langgraph",
                doc_type="llms.txt",
                file_path="/tmp/langgraph_llms.txt",
                sha256="abc123",
                fetched_at="2025-01-01T00:00:00+00:00",
            ),
            DownloadResult(
                url="https://python.langchain.com/llms.txt",
                source="langchain",
                doc_type="llms.txt",
                file_path="/tmp/langchain_llms.txt",
                sha256="def456",
                fetched_at="2025-01-01T00:00:00+00:00",
            ),
        ]

        with (
            patch(
                "apps.api.routers.docs.download_all_docs",
                new_callable=AsyncMock,
                return_value=mock_results,
            ),
            patch(_INGEST_PATCH, return_value=0),
        ):
            await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )

        response = await test_client.get("/docs/status")
        data = response.json()
        assert data["last_synced_at"] is not None
        assert len(data["sources"]) == 2
        source_names = {s["source"] for s in data["sources"]}
        assert "langgraph" in source_names
        assert "langchain" in source_names

    @pytest.mark.asyncio
    async def test_sources_have_required_fields(self, test_client: AsyncClient) -> None:
        """Each source should have source, url, doc_type fields."""
        mock_results = [
            DownloadResult(
                url="https://langchain-ai.github.io/langgraph/llms.txt",
                source="langgraph",
                doc_type="llms.txt",
                file_path="/tmp/langgraph_llms.txt",
                sha256="abc123",
                fetched_at="2025-01-01T00:00:00+00:00",
            ),
        ]

        with (
            patch(
                "apps.api.routers.docs.download_all_docs",
                new_callable=AsyncMock,
                return_value=mock_results,
            ),
            patch(_INGEST_PATCH, return_value=0),
        ):
            await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )

        response = await test_client.get("/docs/status")
        data = response.json()
        source = data["sources"][0]
        assert source["source"] == "langgraph"
        assert source["url"] == "https://langchain-ai.github.io/langgraph/llms.txt"
        assert source["doc_type"] == "llms.txt"
        assert source["sha256"] == "abc123"
        assert source["fetched_at"] is not None


# ── Ingestion integration tests ──────────────────────────────────


class TestDocsSyncIngestion:
    """Test that sync endpoint calls ingestion after download."""

    @pytest.mark.asyncio
    async def test_calls_ingest_documents_after_download(
        self, test_client: AsyncClient
    ) -> None:
        """POST /docs/sync should call ingest_documents with download results."""
        mock_results = [
            DownloadResult(
                url="https://example.com/doc.txt",
                source="langgraph",
                doc_type="llms.txt",
                file_path="/tmp/langgraph_llms.txt",
                sha256="abc123",
                fetched_at="2025-01-01T00:00:00+00:00",
            ),
        ]

        with (
            patch(
                "apps.api.routers.docs.download_all_docs",
                new_callable=AsyncMock,
                return_value=mock_results,
            ),
            patch(_INGEST_PATCH, return_value=5) as mock_ingest,
        ):
            await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )

        mock_ingest.assert_called_once()
        call_kwargs = mock_ingest.call_args
        assert call_kwargs[0][0] == mock_results  # first positional arg

    @pytest.mark.asyncio
    async def test_does_not_call_ingest_for_empty_results(
        self, test_client: AsyncClient
    ) -> None:
        """POST /docs/sync with no successful downloads should skip ingestion."""
        with (
            patch(
                "apps.api.routers.docs.download_all_docs",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(_INGEST_PATCH, return_value=0) as mock_ingest,
        ):
            await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )

        mock_ingest.assert_not_called()

    @pytest.mark.asyncio
    async def test_does_not_call_ingest_for_all_failed(
        self, test_client: AsyncClient
    ) -> None:
        """POST /docs/sync with all failed downloads should skip ingestion."""
        mock_results = [
            DownloadResult(
                url="https://example.com/doc.txt",
                source="langgraph",
                doc_type="llms.txt",
                success=False,
                error="timeout",
            ),
        ]

        with (
            patch(
                "apps.api.routers.docs.download_all_docs",
                new_callable=AsyncMock,
                return_value=mock_results,
            ),
            patch(_INGEST_PATCH, return_value=0) as mock_ingest,
        ):
            await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )

        mock_ingest.assert_not_called()

    @pytest.mark.asyncio
    async def test_ingestion_failure_sets_job_failed(
        self, test_client: AsyncClient
    ) -> None:
        """If ingest_documents raises, sync job state should be 'failed'."""
        mock_results = [
            DownloadResult(
                url="https://example.com/doc.txt",
                source="langgraph",
                doc_type="llms.txt",
                file_path="/tmp/langgraph_llms.txt",
                sha256="abc123",
                fetched_at="2025-01-01T00:00:00+00:00",
            ),
        ]

        with (
            patch(
                "apps.api.routers.docs.download_all_docs",
                new_callable=AsyncMock,
                return_value=mock_results,
            ),
            patch(_INGEST_PATCH, side_effect=RuntimeError("Qdrant down")),
        ):
            sync_response = await test_client.post(
                "/docs/sync",
                headers={"X-Admin-Token": "test-admin-token"},
            )

        job_id = sync_response.json()["job_id"]
        status_response = await test_client.get(f"/docs/sync/{job_id}")
        data = status_response.json()
        assert data["state"] == "failed"
        assert "Qdrant down" in data["error"]
