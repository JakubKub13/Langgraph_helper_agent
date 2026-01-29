"""Tests for docs sync Pydantic models."""

import pytest
from pydantic import ValidationError


class TestDocsSourceValidFields:
    """Test DocsSource model with valid field values."""

    def test_valid_docs_source_all_fields(self) -> None:
        """DocsSource should accept all fields: source, url, doc_type, fetched_at, sha256."""
        from apps.api.models.docs import DocsSource

        source = DocsSource(
            source="langgraph",
            url="https://langchain-ai.github.io/langgraph/llms.txt",
            doc_type="llms.txt",
            fetched_at="2024-01-15T10:30:00Z",
            sha256="abc123def456",
        )

        assert source.source == "langgraph"
        assert source.url == "https://langchain-ai.github.io/langgraph/llms.txt"
        assert source.doc_type == "llms.txt"
        assert source.fetched_at == "2024-01-15T10:30:00Z"
        assert source.sha256 == "abc123def456"

    def test_docs_source_required_fields(self) -> None:
        """DocsSource should require source, url, and doc_type fields."""
        from apps.api.models.docs import DocsSource

        # Should work with just required fields (optional fields omitted)
        source = DocsSource(
            source="langchain",
            url="https://python.langchain.com/llms.txt",
            doc_type="llms-full.txt",
        )

        assert source.source == "langchain"
        assert source.url == "https://python.langchain.com/llms.txt"
        assert source.doc_type == "llms-full.txt"
        assert source.fetched_at is None
        assert source.sha256 is None

    def test_docs_source_missing_required_field(self) -> None:
        """DocsSource should raise ValidationError when required fields are missing."""
        from apps.api.models.docs import DocsSource

        with pytest.raises(ValidationError) as exc_info:
            DocsSource(source="langgraph")  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("url",) for e in errors)
        assert any(e["loc"] == ("doc_type",) for e in errors)

    def test_docs_source_serialization(self) -> None:
        """DocsSource serialization should match TypeScript DocsSource interface."""
        from apps.api.models.docs import DocsSource

        source = DocsSource(
            source="langgraph",
            url="https://langchain-ai.github.io/langgraph/llms.txt",
            doc_type="llms.txt",
            fetched_at="2024-01-15T10:30:00Z",
            sha256="abc123",
        )

        data = source.model_dump()

        assert "source" in data
        assert "url" in data
        assert "doc_type" in data
        assert "fetched_at" in data
        assert "sha256" in data
        assert data["source"] == "langgraph"
        assert data["url"] == "https://langchain-ai.github.io/langgraph/llms.txt"
        assert data["doc_type"] == "llms.txt"


class TestDocsSourceNameValidation:
    """Test DocsSourceName literal type validation."""

    def test_valid_langgraph_source(self) -> None:
        """DocsSource should accept 'langgraph' as source."""
        from apps.api.models.docs import DocsSource

        source = DocsSource(
            source="langgraph",
            url="https://example.com/llms.txt",
            doc_type="llms.txt",
        )

        assert source.source == "langgraph"

    def test_valid_langchain_source(self) -> None:
        """DocsSource should accept 'langchain' as source."""
        from apps.api.models.docs import DocsSource

        source = DocsSource(
            source="langchain",
            url="https://example.com/llms.txt",
            doc_type="llms.txt",
        )

        assert source.source == "langchain"

    def test_invalid_source_rejected(self) -> None:
        """DocsSource should reject invalid source values."""
        from apps.api.models.docs import DocsSource

        with pytest.raises(ValidationError) as exc_info:
            DocsSource(
                source="invalid_source",
                url="https://example.com/llms.txt",
                doc_type="llms.txt",
            )

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("source",) for e in errors)


class TestDocsSourceDocTypeValidation:
    """Test DocsSourceDocType literal type validation."""

    def test_valid_llms_txt_doc_type(self) -> None:
        """DocsSource should accept 'llms.txt' as doc_type."""
        from apps.api.models.docs import DocsSource

        source = DocsSource(
            source="langgraph",
            url="https://example.com/llms.txt",
            doc_type="llms.txt",
        )

        assert source.doc_type == "llms.txt"

    def test_valid_llms_full_txt_doc_type(self) -> None:
        """DocsSource should accept 'llms-full.txt' as doc_type."""
        from apps.api.models.docs import DocsSource

        source = DocsSource(
            source="langgraph",
            url="https://example.com/llms-full.txt",
            doc_type="llms-full.txt",
        )

        assert source.doc_type == "llms-full.txt"

    def test_invalid_doc_type_rejected(self) -> None:
        """DocsSource should reject invalid doc_type values."""
        from apps.api.models.docs import DocsSource

        with pytest.raises(ValidationError) as exc_info:
            DocsSource(
                source="langgraph",
                url="https://example.com/file.txt",
                doc_type="invalid.txt",
            )

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("doc_type",) for e in errors)


class TestDocsStatusResponseValidFields:
    """Test DocsStatusResponse model with valid field values."""

    def test_valid_status_with_sources(self) -> None:
        """DocsStatusResponse should accept last_synced_at, sources, and manifest_sha."""
        from apps.api.models.docs import DocsSource, DocsStatusResponse

        sources = [
            DocsSource(
                source="langgraph",
                url="https://example.com/llms.txt",
                doc_type="llms.txt",
                fetched_at="2024-01-15T10:30:00Z",
                sha256="abc123",
            ),
            DocsSource(
                source="langchain",
                url="https://example.com/llms-full.txt",
                doc_type="llms-full.txt",
                fetched_at="2024-01-15T10:31:00Z",
                sha256="def456",
            ),
        ]
        response = DocsStatusResponse(
            last_synced_at="2024-01-15T10:35:00Z",
            sources=sources,
            manifest_sha="manifest_hash_123",
        )

        assert response.last_synced_at == "2024-01-15T10:35:00Z"
        assert len(response.sources) == 2
        assert response.sources[0].source == "langgraph"
        assert response.sources[1].source == "langchain"
        assert response.manifest_sha == "manifest_hash_123"

    def test_status_null_last_synced(self) -> None:
        """DocsStatusResponse should accept null last_synced_at."""
        from apps.api.models.docs import DocsStatusResponse

        response = DocsStatusResponse(
            last_synced_at=None,
            sources=[],
            manifest_sha=None,
        )

        assert response.last_synced_at is None
        assert response.sources == []
        assert response.manifest_sha is None

    def test_status_empty_sources(self) -> None:
        """DocsStatusResponse should accept empty sources list."""
        from apps.api.models.docs import DocsStatusResponse

        response = DocsStatusResponse(
            last_synced_at="2024-01-15T10:35:00Z",
            sources=[],
        )

        assert response.last_synced_at == "2024-01-15T10:35:00Z"
        assert response.sources == []
        assert len(response.sources) == 0

    def test_status_serialization(self) -> None:
        """DocsStatusResponse serialization should match TypeScript interface."""
        from apps.api.models.docs import DocsSource, DocsStatusResponse

        sources = [
            DocsSource(
                source="langgraph",
                url="https://example.com/llms.txt",
                doc_type="llms.txt",
                fetched_at="2024-01-15T10:30:00Z",
                sha256="abc123",
            )
        ]
        response = DocsStatusResponse(
            last_synced_at="2024-01-15T10:35:00Z",
            sources=sources,
            manifest_sha="manifest_abc",
        )

        data = response.model_dump()

        assert "last_synced_at" in data
        assert "sources" in data
        assert "manifest_sha" in data
        assert data["last_synced_at"] == "2024-01-15T10:35:00Z"
        assert isinstance(data["sources"], list)
        assert len(data["sources"]) == 1
        assert data["sources"][0]["source"] == "langgraph"
        assert data["manifest_sha"] == "manifest_abc"


class TestDocsStatusResponseRequiredFields:
    """Test DocsStatusResponse required field validation."""

    def test_status_sources_required(self) -> None:
        """DocsStatusResponse should require sources field."""
        from apps.api.models.docs import DocsStatusResponse

        with pytest.raises(ValidationError) as exc_info:
            DocsStatusResponse(last_synced_at=None)  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("sources",) for e in errors)


class TestDocsSyncStartResponseValidFields:
    """Test DocsSyncStartResponse model with valid field values."""

    def test_valid_sync_start(self) -> None:
        """DocsSyncStartResponse should accept started and job_id."""
        from apps.api.models.docs import DocsSyncStartResponse

        response = DocsSyncStartResponse(
            started=True,
            job_id="job-123-abc",
        )

        assert response.started is True
        assert response.job_id == "job-123-abc"

    def test_sync_start_not_started(self) -> None:
        """DocsSyncStartResponse should accept started=False."""
        from apps.api.models.docs import DocsSyncStartResponse

        response = DocsSyncStartResponse(
            started=False,
            job_id="job-456-def",
        )

        assert response.started is False
        assert response.job_id == "job-456-def"

    def test_sync_start_requires_job_id(self) -> None:
        """DocsSyncStartResponse should require job_id field."""
        from apps.api.models.docs import DocsSyncStartResponse

        with pytest.raises(ValidationError) as exc_info:
            DocsSyncStartResponse(started=True)  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("job_id",) for e in errors)

    def test_sync_start_requires_started(self) -> None:
        """DocsSyncStartResponse should require started field."""
        from apps.api.models.docs import DocsSyncStartResponse

        with pytest.raises(ValidationError) as exc_info:
            DocsSyncStartResponse(job_id="job-123")  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("started",) for e in errors)

    def test_sync_start_serialization(self) -> None:
        """DocsSyncStartResponse serialization should match TypeScript interface."""
        from apps.api.models.docs import DocsSyncStartResponse

        response = DocsSyncStartResponse(
            started=True,
            job_id="job-789-xyz",
        )

        data = response.model_dump()

        assert "started" in data
        assert "job_id" in data
        assert data["started"] is True
        assert data["job_id"] == "job-789-xyz"


class TestDocsSyncStateTypeAlias:
    """Test DocsSyncState type alias is properly defined."""

    def test_docs_sync_state_can_be_imported(self) -> None:
        """DocsSyncState type alias should be importable from models.docs."""
        from apps.api.models.docs import DocsSyncState

        assert DocsSyncState is not None


class TestDocsSyncStatusResponseValidFields:
    """Test DocsSyncStatusResponse model with valid field values."""

    def test_valid_running_status(self) -> None:
        """DocsSyncStatusResponse should accept 'running' state."""
        from apps.api.models.docs import DocsSyncStatusResponse

        response = DocsSyncStatusResponse(
            job_id="job-123",
            state="running",
        )

        assert response.job_id == "job-123"
        assert response.state == "running"
        assert response.error is None

    def test_valid_done_status(self) -> None:
        """DocsSyncStatusResponse should accept 'done' state."""
        from apps.api.models.docs import DocsSyncStatusResponse

        response = DocsSyncStatusResponse(
            job_id="job-456",
            state="done",
        )

        assert response.job_id == "job-456"
        assert response.state == "done"
        assert response.error is None

    def test_valid_failed_status_with_error(self) -> None:
        """DocsSyncStatusResponse should accept 'failed' state with error message."""
        from apps.api.models.docs import DocsSyncStatusResponse

        response = DocsSyncStatusResponse(
            job_id="job-789",
            state="failed",
            error="Connection timeout while fetching documents",
        )

        assert response.job_id == "job-789"
        assert response.state == "failed"
        assert response.error == "Connection timeout while fetching documents"

    def test_error_optional_when_not_failed(self) -> None:
        """DocsSyncStatusResponse should allow error to be omitted when not failed."""
        from apps.api.models.docs import DocsSyncStatusResponse

        response = DocsSyncStatusResponse(
            job_id="job-abc",
            state="running",
        )

        assert response.error is None

    def test_error_can_be_set_for_any_state(self) -> None:
        """DocsSyncStatusResponse should allow error for any state (no validation)."""
        from apps.api.models.docs import DocsSyncStatusResponse

        # Error can technically be set even for done state (no business logic validation)
        response = DocsSyncStatusResponse(
            job_id="job-xyz",
            state="done",
            error="Some warning",
        )

        assert response.state == "done"
        assert response.error == "Some warning"

    def test_sync_status_serialization(self) -> None:
        """DocsSyncStatusResponse serialization should match TypeScript interface."""
        from apps.api.models.docs import DocsSyncStatusResponse

        response = DocsSyncStatusResponse(
            job_id="job-serialize-test",
            state="failed",
            error="Test error message",
        )

        data = response.model_dump()

        assert "job_id" in data
        assert "state" in data
        assert "error" in data
        assert data["job_id"] == "job-serialize-test"
        assert data["state"] == "failed"
        assert data["error"] == "Test error message"


class TestDocsSyncStatusResponseInvalidState:
    """Test DocsSyncStatusResponse rejects invalid state values."""

    def test_invalid_state_rejected(self) -> None:
        """DocsSyncStatusResponse should reject invalid state values."""
        from apps.api.models.docs import DocsSyncStatusResponse

        with pytest.raises(ValidationError) as exc_info:
            DocsSyncStatusResponse(
                job_id="job-123",
                state="invalid_state",
            )

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("state",) for e in errors)


class TestDocsSyncStatusResponseRequiredFields:
    """Test DocsSyncStatusResponse required field validation."""

    def test_job_id_required(self) -> None:
        """DocsSyncStatusResponse should require job_id field."""
        from apps.api.models.docs import DocsSyncStatusResponse

        with pytest.raises(ValidationError) as exc_info:
            DocsSyncStatusResponse(state="running")  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("job_id",) for e in errors)

    def test_state_required(self) -> None:
        """DocsSyncStatusResponse should require state field."""
        from apps.api.models.docs import DocsSyncStatusResponse

        with pytest.raises(ValidationError) as exc_info:
            DocsSyncStatusResponse(job_id="job-123")  # type: ignore[call-arg]

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("state",) for e in errors)
