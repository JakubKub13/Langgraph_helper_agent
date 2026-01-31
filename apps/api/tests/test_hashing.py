"""Tests for SHA256 hashing and change detection utilities.

TDD RED Phase: Tests written FIRST before implementation.
"""

import hashlib
from pathlib import Path

import pytest

from apps.api.langgraph_helper.util.hashing import (
    ChangeDetectionResult,
    SourceHash,
    compute_file_sha256,
    compute_manifest_sha,
    compute_sha256,
    detect_changes,
    has_content_changed,
)

# ── compute_sha256 tests ────────────────────────────────────────────


class TestComputeSha256:
    """Test SHA256 hashing of raw bytes."""

    def test_returns_hex_string(self) -> None:
        """compute_sha256 should return a lowercase hex string."""
        result = compute_sha256(b"hello")
        assert isinstance(result, str)
        assert all(c in "0123456789abcdef" for c in result)

    def test_known_hash(self) -> None:
        """compute_sha256 should return the correct hash for known input."""
        expected = hashlib.sha256(b"hello world").hexdigest()
        assert compute_sha256(b"hello world") == expected

    def test_empty_bytes(self) -> None:
        """compute_sha256 should handle empty bytes."""
        expected = hashlib.sha256(b"").hexdigest()
        assert compute_sha256(b"") == expected

    def test_deterministic(self) -> None:
        """Same input should always produce the same hash."""
        content = b"deterministic test content"
        assert compute_sha256(content) == compute_sha256(content)

    def test_different_content_different_hash(self) -> None:
        """Different inputs should produce different hashes."""
        assert compute_sha256(b"abc") != compute_sha256(b"xyz")

    def test_hash_length_is_64(self) -> None:
        """SHA256 hex digest is always 64 characters."""
        assert len(compute_sha256(b"any content")) == 64


# ── compute_file_sha256 tests ───────────────────────────────────────


class TestComputeFileSha256:
    """Test SHA256 hashing of file contents."""

    def test_returns_correct_hash(self, tmp_path: Path) -> None:
        """compute_file_sha256 should hash the file content."""
        f = tmp_path / "test.txt"
        content = b"file content for hashing"
        f.write_bytes(content)
        expected = hashlib.sha256(content).hexdigest()
        assert compute_file_sha256(f) == expected

    def test_empty_file(self, tmp_path: Path) -> None:
        """compute_file_sha256 should handle empty files."""
        f = tmp_path / "empty.txt"
        f.write_bytes(b"")
        expected = hashlib.sha256(b"").hexdigest()
        assert compute_file_sha256(f) == expected

    def test_binary_file(self, tmp_path: Path) -> None:
        """compute_file_sha256 should handle binary content."""
        f = tmp_path / "binary.bin"
        content = bytes(range(256))
        f.write_bytes(content)
        expected = hashlib.sha256(content).hexdigest()
        assert compute_file_sha256(f) == expected

    def test_nonexistent_file_raises(self, tmp_path: Path) -> None:
        """compute_file_sha256 should raise FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            compute_file_sha256(tmp_path / "nonexistent.txt")

    def test_matches_compute_sha256(self, tmp_path: Path) -> None:
        """File hash should match direct bytes hash."""
        f = tmp_path / "match.txt"
        content = b"consistency check"
        f.write_bytes(content)
        assert compute_file_sha256(f) == compute_sha256(content)


# ── compute_manifest_sha tests ──────────────────────────────────────


class TestComputeManifestSha:
    """Test manifest hash computation from a list of source hashes."""

    def test_returns_hex_string(self) -> None:
        """compute_manifest_sha should return a hex digest string."""
        sources = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
            SourceHash(source="langchain", doc_type="llms.txt", sha256="bbb"),
        ]
        result = compute_manifest_sha(sources)
        assert isinstance(result, str)
        assert len(result) == 64

    def test_empty_sources(self) -> None:
        """compute_manifest_sha should handle empty list."""
        result = compute_manifest_sha([])
        assert isinstance(result, str)
        assert len(result) == 64

    def test_deterministic(self) -> None:
        """Same sources should produce the same manifest hash."""
        sources = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="abc"),
        ]
        assert compute_manifest_sha(sources) == compute_manifest_sha(sources)

    def test_order_independent(self) -> None:
        """Manifest hash should be the same regardless of source order."""
        sources_a = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
            SourceHash(source="langchain", doc_type="llms.txt", sha256="bbb"),
        ]
        sources_b = [
            SourceHash(source="langchain", doc_type="llms.txt", sha256="bbb"),
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
        ]
        assert compute_manifest_sha(sources_a) == compute_manifest_sha(sources_b)

    def test_different_hashes_produce_different_manifest(self) -> None:
        """Changing a source hash should change the manifest hash."""
        sources_a = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
        ]
        sources_b = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="bbb"),
        ]
        assert compute_manifest_sha(sources_a) != compute_manifest_sha(sources_b)

    def test_different_source_names_produce_different_manifest(self) -> None:
        """Changing source name with same hash should change manifest."""
        sources_a = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
        ]
        sources_b = [
            SourceHash(source="langchain", doc_type="llms.txt", sha256="aaa"),
        ]
        assert compute_manifest_sha(sources_a) != compute_manifest_sha(sources_b)


# ── has_content_changed tests ───────────────────────────────────────


class TestHasContentChanged:
    """Test simple hash comparison for change detection."""

    def test_same_hash_not_changed(self) -> None:
        """Identical hashes mean no change."""
        assert has_content_changed("abc123", "abc123") is False

    def test_different_hash_changed(self) -> None:
        """Different hashes mean content changed."""
        assert has_content_changed("abc123", "def456") is True

    def test_none_old_hash_is_changed(self) -> None:
        """None old hash (first download) should count as changed."""
        assert has_content_changed(None, "abc123") is True

    def test_empty_string_hashes(self) -> None:
        """Empty string hashes should compare correctly."""
        assert has_content_changed("", "") is False
        assert has_content_changed("", "abc") is True


# ── SourceHash model tests ──────────────────────────────────────────


class TestSourceHashModel:
    """Test the SourceHash Pydantic model."""

    def test_create_source_hash(self) -> None:
        """SourceHash should accept source, doc_type, sha256."""
        sh = SourceHash(source="langgraph", doc_type="llms.txt", sha256="abc123")
        assert sh.source == "langgraph"
        assert sh.doc_type == "llms.txt"
        assert sh.sha256 == "abc123"

    def test_key_property(self) -> None:
        """SourceHash.key should return (source, doc_type) tuple."""
        sh = SourceHash(source="langchain", doc_type="llms-full.txt", sha256="def456")
        assert sh.key == ("langchain", "llms-full.txt")

    def test_serialization(self) -> None:
        """SourceHash should serialize to dict."""
        sh = SourceHash(source="langgraph", doc_type="llms.txt", sha256="abc123")
        data = sh.model_dump()
        assert data["source"] == "langgraph"
        assert data["doc_type"] == "llms.txt"
        assert data["sha256"] == "abc123"


# ── ChangeDetectionResult model tests ───────────────────────────────


class TestChangeDetectionResultModel:
    """Test the ChangeDetectionResult model."""

    def test_default_empty_lists(self) -> None:
        """ChangeDetectionResult should default to empty lists."""
        result = ChangeDetectionResult()
        assert result.changed == []
        assert result.unchanged == []
        assert result.added == []
        assert result.removed == []

    def test_has_changes_true_when_changed(self) -> None:
        """has_changes should be True when any source changed."""
        result = ChangeDetectionResult(
            changed=[SourceHash(source="langgraph", doc_type="llms.txt", sha256="new")]
        )
        assert result.has_changes is True

    def test_has_changes_true_when_added(self) -> None:
        """has_changes should be True when new sources were added."""
        result = ChangeDetectionResult(
            added=[SourceHash(source="langgraph", doc_type="llms.txt", sha256="new")]
        )
        assert result.has_changes is True

    def test_has_changes_true_when_removed(self) -> None:
        """has_changes should be True when sources were removed."""
        result = ChangeDetectionResult(
            removed=[SourceHash(source="langgraph", doc_type="llms.txt", sha256="old")]
        )
        assert result.has_changes is True

    def test_has_changes_false_when_all_unchanged(self) -> None:
        """has_changes should be False when only unchanged sources exist."""
        result = ChangeDetectionResult(
            unchanged=[SourceHash(source="langgraph", doc_type="llms.txt", sha256="same")]
        )
        assert result.has_changes is False

    def test_has_changes_false_when_empty(self) -> None:
        """has_changes should be False when no sources at all."""
        result = ChangeDetectionResult()
        assert result.has_changes is False


# ── detect_changes tests ────────────────────────────────────────────


class TestDetectChanges:
    """Test full change detection between previous and current source sets."""

    def test_no_previous_all_added(self) -> None:
        """First sync: all sources should be in 'added'."""
        current = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
            SourceHash(source="langchain", doc_type="llms.txt", sha256="bbb"),
        ]
        result = detect_changes(previous=[], current=current)
        assert len(result.added) == 2
        assert result.changed == []
        assert result.unchanged == []
        assert result.removed == []

    def test_no_current_all_removed(self) -> None:
        """All previous sources removed."""
        previous = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
        ]
        result = detect_changes(previous=previous, current=[])
        assert len(result.removed) == 1
        assert result.added == []
        assert result.changed == []
        assert result.unchanged == []

    def test_same_hashes_all_unchanged(self) -> None:
        """Same hashes should produce all unchanged."""
        sources = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
            SourceHash(source="langchain", doc_type="llms.txt", sha256="bbb"),
        ]
        result = detect_changes(previous=sources, current=sources)
        assert len(result.unchanged) == 2
        assert result.changed == []
        assert result.added == []
        assert result.removed == []

    def test_hash_changed_detected(self) -> None:
        """Changed hash should land in 'changed' list."""
        previous = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="old_hash"),
        ]
        current = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="new_hash"),
        ]
        result = detect_changes(previous=previous, current=current)
        assert len(result.changed) == 1
        assert result.changed[0].sha256 == "new_hash"
        assert result.unchanged == []

    def test_mixed_changes(self) -> None:
        """Mix of changed, unchanged, added, and removed."""
        previous = [
            SourceHash(
                source="langgraph",
                doc_type="llms.txt",
                sha256="same_hash",
            ),
            SourceHash(
                source="langgraph",
                doc_type="llms-full.txt",
                sha256="old_hash",
            ),
            SourceHash(
                source="langchain",
                doc_type="llms-full.txt",
                sha256="removed_hash",
            ),
        ]
        current = [
            SourceHash(
                source="langgraph",
                doc_type="llms.txt",
                sha256="same_hash",
            ),
            SourceHash(
                source="langgraph",
                doc_type="llms-full.txt",
                sha256="new_hash",
            ),
            SourceHash(
                source="langchain",
                doc_type="llms.txt",
                sha256="added_hash",
            ),
        ]
        result = detect_changes(previous=previous, current=current)
        assert len(result.unchanged) == 1
        assert result.unchanged[0].key == ("langgraph", "llms.txt")
        assert len(result.changed) == 1
        assert result.changed[0].key == ("langgraph", "llms-full.txt")
        assert len(result.added) == 1
        assert result.added[0].key == ("langchain", "llms.txt")
        assert len(result.removed) == 1
        assert result.removed[0].key == ("langchain", "llms-full.txt")

    def test_both_empty(self) -> None:
        """Empty previous and current should produce empty result."""
        result = detect_changes(previous=[], current=[])
        assert result.has_changes is False
        assert result.changed == []
        assert result.unchanged == []
        assert result.added == []
        assert result.removed == []

    def test_result_has_changes_flag(self) -> None:
        """detect_changes result should reflect has_changes correctly."""
        previous = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="aaa"),
        ]
        current = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="bbb"),
        ]
        result = detect_changes(previous=previous, current=current)
        assert result.has_changes is True

    def test_detect_changes_uses_source_and_doc_type_as_key(self) -> None:
        """Matching should be on (source, doc_type), not sha256."""
        previous = [
            SourceHash(source="langgraph", doc_type="llms.txt", sha256="hash_a"),
        ]
        current = [
            SourceHash(source="langgraph", doc_type="llms-full.txt", sha256="hash_a"),
        ]
        result = detect_changes(previous=previous, current=current)
        # Same hash but different doc_type: one removed, one added
        assert len(result.removed) == 1
        assert len(result.added) == 1
        assert result.changed == []
        assert result.unchanged == []
