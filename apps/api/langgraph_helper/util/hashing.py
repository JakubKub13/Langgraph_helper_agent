"""SHA256 hashing and change detection utilities.

Provides functions for computing content hashes and detecting changes
between documentation sync operations.
"""

import hashlib
import logging
from pathlib import Path

from pydantic import BaseModel

from apps.api.models.docs import DocsSourceDocType, DocsSourceName

logger = logging.getLogger(__name__)


# ── Models ───────────────────────────────────────────────────────────


class SourceHash(BaseModel):
    """A source identifier paired with its content hash.

    Attributes:
        source: The documentation source name.
        doc_type: The document type.
        sha256: The SHA256 hex digest of the content.
    """

    source: DocsSourceName
    doc_type: DocsSourceDocType
    sha256: str

    @property
    def key(self) -> tuple[DocsSourceName, DocsSourceDocType]:
        """Return the (source, doc_type) identity key."""
        return (self.source, self.doc_type)


class ChangeDetectionResult(BaseModel):
    """Result of comparing previous and current source hashes.

    Attributes:
        changed: Sources whose content hash changed.
        unchanged: Sources whose content hash remained the same.
        added: Sources present in current but not in previous.
        removed: Sources present in previous but not in current.
    """

    changed: list[SourceHash] = []
    unchanged: list[SourceHash] = []
    added: list[SourceHash] = []
    removed: list[SourceHash] = []

    @property
    def has_changes(self) -> bool:
        """Return True if any source was changed, added, or removed."""
        return bool(self.changed or self.added or self.removed)


# ── Hashing functions ────────────────────────────────────────────────


def compute_sha256(content: bytes) -> str:
    """Compute SHA256 hex digest of raw bytes.

    Args:
        content: Raw bytes to hash.

    Returns:
        64-character lowercase hex digest string.
    """
    return hashlib.sha256(content).hexdigest()


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA256 hex digest of a file's contents.

    Args:
        file_path: Path to the file to hash.

    Returns:
        64-character lowercase hex digest string.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    content = file_path.read_bytes()
    return compute_sha256(content)


def compute_manifest_sha(sources: list[SourceHash]) -> str:
    """Compute a combined SHA256 hash of all source hashes.

    Produces a deterministic manifest hash regardless of input order by
    sorting sources by their (source, doc_type) key before hashing.

    Args:
        sources: List of SourceHash objects.

    Returns:
        64-character lowercase hex digest string.
    """
    sorted_sources = sorted(sources, key=lambda s: s.key)
    combined = "|".join(f"{s.source}:{s.doc_type}:{s.sha256}" for s in sorted_sources)
    return compute_sha256(combined.encode("utf-8"))


# ── Change detection ─────────────────────────────────────────────────


def has_content_changed(old_sha256: str | None, new_sha256: str) -> bool:
    """Check if content has changed based on SHA256 comparison.

    Args:
        old_sha256: Previous hash (None if first download).
        new_sha256: Current hash.

    Returns:
        True if content changed or was never seen before.
    """
    if old_sha256 is None:
        return True
    return old_sha256 != new_sha256


def detect_changes(
    previous: list[SourceHash],
    current: list[SourceHash],
) -> ChangeDetectionResult:
    """Detect changes between previous and current source hash sets.

    Compares sources by their (source, doc_type) key. Categorises each
    source as changed, unchanged, added, or removed.

    Args:
        previous: Source hashes from the last sync.
        current: Source hashes from the new sync.

    Returns:
        ChangeDetectionResult with categorised sources.
    """
    prev_map: dict[tuple[DocsSourceName, DocsSourceDocType], SourceHash] = {
        s.key: s for s in previous
    }
    curr_map: dict[tuple[DocsSourceName, DocsSourceDocType], SourceHash] = {
        s.key: s for s in current
    }

    changed: list[SourceHash] = []
    unchanged: list[SourceHash] = []
    added: list[SourceHash] = []
    removed: list[SourceHash] = []

    # Check current sources against previous
    for key, curr in curr_map.items():
        prev = prev_map.get(key)
        if prev is None:
            added.append(curr)
        elif has_content_changed(prev.sha256, curr.sha256):
            changed.append(curr)
        else:
            unchanged.append(curr)

    # Find removed sources
    for key, prev in prev_map.items():
        if key not in curr_map:
            removed.append(prev)

    return ChangeDetectionResult(
        changed=changed,
        unchanged=unchanged,
        added=added,
        removed=removed,
    )
