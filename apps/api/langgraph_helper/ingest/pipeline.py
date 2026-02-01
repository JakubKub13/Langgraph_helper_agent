"""Orchestrate the full ingestion pipeline: read → split → window → index.

Reads downloaded documentation files, processes them through the
Sentence Window RAG pipeline, and indexes them to Qdrant.  Called
by the ``POST /docs/sync`` endpoint after downloads complete.
"""

import logging
from pathlib import Path

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from apps.api.langgraph_helper.ingest.download import DownloadResult
from apps.api.langgraph_helper.ingest.indexer import (
    delete_by_doc_id,
    ensure_collection,
    index_windows,
)
from apps.api.langgraph_helper.ingest.sentence_splitter import split_into_sentences
from apps.api.langgraph_helper.ingest.window_builder import build_windows

logger = logging.getLogger(__name__)

VECTOR_DIM = 768


def _make_doc_id(result: DownloadResult) -> str:
    """Build a deterministic doc_id from source and doc_type.

    Args:
        result: A successful download result.

    Returns:
        String like ``"langgraph:llms.txt"``.
    """
    return f"{result.source}:{result.doc_type}"


def ingest_documents(
    results: list[DownloadResult],
    *,
    client: QdrantClient,
    embeddings: Embeddings,
    collection_name: str,
) -> int:
    """Ingest downloaded documentation files into Qdrant.

    For each successful :class:`DownloadResult`:

    1. Read the file content from ``result.file_path``.
    2. Generate a deterministic ``doc_id`` from source + doc_type.
    3. Split text into sentences.
    4. Build sentence windows (2 before + 3 after).
    5. Delete any existing points with the same ``doc_id``.
    6. Index the new windows to Qdrant.

    The Qdrant collection is ensured once before processing all documents.

    Args:
        results: Download results (may include failures).
        client: Qdrant client instance.
        embeddings: LangChain-compatible embeddings instance.
        collection_name: Target Qdrant collection name.

    Returns:
        Total number of points indexed across all documents.
    """
    successful = [r for r in results if r.success and r.file_path]
    if not successful:
        logger.info("No successful downloads to ingest")
        return 0

    # Ensure collection exists once before all documents
    ensure_collection(client, collection_name, vector_size=VECTOR_DIM)

    total_indexed = 0

    for result in successful:
        doc_id = _make_doc_id(result)

        # Read file content
        file_path = Path(result.file_path)  # type: ignore[arg-type]
        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as e:
            logger.error("Failed to read %s: %s", file_path, e)
            continue

        if not text.strip():
            logger.debug("Skipping %s: empty file", file_path)
            continue

        # Split into sentences
        sentences = split_into_sentences(text)
        if not sentences:
            logger.debug("Skipping %s: no sentences extracted", file_path)
            continue

        # Build sentence windows
        windows = build_windows(
            sentences,
            source_url=result.url,
            doc_id=doc_id,
        )
        if not windows:
            continue

        # Delete old version before re-indexing
        delete_by_doc_id(client, collection_name, doc_id=doc_id)

        # Index new windows
        count = index_windows(
            windows,
            collection_name,
            embeddings,
            client=client,
        )
        total_indexed += count

        logger.info(
            "Ingested document windows",
            extra={
                "window_count": count,
                "doc_id": doc_id,
                "source_url": result.url,
            },
        )

    logger.info(
        "Ingestion complete",
        extra={"total_indexed": total_indexed, "collection": collection_name},
    )
    return total_indexed
