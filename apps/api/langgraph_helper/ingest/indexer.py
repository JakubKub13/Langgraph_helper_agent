"""Index sentence windows to Qdrant.

Provides collection management and batch indexing for the
Sentence Window RAG pipeline.  Embeds individual sentences
(small, precise) and stores window_context in the payload
(rich LLM context).
"""

import logging
import uuid

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from apps.api.langgraph_helper.ingest.window_builder import SentenceWindow

logger = logging.getLogger(__name__)

BATCH_SIZE = 100


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create a Qdrant collection if it does not exist.

    Uses cosine distance for similarity search.  If the collection
    already exists, validates that the vector size matches the
    expected value.

    Args:
        client: Qdrant client instance.
        collection_name: Name of the collection to create or verify.
        vector_size: Expected embedding vector dimensionality.

    Raises:
        ValueError: If the existing collection has a different vector size.
    """
    if client.collection_exists(collection_name):
        info = client.get_collection(collection_name)
        existing_size = info.config.params.vectors.size  # type: ignore[union-attr]
        if existing_size != vector_size:
            raise ValueError(
                f"Collection '{collection_name}' vector size mismatch: "
                f"expected {vector_size}, found {existing_size}"
            )
        logger.debug("Collection '%s' already exists (size=%d)", collection_name, existing_size)
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    logger.info(
        "Created collection '%s' (size=%d, distance=cosine)",
        collection_name,
        vector_size,
    )


def index_windows(
    windows: list[SentenceWindow],
    collection_name: str,
    embeddings: Embeddings,
    *,
    client: QdrantClient,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Embed sentences and index windows to Qdrant.

    For each :class:`SentenceWindow`:

    1. Embed the **sentence** (small, precise matching).
    2. Store the full payload including **window_context**
       (rich context returned to the LLM).

    Args:
        windows: Sentence windows to index.
        collection_name: Target Qdrant collection.
        embeddings: LangChain-compatible embeddings instance.
        client: Qdrant client instance.
        batch_size: Number of points per upsert batch (default 100).

    Returns:
        Number of points indexed.
    """
    if not windows:
        return 0

    # 1. Extract sentences and embed them (NOT window_context)
    sentences = [w.sentence for w in windows]
    vectors = embeddings.embed_documents(sentences)

    # 2. Build PointStruct objects with full payload
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "sentence": window.sentence,
                "window_context": window.window_context,
                "source_url": window.source_url,
                "heading": window.heading,
                "doc_id": window.doc_id,
                "sentence_index": window.sentence_index,
            },
        )
        for vector, window in zip(vectors, windows, strict=True)
    ]

    # 3. Batch upsert to Qdrant
    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        client.upsert(collection_name=collection_name, points=batch)

    logger.info(
        "Indexed windows to Qdrant",
        extra={
            "window_count": len(points),
            "collection": collection_name,
            "batch_size": batch_size,
        },
    )
    return len(points)


def delete_by_doc_id(
    client: QdrantClient,
    collection_name: str,
    *,
    doc_id: str,
) -> None:
    """Delete all points matching a given doc_id from the collection.

    Used before re-indexing to avoid duplicate points for the same
    document.

    Args:
        client: Qdrant client instance.
        collection_name: Target Qdrant collection.
        doc_id: Document identifier to match for deletion.
    """
    client.delete(
        collection_name=collection_name,
        points_selector=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
    )
    logger.info("Deleted points with doc_id='%s' from '%s'", doc_id, collection_name)
