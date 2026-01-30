# Implementation Plan: Sentence Window RAG Retrieval

## Requirements Restatement

Implement the full Sentence Window RAG pipeline for the LangGraph Helper Agent:

1. **Sentence splitting** - Split documents into individual sentences using NLTK
2. **Window building** - Create context windows (2 sentences before + 3 after) around each sentence
3. **Qdrant indexing** - Embed sentences, store with `window_context` metadata in Qdrant
4. **Offline retrieval** - Query Qdrant by embedding the user question, return `window_context` (NOT the matched sentence)
5. **Online retrieval** - Web search + fetch + sentence-window processing + Qdrant hybrid
6. **Node integration** - Wire retrieval functions into LangGraph nodes + wire `generate_answer_node` to the real LLM
7. **Deduplication** - Remove overlapping windows from retrieval results

### Critical Constraints

- **Embed sentences** (small, precise matching), **return windows** (rich LLM context)
- **Offline mode**: NO web imports (`httpx`, `requests`, `urllib`, `aiohttp`) in `retrieval/offline.py` or `nodes/retrieve.py` - enforced by existing AST-parsing test
- **Same embedding model** for indexing and querying (enforced by `@lru_cache` on `get_embeddings()`)
- **Partial state updates** from all LangGraph nodes (return `dict`, never mutate state)
- **TDD mandatory**: Write tests first, then implement

---

## Current State

| File | Status | Lines |
|------|--------|-------|
| `retrieval/common.py` | TODO stub | 4 |
| `retrieval/sentence_window.py` | TODO stub | 3 |
| `retrieval/offline.py` | TODO stub | 3 |
| `retrieval/online.py` | TODO stub | 4 |
| `ingest/sentence_splitter.py` | TODO stub | 3 |
| `ingest/window_builder.py` | TODO stub | 3 |
| `ingest/indexer.py` | TODO stub | 3 |
| `ingest/download.py` | TODO stub | 3 |
| `nodes/retrieve.py` | Placeholder (empty context) | 59 |
| `nodes/generate.py` | Placeholder (hardcoded answer) | 40 |
| `util/text.py` | TODO stub | 3 |

### Already Built (no changes needed)

| File | Purpose |
|------|---------|
| `embeddings.py` | `get_embeddings()` cached factory (Gemini/Local) |
| `llm.py` | `generate_response()` with retry, citation parsing |
| `graph.py` | StateGraph with 5 nodes, conditional routing |
| `state.py` | `AgentState` TypedDict |
| `settings.py` | `qdrant_url`, `qdrant_collection`, `embedding_model` |
| `prompts.py` | System + answer prompt templates |

---

## Phase 1: Foundational Types & Text Utilities

**Goal**: Shared types and text processing used by all subsequent phases.

### Files

| File | Action | Est. Lines |
|------|--------|-----------|
| `retrieval/common.py` | Implement | ~60 |
| `util/text.py` | Implement | ~40 |
| `tests/test_retrieval_common.py` | Create | ~120 |
| `tests/test_util_text.py` | Create | ~80 |

### Changes

**`retrieval/common.py`**:
```python
class DocChunk(TypedDict):
    text: str           # window_context returned to LLM
    source_url: str     # For citations
    heading: str | None # Optional heading
    score: float        # Retrieval relevance score

def deduplicate_chunks(chunks: list[DocChunk]) -> list[DocChunk]:
    """Remove duplicate/overlapping windows, keeping highest-scored."""
    # Hash by normalized text, keep highest score
```

**`util/text.py`**:
```python
def normalize_whitespace(text: str) -> str:
    """Collapse multiple whitespace to single space, strip."""

def strip_html(html: str) -> str:
    """Remove HTML tags, return plain text using BeautifulSoup."""

def clean_text(text: str) -> str:
    """Full pipeline: strip HTML -> normalize whitespace -> strip."""
```

### Tests (TDD - write first)

- `test_doc_chunk_has_required_fields` - TypedDict structure
- `test_deduplicate_removes_exact_duplicates` - Same text, different scores
- `test_deduplicate_keeps_highest_score` - Preserves best match
- `test_deduplicate_preserves_order_by_score` - Sorted descending
- `test_deduplicate_handles_empty_list`
- `test_normalize_whitespace` - Collapses spaces, tabs, newlines
- `test_strip_html` - Removes tags, keeps text
- `test_clean_text_pipeline` - Full cleanup

### Dependencies

None (foundational layer).

---

## Phase 2: Sentence Splitting & Window Building

**Goal**: The core Sentence Window RAG data preparation pipeline.

### Files

| File | Action | Est. Lines |
|------|--------|-----------|
| `ingest/sentence_splitter.py` | Implement | ~50 |
| `ingest/window_builder.py` | Implement | ~80 |
| `tests/test_sentence_splitter.py` | Create | ~100 |
| `tests/test_window_builder.py` | Create | ~150 |

### Changes

**`ingest/sentence_splitter.py`**:
```python
def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using NLTK sent_tokenize.

    Filters out empty/whitespace-only sentences.
    Uses NLTK punkt tokenizer (downloaded in Dockerfile).
    """
    from nltk.tokenize import sent_tokenize
    sentences = sent_tokenize(text)
    return [s.strip() for s in sentences if s.strip()]
```

**`ingest/window_builder.py`**:
```python
WINDOW_BEFORE = 2
WINDOW_AFTER = 3

class SentenceWindow(TypedDict):
    sentence: str          # The individual sentence (embedded for retrieval)
    window_context: str    # Expanded context (returned to LLM)
    sentence_index: int    # Position in document
    source_url: str        # Document source URL
    heading: str | None    # Section heading

def build_window(sentences: list[str], index: int,
                 before: int = WINDOW_BEFORE, after: int = WINDOW_AFTER) -> str:
    """Build context window around sentence at index."""
    start = max(0, index - before)
    end = min(len(sentences), index + after + 1)
    return " ".join(sentences[start:end])

def build_sentence_windows(
    sentences: list[str],
    source_url: str,
    heading: str | None = None,
    doc_id: str = "",
    before: int = WINDOW_BEFORE,
    after: int = WINDOW_AFTER,
) -> list[SentenceWindow]:
    """Build SentenceWindow objects for all sentences in a document."""
```

### Tests (TDD - write first)

- `test_split_into_sentences_basic` - Simple paragraph
- `test_split_into_sentences_multiple_paragraphs` - Multi-paragraph text
- `test_split_into_sentences_filters_empty` - No empty strings
- `test_split_into_sentences_preserves_order`
- `test_split_into_sentences_handles_abbreviations` - "Dr. Smith went..."
- `test_build_window_middle_of_document` - Normal case (2 before + 3 after)
- `test_build_window_start_of_document` - Edge: fewer sentences before
- `test_build_window_end_of_document` - Edge: fewer sentences after
- `test_build_window_single_sentence` - Only one sentence
- `test_build_window_custom_before_after` - Custom window sizes
- `test_build_sentence_windows_returns_list` - Correct type
- `test_build_sentence_windows_each_has_sentence_and_window` - Required fields
- `test_build_sentence_windows_window_larger_than_sentence` - Window > sentence
- `test_build_sentence_windows_preserves_source_url`
- `test_build_sentence_windows_preserves_heading`

### Dependencies

Phase 1 (uses `util/text.py` for text cleaning before splitting).

---

## Phase 3: Offline Retrieval (Qdrant-Only)

**Goal**: Query Qdrant with embedded question, return window_context results.

### Files

| File | Action | Est. Lines |
|------|--------|-----------|
| `retrieval/offline.py` | Implement | ~80 |
| `nodes/retrieve.py` | Update offline node | ~40 |
| `tests/test_retrieval_offline.py` | Create | ~200 |
| `tests/test_nodes_retrieve.py` | Update | ~100 (additions) |

### Changes

**`retrieval/offline.py`**:
```python
"""Offline retrieval using pre-indexed Qdrant collection.

SECURITY: This module MUST NOT import httpx, requests, urllib, or aiohttp.
Only Qdrant client and embedding APIs are allowed.
"""
import logging
from qdrant_client import QdrantClient
from qdrant_client.models import ScoredPoint

from apps.api.langgraph_helper.embeddings import get_embeddings
from apps.api.langgraph_helper.retrieval.common import DocChunk, deduplicate_chunks
from apps.api.langgraph_helper.settings import get_settings

# Search configuration
DEFAULT_TOP_K = 10
DEFAULT_SCORE_THRESHOLD = 0.3

def retrieve_offline(query: str, top_k: int = DEFAULT_TOP_K) -> list[DocChunk]:
    """Retrieve relevant context from Qdrant using sentence window pattern.

    1. Embed the query using the same model as indexing
    2. Search Qdrant for nearest sentence embeddings
    3. Return window_context (NOT sentence) for each match
    4. Deduplicate overlapping windows
    """
    settings = get_settings()
    embeddings = get_embeddings()

    # Embed query
    query_vector = embeddings.embed_query(query)

    # Search Qdrant
    client = QdrantClient(url=settings.qdrant_url)
    results = client.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_vector,
        limit=top_k,
        score_threshold=DEFAULT_SCORE_THRESHOLD,
    )

    # Map to DocChunk - return window_context, NOT sentence
    chunks = [
        DocChunk(
            text=point.payload.get("window_context", point.payload.get("sentence", "")),
            source_url=point.payload.get("source_url", "unknown"),
            heading=point.payload.get("heading"),
            score=point.score,
        )
        for point in results
        if point.payload
    ]

    return deduplicate_chunks(chunks)
```

**CRITICAL**: No `httpx`, `requests`, `urllib`, or `aiohttp` imports. Existing AST test enforces this.

**`nodes/retrieve.py`** (offline node update):
```python
def retrieve_offline_node(state: AgentState) -> dict:
    question = state["question"]
    try:
        context = retrieve_offline(question)
        return {"context": [dict(c) for c in context]}
    except Exception as e:
        logger.exception("Offline retrieval failed")
        return {
            "context": [],
            "errors": state.get("errors", []) + [f"Retrieval error: {e}"],
        }
```

### Tests (TDD - write first)

**`tests/test_retrieval_offline.py`**:
- `test_retrieve_offline_returns_list_of_doc_chunks`
- `test_retrieve_offline_returns_window_context_not_sentence` - CRITICAL
- `test_retrieve_offline_includes_source_url`
- `test_retrieve_offline_deduplicates_overlapping_windows`
- `test_retrieve_offline_uses_correct_collection`
- `test_retrieve_offline_uses_same_embedding_model`
- `test_retrieve_offline_respects_top_k`
- `test_retrieve_offline_handles_empty_results`
- `test_retrieve_offline_handles_qdrant_connection_error`
- `test_retrieve_offline_filters_by_score_threshold`
- `test_retrieve_offline_module_has_no_web_imports` - AST security check

**Update `tests/test_nodes_retrieve.py`**:
- Update placeholder tests to verify real retrieval behavior
- Add: `test_retrieve_offline_node_calls_retrieval_function`
- Add: `test_retrieve_offline_node_handles_retrieval_error_gracefully`
- Add: `test_retrieve_offline_node_adds_error_to_state_on_failure`
- Keep: no-mutation test, module constraint test

### Dependencies

Phase 1 (uses `common.py` types and dedup), Phase 2 (window data exists in Qdrant).

---

## Phase 4: Generate Answer Node Integration

**Goal**: Wire `generate_answer_node` to the real LLM (`generate_response` from `llm.py`).

### Files

| File | Action | Est. Lines |
|------|--------|-----------|
| `nodes/generate.py` | Rewrite | ~50 |
| `tests/test_nodes_generate.py` | Update | ~80 (additions) |

### Changes

**`nodes/generate.py`**:
```python
"""Generate answer node for LangGraph StateGraph.

This module calls the Gemini LLM via generate_response() to produce
an answer with citations from retrieved context.
"""
import logging
from apps.api.langgraph_helper.llm import generate_response
from apps.api.langgraph_helper.state import AgentState

logger = logging.getLogger(__name__)

async def generate_answer_node(state: AgentState) -> dict:
    """Generate answer from context using Gemini LLM.

    If errors exist, returns error message without calling LLM.
    Otherwise, calls generate_response() with question + context.
    """
    if state.get("errors"):
        return {
            "answer": "I encountered an error retrieving information.",
            "citations": [],
        }

    question = state["question"]
    context = state["context"]
    messages_raw = state.get("messages")

    # Convert LangChain message objects to dicts if needed
    messages = None
    if messages_raw:
        messages = [
            {"role": getattr(m, "type", m.get("role", "user")),
             "content": getattr(m, "content", m.get("content", ""))}
            for m in messages_raw
        ] if messages_raw else None

    result = await generate_response(
        question=question,
        context=context,
        messages=messages,
    )

    return {
        "answer": result["answer"],
        "citations": result["citations"],
    }
```

**Key change**: Sync placeholder -> async node calling `await generate_response()`.

### Tests (TDD - write first)

- Update `test_generate_answer_node_placeholder_returns_placeholder_answer` -> test it calls `generate_response`
- `test_generate_answer_node_passes_question_and_context`
- `test_generate_answer_node_returns_llm_answer`
- `test_generate_answer_node_returns_llm_citations`
- `test_generate_answer_node_handles_llm_error_gracefully`
- Keep: error state test, no-mutation test, returns answer/citations keys

### Dependencies

Phase 3 (retrieval provides context to generation).

---

## Phase 5: Online Retrieval (Web Search + Qdrant)

**Goal**: Web search, fetch pages, process into sentence windows, combine with Qdrant results.

### Files

| File | Action | Est. Lines |
|------|--------|-----------|
| `retrieval/online.py` | Implement | ~150 |
| `util/http.py` | Implement | ~50 |
| `nodes/retrieve.py` | Update online node | ~30 |
| `tests/test_retrieval_online.py` | Create | ~250 |
| `tests/test_util_http.py` | Create | ~80 |

### Changes

**`util/http.py`**:
```python
async def fetch_page(url: str, timeout: float = 10.0) -> str:
    """Fetch a web page and return cleaned text."""
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(url)
        response.raise_for_status()
    return clean_text(response.text)  # Uses util/text.py
```

**`retrieval/online.py`**:
```python
async def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web using DuckDuckGo (or Tavily if API key available)."""

async def fetch_and_process(urls: list[str]) -> list[DocChunk]:
    """Fetch pages, split into sentences, build windows, return as DocChunks."""

async def retrieve_online(query: str, top_k: int = DEFAULT_TOP_K) -> list[DocChunk]:
    """Combined online retrieval: web search + fetch + Qdrant."""
    # 1. Web search for URLs
    # 2. Fetch and process top pages
    # 3. Query Qdrant (same as offline)
    # 4. Combine and deduplicate
    # 5. Return ranked results
```

**`nodes/retrieve.py`** (online node update):
```python
async def retrieve_online_node(state: AgentState) -> dict:
    question = state["question"]
    try:
        context = await retrieve_online(question)
        return {"context": [dict(c) for c in context]}
    except Exception as e:
        logger.exception("Online retrieval failed")
        return {
            "context": [],
            "errors": state.get("errors", []) + [f"Online retrieval error: {e}"],
        }
```

### Tests (TDD - write first)

- `test_web_search_returns_urls`
- `test_web_search_uses_tavily_when_key_available`
- `test_web_search_falls_back_to_duckduckgo`
- `test_fetch_and_process_returns_doc_chunks`
- `test_fetch_and_process_handles_fetch_errors`
- `test_retrieve_online_combines_web_and_qdrant`
- `test_retrieve_online_deduplicates_results`
- `test_retrieve_online_handles_web_failure_falls_back_to_qdrant`
- `test_retrieve_online_node_calls_retrieval`
- `test_retrieve_online_node_handles_error_gracefully`

### Dependencies

Phase 1-3 (reuses `common.py`, `sentence_splitter.py`, `window_builder.py`, offline retrieval).

---

## Phase 6: Document Ingestion Pipeline

**Goal**: Download docs, split, build windows, embed, and index to Qdrant.

### Files

| File | Action | Est. Lines |
|------|--------|-----------|
| `ingest/download.py` | Implement | ~60 |
| `ingest/indexer.py` | Implement | ~100 |
| `tests/test_ingest_download.py` | Create | ~100 |
| `tests/test_ingest_indexer.py` | Create | ~150 |

### Changes

**`ingest/download.py`**:
```python
async def download_doc(url: str, output_dir: str) -> str:
    """Download a single document and save to output_dir."""

async def download_docs(urls: list[str], output_dir: str) -> list[str]:
    """Download multiple documents concurrently."""
```

**`ingest/indexer.py`**:
```python
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

def ensure_collection(client: QdrantClient, collection_name: str,
                      vector_size: int) -> None:
    """Create Qdrant collection if it doesn't exist."""

def index_windows(
    windows: list[SentenceWindow],
    collection_name: str,
    embeddings: Embeddings,
    qdrant_url: str,
    batch_size: int = 100,
) -> int:
    """Embed sentences and index windows to Qdrant.

    For each window:
    1. Embed the SENTENCE (small, precise matching)
    2. Store full payload with window_context (rich LLM context)

    Returns:
        Number of points indexed.
    """
    client = QdrantClient(url=qdrant_url)
    ensure_collection(client, collection_name, vector_size)

    # Batch embed sentences
    sentences = [w["sentence"] for w in windows]
    vectors = embeddings.embed_documents(sentences)

    # Build Qdrant points
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "sentence": w["sentence"],
                "window_context": w["window_context"],
                "source_url": w["source_url"],
                "heading": w.get("heading"),
                "doc_id": w.get("doc_id", ""),
                "sentence_index": w["sentence_index"],
            },
        )
        for vector, w in zip(vectors, windows)
    ]

    # Upsert in batches
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(collection_name=collection_name, points=batch)

    return len(points)
```

### Tests (TDD - write first)

- `test_download_doc_saves_file`
- `test_download_doc_handles_network_error`
- `test_download_docs_concurrent`
- `test_ensure_collection_creates_new`
- `test_ensure_collection_skips_existing`
- `test_index_windows_embeds_sentences_not_windows` - CRITICAL
- `test_index_windows_stores_window_context_in_payload`
- `test_index_windows_stores_source_url`
- `test_index_windows_batches_correctly`
- `test_index_windows_returns_count`

### Dependencies

Phase 2 (uses `sentence_splitter.py` and `window_builder.py` to prepare data).

---

## Dependency Graph

```
Phase 1: Types & Utils           (no dependencies)
    |
    v
Phase 2: Split & Window Build   (depends on Phase 1)
    |
    v
Phase 3: Offline Retrieval      (depends on Phase 1, 2)
    |
    v
Phase 4: Generate Node          (depends on Phase 3)
    |
    v
Phase 5: Online Retrieval       (depends on Phase 1, 2, 3)
    |
    v
Phase 6: Ingestion Pipeline     (depends on Phase 2)

Note: Phase 6 can run in parallel with Phases 3-5
```

```
Phase 1 ──> Phase 2 ──> Phase 3 ──> Phase 4
                |            |
                |            └──> Phase 5
                |
                └──> Phase 6 (parallel)
```

---

## Risks

### HIGH

- **Embedding dimension mismatch**: If Qdrant collection was created with a different embedding model, search will fail silently (cosine similarity returns garbage). **Mitigation**: `ensure_collection()` validates vector size matches embedding model output dimension.

- **NLTK punkt data missing**: `sent_tokenize` requires `punkt` tokenizer data. **Mitigation**: Already downloaded in Dockerfile (`RUN python -m nltk.downloader punkt`). Add runtime check with clear error message.

### MEDIUM

- **Qdrant connection failures**: Network issues between API container and Qdrant container. **Mitigation**: Error handling in retrieval nodes with errors added to state (graph continues with empty context).

- **Existing test breakage**: Placeholder tests assert `result["context"] == []` and `result["answer"] == "placeholder answer"`. **Mitigation**: Update tests in the same phase as the implementation change. Old placeholder assertions become real behavior tests.

- **Async/sync node mismatch**: `generate_answer_node` becomes async, graph must handle this. **Mitigation**: LangGraph's `ainvoke()` handles both sync and async nodes natively.

### LOW

- **Window overlap**: Multiple retrieved sentences from same document produce overlapping windows. **Mitigation**: `deduplicate_chunks()` with text hash dedup.

- **Large document memory**: Very long documents produce many sentence windows. **Mitigation**: Process in streaming fashion, batch Qdrant upserts.

---

## Files Summary (All Changes)

### New Files (12)

| File | Phase | Purpose |
|------|-------|---------|
| `tests/test_retrieval_common.py` | 1 | DocChunk + dedup tests |
| `tests/test_util_text.py` | 1 | Text utility tests |
| `tests/test_sentence_splitter.py` | 2 | Sentence splitting tests |
| `tests/test_window_builder.py` | 2 | Window building tests |
| `tests/test_retrieval_offline.py` | 3 | Offline retrieval tests |
| `tests/test_retrieval_online.py` | 5 | Online retrieval tests |
| `tests/test_util_http.py` | 5 | HTTP utility tests |
| `tests/test_ingest_download.py` | 6 | Download tests |
| `tests/test_ingest_indexer.py` | 6 | Indexer tests |
| `spec/sentence-window-rag-retrieval.md` | - | This plan |

### Modified Files (10)

| File | Phase | Changes |
|------|-------|---------|
| `retrieval/common.py` | 1 | DocChunk + deduplicate_chunks() |
| `util/text.py` | 1 | normalize_whitespace, strip_html, clean_text |
| `ingest/sentence_splitter.py` | 2 | split_into_sentences() |
| `ingest/window_builder.py` | 2 | SentenceWindow, build_window(), build_sentence_windows() |
| `retrieval/offline.py` | 3 | retrieve_offline() |
| `nodes/retrieve.py` | 3, 5 | Wire real retrieval into nodes |
| `nodes/generate.py` | 4 | Wire real LLM generation |
| `retrieval/online.py` | 5 | retrieve_online() |
| `util/http.py` | 5 | fetch_page() |
| `ingest/download.py` | 6 | download_doc(), download_docs() |
| `ingest/indexer.py` | 6 | ensure_collection(), index_windows() |
| `tests/test_nodes_retrieve.py` | 3, 5 | Update placeholder tests |
| `tests/test_nodes_generate.py` | 4 | Update placeholder tests |

### Unchanged Files

| File | Reason |
|------|--------|
| `embeddings.py` | Already complete - provides get_embeddings() |
| `llm.py` | Already complete - provides generate_response() |
| `graph.py` | Already complete - graph structure unchanged |
| `state.py` | Already complete - AgentState unchanged |
| `settings.py` | Already complete - has qdrant_url, qdrant_collection |
| `prompts.py` | Already complete - system + answer prompts |
| `routers/chat.py` | Already complete - invokes graph |
| `models/chat.py` | Already complete - request/response models |
| `main.py` | Already complete - app setup |

---

## Verification Checklist (Per Phase)

After each phase:

- [ ] All new tests written FIRST (RED)
- [ ] Implementation makes tests pass (GREEN)
- [ ] `uv run pyright apps/api/` - 0 errors
- [ ] `uv run ruff check apps/api/` - all passed
- [ ] `uv run pytest apps/api/tests/` - all passed
- [ ] `uv run pytest --cov=apps/api --cov-report=term-missing` - 80%+ coverage
- [ ] No hardcoded secrets
- [ ] No `print()` statements (use `logging`)
- [ ] Type hints on all functions
- [ ] Files under 400 lines

---

## Implementation Order (Recommended)

```
1. Phase 1: Types & Utils          (~2 files source + 2 test files)
2. Phase 2: Split & Window         (~2 files source + 2 test files)
3. Phase 3: Offline Retrieval      (~2 files source + 2 test files)
4. Phase 4: Generate Node          (~1 file source + 1 test file)
5. Phase 5: Online Retrieval       (~3 files source + 2 test files)
6. Phase 6: Ingestion Pipeline     (~2 files source + 2 test files)
```

Each phase produces working, tested code. Phases 3+4 together give a functional end-to-end offline pipeline. Phase 5 extends to online. Phase 6 provides the data loading capability.

---

**WAITING FOR CONFIRMATION**: Proceed with implementation? (yes / no / modify)

Options:
- `yes` - Start with Phase 1 using TDD workflow
- `modify: <changes>` - Adjust the plan
- `skip phase X` - Skip specific phases
- `phases 1-4 only` - Implement offline pipeline only (no online/ingestion)
