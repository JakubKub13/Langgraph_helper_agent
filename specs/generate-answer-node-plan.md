# Implementation Plan: Update `generate_answer_node` with Real LLM & Citation Extraction

> Epic 3.7 — Final two tasks to complete Phase 3 RAG Implementation

## Requirements

1. **Replace placeholder `generate_answer_node`** with a real async LLM call via `generate_response()` from `llm.py`
2. **Implement citation enrichment** using context metadata (`heading` -> `title`)

### Acceptance Criteria

- `generate_answer_node` calls `generate_response()` from `llm.py` with correct arguments
- Node passes `state["question"]`, `state["context"]`, and `state["messages"]` to the LLM
- Node is `async` (since `generate_response()` is async and uses `await llm.ainvoke()`)
- Citations are extracted from LLM response text via `parse_citations()`
- Citations are enriched with `heading` as `title` from context metadata when `source_url` matches
- Error handling preserved: if errors exist in state, return error message without calling LLM
- Node does not mutate input state (returns partial update only)
- All existing tests updated; new tests cover real LLM integration (with mocked LLM)
- No regressions in other test suites

---

## Phase Summary

| Phase | Focus | Files |
|-------|-------|-------|
| 1 | TDD RED — Write failing tests for new node behavior | `test_nodes_generate.py` |
| 2 | Message format helper — Convert LangChain objects to dicts | `nodes/generate.py`, `test_nodes_generate.py` |
| 3 | Citation enrichment helper | `nodes/generate.py`, `test_nodes_generate.py` |
| 4 | Implement real `generate_answer_node` (TDD GREEN) | `nodes/generate.py` |
| 5 | Update integration tests — Add LLM mock, fix assertions | `test_graph_integration.py`, `test_graph.py`, `test_router_chat.py` |

---

## Phase 1: TDD RED — Write Failing Tests

**File:** `apps/api/tests/test_nodes_generate.py`

**Changes:**
- Remove `test_generate_answer_node_placeholder_returns_placeholder_answer` (asserts placeholder behavior)
- Convert all test methods to `async` with `@pytest.mark.asyncio`
- Add mock of `generate_response` from `llm.py` to isolate node logic from LLM
- New test cases:
  1. `test_calls_generate_response_with_correct_args` — Verify node passes question, context, messages
  2. `test_returns_llm_answer_from_generate_response` — Verify node returns answer string
  3. `test_returns_citations_from_generate_response` — Verify node returns citations
  4. `test_enriches_citations_with_heading_as_title` — Matching URL gets heading as title
  5. `test_citations_without_matching_context_have_no_title` — Non-matching URL has `title: None`
  6. `test_handles_generate_response_error_gracefully` — Error answer propagated
  7. `test_skips_llm_call_when_errors_exist` — Existing behavior preserved
  8. `test_does_not_call_generate_response_when_errors_exist` — Verify no LLM call on errors
  9. `test_returns_partial_update_with_answer_and_citations` — Only `answer` and `citations` keys
  10. `test_does_not_mutate_input_state` — Immutability test (now async)
  11. `test_passes_conversation_history_to_generate_response` — Multi-turn messages passed
  12. `test_handles_empty_context` — Node works with empty context list

---

## Phase 2: Message Format Conversion Helper

**File:** `apps/api/langgraph_helper/nodes/generate.py`

**Problem:** The `messages` field in `AgentState` uses the `add_messages` reducer, which converts dict messages into LangChain `BaseMessage` objects (`HumanMessage`, `AIMessage`, `SystemMessage`). However, `generate_response()` in `llm.py` calls `build_llm_messages()` which expects `list[dict]` with `role` and `content` keys.

**Implementation:**
- Add `_messages_to_dicts(messages: list) -> list[dict]` helper:
  - `HumanMessage` (type="human") -> `{"role": "user", "content": ...}`
  - `AIMessage` (type="ai") -> `{"role": "assistant", "content": ...}`
  - `SystemMessage` (type="system") -> `{"role": "system", "content": ...}`
  - Plain dicts pass through unchanged

**Tests (in `test_nodes_generate.py`):**
1. `test_messages_to_dicts_converts_human_message`
2. `test_messages_to_dicts_converts_ai_message`
3. `test_messages_to_dicts_converts_system_message`
4. `test_messages_to_dicts_passes_through_dicts`
5. `test_messages_to_dicts_handles_mixed_types`

---

## Phase 3: Citation Enrichment Helper

**File:** `apps/api/langgraph_helper/nodes/generate.py`

**Implementation:**
- Add `_enrich_citations(citations: list[dict], context: list[dict]) -> list[dict]`:
  - Build `dict[str, str | None]` mapping `source_url` -> `heading` from context
  - For each citation, look up `source_url` in mapping
  - If found, set `title` to heading value
  - Return enriched citation list

**Tests (in `test_nodes_generate.py`):**
1. `test_enrich_citations_adds_title_from_context_heading`
2. `test_enrich_citations_no_match_leaves_title_none`
3. `test_enrich_citations_deduplicates_context_urls`
4. `test_enrich_citations_handles_empty_citations`
5. `test_enrich_citations_handles_empty_context`
6. `test_enrich_citations_handles_none_heading`

---

## Phase 4: Implement Real `generate_answer_node` (TDD GREEN)

**File:** `apps/api/langgraph_helper/nodes/generate.py`

**Changes:**
1. Make `generate_answer_node` async: `async def generate_answer_node(state: AgentState) -> dict`
2. Import `generate_response` from `apps.api.langgraph_helper.llm`
3. Keep early-return guard: if `state.get("errors")` is truthy, return error message with empty citations
4. Convert messages via `_messages_to_dicts(state["messages"])`
5. Call `await generate_response(question=state["question"], context=state["context"], messages=converted_messages)`
6. Enrich citations via `_enrich_citations(result["citations"], state["context"])`
7. Return `{"answer": result["answer"], "citations": enriched_citations}`
8. Add structured logging

**Key:** Node does NOT instantiate LLM or handle retries — all encapsulated in `generate_response()`.

---

## Phase 5: Update Integration Tests

### `apps/api/tests/test_graph_integration.py`
- Add mock for `generate_response` in shared fixture
- Mock returns: `{"answer": "LangGraph is a framework. [Source: http://example.com]", "citations": [{"source_url": "http://example.com"}]}`
- Update all `"placeholder answer"` assertions
- Rename `TestGraphPlaceholderBehavior` -> `TestGraphBehavior`

### `apps/api/tests/test_graph.py`
- Add LLM mock so graph-level tests don't require real API key

### `apps/api/tests/test_router_chat.py`
- Add mock for `apps.api.langgraph_helper.nodes.generate.generate_response`
- `TestChatEndpointCitationMapping` tests already mock `langgraph_app.ainvoke` directly (unaffected)

---

## Files Changed

| File | Action |
|------|--------|
| `apps/api/langgraph_helper/nodes/generate.py` | **Rewrite** — async node, message conversion, citation enrichment |
| `apps/api/tests/test_nodes_generate.py` | **Rewrite** — async tests with mocked `generate_response` (~20 tests) |
| `apps/api/tests/test_graph_integration.py` | **Update** — add LLM mock, update assertions |
| `apps/api/tests/test_graph.py` | **Update** — add LLM mock |
| `apps/api/tests/test_router_chat.py` | **Update** — add LLM mock for happy-path tests |

## Files That Must NOT Change

| File | Reason |
|------|--------|
| `llm.py` | Already complete with `generate_response()`, retry, citation parsing |
| `prompts.py` | Already complete |
| `state.py` | No changes needed |
| `graph.py` | Graph wiring unchanged; LangGraph handles async nodes |
| `nodes/retrieve.py` | Already updated |
| `nodes/finalize.py` | Passthrough, unchanged |
| `retrieval/common.py` | `DocChunk` unchanged |
| `models/chat.py` | `Citation` model already has `title` field |

---

## Dependency Order

```
Phase 1 (TDD tests)
    |
    v
Phase 2 (message format helper + tests)
Phase 3 (citation enrichment helper + tests)
    |
    v
Phase 4 (implement generate_answer_node — wires Phases 2 & 3)
    |
    v
Phase 5 (update integration tests)
```

---

## Risk Assessment

### HIGH
- **LangChain message object conversion** — `add_messages` reducer transforms dicts into `HumanMessage`/`AIMessage` objects. If conversion helper doesn't handle all types, node breaks at runtime. **Mitigation:** Thorough unit tests for the conversion helper.

### MEDIUM
- **Integration test brittleness** — Many tests assert `"placeholder answer"`. Shared LLM mock fixture keeps assertions consistent. **Mitigation:** Use shared fixture.
- **Async node change** — LangGraph handles async nodes transparently with `ainvoke()`. Chat router already uses `await app.ainvoke()`. **Mitigation:** No change needed to graph wiring.

### LOW
- **Citation URL mismatch** — Unmatched URLs get `title: None` (acceptable, matches `Citation` model's optional field).
- **Test count increase** — ~20 new test cases. No risk, just review scope.
