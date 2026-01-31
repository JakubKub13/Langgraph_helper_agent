# Implementation Plan: TypeScript API Client with Fetch Wrappers

## Requirements Restatement

Build a fully typed TypeScript API client in `apps/web/lib/api.ts` that provides fetch wrappers for every backend endpoint exposed by the FastAPI application. The file currently exists as a two-line placeholder (`// API client for backend communication` / `// TODO: Implement fetch wrappers`). It must be implemented from scratch.

### What Must Be Built

1. **`ApiError` class** -- A custom error class for typed HTTP error handling, carrying status code, message, and optional response body.
2. **`fetchApi` base helper** -- A private generic function that centralizes all fetch logic: base URL resolution, headers, response status checking, JSON parsing, and error construction.
3. **Four typed endpoint wrappers:**
   - `chat(mode, messages)` -- POST /chat
   - `getDocsStatus()` -- GET /docs/status
   - `syncDocs(adminToken)` -- POST /docs/sync (with X-Admin-Token header)
   - `getSyncStatus(jobId)` -- GET /docs/sync/{jobId}
4. **Test file `apps/web/lib/api.test.ts`** -- Comprehensive tests covering happy paths, error paths, network failures, and base URL configuration.

### Acceptance Criteria

- All four endpoint wrappers are exported and callable.
- `ApiError` is exported for error discrimination in consuming components.
- The base URL reads from `process.env.NEXT_PUBLIC_API_BASE_URL` with a fallback to `"http://localhost:8000"`.
- Every request sets `Content-Type: application/json` for POST requests.
- Non-2xx responses throw `ApiError` with the HTTP status code and parsed error detail.
- Network errors (fetch rejection) throw `ApiError` with status 0 and a descriptive message.
- JSON parse failures on responses throw `ApiError` with a clear message.
- TypeScript strict mode is satisfied -- no `any` types.
- All tests pass with at least 80% coverage on `api.ts`.
- The implementation matches the backend API contract exactly (verified against Pydantic models and FastAPI router definitions).

---

## Codebase Analysis

### Current State of `apps/web/lib/api.ts`

```typescript
// API client for backend communication
// TODO: Implement fetch wrappers
```

Two-line placeholder. Completely empty.

### TypeScript Types Already Defined (`apps/web/lib/types.ts`)

All required request/response types already exist and match the backend Pydantic models exactly:

| TypeScript Type | Backend Pydantic Model | Used By |
|-----------------|----------------------|---------|
| `ChatMode` | `ChatMode` (Literal["offline", "online"]) | `chat()` |
| `ChatRole` | `ChatRole` (Literal["system", "user", "assistant"]) | `ChatMessage` |
| `ChatMessage` | `ChatMessage` (role + content) | `chat()` |
| `ChatRequest` | `ChatRequest` (mode + messages) | `chat()` |
| `ChatResponse` | `ChatResponse` (answer + citations) | `chat()` return |
| `Citation` | `Citation` (source_url, title?, line_range?) | `ChatResponse` |
| `DocsStatusResponse` | `DocsStatusResponse` (last_synced_at, sources, manifest_sha?) | `getDocsStatus()` return |
| `DocsSyncStartResponse` | `DocsSyncStartResponse` (started + job_id) | `syncDocs()` return |
| `DocsSyncStatusResponse` | `DocsSyncStatusResponse` (job_id, state, error?) | `getSyncStatus()` return |
| `DocsSyncState` | `DocsSyncState` (Literal["running", "done", "failed"]) | `DocsSyncStatusResponse` |
| `DocsSource` | `DocsSource` (source, url, doc_type, fetched_at?, sha256?) | `DocsStatusResponse` |
| `DocsSourceName` | `DocsSourceName` (Literal["langgraph", "langchain"]) | `DocsSource` |
| `DocsSourceDocType` | `DocsSourceDocType` (Literal["llms.txt", "llms-full.txt"]) | `DocsSource` |

No new types need to be created in `types.ts`. The `ApiError` class belongs in `api.ts` since it is specific to the API client.

### Backend API Contract (from router files and Pydantic models)

#### `POST /chat` (apps/api/routers/chat.py)

- **Request body:** `{ mode: "offline"|"online", messages: [{ role, content }] }`
  - `messages`: min 1, max 100 items
  - `content`: max 10,000 characters
- **Response 200:** `{ answer: string, citations: [{ source_url, title?, line_range? }] }`
- **Response 500:** `{ detail: "An error occurred processing your request. Please try again." }`
- **Response 422:** FastAPI validation error (malformed request)
- **Content-Type:** application/json

#### `GET /docs/status` (apps/api/routers/docs.py)

- **Request:** No body, no auth
- **Response 200:** `{ last_synced_at: string|null, sources: DocsSource[], manifest_sha?: string }`

#### `POST /docs/sync` (apps/api/routers/docs.py)

- **Request:** No body
- **Required header:** `X-Admin-Token: <token>`
- **Response 200:** `{ started: true, job_id: string }`
- **Response 403:** `{ detail: "Invalid admin token" }`
- **Response 422:** Missing X-Admin-Token header

#### `GET /docs/sync/{job_id}` (apps/api/routers/docs.py)

- **Request:** job_id as path parameter
- **Response 200:** `{ job_id: string, state: "running"|"done"|"failed", error?: string }`
- **Response 404:** `{ detail: "Sync job {job_id} not found" }`

### CORS Configuration (apps/api/main.py)

- `allow_origins`: from `CORS_ORIGINS` env var (default `http://localhost:3000`)
- `allow_methods`: `["GET", "POST", "OPTIONS"]`
- `allow_headers`: `["Content-Type", "X-Admin-Token"]`
- `allow_credentials`: true

The `X-Admin-Token` header is explicitly allowed in CORS, so the frontend can send it without preflight issues blocking it.

### Frontend Configuration

- `NEXT_PUBLIC_API_BASE_URL` env var is passed via Docker Compose (default: `http://localhost:8000`)
- TypeScript strict mode is enabled in `tsconfig.json`
- Path alias `@/*` maps to `./*` in tsconfig
- No test runner is currently installed (no vitest or jest in `package.json`)
- No existing test files in the web app (only node_modules test files)

### Downstream Consumers

The following placeholder components will eventually import from `api.ts`:

- `components/ChatShell.tsx` -- Will use `chat()` via `useChat` hook
- `components/SyncDocsButton.tsx` -- Will use `syncDocs()` and `getSyncStatus()`
- `hooks/useChat.ts` -- Will use `chat()` and `ApiError`

None of these currently import from `api.ts` -- they are all TODO placeholders. The API client is a foundational dependency with no consumers yet, so it can be implemented in isolation.

---

## Phase 1: Test Infrastructure Setup

**Goal:** Install vitest and configure the test runner so we can write tests first (TDD).

**Rationale:** The `package.json` currently has no test runner. Tests cannot be written without this infrastructure. This phase must come first per the project's TDD mandate.

### Files

| File | Path | Action |
|------|------|--------|
| package.json | `/Users/phantomghost/Desktop/Opsfleet/apps/web/package.json` | Add devDependencies + test scripts |
| vitest.config.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/vitest.config.ts` | Create |
| vitest.setup.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/vitest.setup.ts` | Create |

### Changes

#### `package.json`

Add to `devDependencies`:
- `vitest` -- test runner
- `@vitest/coverage-v8` -- coverage provider
- `jsdom` -- DOM environment for testing

Add to `scripts`:
- `"test": "vitest run"` -- single run
- `"test:watch": "vitest"` -- watch mode
- `"test:coverage": "vitest run --coverage"` -- with coverage report

Note: `@testing-library/react`, `@testing-library/jest-dom`, and `@testing-library/user-event` are NOT needed for this plan. They are needed later for component testing (Phase 3+ of the chat-ui-plan). This plan only tests pure TypeScript functions, which need only vitest + jsdom.

#### `vitest.config.ts`

- Import `defineConfig` from `vitest/config`
- Set `test.environment` to `"jsdom"` (needed because `api.ts` uses `fetch` which exists in the DOM/jsdom environment)
- Set `test.globals` to `true` (enables global `describe`/`it`/`expect` without imports)
- Set `test.setupFiles` to `["./vitest.setup.ts"]`
- Configure `resolve.alias` to map `@/*` to `./*` matching the tsconfig paths
- Set coverage thresholds: 80% for statements, branches, functions, and lines

#### `vitest.setup.ts`

- Minimal setup file
- No special setup needed for `api.test.ts` since we only mock `fetch` via `vi.fn()`
- Reserve this file for future setup (e.g., `@testing-library/jest-dom` matchers when component tests are added)

### Tests

No tests in this phase -- this phase creates the infrastructure for tests.

### Verification

```bash
cd apps/web && npm install && npm test -- --passWithNoTests
```

---

## Phase 2: Write Tests First (TDD Red Phase)

**Goal:** Write the complete test file `api.test.ts` against the planned API. All tests should fail (RED) because `api.ts` is not yet implemented.

### Files

| File | Path | Action |
|------|------|--------|
| api.test.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.test.ts` | Create |

### Test Plan

The test file should mock `global.fetch` using `vi.fn()` and test the following categories:

#### Category 1: `ApiError` Class (4 tests)

| Test | Description |
|------|-------------|
| `constructs with status and message` | `new ApiError(500, "Server Error")` has correct `status`, `message`, and `name` properties |
| `constructs with optional body` | `new ApiError(422, "Validation", { detail: [...] })` stores the body |
| `is an instance of Error` | `instanceof Error` is true for proper error chain |
| `defaults body to undefined` | When constructed without body argument, `body` is `undefined` |

#### Category 2: Base URL Configuration (3 tests)

| Test | Description |
|------|-------------|
| `uses NEXT_PUBLIC_API_BASE_URL when set` | Set `process.env.NEXT_PUBLIC_API_BASE_URL` to a custom URL, call `chat()`, verify `fetch` was called with that base URL |
| `falls back to localhost:8000 when env is undefined` | Delete the env var, call `chat()`, verify `fetch` was called with `http://localhost:8000` prefix |
| `falls back to localhost:8000 when env is empty string` | Set env to `""`, call `chat()`, verify fallback is used |

#### Category 3: `chat()` Wrapper (6 tests)

| Test | Description |
|------|-------------|
| `sends correct POST request` | Verify method is POST, URL is `${base}/chat`, Content-Type is application/json, body is JSON-serialized `{ mode, messages }` |
| `returns typed ChatResponse on success` | Mock 200 response with `{ answer: "...", citations: [...] }`, verify return type matches `ChatResponse` |
| `throws ApiError on 500 response` | Mock 500 with `{ detail: "..." }`, verify `ApiError` is thrown with `status: 500` |
| `throws ApiError on 422 validation error` | Mock 422 with FastAPI validation response, verify `ApiError` with `status: 422` and body containing detail |
| `throws ApiError on network failure` | Mock `fetch` to reject with `TypeError("Failed to fetch")`, verify `ApiError` with `status: 0` |
| `throws ApiError on invalid JSON response` | Mock 200 with non-JSON body, verify `ApiError` is thrown with descriptive message |

#### Category 4: `getDocsStatus()` Wrapper (4 tests)

| Test | Description |
|------|-------------|
| `sends correct GET request` | Verify method is GET (or no method, since GET is default), URL is `${base}/docs/status`, no body |
| `returns typed DocsStatusResponse on success` | Mock 200 response, verify return matches `DocsStatusResponse` shape |
| `throws ApiError on server error` | Mock 500, verify `ApiError` |
| `does not send Content-Type header` | GET requests should not include Content-Type: application/json (verify headers) |

#### Category 5: `syncDocs()` Wrapper (5 tests)

| Test | Description |
|------|-------------|
| `sends correct POST request with admin token header` | Verify method POST, URL is `${base}/docs/sync`, `X-Admin-Token` header is set to the provided token |
| `returns typed DocsSyncStartResponse on success` | Mock 200 with `{ started: true, job_id: "abc" }`, verify return |
| `throws ApiError on 403 forbidden` | Mock 403 with `{ detail: "Invalid admin token" }`, verify `ApiError` with `status: 403` |
| `throws ApiError on 422 missing header` | Mock 422, verify `ApiError` with `status: 422` |
| `does not send request body` | Verify that `fetch` is called without a body (or with undefined body) |

#### Category 6: `getSyncStatus()` Wrapper (4 tests)

| Test | Description |
|------|-------------|
| `sends correct GET request with job_id in URL` | Verify URL is `${base}/docs/sync/${jobId}` |
| `returns typed DocsSyncStatusResponse on success` | Mock 200 with `{ job_id: "abc", state: "done" }`, verify return |
| `throws ApiError on 404 not found` | Mock 404 with `{ detail: "Sync job abc not found" }`, verify `ApiError` with `status: 404` |
| `handles running state with no error field` | Mock 200 with `{ job_id: "abc", state: "running" }` (no error field), verify `error` is undefined |

#### Category 7: Error Edge Cases (3 tests)

| Test | Description |
|------|-------------|
| `handles non-JSON error response body` | Mock a 500 response where `response.json()` rejects, verify `ApiError` still has the status code with a fallback message |
| `handles AbortError from fetch` | Mock fetch rejecting with `AbortError`, verify `ApiError` with status 0 and message about request being aborted |
| `preserves original error message for network failures` | Mock fetch rejecting with `TypeError("Failed to fetch")`, verify the message is included in `ApiError` |

**Total: 29 tests across 7 categories.**

### Test Structure Pattern

Each test should follow this pattern:

```typescript
// Setup
vi.stubGlobal("fetch", vi.fn());
const mockFetch = fetch as ReturnType<typeof vi.fn>;

beforeEach(() => {
  mockFetch.mockReset();
});
```

Responses should be mocked with a helper:

```typescript
function mockResponse(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
    // ... minimal Response shape
  } as Response;
}
```

### Verification

```bash
cd apps/web && npm test -- lib/api.test.ts
# Expected: ALL 29 TESTS FAIL (RED phase)
```

---

## Phase 3: Implement `ApiError` Class

**Goal:** Implement the `ApiError` custom error class. Move from RED to GREEN for Category 1 tests.

### Files

| File | Path | Action |
|------|------|--------|
| api.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.ts` | Add `ApiError` class |

### Changes

#### `api.ts` -- Add `ApiError`

- Define and export `ApiError` class extending `Error`
- Constructor parameters: `status: number`, `message: string`, `body?: unknown`
- Set `this.name = "ApiError"` in the constructor
- Store `status` and `body` as public readonly properties
- Explicitly type all fields (no `any`)

### Design Decisions

**Why a class and not a plain object?**
- `instanceof` checks work for error discrimination in catch blocks
- Extends `Error` so it works with standard error handling patterns
- The `name` property helps with debugging (appears in stack traces)

**Why `body?: unknown` instead of `body?: Record<string, unknown>`?**
- FastAPI error responses vary in shape (422 has `detail: Array`, 403 has `detail: string`, 500 has `detail: string`)
- Using `unknown` is type-safe and avoids forcing a shape on all errors
- Consumers can narrow the type as needed

### Verification

```bash
cd apps/web && npm test -- lib/api.test.ts -t "ApiError"
# Expected: Category 1 tests PASS (4/4)
```

---

## Phase 4: Implement `fetchApi` Base Helper and Endpoint Wrappers

**Goal:** Implement the private `fetchApi` function and all four public endpoint wrappers. Move all remaining tests from RED to GREEN.

### Files

| File | Path | Action |
|------|------|--------|
| api.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.ts` | Add `fetchApi`, `chat`, `getDocsStatus`, `syncDocs`, `getSyncStatus` |

### Changes

#### `api.ts` -- Add Base URL Constant

```
const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";
```

- Read from `NEXT_PUBLIC_API_BASE_URL` (Next.js inlines `NEXT_PUBLIC_*` vars at build time)
- Fallback to `"http://localhost:8000"` for local development
- Use logical OR (`||`) not nullish coalescing (`??`) so empty string also falls back

#### `api.ts` -- Add `fetchApi` Private Helper

The core fetch wrapper with the following signature and behavior:

```
async function fetchApi<T>(path: string, options?: RequestInit): Promise<T>
```

Logic:
1. Construct the full URL: `${API_BASE_URL}${path}` (path always starts with `/`)
2. Call `fetch(url, options)` wrapped in a try/catch
3. If `fetch` rejects (network error, abort), throw `new ApiError(0, descriptiveMessage)`
4. If `response.ok` is false:
   a. Attempt to parse the response body as JSON to extract `detail`
   b. If JSON parse succeeds and has `detail`, use it as the error message
   c. If JSON parse fails, use a generic message like `"HTTP error ${status}"`
   d. Throw `new ApiError(response.status, message, parsedBody)`
5. If `response.ok` is true:
   a. Attempt to parse response as JSON
   b. If JSON parse fails, throw `new ApiError(response.status, "Invalid JSON response")`
   c. Return the parsed JSON cast to `T`

**Why private (not exported)?**
- It is an internal implementation detail
- Consumers should use the typed wrapper functions, not call `fetchApi` directly
- Keeps the public API surface minimal

#### `api.ts` -- Add `chat()` Wrapper

```
export async function chat(
  mode: ChatMode,
  messages: ChatMessage[]
): Promise<ChatResponse>
```

- Calls `fetchApi<ChatResponse>("/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode, messages }) })`
- Parameters match the `ChatRequest` interface shape but are passed as separate args for ergonomic usage by `useChat` hook (avoids constructing a `ChatRequest` object at the call site)

#### `api.ts` -- Add `getDocsStatus()` Wrapper

```
export async function getDocsStatus(): Promise<DocsStatusResponse>
```

- Calls `fetchApi<DocsStatusResponse>("/docs/status")`
- No body, no special headers
- GET is the default fetch method

#### `api.ts` -- Add `syncDocs()` Wrapper

```
export async function syncDocs(
  adminToken: string
): Promise<DocsSyncStartResponse>
```

- Calls `fetchApi<DocsSyncStartResponse>("/docs/sync", { method: "POST", headers: { "X-Admin-Token": adminToken } })`
- No request body (the backend only requires the header)
- The `X-Admin-Token` header is explicitly allowed in CORS configuration

#### `api.ts` -- Add `getSyncStatus()` Wrapper

```
export async function getSyncStatus(
  jobId: string
): Promise<DocsSyncStatusResponse>
```

- Calls `fetchApi<DocsSyncStatusResponse>(`/docs/sync/${jobId}`)`
- GET request, no body, no special headers
- The `jobId` is interpolated into the URL path

### Design Decisions

**Why separate function args instead of `ChatRequest` object for `chat()`?**
- The `useChat` hook already has `mode` and `messages` as separate state values
- Passing `chat(mode, messages)` is cleaner than `chat({ mode, messages })`
- The `ChatRequest` type is still useful for documentation and can be used internally if desired

**Why not include Content-Type for GET requests?**
- GET requests have no body, so Content-Type is meaningless
- Some servers/proxies may behave unexpectedly with Content-Type on bodyless requests
- Only POST requests with JSON bodies need the header

**Why extract `detail` from error responses?**
- FastAPI consistently uses `{ "detail": "..." }` for HTTP errors (403, 404, 422, 500)
- Extracting `detail` gives human-readable error messages for the UI
- The raw body is still available in `ApiError.body` for advanced error handling

### Verification

```bash
cd apps/web && npm test -- lib/api.test.ts
# Expected: ALL 29 TESTS PASS (GREEN phase)
```

---

## Phase 5: Refactor and Harden (TDD Refactor Phase)

**Goal:** Review the implementation for code quality, add any missed edge case handling, ensure strict TypeScript compliance.

### Files

| File | Path | Action |
|------|------|--------|
| api.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.ts` | Refactor pass |
| api.test.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.test.ts` | Add edge case tests if gaps found |

### Changes

#### Refactor Checklist for `api.ts`

1. **No `any` types** -- Verify every variable, parameter, and return type is explicitly typed. The `body` field in `ApiError` should be `unknown`, not `any`.
2. **No `console.log`** -- Verify no debug logging slipped in. Per project rules, no console.log in production code.
3. **JSDoc comments** -- Add JSDoc to all exported functions and the `ApiError` class. Document parameters, return types, and thrown errors.
4. **File length** -- Target should be well under 200 lines. With 1 class + 1 private helper + 4 public functions, this should be around 80-120 lines.
5. **Import organization** -- Group type imports using `import type { ... }` for types that are only used in type positions (TypeScript isolatedModules is enabled).
6. **Error message clarity** -- Verify error messages are user-friendly and actionable:
   - Network error: "Network error: Unable to reach the server. Please check your connection."
   - Abort error: "Request was aborted."
   - JSON parse error: "Invalid response from server."
   - HTTP error without detail: "Request failed with status {code}."

#### Additional Tests to Consider

| Test | Description |
|------|-------------|
| `chat sends messages array correctly` | Verify the full messages array is serialized, not just the last message |
| `getSyncStatus encodes special characters in jobId` | If jobId contained special chars (unlikely with UUID, but defensive) |

### Verification

```bash
cd apps/web && npm test -- lib/api.test.ts --coverage
# Expected: ALL TESTS PASS, coverage >= 80% on api.ts
```

---

## Dependencies Between Phases

```
Phase 1: Test Infrastructure Setup
   |
   v
Phase 2: Write Tests (RED)
   |
   v
Phase 3: Implement ApiError (partial GREEN)
   |
   v
Phase 4: Implement fetchApi + Wrappers (full GREEN)
   |
   v
Phase 5: Refactor and Harden
```

- **Phase 2 depends on Phase 1** -- Cannot write tests without vitest installed
- **Phase 3 depends on Phase 2** -- TDD: tests must exist before implementation
- **Phase 4 depends on Phase 3** -- The endpoint wrappers use `ApiError`
- **Phase 5 depends on Phase 4** -- Cannot refactor what does not exist

No external service dependencies. The tests mock `fetch` entirely, so no running backend or Qdrant instance is required.

---

## Risks

### HIGH

| Risk | Description | Mitigation |
|------|-------------|------------|
| None | This is a pure TypeScript module with no server-side effects, no secrets handling, and no data mutation. | N/A |

### MEDIUM

| Risk | Description | Mitigation |
|------|-------------|------------|
| `NEXT_PUBLIC_API_BASE_URL` empty at build | If the env var is set but empty in Docker, the fallback must handle it. Using `\|\|` instead of `??` ensures empty string triggers the fallback. | Explicit test in Category 2 ("falls back when env is empty string"). |
| Vitest version compatibility | `vitest` must be compatible with the project's TypeScript 5.5.3 and Node version. | Pin vitest to a recent stable version (e.g., `^2.0.0`). Check Node version in Dockerfile. |
| CORS preflight for X-Admin-Token | The `syncDocs` call sends a custom header, which triggers a CORS preflight OPTIONS request. | Already mitigated: `main.py` explicitly allows `X-Admin-Token` in `allow_headers` and `OPTIONS` in `allow_methods`. |

### LOW

| Risk | Description | Mitigation |
|------|-------------|------------|
| Fetch API not available in test env | Tests run in jsdom which provides `fetch`. Older jsdom versions may not. | Vitest's jsdom environment (jsdom >= 20) includes `fetch`. If not, the test mocks `global.fetch` anyway. |
| Type drift between frontend and backend | If backend models change, `types.ts` must be updated manually. | The types already match exactly. Document this as a maintenance note. |

---

## Summary of Files

| File | Phase | Action | Lines (est.) |
|------|-------|--------|-------------|
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/package.json` | 1 | Modify (add deps + scripts) | +8 lines |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/vitest.config.ts` | 1 | Create | ~25 lines |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/vitest.setup.ts` | 1 | Create | ~5 lines |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.test.ts` | 2 | Create | ~250-300 lines |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.ts` | 3-4 | Implement from placeholder | ~100-120 lines |

**Total: 5 files** (1 implementation, 1 test, 3 config/setup)

---

## Final Exports from `api.ts`

When complete, `apps/web/lib/api.ts` will export exactly:

```typescript
// Class
export class ApiError extends Error { ... }

// Functions
export async function chat(mode: ChatMode, messages: ChatMessage[]): Promise<ChatResponse>
export async function getDocsStatus(): Promise<DocsStatusResponse>
export async function syncDocs(adminToken: string): Promise<DocsSyncStartResponse>
export async function getSyncStatus(jobId: string): Promise<DocsSyncStatusResponse>
```

Not exported (private):
- `API_BASE_URL` constant
- `fetchApi<T>()` helper function

---

## Estimated Effort

| Phase | Estimate |
|-------|----------|
| Phase 1: Test infrastructure | ~15 min |
| Phase 2: Write tests (RED) | ~30-45 min |
| Phase 3: Implement ApiError | ~10 min |
| Phase 4: Implement fetchApi + wrappers | ~30-45 min |
| Phase 5: Refactor and harden | ~15-20 min |
| **Total** | **~1.5-2 hours** |
