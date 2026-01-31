# Implementation Plan: localStorage Persistence for Conversation History

## Requirements Restatement

Build `apps/web/lib/storage.ts` -- a localStorage persistence module that the `useChat` hook will consume to persist conversation messages and mode preference across page reloads.

### What Must Be Built

The file `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.ts` currently exists as a two-line placeholder:

```typescript
// LocalStorage utilities for conversation persistence
// TODO: Implement storage functions
```

It must be replaced with a fully typed, fully tested module providing:

1. **Conversation message persistence** -- Save, load, and clear `ChatMessage[]` arrays keyed by conversation ID.
2. **Mode preference persistence** -- Save and load the user's `ChatMode` ("offline" | "online") preference.
3. **Graceful error handling** -- Safely handle SSR (no `window`), private browsing (localStorage throws), quota exceeded errors, and corrupt/invalid JSON.
4. **Storage availability detection** -- A utility function to check whether localStorage is usable at runtime.

### Acceptance Criteria

- All exported functions have explicit TypeScript types (no `any`).
- All functions are safe to call during SSR (server-side rendering) where `window` and `localStorage` do not exist.
- `QuotaExceededError` from `localStorage.setItem` is caught and does not crash the application.
- Corrupt JSON in localStorage (e.g., manually edited by a user, truncated by quota) returns safe defaults instead of throwing.
- Messages are keyed by conversation ID so multiple conversations can coexist.
- Mode preference uses a single global key (not per-conversation).
- No `console.log` in production code (project rule).
- No `any` types (project rule).
- 80% minimum test coverage (project rule).
- Test file is colocated at `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.test.ts`.

---

## Codebase Analysis

### Current State

| File | Status |
|------|--------|
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.ts` | Two-line placeholder |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/types.ts` | Complete -- defines `ChatMessage`, `ChatMode`, `ChatRole`, `Citation` |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.ts` | Complete -- fully implemented API client |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.test.ts` | Complete -- 440-line test file, established testing patterns |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/hooks/useChat.ts` | Two-line placeholder (consumer, not yet built) |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/vitest.config.ts` | Complete -- jsdom environment, 80% coverage thresholds, `@` alias |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/vitest.setup.ts` | Complete -- minimal setup file |

### Existing Types to Use (from `lib/types.ts`)

```typescript
export type ChatMode = "offline" | "online";
export type ChatRole = "system" | "user" | "assistant";

export interface ChatMessage {
  role: ChatRole;
  content: string;
}
```

### Established Testing Patterns (from `lib/api.test.ts`)

The existing test file establishes these patterns that `storage.test.ts` should follow:

- Import `describe`, `it`, `expect`, `vi`, `beforeEach`, `afterEach` from `vitest`.
- Use `vi.fn()` and `vi.stubGlobal()` for mocking globals.
- Use `vi.resetModules()` and dynamic `import()` when testing module-level constants that read from environment/globals.
- Group tests by category using nested `describe()` blocks.
- Use helper functions for repetitive mock setup.
- Explicit `try/catch` with `expect.fail("should have thrown")` for error path tests.

### Downstream Consumer (from `specs/chat-ui-plan.md`)

The `useChat` hook will call:

```typescript
// On mount
const messages = loadMessages(conversationId);
const mode = loadMode();

// On message send/receive
saveMessages(conversationId, updatedMessages);

// On mode change
saveMode(newMode);

// On clear history
clearMessages(conversationId);
```

This defines the public API contract that `storage.ts` must satisfy.

---

## API Design

### Exported Types

```typescript
/** Keys used in localStorage. Exported for testing/debugging only. */
export const STORAGE_KEYS = {
  MESSAGES_PREFIX: "langgraph-helper-messages",
  MODE: "langgraph-helper-mode",
} as const;
```

The messages key uses a prefix pattern: `langgraph-helper-messages:{conversationId}`. This allows multiple conversations to coexist in localStorage without collisions.

### Exported Functions

```typescript
/**
 * Check whether localStorage is available and functional.
 * Returns false during SSR, in private browsing (Safari),
 * or if localStorage is disabled by the user.
 */
export function isStorageAvailable(): boolean;

/**
 * Load conversation messages from localStorage.
 *
 * @param conversationId - Unique conversation identifier.
 * @returns The stored messages array, or an empty array if
 *          not found, corrupt, or localStorage is unavailable.
 */
export function loadMessages(conversationId: string): ChatMessage[];

/**
 * Save conversation messages to localStorage.
 *
 * @param conversationId - Unique conversation identifier.
 * @param messages - The messages array to persist.
 * @returns true if saved successfully, false if storage
 *          is unavailable or quota is exceeded.
 */
export function saveMessages(
  conversationId: string,
  messages: ChatMessage[]
): boolean;

/**
 * Remove conversation messages from localStorage.
 *
 * @param conversationId - Unique conversation identifier.
 */
export function clearMessages(conversationId: string): void;

/**
 * Load the persisted chat mode preference.
 *
 * @returns The stored mode, or "offline" as the safe default
 *          if not found, invalid, or localStorage is unavailable.
 */
export function loadMode(): ChatMode;

/**
 * Save the chat mode preference to localStorage.
 *
 * @param mode - The mode to persist ("offline" or "online").
 * @returns true if saved successfully, false otherwise.
 */
export function saveMode(mode: ChatMode): boolean;
```

### Design Decisions

**DD-1: Why `conversationId` parameter instead of a single key?**

The `chat-ui-plan.md` specifies "Messages keyed by conversation ID." This enables future multi-conversation support (e.g., a conversation list sidebar) without requiring a migration. The `useChat` hook can start with a default conversation ID like `"default"` and later support multiple conversations.

**DD-2: Why return `boolean` from save functions instead of `void`?**

Returning `boolean` lets the caller know if persistence failed (quota exceeded, SSR, private browsing). The `useChat` hook can show a warning to the user without needing a try/catch around every save call.

**DD-3: Why a separate `isStorageAvailable()` function?**

This is useful for:
- The `useChat` hook to show a one-time warning if localStorage is unavailable.
- Skipping save calls entirely when storage is known to be unavailable (avoids repeated try/catch overhead).
- Testing: can be mocked independently.

**DD-4: Why "offline" as default mode instead of "online"?**

Offline mode is the safer default. It requires no web access and works with just the pre-indexed Qdrant collection. Online mode should be an explicit opt-in.

**DD-5: Why not validate individual `ChatMessage` shape on load?**

We validate that the loaded data is an array and that each element has the expected `role` and `content` string fields. This catches corrupt data without being overly strict (e.g., we do not validate that `role` is exactly "user" | "assistant" | "system" since that is a TypeScript compile-time concern, and extra fields are harmless).

**DD-6: Why key format `prefix:{id}` instead of `prefix-{id}`?**

The colon delimiter (`langgraph-helper-messages:abc123`) is a common convention in key-value stores. It visually separates the namespace from the identifier and avoids ambiguity if conversation IDs contain hyphens.

---

## Phase 1: Write All Tests First (TDD RED Phase)

**Goal:** Write the complete test file `storage.test.ts`. All tests must FAIL because `storage.ts` is a placeholder.

### File

| File | Path | Action |
|------|------|--------|
| storage.test.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.test.ts` | Create |

### Test Infrastructure

The vitest configuration, jsdom environment, and 80% coverage thresholds are already in place from the api-client-plan. No infrastructure changes are needed.

The jsdom environment provides a `localStorage` implementation by default. Tests that simulate "no localStorage" (SSR) will need to temporarily remove it from `window`.

### Test Mock Strategy

```typescript
// jsdom provides localStorage by default.
// For SSR simulation, temporarily delete window.localStorage.
// For quota exceeded simulation, mock setItem to throw DOMException.
// For corrupt data, directly set invalid JSON via localStorage.setItem.
```

### Test Plan: 37 Tests Across 7 Categories

#### Category 1: `isStorageAvailable()` (4 tests)

| # | Test Name | Description |
|---|-----------|-------------|
| 1 | returns true when localStorage is available | Default jsdom environment has localStorage; function returns true |
| 2 | returns false when localStorage is undefined | Delete `window.localStorage`, verify returns false, restore after |
| 3 | returns false when setItem throws | Mock `localStorage.setItem` to throw (simulates private browsing Safari), verify returns false |
| 4 | returns false when removeItem throws | Mock `localStorage.removeItem` to throw, verify returns false |

**Implementation note for test 2:** Use `Object.defineProperty(window, 'localStorage', ...)` to temporarily override, then restore in `afterEach`.

#### Category 2: `STORAGE_KEYS` Constant (2 tests)

| # | Test Name | Description |
|---|-----------|-------------|
| 5 | has MESSAGES_PREFIX key | `STORAGE_KEYS.MESSAGES_PREFIX` equals `"langgraph-helper-messages"` |
| 6 | has MODE key | `STORAGE_KEYS.MODE` equals `"langgraph-helper-mode"` |

#### Category 3: `loadMessages()` (8 tests)

| # | Test Name | Description |
|---|-----------|-------------|
| 7 | returns empty array when key does not exist | No prior save, returns `[]` |
| 8 | returns stored messages after save | Save two messages, load returns same two messages |
| 9 | returns empty array for corrupt JSON | Set `localStorage` key to `"not-json{{"`, load returns `[]` |
| 10 | returns empty array when value is not an array | Set key to `JSON.stringify("hello")` (string, not array), returns `[]` |
| 11 | returns empty array when array contains invalid items | Set key to `JSON.stringify([{ bad: "data" }])` (missing role/content), returns `[]` |
| 12 | returns empty array when localStorage is unavailable (SSR) | Remove `window.localStorage`, load returns `[]` |
| 13 | uses conversation ID in storage key | Save messages with id "conv-1", verify `localStorage.getItem` was called with `"langgraph-helper-messages:conv-1"` |
| 14 | isolates different conversation IDs | Save to "conv-1" and "conv-2" independently, load each returns correct messages |

#### Category 4: `saveMessages()` (7 tests)

| # | Test Name | Description |
|---|-----------|-------------|
| 15 | returns true on successful save | Save messages, returns `true` |
| 16 | persists messages to localStorage | Save messages, read raw localStorage key, verify JSON matches |
| 17 | returns false when localStorage is unavailable (SSR) | Remove `window.localStorage`, save returns `false` |
| 18 | returns false on QuotaExceededError | Mock `setItem` to throw `DOMException` with name `"QuotaExceededError"`, returns `false` |
| 19 | returns false on generic storage error | Mock `setItem` to throw generic `Error`, returns `false` |
| 20 | overwrites existing messages | Save messages twice with same ID, load returns second set |
| 21 | uses conversation ID in storage key | Spy on `localStorage.setItem`, verify key includes conversation ID |

#### Category 5: `clearMessages()` (4 tests)

| # | Test Name | Description |
|---|-----------|-------------|
| 22 | removes messages from localStorage | Save then clear, `localStorage.getItem` returns `null` |
| 23 | does not throw when key does not exist | Clear without prior save, no error thrown |
| 24 | does not throw when localStorage is unavailable (SSR) | Remove `window.localStorage`, clear does not throw |
| 25 | only removes specified conversation | Save to "conv-1" and "conv-2", clear "conv-1", "conv-2" still exists |

#### Category 6: `loadMode()` (6 tests)

| # | Test Name | Description |
|---|-----------|-------------|
| 26 | returns "offline" when key does not exist | No prior save, returns `"offline"` |
| 27 | returns "offline" when stored value is invalid | Set key to `"invalid-mode"`, returns `"offline"` |
| 28 | returns "offline" when localStorage is unavailable (SSR) | Remove `window.localStorage`, returns `"offline"` |
| 29 | returns stored "offline" mode | Save `"offline"`, load returns `"offline"` |
| 30 | returns stored "online" mode | Save `"online"`, load returns `"online"` |
| 31 | returns "offline" when stored value is empty string | Set key to `""`, returns `"offline"` |

#### Category 7: `saveMode()` (6 tests)

| # | Test Name | Description |
|---|-----------|-------------|
| 32 | returns true on successful save | Save mode, returns `true` |
| 33 | persists mode to localStorage | Save "online", read raw localStorage key, verify value is `"online"` |
| 34 | returns false when localStorage is unavailable (SSR) | Remove `window.localStorage`, returns `false` |
| 35 | returns false on QuotaExceededError | Mock `setItem` to throw `DOMException`, returns `false` |
| 36 | overwrites existing mode | Save "online", then save "offline", load returns "offline" |
| 37 | uses correct storage key | Spy on `localStorage.setItem`, verify key is `"langgraph-helper-mode"` |

**Total: 37 tests across 7 categories.**

### Test File Structure

```typescript
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import type { ChatMessage, ChatMode } from "@/lib/types";

// Helper: store original localStorage for SSR simulation
const originalLocalStorage = window.localStorage;

beforeEach(() => {
  localStorage.clear();
  // Restore localStorage if it was removed by a previous test
  if (!window.localStorage) {
    Object.defineProperty(window, "localStorage", {
      value: originalLocalStorage,
      writable: true,
      configurable: true,
    });
  }
});

// ── isStorageAvailable() ────────────────────────────────────
describe("isStorageAvailable()", () => { ... });

// ── STORAGE_KEYS ────────────────────────────────────────────
describe("STORAGE_KEYS", () => { ... });

// ── loadMessages() ──────────────────────────────────────────
describe("loadMessages()", () => { ... });

// ── saveMessages() ──────────────────────────────────────────
describe("saveMessages()", () => { ... });

// ── clearMessages() ─────────────────────────────────────────
describe("clearMessages()", () => { ... });

// ── loadMode() ──────────────────────────────────────────────
describe("loadMode()", () => { ... });

// ── saveMode() ──────────────────────────────────────────────
describe("saveMode()", () => { ... });
```

### SSR Simulation Pattern

```typescript
function simulateNoLocalStorage(): void {
  Object.defineProperty(window, "localStorage", {
    value: undefined,
    writable: true,
    configurable: true,
  });
}

function restoreLocalStorage(): void {
  Object.defineProperty(window, "localStorage", {
    value: originalLocalStorage,
    writable: true,
    configurable: true,
  });
}
```

### QuotaExceededError Simulation Pattern

```typescript
function simulateQuotaExceeded(): void {
  const original = localStorage.setItem.bind(localStorage);
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
    throw new DOMException("Storage quota exceeded", "QuotaExceededError");
  });
}
```

### Verification

```bash
npm test -- lib/storage.test.ts
# Expected: ALL 37 TESTS FAIL (RED phase)
# storage.ts is a placeholder, so all imports will fail
```

---

## Phase 2: Implement `isStorageAvailable()` and `STORAGE_KEYS` (Partial GREEN)

**Goal:** Implement the storage availability check and the key constants. Move Category 1 and Category 2 tests from RED to GREEN.

### File

| File | Path | Action |
|------|------|--------|
| storage.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.ts` | Replace placeholder with initial implementation |

### Changes

#### `storage.ts` -- Add imports and constants

```typescript
import type { ChatMessage, ChatMode } from "@/lib/types";

export const STORAGE_KEYS = {
  MESSAGES_PREFIX: "langgraph-helper-messages",
  MODE: "langgraph-helper-mode",
} as const;
```

#### `storage.ts` -- Add `isStorageAvailable()`

```typescript
export function isStorageAvailable(): boolean {
  try {
    const testKey = "__storage_test__";
    window.localStorage.setItem(testKey, "1");
    window.localStorage.removeItem(testKey);
    return true;
  } catch {
    return false;
  }
}
```

**Why test with a write/remove cycle?**
- `typeof window !== "undefined"` alone is insufficient -- Safari private browsing has `window.localStorage` but throws on `setItem`.
- Writing a test key and immediately removing it is the canonical way to detect a functional localStorage.
- The test key name `__storage_test__` follows common conventions and is unlikely to collide with real data.

### Verification

```bash
cd /Users/phantomghost/Desktop/Opsfleet/apps/web && npm test -- lib/storage.test.ts
# Expected: Categories 1-2 PASS (6/37 tests), remainder FAIL
```

---

## Phase 3: Implement Message Persistence Functions (GREEN Continues)

**Goal:** Implement `loadMessages()`, `saveMessages()`, and `clearMessages()`. Move Categories 3-5 from RED to GREEN.

### File

| File | Path | Action |
|------|------|--------|
| storage.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.ts` | Add message persistence functions |

### Changes

#### `storage.ts` -- Add private key builder

```typescript
function messagesKey(conversationId: string): string {
  return `${STORAGE_KEYS.MESSAGES_PREFIX}:${conversationId}`;
}
```

Not exported -- this is an implementation detail.

#### `storage.ts` -- Add `isValidMessageArray()` private validator

```typescript
function isValidMessageArray(data: unknown): data is ChatMessage[] {
  if (!Array.isArray(data)) return false;
  return data.every(
    (item) =>
      typeof item === "object" &&
      item !== null &&
      "role" in item &&
      typeof (item as Record<string, unknown>).role === "string" &&
      "content" in item &&
      typeof (item as Record<string, unknown>).content === "string"
  );
}
```

**Why validate structure?**
- localStorage can contain stale data from previous versions.
- Users or browser extensions can modify localStorage directly.
- JSON.parse succeeds on any valid JSON, but the result may not be a `ChatMessage[]`.
- Returning corrupt data to the `useChat` hook could cause runtime errors in React rendering.

#### `storage.ts` -- Add `loadMessages()`

```typescript
export function loadMessages(conversationId: string): ChatMessage[] {
  try {
    const raw = window.localStorage.getItem(messagesKey(conversationId));
    if (raw === null) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!isValidMessageArray(parsed)) return [];
    return parsed;
  } catch {
    return [];
  }
}
```

**Error paths handled:**
- `window` is undefined (SSR) -- caught by outer try/catch, returns `[]`.
- `localStorage` is undefined -- caught by outer try/catch, returns `[]`.
- Key does not exist -- `getItem` returns `null`, early return `[]`.
- Corrupt JSON -- `JSON.parse` throws, caught, returns `[]`.
- Valid JSON but wrong shape -- `isValidMessageArray` returns false, returns `[]`.

#### `storage.ts` -- Add `saveMessages()`

```typescript
export function saveMessages(
  conversationId: string,
  messages: ChatMessage[]
): boolean {
  try {
    window.localStorage.setItem(
      messagesKey(conversationId),
      JSON.stringify(messages)
    );
    return true;
  } catch {
    return false;
  }
}
```

**Error paths handled:**
- SSR (no `window`) -- caught, returns `false`.
- `QuotaExceededError` -- caught, returns `false`.
- Any other storage error -- caught, returns `false`.

#### `storage.ts` -- Add `clearMessages()`

```typescript
export function clearMessages(conversationId: string): void {
  try {
    window.localStorage.removeItem(messagesKey(conversationId));
  } catch {
    // Silently ignore -- clearing non-existent data or SSR is not an error
  }
}
```

### Verification

```bash
cd /Users/phantomghost/Desktop/Opsfleet/apps/web && npm test -- lib/storage.test.ts
# Expected: Categories 1-5 PASS (25/37 tests), Categories 6-7 FAIL
```

---

## Phase 4: Implement Mode Persistence Functions (Full GREEN)

**Goal:** Implement `loadMode()` and `saveMode()`. Move all remaining tests from RED to GREEN.

### File

| File | Path | Action |
|------|------|--------|
| storage.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.ts` | Add mode persistence functions |

### Changes

#### `storage.ts` -- Add private mode validator

```typescript
const VALID_MODES: ReadonlySet<string> = new Set<string>(["offline", "online"]);

function isValidMode(value: string): value is ChatMode {
  return VALID_MODES.has(value);
}
```

**Why `Set` instead of inline check?**
- Extensible: if modes are added in the future, update the set.
- Type-safe: the `value is ChatMode` return type narrows the type.
- Constant: defined once, reused.

#### `storage.ts` -- Add `loadMode()`

```typescript
export function loadMode(): ChatMode {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEYS.MODE);
    if (raw !== null && isValidMode(raw)) return raw;
    return "offline";
  } catch {
    return "offline";
  }
}
```

**Note:** Mode is stored as a plain string (not JSON). This is intentional:
- The value is always a simple string ("offline" or "online").
- Avoiding JSON.parse/stringify for a single string is simpler and less error-prone.
- Directly readable in browser DevTools.

#### `storage.ts` -- Add `saveMode()`

```typescript
export function saveMode(mode: ChatMode): boolean {
  try {
    window.localStorage.setItem(STORAGE_KEYS.MODE, mode);
    return true;
  } catch {
    return false;
  }
}
```

### Verification

```bash
cd /Users/phantomghost/Desktop/Opsfleet/apps/web && npm test -- lib/storage.test.ts
# Expected: ALL 37 TESTS PASS (GREEN phase)
```

---

## Phase 5: Refactor and Coverage Verification (TDD REFACTOR Phase)

**Goal:** Review for quality, add JSDoc, verify coverage, and clean up.

### Files

| File | Path | Action |
|------|------|--------|
| storage.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.ts` | Refactor pass |
| storage.test.ts | `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.test.ts` | Add edge case tests if gaps found |

### Refactor Checklist for `storage.ts`

1. **No `any` types** -- Verify every variable uses `unknown` for parsed JSON, explicit types for all parameters and returns.
2. **No `console.log`** -- Verify no debug logging.
3. **JSDoc comments** -- Add JSDoc to all exported functions, the `STORAGE_KEYS` constant, and the module header.
4. **File length** -- Target under 120 lines. With 2 constants + 1 availability check + 4 CRUD functions + 2 validators + 1 key builder, this should be around 90-110 lines.
5. **Import organization** -- Use `import type { ... }` for type-only imports.
6. **Consistent error handling** -- All public functions use try/catch with bare `catch` (no unused error variable).
7. **Readonly** -- `STORAGE_KEYS` uses `as const` for full immutability.

### Additional Edge Case Tests to Consider

| Test | Description |
|------|-------------|
| `saveMessages handles very large message arrays` | Save 100 messages, verify they load correctly (validates JSON serialization of large payloads) |
| `loadMessages handles array with extra fields` | Messages with extra properties beyond `role` and `content` are still loaded (forward compatibility) |
| `concurrent save/load does not corrupt` | Save and immediately load returns consistent data |

### Coverage Verification

```bash
cd /Users/phantomghost/Desktop/Opsfleet/apps/web && npm run test:coverage -- --reporter=text lib/storage.test.ts
# Expected: storage.ts >= 80% on statements, branches, functions, lines
# Target: 95%+ given the small module size and comprehensive test plan
```

### Final File Review

The completed `storage.ts` should export exactly:

```typescript
// Constants
export const STORAGE_KEYS: { readonly MESSAGES_PREFIX: "langgraph-helper-messages"; readonly MODE: "langgraph-helper-mode" };

// Functions
export function isStorageAvailable(): boolean;
export function loadMessages(conversationId: string): ChatMessage[];
export function saveMessages(conversationId: string, messages: ChatMessage[]): boolean;
export function clearMessages(conversationId: string): void;
export function loadMode(): ChatMode;
export function saveMode(mode: ChatMode): boolean;
```

Not exported (private):
- `messagesKey(conversationId: string): string`
- `isValidMessageArray(data: unknown): data is ChatMessage[]`
- `isValidMode(value: string): value is ChatMode`
- `VALID_MODES: ReadonlySet<string>`

---

## Dependencies Between Phases

```
Phase 1: Write All Tests (RED)
   |
   v
Phase 2: isStorageAvailable() + STORAGE_KEYS (partial GREEN)
   |
   v
Phase 3: loadMessages/saveMessages/clearMessages (GREEN continues)
   |
   v
Phase 4: loadMode/saveMode (full GREEN)
   |
   v
Phase 5: Refactor + Coverage (REFACTOR)
```

- **Phase 2 depends on Phase 1** -- TDD: tests must exist first.
- **Phase 3 depends on Phase 2** -- Message functions use `STORAGE_KEYS` and the pattern established by `isStorageAvailable()`.
- **Phase 4 depends on Phase 3** -- Mode functions follow the same pattern as message functions.
- **Phase 5 depends on Phase 4** -- Cannot refactor what does not exist.

No external dependencies. Tests use jsdom's built-in localStorage -- no running browser, backend, or Qdrant required.

---

## Risks

### HIGH

| Risk | Description | Mitigation |
|------|-------------|------------|
| QuotaExceededError in production | Very long conversations (100+ messages with large content) can exceed the ~5MB localStorage limit. | `saveMessages()` catches the error and returns `false`. The `useChat` hook (future) should check the return value and warn the user to clear history. |

### MEDIUM

| Risk | Description | Mitigation |
|------|-------------|------------|
| Safari private browsing | Safari private mode has `localStorage` but throws on `setItem`. `isStorageAvailable()` detects this. | Tested explicitly in Category 1, test 3. All save functions catch the error. |
| Data migration on schema change | If `ChatMessage` gains new required fields in the future, stored data will fail validation. | The validator checks for `role` (string) and `content` (string) but does not reject extra fields. If required fields are added, the validator should be updated and old data gracefully defaults to `[]`. Document this as a maintenance note. |
| SSR hydration mismatch | If `loadMessages()` is called during SSR (returns `[]`) but returns data on client hydration, React will warn about hydration mismatch. | The `useChat` hook should load from localStorage inside `useEffect` (client-only), not during render. This is the standard Next.js pattern. |

### LOW

| Risk | Description | Mitigation |
|------|-------------|------------|
| localStorage key collision | Another library could use a key starting with `langgraph-helper-`. | The prefix is specific enough (`langgraph-helper-messages`, `langgraph-helper-mode`) that collision is extremely unlikely. |
| jsdom localStorage differs from real browsers | jsdom's localStorage is synchronous and in-memory, same as real browsers. No difference expected. | Tests use jsdom's implementation directly. Integration testing in a real browser (e.g., Playwright) is deferred to the E2E test phase. |
| `JSON.stringify` circular reference | `ChatMessage` is a flat interface with only `role: string` and `content: string`. No circular references possible. | No mitigation needed. |

---

## Summary of Files

| File | Phase | Action | Lines (est.) |
|------|-------|--------|-------------|
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.test.ts` | 1 | Create | ~300-350 |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.ts` | 2-4 | Replace placeholder | ~90-110 |

**Total: 2 files** (1 implementation, 1 test)

No configuration changes needed -- vitest, jsdom, and coverage are already configured.

---

## Estimated Effort

| Phase | Estimate |
|-------|----------|
| Phase 1: Write all tests (RED) | ~45-60 min |
| Phase 2: isStorageAvailable + STORAGE_KEYS | ~10 min |
| Phase 3: Message persistence functions | ~20-25 min |
| Phase 4: Mode persistence functions | ~10-15 min |
| Phase 5: Refactor + coverage | ~15-20 min |
| **Total** | **~1.5-2 hours** |

---

## Appendix: Complete `storage.ts` Public API Reference

```typescript
// ── Constants ───────────────────────────────────────────────

export const STORAGE_KEYS = {
  MESSAGES_PREFIX: "langgraph-helper-messages",
  MODE: "langgraph-helper-mode",
} as const;

// ── Availability ────────────────────────────────────────────

export function isStorageAvailable(): boolean;
// Returns true if localStorage is usable, false for SSR/private browsing/disabled.

// ── Message Persistence ─────────────────────────────────────

export function loadMessages(conversationId: string): ChatMessage[];
// Returns stored messages or [] on any failure.

export function saveMessages(conversationId: string, messages: ChatMessage[]): boolean;
// Returns true on success, false on quota exceeded/SSR/error.

export function clearMessages(conversationId: string): void;
// Removes messages for the given conversation. Never throws.

// ── Mode Persistence ────────────────────────────────────────

export function loadMode(): ChatMode;
// Returns stored mode or "offline" on any failure.

export function saveMode(mode: ChatMode): boolean;
// Returns true on success, false on SSR/error.
```

### localStorage Key Format

| Key Pattern | Example | Purpose |
|-------------|---------|---------|
| `langgraph-helper-messages:{id}` | `langgraph-helper-messages:default` | Conversation messages |
| `langgraph-helper-mode` | `langgraph-helper-mode` | Mode preference (global) |
