# Implementation Plan: Chat UI with Mode Toggle

## Requirements Restatement

Build a fully functional chat interface for the LangGraph Helper Agent. The frontend lives in `apps/web/` (Next.js App Router + React + Tailwind CSS + TypeScript) and communicates with a FastAPI backend at `POST /chat`.

### What Must Be Built

All six component files and three library/hook files already exist as placeholders. Every one must be implemented from scratch:

1. **lib/api.ts** -- Typed fetch wrappers for `POST /chat`, `GET /docs/status`, `POST /docs/sync`, and `GET /docs/sync/{job_id}`.
2. **lib/storage.ts** -- localStorage read/write/clear utilities for conversation messages and mode preference.
3. **hooks/useChat.ts** -- React hook that wires together API calls, local state, localStorage persistence, loading flags, and error handling.
4. **components/ModeToggle.tsx** -- Offline/Online toggle switch.
5. **components/MessageList.tsx** -- Scrollable message list rendering user and assistant messages with markdown support.
6. **components/MessageComposer.tsx** -- Text input area with send button and keyboard shortcut (Enter to send).
7. **components/CitationsPanel.tsx** -- Collapsible panel displaying citation source URLs, titles, and line ranges.
8. **components/SyncDocsButton.tsx** -- Admin button to trigger doc sync with polling progress.
9. **components/ChatShell.tsx** -- Top-level layout composing all child components.
10. **app/page.tsx** -- Root page that renders `ChatShell`.

### Acceptance Criteria

- User can type a question and receive an answer from the backend.
- User can toggle between offline and online mode; preference persists across page reloads.
- Conversation history persists in localStorage and survives page reload.
- Assistant messages render markdown (headings, code blocks, lists, links).
- Citations are displayed after each assistant message and link to the source URL.
- A loading indicator appears while the backend is processing.
- Errors from the backend or network are shown to the user with a retry option.
- The "Sync Docs" button triggers `POST /docs/sync` (requires admin token input), shows progress, and reports success/failure.
- The UI is responsive: works on mobile (single column) and desktop (side panel for citations on wider screens).
- All components have associated test files with at least 80% coverage.

---

## Architecture Decisions

### AD-1: Client-Side State Only (No Server Components for Chat)

The chat page must be a `"use client"` component because it relies on `useState`, `useEffect`, event handlers, and `localStorage`. The root `app/page.tsx` will render `ChatShell` which is a client component.

### AD-2: Single useChat Hook Owns All Chat State

A single `useChat` hook encapsulates: `messages`, `mode`, `isLoading`, `error`, `citations`, and exposes `sendMessage`, `setMode`, `clearHistory`, and `retry`. Components receive data and callbacks via props -- no prop drilling beyond one level because `ChatShell` is the only orchestrator.

### AD-3: Markdown Rendering via react-markdown

`react-markdown` (with `remark-gfm` for tables/strikethrough) is the standard lightweight choice. It must be added as a dependency. Code blocks will use a simple `<pre><code>` with Tailwind `prose` classes; a full syntax highlighter (e.g., Prism) is deferred to a follow-up.

### AD-4: No External State Library

React `useState` + `useCallback` inside `useChat` is sufficient. No Redux, Zustand, or Jotai is needed -- the backend is stateless and conversation history lives in localStorage.

### AD-5: Tailwind `prose` for Markdown Typography

Tailwind's `@tailwindcss/typography` plugin provides the `prose` class for rendering markdown. It must be added as a devDependency and registered in `tailwind.config.ts`.

### AD-6: Admin Token for Sync via Prompt

The Sync Docs button will prompt the user for an admin token at click time (or read from an env-prefixed variable). The token is never persisted in localStorage.

---

## Phase 1: Foundation -- Library Layer

**Goal:** Implement the three library/utility files that every component depends on. No UI changes yet.

### Files

| File | Status | Action |
|------|--------|--------|
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/types.ts` | Complete | No changes needed |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/api.ts` | Placeholder (TODO) | Implement fully |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/lib/storage.ts` | Placeholder (TODO) | Implement fully |

### Changes

#### `lib/api.ts`

- Define a private `API_BASE_URL` constant reading from `process.env.NEXT_PUBLIC_API_BASE_URL` with a fallback to `"http://localhost:8000"`.
- Implement `chat(mode: ChatMode, messages: ChatMessage[]): Promise<ChatResponse>`:
  - `POST ${API_BASE_URL}/chat` with `Content-Type: application/json`.
  - Body: `{ mode, messages }`.
  - On non-OK response, throw a typed `ApiError` (define class with `status` and `message` fields).
  - Parse and return `ChatResponse`.
- Implement `getDocsStatus(): Promise<DocsStatusResponse>`:
  - `GET ${API_BASE_URL}/docs/status`.
- Implement `syncDocs(adminToken: string): Promise<DocsSyncStartResponse>`:
  - `POST ${API_BASE_URL}/docs/sync` with `X-Admin-Token` header.
- Implement `getSyncStatus(jobId: string): Promise<DocsSyncStatusResponse>`:
  - `GET ${API_BASE_URL}/docs/sync/${jobId}`.
- Export the `ApiError` class for error discrimination in the UI.

#### `lib/storage.ts`

- Define `STORAGE_KEYS` constant object: `{ MESSAGES: "langgraph-helper-messages", MODE: "langgraph-helper-mode" }`.
- Implement `loadMessages(): ChatMessage[]`:
  - Read from `localStorage`, parse JSON, return array or empty array on failure.
- Implement `saveMessages(messages: ChatMessage[]): void`:
  - Stringify and write to localStorage.
- Implement `clearMessages(): void`:
  - Remove the messages key.
- Implement `loadMode(): ChatMode`:
  - Read from localStorage, return `"offline"` if missing or invalid.
- Implement `saveMode(mode: ChatMode): void`:
  - Write to localStorage.
- All functions must handle `localStorage` being unavailable (SSR safety): wrap in try/catch, return defaults on error.

### Tests

| Test file | Covers |
|-----------|--------|
| `lib/api.test.ts` | `chat()`, `getDocsStatus()`, `syncDocs()`, `getSyncStatus()`, `ApiError` construction, network error handling, non-200 responses |
| `lib/storage.test.ts` | `loadMessages()`, `saveMessages()`, `clearMessages()`, `loadMode()`, `saveMode()`, SSR fallback (localStorage undefined), corrupt JSON handling |

### Test Setup Note

Phase 1 requires installing the test runner first. Add `vitest`, `@testing-library/react`, `@testing-library/jest-dom`, `@testing-library/user-event`, and `jsdom` as devDependencies. Create `vitest.config.ts` at the web root. Add a `"test"` script to `package.json`.

---

## Phase 2: State Management -- useChat Hook

**Goal:** Implement the central hook that all UI components consume.

### Files

| File | Status | Action |
|------|--------|--------|
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/hooks/useChat.ts` | Placeholder (TODO) | Implement fully |

### Changes

#### `hooks/useChat.ts`

- `"use client"` directive at top.
- Import `useState`, `useCallback`, `useEffect` from React.
- Import `chat` from `@/lib/api`, and `loadMessages`, `saveMessages`, `clearMessages`, `loadMode`, `saveMode` from `@/lib/storage`.
- Import `ChatMessage`, `ChatMode`, `Citation` from `@/lib/types`.
- Define return type interface `UseChatReturn`:
  ```
  messages: ChatMessage[]
  mode: ChatMode
  isLoading: boolean
  error: string | null
  citations: Citation[]       // citations from the last assistant response
  sendMessage: (content: string) => Promise<void>
  setMode: (mode: ChatMode) => void
  clearHistory: () => void
  retry: () => Promise<void>
  ```
- On mount (`useEffect`), load messages and mode from localStorage.
- `sendMessage`:
  1. Append `{ role: "user", content }` to messages state.
  2. Save messages to localStorage.
  3. Set `isLoading = true`, `error = null`.
  4. Call `chat(mode, updatedMessages)`.
  5. On success: append `{ role: "assistant", content: response.answer }` to messages, set `citations` to `response.citations`, save messages.
  6. On failure: set `error` to the error message. Do NOT remove the user message (so retry works).
  7. Set `isLoading = false`.
- `setMode`: update mode state and call `saveMode`.
- `clearHistory`: clear messages state, clear citations, call `clearMessages`.
- `retry`: if the last message is from the user and there is an error, re-call `sendMessage` logic with the existing messages (without duplicating the user message). If no error, no-op.

### Tests

| Test file | Covers |
|-----------|--------|
| `hooks/useChat.test.ts` | Initial load from localStorage, sendMessage happy path, sendMessage error path, retry after error, setMode persistence, clearHistory, loading state transitions, citations update |

Mock `@/lib/api` and `@/lib/storage` modules. Use `@testing-library/react`'s `renderHook` and `act`.

---

## Phase 3: Core UI Components

**Goal:** Implement the four primary chat components: `ModeToggle`, `MessageComposer`, `MessageList`, `CitationsPanel`.

### Files

| File | Status | Action |
|------|--------|--------|
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/components/ModeToggle.tsx` | Placeholder | Implement |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/components/MessageComposer.tsx` | Placeholder | Implement |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/components/MessageList.tsx` | Placeholder | Implement |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/components/CitationsPanel.tsx` | Placeholder | Implement |

### Dependencies to Install

```
npm install react-markdown remark-gfm
npm install -D @tailwindcss/typography
```

Update `tailwind.config.ts` to add `require("@tailwindcss/typography")` to the plugins array.

### Changes

#### `components/ModeToggle.tsx`

- Props interface `ModeToggleProps`: `{ mode: ChatMode; onChange: (mode: ChatMode) => void; disabled?: boolean }`.
- Render two buttons (or a segmented control) for "Offline" and "Online".
- Active mode button is visually highlighted (e.g., filled background, bold text).
- Inactive button has muted styling.
- `disabled` prop disables both buttons (used during loading).
- Accessibility: use `role="radiogroup"` with `aria-label`, each button has `role="radio"` with `aria-checked`.

#### `components/MessageComposer.tsx`

- Props interface `MessageComposerProps`: `{ onSend: (content: string) => void; disabled?: boolean }`.
- Internal state `input: string` for the textarea value.
- Render a `<textarea>` with placeholder "Ask a LangGraph question..." and a "Send" button.
- Enter key (without Shift) submits; Shift+Enter inserts newline.
- Send button is disabled when `input.trim()` is empty or `disabled` prop is true.
- On submit: call `onSend(input.trim())`, clear input.
- Auto-focus the textarea on mount.
- Textarea auto-grows vertically (up to a max height) using a simple `rows` + scroll approach or a `ref`-based auto-resize.

#### `components/MessageList.tsx`

- Props interface `MessageListProps`: `{ messages: ChatMessage[]; citations: Citation[]; isLoading: boolean }`.
- Render each message as a bubble/card:
  - User messages: right-aligned, colored background (e.g., blue-600 with white text).
  - Assistant messages: left-aligned, neutral background (e.g., gray-100 with dark text).
- Assistant message content is rendered via `react-markdown` with `remarkGfm` plugin, wrapped in Tailwind `prose` class for typography.
- After the last assistant message, if `citations.length > 0`, render `CitationsPanel` inline.
- If `isLoading` is true, render a typing indicator after the last message (three animated dots or a skeleton).
- Auto-scroll to bottom when new messages arrive (using a `ref` on a sentinel element + `useEffect` with `scrollIntoView`).
- Empty state: if no messages, show a centered welcome message with suggested questions.

#### `components/CitationsPanel.tsx`

- Props interface `CitationsPanelProps`: `{ citations: Citation[] }`.
- Render a collapsible section titled "Sources (N)" where N is the citation count.
- Each citation shows:
  - Title (if available) as a link to `source_url`, or the URL itself as fallback.
  - Line range (if available) in muted text, e.g., "Lines 10-25".
- Initially collapsed on mobile, expanded on desktop (use a `details`/`summary` or state toggle).
- Styled with a subtle border and muted background to distinguish from message content.

### Tests

| Test file | Covers |
|-----------|--------|
| `components/ModeToggle.test.tsx` | Renders both modes, highlights active mode, calls onChange on click, respects disabled prop, accessibility attributes |
| `components/MessageComposer.test.tsx` | Renders textarea and button, Enter submits, Shift+Enter does not submit, button disabled when empty, button disabled when disabled prop, clears input after send |
| `components/MessageList.test.tsx` | Renders user and assistant messages, renders markdown in assistant messages, shows loading indicator, auto-scrolls, shows empty state, shows citations after last assistant message |
| `components/CitationsPanel.test.tsx` | Renders citation count, renders source URLs as links, shows title when available, shows line range when available, handles empty citations, toggle expand/collapse |

---

## Phase 4: Shell and Page Integration

**Goal:** Wire everything together in `ChatShell` and update `app/page.tsx`.

### Files

| File | Status | Action |
|------|--------|--------|
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/components/ChatShell.tsx` | Placeholder | Implement |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/components/SyncDocsButton.tsx` | Placeholder | Implement |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/app/page.tsx` | Static placeholder | Update |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/app/layout.tsx` | Minimal | Update with Tailwind body classes |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/app/globals.css` | Minimal Tailwind directives | Add custom CSS variables and scrollbar styling |

### Changes

#### `components/SyncDocsButton.tsx`

- Props interface `SyncDocsButtonProps`: `{ disabled?: boolean }`.
- Internal state: `syncing: boolean`, `syncError: string | null`, `syncSuccess: boolean`.
- On click: prompt user for admin token via `window.prompt()` (simple, no extra UI for now).
- If token provided: call `syncDocs(token)`, then poll `getSyncStatus(jobId)` every 2 seconds until state is `"done"` or `"failed"`.
- Show spinner while syncing, success checkmark when done, error message on failure.
- Disable button while syncing.

#### `components/ChatShell.tsx`

- Add `"use client"` directive.
- Import and call `useChat()` hook.
- Layout structure (desktop, `min-h-screen`):
  ```
  +--------------------------------------------------+
  |  Header: Title + ModeToggle + SyncDocsButton     |
  +--------------------------------------------------+
  |                                                    |
  |  MessageList (flex-1, scrollable)                  |
  |                                                    |
  +--------------------------------------------------+
  |  Error banner (conditional)                        |
  +--------------------------------------------------+
  |  MessageComposer (sticky bottom)                   |
  +--------------------------------------------------+
  ```
- Error banner: if `error` is non-null, show a red/amber banner with the error message and a "Retry" button that calls `retry()`. Also a dismiss button that clears the error.
- Header contains:
  - App title "LangGraph Helper" on the left.
  - `ModeToggle` in the center.
  - `SyncDocsButton` and a "Clear" button (calls `clearHistory`) on the right.
- Pass all props down to child components from the hook.
- Responsive: on mobile, the header wraps into a stacked layout.

#### `app/page.tsx`

- Simply render `<ChatShell />`.
- Remove the placeholder text.

#### `app/layout.tsx`

- Add Tailwind utility classes to `<body>`: `className="bg-white text-gray-900 antialiased"`.
- Add a `<meta name="viewport" content="width=device-width, initial-scale=1" />` if not already present (Next.js may handle this).

#### `app/globals.css`

- Keep the three `@tailwind` directives.
- Add custom scrollbar styles for the message list (thin, subtle).
- Add a simple loading dot animation keyframe for the typing indicator.

### Tests

| Test file | Covers |
|-----------|--------|
| `components/ChatShell.test.tsx` | Renders all child components, passes props correctly, error banner appears on error, retry calls hook retry, clear button calls clearHistory |
| `components/SyncDocsButton.test.tsx` | Prompts for token, shows loading state, shows success, shows error, disabled while syncing |

---

## Phase 5: Polish, Accessibility, and Edge Cases

**Goal:** Handle edge cases, improve accessibility, and ensure production readiness.

### Files

All previously modified files receive targeted updates. No new files.

### Changes

1. **Keyboard navigation**: Ensure tab order is logical (ModeToggle -> MessageComposer textarea -> Send button). Add `aria-live="polite"` to the message list so screen readers announce new messages.

2. **Empty state for MessageList**: Show a centered card with:
   - "Ask me anything about LangGraph or LangChain"
   - 3-4 suggested question buttons (e.g., "What is StateGraph?", "How do I add nodes to a graph?", "Explain Sentence Window RAG"). Clicking a suggestion calls `sendMessage` with that text.

3. **Message length validation**: In `MessageComposer`, enforce a 10,000-character limit (matching backend `ChatMessage.content` max_length). Show a character counter when above 9,000 characters.

4. **Conversation length guard**: In `useChat`, if messages array exceeds 100 items (matching backend max_length), show a warning and disable sending. Suggest clearing history.

5. **Network error differentiation**: In `lib/api.ts`, distinguish between network errors (no response), HTTP errors (non-2xx), and JSON parse errors. Surface different messages in the UI.

6. **Dark mode foundation** (optional, low priority): Add `dark:` variants to key classes. Defer full dark mode to a separate ticket but lay the groundwork by using CSS variables in globals.css.

7. **Responsive breakpoints**:
   - Mobile (<640px): Full width, stacked header.
   - Tablet (640-1024px): Slight padding.
   - Desktop (>1024px): Centered max-width container (e.g., `max-w-4xl mx-auto`).

### Tests

| Test file | Covers |
|-----------|--------|
| Updates to existing test files | Empty state rendering, suggested questions fire sendMessage, character limit enforcement, conversation length warning |

---

## Phase 6: Test Infrastructure and Coverage

**Goal:** Set up the testing toolchain and ensure all tests pass with at least 80% coverage.

### Files

| File | Status | Action |
|------|--------|--------|
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/vitest.config.ts` | Does not exist | Create |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/vitest.setup.ts` | Does not exist | Create |
| `/Users/phantomghost/Desktop/Opsfleet/apps/web/package.json` | Exists | Add devDependencies and scripts |

### Changes

#### `vitest.config.ts`

```
- Define vitest config with jsdom environment
- Set globals: true for describe/it/expect
- Set setupFiles to vitest.setup.ts
- Set coverage thresholds: statements 80%, branches 80%, functions 80%, lines 80%
- Alias "@/*" to "./*" to match tsconfig paths
```

#### `vitest.setup.ts`

```
- Import @testing-library/jest-dom for extended matchers
- Mock localStorage if needed
- Mock next/navigation if needed
```

#### `package.json` updates

Add devDependencies:
- `vitest`
- `@vitest/coverage-v8`
- `@testing-library/react`
- `@testing-library/jest-dom`
- `@testing-library/user-event`
- `jsdom`

Add/update scripts:
- `"test": "vitest run"`
- `"test:watch": "vitest"`
- `"test:coverage": "vitest run --coverage"`

#### New dependencies (runtime):
- `react-markdown`
- `remark-gfm`

#### New devDependencies:
- `@tailwindcss/typography`

---

## Dependencies Between Phases

```
Phase 1 (lib/api.ts, lib/storage.ts)
  |
  v
Phase 2 (hooks/useChat.ts)    Phase 6 (test infrastructure)
  |                                |
  v                                |
Phase 3 (ModeToggle, MessageComposer, MessageList, CitationsPanel)
  |                                |
  v                                v
Phase 4 (ChatShell, SyncDocsButton, page.tsx, layout.tsx)
  |
  v
Phase 5 (Polish, accessibility, edge cases)
```

- **Phase 6 (test infra) can run in parallel with Phase 1 or Phase 2.** Tests for each phase should be written alongside the code in that phase (TDD), so the test toolchain should be set up early -- ideally as the first thing in Phase 1.
- **Phase 3 depends on Phase 2** because components receive data from `useChat`.
- **Phase 4 depends on Phase 3** because `ChatShell` composes the child components.
- **Phase 5 depends on Phase 4** because it polishes the integrated UI.

**Recommended execution order:**

1. Phase 6 (test infra setup -- do first so TDD is possible)
2. Phase 1 (library layer)
3. Phase 2 (useChat hook)
4. Phase 3 (core components)
5. Phase 4 (shell + page integration)
6. Phase 5 (polish)

---

## Risks

### HIGH

| Risk | Description | Mitigation |
|------|-------------|------------|
| CORS misconfiguration | Frontend at `localhost:3000` calling API at `localhost:8000` requires correct CORS. If headers are wrong, all API calls silently fail. | The backend already configures CORS via `CORS_ORIGINS` env var (default `http://localhost:3000`). Verify the header includes `Content-Type` and `X-Admin-Token` in `allow_headers` -- confirmed it does in `main.py`. |
| localStorage quota exceeded | Very long conversations could exceed the ~5MB localStorage limit. | Add a guard in `saveMessages` that catches `QuotaExceededError` and shows a user-facing warning suggesting to clear history. |

### MEDIUM

| Risk | Description | Mitigation |
|------|-------------|------------|
| Markdown XSS | `react-markdown` could render malicious content if the backend passes unsanitized HTML. | `react-markdown` does NOT render raw HTML by default (it strips it). Do NOT enable the `rehype-raw` plugin. This is safe by default. |
| Bundle size increase | `react-markdown` + `remark-gfm` add ~40-50KB gzipped. | Acceptable for this use case. If needed, lazy-load `react-markdown` via `next/dynamic`. |
| Env variable missing at build time | `NEXT_PUBLIC_API_BASE_URL` must be available at build time for Next.js. If missing, API calls hit `undefined`. | The fallback in `api.ts` defaults to `http://localhost:8000`. Docker Compose already passes the env var. |

### LOW

| Risk | Description | Mitigation |
|------|-------------|------------|
| No syntax highlighting | Code blocks in markdown will be plain `<pre><code>` without color. | Acceptable for v1. Add `rehype-highlight` or `react-syntax-highlighter` in a follow-up. |
| No streaming | Responses arrive all at once, not token-by-token. User sees a spinner then full answer. | The backend `POST /chat` is not streaming. This is acceptable for v1. Streaming can be added later by switching to SSE. |
| Dark mode incomplete | Phase 5 lays groundwork but does not fully implement dark mode. | Document as a follow-up ticket. Users get a clean light theme. |

---

## Summary of New/Modified Files

| File | Phase | Action |
|------|-------|--------|
| `apps/web/package.json` | 6 | Add dependencies |
| `apps/web/vitest.config.ts` | 6 | Create |
| `apps/web/vitest.setup.ts` | 6 | Create |
| `apps/web/tailwind.config.ts` | 3 | Add typography plugin |
| `apps/web/lib/api.ts` | 1 | Implement from placeholder |
| `apps/web/lib/api.test.ts` | 1 | Create |
| `apps/web/lib/storage.ts` | 1 | Implement from placeholder |
| `apps/web/lib/storage.test.ts` | 1 | Create |
| `apps/web/hooks/useChat.ts` | 2 | Implement from placeholder |
| `apps/web/hooks/useChat.test.ts` | 2 | Create |
| `apps/web/components/ModeToggle.tsx` | 3 | Implement from placeholder |
| `apps/web/components/ModeToggle.test.tsx` | 3 | Create |
| `apps/web/components/MessageComposer.tsx` | 3 | Implement from placeholder |
| `apps/web/components/MessageComposer.test.tsx` | 3 | Create |
| `apps/web/components/MessageList.tsx` | 3 | Implement from placeholder |
| `apps/web/components/MessageList.test.tsx` | 3 | Create |
| `apps/web/components/CitationsPanel.tsx` | 3 | Implement from placeholder |
| `apps/web/components/CitationsPanel.test.tsx` | 3 | Create |
| `apps/web/components/ChatShell.tsx` | 4 | Implement from placeholder |
| `apps/web/components/ChatShell.test.tsx` | 4 | Create |
| `apps/web/components/SyncDocsButton.tsx` | 4 | Implement from placeholder |
| `apps/web/components/SyncDocsButton.test.tsx` | 4 | Create |
| `apps/web/app/page.tsx` | 4 | Update from placeholder |
| `apps/web/app/layout.tsx` | 4 | Minor update |
| `apps/web/app/globals.css` | 4 | Add custom styles |

**Total: 25 files** (10 implementation, 10 test, 5 config/setup)

---

## Estimated Effort

| Phase | Estimate |
|-------|----------|
| Phase 6: Test infrastructure | ~30 min |
| Phase 1: Library layer | ~1 hour |
| Phase 2: useChat hook | ~1 hour |
| Phase 3: Core components | ~2-3 hours |
| Phase 4: Shell + integration | ~1-2 hours |
| Phase 5: Polish | ~1-2 hours |
| **Total** | **~6-9 hours** |
