/**
 * API client for backend communication.
 *
 * Provides typed fetch wrappers for every FastAPI endpoint.
 * All functions throw {@link ApiError} on failure (HTTP errors,
 * network errors, or invalid responses).
 */

import type {
  ChatMessage,
  ChatMode,
  ChatResponse,
  DocsStatusResponse,
  DocsSyncStartResponse,
  DocsSyncStatusResponse,
} from "@/lib/types";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

/**
 * Custom error class for API failures.
 *
 * Carries the HTTP status code (0 for network errors),
 * a human-readable message, and the optional raw response body.
 */
export class ApiError extends Error {
  public readonly status: number;
  public readonly body: unknown;

  constructor(status: number, message: string, body?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

/**
 * Extract a user-friendly error message from a parsed error body.
 * FastAPI uses `{ detail: string | Array }` for all HTTP errors.
 */
function extractDetail(body: unknown): string | undefined {
  if (
    typeof body === "object" &&
    body !== null &&
    "detail" in body &&
    typeof (body as { detail: unknown }).detail === "string"
  ) {
    return (body as { detail: string }).detail;
  }
  return undefined;
}

/** Default timeout for API requests in milliseconds (30 seconds). */
const DEFAULT_TIMEOUT_MS = 30_000;

/**
 * Map HTTP status codes to user-friendly error messages.
 */
function friendlyMessage(status: number, detail: string | undefined): string {
  if (detail) return detail;
  switch (status) {
    case 503:
      return "A required service is currently unavailable. Please try again.";
    case 504:
      return "The request timed out. Please try again.";
    case 429:
      return "Too many requests. Please wait a moment and try again.";
    case 422:
      return "Invalid request. Please check your input.";
    default:
      return `Request failed (${status}). Please try again.`;
  }
}

/**
 * Core fetch wrapper. Not exported — consumers use the typed wrappers.
 *
 * @param path  - URL path starting with `/` (e.g. `/chat`).
 * @param options - Standard `RequestInit` options.
 * @returns Parsed JSON response cast to `T`.
 * @throws {ApiError} On network errors, non-2xx responses, or JSON parse failures.
 */
async function fetchApi<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`;

  let response: Response;

  // Apply a timeout via AbortController
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), DEFAULT_TIMEOUT_MS);

  try {
    response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(0, "Request timed out. Please try again.");
    }
    const message =
      err instanceof Error
        ? `Unable to reach the server. Please check your connection.`
        : "Unable to reach the server. Please check your connection.";
    throw new ApiError(0, message);
  } finally {
    clearTimeout(timeoutId);
  }

  if (!response.ok) {
    let body: unknown;
    try {
      body = await response.json();
    } catch {
      // Response body is not JSON — use generic message
    }
    const detail = extractDetail(body);
    const message = friendlyMessage(response.status, detail);
    throw new ApiError(response.status, message, body);
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(response.status, "Invalid response from server.");
  }
}

/**
 * Send a chat message to the LangGraph agent.
 *
 * @param mode     - `"offline"` or `"online"`.
 * @param messages - Conversation history.
 * @returns The agent's answer and citations.
 * @throws {ApiError} On failure.
 */
export async function chat(
  mode: ChatMode,
  messages: ChatMessage[]
): Promise<ChatResponse> {
  return fetchApi<ChatResponse>("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, messages }),
  });
}

/**
 * Get the current documentation sync status.
 *
 * @returns Last sync timestamp and list of synced sources.
 * @throws {ApiError} On failure.
 */
export async function getDocsStatus(): Promise<DocsStatusResponse> {
  return fetchApi<DocsStatusResponse>("/docs/status", {
    method: "GET",
  });
}

/**
 * Trigger a documentation sync.
 *
 * @returns Sync start confirmation with job ID.
 * @throws {ApiError} On failure.
 */
export async function syncDocs(): Promise<DocsSyncStartResponse> {
  return fetchApi<DocsSyncStartResponse>("/docs/sync", {
    method: "POST",
  });
}

/**
 * Poll the status of a documentation sync job.
 *
 * @param jobId - The job ID returned by {@link syncDocs}.
 * @returns Current sync job state.
 * @throws {ApiError} On failure (including 404 for unknown job).
 */
export async function getSyncStatus(
  jobId: string
): Promise<DocsSyncStatusResponse> {
  return fetchApi<DocsSyncStatusResponse>(`/docs/sync/${jobId}`, {
    method: "GET",
  });
}
