import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import type { ChatMessage, ChatMode } from "@/lib/types";

// Mock fetch globally
const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

function mockResponse(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
  } as Response;
}

function mockJsonError(status: number): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.reject(new SyntaxError("Unexpected token")),
  } as Response;
}

beforeEach(() => {
  mockFetch.mockReset();
  // Default: env var not set — use localhost fallback
  delete process.env.NEXT_PUBLIC_API_BASE_URL;
});

// ── ApiError Class ──────────────────────────────────────────────

describe("ApiError", () => {
  it("constructs with status and message", async () => {
    const { ApiError } = await import("@/lib/api");
    const error = new ApiError(500, "Server Error");
    expect(error.status).toBe(500);
    expect(error.message).toBe("Server Error");
    expect(error.name).toBe("ApiError");
  });

  it("constructs with optional body", async () => {
    const { ApiError } = await import("@/lib/api");
    const body = { detail: [{ loc: ["body"], msg: "invalid" }] };
    const error = new ApiError(422, "Validation Error", body);
    expect(error.body).toEqual(body);
  });

  it("is an instance of Error", async () => {
    const { ApiError } = await import("@/lib/api");
    const error = new ApiError(500, "fail");
    expect(error).toBeInstanceOf(Error);
  });

  it("defaults body to undefined", async () => {
    const { ApiError } = await import("@/lib/api");
    const error = new ApiError(404, "Not Found");
    expect(error.body).toBeUndefined();
  });
});

// ── Base URL Configuration ──────────────────────────────────────

describe("Base URL configuration", () => {
  it("uses NEXT_PUBLIC_API_BASE_URL when set", async () => {
    process.env.NEXT_PUBLIC_API_BASE_URL = "https://api.example.com";
    // Re-import to pick up env change
    vi.resetModules();
    const { chat } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { answer: "test", citations: [] })
    );
    await chat("offline", [{ role: "user", content: "hello" }]);
    expect(mockFetch).toHaveBeenCalledWith(
      "https://api.example.com/chat",
      expect.anything()
    );
  });

  it("falls back to localhost:8000 when env is undefined", async () => {
    delete process.env.NEXT_PUBLIC_API_BASE_URL;
    vi.resetModules();
    const { chat } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { answer: "test", citations: [] })
    );
    await chat("offline", [{ role: "user", content: "hello" }]);
    expect(mockFetch).toHaveBeenCalledWith(
      "http://localhost:8000/chat",
      expect.anything()
    );
  });

  it("falls back to localhost:8000 when env is empty string", async () => {
    process.env.NEXT_PUBLIC_API_BASE_URL = "";
    vi.resetModules();
    const { chat } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { answer: "test", citations: [] })
    );
    await chat("offline", [{ role: "user", content: "hello" }]);
    expect(mockFetch).toHaveBeenCalledWith(
      "http://localhost:8000/chat",
      expect.anything()
    );
  });
});

// ── chat() ──────────────────────────────────────────────────────

describe("chat()", () => {
  let chat: (mode: ChatMode, messages: ChatMessage[]) => Promise<unknown>;

  beforeEach(async () => {
    vi.resetModules();
    const mod = await import("@/lib/api");
    chat = mod.chat;
  });

  it("sends correct POST request", async () => {
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { answer: "ok", citations: [] })
    );
    const messages: ChatMessage[] = [{ role: "user", content: "hello" }];
    await chat("offline", messages);

    expect(mockFetch).toHaveBeenCalledWith(
      "http://localhost:8000/chat",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({
          "Content-Type": "application/json",
        }),
        body: JSON.stringify({ mode: "offline", messages }),
      })
    );
  });

  it("returns typed ChatResponse on success", async () => {
    const body = {
      answer: "LangGraph is great",
      citations: [{ source_url: "https://docs.com", title: "Docs" }],
    };
    mockFetch.mockResolvedValueOnce(mockResponse(200, body));
    const result = await chat("online", [{ role: "user", content: "q" }]);
    expect(result).toEqual(body);
  });

  it("throws ApiError on 500 response", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(500, { detail: "Internal server error" })
    );
    await expect(
      chat("offline", [{ role: "user", content: "q" }])
    ).rejects.toThrow(ApiError);

    try {
      await chat("offline", [{ role: "user", content: "q" }]);
    } catch (e) {
      // Repeated call won't work without re-mock, so just check the first
    }
  });

  it("throws ApiError with status on 500", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(500, { detail: "Server error" })
    );
    try {
      await chat("offline", [{ role: "user", content: "q" }]);
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).status).toBe(500);
    }
  });

  it("throws ApiError on 422 validation error", async () => {
    const { ApiError } = await import("@/lib/api");
    const validationBody = {
      detail: [{ loc: ["body", "messages"], msg: "too short" }],
    };
    mockFetch.mockResolvedValueOnce(mockResponse(422, validationBody));
    try {
      await chat("offline", [{ role: "user", content: "q" }]);
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).status).toBe(422);
      expect((e as InstanceType<typeof ApiError>).body).toEqual(validationBody);
    }
  });

  it("throws ApiError on network failure", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    try {
      await chat("offline", [{ role: "user", content: "q" }]);
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).status).toBe(0);
    }
  });

  it("throws ApiError on invalid JSON response", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(mockJsonError(200));
    try {
      await chat("offline", [{ role: "user", content: "q" }]);
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
    }
  });
});

// ── getDocsStatus() ─────────────────────────────────────────────

describe("getDocsStatus()", () => {
  let getDocsStatus: () => Promise<unknown>;

  beforeEach(async () => {
    vi.resetModules();
    const mod = await import("@/lib/api");
    getDocsStatus = mod.getDocsStatus;
  });

  it("sends correct GET request", async () => {
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { last_synced_at: null, sources: [] })
    );
    await getDocsStatus();
    expect(mockFetch).toHaveBeenCalledWith(
      "http://localhost:8000/docs/status",
      expect.objectContaining({ method: "GET" })
    );
  });

  it("returns typed DocsStatusResponse on success", async () => {
    const body = { last_synced_at: "2025-01-01T00:00:00Z", sources: [] };
    mockFetch.mockResolvedValueOnce(mockResponse(200, body));
    const result = await getDocsStatus();
    expect(result).toEqual(body);
  });

  it("throws ApiError on server error", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(500, { detail: "Server error" })
    );
    await expect(getDocsStatus()).rejects.toThrow(ApiError);
  });

  it("does not send Content-Type header", async () => {
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { last_synced_at: null, sources: [] })
    );
    await getDocsStatus();
    const callArgs = mockFetch.mock.calls[0][1] as RequestInit;
    const headers = callArgs.headers as Record<string, string> | undefined;
    expect(headers?.["Content-Type"]).toBeUndefined();
  });
});

// ── syncDocs() ──────────────────────────────────────────────────

describe("syncDocs()", () => {
  let syncDocs: (adminToken: string) => Promise<unknown>;

  beforeEach(async () => {
    vi.resetModules();
    const mod = await import("@/lib/api");
    syncDocs = mod.syncDocs;
  });

  it("sends correct POST request with admin token header", async () => {
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { started: true, job_id: "abc-123" })
    );
    await syncDocs("my-secret-token");
    expect(mockFetch).toHaveBeenCalledWith(
      "http://localhost:8000/docs/sync",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({
          "X-Admin-Token": "my-secret-token",
        }),
      })
    );
  });

  it("returns typed DocsSyncStartResponse on success", async () => {
    const body = { started: true, job_id: "abc-123" };
    mockFetch.mockResolvedValueOnce(mockResponse(200, body));
    const result = await syncDocs("token");
    expect(result).toEqual(body);
  });

  it("throws ApiError on 403 forbidden", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(403, { detail: "Invalid admin token" })
    );
    try {
      await syncDocs("wrong-token");
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).status).toBe(403);
    }
  });

  it("throws ApiError on 422 missing header", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(422, { detail: "Missing header" })
    );
    try {
      await syncDocs("");
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).status).toBe(422);
    }
  });

  it("does not send request body", async () => {
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { started: true, job_id: "abc" })
    );
    await syncDocs("token");
    const callArgs = mockFetch.mock.calls[0][1] as RequestInit;
    expect(callArgs.body).toBeUndefined();
  });
});

// ── getSyncStatus() ─────────────────────────────────────────────

describe("getSyncStatus()", () => {
  let getSyncStatus: (jobId: string) => Promise<unknown>;

  beforeEach(async () => {
    vi.resetModules();
    const mod = await import("@/lib/api");
    getSyncStatus = mod.getSyncStatus;
  });

  it("sends correct GET request with job_id in URL", async () => {
    mockFetch.mockResolvedValueOnce(
      mockResponse(200, { job_id: "abc-123", state: "done" })
    );
    await getSyncStatus("abc-123");
    expect(mockFetch).toHaveBeenCalledWith(
      "http://localhost:8000/docs/sync/abc-123",
      expect.objectContaining({ method: "GET" })
    );
  });

  it("returns typed DocsSyncStatusResponse on success", async () => {
    const body = { job_id: "abc-123", state: "done" };
    mockFetch.mockResolvedValueOnce(mockResponse(200, body));
    const result = await getSyncStatus("abc-123");
    expect(result).toEqual(body);
  });

  it("throws ApiError on 404 not found", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(
      mockResponse(404, { detail: "Sync job abc not found" })
    );
    try {
      await getSyncStatus("abc");
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).status).toBe(404);
    }
  });

  it("handles running state with no error field", async () => {
    const body = { job_id: "abc-123", state: "running" };
    mockFetch.mockResolvedValueOnce(mockResponse(200, body));
    const result = await getSyncStatus("abc-123");
    expect(result).toEqual(body);
    expect((result as { error?: string }).error).toBeUndefined();
  });
});

// ── Error Edge Cases ────────────────────────────────────────────

describe("Error edge cases", () => {
  let chat: (mode: ChatMode, messages: ChatMessage[]) => Promise<unknown>;

  beforeEach(async () => {
    vi.resetModules();
    const mod = await import("@/lib/api");
    chat = mod.chat;
  });

  it("handles non-JSON error response body", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockResolvedValueOnce(mockJsonError(500));
    try {
      await chat("offline", [{ role: "user", content: "q" }]);
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).status).toBe(500);
    }
  });

  it("handles AbortError from fetch", async () => {
    const { ApiError } = await import("@/lib/api");
    const abortError = new DOMException("The operation was aborted", "AbortError");
    mockFetch.mockRejectedValueOnce(abortError);
    try {
      await chat("offline", [{ role: "user", content: "q" }]);
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).status).toBe(0);
    }
  });

  it("preserves original error message for network failures", async () => {
    const { ApiError } = await import("@/lib/api");
    mockFetch.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    try {
      await chat("offline", [{ role: "user", content: "q" }]);
      expect.fail("should have thrown");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as InstanceType<typeof ApiError>).message).toContain(
        "Failed to fetch"
      );
    }
  });
});
