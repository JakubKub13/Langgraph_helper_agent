import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import type { ChatMessage } from "@/lib/types";

// Store original localStorage for SSR simulation
const originalLocalStorage = window.localStorage;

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

beforeEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
});

afterEach(() => {
  restoreLocalStorage();
});

// ── isStorageAvailable() ────────────────────────────────────

describe("isStorageAvailable()", () => {
  it("returns true when localStorage is available", async () => {
    const { isStorageAvailable } = await import("@/lib/storage");
    expect(isStorageAvailable()).toBe(true);
  });

  it("returns false when localStorage is undefined", async () => {
    const { isStorageAvailable } = await import("@/lib/storage");
    simulateNoLocalStorage();
    expect(isStorageAvailable()).toBe(false);
  });

  it("returns false when setItem throws", async () => {
    const { isStorageAvailable } = await import("@/lib/storage");
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("Quota exceeded", "QuotaExceededError");
    });
    expect(isStorageAvailable()).toBe(false);
  });

  it("returns false when removeItem throws", async () => {
    const { isStorageAvailable } = await import("@/lib/storage");
    vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => {
      throw new DOMException("Security error", "SecurityError");
    });
    expect(isStorageAvailable()).toBe(false);
  });
});

// ── STORAGE_KEYS ────────────────────────────────────────────

describe("STORAGE_KEYS", () => {
  it("has MESSAGES_PREFIX key", async () => {
    const { STORAGE_KEYS } = await import("@/lib/storage");
    expect(STORAGE_KEYS.MESSAGES_PREFIX).toBe("langgraph-helper-messages");
  });

  it("has MODE key", async () => {
    const { STORAGE_KEYS } = await import("@/lib/storage");
    expect(STORAGE_KEYS.MODE).toBe("langgraph-helper-mode");
  });
});

// ── loadMessages() ──────────────────────────────────────────

describe("loadMessages()", () => {
  it("returns empty array when key does not exist", async () => {
    const { loadMessages } = await import("@/lib/storage");
    expect(loadMessages("conv-1")).toEqual([]);
  });

  it("returns stored messages after save", async () => {
    const { loadMessages, saveMessages } = await import("@/lib/storage");
    const messages: ChatMessage[] = [
      { role: "user", content: "hello" },
      { role: "assistant", content: "hi there" },
    ];
    saveMessages("conv-1", messages);
    expect(loadMessages("conv-1")).toEqual(messages);
  });

  it("returns empty array for corrupt JSON", async () => {
    const { loadMessages, STORAGE_KEYS } = await import("@/lib/storage");
    localStorage.setItem(
      `${STORAGE_KEYS.MESSAGES_PREFIX}:conv-1`,
      "not-json{{"
    );
    expect(loadMessages("conv-1")).toEqual([]);
  });

  it("returns empty array when value is not an array", async () => {
    const { loadMessages, STORAGE_KEYS } = await import("@/lib/storage");
    localStorage.setItem(
      `${STORAGE_KEYS.MESSAGES_PREFIX}:conv-1`,
      JSON.stringify("hello")
    );
    expect(loadMessages("conv-1")).toEqual([]);
  });

  it("returns empty array when array contains invalid items", async () => {
    const { loadMessages, STORAGE_KEYS } = await import("@/lib/storage");
    localStorage.setItem(
      `${STORAGE_KEYS.MESSAGES_PREFIX}:conv-1`,
      JSON.stringify([{ bad: "data" }])
    );
    expect(loadMessages("conv-1")).toEqual([]);
  });

  it("returns empty array when localStorage is unavailable (SSR)", async () => {
    const { loadMessages } = await import("@/lib/storage");
    simulateNoLocalStorage();
    expect(loadMessages("conv-1")).toEqual([]);
  });

  it("uses conversation ID in storage key", async () => {
    const { saveMessages, STORAGE_KEYS } = await import("@/lib/storage");
    const spy = vi.spyOn(Storage.prototype, "setItem");
    saveMessages("my-conv", [{ role: "user", content: "test" }]);
    expect(spy).toHaveBeenCalledWith(
      `${STORAGE_KEYS.MESSAGES_PREFIX}:my-conv`,
      expect.any(String)
    );
  });

  it("isolates different conversation IDs", async () => {
    const { loadMessages, saveMessages } = await import("@/lib/storage");
    const msgs1: ChatMessage[] = [{ role: "user", content: "conv1" }];
    const msgs2: ChatMessage[] = [{ role: "assistant", content: "conv2" }];
    saveMessages("conv-1", msgs1);
    saveMessages("conv-2", msgs2);
    expect(loadMessages("conv-1")).toEqual(msgs1);
    expect(loadMessages("conv-2")).toEqual(msgs2);
  });
});

// ── saveMessages() ──────────────────────────────────────────

describe("saveMessages()", () => {
  it("returns true on successful save", async () => {
    const { saveMessages } = await import("@/lib/storage");
    const result = saveMessages("conv-1", [
      { role: "user", content: "hello" },
    ]);
    expect(result).toBe(true);
  });

  it("persists messages to localStorage", async () => {
    const { saveMessages, STORAGE_KEYS } = await import("@/lib/storage");
    const messages: ChatMessage[] = [{ role: "user", content: "hello" }];
    saveMessages("conv-1", messages);
    const raw = localStorage.getItem(
      `${STORAGE_KEYS.MESSAGES_PREFIX}:conv-1`
    );
    expect(JSON.parse(raw!)).toEqual(messages);
  });

  it("returns false when localStorage is unavailable (SSR)", async () => {
    const { saveMessages } = await import("@/lib/storage");
    simulateNoLocalStorage();
    const result = saveMessages("conv-1", [
      { role: "user", content: "hello" },
    ]);
    expect(result).toBe(false);
  });

  it("returns false on QuotaExceededError", async () => {
    const { saveMessages } = await import("@/lib/storage");
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("Storage quota exceeded", "QuotaExceededError");
    });
    const result = saveMessages("conv-1", [
      { role: "user", content: "hello" },
    ]);
    expect(result).toBe(false);
  });

  it("returns false on generic storage error", async () => {
    const { saveMessages } = await import("@/lib/storage");
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("Unknown storage error");
    });
    const result = saveMessages("conv-1", [
      { role: "user", content: "hello" },
    ]);
    expect(result).toBe(false);
  });

  it("overwrites existing messages", async () => {
    const { saveMessages, loadMessages } = await import("@/lib/storage");
    saveMessages("conv-1", [{ role: "user", content: "first" }]);
    saveMessages("conv-1", [{ role: "user", content: "second" }]);
    expect(loadMessages("conv-1")).toEqual([
      { role: "user", content: "second" },
    ]);
  });

  it("uses conversation ID in storage key", async () => {
    const { saveMessages, STORAGE_KEYS } = await import("@/lib/storage");
    const spy = vi.spyOn(Storage.prototype, "setItem");
    saveMessages("test-id", [{ role: "user", content: "test" }]);
    expect(spy).toHaveBeenCalledWith(
      `${STORAGE_KEYS.MESSAGES_PREFIX}:test-id`,
      expect.any(String)
    );
  });
});

// ── clearMessages() ─────────────────────────────────────────

describe("clearMessages()", () => {
  it("removes messages from localStorage", async () => {
    const { saveMessages, clearMessages, STORAGE_KEYS } = await import(
      "@/lib/storage"
    );
    saveMessages("conv-1", [{ role: "user", content: "hello" }]);
    clearMessages("conv-1");
    const raw = localStorage.getItem(
      `${STORAGE_KEYS.MESSAGES_PREFIX}:conv-1`
    );
    expect(raw).toBeNull();
  });

  it("does not throw when key does not exist", async () => {
    const { clearMessages } = await import("@/lib/storage");
    expect(() => clearMessages("nonexistent")).not.toThrow();
  });

  it("does not throw when localStorage is unavailable (SSR)", async () => {
    const { clearMessages } = await import("@/lib/storage");
    simulateNoLocalStorage();
    expect(() => clearMessages("conv-1")).not.toThrow();
  });

  it("only removes specified conversation", async () => {
    const { saveMessages, clearMessages, loadMessages } = await import(
      "@/lib/storage"
    );
    saveMessages("conv-1", [{ role: "user", content: "one" }]);
    saveMessages("conv-2", [{ role: "user", content: "two" }]);
    clearMessages("conv-1");
    expect(loadMessages("conv-1")).toEqual([]);
    expect(loadMessages("conv-2")).toEqual([
      { role: "user", content: "two" },
    ]);
  });
});

// ── loadMode() ──────────────────────────────────────────────

describe("loadMode()", () => {
  it("returns 'offline' when key does not exist", async () => {
    const { loadMode } = await import("@/lib/storage");
    expect(loadMode()).toBe("offline");
  });

  it("returns 'offline' when stored value is invalid", async () => {
    const { loadMode, STORAGE_KEYS } = await import("@/lib/storage");
    localStorage.setItem(STORAGE_KEYS.MODE, "invalid-mode");
    expect(loadMode()).toBe("offline");
  });

  it("returns 'offline' when localStorage is unavailable (SSR)", async () => {
    const { loadMode } = await import("@/lib/storage");
    simulateNoLocalStorage();
    expect(loadMode()).toBe("offline");
  });

  it("returns stored 'offline' mode", async () => {
    const { loadMode, saveMode } = await import("@/lib/storage");
    saveMode("offline");
    expect(loadMode()).toBe("offline");
  });

  it("returns stored 'online' mode", async () => {
    const { loadMode, saveMode } = await import("@/lib/storage");
    saveMode("online");
    expect(loadMode()).toBe("online");
  });

  it("returns 'offline' when stored value is empty string", async () => {
    const { loadMode, STORAGE_KEYS } = await import("@/lib/storage");
    localStorage.setItem(STORAGE_KEYS.MODE, "");
    expect(loadMode()).toBe("offline");
  });
});

// ── saveMode() ──────────────────────────────────────────────

describe("saveMode()", () => {
  it("returns true on successful save", async () => {
    const { saveMode } = await import("@/lib/storage");
    expect(saveMode("online")).toBe(true);
  });

  it("persists mode to localStorage", async () => {
    const { saveMode, STORAGE_KEYS } = await import("@/lib/storage");
    saveMode("online");
    expect(localStorage.getItem(STORAGE_KEYS.MODE)).toBe("online");
  });

  it("returns false when localStorage is unavailable (SSR)", async () => {
    const { saveMode } = await import("@/lib/storage");
    simulateNoLocalStorage();
    expect(saveMode("offline")).toBe(false);
  });

  it("returns false on QuotaExceededError", async () => {
    const { saveMode } = await import("@/lib/storage");
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("Storage quota exceeded", "QuotaExceededError");
    });
    expect(saveMode("online")).toBe(false);
  });

  it("overwrites existing mode", async () => {
    const { saveMode, loadMode } = await import("@/lib/storage");
    saveMode("online");
    saveMode("offline");
    expect(loadMode()).toBe("offline");
  });

  it("uses correct storage key", async () => {
    const { saveMode, STORAGE_KEYS } = await import("@/lib/storage");
    const spy = vi.spyOn(Storage.prototype, "setItem");
    saveMode("online");
    expect(spy).toHaveBeenCalledWith(STORAGE_KEYS.MODE, "online");
  });
});
