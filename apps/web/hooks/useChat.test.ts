import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useChat } from "./useChat";
import * as api from "@/lib/api";
import * as storage from "@/lib/storage";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    chat: vi.fn(),
  };
});

vi.mock("@/lib/storage", () => ({
  loadMessages: vi.fn(() => []),
  saveMessages: vi.fn(() => true),
  clearMessages: vi.fn(),
  loadMode: vi.fn(() => "offline" as const),
  saveMode: vi.fn(() => true),
}));

const mockChat = vi.mocked(api.chat);
const mockLoadMessages = vi.mocked(storage.loadMessages);
const mockSaveMessages = vi.mocked(storage.saveMessages);
const mockClearMessages = vi.mocked(storage.clearMessages);
const mockLoadMode = vi.mocked(storage.loadMode);
const mockSaveMode = vi.mocked(storage.saveMode);

beforeEach(() => {
  vi.clearAllMocks();
  mockLoadMessages.mockReturnValue([]);
  mockLoadMode.mockReturnValue("offline");
});

describe("useChat", () => {
  it("returns initial state: empty messages, offline mode, not loading, null error, empty citations", () => {
    const { result } = renderHook(() => useChat());

    expect(result.current.messages).toEqual([]);
    expect(result.current.mode).toBe("offline");
    expect(result.current.isLoading).toBe(false);
    expect(result.current.error).toBeNull();
    expect(result.current.citations).toEqual([]);
  });

  it("loads messages from localStorage on mount", () => {
    const stored = [{ role: "user" as const, content: "hi" }];
    mockLoadMessages.mockReturnValue(stored);

    const { result } = renderHook(() => useChat());

    expect(mockLoadMessages).toHaveBeenCalledWith("default");
    expect(result.current.messages).toEqual(stored);
  });

  it("loads mode from localStorage on mount", () => {
    mockLoadMode.mockReturnValue("online");

    const { result } = renderHook(() => useChat());

    expect(mockLoadMode).toHaveBeenCalled();
    expect(result.current.mode).toBe("online");
  });

  it("sendMessage appends user message to state", async () => {
    mockChat.mockResolvedValue({ answer: "response", citations: [] });

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    expect(result.current.messages[0]).toEqual({ role: "user", content: "hello" });
  });

  it("sendMessage saves messages to localStorage after appending user message", async () => {
    mockChat.mockResolvedValue({ answer: "response", citations: [] });

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    // Should have saved at least once with the user message
    expect(mockSaveMessages).toHaveBeenCalled();
    const firstSaveCall = mockSaveMessages.mock.calls[0];
    expect(firstSaveCall[0]).toBe("default");
    expect(firstSaveCall[1]).toEqual(
      expect.arrayContaining([{ role: "user", content: "hello" }])
    );
  });

  it("sendMessage sets isLoading to true during API call", async () => {
    let resolveChat: (v: { answer: string; citations: never[] }) => void;
    mockChat.mockImplementation(
      () => new Promise((resolve) => { resolveChat = resolve; })
    );

    const { result } = renderHook(() => useChat());

    act(() => {
      result.current.sendMessage("hello");
    });

    // Wait for state update
    await act(async () => {});

    expect(result.current.isLoading).toBe(true);

    // Cleanup
    await act(async () => {
      resolveChat!({ answer: "done", citations: [] });
    });
  });

  it("sendMessage calls chat() with current mode and full message history", async () => {
    mockChat.mockResolvedValue({ answer: "response", citations: [] });

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    expect(mockChat).toHaveBeenCalledOnce();
    expect(mockChat).toHaveBeenCalledWith(
      "offline",
      expect.arrayContaining([{ role: "user", content: "hello" }])
    );
  });

  it("sendMessage appends assistant message on successful response", async () => {
    mockChat.mockResolvedValue({
      answer: "I can help with that",
      citations: [{ source_url: "https://example.com" }],
    });

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1]).toEqual({
      role: "assistant",
      content: "I can help with that",
      citations: [{ source_url: "https://example.com" }],
    });
  });

  it("sendMessage saves final messages to localStorage after response", async () => {
    mockChat.mockResolvedValue({ answer: "response", citations: [] });

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    // Last save call should include both user and assistant messages
    const lastCall = mockSaveMessages.mock.calls[mockSaveMessages.mock.calls.length - 1];
    expect(lastCall[1]).toHaveLength(2);
    expect(lastCall[1][0]).toEqual({ role: "user", content: "hello" });
    expect(lastCall[1][1]).toMatchObject({ role: "assistant", content: "response" });
  });

  it("sendMessage updates citations from response", async () => {
    const citations = [{ source_url: "https://example.com", title: "Docs" }];
    mockChat.mockResolvedValue({ answer: "response", citations });

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    expect(result.current.citations).toEqual(citations);
  });

  it("sendMessage sets isLoading to false after completion", async () => {
    mockChat.mockResolvedValue({ answer: "response", citations: [] });

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    expect(result.current.isLoading).toBe(false);
  });

  it("sendMessage sets error string on API failure", async () => {
    mockChat.mockRejectedValue(new Error("Network error"));

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    expect(result.current.error).toBe("Network error");
    expect(result.current.isLoading).toBe(false);
  });

  it("sendMessage does not append assistant message on API failure", async () => {
    mockChat.mockRejectedValue(new Error("fail"));

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    // Only user message should be present
    expect(result.current.messages).toHaveLength(1);
    expect(result.current.messages[0].role).toBe("user");
  });

  it("sendMessage preserves user message on API failure", async () => {
    mockChat.mockRejectedValue(new Error("fail"));

    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    expect(result.current.messages[0]).toEqual({ role: "user", content: "hello" });
  });

  it("setMode updates mode state", () => {
    const { result } = renderHook(() => useChat());

    act(() => {
      result.current.setMode("online");
    });

    expect(result.current.mode).toBe("online");
  });

  it("setMode calls saveMode on localStorage", () => {
    const { result } = renderHook(() => useChat());

    act(() => {
      result.current.setMode("online");
    });

    expect(mockSaveMode).toHaveBeenCalledWith("online");
  });

  it("clearHistory resets messages to empty array", async () => {
    mockChat.mockResolvedValue({ answer: "response", citations: [] });
    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    act(() => {
      result.current.clearHistory();
    });

    expect(result.current.messages).toEqual([]);
  });

  it("clearHistory calls clearMessages on localStorage", () => {
    const { result } = renderHook(() => useChat());

    act(() => {
      result.current.clearHistory();
    });

    expect(mockClearMessages).toHaveBeenCalledWith("default");
  });

  it("clearHistory resets citations to empty array", async () => {
    mockChat.mockResolvedValue({
      answer: "response",
      citations: [{ source_url: "https://example.com" }],
    });
    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    act(() => {
      result.current.clearHistory();
    });

    expect(result.current.citations).toEqual([]);
  });

  it("clearHistory resets error to null", async () => {
    mockChat.mockRejectedValue(new Error("fail"));
    const { result } = renderHook(() => useChat());

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    act(() => {
      result.current.clearHistory();
    });

    expect(result.current.error).toBeNull();
  });

  it("sendMessage is a no-op while isLoading is true", async () => {
    let resolveChat: (v: { answer: string; citations: never[] }) => void;
    mockChat.mockImplementation(
      () => new Promise((resolve) => { resolveChat = resolve; })
    );

    const { result } = renderHook(() => useChat());

    // Start first message
    act(() => {
      result.current.sendMessage("first");
    });
    await act(async () => {});
    expect(result.current.isLoading).toBe(true);

    // Try to send second message while loading
    await act(async () => {
      await result.current.sendMessage("second");
    });

    // Only one chat call should have been made
    expect(mockChat).toHaveBeenCalledOnce();

    // Cleanup
    await act(async () => {
      resolveChat!({ answer: "done", citations: [] });
    });
  });

  it("uses custom conversationId for localStorage operations", async () => {
    mockChat.mockResolvedValue({ answer: "response", citations: [] });
    const { result } = renderHook(() => useChat("custom-id"));

    expect(mockLoadMessages).toHaveBeenCalledWith("custom-id");

    await act(async () => {
      await result.current.sendMessage("hello");
    });

    expect(mockSaveMessages).toHaveBeenCalledWith("custom-id", expect.any(Array));

    act(() => {
      result.current.clearHistory();
    });

    expect(mockClearMessages).toHaveBeenCalledWith("custom-id");
  });

  it('defaults conversationId to "default"', () => {
    renderHook(() => useChat());

    expect(mockLoadMessages).toHaveBeenCalledWith("default");
  });
});
