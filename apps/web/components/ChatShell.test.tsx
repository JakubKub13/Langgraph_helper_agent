import { describe, it, expect, vi, beforeEach, beforeAll } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ChatShell } from "./ChatShell";
import type { ChatMode, Citation, MessageBubble } from "@/lib/types";

// jsdom doesn't implement scrollIntoView
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn();
});

interface MockUseChatState {
  messages: MessageBubble[];
  mode: ChatMode;
  isLoading: boolean;
  error: string | null;
  citations: Citation[];
  sendMessage: ReturnType<typeof vi.fn>;
  setMode: ReturnType<typeof vi.fn>;
  clearHistory: ReturnType<typeof vi.fn>;
}

const mockState: MockUseChatState = {
  messages: [],
  mode: "offline",
  isLoading: false,
  error: null,
  citations: [],
  sendMessage: vi.fn(),
  setMode: vi.fn(),
  clearHistory: vi.fn(),
};

vi.mock("@/hooks/useChat", () => ({
  useChat: () => mockState,
}));

beforeEach(() => {
  vi.clearAllMocks();
  mockState.messages = [];
  mockState.mode = "offline";
  mockState.isLoading = false;
  mockState.error = null;
  mockState.citations = [];
  mockState.sendMessage = vi.fn();
  mockState.setMode = vi.fn();
  mockState.clearHistory = vi.fn();
});

describe("ChatShell", () => {
  it("renders ModeToggle component", () => {
    render(<ChatShell />);

    expect(screen.getByRole("group", { name: /chat mode/i })).toBeInTheDocument();
  });

  it("renders MessageList component", () => {
    render(<ChatShell />);

    expect(screen.getByText(/no messages yet/i)).toBeInTheDocument();
  });

  it("renders MessageComposer component", () => {
    render(<ChatShell />);

    expect(screen.getByPlaceholderText(/ask about langgraph/i)).toBeInTheDocument();
  });

  it("renders SyncDocsButton", () => {
    render(<ChatShell />);

    expect(screen.getByRole("button", { name: /sync docs/i })).toBeInTheDocument();
  });

  it('renders header with "LangGraph Helper" title', () => {
    render(<ChatShell />);

    expect(screen.getByText("LangGraph Helper")).toBeInTheDocument();
  });

  it('renders "Clear History" button', () => {
    render(<ChatShell />);

    expect(screen.getByRole("button", { name: /clear history/i })).toBeInTheDocument();
  });

  it("ModeToggle receives mode and onChange from useChat", async () => {
    const user = userEvent.setup();
    render(<ChatShell />);

    await user.click(screen.getByRole("button", { name: /online/i }));

    expect(mockState.setMode).toHaveBeenCalledWith("online");
  });

  it("MessageComposer disabled prop matches isLoading state", () => {
    mockState.isLoading = true;

    render(<ChatShell />);

    expect(screen.getByPlaceholderText(/ask about langgraph/i)).toBeDisabled();
  });

  it('clicking "Clear History" calls clearHistory', async () => {
    const user = userEvent.setup();
    render(<ChatShell />);

    await user.click(screen.getByRole("button", { name: /clear history/i }));

    expect(mockState.clearHistory).toHaveBeenCalledOnce();
  });

  it("displays error banner when error is non-null", () => {
    mockState.error = "Something went wrong";

    render(<ChatShell />);

    expect(screen.getByText("Something went wrong")).toBeInTheDocument();
  });

  it("error banner is hidden when error is null", () => {
    render(<ChatShell />);

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
