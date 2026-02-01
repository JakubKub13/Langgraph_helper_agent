import { describe, it, expect, vi, beforeAll } from "vitest";
import { render, screen } from "@testing-library/react";
import { MessageList } from "./MessageList";
import type { MessageBubble } from "@/lib/types";

// jsdom doesn't implement scrollIntoView
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn();
});

describe("MessageList", () => {
  it("renders empty state message when messages array is empty", () => {
    render(<MessageList messages={[]} />);

    expect(screen.getByText(/no messages yet/i)).toBeInTheDocument();
  });

  it("renders user messages with right-aligned styling", () => {
    const messages: MessageBubble[] = [
      { role: "user", content: "Hello there" },
    ];
    render(<MessageList messages={messages} />);

    const bubble = screen.getByText("Hello there");
    expect(bubble.closest("[data-role='user']")).toBeInTheDocument();
  });

  it("renders assistant messages with left-aligned styling", () => {
    const messages: MessageBubble[] = [
      { role: "assistant", content: "Hi, how can I help?" },
    ];
    render(<MessageList messages={messages} />);

    const bubble = screen.getByText("Hi, how can I help?");
    expect(bubble.closest("[data-role='assistant']")).toBeInTheDocument();
  });

  it("renders CitationsPanel for assistant messages with citations", () => {
    const messages: MessageBubble[] = [
      {
        role: "assistant",
        content: "Here is the answer",
        citations: [{ source_url: "https://example.com", title: "Docs" }],
      },
    ];
    render(<MessageList messages={messages} />);

    expect(screen.getByText("Sources")).toBeInTheDocument();
    expect(screen.getByText("Docs")).toBeInTheDocument();
  });

  it("does not render CitationsPanel for user messages", () => {
    const messages: MessageBubble[] = [
      { role: "user", content: "My question" },
    ];
    render(<MessageList messages={messages} />);

    expect(screen.queryByText("Sources")).not.toBeInTheDocument();
  });

  it("does not render CitationsPanel for assistant messages with empty citations", () => {
    const messages: MessageBubble[] = [
      { role: "assistant", content: "No sources", citations: [] },
    ];
    render(<MessageList messages={messages} />);

    expect(screen.queryByText("Sources")).not.toBeInTheDocument();
  });

  it("shows loading indicator when isLoading={true}", () => {
    render(<MessageList messages={[]} isLoading />);

    expect(screen.getByTestId("loading-indicator")).toBeInTheDocument();
  });

  it("does not show loading indicator when isLoading={false}", () => {
    render(<MessageList messages={[]} isLoading={false} />);

    expect(screen.queryByTestId("loading-indicator")).not.toBeInTheDocument();
  });

  it("renders messages in correct order", () => {
    const messages: MessageBubble[] = [
      { role: "user", content: "First message" },
      { role: "assistant", content: "Second message" },
      { role: "user", content: "Third message" },
    ];
    render(<MessageList messages={messages} />);

    const items = screen.getAllByTestId(/^message-/);
    expect(items).toHaveLength(3);
    expect(items[0]).toHaveTextContent("First message");
    expect(items[1]).toHaveTextContent("Second message");
    expect(items[2]).toHaveTextContent("Third message");
  });

  it("calls scrollIntoView on the bottom anchor when messages change", () => {
    const messages: MessageBubble[] = [
      { role: "user", content: "Hello" },
    ];
    render(<MessageList messages={messages} />);

    expect(Element.prototype.scrollIntoView).toHaveBeenCalled();
  });
});
