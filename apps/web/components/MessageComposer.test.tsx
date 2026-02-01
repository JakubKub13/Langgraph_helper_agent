import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MessageComposer } from "./MessageComposer";

describe("MessageComposer", () => {
  it("renders a textarea and a submit button", () => {
    render(<MessageComposer onSend={() => {}} />);

    expect(screen.getByRole("textbox")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /send/i })).toBeInTheDocument();
  });

  it("submit button is disabled when textarea is empty", () => {
    render(<MessageComposer onSend={() => {}} />);

    expect(screen.getByRole("button", { name: /send/i })).toBeDisabled();
  });

  it("submit button is disabled when textarea contains only whitespace", async () => {
    const user = userEvent.setup();
    render(<MessageComposer onSend={() => {}} />);

    await user.type(screen.getByRole("textbox"), "   ");

    expect(screen.getByRole("button", { name: /send/i })).toBeDisabled();
  });

  it("submit button is disabled when disabled={true}", async () => {
    const user = userEvent.setup();
    render(<MessageComposer onSend={() => {}} disabled />);

    await user.type(screen.getByRole("textbox"), "hello");

    expect(screen.getByRole("button", { name: /send/i })).toBeDisabled();
  });

  it("calls onSend with trimmed content when submit button is clicked", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    render(<MessageComposer onSend={onSend} />);

    await user.type(screen.getByRole("textbox"), "  hello world  ");
    await user.click(screen.getByRole("button", { name: /send/i }));

    expect(onSend).toHaveBeenCalledOnce();
    expect(onSend).toHaveBeenCalledWith("hello world");
  });

  it("calls onSend when Enter is pressed (without Shift)", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    render(<MessageComposer onSend={onSend} />);

    await user.type(screen.getByRole("textbox"), "hello");
    await user.keyboard("{Enter}");

    expect(onSend).toHaveBeenCalledOnce();
    expect(onSend).toHaveBeenCalledWith("hello");
  });

  it("does NOT call onSend when Shift+Enter is pressed", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    render(<MessageComposer onSend={onSend} />);

    await user.type(screen.getByRole("textbox"), "hello");
    await user.keyboard("{Shift>}{Enter}{/Shift}");

    expect(onSend).not.toHaveBeenCalled();
  });

  it("clears textarea after successful submission", async () => {
    const user = userEvent.setup();
    render(<MessageComposer onSend={() => {}} />);

    const textarea = screen.getByRole("textbox");
    await user.type(textarea, "hello");
    await user.click(screen.getByRole("button", { name: /send/i }));

    expect(textarea).toHaveValue("");
  });

  it("uses the placeholder prop value on the textarea", () => {
    render(<MessageComposer onSend={() => {}} placeholder="Custom placeholder" />);

    expect(screen.getByPlaceholderText("Custom placeholder")).toBeInTheDocument();
  });

  it('defaults placeholder to "Ask about LangGraph..."', () => {
    render(<MessageComposer onSend={() => {}} />);

    expect(screen.getByPlaceholderText("Ask about LangGraph...")).toBeInTheDocument();
  });

  it("textarea is disabled when disabled={true}", () => {
    render(<MessageComposer onSend={() => {}} disabled />);

    expect(screen.getByRole("textbox")).toBeDisabled();
  });

  it("does not call onSend with empty string", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    render(<MessageComposer onSend={onSend} />);

    // Try submitting with Enter on empty textarea
    await user.click(screen.getByRole("textbox"));
    await user.keyboard("{Enter}");

    expect(onSend).not.toHaveBeenCalled();
  });
});
