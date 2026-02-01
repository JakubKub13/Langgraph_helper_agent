import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ModeToggle } from "./ModeToggle";

describe("ModeToggle", () => {
  it("renders two buttons labeled Offline and Online", () => {
    render(<ModeToggle mode="offline" onChange={() => {}} />);

    expect(screen.getByRole("button", { name: /offline/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /online/i })).toBeInTheDocument();
  });

  it("highlights active mode with correct styling (offline = slate bg)", () => {
    render(<ModeToggle mode="offline" onChange={() => {}} />);

    const offlineBtn = screen.getByRole("button", { name: /offline/i });
    const onlineBtn = screen.getByRole("button", { name: /online/i });

    expect(offlineBtn.className).toMatch(/bg-slate/);
    expect(onlineBtn.className).not.toMatch(/bg-emerald/);
  });

  it("highlights active mode with correct styling (online = emerald bg)", () => {
    render(<ModeToggle mode="online" onChange={() => {}} />);

    const offlineBtn = screen.getByRole("button", { name: /offline/i });
    const onlineBtn = screen.getByRole("button", { name: /online/i });

    expect(onlineBtn.className).toMatch(/bg-emerald/);
    expect(offlineBtn.className).not.toMatch(/bg-slate-[56]00/);
  });

  it('calls onChange("online") when Online clicked while in offline mode', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<ModeToggle mode="offline" onChange={onChange} />);

    await user.click(screen.getByRole("button", { name: /online/i }));

    expect(onChange).toHaveBeenCalledOnce();
    expect(onChange).toHaveBeenCalledWith("online");
  });

  it('calls onChange("offline") when Offline clicked while in online mode', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<ModeToggle mode="online" onChange={onChange} />);

    await user.click(screen.getByRole("button", { name: /offline/i }));

    expect(onChange).toHaveBeenCalledOnce();
    expect(onChange).toHaveBeenCalledWith("offline");
  });

  it("does not call onChange when clicking the already-active mode", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<ModeToggle mode="offline" onChange={onChange} />);

    await user.click(screen.getByRole("button", { name: /offline/i }));

    expect(onChange).not.toHaveBeenCalled();
  });

  it("disables both buttons when disabled={true}", () => {
    render(<ModeToggle mode="offline" onChange={() => {}} disabled />);

    expect(screen.getByRole("button", { name: /offline/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /online/i })).toBeDisabled();
  });

  it('applies aria-pressed="true" to the active button', () => {
    render(<ModeToggle mode="online" onChange={() => {}} />);

    expect(screen.getByRole("button", { name: /online/i })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: /offline/i })).toHaveAttribute("aria-pressed", "false");
  });

  it("wraps buttons in a group with aria-label", () => {
    render(<ModeToggle mode="offline" onChange={() => {}} />);

    expect(screen.getByRole("group", { name: /chat mode/i })).toBeInTheDocument();
  });
});
