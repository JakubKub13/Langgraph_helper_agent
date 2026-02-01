import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SyncDocsButton } from "./SyncDocsButton";
import * as api from "@/lib/api";

vi.mock("@/lib/api", () => ({
  syncDocs: vi.fn(),
  getSyncStatus: vi.fn(),
}));

const mockSyncDocs = vi.mocked(api.syncDocs);
const mockGetSyncStatus = vi.mocked(api.getSyncStatus);

describe("SyncDocsButton", () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('renders "Sync Docs" button in idle state', () => {
    render(<SyncDocsButton />);

    const btn = screen.getByRole("button", { name: /sync docs/i });
    expect(btn).toBeInTheDocument();
    expect(btn).toBeEnabled();
  });

  it("calls syncDocs when clicked", async () => {
    mockSyncDocs.mockResolvedValue({ started: true, job_id: "job-1" });
    mockGetSyncStatus.mockResolvedValue({ job_id: "job-1", state: "done" });

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));

    expect(mockSyncDocs).toHaveBeenCalledOnce();
  });

  it('shows "Syncing..." and disables button during sync', async () => {
    let resolveSyncDocs: (v: { started: boolean; job_id: string }) => void;
    mockSyncDocs.mockImplementation(
      () => new Promise((resolve) => { resolveSyncDocs = resolve; })
    );

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));

    expect(screen.getByRole("button")).toHaveTextContent(/syncing/i);
    expect(screen.getByRole("button")).toBeDisabled();

    // Cleanup: resolve the pending promise
    await act(async () => {
      resolveSyncDocs!({ started: true, job_id: "job-1" });
    });
  });

  it('polls getSyncStatus(jobId) while state is "running"', async () => {
    mockSyncDocs.mockResolvedValue({ started: true, job_id: "job-1" });
    mockGetSyncStatus
      .mockResolvedValueOnce({ job_id: "job-1", state: "running" })
      .mockResolvedValueOnce({ job_id: "job-1", state: "running" })
      .mockResolvedValueOnce({ job_id: "job-1", state: "done" });

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));

    // Advance through polling intervals
    await act(async () => { vi.advanceTimersByTime(2000); });
    await act(async () => { vi.advanceTimersByTime(2000); });
    await act(async () => { vi.advanceTimersByTime(2000); });

    expect(mockGetSyncStatus).toHaveBeenCalledWith("job-1");
    expect(mockGetSyncStatus.mock.calls.length).toBeGreaterThanOrEqual(2);
  });

  it('shows success indicator when sync state is "done"', async () => {
    mockSyncDocs.mockResolvedValue({ started: true, job_id: "job-1" });
    mockGetSyncStatus.mockResolvedValue({ job_id: "job-1", state: "done" });

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));
    await act(async () => { vi.advanceTimersByTime(2000); });

    expect(screen.getByRole("button")).toHaveTextContent(/done|synced|success/i);
  });

  it('shows error message when sync state is "failed"', async () => {
    mockSyncDocs.mockResolvedValue({ started: true, job_id: "job-1" });
    mockGetSyncStatus.mockResolvedValue({
      job_id: "job-1",
      state: "failed",
      error: "Download error",
    });

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));
    await act(async () => { vi.advanceTimersByTime(2000); });

    expect(screen.getByRole("button")).toHaveTextContent(/failed|error/i);
  });

  it("returns to idle after 3 seconds of success display", async () => {
    mockSyncDocs.mockResolvedValue({ started: true, job_id: "job-1" });
    mockGetSyncStatus.mockResolvedValue({ job_id: "job-1", state: "done" });

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));
    await act(async () => { vi.advanceTimersByTime(2000); });

    // Should show done
    expect(screen.getByRole("button")).toHaveTextContent(/done|synced|success/i);

    // After 3 seconds, back to idle
    await act(async () => { vi.advanceTimersByTime(3000); });

    expect(screen.getByRole("button")).toHaveTextContent(/sync docs/i);
    expect(screen.getByRole("button")).toBeEnabled();
  });

  it("button is disabled while syncing", async () => {
    mockSyncDocs.mockResolvedValue({ started: true, job_id: "job-1" });
    mockGetSyncStatus.mockResolvedValue({ job_id: "job-1", state: "running" });

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));

    expect(screen.getByRole("button")).toBeDisabled();
  });

  it("handles API error from syncDocs gracefully", async () => {
    mockSyncDocs.mockRejectedValue(new Error("Network error"));

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));

    expect(screen.getByRole("button")).toHaveTextContent(/failed|error/i);
  });

  it("clears polling interval on unmount", async () => {
    mockSyncDocs.mockResolvedValue({ started: true, job_id: "job-1" });
    mockGetSyncStatus.mockResolvedValue({ job_id: "job-1", state: "running" });

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    const { unmount } = render(<SyncDocsButton />);

    await user.click(screen.getByRole("button", { name: /sync docs/i }));
    await act(async () => { vi.advanceTimersByTime(2000); });

    const callsBefore = mockGetSyncStatus.mock.calls.length;
    unmount();

    // Advance timers after unmount — should not poll anymore
    await act(async () => { vi.advanceTimersByTime(10000); });
    expect(mockGetSyncStatus.mock.calls.length).toBe(callsBefore);
  });
});
