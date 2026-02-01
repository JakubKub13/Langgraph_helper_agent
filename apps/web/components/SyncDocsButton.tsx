"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import { syncDocs, getSyncStatus } from "@/lib/api";

type SyncState = "idle" | "syncing" | "done" | "failed";

const POLL_INTERVAL = 2000;
const RESET_DELAY = 3000;

export function SyncDocsButton() {
  const [status, setStatus] = useState<SyncState>("idle");
  const [jobId, setJobId] = useState<string | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const resetRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mountedRef = useRef(true);

  const clearTimers = useCallback(() => {
    if (pollRef.current !== null) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
    if (resetRef.current !== null) {
      clearTimeout(resetRef.current);
      resetRef.current = null;
    }
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      clearTimers();
    };
  }, [clearTimers]);

  // Poll when we have a jobId and status is syncing
  useEffect(() => {
    if (status !== "syncing" || !jobId) return;

    pollRef.current = setInterval(async () => {
      try {
        const result = await getSyncStatus(jobId);
        if (!mountedRef.current) return;

        if (result.state === "done") {
          clearTimers();
          setStatus("done");
        } else if (result.state === "failed") {
          clearTimers();
          setStatus("failed");
        }
      } catch {
        if (!mountedRef.current) return;
        clearTimers();
        setStatus("failed");
      }
    }, POLL_INTERVAL);

    return () => {
      if (pollRef.current !== null) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [status, jobId, clearTimers]);

  // Auto-reset after done/failed
  useEffect(() => {
    if (status !== "done" && status !== "failed") return;

    resetRef.current = setTimeout(() => {
      if (!mountedRef.current) return;
      setStatus("idle");
      setJobId(null);
    }, RESET_DELAY);

    return () => {
      if (resetRef.current !== null) {
        clearTimeout(resetRef.current);
        resetRef.current = null;
      }
    };
  }, [status]);

  async function handleClick() {
    if (status !== "idle") return;
    setStatus("syncing");

    try {
      const result = await syncDocs();
      if (!mountedRef.current) return;
      setJobId(result.job_id);
    } catch {
      if (!mountedRef.current) return;
      setStatus("failed");
    }
  }

  const isDisabled = status !== "idle";

  const label =
    status === "idle"
      ? "Sync Docs"
      : status === "syncing"
        ? "Syncing..."
        : status === "done"
          ? "Synced"
          : "Failed";

  const styleClass =
    status === "idle"
      ? "border-slate-300 text-slate-600 hover:bg-slate-100"
      : status === "syncing"
        ? "border-slate-300 text-slate-600 opacity-70 cursor-not-allowed"
        : status === "done"
          ? "border-emerald-300 text-emerald-600"
          : "border-red-300 text-red-600";

  return (
    <button
      type="button"
      onClick={handleClick}
      disabled={isDisabled}
      className={`rounded-lg border px-3 py-1.5 text-sm font-medium transition-colors disabled:cursor-not-allowed ${styleClass}`}
    >
      {label}
    </button>
  );
}
