"use client";

import type { ChatMode } from "@/lib/types";

interface ModeToggleProps {
  mode: ChatMode;
  onChange: (mode: ChatMode) => void;
  disabled?: boolean;
}

export function ModeToggle({ mode, onChange, disabled = false }: ModeToggleProps) {
  return (
    <div role="group" aria-label="Chat mode" className="inline-flex rounded-lg border border-slate-200">
      <button
        type="button"
        aria-pressed={mode === "offline"}
        disabled={disabled}
        onClick={() => {
          if (mode !== "offline") onChange("offline");
        }}
        className={`px-3 py-1.5 text-sm font-medium rounded-l-lg transition-colors ${
          mode === "offline"
            ? "bg-slate-600 text-white"
            : "bg-white text-slate-600 hover:bg-slate-50"
        } disabled:opacity-50 disabled:cursor-not-allowed`}
      >
        Offline
      </button>
      <button
        type="button"
        aria-pressed={mode === "online"}
        disabled={disabled}
        onClick={() => {
          if (mode !== "online") onChange("online");
        }}
        className={`px-3 py-1.5 text-sm font-medium rounded-r-lg transition-colors ${
          mode === "online"
            ? "bg-emerald-500 text-white"
            : "bg-white text-slate-600 hover:bg-slate-50"
        } disabled:opacity-50 disabled:cursor-not-allowed`}
      >
        Online
      </button>
    </div>
  );
}
