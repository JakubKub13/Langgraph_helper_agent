"use client";

import { useChat } from "@/hooks/useChat";
import { ModeToggle } from "./ModeToggle";
import { MessageList } from "./MessageList";
import { MessageComposer } from "./MessageComposer";
import { SyncDocsButton } from "./SyncDocsButton";

export function ChatShell() {
  const {
    messages,
    mode,
    isLoading,
    error,
    sendMessage,
    setMode,
    clearHistory,
    clearError,
  } = useChat();

  return (
    <div className="flex flex-col h-screen max-w-4xl mx-auto">
      {/* Header */}
      <header className="flex items-center justify-between px-4 py-3 border-b border-slate-200 bg-white">
        <h1 className="text-lg font-semibold text-slate-800">LangGraph Helper</h1>
        <div className="flex items-center gap-3">
          <ModeToggle mode={mode} onChange={setMode} disabled={isLoading} />
          <SyncDocsButton />
          <button
            type="button"
            onClick={clearHistory}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100"
          >
            Clear History
          </button>
        </div>
      </header>

      {/* Message area */}
      <MessageList messages={messages} isLoading={isLoading} />

      {/* Error banner */}
      {error && (
        <div role="alert" className="flex items-center justify-between px-4 py-2 bg-red-50 border-t border-red-200 text-red-600 text-sm">
          <span>{error}</span>
          <button
            type="button"
            onClick={clearError}
            className="ml-3 text-red-400 hover:text-red-600 text-xs underline shrink-0"
            aria-label="Dismiss error"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Input */}
      <MessageComposer onSend={sendMessage} disabled={isLoading} />
    </div>
  );
}
