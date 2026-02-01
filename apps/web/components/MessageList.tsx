"use client";

import { useEffect, useRef } from "react";
import type { MessageBubble } from "@/lib/types";
import { CitationsPanel } from "./CitationsPanel";

interface MessageListProps {
  messages: MessageBubble[];
  isLoading?: boolean;
}

export function MessageList({ messages, isLoading = false }: MessageListProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  if (messages.length === 0 && !isLoading) {
    return (
      <div className="flex-1 overflow-y-auto p-4 flex items-center justify-center">
        <p className="text-slate-400">No messages yet. Ask a question to get started.</p>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto p-4 space-y-4">
      {messages.map((msg, i) => (
        <div
          key={i}
          data-testid={`message-${i}`}
          data-role={msg.role}
          className={
            msg.role === "user"
              ? "flex justify-end"
              : "flex justify-start"
          }
        >
          <div
            className={
              msg.role === "user"
                ? "max-w-[80%] rounded-2xl rounded-br-sm bg-indigo-600 text-white px-4 py-3"
                : "max-w-[80%] rounded-2xl rounded-bl-sm bg-white border border-slate-200 text-slate-800 px-4 py-3 shadow-sm"
            }
          >
            <p className="whitespace-pre-wrap">{msg.content}</p>
            {msg.role === "assistant" &&
              msg.citations &&
              msg.citations.length > 0 && (
                <CitationsPanel citations={msg.citations} />
              )}
          </div>
        </div>
      ))}
      {isLoading && (
        <div
          data-testid="loading-indicator"
          aria-label="Loading response"
          className="flex justify-start"
        >
          <div className="flex gap-1 items-center px-4 py-3 rounded-2xl rounded-bl-sm bg-white border border-slate-200 shadow-sm">
            <span className="w-2 h-2 rounded-full bg-slate-400 animate-bounce" style={{ animationDelay: "0ms" }} />
            <span className="w-2 h-2 rounded-full bg-slate-400 animate-bounce" style={{ animationDelay: "150ms" }} />
            <span className="w-2 h-2 rounded-full bg-slate-400 animate-bounce" style={{ animationDelay: "300ms" }} />
          </div>
        </div>
      )}
      <div ref={bottomRef} />
    </div>
  );
}
