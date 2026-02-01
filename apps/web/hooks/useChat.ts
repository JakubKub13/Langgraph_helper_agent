"use client";

import { useState, useCallback, useRef } from "react";
import type { ChatMode, Citation, MessageBubble, ChatMessage } from "@/lib/types";
import { ApiError, chat } from "@/lib/api";
import { loadMessages, saveMessages, clearMessages, loadMode, saveMode } from "@/lib/storage";

interface UseChatReturn {
  messages: MessageBubble[];
  mode: ChatMode;
  isLoading: boolean;
  error: string | null;
  citations: Citation[];
  sendMessage: (content: string) => Promise<void>;
  setMode: (mode: ChatMode) => void;
  clearHistory: () => void;
  clearError: () => void;
}

export function useChat(conversationId: string = "default"): UseChatReturn {
  const [messages, setMessages] = useState<MessageBubble[]>(() =>
    loadMessages(conversationId)
  );
  const [mode, setModeState] = useState<ChatMode>(() => loadMode());
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [citations, setCitations] = useState<Citation[]>([]);
  const loadingRef = useRef(false);
  const messagesRef = useRef(messages);
  messagesRef.current = messages;

  const sendMessage = useCallback(
    async (content: string) => {
      if (loadingRef.current) return;

      const userMessage: MessageBubble = { role: "user", content };

      setMessages((prev) => {
        const updated = [...prev, userMessage];
        saveMessages(conversationId, updated as ChatMessage[]);
        return updated;
      });

      setIsLoading(true);
      loadingRef.current = true;
      setError(null);

      try {
        const allMessages: ChatMessage[] = [
          ...messagesRef.current,
          { role: "user", content },
        ];
        const response = await chat(mode, allMessages);

        const assistantMessage: MessageBubble = {
          role: "assistant",
          content: response.answer,
          citations: response.citations,
        };

        setMessages((prev) => {
          const updated = [...prev, assistantMessage];
          saveMessages(conversationId, updated as ChatMessage[]);
          return updated;
        });

        setCitations(response.citations);
      } catch (err) {
        let message: string;
        if (err instanceof ApiError) {
          message = err.message;
        } else if (err instanceof Error) {
          message = err.message;
        } else {
          message = "An unexpected error occurred. Please try again.";
        }
        setError(message);
      } finally {
        setIsLoading(false);
        loadingRef.current = false;
      }
    },
    [conversationId, mode]
  );

  const setMode = useCallback(
    (newMode: ChatMode) => {
      setModeState(newMode);
      saveMode(newMode);
    },
    []
  );

  const clearHistory = useCallback(() => {
    setMessages([]);
    clearMessages(conversationId);
    setCitations([]);
    setError(null);
  }, [conversationId]);

  const clearError = useCallback(() => {
    setError(null);
  }, []);

  return {
    messages,
    mode,
    isLoading,
    error,
    citations,
    sendMessage,
    setMode,
    clearHistory,
    clearError,
  };
}
