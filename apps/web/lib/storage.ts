/**
 * LocalStorage persistence for conversation history and mode preference.
 *
 * All functions are safe to call during SSR (server-side rendering)
 * and gracefully handle quota exceeded errors, private browsing,
 * and corrupt data.
 */

import type { ChatMessage, ChatMode } from "@/lib/types";

export const STORAGE_KEYS = {
  MESSAGES_PREFIX: "langgraph-helper-messages",
  MODE: "langgraph-helper-mode",
} as const;

const VALID_MODES: ReadonlySet<string> = new Set<string>(["offline", "online"]);

function messagesKey(conversationId: string): string {
  return `${STORAGE_KEYS.MESSAGES_PREFIX}:${conversationId}`;
}

function isValidMessageArray(data: unknown): data is ChatMessage[] {
  if (!Array.isArray(data)) return false;
  return data.every(
    (item) =>
      typeof item === "object" &&
      item !== null &&
      "role" in item &&
      typeof (item as Record<string, unknown>).role === "string" &&
      "content" in item &&
      typeof (item as Record<string, unknown>).content === "string"
  );
}

function isValidMode(value: string): value is ChatMode {
  return VALID_MODES.has(value);
}

/**
 * Check whether localStorage is available and functional.
 * Returns false during SSR, in private browsing (Safari),
 * or if localStorage is disabled by the user.
 */
export function isStorageAvailable(): boolean {
  try {
    const testKey = "__storage_test__";
    window.localStorage.setItem(testKey, "1");
    window.localStorage.removeItem(testKey);
    return true;
  } catch {
    return false;
  }
}

/**
 * Load conversation messages from localStorage.
 *
 * @param conversationId - Unique conversation identifier.
 * @returns The stored messages array, or an empty array if
 *          not found, corrupt, or localStorage is unavailable.
 */
export function loadMessages(conversationId: string): ChatMessage[] {
  try {
    const raw = window.localStorage.getItem(messagesKey(conversationId));
    if (raw === null) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!isValidMessageArray(parsed)) return [];
    return parsed;
  } catch {
    return [];
  }
}

/**
 * Save conversation messages to localStorage.
 *
 * @param conversationId - Unique conversation identifier.
 * @param messages - The messages array to persist.
 * @returns true if saved successfully, false if storage
 *          is unavailable or quota is exceeded.
 */
export function saveMessages(
  conversationId: string,
  messages: ChatMessage[]
): boolean {
  try {
    window.localStorage.setItem(
      messagesKey(conversationId),
      JSON.stringify(messages)
    );
    return true;
  } catch {
    return false;
  }
}

/**
 * Remove conversation messages from localStorage.
 *
 * @param conversationId - Unique conversation identifier.
 */
export function clearMessages(conversationId: string): void {
  try {
    window.localStorage.removeItem(messagesKey(conversationId));
  } catch {
    // Silently ignore — clearing during SSR or on error is not actionable
  }
}

/**
 * Load the persisted chat mode preference.
 *
 * @returns The stored mode, or "offline" as the safe default
 *          if not found, invalid, or localStorage is unavailable.
 */
export function loadMode(): ChatMode {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEYS.MODE);
    if (raw !== null && isValidMode(raw)) return raw;
    return "offline";
  } catch {
    return "offline";
  }
}

/**
 * Save the chat mode preference to localStorage.
 *
 * @param mode - The mode to persist ("offline" or "online").
 * @returns true if saved successfully, false otherwise.
 */
export function saveMode(mode: ChatMode): boolean {
  try {
    window.localStorage.setItem(STORAGE_KEYS.MODE, mode);
    return true;
  } catch {
    return false;
  }
}
