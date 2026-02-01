// TypeScript types matching backend models

export type ChatMode = "offline" | "online";
export type ChatRole = "system" | "user" | "assistant";

export interface ChatMessage {
  role: ChatRole;
  content: string;
}

export interface Citation {
  source_url: string;
  title?: string;
  line_range?: string;
}

export interface MessageBubble {
  role: ChatRole;
  content: string;
  citations?: Citation[];
}

export interface ChatRequest {
  mode: ChatMode;
  messages: ChatMessage[];
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
}

export type DocsSourceName = "langgraph" | "langchain";
export type DocsSourceDocType = "llms.txt" | "llms-full.txt";

export interface DocsSource {
  source: DocsSourceName;
  url: string;
  doc_type: DocsSourceDocType;
  fetched_at?: string;
  sha256?: string;
}

export interface DocsStatusResponse {
  last_synced_at: string | null;
  sources: DocsSource[];
  manifest_sha?: string;
}

export interface DocsSyncStartResponse {
  started: boolean;
  job_id: string;
}

export type DocsSyncState = "running" | "done" | "failed";

export interface DocsSyncStatusResponse {
  job_id: string;
  state: DocsSyncState;
  error?: string;
}
