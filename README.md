# LangGraph Helper Agent

A production-ready Q&A agent that answers **LangGraph** and **LangChain (V1)** questions with citations, powered by Google Gemini and a Sentence Window RAG pipeline over Qdrant.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Tech Stack & Versions](#tech-stack--versions)
- [How It Works](#how-it-works)
  - [Offline Mode](#offline-mode)
  - [Online Mode](#online-mode)
  - [Doc Syncing](#doc-syncing)
- [Data Freshness Strategy](#data-freshness-strategy)
- [Prerequisites](#prerequisites)
- [Setup Instructions](#setup-instructions)
- [Example Run](#example-run)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [Environment Variables](#environment-variables)
- [Development Guide](#development-guide)

---

## Architecture Overview

```
                         +-----------------------+
                         |      User Browser     |
                         +----------+------------+
                                    |
                                    | HTTP (port 3000)
                                    v
                   +-------------------------------+
                   |   Next.js Frontend (web:3000) |
                   |   React 18 + Tailwind CSS     |
                   |   App Router + localStorage   |
                   +---------------+---------------+
                                   |
                                   | POST /chat, GET/POST /docs/*
                                   | HTTP (port 8000)
                                   v
                   +-------------------------------+
                   |  FastAPI Backend (api:8000)    |
                   |  LangGraph StateGraph Engine   |
                   +-------+--------------+--------+
                           |              |
              +------------+              +-------------+
              |                                         |
              v                                         v
   +---------------------+                 +------------------------+
   | Google Gemini API    |                 |  Qdrant (qdrant:6333)  |
   | - gemini-2.0-flash   |                 |  Vector Database       |
   | - text-embedding-004 |                 |  Cosine Similarity     |
   +---------------------+                 +------------------------+
```

### LangGraph StateGraph Flow

```
                         +-------------+
                         | route_mode  |
                         | (extract Q) |
                         +------+------+
                                |
                   mode_router (conditional edge)
                                |
              +-----------------+-----------------+
              |                                   |
              v                                   v
   +--------------------+             +---------------------+
   | retrieve_offline   |             | retrieve_online     |
   | Qdrant query only  |             | Web search + fetch  |
   |                    |             | + dynamic index     |
   |                    |             | + Qdrant query      |
   +----------+---------+             +----------+----------+
              |                                   |
              +----------------+------------------+
                               |
                               v
                    +---------------------+
                    |  generate_answer     |
                    |  Gemini LLM + context|
                    |  + citation parsing  |
                    +----------+----------+
                               |
                               v
                        +------------+
                        |  finalize  |
                        +------+-----+
                               |
                               v
                             [END]
```

### Data Flow (Chat Request)

```
1. User types question in browser
2. Next.js sends full conversation history -> POST /chat { mode, messages }
3. FastAPI validates request (Pydantic)
4. LangGraph StateGraph is invoked:
   a. route_mode:        Extract question from last message
   b. mode_router:       Route to offline or online retrieval
   c. retrieve_*:        Embed query -> search Qdrant -> return window_context
   d. generate_answer:   Build prompt with context -> call Gemini -> parse citations
   e. finalize:          Passthrough
5. API returns { answer, citations }
6. Frontend appends to chat, persists in localStorage
```

---

## Tech Stack & Versions

| Layer | Technology | Version |
|-------|-----------|---------|
| **Runtime** | Python | >= 3.11 |
| **Runtime** | Node.js | 20 (Alpine) |
| **Backend Framework** | FastAPI | >= 0.109.0, < 0.115.0 |
| **Graph Engine** | LangGraph | >= 1.0.0, < 2.0.0 (1.0.7) |
| **Chain Framework** | LangChain | >= 1.0.0, < 2.0.0 (1.2.7) |
| **LLM** | Google Gemini 2.0-Flash | Latest |
| **Embeddings** | Gemini `text-embedding-004` | 768-dim vectors |
| **Vector Database** | Qdrant | v1.12.6 |
| **Frontend Framework** | Next.js (App Router) | 14.2.5 |
| **UI Library** | React | 18.3.1 |
| **CSS Framework** | Tailwind CSS | 3.4.6 |
| **Language** | TypeScript (strict mode) | 5.5.3 |
| **Sentence Splitting** | NLTK | >= 3.8.0 |
| **Web Search** | DuckDuckGo Search | >= 6.0.0 |
| **HTML Parsing** | BeautifulSoup4 | >= 4.12.0 |
| **HTTP Client** | httpx | >= 0.26.0 |
| **Python Testing** | pytest + pytest-asyncio | >= 8.0.0 |
| **Frontend Testing** | vitest | >= 4.0.18 |
| **Package Manager** | uv (Python), npm (Node) | Latest |
| **Containerization** | Docker + Docker Compose | Latest |

---

## How It Works

The application is a **stateless** backend API paired with a **client-side state** frontend. All conversation history is stored in the browser's `localStorage` -- the backend receives the full message history with every request and returns a single response.

The core retrieval strategy is **Sentence Window RAG** (not traditional fixed-size chunking):

1. Documents are split into **individual sentences** using NLTK
2. Each sentence is **embedded** (768-dim vector via Gemini `text-embedding-004`)
3. A **window** of surrounding context (2 sentences before + 3 after) is stored alongside each sentence in Qdrant
4. At query time, the **sentence** embedding is matched, but the **window_context** (the expanded surrounding text) is returned to the LLM

This produces precise vector matches (small embedding units) combined with rich context (expanded windows) for the LLM to generate accurate answers.

### Offline Mode

**Offline mode** is the default. It answers questions using **only pre-indexed documentation** stored in Qdrant. No external web requests are made during a chat.

**Allowed operations:**
- Query the Qdrant vector database
- Call Gemini LLM API (for generating answers)
- Call Gemini Embeddings API (for embedding the user's query)

**Blocked operations:**
- Web search (DuckDuckGo/Tavily)
- HTTP page fetching
- Any external URL access

**How it works step-by-step:**

1. User's question is embedded using `text-embedding-004`
2. Qdrant is searched for the top 10 most similar sentence embeddings (cosine similarity, threshold >= 0.3)
3. For each match, the `window_context` field (NOT the matched sentence) is returned -- this is the expanded 6-sentence window
4. Overlapping windows are deduplicated (keeping highest-scoring version)
5. Context is formatted and sent to Gemini 2.0-Flash with the system prompt
6. LLM generates an answer with `[Source: <url>]` citations
7. Citations are parsed from the response and enriched with heading metadata

**When to use:** When you have already synced documentation and want fast, reliable answers from the pre-indexed knowledge base. No internet connection needed beyond Gemini API access.

### Online Mode

**Online mode** extends offline mode with **live web search and dynamic indexing**. It can find and incorporate information that isn't in the pre-indexed collection.

**Allowed operations:**
- Everything in offline mode, plus:
- DuckDuckGo web search
- Concurrent page fetching (up to 5 pages, 10s timeout each)
- Dynamic indexing of fetched pages into Qdrant

**How it works step-by-step:**

1. User's question is sent to **DuckDuckGo** web search (returns top 5 results)
2. Top 5 result pages are **fetched concurrently** via httpx
3. HTML is cleaned (scripts, styles, nav, footer removed via BeautifulSoup)
4. Text is truncated to 50KB per page
5. Each page is processed through the **Sentence Window RAG pipeline**:
   - Split into sentences
   - Build windows (2 before + 3 after)
   - Generate deterministic `doc_id` from URL (SHA256)
   - Delete any existing points with that `doc_id` (prevents duplicates)
   - Embed sentences and index to Qdrant
6. **Qdrant is queried** across the unified collection (pre-indexed docs + freshly indexed web content)
7. Results are deduplicated and sent to Gemini for answer generation
8. If the web pipeline fails at any step, it **gracefully falls back** to pre-indexed Qdrant content only

**When to use:** When you need the most up-to-date information, or when the pre-indexed docs don't cover the topic. Requires internet access.

### Doc Syncing

Doc syncing downloads the official LangGraph and LangChain documentation and indexes it into Qdrant for offline retrieval.

**Sources downloaded (4 files, concurrently):**

| Source | Document | URL |
|--------|----------|-----|
| LangGraph | `llms.txt` | `https://langchain-ai.github.io/langgraph/llms.txt` |
| LangGraph | `llms-full.txt` | `https://langchain-ai.github.io/langgraph/llms-full.txt` |
| LangChain | `llms.txt` | `https://python.langchain.com/llms.txt` |
| LangChain | `llms-full.txt` | `https://python.langchain.com/llms-full.txt` |

**How it works step-by-step:**

1. User clicks **"Sync Docs"** button in the UI (or sends `POST /docs/sync`)
2. Backend creates a sync job with a unique `job_id`
3. All 4 documentation files are **downloaded concurrently** via httpx
4. Files are saved to `data/raw/` with SHA256 checksums (e.g., `langgraph_llms.txt`)
5. For each downloaded file, the **ingestion pipeline** runs:
   - Read file content
   - Generate deterministic `doc_id` (e.g., `langgraph:llms.txt`)
   - Split text into sentences using NLTK (handles code blocks, markdown headings, bullets)
   - Build sentence windows (2 before + 3 after sentences per window)
   - Delete existing points with the same `doc_id` (clean re-index)
   - Embed all sentences via Gemini `text-embedding-004`
   - Batch upsert to Qdrant (100 points per batch, cosine distance)
6. Frontend polls `GET /docs/sync/{job_id}` every 2 seconds
7. Button shows "Synced" on completion or "Failed" on error

**Key design decisions:**
- Each sentence gets a UUID as its Qdrant point ID
- `doc_id` enables clean deletion before re-indexing (no duplicates)
- Individual download failures don't block other files
- The Qdrant collection is created automatically if it doesn't exist

---

## Data Freshness Strategy

### Offline Data Preparation

The offline knowledge base is populated via the **doc sync** feature:

1. **Initial sync:** After starting the application, click "Sync Docs" in the UI to download and index the LangGraph and LangChain documentation
2. **Re-syncing:** Click "Sync Docs" again at any time to re-download and re-index. The pipeline deletes old points by `doc_id` before inserting new ones, so the collection stays clean
3. **Persistence:** Qdrant data is stored in a Docker volume (`qdrant_data`), so it survives container restarts. You only need to re-sync if you want updated documentation
4. **Extending the knowledge base:** To add custom documents, you can extend `DOCS_SOURCE_URLS` in `apps/api/langgraph_helper/ingest/download.py` with additional `llms.txt` URLs, or implement a custom ingestion endpoint

### Online Data Freshness

Online mode provides **real-time data** by searching and indexing web content on every query:

- **Search engine:** DuckDuckGo (free, no API key required). DuckDuckGo was chosen because it requires no API key, has no rate limit concerns for typical usage, and provides relevant results for technical documentation queries
- **Optional upgrade:** Set `TAVILY_API_KEY` for Tavily search, which provides higher quality results for technical queries (requires a [Tavily account](https://tavily.com/))
- **Dynamic indexing:** Every web page fetched during an online query is indexed into Qdrant using the same Sentence Window RAG pipeline. This means frequently-asked topics accumulate richer context over time
- **Deduplication:** Web content uses SHA256-based `doc_id` values (prefixed with `web:`), so re-fetching the same URL replaces old points rather than creating duplicates

---

## Prerequisites

Before setting up the application, ensure you have:

| Requirement | Version | Purpose |
|-------------|---------|---------|
| **Docker** | >= 20.10 | Container runtime |
| **Docker Compose** | >= 2.0 (V2) | Multi-service orchestration |
| **Google Gemini API Key** | -- | LLM and embeddings ([get one here](https://aistudio.google.com/app/apikey)) |

No local Python or Node.js installation is required -- everything runs in Docker containers.

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Opsfleet
```

### 2. Create Environment File

```bash
cp .env.example .env
```

Edit `.env` and set your Gemini API key:

```bash
# .env (minimum required configuration)
GEMINI_API_KEY=your-actual-gemini-api-key
```

All other variables have sensible defaults. See [Environment Variables](#environment-variables) for the full list.

### 3. Start All Services

```bash
docker compose up --build
```

This starts three containers:

| Service | Port | Description |
|---------|------|-------------|
| **qdrant** | 6333 | Vector database (starts first) |
| **api** | 8000 | FastAPI backend (waits for Qdrant) |
| **web** | 3000 | Next.js frontend (waits for API) |

Wait for all services to report as healthy. You will see log output from all three services.

### 4. Sync Documentation (First Time)

Open the UI at **http://localhost:3000** and click the **"Sync Docs"** button in the header. This downloads LangGraph and LangChain documentation and indexes it into Qdrant.

The button will show:
- **"Syncing..."** while downloading and indexing
- **"Synced"** (green) on success
- **"Failed"** (red) on error

Alternatively, trigger the sync via API:

```bash
curl -X POST http://localhost:8000/docs/sync
```

### 5. Start Asking Questions

Type a question in the chat input and press Enter. For example:

> How do I create a StateGraph in LangGraph?

The agent will retrieve relevant documentation from Qdrant, generate an answer using Gemini, and display it with source citations.

---

## Example Run

### Starting the Application

```bash
$ docker compose up --build
[+] Building 45.2s (24/24) FINISHED
[+] Running 3/3
 ✔ Container opsfleet-qdrant-1  Started
 ✔ Container opsfleet-api-1     Started
 ✔ Container opsfleet-web-1     Started
```

### Syncing Documentation (CLI)

```bash
$ curl -s -X POST http://localhost:8000/docs/sync | python3 -m json.tool
{
    "started": true,
    "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
}

$ curl -s http://localhost:8000/docs/sync/a1b2c3d4-e5f6-7890-abcd-ef1234567890 | python3 -m json.tool
{
    "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "state": "done",
    "error": null
}
```

### Asking a Question (CLI)

```bash
$ curl -s -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "offline",
    "messages": [{"role": "user", "content": "How do I add nodes to a StateGraph?"}]
  }' | python3 -m json.tool
{
    "answer": "To add nodes to a StateGraph in LangGraph, you use the `add_node` method...",
    "citations": [
        {
            "source_url": "https://langchain-ai.github.io/langgraph/llms-full.txt",
            "title": null,
            "line_range": null
        }
    ]
}
```

### Checking System Health

```bash
$ curl -s http://localhost:8000/health | python3 -m json.tool
{
    "status": "healthy"
}
```

### Accessing Services

| Service | URL | Description |
|---------|-----|-------------|
| Chat UI | http://localhost:3000 | Main user interface |
| API Docs (Swagger) | http://localhost:8000/docs | Interactive API documentation |
| API Docs (ReDoc) | http://localhost:8000/redoc | Alternative API docs |
| Qdrant Dashboard | http://localhost:6333/dashboard | Vector DB admin UI |
| Health Check | http://localhost:8000/health | API health endpoint |

---

## Project Structure

```
.
├── README.md                           # This file
├── CLAUDE.md                           # AI assistant configuration
├── .env.example                        # Environment variable template
├── docker-compose.yml                  # Multi-service orchestration
├── pyproject.toml                      # Python dependencies (uv)
│
├── apps/
│   ├── api/                            # FastAPI + LangGraph Backend
│   │   ├── Dockerfile                  # Python 3.11, uv, NLTK data
│   │   ├── main.py                     # App factory, CORS, middleware
│   │   ├── models/
│   │   │   ├── chat.py                 # ChatRequest/Response, Citation
│   │   │   └── docs.py                 # DocsSync models
│   │   ├── routers/
│   │   │   ├── chat.py                 # POST /chat endpoint
│   │   │   └── docs.py                 # /docs/sync, /docs/status
│   │   ├── langgraph_helper/
│   │   │   ├── graph.py                # StateGraph definition (5 nodes)
│   │   │   ├── state.py                # AgentState TypedDict
│   │   │   ├── prompts.py              # System + answer prompts
│   │   │   ├── llm.py                  # Gemini client + retry logic
│   │   │   ├── embeddings.py           # Embedding factory (Gemini/local)
│   │   │   ├── settings.py             # Pydantic env config
│   │   │   ├── nodes/
│   │   │   │   ├── route_mode.py       # Question extraction + routing
│   │   │   │   ├── retrieve.py         # Offline/online retrieval nodes
│   │   │   │   ├── generate.py         # LLM generation + citations
│   │   │   │   └── finalize.py         # Passthrough node
│   │   │   ├── retrieval/
│   │   │   │   ├── offline.py          # Qdrant-only retrieval
│   │   │   │   ├── online.py           # Web search + dynamic indexing
│   │   │   │   ├── web_search.py       # DuckDuckGo async wrapper
│   │   │   │   └── common.py           # DocChunk type, deduplication
│   │   │   ├── ingest/
│   │   │   │   ├── download.py         # Async doc downloader
│   │   │   │   ├── pipeline.py         # Ingestion orchestrator
│   │   │   │   ├── sentence_splitter.py# NLTK sentence splitting
│   │   │   │   ├── window_builder.py   # Sentence window construction
│   │   │   │   └── indexer.py          # Qdrant batch indexing
│   │   │   └── util/
│   │   │       ├── logging.py          # Structured JSON logging
│   │   │       ├── request_context.py  # Request ID middleware
│   │   │       ├── request_logging.py  # Access logging middleware
│   │   │       ├── hashing.py          # SHA256 utilities
│   │   │       ├── http.py             # Async HTTP utilities
│   │   │       └── text.py             # Text processing
│   │   └── tests/                      # pytest test suite
│   │
│   └── web/                            # Next.js Frontend
│       ├── Dockerfile                  # Node 20, multi-stage build
│       ├── package.json                # npm dependencies
│       ├── tsconfig.json               # TypeScript strict mode
│       ├── tailwind.config.ts          # Tailwind configuration
│       ├── app/
│       │   ├── layout.tsx              # Root layout
│       │   ├── page.tsx                # Entry -> ChatShell
│       │   └── globals.css             # Global styles
│       ├── components/
│       │   ├── ChatShell.tsx           # Main chat container
│       │   ├── MessageList.tsx         # Message display
│       │   ├── MessageComposer.tsx     # Input area
│       │   ├── ModeToggle.tsx          # Offline/Online switch
│       │   ├── CitationsPanel.tsx      # Citation links
│       │   └── SyncDocsButton.tsx      # Sync trigger + polling
│       ├── hooks/
│       │   └── useChat.ts             # Chat state management
│       └── lib/
│           ├── api.ts                  # Typed API client
│           ├── types.ts                # Shared TypeScript types
│           └── storage.ts              # localStorage persistence
│
└── data/
    ├── raw/                            # Downloaded llms*.txt files
    └── processed/                      # Processing metadata
```

---

## API Reference

### `POST /chat`

Send a question to the LangGraph agent.

**Request:**
```json
{
  "mode": "offline",
  "messages": [
    { "role": "user", "content": "How do I create a StateGraph?" }
  ]
}
```

| Field | Type | Constraints |
|-------|------|-------------|
| `mode` | `"offline"` or `"online"` | Required |
| `messages` | Array of `ChatMessage` | Min 1, max 100 |
| `messages[].role` | `"user"`, `"assistant"`, or `"system"` | Required |
| `messages[].content` | string | Max 10,000 characters |

**Response (200):**
```json
{
  "answer": "To create a StateGraph, you first define...",
  "citations": [
    {
      "source_url": "https://langchain-ai.github.io/langgraph/llms-full.txt",
      "title": "LangGraph Documentation",
      "line_range": null
    }
  ]
}
```

**Error Responses:** `500` (internal error), `503` (service unavailable), `504` (timeout after 120s)

### `POST /docs/sync`

Trigger documentation download and indexing.

**Response (200):**
```json
{
  "started": true,
  "job_id": "uuid-string"
}
```

### `GET /docs/sync/{job_id}`

Poll the status of a sync job.

**Response (200):**
```json
{
  "job_id": "uuid-string",
  "state": "running" | "done" | "failed",
  "error": null | "error message"
}
```

### `GET /docs/status`

Get the last sync timestamp and sources.

**Response (200):**
```json
{
  "last_synced_at": "2025-01-15T10:30:00+00:00",
  "sources": [
    {
      "source": "langgraph",
      "url": "https://langchain-ai.github.io/langgraph/llms.txt",
      "doc_type": "llms.txt",
      "fetched_at": "2025-01-15T10:30:00+00:00",
      "sha256": "abc123..."
    }
  ]
}
```

### `GET /health`

Health check endpoint.

**Response (200):**
```json
{
  "status": "healthy"
}
```

---

## Environment Variables

Create a `.env` file from the template:

```bash
cp .env.example .env
```

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GEMINI_API_KEY` | **Yes** | -- | Google Gemini API key for LLM and embeddings. Get one at [aistudio.google.com](https://aistudio.google.com/app/apikey) |
| `AGENT_MODE` | No | `offline` | `offline` (Qdrant only) or `online` (web search enabled) |
| `EMBEDDING_PROVIDER` | No | `gemini` | `gemini` (recommended) or `local` (HuggingFace, for air-gapped) |
| `QDRANT_URL` | No | `http://qdrant:6333` | Qdrant server URL (auto-configured in Docker) |
| `QDRANT_COLLECTION` | No | `langgraph_docs` | Qdrant collection name |
| `NEXT_PUBLIC_API_BASE_URL` | No | `http://localhost:8000` | API URL for the frontend |
| `CORS_ORIGINS` | No | `http://localhost:3000` | Allowed CORS origins (comma-separated) |
| `LOG_LEVEL` | No | `INFO` | Python log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `TAVILY_API_KEY` | No | -- | Optional Tavily API key for improved web search quality |
| `ADMIN_TOKEN` | No | -- | Token for admin-protected endpoints |

---

## Development Guide

### Running Without Docker (Local Development)

**Backend:**
```bash
# Install uv (Python package manager)
pip install uv

# Install dependencies
uv sync

# Download NLTK data
uv run python -c "import nltk; nltk.download('punkt_tab')"

# Start Qdrant (Docker)
docker run -p 6333:6333 qdrant/qdrant:v1.12.6

# Start the API server
GEMINI_API_KEY=your-key QDRANT_URL=http://localhost:6333 uv run uvicorn apps.api.main:app --reload --port 8000
```

**Frontend:**
```bash
cd apps/web
npm install
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 npm run dev
```

### Running Tests

**Backend (pytest):**
```bash
uv run pytest                                    # All tests
uv run pytest --cov=apps/api --cov-report=term   # With coverage
uv run pytest apps/api/tests/test_chat.py        # Specific file
uv run pytest -x                                 # Stop on first failure
```

**Frontend (vitest):**
```bash
cd apps/web
npm test                  # All tests
npm run test:coverage     # With coverage
npm run test:watch        # Watch mode
```

### Linting & Type Checking

**Backend:**
```bash
uv run ruff check apps/api/        # Linting
uv run ruff format apps/api/       # Auto-format
uv run pyright apps/api/           # Type checking
```

**Frontend:**
```bash
cd apps/web
npm run lint              # ESLint
npm run typecheck         # TypeScript strict check
```

### Stopping Services

```bash
docker compose down          # Stop and remove containers
docker compose down -v       # Also remove volumes (deletes Qdrant data)
```
