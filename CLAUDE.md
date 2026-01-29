# LangGraph Helper Agent

A production-ready helper agent that answers LangGraph/LangChain (V1) questions with citations.

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | FastAPI + LangGraph + LangChain V1 |
| Frontend | Next.js (App Router) + React + Tailwind |
| Vector DB | Qdrant |
| LLM | Google Gemini |
| Embeddings | Gemini `text-embedding-004` |
| Deploy | Docker Compose |

## Architecture Overview

```
User -> Next.js UI -> FastAPI API -> LangGraph StateGraph
                                          |
                    +---------------------+---------------------+
                    |                                           |
              [Offline Mode]                              [Online Mode]
              Qdrant query only                    Web search + fetch + Qdrant
                    |                                           |
                    +---------------------+---------------------+
                                          |
                                    Gemini LLM -> Response + Citations
```

## Critical Patterns

### 1. Sentence Window RAG (MANDATORY)

All retrieval MUST use Sentence Window RAG:
- Embed individual sentences (not large chunks)
- Store 2 sentences before + 3 sentences after as `window_context`
- Return `window_context` to LLM, not just the matched sentence

```python
# CORRECT
record = {
    "sentence": sentence,           # Embedded
    "window_context": window_text,  # 2 before + 3 after
    "source_url": url
}
return r.payload["window_context"]  # Return window, not sentence

# WRONG - DO NOT USE
chunks = split_text(doc, chunk_size=500)  # No fixed chunking!
```

### 2. Mode Enforcement

**Offline Mode** - NO web access:
- Qdrant queries only
- Gemini LLM/Embeddings API allowed

**Online Mode** - Web access allowed:
- Web search + fetch
- Dynamic indexing
- Plus all offline capabilities

### 3. LangGraph State Updates

```python
# CORRECT: Return partial update
def my_node(state: AgentState) -> dict:
    return {"answer": "result"}  # Merged by LangGraph

# WRONG: Don't mutate state
def my_node(state: AgentState) -> AgentState:
    state["answer"] = "result"  # Mutation!
    return state
```

## Project Structure

```
.
├── CLAUDE.md                       # This file
├── .claude/                        # Claude Code configuration
│   ├── settings.json               # Hooks and settings
│   ├── CLAUDE.md                   # Extended project config
│   ├── agents/                     # Specialized subagents
│   ├── rules/                      # Always-enforced rules
│   └── commands/                   # Slash commands
├── docker-compose.yml
├── apps/
│   ├── api/                        # FastAPI + LangGraph
│   │   ├── routers/                # API endpoints
│   │   └── langgraph_helper/       # Graph, prompts, retrieval
│   └── web/                        # Next.js frontend
│       ├── app/                    # App Router pages
│       └── components/             # React components
└── data/                           # Raw and processed docs
```

## Available Agents

| Agent | When to Use |
|-------|-------------|
| **planner** | Complex features, multi-phase work |
| **architect** | System design decisions |
| **tdd-guide** | New features with TDD |
| **code-reviewer** | Code quality review |
| **security-reviewer** | Security analysis |
| **build-error-resolver** | Build/type/lint errors |
| **langgraph-specialist** | StateGraph issues |
| **rag-specialist** | Retrieval problems |
| **qdrant-specialist** | Vector DB operations |
| **docker-specialist** | Container issues |

## Slash Commands

| Command | Description |
|---------|-------------|
| `/plan` | Create implementation plan |
| `/tdd` | Test-driven development |
| `/code-review` | Review code quality |
| `/build-fix` | Fix build errors |
| `/docker-up` | Docker Compose operations |
| `/qdrant-status` | Check vector DB status |
| `/verify` | Full verification loop |

## Quick Start

```bash
# Start all services
docker compose up --build

# Access
# UI:        http://localhost:3000
# API:       http://localhost:8000
# Qdrant:    http://localhost:6333/dashboard
```

## Environment Variables

```bash
GEMINI_API_KEY=your-key
AGENT_MODE=offline|online
QDRANT_URL=http://qdrant:6333
QDRANT_COLLECTION=langgraph_docs
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
ADMIN_TOKEN=your-admin-token
```

## Rules Summary

1. **Security**: No hardcoded secrets, validate inputs, protect admin endpoints
2. **Coding Style**: Type hints everywhere, no print/console.log, small files
3. **Testing**: TDD mandatory, 80% coverage minimum
4. **Git**: Conventional commits, never commit to main
5. **Architecture**: Sentence Window RAG, stateless backend, mode enforcement

See `.claude/rules/` for detailed rule definitions.
