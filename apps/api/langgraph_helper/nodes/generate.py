"""Generate answer node for LangGraph StateGraph.

This module provides:
- generate_answer_node: Async node that generates answers via Gemini LLM
- _messages_to_dicts: Converts LangChain message objects to plain dicts
- _enrich_citations: Adds title from context heading to citations
- _extract_context_citations: Extracts citations from context metadata
- _merge_citations: Merges LLM-parsed and context-derived citations
"""

import logging

from langchain_core.messages import BaseMessage

from apps.api.langgraph_helper.llm import generate_response
from apps.api.langgraph_helper.state import AgentState

logger = logging.getLogger(__name__)

# Mapping from LangChain message type to role string
_TYPE_TO_ROLE: dict[str, str] = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
}


def _messages_to_dicts(messages: list) -> list[dict]:
    """Convert LangChain message objects to plain dicts.

    The ``add_messages`` reducer in AgentState converts dict messages into
    LangChain BaseMessage objects (HumanMessage, AIMessage, SystemMessage).
    This function converts them back to ``{"role": ..., "content": ...}``
    dicts expected by ``generate_response`` / ``build_llm_messages``.

    Plain dicts are passed through unchanged.

    Args:
        messages: List of LangChain message objects or plain dicts.

    Returns:
        List of dicts with 'role' and 'content' keys.
    """
    result: list[dict] = []
    for msg in messages:
        if isinstance(msg, BaseMessage):
            role = _TYPE_TO_ROLE.get(msg.type, msg.type)
            result.append({"role": role, "content": str(msg.content)})
        elif isinstance(msg, dict):
            result.append(msg)
        else:
            result.append({"role": "user", "content": str(msg)})
    return result


def _enrich_citations(
    citations: list[dict],
    context: list[dict],
) -> list[dict]:
    """Enrich citations with title from context heading metadata.

    For each citation, looks up the ``source_url`` in the context items.
    If a matching context item has a ``heading``, sets ``title`` on the
    citation.

    Args:
        citations: List of citation dicts with 'source_url' key.
        context: List of context dicts with 'source_url' and 'heading'.

    Returns:
        New list of enriched citation dicts (originals are not mutated).
    """
    if not citations:
        return []

    # Build lookup: source_url -> heading (first match wins)
    url_to_heading: dict[str, str | None] = {}
    for ctx in context:
        url = ctx.get("source_url", "")
        if url and url not in url_to_heading:
            url_to_heading[url] = ctx.get("heading")

    enriched: list[dict] = []
    for citation in citations:
        c = dict(citation)  # Shallow copy to avoid mutating original
        heading = url_to_heading.get(c.get("source_url", ""))
        if heading is not None:
            c["title"] = heading
        enriched.append(c)
    return enriched


def _extract_context_citations(context: list[dict]) -> list[dict]:
    """Extract citations from context metadata.

    Builds a citation for each unique ``source_url`` found in the context
    items.  The ``heading`` field is mapped to ``title``.  When multiple
    context items share the same ``source_url``, the first item's heading
    is used (context is typically sorted by score descending).

    Args:
        context: List of context dicts from retrieval, each with
            ``source_url`` and optional ``heading``.

    Returns:
        List of citation dicts with ``source_url`` and optional ``title``.
    """
    seen: set[str] = set()
    citations: list[dict] = []
    for ctx in context:
        url = ctx.get("source_url", "")
        if not url or url in seen:
            continue
        seen.add(url)
        citation: dict = {"source_url": url}
        heading = ctx.get("heading")
        if heading is not None:
            citation["title"] = heading
        citations.append(citation)
    return citations


def _merge_citations(
    llm_citations: list[dict],
    context_citations: list[dict],
) -> list[dict]:
    """Merge LLM-parsed citations with context-derived citations.

    LLM citations appear first (the LLM explicitly referenced them).
    Context citations that are not already covered by an LLM citation
    are appended afterward.  Deduplication is by ``source_url``.

    Args:
        llm_citations: Citations parsed from LLM response text.
        context_citations: Citations extracted from context metadata.

    Returns:
        Merged list with LLM citations first, then unique context citations.
    """
    seen: set[str] = set()
    merged: list[dict] = []

    for c in llm_citations:
        url = c.get("source_url", "")
        if url:
            seen.add(url)
        merged.append(c)

    for c in context_citations:
        url = c.get("source_url", "")
        if url and url not in seen:
            seen.add(url)
            merged.append(c)

    return merged


def _build_retrieval_error_message(errors: list[str]) -> str:
    """Build a user-friendly error message from retrieval errors.

    Categorises errors by examining the error string to produce
    more helpful guidance than a generic message.

    Args:
        errors: List of error strings from state.

    Returns:
        A user-friendly error message.
    """
    for err in errors:
        err_lower = err.lower()
        if "connection" in err_lower or "connect" in err_lower or "refused" in err_lower:
            return (
                "The knowledge base is currently unavailable. "
                "Please try again in a moment."
            )
        if "collection" in err_lower and "not found" in err_lower:
            return (
                "The knowledge base has not been set up yet. "
                "Please sync the documentation first using the Sync Docs button."
            )
        if "embed" in err_lower or "embedding" in err_lower:
            return (
                "The embedding service is temporarily unavailable. "
                "Please try again in a moment."
            )
    return (
        "I encountered an error retrieving information. "
        "Please try again in a moment."
    )


async def generate_answer_node(state: AgentState) -> dict:
    """Generate an answer using the Gemini LLM with retrieved context.

    Calls ``generate_response`` from ``llm.py`` with the question, context,
    and conversation history from the graph state.  Enriches citations with
    heading metadata from context items.

    Nodes return PARTIAL updates (dict), NOT full state.
    LangGraph merges the returned dict into the current state.

    Args:
        state: Current graph state containing context and question.

    Returns:
        Dict with "answer" and "citations" keys.
        - If errors exist in state, returns error message without LLM call.
        - If context is empty in offline mode, suggests trying online mode.
        - If LLM returns an error, returns answer without context citations.
        - Otherwise, returns LLM-generated answer with enriched citations.
    """
    if state.get("errors"):
        return {
            "answer": _build_retrieval_error_message(state["errors"]),
            "citations": [],
        }

    context = state.get("context", [])
    mode = state.get("mode", "offline")

    # Detect empty retrieval in offline mode and suggest online mode
    if not context and mode == "offline":
        return {
            "answer": (
                "I couldn't find any relevant information in the knowledge base "
                "for your question. Try switching to **Online** mode to search "
                "the web for up-to-date documentation."
            ),
            "citations": [],
        }

    messages = _messages_to_dicts(state.get("messages") or [])

    logger.info(
        "Generating answer",
        extra={
            "question_length": len(state.get("question", "")),
            "context_count": len(context),
            "message_count": len(messages),
        },
    )

    result = await generate_response(
        question=state["question"],
        context=context,
        messages=messages,
    )

    # If generate_response returned an error, don't attach context citations
    if result.get("is_error"):
        return {
            "answer": result["answer"],
            "citations": [],
        }

    enriched_llm_citations = _enrich_citations(
        result.get("citations", []),
        context,
    )
    context_citations = _extract_context_citations(context)
    merged_citations = _merge_citations(enriched_llm_citations, context_citations)

    return {
        "answer": result["answer"],
        "citations": merged_citations,
    }
