"""Gemini LLM client with retry logic and error handling.

This module provides:
- get_llm: Cached factory for ChatGoogleGenerativeAI
- _invoke_with_retry: Async LLM invocation with exponential backoff
- generate_response: Async function to generate answers from context
- build_llm_messages: Constructs message list for LLM invocation
- truncate_context: Caps context length to fit model window
- parse_citations: Extracts [Source: url] patterns from LLM output
"""

import logging
import re
from functools import lru_cache

from google.api_core.exceptions import (
    GoogleAPIError,
    InvalidArgument,
    ResourceExhausted,
    ServiceUnavailable,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from apps.api.langgraph_helper.prompts import SYSTEM_PROMPT, format_answer_prompt
from apps.api.langgraph_helper.settings import get_settings

logger = logging.getLogger(__name__)

# Configuration constants
DEFAULT_MODEL = "gemini-2.0-flash"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_OUTPUT_TOKENS = 4096
MAX_CONTEXT_CHARS = 60_000

# Retry configuration
RETRY_MAX_ATTEMPTS = 3
RETRY_WAIT_MULTIPLIER = 1
RETRY_WAIT_MIN = 1
RETRY_WAIT_MAX = 8


@lru_cache
def get_llm() -> ChatGoogleGenerativeAI:
    """Create and cache the Gemini LLM client.

    Library-level retry is disabled (max_retries=1) because we handle
    retry with exponential backoff ourselves via _invoke_with_retry().

    Returns:
        Configured ChatGoogleGenerativeAI instance.
    """
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=DEFAULT_MODEL,
        google_api_key=settings.gemini_api_key.get_secret_value(),
        temperature=DEFAULT_TEMPERATURE,
        max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
        max_retries=1,
        timeout=DEFAULT_TIMEOUT,
    )


def _is_retryable_error(exception: BaseException) -> bool:
    """Check if an exception is retryable (429/5xx but not 400)."""
    if isinstance(exception, InvalidArgument):
        return False
    return isinstance(exception, ResourceExhausted | ServiceUnavailable | GoogleAPIError)


@retry(
    reraise=True,
    stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
    wait=wait_exponential(
        multiplier=RETRY_WAIT_MULTIPLIER,
        min=RETRY_WAIT_MIN,
        max=RETRY_WAIT_MAX,
    ),
    retry=retry_if_exception(_is_retryable_error),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
async def _invoke_with_retry(
    llm: BaseChatModel,
    messages: list[SystemMessage | HumanMessage | AIMessage],
) -> BaseMessage:
    """Invoke the LLM with exponential backoff retry on transient errors.

    Retries on:
    - ResourceExhausted (429 rate limit)
    - ServiceUnavailable (503)
    - GoogleAPIError (other 5xx)

    Does NOT retry on:
    - InvalidArgument (400 bad request)
    - ValueError, TypeError, etc.

    Args:
        llm: The LLM instance to invoke.
        messages: List of LangChain message objects.

    Returns:
        The LLM response message.

    Raises:
        ResourceExhausted: After max retries on 429.
        ServiceUnavailable: After max retries on 503.
        GoogleAPIError: After max retries on 5xx.
        Other exceptions are raised immediately without retry.
    """
    return await llm.ainvoke(messages)


def truncate_context(text: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Truncate context text to fit within token limits.

    Args:
        text: The context text to potentially truncate.
        max_chars: Maximum character count (default 60,000).

    Returns:
        Original text if under limit, or truncated text with marker.
    """
    if len(text) <= max_chars:
        return text
    logger.warning(
        "Context truncated from %d to %d characters",
        len(text),
        max_chars,
    )
    return text[:max_chars] + "\n\n[Context truncated due to length...]"


def build_llm_messages(
    context: list[dict],
    question: str,
    messages: list[dict] | None = None,
) -> list[SystemMessage | HumanMessage | AIMessage]:
    """Build LangChain message objects for LLM invocation.

    Constructs a message list with:
    1. SystemMessage with SYSTEM_PROMPT
    2. Prior conversation turns (if provided)
    3. Final HumanMessage with formatted context + question

    Args:
        context: Retrieved document chunks with text and source_url.
        question: The current user question.
        messages: Optional conversation history (prior turns).

    Returns:
        List of LangChain message objects ready for LLM invocation.
    """
    context_text = (
        "\n\n---\n\n".join(
            f"Source: {c.get('source_url', 'unknown')}\n{c.get('text', '')}" for c in context
        )
        if context
        else "No context available."
    )

    context_text = truncate_context(context_text)

    llm_messages: list[SystemMessage | HumanMessage | AIMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
    ]

    if messages:
        for msg in messages[:-1]:
            if msg.get("role") == "user":
                llm_messages.append(HumanMessage(content=msg["content"]))
            elif msg.get("role") == "assistant":
                llm_messages.append(AIMessage(content=msg["content"]))

    llm_messages.append(HumanMessage(content=format_answer_prompt(context_text, question)))

    return llm_messages


def parse_citations(text: str) -> list[dict]:
    """Extract citation URLs from LLM response text.

    Matches patterns like [Source: http://...] or [Source: https://...].
    Deduplicates by URL.

    Args:
        text: The LLM response text to parse.

    Returns:
        List of citation dicts with 'source_url' key.
    """
    urls = re.findall(r"\[Source:\s*(https?://[^\]\s]+)\]", text)
    seen: set[str] = set()
    citations: list[dict] = []
    for url in urls:
        if url not in seen:
            seen.add(url)
            citations.append({"source_url": url})
    return citations


async def generate_response(
    question: str,
    context: list[dict],
    messages: list[dict] | None = None,
    llm: BaseChatModel | None = None,
) -> dict:
    """Generate an answer using the Gemini LLM.

    Builds messages from context and question, invokes the LLM,
    and parses citations from the response.

    Args:
        question: The user's question.
        context: Retrieved document chunks.
        messages: Optional conversation history.
        llm: Optional LLM instance (uses get_llm() if not provided).

    Returns:
        Dict with 'answer' (str) and 'citations' (list[dict]) keys.
        On error, returns a user-friendly error message with empty citations.
    """
    if llm is None:
        llm = get_llm()

    llm_messages = build_llm_messages(context, question, messages)

    try:
        response = await _invoke_with_retry(llm, llm_messages)
        answer = str(response.content)
        citations = parse_citations(answer)
        logger.info(
            "LLM response generated",
            extra={"question_length": len(question), "answer_length": len(answer)},
        )
        return {"answer": answer, "citations": citations}
    except ResourceExhausted:
        logger.exception(
            "LLM rate limit exceeded after retries",
            extra={"error_type": "ResourceExhausted", "model": DEFAULT_MODEL},
        )
        return {
            "answer": (
                "The service is experiencing too many requests. "
                "Please try again in a moment."
            ),
            "citations": [],
            "is_error": True,
        }
    except InvalidArgument:
        logger.exception(
            "LLM received invalid request",
            extra={"error_type": "InvalidArgument", "model": DEFAULT_MODEL},
        )
        return {
            "answer": (
                "I'm sorry, I encountered an error generating a response. "
                "Please try again in a moment."
            ),
            "citations": [],
            "is_error": True,
        }
    except (ServiceUnavailable, GoogleAPIError):
        logger.exception(
            "LLM service temporarily unavailable after retries",
            extra={"error_type": "ServiceUnavailable", "model": DEFAULT_MODEL},
        )
        return {
            "answer": (
                "The LLM service is temporarily unavailable. "
                "Please try again in a moment."
            ),
            "citations": [],
            "is_error": True,
        }
    except Exception:
        logger.exception(
            "LLM generation failed",
            extra={"error_type": "Unknown", "model": DEFAULT_MODEL},
        )
        return {
            "answer": (
                "I'm sorry, I encountered an error generating a response. "
                "Please try again in a moment."
            ),
            "citations": [],
            "is_error": True,
        }
