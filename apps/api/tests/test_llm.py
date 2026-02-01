"""Tests for Gemini LLM client wrapper.

TDD RED Phase: Tests written FIRST before implementation.
"""

from unittest.mock import AsyncMock, patch

import pytest
from google.genai.errors import ClientError, ServerError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Helper factories for google.genai exceptions


def _rate_limited(msg: str = "429") -> ClientError:
    return ClientError(429, {"error": {"message": msg, "status": "RESOURCE_EXHAUSTED"}})


def _bad_request(msg: str = "400") -> ClientError:
    return ClientError(400, {"error": {"message": msg, "status": "INVALID_ARGUMENT"}})


def _unavailable(msg: str = "503") -> ServerError:
    return ServerError(503, {"error": {"message": msg, "status": "UNAVAILABLE"}})


def _server_error(msg: str = "500") -> ServerError:
    return ServerError(500, {"error": {"message": msg, "status": "INTERNAL"}})


class TestGetLlm:
    """Test suite for get_llm() factory function."""

    def test_get_llm_returns_chat_model(self, env_with_required_vars: None) -> None:
        """get_llm() should return a ChatGoogleGenerativeAI instance."""
        from apps.api.langgraph_helper.llm import get_llm

        llm = get_llm()

        from langchain_google_genai import ChatGoogleGenerativeAI

        assert isinstance(llm, ChatGoogleGenerativeAI)

    def test_get_llm_is_cached(self, env_with_required_vars: None) -> None:
        """Calling get_llm() twice should return the same instance."""
        from apps.api.langgraph_helper.llm import get_llm

        llm1 = get_llm()
        llm2 = get_llm()

        assert llm1 is llm2

    def test_get_llm_configures_temperature(self, env_with_required_vars: None) -> None:
        """get_llm() should configure low temperature for factual answers."""
        from apps.api.langgraph_helper.llm import get_llm

        llm = get_llm()

        assert llm.temperature == 0.2  # noqa: PLR2004

    def test_get_llm_disables_library_retry(self, env_with_required_vars: None) -> None:
        """get_llm() should disable library-level retry (we handle retry ourselves)."""
        from apps.api.langgraph_helper.llm import get_llm

        llm = get_llm()

        assert llm.max_retries == 1

    def test_get_llm_configures_timeout(self, env_with_required_vars: None) -> None:
        """get_llm() should configure request timeout."""
        from apps.api.langgraph_helper.llm import get_llm

        llm = get_llm()

        assert llm.timeout == 30.0  # noqa: PLR2004

    def test_get_llm_configures_max_output_tokens(self, env_with_required_vars: None) -> None:
        """get_llm() should configure max_output_tokens."""
        from apps.api.langgraph_helper.llm import get_llm

        llm = get_llm()

        assert llm.max_output_tokens == 4096  # noqa: PLR2004


class TestTruncateContext:
    """Test suite for truncate_context() helper."""

    def test_truncate_context_short_text_unchanged(self) -> None:
        """Text under limit should be returned unchanged."""
        from apps.api.langgraph_helper.llm import truncate_context

        text = "Short context text."
        result = truncate_context(text)

        assert result == text

    def test_truncate_context_long_text_truncated(self) -> None:
        """Text over limit should be truncated."""
        from apps.api.langgraph_helper.llm import truncate_context

        text = "a" * 70000
        result = truncate_context(text, max_chars=60000)

        assert len(result) < len(text)
        assert result.startswith("a" * 100)

    def test_truncate_context_empty_string(self) -> None:
        """Empty string should return empty string."""
        from apps.api.langgraph_helper.llm import truncate_context

        result = truncate_context("")

        assert result == ""

    def test_truncate_context_at_exact_limit(self) -> None:
        """Text at exact limit should not be truncated."""
        from apps.api.langgraph_helper.llm import truncate_context

        text = "a" * 100
        result = truncate_context(text, max_chars=100)

        assert result == text

    def test_truncate_context_respects_custom_limit(self) -> None:
        """Custom max_chars parameter should be honored."""
        from apps.api.langgraph_helper.llm import truncate_context

        text = "a" * 200
        result = truncate_context(text, max_chars=50)

        assert len(result) < 200  # noqa: PLR2004


class TestBuildLlmMessages:
    """Test suite for build_llm_messages() helper."""

    def test_build_llm_messages_returns_list(self) -> None:
        """build_llm_messages should return a list of messages."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        result = build_llm_messages(
            context=[{"text": "LangGraph context", "source_url": "http://example.com"}],
            question="What is LangGraph?",
        )

        assert isinstance(result, list)
        assert len(result) >= 2  # noqa: PLR2004

    def test_build_llm_messages_first_is_system(self) -> None:
        """First message should be a SystemMessage with SYSTEM_PROMPT."""
        from apps.api.langgraph_helper.llm import build_llm_messages
        from apps.api.langgraph_helper.prompts import SYSTEM_PROMPT

        result = build_llm_messages(
            context=[],
            question="Test?",
        )

        assert isinstance(result[0], SystemMessage)
        assert result[0].content == SYSTEM_PROMPT

    def test_build_llm_messages_last_is_human(self) -> None:
        """Last message should be a HumanMessage with formatted prompt."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        result = build_llm_messages(
            context=[{"text": "Some context", "source_url": "http://example.com"}],
            question="What is StateGraph?",
        )

        assert isinstance(result[-1], HumanMessage)
        assert "What is StateGraph?" in result[-1].content

    def test_build_llm_messages_includes_context_in_prompt(self) -> None:
        """Human message should include context text."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        result = build_llm_messages(
            context=[
                {
                    "text": "LangGraph is a library for building agents.",
                    "source_url": "http://docs.example.com",
                }
            ],
            question="What is LangGraph?",
        )

        assert "LangGraph is a library" in result[-1].content

    def test_build_llm_messages_with_empty_context(self) -> None:
        """Should handle empty context list."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        result = build_llm_messages(
            context=[],
            question="What is LangGraph?",
        )

        assert len(result) >= 2  # noqa: PLR2004
        assert "No context available" in result[-1].content

    def test_build_llm_messages_includes_conversation_history(self) -> None:
        """Should include prior conversation turns between system and final human."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "What is StateGraph?"},
        ]

        result = build_llm_messages(
            context=[],
            question="What is StateGraph?",
            messages=messages,
        )

        # Should have: SystemMessage, HumanMessage("Hello"), AIMessage("Hi there!"), HumanMessage(formatted)
        assert len(result) == 4  # noqa: PLR2004
        assert isinstance(result[0], SystemMessage)
        assert isinstance(result[1], HumanMessage)
        assert result[1].content == "Hello"

    def test_build_llm_messages_without_history(self) -> None:
        """Should work without conversation history (messages=None)."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        result = build_llm_messages(
            context=[],
            question="Test?",
            messages=None,
        )

        assert len(result) == 2  # noqa: PLR2004


class TestParseCitations:
    """Test suite for parse_citations() helper."""

    def test_parse_citations_extracts_urls(self) -> None:
        """Should extract [Source: url] patterns from text."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = "LangGraph is a library. [Source: http://example.com/docs]"
        result = parse_citations(text)

        assert len(result) == 1
        assert result[0]["source_url"] == "http://example.com/docs"

    def test_parse_citations_no_citations_returns_empty(self) -> None:
        """Should return empty list when no citations found."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = "LangGraph is a library with no citations."
        result = parse_citations(text)

        assert result == []

    def test_parse_citations_deduplicates(self) -> None:
        """Should deduplicate same URL appearing multiple times."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = (
            "First point. [Source: http://example.com/docs] "
            "Second point. [Source: http://example.com/docs]"
        )
        result = parse_citations(text)

        assert len(result) == 1

    def test_parse_citations_handles_multiple_urls(self) -> None:
        """Should extract multiple different URLs."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = (
            "LangGraph info. [Source: http://example.com/langgraph] "
            "LangChain info. [Source: http://example.com/langchain]"
        )
        result = parse_citations(text)

        assert len(result) == 2  # noqa: PLR2004
        urls = {c["source_url"] for c in result}
        assert "http://example.com/langgraph" in urls
        assert "http://example.com/langchain" in urls

    def test_parse_citations_handles_https(self) -> None:
        """Should handle HTTPS URLs."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = "Info. [Source: https://docs.langchain.com/guide]"
        result = parse_citations(text)

        assert len(result) == 1
        assert result[0]["source_url"] == "https://docs.langchain.com/guide"


class TestGenerateResponse:
    """Test suite for generate_response() async function."""

    @pytest.mark.asyncio
    async def test_generate_response_returns_answer_and_citations(self) -> None:
        """Should return dict with 'answer' and 'citations' keys."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(
            content="LangGraph is a library. [Source: http://example.com]"
        )

        result = await generate_response(
            question="What is LangGraph?",
            context=[{"text": "LangGraph context", "source_url": "http://example.com"}],
            llm=mock_llm,
        )

        assert "answer" in result
        assert "citations" in result

    @pytest.mark.asyncio
    async def test_generate_response_calls_llm_ainvoke(self) -> None:
        """Should call llm.ainvoke() with message list."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="Answer")

        await generate_response(
            question="Test?",
            context=[],
            llm=mock_llm,
        )

        mock_llm.ainvoke.assert_called_once()
        call_args = mock_llm.ainvoke.call_args[0][0]
        assert isinstance(call_args, list)
        assert isinstance(call_args[0], SystemMessage)

    @pytest.mark.asyncio
    async def test_generate_response_returns_llm_content_as_answer(self) -> None:
        """Should return LLM response content as the answer."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="LangGraph builds agents.")

        result = await generate_response(
            question="What is LangGraph?",
            context=[],
            llm=mock_llm,
        )

        assert result["answer"] == "LangGraph builds agents."

    @pytest.mark.asyncio
    async def test_generate_response_parses_citations(self) -> None:
        """Should parse citations from LLM response."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(
            content="LangGraph is great. [Source: http://example.com/lg]"
        )

        result = await generate_response(
            question="What is LangGraph?",
            context=[{"text": "ctx", "source_url": "http://example.com/lg"}],
            llm=mock_llm,
        )

        assert len(result["citations"]) == 1
        assert result["citations"][0]["source_url"] == "http://example.com/lg"

    @pytest.mark.asyncio
    async def test_generate_response_handles_llm_error(self) -> None:
        """Should return error message when LLM raises exception."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = Exception("API error")

        result = await generate_response(
            question="Test?",
            context=[],
            llm=mock_llm,
        )

        assert "error" in result["answer"].lower() or "sorry" in result["answer"].lower()
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_generate_response_handles_empty_context(self) -> None:
        """Should work with empty context list."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="I don't have context.")

        result = await generate_response(
            question="What is LangGraph?",
            context=[],
            llm=mock_llm,
        )

        assert isinstance(result["answer"], str)
        assert isinstance(result["citations"], list)

    @pytest.mark.asyncio
    async def test_generate_response_with_conversation_history(self) -> None:
        """Should pass conversation history to build_llm_messages."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="Answer")

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "What is LangGraph?"},
        ]

        await generate_response(
            question="What is LangGraph?",
            context=[],
            messages=messages,
            llm=mock_llm,
        )

        # Verify ainvoke was called with messages including history
        call_args = mock_llm.ainvoke.call_args[0][0]
        # Should have: System, Human("Hello"), AI("Hi!"), Human(formatted)
        assert len(call_args) == 4  # noqa: PLR2004

    @pytest.mark.asyncio
    async def test_generate_response_uses_get_llm_when_no_llm_provided(
        self, env_with_required_vars: None
    ) -> None:
        """Should use get_llm() when no llm parameter is passed."""
        from apps.api.langgraph_helper.llm import generate_response

        with patch("apps.api.langgraph_helper.llm.get_llm") as mock_get_llm:
            mock_llm_instance = AsyncMock()
            mock_llm_instance.ainvoke.return_value = AIMessage(content="Answer")
            mock_get_llm.return_value = mock_llm_instance

            await generate_response(
                question="Test?",
                context=[],
            )

            mock_get_llm.assert_called_once()
            mock_llm_instance.ainvoke.assert_called_once()


class TestInvokeWithRetry:
    """Test suite for _invoke_with_retry() exponential backoff logic."""

    @pytest.mark.asyncio
    async def test_invoke_with_retry_returns_response_on_success(self) -> None:
        """Should return LLM response when call succeeds on first attempt."""
        from apps.api.langgraph_helper.llm import _invoke_with_retry

        mock_llm = AsyncMock()
        expected = AIMessage(content="Success")
        mock_llm.ainvoke.return_value = expected

        result = await _invoke_with_retry(mock_llm, [])

        assert result.content == "Success"
        assert mock_llm.ainvoke.call_count == 1

    @pytest.mark.asyncio
    async def test_invoke_with_retry_retries_on_rate_limit(self) -> None:
        """Should retry when ClientError 429 (rate limit) is raised."""
        from apps.api.langgraph_helper.llm import _invoke_with_retry

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = [
            _rate_limited("429 rate limited"),
            AIMessage(content="Success after retry"),
        ]

        result = await _invoke_with_retry(mock_llm, [])

        assert result.content == "Success after retry"
        assert mock_llm.ainvoke.call_count == 2  # noqa: PLR2004

    @pytest.mark.asyncio
    async def test_invoke_with_retry_retries_on_server_error(self) -> None:
        """Should retry when ServerError (5xx) is raised."""
        from apps.api.langgraph_helper.llm import _invoke_with_retry

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = [
            _unavailable("503 unavailable"),
            AIMessage(content="Success after retry"),
        ]

        result = await _invoke_with_retry(mock_llm, [])

        assert result.content == "Success after retry"
        assert mock_llm.ainvoke.call_count == 2  # noqa: PLR2004

    @pytest.mark.asyncio
    async def test_invoke_with_retry_retries_on_500_error(self) -> None:
        """Should retry when ServerError (500) is raised."""
        from apps.api.langgraph_helper.llm import _invoke_with_retry

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = [
            _server_error("500 internal server error"),
            AIMessage(content="Success after retry"),
        ]

        result = await _invoke_with_retry(mock_llm, [])

        assert result.content == "Success after retry"
        assert mock_llm.ainvoke.call_count == 2  # noqa: PLR2004

    @pytest.mark.asyncio
    async def test_invoke_with_retry_does_not_retry_on_bad_request(self) -> None:
        """Should NOT retry when ClientError 400 (bad request) is raised."""
        from apps.api.langgraph_helper.llm import _invoke_with_retry

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = _bad_request("400 bad request")

        with pytest.raises(ClientError):
            await _invoke_with_retry(mock_llm, [])

        assert mock_llm.ainvoke.call_count == 1

    @pytest.mark.asyncio
    async def test_invoke_with_retry_does_not_retry_on_value_error(self) -> None:
        """Should NOT retry on non-Google exceptions like ValueError."""
        from apps.api.langgraph_helper.llm import _invoke_with_retry

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = ValueError("bad value")

        with pytest.raises(ValueError, match="bad value"):
            await _invoke_with_retry(mock_llm, [])

        assert mock_llm.ainvoke.call_count == 1

    @pytest.mark.asyncio
    async def test_invoke_with_retry_stops_after_max_attempts(self) -> None:
        """Should stop retrying after 3 attempts and re-raise."""
        from apps.api.langgraph_helper.llm import _invoke_with_retry

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = _rate_limited("429 always failing")

        with pytest.raises(ClientError):
            await _invoke_with_retry(mock_llm, [])

        assert mock_llm.ainvoke.call_count == 3  # noqa: PLR2004

    @pytest.mark.asyncio
    async def test_invoke_with_retry_succeeds_on_third_attempt(self) -> None:
        """Should succeed when third attempt works (after two failures)."""
        from apps.api.langgraph_helper.llm import _invoke_with_retry

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = [
            _rate_limited("429 first"),
            _unavailable("503 second"),
            AIMessage(content="Third time's the charm"),
        ]

        result = await _invoke_with_retry(mock_llm, [])

        assert result.content == "Third time's the charm"
        assert mock_llm.ainvoke.call_count == 3  # noqa: PLR2004


class TestGenerateResponseRetryIntegration:
    """Test generate_response() uses retry and provides differentiated error messages."""

    @pytest.mark.asyncio
    async def test_generate_response_returns_rate_limit_message_on_429(self) -> None:
        """Should return rate limit message when all retries exhausted on 429."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = _rate_limited("429 rate limited")

        result = await generate_response(
            question="Test?",
            context=[],
            llm=mock_llm,
        )

        assert "too many" in result["answer"].lower()
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_generate_response_returns_unavailable_message_on_503(self) -> None:
        """Should return service unavailable message when all retries exhausted on 503."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = _unavailable("503 unavailable")

        result = await generate_response(
            question="Test?",
            context=[],
            llm=mock_llm,
        )

        assert (
            "temporarily unavailable" in result["answer"].lower()
            or "try again" in result["answer"].lower()
        )
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_generate_response_returns_generic_error_on_other_exceptions(self) -> None:
        """Should return generic error for non-retryable exceptions."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = _bad_request("400 bad request")

        result = await generate_response(
            question="Test?",
            context=[],
            llm=mock_llm,
        )

        assert "error" in result["answer"].lower() or "sorry" in result["answer"].lower()
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_generate_response_retries_then_succeeds(self) -> None:
        """Should succeed if retry eventually works."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = [
            _rate_limited("429"),
            AIMessage(content="Answer after retry. [Source: http://example.com]"),
        ]

        result = await generate_response(
            question="Test?",
            context=[],
            llm=mock_llm,
        )

        assert result["answer"] == "Answer after retry. [Source: http://example.com]"
        assert len(result["citations"]) == 1


class TestIsRetryableError:
    """Direct unit tests for _is_retryable_error() predicate."""

    def test_rate_limit_is_retryable(self) -> None:
        """ClientError 429 (rate limit) should be retryable."""
        from apps.api.langgraph_helper.llm import _is_retryable_error

        assert _is_retryable_error(_rate_limited("429")) is True

    def test_server_unavailable_is_retryable(self) -> None:
        """ServerError 503 should be retryable."""
        from apps.api.langgraph_helper.llm import _is_retryable_error

        assert _is_retryable_error(_unavailable("503")) is True

    def test_server_500_is_retryable(self) -> None:
        """ServerError 500 should be retryable."""
        from apps.api.langgraph_helper.llm import _is_retryable_error

        assert _is_retryable_error(_server_error("500")) is True

    def test_bad_request_is_not_retryable(self) -> None:
        """ClientError 400 (bad request) should NOT be retryable."""
        from apps.api.langgraph_helper.llm import _is_retryable_error

        assert _is_retryable_error(_bad_request("400")) is False

    def test_value_error_is_not_retryable(self) -> None:
        """ValueError should NOT be retryable."""
        from apps.api.langgraph_helper.llm import _is_retryable_error

        assert _is_retryable_error(ValueError("bad")) is False

    def test_type_error_is_not_retryable(self) -> None:
        """TypeError should NOT be retryable."""
        from apps.api.langgraph_helper.llm import _is_retryable_error

        assert _is_retryable_error(TypeError("wrong type")) is False

    def test_runtime_error_is_not_retryable(self) -> None:
        """RuntimeError should NOT be retryable."""
        from apps.api.langgraph_helper.llm import _is_retryable_error

        assert _is_retryable_error(RuntimeError("runtime")) is False


class TestBuildLlmMessagesEdgeCases:
    """Edge case tests for build_llm_messages()."""

    def test_build_llm_messages_multiple_context_docs(self) -> None:
        """Should format multiple context docs separated by dividers."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        context = [
            {"text": "LangGraph builds agents.", "source_url": "http://lg.com"},
            {"text": "LangChain provides chains.", "source_url": "http://lc.com"},
            {"text": "Qdrant stores vectors.", "source_url": "http://qdrant.com"},
        ]

        result = build_llm_messages(context=context, question="Compare them?")

        final_content = result[-1].content
        assert "LangGraph builds agents." in final_content
        assert "LangChain provides chains." in final_content
        assert "Qdrant stores vectors." in final_content
        assert "http://lg.com" in final_content
        assert "http://lc.com" in final_content

    def test_build_llm_messages_context_missing_source_url(self) -> None:
        """Should handle context dict without source_url key."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        context = [{"text": "Some text without a source."}]

        result = build_llm_messages(context=context, question="What?")

        final_content = result[-1].content
        assert "Some text without a source." in final_content
        assert "unknown" in final_content

    def test_build_llm_messages_context_missing_text(self) -> None:
        """Should handle context dict without text key."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        context = [{"source_url": "http://example.com"}]

        result = build_llm_messages(context=context, question="What?")

        final_content = result[-1].content
        assert "http://example.com" in final_content

    def test_build_llm_messages_skips_system_role_in_history(self) -> None:
        """Should skip messages with 'system' role in conversation history."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "Question?"},
        ]

        result = build_llm_messages(context=[], question="Question?", messages=messages)

        # System from SYSTEM_PROMPT, Human("Hello"), AI("Hi!"), Human(formatted)
        # The "system" role message in history should be skipped
        assert len(result) == 4  # noqa: PLR2004
        assert isinstance(result[0], SystemMessage)
        assert isinstance(result[1], HumanMessage)
        assert result[1].content == "Hello"

    def test_build_llm_messages_single_message_history(self) -> None:
        """With a single message in history, no prior turns should be added."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        messages = [{"role": "user", "content": "Only message"}]

        result = build_llm_messages(context=[], question="Only message", messages=messages)

        # System + Human(formatted) only. messages[:-1] is empty.
        assert len(result) == 2  # noqa: PLR2004
        assert isinstance(result[0], SystemMessage)
        assert isinstance(result[-1], HumanMessage)

    def test_build_llm_messages_empty_history_list(self) -> None:
        """Empty messages list should behave like None."""
        from apps.api.langgraph_helper.llm import build_llm_messages

        result = build_llm_messages(context=[], question="Test?", messages=[])

        assert len(result) == 2  # noqa: PLR2004


class TestParseCitationsEdgeCases:
    """Edge case tests for parse_citations()."""

    def test_parse_citations_url_with_path_segments(self) -> None:
        """Should handle URLs with deep path segments."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = "See docs. [Source: https://docs.langchain.com/v1/guides/state-graph]"
        result = parse_citations(text)

        assert len(result) == 1
        assert result[0]["source_url"] == "https://docs.langchain.com/v1/guides/state-graph"

    def test_parse_citations_url_with_query_params(self) -> None:
        """Should handle URLs with query parameters."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = "Info. [Source: https://example.com/docs?page=2&section=intro]"
        result = parse_citations(text)

        assert len(result) == 1
        assert "page=2" in result[0]["source_url"]

    def test_parse_citations_empty_string(self) -> None:
        """Should return empty list for empty string."""
        from apps.api.langgraph_helper.llm import parse_citations

        assert parse_citations("") == []

    def test_parse_citations_preserves_order(self) -> None:
        """Should return citations in order of first appearance."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = (
            "First. [Source: http://a.com] "
            "Second. [Source: http://b.com] "
            "Third. [Source: http://c.com]"
        )
        result = parse_citations(text)

        assert len(result) == 3  # noqa: PLR2004
        assert result[0]["source_url"] == "http://a.com"
        assert result[1]["source_url"] == "http://b.com"
        assert result[2]["source_url"] == "http://c.com"

    def test_parse_citations_ignores_malformed_patterns(self) -> None:
        """Should not match malformed citation patterns."""
        from apps.api.langgraph_helper.llm import parse_citations

        text = (
            "Not a citation [Source: not-a-url] "
            "Also not [source: http://lowercase.com] "
            "Missing bracket [Source: http://missing.com"
        )
        result = parse_citations(text)

        # Only valid [Source: http(s)://...] should match
        assert len(result) == 0


class TestTruncateContextEdgeCases:
    """Edge case tests for truncate_context()."""

    def test_truncate_context_includes_truncation_marker(self) -> None:
        """Truncated text should end with a visible marker."""
        from apps.api.langgraph_helper.llm import truncate_context

        text = "a" * 200
        result = truncate_context(text, max_chars=50)

        assert "[Context truncated due to length...]" in result

    def test_truncate_context_preserves_beginning(self) -> None:
        """Truncated text should preserve the first max_chars characters."""
        from apps.api.langgraph_helper.llm import truncate_context

        text = "ABCDEFGHIJ" + "x" * 100
        result = truncate_context(text, max_chars=10)

        assert result.startswith("ABCDEFGHIJ")


class TestGenerateResponseEndToEnd:
    """End-to-end tests with realistic mocked LLM responses."""

    @pytest.mark.asyncio
    async def test_full_pipeline_with_rich_context_and_history(self) -> None:
        """Full pipeline: multiple docs, conversation history, multiple citations."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(
            content=(
                "StateGraph is the core class in LangGraph for building agents. "
                "[Source: http://lg.com/guide] "
                "You define nodes and edges to create a workflow. "
                "[Source: http://lg.com/api] "
                "It supports conditional routing between nodes. "
                "[Source: http://lg.com/guide]"
            )
        )

        context = [
            {
                "text": "StateGraph is used to build agent workflows.",
                "source_url": "http://lg.com/guide",
            },
            {"text": "Nodes are functions that process state.", "source_url": "http://lg.com/api"},
        ]
        messages = [
            {"role": "user", "content": "What is LangGraph?"},
            {"role": "assistant", "content": "LangGraph is a library for building agents."},
            {"role": "user", "content": "How does StateGraph work?"},
        ]

        result = await generate_response(
            question="How does StateGraph work?",
            context=context,
            messages=messages,
            llm=mock_llm,
        )

        assert "StateGraph" in result["answer"]
        assert len(result["citations"]) == 2  # noqa: PLR2004 - deduplicated
        urls = {c["source_url"] for c in result["citations"]}
        assert "http://lg.com/guide" in urls
        assert "http://lg.com/api" in urls

    @pytest.mark.asyncio
    async def test_full_pipeline_verifies_message_structure(self) -> None:
        """Verify the exact message structure passed to LLM."""
        from apps.api.langgraph_helper.llm import generate_response
        from apps.api.langgraph_helper.prompts import SYSTEM_PROMPT

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="Answer.")

        context = [{"text": "Context text.", "source_url": "http://example.com"}]
        messages = [
            {"role": "user", "content": "Prior question"},
            {"role": "assistant", "content": "Prior answer"},
            {"role": "user", "content": "Current question"},
        ]

        await generate_response(
            question="Current question",
            context=context,
            messages=messages,
            llm=mock_llm,
        )

        call_args = mock_llm.ainvoke.call_args[0][0]

        # Verify structure: System, Human(prior), AI(prior), Human(formatted)
        assert len(call_args) == 4  # noqa: PLR2004
        assert isinstance(call_args[0], SystemMessage)
        assert call_args[0].content == SYSTEM_PROMPT
        assert isinstance(call_args[1], HumanMessage)
        assert call_args[1].content == "Prior question"
        assert isinstance(call_args[2], AIMessage)
        assert call_args[2].content == "Prior answer"
        assert isinstance(call_args[3], HumanMessage)
        assert "Context text." in call_args[3].content
        assert "Current question" in call_args[3].content

    @pytest.mark.asyncio
    async def test_full_pipeline_no_citations_in_response(self) -> None:
        """LLM response without citation patterns should yield empty citations list."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(
            content="I don't have enough context to answer this question."
        )

        result = await generate_response(
            question="Unknown topic?",
            context=[],
            llm=mock_llm,
        )

        assert result["answer"] == "I don't have enough context to answer this question."
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_full_pipeline_with_large_context_triggers_truncation(self) -> None:
        """Context exceeding MAX_CONTEXT_CHARS should be truncated before LLM call."""
        from apps.api.langgraph_helper.llm import generate_response

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="Answer.")

        # Create context that will exceed 60,000 chars when formatted
        large_text = "x" * 70_000
        context = [{"text": large_text, "source_url": "http://example.com"}]

        await generate_response(
            question="Test?",
            context=context,
            llm=mock_llm,
        )

        # Verify the formatted message was truncated
        call_args = mock_llm.ainvoke.call_args[0][0]
        final_message_content = call_args[-1].content
        assert "[Context truncated due to length...]" in final_message_content


class TestConfigurationConstants:
    """Verify exported configuration constants."""

    def test_retry_max_attempts(self) -> None:
        """RETRY_MAX_ATTEMPTS should be 3."""
        from apps.api.langgraph_helper.llm import RETRY_MAX_ATTEMPTS

        assert RETRY_MAX_ATTEMPTS == 3  # noqa: PLR2004

    def test_max_context_chars(self) -> None:
        """MAX_CONTEXT_CHARS should be 60,000."""
        from apps.api.langgraph_helper.llm import MAX_CONTEXT_CHARS

        assert MAX_CONTEXT_CHARS == 60_000  # noqa: PLR2004

    def test_default_model(self) -> None:
        """DEFAULT_MODEL should be gemini-2.0-flash."""
        from apps.api.langgraph_helper.llm import DEFAULT_MODEL

        assert DEFAULT_MODEL == "gemini-2.0-flash"

    def test_default_temperature(self) -> None:
        """DEFAULT_TEMPERATURE should be 0.2 for factual responses."""
        from apps.api.langgraph_helper.llm import DEFAULT_TEMPERATURE

        assert DEFAULT_TEMPERATURE == 0.2  # noqa: PLR2004

    def test_retry_wait_bounds(self) -> None:
        """Retry wait should be bounded between 1s and 8s."""
        from apps.api.langgraph_helper.llm import RETRY_WAIT_MAX, RETRY_WAIT_MIN

        assert RETRY_WAIT_MIN == 1
        assert RETRY_WAIT_MAX == 8  # noqa: PLR2004
