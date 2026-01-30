"""Tests for system and answer prompts.

TDD RED Phase: Tests written FIRST before implementation.
"""

from apps.api.langgraph_helper.prompts import (
    ANSWER_PROMPT_TEMPLATE,
    SYSTEM_PROMPT,
    format_answer_prompt,
)


class TestSystemPrompt:
    """Test suite for SYSTEM_PROMPT constant."""

    def test_system_prompt_is_non_empty_string(self) -> None:
        """SYSTEM_PROMPT should be a non-empty string."""
        assert isinstance(SYSTEM_PROMPT, str)
        assert len(SYSTEM_PROMPT) > 0

    def test_system_prompt_mentions_langgraph(self) -> None:
        """SYSTEM_PROMPT should mention LangGraph."""
        assert "langgraph" in SYSTEM_PROMPT.lower()

    def test_system_prompt_mentions_langchain(self) -> None:
        """SYSTEM_PROMPT should mention LangChain."""
        assert "langchain" in SYSTEM_PROMPT.lower()

    def test_system_prompt_mentions_citations(self) -> None:
        """SYSTEM_PROMPT should instruct the LLM to include citations."""
        assert "citation" in SYSTEM_PROMPT.lower()

    def test_system_prompt_mentions_python_examples(self) -> None:
        """SYSTEM_PROMPT should instruct practical Python examples."""
        assert "python" in SYSTEM_PROMPT.lower()


class TestAnswerPromptTemplate:
    """Test suite for ANSWER_PROMPT_TEMPLATE constant."""

    def test_answer_prompt_template_is_non_empty_string(self) -> None:
        """ANSWER_PROMPT_TEMPLATE should be a non-empty string."""
        assert isinstance(ANSWER_PROMPT_TEMPLATE, str)
        assert len(ANSWER_PROMPT_TEMPLATE) > 0

    def test_answer_prompt_template_has_context_placeholder(self) -> None:
        """ANSWER_PROMPT_TEMPLATE should contain {context} placeholder."""
        assert "{context}" in ANSWER_PROMPT_TEMPLATE

    def test_answer_prompt_template_has_question_placeholder(self) -> None:
        """ANSWER_PROMPT_TEMPLATE should contain {question} placeholder."""
        assert "{question}" in ANSWER_PROMPT_TEMPLATE

    def test_answer_prompt_template_mentions_citations(self) -> None:
        """ANSWER_PROMPT_TEMPLATE should instruct citation format."""
        lower = ANSWER_PROMPT_TEMPLATE.lower()
        assert "citation" in lower or "source" in lower

    def test_answer_prompt_template_mentions_source_url(self) -> None:
        """ANSWER_PROMPT_TEMPLATE should reference source_url for citations."""
        assert "source" in ANSWER_PROMPT_TEMPLATE.lower()


class TestFormatAnswerPrompt:
    """Test suite for format_answer_prompt function."""

    def test_format_answer_prompt_replaces_context(self) -> None:
        """format_answer_prompt should replace {context} placeholder."""
        result = format_answer_prompt("Some context text", "What is LangGraph?")

        assert "Some context text" in result
        assert "{context}" not in result

    def test_format_answer_prompt_replaces_question(self) -> None:
        """format_answer_prompt should replace {question} placeholder."""
        result = format_answer_prompt("Context", "What is StateGraph?")

        assert "What is StateGraph?" in result
        assert "{question}" not in result

    def test_format_answer_prompt_with_empty_context(self) -> None:
        """format_answer_prompt should work with empty context string."""
        result = format_answer_prompt("", "What is LangGraph?")

        assert isinstance(result, str)
        assert "What is LangGraph?" in result

    def test_format_answer_prompt_with_multiline_context(self) -> None:
        """format_answer_prompt should handle multi-line context with code blocks."""
        context = (
            "Source: http://example.com\n"
            "LangGraph is a library.\n\n"
            "```python\n"
            "graph = StateGraph(AgentState)\n"
            "```"
        )

        result = format_answer_prompt(context, "How to create a graph?")

        assert "StateGraph" in result
        assert "How to create a graph?" in result

    def test_format_answer_prompt_returns_string(self) -> None:
        """format_answer_prompt should return a string."""
        result = format_answer_prompt("ctx", "q")

        assert isinstance(result, str)
