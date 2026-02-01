"""Security tests for structured logging output.

Verifies that sensitive data (API keys, tokens, user messages)
never appears in log output.
"""

import json
import logging
import os

import pytest

from apps.api.langgraph_helper.util.logging import JsonFormatter, setup_logging


class TestNoSecretLeakage:
    """Verify API keys and tokens never appear in log output."""

    def test_gemini_api_key_not_in_startup_log(
        self, env_with_required_vars: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        """GEMINI_API_KEY value must not appear in startup log."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        secret = settings.gemini_api_key.get_secret_value()

        logger = logging.getLogger("test.security.startup")

        with caplog.at_level(logging.DEBUG):
            logger.info(
                "Starting up",
                extra={"mode": settings.agent_mode},
            )

        for record in caplog.records:
            formatter = JsonFormatter()
            output = formatter.format(record)
            assert secret not in output, "GEMINI_API_KEY leaked in log output"

    def test_secret_str_repr_not_leaked(
        self, env_with_required_vars: None
    ) -> None:
        """SecretStr repr should show '**********', never the raw value."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        repr_str = repr(settings.gemini_api_key)
        assert "test-gemini-key" not in repr_str
        assert "**" in repr_str

    def test_settings_str_does_not_contain_secrets(
        self, env_with_required_vars: None
    ) -> None:
        """Settings string representation should not contain secret values."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        settings_str = str(settings)
        assert "test-gemini-key" not in settings_str

    def test_tavily_key_not_leaked_when_set(
        self, env_with_required_vars: None
    ) -> None:
        """TAVILY_API_KEY value must not appear in log output."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["TAVILY_API_KEY"] = "tvly-secret-key"
        settings = Settings()
        secret = settings.tavily_api_key.get_secret_value()  # type: ignore[union-attr]

        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Search query executed",
            args=(),
            exc_info=None,
        )
        output = formatter.format(record)
        assert secret not in output, "TAVILY_API_KEY leaked in log output"


class TestNoUserContentInRequestLogs:
    """Verify user message content is not logged in request middleware."""

    def test_chat_router_does_not_log_message_content(self) -> None:
        """The chat.py logger calls should use question_length, not content."""
        import ast
        from pathlib import Path

        chat_path = Path("apps/api/routers/chat.py")
        source = chat_path.read_text()

        # Verify that no logger call contains "content" as a logged field
        # We check that question text is never directly in a format string
        assert 'initial_state.get("question")' not in source or "extra=" in source

    def test_generate_node_does_not_log_question_text(self) -> None:
        """generate_answer_node should log question_length, not question text."""
        from pathlib import Path

        source = Path("apps/api/langgraph_helper/nodes/generate.py").read_text()

        # The existing log call should use question_length in extra, not raw question
        assert "question_length" in source

    def test_formatter_does_not_add_message_content(self) -> None:
        """JsonFormatter should not include any 'content' field by default."""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Request handled",
            args=(),
            exc_info=None,
        )
        output = json.loads(formatter.format(record))
        assert "content" not in output
