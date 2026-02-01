"""Tests for application settings."""

import os

import pytest
from pydantic import ValidationError


class TestSettingsClass:
    """Test the Settings class structure and fields."""

    def test_settings_can_be_imported(self) -> None:
        """Settings class should be importable from langgraph_helper.settings."""
        from apps.api.langgraph_helper.settings import Settings

        assert Settings is not None

    def test_settings_has_required_fields(self, env_with_required_vars: None) -> None:
        """Settings should have all required fields defined."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()

        # Required fields (no defaults)
        assert hasattr(settings, "gemini_api_key")

        # Optional fields (have defaults)
        assert hasattr(settings, "agent_mode")
        assert hasattr(settings, "embedding_provider")
        assert hasattr(settings, "qdrant_url")
        assert hasattr(settings, "qdrant_collection")
        assert hasattr(settings, "cors_origins")
        assert hasattr(settings, "tavily_api_key")


class TestRequiredVariables:
    """Test required environment variables."""

    def test_gemini_api_key_required(self) -> None:
        """Settings should fail without GEMINI_API_KEY."""
        from apps.api.langgraph_helper.settings import Settings

        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None)

        errors = exc_info.value.errors()
        assert any(e["loc"] == ("gemini_api_key",) and e["type"] == "missing" for e in errors)

    def test_loads_required_from_env(self, env_with_required_vars: None) -> None:
        """Settings should load required values from environment."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()

        assert settings.gemini_api_key.get_secret_value() == "test-gemini-key"


class TestDefaultValues:
    """Test default values for optional settings."""

    def test_agent_mode_defaults_to_offline(self, env_with_required_vars: None) -> None:
        """Agent mode should default to 'offline'."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        assert settings.agent_mode == "offline"

    def test_embedding_provider_defaults_to_gemini(self, env_with_required_vars: None) -> None:
        """Embedding provider should default to 'gemini'."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        assert settings.embedding_provider == "gemini"

    def test_embedding_model_defaults_to_text_embedding_004(
        self, env_with_required_vars: None
    ) -> None:
        """Embedding model should default to 'text-embedding-004'."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        assert settings.embedding_model == "text-embedding-004"

    def test_qdrant_url_defaults_correctly(self, env_with_required_vars: None) -> None:
        """Qdrant URL should default to docker service URL."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        assert settings.qdrant_url == "http://qdrant:6333"

    def test_qdrant_collection_defaults_correctly(self, env_with_required_vars: None) -> None:
        """Qdrant collection should default to 'langgraph_docs'."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        assert settings.qdrant_collection == "langgraph_docs"

    def test_cors_origins_defaults_to_localhost(self, env_with_required_vars: None) -> None:
        """CORS origins should default to localhost:3000."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        assert settings.cors_origins == "http://localhost:3000"

    def test_tavily_api_key_defaults_to_none(self, env_with_required_vars: None) -> None:
        """Tavily API key should default to None (optional)."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        assert settings.tavily_api_key is None


class TestEnvironmentOverrides:
    """Test that environment variables override defaults."""

    def test_agent_mode_can_be_online(self, env_with_required_vars: None) -> None:
        """Agent mode can be set to 'online'."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["AGENT_MODE"] = "online"
        settings = Settings()
        assert settings.agent_mode == "online"

    def test_embedding_provider_can_be_local(self, env_with_required_vars: None) -> None:
        """Embedding provider can be set to 'local'."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["EMBEDDING_PROVIDER"] = "local"
        settings = Settings()
        assert settings.embedding_provider == "local"

    def test_qdrant_url_can_be_overridden(self, env_with_required_vars: None) -> None:
        """Qdrant URL can be overridden."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["QDRANT_URL"] = "http://localhost:6333"
        settings = Settings()
        assert settings.qdrant_url == "http://localhost:6333"

    def test_qdrant_collection_can_be_overridden(self, env_with_required_vars: None) -> None:
        """Qdrant collection name can be overridden."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["QDRANT_COLLECTION"] = "custom_collection"
        settings = Settings()
        assert settings.qdrant_collection == "custom_collection"

    def test_cors_origins_can_be_overridden(self, env_with_required_vars: None) -> None:
        """CORS origins can be overridden."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["CORS_ORIGINS"] = "http://example.com,http://test.com"
        settings = Settings()
        assert settings.cors_origins == "http://example.com,http://test.com"

    def test_tavily_api_key_can_be_set(self, env_with_required_vars: None) -> None:
        """Tavily API key can be set."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["TAVILY_API_KEY"] = "test-tavily-key"
        settings = Settings()
        assert settings.tavily_api_key is not None
        assert settings.tavily_api_key.get_secret_value() == "test-tavily-key"

    def test_embedding_model_can_be_overridden(self, env_with_required_vars: None) -> None:
        """Embedding model can be overridden."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["EMBEDDING_MODEL"] = "text-embedding-005"
        settings = Settings()
        assert settings.embedding_model == "text-embedding-005"


class TestLogLevelSetting:
    """Test the log_level setting."""

    def test_log_level_defaults_to_info(self, env_with_required_vars: None) -> None:
        """Log level should default to INFO."""
        from apps.api.langgraph_helper.settings import Settings

        settings = Settings()
        assert settings.log_level == "INFO"

    def test_log_level_can_be_debug(self, env_with_required_vars: None) -> None:
        """Log level can be set to DEBUG."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["LOG_LEVEL"] = "DEBUG"
        settings = Settings()
        assert settings.log_level == "DEBUG"

    def test_log_level_rejects_invalid_value(self, env_with_required_vars: None) -> None:
        """Log level should reject invalid values."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["LOG_LEVEL"] = "VERBOSE"
        with pytest.raises(ValidationError):
            Settings()


class TestModeValidation:
    """Test mode field validation."""

    def test_agent_mode_rejects_invalid_value(self, env_with_required_vars: None) -> None:
        """Agent mode should reject invalid values."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["AGENT_MODE"] = "invalid_mode"

        with pytest.raises(ValidationError):
            Settings()

    def test_embedding_provider_rejects_invalid_value(self, env_with_required_vars: None) -> None:
        """Embedding provider should reject invalid values."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["EMBEDDING_PROVIDER"] = "invalid_provider"

        with pytest.raises(ValidationError):
            Settings()


class TestCorsOriginsParsing:
    """Test CORS origins parsing helper."""

    def test_cors_origins_list_single(self, env_with_required_vars: None) -> None:
        """Should parse single origin correctly."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["CORS_ORIGINS"] = "http://localhost:3000"
        settings = Settings()
        assert settings.cors_origins_list == ["http://localhost:3000"]

    def test_cors_origins_list_multiple(self, env_with_required_vars: None) -> None:
        """Should parse multiple comma-separated origins."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["CORS_ORIGINS"] = "http://localhost:3000,http://example.com"
        settings = Settings()
        assert settings.cors_origins_list == [
            "http://localhost:3000",
            "http://example.com",
        ]

    def test_cors_origins_list_strips_whitespace(self, env_with_required_vars: None) -> None:
        """Should strip whitespace from origins."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["CORS_ORIGINS"] = "http://localhost:3000 , http://example.com "
        settings = Settings()
        assert settings.cors_origins_list == [
            "http://localhost:3000",
            "http://example.com",
        ]


class TestIsOnlineProperty:
    """Test the is_online computed property."""

    def test_is_online_false_when_offline(self, env_with_required_vars: None) -> None:
        """is_online should be False when mode is offline."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["AGENT_MODE"] = "offline"
        settings = Settings()
        assert settings.is_online is False

    def test_is_online_true_when_online(self, env_with_required_vars: None) -> None:
        """is_online should be True when mode is online."""
        from apps.api.langgraph_helper.settings import Settings

        os.environ["AGENT_MODE"] = "online"
        settings = Settings()
        assert settings.is_online is True


class TestSettingsSingleton:
    """Test the get_settings function for caching."""

    def test_get_settings_returns_settings_instance(self, env_with_required_vars: None) -> None:
        """get_settings should return a Settings instance."""
        from apps.api.langgraph_helper.settings import Settings, get_settings

        settings = get_settings()
        assert isinstance(settings, Settings)

    def test_get_settings_is_cached(self, env_with_required_vars: None) -> None:
        """get_settings should return the same instance on repeated calls."""
        from apps.api.langgraph_helper.settings import get_settings

        settings1 = get_settings()
        settings2 = get_settings()
        assert settings1 is settings2
