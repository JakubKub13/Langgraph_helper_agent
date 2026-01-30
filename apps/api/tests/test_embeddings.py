"""Tests for the embeddings module."""

import os
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr


class TestConfigurationConstants:
    """Test module-level constants."""

    def test_default_gemini_model_constant(self) -> None:
        """DEFAULT_GEMINI_MODEL should be 'text-embedding-004'."""
        from apps.api.langgraph_helper.embeddings import DEFAULT_GEMINI_MODEL

        assert DEFAULT_GEMINI_MODEL == "text-embedding-004"

    def test_default_local_model_constant(self) -> None:
        """DEFAULT_LOCAL_MODEL should be 'all-MiniLM-L6-v2'."""
        from apps.api.langgraph_helper.embeddings import DEFAULT_LOCAL_MODEL

        assert DEFAULT_LOCAL_MODEL == "all-MiniLM-L6-v2"


class TestCreateGeminiEmbeddings:
    """Test the Gemini embeddings factory helper."""

    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_returns_google_embeddings_instance(self, mock_cls: MagicMock) -> None:
        """_create_gemini_embeddings should return a GoogleGenerativeAIEmbeddings."""
        from apps.api.langgraph_helper.embeddings import _create_gemini_embeddings

        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance

        result = _create_gemini_embeddings(model="text-embedding-004", api_key="test-key")

        assert result is mock_instance

    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_passes_model_and_api_key(self, mock_cls: MagicMock) -> None:
        """_create_gemini_embeddings should pass model and SecretStr(api_key)."""
        from apps.api.langgraph_helper.embeddings import _create_gemini_embeddings

        _create_gemini_embeddings(model="text-embedding-004", api_key="my-key")

        mock_cls.assert_called_once()
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["model"] == "text-embedding-004"
        assert isinstance(kwargs["google_api_key"], SecretStr)
        assert kwargs["google_api_key"].get_secret_value() == "my-key"


class TestCreateLocalEmbeddings:
    """Test the local HuggingFace embeddings factory helper."""

    @patch("langchain_huggingface.HuggingFaceEmbeddings")
    def test_returns_huggingface_embeddings_instance(self, mock_cls: MagicMock) -> None:
        """_create_local_embeddings should return a HuggingFaceEmbeddings."""
        from apps.api.langgraph_helper.embeddings import _create_local_embeddings

        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance

        result = _create_local_embeddings(model="all-MiniLM-L6-v2")

        assert result is mock_instance

    @patch("langchain_huggingface.HuggingFaceEmbeddings")
    def test_passes_model_name(self, mock_cls: MagicMock) -> None:
        """_create_local_embeddings should pass model_name to constructor."""
        from apps.api.langgraph_helper.embeddings import _create_local_embeddings

        _create_local_embeddings(model="all-MiniLM-L6-v2")

        mock_cls.assert_called_once_with(model_name="all-MiniLM-L6-v2")

    def test_import_error_when_package_missing(self) -> None:
        """_create_local_embeddings should raise ImportError with install instructions."""
        import sys

        from apps.api.langgraph_helper.embeddings import _create_local_embeddings

        # Temporarily make langchain_huggingface unimportable
        saved = sys.modules.get("langchain_huggingface")
        sys.modules["langchain_huggingface"] = None  # type: ignore[assignment]
        try:
            with pytest.raises(ImportError, match="langchain-huggingface"):
                _create_local_embeddings(model="all-MiniLM-L6-v2")
        finally:
            if saved is not None:
                sys.modules["langchain_huggingface"] = saved
            else:
                sys.modules.pop("langchain_huggingface", None)


class TestGetEmbeddingsGemini:
    """Test get_embeddings() with Gemini provider (default)."""

    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_returns_embeddings_instance(
        self, mock_cls: MagicMock, env_with_required_vars: None
    ) -> None:
        """get_embeddings() should return an Embeddings-compatible object."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        mock_cls.return_value = MagicMock()
        result = get_embeddings()

        assert result is not None

    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_uses_correct_default_model(
        self, mock_cls: MagicMock, env_with_required_vars: None
    ) -> None:
        """get_embeddings() should use text-embedding-004 by default."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        get_embeddings()

        mock_cls.assert_called_once()
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["model"] == "text-embedding-004"
        assert kwargs["google_api_key"].get_secret_value() == "test-gemini-key"

    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_uses_api_key_from_settings(
        self, mock_cls: MagicMock, env_with_required_vars: None
    ) -> None:
        """get_embeddings() should use the API key from settings, not hardcoded."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        os.environ["GEMINI_API_KEY"] = "custom-key-123"

        from apps.api.langgraph_helper.settings import get_settings

        get_settings.cache_clear()
        get_embeddings.cache_clear()

        get_embeddings()

        mock_cls.assert_called_once()
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["google_api_key"].get_secret_value() == "custom-key-123"

    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_respects_embedding_model_override(
        self, mock_cls: MagicMock, env_with_required_vars: None
    ) -> None:
        """get_embeddings() should use EMBEDDING_MODEL env var if set."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        os.environ["EMBEDDING_MODEL"] = "text-embedding-005"

        from apps.api.langgraph_helper.settings import get_settings

        get_settings.cache_clear()
        get_embeddings.cache_clear()

        get_embeddings()

        mock_cls.assert_called_once()
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["model"] == "text-embedding-005"
        assert kwargs["google_api_key"].get_secret_value() == "test-gemini-key"

    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_is_cached(self, mock_cls: MagicMock, env_with_required_vars: None) -> None:
        """get_embeddings() should return the same instance on repeated calls."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        mock_cls.return_value = MagicMock()

        result1 = get_embeddings()
        result2 = get_embeddings()

        assert result1 is result2
        mock_cls.assert_called_once()


class TestGetEmbeddingsLocal:
    """Test get_embeddings() with local provider."""

    @patch("langchain_huggingface.HuggingFaceEmbeddings")
    def test_returns_embeddings_instance(
        self, mock_cls: MagicMock, env_with_required_vars: None
    ) -> None:
        """get_embeddings() with local provider should return an Embeddings object."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        os.environ["EMBEDDING_PROVIDER"] = "local"

        from apps.api.langgraph_helper.settings import get_settings

        get_settings.cache_clear()
        get_embeddings.cache_clear()

        mock_cls.return_value = MagicMock()
        result = get_embeddings()

        assert result is not None

    @patch("langchain_huggingface.HuggingFaceEmbeddings")
    def test_uses_correct_local_model(
        self, mock_cls: MagicMock, env_with_required_vars: None
    ) -> None:
        """get_embeddings() with local provider should use all-MiniLM-L6-v2."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        os.environ["EMBEDDING_PROVIDER"] = "local"

        from apps.api.langgraph_helper.settings import get_settings

        get_settings.cache_clear()
        get_embeddings.cache_clear()

        get_embeddings()

        mock_cls.assert_called_once_with(model_name="all-MiniLM-L6-v2")

    def test_import_error_propagates(self, env_with_required_vars: None) -> None:
        """get_embeddings() should propagate ImportError from local provider."""
        import sys

        from apps.api.langgraph_helper.embeddings import get_embeddings

        os.environ["EMBEDDING_PROVIDER"] = "local"

        from apps.api.langgraph_helper.settings import get_settings

        get_settings.cache_clear()
        get_embeddings.cache_clear()

        saved = sys.modules.get("langchain_huggingface")
        sys.modules["langchain_huggingface"] = None  # type: ignore[assignment]
        try:
            with pytest.raises(ImportError, match="langchain-huggingface"):
                get_embeddings()
        finally:
            if saved is not None:
                sys.modules["langchain_huggingface"] = saved
            else:
                sys.modules.pop("langchain_huggingface", None)


class TestProviderSwitching:
    """Test switching between embedding providers."""

    @patch("langchain_huggingface.HuggingFaceEmbeddings")
    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_cache_prevents_switching_without_clear(
        self,
        mock_gemini_cls: MagicMock,
        mock_hf_cls: MagicMock,
        env_with_required_vars: None,
    ) -> None:
        """Changing EMBEDDING_PROVIDER without cache_clear has no effect."""
        from apps.api.langgraph_helper.embeddings import get_embeddings
        from apps.api.langgraph_helper.settings import get_settings

        gemini_instance = MagicMock(name="gemini")
        mock_gemini_cls.return_value = gemini_instance

        # First call: gemini (default)
        result1 = get_embeddings()
        assert result1 is gemini_instance

        # Change env to local WITHOUT clearing cache
        os.environ["EMBEDDING_PROVIDER"] = "local"
        get_settings.cache_clear()
        # Do NOT call get_embeddings.cache_clear()

        result2 = get_embeddings()

        # Still returns cached gemini instance
        assert result2 is gemini_instance
        mock_hf_cls.assert_not_called()

    @patch("langchain_huggingface.HuggingFaceEmbeddings")
    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_cache_clear_enables_switching_gemini_to_local(
        self,
        mock_gemini_cls: MagicMock,
        mock_hf_cls: MagicMock,
        env_with_required_vars: None,
    ) -> None:
        """After cache_clear, switching from gemini to local works."""
        from apps.api.langgraph_helper.embeddings import get_embeddings
        from apps.api.langgraph_helper.settings import get_settings

        gemini_instance = MagicMock(name="gemini")
        local_instance = MagicMock(name="local")
        mock_gemini_cls.return_value = gemini_instance
        mock_hf_cls.return_value = local_instance

        # First call: gemini
        result1 = get_embeddings()
        assert result1 is gemini_instance

        # Switch to local WITH cache clear
        os.environ["EMBEDDING_PROVIDER"] = "local"
        get_settings.cache_clear()
        get_embeddings.cache_clear()

        result2 = get_embeddings()

        assert result2 is local_instance
        mock_hf_cls.assert_called_once_with(model_name="all-MiniLM-L6-v2")

    @patch("langchain_huggingface.HuggingFaceEmbeddings")
    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_cache_clear_enables_switching_local_to_gemini(
        self,
        mock_gemini_cls: MagicMock,
        mock_hf_cls: MagicMock,
        env_with_required_vars: None,
    ) -> None:
        """After cache_clear, switching from local to gemini works."""
        from apps.api.langgraph_helper.embeddings import get_embeddings
        from apps.api.langgraph_helper.settings import get_settings

        local_instance = MagicMock(name="local")
        gemini_instance = MagicMock(name="gemini")
        mock_hf_cls.return_value = local_instance
        mock_gemini_cls.return_value = gemini_instance

        # First call: local
        os.environ["EMBEDDING_PROVIDER"] = "local"
        get_settings.cache_clear()
        result1 = get_embeddings()
        assert result1 is local_instance

        # Switch to gemini WITH cache clear
        os.environ["EMBEDDING_PROVIDER"] = "gemini"
        get_settings.cache_clear()
        get_embeddings.cache_clear()

        result2 = get_embeddings()

        assert result2 is gemini_instance
        mock_gemini_cls.assert_called_once()
        kwargs = mock_gemini_cls.call_args.kwargs
        assert kwargs["model"] == "text-embedding-004"
        assert kwargs["google_api_key"].get_secret_value() == "test-gemini-key"

    @patch("langchain_huggingface.HuggingFaceEmbeddings")
    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_providers_return_different_instances(
        self,
        mock_gemini_cls: MagicMock,
        mock_hf_cls: MagicMock,
        env_with_required_vars: None,
    ) -> None:
        """Gemini and local providers return distinct objects."""
        from apps.api.langgraph_helper.embeddings import get_embeddings
        from apps.api.langgraph_helper.settings import get_settings

        gemini_instance = MagicMock(name="gemini")
        local_instance = MagicMock(name="local")
        mock_gemini_cls.return_value = gemini_instance
        mock_hf_cls.return_value = local_instance

        # Get gemini
        result_gemini = get_embeddings()

        # Switch to local
        os.environ["EMBEDDING_PROVIDER"] = "local"
        get_settings.cache_clear()
        get_embeddings.cache_clear()

        result_local = get_embeddings()

        assert result_gemini is not result_local


class TestGetEmbeddingsEdgeCases:
    """Test edge cases for get_embeddings()."""

    def test_invalid_provider_raises_value_error(self, env_with_required_vars: None) -> None:
        """get_embeddings() should raise ValueError for unknown provider."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        get_embeddings.cache_clear()

        with patch("apps.api.langgraph_helper.embeddings.get_settings") as mock_get_settings:
            mock_get_settings.return_value = MagicMock(
                embedding_provider="openai",
                embedding_model="text-embedding-004",
                gemini_api_key="test-key",
            )
            with pytest.raises(ValueError, match="Unknown embedding provider"):
                get_embeddings()

    @patch("apps.api.langgraph_helper.embeddings.GoogleGenerativeAIEmbeddings")
    def test_cache_clear_returns_new_instance(
        self, mock_cls: MagicMock, env_with_required_vars: None
    ) -> None:
        """After cache_clear(), get_embeddings() should create a new instance."""
        from apps.api.langgraph_helper.embeddings import get_embeddings

        mock_instance_1 = MagicMock()
        mock_instance_2 = MagicMock()
        mock_cls.side_effect = [mock_instance_1, mock_instance_2]

        result1 = get_embeddings()
        get_embeddings.cache_clear()
        result2 = get_embeddings()

        assert result1 is not result2
        assert mock_cls.call_count == 2
