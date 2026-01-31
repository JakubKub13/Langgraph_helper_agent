"""Application settings loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Required:
        gemini_api_key: Google Gemini API key for LLM and embeddings
        admin_token: Token for protected admin endpoints

    Optional (with defaults):
        agent_mode: 'offline' (Qdrant only) or 'online' (web search enabled)
        embedding_provider: 'gemini' or 'local' for air-gapped environments
        qdrant_url: Qdrant server URL
        qdrant_collection: Qdrant collection name for document embeddings
        cors_origins: Comma-separated list of allowed CORS origins
        tavily_api_key: Optional Tavily API key for higher quality search
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Required fields
    gemini_api_key: SecretStr
    admin_token: SecretStr

    # Optional fields with defaults
    agent_mode: Literal["offline", "online"] = "offline"
    embedding_provider: Literal["gemini", "local"] = "gemini"
    embedding_model: str = "text-embedding-004"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "langgraph_docs"
    cors_origins: str = "http://localhost:3000"
    tavily_api_key: SecretStr | None = None
    data_dir: str = "data"

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse CORS origins string into a list of origins.

        Returns:
            List of CORS origins with whitespace stripped.
        """
        return [origin.strip() for origin in self.cors_origins.split(",")]

    @property
    def is_online(self) -> bool:
        """Check if the agent is in online mode.

        Returns:
            True if agent_mode is 'online', False otherwise.
        """
        return self.agent_mode == "online"


@lru_cache
def get_settings() -> Settings:
    """Get cached application settings.

    Uses lru_cache to ensure settings are only loaded once.

    Returns:
        Settings instance loaded from environment variables.
    """
    return Settings()
