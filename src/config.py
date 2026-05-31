"""
Application configuration via environment variables.
Uses pydantic-settings for validation and .env file support.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Service configuration loaded from environment variables."""

    # Database
    database_url: str = "postgresql://memory:memory@postgres:5432/memorydb"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # Auth
    memory_auth_token: str = ""

    # Logging
    log_level: str = "INFO"

    model_config = {
        "env_file": ".env",
        "extra": "ignore",
    }


settings = Settings()
