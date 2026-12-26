from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None

    llm_provider: str = "auto"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    gemini_api_key: str | None = None

    local_repos_root: str = "/repos"
    max_upload_bytes: int = Field(default=52_428_800, gt=0)
    max_upload_files: int = Field(default=2000, gt=0)

    @field_validator(
        "embedding_base_url",
        "embedding_api_key",
        "llm_model",
        "llm_base_url",
        "llm_api_key",
        "gemini_api_key",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
