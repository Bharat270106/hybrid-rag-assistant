import os
from functools import lru_cache

from pydantic import Field, field_validator, model_validator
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
    fastembed_cache_path: str | None = None

    llm_provider: str = "auto"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    gemini_api_key: str | None = None

    local_repos_root: str = "/repos"
    max_upload_bytes: int = Field(default=52_428_800, gt=0)
    max_upload_files: int = Field(default=2000, gt=0)

    is_vercel: bool = Field(default_factory=lambda: os.getenv("VERCEL") == "1")
    admin_api_key: str | None = None
    disable_local_ingestion: bool = False
    run_jobs_inline: bool = False
    cors_allowed_origins: str | None = None

    @field_validator(
        "embedding_base_url",
        "embedding_api_key",
        "fastembed_cache_path",
        "llm_model",
        "llm_base_url",
        "llm_api_key",
        "gemini_api_key",
        "admin_api_key",
        "cors_allowed_origins",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @model_validator(mode="after")
    def _apply_vercel_defaults(self) -> "Settings":
        if self.is_vercel:
            if "disable_local_ingestion" not in self.model_fields_set:
                self.disable_local_ingestion = True
            if "run_jobs_inline" not in self.model_fields_set:
                self.run_jobs_inline = True
            if "fastembed_cache_path" not in self.model_fields_set and self.fastembed_cache_path is None:
                self.fastembed_cache_path = "/tmp/fastembed_cache"
            if "max_upload_bytes" not in self.model_fields_set:
                self.max_upload_bytes = min(self.max_upload_bytes, 4_000_000)
        return self

    def get_cors_origins(self) -> list[str]:
        """Return configured non-wildcard CORS origins."""
        if not self.cors_allowed_origins:
            return []
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_allowed_origins.split(",")
            if origin.strip() and origin.strip() != "*"
        ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
