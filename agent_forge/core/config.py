"""Configuration settings for AgentForge."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "AgentForge"
    app_version: str = "0.1.0"
    debug: bool = False

    # API
    api_prefix: str = "/api/v1"
    host: str = "0.0.0.0"
    port: int = 8001

    # Database
    database_url: str = Field(
        default="postgresql://user:password@localhost:5432/agent_forge"
    )

    # Redis (optional, for caching agent configs)
    redis_url: str = Field(default="redis://localhost:6379/0")

    # Security
    secret_key: str = Field(default="change-me-in-production")
    jwt_expire_minutes: int = 60 * 24 * 7  # 7 days

    # AI Providers
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_region: str = "us-east-1"
    foundry_api_key: str | None = None
    foundry_base_url: str | None = None

    # Agent Configuration
    max_memory_size: int = 1000  # Max agent memory entries
    max_context_length: int = 10000  # Max context tokens
    default_temperature: float = 0.7
    default_max_tokens: int = 2000


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
