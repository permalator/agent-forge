"""Configuration schema definitions."""

from pydantic import BaseModel, Field


class ConfigCreate(BaseModel):
    """Schema for creating agent config."""

    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = Field(None, max_length=500)
    system_prompt: str | None = Field(None, max_length=5000)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=2000, ge=1, le=32000)
    retry_config: dict | None = None


class ConfigResponse(BaseModel):
    """Schema for config response."""

    config_id: int
    name: str
    description: str | None
    system_prompt: str | None
    temperature: float
    max_tokens: int
    retry_config: dict | None = None
    created_at: str


def get_settings():
    """Import settings from core.config to avoid circular import."""
    from agent_forge.core.config import Settings
    from functools import lru_cache

    @lru_cache
    def _get_settings() -> Settings:
        from agent_forge.core.config import Settings as _Settings
        return _Settings()

    return _get_settings()
