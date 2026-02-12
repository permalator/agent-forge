"""AgentForge API schemas."""

from typing import Any
from pydantic import BaseModel, Field


class AgentCreate(BaseModel):
    """Schema for creating a LangChain agent."""

    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = Field(None, max_length=500)
    provider: str = Field(..., pattern="^(openai|anthropic|bedrock|foundry)$")
    model: str = Field(..., min_length=1, max_length=100)
    system_prompt: str | None = Field(None, max_length=5000)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=2000, ge=1, le=32000)
    config: dict[str, Any] | None = None


class AgentResponse(BaseModel):
    """Schema for agent response."""

    agent_id: int
    name: str
    description: str | None
    provider: str
    model: str
    system_prompt: str | None
    temperature: float
    max_tokens: int
    total_interactions: int
    memory_size: int
    created_at: str
    updated_at: str


class ChatRequest(BaseModel):
    """Schema for chat request."""

    message: str = Field(..., min_length=1, max_length=5000)
    context: dict[str, Any] | None = None
    agent_id: int | None = None


class ChatResponse(BaseModel):
    """Schema for chat response."""

    response: str
    agent_id: int
    interaction_id: str


class ConfigCreate(BaseModel):
    """Schema for creating agent config."""

    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = None
    system_prompt: str | None = Field(None, max_length=5000)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=2000, ge=1, le=32000)
    retry_config: dict[str, Any] | None = None


class ConfigResponse(BaseModel):
    """Schema for config response."""

    config_id: int
    name: str
    description: str | None
    system_prompt: str | None
    temperature: float
    max_tokens: int
    retry_config: dict[str, Any] | None = None
    created_at: str
