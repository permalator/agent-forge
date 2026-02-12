"""Base provider interface for AgentForge."""

from abc import ABC, abstractmethod
from typing import AsyncGenerator

from pydantic import BaseModel


class Message(BaseModel):
    """Chat message."""

    role: str
    content: str


class ProviderResponse(BaseModel):
    """Provider response."""

    content: str
    model: str
    tokens_used: int | None = None
    finish_reason: str | None = None


class BaseProvider(ABC):
    """Base class for AI providers."""

    def __init__(self, model: str, **kwargs):
        """Initialize provider."""
        self.model = model
        self.temperature = kwargs.get("temperature", 0.7)
        self.max_tokens = kwargs.get("max_tokens", 2000)

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs,
    ) -> ProviderResponse:
        """Generate completion from prompt."""

    @abstractmethod
    async def chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs,
    ) -> ProviderResponse:
        """Generate chat completion."""

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Stream chat completion."""

    def validate_config(self) -> bool:
        """Validate provider configuration."""
        return True
