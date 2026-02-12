"""OpenAI provider implementation."""

import asyncio
from typing import AsyncGenerator
from tenacity import retry, stop_after_attempt, wait_exponential

from agent_forge.providers.base import BaseProvider, Message, ProviderResponse


class OpenAIProvider(BaseProvider):
    """OpenAI provider implementation."""

    def __init__(self, model: str = "gpt-4o-mini", **kwargs):
        """Initialize OpenAI provider."""
        super().__init__(model, **kwargs)
        self._client = None

    def _get_client(self):
        """Lazy load OpenAI client."""
        if self._client is None:
            try:
                import openai
                from agent_forge.core.config import get_settings

                settings = get_settings()
                self._client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
            except ImportError:
                raise ImportError("OpenAI package is required. Install with: pip install openai")
            except Exception as e:
                raise RuntimeError(f"Failed to initialize OpenAI client: {e}")
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs,
    ) -> ProviderResponse:
        """Generate completion from prompt."""
        client = self._get_client()

        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )

            return ProviderResponse(
                content=response.choices[0].message.content,
                model=response.model,
                tokens_used=response.usage.total_tokens if response.usage else None,
                finish_reason=response.choices[0].finish_reason,
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI generation failed: {e}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs,
    ) -> ProviderResponse:
        """Generate chat completion."""
        client = self._get_client()

        openai_messages = [
            {"role": m.role, "content": m.content} for m in messages
        ]

        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=openai_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )

            return ProviderResponse(
                content=response.choices[0].message.content,
                model=response.model,
                tokens_used=response.usage.total_tokens if response.usage else None,
                finish_reason=response.choices[0].finish_reason,
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI chat failed: {e}")

    async def stream_chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Stream chat completion."""
        client = self._get_client()

        openai_messages = [
            {"role": m.role, "content": m.content} for m in messages
        ]

        try:
            stream = await client.chat.completions.create(
                model=self.model,
                messages=openai_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                **kwargs,
            )

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"OpenAI stream failed: {e}")
