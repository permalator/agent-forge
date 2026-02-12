"""Foundry provider implementation."""

import asyncio
from typing import AsyncGenerator
from tenacity import retry, stop_after_attempt, wait_exponential

from agent_forge.providers.base import BaseProvider, Message, ProviderResponse


class FoundryProvider(BaseProvider):
    """Foundry provider implementation.

    Foundry is a customizable platform for running LLMs.
    This provider uses the OpenAI-compatible API format.
    """

    def __init__(self, model: str = "llama-3-70b-instruct", **kwargs):
        """Initialize Foundry provider."""
        super().__init__(model, **kwargs)
        self._base_url = None
        self._api_key = None

    def _get_config(self):
        """Get Foundry configuration."""
        if self._base_url is None:
            from agent_forge.core.config import get_settings

            settings = get_settings()
            if not settings.foundry_base_url or not settings.foundry_api_key:
                raise ValueError("Foundry base URL and API key must be configured")
            self._base_url = settings.foundry_base_url
            self._api_key = settings.foundry_api_key
        return self._base_url, self._api_key

    async def _make_request(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        stream: bool = False,
    ) -> dict:
        """Make request to Foundry API."""
        import httpx

        base_url, api_key = self._get_config()

        url = f"{base_url.rstrip('/')}/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json() if not stream else response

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
        response = await self._make_request(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            choice = response["choices"][0]
            return ProviderResponse(
                content=choice["message"]["content"],
                model=response.get("model", self.model),
                tokens_used=response.get("usage", {}).get("total_tokens"),
                finish_reason=choice.get("finish_reason"),
            )
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Invalid Foundry response: {e}")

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
        foundry_messages = [
            {"role": m.role, "content": m.content} for m in messages
        ]

        response = await self._make_request(
            messages=foundry_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            choice = response["choices"][0]
            return ProviderResponse(
                content=choice["message"]["content"],
                model=response.get("model", self.model),
                tokens_used=response.get("usage", {}).get("total_tokens"),
                finish_reason=choice.get("finish_reason"),
            )
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Invalid Foundry response: {e}")

    async def stream_chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Stream chat completion."""
        import httpx

        base_url, api_key = self._get_config()

        url = f"{base_url.rstrip('/')}/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        foundry_messages = [
            {"role": m.role, "content": m.content} for m in messages
        ]

        payload = {
            "model": self.model,
            "messages": foundry_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break

                        try:
                            import json
                            chunk = json.loads(data)
                            if "choices" in chunk and chunk["choices"]:
                                delta = chunk["choices"][0].get("delta", {})
                                content = delta.get("content")
                                if content:
                                    yield content
                        except (json.JSONDecodeError, KeyError):
                            continue
