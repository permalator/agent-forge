"""AWS Bedrock provider implementation."""

import json
from typing import AsyncGenerator
from tenacity import retry, stop_after_attempt, wait_exponential

from agent_forge.providers.base import BaseProvider, Message, ProviderResponse


class AWSBedrockProvider(BaseProvider):
    """AWS Bedrock provider implementation."""

    def __init__(self, model: str = "anthropic.claude-3-5-sonnet-20241022-v2:0", **kwargs):
        """Initialize AWS Bedrock provider."""
        super().__init__(model, **kwargs)
        self._client = None

    def _get_client(self):
        """Lazy load Bedrock client."""
        if self._client is None:
            try:
                import boto3
                from agent_forge.core.config import get_settings

                settings = get_settings()
                self._client = boto3.client(
                    "bedrock-runtime",
                    region_name=settings.aws_region,
                    aws_access_key_id=settings.aws_access_key_id,
                    aws_secret_access_key=settings.aws_secret_access_key,
                )
            except ImportError:
                raise ImportError("boto3 package is required. Install with: pip install boto3")
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Bedrock client: {e}")
        return self._client

    def _parse_model_id(self, model: str) -> tuple[str, str]:
        """Parse model ID to get provider and model."""
        if "anthropic" in model.lower():
            return "anthropic", model
        elif "amazon" in model.lower() or "titan" in model.lower():
            return "amazon", model
        elif "meta" in model.lower() or "llama" in model.lower():
            return "meta", model
        else:
            return "anthropic", model  # Default to Anthropic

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
        import asyncio

        client = self._get_client()
        provider, model = self._parse_model_id(self.model)

        if provider == "anthropic":
            request_body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            })
        else:
            # Amazon Titan format
            request_body = json.dumps({
                "inputText": prompt,
                "textGenerationConfig": {
                    "maxTokenCount": max_tokens,
                    "temperature": temperature,
                },
            })

        try:
            response = await asyncio.to_thread(
                client.invoke_model,
                modelId=model,
                body=request_body,
            )

            response_body = json.loads(response["body"].read())

            if provider == "anthropic":
                content = response_body.get("content", [{}])[0].get("text", "")
                tokens = response_body.get("usage", {})
                return ProviderResponse(
                    content=content,
                    model=model,
                    tokens_used=tokens.get("input_tokens", 0) + tokens.get("output_tokens", 0),
                )
            else:
                content = response_body.get("results", [{}])[0].get("outputText", "")
                return ProviderResponse(
                    content=content,
                    model=model,
                    tokens_used=None,
                )
        except Exception as e:
            raise RuntimeError(f"Bedrock generation failed: {e}")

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
        import asyncio

        client = self._get_client()
        provider, model = self._parse_model_id(self.model)

        anthropic_messages = []
        system_prompt = None

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                anthropic_messages.append({"role": msg.role, "content": msg.content})

        if provider == "anthropic":
            request_body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system_prompt,
                "messages": anthropic_messages,
            })
        else:
            # For non-Anthropic models, concatenate messages
            prompt = "\n".join([f"{m.role}: {m.content}" for m in messages])
            request_body = json.dumps({
                "inputText": prompt,
                "textGenerationConfig": {
                    "maxTokenCount": max_tokens,
                    "temperature": temperature,
                },
            })

        try:
            response = await asyncio.to_thread(
                client.invoke_model,
                modelId=model,
                body=request_body,
            )

            response_body = json.loads(response["body"].read())

            if provider == "anthropic":
                content = response_body.get("content", [{}])[0].get("text", "")
                tokens = response_body.get("usage", {})
                return ProviderResponse(
                    content=content,
                    model=model,
                    tokens_used=tokens.get("input_tokens", 0) + tokens.get("output_tokens", 0),
                )
            else:
                content = response_body.get("results", [{}])[0].get("outputText", "")
                return ProviderResponse(content=content, model=model, tokens_used=None)
        except Exception as e:
            raise RuntimeError(f"Bedrock chat failed: {e}")

    async def stream_chat(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Stream chat completion."""
        # Bedrock streaming requires more complex handling
        # For now, fall back to non-streaming
        response = await self.chat(messages, temperature, max_tokens, **kwargs)
        yield response.content
