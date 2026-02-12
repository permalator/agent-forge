"""Provider factory for AgentForge."""

from typing import Literal

from agent_forge.core.config import get_settings
from agent_forge.providers.anthropic import AnthropicProvider
from agent_forge.providers.aws_bedrock import AWSBedrockProvider
from agent_forge.providers.base import BaseProvider
from agent_forge.providers.foundry import FoundryProvider
from agent_forge.providers.openai import OpenAIProvider

# Provider registry
PROVIDER_MAP = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "bedrock": AWSBedrockProvider,
    "foundry": FoundryProvider,
}

ProviderType = Literal["openai", "anthropic", "bedrock", "foundry"]


class ProviderFactory:
    """Factory for creating AI provider instances."""

    @staticmethod
    def create(
        provider: ProviderType,
        model: str | None = None,
        **kwargs,
    ) -> BaseProvider:
        """Create a provider instance.

        Args:
            provider: Provider type name
            model: Model identifier (uses default if not specified)
            **kwargs: Additional provider configuration

        Returns:
            BaseProvider instance
        """
        settings = get_settings()

        if model is None:
            model = settings.default_model

        provider_class = PROVIDER_MAP.get(provider)
        if provider_class is None:
            raise ValueError(f"Unknown provider: {provider}. Available: {list(PROVIDER_MAP.keys())}")

        return provider_class(model=model, **kwargs)

    @staticmethod
    def create_from_agent_config(agent_config: dict) -> BaseProvider:
        """Create provider from agent configuration.

        Args:
            agent_config: Agent configuration dict with provider and model

        Returns:
            BaseProvider instance
        """
        provider = agent_config.get("provider", "openai")
        model = agent_config.get("model")
        temperature = agent_config.get("temperature")
        max_tokens = agent_config.get("max_tokens")

        instance = ProviderFactory.create(provider, model)

        if temperature is not None:
            instance.temperature = temperature
        if max_tokens is not None:
            instance.max_tokens = max_tokens

        return instance


def get_provider(
    provider: ProviderType | None = None,
    model: str | None = None,
    **kwargs,
) -> BaseProvider:
    """Convenience function to get a provider instance.

    Args:
        provider: Provider type name (uses default if not specified)
        model: Model identifier (uses default if not specified)
        **kwargs: Additional provider configuration

    Returns:
        BaseProvider instance
    """
    settings = get_settings()

    if provider is None:
        provider = settings.default_provider

    return ProviderFactory.create(provider, model, **kwargs)
