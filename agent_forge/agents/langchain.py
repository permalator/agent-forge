"""LangChain agent implementation."""

import uuid
from typing import Any

from agent_forge.providers.base import BaseProvider, Message
from agent_forge.core.logging import get_logger

logger = get_logger(__name__)


class LangChainAgent:
    """LangChain-style agent with memory."""

    def __init__(
        self,
        agent_id: int,
        name: str,
        provider_name: str,
        model: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        config: dict | None = None,
    ):
        """Initialize LangChain agent.

        Args:
            agent_id: Agent database ID
            name: Agent name
            provider_name: AI provider (openai, anthropic, bedrock, foundry)
            model: Model identifier
            system_prompt: System prompt for agent
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            config: Additional configuration
        """
        self.agent_id = agent_id
        self.name = name
        self.provider_name = provider_name
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.config = config or {}

        # In-memory message history
        self._memory: list[Message] = []
        self._interactions: dict[str, dict] = {}

        # Provider (set later)
        self._provider: BaseProvider | None = None

    @property
    def provider(self) -> BaseProvider:
        """Get or create provider instance."""
        if self._provider is None:
            from agent_forge.providers.factory import get_provider

            self._provider = get_provider(
                provider=self.provider_name,  # type: ignore
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        return self._provider

    @property
    def memory_size(self) -> int:
        """Get current memory size."""
        return len(self._memory)

    @property
    def total_interactions(self) -> int:
        """Get total interaction count."""
        return len(self._interactions)

    def add_to_memory(self, role: str, content: str) -> None:
        """Add message to agent memory.

        Args:
            role: Message role (system, user, assistant)
            content: Message content
        """
        self._memory.append(Message(role=role, content=content))
        logger.debug(f"Added {role} message to memory for agent {self.name}")

    def clear_memory(self) -> None:
        """Clear agent memory."""
        self._memory.clear()
        logger.debug(f"Cleared memory for agent {self.name}")

    def get_memory(self, max_messages: int | None = None) -> list[Message]:
        """Get messages from memory.

        Args:
            max_messages: Maximum number of messages to return (most recent)

        Returns:
            List of messages
        """
        if max_messages is None:
            return self._memory.copy()
        return self._memory[-max_messages:]

    async def chat(
        self,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Chat with the agent.

        Args:
            message: User message
            context: Optional context dict

        Returns:
            Response dict with response, interaction_id, etc.
        """
        interaction_id = str(uuid.uuid4())

        # Add user message to memory
        self.add_to_memory("user", message)

        # Build message list
        messages: list[Message] = []

        # Add system prompt if exists
        if self.system_prompt:
            messages.append(Message(role="system", content=self.system_prompt))

        # Add memory (with context limit)
        max_context = self.config.get("max_context_length", 50)
        messages.extend(self.get_memory(max_messages=max_context))

        try:
            # Generate response
            response = await self.provider.chat(
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # Add assistant response to memory
            self.add_to_memory("assistant", response.content)

            # Store interaction
            self._interactions[interaction_id] = {
                "user_message": message,
                "response": response.content,
                "tokens_used": response.tokens_used,
                "model": response.model,
                "context": context,
            }

            return {
                "response": response.content,
                "interaction_id": interaction_id,
                "agent_id": self.agent_id,
                "tokens_used": response.tokens_used,
            }

        except Exception as e:
            logger.error(f"Agent {self.name} chat failed: {e}")
            raise

    async def generate(self, prompt: str) -> str:
        """Generate completion from prompt.

        Args:
            prompt: Input prompt

        Returns:
            Generated text
        """
        try:
            response = await self.provider.generate(
                prompt=prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.content
        except Exception as e:
            logger.error(f"Agent {self.name} generate failed: {e}")
            raise

    def get_interaction(self, interaction_id: str) -> dict | None:
        """Get interaction by ID.

        Args:
            interaction_id: Interaction UUID

        Returns:
            Interaction dict or None
        """
        return self._interactions.get(interaction_id)

    def get_all_interactions(self) -> dict[str, dict]:
        """Get all interactions.

        Returns:
            Dict of all interactions
        """
        return self._interactions.copy()

    def to_dict(self) -> dict[str, Any]:
        """Convert agent to dict.

        Returns:
            Agent dict
        """
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "provider": self.provider_name,
            "model": self.model,
            "system_prompt": self.system_prompt,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "total_interactions": self.total_interactions,
            "memory_size": self.memory_size,
        }
