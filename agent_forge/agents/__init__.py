"""Agent factory and LangChain agent."""

from agent_forge.agents.langchain import LangChainAgent


class AgentFactory:
    """Factory for creating LangChain agents."""

    @staticmethod
    def create_agent(
        name: str,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        config: dict | None = None,
    ) -> LangChainAgent:
        """Create a new LangChain agent.

        Args:
            name: Agent name
            provider: AI provider (openai, anthropic, bedrock, foundry)
            model: Model identifier
            system_prompt: System prompt for the agent
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            config: Additional configuration

        Returns:
            LangChainAgent instance
        """
        return LangChainAgent(
            agent_id=0,  # Will be set when saved to database
            name=name,
            provider_name=provider,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            config=config or {},
        )
