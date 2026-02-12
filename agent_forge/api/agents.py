"""Agent API endpoints."""

from typing import Any
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agent_forge.models import get_db, LangChainAgent as AgentModel
from agent_forge.schemas import AgentCreate, AgentResponse, ChatRequest, ChatResponse
from agent_forge.agents import AgentFactory
from agent_forge.core.logging import get_logger, log_context
from agent_forge.core.errors import NotFoundError, ValidationError

router = APIRouter()
logger = get_logger(__name__)


@router.post("", response_model=AgentResponse, status_code=status.HTTP_201_CREATED)
async def create_agent(
    data: AgentCreate,
    db: AsyncSession = Depends(get_db),
) -> AgentResponse:
    """Create a new agent."""
    with log_context(action="create_agent"):
        try:
            # Check if agent with name exists
            result = await db.execute(
                select(AgentModel).where(AgentModel.name == data.name)
            )
            existing = result.scalar_one_or_none()

            if existing:
                raise ValidationError(f"Agent with name '{data.name}' already exists")

            # Create new agent
            agent = AgentModel(
                name=data.name,
                description=data.description,
                provider=data.provider,
                model=data.model,
                system_prompt=data.system_prompt,
                temperature=data.temperature,
                max_tokens=data.max_tokens,
                config=data.config,
            )

            db.add(agent)
            await db.commit()
            await db.refresh(agent)

            logger.info(f"Created agent: {agent.name} (ID: {agent.id})")

            return AgentResponse(
                agent_id=agent.id,
                name=agent.name,
                description=agent.description,
                provider=agent.provider,
                model=agent.model,
                system_prompt=agent.system_prompt,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                total_interactions=agent.total_interactions,
                memory_size=agent.memory_size,
                created_at=agent.created_at.isoformat(),
                updated_at=agent.updated_at.isoformat(),
            )

        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Failed to create agent: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to create agent: {str(e)}",
            )


@router.get("", response_model=list[AgentResponse])
async def list_agents(
    skip: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(get_db),
) -> list[AgentResponse]:
    """List all agents."""
    with log_context(action="list_agents"):
        try:
            result = await db.execute(
                select(AgentModel)
                .order_by(AgentModel.created_at.desc())
                .offset(skip)
                .limit(min(limit, 1000))
            )
            agents = result.scalars().all()

            return [
                AgentResponse(
                    agent_id=agent.id,
                    name=agent.name,
                    description=agent.description,
                    provider=agent.provider,
                    model=agent.model,
                    system_prompt=agent.system_prompt,
                    temperature=agent.temperature,
                    max_tokens=agent.max_tokens,
                    total_interactions=agent.total_interactions,
                    memory_size=agent.memory_size,
                    created_at=agent.created_at.isoformat(),
                    updated_at=agent.updated_at.isoformat(),
                )
                for agent in agents
            ]

        except Exception as e:
            logger.error(f"Failed to list agents: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to list agents: {str(e)}",
            )


@router.get("/{agent_id}", response_model=AgentResponse)
async def get_agent(
    agent_id: int,
    db: AsyncSession = Depends(get_db),
) -> AgentResponse:
    """Get agent by ID."""
    with log_context(action="get_agent", agent_id=agent_id):
        try:
            result = await db.execute(
                select(AgentModel).where(AgentModel.id == agent_id)
            )
            agent = result.scalar_one_or_none()

            if not agent:
                raise NotFoundError(f"Agent {agent_id} not found")

            return AgentResponse(
                agent_id=agent.id,
                name=agent.name,
                description=agent.description,
                provider=agent.provider,
                model=agent.model,
                system_prompt=agent.system_prompt,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                total_interactions=agent.total_interactions,
                memory_size=agent.memory_size,
                created_at=agent.created_at.isoformat(),
                updated_at=agent.updated_at.isoformat(),
            )

        except NotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to get agent {agent_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to get agent: {str(e)}",
            )


@router.put("/{agent_id}", response_model=AgentResponse)
async def update_agent(
    agent_id: int,
    data: AgentCreate,
    db: AsyncSession = Depends(get_db),
) -> AgentResponse:
    """Update agent."""
    with log_context(action="update_agent", agent_id=agent_id):
        try:
            result = await db.execute(
                select(AgentModel).where(AgentModel.id == agent_id)
            )
            agent = result.scalar_one_or_none()

            if not agent:
                raise NotFoundError(f"Agent {agent_id} not found")

            # Update fields
            agent.name = data.name
            agent.description = data.description
            agent.provider = data.provider
            agent.model = data.model
            agent.system_prompt = data.system_prompt
            agent.temperature = data.temperature
            agent.max_tokens = data.max_tokens
            agent.config = data.config

            await db.commit()
            await db.refresh(agent)

            logger.info(f"Updated agent: {agent.name} (ID: {agent.id})")

            return AgentResponse(
                agent_id=agent.id,
                name=agent.name,
                description=agent.description,
                provider=agent.provider,
                model=agent.model,
                system_prompt=agent.system_prompt,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                total_interactions=agent.total_interactions,
                memory_size=agent.memory_size,
                created_at=agent.created_at.isoformat(),
                updated_at=agent.updated_at.isoformat(),
            )

        except NotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to update agent {agent_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to update agent: {str(e)}",
            )


@router.delete("/{agent_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_agent(
    agent_id: int,
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete agent."""
    with log_context(action="delete_agent", agent_id=agent_id):
        try:
            result = await db.execute(
                select(AgentModel).where(AgentModel.id == agent_id)
            )
            agent = result.scalar_one_or_none()

            if not agent:
                raise NotFoundError(f"Agent {agent_id} not found")

            await db.delete(agent)
            await db.commit()

            logger.info(f"Deleted agent: {agent.name} (ID: {agent.id})")

        except NotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to delete agent {agent_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to delete agent: {str(e)}",
            )


@router.post("/{agent_id}/chat", response_model=ChatResponse)
async def chat_with_agent(
    agent_id: int,
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    """Chat with an agent."""
    with log_context(action="chat", agent_id=agent_id):
        try:
            # Get agent from database
            result = await db.execute(
                select(AgentModel).where(AgentModel.id == agent_id)
            )
            agent_model = result.scalar_one_or_none()

            if not agent_model:
                raise NotFoundError(f"Agent {agent_id} not found")

            # Create agent instance
            agent = AgentFactory.create_agent(
                name=agent_model.name,
                provider=agent_model.provider,
                model=agent_model.model,
                system_prompt=agent_model.system_prompt,
                temperature=agent_model.temperature,
                max_tokens=agent_model.max_tokens,
                config=agent_model.config,
            )
            agent.agent_id = agent_model.id

            # Chat with agent
            response = await agent.chat(
                message=request.message,
                context=request.context,
            )

            # Update interaction count
            agent_model.total_interactions += 1
            await db.commit()

            return ChatResponse(
                response=response["response"],
                agent_id=agent_id,
                interaction_id=response["interaction_id"],
            )

        except NotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to chat with agent {agent_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to chat with agent: {str(e)}",
            )
