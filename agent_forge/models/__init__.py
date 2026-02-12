"""Database models for AgentForge."""

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import declarative_base

from agent_forge.core.config import get_settings
from agent_forge.models.agent import LangChainAgent, Base

settings = get_settings()

# Create async engine
async_engine = create_async_engine(
    settings.database_url.replace("postgresql://", "postgresql+asyncpg://"),
    echo=settings.debug,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
)

# Create async session factory
async_session_factory = async_sessionmaker(
    async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

Base = declarative_base()


async def get_db() -> AsyncSession:
    """Async database session dependency."""
    async with async_session_factory() as session:
        try:
            yield session
        finally:
            await session.close()


__all__ = ["Base", "async_engine", "async_session_factory", "async_session", "get_db"]

# Alias for convenience
async_session = async_session_factory
