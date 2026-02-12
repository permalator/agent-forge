"""Alembic environment configuration."""

from agent_forge.core.config import get_settings
from agent_forge.models import async_engine, Base

settings = get_settings()

# Use sync database for migrations
import sqlalchemy


def get_sync_db():
    """Get sync database for migrations."""
    sync_engine = sqlalchemy.create_engine(
        settings.database_url,
    pool_pre_ping=True,
    )
    from sqlalchemy.orm import sessionmaker

    SessionLocal = sessionmaker(bind=sync_engine)
    return SessionLocal()


def get_async_db():
    """Get async database for application."""
    from agent_forge.models import async_session

    return async_session()


# Import models so they're registered with Base
from agent_forge.models import Agent

# Update metadata
target_metadata = Base.metadata
