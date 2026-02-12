"""Test fixtures for AgentForge."""

import pytest
from typing import AsyncGenerator
from fastapi import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_all, delete_all

from agent_forge.main import app
from agent_forge.models import get_db


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None, None]:
    """Create a fresh database session for testing."""
    from agent_forge.models import async_session_factory

    async with async_session_factory() as session:
        yield session
        # Clean up database after test
        yield
        try:
            # Create all tables
            await session.execute(create_all())
        finally:
            await session.close()


@pytest.fixture
async def async_client() -> AsyncClient:
    """Create async HTTP client for testing."""
    from fastapi.testclient import TestClient

    base_url = "http://localhost:8001"
    async with AsyncClient(base_url=base_url) as client:
        yield client


@pytest.fixture
async def test_agent_id() -> int:
    """Test agent ID for testing."""
    return 1


@pytest.fixture
async def test_provider() -> str:
    """Test provider name for testing."""
    return "openai"
