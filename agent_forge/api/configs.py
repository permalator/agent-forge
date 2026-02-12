"""Config API endpoints."""

from typing import Any
from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from agent_forge.models import get_db, async_session_factory
from agent_forge.schemas import ConfigCreate, ConfigResponse
from agent_forge.core.logging import get_logger, log_context
from agent_forge.core.errors import NotFoundError, ValidationError

router = APIRouter()
logger = get_logger(__name__)


# In-memory config storage (can be replaced with database model)
_configs: dict[int, dict[str, Any]] = {}
_config_id_counter = 0


async def _get_next_config_id() -> int:
    """Get next config ID."""
    global _config_id_counter
    _config_id_counter += 1
    return _config_id_counter


@router.post("", response_model=ConfigResponse, status_code=status.HTTP_201_CREATED)
async def create_config(data: ConfigCreate) -> ConfigResponse:
    """Create a new agent config template."""
    with log_context(action="create_config"):
        try:
            config_id = await _get_next_config_id()

            from datetime import datetime

            config = {
                "config_id": config_id,
                "name": data.name,
                "description": data.description,
                "system_prompt": data.system_prompt,
                "temperature": data.temperature,
                "max_tokens": data.max_tokens,
                "retry_config": data.retry_config,
                "created_at": datetime.utcnow().isoformat(),
            }

            _configs[config_id] = config

            logger.info(f"Created config: {config['name']} (ID: {config_id})")

            return ConfigResponse(**config)

        except Exception as e:
            logger.error(f"Failed to create config: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to create config: {str(e)}",
            )


@router.get("", response_model=list[ConfigResponse])
async def list_configs(skip: int = 0, limit: int = 100) -> list[ConfigResponse]:
    """List all config templates."""
    with log_context(action="list_configs"):
        try:
            configs_list = list(_configs.values())
            configs_list.sort(key=lambda x: x["config_id"], reverse=True)

            paginated = configs_list[skip : skip + min(limit, 1000)]

            return [ConfigResponse(**config) for config in paginated]

        except Exception as e:
            logger.error(f"Failed to list configs: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to list configs: {str(e)}",
            )


@router.get("/{config_id}", response_model=ConfigResponse)
async def get_config(config_id: int) -> ConfigResponse:
    """Get config by ID."""
    with log_context(action="get_config", config_id=config_id):
        try:
            config = _configs.get(config_id)

            if not config:
                raise NotFoundError(f"Config {config_id} not found")

            return ConfigResponse(**config)

        except NotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to get config {config_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to get config: {str(e)}",
            )


@router.put("/{config_id}", response_model=ConfigResponse)
async def update_config(config_id: int, data: ConfigCreate) -> ConfigResponse:
    """Update config template."""
    with log_context(action="update_config", config_id=config_id):
        try:
            config = _configs.get(config_id)

            if not config:
                raise NotFoundError(f"Config {config_id} not found")

            # Update fields
            config["name"] = data.name
            config["description"] = data.description
            config["system_prompt"] = data.system_prompt
            config["temperature"] = data.temperature
            config["max_tokens"] = data.max_tokens
            config["retry_config"] = data.retry_config

            logger.info(f"Updated config: {config['name']} (ID: {config_id})")

            return ConfigResponse(**config)

        except NotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to update config {config_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to update config: {str(e)}",
            )


@router.delete("/{config_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_config(config_id: int) -> None:
    """Delete config template."""
    with log_context(action="delete_config", config_id=config_id):
        try:
            config = _configs.get(config_id)

            if not config:
                raise NotFoundError(f"Config {config_id} not found")

            del _configs[config_id]

            logger.info(f"Deleted config: {config['name']} (ID: {config_id})")

        except NotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to delete config {config_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to delete config: {str(e)}",
            )
