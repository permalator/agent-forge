"""Custom exceptions for AgentForge."""

from typing import Any

from fastapi import HTTPException, status


class AgentForgeError(Exception):
    """Base exception for AgentForge."""

    def __init__(
        self,
        message: str,
        code: str = "AGENT_FORGE_ERROR",
        details: dict[str, Any] | None = None,
    ):
        self.message = message
        self.code = code
        self.details = details or {}
        super().__init__(message)


class AgentConfigError(AgentForgeError):
    """Agent configuration error."""

    def __init__(self, message: str, field: str | None = None, details: dict[str, Any] | None = None):
        details = details or {}
        if field:
            details["field"] = field
        super().__init__(message, "AGENT_CONFIG_ERROR", details)


class ProviderError(AgentForgeError):
    """AI provider error."""

    def __init__(self, message: str, provider: str, details: dict[str, Any] | None = None):
        details = details or {}
        details["provider"] = provider
        super().__init__(message, "PROVIDER_ERROR", details)


class ValidationError(AgentForgeError):
    """Input validation error."""

    def __init__(self, message: str, field: str | None = None, details: dict[str, Any] | None = None):
        details = details or {}
        if field:
            details["field"] = field
        super().__init__(message, "VALIDATION_ERROR", details)


class NotFoundError(AgentForgeError):
    """Resource not found error."""

    def __init__(self, resource: str, resource_id: int | str):
        super().__init__(
            f"{resource.capitalize()} not found",
            "NOT_FOUND",
            {"resource": resource, "id": str(resource_id)},
        )


class ConflictError(AgentForgeError):
    """Resource conflict error."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "CONFLICT", details)


def error_response(error: AgentForgeError, status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR):
    """Create standardized error response."""
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": error.code,
                "message": error.message,
                "details": error.details,
            }
        },
    )
