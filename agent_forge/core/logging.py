"""Structured logging configuration for AgentForge."""

import logging
import sys
from contextlib import contextmanager
from pathlib import Path

from agent_forge.core.config import get_settings

settings = get_settings()


class ContextFilter(logging.Filter):
    """Filter to add context to log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Add context to log record."""
        context = getattr(record, "context", {})
        for key, value in context.items():
            setattr(record, key, value)
        return True


def setup_logging() -> None:
    """Set up structured logging for the application."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO if not settings.debug else logging.DEBUG,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "agent_forge.log"),
        ],
    )

    logger = logging.getLogger()
    logger.addFilter(ContextFilter())


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance."""
    return logging.getLogger(name)


@contextmanager
def log_context(**kwargs):
    """Context manager for adding logging context.

    Usage:
        with log_context(request_id="abc-123", agent_id=456):
            logger.info("Processing request")
    """
    logger = logging.getLogger()

    context = {}

    class ContextAdapter(logging.LoggerAdapter):
        def process(self, msg, kwargs):
            kwargs["extra"] = kwargs.get("extra", {})
            kwargs["extra"]["context"] = {**context, **kwargs.get("extra", {}).get("context", {})}
            return msg, kwargs

    adapter = ContextAdapter(logger)

    for key, value in kwargs.items():
        context[key] = value

    try:
        yield adapter
    finally:
        # Clean up context
        context.clear()


logger = get_logger(__name__)
