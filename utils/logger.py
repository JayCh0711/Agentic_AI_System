"""
Custom logging setup with rich formatting for AgentBanker.
Fixed for Windows cp1252 encoding issue.
"""

import logging
import sys
from pathlib import Path
from rich.logging import RichHandler
from rich.console import Console

from config.settings import settings

# Force UTF-8 for stdout on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

console = Console()

# Create logs directory
LOG_DIR = settings.project_root / "logs"
LOG_DIR.mkdir(exist_ok=True)


class SafeFileHandler(logging.FileHandler):
    """File handler that safely handles Unicode characters on Windows."""

    def emit(self, record):
        try:
            msg = self.format(record)
            # Replace emojis/unicode with ASCII equivalents
            safe_msg = msg.encode("ascii", errors="replace").decode("ascii")
            stream = self.stream
            stream.write(safe_msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)


def get_logger(name: str) -> logging.Logger:
    """
    Creates and returns a configured logger instance.

    Args:
        name: Logger name (typically __name__ of the calling module)

    Returns:
        Configured logging.Logger instance
    """
    logger = logging.getLogger(name)

    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    # Rich console handler (pretty terminal output)
    rich_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=True,
        markup=True,
        rich_tracebacks=True,
    )
    rich_handler.setLevel(logging.DEBUG if settings.debug else logging.INFO)
    rich_format = logging.Formatter("%(message)s")
    rich_handler.setFormatter(rich_format)

    # File handler — uses SafeFileHandler to avoid Unicode errors on Windows
    file_handler = SafeFileHandler(
        LOG_DIR / "agentbanker.log",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        "%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_format)

    logger.addHandler(rich_handler)
    logger.addHandler(file_handler)

    return logger


# Pre-built loggers for common modules
def get_agent_logger(agent_name: str) -> logging.Logger:
    """Get logger specifically for agents."""
    return get_logger(f"agent.{agent_name}")


def get_tool_logger(tool_name: str) -> logging.Logger:
    """Get logger specifically for tools."""
    return get_logger(f"tool.{tool_name}")


def get_db_logger() -> logging.Logger:
    """Get logger for database operations."""
    return get_logger("database")