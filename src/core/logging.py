"""
Centralized logging configuration for the entire application.
Uses Python's standard logging with structured formatting.
"""

import logging
import sys
from typing import Optional

from src.config.config import get_settings


class LoggerFactory:
    """
    Factory class to create and configure loggers consistently
    across the entire application.
    """

    _initialized: bool = False

    @classmethod
    def setup(cls) -> None:
        """Configure root logger once at application startup."""
        if cls._initialized:
            return

        settings = get_settings()
        log_level = getattr(logging, settings.logging.level.upper(), logging.INFO)

        # ── Formatter ──────────────────────────────────────────
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # ── Console Handler ────────────────────────────────────
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(log_level)

        # ── Root Logger ────────────────────────────────────────
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)
        root_logger.addHandler(console_handler)

        # Suppress noisy third-party loggers
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("openai").setLevel(logging.WARNING)

        cls._initialized = True

    @staticmethod
    def get_logger(name: Optional[str] = None) -> logging.Logger:
        """
        Returns a named logger. Call LoggerFactory.setup() first.

        Args:
            name: Logger name, typically __name__ of the calling module.

        Returns:
            Configured Logger instance.
        """
        return logging.getLogger(name or "app")