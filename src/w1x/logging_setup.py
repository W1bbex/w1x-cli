"""Centralized logging setup for W1x CLI."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from . import config

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(*, debug: bool = False) -> logging.Logger:
    """Initialize rotating file logging inside the data directory."""
    logger = logging.getLogger("w1x")
    logger.setLevel(logging.DEBUG)

    # Close and clear existing handlers
    for existing_handler in list(logger.handlers):
        try:
            existing_handler.close()
        except (OSError, ValueError):
            pass
    logger.handlers.clear()

    debug_enabled = debug or config.is_debug_env_enabled()
    # Log directory inside DATA_DIR
    logs_dir = config.DATA_DIR / "logs"
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = logs_dir / "w1x.log"
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG if debug_enabled else logging.INFO)
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(file_handler)
    except Exception:
        # Fall back to NullHandler if file access is unavailable
        logger.addHandler(logging.NullHandler())

    # Attach console handler when debug mode is enabled
    if debug_enabled:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(console_handler)

    return logger
