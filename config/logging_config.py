"""Logging configuration for ZETRO.

Sets up console output and a rotating file handler under the configured log
directory (`logs/zetro.log` by default).
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config.settings import VALID_LOG_LEVELS

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    log_level: str = "INFO",
    log_dir: Path | None = None,
    log_filename: str = "zetro.log",
) -> logging.Logger:
    """Configure root logging for ZETRO and return the application logger.

    Args:
        log_level: Logging level name (e.g. 'INFO', 'DEBUG').
        log_dir: Directory where log files should be written.
        log_filename: Name of the rotating log file.

    Returns:
        The configured `'zetro'` logger instance.
    """
    normalized_level = log_level.upper()
    if normalized_level not in VALID_LOG_LEVELS:
        normalized_level = "INFO"

    level_value = getattr(logging, normalized_level)
    formatter = logging.Formatter(fmt=DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)

    root_logger = logging.getLogger()
    root_logger.setLevel(level_value)

    # Clear existing handlers to avoid duplicate log lines on re-initialization.
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level_value)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_path = log_dir / log_filename
        file_handler = RotatingFileHandler(
            filename=file_path,
            maxBytes=2 * 1024 * 1024,  # 2 MB per file
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level_value)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return logging.getLogger("zetro")
