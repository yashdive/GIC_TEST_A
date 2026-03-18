"""Consistent logging setup."""

from __future__ import annotations

import logging

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

# Keep track of configured loggers to avoid duplicate handlers
_CONFIGURED_LOGGERS = set()


def configure_logging(level: str = "INFO") -> None:
    """Setup root logger with a single handler."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()

    # Remove any existing handlers to avoid duplication
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    handler = logging.StreamHandler()
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)
    handler.setFormatter(formatter)

    root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)


def get_logger(name: str) -> logging.Logger:
    """Get a logger for the given module name."""
    logger = logging.getLogger(name)

    if name not in _CONFIGURED_LOGGERS:
        logger.propagate = True
        _CONFIGURED_LOGGERS.add(name)

    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)

    return logger
