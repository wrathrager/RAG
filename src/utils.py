"""Shared utilities for logging and error handling."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


def setup_logger(name: str) -> logging.Logger:
    """Create/reuse a configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(name)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def safe_execute(func: Callable[..., T]) -> Callable[..., T]:
    """Decorator to standardize exception logging while preserving stack traces."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        try:
            return func(*args, **kwargs)
        except Exception:
            logger = setup_logger(func.__module__)
            logger.exception("Execution failed in %s", func.__name__)
            raise

    return wrapper
