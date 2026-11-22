"""Logging configuration."""
from __future__ import annotations

import logging
import sys


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging and quiet noisy third-party libraries."""
    root = logging.getLogger()

    # Reuse handlers configured by the hosting application (for example,
    # Uvicorn). Add a stdout handler only when the root logger has none.
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)

    root.setLevel(level)

    # Apply these levels even when another component configured root handlers.
    for logger_name in ("urllib3", "httpx", "litellm"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
