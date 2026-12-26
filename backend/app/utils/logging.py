"""Logging configuration with request-id correlation (M-06)."""
from __future__ import annotations

import contextvars
import logging
import sys

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "melyron_request_id", default="-"
)


class RequestIdFilter(logging.Filter):
    """Inject the current request id (or ``-``) into every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging and quiet noisy third-party libraries."""
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | "
                "req=%(request_id)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root.addHandler(handler)
    # Attach the filter to every handler (including Uvicorn's) and make
    # sure foreign formatters still see the attribute via the filter.
    for handler in root.handlers:
        if not any(isinstance(f, RequestIdFilter) for f in handler.filters):
            handler.addFilter(RequestIdFilter())
    root.setLevel(level)
    for logger_name in ("urllib3", "httpx", "litellm"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
