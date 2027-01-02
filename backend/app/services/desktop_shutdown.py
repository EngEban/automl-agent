"""Graceful desktop shutdown request channel (Batch 03).

The shell owns the sidecar process tree, but force-killing it on
every window close (the previous behaviour) interrupts whatever
the API/workers were writing and relies entirely on crash
recovery. ``taskkill`` without ``/F`` is not a graceful channel
here: it posts WM_CLOSE to top-level windows, and the sidecar tree
has none (GUI shell, CREATE_NO_WINDOW children), so the request
would go nowhere.

Instead the shell POSTs ``/health/shutdown`` with the per-launch
secret (same credential as desktop-session, constant-time checked,
loopback peer + Host required, desktop-local profile only). Serve
registers a shutdown callback here at startup -- the same provider
pattern as worker_health -- which flips uvicorn's ``should_exit``
so the API drains, then serve's ``finally`` stops the supervised
worker/beat children in order and releases the data-dir lock. The
shell waits a bounded grace for the API port to close and only
then force-kills the tree as a last resort (hung sidecar, drain
that never finishes), so no orphan survives either path.

The callback is registered exactly once per serve process; a
second request while shutdown is already in progress is a no-op
success, and no registered callback (web profile, serve not
started through desktop_entry) reads as unavailable rather than
pretending the process will exit.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_handler: Callable[[], None] | None = None
_requested = False


def register_shutdown_handler(handler: Callable[[], None] | None) -> None:
    """Install (or clear, with None) the serve shutdown callback."""
    global _handler, _requested
    with _lock:
        _handler = handler
        _requested = False


def request_shutdown() -> bool:
    """Invoke the registered callback once; False when unavailable.

    Returns True when shutdown is in progress (including a repeat
    request). A callback failure is reported as unavailable so the
    shell falls back to its bounded force-kill instead of waiting
    on a shutdown that will never happen.
    """
    global _requested
    with _lock:
        if _requested:
            return True
        handler = _handler
        if handler is None:
            return False
        _requested = True
    try:
        handler()
    except Exception as exc:
        logger.warning(
            "Desktop shutdown handler failed (error_type=%s)",
            type(exc).__name__,
        )
        with _lock:
            _requested = False
        return False
    return True
