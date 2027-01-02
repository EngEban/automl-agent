"""Desktop worker-health visibility for the health endpoint.

The desktop sidecar (``backend/desktop_entry.py`` serve) supervises
the training/light worker and beat children in the same process as
the API, but that state used to be visible only in
``logs/supervisor.log``: a worker that crash-looped into the
supervisor's give-up cooldown left the UI looking healthy while
every queued run waited silently. Serve registers its supervisor
snapshot callable here; the desktop health payload then carries a
sanitized per-worker summary the frontend banner reads.

Sanitization is deliberate: /health is unauthenticated loopback, so
the public snapshot carries only lifecycle state (running /
restarting / gave_up, restart count, seconds until the next retry).
Pids, return codes and monotonic timestamps stay internal. A broken
provider must never break liveness: any failure reads as "no worker
information", not as an unhealthy API.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_provider: Callable[[], dict] | None = None

_PUBLIC_STATES = {"starting", "running", "restarting", "gave_up", "stopped"}


def register_worker_health_provider(
    provider: Callable[[], dict] | None,
) -> None:
    """Install (or clear, with None) the supervisor snapshot source."""
    global _provider
    with _lock:
        _provider = provider


def _public_child(raw: object) -> dict | None:
    if not isinstance(raw, dict):
        return None
    state = raw.get("state")
    if state not in _PUBLIC_STATES:
        # Older/foreign snapshot shape: derive only what is certain.
        if raw.get("gave_up"):
            state = "gave_up"
        elif raw.get("running"):
            state = "running"
        else:
            state = "restarting"
    restarts = raw.get("restarts")
    retry = raw.get("retry_in_seconds")
    return {
        "state": state,
        "running": state == "running",
        "gave_up": state == "gave_up",
        "restarts": (
            int(restarts)
            if isinstance(restarts, int) and restarts >= 0
            else 0
        ),
        "retry_in_seconds": (
            round(float(retry), 1)
            if isinstance(retry, (int, float)) and retry >= 0
            else None
        ),
    }


def public_worker_health() -> dict | None:
    """Sanitized per-worker snapshot, or None when unavailable.

    None (web profile, provider not registered yet, provider error)
    keeps the health payload exactly as before; the frontend treats
    a missing workers field as "nothing to report", never as an
    outage.
    """
    with _lock:
        provider = _provider
    if provider is None:
        return None
    try:
        raw = provider()
    except Exception as exc:  # visibility must not break liveness
        logger.warning(
            "Worker health provider failed (error_type=%s)",
            type(exc).__name__,
        )
        return None
    if not isinstance(raw, dict) or not raw:
        return None
    workers: dict[str, dict] = {}
    for name, child in raw.items():
        if not isinstance(name, str) or not name:
            continue
        public = _public_child(child)
        if public is not None:
            workers[name] = public
    return workers or None


def workers_degraded(workers: dict[str, dict]) -> bool:
    """True when a worker has given up (queued work is waiting).

    A brief restart backoff is normal supervision, not degradation;
    the give-up cooldown is the state where work silently waits for
    minutes, which is exactly what the UI must surface.
    """
    return any(child.get("gave_up") for child in workers.values())
