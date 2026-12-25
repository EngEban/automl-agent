"""Redis fixed-window rate limiting for sensitive/expensive endpoints."""
from __future__ import annotations

import hashlib
import logging
import time

from app.config.settings import is_remote_deployment, settings

logger = logging.getLogger(__name__)
_AUTH_PATHS = (
    "/api/auth/login",
    "/api/auth/register",
    "/api/auth/refresh",
    "/api/auth/resend-verification",
    "/api/auth/password-reset/",
)
_EXPENSIVE_MARKERS = (
    "/api/sessions/upload",
    "/api/sessions/import",
    "/api/chat",
    "/api/runs/standard",
    "/api/runs/targetless",
    "/api/predict",
    "/ai-providers/test",
    # Recommendation creation/approval recompute fingerprints and proposals.
    "/api/feature-selection/",
)


def limit_for_path(path: str, method: str) -> int | None:
    if method.upper() not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None
    if path.startswith(_AUTH_PATHS):
        return settings.RATE_LIMIT_AUTH_PER_MINUTE
    if any(marker in path for marker in _EXPENSIVE_MARKERS):
        return settings.RATE_LIMIT_EXPENSIVE_PER_MINUTE
    return None


def check_rate_limit(*, path: str, method: str, client_id: str, client=None) -> bool:
    limit = limit_for_path(path, method)
    if limit is None:
        return True
    window = int(time.time() // 60)
    digest = hashlib.sha256(f"{path}\n{client_id}".encode()).hexdigest()
    key = f"melyron:rate:{window}:{digest}"
    try:
        if client is None:
            from app.worker.worker import celery_app

            client = celery_app.backend.client
        count = int(client.incr(key))
        if count == 1:
            client.expire(key, 70)
        return count <= limit
    except Exception:
        logger.warning("Rate-limit store unavailable (path=%s)", path)
        # Hosted deployments fail closed for auth abuse surfaces; local dev
        # remains usable without Redis.
        return not (is_remote_deployment(settings) and path.startswith(_AUTH_PATHS))
