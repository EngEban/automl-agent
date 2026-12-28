"""Sliding-window rate limiting for sensitive/expensive endpoints.

Identity is composite (H-03): the trusted client IP plus, when the
request carries a verifiable access token, the user id — so users
behind one NAT/proxy do not share one bucket and one user cannot
escape the limit by rotating IPs. ``X-Forwarded-For`` is honoured
only from peers listed in ``TRUSTED_PROXY_IPS``.

The window is a true sliding window (L-02): a Redis sorted set of
request timestamps pruned atomically by a Lua script, and
``Retry-After`` is computed from the oldest in-window request.
When Redis is unavailable, remotely accessible deployments fail
*closed* for auth and expensive paths; local development falls back
to an in-process sliding window so limits still apply.
"""
from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
import threading
import time
import uuid

from app.config.settings import is_remote_deployment, settings

logger = logging.getLogger(__name__)

_AUTH_PATHS = (
    "/api/auth/login",
    "/api/auth/register",
    "/api/auth/refresh",
    "/api/auth/resend-verification",
    "/api/auth/password-reset/",
    "/api/auth/google/",
    "/api/auth/account/password",
    "/api/auth/account/deactivate",
    "/api/auth/account/delete",
)
_EXPENSIVE_MARKERS = (
    "/api/sessions/upload",
    "/api/sessions/url-preview",
    "/api/sessions/uci-preview",
    "/api/sessions/uci-import",
    "/api/sessions/kaggle",
    "/api/sessions/image-upload",
    "/api/sessions/image-url",
    "/api/sessions/image-kaggle",
    "/api/sessions/image-uci",
    "/api/sessions/image-sample",
    "/api/sessions/image-preview",
    "/api/sessions/import-jobs",
    "/feature-analysis",
    "/api/analysis/analyze/",
    "/api/chat",
    "/api/runs/standard",
    "/api/runs/targetless",
    "/api/runs/",
    "/api/image-automl/",
    "/api/predict",
    "/predict",
    "/test-connection",
    "/api/feature-selection/",
    "/api/prediction-history",
    "/versions",
    "/api/notebook-handoff/",
    "/clone",
)
_EXPENSIVE_EXACT_PATHS = frozenset({"/api/sessions"})
# Cancel is deliberately not cheap-exempt: benchmark/run/image cancels
# write state and can dispatch follow-up work, so expensive markers win.
_CHEAP_SUFFIXES = ("/archive", "/restore", "/use", "/recent")
_ID_SEGMENT = re.compile(r"/(?:[0-9a-f]{8}-[0-9a-f-]{27,}|\d+)(?=/|$)", re.IGNORECASE)


def _normalized_path(path: str) -> str:
    if path.startswith("/api/v1/"):
        path = "/api/" + path[len("/api/v1/"):]
    return _ID_SEGMENT.sub("/{id}", path)


def limit_for_path(path: str, method: str) -> int | None:
    normalized = _normalized_path(path)
    if normalized.startswith("/api/auth/google/"):
        return settings.RATE_LIMIT_AUTH_PER_MINUTE
    if method.upper() not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None
    if normalized.startswith(_AUTH_PATHS):
        return settings.RATE_LIMIT_AUTH_PER_MINUTE
    if normalized.startswith("/api/artifacts/") and normalized.endswith("/report"):
        return settings.RATE_LIMIT_EXPENSIVE_PER_MINUTE
    if normalized in _EXPENSIVE_EXACT_PATHS:
        return settings.RATE_LIMIT_EXPENSIVE_PER_MINUTE
    if any(marker in normalized for marker in _EXPENSIVE_MARKERS):
        if normalized.endswith(_CHEAP_SUFFIXES) and "/runs/" not in normalized:
            return None
        return settings.RATE_LIMIT_EXPENSIVE_PER_MINUTE
    return None


def trusted_client_ip(peer_ip: str | None, forwarded_for: str | None) -> str:
    peer = (peer_ip or "unknown").strip()
    trusted = [p.strip() for p in (settings.TRUSTED_PROXY_IPS or "").split(",") if p.strip()]
    if not trusted or not forwarded_for:
        return peer
    try:
        peer_addr = ipaddress.ip_address(peer)
    except ValueError:
        return peer
    for entry in trusted:
        try:
            network = ipaddress.ip_network(entry, strict=False)
        except ValueError:
            continue
        if peer_addr in network:
            first = forwarded_for.split(",")[0].strip()
            try:
                return str(ipaddress.ip_address(first))
            except ValueError:
                return peer
    return peer


def request_identity(peer_ip: str | None, headers) -> str:
    ip = trusted_client_ip(peer_ip, headers.get("x-forwarded-for"))
    token = None
    authorization = headers.get("authorization") or ""
    if authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token:
        for part in (headers.get("cookie") or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == "automl_access" and value:
                token = value
                break
    if token:
        try:
            from app.services.auth_service import decode_token

            payload = decode_token(token)
        except Exception:
            payload = None
        if payload and payload.get("type") == "access" and payload.get("sub"):
            return f"ip:{ip}|user:{payload['sub']}"
    return f"ip:{ip}"


_SLIDING_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local retry = window
  if oldest[2] then retry = math.max(1, math.ceil(oldest[2] + window - now)) end
  return {0, retry}
end
redis.call('ZADD', key, now, ARGV[4])
redis.call('PEXPIRE', key, window * 1000 + 1000)
return {1, 0}
"""

_local_lock = threading.Lock()
_local_buckets: dict[str, list[float]] = {}


def _local_sliding(key: str, limit: int, now: float) -> tuple[bool, int]:
    with _local_lock:
        bucket = [t for t in _local_buckets.get(key, []) if t > now - 60]
        if len(bucket) >= limit:
            retry = max(1, int(bucket[0] + 60 - now) + 1)
            _local_buckets[key] = bucket
            return False, retry
        bucket.append(now)
        _local_buckets[key] = bucket
        return True, 0


def _state_client():
    import redis as redis_lib

    return redis_lib.Redis.from_url(
        settings.REDIS_STATE_URL,
        socket_timeout=2.0,
        socket_connect_timeout=2.0,
        decode_responses=True,
    )


def check_rate_limit_detailed(*, path: str, method: str, client_id: str, client=None) -> tuple[bool, int]:
    limit = limit_for_path(path, method)
    if limit is None:
        return True, 0
    bucket_path = _normalized_path(path)
    digest = hashlib.sha256(f"{bucket_path}\n{client_id}".encode()).hexdigest()
    key = f"melyron:rate:{digest}"
    now = time.time()
    try:
        if client is None:
            client = _state_client()
        # redis-py types eval() for the async client too; the sync
        # client returns the Lua reply list directly.
        from typing import Any, cast

        result = cast(
            list[Any],
            cast(Any, client).eval(
                _SLIDING_LUA, 1, key, now, 60, limit, uuid.uuid4().hex
            ),
        )
        allowed = bool(int(result[0]))
        return allowed, (0 if allowed else max(1, int(result[1])))
    except Exception:
        logger.warning("Rate-limit store unavailable (path=%s)", bucket_path)
        if is_remote_deployment(settings):
            return False, 60
        return _local_sliding(key, limit, now)


def check_rate_limit(*, path: str, method: str, client_id: str, client=None) -> bool:
    allowed, _retry = check_rate_limit_detailed(
        path=path, method=method, client_id=client_id, client=client
    )
    return allowed
