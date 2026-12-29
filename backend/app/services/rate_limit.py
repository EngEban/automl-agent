"""Sliding-window rate limiting for sensitive/expensive endpoints.

Identity (BE-7): authenticated expensive/mutation actions are limited
by a *user-only* bucket, so rotating IPs cannot escape the limit and
users behind one NAT do not share a bucket. Unauthenticated auth
endpoints keep an IP bucket, and login additionally has a per-account
failure bucket keyed by email hash (see ``record_login_failure``).
``X-Forwarded-For`` is honoured only from peers listed in
``TRUSTED_PROXY_IPS`` and is parsed from the right by
``TRUSTED_PROXY_HOPS`` (BE-8), so spoofed prefix entries are ignored.

Classification (BE-9/BE-10): every route is ``auth``, ``expensive``
(including explicitly marked expensive GETs), ``mutation`` (the
default ceiling for any other mutating route), or unlimited (plain
reads). ``classify_path`` is the single source of truth; a route
inventory test fails if a new mutating route is unclassified.

The window is a true sliding window: a Redis sorted set of request
timestamps pruned atomically by a Lua script, and ``Retry-After`` is
computed from the oldest in-window request. The Redis client is a
pooled module-level singleton (BE-28); the local fallback buckets are
pruned and capped. When Redis is unavailable, remotely accessible
deployments fail *closed* for limited paths; local development falls
back to an in-process sliding window so limits still apply.
"""
from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
import threading
import time
import uuid
from typing import Any, Protocol, cast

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
# Expensive GETs (BE-9): report/notebook/dataset downloads, exports and
# visualization computation. Previously the report check sat below a
# mutating-method gate and never fired for GET.
_EXPENSIVE_GET_SUFFIXES = (
    "/report",
    "/report-html",
    "/notebook",
    "/notebook/export",
    "/dataset",
    "/cleaned-dataset",
    "/download",
    "/export",
    "/export.csv",
    "/export/archive",
    "/image-export",
    "/image-preview",
    "/image-samples",
    "/image-profile",
    "/image-integrity",
)
_EXPENSIVE_GET_MARKERS = (
    "/api/visualizations/",
    "/api/analysis/download/",
)
# Cheap state flips downgrade from expensive to the default mutation
# ceiling (BE-10) instead of being unlimited. Cancel is deliberately
# not cheap: benchmark/run/image cancels write state and can dispatch
# follow-up work, so expensive markers win there.
_CHEAP_SUFFIXES = ("/archive", "/restore", "/use", "/recent")
_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_ID_SEGMENT = re.compile(r"/(?:[0-9a-f]{8}-[0-9a-f-]{27,}|\d+)(?=/|$)", re.IGNORECASE)


def _normalized_path(path: str) -> str:
    if path.startswith("/api/v1/"):
        path = "/api/" + path[len("/api/v1/"):]
    return _ID_SEGMENT.sub("/{id}", path)


def classify_path(path: str, method: str) -> str | None:
    """Return 'auth' | 'expensive' | 'mutation' | None for a route."""
    normalized = _normalized_path(path)
    verb = method.upper()
    if normalized.startswith("/api/auth/google/"):
        return "auth"
    if verb in {"GET", "HEAD"}:
        if normalized.endswith(_EXPENSIVE_GET_SUFFIXES) or any(
            marker in normalized for marker in _EXPENSIVE_GET_MARKERS
        ):
            return "expensive"
        return None
    if verb not in _MUTATING_METHODS:
        return None
    if normalized.startswith(_AUTH_PATHS):
        return "auth"
    if normalized in _EXPENSIVE_EXACT_PATHS:
        return "expensive"
    if any(marker in normalized for marker in _EXPENSIVE_MARKERS):
        if normalized.endswith(_CHEAP_SUFFIXES) and "/runs/" not in normalized:
            return "mutation"
        return "expensive"
    if normalized.startswith("/api/"):
        return "mutation"
    return None


def limit_for_path(path: str, method: str) -> int | None:
    category = classify_path(path, method)
    if category == "auth":
        return settings.RATE_LIMIT_AUTH_PER_MINUTE
    if category == "expensive":
        return settings.RATE_LIMIT_EXPENSIVE_PER_MINUTE
    if category == "mutation":
        return settings.RATE_LIMIT_MUTATION_PER_MINUTE
    return None


def trusted_client_ip(peer_ip: str | None, forwarded_for: str | None) -> str:
    peer = (peer_ip or "unknown").strip()
    trusted = [p.strip() for p in (settings.TRUSTED_PROXY_IPS or "").split(",") if p.strip()]
    hops = int(getattr(settings, "TRUSTED_PROXY_HOPS", 1) or 0)
    if not trusted or not forwarded_for or hops <= 0:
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
            # BE-8: each trusted proxy appends the peer it saw, so the
            # real client sits `hops` entries from the RIGHT. Anything
            # further left was supplied by the client and is spoofable.
            entries = [part.strip() for part in forwarded_for.split(",") if part.strip()]
            if not entries:
                return peer
            candidate = entries[-hops] if len(entries) >= hops else entries[0]
            try:
                return str(ipaddress.ip_address(candidate))
            except ValueError:
                return peer
    return peer


def request_identities(peer_ip: str | None, headers) -> tuple[str, str | None]:
    """(client_ip, verified user_id or None) for bucket selection."""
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
            return ip, str(payload["sub"])
    return ip, None


def request_identity(peer_ip: str | None, headers) -> str:
    ip, user_id = request_identities(peer_ip, headers)
    if user_id:
        return f"ip:{ip}|user:{user_id}"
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
if ARGV[4] ~= '' then
  redis.call('ZADD', key, now, ARGV[4])
  redis.call('PEXPIRE', key, window * 1000 + 1000)
end
return {1, 0}
"""

_local_lock = threading.Lock()
_local_buckets: dict[str, list[float]] = {}


def _prune_local_buckets(now: float, window: float) -> None:
    """Drop expired buckets and cap the map (BE-28). Caller holds lock."""
    expired = [
        key
        for key, bucket in _local_buckets.items()
        if not bucket or bucket[-1] <= now - window
    ]
    for key in expired:
        del _local_buckets[key]
    cap = int(getattr(settings, "RATE_LIMIT_LOCAL_MAX_BUCKETS", 10_000) or 10_000)
    while len(_local_buckets) > cap:
        # Evict the bucket whose newest entry is oldest.
        oldest_key = min(_local_buckets, key=lambda k: _local_buckets[k][-1])
        del _local_buckets[oldest_key]


def _local_sliding(
    key: str, limit: int, now: float, window: float = 60, *, record: bool = True
) -> tuple[bool, int]:
    with _local_lock:
        bucket = [t for t in _local_buckets.get(key, []) if t > now - window]
        if len(bucket) >= limit:
            retry = max(1, int(bucket[0] + window - now) + 1)
            _local_buckets[key] = bucket
            _prune_local_buckets(now, window)
            return False, retry
        if record:
            bucket.append(now)
        if bucket:
            _local_buckets[key] = bucket
        else:
            _local_buckets.pop(key, None)
        _prune_local_buckets(now, window)
        return True, 0


class RateLimitClient(Protocol):
    """Structural type for the Redis client (and test fakes).

    Only the two operations this module uses are declared, so the
    pooled client cache and every ``client=`` injection point are
    checked by pyright instead of degrading to ``object`` (the CI
    failure at ``client.delete``). ``eval`` is variadic because the
    Lua call mixes script, key count, key and numeric/string args.
    """

    def eval(self, *args: Any) -> Any: ...

    def delete(self, *names: str) -> Any: ...


_state_client_cache: dict[str, RateLimitClient] = {}
_state_client_lock = threading.Lock()


def _state_client() -> RateLimitClient:
    """Pooled module-level Redis client (BE-28), keyed by URL."""
    url = settings.REDIS_STATE_URL
    with _state_client_lock:
        client = _state_client_cache.get(url)
        if client is None:
            import redis as redis_lib

            client = cast(RateLimitClient, redis_lib.Redis.from_url(
                url,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
                decode_responses=True,
                max_connections=16,
            ))
            _state_client_cache.clear()
            _state_client_cache[url] = client
        return client


def _check_bucket(
    key_material: str,
    limit: int,
    window: float,
    *,
    client: RateLimitClient | None = None,
    record: bool = True,
) -> tuple[bool, int]:
    digest = hashlib.sha256(key_material.encode()).hexdigest()
    key = f"melyron:rate:{digest}"
    now = time.time()
    try:
        if client is None:
            client = _state_client()
        result = cast(
            list[Any],
            client.eval(
                _SLIDING_LUA,
                1,
                key,
                now,
                window,
                limit,
                uuid.uuid4().hex if record else "",
            ),
        )
        allowed = bool(int(result[0]))
        return allowed, (0 if allowed else max(1, int(result[1])))
    except Exception:
        logger.warning("Rate-limit store unavailable")
        if is_remote_deployment(settings):
            return False, int(window)
        return _local_sliding(key, limit, now, window, record=record)


def _parse_client_id(client_id: str) -> tuple[str, str | None]:
    """Split a composite identity into (ip, user_id)."""
    user_id = None
    ip_part = client_id
    if "|user:" in client_id:
        ip_part, user_id = client_id.split("|user:", 1)
    ip = ip_part[3:] if ip_part.startswith("ip:") else ip_part
    return ip, user_id or None


def check_rate_limit_detailed(
    *,
    path: str,
    method: str,
    client_id: str,
    client: RateLimitClient | None = None,
    ip: str | None = None,
    user_id: str | None = None,
) -> tuple[bool, int]:
    category = classify_path(path, method)
    if category is None:
        return True, 0
    limit = limit_for_path(path, method)
    assert limit is not None
    if ip is None and user_id is None:
        ip, user_id = _parse_client_id(client_id)
    bucket_path = _normalized_path(path)
    if category == "auth":
        # IP bucket always; authenticated account actions also get a
        # user bucket so IP rotation cannot multiply the budget.
        allowed, retry = _check_bucket(
            f"auth\n{bucket_path}\nip:{ip}", limit, 60, client=client
        )
        if not allowed:
            return allowed, retry
        if user_id:
            return _check_bucket(
                f"auth\n{bucket_path}\nuser:{user_id}", limit, 60, client=client
            )
        return True, 0
    # Expensive/mutation: user-only bucket when authenticated (BE-7);
    # IP bucket only for unauthenticated callers (who will 401 anyway).
    identity = f"user:{user_id}" if user_id else f"ip:{ip}"
    if category == "mutation":
        # Aggregate across mutation paths: rotating endpoints must not
        # multiply the default mutation budget.
        key_material = f"mutation\n{identity}"
    else:
        key_material = f"expensive\n{bucket_path}\n{identity}"
    return _check_bucket(key_material, limit, 60, client=client)


def check_rate_limit(*, path: str, method: str, client_id: str, client: RateLimitClient | None = None) -> bool:
    allowed, _retry = check_rate_limit_detailed(
        path=path, method=method, client_id=client_id, client=client
    )
    return allowed


# --- Per-account login failure bucket (BE-7) ---

def _login_failure_key_material(email: str) -> str:
    normalized = (email or "").strip().lower()
    digest = hashlib.sha256(normalized.encode()).hexdigest()
    return f"login-failures\nemail:{digest}"


def login_failure_status(email: str, *, client: RateLimitClient | None = None) -> tuple[bool, int]:
    """Peek: (allowed, retry_after) without recording an attempt."""
    return _check_bucket(
        _login_failure_key_material(email),
        settings.RATE_LIMIT_LOGIN_FAILURE_LIMIT,
        settings.RATE_LIMIT_LOGIN_FAILURE_WINDOW_SECONDS,
        client=client,
        record=False,
    )


def record_login_failure(email: str, *, client: RateLimitClient | None = None) -> None:
    _check_bucket(
        _login_failure_key_material(email),
        settings.RATE_LIMIT_LOGIN_FAILURE_LIMIT,
        settings.RATE_LIMIT_LOGIN_FAILURE_WINDOW_SECONDS,
        client=client,
        record=True,
    )


def clear_login_failures(email: str, *, client: RateLimitClient | None = None) -> None:
    key_material = _login_failure_key_material(email)
    digest = hashlib.sha256(key_material.encode()).hexdigest()
    key = f"melyron:rate:{digest}"
    with _local_lock:
        _local_buckets.pop(key, None)
    try:
        if client is None:
            client = _state_client()
        client.delete(key)
    except Exception:
        # Local bucket already cleared; remote failure is logged by the
        # next check failing closed. Never block a successful login.
        logger.warning("Could not clear login-failure bucket")
