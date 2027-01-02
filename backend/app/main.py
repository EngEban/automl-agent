"""
FastAPI application entry point.
"""
from __future__ import annotations

import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.api.errors import install_error_handlers
from app.api.router import router
from app.config.settings import (
    is_desktop_environment,
    is_desktop_local,
    is_remote_deployment,
    settings,
    validate_security_settings,
)
from app.db.session import SessionLocal
from app.services import metrics as metrics_service
from app import __version__
from app.api.body_limit import BodyLimitMiddleware
from app.services.rate_limit import (
    check_rate_limit_detailed,
    limit_for_path,
    request_identities,
)
from app.services.session_service import reconcile_abandoned_uploads
from app.services.desktop_launch import (
    HEALTH_NONCE_HEADER,
    LAUNCH_SECRET_HEADER,
    health_payload,
    launch_secret_matches,
)
from app.utils.logging import configure_logging, request_id_var

configure_logging()
logger = logging.getLogger(__name__)


def _reconcile_uploads_on_startup() -> dict[str, int]:
    with SessionLocal() as db:
        return reconcile_abandoned_uploads(db)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown hooks."""
    validate_security_settings(settings)
    settings.ensure_dirs()
    # Bound the AnyIO threadpool that runs sync route handlers so it
    # cannot queue unbounded work against the DB pool (P-01/P-07).
    try:
        import anyio

        anyio.to_thread.current_default_thread_limiter().total_tokens = (
            settings.API_THREADPOOL_TOKENS
        )
    except Exception:
        logger.warning("Could not set API threadpool token limit")
    try:
        result = await asyncio.to_thread(_reconcile_uploads_on_startup)
        if result["removed"]:
            logger.info("Removed %d confirmed abandoned upload operation(s)", result["removed"])
    except Exception as exc:
        logger.warning("Upload recovery deferred (error_type=%s)", type(exc).__name__)

    # DB schema changes are now handled by Alembic migrations.
    logger.info("Application starting up. Ensure Alembic migrations are applied.")

    # Scheduled maintenance (CR2-14): recovery/retention/reconcile run
    # here, not inside unrelated GET handlers.
    async def _maintenance_loop():
        from app.services.maintenance import run_maintenance

        def _run_once():
            # Session creation also stays off the event loop (P-01).
            with SessionLocal() as db:
                run_maintenance(db)

        while True:
            try:
                await asyncio.to_thread(_run_once)
            except Exception as exc:
                logger.warning(
                    "Maintenance pass deferred (error_type=%s)",
                    type(exc).__name__,
                )
            await asyncio.sleep(settings.MAINTENANCE_INTERVAL_SECONDS)

    # Production and desktop: Celery Beat is the single maintenance
    # scheduler; every API worker starting its own loop would
    # duplicate passes (on desktop the sidecar always supervises a
    # beat child, so the lifespan loop would double every pass).
    # Local development without Beat keeps the lifespan loop.
    maintenance_task = None
    if not is_remote_deployment(settings) and not is_desktop_local(settings):
        maintenance_task = asyncio.create_task(_maintenance_loop())
    try:
        yield
    finally:
        if maintenance_task is not None:
            maintenance_task.cancel()
    logger.info("Application shutting down.")


# Desktop sidecar never serves API docs, even if ENABLE_API_DOCS was
# set before the entrypoint forced it off.
_docs_enabled = (
    settings.ENABLE_API_DOCS or not is_remote_deployment(settings)
) and not is_desktop_local(settings)
app = FastAPI(
    title="Melyron API",
    description="Automated data analysis with an AI agent + English PDF reports",
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
)


@app.middleware("http")
async def record_operational_metrics(request, call_next):
    import time

    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        template = getattr(route, "path", None) or "unmatched"
        metrics_service.record_request(
            request.method, template, status, time.perf_counter() - started
        )


@app.middleware("http")
async def rate_limit_sensitive_requests(request, call_next):
    peer = request.client.host if request.client else "unknown"
    if limit_for_path(request.url.path, request.method) is None:
        return await call_next(request)
    client_ip, user_id = request_identities(peer, request.headers)
    # The sliding-window check is a synchronous Redis round-trip;
    # keep it off the event loop (P-01) so a slow Redis cannot stall
    # unrelated requests, health, or SSE.
    allowed, retry_after = await asyncio.to_thread(
        check_rate_limit_detailed,
        path=request.url.path,
        method=request.method,
        client_id=client_ip,
        ip=client_ip,
        user_id=user_id,
    )
    if not allowed:
        from fastapi.responses import JSONResponse

        message = "Too many requests. Please wait and try again."
        return JSONResponse(
            status_code=429,
            content={
                "detail": message,
                "error": {"code": "rate_limited", "message": message},
            },
            headers={"Retry-After": str(max(1, retry_after))},
        )
    return await call_next(request)


@app.middleware("http")
async def security_headers(request, call_next):
    import uuid

    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    if len(request_id) > 128 or not all(c.isalnum() or c in "-_" for c in request_id):
        request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    token = request_id_var.set(request_id)
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    response.headers.setdefault("X-Request-ID", request_id)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
    )
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    )
    if is_remote_deployment(settings):
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )
    if "/api/analysis/" in request.url.path or "/api/v1/analysis/" in request.url.path:
        # Legacy analysis path is frozen (M-10); runs are the supported API.
        response.headers.setdefault("Deprecation", "true")
        response.headers.setdefault("Sunset", "2027-06-30")
    return response
install_error_handlers(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    # Desktop only: the Tauri webview origin is cross-site to the
    # loopback sidecar, so Chromium/WebView2 sends a Private Network
    # Access preflight; without this the packaged app cannot reach
    # its own backend (registration check hung forever). Web/hosted
    # deployments keep the default refusal.
    allow_private_network=is_desktop_environment(settings),
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization", "Content-Type", "X-CSRF-Token",
        # Every idempotent POST (dataset upload, runs, reports, ...)
        # sends Idempotency-Key. Omitting it here made the desktop
        # webview's CORS preflight fail (cross-origin tauri.localhost
        # -> loopback sidecar), so uploads died as a network error
        # before reaching the backend; same-origin web never
        # preflights, which hid the omission.
        "Idempotency-Key",
        "X-Refresh-Idempotency-Key", "X-Request-ID", "Last-Event-ID",
        "X-Melyron-Desktop-Session",
        # Per-launch desktop session secret (shell-injected, memory
        # only). Omitting it here would fail the webview preflight
        # exactly like the Idempotency-Key omission did.
        "X-Melyron-Desktop-Launch-Secret",
    ],
    expose_headers=["Content-Disposition", "X-Request-ID", "Retry-After", "X-CSRF-Token"],
)

app.add_middleware(BodyLimitMiddleware)


class _GZipExceptEventStreams(GZipMiddleware):
    """GZip for large JSON payloads (P-04), never for SSE.

    Compressing a text/event-stream response risks buffering events
    in the compressor, so run-event streams bypass GZip entirely.
    """

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and scope.get("path", "").endswith(
            "/events"
        ):
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


app.add_middleware(_GZipExceptEventStreams, minimum_size=1024)
app.include_router(router, prefix="/api")
# Versioned alias (M-10): new clients use /api/v1; /api stays for the
# current frontend until it migrates. Both mount the same router, so
# there is exactly one implementation of every route.
app.include_router(router, prefix="/api/v1", include_in_schema=False)


@app.get("/")
async def root() -> dict:
    """Root endpoint."""
    return {
        "name": "Melyron",
        "version": __version__,
        "status": "ok",
        **({"docs": "/docs"} if _docs_enabled else {}),
    }


@app.get("/metrics", include_in_schema=False)
async def metrics():
    """Prometheus metrics; local-only unless ENABLE_METRICS is set.

    Mirrors the API-docs exposure rule so hosted deployments never
    publish operational data by default. Labels contain route templates
    only — no user data or secrets (see app/services/metrics.py).
    """
    from fastapi.responses import PlainTextResponse

    if is_desktop_local(settings) or (
        is_remote_deployment(settings) and not settings.ENABLE_METRICS
    ):
        return PlainTextResponse("Not found", status_code=404)
    return PlainTextResponse(
        metrics_service.render_prometheus(),
        media_type="text/plain; version=0.0.4",
    )


@app.get("/health")
def health(request: Request) -> dict:
    """Liveness only; use /ready for dependency readiness.

    On desktop the body also carries the per-launch instance id
    and, for a shell nonce, its HMAC proof, so the shell can tell
    its own sidecar from a foreign process on the port (see
    app.services.desktop_launch), plus sanitized worker/active-work
    summaries. Web health is unchanged. Sync handler on purpose:
    the desktop payload does small database counts, which belong in
    the threadpool, not on the event loop.
    """
    return health_payload(
        settings, __version__, request.headers.get(HEALTH_NONCE_HEADER)
    )


@app.post("/health/shutdown", status_code=202)
def desktop_shutdown(request: Request) -> dict:
    """Graceful sidecar shutdown for the desktop shell (Batch 03).

    Desktop-local profile only (404 elsewhere, like
    desktop-session), loopback peer and Host, and the per-launch
    secret: another local user who can reach the port must not be
    able to stop the owner's backend. On success serve drains the
    API and stops its worker/beat children in order; the shell
    waits a bounded grace and force-kills the tree only if this
    path does not finish. 503 when no shutdown handler is
    registered (serve not started through desktop_entry), so the
    shell falls back immediately instead of waiting in vain.
    """
    from fastapi import HTTPException
    from urllib.parse import urlsplit

    from app.services.desktop_shutdown import request_shutdown

    if not is_desktop_local(settings):
        raise HTTPException(status_code=404, detail="Not found")
    loopback = {"127.0.0.1", "::1", "localhost"}
    client_host = request.client.host if request.client else None
    if client_host not in loopback:
        raise HTTPException(status_code=403, detail="Shutdown is loopback-only")
    try:
        host_name = urlsplit(f"//{request.headers.get('host', '')}").hostname
    except ValueError:
        host_name = None
    if (host_name or "").lower() not in loopback:
        raise HTTPException(status_code=403, detail="Shutdown is loopback-only")
    if not launch_secret_matches(
        settings, request.headers.get(LAUNCH_SECRET_HEADER)
    ):
        raise HTTPException(status_code=403, detail="Desktop launch secret required")
    if not request_shutdown():
        raise HTTPException(status_code=503, detail="Shutdown handler unavailable")
    return {"status": "shutting_down"}


# BE-M3: readiness probes run on a small dedicated executor, never
# the shared default pool that serves sync route handlers — a hung
# dependency used to orphan threads there on every /ready poll. One
# probe at a time (concurrent polls coalesce onto it), each check is
# time-boxed, results cache briefly, and while a previous probe's
# threads are still stuck no new work is queued behind them.
_READINESS_EXECUTOR = _ThreadPoolExecutor(
    max_workers=3, thread_name_prefix="readiness"
)
_READINESS_CHECK_TIMEOUT_SECONDS = 2.5
_READINESS_CACHE_SECONDS = 2.0
_readiness_state: dict = {"task": None, "cached_at": 0.0, "cached": None,
                          "pending": []}
_readiness_redis_client = None


def _readiness_redis_ping() -> bool:
    """Check the queue/state backend for the active profile.

    Redis (web) is pinged with explicit socket timeouts; the desktop
    SQLite profile has no server to ping, so the result/state files
    must simply be openable. A database result backend has no
    ``.client.ping()`` — calling it would report /ready down forever.
    """
    from app.services.state_store import backend_kind, sqlite_path_from_url

    if backend_kind(settings.CELERY_RESULT_BACKEND) == "sqlite":
        for url in (settings.CELERY_RESULT_BACKEND, settings.REDIS_STATE_URL):
            path = sqlite_path_from_url(url)
            if path is not None and not path.parent.exists():
                return False
        return True
    global _readiness_redis_client
    url = settings.CELERY_RESULT_BACKEND or ""
    if url.startswith(("redis://", "rediss://")):
        if _readiness_redis_client is None:
            import redis as redis_lib

            _readiness_redis_client = redis_lib.Redis.from_url(
                url,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
                decode_responses=True,
                max_connections=2,
            )
        return bool(_readiness_redis_client.ping())
    from app.worker.worker import celery_app

    return bool(celery_app.backend.client.ping())


async def _run_readiness_probe() -> dict[str, bool]:
    from sqlalchemy import text

    def check_db() -> bool:
        try:
            with SessionLocal() as db:
                db.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def check_redis() -> bool:
        try:
            return _readiness_redis_ping()
        except Exception:
            return False

    def check_storage() -> bool:
        try:
            from app.services.storage_backend import get_storage_backend

            return get_storage_backend().ensure_ready()
        except Exception:
            return False

    loop = asyncio.get_running_loop()
    probes = {
        "database": check_db,
        "redis": check_redis,
        "storage": check_storage,
    }
    futures = {
        name: loop.run_in_executor(_READINESS_EXECUTOR, fn)
        for name, fn in probes.items()
    }
    _readiness_state["pending"] = list(futures.values())
    checks: dict[str, bool] = {}
    for name, future in futures.items():
        try:
            checks[name] = bool(
                await asyncio.wait_for(
                    asyncio.shield(future),
                    timeout=_READINESS_CHECK_TIMEOUT_SECONDS,
                )
            )
        except Exception:
            checks[name] = False
    if is_remote_deployment(settings):
        # Open registration depends on email verification/reset; a
        # remote deployment without mail is not ready (CR2-20).
        checks["email"] = bool((settings.RESEND_API_KEY or "").strip())
    return checks


@app.get("/ready")
async def readiness() -> dict:
    """Readiness: database, Redis lease store, and storage writability."""
    import time

    from fastapi.responses import JSONResponse

    now = time.monotonic()
    cached = _readiness_state["cached"]
    if cached is not None and now - _readiness_state["cached_at"] < (
        _READINESS_CACHE_SECONDS
    ):
        checks = cached
    elif any(not f.done() for f in _readiness_state["pending"]) and (
        _readiness_state["task"] is None or _readiness_state["task"].done()
    ):
        # A previous probe's threads are still stuck in a dependency;
        # do not queue more work behind them (BE-M3).
        checks = cached or {
            "database": False, "redis": False, "storage": False,
        }
    else:
        task = _readiness_state["task"]
        if task is None or task.done():
            task = asyncio.create_task(_run_readiness_probe())
            _readiness_state["task"] = task
        checks = await asyncio.shield(task)
        _readiness_state["cached"] = checks
        _readiness_state["cached_at"] = time.monotonic()
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", "checks": checks},
    )
