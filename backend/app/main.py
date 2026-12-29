"""
FastAPI application entry point.
"""
from __future__ import annotations

import logging
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.api.errors import install_error_handlers
from app.api.router import router
from app.config.settings import is_remote_deployment, settings, validate_security_settings
from app.db.session import SessionLocal
from app.services import metrics as metrics_service
from app import __version__
from app.api.body_limit import BodyLimitMiddleware
from app.services.rate_limit import (
    check_rate_limit_detailed,
    limit_for_path,
    request_identity,
)
from app.services.session_service import reconcile_abandoned_uploads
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

    # Production: Celery Beat is the single maintenance scheduler;
    # every API worker starting its own loop would duplicate passes.
    # Local development without Beat keeps the lifespan loop.
    maintenance_task = None
    if not is_remote_deployment(settings):
        maintenance_task = asyncio.create_task(_maintenance_loop())
    try:
        yield
    finally:
        if maintenance_task is not None:
            maintenance_task.cancel()
    logger.info("Application shutting down.")


_docs_enabled = settings.ENABLE_API_DOCS or not is_remote_deployment(settings)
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
    client_id = request_identity(peer, request.headers)
    if limit_for_path(request.url.path, request.method) is None:
        return await call_next(request)
    # The sliding-window check is a synchronous Redis round-trip;
    # keep it off the event loop (P-01) so a slow Redis cannot stall
    # unrelated requests, health, or SSE.
    allowed, retry_after = await asyncio.to_thread(
        check_rate_limit_detailed,
        path=request.url.path,
        method=request.method,
        client_id=client_id,
    )
    if not allowed:
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=429,
            content={"detail": "Too many requests. Please wait and try again."},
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
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization", "Content-Type", "X-CSRF-Token",
        "X-Refresh-Idempotency-Key", "X-Request-ID", "Last-Event-ID",
    ],
    expose_headers=["Content-Disposition", "X-Request-ID", "Retry-After"],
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

    if is_remote_deployment(settings) and not settings.ENABLE_METRICS:
        return PlainTextResponse("Not found", status_code=404)
    return PlainTextResponse(
        metrics_service.render_prometheus(),
        media_type="text/plain; version=0.0.4",
    )


@app.get("/health")
async def health() -> dict:
    """Liveness only; use /ready for dependency readiness."""
    return {"status": "healthy", "version": __version__}


# Readiness must stay cheap under probe load (Gate 7): each dependency
# check is bounded, checks run concurrently, and results are cached
# briefly behind a single-flight lock so a probe storm cannot amplify
# into database/Redis load.
_READINESS_CHECK_TIMEOUT_SECONDS = 2.0
_READINESS_CACHE_TTL_SECONDS = 2.0
_readiness_cache: dict = {"expires_at": 0.0, "checks": None}
_readiness_lock = asyncio.Lock()


async def _bounded_readiness_check(check, timeout: float) -> bool:
    """Run one sync dependency check in a thread, bounded by timeout.

    A hung dependency reports not-ready instead of hanging the probe;
    the worker thread itself is left to finish on its own.
    """
    try:
        return bool(await asyncio.wait_for(asyncio.to_thread(check), timeout))
    except Exception:
        return False


def _readiness_check_functions() -> dict:
    from sqlalchemy import text

    def check_db() -> bool:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return True

    def check_redis() -> bool:
        from app.worker.worker import celery_app

        return bool(celery_app.backend.client.ping())

    def check_storage() -> bool:
        from app.services.storage_backend import get_storage_backend

        return get_storage_backend().ensure_ready()

    return {
        "database": check_db,
        "redis": check_redis,
        "storage": check_storage,
    }


async def _run_readiness_checks(checks: dict | None = None,
                                timeout: float = _READINESS_CHECK_TIMEOUT_SECONDS
                                ) -> dict[str, bool]:
    if checks is None:
        checks = _readiness_check_functions()
    names = list(checks)
    results = await asyncio.gather(
        *(_bounded_readiness_check(checks[name], timeout) for name in names)
    )
    return dict(zip(names, results, strict=True))


async def _cached_readiness_checks() -> dict[str, bool]:
    import time

    now = time.monotonic()
    cached = _readiness_cache["checks"]
    if cached is not None and now < _readiness_cache["expires_at"]:
        return dict(cached)
    async with _readiness_lock:
        # Re-check inside the lock: concurrent probes coalesce onto
        # the single run that filled the cache.
        now = time.monotonic()
        cached = _readiness_cache["checks"]
        if cached is not None and now < _readiness_cache["expires_at"]:
            return dict(cached)
        checks = await _run_readiness_checks()
        _readiness_cache["checks"] = checks
        _readiness_cache["expires_at"] = (
            time.monotonic() + _READINESS_CACHE_TTL_SECONDS
        )
        return dict(checks)


@app.get("/ready")
async def readiness() -> dict:
    """Readiness: database, Redis lease store, and storage writability."""
    from fastapi.responses import JSONResponse

    checks = await _cached_readiness_checks()
    if is_remote_deployment(settings):
        # Open registration depends on email verification/reset; a
        # remote deployment without mail is not ready (CR2-20).
        checks["email"] = bool((settings.RESEND_API_KEY or "").strip())
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", "checks": checks},
    )
