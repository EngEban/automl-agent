"""
FastAPI application entry point.
"""
from __future__ import annotations

import logging
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.errors import install_error_handlers
from app.api.router import router
from app.config.settings import is_remote_deployment, settings, validate_security_settings
from app.db.session import SessionLocal
from app.services import metrics as metrics_service
from app.services.rate_limit import check_rate_limit
from app.services.session_service import reconcile_abandoned_uploads
from app.utils.logging import configure_logging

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
    try:
        result = await asyncio.to_thread(_reconcile_uploads_on_startup)
        if result["removed"]:
            logger.info("Removed %d confirmed abandoned upload operation(s)", result["removed"])
    except Exception as exc:
        logger.warning("Upload recovery deferred (error_type=%s)", type(exc).__name__)

    # DB schema changes are now handled by Alembic migrations.
    logger.info("Application starting up. Ensure Alembic migrations are applied.")
    yield
    logger.info("Application shutting down.")


_docs_enabled = settings.ENABLE_API_DOCS or not is_remote_deployment(settings)
app = FastAPI(
    title="AutoML Agent API",
    description="Automated data analysis with an AI agent + English PDF reports",
    version="0.2.0",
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
    client_id = request.client.host if request.client else "unknown"
    if not check_rate_limit(
        path=request.url.path, method=request.method, client_id=client_id
    ):
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=429,
            content={"detail": "Too many requests. Please wait and try again."},
            headers={"Retry-After": "60"},
        )
    return await call_next(request)


@app.middleware("http")
async def security_headers(request, call_next):
    import uuid

    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    if len(request_id) > 128 or not all(c.isalnum() or c in "-_" for c in request_id):
        request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    response = await call_next(request)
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
    return response
install_error_handlers(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

app.include_router(router, prefix="/api")


@app.get("/")
async def root() -> dict:
    """Root endpoint."""
    return {
        "name": "AutoML Agent",
        "version": "0.2.0",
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
    return {"status": "healthy"}


@app.get("/ready")
async def readiness() -> dict:
    """Readiness: database, Redis lease store, and storage writability."""
    import asyncio
    from pathlib import Path

    from fastapi.responses import JSONResponse
    from sqlalchemy import text

    checks: dict[str, bool] = {}

    def check_db() -> bool:
        try:
            with SessionLocal() as db:
                db.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def check_redis() -> bool:
        try:
            from app.worker.worker import celery_app

            return bool(celery_app.backend.client.ping())
        except Exception:
            return False

    checks["database"] = await asyncio.to_thread(check_db)
    checks["redis"] = await asyncio.to_thread(check_redis)
    try:
        storage = Path(settings.STORAGE_DIR)
        storage.mkdir(parents=True, exist_ok=True)
        checks["storage"] = storage.is_dir()
    except Exception:
        checks["storage"] = False
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", "checks": checks},
    )
