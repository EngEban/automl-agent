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
    response = await call_next(request)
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


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "healthy"}
