"""
API router aggregator. Mounts every route module under /api.
"""
from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import (
    account,
    ai_providers,
    analysis,
    artifacts,
    auth,
    chat,
    dashboard,
    feature_selection,
    health,
    image_parity,
    model_registry,
    notebook_handoff,
    predict,
    prediction_history,
    runs,
    sessions,
    visualizations,
)

router = APIRouter()

# Auth (must be accessible without a token)
router.include_router(auth.router, prefix="/auth", tags=["auth"])
router.include_router(account.router, prefix="/auth/account", tags=["account"])

# Ops / diagnostics
router.include_router(health.router, prefix="/health", tags=["health"])

# Protected routes (these require a valid token)
router.include_router(dashboard.router, prefix="/dashboard", tags=["dashboard"])
router.include_router(sessions.router, prefix="/sessions", tags=["sessions"])
router.include_router(image_parity.router, tags=["image-automl"])
router.include_router(chat.router, prefix="/chat", tags=["chat"])
router.include_router(artifacts.router, prefix="/artifacts", tags=["artifacts"])
router.include_router(analysis.router, prefix="/analysis", tags=["analysis"])
router.include_router(runs.router, prefix="/runs", tags=["runs"])
router.include_router(
    feature_selection.router,
    prefix="/feature-selection",
    tags=["feature-selection"],
)
router.include_router(model_registry.router, prefix="/models", tags=["model-registry"])
router.include_router(predict.router, prefix="/predict", tags=["predict"])
router.include_router(
    prediction_history.router,
    prefix="/prediction-history",
    tags=["prediction-history"],
)
router.include_router(visualizations.router, prefix="/visualizations", tags=["visualizations"])
router.include_router(
    ai_providers.router,
    prefix="/settings/ai-providers",
    tags=["ai-providers"],
)
router.include_router(
    notebook_handoff.router,
    prefix="/notebook-handoff",
    tags=["notebook-handoff"],
)
