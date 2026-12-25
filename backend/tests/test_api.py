"""Focused tests for FastAPI application and API router registration."""
from __future__ import annotations

import os

# Keep application imports local to the test environment; importing LiteLLM
# must not trigger its optional remote model-cost-map lookup.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from fastapi.routing import APIRoute

from app.main import app


def _api_routes() -> list:
    # FastAPI >= 0.140 wraps included routers lazily; expand them into
    # their effective route contexts (same path/methods surface).
    routes = []
    for route in app.routes:
        contexts = getattr(route, "effective_route_contexts", None)
        if callable(contexts):
            routes.extend(contexts())
        elif isinstance(route, APIRoute):
            routes.append(route)
    return routes


def test_main_application_imports_successfully() -> None:
    assert app.title == "AutoML Agent API"


def test_expected_api_routes_are_registered() -> None:
    paths = {route.path for route in _api_routes()}

    assert {
        "/api/sessions",
        "/api/sessions/{session_id}/feature-analysis",
        "/api/chat/{session_id}",
        "/api/runs/{run_id}",
        "/api/artifacts/{session_id}",
        "/api/auth/login",
        "/api/predict/{model_version_id}",
        "/health",
    } <= paths


def test_prediction_route_is_registered_exactly_once() -> None:
    prediction_routes = [
        route
        for route in _api_routes()
        if route.path == "/api/predict/{model_version_id}"
    ]

    assert len(prediction_routes) == 1
    assert "POST" in prediction_routes[0].methods
