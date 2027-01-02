"""
Health + configuration endpoints (useful for the frontend to bootstrap).
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from app import __version__
from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.schemas.agent import AgentConfig, ReportAgentAvailability
from app.services.desktop_launch import HEALTH_NONCE_HEADER, health_payload

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/", response_model=dict)
def health(request: Request) -> dict:
    # Same identity contract as the root /health the shell probes.
    return health_payload(
        settings, __version__, request.headers.get(HEALTH_NONCE_HEADER)
    )


@router.get("/agent/config", response_model=AgentConfig)
def agent_config(db: DB, current_user: CurrentUser) -> AgentConfig:
    """Report the current user's pipeline_agent provider assignment.

    Provider/model/API key are configured per-user via
    /api/settings/ai-providers, not via environment variables.
    """
    from app.services import provider_assignments

    provider = "not-configured"
    model = "not-configured"
    has_key = False
    try:
        result = provider_assignments.get_assignment(
            db, user_id=str(current_user.id), agent_role="pipeline_agent"
        )
        if result is not None:
            _, profile, _ = result
            provider = profile.provider_id
            model = profile.model_identifier
            has_key = profile.credential_configured
    except Exception as exc:
        # A broken lookup is not "not configured" (CR2-28).
        db.rollback()
        logger.error(
            "Agent config lookup failed (error_type=%s)", type(exc).__name__
        )
        raise HTTPException(
            status_code=503,
            detail={
                "code": "agent_config_unavailable",
                "message": "Agent configuration is temporarily unavailable.",
            },
        ) from None

    return AgentConfig(
        provider=provider,
        model=model,
        temperature=0.0,
        max_iterations=settings.AGENT_MAX_ITERATIONS,
        has_api_key=has_key,
        max_tool_calls=settings.AGENT_MAX_TOOL_CALLS,
        model_family_supports_tool_calling=True,
    )


@router.get("/report-agent/status", response_model=ReportAgentAvailability)
def report_agent_status(db: DB, current_user: CurrentUser) -> ReportAgentAvailability:
    if not settings.REPORT_AGENT_ENABLED:
        return ReportAgentAvailability(
            enabled=False,
            available=False,
            provider_assigned=False,
            provider_connected=False,
            reason="disabled",
        )

    from app.services.provider_assignments import get_assignment

    assignment = get_assignment(
        db, user_id=str(current_user.id), agent_role="report_agent",
    )
    if assignment is None:
        return ReportAgentAvailability(
            enabled=True,
            available=False,
            provider_assigned=False,
            provider_connected=False,
            reason="provider_not_assigned",
        )

    _, profile, _ = assignment
    connected = profile.connection_status == "connected"
    return ReportAgentAvailability(
        enabled=True,
        available=connected,
        provider_assigned=True,
        provider_connected=connected,
        reason="available" if connected else "connection_test_required",
    )


@router.get("/agent/tools", response_model=list[dict])
def agent_tools(current_user: CurrentUser) -> list[dict]:
    """Tool schemas are loaded lazily to avoid import-time coupling."""
    try:
        from app.agents.pipeline_agent.tools import get_tool_schemas
        schemas = get_tool_schemas()
        return [
            {
                "name": s["function"]["name"],
                "description": s["function"]["description"],
                "parameters": s["function"]["parameters"],
            }
            for s in schemas
        ]
    except Exception as exc:
        logger.error(
            "Agent tool schemas failed to load (error_type=%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "code": "agent_tools_unavailable",
                "message": "Agent tools are temporarily unavailable.",
            },
        ) from None