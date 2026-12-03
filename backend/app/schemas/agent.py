"""
Pydantic schemas for agent introspection.
"""
from __future__ import annotations

from typing import Any
from typing import Literal

from pydantic import BaseModel


class ReportAgentAvailability(BaseModel):
    enabled: bool
    available: bool
    provider_assigned: bool
    provider_connected: bool
    reason: Literal[
        "disabled",
        "provider_not_assigned",
        "connection_test_required",
        "available",
    ]


class AgentConfig(BaseModel):
    """Current agent configuration (safe to expose — no key)."""
    provider: str
    model: str
    temperature: float
    max_iterations: int
    has_api_key: bool
    max_tool_calls: int = 12
    model_family_supports_tool_calling: bool = True
    supported_modes: list[str] = ["simple", "advanced"]
    advanced_options: list[str] = ["target_column", "task_type"]


class ToolInfo(BaseModel):
    """Description of one available tool."""
    name: str
    description: str
    parameters: dict[str, Any]
