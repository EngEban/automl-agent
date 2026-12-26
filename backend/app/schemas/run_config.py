"""Versioned schemas for critical free-form JSON columns (M-10).

``analysis_runs.config_json`` and artifact ``meta`` stay JSON in the
DB, but their critical keys now have an explicit, versioned shape
that creation paths validate. Unknown keys are preserved (forward
compatibility); known keys with wrong types are rejected.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RUN_CONFIG_SCHEMA_VERSION = 1

ExecutionKind = Literal[
    "agent", "standard_automl", "targetless", "image_classification",
    "legacy", "benchmark",
]


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = RUN_CONFIG_SCHEMA_VERSION
    execution_kind: ExecutionKind | None = None
    message: str | None = Field(default=None, max_length=20_000)
    mode: str | None = Field(default=None, max_length=32)
    report_mode: str | None = Field(default=None, max_length=32)


class ArtifactMeta(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = RUN_CONFIG_SCHEMA_VERSION
    run_id: str | None = Field(default=None, max_length=64)
    kind: str | None = Field(default=None, max_length=64)


def validate_run_config(config: dict | None) -> dict:
    """Validate + stamp schema_version; raises ValueError on bad types."""
    if config is None:
        return {"schema_version": RUN_CONFIG_SCHEMA_VERSION}
    if not isinstance(config, dict):
        raise ValueError("run config must be an object")
    parsed = RunConfig.model_validate(config)
    merged = dict(config)
    merged["schema_version"] = parsed.schema_version
    return merged
