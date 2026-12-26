from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class DashboardActivityRead(BaseModel):
    id: str
    kind: Literal["dataset", "run", "model"]
    title: str
    detail: str
    created_at: datetime
    modality: Literal["tabular", "image"] = "tabular"


class DashboardRunRead(BaseModel):
    id: str
    session_id: str
    session_name: str
    status: str
    progress_percent: int
    created_at: datetime
    updated_at: datetime
    modality: Literal["tabular", "image"] = "tabular"


class DashboardSummaryRead(BaseModel):
    datasets_total: int
    datasets_by_modality: dict[str, int] = {}
    runs_total: int
    runs_completed: int
    runs_failed: int
    runs_active: int
    run_status_counts: dict[str, int]
    models_total: int
    activity: list[DashboardActivityRead]
    recent_runs: list[DashboardRunRead]
