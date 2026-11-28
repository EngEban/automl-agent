from __future__ import annotations

from fastapi import APIRouter, Query

from app.api.deps import CurrentUser, DB
from app.schemas.dashboard import DashboardSummaryRead
from app.services.dashboard_service import get_dashboard_summary

router = APIRouter()


@router.get("/summary", response_model=DashboardSummaryRead)
def dashboard_summary(
    db: DB,
    current_user: CurrentUser,
    activity_limit: int = Query(default=10, ge=1, le=20),
) -> DashboardSummaryRead:
    """Return aggregate statistics and a bounded activity feed for this user."""
    summary = get_dashboard_summary(
        db,
        user_id=str(current_user.id),
        activity_limit=activity_limit,
    )
    return DashboardSummaryRead.model_validate(summary)
