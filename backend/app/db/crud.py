"""
CRUD helpers. Keep thin; business logic belongs in services/agent.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import String, cast, func, or_, select
from sqlalchemy.orm import Session as DBSession

from app.db.models import (
    AnalysisRun,
    AnalysisPlan,
    Artifact,
    DatasetSource,
    Experiment,
    Message,
    ModelVersion,
    Operation,
    RunEvent,
    Session,
    SessionRecentUsage,
    User,
)
from app.core.run_lifecycle import ACTIVE_RUN_STATUSES, transition_run_status
from app.core.source_url import sanitize_source_path

# ==========================================
# USER
# ==========================================
def get_user_by_email(db: DBSession, email: str) -> Optional[User]:
    return db.query(User).filter(User.email == email.strip().casefold()).first()

def create_user(db: DBSession, **kwargs) -> User:
    obj = User(**kwargs)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj

def update_user(db: DBSession, user_id: str, **updates) -> Optional[User]:
    obj = db.get(User, user_id)
    if obj is None:
        return None
    for key, value in updates.items():
        setattr(obj, key, value)
    db.commit()
    db.refresh(obj)
    return obj

# ==========================================
# SESSION
# ==========================================
def create_session(db: DBSession, *, commit: bool = True, **kwargs) -> Session:
    if "source_path" in kwargs:
        kwargs["source_path"] = sanitize_source_path(kwargs["source_path"])
    obj = Session(**kwargs)
    db.add(obj)
    try:
        db.flush()
        from app.services.dataset_version_service import ensure_current_version
        ensure_current_version(db, obj)
        if commit:
            db.commit()
        else:
            db.flush()
        db.refresh(obj)
        return obj
    except Exception:
        db.rollback()
        raise

def get_session(db: DBSession, session_id: str) -> Optional[Session]:
    try:
        return db.get(Session, session_id)
    except Exception:
        return None


def get_session_for_update(db: DBSession, session_id: str) -> Optional[Session]:
    """Lock a session row while creating its next run to serialize dispatch."""
    stmt = select(Session).where(Session.id == session_id).with_for_update()
    return db.scalars(stmt).first()

def list_sessions(
    db: DBSession,
    user_id: str,
    limit: int = 50,
    offset: int = 0,
    search: str | None = None,
    archived_only: bool = False,
    modality: str | None = None,
    source_type: str | None = None,
) -> list[Session]:
    stmt = (
        select(Session)
        .where(Session.user_id == user_id)
        # id tiebreaker keeps pagination stable when timestamps collide.
        .order_by(Session.created_at.desc(), Session.id.desc())
        .limit(limit)
        .offset(offset)
    )
    stmt = stmt.where(
        Session.archived_at.is_not(None)
        if archived_only
        else Session.archived_at.is_(None)
    )
    if modality:
        stmt = stmt.where(Session.modality == modality)
    if source_type:
        stmt = stmt.where(Session.source_type == source_type)
    if search:
        escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        stmt = stmt.where(
            or_(
                Session.name.ilike(pattern, escape="\\"),
                Session.source_type.ilike(pattern, escape="\\"),
                cast(Session.id, String).ilike(pattern, escape="\\"),
            )
        )
    return list(db.scalars(stmt))


def count_sessions(
    db: DBSession,
    user_id: str,
    search: str | None = None,
    archived_only: bool = False,
    modality: str | None = None,
    source_type: str | None = None,
) -> int:
    from sqlalchemy import func as _func

    stmt = select(_func.count(Session.id)).where(Session.user_id == user_id)
    stmt = stmt.where(
        Session.archived_at.is_not(None)
        if archived_only
        else Session.archived_at.is_(None)
    )
    if modality:
        stmt = stmt.where(Session.modality == modality)
    if source_type:
        stmt = stmt.where(Session.source_type == source_type)
    if search:
        escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        stmt = stmt.where(
            or_(
                Session.name.ilike(pattern, escape="\\"),
                Session.source_type.ilike(pattern, escape="\\"),
                cast(Session.id, String).ilike(pattern, escape="\\"),
            )
        )
    return int(db.scalar(stmt) or 0)


def list_recommended_sessions(
    db: DBSession, user_id: str, limit: int = 5
) -> list[Session]:
    stmt = (
        select(Session)
        .join(
            SessionRecentUsage,
            (SessionRecentUsage.session_id == Session.id)
            & (SessionRecentUsage.user_id == Session.user_id),
        )
        .where(
            Session.user_id == user_id,
            SessionRecentUsage.user_id == user_id,
            Session.archived_at.is_(None),
            SessionRecentUsage.last_used_at.is_not(None),
            or_(
                SessionRecentUsage.dismissed_at.is_(None),
                SessionRecentUsage.dismissed_at < SessionRecentUsage.last_used_at,
            ),
        )
        .order_by(
            SessionRecentUsage.last_used_at.desc(),
            Session.id.asc(),
        )
        .limit(min(max(limit, 1), 5))
    )
    return list(db.scalars(stmt))


def use_session(db: DBSession, user_id: str, session_id: str) -> Optional[Session]:
    """Record an owner selecting a session and restore it to recent suggestions."""
    owned = db.scalars(
        select(Session)
        .where(Session.id == session_id, Session.user_id == user_id)
        .with_for_update()
    ).first()
    if owned is None:
        return None
    if owned.archived_at is not None:
        db.rollback()
        return None

    usage = db.scalars(
        select(SessionRecentUsage)
        .where(
            SessionRecentUsage.user_id == user_id,
            SessionRecentUsage.session_id == session_id,
        )
        .with_for_update()
    ).first()
    now = datetime.now(timezone.utc)
    if usage is None:
        usage = SessionRecentUsage(
            user_id=user_id,
            session_id=session_id,
            last_used_at=now,
            dismissed_at=None,
        )
        db.add(usage)
    else:
        usage.last_used_at = now
        usage.dismissed_at = None
    db.commit()
    db.refresh(owned)
    return owned


def dismiss_session_recent(
    db: DBSession, user_id: str, session_id: str
) -> Optional[bool]:
    """Dismiss recent state for an owned session without deleting its data."""
    owned = db.scalars(
        select(Session)
        .where(Session.id == session_id, Session.user_id == user_id)
    ).first()
    if owned is None:
        return None

    usage = db.scalars(
        select(SessionRecentUsage)
        .where(
            SessionRecentUsage.user_id == user_id,
            SessionRecentUsage.session_id == session_id,
        )
        .with_for_update()
    ).first()
    if usage is None:
        return False
    usage.dismissed_at = datetime.now(timezone.utc)
    db.commit()
    return True


def update_session(db: DBSession, session_id: str, **updates) -> Optional[Session]:
    try:
        obj = db.get(Session, session_id)
        if obj is None:
            return None
        for key, value in updates.items():
            setattr(obj, key, value)
        db.commit()
        db.refresh(obj)
        return obj
    except Exception:
        db.rollback()
        return None

def delete_session(db: DBSession, session_id: str) -> bool:
    try:
        obj = db.get(Session, session_id)
        if obj is None:
            return False
        db.delete(obj)
        db.commit()
        return True
    except Exception:
        db.rollback()
        return False

# ==========================================
# MESSAGE
# ==========================================
def create_message(db: DBSession, **kwargs) -> Message:
    obj = Message(**kwargs)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj

def list_messages(db: DBSession, session_id: str, limit: int = 200) -> list[Message]:
    stmt = (
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
        .limit(limit)
    )
    return list(db.scalars(stmt))

# ==========================================
# OPERATION
# ==========================================
def create_operation(db: DBSession, **kwargs) -> Operation:
    obj = Operation(**kwargs)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj

def list_operations(db: DBSession, session_id: str) -> list[Operation]:
    stmt = (
        select(Operation)
        .where(Operation.session_id == session_id)
        .order_by(Operation.created_at.asc())
    )
    return list(db.scalars(stmt))

# ==========================================
# ARTIFACT
# ==========================================
def create_artifact(db: DBSession, **kwargs) -> Artifact:
    obj = Artifact(**kwargs)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj

def list_artifacts(db: DBSession, session_id: str) -> list[Artifact]:
    stmt = (
        select(Artifact)
        .where(Artifact.session_id == session_id)
        .order_by(Artifact.created_at.asc())
    )
    return list(db.scalars(stmt))

# ==========================================
# ANALYSIS RUN
# ==========================================
def create_run(db: DBSession, **kwargs) -> AnalysisRun:
    if not kwargs.get('dataset_version_id') and kwargs.get('session_id'):
        session = db.get(Session, kwargs['session_id'])
        if session is not None:
            from app.services.dataset_version_service import ensure_current_version
            kwargs['dataset_version_id'] = ensure_current_version(db, session).id
    obj = AnalysisRun(**kwargs)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj

def get_run(db: DBSession, run_id: str) -> Optional[AnalysisRun]:
    try:
        return db.get(AnalysisRun, run_id)
    except Exception:
        return None


def get_run_by_task_id(db: DBSession, task_id: str) -> Optional[AnalysisRun]:
    """Resolve one Celery task to its persisted owner/session record.

    Duplicate task IDs are treated as ambiguous and fail closed.
    """
    stmt = select(AnalysisRun).where(AnalysisRun.task_id == task_id).limit(2)
    matches = list(db.scalars(stmt).all())
    return matches[0] if len(matches) == 1 else None

def update_run(
    db: DBSession,
    run_id: str,
    *,
    commit: bool = True,
    **updates,
) -> Optional[AnalysisRun]:
    obj = db.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.id == run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).first()
    if obj is None:
        return None
    new_status = updates.pop("status", None)
    if new_status is not None:
        transition_run_status(obj, new_status)
    if "progress_percent" in updates:
        requested_progress = max(0, min(100, int(updates["progress_percent"])))
        updates["progress_percent"] = max(
            int(obj.progress_percent or 0), requested_progress
        )
    for key, value in updates.items():
        setattr(obj, key, value)
    if commit:
        db.commit()
        db.refresh(obj)
    else:
        db.flush()
    return obj


def get_run_by_idempotency_key(
    db: DBSession,
    requested_by: str,
    idempotency_key: str,
) -> Optional[AnalysisRun]:
    stmt = select(AnalysisRun).where(
        AnalysisRun.requested_by == requested_by,
        AnalysisRun.idempotency_key == idempotency_key,
    )
    return db.scalars(stmt).first()


def get_active_run_for_session(
    db: DBSession,
    session_id: str,
    requested_by: str,
) -> Optional[AnalysisRun]:
    stmt = (
        select(AnalysisRun)
        .where(
            AnalysisRun.session_id == session_id,
            AnalysisRun.requested_by == requested_by,
            AnalysisRun.status.in_(ACTIVE_RUN_STATUSES),
        )
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
        .limit(1)
    )
    return db.scalars(stmt).first()

def count_active_runs_for_user(db: DBSession, requested_by: str) -> int:
    return int(db.scalar(
        select(func.count()).select_from(AnalysisRun).where(
            AnalysisRun.requested_by == requested_by,
            AnalysisRun.status.in_(ACTIVE_RUN_STATUSES),
        )
    ) or 0)


def reconcile_orphaned_queued_runs(
    db: DBSession,
    session_id: str,
    requested_by: str,
) -> list[AnalysisRun]:
    """Move queued records that have no Celery task ID out of active lifecycle."""
    stmt = (
        select(AnalysisRun)
        .where(
            AnalysisRun.session_id == session_id,
            AnalysisRun.requested_by == requested_by,
            AnalysisRun.status == "queued",
            AnalysisRun.task_id.is_(None),
        )
        .with_for_update()
    )
    runs = list(db.scalars(stmt).all())
    for run in runs:
        transition_run_status(run, "failed")
        run.error_code = "task_dispatch_failed"
        run.error_message = "The run was never dispatched to Celery."
        run.message = run.error_message
        run.current_step = "dispatch"
    if runs:
        db.commit()
    return runs

def sweep_stale_queued_runs(
    db: DBSession,
    *,
    requested_by: str,
    older_than_seconds: int,
    limit: int = 100,
    now: datetime | None = None,
) -> list[AnalysisRun]:
    """Fail owner-scoped queued runs that were never dispatched and are stale.

    Only runs with no Celery task ID are touched, so a live or recoverable
    execution (which always carries a task ID and a Redis lease) can never be
    failed by this sweeper. Rows are locked before transition.
    """
    from datetime import timedelta

    cutoff = (now or datetime.now(timezone.utc)) - timedelta(seconds=older_than_seconds)
    stmt = (
        select(AnalysisRun)
        .where(
            AnalysisRun.requested_by == requested_by,
            AnalysisRun.status == "queued",
            AnalysisRun.task_id.is_(None),
            AnalysisRun.created_at < cutoff,
        )
        .order_by(AnalysisRun.created_at.asc())
        .limit(max(1, min(limit, 500)))
        .with_for_update()
    )
    runs = list(db.scalars(stmt).all())
    for run in runs:
        transition_run_status(run, "failed")
        run.error_code = "task_dispatch_failed"
        run.error_message = "The run was never dispatched to Celery."
        run.message = run.error_message
        run.current_step = "dispatch"
        run.finished_at = now or datetime.now(timezone.utc)
    if runs:
        db.commit()
    return runs


def list_runs_for_session(db: DBSession, session_id: str) -> list[AnalysisRun]:
    stmt = (
        select(AnalysisRun)
        .where(AnalysisRun.session_id == session_id)
        .order_by(AnalysisRun.created_at.desc())
    )
    return list(db.scalars(stmt))

def get_latest_run_for_session(db: DBSession, session_id: str) -> Optional[AnalysisRun]:
    stmt = (
        select(AnalysisRun)
        .where(AnalysisRun.session_id == session_id)
        .order_by(AnalysisRun.created_at.desc())
        .limit(1)
    )
    return db.scalars(stmt).first()

# ==========================================
# RUN EVENT (SSE)
# ==========================================
def create_event(db: DBSession, *, commit: bool = True, **kwargs) -> RunEvent:
    """Compatibility entry point; events must use the locked run append path."""
    run_id = kwargs.pop("run_id")
    event_type = kwargs.pop("event_type")
    from app.services.run_service import emit_event

    return emit_event(
        db,
        run_id,
        event_type,
        step=kwargs.pop("step", None),
        progress=kwargs.pop("progress_percent", 0),
        message=kwargs.pop("message", None),
        payload=kwargs.pop("payload", None),
    )


def get_event_for_run(db: DBSession, run_id: str, event_id: str) -> Optional[RunEvent]:
    stmt = select(RunEvent).where(
        RunEvent.id == event_id,
        RunEvent.run_id == run_id,
    )
    return db.scalars(stmt).first()


def get_latest_event_sequence(db: DBSession, run_id: str) -> int:
    return int(
        db.scalar(
            select(func.max(RunEvent.sequence)).where(RunEvent.run_id == run_id)
        )
        or 0
    )


def list_events_after(
    db: DBSession,
    run_id: str,
    *,
    after_event_id: str | None = None,
    limit: int = 100,
) -> list[RunEvent]:
    stmt = select(RunEvent).where(RunEvent.run_id == run_id)
    if after_event_id is not None:
        cursor = get_event_for_run(db, run_id, after_event_id)
        if cursor is None:
            raise ValueError("Event cursor does not belong to this run.")
        stmt = stmt.where(RunEvent.sequence > cursor.sequence)
    stmt = stmt.order_by(RunEvent.sequence.asc()).limit(limit)
    return list(db.scalars(stmt))


def list_event_page(
    db: DBSession,
    run_id: str,
    *,
    cursor: str | None = None,
    limit: int = 50,
) -> list[RunEvent]:
    return list_events_after(
        db,
        run_id,
        after_event_id=cursor,
        limit=limit,
    )


def list_events_for_run(db: DBSession, run_id: str, limit: int = 100) -> list[RunEvent]:
    """Compatibility helper, now ordered deterministically."""
    stmt = (
        select(RunEvent)
        .where(RunEvent.run_id == run_id)
        .order_by(RunEvent.sequence.asc())
        .limit(limit)
    )
    return list(db.scalars(stmt))

# ==========================================
# EXPERIMENT
# ==========================================
def create_experiment(db: DBSession, *, commit: bool = True, **kwargs) -> Experiment:
    if not kwargs.get('dataset_version_id') and kwargs.get('run_id'):
        run = db.get(AnalysisRun, kwargs['run_id'])
        if run is not None:
            kwargs['dataset_version_id'] = run.dataset_version_id
    obj = Experiment(**kwargs)
    db.add(obj)
    if commit:
        db.commit()
        db.refresh(obj)
    else:
        db.flush()
    return obj

def get_experiment(db: DBSession, experiment_id: str) -> Optional[Experiment]:
    return db.get(Experiment, experiment_id)

# ==========================================
# MODEL VERSION (REGISTRY)
# ==========================================
def create_model_version(db: DBSession, *, commit: bool = True, **kwargs) -> ModelVersion:
    obj = ModelVersion(**kwargs)
    db.add(obj)
    if commit:
        db.commit()
        db.refresh(obj)
    else:
        db.flush()
    return obj

def next_model_version(
    db: DBSession,
    *,
    session_id: str,
    model_name: str,
    task_type: str,
    target_column: str,
) -> int:
    # Serialize registrations for a dataset so concurrent runs cannot assign
    # the same family version number.
    db.execute(
        select(Session.id).where(Session.id == session_id).with_for_update()
    ).scalar_one()
    latest = db.scalar(
        select(func.max(ModelVersion.version))
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .where(
            Experiment.session_id == session_id,
            ModelVersion.model_name == model_name,
            Experiment.config_json["task_type"].as_string() == task_type,
            Experiment.config_json["target"].as_string() == target_column,
        )
    )
    return int(latest or 0) + 1

def get_model_version(db: DBSession, model_version_id: str) -> Optional[ModelVersion]:
    return db.get(ModelVersion, model_version_id)

def list_model_versions(db: DBSession, session_id: str) -> list[ModelVersion]:
    stmt = (
        select(ModelVersion)
        .join(Experiment)
        .where(Experiment.session_id == session_id)
        .order_by(ModelVersion.created_at.desc())
    )
    return list(db.scalars(stmt))

# ==========================================
# ANALYSIS PLAN (PHASE 4)
# ==========================================
def create_plan(db: DBSession, **kwargs) -> AnalysisPlan:
    obj = AnalysisPlan(**kwargs)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj

def get_plan(db: DBSession, plan_id: str) -> Optional[AnalysisPlan]:
    try:
        return db.get(AnalysisPlan, plan_id)
    except Exception:
        return None

def get_latest_plan_for_run(db: DBSession, run_id: str) -> Optional[AnalysisPlan]:
    stmt = (
        select(AnalysisPlan)
        .where(AnalysisPlan.run_id == run_id)
        .order_by(AnalysisPlan.created_at.desc())
        .limit(1)
    )
    return db.scalars(stmt).first()

def update_plan(db: DBSession, plan_id: str, **updates) -> Optional[AnalysisPlan]:
    obj = db.get(AnalysisPlan, plan_id)
    if obj is None:
        return None
    for key, value in updates.items():
        setattr(obj, key, value)
    db.commit()
    db.refresh(obj)
    return obj

# ==========================================
# DATASET SOURCE (PHASE 5)
# ==========================================
def create_dataset_source(db: DBSession, **kwargs) -> DatasetSource:
    obj = DatasetSource(**kwargs)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj
