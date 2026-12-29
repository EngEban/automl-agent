from __future__ import annotations

import asyncio
import json
import threading
import logging
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
    model_validator,
)
from sse_starlette.sse import EventSourceResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.core.run_lifecycle import ACTIVE_RUN_STATUSES, InvalidRunTransition, TERMINAL_RUN_STATUSES
from app.db import crud
from app.db.models import Experiment
from app.db.session import SessionLocal
from app.schemas.run import (
    AnalysisRunRead,
    RunHistoryPageRead,
)
from app.schemas.execution_configuration import (
    ExecutionConfiguration,
    ExecutionNeedsInput,
    ExecutionOptions,
    TargetlessExecutionConfiguration,
    TargetlessExecutionOptions,
    TargetlessExecutionResultRead,
)
from app.schemas.execution_planning import (
    ExecutionPlanRequest,
    ExecutionPlanResponse,
)
from app.schemas.targetless_composition import CompositionProvenance, TargetlessCompositionConfiguration
from app.services.account_service import AccountServiceError, lock_active_user
from app.services.core_execution_service import load_dataset
from app.services.execution_configuration import (
    validate_execution_configuration,
    validate_targetless_execution_configuration,
)
from app.services.execution_planning_service import (
    ExecutionPlanningError,
    generate_execution_plan,
)
from app.services.execution_provenance import (
    PlanningReceiptError,
    canonical_configuration_digest,
    new_execution_provenance,
    public_execution_provenance,
    verify_planning_approval_receipt,
)
from app.services.run_lease import LeaseStoreUnavailable, inspect_execution_lease
from app.services.run_history import list_run_history as query_run_history
from app.services.run_public_view import to_public_run_event, to_public_run_status
from app.services.run_replay import RERUNNABLE_STATUSES, reusable_agent_request, reusable_image_config
from app.services.run_service import (
    emit_event,
    reconcile_run_task_state,
    request_cancellation,
    provider_attributions_from_config,
    revert_queued_to_waiting,
    schedule_queued_dispatch_retry,
)
from app.schemas.image_classification import ImageTrainingConfig
from app.services.image_run_service import ImageRunError, queue_image_training_run
from app.tasks.analyze import analyze_dataset
from app.tasks.agent_tasks import run_agent_task
from app.tasks.image_tasks import run_image_training_task
from app.tasks.standard_tasks import run_standard_automl_task
from app.tasks.targetless_tasks import run_targetless_task

logger = logging.getLogger(__name__)
router = APIRouter()
_EVENT_PAGE_SIZE = 100


def _sse_poll_delay(idle_polls: int) -> float:
    """Idle SSE backoff (P-08): fast right after activity, doubling
    to the configured ceiling while no events arrive."""
    initial = float(settings.SSE_POLL_INITIAL_SECONDS)
    ceiling = max(initial, float(settings.SSE_POLL_MAX_SECONDS))
    return min(ceiling, initial * (2 ** min(idle_polls, 16)))
# Per-user SSE stream registry (M-05): bounds concurrent polling
# streams in this process; each stream also has a max duration and
# periodically re-validates the server session.
_sse_lock = threading.Lock()
_sse_streams: dict[str, int] = {}


def _sse_acquire(user_id: str) -> bool:
    with _sse_lock:
        count = _sse_streams.get(user_id, 0)
        if count >= settings.SSE_MAX_STREAMS_PER_USER:
            return False
        _sse_streams[user_id] = count + 1
        return True


def _sse_release(user_id: str) -> None:
    with _sse_lock:
        count = _sse_streams.get(user_id, 0) - 1
        if count <= 0:
            _sse_streams.pop(user_id, None)
        else:
            _sse_streams[user_id] = count


def _sse_revalidation_session_id(request, user_id: str) -> str | None:
    """Server-session id of the credential that authorized this stream.

    Fresh-review L1: token precedence must match ``get_current_user``
    (deps.py) -- an explicit Bearer credential wins over the ambient
    access cookie. The stream previously read the cookie first, so
    with both present it revalidated a *different* session than the
    one that authorized the request: revoking the authorizing
    session did not close the stream, and revoking the cookie
    session closed a stream it never authorized. The payload must
    also belong to the authorized user and be an access token.
    """
    from app.api.csrf import ACCESS_COOKIE
    from app.services.auth_service import decode_token

    headers = getattr(request, "headers", {}) or {}
    cookies = getattr(request, "cookies", {}) or {}
    authorization = headers.get("authorization") or ""
    token = None
    if authorization.lower().startswith("bearer "):
        token = authorization[7:].strip() or None
    if not token:
        token = cookies.get(ACCESS_COOKIE)
    if not token:
        return None
    payload = decode_token(token)
    if (
        not payload
        or payload.get("type") != "access"
        or str(payload.get("sub")) != str(user_id)
    ):
        return None
    sid = payload.get("sid")
    return sid if isinstance(sid, str) and sid else None


def _session_still_valid(user_id: str, session_id: str | None) -> bool:
    # No captured session id means revalidation cannot prove the
    # authorizing session is alive (deps rejects sid-less access
    # tokens), so fail closed instead of streaming forever.
    if not session_id:
        return False
    from app.db.models import RefreshSession, User

    db = SessionLocal()
    try:
        user = db.get(User, user_id)
        if user is None or not user.is_active or user.deactivated_at is not None:
            return False
        row = db.get(RefreshSession, session_id)
        if (
            row is None
            or str(row.user_id) != str(user_id)
            or row.revoked_at is not None
        ):
            return False
        expires = row.expires_at
        if expires.tzinfo is None:
            from datetime import timezone as _tz

            expires = expires.replace(tzinfo=_tz.utc)
        from datetime import datetime, timezone

        return expires > datetime.now(timezone.utc)
    finally:
        db.close()
_MAX_QUEUED_DISPATCH_RETRIES = 3


class PlanApprovalRequest(BaseModel):
    plan_id: str = Field(min_length=36, max_length=36)

    @field_validator("plan_id")
    @classmethod
    def plan_id_must_be_uuid(cls, value: str) -> str:
        try:
            return str(uuid.UUID(value))
        except (ValueError, TypeError):
            raise ValueError("plan_id must be a valid UUID") from None


class RerunAcceptedResponse(BaseModel):
    run_id: str
    status: str = "queued"
    status_url: str


class StandardRunAcceptedResponse(BaseModel):
    run_id: str
    status: str = "queued"
    status_url: str


class TargetlessRunAcceptedResponse(BaseModel):
    run_id: str
    status: str = "queued"
    status_url: str


class ImageRunAcceptedResponse(BaseModel):
    run_id: str
    status: str = "queued"
    status_url: str


class ImageRunRequest(BaseModel):
    """Image training controls; class order/fingerprint are pinned server-side."""

    model_config = ConfigDict(extra="forbid")

    session_id: StrictStr = Field(min_length=1, max_length=128)
    config: ImageTrainingConfig = Field(default_factory=ImageTrainingConfig)

    @field_validator("session_id")
    @classmethod
    def session_id_must_be_uuid(cls, value: str) -> str:
        try:
            return str(uuid.UUID(value))
        except (ValueError, TypeError, AttributeError):
            raise ValueError("session_id must be a valid UUID") from None


class StandardRunRequest(BaseModel):
    """User-selected controls resolved into a canonical config on the server."""

    model_config = ConfigDict(extra="forbid")

    session_id: StrictStr = Field(min_length=1, max_length=128)
    options: ExecutionOptions | None = None
    execution_configuration: ExecutionConfiguration | None = None
    planning_approval_token: StrictStr | None = Field(default=None, max_length=8192)

    @model_validator(mode="after")
    def reject_conflicting_configuration_inputs(self):
        if self.options is not None and self.execution_configuration is not None:
            raise ValueError(
                "Provide either manual options or an approved execution configuration, not both."
            )
        if self.execution_configuration is None and self.planning_approval_token is not None:
            raise ValueError("A planning approval token requires an execution configuration.")
        if self.execution_configuration is not None and self.planning_approval_token is None:
            raise ValueError("An AI-approved execution configuration requires its planning approval token.")
        return self


class TargetlessRunRequest(BaseModel):
    """Explicit targetless request; never inferred from a missing target."""

    model_config = ConfigDict(extra="forbid")

    session_id: StrictStr = Field(min_length=1, max_length=128)
    execution_configuration: TargetlessExecutionOptions | TargetlessCompositionConfiguration

    @field_validator("execution_configuration", mode="before")
    @classmethod
    def fill_composition_limits(cls, value):
        if isinstance(value, dict) and value.get("operation_kind") == "targetless_composition" and "resource_limits" not in value:
            from app.services.execution_configuration import _targetless_resource_limits

            return {**value, "resource_limits": _targetless_resource_limits().model_dump(mode="json")}
        return value

    @field_validator("session_id")
    @classmethod
    def session_id_must_be_uuid(cls, value: str) -> str:
        try:
            return str(uuid.UUID(value))
        except (ValueError, TypeError, AttributeError):
            raise ValueError("session_id must be a valid UUID") from None


def _public_composition_provenance(config, run):
    raw = config.get("composition_provenance")
    if not isinstance(raw, dict):
        return None
    try:
        result = CompositionProvenance.model_validate(raw)
    except (TypeError, ValueError):
        return None
    return result if result.run_id == str(run.id) and result.session_id == str(run.session_id) else None


def _require_tabular_session(session, operation: str) -> None:
    if getattr(session, "modality", "tabular") == "image":
        raise HTTPException(
            status_code=422,
            detail={
                "code": "modality_mismatch",
                "message": (
                    f"{operation} applies to tabular datasets only. "
                    "Use the image training controls for this image dataset."
                ),
            },
        )


# --- Run creation lock discipline (fresh-review M4) ---
#
# Standard/targetless creation used to take the user + session row
# locks first and hold them across dataset loading and configuration
# validation (pickle read / source re-download, frame-wide checks),
# blocking account/session mutations for the whole load. Creation
# now: (1) preflights ownership/archive/modality with plain reads
# and snapshots the fields validation depends on, (2) reconciles
# orphaned queued runs in one short locked phase, (3) loads and
# validates unlocked, and (4) rechecks everything -- active user,
# archived/modality, snapshot unchanged, idempotency, active-run
# and quota -- under a short final lock before inserting the run.
# A dataset that changed during the unlocked load is a 409 retry,
# never a run validated against a stale frame.


def _run_session_snapshot(session):
    from types import SimpleNamespace

    return SimpleNamespace(
        id=str(session.id),
        target_column=session.target_column,
        modality=getattr(session, "modality", "tabular"),
        current_dataset_version_id=(
            str(session.current_dataset_version_id)
            if getattr(session, "current_dataset_version_id", None)
            else None
        ),
        source_path=getattr(session, "source_path", None),
    )


def _preflight_run_session(db, session_id: str, user_id: str, operation: str):
    """Unlocked ownership/archive/modality check + field snapshot."""
    from app.db.models import User

    user = db.get(User, str(user_id))
    if user is None or not user.is_active or user.deactivated_at is not None:
        raise HTTPException(status_code=403, detail="This account is not active.")
    session = crud.get_session(db, session_id)
    if session is None or str(session.user_id) != str(user_id):
        raise HTTPException(status_code=404, detail="Session not found")
    if session.archived_at is not None:
        raise HTTPException(
            status_code=409,
            detail="Restore this archived dataset before starting a new analysis.",
        )
    _require_tabular_session(session, operation)
    snapshot = _run_session_snapshot(session)
    # End the read transaction so no connection/lock is held across
    # the dataset load that follows.
    db.rollback()
    return snapshot


def _lock_run_creation(db, snapshot, user_id: str, operation: str):
    """Short final lock: active user + session, snapshot rechecked."""
    try:
        lock_active_user(db, str(user_id))
    except AccountServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
    from app.api.routes.chat import lock_active_session_for_new_analysis

    session = lock_active_session_for_new_analysis(db, snapshot.id, str(user_id))
    _require_tabular_session(session, operation)
    current = _run_session_snapshot(session)
    if (
        current.target_column != snapshot.target_column
        or current.modality != snapshot.modality
        or current.current_dataset_version_id
        != snapshot.current_dataset_version_id
        or current.source_path != snapshot.source_path
    ):
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail={
                "code": "dataset_changed",
                "message": (
                    "The dataset changed while the run was being "
                    "prepared. Retry to validate against the current "
                    "dataset."
                ),
            },
        )
    return session


def _reconcile_orphaned_runs_locked(db, snapshot, user_id: str, operation: str) -> None:
    """Fail never-dispatched queued runs in one short locked phase."""
    _lock_run_creation(db, snapshot, user_id, operation)
    orphaned_runs = crud.reconcile_orphaned_queued_runs(
        db, snapshot.id, str(user_id)
    )
    for orphaned in orphaned_runs:
        emit_event(
            db,
            orphaned.id,
            "run.failed",
            step="dispatch",
            progress=int(orphaned.progress_percent or 0),
            message="The run was never dispatched to Celery.",
            payload={"error_code": "task_dispatch_failed"},
        )
        crud.update_session(db, snapshot.id, status="failed")
    # Reconcile/emit/update commit (releasing the locks); when there
    # were no orphans the lock transaction is still open -- end it
    # either way so the load that follows is unlocked.
    db.rollback()


def _raise_if_active_run(db, session_id: str, user_id: str) -> None:
    active_run = crud.get_active_run_for_session(db, session_id, str(user_id))
    if active_run is not None:
        detail = {
            "message": "An analysis is already active for this dataset.",
            "run_id": active_run.id,
            "status_url": f"/api/runs/{active_run.id}",
        }
        # Release any final-phase locks before raising (M4).
        db.rollback()
        raise HTTPException(status_code=409, detail=detail)


def _owned_run(run_id: str, db, current_user):
    run = crud.get_run(db, run_id)
    if run is None or str(run.requested_by) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Run not found")
    return run


def _uuid_cursor(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    try:
        return str(uuid.UUID(value.strip()))
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid event cursor") from None



def _enforce_active_run_quota(db, user_id: str) -> None:
    # Storage quota is checked before a run starts, not only at the
    # next import (H-04): run artifacts count toward the same ceiling.
    from app.services.session_service import (
        DatasetQuotaExceeded,
        assert_storage_headroom,
    )

    try:
        assert_storage_headroom(db, user_id)
    except DatasetQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    if crud.count_active_runs_for_user(db, user_id) >= settings.MAX_ACTIVE_RUNS_PER_USER:
        raise HTTPException(
            status_code=429,
            detail="Too many active analysis runs. Wait for one to finish or cancel it.",
        )

@router.post("/standard/plan", response_model=ExecutionPlanResponse)
def plan_standard_execution(
    payload: ExecutionPlanRequest,
    db: DB,
    current_user: CurrentUser,
) -> ExecutionPlanResponse:
    """Generate and validate a Standard AutoML proposal without creating a run.

    CR2-02: planning is read-only, so it must not hold user/session row
    locks (or a pooled connection) across dataset loading and the LLM
    call. Ownership/archive/active checks are plain reads; the actual
    run creation re-checks under lock, so a race here can only produce
    a proposal for a just-archived dataset, never an execution.
    """
    from types import SimpleNamespace

    from app.db.models import User

    user = db.get(User, str(current_user.id))
    if user is None or not user.is_active or user.deactivated_at is not None:
        raise HTTPException(status_code=403, detail="This account is not active.")
    session_row = crud.get_session(db, payload.session_id)
    if session_row is None or str(session_row.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    if session_row.archived_at is not None:
        raise HTTPException(
            status_code=409,
            detail="Restore this archived dataset before starting a new analysis.",
        )
    _require_tabular_session(session_row, "Standard AutoML planning")
    session = SimpleNamespace(
        id=str(session_row.id),
        target_column=session_row.target_column,
        task_type=session_row.task_type,
        modality=getattr(session_row, "modality", "tabular"),
    )
    # End the read transaction before heavy work.
    db.rollback()
    try:
        frame = load_dataset(db, session.id)
        db.rollback()
    except Exception as exc:
        logger.warning(
            "Execution planning dataset could not be loaded (error_type=%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=409,
            detail={
                "code": "dataset_unavailable",
                "message": "The saved dataset is unavailable for planning.",
            },
        ) from None

    try:
        return generate_execution_plan(
            db,
            session=session,
            user_id=str(current_user.id),
            request_text=payload.request,
            frame=frame,
        )
    except ExecutionPlanningError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None


@router.post(
    "/standard",
    response_model=StandardRunAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_standard_run(
    payload: StandardRunRequest,
    db: DB,
    current_user: CurrentUser,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", max_length=255
    ),
) -> StandardRunAcceptedResponse:
    """Queue provider-free Standard AutoML for an active owned Dataset Session.

    M4: load/validation run unlocked against a preflight snapshot;
    only orphan reconciliation and the final insert take the
    user/session row locks, with full rechecks in the final phase.
    """
    session = _preflight_run_session(
        db, payload.session_id, str(current_user.id), "Standard AutoML"
    )
    _reconcile_orphaned_runs_locked(
        db, session, str(current_user.id), "Standard AutoML"
    )

    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip()
        if not idempotency_key:
            raise HTTPException(400, "Idempotency-Key cannot be blank")
        existing = crud.get_run_by_idempotency_key(
            db, str(current_user.id), idempotency_key
        )
        if existing is not None:
            existing_config = existing.config_json if isinstance(existing.config_json, dict) else {}
            if (
                existing_config.get("execution_kind") != "standard_automl"
                or str(existing.session_id) != str(session.id)
            ):
                raise HTTPException(
                    status_code=409,
                    detail="This idempotency key was already used for a different run request.",
                )
            return StandardRunAcceptedResponse(
                run_id=existing.id,
                status=existing.status,
                status_url=f"/api/runs/{existing.id}",
            )

    _raise_if_active_run(db, session.id, str(current_user.id))
    # End the read transaction before the unlocked load (M4).
    db.rollback()

    try:
        frame = load_dataset(db, session.id)
        db.rollback()
    except Exception as exc:
        logger.warning(
            "Standard AutoML dataset could not be loaded (error_type=%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=409,
            detail="The saved dataset is unavailable for Standard AutoML.",
        ) from None

    execution_options: ExecutionOptions | ExecutionConfiguration
    planning_attribution = None
    if payload.execution_configuration is not None:
        if payload.execution_configuration.report_mode != "standard":
            raise HTTPException(
                status_code=422,
                detail=[{
                    "loc": ["body", "execution_configuration", "report_mode"],
                    "msg": "Standard AutoML requires standard report mode.",
                    "type": "value_error",
                }],
            )
        execution_options = payload.execution_configuration
        try:
            planning_attribution = verify_planning_approval_receipt(
                payload.planning_approval_token or "",
                user_id=str(current_user.id),
                session_id=str(session.id),
                configuration=payload.execution_configuration,
            )
        except PlanningReceiptError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_planning_approval", "message": str(exc)},
            ) from None
    else:
        execution_options = payload.options or ExecutionOptions()

    try:
        configuration = validate_execution_configuration(
            session.id,
            execution_options,
            frame,
            stored_target=session.target_column,
            report_mode="standard",
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if isinstance(configuration, ExecutionNeedsInput):
        candidate_hint = (
            f" Available target columns: {', '.join(configuration.target_candidates)}."
            if configuration.target_candidates
            else ""
        )
        raise HTTPException(
            status_code=422,
            detail=f"{configuration.error}{candidate_hint}",
        )

    run_id = str(uuid.uuid4())
    origin = "standard_ai_assisted" if planning_attribution is not None else "standard_manual"
    run_config = {
        "execution_kind": "standard_automl",
        "execution_configuration": configuration.model_dump(mode="json"),
        "execution_provenance": new_execution_provenance(
            run_id=run_id,
            session_id=session.id,
            origin=origin,
            execution_provider_required=False,
            effective_configuration=configuration,
            planning=planning_attribution,
        ),
    }
    # Short final lock (M4): recheck user/session/snapshot,
    # idempotency and active-run state that may have changed
    # during the unlocked load, then insert under the same lock.
    session = _lock_run_creation(
        db, session, str(current_user.id), "Standard AutoML"
    )
    if idempotency_key is not None:
        existing = crud.get_run_by_idempotency_key(
            db, str(current_user.id), idempotency_key
        )
        if existing is not None:
            existing_config = existing.config_json if isinstance(existing.config_json, dict) else {}
            if (
                existing_config.get("execution_kind") != "standard_automl"
                or str(existing.session_id) != str(session.id)
            ):
                db.rollback()
                raise HTTPException(
                    status_code=409,
                    detail="This idempotency key was already used for a different run request.",
                )
            db.rollback()
            return StandardRunAcceptedResponse(
                run_id=existing.id,
                status=existing.status,
                status_url=f"/api/runs/{existing.id}",
            )
    _raise_if_active_run(db, session.id, str(current_user.id))
    _enforce_active_run_quota(db, str(current_user.id))
    try:
        run = crud.create_run(
            db,
            id=run_id,
            session_id=session.id,
            requested_by=current_user.id,
            status="queued",
            idempotency_key=idempotency_key,
            task_id=run_id,
            config_json=run_config,
        )
    except IntegrityError:
        db.rollback()
        if idempotency_key is not None:
            existing = crud.get_run_by_idempotency_key(
                db, str(current_user.id), idempotency_key
            )
            existing_config = existing.config_json if existing is not None and isinstance(existing.config_json, dict) else {}
            if (
                existing is not None
                and existing_config.get("execution_kind") == "standard_automl"
                and str(existing.session_id) == str(session.id)
            ):
                return StandardRunAcceptedResponse(
                    run_id=existing.id,
                    status=existing.status,
                    status_url=f"/api/runs/{existing.id}",
                )
        raise HTTPException(status_code=409, detail="Duplicate run request") from None

    try:
        emit_event(
            db,
            run.id,
            "run.created",
            step="created",
            progress=0,
            message="Standard AutoML run created.",
            payload={"execution_kind": "standard_automl"},
        )
        emit_event(
            db,
            run.id,
            "run.queued",
            step="queued",
            progress=0,
            message="Standard AutoML run queued.",
            payload={"execution_kind": "standard_automl"},
        )
        run_standard_automl_task.apply_async(args=[run.id], task_id=run.id)
    except Exception:
        logger.exception("Standard AutoML could not be queued (run_id=%s)", run.id)
        raise HTTPException(
            status_code=503,
            detail="The Standard AutoML run remains queued and can be safely dispatched again.",
        ) from None

    return StandardRunAcceptedResponse(
        run_id=run.id,
        status_url=f"/api/runs/{run.id}",
    )


@router.post(
    "/image",
    response_model=ImageRunAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_image_run(
    payload: ImageRunRequest,
    db: DB,
    current_user: CurrentUser,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", max_length=255
    ),
) -> ImageRunAcceptedResponse:
    """Queue image classification training for an owned image dataset."""
    try:
        lock_active_user(db, str(current_user.id))
    except AccountServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
    from app.api.routes.chat import lock_active_session_for_new_analysis

    session = lock_active_session_for_new_analysis(
        db, payload.session_id, str(current_user.id)
    )
    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip()
        if not idempotency_key:
            raise HTTPException(400, "Idempotency-Key cannot be blank")
    try:
        run = queue_image_training_run(
            db,
            session=session,
            user_id=str(current_user.id),
            config=payload.config,
            idempotency_key=idempotency_key,
            dispatch=lambda run_id: run_image_training_task.apply_async(
                args=[run_id], task_id=run_id
            ),
        )
    except ImageRunError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    except Exception:
        logger.exception("Image training run could not be queued")
        raise HTTPException(
            status_code=503,
            detail="The image training run remains queued and can be safely dispatched again.",
        ) from None
    return ImageRunAcceptedResponse(
        run_id=run.id,
        status=run.status,
        status_url=f"/api/runs/{run.id}",
    )


@router.post(
    "/targetless",
    response_model=TargetlessRunAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_targetless_run(
    payload: TargetlessRunRequest,
    db: DB,
    current_user: CurrentUser,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", max_length=255
    ),
) -> TargetlessRunAcceptedResponse:
    """Queue one explicitly configured targetless execution.

    M4: load/validation run unlocked against a preflight snapshot;
    only orphan reconciliation and the final insert take the
    user/session row locks, with full rechecks in the final phase.
    """
    session = _preflight_run_session(
        db, payload.session_id, str(current_user.id),
        "Targetless tabular execution",
    )
    _reconcile_orphaned_runs_locked(
        db, session, str(current_user.id), "Targetless tabular execution"
    )

    try:
        frame = load_dataset(db, session.id)
        db.rollback()
    except Exception as exc:
        logger.warning(
            "Targetless dataset could not be loaded (error_type=%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=409,
            detail={
                "code": "dataset_unavailable",
                "message": "The saved dataset is unavailable for targetless execution.",
            },
        ) from None

    try:
        if isinstance(payload.execution_configuration, TargetlessCompositionConfiguration):
            from app.services.targetless_composition_execution import (
                exclude_stored_target_from_composition,
                resolve_composition,
            )

            configuration = exclude_stored_target_from_composition(
                payload.execution_configuration, session.target_column
            )
            resolve_composition(
                configuration,
                str(session.id),
                frame,
                stored_target_column=session.target_column,
            )
        else:
            configuration = validate_targetless_execution_configuration(
                str(session.id),
                payload.execution_configuration,
                frame,
                stored_target_column=session.target_column,
            )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    configuration_digest = canonical_configuration_digest(configuration)

    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip()
        if not idempotency_key:
            raise HTTPException(400, "Idempotency-Key cannot be blank")
        existing = crud.get_run_by_idempotency_key(
            db, str(current_user.id), idempotency_key
        )
        if existing is not None:
            existing_config = existing.config_json if isinstance(existing.config_json, dict) else {}
            identity = existing_config.get("targetless_execution_identity")
            if (
                existing_config.get("execution_kind") != "targetless"
                or str(existing.session_id) != str(session.id)
                or not isinstance(identity, dict)
                or identity.get("configuration_digest") != configuration_digest
            ):
                raise HTTPException(
                    status_code=409,
                    detail="This idempotency key was already used for a different run request.",
                )
            return TargetlessRunAcceptedResponse(
                run_id=existing.id,
                status=existing.status,
                status_url=f"/api/runs/{existing.id}",
            )

    _raise_if_active_run(db, session.id, str(current_user.id))
    db.rollback()

    run_id = str(uuid.uuid4())
    if isinstance(configuration, TargetlessCompositionConfiguration):
        from app.schemas.targetless_composition import CompositionProvenance

        run_config = {
            "execution_kind": "targetless", "execution_configuration": configuration.model_dump(mode="json"),
            "targetless_execution_identity": {"execution_id": str(uuid.uuid4()),
                "configuration_digest": configuration_digest, "origin": "targetless_manual",
                "created_at": datetime.now(timezone.utc).isoformat()},
            "composition_provenance": CompositionProvenance.from_configuration(configuration, run_id).model_dump(mode="json"),
        }
    else:
        provenance = new_execution_provenance(
            run_id=run_id, session_id=str(session.id), origin="targetless_manual",
            execution_provider_required=False, effective_configuration=configuration,
        )
        snapshot = provenance["effective_configurations"][0]
        run_config = {
            "execution_kind": "targetless", "execution_configuration": configuration.model_dump(mode="json"),
            "targetless_execution_identity": {"execution_id": snapshot["execution_id"],
                "configuration_digest": configuration_digest, "origin": "targetless_manual",
                "created_at": snapshot["validated_at"]},
            "execution_provenance": provenance,
        }
    # Short final lock (M4): recheck user/session/snapshot,
    # idempotency and active-run state that may have changed
    # during the unlocked load, then insert under the same lock.
    session = _lock_run_creation(
        db, session, str(current_user.id), "Targetless tabular execution"
    )
    if idempotency_key is not None:
        existing = crud.get_run_by_idempotency_key(
            db, str(current_user.id), idempotency_key
        )
        if existing is not None:
            existing_config = existing.config_json if isinstance(existing.config_json, dict) else {}
            identity = existing_config.get("targetless_execution_identity")
            if (
                existing_config.get("execution_kind") != "targetless"
                or str(existing.session_id) != str(session.id)
                or not isinstance(identity, dict)
                or identity.get("configuration_digest") != configuration_digest
            ):
                db.rollback()
                raise HTTPException(
                    status_code=409,
                    detail="This idempotency key was already used for a different run request.",
                )
            db.rollback()
            return TargetlessRunAcceptedResponse(
                run_id=existing.id,
                status=existing.status,
                status_url=f"/api/runs/{existing.id}",
            )
    _raise_if_active_run(db, session.id, str(current_user.id))
    _enforce_active_run_quota(db, str(current_user.id))
    try:
        run = crud.create_run(
            db,
            id=run_id,
            session_id=session.id,
            requested_by=current_user.id,
            status="queued",
            idempotency_key=idempotency_key,
            task_id=run_id,
            config_json=run_config,
        )
    except IntegrityError:
        db.rollback()
        if idempotency_key is not None:
            existing = crud.get_run_by_idempotency_key(
                db, str(current_user.id), idempotency_key
            )
            existing_config = existing.config_json if existing is not None and isinstance(existing.config_json, dict) else {}
            identity = existing_config.get("targetless_execution_identity")
            if (
                existing is not None
                and existing_config.get("execution_kind") == "targetless"
                and str(existing.session_id) == str(session.id)
                and isinstance(identity, dict)
                and identity.get("configuration_digest") == configuration_digest
            ):
                return TargetlessRunAcceptedResponse(
                    run_id=existing.id,
                    status=existing.status,
                    status_url=f"/api/runs/{existing.id}",
                )
        raise HTTPException(status_code=409, detail="Duplicate run request") from None

    try:
        emit_event(
            db,
            run.id,
            "run.created",
            step="created",
            progress=0,
            message="Targetless run created.",
            payload={"execution_kind": "targetless"},
        )
        emit_event(
            db,
            run.id,
            "run.queued",
            step="queued",
            progress=0,
            message="Targetless run queued.",
            payload={"execution_kind": "targetless"},
        )
        run_targetless_task.apply_async(args=[run.id], task_id=run.id)
    except Exception:
        logger.exception("Targetless run could not be queued (run_id=%s)", run.id)
        raise HTTPException(
            status_code=503,
            detail="The targetless run remains queued and can be safely dispatched again.",
        ) from None

    return TargetlessRunAcceptedResponse(
        run_id=run.id,
        status_url=f"/api/runs/{run.id}",
    )


@router.get("", response_model=RunHistoryPageRead)
def get_run_history(
    db: DB,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1, le=1_000_000),
    page_size: int = Query(default=25, ge=1, le=100),
    status: str | None = Query(default=None, max_length=50),
    task_type: Literal["classification", "regression", "clustering", "anomaly_detection", "dimensionality_reduction", "targetless_composition", "image_classification"] | None = None,
    has_targetless_model: bool = False,
    run_id: uuid.UUID | None = None,
    session_id: uuid.UUID | None = None,
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    tz_offset_minutes: Annotated[int, Query(ge=-840, le=840)] = 0,
    search: str | None = Query(default=None, max_length=100),
    sort_by: Literal["created_at", "updated_at"] = Query(default="created_at"),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
) -> RunHistoryPageRead:
    """List persisted runs for the current owner using bounded SQL pagination."""
    # Read-only: stale queued runs are swept by scheduled maintenance.
    if status is not None and status not in ACTIVE_RUN_STATUSES | TERMINAL_RUN_STATUSES:
        raise HTTPException(status_code=422, detail="Run history filters are invalid.")
    try:
        result = query_run_history(
            db,
            owner_id=str(current_user.id),
            page=page,
            page_size=page_size,
            status=status,
            task_type=task_type,
            has_targetless_model=has_targetless_model,
            run_id=str(run_id) if run_id is not None else None,
            session_id=str(session_id) if session_id is not None else None,
            date_from=date_from,
            date_to=date_to,
            tz_offset_minutes=tz_offset_minutes,
            search=search,
            sort_by=sort_by,
            sort_order=sort_order,
        )
    except ValueError:
        raise HTTPException(status_code=422, detail="Run history filters are invalid.") from None
    return RunHistoryPageRead.model_validate(result)


@router.get("/{run_id}", response_model=AnalysisRunRead)
def get_run_status(run_id: str, db: DB, current_user: CurrentUser):
    run = _owned_run(run_id, db, current_user)
    run = reconcile_run_task_state(db, run.id) or run
    _maybe_recover_undispatched_run(db, run, current_user)
    db.refresh(run)
    config = run.config_json if isinstance(run.config_json, dict) else {}
    experiment_ids = [
        str(experiment_id)
        for experiment_id in db.scalars(
            select(Experiment.id)
            .where(Experiment.run_id == run.id)
            .order_by(Experiment.created_at, Experiment.id)
        ).all()
    ]
    targetless_result = None
    pending_dr_plan = None
    pending_composition_plan = None
    pending_image_plan = None
    if run.status == "awaiting_approval":
        plan = crud.get_latest_plan_for_run(db, run.id)
        if plan is not None and plan.approval_status == "pending" and isinstance(plan.plan_json, dict):
            if plan.plan_json.get("task_type") == "dimensionality_reduction":
                from app.schemas.run import PendingDimensionalityReductionPlan

                try:
                    pending_dr_plan = PendingDimensionalityReductionPlan(
                        plan_id=str(plan.id), options=plan.plan_json.get("options"),
                    )
                except (TypeError, ValueError):
                    pending_dr_plan = None
            elif plan.plan_json.get("task_type") == "targetless_composition":
                from app.schemas.run import PendingCompositionPlan

                try:
                    pending_composition_plan = PendingCompositionPlan(
                        plan_id=str(plan.id), configuration=plan.plan_json.get("execution_configuration"),
                    )
                except (TypeError, ValueError):
                    pending_composition_plan = None
            elif plan.plan_json.get("kind") == "image_classification_training":
                from app.schemas.run import PendingImagePlan

                raw_image = plan.plan_json.get("image_config")
                try:
                    image_config = ImageTrainingConfig.model_validate(raw_image)
                    pending_image_plan = PendingImagePlan(
                        plan_id=str(plan.id),
                        architecture=image_config.architecture,
                        epochs=image_config.epochs,
                        batch_size=image_config.batch_size,
                        image_size=image_config.preprocessing.image_size,
                        class_names=list(image_config.class_names),
                        training_mode=image_config.training_mode,
                        augmentation=image_config.preprocessing.augmentation.model_dump(mode="json"),
                    )
                except (TypeError, ValueError):
                    pending_image_plan = None
    raw_result = config.get("targetless_result")
    if (
        config.get("execution_kind") == "targetless"
        or isinstance(config.get("agent_targetless_execution"), dict)
    ) and isinstance(raw_result, dict):
        try:
            targetless_result = TargetlessExecutionResultRead.model_validate(
                raw_result
            ).model_dump(mode="json")
        except (TypeError, ValueError):
            targetless_result = None
    return to_public_run_status(
        run,
        event_sequence=crud.get_latest_event_sequence(db, run.id),
        provider_attributions=provider_attributions_from_config(config),
        execution_provenance=public_execution_provenance(
            config.get("execution_provenance"),
            run_id=str(run.id),
            session_id=str(run.session_id),
            experiment_ids=experiment_ids,
        ),
        targetless_result=targetless_result,
        composition_provenance=_public_composition_provenance(config, run),
        pending_dimensionality_reduction_plan=pending_dr_plan,
        pending_composition_plan=pending_composition_plan,
        pending_image_plan=pending_image_plan,
    )


@router.post(
    "/{run_id}/rerun",
    response_model=RerunAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def rerun_run(
    run_id: str,
    db: DB,
    current_user: CurrentUser,
    idempotency_key: str = Header(..., alias="Idempotency-Key", min_length=1, max_length=255),
) -> RerunAcceptedResponse:
    """Replay a validated historical Agent request as a new AnalysisRun."""
    try:
        lock_active_user(db, str(current_user.id))
    except AccountServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None

    original = _owned_run(run_id, db, current_user)
    if original.status not in RERUNNABLE_STATUSES:
        raise HTTPException(
            status_code=409,
            detail="This run is not in a state that can be repeated.",
        )
    key = idempotency_key.strip()
    if not key:
        raise HTTPException(status_code=400, detail="Idempotency-Key cannot be blank")

    existing = crud.get_run_by_idempotency_key(db, str(current_user.id), key)
    if existing is not None:
        existing_config = existing.config_json if isinstance(existing.config_json, dict) else {}
        if existing_config.get("_rerun_of") != original.id:
            raise HTTPException(
                status_code=409,
                detail="This idempotency key was already used for a different run request.",
            )
        return RerunAcceptedResponse(
            run_id=existing.id,
            status=existing.status,
            status_url=f"/api/runs/{existing.id}",
        )

    image_config = reusable_image_config(original.config_json)
    if image_config is not None:
        session = crud.get_session_for_update(db, original.session_id)
        if session is None or str(session.user_id) != str(current_user.id):
            raise HTTPException(status_code=404, detail="Run not found")
        if getattr(session, "modality", "tabular") != "image":
            raise HTTPException(status_code=409, detail="The original image dataset is unavailable.")
        try:
            new_run = queue_image_training_run(
                db,
                session=session,
                user_id=str(current_user.id),
                config=ImageTrainingConfig.model_validate(image_config),
                idempotency_key=key,
                dispatch=lambda run_id: run_image_training_task.apply_async(
                    args=[run_id], task_id=run_id
                ),
                extra_config={"_rerun_of": original.id},
            )
        except ImageRunError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
        except Exception:
            logger.exception("Image rerun could not be queued (run_id=%s)", original.id)
            raise HTTPException(
                status_code=503,
                detail="The rerun remains queued and can be safely dispatched again.",
            ) from None
        return RerunAcceptedResponse(
            run_id=new_run.id,
            status=new_run.status,
            status_url=f"/api/runs/{new_run.id}",
        )

    replay = reusable_agent_request(original.config_json)
    if replay is None:
        raise HTTPException(
            status_code=409,
            detail="This run's saved request cannot be repeated. Start a new analysis with the required settings.",
        )

    session = crud.get_session_for_update(db, original.session_id)
    if session is None or str(session.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Run not found")
    if session.archived_at is not None:
        raise HTTPException(
            status_code=409,
            detail="Restore this archived dataset before repeating the analysis.",
        )
    active_run = crud.get_active_run_for_session(
        db, original.session_id, str(current_user.id)
    )
    if active_run is not None:
        raise HTTPException(
            status_code=409,
            detail="An analysis is already active for this dataset.",
        )

    new_run_id = str(uuid.uuid4())
    config = {
        **replay,
        "execution_kind": "agent",
        "_rerun_of": original.id,
        "execution_provenance": new_execution_provenance(
            run_id=new_run_id,
            session_id=original.session_id,
            origin="agent",
            execution_provider_required=True,
            rerun_of=original.id,
        ),
    }
    _enforce_active_run_quota(db, str(current_user.id))
    try:
        new_run = crud.create_run(
            db,
            id=new_run_id,
            session_id=original.session_id,
            requested_by=current_user.id,
            status="queued",
            idempotency_key=key,
            task_id=new_run_id,
            config_json=config,
        )
    except IntegrityError:
        db.rollback()
        existing = crud.get_run_by_idempotency_key(db, str(current_user.id), key)
        existing_config = existing.config_json if existing is not None and isinstance(existing.config_json, dict) else {}
        if existing is not None and existing_config.get("_rerun_of") == original.id:
            return RerunAcceptedResponse(
                run_id=existing.id,
                status=existing.status,
                status_url=f"/api/runs/{existing.id}",
            )
        raise HTTPException(status_code=409, detail="Duplicate rerun request") from None

    try:
        emit_event(
            db,
            new_run.id,
            "run.created",
            step="created",
            progress=0,
            message="Analysis run created.",
            payload={"mode": replay["mode"]},
        )
        emit_event(
            db,
            new_run.id,
            "run.queued",
            step="queued",
            progress=0,
            message="Analysis run queued.",
            payload={"mode": replay["mode"]},
        )
        run_agent_task.apply_async(
            args=[
                new_run.id,
                new_run.session_id,
                replay["message"],
                replay["mode"],
                replay["analysis_options"],
                replay["report_mode"],
            ],
            task_id=new_run.id,
        )
    except Exception:
        logger.exception("Analysis rerun could not be queued (run_id=%s)", new_run.id)
        raise HTTPException(
            status_code=503,
            detail="The rerun remains queued and can be safely dispatched again.",
        ) from None

    return RerunAcceptedResponse(
        run_id=new_run.id,
        status_url=f"/api/runs/{new_run.id}",
    )


def _queued_dispatch_target(run, session):
    """Resolve (task, args) to redeliver a queued run from its snapshot."""
    config = run.config_json if isinstance(run.config_json, dict) else {}
    if config.get("execution_kind") == "standard_automl":
        canonical_config = config.get("execution_configuration")
        if not isinstance(canonical_config, dict):
            raise HTTPException(
                status_code=409,
                detail="The queued Standard AutoML run does not contain a valid execution configuration.",
            )
        try:
            validated_configuration = ExecutionConfiguration.model_validate(canonical_config)
        except ValueError:
            raise HTTPException(
                status_code=409,
                detail="The queued Standard AutoML execution configuration is invalid.",
            ) from None
        if (
            validated_configuration.session_id != str(run.session_id)
            or validated_configuration.report_mode != "standard"
        ):
            raise HTTPException(
                status_code=409,
                detail="The queued Standard AutoML execution configuration does not match its run.",
            )
        task = run_standard_automl_task
        task_args = [run.id]
    elif config.get("execution_kind") == "targetless":
        raw_configuration = config.get("execution_configuration")
        identity = config.get("targetless_execution_identity")
        try:
            configuration = (
                TargetlessCompositionConfiguration.model_validate(raw_configuration)
                if isinstance(raw_configuration, dict) and raw_configuration.get("operation_kind") == "targetless_composition"
                else TargetlessExecutionConfiguration.model_validate(raw_configuration)
            )
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=409,
                detail="The queued targetless run does not contain a valid execution configuration.",
            ) from None
        if (
            configuration.session_id != str(run.session_id)
            or not isinstance(identity, dict)
            or identity.get("configuration_digest")
            != canonical_configuration_digest(configuration)
            or session.archived_at is not None
        ):
            raise HTTPException(
                status_code=409,
                detail="The queued targetless execution identity is invalid or its dataset is archived.",
            )
        task = run_targetless_task
        task_args = [run.id]
    elif config.get("execution_kind") == "image_classification":
        if getattr(session, "modality", "tabular") != "image" or session.archived_at is not None:
            raise HTTPException(
                status_code=409,
                detail="The queued image run dataset is unavailable or archived.",
            )
        if reusable_image_config(config) is None:
            raise HTTPException(
                status_code=409,
                detail="The queued image run does not contain a valid training configuration.",
            )
        task = run_image_training_task
        task_args = [run.id]
    elif config.get("legacy_analysis") is True:
        if session.source_type not in {"upload", "url"} or not session.source_path:
            raise HTTPException(status_code=409, detail="The queued analysis source is unavailable.")
        task = analyze_dataset
        task_args = [session.source_type, session.source_path, session.target_column]
    else:
        message = config.get("message")
        mode = config.get("mode", "simple")
        options = config.get("analysis_options", {})
        if not isinstance(message, str) or not message or not isinstance(options, dict):
            raise HTTPException(
                status_code=409,
                detail="The queued run does not contain a complete retry request.",
            )
        task = run_agent_task
        task_args = [
            run.id, run.session_id, message, mode, options,
            config.get("report_mode", "standard"),
        ]

    return task, task_args


def _redispatch_queued_run(db, run, session) -> int:
    """Redeliver a queued, unclaimed run; return the retry number.

    CR2-05: the bounded retry counter is recorded only after the
    broker accepts the task, so a broker outage never consumes the
    user's retries. Duplicate delivery is safe: the worker claim
    (queued -> running under the run row lock) admits one execution.
    """
    task_id = run.task_id
    config = run.config_json if isinstance(run.config_json, dict) else {}
    retry_count = config.get("_dispatch_retry_count", 0)
    if type(retry_count) is not int or retry_count < 0 or retry_count >= _MAX_QUEUED_DISPATCH_RETRIES:
        raise HTTPException(
            status_code=409,
            detail="The queued run is no longer eligible for dispatch retry.",
        )
    benchmark = config.get("image_benchmark")
    if isinstance(benchmark, dict) and benchmark.get("benchmark_id"):
        # Sequential benchmark candidates are intentionally
        # undispatched while an earlier candidate is active; only
        # recover one whose predecessors all finished (the
        # dispatch-next step must have failed).
        from app.db.models import AnalysisRun

        candidate_index = benchmark.get("candidate_index")
        siblings = db.scalars(
            select(AnalysisRun).where(
                AnalysisRun.session_id == run.session_id,
                AnalysisRun.requested_by == run.requested_by,
                AnalysisRun.status.in_(("queued", "running", "cancelling")),
            )
        ).all()
        for sibling in siblings:
            if str(sibling.id) == str(run.id):
                continue
            sibling_config = (
                sibling.config_json
                if isinstance(sibling.config_json, dict)
                else {}
            )
            sibling_benchmark = sibling_config.get("image_benchmark") or {}
            if sibling_benchmark.get("benchmark_id") != benchmark.get(
                "benchmark_id"
            ):
                continue
            sibling_index = sibling_benchmark.get("candidate_index")
            if (
                isinstance(candidate_index, int)
                and isinstance(sibling_index, int)
                and sibling_index < candidate_index
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "An earlier benchmark candidate is still active; "
                        "this candidate dispatches sequentially."
                    ),
                )
    task, task_args = _queued_dispatch_target(run, session)
    try:
        lease_status = inspect_execution_lease(run.id, task_id)
    except LeaseStoreUnavailable:
        raise HTTPException(
            status_code=503,
            detail="The run execution state is temporarily unavailable.",
        ) from None
    if lease_status.state != "missing":
        raise HTTPException(
            status_code=409,
            detail="The run may already have an execution attempt; retry was not scheduled.",
        )
    # End the read transaction before the broker call.
    db.rollback()
    try:
        task.apply_async(args=task_args, task_id=task_id)
    except Exception:
        logger.exception("Queued run dispatch retry failed (run_id=%s)", run.id)
        raise HTTPException(
            status_code=503,
            detail="The queued run could not be dispatched. It remains queued for a bounded retry.",
        ) from None
    retry_number = schedule_queued_dispatch_retry(
        db,
        run.id,
        task_id,
        max_retries=_MAX_QUEUED_DISPATCH_RETRIES,
    )
    # None here means a worker claimed the run (or a concurrent retry
    # recorded first) after a successful dispatch: still a success.
    return retry_number if retry_number is not None else retry_count + 1


def _maybe_recover_undispatched_run(db, run, current_user) -> None:
    """CR2-05: auto-redeliver a stale queued run that never dispatched.

    Runs are created with task_id set before apply_async, so a broker
    failure at creation leaves queued+task_id with Celery PENDING and
    no lease. On read, after the recovery grace window, redeliver the
    same task_id (bounded by the shared dispatch-retry counter).
    A legitimately broker-queued run may receive a duplicate delivery;
    the worker claim admits exactly one execution.
    """
    try:
        if run is None or run.status != "queued" or not run.task_id:
            return
        config = run.config_json if isinstance(run.config_json, dict) else {}
        if config.get("_execution_attempt_id"):
            return
        retry_count = config.get("_dispatch_retry_count", 0)
        if type(retry_count) is not int or retry_count >= _MAX_QUEUED_DISPATCH_RETRIES:
            return
        updated_at = run.updated_at or run.created_at
        if updated_at is None:
            return
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=timezone.utc)
        from app.services.run_service import RUN_TASK_RECOVERY_MIN_AGE_SECONDS

        if datetime.now(timezone.utc) - updated_at < timedelta(
            seconds=RUN_TASK_RECOVERY_MIN_AGE_SECONDS
        ):
            return
        session = crud.get_session(db, run.session_id)
        if session is None or str(session.user_id) != str(current_user.id):
            return
        _redispatch_queued_run(db, run, session)
    except HTTPException:
        db.rollback()
    except Exception:
        db.rollback()
        logger.warning(
            "Undispatched queued run recovery deferred (run_id=%s)",
            getattr(run, "id", None),
            exc_info=True,
        )


@router.post("/{run_id}/retry", response_model=dict)
def retry_queued_run_dispatch(run_id: str, db: DB, current_user: CurrentUser):
    """Redeliver a queued run only before any worker execution attempt claimed it."""
    run = _owned_run(run_id, db, current_user)
    config = run.config_json if isinstance(run.config_json, dict) else {}
    if run.status != "queued" or not run.task_id or config.get("_execution_attempt_id"):
        raise HTTPException(
            status_code=409,
            detail="Only a queued run with no claimed execution attempt can be retried.",
        )
    session = crud.get_session(db, run.session_id)
    if session is None or str(session.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Run not found")
    retry_number = _redispatch_queued_run(db, run, session)
    return {"run_id": run.id, "status": "queued", "dispatch_retry": retry_number}


class RunInputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: StrictStr = Field(min_length=1, max_length=20_000)

    @field_validator("message")
    @classmethod
    def message_must_contain_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank.")
        return value.strip()


@router.post("/{run_id}/input", status_code=status.HTTP_202_ACCEPTED, response_model=dict)
def reply_to_awaiting_input_run(
    run_id: str, payload: RunInputRequest, db: DB, current_user: CurrentUser
):
    """CR2-03: answer a run waiting for input and resume it.

    The reply becomes the Agent's next user message (the original
    request and the Agent's question are already in chat history).
    Run row lock serializes concurrent replies: exactly one resumes.
    A dispatch failure rolls the run back to awaiting_input so the
    reply can be sent again instead of dying queued.
    """
    from app.db.models import AnalysisRun

    run = db.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.id == run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).first()
    if run is None or str(run.requested_by) != str(current_user.id):
        db.rollback()
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status != "awaiting_input":
        db.rollback()
        raise HTTPException(status_code=409, detail="Run is not waiting for input")
    session = crud.get_session(db, run.session_id)
    if session is None or str(session.user_id) != str(current_user.id):
        db.rollback()
        raise HTTPException(status_code=404, detail="Run not found")
    if session.archived_at is not None:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Restore this archived dataset before continuing the analysis.",
        )
    config = dict(run.config_json or {})
    if config.get("execution_kind") not in (None, "agent"):
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Only an Agent run can be resumed with input.",
        )
    options = config.get("analysis_options", {})
    options = options if isinstance(options, dict) else {}
    mode = config.get("mode", "simple")
    session_id = run.session_id
    task_id = str(uuid.uuid4())
    config["message"] = payload.message
    config.pop("_execution_attempt_id", None)
    config["_input_reply_count"] = int(config.get("_input_reply_count") or 0) + 1
    run.config_json = config
    session.status = "queued"
    # emit_event commits run+session+event in the same transaction,
    # still under the run row lock taken above.
    emit_event(
        db,
        run_id,
        "run.queued",
        step="input_reply",
        progress=int(run.progress_percent or 0),
        message="Input received; the run is queued to continue.",
        payload={"input_reply": config["_input_reply_count"]},
        run_updates={"task_id": task_id},
    )
    try:
        run_agent_task.apply_async(
            args=[
                run_id, session_id, payload.message, mode, options,
                config.get("report_mode", "standard"),
            ],
            task_id=task_id,
        )
    except Exception:
        logger.exception("Input reply could not be queued (run_id=%s)", run_id)
        revert_queued_to_waiting(
            db, run_id, task_id, waiting_status="awaiting_input"
        )
        raise HTTPException(
            status_code=503,
            detail="The reply could not be queued. The run is still waiting for input; try again.",
        ) from None
    return {"run_id": run_id, "status": "queued", "status_url": f"/api/runs/{run_id}"}


@router.post("/{run_id}/approve", response_model=dict)
def approve_plan(run_id: str, payload: PlanApprovalRequest, db: DB, current_user: CurrentUser):
    """Approve a pending plan exactly once (CR2-06).

    Run+plan rows are locked in one transaction and the approval and
    queued transition commit together, so concurrent approvals yield
    one success and one 409. If dispatch then fails, the plan returns
    to pending and the run to awaiting_approval for a safe retry.
    """
    from app.db.models import AnalysisPlan, AnalysisRun

    run = db.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.id == run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).first()
    if run is None or str(run.requested_by) != str(current_user.id):
        db.rollback()
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status != "awaiting_approval":
        db.rollback()
        raise HTTPException(status_code=409, detail="Run is not waiting for approval")

    plan = db.scalars(
        select(AnalysisPlan)
        .where(AnalysisPlan.id == payload.plan_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).first()
    if plan is None or str(plan.run_id) != str(run_id):
        db.rollback()
        raise HTTPException(status_code=404, detail="Plan not found for this run")
    if plan.approval_status != "pending":
        db.rollback()
        raise HTTPException(status_code=409, detail="Plan is not pending approval")

    config = run.config_json if isinstance(run.config_json, dict) else {}
    options = config.get("analysis_options", {})
    options = options if isinstance(options, dict) else {}
    mode = config.get("mode", "simple")
    session_id = run.session_id
    task_id = str(uuid.uuid4())

    plan.approval_status = "approved"
    plan.approved_by = current_user.id
    plan.approved_at = datetime.now(timezone.utc)
    session = crud.get_session(db, session_id)
    if session is not None and str(session.user_id) == str(current_user.id):
        session.status = "queued"
    emit_event(
        db,
        run_id,
        "run.queued",
        step="queued",
        progress=int(run.progress_percent or 0),
        message="Approved plan queued for execution.",
        payload={"plan_id": plan.id, "approval_task_id": task_id},
        run_updates={"task_id": task_id},
    )
    try:
        run_agent_task.apply_async(
            args=[
                run_id, session_id, "Execute the approved analysis plan.", mode, options,
                config.get("report_mode", "standard"),
            ],
            task_id=task_id,
        )
    except Exception:
        logger.exception("Approved run could not be queued (run_id=%s)", run_id)
        revert_queued_to_waiting(
            db,
            run_id,
            task_id,
            waiting_status="awaiting_approval",
            plan_id=plan.id,
        )
        raise HTTPException(
            status_code=503,
            detail="The approved run could not be queued. The plan is still pending approval; try again.",
        ) from None

    return {"run_id": run_id, "status": "queued"}


@router.post("/{run_id}/cancel", status_code=status.HTTP_202_ACCEPTED, response_model=dict)
def cancel_run(run_id: str, db: DB, current_user: CurrentUser):
    _owned_run(run_id, db, current_user)
    try:
        run, requested = request_cancellation(db, run_id)
    except InvalidRunTransition:
        db.rollback()
        run = _owned_run(run_id, db, current_user)
        requested = False
    return {
        "run_id": run_id,
        "status": run.status,
        "event_sequence": crud.get_latest_event_sequence(db, run.id),
        "cancellation_requested": requested,
        "message": (
            "Cancellation is waiting for a safe execution checkpoint."
            if run.status == "cancelling"
            else "Run is already in a terminal state."
            if run.status in TERMINAL_RUN_STATUSES
            else "Run cancellation was recorded."
        ),
    }


@router.get("/{run_id}/events/history", response_model=dict)
def get_run_event_history(
    run_id: str,
    db: DB,
    current_user: CurrentUser,
    limit: int = Query(default=50, ge=1, le=200),
    cursor: str | None = Query(default=None, max_length=36),
):
    _owned_run(run_id, db, current_user)
    event_cursor = _uuid_cursor(cursor)
    if event_cursor is not None and crud.get_event_for_run(db, run_id, event_cursor) is None:
        raise HTTPException(status_code=400, detail="Invalid event cursor")
    try:
        rows = crud.list_event_page(db, run_id, cursor=event_cursor, limit=limit + 1)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid event cursor") from None
    has_more = len(rows) > limit
    rows = rows[:limit]
    items = [to_public_run_event(row).model_dump(mode="json") for row in rows]
    return {
        "items": items,
        "next_cursor": items[-1]["id"] if has_more and items else None,
        "has_more": has_more,
    }


def _read_stream_batch(run_id: str, cursor: str | None) -> tuple[list[dict[str, Any]], str]:
    """Read one short-lived DB snapshot for SSE without retaining a session."""
    db = SessionLocal()
    try:
        run = crud.get_run(db, run_id)
        if run is None:
            return [], "failed"
        run = reconcile_run_task_state(db, run_id) or run
        db.refresh(run)
        events = crud.list_events_after(
            db,
            run_id,
            after_event_id=cursor,
            limit=_EVENT_PAGE_SIZE,
        )
        serialized = []
        for event in events:
            public_event = to_public_run_event(event)
            public_data = public_event.model_dump(mode="json")
            serialized.append({
                "id": public_data["id"],
                "event": public_event.event_type,
                "data": json.dumps(public_data, ensure_ascii=False, separators=(",", ":")),
            })
        return serialized, run.status
    finally:
        db.close()


@router.get("/{run_id}/events")
async def stream_run_events(
    run_id: str,
    request: Request,
    db: DB,
    current_user: CurrentUser,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
):
    # Ownership/cursor DB checks run off the event loop (P-01).
    def _validate_stream():
        _owned_run(run_id, db, current_user)
        parsed = _uuid_cursor(last_event_id)
        if parsed is not None and crud.get_event_for_run(db, run_id, parsed) is None:
            raise HTTPException(status_code=400, detail="Invalid event cursor")
        return parsed

    cursor = await asyncio.to_thread(_validate_stream)
    user_id = str(current_user.id)
    # Capture the authorizing credential's server-session id for
    # periodic revalidation (M-05, L1 precedence/owner checks).
    session_id = _sse_revalidation_session_id(request, user_id)
    if not _sse_acquire(user_id):
        raise HTTPException(
            status_code=429,
            detail="Too many live event streams. Close another tab and retry.",
        )
    db.close()

    async def event_generator():
        nonlocal cursor
        import time as _time

        started = _time.monotonic()
        last_revalidate = started
        idle_polls = 0
        try:
            while not await request.is_disconnected():
                now = _time.monotonic()
                if now - started > settings.SSE_MAX_DURATION_SECONDS:
                    return
                if now - last_revalidate >= settings.SSE_REVALIDATE_SECONDS:
                    last_revalidate = now
                    valid = await asyncio.to_thread(
                        _session_still_valid, user_id, session_id
                    )
                    if not valid:
                        return
                events, run_status = await asyncio.to_thread(
                    _read_stream_batch, run_id, cursor
                )
                for event in events:
                    if await request.is_disconnected():
                        return
                    cursor = event["id"]
                    yield event
                if run_status in TERMINAL_RUN_STATUSES and not events:
                    return
                if events:
                    idle_polls = 0
                else:
                    await asyncio.sleep(_sse_poll_delay(idle_polls))
                    idle_polls += 1
        except asyncio.CancelledError:
            logger.debug("Run event stream disconnected (run_id=%s)", run_id)
            raise
        finally:
            _sse_release(user_id)

    return EventSourceResponse(event_generator(), ping=15)
