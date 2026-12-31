"""Desktop SQLite broker/result reconciliation (maintenance step).

The kombu sqla+sqlite transport has no visibility timeout and never
deletes delivered messages: ``_get`` flips ``visible`` to false and
the row stays forever, acked or not. On the web Redis profile none of
this exists. On desktop that means, without reconciliation:

- broker.db grows without bound (every task ever delivered);
- a worker killed mid-task (app closed, crash, supervisor restart)
  leaves its message invisible forever — acks_late redelivery never
  happens, so the run/import/benchmark is stuck non-terminal;
- result rows accumulate past result_expires unless Celery's daily
  backend-cleanup beat entry happens to fire while the app is open.

This pass, run by scheduled maintenance on desktop only:

1. prunes broker messages whose task result or owning entity
   (run/import/benchmark) is terminal, duplicate visible deliveries
   of one task id, and expired/unknown old messages;
2. restores (makes visible again) invisible messages that belong to
   a still-active entity with no live execution lease/heartbeat —
   redelivery is safe because run/import/benchmark tasks are fenced
   by their lease/attempt guards — and idempotent maintenance tasks
   whose worker died before recording a result;
3. prunes result-backend rows past the desktop result expiry
   (except rows still referenced by an active entity);
4. prunes expired execution leases from the state store;
5. reconciles stuck runs: persisted Celery outcomes via
   reconcile_run_task_state, plus queued/running/cancelling runs
   whose task message, result, and lease are all gone.

Everything is bounded per pass and keyed off the desktop-local
profile; web behaviour is untouched.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import is_desktop_local, settings
from app.db.models import AnalysisRun, DatasetImportJob, FeatureSelectionBenchmark
from app.services.state_store import sqlite_path_from_url

logger = logging.getLogger(__name__)

# Mirror worker.DESKTOP_RESULT_EXPIRES_SECONDS without importing the
# Celery app into maintenance (import cycle / heavy import).
RESULT_EXPIRES_SECONDS = 86_400
_TERMINAL_RESULT_STATES = {"SUCCESS", "FAILURE", "REVOKED"}
_ACTIVE_RUN_STATUSES = ("queued", "running", "cancelling")
_ACTIVE_JOB_STATUSES = ("queued", "running", "cancelling")
_TERMINAL_RUN_STATUSES = (
    "succeeded", "partially_completed", "failed", "cancelled",
)
_TERMINAL_JOB_STATUSES = ("cancelled", "failed", "succeeded", "completed")
# Tasks that are safe to redeliver with no owning entity row.
_IDEMPOTENT_TASK_NAMES = {
    "maintenance.run",
    "maintenance.dispatch_email_outbox",
    "maintenance.backup",
    "reports.render_pdf",
}
_MAX_MESSAGES_PER_PASS = 5_000
_MAX_RUNS_PER_PASS = 100
# A just-delivered message may not have a lease/result yet.
_DELIVERY_GRACE_SECONDS = 120


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute(
        f"PRAGMA busy_timeout={int(settings.SQLITE_BUSY_TIMEOUT_MS)}"
    )
    return conn


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }


def _parse_broker_timestamp(value: Any) -> datetime | None:
    """kombu stamps messages with naive local time (datetime.now)."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _message_identity(payload: Any) -> tuple[str | None, str | None, float | None]:
    """(task_id, task_name, expires_epoch) from a kombu payload."""
    try:
        parsed = json.loads(payload) if isinstance(payload, (str, bytes)) else None
    except (ValueError, TypeError):
        return None, None, None
    if not isinstance(parsed, dict):
        return None, None, None
    headers = parsed.get("headers")
    if not isinstance(headers, dict):
        return None, None, None
    task_id = headers.get("id")
    task_name = headers.get("task")
    expires = headers.get("expires")
    return (
        str(task_id) if task_id else None,
        str(task_name) if task_name else None,
        float(expires) if isinstance(expires, (int, float)) else None,
    )


def _entity_task_states(
    db: DBSession, task_ids: set[str]
) -> dict[str, str]:
    """task_id -> 'active' | 'terminal' for run/import/benchmark rows."""
    states: dict[str, str] = {}
    if not task_ids:
        return states
    ids = sorted(task_ids)
    queries = (
        (AnalysisRun, _ACTIVE_RUN_STATUSES, _TERMINAL_RUN_STATUSES),
        (DatasetImportJob, _ACTIVE_JOB_STATUSES, _TERMINAL_JOB_STATUSES),
        (
            FeatureSelectionBenchmark,
            _ACTIVE_JOB_STATUSES,
            ("completed", "partial_success", "failed", "cancelled", "stale"),
        ),
    )
    for model, active, terminal in queries:
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            rows = db.execute(
                select(model.task_id, model.status).where(
                    model.task_id.in_(chunk)
                )
            ).all()
            for task_id, status in rows:
                if status in active:
                    states[str(task_id)] = "active"
                elif status in terminal and states.get(str(task_id)) != "active":
                    states[str(task_id)] = "terminal"
    return states


def _result_states(
    result_path: Path | None, task_ids: set[str]
) -> dict[str, str]:
    states: dict[str, str] = {}
    if result_path is None or not result_path.exists() or not task_ids:
        return states
    conn = _connect(result_path)
    try:
        if "celery_taskmeta" not in _tables(conn):
            return states
        ids = sorted(task_ids)
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            placeholders = ",".join("?" for _ in chunk)
            for row in conn.execute(
                "SELECT task_id, status FROM celery_taskmeta "
                f"WHERE task_id IN ({placeholders})",
                chunk,
            ):
                states[str(row["task_id"])] = str(row["status"] or "")
    finally:
        conn.close()
    return states


def _run_lease_active(db: DBSession, task_id: str) -> bool:
    run = db.scalars(
        select(AnalysisRun).where(AnalysisRun.task_id == task_id)
    ).first()
    if run is None:
        return False
    config = run.config_json if isinstance(run.config_json, dict) else {}
    attempt_id = config.get("_execution_attempt_id")
    try:
        from app.services.run_lease import inspect_execution_lease

        status = inspect_execution_lease(
            str(run.id),
            task_id,
            attempt_id if isinstance(attempt_id, str) else None,
        )
    except Exception:
        # Lease store unreadable: assume live, never redeliver blind.
        return True
    return status.state == "active"


def _job_heartbeat_recent(db: DBSession, task_id: str, now: datetime) -> bool:
    """Import/benchmark liveness: heartbeat or recent row update."""
    benchmark = db.scalars(
        select(FeatureSelectionBenchmark).where(
            FeatureSelectionBenchmark.task_id == task_id
        )
    ).first()
    job = benchmark or db.scalars(
        select(DatasetImportJob).where(DatasetImportJob.task_id == task_id)
    ).first()
    if job is None:
        return False
    stamp = getattr(job, "heartbeat_at", None) or job.updated_at
    if stamp is None:
        return False
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return now - stamp < timedelta(
        seconds=max(settings.RUN_WORKER_LEASE_SECONDS * 4, 300)
    )


def _reconcile_broker(
    db: DBSession, *, now: datetime
) -> tuple[dict[str, int], set[str], bool]:
    """Prune/restore broker messages.

    Returns (counts, task_ids still present in the broker, truncated).
    """
    counts = {"pruned": 0, "restored": 0, "duplicates_pruned": 0}
    broker_path = sqlite_path_from_url(settings.CELERY_BROKER_URL)
    if broker_path is None or not broker_path.exists():
        return counts, set(), False
    result_path = sqlite_path_from_url(settings.CELERY_RESULT_BACKEND)
    local_now = datetime.now()  # kombu timestamps are naive local
    conn = _connect(broker_path)
    try:
        if "kombu_message" not in _tables(conn):
            return counts, set(), False
        rows = conn.execute(
            "SELECT id, visible, timestamp, payload FROM kombu_message "
            "ORDER BY id ASC LIMIT ?",
            (_MAX_MESSAGES_PER_PASS + 1,),
        ).fetchall()
        truncated = len(rows) > _MAX_MESSAGES_PER_PASS
        rows = rows[:_MAX_MESSAGES_PER_PASS]
        messages = []
        task_ids: set[str] = set()
        for row in rows:
            task_id, task_name, expires = _message_identity(row["payload"])
            if task_id:
                task_ids.add(task_id)
            messages.append(
                {
                    "id": int(row["id"]),
                    "visible": bool(row["visible"]),
                    "sent_at": _parse_broker_timestamp(row["timestamp"]),
                    "task_id": task_id,
                    "task_name": task_name,
                    "expires": expires,
                }
            )
        entity_states = _entity_task_states(db, task_ids)
        result_states = _result_states(result_path, task_ids)

        visible_task_ids: set[str] = set()
        for message in messages:
            if message["visible"] and message["task_id"]:
                visible_task_ids.add(message["task_id"])

        delete_ids: list[int] = []
        restore_ids: list[int] = []
        seen_visible: set[str] = set()
        present_task_ids: set[str] = set()
        hard_limit = max(
            settings.CELERY_TASK_TIME_LIMIT_SECONDS,
            settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10,
        )
        for message in messages:
            task_id = message["task_id"]
            sent_at = message["sent_at"]
            age = (
                (local_now - sent_at).total_seconds()
                if sent_at is not None
                else None
            )
            entity = entity_states.get(task_id or "")
            result = result_states.get(task_id or "")
            terminal = entity == "terminal" or result in _TERMINAL_RESULT_STATES
            expired = (
                message["expires"] is not None
                and message["expires"] < now.timestamp()
            )

            if message["visible"]:
                if task_id and task_id in seen_visible:
                    delete_ids.append(message["id"])
                    counts["duplicates_pruned"] += 1
                    continue
                if task_id:
                    seen_visible.add(task_id)
                if terminal or expired:
                    delete_ids.append(message["id"])
                    counts["pruned"] += 1
                    continue
                if task_id:
                    present_task_ids.add(task_id)
                continue

            # Invisible: delivered at least once. Acked/completed rows
            # are garbage; orphaned deliveries of active work are
            # restored so a restarted worker picks them up.
            if terminal or expired:
                delete_ids.append(message["id"])
                counts["pruned"] += 1
                continue
            if task_id and task_id in visible_task_ids:
                # A visible copy already queues this task.
                delete_ids.append(message["id"])
                counts["duplicates_pruned"] += 1
                continue
            if age is not None and age < _DELIVERY_GRACE_SECONDS:
                if task_id:
                    present_task_ids.add(task_id)
                continue
            if entity == "active" and task_id:
                if _run_lease_active(db, task_id) or _job_heartbeat_recent(
                    db, task_id, now
                ):
                    present_task_ids.add(task_id)
                    continue
                restore_ids.append(message["id"])
                counts["restored"] += 1
                present_task_ids.add(task_id)
                continue
            if result in {"STARTED", "RECEIVED", "RETRY"} and (
                age is None or age < hard_limit + 3600
            ):
                # A worker has this task; restoring now would run a
                # duplicate alongside it.
                if task_id:
                    present_task_ids.add(task_id)
                continue
            if (
                message["task_name"] in _IDEMPOTENT_TASK_NAMES
                and result not in _TERMINAL_RESULT_STATES
                and age is not None
                and age < RESULT_EXPIRES_SECONDS
            ):
                restore_ids.append(message["id"])
                counts["restored"] += 1
                if task_id:
                    present_task_ids.add(task_id)
                continue
            if age is None or age > min(RESULT_EXPIRES_SECONDS, hard_limit + 3600):
                # Unknown/acked long ago: no entity, no live result.
                delete_ids.append(message["id"])
                counts["pruned"] += 1
                continue
            if task_id:
                present_task_ids.add(task_id)

        if delete_ids:
            for start in range(0, len(delete_ids), 500):
                chunk = delete_ids[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(
                    f"DELETE FROM kombu_message WHERE id IN ({placeholders})",
                    chunk,
                )
        if restore_ids:
            for start in range(0, len(restore_ids), 500):
                chunk = restore_ids[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(
                    "UPDATE kombu_message SET visible = 1 "
                    f"WHERE id IN ({placeholders})",
                    chunk,
                )
        conn.commit()
        return counts, present_task_ids, truncated
    finally:
        conn.close()


def _prune_results(db: DBSession, *, now: datetime) -> int:
    result_path = sqlite_path_from_url(settings.CELERY_RESULT_BACKEND)
    if result_path is None or not result_path.exists():
        return 0
    cutoff = (now - timedelta(seconds=RESULT_EXPIRES_SECONDS)).replace(
        tzinfo=None
    )
    conn = _connect(result_path)
    try:
        tables = _tables(conn)
        deleted = 0
        if "celery_taskmeta" in tables:
            old_ids = [
                str(row["task_id"])
                for row in conn.execute(
                    "SELECT task_id FROM celery_taskmeta "
                    "WHERE date_done IS NOT NULL AND date_done < ? LIMIT 5000",
                    (cutoff.isoformat(sep=" "),),
                )
            ]
            if old_ids:
                active = {
                    task_id
                    for task_id, state in _entity_task_states(
                        db, set(old_ids)
                    ).items()
                    if state == "active"
                }
                deletable = [tid for tid in old_ids if tid not in active]
                for start in range(0, len(deletable), 500):
                    chunk = deletable[start:start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cursor = conn.execute(
                        "DELETE FROM celery_taskmeta "
                        f"WHERE task_id IN ({placeholders})",
                        chunk,
                    )
                    deleted += int(cursor.rowcount or 0)
        if "celery_tasksetmeta" in tables:
            cursor = conn.execute(
                "DELETE FROM celery_tasksetmeta "
                "WHERE date_done IS NOT NULL AND date_done < ?",
                (cutoff.isoformat(sep=" "),),
            )
            deleted += int(cursor.rowcount or 0)
        conn.commit()
        return deleted
    finally:
        conn.close()


def _prune_expired_leases() -> int:
    state_path = sqlite_path_from_url(settings.REDIS_STATE_URL)
    if state_path is None or not state_path.exists():
        return 0
    import time

    conn = _connect(state_path)
    try:
        if "run_execution_leases" not in _tables(conn):
            return 0
        cursor = conn.execute(
            "DELETE FROM run_execution_leases WHERE expires_ms <= ?",
            (int(time.time() * 1000),),
        )
        conn.commit()
        return int(cursor.rowcount or 0)
    finally:
        conn.close()


def _reconcile_stuck_runs(
    db: DBSession,
    *,
    now: datetime,
    broker_task_ids: set[str],
    broker_truncated: bool,
) -> dict[str, int]:
    from app.services.run_service import emit_event, reconcile_run_task_state

    counts = {"reconciled": 0, "lost_failed": 0}
    stale_before = now - timedelta(seconds=30)
    runs = db.scalars(
        select(AnalysisRun)
        .where(
            AnalysisRun.status.in_(_ACTIVE_RUN_STATUSES),
            AnalysisRun.updated_at < stale_before,
        )
        .order_by(AnalysisRun.updated_at.asc())
        .limit(_MAX_RUNS_PER_PASS)
    ).all()
    for run in runs:
        before = run.status
        recovered = reconcile_run_task_state(db, str(run.id), now=now)
        if recovered is not None and recovered.status != before:
            counts["reconciled"] += 1

    if broker_truncated:
        # The broker scan did not see every message; absence of a
        # message is not proof of loss this pass.
        return counts

    # Lost tasks: no broker message, no persisted result, no live
    # lease, and old enough that a worker would have recorded
    # something. Fail/cancel them instead of holding the session and
    # the active-run quota forever.
    lost_before = now - timedelta(
        seconds=max(settings.STALE_QUEUED_RUN_SECONDS, 600)
    )
    candidates = db.scalars(
        select(AnalysisRun)
        .where(
            AnalysisRun.status.in_(_ACTIVE_RUN_STATUSES),
            AnalysisRun.task_id.is_not(None),
            AnalysisRun.updated_at < lost_before,
        )
        .order_by(AnalysisRun.updated_at.asc())
        .limit(_MAX_RUNS_PER_PASS)
    ).all()
    result_path = sqlite_path_from_url(settings.CELERY_RESULT_BACKEND)
    result_states = _result_states(
        result_path, {str(run.task_id) for run in candidates}
    )
    for run in candidates:
        task_id = str(run.task_id)
        if task_id in broker_task_ids:
            continue
        if result_states.get(task_id) in (
            _TERMINAL_RESULT_STATES | {"STARTED", "RECEIVED", "RETRY"}
        ):
            continue  # reconcile_run_task_state owns these outcomes
        if _run_lease_active(db, task_id):
            continue
        try:
            if run.status == "cancelling":
                emit_event(
                    db,
                    str(run.id),
                    "run.cancelled",
                    step="recovery",
                    progress=int(run.progress_percent or 0),
                    message="The worker stopped before confirming cancellation.",
                    payload={"recovered": True},
                )
            else:
                emit_event(
                    db,
                    str(run.id),
                    "run.failed",
                    step="recovery",
                    progress=int(run.progress_percent or 0),
                    message=(
                        "The worker task was lost before the run recorded "
                        "a final state. Start a new analysis to continue."
                    ),
                    payload={"error_code": "task_dispatch_lost"},
                )
            counts["lost_failed"] += 1
        except Exception:
            db.rollback()
            logger.warning(
                "Desktop stuck-run recovery deferred (run_id=%s)", run.id
            )
    return counts


def reconcile_desktop_broker(db: DBSession, *, now: datetime | None = None) -> dict[str, Any]:
    """One desktop reconciliation pass; no-op off the desktop profile."""
    if not is_desktop_local(settings):
        return {"skipped": "not_desktop"}
    current = now or datetime.now(timezone.utc)
    broker_counts, broker_task_ids, truncated = _reconcile_broker(
        db, now=current
    )
    summary: dict[str, Any] = {
        "broker": broker_counts,
        "broker_truncated": truncated,
        "results_pruned": _prune_results(db, now=current),
        "leases_pruned": _prune_expired_leases(),
        "runs": _reconcile_stuck_runs(
            db,
            now=current,
            broker_task_ids=broker_task_ids,
            broker_truncated=truncated,
        ),
    }
    logger.info("Desktop broker reconciliation: %s", summary)
    return summary


def run_startup_reconciliation(db: DBSession | None = None) -> dict[str, Any]:
    """Startup maintenance reconciliation for the desktop sidecar.

    Scheduled maintenance (beat, every MAINTENANCE_INTERVAL_SECONDS)
    is the steady-state owner of this pass, but it is the wrong
    trigger for crash recovery: beat's persisted schedule can defer
    the first pass up to a full interval after launch, and the
    worker children start seconds after the API. Orphaned invisible
    broker messages from the previous session (app closed or killed
    mid-task) would sit unrestored and stuck runs non-terminal for
    that whole window even though everything needed to recover them
    is local. The sidecar therefore runs one pass after migrations
    and before starting the worker/beat children, so restored
    messages are already visible when the workers come up.

    Only the broker/result/lease/stuck-run reconciliation runs here,
    not full run_maintenance: retention/storage-counter sweeps are
    not startup-critical and must not delay worker startup. Beat
    still runs the full pass on its interval.

    Never raises: a reconciliation failure must not block startup —
    the API and workers still come up and the next scheduled
    maintenance pass retries. Returns the pass summary, or
    {"skipped": "not_desktop"} / {"error": <type name>}.
    """
    if not is_desktop_local(settings):
        return {"skipped": "not_desktop"}
    try:
        if db is not None:
            return reconcile_desktop_broker(db)
        from app.db.session import SessionLocal

        with SessionLocal() as session:
            return reconcile_desktop_broker(session)
    except Exception as exc:
        logger.warning(
            "Desktop startup reconciliation deferred (error_type=%s); "
            "scheduled maintenance will retry",
            type(exc).__name__,
        )
        return {"error": type(exc).__name__}
