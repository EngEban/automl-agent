"""Celery application."""
from __future__ import annotations

import os

from celery import Celery

from celery.signals import beat_init, worker_ready

from app.config.settings import is_desktop_local, settings, validate_security_settings

_DESKTOP_LOCAL = is_desktop_local(settings)
# Desktop results live in a SQLite file the user keeps: keep them a
# day (the app may be closed overnight, and stuck-run reconciliation
# reads the persisted outcome on next launch), and let scheduled
# maintenance prune past that instead of relying on Celery's daily
# backend-cleanup beat entry firing while the app happens to be open.
DESKTOP_RESULT_EXPIRES_SECONDS = 86_400

# BLAS/OpenMP thread ceilings (P-09), set before any task module
# imports numpy/torch so concurrent training tasks share cores
# instead of each spawning a thread per core. Explicit operator
# values in the environment always win.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_var, str(settings.ESTIMATOR_MAX_JOBS))

celery_app = Celery(
    "AutoML",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=[
        "app.tasks.analyze",
        "app.tasks.agent_tasks",
        "app.tasks.standard_tasks",
        "app.tasks.targetless_tasks",
        "app.tasks.feature_selection_benchmark_tasks",
        "app.tasks.image_tasks",
        "app.tasks.dataset_import_tasks",
        "app.tasks.maintenance_tasks",
        "app.tasks.report_tasks",
    ],
)

def worker_recycling_config(profile: str | None = None) -> dict[str, int]:
    """Child recycling per queue family (BE-27).

    Celery conf is per worker process, and compose runs training and
    light queues in separate processes, so the profile (set via
    CELERY_WORKER_PROFILE in compose) selects the limits. Training
    children recycle sooner and at a higher RSS ceiling; light
    children handle many small tasks.
    """
    selected = (profile or settings.CELERY_WORKER_PROFILE or "light").lower()
    if selected == "training":
        return {
            "worker_max_tasks_per_child": (
                settings.CELERY_TRAINING_WORKER_MAX_TASKS_PER_CHILD
            ),
            "worker_max_memory_per_child": (
                settings.CELERY_TRAINING_WORKER_MAX_MEMORY_PER_CHILD_KB
            ),
        }
    return {
        "worker_max_tasks_per_child": (
            settings.CELERY_LIGHT_WORKER_MAX_TASKS_PER_CHILD
        ),
        "worker_max_memory_per_child": (
            settings.CELERY_LIGHT_WORKER_MAX_MEMORY_PER_CHILD_KB
        ),
    }


celery_app.conf.update(
    **worker_recycling_config(),
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    # Status recovery reads the Redis result backend from API requests. Keep a
    # broker outage from turning that read into an unbounded HTTP wait.
    redis_socket_timeout=2.0,
    redis_socket_connect_timeout=2.0,
    redis_retry_on_timeout=False,
    broker_connection_retry_on_startup=True,
    # Dataset training tasks can run for a long time. A low prefetch value
    # prevents one worker process from reserving many tasks it cannot start.
    worker_prefetch_multiplier=1,
    # Keep the application's logging configuration instead of letting Celery
    # replace root handlers during worker startup.
    worker_hijack_root_logger=False,
    # Redelivery-safe by default (H-06): a worker dying mid-task must
    # not lose the message. Run/import tasks are idempotent via their
    # lease/attempt guards; maintenance/outbox/backup are idempotent.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_acks_on_failure_or_timeout=True,
    # Run/import/agent state of record lives in PostgreSQL; the Redis
    # result is only a short-lived recovery signal (P-10), so expire
    # it quickly instead of accumulating two-hour task results.
    result_expires=DESKTOP_RESULT_EXPIRES_SECONDS if _DESKTOP_LOCAL else 3600,
    # Queue isolation (P-02): long training must not head-of-line
    # block imports, agent turns, or maintenance. Compose runs a
    # training worker and a light worker (imports+agent+light) with
    # separate concurrency/memory limits; scale each independently.
    # The default queue is "light" so a newly added task can never
    # silently land behind multi-hour training jobs.
    task_default_queue="light",
    task_routes={
        "analyze_dataset": {"queue": "training"},
        "run_standard_automl_task": {"queue": "training"},
        "run_targetless_task": {"queue": "training"},
        "run_image_training_task": {"queue": "training"},
        "run_feature_selection_benchmark_task": {"queue": "training"},
        "dataset_import.execute": {"queue": "imports"},
        "run_agent_task": {"queue": "agent"},
        "maintenance.run": {"queue": "light"},
        "maintenance.dispatch_email_outbox": {"queue": "light"},
        "maintenance.backup": {"queue": "light"},
        "reports.render_pdf": {"queue": "light"},
    },
    broker_heartbeat=30,
    # Beat schedule (H-06): recovery/retention/outbox/backup run on a
    # clock, not when a user happens to open a page. Run exactly one
    # beat process (compose service autodata-beat).
    # Desktop: maintenance only. There is no mail server or scheduled
    # server backup in the single-user sidecar, and beat messages for
    # them would accumulate in the SQLite broker for nothing.
    beat_schedule=(
        {
            "maintenance": {
                "task": "maintenance.run",
                "schedule": float(settings.MAINTENANCE_INTERVAL_SECONDS),
            },
        }
        if _DESKTOP_LOCAL
        else {
            "maintenance": {
                "task": "maintenance.run",
                "schedule": float(settings.MAINTENANCE_INTERVAL_SECONDS),
            },
            "email-outbox": {
                "task": "maintenance.dispatch_email_outbox",
                "schedule": 60.0,
            },
            "backup": {
                "task": "maintenance.backup",
                "schedule": float(settings.BACKUP_INTERVAL_HOURS * 3600),
            },
        }
    ),
    task_soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS,
    task_time_limit=max(
        settings.CELERY_TASK_TIME_LIMIT_SECONDS,
        settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10,
    ),
    # Redis visibility timeout (BE-4): with task_acks_late, a task
    # still running when the visibility timeout expires is redelivered
    # to another worker and executed twice. The Redis default (3600s)
    # is below the ~2h hard limit, so set it above the hard limit
    # plus an hour of ack/redelivery margin. Derived from the same
    # settings as task_time_limit so the two can never drift apart.
    # visibility_timeout is a Redis/SQS transport option. Keep it set
    # explicitly (above the hard limit) for Redis and for the in-memory
    # test broker so the invariant is always visible in config; only
    # the desktop sqla+sqlite transport must not receive it, because
    # kombu forwards unknown sqla options to SQLAlchemy create_engine,
    # which rejects them.
    broker_transport_options=(
        # Desktop SQLite broker: wait out writer contention between
        # API/worker/beat instead of failing publishes with
        # "database is locked" at the sqlite3 default timeout.
        {"connect_args": {"timeout": 30.0}}
        if settings.CELERY_BROKER_URL.startswith(("sqla+", "sqlalchemy+"))
        else {
            "visibility_timeout": max(
                settings.CELERY_TASK_TIME_LIMIT_SECONDS,
                settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10,
            )
            + 3600,
        }
    ),
)


@worker_ready.connect
def _validate_worker_security(**_kwargs) -> None:
    """Worker refuses the same unsafe config the API refuses (H-01)."""
    validate_security_settings(settings)
    settings.ensure_dirs()


@beat_init.connect
def _validate_beat_security(**_kwargs) -> None:
    validate_security_settings(settings)
