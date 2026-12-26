"""Celery application."""
from __future__ import annotations

from celery import Celery

from app.config.settings import settings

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
    ],
)

celery_app.conf.update(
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
    task_soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS,
    task_time_limit=max(
        settings.CELERY_TASK_TIME_LIMIT_SECONDS,
        settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10,
    ),
)
