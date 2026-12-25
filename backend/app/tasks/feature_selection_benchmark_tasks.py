"""Celery execution for Feature Selection benchmarks (P3).

The task is idempotent and redelivery-safe: ``acks_late`` +
``reject_on_worker_lost`` return the message to the broker if a worker
dies, and the service layer claims/reclaims the benchmark through its DB
lease, skipping candidates that already finished. Cooperative
cancellation is checked between candidates and folds (and inside SFS).
"""
from __future__ import annotations

import logging
from typing import Any

from celery.exceptions import SoftTimeLimitExceeded

from app.config.settings import settings
from app.db.session import SessionLocal
from app.services.core_execution_service import load_dataset
from app.services.feature_selection_benchmark import execute_benchmark
from app.worker.worker import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    name="run_feature_selection_benchmark_task",
    acks_late=True,
    reject_on_worker_lost=True,
    soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS,
    time_limit=max(
        settings.CELERY_TASK_TIME_LIMIT_SECONDS,
        settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10,
    ),
)
def run_feature_selection_benchmark_task(benchmark_id: str) -> dict[str, Any]:
    """Execute one benchmark; all lifecycle state lives in PostgreSQL."""
    db = SessionLocal()
    try:
        return execute_benchmark(
            db,
            benchmark_id,
            dataset_loader=load_dataset,
            session_factory=SessionLocal,
        )
    except SoftTimeLimitExceeded:
        # The benchmark row keeps its lease heartbeat; once stale, a
        # redelivery or an idempotent replay reclaims and resumes it
        # without duplicating completed candidates.
        logger.warning(
            "Benchmark task hit the soft time limit (benchmark_id=%s)",
            benchmark_id,
        )
        db.rollback()
        return {"status": "time_limit_exceeded", "benchmark_id": benchmark_id}
    finally:
        db.close()
