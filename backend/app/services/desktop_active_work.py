"""Active-work counts for the desktop close warning (Batch 03).

Closing the desktop app stops the sidecar tree: training runs,
dataset imports, and feature-selection benchmarks do not keep
running in the background, and work interrupted mid-flight may not
resume on the next launch (recovery is best-effort per entity, see
desktop_reconciliation / import and benchmark recovery). The shell
therefore asks before closing while work is active, and it learns
that from the signed desktop ``GET /health`` body: this module
supplies the sanitized counts that ride there.

Counts only -- no ids, names, or owners -- because /health is an
unauthenticated loopback endpoint. ``queued`` counts as active: a
queued task has not run yet, and closing stops it from running
until (unless) recovery redispatches it on a later launch. Report
PDF rendering needs no separate count on desktop: the desktop
profile forces ``REPORT_RENDER_MODE=local``, so rendering happens
inside the run task that produced the report and is covered by the
run count.

Failure contract mirrors worker_health: any database failure
returns None and the health payload omits the field (unknown),
never breaking liveness. The shell treats unknown as "close
without warning" so a broken database can never trap the user in
the app; the alternative -- refusing to close -- is worse than a
missed warning, and recovery still reconciles whatever was
interrupted.
"""
from __future__ import annotations

import logging

from sqlalchemy import func, select
from sqlalchemy.orm import Session as DBSession

logger = logging.getLogger(__name__)

# Non-terminal lifecycle states shared by runs, imports, benchmarks.
ACTIVE_STATUSES = ("queued", "running", "cancelling")


def active_work_counts(db: DBSession | None = None) -> dict | None:
    """{runs, imports, benchmarks, total} or None when unknown."""
    try:
        if db is not None:
            return _counts(db)
        from app.db.session import SessionLocal

        with SessionLocal() as session:
            return _counts(session)
    except Exception as exc:  # visibility must not break liveness
        logger.warning(
            "Active-work count failed (error_type=%s); health omits it",
            type(exc).__name__,
        )
        return None


def _counts(db: DBSession) -> dict:
    from app.db.models import (
        AnalysisRun,
        DatasetImportJob,
        FeatureSelectionBenchmark,
    )

    def count(model) -> int:
        return int(
            db.scalar(
                select(func.count())
                .select_from(model)
                .where(model.status.in_(ACTIVE_STATUSES))
            )
            or 0
        )

    runs = count(AnalysisRun)
    imports = count(DatasetImportJob)
    benchmarks = count(FeatureSelectionBenchmark)
    # End the read transaction promptly: health is polled every few
    # seconds and must not hold a SQLite snapshot open.
    db.rollback()
    return {
        "runs": runs,
        "imports": imports,
        "benchmarks": benchmarks,
        "total": runs + imports + benchmarks,
    }
