"""Beat-scheduled maintenance, email dispatch and backup (H-05/H-06).

These replace user-request-triggered recovery: Celery beat runs
them whether or not anyone is using the site. All are idempotent
and safe under redelivery (acks_late).
"""
from __future__ import annotations

import logging

from app.worker.worker import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(name="maintenance.run", acks_late=True, reject_on_worker_lost=True)
def run_maintenance_task() -> dict:
    from app.db.session import SessionLocal
    from app.services.maintenance import run_maintenance

    with SessionLocal() as db:
        summary = run_maintenance(db)
    return {key: str(value) for key, value in summary.items()}


@celery_app.task(
    name="maintenance.dispatch_email_outbox",
    acks_late=True,
    reject_on_worker_lost=True,
)
def dispatch_email_outbox_task() -> dict:
    from app.config.settings import is_desktop_local, settings

    if is_desktop_local(settings):
        return {"status": "disabled_desktop"}
    from app.db.session import SessionLocal
    from app.services.email_outbox import dispatch_pending

    with SessionLocal() as db:
        return dispatch_pending(db)


@celery_app.task(name="maintenance.backup", acks_late=True, reject_on_worker_lost=True)
def run_backup_task() -> dict:
    from app.config.settings import is_desktop_local, settings
    from app.services.backup_service import create_backup

    if is_desktop_local(settings) or not settings.BACKUP_DIR:
        return {"status": "disabled"}
    result = create_backup()
    return {"status": "ok", "archive": result["archive"], "bytes": result["bytes"]}
