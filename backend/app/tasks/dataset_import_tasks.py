"""Celery task for asynchronous dataset imports."""
from __future__ import annotations

from app.db.session import SessionLocal
from app.services.dataset_import_service import execute_import_job
from app.worker.worker import celery_app


@celery_app.task(name="dataset_import.execute", bind=True)
def run_dataset_import_task(self, job_id: str) -> dict:
    with SessionLocal() as db:
        return execute_import_job(
            db, job_id, task_id=self.request.id,
            session_factory=SessionLocal,
        )
