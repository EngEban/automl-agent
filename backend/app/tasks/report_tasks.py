"""PDF rendering on the light queue (D-06).

Chromium/Playwright live only in the worker image; the API image is
slim and dispatches rendering here when REPORT_RENDER_MODE=worker.
Paths are validated to stay inside configured storage so a forged
task message cannot make the worker read/write arbitrary files.
"""
from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

from app.worker.worker import celery_app

logger = logging.getLogger(__name__)


def _storage_path(value: str) -> Path:
    from app.services.storage_backend import get_storage_backend

    return get_storage_backend().resolve_within_roots(value)


@celery_app.task(
    name="reports.render_pdf",
    acks_late=True,
    reject_on_worker_lost=True,
)
def render_pdf_task(
    html_path: str,
    output_path: str,
    report_label: str = "Automated analysis report",
    reference: str = "",
) -> dict:
    from app.core.report_generator import render_pdf_local

    source = _storage_path(html_path)
    destination = _storage_path(output_path)
    html = source.read_text(encoding="utf-8")
    # INF-M12: render beside the destination and publish atomically, so
    # a failed/timed-out render never leaves a partial PDF at the final
    # path; the staged HTML is removed only after success, keeping
    # acks_late redelivery possible after worker loss.
    staging = destination.with_name(f".{destination.stem}.{uuid.uuid4().hex}.tmp.pdf")
    try:
        render_pdf_local(html, staging, report_label, reference)
        os.replace(staging, destination)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
    source.unlink(missing_ok=True)
    return {"status": "ok", "bytes": destination.stat().st_size}
