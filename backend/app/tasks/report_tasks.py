"""PDF rendering on the light queue (D-06).

Chromium/Playwright live only in the worker image; the API image is
slim and dispatches rendering here when REPORT_RENDER_MODE=worker.
Paths are validated to stay inside configured storage so a forged
task message cannot make the worker read/write arbitrary files.
"""
from __future__ import annotations

import logging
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
    try:
        html = source.read_text(encoding="utf-8")
        render_pdf_local(html, destination, report_label, reference)
        return {"status": "ok", "bytes": destination.stat().st_size}
    finally:
        # The staged HTML contains user report data; remove it even
        # if the dispatching API process died before its own cleanup.
        source.unlink(missing_ok=True)
