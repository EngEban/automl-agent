"""BE-H1: PDF semaphore must not leak on inner render timeout."""
from __future__ import annotations


import pytest

from app.core import report_generator
from app.core.report_generator import PdfRenderError


def _slots():
    return report_generator._pdf_render_semaphore._value


def test_inner_timeout_releases_semaphore(monkeypatch, tmp_path):
    before = _slots()

    def inner_timeout(html, output_path, label, reference, on_timeout=None):
        # Inner deadline fired; the render thread has finished.
        raise PdfRenderError("PDF rendering timed out.")

    monkeypatch.setattr(
        report_generator, "_render_pdf_local_bounded", inner_timeout
    )
    for _ in range(3):
        with pytest.raises(PdfRenderError):
            report_generator.render_pdf_local("<html/>", tmp_path / "x.pdf")
    assert _slots() == before


def test_outer_timeout_holds_slot_until_thread_finishes(monkeypatch, tmp_path):
    before = _slots()
    captured = {}

    def outer_timeout(html, output_path, label, reference, on_timeout=None):
        captured["on_timeout"] = on_timeout
        exc = PdfRenderError("PDF rendering timed out.")
        exc.render_thread_running = True
        raise exc

    monkeypatch.setattr(
        report_generator, "_render_pdf_local_bounded", outer_timeout
    )
    with pytest.raises(PdfRenderError):
        report_generator.render_pdf_local("<html/>", tmp_path / "x.pdf")
    assert _slots() == before - 1  # still held by the running thread
    captured["on_timeout"]()
    captured["on_timeout"]()  # idempotent
    assert _slots() == before
