from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import matplotlib as mpl
from matplotlib import pyplot as plt
import pytest

from app.config.settings import settings
from app.core import report_generator


def test_report_chart_style_matches_carbon_and_citrus_light_palette() -> None:
    expected = ("#D8691A", "#17756F", "#7A4A78", "#8A7A00", "#55697A")
    assert report_generator.CHART_PALETTE == expected

    with mpl.rc_context(report_generator.report_chart_style()):
        figure, axis = plt.subplots()
        axis.plot([0, 1], [0, 1])
        try:
            assert axis.lines[0].get_color() == expected[0]
        finally:
            plt.close(figure)


def test_report_font_files_are_optional(monkeypatch) -> None:
    monkeypatch.delenv("MELYRON_REPORT_FONT_DIR", raising=False)
    report_generator._font_face_css.cache_clear()
    try:
        assert report_generator._font_face_css() == ""
    finally:
        report_generator._font_face_css.cache_clear()


def _generate_report() -> Path:
    return report_generator.generate_report(
        task_id="windows-proactor-report",
        data={"n_rows": 2, "n_columns": 2, "columns": ["x", "target"]},
        eda={},
        operations=[],
        training={},
        task_type="unknown",
        target_column="",
    )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows subprocess-loop regression.")
def test_windows_report_generator_creates_valid_pdf_with_selector_global_policy(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    original_policy = asyncio.get_event_loop_policy()

    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        pdf_path = _generate_report()
    finally:
        asyncio.set_event_loop_policy(original_policy)

    assert pdf_path.is_file()
    assert pdf_path.stat().st_size > 0
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    assert list(tmp_path.glob(".*.tmp.pdf")) == []
    assert not any(
        thread.name.startswith("report-playwright")
        for thread in threading.enumerate()
    )


def test_playwright_resources_close_when_rendering_raises(tmp_path, monkeypatch):
    import playwright.async_api

    closed = []

    class Page:
        async def set_content(self, *_args, **_kwargs):
            raise playwright.async_api.Error("render failed")

        async def close(self):
            closed.append("page")

    class Browser:
        async def new_page(self):
            return Page()

        async def close(self):
            closed.append("browser")

    class Chromium:
        async def launch(self):
            return Browser()

    class Playwright:
        chromium = Chromium()

    class Manager:
        async def __aenter__(self):
            return Playwright()

        async def __aexit__(self, *_args):
            closed.append("playwright")

    monkeypatch.setattr(playwright.async_api, "async_playwright", Manager)

    with pytest.raises(report_generator.PdfRenderError, match="render failed"):
        report_generator._render_pdf_in_worker("<html></html>", tmp_path / "report.pdf")

    assert closed == ["page", "browser", "playwright"]


def test_failed_pdf_render_removes_temporary_file_and_does_not_return_success(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(NotImplementedError()),
    )

    with pytest.raises(NotImplementedError):
        _generate_report()

    assert not (tmp_path / "windows-proactor-report.pdf").exists()
    assert list(tmp_path.glob(".*.tmp.pdf")) == []
