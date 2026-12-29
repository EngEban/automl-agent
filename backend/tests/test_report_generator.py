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
        def set_default_timeout(self, *_args, **_kwargs):
            pass

        def set_default_navigation_timeout(self, *_args, **_kwargs):
            pass

        async def route(self, *_args, **_kwargs):
            pass

        async def set_content(self, *_args, **_kwargs):
            raise playwright.async_api.Error("render failed")

        async def close(self):
            closed.append("page")

    class Context:
        async def new_page(self):
            return Page()

        async def close(self):
            closed.append("context")

    class Browser:
        async def new_context(self, **kwargs):
            # BE-22: reports render with JavaScript disabled.
            assert kwargs.get("java_script_enabled") is False
            return Context()

        async def close(self):
            closed.append("browser")

    class Chromium:
        async def launch(self, *_args, **_kwargs):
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

    assert closed == ["page", "context", "browser", "playwright"]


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


def test_standard_generator_renders_eda_report_without_training(tmp_path, monkeypatch):
    rendered = {}

    def render_pdf(html, path, *, report_label, reference):
        assert report_label == "Automated analysis report"
        assert reference == "eda-only"
        rendered["html"] = html
        Path(path).write_bytes(b"%PDF-EDA-only")

    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", render_pdf)

    path = report_generator.generate_report(
        task_id="eda-only",
        data={
            "n_rows": 3,
            "n_columns": 2,
            "columns": ["feature", "target"],
            "missing_total": 0,
            "duplicate_rows": 0,
        },
        eda={},
        operations=[],
        training={},
        task_type="unknown",
        target_column="",
    )

    assert path.is_file()
    assert path.read_bytes().startswith(b"%PDF-")
    assert "N/A" in rendered["html"]
    assert "No cross-validation comparison results were supplied" in rendered["html"]


def test_standard_generator_renders_findings_as_escaped_html(tmp_path, monkeypatch):
    rendered = {}

    def render_pdf(html, path, *, report_label, reference):
        rendered.update(html=html, report_label=report_label, reference=reference)
        Path(path).write_bytes(b"%PDF-escaped-finding")

    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", render_pdf)

    report_generator.generate_report(
        task_id="escaped-finding",
        data={"n_rows": 3, "n_columns": 2, "columns": ["feature", "target"]},
        eda={
            "summary": {
                "important_findings": [
                    "Recorded finding: <script>alert('unsafe')</script>"
                ]
            }
        },
        operations=[],
        training={},
        task_type="unknown",
        target_column="",
    )

    assert rendered["report_label"] == "Automated analysis report"
    assert rendered["reference"] == "escaped-finding"
    assert "Recorded finding:" in rendered["html"]
    assert "&lt;script&gt;" in rendered["html"]
    assert "<script>" not in rendered["html"]
