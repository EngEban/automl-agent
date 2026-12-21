from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from app.services import standard_report_service


def _generate(**overrides):
    values = {
        "report_id": "session-1",
        "storage_id": "report-attempt-1",
        "analysis_id": "run-1",
        "report_mode": "standard",
        "data": {"dataset_name": "fixture"},
        "eda": {"summary": {}, "figures": {}},
        "operations": [],
        "training": {},
        "task_type": "classification",
        "target_column": "label",
        "session_id": "session-1",
        "run_id": "run-1",
    }
    values.update(overrides)
    return standard_report_service.generate_report_safely(**values)


def test_standard_report_storage_is_unique_per_run_and_retry(monkeypatch, tmp_path):
    report_dir = tmp_path / "reports"
    monkeypatch.setattr(standard_report_service.settings, "REPORT_DIR", report_dir)
    generator_task_ids = []

    def render(*, task_id, **_kwargs):
        generator_task_ids.append(task_id)
        report_dir.mkdir(parents=True, exist_ok=True)
        path = report_dir / f"{task_id}.pdf"
        path.write_bytes(f"%PDF-1.7 {task_id}".encode("ascii"))
        return path

    monkeypatch.setattr(standard_report_service, "generate_report", render)
    run_a = _generate(storage_id="run-a-first", run_id="run-a")
    run_b = _generate(storage_id="run-b-first", run_id="run-b")
    run_a_retry = _generate(storage_id="run-a-retry", run_id="run-a")

    path_a = Path(run_a["pdf_path"])
    path_b = Path(run_b["pdf_path"])
    path_a_retry = Path(run_a_retry["pdf_path"])
    assert run_a["status"] == run_b["status"] == run_a_retry["status"] == "success"
    assert len({path_a, path_b, path_a_retry}) == 3
    assert generator_task_ids == ["run-a-first", "run-b-first", "run-a-retry"]
    assert path_a.read_bytes() == b"%PDF-1.7 run-a-first"
    assert path_b.read_bytes() == b"%PDF-1.7 run-b-first"
    assert path_a_retry.read_bytes() == b"%PDF-1.7 run-a-retry"
    assert run_a["storage_id"] == path_a.stem
    assert run_b["run_id"] == "run-b"
    assert run_a["session_id"] == "session-1"
    assert run_a["report_mode"] == "standard"
    assert run_a["html_path"] is None


def test_failed_or_invalid_pdf_is_not_reported_as_success(monkeypatch, tmp_path):
    monkeypatch.setattr(standard_report_service.settings, "REPORT_DIR", tmp_path / "reports")

    def render_invalid(*, task_id, **_kwargs):
        path = tmp_path / "reports" / f"{task_id}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a PDF")
        return path

    monkeypatch.setattr(standard_report_service, "generate_report", render_invalid)
    result = _generate()

    assert result["status"] == "failed"
    assert result["error_code"] == "report_generation_failed"
    assert result["pdf_path"] is None
    assert result["html_path"] is None


def test_generator_exception_is_returned_as_a_safe_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(standard_report_service.settings, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(
        standard_report_service,
        "generate_report",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("private renderer detail")),
    )

    result = _generate()

    assert result["status"] == "failed"
    assert result["error_code"] == "report_generation_failed"
    assert result["pdf_path"] is None
    assert "private renderer detail" not in result["message"]


def test_service_rejects_unsupported_report_modes(monkeypatch, tmp_path):
    monkeypatch.setattr(standard_report_service.settings, "REPORT_DIR", tmp_path / "reports")

    try:
        _generate(report_mode="ai")
    except ValueError as exc:
        assert str(exc) == "Only standard report generation is supported."
    else:
        raise AssertionError("the standard report service accepted an unsupported mode")


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    backend_dir = Path(__file__).resolve().parents[1]
    environment = {
        **os.environ,
        # Import smoke tests do not need LiteLLM to fetch its remote cost map.
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=backend_dir,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_backend_import_registers_api_routes():
    result = _run_python(
        "import app.main; "
        "paths = {route.path for route in app.main.app.routes}; "
        "assert any(path.startswith('/api/analysis') for path in paths); "
        "assert any(path.startswith('/api/runs') for path in paths); "
        "assert any(path.startswith('/api/artifacts') for path in paths); "
        "print('Backend import successful; API routes registered')"
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "API routes registered" in result.stdout


def test_celery_worker_registers_legacy_and_pipeline_tasks():
    result = _run_python(
        "from app.worker.worker import celery_app; "
        "celery_app.loader.import_default_modules(); "
        "assert 'analyze_dataset' in celery_app.tasks; "
        "assert 'run_agent_task' in celery_app.tasks; "
        "print('Celery tasks registered:', 'analyze_dataset', 'run_agent_task')"
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "analyze_dataset" in result.stdout and "run_agent_task" in result.stdout
