from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agents.pipeline_agent import executor
from app.services import standard_report_service
from app.services.report_training_state import (
    load_report_training_state,
    save_report_training_state,
)


class _Database:
    def close(self) -> None:
        pass


def _setup_report_tool(
    monkeypatch,
    tmp_path: Path,
    *,
    fail_registration: bool = False,
    run_status: str = "running",
):
    session = SimpleNamespace(
        user_id="owner-1",
        dataset_meta={},
        name="Penguins",
        source_path="/private/datasets/dataset.csv",
    )
    run = SimpleNamespace(
        session_id="session-1",
        requested_by="owner-1",
        status=run_status,
    )
    state = {
        "run_id": "run-1",
        "training_completed": True,
        "results": [{"model": "RandomForest", "Accuracy": 0.9}],
        "best_model": "RandomForest",
        "best_score": 0.9,
        "metric": "Accuracy",
        "metric_names": ["Accuracy"],
        "task_type": "classification",
        "target_column": "label",
    }
    session_dir = tmp_path / "session-data"
    session_dir.mkdir()
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    pdf_path = report_dir / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 test")
    timeline: list[tuple[str, str]] = []
    registered: list[dict] = []
    status_updates: list[tuple[str, str]] = []
    report_requests: list[dict] = []
    def generate_notebook(**kwargs):
        output_dir = Path(kwargs["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "Penguins_notebook.ipynb"
        path.write_text('{"cells":[],"nbformat":4}', encoding="utf-8")
        return path

    def create_artifact(_db, *, artifact_type, **kwargs):
        if fail_registration and artifact_type == "report":
            raise RuntimeError("registration failed")
        registered.append({"artifact_type": artifact_type, **kwargs})
        timeline.append(("artifact", artifact_type))

    monkeypatch.setattr(executor, "_check_run_cancellation", lambda _run_id: None)
    monkeypatch.setattr(
        executor.trainer_mod,
        "train_and_evaluate",
        lambda *_args, **_kwargs: pytest.fail("Creating a report must not retrain models."),
    )
    monkeypatch.setattr(executor, "get_session", lambda _db, _session_id: session)
    monkeypatch.setattr(executor, "get_run", lambda _db, _run_id: run)
    monkeypatch.setattr(executor, "_session_dir", lambda _session_id: session_dir)
    monkeypatch.setattr(executor, "generate_notebook", generate_notebook)
    monkeypatch.setattr(executor, "_load_state", lambda _session_id: dict(state))
    monkeypatch.setattr(
        executor,
        "load_report_training_state",
        lambda _session_id, requested_run_id: dict(state) if requested_run_id == "run-1" else None,
    )
    monkeypatch.setattr(executor, "_load_raw", lambda _db, _session_id: object())
    monkeypatch.setattr(executor, "describe", lambda _df: {"loading_metadata": {}})
    monkeypatch.setattr(executor, "list_operations", lambda _db, _session_id: [])
    monkeypatch.setattr(executor, "get_latest_run_for_session", lambda _db, _session_id: None)
    monkeypatch.setattr(executor, "list_model_versions", lambda _db, _session_id: [])
    monkeypatch.setattr(executor.settings, "REPORT_DIR", report_dir)
    def generate_report(**kwargs):
        report_requests.append(kwargs)
        return {
            "status": "success",
            "pdf_path": str(pdf_path),
            "html_path": None,
            "report_mode": kwargs["report_mode"],
            "generator": "report_agent" if kwargs["report_mode"] == "ai" else "standard_report_generator",
        }

    monkeypatch.setattr(executor, "generate_report_safely", generate_report)
    monkeypatch.setattr(
        executor,
        "emit_event",
        lambda _db, _run_id, event_type, **_kwargs: timeline.append(("event", event_type)),
    )
    monkeypatch.setattr(executor, "create_artifact", create_artifact)
    monkeypatch.setattr(
        executor,
        "update_session",
        lambda _db, session_id, **kwargs: status_updates.append((session_id, kwargs["status"])),
    )
    return _Database(), timeline, registered, status_updates, report_requests, run


@pytest.mark.parametrize("requested_mode", ["standard", "ai"])
def test_pipeline_report_tool_always_uses_standard(monkeypatch, tmp_path, requested_mode):
    db, timeline, registered, status_updates, report_requests, run = _setup_report_tool(
        monkeypatch, tmp_path,
    )

    result = executor._tool_generate_report(
        "session-1", {"report_mode": requested_mode}, db, run_id="run-1", user_id="owner-1"
    )

    assert result["status"] == "success"
    assert result["artifact_registered"] is True
    assert timeline[:3] == [
        ("event", "report.started"),
        ("artifact", "report"),
        ("event", "report.completed"),
    ]
    assert registered[0]["artifact_type"] == "report"
    assert registered[0]["meta"]["pdf_available"] is True
    assert registered[0]["meta"]["report_mode"] == "standard"
    assert report_requests[0]["report_mode"] == "standard"
    assert report_requests[0]["run_id"] == "run-1"
    assert status_updates == [("session-1", "reported")]
    assert run.status == "running"


def test_notebook_artifact_is_persisted_for_its_run(monkeypatch, tmp_path):
    db, _timeline, registered, _status_updates, _report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )

    result = executor._tool_generate_report(
        "session-1",
        {"report_mode": "standard"},
        db,
        run_id="run-1",
        user_id="owner-1",
    )

    notebook = registered[1]
    notebook_path = Path(notebook["file_path"])
    assert notebook["artifact_type"] == "notebook"
    assert notebook["meta"]["run_id"] == "run-1"
    assert notebook_path == Path(result["notebook_path"])
    assert notebook_path.parts[-3] == "training_runs"
    assert notebook_path.name == "Penguins_notebook.ipynb"
    assert notebook_path.is_file()
    assert notebook_path.read_text(encoding="utf-8") == '{"cells":[],"nbformat":4}'


def test_same_dataset_name_keeps_notebooks_and_report_storage_separate_per_run(
    monkeypatch, tmp_path
):
    db, _timeline, _registered, _status_updates, report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )
    first = executor._tool_generate_report(
        "session-1",
        {"report_mode": "standard"},
        db,
        run_id="run-1",
        user_id="owner-1",
    )
    second = executor._tool_generate_report(
        "session-1",
        {"report_mode": "standard"},
        db,
        run_id="run-2",
        user_id="owner-1",
    )

    first_notebook = Path(first["notebook_path"])
    second_notebook = Path(second["notebook_path"])
    assert first_notebook.name == second_notebook.name == "Penguins_notebook.ipynb"
    assert first_notebook != second_notebook
    assert first_notebook.is_file() and second_notebook.is_file()
    assert first_notebook.read_text(encoding="utf-8") == '{"cells":[],"nbformat":4}'
    assert second_notebook.read_text(encoding="utf-8") == '{"cells":[],"nbformat":4}'
    assert report_requests[0]["storage_id"] != report_requests[1]["storage_id"]


def test_report_files_and_artifact_rows_are_isolated_per_run_and_retry(
    monkeypatch, tmp_path
):
    db, _timeline, registered, _status_updates, _report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )
    monkeypatch.setattr(executor, "generate_report_safely", standard_report_service.generate_report_safely)
    generated_ids = []

    def render(*, task_id, **_kwargs):
        generated_ids.append(task_id)
        path = Path(executor.settings.REPORT_DIR) / f"{task_id}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"%PDF-1.7 {task_id}".encode("ascii"))
        return path

    monkeypatch.setattr(standard_report_service, "generate_report", render)
    results = [
        executor._tool_generate_report(
            "session-1", {"report_mode": "standard"}, db,
            run_id=run_id, user_id="owner-1",
        )
        for run_id in ("run-1", "run-2", "run-1")
    ]
    reports = [item for item in registered if item["artifact_type"] == "report"]
    paths = [Path(result["pdf_path"]) for result in results]

    assert all(result["status"] == "success" for result in results)
    assert len(set(paths)) == 3
    assert paths[0].read_bytes() == f"%PDF-1.7 {generated_ids[0]}".encode("ascii")
    assert paths[1].read_bytes() == f"%PDF-1.7 {generated_ids[1]}".encode("ascii")
    assert paths[2].read_bytes() == f"%PDF-1.7 {generated_ids[2]}".encode("ascii")
    assert [item["meta"]["run_id"] for item in reports] == ["run-1", "run-2", "run-1"]
    assert [item["meta"]["storage_id"] for item in reports] == generated_ids
    assert [Path(item["file_path"]) for item in reports] == paths
    assert all(item["meta"]["format"] == "pdf" for item in reports)
    assert all(result["html_path"] is None for result in results)


def test_invalid_standard_pdf_does_not_register_a_successful_report(
    monkeypatch, tmp_path
):
    db, timeline, registered, _status_updates, _report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )
    monkeypatch.setattr(executor, "generate_report_safely", standard_report_service.generate_report_safely)

    def render_invalid(*, task_id, **_kwargs):
        path = Path(executor.settings.REPORT_DIR) / f"{task_id}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"invalid")
        return path

    monkeypatch.setattr(standard_report_service, "generate_report", render_invalid)
    result = executor._tool_generate_report(
        "session-1", {"report_mode": "standard"}, db,
        run_id="run-1", user_id="owner-1",
    )

    assert result["status"] == "failed"
    assert result["artifact_registered"] is False
    assert not any(item["artifact_type"] == "report" for item in registered)
    assert ("event", "report.failed") in timeline
    assert ("event", "report.completed") not in timeline


@pytest.mark.parametrize("report_mode", ["standard", "ai"])
def test_completed_run_report_does_not_emit_pipeline_events(monkeypatch, tmp_path, report_mode):
    db, timeline, registered, _status_updates, _report_requests, run = _setup_report_tool(
        monkeypatch, tmp_path, run_status="succeeded",
    )

    result = executor._tool_generate_report(
        "session-1",
        {"report_mode": report_mode},
        db,
        run_id="run-1",
        user_id="owner-1",
    )

    assert result["status"] == "success"
    assert result["artifact_registered"] is True
    assert registered[0]["meta"]["report_mode"] == "standard"
    assert timeline == [("artifact", "report"), ("artifact", "notebook")]
    assert run.status == "succeeded"


def test_report_registration_failure_is_persisted_as_failed(monkeypatch, tmp_path):
    db, timeline, _registered, status_updates, _report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path, fail_registration=True
    )

    result = executor._tool_generate_report(
        "session-1", {}, db, run_id="run-1", user_id="owner-1"
    )

    assert result["status"] == "failed"
    assert result["artifact_registered"] is False
    assert result["error_code"] == "report_artifact_registration_failed"
    assert ("event", "report.failed") in timeline
    assert ("event", "report.completed") not in timeline
    assert status_updates == []


def test_standard_report_can_use_saved_dataset_without_training(monkeypatch, tmp_path):
    db, _timeline, _registered, _status_updates, report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )
    monkeypatch.setattr(executor, "_load_state", lambda _session_id: {})

    result = executor._tool_generate_report(
        "session-1", {"report_mode": "standard"}, db,
    )

    assert result["status"] == "success"
    assert report_requests[0]["training"]["results"] == []
    assert report_requests[0]["training"]["best_model_name"] is None
    assert report_requests[0]["task_type"] == "unknown"


def test_standard_report_with_missing_run_snapshot_uses_eda_only(monkeypatch, tmp_path):
    db, _timeline, _registered, _status_updates, report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )
    monkeypatch.setattr(executor, "_load_state", lambda _session_id: {})
    monkeypatch.setattr(executor, "load_report_training_state", lambda *_args: None)

    executor._tool_generate_report(
        "session-1",
        {"report_mode": "standard"},
        db,
        run_id="run-1",
    )

    assert report_requests[0]["training"]["results"] == []
    assert report_requests[0]["training"]["best_model_name"] is None


def test_eda_only_request_does_not_reuse_stale_session_training(monkeypatch, tmp_path):
    db, _timeline, _registered, _status_updates, report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )

    executor._tool_generate_report(
        "session-1",
        {"report_mode": "standard"},
        db,
        allow_eda_only=True,
    )

    assert report_requests[0]["training"]["results"] == []
    assert report_requests[0]["training"]["best_model_name"] is None


def test_pipeline_report_tool_ignores_ai_mode_without_training_results(monkeypatch, tmp_path):
    db, _timeline, _registered, _status_updates, report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )
    monkeypatch.setattr(executor, "_load_state", lambda _session_id: {})

    result = executor._tool_generate_report(
        "session-1", {"report_mode": "ai"}, db,
    )

    assert result["status"] == "success"
    assert report_requests[0]["report_mode"] == "standard"
    assert report_requests[0]["training"]["results"] == []


def test_standard_report_does_not_use_training_state_from_another_run(monkeypatch, tmp_path):
    db, _timeline, _registered, _status_updates, report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )

    executor._tool_generate_report(
        "session-1", {"report_mode": "standard"}, db, run_id="run-other",
        user_id="owner-1",
    )

    assert report_requests[0]["training"]["results"] == []
    assert report_requests[0]["training"]["best_model_name"] is None


def test_completed_run_snapshot_is_used_by_the_requested_report(monkeypatch, tmp_path):
    db, _timeline, _registered, _status_updates, report_requests, _run = _setup_report_tool(
        monkeypatch, tmp_path,
    )
    storage_root = tmp_path / "storage"
    monkeypatch.setattr(executor.settings, "STORAGE_DIR", storage_root)
    monkeypatch.setattr(executor, "SESSIONS_DIR", storage_root / "sessions")
    monkeypatch.setattr(executor, "_load_state", lambda _session_id: {})
    monkeypatch.setattr(executor, "load_report_training_state", load_report_training_state)
    save_report_training_state(
        "session-1",
        "run-1",
        {
            "results": [{"model": "RandomForest", "Accuracy": 0.9}],
            "best_model": "RandomForest",
            "best_score": 0.9,
            "metric": "Accuracy",
            "metric_names": ["Accuracy"],
            "task_type": "classification",
            "target_column": "label",
        },
    )

    executor._tool_generate_report(
        "session-1", {"report_mode": "standard"}, db, run_id="run-1", user_id="owner-1",
    )

    assert report_requests[0]["training"]["results"] == [
        {"model": "RandomForest", "Accuracy": 0.9}
    ]
    assert report_requests[0]["training"]["best_model_name"] == "RandomForest"
    assert report_requests[0]["report_mode"] == "standard"
