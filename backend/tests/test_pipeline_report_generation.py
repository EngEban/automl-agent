from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.agents.pipeline_agent import executor


class _Database:
    def close(self) -> None:
        pass


def _setup_report_tool(monkeypatch, tmp_path: Path, *, fail_registration: bool = False):
    session = SimpleNamespace(
        user_id="owner-1",
        dataset_meta={},
        name="dataset.csv",
        source_path="/private/datasets/dataset.csv",
    )
    run = SimpleNamespace(session_id="session-1", requested_by="owner-1")
    state = {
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

    def create_artifact(_db, *, artifact_type, **kwargs):
        if fail_registration and artifact_type == "report":
            raise RuntimeError("registration failed")
        registered.append({"artifact_type": artifact_type, **kwargs})
        timeline.append(("artifact", artifact_type))

    monkeypatch.setattr(executor, "_check_run_cancellation", lambda _run_id: None)
    monkeypatch.setattr(executor, "get_session", lambda _db, _session_id: session)
    monkeypatch.setattr(executor, "get_run", lambda _db, _run_id: run)
    monkeypatch.setattr(executor, "_session_dir", lambda _session_id: session_dir)
    monkeypatch.setattr(executor, "_load_state", lambda _session_id: dict(state))
    monkeypatch.setattr(executor, "_load_raw", lambda _db, _session_id: object())
    monkeypatch.setattr(executor, "describe", lambda _df: {"loading_metadata": {}})
    monkeypatch.setattr(executor, "list_operations", lambda _db, _session_id: [])
    monkeypatch.setattr(executor, "get_latest_run_for_session", lambda _db, _session_id: None)
    monkeypatch.setattr(executor, "list_model_versions", lambda _db, _session_id: [])
    monkeypatch.setattr(executor.settings, "REPORT_DIR", report_dir)
    monkeypatch.setattr(
        executor,
        "generate_report_safely",
        lambda **_kwargs: {"status": "success", "pdf_path": str(pdf_path), "html_path": None},
    )
    monkeypatch.setattr(
        executor,
        "emit_event",
        lambda _db, _run_id, event_type, **_kwargs: timeline.append(("event", event_type)),
    )
    monkeypatch.setattr(executor, "create_artifact", create_artifact)
    monkeypatch.setattr(
        executor,
        "generate_notebook",
        lambda **_kwargs: tmp_path / "notebook.ipynb",
    )
    monkeypatch.setattr(
        executor,
        "update_session",
        lambda _db, session_id, **kwargs: status_updates.append((session_id, kwargs["status"])),
    )
    return _Database(), timeline, registered, status_updates


def test_report_completed_event_follows_artifact_registration(monkeypatch, tmp_path):
    db, timeline, registered, status_updates = _setup_report_tool(monkeypatch, tmp_path)

    result = executor._tool_generate_report(
        "session-1", {}, db, run_id="run-1", user_id="owner-1"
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
    assert status_updates == [("session-1", "reported")]


def test_report_registration_failure_is_persisted_as_failed(monkeypatch, tmp_path):
    db, timeline, _registered, status_updates = _setup_report_tool(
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
