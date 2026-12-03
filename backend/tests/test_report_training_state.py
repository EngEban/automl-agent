from __future__ import annotations

import pytest

from app.config.settings import settings
from app.services.report_training_state import (
    load_report_training_state,
    save_report_training_state,
)


def test_report_training_state_is_saved_per_session_and_run(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    training = {
        "run_id": "run-1",
        "results": [{"model": "RandomForest", "Accuracy": 0.9}],
        "best_model": "RandomForest",
        "metric_names": ["Accuracy"],
        "best_model_object": object(),
    }

    save_report_training_state("session-1", "run-1", training)

    saved = load_report_training_state("session-1", "run-1")
    assert saved is not None
    assert saved["session_id"] == "session-1"
    assert saved["run_id"] == "run-1"
    assert saved["training_completed"] is True
    assert saved["results"] == training["results"]
    assert "best_model_object" not in saved
    assert load_report_training_state("session-1", "run-2") is None


def test_report_training_state_rejects_path_like_identifiers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)

    with pytest.raises(ValueError, match="identifiers are invalid"):
        save_report_training_state("../session", "run-1", {})
