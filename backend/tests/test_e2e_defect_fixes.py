"""Regression tests for the two defects found by the E2E user journey.

1. Image training under Celery prefork (daemonic worker) failed with
   the default IMAGE_TRAIN_MAX_DATALOADER_WORKERS=2 because daemonic
   processes may not spawn DataLoader children.
2. Portable notebook export for a successful Standard tabular run
   returned 422 because the exact feature columns training consumed
   were never recorded in the run snapshot, and the error message was
   replaced by a generic validation_error.
"""
from __future__ import annotations

import multiprocessing
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.routes import artifacts as artifacts_route
from app.services import notebook_export
from app.services.image_training import effective_dataloader_workers, make_loader
from app.services.notebook_export import recorded_configuration
from app.services.report_training_state import (
    load_report_training_state,
    save_report_training_state,
)


def _daemonic_loader_workers(queue) -> None:
    from torch.utils.data import TensorDataset
    import torch

    dataset = TensorDataset(torch.zeros(4, 2), torch.zeros(4, dtype=torch.long))
    loader = make_loader(dataset, batch_size=2, shuffle=False, seed=1, num_workers=2)
    batches = list(loader)
    queue.put((loader.num_workers, len(batches)))


def test_dataloader_workers_zero_in_daemonic_process():
    """Celery prefork children are daemonic and cannot spawn loaders."""
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    proc = ctx.Process(target=_daemonic_loader_workers, args=(queue,), daemon=True)
    proc.start()
    proc.join(timeout=60)
    assert proc.exitcode == 0
    workers, batches = queue.get(timeout=10)
    assert workers == 0
    assert batches == 2


def test_dataloader_workers_preserved_when_not_daemonic():
    assert not multiprocessing.current_process().daemon
    assert effective_dataloader_workers(2) == 2
    assert effective_dataloader_workers(0) == 0


def test_snapshot_keeps_feature_columns(tmp_path, monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    save_report_training_state(
        "session-1",
        "run-1",
        {
            "results": [{"model": "LogisticRegression"}],
            "best_model": "LogisticRegression",
            "task_type": "classification",
            "target_column": "label",
            "feature_columns": ["x1", "x2"],
        },
    )
    loaded = load_report_training_state("session-1", "run-1")
    assert loaded is not None
    assert loaded["feature_columns"] == ["x1", "x2"]


def test_standard_run_recorded_feature_columns_from_snapshot(monkeypatch):
    """Standard runs record no feature_columns in execution_configuration;
    the training snapshot is the recorded source for notebook export."""
    session = SimpleNamespace(id="s1", target_column="label", dataset_meta={})
    run = SimpleNamespace(
        id="r1",
        config_json={
            "execution_configuration": {
                "target_column": "label",
                "task_type": "classification",
                "effective_training": {"test_size": 0.2, "random_state": 42},
            }
        },
    )
    monkeypatch.setattr(
        notebook_export,
        "load_report_training_state",
        lambda _s, _r: {
            "task_type": "classification",
            "target_column": "label",
            "feature_columns": ["x1", "x2"],
            "best_model": "LogisticRegression",
            "preprocessing_config": {},
            "evaluation": {"test_size": 0.2, "random_state": 42},
        },
    )
    recorded = recorded_configuration(session, run)
    assert recorded["feature_columns"] == ["x1", "x2"]


def test_export_error_message_is_precise_not_generic(monkeypatch):
    session = SimpleNamespace(
        id="s1", user_id="user-1", dataset_meta={}, source_path="/x/data.csv",
        name="Data",
    )
    run = SimpleNamespace(
        id="r1", session_id="s1", requested_by="user-1", status="succeeded",
        config_json={},
    )
    monkeypatch.setattr(artifacts_route.crud, "get_session", lambda _db, _id: session)
    monkeypatch.setattr(artifacts_route.crud, "get_run", lambda _db, _id: run)
    monkeypatch.setattr(notebook_export, "load_report_training_state", lambda _s, _r: None)
    with pytest.raises(HTTPException) as exc:
        artifacts_route.export_portable_notebook(
            "s1", "r1", db=None, current_user=SimpleNamespace(id="user-1"),
            environment="download",
        )
    assert exc.value.status_code == 422
    assert exc.value.detail == {
        "code": "missing_reproducibility_metadata",
        "message": (
            "This run is missing the recorded configuration needed to "
            "reproduce it in a notebook."
        ),
    }
