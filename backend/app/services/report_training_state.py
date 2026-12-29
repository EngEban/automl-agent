"""Persist report-safe training outputs by owned session and AnalysisRun."""
from __future__ import annotations

import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any

from app.config.settings import settings

logger = logging.getLogger(__name__)
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_TRAINING_FIELDS = (
    "results",
    "best_model",
    "best_score",
    "metric",
    "metric_names",
    "cv_selection_score",
    "selection_metric",
    "evaluation",
    "final_test_metrics",
    "preprocessing_operations",
    "feature_selection",
    "feature_selection_config",
    "feature_selection_execution",
    "feature_selection_shadow",
    "memory_summary",
    "training_failures",
    "training_controls",
    "feature_importances",
    "feature_importance_std",
    "baseline_fallback",
    "preprocessing_config",
    "loading_metadata",
    "tuning_params",
    "task_type",
    "target_column",
    # Exact feature columns training consumed; the portable notebook
    # refuses to guess them, so they must survive in the snapshot.
    "feature_columns",
    "report_figures",
    # Run-scoped EDA/profile/operations captured at training time so report
    # regeneration never mixes in a later run's session state.
    "eda_summary",
    "dataset_profile",
    "operations",
)


def _snapshot_path(session_id: str, run_id: str) -> Path:
    if not _SAFE_ID.fullmatch(session_id) or not _SAFE_ID.fullmatch(run_id):
        raise ValueError("Session and run identifiers are invalid.")
    return (
        Path(settings.STORAGE_DIR)
        / "sessions"
        / session_id
        / "training_runs"
        / f"{run_id}.json"
    )


def save_report_training_state(
    session_id: str,
    run_id: str,
    state: dict[str, Any],
) -> None:
    """Atomically save only aggregate fields required by report generators."""
    snapshot = {key: state.get(key) for key in _TRAINING_FIELDS if key in state}
    snapshot.update({
        "session_id": session_id,
        "run_id": run_id,
        "training_completed": bool(snapshot.get("results")),
    })
    path = _snapshot_path(session_id, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                logger.warning("Could not remove a temporary report-training snapshot.")


def load_report_training_state(session_id: str, run_id: str) -> dict[str, Any] | None:
    """Load a run's report inputs, rejecting files associated with another owner key."""
    path = _snapshot_path(session_id, run_id)
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Saved report-training snapshot could not be read (error_type=%s)",
            type(exc).__name__,
        )
        return None

    if (
        not isinstance(snapshot, dict)
        or snapshot.get("session_id") != session_id
        or snapshot.get("run_id") != run_id
    ):
        logger.warning("Saved report-training snapshot identifiers do not match the request.")
        return None
    return snapshot
