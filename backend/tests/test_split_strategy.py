"""Group/time split leakage and integration tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.core import trainer
from app.core.preprocessing import build_preprocessor
from app.core.split_strategy import (
    cv_splitter,
    holdout_indices,
    normalize_split_options,
    validate_split_column,
)
from app.schemas.execution_configuration import ExecutionOptions


def _group_frame(groups=10, per_group=6):
    rng = np.random.default_rng(7)
    rows = []
    for g in range(groups):
        for i in range(per_group):
            rows.append({
                "patient": f"p{g}",
                "x1": rng.normal(g, 0.1),
                "x2": rng.normal(0, 1),
                "y": int((g + i) % 2),
            })
    return pd.DataFrame(rows)


def test_group_holdout_never_shares_groups():
    frame = _group_frame()
    train_idx, test_idx, meta = holdout_indices(
        frame, frame["y"], strategy="group", split_column="patient",
        task_type="classification", test_size=0.2, random_state=42,
    )
    assert not set(frame["patient"].iloc[train_idx]) & set(frame["patient"].iloc[test_idx])
    assert meta["method"] == "group_holdout"
    assert meta["train_group_count"] + meta["holdout_group_count"] == 10


def test_group_cv_folds_never_share_groups():
    frame = _group_frame()
    splitter = cv_splitter(strategy="group", n_train=len(frame), n_groups=10, requested_folds=5)
    for train_idx, val_idx in splitter.split(frame, frame["y"], groups=frame["patient"]):
        assert not set(frame["patient"].iloc[train_idx]) & set(frame["patient"].iloc[val_idx])


def test_time_holdout_is_strictly_future():
    frame = pd.DataFrame({
        "when": pd.date_range("2026-01-01", periods=50, freq="D").astype(str),
        "x": range(50),
        "y": [float(i) for i in range(50)],
    }).sample(frac=1, random_state=3).reset_index(drop=True)
    train_idx, test_idx, meta = holdout_indices(
        frame, frame["y"], strategy="time", split_column="when",
        task_type="regression", test_size=0.2, random_state=42,
    )
    assert frame["when"].iloc[train_idx].max() < frame["when"].iloc[test_idx].min()
    assert meta["method"] == "time_holdout"


def test_validation_rejects_bad_columns():
    frame = _group_frame(groups=3)
    with pytest.raises(ValueError, match="at least 5"):
        validate_split_column(frame, strategy="group", split_column="patient", target_column="y")
    with pytest.raises(ValueError, match="cannot be the target"):
        validate_split_column(frame, strategy="group", split_column="y", target_column="y")
    bad_time = pd.DataFrame({"when": ["not-a-date"] * 10, "y": range(10)})
    with pytest.raises(ValueError, match="not parseable"):
        validate_split_column(bad_time, strategy="time", split_column="when", target_column="y")


def test_option_combination_validation():
    assert normalize_split_options(None, None, None) == ("random", None)
    with pytest.raises(ValueError, match="requires group_column"):
        normalize_split_options("group", None, None)
    with pytest.raises(ValueError, match="explicit task_type"):
        ExecutionOptions(split_strategy="group", group_column="patient")
    options = ExecutionOptions(
        task_type="classification", split_strategy="group", group_column="patient"
    )
    assert options.split_strategy == "group"


def test_trainer_group_split_end_to_end():
    frame = _group_frame(groups=12, per_group=8)
    X = frame[["x1", "x2"]]
    preprocessor, _ = build_preprocessor(X, None)
    result = trainer.train_and_evaluate(
        X, frame["y"], preprocessor, "classification",
        split_strategy="group", group_column="patient",
        split_values=frame["patient"].tolist(),
        tuning_enabled=False,
    )
    assert result["evaluation"]["method"] == "group_holdout"
    assert result["evaluation"]["group_column"] == "patient"
    assert result["training_controls"]["split_strategy"] == "group"


def test_trainer_time_split_end_to_end():
    n = 120
    frame = pd.DataFrame({
        "when": pd.date_range("2026-01-01", periods=n, freq="D"),
        "x1": np.linspace(0, 10, n),
        "x2": np.random.default_rng(1).normal(0, 1, n),
    })
    y = pd.Series(frame["x1"] * 2 + 1)
    X = frame[["x1", "x2"]]
    preprocessor, _ = build_preprocessor(X, None)
    result = trainer.train_and_evaluate(
        X, y, preprocessor, "regression",
        split_strategy="time", time_column="when",
        split_values=frame["when"].astype(str).tolist(),
        tuning_enabled=False,
    )
    assert result["evaluation"]["method"] == "time_holdout"
    assert result["evaluation"]["train_time_max"] < result["evaluation"]["holdout_time_min"]


def test_trainer_rejects_sfs_with_group_split():
    frame = _group_frame()
    X = frame[["x1", "x2"]]
    preprocessor, _ = build_preprocessor(X, None)
    with pytest.raises(ValueError, match="SFS"):
        trainer.train_and_evaluate(
            X, frame["y"], preprocessor, "classification",
            feature_selection_config={"method": "sfs", "top_k": 1},
            split_strategy="group", group_column="patient",
            split_values=frame["patient"].tolist(),
        )
