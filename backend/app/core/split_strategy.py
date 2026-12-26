"""Explicit group/time holdout and CV splitting (deferred-improvements).

Implements docs/hardening/GROUP_TIME_SPLITS_DESIGN_AR.md: optional
``split_strategy`` (random default | group | time) with a group or time
column. Group holdout/CV never place the same entity on both sides; time
holdout/CV never train on the future. The split column is excluded from
training features by the trainer so the entity/time identity itself cannot
leak as a predictor.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedGroupKFold,
    TimeSeriesSplit,
)

STRATEGIES = ("random", "group", "time")
MIN_GROUPS = 5


def normalize_split_options(
    split_strategy: str | None,
    group_column: str | None,
    time_column: str | None,
) -> tuple[str, str | None]:
    """Validate the option combination; return (strategy, split_column)."""
    strategy = split_strategy or "random"
    if strategy not in STRATEGIES:
        raise ValueError(
            f"split_strategy must be one of: {', '.join(STRATEGIES)}."
        )
    if strategy == "random":
        if group_column or time_column:
            raise ValueError(
                "group_column/time_column require split_strategy 'group' or 'time'."
            )
        return strategy, None
    if strategy == "group":
        if not group_column:
            raise ValueError("split_strategy 'group' requires group_column.")
        if time_column:
            raise ValueError("time_column cannot be combined with split_strategy 'group'.")
        return strategy, group_column
    if not time_column:
        raise ValueError("split_strategy 'time' requires time_column.")
    if group_column:
        raise ValueError("group_column cannot be combined with split_strategy 'time'.")
    return strategy, time_column


def _time_sort_keys(values: pd.Series, column: str) -> np.ndarray:
    """Return sortable float keys for a time column or raise clearly."""
    if values.isna().any():
        raise ValueError(
            f"time_column '{column}' contains missing values; "
            "time splitting requires a complete time column."
        )
    if pd.api.types.is_numeric_dtype(values):
        keys = values.to_numpy(dtype=float)
    else:
        parsed = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
        if parsed.isna().any():
            raise ValueError(
                f"time_column '{column}' is not parseable as dates/times; "
                "choose a sortable time column."
            )
        keys = parsed.astype("int64").to_numpy(dtype=float)
    if not np.isfinite(keys).all():
        raise ValueError(f"time_column '{column}' contains non-finite values.")
    return keys


def validate_split_column(
    frame: pd.DataFrame,
    *,
    strategy: str,
    split_column: str | None,
    target_column: str | None,
) -> None:
    """Dataset-aware validation shared by config validation and training."""
    if strategy == "random":
        return
    assert split_column is not None
    if split_column == target_column:
        raise ValueError("The split column cannot be the target column.")
    if split_column not in frame.columns:
        raise ValueError(
            f"Split column '{split_column}' does not exist in the dataset."
        )
    values = frame[split_column]
    if strategy == "group":
        if values.isna().any():
            raise ValueError(
                f"group_column '{split_column}' contains missing values; "
                "every row needs a group."
            )
        groups = int(values.nunique(dropna=True))
        if groups < MIN_GROUPS:
            raise ValueError(
                f"Group splitting requires at least {MIN_GROUPS} distinct "
                f"groups in '{split_column}'; found {groups}."
            )
    else:
        _time_sort_keys(values, split_column)


def holdout_indices(
    frame: pd.DataFrame,
    y: pd.Series,
    *,
    strategy: str,
    split_column: str,
    task_type: str,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Positional (train, test) indices plus evaluation metadata."""
    values = frame[split_column].reset_index(drop=True)
    test_count = max(2, math.ceil(len(frame) * test_size))
    if strategy == "group":
        # CR21: GroupShuffleSplit's realized fraction can deviate far from
        # test_size; search a bounded deterministic seed window for the
        # closest fraction and record the deviation.
        best = None
        for offset in range(20):
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=float(test_size),
                random_state=int(random_state) + offset,
            )
            candidate_train, candidate_test = next(
                splitter.split(np.zeros(len(frame)), y, groups=values)
            )
            deviation = abs(len(candidate_test) / max(1, len(frame)) - float(test_size))
            if best is None or deviation < best[0]:
                best = (deviation, candidate_train, candidate_test)
            if deviation <= 0.01:
                break
        _, train_idx, test_idx = best
        # GroupShuffleSplit test_size counts rows approximately by group;
        # verify the partition is usable rather than silently skewed.
        if len(test_idx) < 2 or len(train_idx) < 4:
            raise ValueError(
                "Group holdout leaves too few rows on one side; add more "
                "groups or adjust TEST_SIZE."
            )
        metadata = {
            "method": "group_holdout",
            "split_strategy": "group",
            "group_column": split_column,
            "group_count": int(values.nunique()),
            "train_group_count": int(values.iloc[train_idx].nunique()),
            "holdout_group_count": int(values.iloc[test_idx].nunique()),
            "holdout_fraction": float(len(test_idx) / max(1, len(frame))),
            "holdout_fraction_warning": (
                "Group holdout fraction deviates from the requested test "
                "size because whole groups are held out."
                if abs(len(test_idx) / max(1, len(frame)) - float(test_size)) > 0.1
                else None
            ),
        }
    else:
        keys = _time_sort_keys(values, split_column)
        order = np.lexsort((np.arange(len(frame)), keys))
        # CR21: cut at a unique-timestamp boundary closest to test_count,
        # never inside rows sharing one timestamp.
        sorted_keys = keys[order]
        boundaries = [
            position for position in range(1, len(frame))
            if sorted_keys[position] > sorted_keys[position - 1]
        ]
        if not boundaries:
            raise ValueError(
                "Time holdout cannot split rows that all share one timestamp; "
                "add rows at other times or choose a different evaluation design."
            )
        cut = min(
            boundaries,
            key=lambda position: (abs((len(frame) - position) - test_count), position),
        )
        test_idx = np.sort(order[cut:])
        train_idx = np.sort(order[:cut])
        if len(train_idx) < 4:
            raise ValueError(
                "Time holdout leaves too few training rows; add more data "
                "or adjust TEST_SIZE."
            )
        metadata = {
            "method": "time_holdout",
            "split_strategy": "time",
            "time_column": split_column,
            "train_time_max": _json_scalar(values.iloc[train_idx].max()),
            "holdout_time_min": _json_scalar(values.iloc[test_idx].min()),
        }
    if task_type == "classification":
        train_classes = set(pd.Series(y).reset_index(drop=True).iloc[train_idx].unique())
        all_classes = set(pd.Series(y).unique())
        if train_classes != all_classes:
            raise ValueError(
                "The split leaves a classification class out of the training "
                "partition (it is confined to held-out groups or the future). "
                "Add examples of that class across groups/time or choose a "
                "different evaluation design."
            )
        counts = pd.Series(y).reset_index(drop=True).iloc[train_idx].value_counts()
        if int(counts.min()) < 2:
            raise ValueError(
                "The split leaves too few examples of a rare class for "
                "training-only cross-validation."
            )
    return (
        np.asarray(train_idx, dtype=int),
        np.asarray(test_idx, dtype=int),
        metadata,
    )


def _json_scalar(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value if isinstance(value, (str, int, float, bool)) else str(value)


def validate_group_cv_folds(y, groups, splitter) -> None:
    """Reject group CV folds whose training side loses a class (CR21)."""
    labels = pd.Series(y).reset_index(drop=True)
    all_classes = set(labels.unique())
    if len(all_classes) < 2:
        return
    for fold, (train_idx, _validation_idx) in enumerate(
        splitter.split(np.zeros(len(labels)), labels, groups=groups), start=1
    ):
        fold_classes = set(labels.iloc[train_idx].unique())
        if fold_classes != all_classes:
            raise ValueError(
                f"Group cross-validation fold {fold} leaves a class out of "
                "its training partition (the class is confined to held-out "
                "groups); add examples of that class across groups or use "
                "fewer folds."
            )


def cv_splitter(
    *,
    strategy: str,
    n_train: int,
    n_groups: int | None,
    requested_folds: int | None,
    task_type: str | None = None,
    random_state: int = 42,
):
    """CV splitter following the holdout strategy (group/time only)."""
    if requested_folds is not None and not 2 <= int(requested_folds) <= 5:
        raise ValueError("cv_folds must be between 2 and 5.")
    if strategy == "group":
        assert n_groups is not None
        folds = int(requested_folds) if requested_folds else min(5, n_groups)
        if folds > n_groups:
            raise ValueError(
                f"cv_folds={folds} exceeds the {n_groups} training groups; "
                "choose fewer folds."
            )
        if folds < 2:
            return None
        # CR21: stratify by class within group constraints when classifying.
        if task_type == "classification":
            return StratifiedGroupKFold(
                n_splits=folds, shuffle=True, random_state=int(random_state)
            )
        return GroupKFold(n_splits=folds)
    # TimeSeriesSplit needs enough rows for expanding windows.
    folds = int(requested_folds) if requested_folds else min(5, max(2, n_train // 4))
    if n_train < (folds + 1) * 2:
        folds = max(2, n_train // 2 - 1)
    if folds < 2 or n_train <= folds:
        return None
    return TimeSeriesSplit(n_splits=folds)
