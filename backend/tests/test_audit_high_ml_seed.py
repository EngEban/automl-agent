"""ML-H1: FS partition must use the run's effective seed."""
from __future__ import annotations

import pandas as pd

from app.core import trainer as trainer_mod
from app.services.core_execution_service import _policy_training_partition


def _frame(n=200):
    X = pd.DataFrame({"a": range(n), "b": [i % 7 for i in range(n)]})
    y = pd.Series([i % 2 for i in range(n)])
    return X, y


def test_policy_partition_matches_trainer_split_custom_seed():
    X, y = _frame()
    X_train, y_train, task = _policy_training_partition(
        X, y, task_type="classification", target_is_categorical=True,
        target_name="target", random_state=7,
    )
    exp_train, exp_test, _, _ = trainer_mod._split_data(
        X, y, "classification", random_state=7
    )
    assert task == "classification"
    assert set(X_train.index) == set(exp_train.index)
    assert set(X_train.index).isdisjoint(set(exp_test.index))
    assert len(y_train) == len(exp_train)


def test_policy_partition_auto_matches_custom_seed():
    X, y = _frame()
    X_train, _, _ = _policy_training_partition(
        X, y, task_type="auto", target_is_categorical=True,
        target_name="target", random_state=7,
    )
    exp_train, exp_test, _, _, _ = (
        trainer_mod._split_data_after_training_inference(
            X, y, target_is_categorical=True, target_name="target",
            random_state=7,
        )
    )
    assert set(X_train.index) == set(exp_train.index)
    assert set(X_train.index).isdisjoint(set(exp_test.index))
