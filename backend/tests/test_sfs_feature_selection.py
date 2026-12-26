"""Sequential feature selection contracts, nested CV, budget, and telemetry."""
from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from app.agents.pipeline_agent import tools as agent_tools
from app.core import feature_explorer, feature_selection, trainer
from app.core.feature_selection import FeatureSelectionError, TrainingFeatureSelector
from app.core.preprocessing import build_preprocessor
from app.schemas.execution_configuration import TargetlessFeatureSelectionConfig
from app.schemas.feature_selection import FeatureSelectionConfig


def _selector(task_type: str = "classification", **overrides) -> TrainingFeatureSelector:
    params = {
        "method": "sfs",
        "task_type": task_type,
        "top_k": 1,
        "direction": "forward",
        "sfs_cv_folds": 3,
    }
    params.update(overrides)
    return TrainingFeatureSelector(**params)


def _classification_data(rows: int = 180, seed: int = 71):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=rows)
    X = np.column_stack([signal, *(rng.normal(size=rows) for _ in range(5))])
    y = (signal > 0).astype(int)
    return X, y


def _regression_data(rows: int = 180, seed: int = 72):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, 7))
    y = 4.0 * X[:, 0] - 2.5 * X[:, 1] + rng.normal(scale=0.08, size=rows)
    return X, y


def test_sfs_schema_requires_top_k_defaults_forward_and_rejects_foreign_options():
    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="sfs")

    config = FeatureSelectionConfig(method="sfs", top_k=2)
    assert config.direction == "forward"
    assert config.model_dump(exclude_none=True)["direction"] == "forward"
    assert FeatureSelectionConfig(method="sfs", top_k=2, direction="backward").direction == "backward"

    for invalid in (
        {"direction": "sideways"},
        {"step": 1},
        {"alpha": 0.1},
        {"C": 1.0},
        {"max_iter": 1000},
        {"n_estimators": 50},
        {"threshold": 0.5},
        {"min_features": 2},
    ):
        with pytest.raises(ValidationError):
            FeatureSelectionConfig(method="sfs", top_k=2, **invalid)

    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="sfs", top_k=301)


def test_sfs_direction_is_rejected_by_every_previous_method():
    for method, options in (
        ("variance_filter", {"threshold": 0.0}),
        ("correlation_filter", {"threshold": 0.95}),
        ("mutual_information", {"top_k": 2}),
        ("univariate_test", {"top_k": 2}),
        ("chi2", {"top_k": 2}),
        ("extra_trees", {"top_k": 2}),
        ("l1_model", {"top_k": 2}),
        ("rfe", {"top_k": 2}),
    ):
        with pytest.raises(ValidationError, match="does not accept direction"):
            FeatureSelectionConfig(method=method, **options, direction="backward")


@pytest.mark.parametrize(
    "direction,expected_sets,expected_fits",
    [("forward", 11, 33), ("backward", 18, 54)],
)
def test_sfs_cost_estimate_matches_sequential_candidate_counts(
    direction, expected_sets, expected_fits
):
    estimate = feature_selection.sfs_cost_estimate(
        n_features=6, top_k=2, direction=direction, inner_folds=3
    )
    assert estimate["candidate_feature_sets"] == expected_sets
    assert estimate["estimated_estimator_fits"] == expected_fits
    assert estimate["max_estimator_fits_with_retries"] == expected_fits * 2


def test_sfs_cost_estimate_includes_each_outer_fold_and_final_fit():
    estimate = feature_selection.sfs_cost_estimate(
        n_features=6, top_k=2, direction="forward", inner_folds=3, outer_folds=3
    )
    assert estimate["estimated_run_estimator_fits"] == 11 * 3 * 4
    assert estimate["max_run_estimator_fits_with_retries"] == 11 * 3 * 4 * 2


@pytest.mark.parametrize("labels", ["numeric", "string"])
def test_sfs_forward_selects_binary_signal_and_exposes_source_support(labels):
    X, y = _classification_data()
    if labels == "string":
        y = np.where(y == 1, "positive", "negative")
    selector = _selector(top_k=1, sfs_scoring="F1_Macro").fit(X, y)

    assert selector.get_support().tolist() == [True, False, False, False, False, False]
    assert selector.selection_order_ == ["x0"]
    assert selector.get_feature_names_out().tolist() == ["x0"]
    assert selector.transform(X).shape[1] == 1
    assert not hasattr(selector, "scores_")
    assert selector.sfs_estimator_label_.startswith("LogisticRegression(")
    assert selector.sfs_telemetry_["scoring"] == "F1_Macro"
    assert selector.sfs_telemetry_["splitter"] == "StratifiedKFold"
    assert selector.sfs_telemetry_["candidate_feature_sets_evaluated"] > 0


def test_sfs_skips_constant_source_candidates_with_fold_local_preprocessing():
    rng = np.random.default_rng(811)
    signal = rng.normal(size=120)
    frame = pd.DataFrame({
        "constant": np.ones(120),
        "signal": signal,
        "noise": rng.normal(size=120),
    })
    target = (signal > 0).astype(int)
    preprocessor, _ = build_preprocessor(frame)
    selector = _selector(
        top_k=1,
        sfs_preprocessor=preprocessor,
        sfs_cv_folds=3,
    ).fit(frame, target)
    assert selector.selected_source_features_ == ["signal"]
    assert "constant" in selector.excluded_reasons_[0]


def test_sfs_backward_scores_candidates_when_multiple_constants_are_preprocessed_out():
    rng = np.random.default_rng(812)
    signal = rng.normal(size=120)
    frame = pd.DataFrame({
        "constant_a": np.ones(120),
        "constant_b": np.full(120, -2.0),
        "signal": signal,
        "duplicate_signal": signal.copy(),
    })
    target = (signal > 0).astype(int)
    preprocessor, _ = build_preprocessor(frame)
    selector = _selector(
        top_k=2,
        direction="backward",
        sfs_preprocessor=preprocessor,
        sfs_cv_folds=3,
    ).fit(frame, target)

    assert selector.selected_source_features_ == ["signal", "duplicate_signal"]
    assert selector.selection_order_[:2] == ["constant_a", "constant_b"]
    assert selector.sfs_telemetry_["candidate_feature_sets_evaluated"] == 7


def test_sfs_classification_supports_multiclass_dense_and_sparse_inputs():
    rng = np.random.default_rng(73)
    labels = np.repeat(np.array(["north", "south", "west"]), 60)
    signal = np.repeat(np.array([-2.0, 0.0, 2.0]), 60) + rng.normal(scale=0.1, size=180)
    X = np.column_stack([signal, *(rng.normal(size=180) for _ in range(4))])
    selector = _selector(top_k=1, sfs_scoring="Accuracy").fit(sparse.csr_matrix(X), labels)
    assert selector.get_support().tolist() == [True, False, False, False, False]
    assert sparse.issparse(selector.transform(sparse.csr_matrix(X)))


@pytest.mark.parametrize("is_sparse", [False, True])
def test_sfs_regression_selects_known_signals_and_supports_dense_and_sparse(is_sparse):
    X, y = _regression_data()
    matrix = sparse.csr_matrix(X) if is_sparse else X
    selector = _selector(
        task_type="regression", top_k=2, sfs_scoring="R2"
    ).fit(matrix, y)
    assert selector.get_support().tolist() == [True, True, False, False, False, False, False]
    assert selector.sfs_estimator_label_.startswith("Ridge(")
    assert selector.sfs_telemetry_["splitter"] == "KFold"
    assert selector.transform(matrix).shape[1] == 2


def test_sfs_rejects_constant_regression_targets_and_multioutput_targets():
    X = np.arange(240, dtype=float).reshape(60, 4)
    with pytest.raises(FeatureSelectionError, match="constant regression target"):
        _selector(task_type="regression", top_k=1).fit(X, np.ones(60))
    with pytest.raises(FeatureSelectionError, match="single-output"):
        _selector(task_type="regression", top_k=1).fit(X, np.column_stack([X[:, 0], X[:, 1]]))


def test_sfs_backward_removes_features_and_keeps_output_in_source_order():
    X, y = _classification_data()
    selector = _selector(direction="backward", top_k=2, sfs_scoring="Accuracy").fit(X, y)
    assert selector.get_support().shape == (6,)
    assert selector.get_support().sum() == 2
    assert selector.selected_indices_.tolist() == sorted(selector.selected_indices_.tolist())
    assert selector.selection_order_[0] not in selector.get_feature_names_out().tolist()
    assert selector.sfs_telemetry_["direction"] == "backward"
    assert selector.sfs_telemetry_["selection_steps"] == 4
    assert all(index in selector.excluded_reasons_ for index in np.flatnonzero(~selector.get_support()))


def test_sfs_has_deterministic_original_index_tie_breaking():
    rng = np.random.default_rng(74)
    signal = rng.normal(size=120)
    X = np.column_stack([signal, signal.copy(), *(rng.normal(size=120) for _ in range(2))])
    y = (signal > 0).astype(int)
    first = _selector(top_k=1, sfs_scoring="Accuracy").fit(X, y)
    second = _selector(top_k=1, sfs_scoring="Accuracy").fit(X, y)
    assert first.selection_order_ == second.selection_order_ == ["x0"]


def test_sfs_records_no_fake_importance_ranking_and_clear_exclusion_reasons():
    X, y = _classification_data()
    selector = _selector(top_k=2).fit(X, y)
    assert not hasattr(selector, "scores_")
    assert not hasattr(selector, "ranking_")
    assert len(selector.selection_order_) == 2
    assert all("not selected" in reason.lower() for reason in selector.excluded_reasons_.values())


def test_sfs_does_not_mutate_input_and_keeps_sparse_input_sparse(monkeypatch):
    X, y = _classification_data()
    matrix = sparse.csr_matrix(X)
    snapshot = matrix.copy()

    def reject_densification(*_args, **_kwargs):
        raise AssertionError("SFS must not densify a sparse matrix")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", reject_densification)
    selector = _selector(top_k=1).fit(matrix, y)
    transformed = selector.transform(matrix)
    assert sparse.issparse(transformed)
    assert (matrix != snapshot).nnz == 0


def test_sfs_selection_is_invariant_to_feature_units():
    X, y = _classification_data(seed=75)
    baseline = _selector(top_k=2, sfs_scoring="F1_Macro").fit(X, y)
    scaled = _selector(top_k=2, sfs_scoring="F1_Macro").fit(
        X * np.array([1000.0, 0.001, 500.0, 0.02, 300.0, 0.004]), y
    )
    assert baseline.get_support().tolist() == scaled.get_support().tolist()
    assert baseline.selection_order_ == scaled.selection_order_


class _RecordingPreprocessor(BaseEstimator, TransformerMixin):
    """Tiny sklearn-compatible preprocessor that records fit partitions."""

    fit_rows: list[tuple[int, ...]] = []

    def __init__(self, feature_columns):
        self.feature_columns = feature_columns

    def fit(self, X, y=None):
        type(self).fit_rows.append(tuple(int(index) for index in X.index))
        self.feature_names_in_ = np.asarray(self.feature_columns, dtype=object)
        self.mean_ = np.asarray(X.loc[:, self.feature_columns].mean(axis=0), dtype=float)
        return self

    def transform(self, X):
        return np.asarray(X.loc[:, self.feature_columns], dtype=float) - self.mean_

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_columns, dtype=object)


def test_sfs_refits_preprocessing_inside_every_inner_training_fold_only():
    rng = np.random.default_rng(76)
    frame = pd.DataFrame(rng.normal(size=(90, 4)), columns=["a", "b", "c", "d"])
    frame.index = np.arange(1000, 1090)
    target = (frame["a"] > 0).astype(int)
    inner = _RecordingPreprocessor(list(frame.columns))
    _RecordingPreprocessor.fit_rows = []

    selector = _selector(
        top_k=1,
        sfs_preprocessor=inner,
        sfs_cv_folds=3,
        sfs_scoring="Accuracy",
    ).fit(frame.iloc[:72], target.iloc[:72])

    outer_train_indices = set(frame.iloc[:72].index)
    outer_holdout_indices = set(frame.iloc[72:].index)
    full_outer_fit = tuple(frame.iloc[:72].index)
    assert _RecordingPreprocessor.fit_rows.count(full_outer_fit) == 1
    assert all(set(rows) <= outer_train_indices for rows in _RecordingPreprocessor.fit_rows)
    assert all(not (set(rows) & outer_holdout_indices) for rows in _RecordingPreprocessor.fit_rows)
    inner_fit_rows = [rows for rows in _RecordingPreprocessor.fit_rows if rows != full_outer_fit]
    assert len(inner_fit_rows) == selector.sfs_telemetry_["candidate_feature_sets_evaluated"] * 3
    partitions = Counter(inner_fit_rows)
    expected_partitions = {
        tuple(frame.iloc[:72].index[train_indices])
        for train_indices, _ in StratifiedKFold(
            n_splits=3, shuffle=True, random_state=42
        ).split(frame.iloc[:72], target.iloc[:72])
    }
    assert set(partitions) == expected_partitions
    assert set(partitions.values()) == {
        selector.sfs_telemetry_["candidate_feature_sets_evaluated"]
    }
    assert selector.sfs_telemetry_["inner_split_signature"]


def test_sfs_cache_is_local_to_the_training_run_and_records_actual_fit_work():
    values, y = _classification_data(rows=90, seed=77)
    X = pd.DataFrame(values, columns=[f"x{index}" for index in range(values.shape[1])])
    cache = {}
    first = _selector(top_k=1, sfs_cache=cache).fit(X, y)
    second = _selector(top_k=1, sfs_cache=cache).fit(X, y)
    independent = _selector(top_k=1, sfs_cache={}).fit(X, y)
    assert first.sfs_telemetry_["estimator_fits"] > 0
    assert second.sfs_telemetry_["cache_reused"] is True
    assert second.sfs_telemetry_["estimator_fits"] == 0
    assert second.get_support().tolist() == first.get_support().tolist()
    assert independent.sfs_telemetry_["estimator_fits"] > 0


def test_sfs_training_cv_reuses_each_outer_fold_selection_across_model_candidates():
    rng = np.random.default_rng(81)
    frame = pd.DataFrame({
        "signal": rng.normal(size=72),
        "noise_a": rng.normal(size=72),
        "noise_b": rng.normal(size=72),
    })
    target = (frame["signal"] > 0).astype(int)
    preprocessor, _ = build_preprocessor(frame)
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    cache = {}
    options = {
        "feature_selection_config": {
            "method": "sfs", "top_k": 1, "direction": "forward",
        },
        "return_feature_selection": True,
        "cv_folds": 2,
        "cv_scoring": "Accuracy",
        "sfs_cache": cache,
    }
    first_metrics, first_folds = trainer._cross_validation_metrics(
        preprocessor, LogisticRegression(), frame, target, "classification", splitter, **options
    )
    second_metrics, second_folds = trainer._cross_validation_metrics(
        preprocessor, DecisionTreeClassifier(random_state=42), frame, target,
        "classification", splitter, **options,
    )

    assert len(first_folds) == len(second_folds) == len(cache) == 2
    assert all(not fold["sfs_telemetry"]["cache_reused"] for fold in first_folds)
    assert all(fold["sfs_telemetry"]["estimator_fits"] > 0 for fold in first_folds)
    assert all(fold["sfs_telemetry"]["cache_reused"] for fold in second_folds)
    assert all(fold["sfs_telemetry"]["estimator_fits"] == 0 for fold in second_folds)
    assert [fold["selected_feature_names"] for fold in first_folds] == [
        fold["selected_feature_names"] for fold in second_folds
    ]
    assert set(first_metrics) == set(second_metrics)


def test_sfs_forward_top_k_equal_to_all_features_keeps_original_order():
    X, y = _classification_data(rows=90, seed=82)
    selector = _selector(top_k=X.shape[1], sfs_scoring="Accuracy").fit(X, y)
    assert selector.get_support().all()
    assert selector.get_feature_names_out().tolist() == [
        f"x{index}" for index in range(X.shape[1])
    ]
    assert len(selector.selection_order_) == X.shape[1]
    assert selector.sfs_telemetry_["selection_steps"] == X.shape[1]
    assert selector.sfs_telemetry_["candidate_feature_sets_evaluated"] == (
        X.shape[1] * (X.shape[1] + 1) // 2
    )


def test_sfs_retry_uses_only_converged_candidate_scores(monkeypatch):
    original_fit = feature_selection.LogisticRegression.fit
    state = {"calls": 0}

    def warn_once(estimator, X, y, *args, **kwargs):
        state["calls"] += 1
        if state["calls"] == 1:
            warnings.warn("simulated convergence issue", ConvergenceWarning, stacklevel=2)
        return original_fit(estimator, X, y, *args, **kwargs)

    monkeypatch.setattr(feature_selection.LogisticRegression, "fit", warn_once)
    X, y = _classification_data(rows=90, seed=78)
    selector = _selector(top_k=1).fit(X, y)
    telemetry = selector.sfs_telemetry_
    assert telemetry["convergence_warnings"] == 1
    assert telemetry["convergence_retries"] == 1
    assert telemetry["estimator_fits"] == telemetry["estimated_estimator_fits"] + 1
    assert telemetry["max_iter_budget_used"] == feature_selection.SFS_RETRY_MAX_ITER
    assert telemetry["converged"] is True


def test_sfs_fails_after_retry_without_using_unconverged_scores(monkeypatch):
    original_fit = feature_selection.LogisticRegression.fit

    def always_warn(estimator, X, y, *args, **kwargs):
        warnings.warn("simulated convergence issue", ConvergenceWarning, stacklevel=2)
        return original_fit(estimator, X, y, *args, **kwargs)

    monkeypatch.setattr(feature_selection.LogisticRegression, "fit", always_warn)
    X, y = _classification_data(rows=90, seed=79)
    with pytest.raises(FeatureSelectionError, match="after the bounded retry"):
        _selector(top_k=1).fit(X, y)


def test_sfs_rejects_budget_overrun_before_any_estimator_fit(monkeypatch):
    X = np.ones((80, 260), dtype=float)
    y = np.arange(80) % 2
    captured = {"fits": 0}
    original_fit = feature_selection.LogisticRegression.fit

    def count_fit(estimator, *args, **kwargs):
        captured["fits"] += 1
        return original_fit(estimator, *args, **kwargs)

    monkeypatch.setattr(feature_selection.LogisticRegression, "fit", count_fit)
    with pytest.raises(FeatureSelectionError, match="fit budget"):
        _selector(direction="backward", top_k=1, sfs_cv_folds=5).fit(X, y)
    assert captured["fits"] == 0


def test_sfs_rejects_unresolved_task_and_invalid_top_k():
    X, y = _classification_data()
    with pytest.raises(FeatureSelectionError, match="resolved classification or regression"):
        TrainingFeatureSelector(method="sfs", task_type="auto", top_k=1).fit(X, y)
    with pytest.raises(FeatureSelectionError, match="top_k"):
        _selector(top_k=0).fit(X, y)
    with pytest.raises(FeatureSelectionError, match="available source features"):
        _selector(top_k=7).fit(X, y)


def test_sfs_rejects_a_scoring_metric_incompatible_with_its_task():
    X, y = _classification_data(rows=90, seed=82)
    with pytest.raises(FeatureSelectionError, match="incompatible with classification"):
        _selector(top_k=1, sfs_scoring="R2").fit(X, y)


def test_sfs_targetless_and_feature_explorer_contracts_stay_unchanged():
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig(method="sfs", top_k=1, direction="forward")
    source = __import__("inspect").getsource(feature_explorer)
    assert "\"sfs\"" not in source
    assert "'sfs'" not in source


def test_sfs_agent_tool_schema_exposes_direction_and_method():
    schema = agent_tools._FEATURE_SELECTION_SCHEMA
    assert "sfs" in schema["properties"]["method"]["enum"]
    assert schema["properties"]["direction"]["enum"] == ["forward", "backward"]


def test_sfs_trainer_pipeline_keeps_selection_before_fold_preprocessing():
    rng = np.random.default_rng(80)
    frame = pd.DataFrame({
        "signal": rng.normal(size=90),
        "category": np.where(np.arange(90) % 2, "odd", "even"),
        "noise": rng.normal(size=90),
    })
    target = (frame["signal"] > 0).astype(int)
    preprocessor, _ = build_preprocessor(frame)
    pipeline = trainer._pipeline(
        preprocessor,
        LogisticRegression(),
        feature_selection_config={"method": "sfs", "top_k": 1, "direction": "forward"},
        task_type="classification",
        cv_folds=2,
        cv_scoring="F1_Macro",
    )
    pipeline.fit(frame.iloc[:72], target.iloc[:72])
    selector = pipeline.named_steps["feature_selection"]
    assert list(pipeline.named_steps) == ["feature_selection", "prep", "model_input", "model"]
    assert selector.n_features_in_ == frame.shape[1]
    assert selector.final_preprocessor_.feature_columns == selector.selected_source_features_
    assert selector.sfs_telemetry_["scoring"] == "F1_Macro"
    assert selector.final_preprocessor_.fit_rows_ == 72
