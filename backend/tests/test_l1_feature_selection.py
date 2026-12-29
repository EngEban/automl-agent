"""L1 model selector: engine behavior, internal scaling, contracts, and fold-safe integration."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.agents.pipeline_agent import agent as pipeline_agent
from app.agents.pipeline_agent import tools as agent_tools
from app.agents.pipeline_agent.planning import RequestPlan
from app.config.settings import settings
from app.core import feature_explorer, feature_selection, trainer
from app.core.feature_selection import FeatureSelectionError, TrainingFeatureSelector
from app.core.preprocessing import IntelligentPreprocessor, build_preprocessor
from app.schemas.chat import ChatRequest
from app.schemas.feature_selection import FeatureSelectionConfig
from tests import test_feature_exploration as exploration_tests
from tests import test_training_feature_selection as selector_tests


L1_CONFIG = {"method": "l1_model", "top_k": 2, "min_features": 1}


def _l1_dataset(rows: int = 120, task: str = "classification", classes: int = 2, *, string_labels: bool = False):
    rng = np.random.default_rng(2026)
    strong = rng.normal(size=rows)
    weak = rng.normal(size=rows)
    matrix = np.column_stack([strong, weak, rng.normal(size=rows), rng.normal(size=rows)])
    if task == "regression":
        return matrix, 3.0 * strong + 0.6 * weak + rng.normal(scale=0.3, size=rows)
    margin = 2.0 * strong + 0.9 * weak + rng.normal(scale=0.35, size=rows)
    if classes == 2:
        labels = (margin > 0).astype(int)
    else:
        labels = np.digitize(margin, [-0.8, 0.8])
    if string_labels:
        names = ["alpha", "beta", "gamma"][:classes]
        labels = np.asarray([names[int(value)] for value in labels], dtype=object)
    return matrix, labels


def _l1_frame(rows: int = 120, task: str = "classification"):
    rng = np.random.default_rng(2026)
    ids = np.arange(rows)
    signal = rng.normal(size=rows)
    frame = pd.DataFrame({
        "row_id": ids,
        "signal": signal,
        "weak": 0.5 * signal + rng.normal(scale=0.5, size=rows),
        "noise": rng.normal(size=rows),
        "category": np.where(ids % 2 == 0, "north", "south"),
    })
    if task == "regression":
        target = pd.Series(3.0 * signal + rng.normal(scale=0.2, size=rows), name="target")
    else:
        target = pd.Series((signal > 0).astype(int), name="target")
    return frame, target


def _l1_selector(**overrides) -> TrainingFeatureSelector:
    params = {"method": "l1_model", "task_type": "classification", "top_k": 3}
    params.update(overrides)
    return TrainingFeatureSelector(**params)


class _NoDenseCsrMatrix(csr_matrix):
    def toarray(self, *args, **kwargs):
        raise AssertionError("L1 scoring densified the sparse training matrix.")


def _sparse_dataset(rows: int = 120, task: str = "classification"):
    rng = np.random.default_rng(21)
    dense = rng.normal(size=(rows, 20))
    dense[np.abs(dense) < 0.6] = 0.0
    strong = rng.normal(size=rows)
    dense[:, 0] = strong
    if task == "regression":
        return _NoDenseCsrMatrix(dense), 2.5 * strong + rng.normal(scale=0.2, size=rows)
    return _NoDenseCsrMatrix(dense), (strong > 0).astype(int)


def _patch_classification_coefficients(monkeypatch, coefficients):
    values = np.asarray(coefficients, dtype=float)
    captured = {"fits": []}

    class _FakeLogistic:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y):
            captured["fits"].append({"kwargs": dict(self.kwargs), "X": X, "y": np.asarray(y)})
            self.coef_ = values if values.ndim == 2 else values.reshape(1, -1)
            return self

    monkeypatch.setattr(feature_selection, "LogisticRegression", _FakeLogistic)
    return captured


def _patch_regression_coefficients(monkeypatch, coefficients):
    values = np.asarray(coefficients, dtype=float).reshape(-1)
    captured = {"fits": []}

    class _FakeLasso:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y):
            captured["fits"].append({"kwargs": dict(self.kwargs), "X": X, "y": np.asarray(y)})
            self.coef_ = values
            return self

    monkeypatch.setattr(feature_selection, "Lasso", _FakeLasso)
    return captured


def _patch_convergence_behavior(monkeypatch, warn_plan, task: str = "classification"):
    plan = list(warn_plan)
    captured = {"max_iters": []}

    class _FakeEstimator:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y):
            captured["max_iters"].append(int(self.kwargs["max_iter"]))
            n_features = int(X.shape[1])
            coefficients = np.full(n_features, 0.5)
            self.coef_ = coefficients.reshape(1, -1) if task == "classification" else coefficients
            if plan and plan.pop(0):
                warnings.warn("simulated non-convergence", ConvergenceWarning, stacklevel=2)
            return self

    name = "LogisticRegression" if task == "classification" else "Lasso"
    monkeypatch.setattr(feature_selection, name, _FakeEstimator)
    return captured


def test_methods_registry_contains_l1_model_alongside_previous_methods():
    assert feature_selection.METHODS == {
        "variance_filter", "correlation_filter", "mutual_information",
        "univariate_test", "chi2", "extra_trees", "l1_model", "rfe", "sfs",
    }


def test_l1_binary_classification_selects_informative_features():
    matrix, labels = _l1_dataset()
    selector = _l1_selector(top_k=2).fit(matrix, labels)
    assert selector.n_features_selected_ == 2
    assert selector.support_[0]
    assert selector.scores_[0] > selector.scores_[2]
    assert selector.scores_[0] > selector.scores_[3]
    assert (selector.scores_ >= 0).all()


def test_l1_multiclass_aggregates_by_max_absolute_coefficient():
    matrix, labels = _l1_dataset(classes=3)
    selector = _l1_selector(top_k=4).fit(matrix, labels)
    manual = LogisticRegression(
        penalty="l1", solver="liblinear", C=1.0, max_iter=1000,
        random_state=settings.RANDOM_STATE,
    ).fit(MaxAbsScaler().fit_transform(matrix), labels)
    assert manual.coef_.shape[0] == 3
    expected = np.abs(manual.coef_).max(axis=0)
    assert np.allclose(selector.scores_, expected)


def test_l1_classification_supports_string_labels():
    matrix, labels = _l1_dataset(string_labels=True)
    selector = _l1_selector(top_k=2).fit(matrix, labels)
    assert selector.n_features_selected_ == 2
    assert selector.support_[0]


def test_l1_classification_rejects_single_class_fold():
    matrix, _ = _l1_dataset()
    with pytest.raises(FeatureSelectionError, match="at least two target classes"):
        _l1_selector().fit(matrix, np.zeros(matrix.shape[0], dtype=int))


def test_l1_classification_accepts_sparse_without_densifying():
    sparse_x, labels = _sparse_dataset()
    selector = _l1_selector(top_k=4).fit(sparse_x, labels)
    assert selector.n_features_selected_ >= 1
    assert selector.support_[0]


def test_l1_regression_accepts_sparse_without_densifying():
    sparse_x, target = _sparse_dataset(task="regression")
    selector = _l1_selector(task_type="regression", top_k=4).fit(sparse_x, target)
    assert selector.n_features_selected_ >= 1
    assert selector.support_[0]


def test_l1_is_deterministic_across_repeated_fits():
    matrix, labels = _l1_dataset()
    first = _l1_selector().fit(matrix, labels)
    second = _l1_selector().fit(matrix, labels)
    assert np.array_equal(first.scores_, second.scores_)
    assert np.array_equal(first.get_support(), second.get_support())
    assert first.selected_indices_.tolist() == second.selected_indices_.tolist()


def test_l1_regression_selects_informative_features():
    matrix, target = _l1_dataset(task="regression")
    selector = _l1_selector(task_type="regression", top_k=2).fit(matrix, target)
    assert selector.n_features_selected_ == 2
    assert selector.support_[0]
    assert selector.support_[1]
    assert selector.scores_[0] > selector.scores_[2]


def test_l1_regression_selection_is_invariant_to_target_scale():
    matrix, target = _l1_dataset(task="regression")
    first = _l1_selector(task_type="regression", top_k=2).fit(matrix, target)
    second = _l1_selector(task_type="regression", top_k=2).fit(matrix, target * 1000.0)
    assert first.selected_indices_.tolist() == second.selected_indices_.tolist()
    assert np.allclose(first.scores_, second.scores_)


def test_l1_regression_rejects_constant_target():
    matrix, _ = _l1_dataset(task="regression")
    with pytest.raises(FeatureSelectionError, match="constant"):
        _l1_selector(task_type="regression").fit(matrix, np.ones(matrix.shape[0]))


def test_l1_regression_rejects_nonfinite_target():
    matrix, target = _l1_dataset(task="regression")
    target = target.copy()
    target[5] = np.nan
    with pytest.raises(FeatureSelectionError, match="non-finite regression target"):
        _l1_selector(task_type="regression").fit(matrix, target)


def test_l1_rejects_multi_output_targets():
    matrix, target = _l1_dataset(task="regression")
    multi = np.column_stack([target, target * 2.0])
    with pytest.raises(FeatureSelectionError, match="single-output"):
        _l1_selector(task_type="regression").fit(matrix, multi)
    _, labels = _l1_dataset()
    with pytest.raises(FeatureSelectionError, match="single-output"):
        _l1_selector().fit(matrix, np.column_stack([labels, labels]))


def test_l1_rejects_nonfinite_feature_values_dense_and_sparse():
    matrix, labels = _l1_dataset(rows=40)
    dense_nan = matrix.copy()
    dense_nan[3, 1] = np.nan
    with pytest.raises(FeatureSelectionError, match="non-finite"):
        _l1_selector().fit(dense_nan, labels)
    dense_inf = matrix.copy()
    dense_inf[7, 0] = np.inf
    with pytest.raises(FeatureSelectionError, match="non-finite"):
        _l1_selector().fit(_NoDenseCsrMatrix(dense_inf), labels)


def test_l1_all_constant_matrix_reports_constant_features():
    zeros = np.zeros((30, 4))
    with pytest.raises(FeatureSelectionError, match="constant"):
        _l1_selector().fit(zeros, np.arange(30) % 2)


def test_l1_requires_a_resolved_task():
    matrix, labels = _l1_dataset(rows=40)
    with pytest.raises(FeatureSelectionError, match="requires a resolved"):
        _l1_selector(task_type="clustering").fit(matrix, labels)


def test_l1_enforces_the_300_transformed_feature_cap():
    rng = np.random.default_rng(13)
    matrix = rng.normal(size=(40, feature_selection.MAX_SCORED_FEATURES + 1))
    with pytest.raises(FeatureSelectionError, match="limited to 300"):
        _l1_selector().fit(matrix, rng.integers(0, 2, 40))


def test_l1_scales_features_internally_and_leaves_input_unchanged(monkeypatch):
    matrix, labels = _l1_dataset()
    captured = _patch_classification_coefficients(monkeypatch, [1.0, 0.5, 0.25, 0.1])
    original = matrix.copy()
    selector = _l1_selector(top_k=2).fit(matrix, labels)
    scaled = captured["fits"][0]["X"]
    assert scaled is not matrix
    assert np.allclose(np.abs(np.asarray(scaled)).max(axis=0), np.ones(matrix.shape[1]))
    assert np.array_equal(matrix, original)
    assert selector.get_support(indices=True).tolist() == [0, 1]


def test_l1_selection_is_invariant_to_feature_units():
    matrix, labels = _l1_dataset()
    rescaled = matrix.copy()
    rescaled[:, 1] *= 1e-3
    rescaled[:, 2] *= 1e3
    first = _l1_selector(top_k=2).fit(matrix, labels)
    second = _l1_selector(top_k=2).fit(rescaled, labels)
    assert first.selected_indices_.tolist() == second.selected_indices_.tolist()
    assert np.allclose(first.scores_, second.scores_)


def test_l1_regression_standardizes_target_using_fold_statistics_only(monkeypatch):
    matrix, target = _l1_dataset(task="regression")
    captured = _patch_regression_coefficients(monkeypatch, [1.0, 0.5, 0.25, 0.0])
    _l1_selector(task_type="regression", top_k=3).fit(matrix, target * 500.0 + 7.0)
    standardized = captured["fits"][0]["y"]
    assert abs(float(standardized.mean())) < 1e-9
    assert abs(float(standardized.std()) - 1.0) < 1e-9


def test_l1_excludes_zero_coefficients_explicitly(monkeypatch):
    matrix, labels = _l1_dataset()
    _patch_classification_coefficients(monkeypatch, [0.5, 0.0, 0.25, 0.1])
    selector = _l1_selector(top_k=4).fit(matrix, labels)
    assert selector.get_support(indices=True).tolist() == [0, 2, 3]
    assert selector.scores_[1] == 0.0
    assert "zero within tolerance" in selector.excluded_reasons_[1]


def test_l1_excludes_nonfinite_coefficients_explicitly(monkeypatch):
    matrix, labels = _l1_dataset()
    _patch_classification_coefficients(monkeypatch, [np.nan, np.inf, 0.4, 0.2])
    selector = _l1_selector(top_k=4).fit(matrix, labels)
    assert selector.get_support(indices=True).tolist() == [2, 3]
    assert selector.scores_[0] == 0.0
    assert selector.scores_[1] == 0.0
    assert "NaN or infinite" in selector.excluded_reasons_[0]
    assert "NaN or infinite" in selector.excluded_reasons_[1]


def test_l1_rejects_folds_where_every_coefficient_is_zero(monkeypatch):
    matrix, labels = _l1_dataset()
    _patch_classification_coefficients(monkeypatch, [0.0, 0.0, 0.0, 0.0])
    with pytest.raises(FeatureSelectionError, match="every feature coefficient to zero"):
        _l1_selector().fit(matrix, labels)


def test_l1_rejects_folds_where_no_coefficient_is_finite(monkeypatch):
    matrix, labels = _l1_dataset()
    _patch_classification_coefficients(monkeypatch, [np.nan, np.inf, -np.inf, np.nan])
    with pytest.raises(FeatureSelectionError, match="no finite feature coefficients"):
        _l1_selector().fit(matrix, labels)


def test_l1_raises_when_nonzero_coefficients_fall_below_min_features(monkeypatch):
    matrix, labels = _l1_dataset()
    _patch_classification_coefficients(monkeypatch, [0.5, 0.0, 0.0, 0.0])
    with pytest.raises(FeatureSelectionError, match="below min_features=2"):
        _l1_selector(top_k=3, min_features=2).fit(matrix, labels)


def test_l1_top_k_ranking_uses_nonzero_candidates_only(monkeypatch):
    matrix, labels = _l1_dataset()
    _patch_classification_coefficients(monkeypatch, [0.5, 0.0, 0.4, 0.3])
    limited = _l1_selector(top_k=2).fit(matrix, labels)
    assert limited.get_support(indices=True).tolist() == [0, 2]
    wide = _l1_selector(top_k=9).fit(matrix, labels)
    assert wide.n_features_selected_ == 3
    assert not wide.support_[1]


def test_l1_tie_breaking_is_deterministic(monkeypatch):
    matrix, labels = _l1_dataset()
    _patch_classification_coefficients(monkeypatch, [0.5, 0.5, 0.1, 0.05])
    first = _l1_selector(top_k=1).fit(matrix, labels)
    second = _l1_selector(top_k=1).fit(matrix, labels)
    assert first.get_support(indices=True).tolist() == [0]
    assert np.array_equal(first.scores_, second.scores_)
    assert np.array_equal(first.get_support(), second.get_support())


def test_l1_retries_once_with_bounded_iterations_after_convergence_warning(monkeypatch):
    matrix, labels = _l1_dataset()
    captured = _patch_convergence_behavior(monkeypatch, [True, False])
    selector = _l1_selector(top_k=4).fit(matrix, labels)
    assert captured["max_iters"] == [1000, 1000 * feature_selection.L1_CONVERGENCE_RETRY_MULTIPLIER]
    assert selector.n_features_selected_ == 4
    assert selector.l1_convergence_attempts_ == 2
    assert selector.l1_retry_max_iter_ == 4000
    assert selector.l1_convergence_warning_ is True
    assert selector.l1_attempt_max_iters_ == [1000, 4000]


def test_l1_retry_budget_multiplies_small_user_max_iter_within_the_cap(monkeypatch):
    matrix, labels = _l1_dataset()
    captured = _patch_convergence_behavior(monkeypatch, [True, False])
    selector = _l1_selector(top_k=4, max_iter=100).fit(matrix, labels)
    assert captured["max_iters"] == [100, 400]
    assert selector.l1_convergence_attempts_ == 2
    assert selector.l1_retry_max_iter_ == 400
    assert max(captured["max_iters"]) <= feature_selection.L1_MAX_CONVERGENCE_ITERATIONS


def test_l1_retry_budget_is_clamped_at_the_internal_cap(monkeypatch):
    matrix, labels = _l1_dataset()
    captured = _patch_convergence_behavior(monkeypatch, [True, False])
    selector = _l1_selector(top_k=4, max_iter=5000).fit(matrix, labels)
    assert captured["max_iters"] == [5000, 20000]
    assert selector.l1_retry_max_iter_ == feature_selection.L1_MAX_CONVERGENCE_ITERATIONS


def test_l1_at_the_internal_cap_fails_fast_without_repeating_the_same_budget(monkeypatch):
    matrix, labels = _l1_dataset()
    captured = _patch_convergence_behavior(monkeypatch, [True, True])
    with pytest.raises(FeatureSelectionError, match="no retry can enlarge the budget"):
        _l1_selector(max_iter=20000).fit(matrix, labels)
    assert captured["max_iters"] == [20000]


def test_l1_raises_when_the_retry_still_does_not_converge(monkeypatch):
    matrix, labels = _l1_dataset()
    captured = _patch_convergence_behavior(monkeypatch, [True, True])
    with pytest.raises(FeatureSelectionError, match="did not converge"):
        _l1_selector().fit(matrix, labels)
    assert len(captured["max_iters"]) == 2
    assert max(captured["max_iters"]) <= feature_selection.L1_MAX_CONVERGENCE_ITERATIONS


def test_l1_does_not_retry_without_a_convergence_warning(monkeypatch):
    matrix, labels = _l1_dataset()
    captured = _patch_convergence_behavior(monkeypatch, [False])
    selector = _l1_selector(top_k=4).fit(matrix, labels)
    assert captured["max_iters"] == [1000]
    assert selector.l1_convergence_attempts_ == 1
    assert selector.l1_retry_max_iter_ is None
    assert selector.l1_convergence_warning_ is False
    assert selector.l1_attempt_max_iters_ == [1000]


def test_l1_regression_retries_with_regression_defaults(monkeypatch):
    matrix, target = _l1_dataset(task="regression")
    captured = _patch_convergence_behavior(monkeypatch, [True, False], task="regression")
    selector = _l1_selector(task_type="regression", top_k=4).fit(matrix, target)
    assert captured["max_iters"] == [5000, 5000 * feature_selection.L1_CONVERGENCE_RETRY_MULTIPLIER]
    assert selector.n_features_selected_ == 4


def test_l1_resolves_task_specific_defaults_and_accepts_overrides():
    matrix, labels = _l1_dataset(rows=60)
    default = _l1_selector(top_k=2).fit(matrix, labels)
    assert default.resolved_c_ == 1.0
    assert default.resolved_alpha_ is None
    assert default.resolved_max_iter_ == 1000

    tuned = _l1_selector(top_k=2, C=0.25, max_iter=800).fit(matrix, labels)
    assert tuned.resolved_c_ == 0.25
    assert tuned.resolved_max_iter_ == 800

    _, target = _l1_dataset(rows=60, task="regression")
    regression = _l1_selector(task_type="regression", top_k=2, alpha=0.05).fit(matrix, target)
    assert regression.resolved_alpha_ == 0.05
    assert regression.resolved_c_ is None
    assert regression.resolved_max_iter_ == 5000

    regression_default = _l1_selector(task_type="regression", top_k=2).fit(matrix, target)
    assert regression_default.resolved_alpha_ == 0.01
    assert regression_default.n_features_selected_ >= 1


def test_l1_rejects_alpha_on_classification_and_c_on_regression():
    matrix, labels = _l1_dataset(rows=60)
    with pytest.raises(FeatureSelectionError, match="regression path only"):
        _l1_selector(alpha=0.5).fit(matrix, labels)
    _, target = _l1_dataset(rows=60, task="regression")
    with pytest.raises(FeatureSelectionError, match="classification path only"):
        _l1_selector(task_type="regression", C=0.5).fit(matrix, target)


def test_l1_schema_requires_top_k_and_rejects_mismatched_parameters():
    with pytest.raises(ValueError, match="requires top_k"):
        FeatureSelectionConfig.model_validate({"method": "l1_model"})
    with pytest.raises(ValueError, match="alpha, C, and max_iter only"):
        FeatureSelectionConfig.model_validate({"method": "l1_model", "top_k": 3, "threshold": 0.1})
    with pytest.raises(ValueError, match="alpha, C, and max_iter only"):
        FeatureSelectionConfig.model_validate({"method": "l1_model", "top_k": 3, "n_estimators": 50})
    with pytest.raises(ValueError, match="does not accept alpha, C, or max_iter"):
        FeatureSelectionConfig.model_validate({"method": "mutual_information", "top_k": 3, "alpha": 0.5})
    with pytest.raises(ValueError, match="does not accept alpha, C, or max_iter"):
        FeatureSelectionConfig.model_validate({"method": "chi2", "top_k": 3, "C": 0.5})
    with pytest.raises(ValueError, match="does not accept alpha, C, or max_iter"):
        FeatureSelectionConfig.model_validate({"method": "extra_trees", "top_k": 3, "max_iter": 500})
    with pytest.raises(ValueError):
        FeatureSelectionConfig.model_validate({"method": "l1_model", "top_k": 3, "alpha": 0})
    with pytest.raises(ValueError):
        FeatureSelectionConfig.model_validate({"method": "l1_model", "top_k": 3, "C": 1001})
    with pytest.raises(ValueError):
        FeatureSelectionConfig.model_validate({"method": "l1_model", "top_k": 3, "max_iter": 99})
    with pytest.raises(ValueError):
        FeatureSelectionConfig.model_validate({"method": "l1_model", "top_k": 3, "max_iter": 20001})

    parsed = FeatureSelectionConfig.model_validate({"method": "l1_model", "top_k": 3})
    assert parsed.model_dump(exclude_none=True) == {"method": "l1_model", "top_k": 3, "min_features": 1}
    assert feature_selection.selector_config_dict(
        {"method": "l1_model", "top_k": 3, "alpha": 0.25, "max_iter": 900}
    ) == {"method": "l1_model", "top_k": 3, "min_features": 1, "alpha": 0.25, "max_iter": 900}
    assert "l1_model" in agent_tools._FEATURE_SELECTION_SCHEMA["properties"]["method"]["enum"]
    assert {"alpha", "C", "max_iter"} <= set(agent_tools._FEATURE_SELECTION_SCHEMA["properties"])


def test_l1_respects_simple_and_advanced_mode_contracts():
    with pytest.raises(ValueError):
        ChatRequest(
            mode="simple",
            message="Train models",
            analysis_options={"feature_selection": L1_CONFIG},
        )

    request = ChatRequest(
        mode="advanced",
        message="Train with L1 selection",
        analysis_options={"feature_selection": L1_CONFIG},
    )
    saved = request.analysis_options.model_dump(exclude_none=True)
    assert saved["feature_selection"] == L1_CONFIG

    normalized = pipeline_agent._validate_mode_options("advanced", {"feature_selection": L1_CONFIG})
    with pytest.raises(ValueError):
        pipeline_agent._validate_mode_options("simple", {"feature_selection": L1_CONFIG})

    plan = RequestPlan(
        intent="train", mode="advanced", session_id="session-1",
        target_column="target", task_type="classification",
        allowed_tools=frozenset({"train_models"}), execution_order=("train_models",),
        missing_information=(), requires_expensive_execution=True,
    )
    trusted = pipeline_agent._apply_trusted_options("train_models", {
        "feature_selection": {"method": "extra_trees", "top_k": 3, "n_estimators": 10},
    }, normalized, plan)
    assert trusted["feature_selection"] == L1_CONFIG
    assert "feature_selection" not in pipeline_agent._apply_trusted_options(
        "train_models", {"feature_selection": L1_CONFIG}, {}, plan
    )


def test_l1_is_not_registered_for_targetless_selection():
    selector = feature_selection.TargetlessFeatureSelector(method="l1_model", threshold=0.0, top_k=3)
    rng = np.random.default_rng(17)
    with pytest.raises(FeatureSelectionError, match="Unsupported targetless"):
        selector.fit(rng.normal(size=(30, 4)))


def test_l1_trains_inside_a_cross_validated_pipeline():
    frame, target = _l1_frame()
    pipeline = Pipeline([
        ("prep", build_preprocessor(frame, {"scaling": "none"})[0]),
        ("feature_selection", TrainingFeatureSelector(**L1_CONFIG, task_type="classification")),
        ("model", DecisionTreeClassifier(random_state=7)),
    ])
    scores = cross_val_score(pipeline, frame, target, cv=3, scoring="accuracy")
    assert len(scores) == 3
    assert np.isfinite(scores).all()
    pipeline.fit(frame, target)
    assert pipeline.named_steps["feature_selection"].n_features_selected_ >= 1
    assert len(pipeline.predict(frame)) == len(frame)


def test_l1_full_trainer_run_reports_resolved_classification_configuration(monkeypatch):
    frame, target = _l1_frame(rows=80)
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    selector_tests._quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        frame, target, build_preprocessor(frame, {"scaling": "none"})[0], "classification",
        feature_selection_config=L1_CONFIG,
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )

    selection = result["feature_selection"]
    assert result["best_model"].named_steps["feature_selection"].method == "l1_model"
    assert selection["enabled"] is True
    assert selection["fit_partition"] == "all_rows_after_evaluation"
    assert selection["evaluation_summary"]["fit_partition"] == (
        "training_partition_excluding_holdout")
    assert selection["retained_features"] >= 1
    assert selection["configuration"]["C"] == 1.0
    assert selection["configuration"]["alpha"] is None
    assert selection["configuration"]["max_iter"] == 1000
    assert selection["configuration"]["convergence_retry_cap"] == 20000
    assert selection["configuration"]["convergence_attempts"] == 1
    assert len(selection["cross_validation_folds"]) >= 2
    assert all(
        fold["fit_rows"] < selection["cross_validation_fit_rows"]
        for fold in selection["cross_validation_folds"]
    )


def test_l1_full_trainer_run_reports_resolved_regression_configuration(monkeypatch):
    frame, target = _l1_frame(rows=80, task="regression")
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeRegressor(random_state=7))],
    )
    selector_tests._quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        frame, target, build_preprocessor(frame, {"scaling": "none"})[0], "regression",
        feature_selection_config={**L1_CONFIG, "alpha": 0.1},
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )

    selection = result["feature_selection"]
    assert selection["method"] == "l1_model"
    assert selection["configuration"]["alpha"] == 0.1
    assert selection["configuration"]["C"] is None
    assert selection["configuration"]["max_iter"] == 5000
    assert selection["retained_features"] >= 1


def test_l1_selector_fits_exclude_holdout_until_production_refit(monkeypatch):
    frame, target = _l1_frame(rows=80)
    X_train, X_holdout, y_train, _ = trainer._split_data(frame, target, "classification")
    training_ids = set(X_train["row_id"].astype(int))
    holdout_ids = set(X_holdout["row_id"].astype(int))
    events = {"latest_rows": (), "selector_fits": []}

    original_preprocessor_fit = IntelligentPreprocessor._fit_transform_state
    original_selector_fit = TrainingFeatureSelector.fit

    def record_preprocessor_fit(self, values, target=None, **kwargs):
        events["latest_rows"] = tuple(values["row_id"].astype(int))
        return original_preprocessor_fit(self, values, target, **kwargs)

    def record_selector_fit(self, values, target=None):
        events["selector_fits"].append({
            "selector": self,
            "rows": events["latest_rows"],
            "target": tuple(np.asarray(target).tolist()),
        })
        return original_selector_fit(self, values, target)

    monkeypatch.setattr(IntelligentPreprocessor, "_fit_transform_state", record_preprocessor_fit)
    monkeypatch.setattr(TrainingFeatureSelector, "fit", record_selector_fit)
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    selector_tests._quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        frame, target, build_preprocessor(frame, {"scaling": "none"})[0], "classification",
        feature_selection_config=L1_CONFIG,
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )

    # CR10: CV + evaluation fits exclude holdout; final refit uses all rows.
    assert len(events["selector_fits"]) == len(result["feature_selection"]["cross_validation_folds"]) + 2
    assert all(set(event["rows"]).issubset(training_ids) for event in events["selector_fits"][:-1])
    assert all(set(event["rows"]).isdisjoint(holdout_ids) for event in events["selector_fits"][:-1])
    assert set(events["selector_fits"][-1]["rows"]) == training_ids | holdout_ids
    for event in events["selector_fits"]:
        expected = tuple(target.loc[list(event["rows"])].tolist())
        assert event["target"] == expected
    assert set(events["selector_fits"][-2]["rows"]) == training_ids
    assert result["best_model"].named_steps["feature_selection"].n_samples_fit_ == len(frame)


def _trainer_l1_run(monkeypatch, frame, target, task, warn_plan, **config_overrides):
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [(
            "DecisionTree",
            DecisionTreeClassifier(random_state=7) if task == "classification"
            else DecisionTreeRegressor(random_state=7),
        )],
    )
    selector_tests._quiet_training(monkeypatch)
    _patch_convergence_behavior(monkeypatch, warn_plan, task=task)
    config = L1_CONFIG if task == "classification" else {**L1_CONFIG, "alpha": 0.1}
    config = {**config, **config_overrides}
    return trainer.train_and_evaluate(
        frame, target, build_preprocessor(frame, {"scaling": "none"})[0], task,
        feature_selection_config=config,
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_l1_convergence_telemetry_records_every_cv_fold_and_the_final_fit(monkeypatch, task):
    frame, target = _l1_frame(rows=80, task=task)
    result = _trainer_l1_run(monkeypatch, frame, target, task, [False] * 8)
    selection = result["feature_selection"]
    initial = 1000 if task == "classification" else 5000
    folds = selection["cross_validation_folds"]
    assert len(folds) >= 2
    for fold in folds:
        record = fold["convergence"]
        assert record["fit_scope"] == "cross_validation_fold"
        assert record["fold"] == fold["fold"]
        assert record["attempts"] == 1
        assert record["attempt_max_iters"] == [initial]
        assert record["convergence_warning"] is False
        assert record["succeeded_on_first_attempt"] is True
        assert record["retry_max_iter"] is None
        assert record["max_iteration_budget"] == initial
    final_record = selection["convergence"]
    assert final_record["fit_scope"] == "final_fit"
    assert final_record["attempts"] == 1
    assert final_record["attempt_max_iters"] == [initial]
    assert final_record["convergence_warning"] is False
    aggregate = selection["cross_validation_convergence"]
    assert aggregate["recorded_folds"] == len(folds)
    assert aggregate["total_attempts"] == len(folds)
    assert aggregate["total_retries"] == 0
    assert aggregate["folds_with_convergence_warning"] == 0
    assert aggregate["max_iteration_budget"] == initial
    assert aggregate["retry_policy_cap"] == feature_selection.L1_MAX_CONVERGENCE_ITERATIONS
    assert selection["configuration"]["convergence_scope"] == "final_fit"
    assert selection["configuration"]["convergence_attempts"] == 1


def test_l1_telemetry_isolates_a_single_fold_retry_from_the_other_folds(monkeypatch):
    frame, target = _l1_frame(rows=80)
    result = _trainer_l1_run(
        monkeypatch, frame, target, "classification", [False, True] + [False] * 20
    )
    selection = result["feature_selection"]
    folds = selection["cross_validation_folds"]
    retried = [fold for fold in folds if fold["convergence"]["attempts"] == 2]
    assert len(retried) == 1
    record = retried[0]["convergence"]
    assert record["fold"] == retried[0]["fold"]
    assert record["convergence_warning"] is True
    assert record["succeeded_on_first_attempt"] is False
    assert record["attempt_max_iters"] == [1000, 4000]
    assert record["retry_max_iter"] == 4000
    assert all(
        fold["convergence"]["attempts"] == 1
        and fold["convergence"]["convergence_warning"] is False
        for fold in folds if fold is not retried[0]
    )
    aggregate = selection["cross_validation_convergence"]
    assert aggregate["total_retries"] == 1
    assert aggregate["total_attempts"] == len(folds) + 1
    assert aggregate["folds_with_convergence_warning"] == 1
    assert aggregate["max_iteration_budget"] == 4000
    final_record = selection["convergence"]
    assert final_record["attempts"] == 1
    assert final_record["convergence_warning"] is False


def test_l1_telemetry_records_retries_across_multiple_folds(monkeypatch):
    frame, target = _l1_frame(rows=80)
    result = _trainer_l1_run(
        monkeypatch, frame, target, "classification",
        [True, False, False, True, False] + [False] * 20,
    )
    selection = result["feature_selection"]
    folds = selection["cross_validation_folds"]
    retried = [fold for fold in folds if fold["convergence"]["attempts"] == 2]
    assert len(retried) == 2
    assert all(record["convergence"]["attempt_max_iters"] == [1000, 4000] for record in retried)
    aggregate = selection["cross_validation_convergence"]
    assert aggregate["total_retries"] == 2
    assert aggregate["total_attempts"] == len(folds) + 2
    assert aggregate["folds_with_convergence_warning"] == 2
    assert selection["convergence"]["attempts"] == 1


def test_l1_final_fit_retry_is_recorded_separately_from_clean_cv_folds(monkeypatch):
    frame, target = _l1_frame(rows=80)
    result = _trainer_l1_run(
        monkeypatch, frame, target, "classification",
        [False] * 5 + [True, False] + [False] * 10,
    )
    selection = result["feature_selection"]
    folds = selection["cross_validation_folds"]
    assert len(folds) == 5
    assert all(fold["convergence"]["attempts"] == 1 for fold in folds)
    aggregate = selection["cross_validation_convergence"]
    assert aggregate["total_retries"] == 0
    assert aggregate["folds_with_convergence_warning"] == 0
    assert aggregate["max_iteration_budget"] == 1000
    # The retry happened on the evaluation-pipeline final fit; the
    # production refit (headline summary) converged cleanly.
    final_record = selection["evaluation_summary"]["convergence"]
    assert final_record["fit_scope"] == "final_fit"
    assert final_record["attempts"] == 2
    assert final_record["convergence_warning"] is True
    assert final_record["attempt_max_iters"] == [1000, 4000]
    assert final_record["retry_max_iter"] == 4000
    assert selection["evaluation_summary"]["configuration"][
        "convergence_attempts"] == 2
    assert selection["convergence"]["attempts"] == 1


def test_l1_convergence_failure_in_one_fold_aborts_training(monkeypatch):
    frame, target = _l1_frame(rows=80)
    with pytest.raises(FeatureSelectionError, match="even after retrying"):
        _trainer_l1_run(
            monkeypatch, frame, target, "classification",
            [False, True, True] + [False] * 20,
        )


def test_l1_fold_telemetry_never_records_a_budget_above_the_internal_cap(monkeypatch):
    frame, target = _l1_frame(rows=80, task="regression")
    cap = feature_selection.L1_MAX_CONVERGENCE_ITERATIONS
    result = _trainer_l1_run(
        monkeypatch, frame, target, "regression",
        [True] + [False] * 20, max_iter=5000,
    )
    selection = result["feature_selection"]
    records = [fold["convergence"] for fold in selection["cross_validation_folds"]]
    records.append(selection["convergence"])
    assert any(record["attempts"] == 2 for record in records)
    for record in records:
        assert all(value <= cap for value in record["attempt_max_iters"])
        assert record["retry_policy_cap"] == cap
        assert record["max_iteration_budget"] <= cap
    assert selection["cross_validation_convergence"]["max_iteration_budget"] <= cap

    exhausted_frame, exhausted_target = _l1_frame(rows=80)
    with pytest.raises(FeatureSelectionError, match="no retry can enlarge the budget"):
        _trainer_l1_run(
            monkeypatch, exhausted_frame, exhausted_target, "classification",
            [True] + [False] * 20, max_iter=cap,
        )


def test_l1_telemetry_addition_does_not_change_cross_validation_results(monkeypatch):
    frame, target = _l1_frame(rows=80)
    preprocessor = build_preprocessor(frame, {"scaling": "none"})[0]
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    selector_tests._quiet_training(monkeypatch)

    X_train, _X_test, y_train, _y_test = trainer._split_data(frame, target, "classification")
    splitter = trainer._cv_configuration(y_train, "classification")
    reference_metrics, reference_folds = trainer._cross_validation_metrics(
        preprocessor,
        DecisionTreeClassifier(random_state=7),
        X_train,
        y_train,
        "classification",
        splitter,
        feature_selection_config=L1_CONFIG,
        return_feature_selection=True,
    )

    result = trainer.train_and_evaluate(
        frame, target, preprocessor, "classification",
        feature_selection_config=L1_CONFIG,
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )

    # ML-16: results[0] is the non-selectable dummy-baseline reference
    # row; the candidate row is the one whose CV metrics telemetry must
    # leave unchanged.
    baseline_row = result["results"][0]
    assert baseline_row["is_baseline"] is True
    assert baseline_row["selectable"] is False
    candidate_rows = [row for row in result["results"] if not row["is_baseline"]]
    assert [row["model"] for row in candidate_rows] == ["DecisionTree"]
    recorded = candidate_rows[0]
    for metric, value in reference_metrics.items():
        assert recorded[metric] == pytest.approx(value)
    assert [fold["selected_feature_signature"] for fold in reference_folds] == [
        fold["selected_feature_signature"]
        for fold in result["feature_selection"]["cross_validation_folds"]
    ]
    assert all(
        fold["convergence"]["attempts"] == 1
        for fold in result["feature_selection"]["cross_validation_folds"]
    )


def test_l1_telemetry_does_not_leak_between_two_separate_trainings(monkeypatch):
    frame, target = _l1_frame(rows=80)
    first = _trainer_l1_run(
        monkeypatch, frame, target, "classification", [True, False] + [False] * 20
    )
    second = _trainer_l1_run(monkeypatch, frame, target, "classification", [False] * 20)

    first_aggregate = first["feature_selection"]["cross_validation_convergence"]
    assert first_aggregate["total_retries"] >= 1

    second_selection = second["feature_selection"]
    second_aggregate = second_selection["cross_validation_convergence"]
    assert second_aggregate["total_retries"] == 0
    assert second_aggregate["folds_with_convergence_warning"] == 0
    assert second_aggregate["max_iteration_budget"] == 1000
    assert all(
        fold["convergence"]["attempts"] == 1
        and fold["convergence"]["retry_max_iter"] is None
        and fold["convergence"]["attempt_max_iters"] == [1000]
        for fold in second_selection["cross_validation_folds"]
    )
    assert second_selection["convergence"]["attempts"] == 1
    assert second_selection["convergence"]["convergence_warning"] is False


def test_l1_appears_in_the_feature_explorer_preview_for_both_tasks():
    frame = exploration_tests._synthetic_frame()
    comparison = feature_explorer.explore_features(
        frame, target_column="target", task_type="classification",
    )["selection_comparison"]
    rows = {row["name"]: row for row in comparison["methods"]}
    assert "L1 model coefficients" in rows
    assert rows["L1 model coefficients"]["status"] == "success"
    assert rows["L1 model coefficients"]["type"] == "embedded"
    assert len(rows["L1 model coefficients"]["selected_features"]) <= 3

    regression = feature_explorer.explore_features(
        exploration_tests._synthetic_frame(), target_column="signal", task_type="regression",
    )["selection_comparison"]
    regression_rows = {row["name"]: row for row in regression["methods"]}
    assert "L1 model coefficients" in regression_rows
    assert regression_rows["L1 model coefficients"]["status"] == "success"


@pytest.mark.parametrize("name", sorted(selector_tests.SELECTOR_CONFIGS))
def test_existing_selector_methods_keep_working_unchanged(name):
    frame, target = selector_tests._dataset()
    config = selector_tests.SELECTOR_CONFIGS[name]
    preprocessor = build_preprocessor(frame)[0]
    matrix = preprocessor.fit_transform(frame, target)
    selector = TrainingFeatureSelector(**config, task_type="classification")
    selector.fit(matrix, np.asarray(target))
    assert selector.n_features_selected_ >= 1
    assert len(selector.support_) == matrix.shape[1]


@pytest.mark.parametrize(
    "rows,dims,n_signal,noise,correlated,sparse",
    [
        (60, 5, 2, 0.1, False, False),
        (1000, 5, 2, 0.1, False, False),
        (200, 5, 2, 3.0, False, False),
        (200, 50, 3, 1.0, True, False),
        (200, 200, 4, 1.0, False, False),
        (1000, 200, 4, 1.0, False, False),
        (200, 200, 4, 1.0, False, True),
    ],
)
def test_l1_default_alpha_yields_usable_selection_across_synthetic_regimes(
    rows, dims, n_signal, noise, correlated, sparse,
):
    rng = np.random.default_rng(11)
    matrix = rng.normal(size=(rows, dims))
    if correlated:
        base = rng.normal(size=rows)
        matrix[:, :n_signal] = base[:, None] + 0.1 * rng.normal(size=(rows, n_signal))
    signal = matrix[:, :n_signal].sum(axis=1)
    target = signal + noise * rng.normal(size=rows)
    X = matrix
    if sparse:
        dense = matrix.copy()
        dense[np.abs(dense) < 0.6] = 0.0
        dense[:, :n_signal] = matrix[:, :n_signal]
        X = csr_matrix(dense)
    selector = _l1_selector(task_type="regression", top_k=max(2, n_signal)).fit(X, target)
    assert selector.resolved_alpha_ == 0.01
    assert selector.n_features_selected_ >= 1
    assert any(int(index) < n_signal for index in selector.selected_indices_)


def test_l1_default_alpha_selection_is_invariant_to_extreme_target_scales():
    matrix, target = _l1_dataset(task="regression")
    baseline = _l1_selector(task_type="regression", top_k=2).fit(matrix, target)
    for scale in (1e3, 1e-3):
        rescaled = _l1_selector(task_type="regression", top_k=2).fit(matrix, target * scale)
        assert rescaled.selected_indices_.tolist() == baseline.selected_indices_.tolist()
        assert np.allclose(rescaled.scores_, baseline.scores_)
