"""RFE selector: elimination semantics, cost guard, convergence gating, contracts, and fold-safe telemetry."""
from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest
import sklearn
from pydantic import ValidationError
from sklearn.exceptions import ConvergenceWarning
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.agents.pipeline_agent import tools as agent_tools
from app.core import feature_explorer, feature_selection, trainer
from app.core.feature_selection import FeatureSelectionError, TrainingFeatureSelector
from app.core.preprocessing import build_preprocessor
from app.schemas.execution_configuration import TargetlessFeatureSelectionConfig
from app.schemas.feature_selection import FeatureSelectionConfig
from tests import test_l1_feature_selection as l1_tests
from tests import test_training_feature_selection as selector_tests


RFE_CONFIG = {"method": "rfe", "top_k": 2, "min_features": 1}


def _rfe_selector(**overrides) -> TrainingFeatureSelector:
    params = {"method": "rfe", "task_type": "classification", "top_k": 2}
    params.update(overrides)
    return TrainingFeatureSelector(**params)


def _counting_estimator(monkeypatch, task: str = "classification", coefficients="arange"):
    """Fake internal estimator whose importance grows with the local column index."""
    captured = {"fits": 0, "max_iters": []}

    class _Fake:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y):
            captured["fits"] += 1
            captured["max_iters"].append(int(self.kwargs["max_iter"]))
            n_features = int(np.asarray(X.shape)[1])
            if coefficients == "arange":
                values = np.arange(n_features, dtype=float) + 1.0
            elif coefficients == "constant":
                values = np.full(n_features, 0.5)
            elif coefficients == "zeros":
                values = np.zeros(n_features)
            else:
                values = np.asarray(coefficients, dtype=float)[:n_features]
            self.coef_ = values.reshape(1, -1) if task == "classification" else values
            return self

    monkeypatch.setattr(
        feature_selection,
        "LogisticRegression" if task == "classification" else "Ridge",
        _Fake,
    )
    return captured


def _patch_rfe_convergence(monkeypatch, warn_plan, task: str = "classification"):
    plan = list(warn_plan)
    captured = {"fits": 0, "max_iters": []}

    class _Fake:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y):
            captured["fits"] += 1
            captured["max_iters"].append(int(self.kwargs["max_iter"]))
            n_features = int(np.asarray(X.shape)[1])
            values = np.arange(n_features, dtype=float) + 1.0
            self.coef_ = values.reshape(1, -1) if task == "classification" else values
            if plan and plan.pop(0):
                warnings.warn("simulated non-convergence", ConvergenceWarning, stacklevel=2)
            return self

    monkeypatch.setattr(
        feature_selection,
        "LogisticRegression" if task == "classification" else "Ridge",
        _Fake,
    )
    return captured


def _trainer_rfe_run(monkeypatch, frame, target, task, config_overrides=None):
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
    config = {**RFE_CONFIG, **(config_overrides or {})}
    return trainer.train_and_evaluate(
        frame, target, build_preprocessor(frame, {"scaling": "none"})[0], task,
        feature_selection_config=config,
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )


# ---------------------------------------------------------------------------
# A. Elimination semantics and ranking
# ---------------------------------------------------------------------------

def test_rfe_mirrors_sklearn_ranking_semantics(monkeypatch):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 6))
    y = (X[:, 5] > 0).astype(int)
    _counting_estimator(monkeypatch)
    selector = _rfe_selector(top_k=2, step=1).fit(X, y)
    assert selector.rfe_step_features_ == 1
    assert selector.rfe_expected_cycles_ == 4
    assert selector.rfe_elimination_cycles_ == 4
    assert selector.rfe_estimator_fits_ == 4
    assert list(selector.rfe_ranking_) == [5, 4, 3, 2, 1, 1]
    assert selector.support_.tolist() == [False, False, False, False, True, True]
    np.testing.assert_allclose(selector.scores_, 1.0 / np.array([5, 4, 3, 2, 1, 1]))


def test_rfe_deterministic_tie_breaking_eliminates_lowest_index_first(monkeypatch):
    rng = np.random.default_rng(6)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] > 0).astype(int)
    _counting_estimator(monkeypatch, coefficients="constant")
    selector = _rfe_selector(top_k=2, step=1).fit(X, y)
    assert selector.support_.tolist() == [False, False, True, True]
    assert list(selector.rfe_ranking_) == [3, 2, 1, 1]
    reason = selector.excluded_reasons_[0]
    assert "Eliminated by recursive feature elimination" in reason


def test_rfe_fractional_step_follows_sklearn_floor_semantics(monkeypatch):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 6))
    y = (X[:, 0] > 0).astype(int)
    _counting_estimator(monkeypatch)
    selector = _rfe_selector(top_k=2, step=0.5).fit(X, y)
    assert selector.rfe_step_features_ == 3
    assert selector.rfe_expected_cycles_ == 2
    assert selector.rfe_elimination_cycles_ == 2
    assert int(selector.support_.sum()) == 2


def test_rfe_default_step_is_adaptive_fraction(monkeypatch):
    rng = np.random.default_rng(8)
    X = rng.normal(size=(120, 20))
    y = (X[:, 0] > 0).astype(int)
    _counting_estimator(monkeypatch)
    selector = _rfe_selector(top_k=2).fit(X, y)
    assert selector.rfe_step_features_ == 2
    assert selector.rfe_expected_cycles_ == 9
    assert selector.rfe_elimination_cycles_ == 9
    assert selector.rfe_estimator_fits_ == 9
    assert selector.support_.tolist()[-2:] == [True, True]


def test_rfe_top_k_equal_or_above_active_features_selects_everything_without_fits(monkeypatch):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] > 0).astype(int)
    captured = _counting_estimator(monkeypatch)
    selector = _rfe_selector(top_k=4, step=1).fit(X, y)
    assert selector.support_.all()
    assert selector.rfe_elimination_cycles_ == 0
    assert selector.rfe_expected_cycles_ == 0
    assert selector.rfe_estimator_fits_ == 0
    assert selector.rfe_max_iter_budget_used_ == 0
    assert selector.rfe_observed_n_iters_ == []
    assert captured["fits"] == 0
    assert list(selector.rfe_ranking_) == [1, 1, 1, 1]

    captured2 = _counting_estimator(monkeypatch)
    selector2 = _rfe_selector(top_k=300, step=1).fit(X, y)
    assert selector2.support_.all()
    assert captured2["fits"] == 0


def test_rfe_top_k_one_selects_single_best_feature(monkeypatch):
    rng = np.random.default_rng(10)
    X = rng.normal(size=(40, 5))
    y = (X[:, 4] > 0).astype(int)
    _counting_estimator(monkeypatch)
    selector = _rfe_selector(top_k=1, step=1).fit(X, y)
    assert int(selector.support_.sum()) == 1
    assert selector.support_[4]
    assert selector.scores_[4] == 1.0


def test_rfe_is_deterministic_across_repeated_fits():
    matrix, labels = l1_tests._l1_dataset(rows=100, classes=2)
    first = _rfe_selector(top_k=2, step=1).fit(matrix, labels)
    second = _rfe_selector(top_k=2, step=1).fit(matrix, labels)
    assert first.support_.tolist() == second.support_.tolist()
    assert list(first.rfe_ranking_) == list(second.rfe_ranking_)
    assert first.support_[0]


def test_rfe_recovers_known_signal_binary_classification():
    matrix, labels = l1_tests._l1_dataset(rows=120, classes=2)
    selector = _rfe_selector(top_k=1, step=1).fit(matrix, labels)
    assert selector.support_[0]
    assert int(selector.support_.sum()) == 1
    assert selector.rfe_max_iter_budget_used_ == 1000
    assert selector.rfe_observed_n_iters_
    assert all(isinstance(value, int) for value in selector.rfe_observed_n_iters_)


def test_rfe_recovers_known_signal_multiclass_and_string_labels():
    matrix, labels = l1_tests._l1_dataset(rows=150, classes=3)
    selector = _rfe_selector(top_k=1, step=1).fit(matrix, labels)
    assert selector.support_[0]

    matrix_s, labels_s = l1_tests._l1_dataset(rows=150, classes=3, string_labels=True)
    selector_s = _rfe_selector(top_k=1, step=1).fit(matrix_s, labels_s)
    assert selector_s.support_[0]


def test_rfe_multiclass_uses_max_abs_coefficient_aggregation(monkeypatch):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(60, 4))
    y = np.digitize(X[:, 0], [-0.5, 0.5])
    captured = {"shapes": []}

    class _FakeLogistic:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y):
            n_features = int(np.asarray(X.shape)[1])
            captured["shapes"].append(n_features)
            row_a = np.arange(n_features, dtype=float) + 1.0
            row_b = -(np.arange(n_features, dtype=float) + 1.0)
            row_c = np.zeros(n_features)
            self.coef_ = np.vstack([row_a, row_b, row_c])
            return self

    monkeypatch.setattr(feature_selection, "LogisticRegression", _FakeLogistic)
    selector = _rfe_selector(top_k=2, step=1).fit(X, y)
    assert captured["shapes"], "internal multiclass estimator never fitted"
    assert selector.support_.tolist() == [False, False, True, True]


def test_rfe_recovers_known_signal_regression():
    matrix, target = l1_tests._l1_dataset(rows=120, task="regression")
    selector = _rfe_selector(task_type="regression", top_k=2, step=1).fit(matrix, target)
    assert int(selector.support_.sum()) == 2
    assert selector.support_[0]
    assert selector.rfe_max_iter_budget_used_ == 1000
    assert selector.rfe_observed_n_iters_
    assert all(value is None for value in selector.rfe_observed_n_iters_)


def test_rfe_regression_rejects_multi_output_and_degenerate_targets():
    matrix, target = l1_tests._l1_dataset(rows=60, task="regression")
    multi = np.column_stack([target, target * 2.0])
    with pytest.raises(FeatureSelectionError, match="single-output"):
        _rfe_selector(task_type="regression", top_k=1, step=1).fit(matrix, multi)
    with pytest.raises(FeatureSelectionError):
        _rfe_selector(task_type="regression", top_k=1, step=1).fit(matrix, np.zeros(len(target)))
    broken = target.copy()
    broken[0] = np.nan
    with pytest.raises(FeatureSelectionError):
        _rfe_selector(task_type="regression", top_k=1, step=1).fit(matrix, broken)


def test_rfe_rejects_all_zero_and_non_finite_importances(monkeypatch):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] > 0).astype(int)
    _counting_estimator(monkeypatch, coefficients="zeros")
    with pytest.raises(FeatureSelectionError, match="arbitrary"):
        _rfe_selector(top_k=2, step=1).fit(X, y)

    _counting_estimator(monkeypatch, coefficients=np.array([np.nan, 1.0, 2.0, 3.0]))
    with pytest.raises(FeatureSelectionError):
        _rfe_selector(top_k=2, step=1).fit(X, y)


def test_rfe_rejects_non_finite_input_matrix():
    rng = np.random.default_rng(13)
    X = rng.normal(size=(40, 4))
    X[3, 2] = np.inf
    y = (X[:, 0] > 0).astype(int)
    with pytest.raises(FeatureSelectionError):
        _rfe_selector(top_k=2, step=1).fit(X, y)


# ---------------------------------------------------------------------------
# B. Sparse / dense protection and scaling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", ["classification", "regression"])
def test_rfe_never_densifies_sparse_input(task):
    sparse_X, y = l1_tests._sparse_dataset(rows=120, task=task)
    selector = _rfe_selector(task_type=task, top_k=2, step=1).fit(sparse_X, y)
    assert int(selector.support_.sum()) == 2
    assert selector.support_[0]


def test_rfe_unit_changes_do_not_alter_selection(monkeypatch):
    rng = np.random.default_rng(14)
    X = rng.normal(size=(80, 5))
    y = (X[:, 0] > 0).astype(int)
    baseline = _rfe_selector(top_k=2, step=1).fit(X, y)
    scaled = _rfe_selector(top_k=2, step=1).fit(X * 1000.0, y)
    assert baseline.support_.tolist() == scaled.support_.tolist()
    assert list(baseline.rfe_ranking_) == list(scaled.rfe_ranking_)


def test_rfe_does_not_modify_the_original_matrix():
    rng = np.random.default_rng(15)
    X = rng.normal(size=(60, 5))
    snapshot = X.copy()
    y = (X[:, 0] > 0).astype(int)
    _rfe_selector(top_k=2, step=1).fit(X, y)
    np.testing.assert_array_equal(X, snapshot)


# ---------------------------------------------------------------------------
# C. Cost guard
# ---------------------------------------------------------------------------

def test_rfe_cost_guard_rejects_budgets_above_the_cycle_cap(monkeypatch):
    rng = np.random.default_rng(16)
    X = rng.normal(size=(60, 52))
    y = (X[:, 0] > 0).astype(int)
    captured = _counting_estimator(monkeypatch)
    with pytest.raises(FeatureSelectionError) as error:
        _rfe_selector(top_k=1, step=1).fit(X, y)
    assert str(feature_selection.RFE_MAX_ELIMINATION_CYCLES) in str(error.value)
    assert captured["fits"] == 0


def test_rfe_cost_guard_allows_exactly_the_cap(monkeypatch):
    rng = np.random.default_rng(17)
    X = rng.normal(size=(60, 51))
    y = (X[:, 0] > 0).astype(int)
    captured = _counting_estimator(monkeypatch)
    selector = _rfe_selector(top_k=1, step=1).fit(X, y)
    assert selector.rfe_expected_cycles_ == feature_selection.RFE_MAX_ELIMINATION_CYCLES
    assert selector.rfe_elimination_cycles_ == feature_selection.RFE_MAX_ELIMINATION_CYCLES
    assert captured["fits"] == feature_selection.RFE_MAX_ELIMINATION_CYCLES


# ---------------------------------------------------------------------------
# D. Convergence gating and telemetry
# ---------------------------------------------------------------------------

def test_rfe_clean_convergence_telemetry(monkeypatch):
    rng = np.random.default_rng(18)
    X = rng.normal(size=(40, 5))
    y = (X[:, 0] > 0).astype(int)
    captured = _patch_rfe_convergence(monkeypatch, [False] * 20)
    selector = _rfe_selector(top_k=2, step=1).fit(X, y)
    assert selector.rfe_convergence_warnings_ == 0
    assert selector.rfe_convergence_retries_ == 0
    assert selector.rfe_estimator_fits_ == 3
    assert captured["fits"] == 3
    assert captured["max_iters"] == [1000, 1000, 1000]
    assert selector.rfe_max_iter_budget_used_ == 1000
    assert selector.rfe_max_iterations_used_ == 1000
    assert selector.rfe_observed_n_iters_ == [None, None, None]
    assert selector.rfe_library_version_ == sklearn.__version__
    assert "LogisticRegression" in selector.rfe_estimator_label_


def test_rfe_retries_once_and_succeeds(monkeypatch):
    rng = np.random.default_rng(19)
    X = rng.normal(size=(40, 5))
    y = (X[:, 0] > 0).astype(int)
    captured = _patch_rfe_convergence(monkeypatch, [True, False] + [False] * 20)
    selector = _rfe_selector(top_k=2, step=1).fit(X, y)
    assert selector.rfe_convergence_warnings_ == 1
    assert selector.rfe_convergence_retries_ == 1
    assert selector.rfe_estimator_fits_ == 4
    assert captured["max_iters"] == [1000, 4000, 1000, 1000]
    assert selector.rfe_max_iter_budget_used_ == 4000
    assert selector.rfe_max_iterations_used_ == 4000
    assert selector.rfe_observed_n_iters_ == [None, None, None, None]
    assert int(selector.support_.sum()) == 2


def test_rfe_never_uses_unconverged_coefficients(monkeypatch):
    rng = np.random.default_rng(20)
    X = rng.normal(size=(40, 5))
    y = (X[:, 0] > 0).astype(int)
    _patch_rfe_convergence(monkeypatch, [True, True] + [False] * 20)
    with pytest.raises(FeatureSelectionError, match="even after retrying"):
        _rfe_selector(top_k=2, step=1).fit(X, y)


def test_rfe_regression_estimator_label_and_defaults(monkeypatch):
    rng = np.random.default_rng(21)
    X = rng.normal(size=(60, 5))
    y = X[:, 0] * 2.0 + rng.normal(scale=0.1, size=60)
    captured = _counting_estimator(monkeypatch, task="regression")
    selector = _rfe_selector(task_type="regression", top_k=2, step=1).fit(X, y)
    assert "Ridge" in selector.rfe_estimator_label_
    assert captured["max_iters"] == [1000, 1000, 1000]


# ---------------------------------------------------------------------------
# E. Schema, tool, and targetless contracts
# ---------------------------------------------------------------------------

def test_rfe_schema_requires_top_k_and_rejects_foreign_fields():
    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="rfe")
    with pytest.raises(ValidationError, match="top_k, min_features, and step only"):
        FeatureSelectionConfig(method="rfe", top_k=2, threshold=0.5)
    with pytest.raises(ValidationError, match="top_k, min_features, and step only"):
        FeatureSelectionConfig(method="rfe", top_k=2, n_estimators=50)
    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="rfe", top_k=2, alpha=0.1)
    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="rfe", top_k=2, C=1.0)
    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="rfe", top_k=2, max_iter=500)
    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="rfe", top_k=1, min_features=2)


def test_rfe_schema_step_bounds():
    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="rfe", top_k=2, step=0)
    with pytest.raises(ValidationError):
        FeatureSelectionConfig(method="rfe", top_k=2, step=101)
    with pytest.raises(ValidationError, match="fraction below 1"):
        FeatureSelectionConfig(method="rfe", top_k=2, step=2.5)
    for valid in (0.5, 1, 4, 100):
        config = FeatureSelectionConfig(method="rfe", top_k=2, step=valid)
        assert config.step == valid
    assert FeatureSelectionConfig(method="rfe", top_k=2).step is None


@pytest.mark.parametrize("method", [
    "variance_filter", "correlation_filter", "mutual_information",
    "univariate_test", "chi2", "extra_trees", "l1_model",
])
def test_previous_methods_reject_step(method):
    base = {"method": method}
    if method in {"variance_filter", "correlation_filter"}:
        base["threshold"] = 0.5
    else:
        base["top_k"] = 2
    with pytest.raises(ValidationError, match="does not accept step"):
        FeatureSelectionConfig(**base, step=1)


def test_agent_tool_schema_exposes_rfe_and_step():
    schema = agent_tools._FEATURE_SELECTION_SCHEMA
    assert "rfe" in schema["properties"]["method"]["enum"]
    assert schema["properties"]["step"] == {
        "type": "number", "exclusiveMinimum": 0, "maximum": 100,
    }


def test_targetless_selector_rejects_rfe():
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig(method="rfe", top_k=2)


def test_feature_explorer_preview_never_offers_rfe():
    source = inspect.getsource(feature_explorer)
    assert "'rfe'" not in source
    assert '"rfe"' not in source


@pytest.mark.parametrize("method,overrides", [
    ("variance_filter", {"threshold": 0.0}),
    ("correlation_filter", {"threshold": 0.95}),
    ("mutual_information", {"top_k": 2}),
    ("univariate_test", {"top_k": 2}),
    ("chi2", {"top_k": 2}),
    ("extra_trees", {"top_k": 2}),
    ("l1_model", {"top_k": 2}),
])
def test_previous_selection_methods_still_fit(method, overrides):
    matrix, labels = l1_tests._l1_dataset(rows=100, classes=2)
    if method == "chi2":
        matrix = np.abs(matrix)
    selector = TrainingFeatureSelector(method=method, task_type="classification", **overrides)
    selector.fit(matrix, labels)
    assert selector.support_.sum() >= 1


# ---------------------------------------------------------------------------
# F. Trainer integration, CV folds, and telemetry isolation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", ["classification", "regression"])
def test_trainer_records_rfe_telemetry_for_every_fold_and_the_final_fit(monkeypatch, task):
    frame, target = l1_tests._l1_frame(rows=80, task=task)
    result = _trainer_rfe_run(monkeypatch, frame, target, task, {"step": 1})
    selection = result["feature_selection"]
    assert selection["method"] == "rfe"
    assert selection["configuration"]["step"] == 1.0
    assert selection["configuration"]["rfe_max_cycles"] == feature_selection.RFE_MAX_ELIMINATION_CYCLES
    folds = selection["cross_validation_folds"]
    assert len(folds) >= 2
    for fold in folds:
        record = fold["rfe_telemetry"]
        assert record["fit_scope"] == "cross_validation_fold"
        assert record["fold"] == fold["fold"]
        assert record["converged"] is True
        assert record["convergence_warnings"] == 0
        assert record["elimination_cycles"] == record["expected_cycles"]
        assert record["estimator_fits"] == record["elimination_cycles"] + record["convergence_retries"]
        assert record["fit_count"] == record["estimator_fits"]
        assert record["retry_count"] == record["convergence_retries"] == 0
        assert record["convergence_warning"] is False
        assert record["max_iter_budget_used"] == 1000
        assert len(record["observed_n_iter_by_fit"]) == record["fit_count"]
        if task == "classification":
            assert isinstance(record["observed_n_iter"], int)
            assert all(isinstance(value, int) for value in record["observed_n_iter_by_fit"])
        else:
            assert record["observed_n_iter"] is None
            assert all(value is None for value in record["observed_n_iter_by_fit"])
        assert record["step_features"] == 1
        assert record["library_version"] == sklearn.__version__
    final_record = selection["rfe_telemetry"]
    assert final_record["fit_scope"] == "final_fit"
    assert final_record["converged"] is True
    assert final_record["fit_count"] > 0
    assert final_record["max_iter_budget_used"] == 1000
    expected_label = "LogisticRegression" if task == "classification" else "Ridge"
    assert expected_label in final_record["internal_estimator"]


def test_trainer_rfe_retry_is_isolated_to_a_single_fold(monkeypatch):
    frame, target = l1_tests._l1_frame(rows=80)
    _patch_rfe_convergence(monkeypatch, [True, False] + [False] * 200)
    result = _trainer_rfe_run(monkeypatch, frame, target, "classification", {"step": 1})
    selection = result["feature_selection"]
    folds = selection["cross_validation_folds"]
    retried = [fold for fold in folds if fold["rfe_telemetry"]["convergence_retries"] == 1]
    assert len(retried) == 1
    record = retried[0]["rfe_telemetry"]
    assert record["convergence_warnings"] == 1
    assert record["convergence_warning"] is True
    assert record["retry_count"] == 1
    assert record["fit_count"] == record["estimator_fits"]
    assert record["max_iter_budget_used"] == 4000
    assert record["max_iterations_used"] == 4000
    assert record["estimator_fits"] == record["elimination_cycles"] + 1
    assert all(
        fold["rfe_telemetry"]["convergence_retries"] == 0
        for fold in folds
        if fold is not retried[0]
    )
    assert selection["rfe_telemetry"]["convergence_retries"] == 0


def test_trainer_rfe_fold_failure_aborts_training(monkeypatch):
    frame, target = l1_tests._l1_frame(rows=80)
    _patch_rfe_convergence(monkeypatch, [True, True] + [False] * 200)
    with pytest.raises(FeatureSelectionError, match="even after retrying"):
        _trainer_rfe_run(monkeypatch, frame, target, "classification", {"step": 1})


def test_trainer_rfe_is_deterministic_and_does_not_mix_trainings(monkeypatch):
    frame, target = l1_tests._l1_frame(rows=80)
    first = _trainer_rfe_run(monkeypatch, frame, target, "classification", {"step": 1})
    second = _trainer_rfe_run(monkeypatch, frame, target, "classification", {"step": 1})
    assert first["feature_selection"]["rfe_telemetry"]["elimination_cycles"] == \
        second["feature_selection"]["rfe_telemetry"]["elimination_cycles"]
    first_signatures = [
        fold["selected_feature_signature"]
        for fold in first["feature_selection"]["cross_validation_folds"]
    ]
    second_signatures = [
        fold["selected_feature_signature"]
        for fold in second["feature_selection"]["cross_validation_folds"]
    ]
    assert first_signatures == second_signatures
    for record in second["feature_selection"]["cross_validation_folds"]:
        assert record["rfe_telemetry"]["convergence_retries"] == 0
