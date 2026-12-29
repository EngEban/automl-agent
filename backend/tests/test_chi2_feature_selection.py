"""Chi-square selector: engine behavior, contracts, and fold-safe integration."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from app.agents.pipeline_agent import agent as pipeline_agent
from app.agents.pipeline_agent import tools as agent_tools
from app.agents.pipeline_agent.planning import RequestPlan
from app.core import feature_explorer, feature_selection, trainer
from app.core.feature_selection import FeatureSelectionError, TrainingFeatureSelector
from app.core.preprocessing import IntelligentPreprocessor, build_preprocessor
from app.schemas.chat import ChatRequest
from app.schemas.feature_selection import FeatureSelectionConfig
from tests import test_feature_exploration as exploration_tests
from tests import test_training_feature_selection as selector_tests


CHI2_CONFIG = {"method": "chi2", "top_k": 3, "min_features": 1}


def _nonneg_dataset(rows: int = 60, classes: int = 2, *, string_labels: bool = False):
    rng = np.random.default_rng(2026)
    ids = np.arange(rows)
    signal = ids.astype(float) + rng.uniform(0.5, 1.5, rows)
    X = pd.DataFrame({
        "row_id": ids,
        "signal": signal,
        "noise": rng.uniform(0.0, 1.0, rows),
        "spread": rng.uniform(0.0, 5.0, rows),
        "category": np.where(ids % 3 == 0, "north", np.where(ids % 3 == 1, "south", "west")),
    })
    labels = ids % classes
    if string_labels:
        labels = np.where(labels == 0, "no", "yes")
    return X, pd.Series(labels, name="target")


def _selector(**overrides) -> TrainingFeatureSelector:
    params = {"method": "chi2", "task_type": "classification", "top_k": 3}
    params.update(overrides)
    return TrainingFeatureSelector(**params)


class _NoDenseCsrMatrix(csr_matrix):
    def toarray(self, *args, **kwargs):
        raise AssertionError("chi2 scoring densified the sparse training matrix.")


def test_chi2_selects_informative_features_binary_classification():
    X, y = _nonneg_dataset()
    matrix = np.asarray(X[["signal", "noise", "spread"]], dtype=float)
    selector = _selector(top_k=2).fit(matrix, np.asarray(y))
    assert selector.n_features_selected_ == 2
    assert selector.scores_[0] > selector.scores_[1]
    assert 0 in selector.get_support(indices=True).tolist()
    assert 1 not in selector.get_support(indices=True).tolist()


def test_chi2_supports_multiclass_and_string_labels():
    X, y = _nonneg_dataset(classes=3)
    matrix = np.asarray(X[["signal", "noise", "spread"]], dtype=float)
    selector = _selector().fit(matrix, np.asarray(y))
    assert selector.n_features_selected_ >= 1

    _, string_y = _nonneg_dataset(string_labels=True)
    string_selector = _selector().fit(matrix, np.asarray(string_y))
    assert string_selector.n_features_selected_ >= 1


def test_chi2_accepts_nonnegative_sparse_without_densifying():
    rng = np.random.default_rng(7)
    dense = rng.uniform(0.0, 5.0, size=(120, 40))
    dense[dense < 0.9] = 0.0
    selector = _selector(top_k=5).fit(csr_matrix(dense), rng.integers(0, 2, 120))
    assert selector.n_features_selected_ == 5


def test_chi2_large_sparse_matrix_is_never_converted_to_dense():
    rng = np.random.default_rng(11)
    dense = rng.uniform(0.0, 9.0, size=(1200, 300))
    dense[dense < 8.0] = 0.0
    sparse_x = _NoDenseCsrMatrix(dense)
    selector = _selector(top_k=10).fit(sparse_x, rng.integers(0, 2, 1200))
    assert selector.n_features_selected_ == 10


def test_chi2_rejects_negative_dense_values_with_bounded_error():
    rng = np.random.default_rng(3)
    matrix = rng.uniform(0.0, 5.0, size=(60, 6))
    matrix[10, 2] = -0.5
    with pytest.raises(FeatureSelectionError, match="non-negative"):
        _selector().fit(matrix, rng.integers(0, 2, 60))


def test_chi2_rejects_negative_sparse_values_without_densifying():
    rng = np.random.default_rng(3)
    dense = rng.uniform(0.0, 5.0, size=(60, 6))
    dense[dense < 1.0] = 0.0
    dense[5, 1] = -2.0
    sparse_x = _NoDenseCsrMatrix(dense)
    with pytest.raises(FeatureSelectionError, match="non-negative"):
        _selector().fit(sparse_x, rng.integers(0, 2, 60))


def test_chi2_rejects_nonfinite_values_dense_and_sparse():
    rng = np.random.default_rng(5)
    dense = rng.uniform(0.0, 5.0, size=(40, 5))
    dense_nan = dense.copy()
    dense_nan[3, 1] = np.nan
    with pytest.raises(FeatureSelectionError, match="non-finite"):
        _selector().fit(dense_nan, rng.integers(0, 2, 40))

    dense_inf = dense.copy()
    dense_inf[7, 0] = np.inf
    with pytest.raises(FeatureSelectionError, match="non-finite"):
        _selector().fit(_NoDenseCsrMatrix(dense_inf), rng.integers(0, 2, 40))


def test_chi2_all_zero_matrix_reports_constant_features():
    zeros = np.zeros((30, 4))
    with pytest.raises(FeatureSelectionError, match="constant"):
        _selector().fit(zeros, np.zeros(30, dtype=int))

    with pytest.raises(FeatureSelectionError, match="constant"):
        _selector().fit(_NoDenseCsrMatrix((30, 4)), np.zeros(30, dtype=int))


def test_chi2_rejects_regression_targets():
    X, _ = _nonneg_dataset()
    matrix = np.asarray(X[["signal", "noise", "spread"]], dtype=float)
    with pytest.raises(FeatureSelectionError, match="classification targets only"):
        _selector(task_type="regression").fit(matrix, np.linspace(0.0, 1.0, len(matrix)))


def test_chi2_top_k_boundaries_and_tie_breaking_are_stable():
    rng = np.random.default_rng(9)
    base = rng.uniform(0.0, 5.0, size=(50, 1))
    matrix = np.hstack([base, base, rng.uniform(0.0, 5.0, size=(50, 2))])
    y = rng.integers(0, 2, 50)

    tie = _selector(top_k=1).fit(matrix, y)
    assert tie.get_support(indices=True).tolist() == [0]

    above = _selector(top_k=99).fit(matrix, y)
    assert above.n_features_selected_ == 4

    exact = _selector(top_k=4, min_features=4).fit(matrix, y)
    assert exact.n_features_selected_ == 4

    with pytest.raises(FeatureSelectionError, match="below min_features"):
        _selector(top_k=1, min_features=2).fit(matrix, y)


def test_chi2_is_deterministic_across_repeated_fits():
    X, y = _nonneg_dataset()
    matrix = np.asarray(X[["signal", "noise", "spread"]], dtype=float)
    first = _selector().fit(matrix, np.asarray(y))
    second = _selector().fit(matrix, np.asarray(y))
    assert np.array_equal(first.scores_, second.scores_)
    assert np.array_equal(first.get_support(), second.get_support())
    assert first.selected_indices_.tolist() == second.selected_indices_.tolist()


def test_chi2_support_and_feature_names_cover_selected_columns_only():
    X, y = _nonneg_dataset()
    frame = X[["signal", "noise", "spread"]]
    selector = _selector(top_k=2).fit(np.asarray(frame, dtype=float), np.asarray(y))
    selector.feature_names_in_ = np.asarray(frame.columns, dtype=object)
    names = selector.get_feature_names_out()
    assert names.tolist() == np.asarray(frame.columns, dtype=object)[selector.get_support()].tolist()
    assert selector.excluded_reasons_
    assert all("chi2" in reason or "Ranked below" in reason for reason in selector.excluded_reasons_.values())

    unnamed = _selector(top_k=2).fit(np.asarray(frame, dtype=float), np.asarray(y))
    with pytest.raises(FeatureSelectionError, match="not available"):
        unnamed.get_feature_names_out()


def test_chi2_enforces_the_300_transformed_feature_cap():
    rng = np.random.default_rng(13)
    matrix = rng.uniform(0.0, 5.0, size=(40, feature_selection.MAX_SCORED_FEATURES + 1))
    with pytest.raises(FeatureSelectionError, match="limited to 300"):
        _selector().fit(matrix, rng.integers(0, 2, 40))


def test_chi2_schema_requires_top_k_and_rejects_other_parameters():
    with pytest.raises(ValueError, match="requires top_k"):
        FeatureSelectionConfig.model_validate({"method": "chi2"})
    with pytest.raises(ValueError, match="top_k and min_features only"):
        FeatureSelectionConfig.model_validate({"method": "chi2", "top_k": 3, "threshold": 0.1})
    with pytest.raises(ValueError, match="top_k and min_features only"):
        FeatureSelectionConfig.model_validate({"method": "chi2", "top_k": 3, "n_estimators": 50})
    with pytest.raises(ValueError):
        FeatureSelectionConfig.model_validate({"method": "chi2", "top_k": 0})
    with pytest.raises(ValueError):
        FeatureSelectionConfig.model_validate({"method": "chi2", "top_k": 301})
    with pytest.raises(ValueError):
        FeatureSelectionConfig.model_validate({"method": "chi2", "top_k": 2, "min_features": 3})

    parsed = FeatureSelectionConfig.model_validate({"method": "chi2", "top_k": 3})
    assert parsed.model_dump(exclude_none=True) == {"method": "chi2", "top_k": 3, "min_features": 1}
    assert feature_selection.selector_config_dict({"method": "chi2", "top_k": 3}) == {
        "method": "chi2", "top_k": 3, "min_features": 1,
    }
    assert "chi2" in agent_tools._FEATURE_SELECTION_SCHEMA["properties"]["method"]["enum"]


def test_chi2_respects_simple_and_advanced_mode_contracts():
    with pytest.raises(ValueError):
        ChatRequest(
            mode="simple",
            message="Train models",
            analysis_options={"feature_selection": CHI2_CONFIG},
        )

    request = ChatRequest(
        mode="advanced",
        message="Train with chi-square selection",
        analysis_options={"feature_selection": CHI2_CONFIG},
    )
    saved = request.analysis_options.model_dump(exclude_none=True)
    assert saved["feature_selection"] == CHI2_CONFIG

    normalized = pipeline_agent._validate_mode_options("advanced", {"feature_selection": CHI2_CONFIG})
    with pytest.raises(ValueError):
        pipeline_agent._validate_mode_options("simple", {"feature_selection": CHI2_CONFIG})

    plan = RequestPlan(
        intent="train", mode="advanced", session_id="session-1",
        target_column="target", task_type="classification",
        allowed_tools=frozenset({"train_models"}), execution_order=("train_models",),
        missing_information=(), requires_expensive_execution=True,
    )
    trusted = pipeline_agent._apply_trusted_options("train_models", {
        "feature_selection": {"method": "extra_trees", "top_k": 3, "n_estimators": 10},
    }, normalized, plan)
    assert trusted["feature_selection"] == CHI2_CONFIG
    assert "feature_selection" not in pipeline_agent._apply_trusted_options(
        "train_models", {"feature_selection": CHI2_CONFIG}, {}, plan
    )


def test_chi2_trains_inside_a_cross_validated_pipeline():
    X, y = _nonneg_dataset()
    pipeline = Pipeline([
        ("prep", build_preprocessor(X, {"scaling": "none"})[0]),
        ("feature_selection", TrainingFeatureSelector(**CHI2_CONFIG, task_type="classification")),
        ("model", DecisionTreeClassifier(random_state=7)),
    ])
    scores = cross_val_score(pipeline, X, y, cv=3, scoring="accuracy")
    assert len(scores) == 3
    assert np.isfinite(scores).all()
    pipeline.fit(X, y)
    assert pipeline.named_steps["feature_selection"].n_features_selected_ >= 1
    assert len(pipeline.predict(X)) == len(X)


def test_chi2_full_trainer_run_keeps_fold_fits_and_reports_metadata(monkeypatch):
    X, y = _nonneg_dataset(rows=80)
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    selector_tests._quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        X,
        y,
        build_preprocessor(X, {"scaling": "none"})[0],
        "classification",
        feature_selection_config=CHI2_CONFIG,
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )

    selection = result["feature_selection"]
    assert result["best_model"].named_steps["feature_selection"].method == "chi2"
    assert selection["enabled"] is True
    assert selection["method"] == "chi2"
    assert selection["fit_partition"] == "all_rows_after_evaluation"
    assert selection["evaluation_summary"]["fit_partition"] == (
        "training_partition_excluding_holdout")
    assert selection["retained_features"] >= 1
    assert len(selection["cross_validation_folds"]) >= 2
    assert all(
        fold["fit_rows"] < selection["cross_validation_fit_rows"]
        for fold in selection["cross_validation_folds"]
    )


def test_chi2_selector_fits_exclude_holdout_until_production_refit(monkeypatch):
    X, y = _nonneg_dataset(rows=80)
    X_train, X_holdout, y_train, _ = trainer._split_data(X, y, "classification")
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
        X, y, build_preprocessor(X, {"scaling": "none"})[0], "classification",
        feature_selection_config=CHI2_CONFIG,
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )

    # CR10: CV folds + evaluation fit + final production refit on all rows.
    assert len(events["selector_fits"]) == len(result["feature_selection"]["cross_validation_folds"]) + 2
    # Every selection/evaluation fit excludes the holdout; only the final
    # post-evaluation production refit sees all rows.
    assert all(set(event["rows"]).issubset(training_ids) for event in events["selector_fits"][:-1])
    assert all(set(event["rows"]).isdisjoint(holdout_ids) for event in events["selector_fits"][:-1])
    assert set(events["selector_fits"][-1]["rows"]) == training_ids | holdout_ids
    for event in events["selector_fits"]:
        expected = tuple(y.loc[list(event["rows"])].tolist())
        assert event["target"] == expected
    assert set(events["selector_fits"][-2]["rows"]) == training_ids
    assert result["best_model"].named_steps["feature_selection"].n_samples_fit_ == len(X)


@pytest.mark.parametrize("name", sorted(selector_tests.SELECTOR_CONFIGS))
def test_existing_selector_methods_keep_working_unchanged(name):
    X, y = selector_tests._dataset()
    config = selector_tests.SELECTOR_CONFIGS[name]
    preprocessor = build_preprocessor(X)[0]
    matrix = preprocessor.fit_transform(X, y)
    selector = TrainingFeatureSelector(**config, task_type="classification")
    selector.fit(matrix, np.asarray(y))
    assert selector.n_features_selected_ >= 1
    assert len(selector.support_) == matrix.shape[1]


def test_chi2_is_not_registered_for_targetless_selection():
    selector = feature_selection.TargetlessFeatureSelector(method="chi2", threshold=0.0, top_k=3)
    rng = np.random.default_rng(17)
    with pytest.raises(FeatureSelectionError, match="Unsupported targetless"):
        selector.fit(rng.uniform(0.0, 5.0, size=(30, 4)))


def test_simple_namespace_result_shape_is_unchanged_for_chi2_summary(monkeypatch):
    X, y = _nonneg_dataset(rows=80)
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    selector_tests._quiet_training(monkeypatch)
    result = trainer.train_and_evaluate(
        X, y, build_preprocessor(X, {"scaling": "none"})[0], "classification",
        feature_selection_config=CHI2_CONFIG,
        preprocessing_config={"scaling": "none"},
        tuning_enabled=False,
    )
    summary = result["feature_selection"]
    assert summary["configuration"]["top_k"] == 3
    assert summary["configuration"]["n_estimators"] is None
    assert isinstance(result["best_model"].named_steps["feature_selection"].scores_, np.ndarray)
    assert SimpleNamespace(**{"method": summary["method"]}).method == "chi2"


def _chi2_input_matrix():
    X, y = _nonneg_dataset()
    return np.asarray(X[["signal", "noise", "spread"]], dtype=float), np.asarray(y)


def _patch_chi2_scores(monkeypatch, scores):
    values = np.asarray(scores, dtype=float)

    def fake_chi2(X, _y):
        assert values.shape[0] == X.shape[1]
        return values, np.zeros(X.shape[1])

    monkeypatch.setattr(feature_selection, "chi2", fake_chi2)


def test_chi2_excludes_nan_scores_explicitly_without_ranking_them(monkeypatch):
    matrix, y = _chi2_input_matrix()
    _patch_chi2_scores(monkeypatch, [5.0, np.nan, 1.0])
    selector = _selector(top_k=3).fit(matrix, y)
    assert selector.get_support(indices=True).tolist() == [0, 2]
    assert selector.scores_[1] == 0.0
    assert "NaN or infinite" in selector.excluded_reasons_[1]


def test_chi2_excludes_positive_infinite_scores_explicitly(monkeypatch):
    matrix, y = _chi2_input_matrix()
    _patch_chi2_scores(monkeypatch, [np.inf, 2.0, 1.0])
    selector = _selector(top_k=3).fit(matrix, y)
    assert selector.get_support(indices=True).tolist() == [1, 2]
    assert selector.scores_[0] == 0.0
    assert "NaN or infinite" in selector.excluded_reasons_[0]


def test_chi2_excludes_negative_infinite_scores_explicitly(monkeypatch):
    matrix, y = _chi2_input_matrix()
    _patch_chi2_scores(monkeypatch, [-np.inf, 2.0, 1.0])
    selector = _selector(top_k=3).fit(matrix, y)
    assert selector.get_support(indices=True).tolist() == [1, 2]
    assert "NaN or infinite" in selector.excluded_reasons_[0]


def test_chi2_invalid_scores_are_never_selected_even_with_large_top_k(monkeypatch):
    matrix, y = _chi2_input_matrix()
    _patch_chi2_scores(monkeypatch, [np.nan, 5.0, 4.0])
    selector = _selector(top_k=3).fit(matrix, y)
    assert selector.n_features_selected_ == 2
    assert not selector.support_[0]
    assert selector.get_support(indices=True).tolist() == [1, 2]


def test_chi2_rejects_folds_where_all_scores_are_non_finite(monkeypatch):
    matrix, y = _chi2_input_matrix()
    _patch_chi2_scores(monkeypatch, [np.nan, np.inf, -np.inf])
    with pytest.raises(FeatureSelectionError, match="no finite feature scores"):
        _selector().fit(matrix, y)


def test_chi2_raises_when_finite_scores_fall_below_min_features(monkeypatch):
    matrix, y = _chi2_input_matrix()
    _patch_chi2_scores(monkeypatch, [np.nan, np.nan, 3.0])
    with pytest.raises(FeatureSelectionError, match="below min_features=2"):
        _selector(top_k=3, min_features=2).fit(matrix, y)
    with pytest.raises(FeatureSelectionError, match="finite"):
        _selector(top_k=3, min_features=2).fit(matrix, y)


def test_chi2_succeeds_when_finite_scores_equal_min_features(monkeypatch):
    matrix, y = _chi2_input_matrix()
    _patch_chi2_scores(monkeypatch, [np.nan, 2.0, 1.0])
    selector = _selector(top_k=2, min_features=2).fit(matrix, y)
    assert selector.n_features_selected_ == 2
    assert selector.get_support(indices=True).tolist() == [1, 2]


def test_chi2_finite_score_ranking_stays_deterministic_with_ties(monkeypatch):
    matrix, y = _chi2_input_matrix()
    _patch_chi2_scores(monkeypatch, [2.0, 2.0, np.nan])
    first = _selector(top_k=1).fit(matrix, y)
    second = _selector(top_k=1).fit(matrix, y)
    assert first.get_support(indices=True).tolist() == [0]
    assert np.array_equal(first.scores_, second.scores_)
    assert np.array_equal(first.get_support(), second.get_support())
    assert "NaN or infinite" in first.excluded_reasons_[2]


def test_feature_explorer_preview_never_runs_chi2_and_keeps_six_methods(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("Feature Explorer preview attempted to score with chi2.")

    monkeypatch.setattr(feature_selection, "chi2", explode)
    comparison = feature_explorer.explore_features(
        exploration_tests._synthetic_frame(),
        target_column="target",
        task_type="classification",
    )["selection_comparison"]

    assert comparison["status"] == "success"
    assert len(comparison["methods"]) == 6
    assert len([row for row in comparison["methods"] if row["status"] == "success"]) == 6
    assert any(row["name"] == "L1 model coefficients" for row in comparison["methods"])
    assert not any(
        "chi" in row["name"].lower() or "chi" in row["description"].lower()
        for row in comparison["methods"]
    )
    assert any("Chi-Square" in note for note in comparison["notes"])
