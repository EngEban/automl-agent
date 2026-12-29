"""Phase-3 repair regressions: CR5-CR38 (core/ML tabular training)."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from app.config.settings import settings
from app.core import data_loader, eda as eda_core, trainer
from app.core.data_profiler import date_parse_rate, profile_dataset
from app.core.feature_explorer import _aggregate_scores, explore_features
from app.core.feature_selection import (
    TrainingFeatureSelector,
    _moments,
    _normalized_variance,
)
from app.core.feature_selection_benchmark import _safe_error
from app.core.memory import DenseConversionLimitError, SparseToDenseGuard
from app.core.model_catalog import (
    _build_estimator_type_index,
    effective_estimator_parameters,
    get_estimator_spec,
    get_estimator_spec_for_instance,
    validate_estimator_parameters,
)
from app.core.model_feature_schema import make_stored_feature_schema
from app.core.model_selector import get_candidate_models, infer_task_type
from app.core.portable_notebook import PortableNotebookError, build_portable_notebook
from app.core.preprocessing import (
    IntelligentPreprocessor,
    build_preprocessor,
    prepare_xy_for_training,
    prepare_xy_with_target_encoder,
)
from app.core.split_strategy import cv_splitter, holdout_indices, validate_group_cv_folds
from app.services.anomaly_evaluation import evaluate_external_anomaly_labels
from app.services.clustering_evaluation import evaluate_clustering
from app.services.feature_selection_resolution import resolve_feature_selection
from app.services.notebook_export import _model_record


def _classification_frame(rows=80):
    rng = np.random.default_rng(7)
    signal = rng.normal(size=rows)
    X = pd.DataFrame({
        "signal": signal,
        "noise": rng.normal(size=rows),
        "cat": np.where(np.arange(rows) % 3 == 0, "a", "b"),
    })
    y = pd.Series((signal > 0).astype(int), name="target")
    return X, y


# CR5 ---------------------------------------------------------------------
def _portable_recorded(**overrides):
    recorded = {
        "task_type": "classification",
        "target_column": "y",
        "feature_columns": ["a", "b"],
        "preprocessing_config": {"scaling": "automatic"},
        "feature_selection_config": {"method": "sfs", "top_k": 1},
        "feature_selection": {"enabled": True, "method": "sfs"},
        "model": _model_record("ComplementNB", "classification", {}),
        "split": {"test_size": 0.25, "random_state": 42, "test_rows": 20},
        "seed": 42,
    }
    recorded.update(overrides)
    return recorded


def test_cr5_portable_notebook_is_honestly_approximate():
    notebook = build_portable_notebook(
        environment="download", run_id="r", dataset_filename="d.csv",
        recorded=_portable_recorded(),
    )
    text = json.dumps(notebook)
    assert "approximate retraining" in text.lower()
    assert "known differences" in text.lower()
    assert "reproduces the recorded training run" not in text
    assert "ComplementNB" in text and "MinMaxScaler" in text


def test_cr5_portable_notebook_refuses_group_time():
    recorded = _portable_recorded(
        split={"test_size": 0.25, "random_state": 42, "method": "group_holdout"}
    )
    with pytest.raises(PortableNotebookError, match="group/time"):
        build_portable_notebook(
            environment="colab", run_id="r", dataset_filename="d.csv",
            recorded=recorded,
        )


# CR6 / CR11 / CR14 / CR25 / CR36 ----------------------------------------
def test_cr6_identifier_dropped_by_default_and_kept_on_request():
    rows = 80
    X = pd.DataFrame({
        "user_id": np.arange(rows),
        "signal": np.random.default_rng(1).normal(size=rows),
    })
    preprocessor, _ = build_preprocessor(X)
    preprocessor.fit(X)
    assert "user_id" in preprocessor.removed_identifier_columns_
    assert "user_id" not in preprocessor.kept_columns_
    assert any(
        op["type"] == "drop_identifier_features"
        for op in preprocessor.operations_
    )
    kept, _ = build_preprocessor(X, {"keep_identifier_columns": True})
    kept.fit(X)
    assert "user_id" in kept.kept_columns_


def test_cr11_duplicate_removal_is_recorded_and_optional():
    frame = pd.DataFrame({"a": [1, 1, 2, 3], "target": [0, 0, 1, 0]})
    _X, _y, operations = prepare_xy_for_training(frame, "target")
    dedup = next(op for op in operations if op["type"] == "drop_duplicates")
    assert dedup["rows_before"] == 4 and dedup["rows_after"] == 3
    assert "deduplicated population" in dedup["warning"]
    X2, _y2, ops2 = prepare_xy_for_training(
        frame, "target", drop_duplicate_rows=False
    )
    assert len(X2) == 4
    assert any(op["type"] == "duplicate_rows_retained" for op in ops2)


def test_cr14_date_parse_rate_is_surfaced():
    values = pd.Series(
        ["2024-01-01"] * 13 + ["not-a-date"] * 7, name="event_date"
    )
    assert date_parse_rate(values) == pytest.approx(0.65)
    frame = pd.DataFrame({"event_date": values, "x": range(20)})
    profile = profile_dataset(frame)
    column = next(c for c in profile.columns if c.name == "event_date")
    assert any("65%" in issue for issue in column.potential_issues)
    preprocessor = IntelligentPreprocessor(["event_date", "x"])
    preprocessor.fit(frame)
    date_op = next(
        op for op in preprocessor.operations_
        if op["type"] == "date_feature_extraction"
    )
    assert date_op["parse_rates"]["event_date"] == pytest.approx(0.65)
    assert date_op["warning"]


def test_cr25_dense_preflight_before_allocation():
    X = pd.DataFrame(np.random.default_rng(2).normal(size=(200, 50)),
                     columns=[f"f{i}" for i in range(50)])
    preprocessor = IntelligentPreprocessor(list(X.columns), dense_limit_mb=0.001)
    with pytest.raises(ValueError, match="dense matrix"):
        preprocessor.fit(X)
    guard = SparseToDenseGuard(max_memory_mb=0.001)
    with pytest.raises(DenseConversionLimitError):
        guard.fit(np.zeros((200, 50)))


def test_cr36_legacy_prepare_xy_warns_and_dead_code_gone():
    frame = pd.DataFrame({"a": [1, 2, 3], "target": ["x", "y", "x"]})
    with pytest.warns(DeprecationWarning, match="leak"):
        prepare_xy_with_target_encoder(frame, "target")
    import app.core.code_generator as code_generator

    assert not hasattr(code_generator, "_model_code")


# CR12 / CR13 / CR15 / CR26 ----------------------------------------------
def test_cr12_sampling_warning_in_metadata(monkeypatch):
    monkeypatch.setattr(settings, "MAX_ROWS_SAMPLE", 5)
    csv = "a,target\n" + "\n".join(f"{i},{i % 2}" for i in range(30))
    frame = data_loader.load_from_bytes(csv.encode(), "data.csv")
    metadata = frame.attrs["loading_metadata"]
    assert metadata["sampling_applied"] is True
    assert "rare classes" in metadata["sampling_warning"]


def test_cr13_object_cleanup_preserves_legitimate_strings():
    frame = pd.DataFrame({
        "value": pd.Series([None, "nan", "None", True, " x ", ""], dtype=object),
        "n": range(6),
    })
    cleaned = data_loader._post_process(frame, source="test")
    assert cleaned["value"].tolist() == [None, "nan", "None", True, "x", None]


def test_cr15_task_inference_structure_before_name():
    binary_float = pd.Series([0.0, 1.0] * 20, name="rate")
    result = infer_task_type(binary_float, target_name="rate")
    assert result["task_type"] == "classification"
    grade = pd.Series(np.linspace(0, 100, 60), name="grade")
    assert infer_task_type(grade, target_name="grade")["task_type"] == "regression"


def test_cr26_pinned_ipv6_url_and_userinfo_rejection(monkeypatch):
    from urllib.parse import urlparse

    parsed = urlparse("https://example.com:8443/data.csv?x=1")
    pinned = data_loader._pinned_url(parsed, "2001:db8::1", 8443, 443)
    assert pinned == "https://[2001:db8::1]:8443/data.csv?x=1"
    monkeypatch.setattr(
        data_loader, "_validate_remote_url", lambda url: "203.0.113.5"
    )
    with pytest.raises(data_loader.DataLoadError, match="embedded credentials"):
        data_loader.download_url_to_temp(
            "https://user:pass@example.com/data.csv", object()
        )


# CR7 / CR8 / CR9 / CR10 / CR27 / CR29 / CR30 / CR34 / CR35 ---------------
def test_cr7_tuning_never_worse_than_default():
    X, y = _classification_frame(120)
    preprocessor, _ = build_preprocessor(X)
    common = dict(
        task_type="classification",
        model_selection=["LogisticRegression"],
        cv_folds=3,
    )
    untuned = trainer.train_and_evaluate(
        X, y, preprocessor, tuning_enabled=False, **common
    )
    preprocessor2, _ = build_preprocessor(X)
    tuned = trainer.train_and_evaluate(
        X, y, preprocessor2, tuning_enabled=True, tuning_trials=3, **common
    )
    assert tuned["best_score"] >= untuned["best_score"] - 1e-9


def test_cr8_cv_aggregation_is_size_weighted(monkeypatch):
    X = pd.DataFrame({"a": np.arange(100, dtype=float)})
    y = pd.Series(np.arange(100) % 2)

    class Splitter:
        n_splits = 2

        def split(self, X_, y_, groups=None):
            yield np.arange(10, 100), np.arange(0, 90)
            yield np.arange(0, 90), np.arange(90, 100)

    calls = iter([0.0, 1.0])
    monkeypatch.setattr(
        trainer, "_calculate_metrics",
        lambda y_true, pred, task, **_kw: {"Accuracy": next(calls)},
    )
    metrics = trainer._cross_validation_metrics(
        "passthrough", DummyClassifier(strategy="most_frequent"),
        X, y, "classification", Splitter(),
    )
    assert metrics["Accuracy"] == pytest.approx(0.1)


def test_cr9_chi2_with_automatic_scaling_and_logistic_regression():
    X, y = _classification_frame(90)
    X["signal"] = X["signal"] - 5  # negative raw values
    preprocessor, _ = build_preprocessor(X, {"scaling": "automatic"})
    result = trainer.train_and_evaluate(
        X, y, preprocessor, task_type="classification",
        model_selection=["LogisticRegression"],
        feature_selection_config={"method": "chi2", "top_k": 2, "min_features": 1},
        tuning_enabled=False, cv_folds=3,
    )
    assert result["best_model_name"] == "LogisticRegression"


def test_cr10_production_refit_policy_is_uniform():
    X, y = _classification_frame(90)
    for config in (None, {"method": "variance_filter", "threshold": 0.0}):
        preprocessor, _ = build_preprocessor(X)
        result = trainer.train_and_evaluate(
            X, y, preprocessor, task_type="classification",
            model_selection=["LogisticRegression"],
            feature_selection_config=config,
            tuning_enabled=False, cv_folds=3,
        )
        assert result["production_fit"]["policy"] == "refit_on_all_rows_after_evaluation"
        assert result["production_fit"]["fit_rows"] == len(X)
        assert result["evaluation"]["production_fit"]["fit_rows"] == len(X)


def test_cr27_balanced_multiclass_does_not_enable_class_weights():
    candidates = [("lr", LogisticRegression())]
    y_balanced = pd.Series(np.repeat(np.arange(10), 20))
    _out, decision = trainer._apply_training_class_weights(
        [(name, LogisticRegression()) for name, _ in candidates],
        y_balanced, "classification",
    )
    assert decision is None
    y_imbalanced = pd.Series([0] * 95 + [1] * 5)
    _out, decision = trainer._apply_training_class_weights(
        [("lr", LogisticRegression())], y_imbalanced, "classification"
    )
    assert decision is not None


def test_cr29_probability_metric_notes():
    notes = trainer._probability_metric_notes(
        pd.Series([0, 0, 0]), np.array([[0.9, 0.1]] * 3), [0, 1]
    )
    assert notes["positive_label"] == 1
    assert "ROC_AUC" in notes["unavailable"]
    assert "both classes" in notes["unavailable"]["ROC_AUC"]


def test_cr30_safe_errors_do_not_leak_values():
    secret = "sensitive-test-value"
    message = trainer._safe_candidate_error(ValueError(f"bad value {secret}"))
    assert secret not in message
    _code, bench_message = _safe_error(ValueError(f"bad value {secret}"))
    assert secret not in bench_message


def test_cr34_cr35_charts_labels_sampling_and_global_state(monkeypatch):
    import matplotlib
    import matplotlib.pyplot as plt

    captured = {}
    real_display = trainer.ConfusionMatrixDisplay

    def fake_display(confusion_matrix, display_labels=None):
        captured["labels"] = display_labels
        return real_display(confusion_matrix=confusion_matrix,
                            display_labels=display_labels)

    monkeypatch.setattr(trainer, "ConfusionMatrixDisplay", fake_display)
    before = matplotlib.rcParams["figure.facecolor"]
    trainer._plot_confusion_matrix(
        pd.Series(["cat", "dog", "cat"]), pd.Series(["cat", "cat", "dog"])
    )
    assert captured["labels"] == ["cat", "dog"]
    assert matplotlib.rcParams["figure.facecolor"] == before
    y_true = np.arange(5000, dtype=float)
    chart1, chart2 = trainer._plot_regression_eval(y_true, y_true + 1)
    assert chart1 and chart2
    assert trainer.MAX_CHART_POINTS == 2000
    plt.close("all")


# CR17 / CR18 / CR19 / CR20 / CR23 / CR28 / CR37 ---------------------------
def test_cr18_top_k_bounded_by_rows():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(40, 200)),
                     columns=[f"f{i}" for i in range(200)])
    y = pd.Series([0] * 36 + [1] * 4)
    resolved = resolve_feature_selection(
        {}, X_train_raw=X, y_train=y, task_type="classification",
        settings=settings,
    )
    assert resolved.config is not None
    assert resolved.config.top_k <= 20
    assert resolved.policy_inputs["top_k_row_cap"] == 20


def test_cr19_scale_free_ranking_and_cr20_stable_moments():
    means, variances = _moments(np.array([[1e9], [1e9 + 1], [1e9 + 2],
                                          [1e9 + 3], [1e9 + 4]]))
    assert variances[0] == pytest.approx(2.0)
    sparse_means, sparse_vars = _moments(
        sparse.csr_matrix(np.array([[1e9], [1e9 + 1], [1e9 + 2],
                                    [1e9 + 3], [1e9 + 4]]))
    )
    assert sparse_vars[0] == pytest.approx(2.0)
    signal = np.linspace(-2, 2, 60)
    X = np.column_stack([signal, signal * 1000, np.random.default_rng(4).normal(size=60)])
    y = (signal > 0).astype(int)
    selector = TrainingFeatureSelector(
        method="variance_filter", task_type="classification", top_k=1
    ).fit(X, y)
    assert selector.scores_[0] == pytest.approx(selector.scores_[1], rel=1e-6)
    corr = TrainingFeatureSelector(
        method="correlation_filter", task_type="classification",
        threshold=0.95, top_k=2,
    ).fit(X, y)
    assert corr.score_kind_ == "abs_target_correlation"
    assert _normalized_variance(np.array([1.0]), np.array([1.0]))[0] == 0.5


def test_cr23_explorer_attribution_uses_fitted_metadata():
    scores = _aggregate_scores(
        np.array([1.0, 3.0, 10.0]),
        ["age_group", "age_group", "age"],
        ["age", "age_group"],
    )
    assert scores == {"age": 10.0, "age_group": 2.0}  # mean, not max
    rows = 90
    frame = pd.DataFrame({
        "age": np.random.default_rng(5).normal(size=rows),
        "age_group": np.where(np.arange(rows) % 2, "x_y", "z"),
        "target": np.arange(rows) % 2,
    })
    result = explore_features(frame, target_column="target",
                              task_type="classification", max_features=2)
    comparison = result["selection_comparison"]
    assert comparison["status"] == "success"
    ranked = {
        method["name"]: [item["feature"] for item in method["ranking"]]
        for method in comparison["methods"] if method["status"] == "success"
    }
    assert any("age_group" in features for features in ranked.values())


def test_cr28_sfs_accepts_balanced_accuracy():
    X, y = _classification_frame(60)
    preprocessor, _ = build_preprocessor(X)
    selector = TrainingFeatureSelector(
        method="sfs", task_type="classification", top_k=1,
        sfs_preprocessor=preprocessor, sfs_cv_folds=3,
        sfs_scoring="Balanced_Accuracy",
    )
    selector.fit(X, y)
    assert selector.sfs_scoring_ == "Balanced_Accuracy"
    assert selector.n_features_selected_ == 1


def test_cr37_sfs_date_schema_from_final_preprocessor():
    class FakePreprocessor:
        date_columns_ = ["event_date"]

    class FakeSelector:
        final_preprocessor_ = FakePreprocessor()

    pipeline = type("P", (), {"named_steps": {
        "prep": "passthrough", "feature_selection": FakeSelector(),
    }})()
    schema = make_stored_feature_schema(
        {"event_date": "object", "x": "float64"}, pipeline
    )
    metadata = schema["__melyron_feature_metadata__"]
    assert metadata["event_date"]["logical_type"] == "date_like"


def test_cr17_benchmark_warning_and_count_unit():
    # The creation-time warning is part of the resolved benchmark config;
    # verify the engine counts SFS selections in transformed units.
    from app.core.feature_selection_benchmark import (
        BenchmarkCandidateSpec,
        run_benchmark,
    )

    X, y = _classification_frame(60)
    preprocessor, _ = build_preprocessor(X)
    outcomes = run_benchmark(
        X_train=X, y_train=y, preprocessor=preprocessor,
        model=LogisticRegression(max_iter=1000),
        task_type="classification", cv_folds=2, cv_scoring="Accuracy",
        random_state=42,
        candidates=[
            BenchmarkCandidateSpec(position=0, method="baseline", configuration=None),
            BenchmarkCandidateSpec(
                position=1, method="sfs",
                configuration={"method": "sfs", "top_k": 2, "min_features": 1},
            ),
        ],
    )
    sfs = next(o for o in outcomes if o.method == "sfs")
    assert sfs.status == "completed"
    assert sfs.selected_feature_count_mean >= 2


# CR16 / CR21 / CR22 / CR24 / CR31 / CR32 / CR33 / CR38 --------------------
def test_cr16_knn_default_k_and_width_guard():
    candidates = get_candidate_models(
        "classification", n_samples=100,
        requested_models=["KNeighborsClassifier"],
    )
    assert candidates[0][1].n_neighbors == 5
    with pytest.raises(ValueError, match="scale with both dimensions"):
        get_candidate_models(
            "classification", n_samples=50_000, n_features=1_000,
            requested_models=["RandomForest"],
        )


def test_cr21_time_boundary_and_group_cv_class_check():
    frame = pd.DataFrame({"t": [1] * 40 + [2] * 40 + [3] * 20})
    y = pd.Series(np.arange(100) % 2)
    train_idx, test_idx, _meta = holdout_indices(
        frame, y, strategy="time", split_column="t",
        task_type="classification", test_size=0.3, random_state=42,
    )
    assert frame["t"].iloc[train_idx].max() < frame["t"].iloc[test_idx].min()
    splitter = cv_splitter(
        strategy="group", n_train=60, n_groups=6, requested_folds=3,
        task_type="classification", random_state=42,
    )
    assert type(splitter).__name__ == "StratifiedGroupKFold"
    groups = pd.Series(np.repeat(np.arange(6), 10))
    y_grouped = pd.Series([0] * 50 + [1] * 10)  # class 1 only in last group
    with pytest.raises(ValueError, match="leaves a class out"):
        validate_group_cv_folds(y_grouped, groups, splitter)


def test_cr22_eda_bounded_and_isolated():
    rng = np.random.default_rng(6)
    frame = pd.DataFrame(
        rng.normal(size=(60, 60)), columns=[f"f{i}" for i in range(60)]
    )
    frame["constant"] = 1.0
    frame.loc[0, "f0"] = np.nan
    result = eda_core.run_eda(frame)
    assert result["figures"]
    assert result["summary"]["correlation_columns_omitted"] > 0
    assert isinstance(result["summary"]["figure_errors"], dict)
    stats = result["summary"]["numeric_stats"]
    assert all(
        value is None or np.isfinite(value)
        for column in stats.values() for value in column.values()
    )


def test_cr24_clustering_stratified_sample_and_noise_metrics():
    rng = np.random.default_rng(8)
    matrix = rng.normal(size=(3000, 3))
    labels = np.array([0] * 2900 + [1] * 97 + [2] * 3)
    result = evaluate_clustering(
        "clustering.kmeans", matrix, labels, max_metric_rows=200
    )
    assert result["metric_sample_rows"] <= 200
    noise_labels = np.array([0] * 400 + [1] * 400 + [-1] * 1200)
    noise_matrix = rng.normal(size=(2000, 3))
    noise_result = evaluate_clustering(
        "clustering.dbscan", noise_matrix, noise_labels
    )
    assert noise_result["noise_ratio"] == pytest.approx(0.6)
    assert "metrics_including_noise" in noise_result
    assert any("noise" in warning for warning in noise_result["warnings"])


def test_cr31_single_seed_source(monkeypatch):
    monkeypatch.setattr(settings, "RANDOM_STATE", 7)
    record = _model_record("RandomForest", "classification", {})
    assert record["params"]["random_state"] == 7
    spec = get_estimator_spec("clustering.kmeans", task_type="clustering")
    assert effective_estimator_parameters(spec)["random_state"] == 7
    from app.core.feature_explorer import _seed

    assert _seed() == 7


def test_cr32_spec_index_key_and_cr33_nan_parameter():
    spec = get_estimator_spec("classification.logistic_regression",
                              task_type="classification")
    with pytest.raises(ValueError, match="Duplicate estimator catalog key"):
        _build_estimator_type_index([spec, spec])
    found = get_estimator_spec_for_instance(LogisticRegression())
    assert found is not None and found.estimator_class == "LogisticRegression"
    dbscan = get_estimator_spec("clustering.dbscan", task_type="clustering")
    with pytest.raises(ValueError, match="must be finite"):
        validate_estimator_parameters(dbscan, {"eps": float("nan")})


def test_cr38_anomaly_external_is_labeled_in_sample():
    result = evaluate_external_anomaly_labels(
        [0, 0, 1, 1], [1, 1, -1, -1], [0.1, 0.2, 0.9, 0.8],
        anomaly_label_value=1,
    )
    assert result["status"] == "completed"
    assert "in-sample" in result["display_label"]
    assert any("not an independent" in w for w in result["warnings"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert result["data_scope"] == "in_sample_fitted_rows"
