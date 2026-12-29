"""P0 shadow policy and dataset fingerprint unit coverage."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier

from app.core import trainer
from app.core.preprocessing import IntelligentPreprocessor
from app.services import dataset_fingerprint as fingerprint
from app.services import feature_selection_resolution as resolution
from app.services.feature_selection_resolution import (
    POLICY_VERSION,
    build_original_feature_map,
    estimate_transformed_width,
    resolve_feature_selection,
)


def _frame(width: int, rows: int = 100) -> pd.DataFrame:
    values = np.random.default_rng(813).normal(size=(rows, width))
    return pd.DataFrame(values, columns=[f"feature_{index}" for index in range(width)])


def _settings(dense_limit_mb: float = 512, resource_limit: int = 20):
    return SimpleNamespace(
        MAX_DENSE_CONVERSION_MB=dense_limit_mb,
        MAX_MANUAL_MODEL_RESOURCE_UNITS=resource_limit,
    )


def _target(minority: int = 50, rows: int = 100) -> pd.Series:
    return pd.Series([0] * (rows - minority) + [1] * minority)


def test_fingerprint_is_deterministic_and_sensitive_to_schema_and_order():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    original = fingerprint.compute_dataset_fingerprint(frame)
    assert original.status == "available"
    assert fingerprint.compute_dataset_fingerprint(frame.copy()).sha256 == original.sha256
    assert fingerprint.compute_dataset_fingerprint(frame.assign(a=[1, 2, 4])).sha256 != original.sha256
    assert fingerprint.compute_dataset_fingerprint(frame.iloc[::-1]).sha256 != original.sha256
    assert fingerprint.compute_dataset_fingerprint(frame[["b", "a"]]).sha256 != original.sha256
    assert fingerprint.compute_dataset_fingerprint(frame.rename(columns={"a": "renamed"})).sha256 != original.sha256
    assert fingerprint.compute_dataset_fingerprint(
        pd.DataFrame({"a": pd.Series([1, 2, 3], dtype="int64"), "b": ["x", "y", "z"]})
    ).sha256 == original.sha256
    changed_dtype = frame.copy()
    changed_dtype["a"] = changed_dtype["a"].astype("float64")
    assert fingerprint.compute_dataset_fingerprint(changed_dtype).sha256 != original.sha256
    assert fingerprint.compute_dataset_fingerprint(
        pd.DataFrame({"value": pd.Series([1, 2], dtype=object)})
    ).sha256 != fingerprint.compute_dataset_fingerprint(
        pd.DataFrame({"value": pd.Series(["1", "2"], dtype=object)})
    ).sha256


def test_fingerprint_canonicalizes_missing_values_but_preserves_positions():
    left = pd.DataFrame({"value": pd.Series(["a", None, "b"], dtype=object)})
    equivalent = pd.DataFrame({"value": pd.Series(["a", pd.NA, "b"], dtype=object)})
    moved = pd.DataFrame({"value": pd.Series([None, "a", "b"], dtype=object)})
    assert fingerprint.compute_dataset_fingerprint(left).sha256 == fingerprint.compute_dataset_fingerprint(equivalent).sha256
    assert fingerprint.compute_dataset_fingerprint(left).sha256 != fingerprint.compute_dataset_fingerprint(moved).sha256


def test_fingerprint_includes_categorical_and_datetime_metadata():
    values = ["low", "high", "low"]
    ordered = pd.DataFrame({
        "level": pd.Categorical(values, categories=["low", "high"], ordered=True)
    })
    reversed_categories = pd.DataFrame({
        "level": pd.Categorical(values, categories=["high", "low"], ordered=True)
    })
    unordered = pd.DataFrame({
        "level": pd.Categorical(values, categories=["low", "high"], ordered=False)
    })
    assert fingerprint.compute_dataset_fingerprint(ordered).sha256 != fingerprint.compute_dataset_fingerprint(reversed_categories).sha256
    assert fingerprint.compute_dataset_fingerprint(ordered).sha256 != fingerprint.compute_dataset_fingerprint(unordered).sha256

    naive = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-01-02"])})
    utc = naive.copy()
    utc["when"] = utc["when"].dt.tz_localize("UTC")
    assert fingerprint.compute_dataset_fingerprint(naive).sha256 != fingerprint.compute_dataset_fingerprint(utc).sha256
    eastern = pd.DataFrame({
        "when": pd.date_range("2024-01-01", periods=2, tz="America/New_York")
    })
    assert fingerprint.compute_dataset_fingerprint(utc).sha256 != fingerprint.compute_dataset_fingerprint(eastern).sha256


def test_fingerprint_rejects_ambiguous_columns_and_unsupported_objects():
    duplicated = pd.DataFrame([[1, 2]], columns=["same", "same"])
    unsupported = pd.DataFrame({"value": [object(), object()]})
    assert fingerprint.compute_dataset_fingerprint(duplicated).reason == "duplicate_column_names"
    result = fingerprint.compute_dataset_fingerprint(unsupported)
    assert result.status == "unavailable"
    assert result.sha256 is None
    assert result.reason.startswith("unsupported_object_value_type:")
    missing_name_none = pd.DataFrame([[1]], columns=[None])
    missing_name_nan = pd.DataFrame([[1]], columns=[np.nan])
    assert fingerprint.compute_dataset_fingerprint(missing_name_none).sha256 != fingerprint.compute_dataset_fingerprint(missing_name_nan).sha256


def test_fingerprint_cache_reuses_version_and_isolates_sessions(tmp_path, monkeypatch):
    calls = 0
    compute = fingerprint.compute_dataset_fingerprint

    def counted(frame):
        nonlocal calls
        calls += 1
        return compute(frame)

    monkeypatch.setattr(fingerprint, "compute_dataset_fingerprint", counted)
    frame = pd.DataFrame({"x": [1, 2, 3]})
    version = {"size_bytes": 17, "mtime_ns": 31, "ctime_ns": 31, "file_id": 8}
    first_path = tmp_path / "one" / "fingerprint.json"
    second_path = tmp_path / "two" / "fingerprint.json"
    first = fingerprint.get_or_compute_cached_fingerprint(
        frame, cache_path=first_path, dataset_version=version
    )
    hit = fingerprint.get_or_compute_cached_fingerprint(
        frame, cache_path=first_path, dataset_version=version
    )
    isolated = fingerprint.get_or_compute_cached_fingerprint(
        frame, cache_path=second_path, dataset_version=version
    )
    replaced = fingerprint.get_or_compute_cached_fingerprint(
        frame, cache_path=first_path, dataset_version={**version, "mtime_ns": 32}
    )
    assert first.cache_hit is False
    assert hit.cache_hit is True
    assert isolated.cache_hit is False
    assert replaced.cache_hit is False
    assert calls == 3
    assert first.fingerprint.sha256 == hit.fingerprint.sha256 == isolated.fingerprint.sha256


def test_replacing_dataset_file_invalidates_its_session_fingerprint(tmp_path):
    raw_path = tmp_path / "raw.pkl"
    cache_path = tmp_path / "session" / "dataset_fingerprint.json"
    raw_path.write_bytes(b"version-one")
    os.utime(raw_path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    version_one = fingerprint.dataset_file_version(raw_path)
    first = fingerprint.get_or_compute_cached_fingerprint(
        pd.DataFrame({"x": [1, 2]}), cache_path=cache_path, dataset_version=version_one
    )
    raw_path.write_bytes(b"version-two")
    os.utime(raw_path, ns=(1_700_000_001_000_000_000, 1_700_000_001_000_000_000))
    version_two = fingerprint.dataset_file_version(raw_path)
    second = fingerprint.get_or_compute_cached_fingerprint(
        pd.DataFrame({"x": [1, 3]}), cache_path=cache_path, dataset_version=version_two
    )
    assert version_one != version_two
    assert first.cache_hit is False
    assert second.cache_hit is False
    assert first.fingerprint.sha256 != second.fingerprint.sha256


def test_width_estimate_accounts_for_removed_and_expanded_columns():
    base = _frame(3, rows=40)
    frame = base.copy()
    frame["constant"] = 1
    frame["duplicate"] = frame["feature_0"]
    frame["when"] = pd.date_range("2023-01-01", periods=len(frame))
    frame["category"] = [f"kind_{index % 7}" for index in range(len(frame))]
    estimate = estimate_transformed_width(frame, {"max_categories": 4})
    assert estimate["raw_feature_count"] == 7
    assert estimate["constant_columns_removed"] == 1
    assert estimate["duplicate_columns_removed"] == 1
    assert estimate["date_columns_estimated"] == 1
    assert estimate["estimated_transformed_width"] == 3 + 4 + 4
    assert "upper bound" in " ".join(estimate["assumptions"])


def test_policy_r0_r1_r4_and_exact_width_boundaries():
    assert resolve_feature_selection(
        {}, X_train_raw=_frame(1), y_train=_target(), task_type="classification", settings=_settings()
    ).policy_rule_id == "R0"
    assert resolve_feature_selection(
        {}, X_train_raw=_frame(25), y_train=_target(), task_type="classification", settings=_settings()
    ).policy_rule_id == "R1"
    at_26 = resolve_feature_selection(
        {}, X_train_raw=_frame(26), y_train=_target(), task_type="classification", settings=_settings()
    )
    at_100 = resolve_feature_selection(
        {}, X_train_raw=_frame(100), y_train=_target(10), task_type="classification", settings=_settings()
    )
    at_150 = resolve_feature_selection(
        {}, X_train_raw=_frame(150), y_train=_target(), task_type="classification", settings=_settings()
    )
    assert at_26.policy_rule_id == at_100.policy_rule_id == at_150.policy_rule_id == "R4"
    assert at_26.config.top_k == 13
    assert at_100.config.top_k == 50
    assert at_150.config.top_k == 50
    assert at_26.fallback_plan == ("univariate_test", "variance_filter", "baseline")
    assert at_26.applied is False
    assert at_26.policy_version == POLICY_VERSION == "1"


def test_policy_r2_precedes_r3_and_obeys_strict_minority_boundary():
    at_100 = resolve_feature_selection(
        {}, X_train_raw=_frame(100), y_train=_target(9), task_type="classification", settings=_settings()
    )
    at_101 = resolve_feature_selection(
        {}, X_train_raw=_frame(101), y_train=_target(9), task_type="classification", settings=_settings()
    )
    selected = resolve_feature_selection(
        {}, X_train_raw=_frame(151), y_train=_target(9), task_type="classification", settings=_settings()
    )
    at_ten_percent = resolve_feature_selection(
        {}, X_train_raw=_frame(151), y_train=_target(10), task_type="classification", settings=_settings()
    )
    above_ten_percent = resolve_feature_selection(
        {}, X_train_raw=_frame(151), y_train=_target(11), task_type="classification", settings=_settings()
    )
    assert at_100.policy_rule_id == "R4"
    assert at_101.policy_rule_id == "R2"
    assert selected.policy_rule_id == "R2"
    assert selected.config.model_dump(exclude_none=True) == {
        "method": "extra_trees", "top_k": 50, "min_features": 1, "n_estimators": 50
    }
    assert selected.fallback_plan == ("extra_trees", "univariate_test", "variance_filter", "baseline")
    # Dead placeholder fields must not reappear: attempts belong to the
    # execution record and no benchmark exists to reference yet.
    assert not hasattr(selected, "fallback_attempts")
    assert not hasattr(selected, "benchmark_reference")
    assert "fallback_attempts" not in selected.to_dict()
    assert "benchmark_reference" not in selected.to_dict()
    assert at_ten_percent.policy_rule_id == above_ten_percent.policy_rule_id == "R3"


def test_policy_r3_dense_limit_and_width_cap():
    frame = _frame(151)
    safe = resolve_feature_selection(
        {}, X_train_raw=frame, y_train=_target(), task_type="classification", settings=_settings(1)
    )
    unsafe = resolve_feature_selection(
        {}, X_train_raw=frame, y_train=_target(), task_type="classification", settings=_settings(0.01)
    )
    too_wide = resolve_feature_selection(
        {}, X_train_raw=_frame(301), y_train=_target(), task_type="classification", settings=_settings()
    )
    assert safe.policy_rule_id == "R3" and safe.config.method == "mutual_information"
    assert unsafe.policy_rule_id == "R3" and unsafe.config.method == "univariate_test"
    assert safe.policy_inputs["mutual_information_dense_safe"] is True
    assert unsafe.policy_inputs["mutual_information_dense_safe"] is False
    assert too_wide.policy_rule_id == "R3_width_limit"
    assert too_wide.config is None

    exact_limit_mb = 100 * 151 * np.dtype(np.float64).itemsize / (1024 * 1024)
    exact = resolve_feature_selection(
        {}, X_train_raw=frame, y_train=_target(), task_type="classification", settings=_settings(exact_limit_mb)
    )
    just_under = resolve_feature_selection(
        {}, X_train_raw=frame, y_train=_target(), task_type="classification", settings=_settings(exact_limit_mb - 0.000001)
    )
    assert exact.policy_inputs["mutual_information_dense_safe"] is True
    assert just_under.policy_inputs["mutual_information_dense_safe"] is False


def test_policy_regression_unsupported_task_and_sparse_input():
    regression = resolve_feature_selection(
        {}, X_train_raw=_frame(101), y_train=pd.Series(np.arange(100, dtype=float)),
        task_type="regression", settings=_settings(),
    )
    unsupported = resolve_feature_selection(
        {}, X_train_raw=_frame(26), y_train=_target(), task_type="clustering", settings=_settings()
    )
    sparse_input = sparse.csr_matrix(np.ones((100, 26)))
    sparse_decision = resolve_feature_selection(
        {}, X_train_raw=sparse_input, y_train=_target(), task_type="classification", settings=_settings()
    )
    assert regression.policy_rule_id == "R4"
    assert regression.config.method == "univariate_test"
    assert unsupported.config is None
    assert unsupported.policy_rule_id == "unsupported_task"
    assert sparse_decision.policy_inputs["input_matrix_kind"] == "sparse_matrix"
    assert sparse_decision.policy_rule_id == "R4"


def test_policy_is_deterministic_and_does_not_fit_preprocessing(monkeypatch):
    def forbidden_fit(*_args, **_kwargs):
        raise AssertionError("Policy resolution must not fit preprocessing.")

    monkeypatch.setattr(resolution.preprocessing_module.IntelligentPreprocessor, "fit", forbidden_fit)
    monkeypatch.setattr(resolution.preprocessing_module.IntelligentPreprocessor, "fit_transform", forbidden_fit)
    frame = _frame(151)
    original = frame.copy(deep=True)
    first = resolve_feature_selection(
        {"cv_folds": 3}, X_train_raw=frame, y_train=_target(),
        task_type="classification", settings=_settings(),
    )
    second = resolve_feature_selection(
        {"cv_folds": 3}, X_train_raw=frame.copy(), y_train=_target(),
        task_type="classification", settings=_settings(),
    )
    assert first.to_dict() == second.to_dict()
    pd.testing.assert_frame_equal(frame, original)


def test_original_feature_map_uses_fitted_metadata_for_dates_indicators_and_infrequent_values():
    rows = 60
    number = np.arange(rows, dtype=float)
    number[4] = np.nan
    frame = pd.DataFrame({
        "number": number,
        "duplicate": number,
        "category": ["a"] * 20 + ["b"] * 19 + ["c"] * 18 + ["rare"] * 2 + [None],
        "when": pd.date_range("2024-01-01", periods=rows),
        "constant": 7,
    })
    preprocessor = IntelligentPreprocessor(
        list(frame.columns),
        max_categories=3,
        rare_threshold=0.1,
        numeric_missing_indicator=True,
        categorical_missing_indicator=True,
        scaling="none",
    )
    preprocessor.fit(frame)
    mapping = build_original_feature_map(preprocessor)
    assert mapping["available"] is True
    by_name = {item["original_feature"]: item for item in mapping["original_to_transformed"]}
    assert len(by_name["number"]["transformed_features"]) == 2
    assert len(by_name["when"]["transformed_features"]) == 4
    assert by_name["category"]["transformed_features"]
    assert {entry["original_feature"] for entry in mapping["transformed_to_original"]} == {
        "number", "category", "when"
    }
    dropped = {entry["original_feature"] for entry in mapping["dropped_features"]}
    assert dropped == {"duplicate", "constant"}


def test_object_datetime_supported_values_are_typed_and_timezone_aware():
    first = pd.DataFrame({"when": pd.Series([datetime(2024, 1, 1, tzinfo=timezone.utc)], dtype=object)})
    second = pd.DataFrame({"when": pd.Series([datetime(2024, 1, 1)], dtype=object)})
    assert fingerprint.compute_dataset_fingerprint(first).status == "available"
    assert fingerprint.compute_dataset_fingerprint(first).sha256 != fingerprint.compute_dataset_fingerprint(second).sha256


def test_trainer_shadow_uses_only_outer_training_partition_and_does_not_change_metrics(monkeypatch):
    rows = 80
    features = _frame(26, rows=rows)
    target = pd.Series([0, 1] * (rows // 2), name="target")
    split_parts = {}
    resolver_inputs = {}
    split = trainer._split_data
    resolver = trainer.resolve_feature_selection

    def capture_split(X, y, task_type, **kwargs):
        # ML-21: the effective seed is plumbed into the holdout split.
        split_parts["random_state"] = kwargs.get("random_state")
        result = split(X, y, task_type, **kwargs)
        split_parts["X_train"], split_parts["X_test"] = result[0], result[1]
        split_parts["y_train"] = result[2]
        return result

    def capture_resolver(request, **kwargs):
        resolver_inputs.update(kwargs)
        return resolver(request, **kwargs)

    monkeypatch.setattr(trainer, "_split_data", capture_split)
    monkeypatch.setattr(trainer, "resolve_feature_selection", capture_resolver)
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda _task, **_kwargs: [("dummy", DummyClassifier(strategy="most_frequent"))],
    )
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_args: "confusion")
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_args: "importance")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_args: "comparison")

    options = {
        "model_selection": ["dummy"],
        "cv_folds": 2,
        "tuning_enabled": False,
    }
    baseline = trainer.train_and_evaluate(
        features,
        target,
        IntelligentPreprocessor(list(features.columns)),
        "classification",
        **options,
    )
    supplied_fingerprint = {
        "status": "available",
        "algorithm": "sha256:melyron-dataframe-v1",
        "sha256": "a" * 64,
        "row_count": rows,
        "column_count": 27,
    }
    shadowed = trainer.train_and_evaluate(
        features,
        target,
        IntelligentPreprocessor(list(features.columns)),
        "classification",
        feature_selection_shadow_request={
            "cv_folds": 2,
            "dataset_fingerprint": supplied_fingerprint,
        },
        **options,
    )

    assert split_parts["random_state"] == trainer.settings.RANDOM_STATE
    assert resolver_inputs["X_train_raw"] is split_parts["X_train"]
    assert resolver_inputs["y_train"] is split_parts["y_train"]
    assert resolver_inputs["X_train_raw"] is not split_parts["X_test"]
    assert len(resolver_inputs["X_train_raw"]) < len(features)
    shadow = shadowed["feature_selection_shadow"]
    assert shadow["applied"] is False
    assert shadow["status"] == "resolved"
    assert shadow["policy_rule_id"] == "R4"
    assert shadow["decision_reason"]
    assert shadow["policy_version"] == POLICY_VERSION
    assert shadow["dataset_fingerprint"] == supplied_fingerprint
    assert "fallback_attempts" not in shadow
    assert "benchmark_reference" not in shadow
    mapping = shadow["original_feature_mapping"]
    assert mapping["available"] is True
    assert {
        item["original_feature"] for item in mapping["original_to_transformed"]
    } == set(features.columns)
    assert shadowed["feature_selection"]["enabled"] is False
    assert "feature_selection" not in shadowed["best_model"].named_steps
    assert baseline["results"] == shadowed["results"]
    assert baseline["best_score"] == shadowed["best_score"]
    assert baseline["final_test_metrics"] == shadowed["final_test_metrics"]


def test_manual_summary_source_features_come_from_fitted_mapping_not_name_parsing(monkeypatch):
    # Column "x" is categorical with a category that makes its one-hot name
    # ("cat__x_y_z") look like it belongs to numeric column "x_y" under any
    # prefix heuristic. Fitted-metadata mapping must attribute it to "x".
    rows = 80
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({
        "x": ["y_z", "other"] * (rows // 2),
        "x_y": rng.normal(size=rows),
        "signal": rng.normal(size=rows),
    })
    target = pd.Series([0, 1] * (rows // 2), name="target")
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda _task, **_kwargs: [("dummy", DummyClassifier(strategy="most_frequent"))],
    )
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_args: "confusion")
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_args: "importance")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_args: "comparison")

    result = trainer.train_and_evaluate(
        frame,
        target,
        IntelligentPreprocessor(list(frame.columns)),
        "classification",
        model_selection=["dummy"],
        cv_folds=2,
        tuning_enabled=False,
        feature_selection_config={"method": "variance_filter", "threshold": 0.0},
    )

    summary = result["feature_selection"]
    mapping = summary["original_feature_mapping"]
    assert mapping["available"] is True
    by_transformed = {
        item["transformed_feature"]: item["original_feature"]
        for item in mapping["transformed_to_original"]
    }
    assert by_transformed["cat__x_y_z"] == "x"
    records = summary["selected_features"] + summary["excluded_features"]
    source_by_name = {item["name"]: item["source_feature"] for item in records}
    assert source_by_name["cat__x_y_z"] == "x"
    assert source_by_name["num__x_y"] == "x_y"
