"""FRESH-review ML findings: H1, M2-M11 focused regressions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.core import trainer as trainer_mod
from app.core.feature_selection import TrainingFeatureSelector
from app.core.feature_selection_benchmark import build_cv_folds
from app.core.portable_notebook import PortableNotebookError
from app.schemas.image_classification import ImageAugmentationConfig
from app.services import image_automl_service
from app.services.notebook_export import _fs_provenance


def test_h1_export_uses_evaluation_summary_not_production_refit():
    summary = {
        "enabled": True, "method": "extra_trees",
        "summary_scope": "production_refit",
        "selected_feature_names": ["leaked_holdout_feature"],
        "selected_feature_names_truncated": 0,
        "evaluation_summary": {
            "enabled": True, "method": "extra_trees",
            "summary_scope": "evaluation_pipeline",
            "fit_partition": "training_partition_excluding_holdout",
            "selected_feature_names": ["train_only_feature"],
            "selected_feature_names_truncated": 0,
            "retained_features": 1,
        },
    }
    provenance = _fs_provenance(summary, {})
    assert provenance["selected_feature_names"] == ["train_only_feature"]
    assert provenance["summary_scope"] == "evaluation_pipeline"


def test_h1_export_refuses_truncated_or_production_only():
    with pytest.raises(PortableNotebookError):
        _fs_provenance({
            "enabled": True, "summary_scope": "production_refit",
            "selected_feature_names": ["x"],
        }, {})
    with pytest.raises(PortableNotebookError):
        _fs_provenance({
            "enabled": True,
            "selected_feature_names": ["x"] * 300,
            "selected_feature_names_truncated": 5,
            "evaluation_summary": {
                "enabled": True, "selected_feature_names": ["x"] * 300,
                "selected_feature_names_truncated": 5,
            },
        }, {})


def test_m2_benchmark_folds_keep_duplicates_together():
    X = pd.DataFrame({"a": [1, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 2,
                      "b": [0, 0, 1, 2, 3, 4, 5, 6, 7, 8] * 2})
    y = pd.Series([0, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 2)
    folds = build_cv_folds(
        y, task_type="classification", cv_folds=2, random_state=42,
        X_train=X,
    )
    groups = trainer_mod._feature_group_ids(X)
    for train_idx, val_idx in folds:
        assert not (set(groups[train_idx]) & set(groups[val_idx]))


def test_m2_sfs_inner_cv_grouped_and_seed_threaded():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(30, 3))
    X = pd.DataFrame(np.vstack([base, base]), columns=["a", "b", "c"])
    y = np.array([0, 1] * 15 + [0, 1] * 15)
    selector = TrainingFeatureSelector(
        method="sfs", task_type="classification", top_k=1,
        sfs_cv_folds=3, random_state=7,
    )
    selector.fit(X, y)
    assert selector.sfs_splitter_ == "StratifiedGroupKFold"
    assert selector.sfs_random_state_ == 7


def test_m4_macro_metrics_include_absent_class():
    metrics = trainer_mod._calculate_metrics(
        [0, 0, 1, 1], [0, 0, 1, 1], "classification", labels=[0, 1, 2],
    )
    assert metrics["F1_Macro"] == pytest.approx(2 / 3)
    assert metrics["Balanced_Accuracy"] == pytest.approx(2 / 3)


def test_m5_augmentation_defaults_label_safe_and_gated():
    config = ImageAugmentationConfig()
    assert config.horizontal_flip_p == 0.0
    assert config.rotation_degrees == 0.0
    assert config.random_resized_crop_enabled is False
    unconfirmed = image_automl_service._augmentation("strong")
    assert unconfirmed.horizontal_flip_p == 0.0
    assert unconfirmed.rotation_degrees == 0.0
    assert unconfirmed.random_resized_crop_enabled is False
    confirmed = image_automl_service._augmentation(
        "strong", label_safety_confirmed=True)
    assert confirmed.horizontal_flip_p == 0.5
    assert confirmed.label_safety_confirmed is True


def test_m8_batch_validation_cap_and_types():
    from types import SimpleNamespace

    from app.services.inference_service import (
        InvalidPredictionInput, _validate_records,
    )

    model = SimpleNamespace(schema_json={"a": "float64", "b": "object"})
    _validate_records(model, [{"a": 1.0, "b": "x"}, {"a": 2, "b": "y"}])
    with pytest.raises(InvalidPredictionInput):
        _validate_records(model, [{"a": "nope", "b": "x"}])
    with pytest.raises(InvalidPredictionInput):
        _validate_records(model, [{"a": 1.0, "b": "x", "extra": 1}])
    wide = SimpleNamespace(
        schema_json={f"f{i}": "float64" for i in range(201)})
    with pytest.raises(InvalidPredictionInput):
        _validate_records(wide, [{f"f{i}": 1.0 for i in range(201)}])


def test_m9_kaggle_and_anomaly_bound_to_user_message():
    from types import SimpleNamespace

    from app.agents.pipeline_agent.agent import _apply_trusted_options
    from app.agents.pipeline_agent.tools import ToolValidationError

    plan = SimpleNamespace(target_column=None, feature_selection_opt_out=False)
    bound = _apply_trusted_options(
        "load_from_kaggle", {"kaggle_ref": "evil/other"}, {}, plan,
        user_message="load owner/my-dataset from kaggle",
    )
    assert bound["kaggle_ref"] == "owner/my-dataset"
    with pytest.raises(ToolValidationError):
        _apply_trusted_options(
            "load_from_kaggle", {"kaggle_ref": "evil/other"}, {}, plan,
            user_message="load a kaggle dataset",
        )
    with pytest.raises(ToolValidationError):
        _apply_trusted_options(
            "run_anomaly_detection",
            {"estimator_id": "x", "feature_columns": ["a"],
             "evaluation_target_column": "label",
             "anomaly_label_value": "bad"},
            {}, plan, user_message="detect anomalies",
        )
    ok = _apply_trusted_options(
        "run_anomaly_detection",
        {"estimator_id": "x", "feature_columns": ["a"],
         "evaluation_target_column": "label",
         "anomaly_label_value": "bad",
         "estimator_parameters": {"contamination": 0.5}},
        {}, plan,
        user_message="detect anomalies; label column is label, bad means anomaly",
    )
    assert "estimator_parameters" not in ok


def test_m7_transformed_width_cap():
    from app.core.preprocessing import IntelligentPreprocessor

    rng = np.random.default_rng(3)
    frame = pd.DataFrame({
        f"cat{i}": [f"v{value}" for value in rng.integers(0, 50, size=200)]
        for i in range(450)
    })
    preprocessor = IntelligentPreprocessor(list(frame.columns))
    with pytest.raises(ValueError, match="transformed features"):
        preprocessor.fit(frame)
