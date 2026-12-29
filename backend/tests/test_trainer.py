"""Leakage-boundary regression tests for model training and reporting."""
from __future__ import annotations

from types import SimpleNamespace
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex

from app.agents.pipeline_agent import executor
from app.core import trainer
from app.core import code_generator
from app.core.memory import DenseConversionLimitError
from app.core.preprocessing import build_preprocessor
from app.core.report_generator import CHART_PALETTE, _normalize_training


_EVENTS = []


def test_model_comparison_chart_uses_carbon_and_citrus_series(monkeypatch):
    captured = {}

    def capture_figure(fig):
        captured["bar_colors"] = [to_hex(patch.get_facecolor()) for patch in fig.axes[0].patches]
        captured["label_color"] = fig.axes[0].xaxis.label.get_color()
        plt.close(fig)
        return "figure-data"

    monkeypatch.setattr(trainer, "_to_b64", capture_figure)
    result = trainer._comparison_chart(
        [{"model": "First", "score": 0.7}, {"model": "Second", "score": 0.8}],
        "score",
    )

    assert result == "figure-data"
    assert captured["bar_colors"] == [color.lower() for color in CHART_PALETTE[:2]]
    assert captured["label_color"] == "#5E5A4E"


class _RecordingPreprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.fit_rows_ = tuple(X["row_id"].astype(int))
        _EVENTS.append(("preprocessor_fit", self.fit_rows_))
        return self

    def transform(self, X):
        return X[["row_id"]].to_numpy(dtype=float)


class _RecordingEstimator(BaseEstimator):
    def __init__(self, task_type="classification"):
        self.task_type = task_type

    def fit(self, X, y):
        row_ids = tuple(np.asarray(X)[:, 0].astype(int))
        self.fit_rows_ = row_ids
        self.value_ = (
            pd.Series(y).mode().iloc[0]
            if self.task_type == "classification"
            else float(np.mean(y))
        )
        _EVENTS.append(("model_fit", row_ids))
        return self

    def predict(self, X):
        row_ids = tuple(np.asarray(X)[:, 0].astype(int))
        _EVENTS.append(("predict", row_ids))
        return np.full(len(X), self.value_)


def _dataset(rows=80, task_type="classification"):
    X = pd.DataFrame(
        {"row_id": np.arange(rows), "feature": np.arange(rows, dtype=float) / 10}
    )
    if task_type == "classification":
        y = pd.Series(np.arange(rows) % 2, name="target")
    else:
        y = pd.Series(np.arange(rows, dtype=float) * 1.5, name="target")
    return X, y


def _quiet_training(monkeypatch):
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_: "confusion")
    monkeypatch.setattr(trainer, "_plot_regression_eval", lambda *_, **_kw: ("actual", "residual"))
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_: "importance")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_: "comparison")

    def fake_importance(estimator, X, y, **_kwargs):
        test_rows = tuple(X["row_id"].astype(int))
        fit_rows = estimator.named_steps["prep"].fit_rows_
        _EVENTS.append(("importance", test_rows, fit_rows))
        return SimpleNamespace(importances_mean=np.zeros(X.shape[1]))

    monkeypatch.setattr(trainer, "permutation_importance", fake_importance)


def test_training_cancellation_callback_stops_at_safe_checkpoint(monkeypatch):
    X, y = _dataset(rows=20)
    cancellation_check = Mock(return_value=True)
    candidate_selection = Mock()
    monkeypatch.setattr(trainer, "get_candidate_models", candidate_selection)

    with pytest.raises(trainer.TrainingCancelled):
        trainer.train_and_evaluate(
            X,
            y,
            _RecordingPreprocessor(),
            "classification",
            cancel_check=cancellation_check,
        )

    cancellation_check.assert_called_once_with()
    candidate_selection.assert_not_called()


def test_holdout_precedes_selection_and_training_boundaries_are_enforced(monkeypatch):
    _EVENTS.clear()
    X, y = _dataset()
    original_split = trainer._split_data

    def recording_split(*args, **kwargs):
        result = original_split(*args, **kwargs)
        train_ids = tuple(result[0]["row_id"].astype(int))
        test_ids = tuple(result[1]["row_id"].astype(int))
        _EVENTS.append(("split", train_ids, test_ids))
        return result

    def candidates(task_type, n_samples, n_classes, **_kwargs):
        split_event = next(event for event in _EVENTS if event[0] == "split")
        assert n_samples == len(split_event[1])
        assert n_samples < len(X)
        _EVENTS.append(("selection", n_samples, n_classes))
        return [("Recording", _RecordingEstimator(task_type))]

    monkeypatch.setattr(trainer, "_split_data", recording_split)
    monkeypatch.setattr(trainer, "get_candidate_models", candidates)
    _quiet_training(monkeypatch)

    original_metrics = trainer._calculate_metrics

    def recording_metrics(y_true, predictions, task_type, **kwargs):
        test_ids = next(event[2] for event in _EVENTS if event[0] == "split")
        if tuple(y_true.index) == test_ids:
            _EVENTS.append(("holdout_metrics", tuple(y_true.index)))
        return original_metrics(y_true, predictions, task_type, **kwargs)

    monkeypatch.setattr(trainer, "_calculate_metrics", recording_metrics)
    result = trainer.train_and_evaluate(X, y, _RecordingPreprocessor(), "classification")

    split_event = next(event for event in _EVENTS if event[0] == "split")
    train_ids, test_ids = set(split_event[1]), set(split_event[2])
    selection_index = next(i for i, event in enumerate(_EVENTS) if event[0] == "selection")
    split_index = next(i for i, event in enumerate(_EVENTS) if event[0] == "split")
    assert split_index < selection_index

    model_fits = [event[1] for event in _EVENTS if event[0] == "model_fit"]
    assert any(set(rows) < train_ids for rows in model_fits)  # CV fold fits
    assert train_ids in [set(rows) for rows in model_fits]  # holdout evaluator
    assert set(range(len(X))) in [set(rows) for rows in model_fits]  # production fit
    assert all(set(rows).isdisjoint(test_ids) for rows in model_fits[:-1])
    assert [event[1] for event in _EVENTS if event[0] == "preprocessor_fit"] == model_fits

    prediction_rows = [event[1] for event in _EVENTS if event[0] == "predict"]
    assert prediction_rows.count(split_event[2]) == 1
    assert all(
        set(rows).issubset(train_ids)
        for rows in prediction_rows
        if rows != split_event[2]
    )
    importance_event = next(event for event in _EVENTS if event[0] == "importance")
    assert set(importance_event[1]) == test_ids
    assert set(importance_event[2]) == train_ids
    assert _EVENTS.index(importance_event) < max(
        i
        for i, event in enumerate(_EVENTS)
        if event[0] == "model_fit" and set(event[1]) == set(range(len(X)))
    )
    assert ("holdout_metrics", split_event[2]) in _EVENTS
    assert _EVENTS.index(("holdout_metrics", split_event[2])) < _EVENTS.index(
        importance_event
    )

    assert result["best_score"] == result["cv_selection_score"]
    assert result["best_score"] == result["results"][0]["F1_Weighted"]
    assert result["evaluation"]["available"] is True
    assert result["evaluation"]["metrics"] == result["final_test_metrics"]
    assert result["evaluation"]["test_rows"] == len(test_ids)
    assert result["evaluation"]["random_state"] == trainer.settings.RANDOM_STATE
    assert result["final_test_metrics"]["Accuracy"] == pytest.approx(
        np.mean(y.iloc[list(split_event[2])].to_numpy() == 0)
    )
    assert set(result["best_model"].named_steps["prep"].fit_rows_) == set(range(len(X)))


def test_optuna_trials_only_receive_training_partition(monkeypatch):
    _EVENTS.clear()
    X, y = _dataset(rows=100)
    train_ids_seen = []
    cv_models = []

    def fake_cv(_prep, model, X_cv, _y_cv, _task, _splitter, projected_rows=None, return_details=False, **_kwargs):
        rows = tuple(X_cv["row_id"].astype(int))
        train_ids_seen.append(rows)
        cv_models.append(model)
        score = 0.8 if getattr(model, "n_estimators", 0) == 50 else 0.7
        metrics = {"Accuracy": score, "F1_Weighted": score, "F1_Macro": score}
        if return_details:
            details = {
                "cv_fold_metrics": [{"fold": 0, "validation_rows": len(X_cv), **metrics}],
                "cv_metric_std": {name: 0.0 for name in metrics},
            }
            return metrics, details
        return metrics

    class Trial:
        def suggest_int(self, _name, low, _high):
            return low

        def suggest_float(self, _name, low, _high, **_kwargs):
            return low

    class Study:
        best_params = {"n_estimators": 50, "max_depth": 3, "min_samples_split": 2}
        trials = []
        best_value = None

        def optimize(self, objective, **_kwargs):
            self.best_value = objective(Trial())
            self.trials = [SimpleNamespace(value=self.best_value)]

    monkeypatch.setattr(trainer, "_cross_validation_metrics", fake_cv)
    monkeypatch.setattr(trainer.optuna, "create_study", lambda **_kwargs: Study())
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("RandomForest", RandomForestClassifier(n_estimators=10))],
    )
    _quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(X, y, _RecordingPreprocessor(), "classification")
    training_ids = set(train_ids_seen[0])
    holdout_ids = set(range(len(X))) - training_ids
    assert train_ids_seen
    assert all(set(rows).isdisjoint(holdout_ids) for rows in train_ids_seen)
    assert cv_models[0].get_params()["n_estimators"] == 10
    assert any(model.get_params()["n_estimators"] == 50 for model in cv_models)
    assert result["tuning_params"]["n_estimators"] == 50
    candidate_row = next(row for row in result["results"] if row["model"] == "RandomForest")
    assert result["cv_selection_score"] == candidate_row["F1_Weighted"]


def test_automatic_task_inference_uses_only_a_training_probe(monkeypatch):
    _EVENTS.clear()
    X, y = _dataset(rows=100)
    inference_rows = []
    final_split = {}
    original_inference = trainer._infer_task_type_from_training_data
    original_auto_split = trainer._split_data_after_training_inference

    def recording_inference(
        y_train, target_is_categorical=None, target_name=None
    ):
        inference_rows.append(tuple(y_train.index))
        return original_inference(y_train, target_is_categorical, target_name)

    def recording_auto_split(*args, **kwargs):
        X_train, X_test, y_train, y_test, task_type = original_auto_split(
            *args, **kwargs
        )
        final_split.update(
            train=tuple(X_train["row_id"].astype(int)),
            test=tuple(X_test["row_id"].astype(int)),
        )
        return X_train, X_test, y_train, y_test, task_type

    def candidates(task_type, n_samples, n_classes, **_kwargs):
        assert inference_rows
        assert task_type == "classification"
        assert n_samples < len(X)
        return [("Recording", _RecordingEstimator(task_type))]

    monkeypatch.setattr(
        trainer, "_infer_task_type_from_training_data", recording_inference
    )
    monkeypatch.setattr(
        trainer, "_split_data_after_training_inference", recording_auto_split
    )
    monkeypatch.setattr(trainer, "get_candidate_models", candidates)
    _quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        X,
        y,
        _RecordingPreprocessor(),
        "auto",
        target_is_categorical=False,
    )

    assert result["task_type"] == "classification"
    assert len(inference_rows[0]) < len(X)
    assert set(inference_rows[0]).isdisjoint(set(final_split["test"]))
    assert set(inference_rows[0]).issubset(set(final_split["train"]))


def test_classification_holdout_is_stratified_and_small_classes_fail_explicitly():
    X, y = _dataset(rows=60)
    X_train, X_test, y_train, y_test = trainer._split_data(X, y, "classification")
    assert set(y_train.unique()) == set(y_test.unique()) == {0, 1}
    assert abs(y_train.mean() - y_test.mean()) < 0.05
    assert trainer._cv_configuration(y_train, "classification") is not None

    rare_y = pd.Series([0] * 20 + [1] * 2)
    with pytest.raises(ValueError, match="at least 3 examples in every class"):
        trainer._split_data(
            pd.DataFrame({"x": range(len(rare_y))}), rare_y, "classification"
        )

    too_small_for_cv = pd.Series([0] * 3 + [1] * 3)
    split_X = pd.DataFrame({"x": range(len(too_small_for_cv))})
    train_X, _test_X, train_y, _test_y = trainer._split_data(
        split_X, too_small_for_cv, "classification"
    )
    assert len(train_X) < len(split_X)
    assert trainer._cv_configuration(train_y, "classification") is None


def test_model_registry_scaling_and_training_only_class_weight_decisions():
    X = pd.DataFrame({"measurement": [1.0, 2.0, 3.0, 4.0]})
    preprocessor, _ = build_preprocessor(X)
    linear_pipe = trainer._pipeline(preprocessor, LogisticRegression())
    tree_pipe = trainer._pipeline(preprocessor, DecisionTreeClassifier())

    assert linear_pipe.named_steps["prep"].scale_numeric is True
    assert tree_pipe.named_steps["prep"].scale_numeric is False

    candidates, operation = trainer._apply_training_class_weights(
        [
            ("LogisticRegression", LogisticRegression()),
            ("DecisionTree", DecisionTreeClassifier()),
            ("HistGradientBoosting", HistGradientBoostingClassifier()),
        ],
        pd.Series([0] * 18 + [1] * 2),
        "classification",
    )

    assert candidates[0][1].class_weight == "balanced"
    assert candidates[1][1].class_weight == "balanced"
    assert candidates[2][1].class_weight == "balanced"
    assert operation["models_adjusted"] == [
        "LogisticRegression", "DecisionTree", "HistGradientBoosting"
    ]

    regressors, regression_operation = trainer._apply_training_class_weights(
        [("LinearRegression", LinearRegression())],
        pd.Series([0.0, 1.0, 2.0]),
        "regression",
    )
    assert regressors[0][1].get_params() == LinearRegression().get_params()
    assert regression_operation is None


def test_catalog_tuning_spaces_map_only_to_valid_estimator_parameters():
    from app.core.model_catalog import list_estimators

    class LowestValueTrial:
        def suggest_int(self, _name, low, _high):
            return low

        def suggest_float(self, _name, low, _high, **_kwargs):
            return low

        def suggest_categorical(self, _name, choices):
            return choices[0]

    for spec in list_estimators():
        if not spec.tuning_parameters:
            continue
        estimator = spec.factory()
        parameters = trainer._suggest_catalog_tuning_parameters(
            LowestValueTrial(), spec, min_fold_train_rows=10
        )

        assert set(parameters) == set(spec.tuning_parameters), spec.id
        estimator.set_params(**parameters)


def test_dense_only_model_is_stopped_by_preflight_before_sparse_conversion(monkeypatch):
    frame = pd.DataFrame({
        "number": np.arange(20, dtype=float),
        "group": ["a", "b"] * 10,
    })
    preprocessor, _ = build_preprocessor(frame)
    pipeline = trainer._pipeline(
        preprocessor,
        HistGradientBoostingClassifier(random_state=0),
        projected_rows=len(frame),
    )
    monkeypatch.setattr("app.core.memory.settings.MAX_DENSE_CONVERSION_MB", 0.0001)

    with pytest.raises(DenseConversionLimitError, match="configured limit"):
        pipeline.fit(frame, np.array([0, 1] * 10))


def test_sparse_compatible_pipeline_receives_sparse_input():
    from scipy import sparse

    class SparseInputRecorder(BaseEstimator):
        def fit(self, values, labels):
            self.received_sparse_ = sparse.issparse(values)
            self.label_ = int(pd.Series(labels).mode().iloc[0])
            return self

        def predict(self, values):
            return np.full(values.shape[0], self.label_)

    frame = pd.DataFrame({
        "number": np.arange(12, dtype=float),
        "group": ["a", "b"] * 6,
    })
    preprocessor, _ = build_preprocessor(frame)
    pipeline = trainer._pipeline(preprocessor, SparseInputRecorder())
    pipeline.fit(frame, np.array([0, 1] * 6))

    assert pipeline.named_steps["model"].received_sparse_ is True


def test_dense_candidate_is_skipped_when_sparse_candidate_is_safe(monkeypatch):
    frame = pd.DataFrame({
        "number": np.arange(40, dtype=float),
        "group": ["a", "b"] * 20,
    })
    target = pd.Series([0, 1] * 20, name="target")
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [
            ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=0)),
            ("LogisticRegression", LogisticRegression(max_iter=300)),
        ],
    )
    monkeypatch.setattr("app.core.memory.settings.MAX_DENSE_CONVERSION_MB", 0.0001)
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_: "confusion")
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_: "importance")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_: "comparison")
    monkeypatch.setattr(
        trainer,
        "permutation_importance",
        lambda _estimator, values, *_args, **_kwargs: SimpleNamespace(
            importances_mean=np.zeros(values.shape[1])
        ),
    )

    result = trainer.train_and_evaluate(
        frame, target, build_preprocessor(frame)[0], "classification"
    )

    assert result["best_model_name"] == "LogisticRegression"
    assert result["failures"][0]["model"] == "HistGradientBoosting"
    assert "MAX_DENSE_CONVERSION_MB" in result["failures"][0]["error"]


def test_training_stops_clearly_when_every_candidate_needs_unsafe_dense_input(
    monkeypatch,
):
    frame = pd.DataFrame({
        "number": np.arange(40, dtype=float),
        "group": ["a", "b"] * 20,
    })
    target = pd.Series([0, 1] * 20, name="target")
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [
            ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=0))
        ],
    )
    monkeypatch.setattr("app.core.memory.settings.MAX_DENSE_CONVERSION_MB", 0.0001)

    with pytest.raises(
        RuntimeError,
        match="No candidate could be trained safely.*MAX_DENSE_CONVERSION_MB",
    ):
        trainer.train_and_evaluate(
            frame, target, build_preprocessor(frame)[0], "classification"
        )


@pytest.mark.parametrize(
    ("task_type", "model_name"),
    [
        ("classification", "ComplementNB"),
        ("classification", "SVC"),
        ("regression", "BayesianRidge"),
    ],
)
def test_phase_two_candidates_complete_training_cv_holdout_and_production_fit(
    task_type, model_name, monkeypatch
):
    _EVENTS.clear()
    row_count = 72
    X = pd.DataFrame({
        "signal": np.linspace(-4.0, 4.0, row_count),
        "cycle": np.sin(np.arange(row_count, dtype=float) / 5),
        "group": ["north", "south", "west"] * (row_count // 3),
    })
    if task_type == "regression":
        y = pd.Series(2.5 * X["signal"] - X["cycle"], name="target")
    elif model_name == "SVC":
        y = pd.Series(np.array(["red", "green", "blue"] * (row_count // 3)), name="target")
    else:
        y = pd.Series(np.array(["negative", "positive"] * (row_count // 2)), name="target")

    _quiet_training(monkeypatch)
    result = trainer.train_and_evaluate(
        X,
        y,
        build_preprocessor(X)[0],
        task_type,
        model_selection=[model_name],
        cv_folds=2,
        tuning_enabled=False,
    )

    assert result["best_model_name"] == model_name
    assert result["results"]
    assert result["evaluation"]["available"] is True
    assert result["final_test_metrics"]
    assert result["best_model"].named_steps["model"].__class__.__name__ == {
        "ComplementNB": "ComplementNB",
        "SVC": "SVC",
        "BayesianRidge": "BayesianRidge",
    }[model_name]


def test_regression_holdout_is_random_and_metrics_are_holdout_metrics(monkeypatch):
    _EVENTS.clear()
    X, y = _dataset(rows=50, task_type="regression")
    X_train, X_test, y_train, y_test = trainer._split_data(X, y, "regression")
    assert len(X_test) == 10
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert isinstance(trainer._cv_configuration(y_train, "regression"), trainer.KFold)

    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("Recording", _RecordingEstimator("regression"))],
    )
    _quiet_training(monkeypatch)
    result = trainer.train_and_evaluate(X, y, _RecordingPreprocessor(), "regression")
    assert result["evaluation"]["method"] == "random_holdout"
    assert result["evaluation"]["test_rows"] == len(y_test)
    assert result["final_test_metrics"]["RMSE"] >= 0
    assert result["best_score"] == result["cv_selection_score"]


def test_categorical_target_encoder_is_fitted_on_training_labels_only(monkeypatch):
    _EVENTS.clear()
    X = pd.DataFrame({"row_id": np.arange(60), "feature": np.arange(60, dtype=float)})
    y = pd.Series(np.where(np.arange(60) % 2, "positive", "negative"), name="outcome")
    _X_train, _X_test, y_train, _y_test = trainer._split_data(
        X, y, "classification"
    )
    encoder_fit_rows = []
    original_encoder = trainer.LabelEncoder

    class RecordingLabelEncoder(original_encoder):
        def fit(self, labels):
            encoder_fit_rows.append(tuple(labels.index))
            return super().fit(labels)

    monkeypatch.setattr(trainer, "LabelEncoder", RecordingLabelEncoder)
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [
            ("Recording", _RecordingEstimator("classification"))
        ],
    )
    _quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        X, y, _RecordingPreprocessor(), "classification", target_name="outcome"
    )

    assert result["target_encoder"] is not None
    assert len(encoder_fit_rows) == 1
    assert set(encoder_fit_rows[0]) == set(y_train.index)
    assert list(result["target_encoder"].classes_) == sorted(y_train.unique())
    assert result["target_encoder"].classes_.tolist() == ["negative", "positive"]


def test_report_normalization_keeps_cv_and_holdout_metadata_separate():
    training = _normalize_training(
        {
            "best_score": 0.84,
            "metric": "F1_Weighted",
            "results": [{"model": "Tree", "F1_Weighted": 0.84}],
            "metric_names": ["F1_Weighted"],
            "evaluation": {
                "available": True,
                "method": "stratified_holdout",
                "test_rows": 12,
                "test_size": 0.2,
                "random_state": 42,
                "metrics": {"F1_Weighted": 0.75},
            },
            "final_test_metrics": {"F1_Weighted": 0.75},
        }
    )
    assert training["cv_selection_score"] == 0.84
    assert training["selection_metric"] == "F1_Weighted"
    assert training["results"][0]["F1_Weighted"] == 0.84
    assert training["evaluation"]["metrics"]["F1_Weighted"] == 0.75


def test_generated_notebook_splits_before_target_encoding_and_compiles(monkeypatch, tmp_path):
    monkeypatch.setattr(code_generator.settings, "STORAGE_DIR", tmp_path)
    notebook_path = code_generator.generate_notebook(
        session_id="notebook-test",
        dataset_filename="sample.csv",
        target_column="label",
        task_type="classification",
        best_model_name="DecisionTree",
        preprocessing_config={"scaling": "standard"},
        evaluation={"test_size": 0.2, "random_state": 42,
                    "split_method": "holdout"},
    )
    assert notebook_path.name == "sample_notebook.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    for index, source in enumerate(code_cells):
        compile(source, f"generated_notebook_cell_{index}", "exec")
    code = "\n".join(code_cells)
    # Recorded split first, target encoding fitted on training labels only,
    # preprocessing rebuilt from the recorded configuration (not hardcoded).
    assert code.index("split_training_data(") < code.index("target_encoder.fit(")
    assert "build_preprocessor" in code
    assert "build_training_pipeline" in code
    assert "SimpleImputer" not in code
    assert "ColumnTransformer" not in code


def test_generated_notebook_refits_recorded_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(code_generator.settings, "STORAGE_DIR", tmp_path)
    notebook_path = code_generator.generate_notebook(
        session_id="notebook-selection",
        dataset_filename="sample.csv",
        target_column="label",
        task_type="classification",
        best_model_name="DecisionTree",
        feature_selection={
            "enabled": True,
            "method": "mutual_information",
            "input_features": 8,
            "retained_features": 3,
            "fit_rows": 64,
            "selected_feature_names": ["num__a", "num__b", "num__c"],
        },
        feature_selection_config={"method": "mutual_information", "top_k": 3,
                                  "min_features": 1},
        preprocessing_config={},
        evaluation={"test_size": 0.2, "random_state": 42,
                    "split_method": "holdout"},
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    markdown = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    assert "mutual_information" in markdown
    assert "Holdout rows were excluded" in markdown
    assert "does not refit this recorded selector" not in markdown
    assert "feature_selection_config=RECORDED" in code


def test_agent_preprocessing_step_does_not_fit_a_full_dataset_transformer(
    monkeypatch, tmp_path
):
    frame = pd.DataFrame({"feature": [1.0, np.nan, 3.0], "target": [0, 1, 0]})
    X, y = frame[["feature"]], frame["target"]
    blueprint = object()
    saved = []
    artifact_metadata = []
    artifact_paths = []

    def fake_create_artifact(*_args, **kwargs):
        artifact_metadata.append(kwargs.get("meta"))
        artifact_paths.append(kwargs.get("file_path"))
        return SimpleNamespace(id=f"artifact-{len(artifact_paths)}")
    monkeypatch.setattr(executor, "_load_raw", lambda *_args: frame)
    monkeypatch.setattr(executor, "_session_dir", lambda *_args: tmp_path)
    monkeypatch.setattr(
        executor.prep_mod, "prepare_xy_for_training", lambda *_args: (X, y, [])
    )
    monkeypatch.setattr(
        executor.prep_mod, "build_preprocessor", lambda *_args: (blueprint, [])
    )
    monkeypatch.setattr(executor, "_load_state", lambda *_args: {})
    monkeypatch.setattr(executor, "_save_state", lambda *_args: None)
    monkeypatch.setattr(executor, "create_operation", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(executor, "create_artifact", fake_create_artifact)
    monkeypatch.setattr(executor, "update_session", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        executor.joblib, "dump", lambda artifact, path: saved.append((artifact, path))
    )

    result = executor._tool_run_preprocessing(
        "session-1", {"target_column": "target"}, object()
    )

    assert result["task_type"] is None
    assert result["task_type_status"] == "pending_training_inference"
    assert any(item is blueprint and path.parent == tmp_path for item, path in saved)
    assert not (tmp_path / "processed.pkl").exists()
    exported = pd.read_csv(tmp_path / "cleaned_data.csv")
    assert pd.isna(exported.loc[1, "feature"])
    assert artifact_metadata[0]["imputed"] is False

    run_results = [
        executor._tool_run_preprocessing(
            "session-1", {"target_column": "target"}, object(), run_id=run_id
        )
        for run_id in ("run-one", "run-two")
    ]
    # ML-2: tool results carry the artifact id/name only, never the
    # absolute server path; run scoping is asserted on the registered
    # artifact paths instead.
    for run_result in run_results:
        assert "cleaned_data_path" not in run_result
        assert run_result["cleaned_data_name"] == "cleaned_data.csv"
        assert run_result["cleaned_data_artifact_id"] is not None
    run_paths = [Path(path) for path in artifact_paths[1:]]
    assert run_paths[0] != run_paths[1]
    for run_id, path in zip(("run-one", "run-two"), run_paths, strict=False):
        assert path == tmp_path / "training_runs" / hashlib.sha256(run_id.encode()).hexdigest() / "cleaned_data.csv"
        assert pd.isna(pd.read_csv(path).loc[1, "feature"])
    assert artifact_metadata[1]["run_id"] == "run-one"
    assert artifact_metadata[2]["run_id"] == "run-two"


def test_preprocessing_tool_receives_the_authenticated_run_context(monkeypatch):
    captured = {}

    def run_preprocessing(_session_id, _args, _db, *, run_id=None):
        captured["run_id"] = run_id
        return {"task_type": None}

    monkeypatch.setattr(
        executor,
        "validate_tool_arguments",
        lambda _tool, arguments: arguments,
    )
    monkeypatch.setattr(
        executor,
        "get_session",
        lambda *_args: SimpleNamespace(user_id="owner-1"),
    )
    monkeypatch.setattr(
        executor,
        "get_run",
        lambda *_args: SimpleNamespace(session_id="session-1", requested_by="owner-1"),
    )
    monkeypatch.setitem(executor._DISPATCH, "run_preprocessing", run_preprocessing)

    result = executor.execute_tool(
        "session-1",
        "run_preprocessing",
        {"target_column": "target"},
        object(),
        run_id="run-1",
        user_id="owner-1",
    )

    assert result["ok"] is True
    assert captured["run_id"] == "run-1"
