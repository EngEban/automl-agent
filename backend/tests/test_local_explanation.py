from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from app.api.routes import predict as predict_routes
from app.config.settings import settings
from app.core.memory import DenseConversionLimitError
from app.core.preprocessing import IntelligentPreprocessor
from app.schemas.predict import (
    LocalPredictionExplanationRequest,
    PredictSingleRequest,
)
from app.services import inference_service


def _pipeline(frame: pd.DataFrame, target, estimator) -> Pipeline:
    pipeline = Pipeline([
        ("prep", IntelligentPreprocessor(list(frame.columns))),
        ("model", estimator),
    ])
    pipeline.fit(frame, target)
    return pipeline


def _registered_model(tmp_path: Path, monkeypatch, *, pipeline, schema, task_type, target_encoder=None):
    storage = tmp_path / "storage"
    model_dir = storage / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / "model.pkl"
    joblib.dump({
        "artifact_format_version": 1,
        "pipeline": pipeline,
        "target_encoder": target_encoder,
        "task_type": task_type,
        "input_columns": list(schema),
    }, artifact_path)
    model = SimpleNamespace(
        id="local-explanation-model",
        experiment_id="local-explanation-experiment",
        artifact_uri=str(artifact_path),
        schema_json=schema,
        model_name="Local explanation model",
    )
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(inference_service, "get_model_version", lambda *_: model)
    monkeypatch.setattr(predict_routes, "get_model_version", lambda *_: model)
    monkeypatch.setattr(
        predict_routes,
        "get_experiment",
        lambda *_: SimpleNamespace(session_id="local-explanation-session"),
    )
    monkeypatch.setattr(
        predict_routes,
        "get_session",
        lambda *_: SimpleNamespace(user_id="local-explanation-owner"),
    )
    return model


def test_regression_explanation_uses_fitted_reference_and_preserves_normal_prediction(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame({"amount": [0.0, 1.0, 2.0, 3.0]})
    pipeline = _pipeline(frame, np.array([1.0, 3.0, 5.0, 7.0]), LinearRegression())
    model = _registered_model(
        tmp_path,
        monkeypatch,
        pipeline=pipeline,
        schema={"amount": "float64"},
        task_type="regression",
    )
    record = {"amount": 3.0}
    owner = SimpleNamespace(id="local-explanation-owner")

    original_prediction = predict_routes.predict_single(
        model.id,
        PredictSingleRequest(record=record),
        object(),
        owner,
    )
    explanation = predict_routes.explain_single_prediction(
        model.id,
        LocalPredictionExplanationRequest(
            record=record,
            prediction=original_prediction.predictions[0],
        ),
        object(),
        owner,
    )

    assert original_prediction.predictions == [pytest.approx(7.0)]
    assert explanation.supported is True
    assert explanation.score_type == "regression_value"
    assert explanation.prediction == pytest.approx(7.0)
    assert explanation.baseline_score == pytest.approx(4.0)
    assert explanation.contributions[0].feature_name == "amount"
    assert explanation.contributions[0].contribution == pytest.approx(3.0)
    assert explanation.contributions[0].relative_contribution == pytest.approx(100.0)


def test_classification_explanation_maps_target_label_and_one_hot_features(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame({
        "color": ["red"] * 7 + ["blue"] * 3,
        "amount": [float(value) for value in range(10)],
    })
    labels = ["approve"] * 7 + ["reject"] * 3
    encoder = LabelEncoder().fit(labels)
    pipeline = _pipeline(
        frame,
        encoder.transform(labels),
        LogisticRegression(max_iter=500),
    )
    model = _registered_model(
        tmp_path,
        monkeypatch,
        pipeline=pipeline,
        schema={"color": "object", "amount": "float64"},
        task_type="classification",
        target_encoder=encoder,
    )
    record = {"color": "blue", "amount": 9.0}
    owner = SimpleNamespace(id="local-explanation-owner")
    prediction = predict_routes.predict_single(
        model.id,
        PredictSingleRequest(record=record),
        object(),
        owner,
    )
    explanation = predict_routes.explain_single_prediction(
        model.id,
        LocalPredictionExplanationRequest(
            record=record,
            prediction=prediction.predictions[0],
        ),
        object(),
        owner,
    )

    assert prediction.predictions == ["reject"]
    assert explanation.supported is True
    assert explanation.prediction == "reject"
    assert explanation.score_type == "class_probability"
    assert 0 <= explanation.score <= 1
    assert {item.feature_name for item in explanation.contributions} == {"color", "amount"}
    assert all("__" not in item.feature_name for item in explanation.contributions)
    assert next(item for item in explanation.contributions if item.feature_name == "color").contribution != 0


def test_classifier_without_probabilities_is_explicitly_unsupported(tmp_path, monkeypatch):
    frame = pd.DataFrame({"amount": [0.0, 1.0, 2.0, 3.0]})
    pipeline = _pipeline(frame, np.array([0, 0, 1, 1]), SVC(probability=False))
    model = _registered_model(
        tmp_path,
        monkeypatch,
        pipeline=pipeline,
        schema={"amount": "float64"},
        task_type="classification",
    )

    result = inference_service.explain_prediction(
        object(), model.id, {"amount": 3.0}, 1
    )

    assert result.supported is False
    assert result.reason == "unsupported_model"
    assert result.contributions == []


def test_date_preprocessing_and_invalid_input_do_not_fabricate_contributions(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame({"event_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]})
    pipeline = _pipeline(frame, np.array([1.0, 2.0, 3.0, 4.0]), LinearRegression())
    model = _registered_model(
        tmp_path,
        monkeypatch,
        pipeline=pipeline,
        schema={"event_date": "object"},
        task_type="regression",
    )

    result = inference_service.explain_prediction(
        object(), model.id, {"event_date": "2024-01-05"}, 5.0
    )
    assert result.supported is False
    assert result.reason == "unsupported_preprocessing"

    with pytest.raises(inference_service.InvalidPredictionInput):
        inference_service.explain_prediction(object(), model.id, {}, 0.0)


def test_missing_or_invalid_fitted_reference_data_is_unsupported(tmp_path, monkeypatch):
    frame = pd.DataFrame({"amount": [0.0, 1.0, 2.0, 3.0]})
    pipeline = _pipeline(frame, np.array([1.0, 3.0, 5.0, 7.0]), LinearRegression())
    del pipeline.named_steps["prep"].date_columns_
    model = _registered_model(
        tmp_path,
        monkeypatch,
        pipeline=pipeline,
        schema={"amount": "float64"},
        task_type="regression",
    )

    missing_state = inference_service.explain_prediction(
        object(), model.id, {"amount": 3.0}, 7.0
    )
    assert missing_state.supported is False
    assert missing_state.reason == "unsupported_preprocessing"

    prep = pipeline.named_steps["prep"]
    prep.date_columns_ = []
    imputer = prep.named_transformers_["num"].named_steps["imputer"]
    imputer.statistics_[0] = np.nan
    model = _registered_model(
        tmp_path,
        monkeypatch,
        pipeline=pipeline,
        schema={"amount": "float64"},
        task_type="regression",
    )
    invalid_reference = inference_service.explain_prediction(
        object(), model.id, {"amount": 3.0}, 7.0
    )
    assert invalid_reference.supported is False
    assert invalid_reference.reason == "unsupported_preprocessing"


def test_invalid_model_output_and_prediction_mismatch_are_unsupported(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame({"amount": [0.0, 1.0, 2.0, 3.0]})
    pipeline = _pipeline(frame, np.array([1.0, 3.0, 5.0, 7.0]), LinearRegression())
    model = _registered_model(
        tmp_path,
        monkeypatch,
        pipeline=pipeline,
        schema={"amount": "float64"},
        task_type="regression",
    )

    mismatch = inference_service.explain_prediction(
        object(), model.id, {"amount": 3.0}, -100.0
    )
    assert mismatch.supported is False
    assert mismatch.reason == "invalid_output"

    monkeypatch.setattr(
        inference_service,
        "_predict_batch",
        lambda *args: (np.full(len(args[1]), np.nan), None),
    )
    invalid_output = inference_service.explain_prediction(
        object(), model.id, {"amount": 3.0}, 7.0
    )
    assert invalid_output.supported is False
    assert invalid_output.reason == "invalid_output"
    assert invalid_output.contributions == []


def test_local_explanation_runtime_and_memory_limits_are_reported(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame({
        "amount": [0.0, 1.0, 2.0, 3.0],
        "secondary": [3.0, 2.0, 1.0, 0.0],
    })
    pipeline = _pipeline(
        frame,
        np.array([1.0, 3.0, 5.0, 7.0]),
        LinearRegression(),
    )
    model = _registered_model(
        tmp_path,
        monkeypatch,
        pipeline=pipeline,
        schema={"amount": "float64", "secondary": "float64"},
        task_type="regression",
    )

    monkeypatch.setattr(inference_service, "_MAX_LOCAL_EXPLANATION_FEATURES", 1)
    limited_features = inference_service.explain_prediction(
        object(), model.id, {"amount": 3.0, "secondary": 0.0}, 7.0
    )
    assert limited_features.reason == "feature_limit"

    monkeypatch.setattr(inference_service, "_MAX_LOCAL_EXPLANATION_FEATURES", 50)
    monkeypatch.setattr(inference_service, "_LOCAL_EXPLANATION_RUNTIME_SECONDS", -1)
    limited_runtime = inference_service.explain_prediction(
        object(), model.id, {"amount": 3.0, "secondary": 0.0}, 7.0
    )
    assert limited_runtime.reason == "runtime_limit"

    monkeypatch.setattr(inference_service, "_LOCAL_EXPLANATION_RUNTIME_SECONDS", 5)

    def exceed_memory(*args):
        raise DenseConversionLimitError(f"memory limit for {len(args)} inputs")

    monkeypatch.setattr(inference_service, "_predict_batch", exceed_memory)
    limited_memory = inference_service.explain_prediction(
        object(), model.id, {"amount": 3.0, "secondary": 0.0}, 7.0
    )
    assert limited_memory.reason == "resource_limit"
    assert limited_memory.contributions == []


def test_local_explanation_enforces_model_ownership_before_loading(monkeypatch):
    model = SimpleNamespace(
        id="foreign-model",
        experiment_id="foreign-experiment",
        artifact_uri="not-loaded",
    )
    monkeypatch.setattr(predict_routes, "get_model_version", lambda *_: model)
    monkeypatch.setattr(
        predict_routes,
        "get_experiment",
        lambda *_: SimpleNamespace(session_id="foreign-session"),
    )
    monkeypatch.setattr(
        predict_routes,
        "get_session",
        lambda *_: SimpleNamespace(user_id="another-user"),
    )
    monkeypatch.setattr(
        inference_service.joblib,
        "load",
        lambda *_: pytest.fail("artifact must not load"),
    )
    with pytest.raises(HTTPException) as error:
        predict_routes.explain_single_prediction(
            model.id,
            LocalPredictionExplanationRequest(record={"amount": 1.0}, prediction=1.0),
            object(),
            SimpleNamespace(id="local-explanation-owner"),
        )
    assert error.value.status_code == 404
