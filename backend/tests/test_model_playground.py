"""Focused single-record prediction, schema, and ownership coverage."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from app.api.routes import predict as predict_routes
from app.config.settings import settings
from app.core.preprocessing import IntelligentPreprocessor
from app.schemas.predict import PredictSingleRequest
from app.services import inference_service


_RECORD = {"amount": 4.5, "segment": "unseen-category", "active": True}
_SCHEMA = {"amount": "float64", "segment": "object", "active": "bool"}
_JOBLIB_LOAD = joblib.load


def _registered_model(path: Path, *, schema=None, model_id="model-version-1"):
    return SimpleNamespace(
        id=model_id,
        experiment_id="experiment-1",
        artifact_uri=str(path),
        schema_json=schema if schema is not None else dict(_SCHEMA),
        model_name="Playground model",
        version=1,
    )


def _owned_route(monkeypatch, model, *, session_owner="owner-1"):
    monkeypatch.setattr(predict_routes, "get_model_version", lambda *_: model)
    monkeypatch.setattr(
        predict_routes,
        "get_experiment",
        lambda *_: SimpleNamespace(id=model.experiment_id, session_id="session-1"),
    )
    monkeypatch.setattr(
        predict_routes,
        "get_session",
        lambda *_: SimpleNamespace(id="session-1", user_id=session_owner),
    )
    monkeypatch.setattr(inference_service, "get_model_version", lambda *_: model)


def _store_bundle(tmp_path, monkeypatch, *, model, bundle, filename="model.pkl"):
    storage = tmp_path / "storage"
    model_dir = storage / "models"
    model_dir.mkdir(parents=True)
    artifact = model_dir / filename
    joblib.dump(bundle, artifact)
    model.artifact_uri = str(artifact)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    return artifact


def test_owned_classification_uses_fitted_preprocessor_target_encoder_and_confidence(
    monkeypatch, tmp_path
):
    X = pd.DataFrame({
        "amount": [1.0, 2.0, 3.0, 4.0],
        "segment": ["north", "south", "north", "south"],
        "active": [True, False, True, False],
    })
    y = np.array([0, 1, 0, 1])
    pipeline = Pipeline([
        ("prep", IntelligentPreprocessor(list(X.columns))),
        ("model", DummyClassifier(strategy="prior")),
    ])
    pipeline.fit(X, y)
    target_encoder = LabelEncoder().fit(["no", "yes"])
    model = _registered_model(tmp_path / "unused.pkl")
    _store_bundle(
        tmp_path,
        monkeypatch,
        model=model,
        bundle={
            "artifact_format_version": 1,
            "pipeline": pipeline,
            "target_encoder": target_encoder,
            "task_type": "classification",
            "input_columns": list(X.columns),
        },
    )
    _owned_route(monkeypatch, model)

    response = predict_routes.predict_single(
        model.id,
        PredictSingleRequest(record=_RECORD),
        object(),
        SimpleNamespace(id="owner-1"),
    )

    assert response.predictions[0] in {"no", "yes"}
    assert response.model_version_id == model.id
    assert response.probabilities is not None and len(response.probabilities[0]) == 2
    assert response.confidences is not None and len(response.confidences) == 1
    label_index = target_encoder.transform(response.predictions)[0]
    assert response.confidences[0] == pytest.approx(response.probabilities[0][label_index])


def test_owned_regression_prediction_is_numeric_and_has_no_fabricated_confidence(
    monkeypatch, tmp_path
):
    X = pd.DataFrame({"amount": [1.0, 2.0, 3.0, 4.0]})
    y = np.array([2.0, 4.0, 6.0, 8.0])
    pipeline = Pipeline([
        ("prep", IntelligentPreprocessor(list(X.columns))),
        ("model", DummyRegressor(strategy="constant", constant=6.25)),
    ])
    pipeline.fit(X, y)
    schema = {"amount": "float64"}
    model = _registered_model(tmp_path / "unused.pkl", schema=schema)
    _store_bundle(
        tmp_path,
        monkeypatch,
        model=model,
        bundle={
            "artifact_format_version": 1,
            "pipeline": pipeline,
            "target_encoder": None,
            "task_type": "regression",
            "input_columns": ["amount"],
        },
    )
    _owned_route(monkeypatch, model)

    response = predict_routes.predict_single(
        model.id,
        PredictSingleRequest(record={"amount": 2.5}),
        object(),
        SimpleNamespace(id="owner-1"),
    )

    assert response.predictions == [6.25]
    assert response.confidences is None


def test_single_prediction_rejects_cross_user_model_before_loading(monkeypatch, tmp_path):
    model = _registered_model(tmp_path / "should-not-load.pkl")
    _owned_route(monkeypatch, model, session_owner="other-user")
    load = Mock()
    monkeypatch.setattr(inference_service.joblib, "load", load)

    with pytest.raises(HTTPException) as exc_info:
        predict_routes.predict_single(
            model.id,
            PredictSingleRequest(record=_RECORD),
            object(),
            SimpleNamespace(id="owner-1"),
        )

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Model version not found."
    load.assert_not_called()


@pytest.mark.parametrize(
    "record",
    [
        {"amount": 1.0},
        {**_RECORD, "unexpected": "value"},
        {**_RECORD, "amount": "4.5"},
        {**_RECORD, "amount": float("nan")},
        {**_RECORD, "amount": float("inf")},
        {**_RECORD, "amount": -float("inf")},
        {**_RECORD, "active": "true"},
        {**_RECORD, "segment": ""},
    ],
)
def test_single_prediction_rejects_missing_unexpected_and_invalid_values(
    monkeypatch, tmp_path, record
):
    model = _registered_model(tmp_path / "not-loaded.pkl")
    _owned_route(monkeypatch, model)
    load = Mock()
    monkeypatch.setattr(inference_service.joblib, "load", load)

    with pytest.raises(HTTPException) as exc_info:
        predict_routes.predict_single(
            model.id,
            PredictSingleRequest(record=record),
            object(),
            SimpleNamespace(id="owner-1"),
        )

    assert exc_info.value.status_code == 422
    assert str(tmp_path) not in str(exc_info.value.detail)
    load.assert_not_called()


def test_single_prediction_rejects_unsupported_schema_and_bundle_schema_mismatch(
    monkeypatch, tmp_path
):
    model = _registered_model(tmp_path / "not-loaded.pkl", schema={"value": "complex128"})
    _owned_route(monkeypatch, model)
    load = Mock()
    monkeypatch.setattr(inference_service.joblib, "load", load)
    with pytest.raises(HTTPException) as unsupported:
        predict_routes.predict_single(
            model.id, PredictSingleRequest(record={"value": "1+2j"}), object(), SimpleNamespace(id="owner-1")
        )
    assert unsupported.value.status_code == 422
    load.assert_not_called()

    monkeypatch.setattr(inference_service.joblib, "load", _JOBLIB_LOAD)
    model.schema_json = {"amount": "float64"}
    _store_bundle(
        tmp_path,
        monkeypatch,
        model=model,
        bundle={"artifact_format_version": 1, "pipeline": object(), "input_columns": ["other"]},
        filename="mismatch.pkl",
    )
    with pytest.raises(HTTPException) as mismatch:
        predict_routes.predict_single(
            model.id, PredictSingleRequest(record={"amount": 1.0}), object(), SimpleNamespace(id="owner-1")
        )
    assert mismatch.value.status_code == 422


def test_single_prediction_accepts_missing_values_for_fitted_preprocessing(monkeypatch, tmp_path):
    X = pd.DataFrame({
        "amount": [1.0, 2.0, 3.0, 4.0],
        "segment": ["north", "south", "north", "south"],
        "active": [True, False, True, False],
    })
    pipeline = Pipeline([
        ("prep", IntelligentPreprocessor(list(X.columns))),
        ("model", DummyClassifier(strategy="prior")),
    ])
    pipeline.fit(X, np.array([0, 1, 0, 1]))
    model = _registered_model(tmp_path / "unused.pkl")
    _store_bundle(
        tmp_path,
        monkeypatch,
        model=model,
        bundle={
            "artifact_format_version": 1,
            "pipeline": pipeline,
            "target_encoder": None,
            "task_type": "classification",
            "input_columns": list(X.columns),
        },
    )
    _owned_route(monkeypatch, model)

    response = predict_routes.predict_single(
        model.id,
        PredictSingleRequest(record={"amount": None, "segment": None, "active": None}),
        object(),
        SimpleNamespace(id="owner-1"),
    )

    assert len(response.predictions) == 1


def test_single_prediction_rejects_oversized_text_feature(monkeypatch, tmp_path):
    model = _registered_model(tmp_path / "not-loaded.pkl")
    _owned_route(monkeypatch, model)
    load = Mock()
    monkeypatch.setattr(inference_service.joblib, "load", load)

    with pytest.raises(HTTPException) as exc_info:
        predict_routes.predict_single(
            model.id,
            PredictSingleRequest(record={**_RECORD, "segment": "x" * 4097}),
            object(),
            SimpleNamespace(id="owner-1"),
        )

    assert exc_info.value.status_code == 422
    load.assert_not_called()


@pytest.mark.parametrize("contents", [None, b"not a valid serialized model"])
def test_missing_or_corrupt_artifacts_are_reported_without_paths(
    monkeypatch, tmp_path, contents
):
    storage = tmp_path / "storage"
    model_dir = storage / "models"
    model_dir.mkdir(parents=True)
    artifact = model_dir / "broken.pkl"
    if contents is not None:
        artifact.write_bytes(contents)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    model = _registered_model(artifact)
    _owned_route(monkeypatch, model)

    with pytest.raises(HTTPException) as exc_info:
        predict_routes.predict_single(
            model.id, PredictSingleRequest(record=_RECORD), object(), SimpleNamespace(id="owner-1")
        )

    assert exc_info.value.status_code == 409
    assert "unavailable" in exc_info.value.detail.lower()
    assert str(artifact) not in str(exc_info.value.detail)


def test_model_version_selection_missing_returns_404(monkeypatch):
    monkeypatch.setattr(predict_routes, "get_model_version", lambda *_: None)
    with pytest.raises(HTTPException) as exc_info:
        predict_routes.predict_single(
            "unknown-id", PredictSingleRequest(record=_RECORD), object(), SimpleNamespace(id="owner-1")
        )
    assert exc_info.value.status_code == 404


def test_prediction_failures_do_not_reflect_exception_values(monkeypatch, tmp_path):
    class BrokenModel:
        def predict(self, _features):
            raise ValueError("credential=secret C:\\private\\model.pkl")

    class BrokenPipeline:
        named_steps = {"model": BrokenModel()}

        def predict(self, _features):
            return self.named_steps["model"].predict(_features)

    storage = tmp_path / "storage"
    model_dir = storage / "models"
    model_dir.mkdir(parents=True)
    artifact = model_dir / "model.pkl"
    artifact.touch()
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    model = _registered_model(artifact)
    monkeypatch.setattr(inference_service.joblib, "load", lambda _path: {
        "artifact_format_version": 1,
        "pipeline": BrokenPipeline(),
        "input_columns": list(_SCHEMA),
    })
    _owned_route(monkeypatch, model)

    with pytest.raises(HTTPException) as exc_info:
        predict_routes.predict_single(
            model.id, PredictSingleRequest(record=_RECORD), object(), SimpleNamespace(id="owner-1")
        )

    assert exc_info.value.status_code == 422
    assert "secret" not in str(exc_info.value.detail)
    assert "private" not in str(exc_info.value.detail)
