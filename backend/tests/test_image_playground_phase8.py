"""Phase 8: image Playground single/batch prediction.

Verifies probabilities/confidence, per-image partial failure, limits,
ownership/lifecycle guards, prediction-history compatibility, and that
no dataset/session/run is ever created by predicting.
"""
from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import predict as predict_routes
from app.config.settings import settings
from app.db import crud
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    ModelVersion,
    PredictionHistoryOperation,
    Session as DatasetSession,
    User,
)
from app.schemas.image_classification import (
    ImagePreprocessingConfig,
    ImageTrainingConfig,
)
from app.schemas.predict import PredictSingleRequest
from app.services import image_run_service
from app.services.image_model_registry import ImageModelError
from app.services.image_playground import (
    ImagePlaygroundError,
    UploadedImage,
    decode_uploaded_image,
    list_image_model_options,
    predict_images,
)
from app.services.image_training import TrainingResult, build_model, save_checkpoint

pytest.importorskip("torch", reason="torch CPU wheel not installed")

CLASSES = ["cats", "dogs"]


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "MODEL_DIR", storage / "models")
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    with factory() as db:
        owner = User(email="owner@example.test", hashed_password="x")
        other = User(email="other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.commit()
        owner_id, other_id = owner.id, other.id
    return SimpleNamespace(
        factory=factory, owner_id=owner_id, other_id=other_id, tmp=tmp_path
    )


def _register(store, *, lifecycle="candidate"):
    config = ImageTrainingConfig(
        architecture="mobilenet_v3_small",
        epochs=1,
        batch_size=8,
        preprocessing=ImagePreprocessingConfig(image_size=32),
        class_names=list(CLASSES),
        dataset_fingerprint=hashlib.sha256(b"pets").hexdigest(),
    )
    with store.factory() as db:
        session = crud.create_session(
            db,
            user_id=store.owner_id,
            name="pets",
            modality="image",
            source_type="image_zip",
            source_path="pets.zip",
            status="completed",
            dataset_meta={},
        )
        run = crud.create_run(
            db,
            session_id=session.id,
            requested_by=store.owner_id,
            status="succeeded",
            config_json={
                "execution_kind": "image_classification",
                "image": config.model_dump(mode="json"),
            },
        )
        model, _info = build_model(config.architecture, len(CLASSES))
        checkpoint_path = image_run_service.checkpoint_path_for(run.id)
        checkpoint = save_checkpoint(
            model,
            checkpoint_path,
            architecture=config.architecture,
            class_names=CLASSES,
            epoch=0,
            best_metric_name="val_loss",
            best_metric_value=0.5,
        )
        version = image_run_service.register_image_model(
            db,
            run=run,
            session=session,
            config=config,
            result=TrainingResult(
                history=[],
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                best_epoch=0,
                best_metric_name="val_loss",
                best_metric_value=0.5,
                stopped_early=False,
                class_names=list(CLASSES),
                split_provenance={},
                provenance={},
            ),
        )
        if lifecycle != "candidate":
            version.lifecycle_status = lifecycle
            db.commit()
        return SimpleNamespace(
            session_id=session.id, run_id=run.id, version_id=version.id
        )


def _png(color=(220, 40, 40), size=(40, 40), mode="RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _counts(db):
    return (
        db.scalar(select(func.count(DatasetSession.id))),
        db.scalar(select(func.count(AnalysisRun.id))),
        db.scalar(select(func.count(ModelVersion.id))),
    )


def test_single_prediction_probabilities_history_and_no_side_effects(store):
    registered = _register(store)
    with store.factory() as db:
        before = _counts(db)
        response = predict_images(
            db,
            owner_id=store.owner_id,
            model_version_id=registered.version_id,
            uploads=[UploadedImage("cat.png", _png())],
            operation_type="single",
        )
        assert response.total_images == 1
        assert response.successful_images == 1
        assert response.failed_images == 0
        assert response.architecture == "mobilenet_v3_small"
        assert response.class_names == CLASSES
        item = response.predictions[0]
        assert item.status == "success"
        assert item.predicted_class in CLASSES
        assert [p.class_name for p in item.probabilities] == CLASSES
        assert sum(p.probability for p in item.probabilities) == pytest.approx(1.0)
        assert item.confidence == pytest.approx(
            max(p.probability for p in item.probabilities)
        )
        assert response.history_id is not None
        # Predicting creates no dataset/session/run/model.
        assert _counts(db) == before
        operation = db.get(PredictionHistoryOperation, response.history_id)
        assert operation.operation_type == "single"
        assert operation.status == "success"
        result = operation.models[0].result_json
        assert result["prediction"] == item.predicted_class
        assert result["class_labels"] == CLASSES
        assert sum(result["probabilities"]) == pytest.approx(1.0)
        # No image bytes or filename retained in history.
        assert "cat.png" not in str(result)


def test_batch_partial_failure_keeps_successes(store):
    registered = _register(store)
    uploads = [
        UploadedImage("a.png", _png((220, 40, 40))),
        UploadedImage("broken.png", b"\x89PNG\r\n\x1a\nnot-a-png"),
        UploadedImage("notes.txt", b"hello"),
        UploadedImage("fake.jpg", _png()),  # PNG bytes, JPEG name
        UploadedImage("big.png", _png(), oversized=True),
        UploadedImage("b.png", _png((40, 40, 220))),
    ]
    with store.factory() as db:
        response = predict_images(
            db,
            owner_id=store.owner_id,
            model_version_id=registered.version_id,
            uploads=uploads,
            operation_type="batch",
        )
        assert response.total_images == 6
        assert response.successful_images == 2
        assert response.failed_images == 4
        by_index = {item.index: item for item in response.predictions}
        assert by_index[0].status == "success"
        assert by_index[5].status == "success"
        assert "corrupted" in by_index[1].error
        assert "unsupported extension" in by_index[2].error
        assert "does not match" in by_index[3].error
        assert "per-image limit" in by_index[4].error
        for index in (0, 5):
            assert sum(
                p.probability for p in by_index[index].probabilities
            ) == pytest.approx(1.0)
        operation = db.get(PredictionHistoryOperation, response.history_id)
        assert operation.operation_type == "batch"
        assert operation.status == "partial"
        assert operation.summary_json == {
            "total_rows": 6,
            "successful_rows": 2,
            "failed_rows": 4,
            "_source": "client_reported",
        }


def test_batch_all_failed_records_failed_history(store):
    registered = _register(store)
    with store.factory() as db:
        response = predict_images(
            db,
            owner_id=store.owner_id,
            model_version_id=registered.version_id,
            uploads=[UploadedImage("x.png", b"junk")],
            operation_type="batch",
        )
        assert response.successful_images == 0
        assert response.failed_images == 1
        operation = db.get(PredictionHistoryOperation, response.history_id)
        assert operation.status == "failed"
        assert operation.models[0].error_code == "invalid_input"


def test_limits_count_total_and_pixels(store, monkeypatch):
    registered = _register(store)
    with store.factory() as db:
        monkeypatch.setattr(settings, "IMAGE_PREDICT_MAX_IMAGES", 2)
        with pytest.raises(ImagePlaygroundError) as excinfo:
            predict_images(
                db,
                owner_id=store.owner_id,
                model_version_id=registered.version_id,
                uploads=[UploadedImage(f"{i}.png", _png()) for i in range(3)],
                operation_type="batch",
            )
        assert excinfo.value.status_code == 413
        monkeypatch.setattr(settings, "IMAGE_PREDICT_MAX_IMAGES", 32)
        monkeypatch.setattr(settings, "IMAGE_PREDICT_MAX_TOTAL_SIZE_MB", 1)
        big = _png(size=(2000, 2000))  # noisy-free PNG stays small; pad via BMP
        buffer = io.BytesIO()
        Image.new("RGB", (800, 800), (1, 2, 3)).save(buffer, format="BMP")
        big = buffer.getvalue()
        assert len(big) > 1024 * 1024
        with pytest.raises(ImagePlaygroundError) as excinfo:
            predict_images(
                db,
                owner_id=store.owner_id,
                model_version_id=registered.version_id,
                uploads=[UploadedImage("big.bmp", big)],
                operation_type="single",
            )
        assert excinfo.value.status_code == 413
        # Pixel ceiling is a per-image error, not a crash.
        monkeypatch.setattr(settings, "IMAGE_PREDICT_MAX_TOTAL_SIZE_MB", 50)
        monkeypatch.setattr(settings, "IMAGE_MAX_PIXELS", 1000)
        response = predict_images(
            db,
            owner_id=store.owner_id,
            model_version_id=registered.version_id,
            uploads=[UploadedImage("a.png", _png(size=(100, 100)))],
            operation_type="batch",
        )
        assert response.failed_images == 1
        assert "pixels" in response.predictions[0].error


def test_ownership_archived_and_modality_guards(store):
    registered = _register(store)
    archived = _register(store, lifecycle="archived")
    with store.factory() as db:
        with pytest.raises(ImageModelError) as excinfo:
            predict_images(
                db,
                owner_id=store.other_id,
                model_version_id=registered.version_id,
                uploads=[UploadedImage("a.png", _png())],
                operation_type="single",
            )
        assert excinfo.value.status_code == 404
        with pytest.raises(ImageModelError, match="Archived"):
            predict_images(
                db,
                owner_id=store.owner_id,
                model_version_id=archived.version_id,
                uploads=[UploadedImage("a.png", _png())],
                operation_type="single",
            )
        # Tabular model through the image endpoint: clear 409.
        session = crud.create_session(
            db,
            user_id=store.owner_id,
            name="tabular",
            modality="tabular",
            source_type="upload",
            source_path="data.csv",
            status="completed",
            dataset_meta={},
        )
        run = crud.create_run(
            db,
            session_id=session.id,
            requested_by=store.owner_id,
            status="succeeded",
            config_json={"task_type": "classification"},
        )
        experiment = crud.create_experiment(
            db,
            run_id=run.id,
            session_id=session.id,
            name="tabular",
            config_json={"task_type": "classification", "target": "y"},
        )
        tabular = crud.create_model_version(
            db,
            experiment_id=experiment.id,
            version=1,
            modality="tabular",
            model_name="RandomForest",
            artifact_uri="model.pkl",
            schema_json={},
            metrics_json={},
            parameters_json={},
            lifecycle_status="candidate",
        )
        with pytest.raises(ImageModelError, match="not an image"):
            predict_images(
                db,
                owner_id=store.owner_id,
                model_version_id=tabular.id,
                uploads=[UploadedImage("a.png", _png())],
                operation_type="single",
            )


def test_model_options_selection(store):
    first = _register(store)
    _register(store, lifecycle="archived")
    with store.factory() as db:
        options = list_image_model_options(db, store.owner_id)
        assert [option.model_version_id for option in options] == [
            first.version_id
        ]
        assert options[0].architecture == "mobilenet_v3_small"
        assert options[0].class_names == CLASSES
        assert options[0].artifact_available is True
        assert list_image_model_options(db, store.other_id) == []
        filtered = list_image_model_options(
            db, store.owner_id, session_id=first.session_id
        )
        assert len(filtered) == 1
        assert list_image_model_options(
            db, store.owner_id, session_id=first.run_id
        ) == []


def test_decode_rejects_animated_and_accepts_rgba():
    buffer = io.BytesIO()
    frames = [Image.new("RGB", (20, 20), (255, 0, 0)),
              Image.new("RGB", (20, 20), (0, 0, 255))]
    frames[0].save(
        buffer, format="PNG", save_all=True, append_images=frames[1:],
        duration=100, loop=0,
    )
    with pytest.raises(ValueError, match="animated"):
        decode_uploaded_image(UploadedImage("anim.png", buffer.getvalue()))
    rgba = _png(color=(10, 20, 30, 128), mode="RGBA")
    decoded = decode_uploaded_image(UploadedImage("a.png", rgba))
    assert decoded.mode == "RGB"
    gray = _png(color=128, mode="L")
    assert decode_uploaded_image(UploadedImage("g.png", gray)).mode == "RGB"


def test_routes_single_batch_and_tabular_guard(store, monkeypatch):
    registered = _register(store)
    user = SimpleNamespace(id=store.owner_id)
    with store.factory() as db:
        response = predict_routes.predict_image_single(
            registered.version_id,
            db,
            user,
            file=UploadFile(filename="cat.png", file=io.BytesIO(_png())),
        )
        assert response.successful_images == 1
        with pytest.raises(HTTPException) as excinfo:
            predict_routes.predict_image_single(
                registered.version_id,
                db,
                user,
                file=UploadFile(filename="x.png", file=io.BytesIO(b"junk")),
            )
        assert excinfo.value.status_code == 422
        batch = predict_routes.predict_image_batch(
            registered.version_id,
            db,
            user,
            files=[
                UploadFile(filename="a.png", file=io.BytesIO(_png())),
                UploadFile(filename="b.png", file=io.BytesIO(b"junk")),
            ],
        )
        assert (batch.successful_images, batch.failed_images) == (1, 1)
        monkeypatch.setattr(settings, "IMAGE_PREDICT_MAX_IMAGES", 1)
        with pytest.raises(HTTPException) as excinfo:
            predict_routes.predict_image_batch(
                registered.version_id,
                db,
                user,
                files=[
                    UploadFile(filename="a.png", file=io.BytesIO(_png())),
                    UploadFile(filename="b.png", file=io.BytesIO(_png())),
                ],
            )
        assert excinfo.value.status_code == 413
        # Tabular single-record endpoint refuses the image model clearly.
        with pytest.raises(HTTPException) as excinfo:
            predict_routes.predict_single(
                registered.version_id,
                PredictSingleRequest(record={"amount": 1.0}),
                db,
                user,
            )
        assert excinfo.value.status_code == 409
        assert "image" in str(excinfo.value.detail).casefold()
