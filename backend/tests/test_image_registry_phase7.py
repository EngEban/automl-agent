"""Phase 7: image models in the existing Model Registry.

Covers registration/retrieval with full recorded contracts, safe
state_dict loading (weights_only + SHA-256 + path containment +
ownership), lifecycle activate/deactivate, and tabular non-regression
at the registry-shape level.
"""
from __future__ import annotations

import hashlib
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db import crud
from app.db.base import Base
from app.db.models import ModelVersion, Session as DatasetSession, User
from app.schemas.image_classification import (
    ImageEvaluationSummary,
    ImagePreprocessingConfig,
    ImageTrainingConfig,
)
from app.services import image_run_service
from app.services import model_registry as registry
from app.services.image_model_registry import (
    ImageModelError,
    get_image_model_record,
    load_image_model,
)
from app.services.image_training import TrainingResult, build_model, save_checkpoint

torch = pytest.importorskip("torch", reason="torch CPU wheel not installed")

CLASSES = ["cats", "dogs"]
FINGERPRINT = hashlib.sha256(b"pets").hexdigest()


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


def _config() -> ImageTrainingConfig:
    return ImageTrainingConfig(
        architecture="mobilenet_v3_small",
        epochs=2,
        batch_size=8,
        preprocessing=ImagePreprocessingConfig(image_size=32),
        class_names=list(CLASSES),
        dataset_fingerprint=FINGERPRINT,
    )


def _evaluation() -> ImageEvaluationSummary:
    return ImageEvaluationSummary(
        evaluated_on="test",
        accuracy=0.9,
        macro_precision=0.9,
        macro_recall=0.9,
        macro_f1=0.9,
        weighted_precision=0.9,
        weighted_recall=0.9,
        weighted_f1=0.9,
        loss=0.3,
        sample_count=10,
        roc_auc=0.95,
        pr_auc=0.94,
        class_names=list(CLASSES),
        confusion_matrix=[[5, 0], [1, 4]],
        per_class={
            "cats": {"precision": 0.83, "recall": 1.0, "f1": 0.91, "support": 5},
            "dogs": {"precision": 1.0, "recall": 0.8, "f1": 0.89, "support": 5},
        },
    )


def _register(store, *, session=None):
    """Register one image model version through the real Phase 4 path."""
    config = _config()
    with store.factory() as db:
        if session is None:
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
            epoch=1,
            best_metric_name="val_loss",
            best_metric_value=0.42,
        )
        result = TrainingResult(
            history=[],
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            best_epoch=1,
            best_metric_name="val_loss",
            best_metric_value=0.42,
            stopped_early=False,
            class_names=list(CLASSES),
            split_provenance={"seed": 42},
            provenance={"pretrained": {"loaded": False}},
        )
        version = image_run_service.register_image_model(
            db,
            run=run,
            session=session,
            config=config,
            result=result,
            evaluation=_evaluation(),
        )
        return SimpleNamespace(
            session_id=session.id, run_id=run.id, version_id=version.id,
            version_number=version.version, checkpoint_path=checkpoint_path,
        )


def test_register_and_retrieve_image_model_with_full_contracts(store):
    first = _register(store)
    with store.factory() as db:
        session = db.get(DatasetSession, first.session_id)
    second = _register(store, session=session)
    assert (first.version_number, second.version_number) == (1, 2)

    with store.factory() as db:
        page = registry.list_model_registry(
            db, store.owner_id, modality="image"
        )
        assert page.total == 2
        item = page.items[0]
        assert item.modality == "image"
        assert item.task_type == "image_classification"
        assert item.image_architecture == "mobilenet_v3_small"
        assert item.image_class_names == CLASSES
        assert item.artifact_available is True
        assert item.probability_available is True
        assert item.new_row_inference is True
        assert item.supported_operations["inference_operations"] == [
            "predict",
            "predict_proba",
        ]
        assert item.metrics["accuracy"] == pytest.approx(0.9)
        assert item.metrics["image"]["macro_f1"] == pytest.approx(0.9)
        assert item.dependency_versions.get("torch")
        assert item.dependency_compatibility == "verified"
        # Tabular filter excludes image rows entirely.
        assert registry.list_model_registry(
            db, store.owner_id, modality="tabular"
        ).total == 0

        detail = registry.get_model_registry_detail(
            db, store.owner_id, second.version_id
        )
        assert detail is not None
        assert detail.version_count == 2
        assert [v.version for v in detail.versions] == [2, 1]
        assert detail.image_model is not None
        assert detail.image_model.checkpoint.format == "pytorch_state_dict"
        assert detail.image_model.checkpoint.filename == "best.pt"
        assert detail.image_model.preprocessing.image_size == 32
        assert detail.image_model.provenance.dataset_fingerprint == FINGERPRINT
        assert detail.image_model.provenance.run_id == second.run_id
        assert detail.image_config is not None
        assert detail.image_config.architecture == "mobilenet_v3_small"
        assert detail.image_config.class_names == CLASSES
        assert detail.training_configuration["image"]["epochs"] == 2
        assert detail.image_evaluation is not None
        assert detail.image_evaluation.confusion_matrix == [[5, 0], [1, 4]]
        assert detail.hyperparameters["image_training"]["best_epoch"] == 1
        # No filesystem path leaks anywhere in the detail payload.
        assert str(store.tmp) not in detail.model_dump_json()


def test_load_image_model_for_inference(store):
    registered = _register(store)
    with store.factory() as db:
        loaded = load_image_model(db, store.owner_id, registered.version_id)
        assert loaded.architecture == "mobilenet_v3_small"
        assert loaded.class_names == CLASSES
        assert loaded.model.training is False
        with torch.no_grad():
            logits = loaded.model(torch.zeros(2, 3, 32, 32))
        assert logits.shape == (2, 2)
        probabilities = torch.softmax(logits, dim=1)
        assert probabilities.sum(dim=1).tolist() == pytest.approx([1.0, 1.0])


def test_ownership_and_tabular_guards(store):
    registered = _register(store)
    with store.factory() as db:
        # Another user: indistinguishable from missing.
        with pytest.raises(ImageModelError) as excinfo:
            load_image_model(db, store.other_id, registered.version_id)
        assert excinfo.value.status_code == 404
        assert registry.get_model_registry_detail(
            db, store.other_id, registered.version_id
        ) is None
        assert registry.get_model_registry_artifact_path(
            db, store.other_id, registered.version_id
        ) is None
        # Unknown id.
        with pytest.raises(ImageModelError) as excinfo:
            get_image_model_record(db, store.owner_id, str(uuid.uuid4()))
        assert excinfo.value.status_code == 404


def test_tampered_checkpoint_fails_closed(store):
    registered = _register(store)
    data = bytearray(registered.checkpoint_path.read_bytes())
    data[-1] ^= 0xFF
    registered.checkpoint_path.write_bytes(bytes(data))
    with store.factory() as db:
        with pytest.raises(ImageModelError, match="SHA-256|size"):
            load_image_model(db, store.owner_id, registered.version_id)
        with pytest.raises(ImageModelError):
            registry.get_model_registry_artifact_path(
                db, store.owner_id, registered.version_id
            )


def test_checkpoint_path_escape_and_swap_rejected(store):
    registered = _register(store)
    outside = store.tmp / "evil.pt"
    outside.write_bytes(registered.checkpoint_path.read_bytes())
    with store.factory() as db:
        version = db.get(ModelVersion, registered.version_id)
        version.artifact_uri = str(outside)
        db.commit()
        with pytest.raises(ImageModelError, match="path is invalid"):
            load_image_model(db, store.owner_id, registered.version_id)
        # Listing must not claim the escaped artifact is available.
        page = registry.list_model_registry(db, store.owner_id, modality="image")
        assert page.items[0].artifact_available is False

        # Another run's checkpoint directory is also out of bounds.
        other = _register(store)
        version = db.get(ModelVersion, registered.version_id)
        version.artifact_uri = str(other.checkpoint_path)
        db.commit()
        with pytest.raises(ImageModelError, match="path is invalid"):
            load_image_model(db, store.owner_id, registered.version_id)


def test_malicious_pickle_checkpoint_never_executes(store, tmp_path):
    """weights_only=True: a pickle payload with code must not run."""
    registered = _register(store)
    marker = tmp_path / "pwned"

    class Exploit:
        def __reduce__(self):
            import os

            return (os.system, (f"touch {marker}",))

    payload_path = registered.checkpoint_path
    torch.save(Exploit(), payload_path)
    # Forge metadata to match the new file so only weights_only can save us.
    digest = hashlib.sha256(payload_path.read_bytes()).hexdigest()
    with store.factory() as db:
        version = db.get(ModelVersion, registered.version_id)
        schema = dict(version.schema_json)
        image = dict(schema["image"])
        checkpoint = dict(image["checkpoint"])
        checkpoint["sha256"] = digest
        checkpoint["size_bytes"] = payload_path.stat().st_size
        image["checkpoint"] = checkpoint
        schema["image"] = image
        version.schema_json = schema
        db.commit()
        with pytest.raises(ImageModelError, match="could not be loaded safely"):
            load_image_model(db, store.owner_id, registered.version_id)
    assert not marker.exists()


def test_activate_deactivate_lifecycle(store):
    first = _register(store)
    with store.factory() as db:
        session = db.get(DatasetSession, first.session_id)
    second = _register(store, session=session)
    with store.factory() as db:
        promoted = registry.promote_model_version(
            db, store.owner_id, first.version_id
        )
        assert promoted.lifecycle_status == "production"
        promoted = registry.promote_model_version(
            db, store.owner_id, second.version_id
        )
        assert promoted.lifecycle_status == "production"
        # Family demotion: only one production version at a time.
        detail = registry.get_model_registry_detail(
            db, store.owner_id, first.version_id
        )
        assert detail.lifecycle_status == "candidate"

        archived = registry.archive_model_version(
            db, store.owner_id, second.version_id
        )
        assert archived.lifecycle_status == "archived"
        # Archived models cannot be loaded for inference...
        with pytest.raises(ImageModelError, match="Archived"):
            load_image_model(db, store.owner_id, second.version_id)
        # ...nor promoted before restore.
        with pytest.raises(registry.InvalidModelLifecycleTransition):
            registry.promote_model_version(db, store.owner_id, second.version_id)
        restored = registry.restore_model_version(
            db, store.owner_id, second.version_id
        )
        assert restored.lifecycle_status == "candidate"
        loaded = load_image_model(db, store.owner_id, second.version_id)
        assert loaded.class_names == CLASSES


def test_registration_rejects_unverified_checkpoint(store):
    config = _config()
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
            config_json={"execution_kind": "image_classification"},
        )
        model, _info = build_model(config.architecture, len(CLASSES))
        # Checkpoint outside MODEL_DIR/image/<run_id>/ must not register.
        stray = store.tmp / "stray" / "best.pt"
        checkpoint = save_checkpoint(
            model,
            stray,
            architecture=config.architecture,
            class_names=CLASSES,
            epoch=0,
            best_metric_name="val_loss",
            best_metric_value=0.5,
        )
        result = TrainingResult(
            history=[],
            checkpoint=checkpoint,
            checkpoint_path=stray,
            best_epoch=0,
            best_metric_name="val_loss",
            best_metric_value=0.5,
            stopped_early=False,
            class_names=list(CLASSES),
            split_provenance={},
            provenance={},
        )
        with pytest.raises(ImageModelError, match="path is invalid"):
            image_run_service.register_image_model(
                db, run=run, session=session, config=config, result=result
            )
        assert db.scalars(select(ModelVersion)).all() == []


def test_corrupt_metadata_surfaces_as_incompatible_not_crash(store):
    registered = _register(store)
    with store.factory() as db:
        version = db.get(ModelVersion, registered.version_id)
        version.schema_json = {"image": {"kind": "bogus"}}
        db.commit()
        detail = registry.get_model_registry_detail(
            db, store.owner_id, registered.version_id
        )
        assert detail is not None
        assert detail.image_model is None
        assert detail.dependency_compatibility == "incompatible"
        assert detail.artifact_available is False
        assert detail.probability_available is None
        with pytest.raises(ImageModelError, match="metadata is invalid"):
            load_image_model(db, store.owner_id, registered.version_id)
