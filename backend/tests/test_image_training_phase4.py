"""Phase 4: image training engine, checkpointing, run lifecycle."""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db import crud
from app.db.base import Base
from app.db.models import ModelVersion, RunEvent, User
from app.schemas.image_classification import (
    ImagePreprocessingConfig,
    ImageSplitConfig,
    ImageTrainingConfig,
)
from app.services import image_dataset_service as image_service
from app.services import image_run_service, session_service
from app.services.image_preprocessing import ManifestImage
from app.services.image_training import (
    EarlyStopper,
    ImageTrainingError,
    TrainingCancelled,
    backbone_frozen_for_epoch,
    balanced_class_weights,
    validate_training_config,
)

torch = pytest.importorskip("torch", reason="torch CPU wheel not installed")


def _tiny_config(**overrides) -> ImageTrainingConfig:
    values = dict(
        architecture="mobilenet_v3_small",
        epochs=2,
        batch_size=8,
        learning_rate=1e-3,
        preprocessing=ImagePreprocessingConfig(image_size=32),
        splits=ImageSplitConfig(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15),
    )
    values.update(overrides)
    return ImageTrainingConfig(**values)


def _synthetic_dataset(root: Path, per_class=12, classes=("cats", "dogs")):
    items = []
    colors = {"cats": (220, 40, 40), "dogs": (40, 40, 220), "birds": (40, 200, 40)}
    for class_name in classes:
        class_dir = root / class_name
        class_dir.mkdir(parents=True)
        base = colors[class_name]
        for index in range(per_class):
            color = tuple(min(255, channel + index * 2) for channel in base)
            path = class_dir / f"{index:03d}.png"
            Image.new("RGB", (40, 40), color).save(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            items.append(
                ManifestImage(f"{class_name}/{index:03d}.png", class_name, digest)
            )
    return items


# ---------------------------------------------------------------- pure logic


def test_early_stopper_patience_and_min_delta():
    stopper = EarlyStopper(patience=2, min_delta=0.01)
    assert stopper.update(0, 1.0) == (True, False)
    assert stopper.update(1, 0.995) == (False, False)  # within min_delta
    assert stopper.update(2, 0.98) == (True, False)
    assert stopper.update(3, 0.995) == (False, False)
    assert stopper.update(4, 0.996) == (False, True)
    assert stopper.best_epoch == 2
    with pytest.raises(ImageTrainingError):
        stopper.update(5, float("nan"))


def test_balanced_class_weights_and_mode_schedule():
    weights = balanced_class_weights([30, 10])
    assert weights[1] > weights[0]
    assert sum(weights) / len(weights) == pytest.approx(1.0)
    transfer = _tiny_config(training_mode="transfer", freeze_backbone_epochs=1)
    assert backbone_frozen_for_epoch(transfer, 0) is True
    assert backbone_frozen_for_epoch(transfer, 1) is False
    extraction = _tiny_config(training_mode="feature_extraction")
    assert all(backbone_frozen_for_epoch(extraction, e) for e in range(5))
    fine = _tiny_config(training_mode="fine_tuning", freeze_backbone_epochs=2)
    assert not any(backbone_frozen_for_epoch(fine, e) for e in range(5))


def test_limits_and_pretrained_identifier_are_enforced():
    with pytest.raises(ImageTrainingError, match="epochs"):
        validate_training_config(
            _tiny_config(epochs=settings.IMAGE_TRAIN_MAX_EPOCHS + 1),
            class_names=["cats", "dogs"],
            total_images=24,
        )
    with pytest.raises(ImageTrainingError, match="batch_size"):
        validate_training_config(
            _tiny_config(batch_size=settings.IMAGE_TRAIN_MAX_BATCH_SIZE + 1),
            class_names=["cats", "dogs"],
            total_images=24,
        )
    with pytest.raises(ImageTrainingError, match="Unknown pretrained"):
        validate_training_config(
            _tiny_config(
                architecture="resnet18",
                pretrained=True,
                pretrained_weights="ResNet18_Weights.IMAGENET1K_V99",
            ),
            class_names=["cats", "dogs"],
            total_images=24,
        )
    # Known identifier passes validation (download only on explicit opt-in).
    validate_training_config(
        _tiny_config(
            architecture="resnet18",
            pretrained=True,
            pretrained_weights="ResNet18_Weights.IMAGENET1K_V1",
        ),
        class_names=["cats", "dogs"],
        total_images=24,
    )


# ---------------------------------------------------------------- torch engine


@pytest.mark.parametrize(
    "architecture", ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]
)
def test_build_model_replaces_head_for_binary_and_multiclass(architecture):
    from app.services.image_training import build_model, set_backbone_frozen

    for num_classes in (2, 5):
        model, info = build_model(architecture, num_classes)
        assert info == {
            "requested": False,
            "weights": None,
            "loaded": False,
            "fallback_reason": None,
        }
        with torch.no_grad():
            logits = model(torch.zeros(2, 3, 32, 32))
        assert logits.shape == (2, num_classes)
        counts = set_backbone_frozen(model, architecture, True)
        assert counts["frozen_params"] > counts["trainable_params"] > 0
        counts = set_backbone_frozen(model, architecture, False)
        assert counts["frozen_params"] == 0


def test_synthetic_training_checkpoint_roundtrip(tmp_path):
    from app.services.image_training import (
        build_model,
        load_checkpoint,
        sha256_file,
        train_image_classifier,
    )

    items = _synthetic_dataset(tmp_path / "images")
    epochs_seen = []
    result = train_image_classifier(
        items=items,
        images_root=tmp_path / "images",
        class_names=["cats", "dogs"],
        config=_tiny_config(),
        checkpoint_path=tmp_path / "best.pt",
        on_epoch=epochs_seen.append,
    )
    assert len(result.history) == 2
    assert len(epochs_seen) == 2
    assert all(record.val_loss is not None for record in result.history)
    assert result.best_metric_name == "val_macro_f1"  # ML-12
    assert result.checkpoint.format == "pytorch_state_dict"
    assert result.checkpoint.sha256 == sha256_file(tmp_path / "best.pt")
    assert result.checkpoint.size_bytes == (tmp_path / "best.pt").stat().st_size
    assert result.provenance["pretrained"]["requested"] is False
    assert sum(result.split_provenance["counts"]["train"].values()) >= 12

    model, _ = build_model("mobilenet_v3_small", 2)
    load_checkpoint(
        model, tmp_path / "best.pt", expected_sha256=result.checkpoint.sha256
    )
    with pytest.raises(ImageTrainingError, match="SHA-256"):
        load_checkpoint(model, tmp_path / "best.pt", expected_sha256="0" * 64)


def test_training_cancellation_and_feature_extraction(tmp_path):
    from app.services.image_training import train_image_classifier

    items = _synthetic_dataset(tmp_path / "images")
    with pytest.raises(TrainingCancelled):
        train_image_classifier(
            items=items,
            images_root=tmp_path / "images",
            class_names=["cats", "dogs"],
            config=_tiny_config(epochs=3),
            checkpoint_path=tmp_path / "cancelled.pt",
            should_cancel=lambda: True,
        )
    result = train_image_classifier(
        items=items,
        images_root=tmp_path / "images",
        class_names=["cats", "dogs"],
        config=_tiny_config(
            epochs=1,
            training_mode="feature_extraction",
            optimizer="sgd",
            loss="focal",
            class_weighting="balanced",
            label_smoothing=0.1,
        ),
        checkpoint_path=tmp_path / "frozen.pt",
    )
    assert result.history[0].backbone_frozen is True
    assert result.provenance["class_weights"] is not None


def test_early_stopping_stops_training(tmp_path):
    from app.services.image_training import train_image_classifier

    items = _synthetic_dataset(tmp_path / "images")
    result = train_image_classifier(
        items=items,
        images_root=tmp_path / "images",
        class_names=["cats", "dogs"],
        config=_tiny_config(
            epochs=10,
            early_stopping_patience=1,
            early_stopping_min_delta=100.0,  # nothing can "improve" after epoch 0
        ),
        checkpoint_path=tmp_path / "early.pt",
    )
    assert result.stopped_early is True
    assert len(result.history) == 2
    assert result.best_epoch == 0


# ---------------------------------------------------------------- run lifecycle


class _FakeLease:
    def __init__(self, *_args, **_kwargs):
        self.closed = False

    def acquire(self):
        return True

    def start_heartbeat(self):
        return None

    def renew_once(self):
        return True

    def close(self):
        self.closed = True


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="train-owner@example.test", hashed_password="x")
        db.add(owner)
        db.commit()
        owner_id = owner.id
    storage = tmp_path / "storage"
    sessions = storage / "sessions"
    sessions.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "MODEL_DIR", storage / "models")
    monkeypatch.setattr(session_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(image_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(image_run_service, "SESSIONS_DIR", sessions)
    return SimpleNamespace(
        factory=factory, owner_id=owner_id, sessions=sessions, tmp=tmp_path
    )


def _image_session(store, per_class=12):
    entries = {}
    for class_name, base in (("cats", (220, 40, 40)), ("dogs", (40, 40, 220))):
        for index in range(per_class):
            buffer = io.BytesIO()
            color = tuple(min(255, c + index * 2) for c in base)
            Image.new("RGB", (40, 40), color).save(buffer, format="PNG")
            entries[f"{class_name}/{index:03d}.png"] = buffer.getvalue()
    archive = store.tmp / "pets.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, data in entries.items():
            bundle.writestr(name, data)
    with store.factory() as db:
        return image_service.create_image_session_from_zip(
            db,
            user_id=store.owner_id,
            name="pets",
            archive_path=archive,
            original_filename="pets.zip",
        )


def _queue(store, config=None):
    session = _image_session(store)
    dispatched = []
    with store.factory() as db:
        stored = crud.get_session(db, session.id)
        run = image_run_service.queue_image_training_run(
            db,
            session=stored,
            user_id=store.owner_id,
            config=config or _tiny_config(epochs=1),
            dispatch=dispatched.append,
        )
        run_id = run.id
    assert dispatched == [run_id]
    return session.id, run_id


def _patch_task(store, monkeypatch, *, cancelled=False):
    from app.tasks import image_tasks

    monkeypatch.setattr(image_tasks, "SessionLocal", store.factory)
    monkeypatch.setattr(image_tasks, "RunExecutionLease", _FakeLease)
    monkeypatch.setattr(
        image_tasks, "is_cancellation_requested", lambda _run_id: cancelled
    )
    return image_tasks


def test_queue_snapshot_pins_classes_and_fingerprint(store):
    session_id, run_id = _queue(store)
    with store.factory() as db:
        run = crud.get_run(db, run_id)
        assert run.status == "queued"
        assert run.config_json["execution_kind"] == "image_classification"
        assert run.config_json["image"]["class_names"] == ["cats", "dogs"]
        assert len(run.config_json["image"]["dataset_fingerprint"]) == 64
        events = db.scalars(
            select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.sequence)
        ).all()
        assert [event.event_type for event in events] == ["run.created", "run.queued"]
    assert session_id


def test_celery_task_trains_registers_model_and_emits_history(store, monkeypatch):
    _session_id, run_id = _queue(store)
    image_tasks = _patch_task(store, monkeypatch)
    outcome = image_tasks.run_image_training_task.run(run_id)
    assert outcome["status"] == "success"
    with store.factory() as db:
        run = crud.get_run(db, run_id)
        assert run.status == "succeeded"
        assert run.user_response_json["outcome"] == "completed"
        events = db.scalars(
            select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.sequence)
        ).all()
        types = [event.event_type for event in events]
        assert "image.training_started" in types
        assert "image.epoch" in types
        assert types[-1] == "run.succeeded"
        epoch_event = next(e for e in events if e.event_type == "image.epoch")
        assert epoch_event.payload["history"]["epoch"] == 0
        version = db.scalars(select(ModelVersion)).one()
        assert version.modality == "image"
        assert version.model_name == "mobilenet_v3_small"
        assert version.lifecycle_status == "candidate"
        assert version.schema_json["image"]["checkpoint"]["format"] == (
            "pytorch_state_dict"
        )
        assert Path(version.artifact_uri).is_file()
        assert version.parameters_json["image_training"]["history"]


def test_celery_task_cancellation_registers_no_model(store, monkeypatch):
    _session_id, run_id = _queue(store)
    image_tasks = _patch_task(store, monkeypatch, cancelled=True)
    outcome = image_tasks.run_image_training_task.run(run_id)
    assert outcome["status"] == "cancelled"
    with store.factory() as db:
        assert crud.get_run(db, run_id).status == "cancelled"
        assert db.scalars(select(ModelVersion)).all() == []


def test_celery_task_failure_finalizes_run(store, monkeypatch):
    _session_id, run_id = _queue(store)
    image_tasks = _patch_task(store, monkeypatch)

    def boom(**_kwargs):
        raise RuntimeError("synthetic training failure")

    monkeypatch.setattr(image_tasks, "train_image_classifier", boom)
    outcome = image_tasks.run_image_training_task.run(run_id)
    assert outcome["status"] == "failed"
    with store.factory() as db:
        run = crud.get_run(db, run_id)
        assert run.status == "failed"
        assert run.error_code == "image_training_failed"
        assert db.scalars(select(ModelVersion)).all() == []


def test_image_task_registered_with_celery_app():
    from app.tasks.image_tasks import run_image_training_task
    from app.worker.worker import celery_app

    assert "app.tasks.image_tasks" in celery_app.conf.include
    assert celery_app.tasks["run_image_training_task"].name == (
        run_image_training_task.name
    )
