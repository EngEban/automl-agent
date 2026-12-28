"""Phase 6: evaluation metrics correctness and run persistence."""
from __future__ import annotations

import io
import json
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
from app.db.models import Artifact, ModelVersion, RunEvent, User
from app.schemas.image_classification import (
    ImagePreprocessingConfig,
    ImageTrainingConfig,
)
from app.services import image_dataset_service as image_service
from app.services import image_run_service, session_service
from app.services.image_evaluation import (
    ImageEvaluationError,
    evaluate_predictions,
    evaluation_report_payload,
    training_curves,
)


def test_binary_metrics_known_values():
    # y_true: 0 0 1 1 1 ; preds: 0 1 1 1 0
    y_true = [0, 0, 1, 1, 1]
    y_prob = [
        [0.9, 0.1],
        [0.4, 0.6],
        [0.2, 0.8],
        [0.3, 0.7],
        [0.55, 0.45],
    ]
    summary = evaluate_predictions(
        y_true, y_prob, class_names=["cats", "dogs"], evaluated_on="test"
    )
    assert summary.accuracy == pytest.approx(3 / 5)
    assert summary.confusion_matrix == [[1, 1], [1, 2]]
    # cats: P=1/2 R=1/2 F1=1/2 ; dogs: P=2/3 R=2/3 F1=2/3
    assert summary.per_class["cats"].f1 == pytest.approx(0.5)
    assert summary.per_class["dogs"].precision == pytest.approx(2 / 3)
    assert summary.macro_f1 == pytest.approx((0.5 + 2 / 3) / 2)
    assert summary.weighted_f1 == pytest.approx((2 * 0.5 + 3 * (2 / 3)) / 5)
    assert summary.macro_precision == pytest.approx((0.5 + 2 / 3) / 2)
    assert summary.sample_count == 5
    assert summary.loss is not None and summary.loss > 0
    # Positive-class scores: pos .8,.7,.45 vs neg .1,.6 -> wins 5/6 pairs.
    assert summary.roc_auc == pytest.approx(5 / 6)
    assert summary.pr_auc is not None and 0 < summary.pr_auc <= 1
    assert summary.roc_curve[0].x == 0 and summary.roc_curve[-1].x == 1
    assert summary.pr_curve[-1].x == 1


def test_perfect_and_undefined_auc():
    perfect = evaluate_predictions(
        [0, 1, 0, 1],
        [[0.99, 0.01], [0.01, 0.99], [0.9, 0.1], [0.1, 0.9]],
        class_names=["a", "b"],
    )
    assert perfect.accuracy == 1.0
    assert perfect.roc_auc == 1.0
    assert perfect.pr_auc == 1.0
    single_class = evaluate_predictions(
        [1, 1], [[0.2, 0.8], [0.3, 0.7]], class_names=["a", "b"]
    )
    assert single_class.roc_auc is None  # no negatives: undefined
    assert single_class.per_class["a"].support == 0
    assert single_class.per_class["a"].recall == 0.0  # zero_division=0


def test_multiclass_macro_ovr_and_validation():
    y_true = [0, 1, 2, 0, 1, 2]
    y_prob = [
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.7, 0.2, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
    ]
    summary = evaluate_predictions(
        y_true, y_prob, class_names=["a", "b", "c"], evaluated_on="val"
    )
    assert summary.accuracy == 1.0
    assert summary.macro_f1 == 1.0
    assert summary.roc_auc == 1.0  # macro one-vs-rest
    assert summary.roc_curve == []  # curves are binary-only by design
    with pytest.raises(ImageEvaluationError):
        evaluate_predictions([0], [[0.5, 0.5]], class_names=["a", "b", "c"])
    with pytest.raises(ImageEvaluationError):
        evaluate_predictions([], [], class_names=["a", "b"])
    with pytest.raises(ImageEvaluationError):
        evaluate_predictions([0], [[1.5, -0.5]], class_names=["a", "b"])


def test_training_curves_and_report_payload():
    history = [
        {"epoch": 0, "train_loss": 1.0, "train_accuracy": 0.5,
         "val_loss": 0.9, "val_accuracy": 0.6, "is_best": False},
        {"epoch": 1, "train_loss": 0.5, "train_accuracy": 0.8,
         "val_loss": 0.7, "val_accuracy": 0.75, "is_best": True},
    ]
    curves = training_curves(history)
    assert curves["epochs"] == [0, 1]
    assert curves["val_loss"] == [0.9, 0.7]
    assert curves["best_epoch"] == 1
    summary = evaluate_predictions(
        [0, 1], [[0.9, 0.1], [0.1, 0.9]], class_names=["cats", "dogs"]
    )
    payload = evaluation_report_payload(
        summary=summary, history=history, run_id="r1", session_id="s1",
        architecture="resnet18", model_version_id="m1",
    )
    assert payload["kind"] == "image_classification_evaluation"
    assert payload["evaluation"]["confusion_matrix"] == [[1, 0], [0, 1]]
    assert payload["training_curves"]["best_epoch"] == 1


# ---------------------------------------------------------------- run linkage


class _FakeLease:
    def __init__(self, *_args, **_kwargs):
        pass

    def acquire(self):
        return True

    def start_heartbeat(self):
        return None

    def renew_once(self):
        return True

    def close(self):
        return None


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
        owner = User(email="eval-owner@example.test", hashed_password="x")
        db.add(owner)
        db.commit()
        owner_id = owner.id
    storage = tmp_path / "storage"
    sessions = storage / "sessions"
    sessions.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "MODEL_DIR", storage / "models")
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(session_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(image_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(image_run_service, "SESSIONS_DIR", sessions)
    return SimpleNamespace(
        factory=factory, owner_id=owner_id, sessions=sessions, tmp=tmp_path
    )


def test_run_persists_evaluation_metrics_artifact_and_event(store, monkeypatch):
    pytest.importorskip("torch")
    entries = {}
    for class_name, base in (("cats", (220, 40, 40)), ("dogs", (40, 40, 220))):
        for index in range(12):
            buffer = io.BytesIO()
            color = tuple(min(255, c + index * 2) for c in base)
            Image.new("RGB", (40, 40), color).save(buffer, format="PNG")
            entries[f"{class_name}/{index:03d}.png"] = buffer.getvalue()
    archive = store.tmp / "pets.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, data in entries.items():
            bundle.writestr(name, data)
    with store.factory() as db:
        session = image_service.create_image_session_from_zip(
            db, user_id=store.owner_id, name="pets",
            archive_path=archive, original_filename="pets.zip",
        )
        stored = crud.get_session(db, session.id)
        run = image_run_service.queue_image_training_run(
            db,
            session=stored,
            user_id=store.owner_id,
            config=ImageTrainingConfig(
                architecture="mobilenet_v3_small",
                epochs=1,
                batch_size=8,
                preprocessing=ImagePreprocessingConfig(image_size=32),
            ),
        )
        run_id, session_id = run.id, session.id

    from app.tasks import image_tasks

    monkeypatch.setattr(image_tasks, "SessionLocal", store.factory)
    monkeypatch.setattr(image_tasks, "RunExecutionLease", _FakeLease)
    monkeypatch.setattr(
        image_tasks, "is_cancellation_requested", lambda _run_id: False
    )
    outcome = image_tasks.run_image_training_task.run(run_id)
    assert outcome["status"] == "success"

    with store.factory() as db:
        run = crud.get_run(db, run_id)
        assert run.status == "succeeded"
        version = db.scalars(select(ModelVersion)).one()
        evaluation = version.metrics_json["image"]
        assert evaluation["evaluated_on"] == "test"
        assert evaluation["class_names"] == ["cats", "dogs"]
        assert len(evaluation["confusion_matrix"]) == 2
        assert sum(sum(row) for row in evaluation["confusion_matrix"]) == (
            evaluation["sample_count"]
        )
        assert version.metrics_json["accuracy"] == evaluation["accuracy"]
        # Selection metrics come from validation only; test stays final.
        selection = version.metrics_json["image_selection"]
        assert selection["evaluated_on"] == "val"
        assert selection["selection_split"] == "val"
        assert evaluation["selection_split"] == "val"
        assert evaluation["evaluation_is_selection_split"] is False
        assert set(evaluation["per_class"]) == {"cats", "dogs"}
        artifact = db.scalars(select(Artifact)).one()
        assert artifact.artifact_type == "image_evaluation"
        assert artifact.session_id == session_id
        assert artifact.meta["run_id"] == run_id
        document = json.loads(Path(artifact.file_path).read_text())
        assert document["evaluation"]["accuracy"] == evaluation["accuracy"]
        assert document["training_curves"]["epochs"] == [0]
        events = db.scalars(
            select(RunEvent).where(RunEvent.run_id == run_id)
            .order_by(RunEvent.sequence)
        ).all()
        types = [event.event_type for event in events]
        assert "image.evaluation" in types
        eval_event = next(e for e in events if e.event_type == "image.evaluation")
        assert eval_event.payload["confusion_matrix"] == (
            evaluation["confusion_matrix"]
        )
        assert eval_event.payload["training_curves"]["val_loss"]
        assert eval_event.payload["selection_split"] == "val"
        assert eval_event.payload["selection"]["evaluated_on"] == "val"
        assert eval_event.payload["selection"]["macro_f1"] == selection["macro_f1"]
        assert types[-1] == "run.succeeded"
        final_payload = events[-1].payload
        assert final_payload["evaluation"]["accuracy"] == evaluation["accuracy"]
        assert final_payload["artifact_id"] == artifact.id
