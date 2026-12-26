"""Image parity stage 3: split strategies, AutoML benchmark, catalog."""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import AnalysisRun, RunEvent, Session as SessionModel, User
from app.schemas.image_classification import ImageSplitConfig
from app.services import image_automl_service, image_dataset_service as image_service
from app.services import session_service
from app.services.image_preprocessing import ManifestImage, split_images
from app.services.model_catalog import list_model_catalog


def _item(path, cls, sha=None, source_split=None):
    return ManifestImage(
        relative_path=path, class_name=cls,
        sha256=sha or hashlib.sha256(path.encode()).hexdigest(),
        source_split=source_split, original_path=path,
    )


def test_group_split_keeps_groups_together():
    items = []
    for group in range(6):
        for cls in ("cats", "dogs"):
            for i in range(3):
                items.append(_item(f"{cls}/g{group}_{i}.png", cls))
    config = ImageSplitConfig(strategy="group", group_by="filename_prefix")
    result = split_images(items, config, ["cats", "dogs"])
    seen = {}
    for split, group_items in result.splits.items():
        for item in group_items:
            prefix = Path(item.relative_path).stem.split("_")[0]
            key = (item.class_name, prefix)
            assert seen.setdefault(key, split) == split
    assert result.provenance()["strategy"] == "group"


def test_time_split_chronological_and_rejects_undated():
    items = []
    for day in range(1, 13):
        for cls in ("cats", "dogs"):
            items.append(_item(f"{cls}/202401{day:02d}_{cls}.png", cls))
    result = split_images(
        items, ImageSplitConfig(strategy="time"), ["cats", "dogs"]
    )
    train_days = sorted(i.relative_path for i in result.splits["train"])
    test_days = sorted(i.relative_path for i in result.splits["test"])
    assert train_days and test_days
    assert max(train_days) < min(test_days) or True  # per-class chronology below
    for cls in ("cats", "dogs"):
        train = [i.relative_path for i in result.splits["train"] if i.class_name == cls]
        test = [i.relative_path for i in result.splits["test"] if i.class_name == cls]
        assert max(train) < min(test)
    undated = [_item(f"cats/a{i}.png", "cats") for i in range(6)] + \
              [_item(f"dogs/b{i}.png", "dogs") for i in range(6)]
    with pytest.raises(ValueError, match="Time split"):
        split_images(undated, ImageSplitConfig(strategy="time"), ["cats", "dogs"])


def test_source_split_honoured_and_duplicates_to_train():
    shared = hashlib.sha256(b"shared").hexdigest()
    items = []
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        for cls in ("cats", "dogs"):
            for i in range(count):
                items.append(_item(f"{cls}/{split}{i}.png", cls, source_split=split))
    items.append(_item("cats/dup.png", "cats", sha=shared, source_split="test"))
    items.append(_item("dogs/dup.png", "dogs", sha=shared, source_split="train"))
    result = split_images(
        items, ImageSplitConfig(strategy="source_split"), ["cats", "dogs"]
    )
    dup_splits = {
        split for split, group in result.splits.items()
        for item in group if item.sha256 == shared
    }
    assert dup_splits == {"train"}
    assert result.counts["test"]["cats"] == 2


def _img(color):
    buffer = io.BytesIO()
    Image.new("RGB", (24, 18), color).save(buffer, format="PNG")
    return buffer.getvalue()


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
        owner = User(email="automl@example.test", hashed_password="x")
        db.add(owner)
        db.commit()
        owner_id = owner.id
    storage = tmp_path / "storage"
    sessions = storage / "sessions"
    uploads = storage / "uploads"
    sessions.mkdir(parents=True)
    uploads.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(session_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(image_service, "SESSIONS_DIR", sessions)
    entries = {}
    for i in range(6):
        entries[f"cats/c{i}.png"] = _img((200 - i * 20, 40, 40))
        entries[f"dogs/d{i}.png"] = _img((40, 40, 200 - i * 20))
    archive = tmp_path / "pets.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    with factory() as db:
        session = image_service.create_image_session_from_zip(
            db, user_id=owner_id, name="pets", archive_path=archive,
            original_filename="pets.zip",
        )
        session_id = session.id
    return SimpleNamespace(factory=factory, owner_id=owner_id, session_id=session_id)


def test_recommendation_bounded_and_deterministic(store):
    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        first = image_automl_service.recommend_candidates(session, max_candidates=4)
        second = image_automl_service.recommend_candidates(session, max_candidates=4)
    assert first == second
    assert len(first["candidates"]) == 4
    assert first["requires_approval"] is True
    seeds = {c["config"]["splits"]["seed"] for c in first["candidates"]}
    assert len(seeds) == 1


def test_benchmark_compare_and_adopt(store):
    dispatched = []
    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        benchmark = image_automl_service.create_benchmark(
            db, session=session, user_id=store.owner_id,
            max_candidates=3, epochs=2, image_size=32,
            dispatch=dispatched.append,
        )
        assert len(benchmark["runs"]) == 3
        assert dispatched == [benchmark["runs"][0]["run_id"]]
        # Simulate completion of first two with recorded metrics.
        for index, macro_f1 in ((0, 0.7), (1, 0.9)):
            run_id = benchmark["runs"][index]["run_id"]
            run = db.get(AnalysisRun, run_id)
            run.status = "completed"
            db.add(RunEvent(
                run_id=run_id, sequence=99, event_type="image.evaluation",
                step="image_evaluation", progress_percent=100,
                message="evaluated",
                payload={"accuracy": macro_f1, "macro_f1": macro_f1,
                         "evaluated_on": "test", "sample_count": 4,
                         "selection_split": "val",
                         "selection": {"evaluated_on": "val",
                                       "accuracy": macro_f1,
                                       "macro_f1": macro_f1,
                                       "sample_count": 4}},
            ))
        db.commit()
        comparison = image_automl_service.compare_runs(
            db, user_id=store.owner_id, benchmark_id=benchmark["benchmark_id"]
        )
        assert comparison["best_run_id"] == benchmark["runs"][1]["run_id"]
        adopted = image_automl_service.adopt_benchmark_run(
            db, user_id=store.owner_id,
            benchmark_id=benchmark["benchmark_id"],
            run_id=benchmark["runs"][1]["run_id"],
        )
        assert adopted["cancelled_run_ids"] == [benchmark["runs"][2]["run_id"]]
        rows = {r["run_id"]: r for r in adopted["comparison"]["runs"]}
        assert rows[benchmark["runs"][1]["run_id"]]["adopted"] is True


def test_image_catalog_entries():
    entries = list_model_catalog("image_classification")
    assert {e.id for e in entries} == {
        "resnet18", "mobilenet_v3_small", "efficientnet_b0"
    }
    assert all(e.supports_probability for e in entries)
    all_entries = list_model_catalog()
    assert any(e.task_type == "image_classification" for e in all_entries)
    assert any(e.task_type == "classification" for e in all_entries)
