"""Regression tests for the image ML critical fixes.

1. Test-set leakage: selection (benchmark best, adaptive objective)
   uses validation macro-F1 only; test is a final report.
2. Resume across the backbone-unfreeze boundary.
3. Adaptive trials refuse dataset/version drift; ensure_current_version
   does not trust a stale fingerprint.
4. Exact duplicates never leak across group/time splits.
"""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import AnalysisRun, RunEvent, Session as SessionModel, User
from app.schemas.image_classification import ImageSplitConfig
from app.services import image_automl_service
from app.services.image_run_service import ImageRunError


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False}, poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        yield session


def _owner_and_session(db, *, fingerprint="a" * 64):
    owner = User(email="ml@example.test", hashed_password="x")
    db.add(owner)
    db.flush()
    session = SessionModel(
        user_id=owner.id, name="pets", modality="image",
        source_type="image_zip", source_path="pets.zip",
        dataset_meta={"image": {"dataset_fingerprint": fingerprint}},
    )
    db.add(session)
    db.commit()
    return owner, session


def _run(db, owner, session, *, benchmark_id="bench-1", index=0,
         status="completed", extra_config=None):
    config = {
        "execution_kind": "image_classification",
        "image_benchmark": {"benchmark_id": benchmark_id,
                            "candidate_index": index},
    }
    if extra_config:
        config.update(extra_config)
    run = AnalysisRun(
        session_id=session.id, requested_by=owner.id,
        status=status, config_json=config,
    )
    db.add(run)
    db.flush()
    return run


def _evaluation_event(db, run, *, test_f1, val_f1=None):
    payload = {"accuracy": test_f1, "macro_f1": test_f1,
               "evaluated_on": "test", "sample_count": 10}
    if val_f1 is not None:
        payload["selection_split"] = "val"
        payload["selection"] = {"evaluated_on": "val", "accuracy": val_f1,
                                "macro_f1": val_f1, "sample_count": 8}
    db.add(RunEvent(run_id=run.id, sequence=99,
                    event_type="image.evaluation", payload=payload))


# --- 1. Selection never uses the test split -------------------------------

def test_benchmark_best_ranks_validation_not_test(db):
    owner, session = _owner_and_session(db)
    test_winner = _run(db, owner, session, index=0)
    val_winner = _run(db, owner, session, index=1)
    _evaluation_event(db, test_winner, test_f1=0.99, val_f1=0.50)
    _evaluation_event(db, val_winner, test_f1=0.10, val_f1=0.80)
    db.commit()

    comparison = image_automl_service.compare_runs(
        db, user_id=owner.id, benchmark_id="bench-1")

    assert comparison["best_run_id"] == str(val_winner.id)
    assert comparison["selection_split"] == "val"
    assert comparison["selection_metric"] == "macro_f1"
    rows = {r["run_id"]: r for r in comparison["runs"]}
    # M3: test headline hidden until adoption.
    assert rows[str(test_winner.id)]["metrics"]["macro_f1"] is None
    assert rows[str(test_winner.id)]["metrics"]["test_metrics_hidden_until_adoption"] is True
    assert rows[str(test_winner.id)]["metrics"]["selection_macro_f1"] == 0.50
    assert rows[str(val_winner.id)]["metrics"]["selection_split"] == "val"


def test_legacy_test_only_metrics_are_never_ranked(db):
    owner, session = _owner_and_session(db)
    legacy = _run(db, owner, session, index=0)
    _evaluation_event(db, legacy, test_f1=0.99, val_f1=None)
    db.commit()

    comparison = image_automl_service.compare_runs(
        db, user_id=owner.id, benchmark_id="bench-1")

    assert comparison["best_run_id"] is None
    row = comparison["runs"][0]
    assert row["metrics"]["selection_macro_f1"] is None
    assert row["metrics"]["selection_split"] is None


def test_selection_value_ignores_test_headline():
    metrics = {"macro_f1": 0.99, "evaluated_on": "test"}
    assert image_automl_service._selection_value(metrics) is None
    metrics["selection"] = {"evaluated_on": "test", "macro_f1": 0.99}
    assert image_automl_service._selection_value(metrics) is None
    metrics["selection"] = {"evaluated_on": "val", "macro_f1": 0.42}
    assert image_automl_service._selection_value(metrics) == 0.42


def test_benchmark_and_adaptive_require_validation_split(db):
    owner, session = _owner_and_session(db)
    no_val = ImageSplitConfig(train_ratio=0.85, val_ratio=0.0, test_ratio=0.15)
    with pytest.raises(ImageRunError, match="validation"):
        image_automl_service.create_benchmark(
            db, session=session, user_id=owner.id, splits=no_val)
    with pytest.raises(ImageRunError, match="validation"):
        image_automl_service.create_adaptive_search(
            db, session=session, user_id=owner.id, splits=no_val)


# --- 2. Resume across the backbone-unfreeze boundary ----------------------

def _tiny_dataset(root):
    import hashlib

    from PIL import Image

    from app.services.image_preprocessing import ManifestImage

    items = []
    for class_name, color in (("cats", (220, 40, 40)), ("dogs", (40, 40, 220))):
        directory = root / class_name
        directory.mkdir(parents=True)
        for index in range(10):
            path = directory / f"{index}.png"
            Image.new("RGB", (40, 40),
                      tuple(min(255, c + index) for c in color)).save(path)
            items.append(ManifestImage(
                f"{class_name}/{index}.png", class_name,
                hashlib.sha256(path.read_bytes()).hexdigest()))
    return items


def test_resume_across_unfreeze_boundary(tmp_path):
    pytest.importorskip("torch")
    from app.schemas.image_classification import (
        ImagePreprocessingConfig, ImageTrainingConfig,
    )
    from app.services.image_training import (
        TrainingCancelled, resume_checkpoint_path, train_image_classifier,
    )

    items = _tiny_dataset(tmp_path / "images")
    config = ImageTrainingConfig(
        architecture="mobilenet_v3_small", epochs=4, batch_size=8,
        training_mode="transfer", freeze_backbone_epochs=2,
        preprocessing=ImagePreprocessingConfig(image_size=32),
        splits=ImageSplitConfig(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15),
        class_names=["cats", "dogs"], dataset_fingerprint="b" * 64,
    )
    checkpoint = tmp_path / "run1" / "best.pt"
    # Interrupt after epoch index 1 (the last frozen epoch): the saved
    # optimizer state is head-only-shaped in legacy runs, and resume
    # starts at epoch 2 with the backbone unfrozen.
    cancelled = {"value": False}
    with pytest.raises(TrainingCancelled):
        train_image_classifier(
            items=items, images_root=tmp_path / "images",
            class_names=["cats", "dogs"], config=config,
            checkpoint_path=checkpoint,
            on_epoch=lambda record: cancelled.update(
                value=record.epoch >= 1),
            should_cancel=lambda: cancelled["value"],
        )
    resume = resume_checkpoint_path(checkpoint)
    result = train_image_classifier(
        items=items, images_root=tmp_path / "images",
        class_names=["cats", "dogs"], config=config,
        checkpoint_path=tmp_path / "run2" / "best.pt", resume_from=resume,
    )
    assert [record.epoch for record in result.history] == [0, 1, 2, 3]
    assert [record.backbone_frozen for record in result.history] == [
        True, True, False, False]
    assert result.provenance["resumed_from_epoch"] == 2


def test_legacy_optimizer_state_migrates_to_fixed_groups():
    torch = pytest.importorskip("torch")
    from app.schemas.image_classification import ImageTrainingConfig
    from app.services.image_training import (
        ImageTrainingError, build_model, build_optimizer,
        load_optimizer_state, set_backbone_frozen,
    )

    config = ImageTrainingConfig(architecture="resnet18", epochs=2)
    model, _info = build_model("resnet18", 2)
    set_backbone_frozen(model, "resnet18", True)
    legacy = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss = model(torch.randn(2, 3, 32, 32)).sum()
    loss.backward()
    legacy.step()
    legacy_state = legacy.state_dict()
    assert len(legacy_state["param_groups"]) == 1

    fresh, _info = build_model("resnet18", 2)
    optimizer = build_optimizer(fresh, config, "resnet18")
    assert [g["group_name"] for g in optimizer.param_groups] == [
        "backbone", "head"]
    load_optimizer_state(optimizer, legacy_state,
                         model=fresh, architecture="resnet18")
    head_params = optimizer.param_groups[1]["params"]
    assert all(optimizer.state[p] for p in head_params)
    assert all(not optimizer.state[p]
               for p in optimizer.param_groups[0]["params"])

    bogus = {"state": {}, "param_groups": [{"params": [0, 1, 2]}]}
    with pytest.raises(ImageTrainingError, match="incompatible"):
        load_optimizer_state(optimizer, bogus,
                             model=fresh, architecture="resnet18")


# --- 3. Adaptive trials refuse dataset/version drift ----------------------

def _image_meta(fingerprint):
    return {"image": {
        "classes": [{"name": "cats", "count": 10},
                    {"name": "dogs", "count": 10}],
        "total_images": 20, "total_bytes": 1000, "imbalance_ratio": 1.0,
        "dataset_fingerprint": fingerprint,
    }}


def _adaptive_run(db, owner, session, *, search_id, fingerprint="a" * 64,
                  version_id=None):
    from datetime import datetime, timedelta, timezone

    search = {
        "search_id": search_id, "state": "running", "max_trials": 4,
        "epochs": 2, "image_size": 32, "seed": 42, "splits": None,
        "dataset_fingerprint": fingerprint,
        "dataset_version_id": version_id,
        "deadline": (datetime.now(timezone.utc)
                     + timedelta(hours=1)).isoformat(),
        "trial_index": 0, "params": {},
    }
    run = _run(db, owner, session, benchmark_id=search_id, extra_config={
        "image_adaptive_search": search,
    })
    config = dict(run.config_json)
    config["image_benchmark"] = {
        "benchmark_id": search_id, "candidate_index": 0,
        "dataset_fingerprint": fingerprint,
    }
    run.config_json = config
    db.commit()
    return run


def test_ensure_current_version_rejects_stale_fingerprint(db):
    from app.services import dataset_version_service

    owner, session = _owner_and_session(db)
    session.dataset_meta = _image_meta("a" * 64)
    db.commit()
    first = dataset_version_service.ensure_current_version(db, session)
    db.commit()
    assert first.fingerprint == "a" * 64 and first.version_number == 1
    # Same fingerprint: trusted, no spurious version.
    assert dataset_version_service.ensure_current_version(
        db, session).id == first.id
    # Content drift: stale row must not be trusted as current.
    session.dataset_meta = _image_meta("b" * 64)
    db.commit()
    second = dataset_version_service.ensure_current_version(db, session)
    db.commit()
    assert second.id != first.id
    assert second.fingerprint == "b" * 64
    assert second.version_number == 2
    assert str(second.parent_version_id) == str(first.id)
    assert str(session.current_dataset_version_id) == str(second.id)
    assert dataset_version_service.ensure_current_version(
        db, session).id == second.id


def test_advance_stops_on_fingerprint_drift(db):
    owner, session = _owner_and_session(db)
    session.dataset_meta = _image_meta("b" * 64)  # drifted from pinned "a"
    db.commit()
    run = _adaptive_run(db, owner, session, search_id="search-fp")
    dispatched = []
    result = image_automl_service.advance_adaptive_search(
        db, run, dispatch=dispatched.append)
    assert result["state"] == "stopped_dataset_changed"
    assert "fingerprint" in result["reason"]
    assert dispatched == []
    db.refresh(run)
    search = run.config_json["image_adaptive_search"]
    assert search["state"] == "stopped_dataset_changed"
    assert search["stop_reason"] == result["reason"]
    # A stopped search never advances again.
    assert image_automl_service.advance_adaptive_search(db, run) is None


def test_advance_stops_on_version_drift_and_archive(db):
    from app.services import dataset_version_service

    owner, session = _owner_and_session(db)
    session.dataset_meta = _image_meta("a" * 64)
    db.commit()
    pinned = dataset_version_service.ensure_current_version(db, session)
    db.commit()
    run = _adaptive_run(db, owner, session, search_id="search-ver",
                        version_id=str(pinned.id))
    # A newer dataset version becomes current (same fingerprint field,
    # different version identity): trials are no longer comparable.
    from app.db.models import DatasetVersion

    newer = DatasetVersion(
        session_id=session.id, user_id=owner.id,
        parent_version_id=pinned.id, version_number=2, modality="image",
        source_type="image_zip", source_path="pets.zip",
        fingerprint="a" * 64, metadata_json={},
    )
    db.add(newer)
    db.flush()
    session.current_dataset_version_id = newer.id
    db.commit()
    result = image_automl_service.advance_adaptive_search(db, run)
    assert result["state"] == "stopped_dataset_changed"
    assert "version" in result["reason"]

    session.current_dataset_version_id = pinned.id
    from datetime import datetime, timezone

    session.archived_at = datetime.now(timezone.utc)
    db.commit()
    archived_run = _adaptive_run(db, owner, session, search_id="search-arc",
                                 version_id=str(pinned.id))
    result = image_automl_service.advance_adaptive_search(db, archived_run)
    assert result["state"] == "stopped_dataset_changed"
    assert "archived" in result["reason"]


# --- 4. Exact duplicates never leak across group/time splits --------------

def _hash(label):
    import hashlib

    return hashlib.sha256(label.encode()).hexdigest()


def _split_of(result, relative_path):
    for split, items in result.splits.items():
        if any(item.relative_path == relative_path for item in items):
            return split
    raise AssertionError(f"{relative_path} not in any split")


def _assert_no_hash_leak(result):
    seen = {}
    for split, items in result.splits.items():
        for item in items:
            assert seen.setdefault(item.sha256, split) == split, (
                f"hash leaked across {seen[item.sha256]} and {split}")


def test_group_split_duplicate_linkage_is_transitive():
    from app.services.image_preprocessing import ManifestImage, split_images

    items = []
    # Groups a/b share hash h1; groups b/c share hash h2.  Transitive
    # linkage must keep a, b, c in one split (a canonical-key merge
    # would split c away and leak h2).
    items.append(ManifestImage("cats/a-1.png", "cats", _hash("h1")))
    items.append(ManifestImage("dogs/b-1.png", "dogs", _hash("h1")))
    items.append(ManifestImage("cats/b-2.png", "cats", _hash("h2")))
    items.append(ManifestImage("dogs/c-1.png", "dogs", _hash("h2")))
    for index in range(12):
        prefix = chr(ord("d") + index)
        items.append(ManifestImage(
            f"cats/{prefix}-1.png", "cats", _hash(f"cat-{index}")))
        items.append(ManifestImage(
            f"dogs/{prefix}-2.png", "dogs", _hash(f"dog-{index}")))
    config = ImageSplitConfig(strategy="group", group_by="filename_prefix")
    result = split_images(items, config, ["cats", "dogs"])
    _assert_no_hash_leak(result)
    linked = {_split_of(result, path) for path in
              ("cats/a-1.png", "dogs/b-1.png", "cats/b-2.png", "dogs/c-1.png")}
    assert len(linked) == 1
    assert result.provenance()["duplicate_grouping"] == (
        "union_find_exact_and_near_duplicate_phash")


def test_time_split_duplicates_and_undated_never_leak():
    from datetime import date, timedelta

    from app.services.image_preprocessing import ManifestImage, split_images

    items = []
    start = date(2024, 1, 1)
    for class_name in ("cats", "dogs"):
        for index in range(20):
            day = (start + timedelta(days=index)).strftime("%Y%m%d")
            items.append(ManifestImage(
                f"{class_name}/{class_name}_{day}.png", class_name,
                _hash(f"{class_name}-{index}")))
    # Cross-class exact duplicate at opposite ends of the timeline.
    items.append(ManifestImage(
        "dogs/dogs_20240201.png", "dogs", _hash("cats-0")))
    # Undated duplicate of a late (test-era) dated image.
    items.append(ManifestImage(
        "cats/undated_copy.png", "cats", _hash("cats-19")))
    # Wholly undated image: train only.
    items.append(ManifestImage(
        "dogs/no_date.png", "dogs", _hash("undated-unique")))

    config = ImageSplitConfig(strategy="time")
    result = split_images(items, config, ["cats", "dogs"])
    _assert_no_hash_leak(result)
    assert _split_of(result, "dogs/dogs_20240201.png") == _split_of(
        result, "cats/cats_20240101.png")
    assert _split_of(result, "cats/undated_copy.png") == _split_of(
        result, "cats/cats_20240120.png")
    assert _split_of(result, "dogs/no_date.png") == "train"
    # Chronology still holds per class for unique dated images: the
    # earliest cats image is in train, the latest in test.
    assert _split_of(result, "cats/cats_20240101.png") == "train"
    assert _split_of(result, "cats/cats_20240120.png") == "test"
