"""Repair phase 2 regressions: image benchmark/queue (CR3-03, CR3-17)."""
from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import AnalysisRun, Session as SessionModel, User
from app.schemas.image_classification import ImageTrainingConfig
from app.services import image_automl_service, image_dataset_service as image_service
from app.services import image_run_service, session_service
from app.services.image_run_service import ImageRunError, queue_image_training_run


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
        owner = User(email="img@example.test", hashed_password="x")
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
    monkeypatch.setattr(image_run_service, "SESSIONS_DIR", sessions)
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
    yield SimpleNamespace(factory=factory, owner_id=owner_id, session_id=session_id)
    engine.dispose()


def _config(**overrides):
    values = {"architecture": "resnet18", "epochs": 2}
    values.update(overrides)
    return ImageTrainingConfig(**values)


def _statuses(store):
    with store.factory() as db:
        return {
            str(run.id): run.status
            for run in db.query(AnalysisRun).all()
        }


# --- CR3-03 -------------------------------------------------------------

def test_benchmark_creates_all_candidates_before_dispatch(store):
    seen_at_dispatch = []

    def dispatch(run_id):
        seen_at_dispatch.append(_statuses(store))

    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        benchmark = image_automl_service.create_benchmark(
            db, session=session, user_id=store.owner_id,
            max_candidates=3, epochs=2, image_size=32, dispatch=dispatch,
        )
    assert len(benchmark["runs"]) == 3
    # At dispatch time every candidate already exists queued, so a
    # fast first candidate always finds its successor.
    assert len(seen_at_dispatch) == 1
    assert set(seen_at_dispatch[0].values()) == {"queued"}
    assert len(seen_at_dispatch[0]) == 3


def test_benchmark_partial_creation_rolls_back(store, monkeypatch):
    original = image_automl_service.queue_image_training_run
    calls = {"count": 0}

    def flaky(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise ImageRunError("boom", 409)
        return original(*args, **kwargs)

    monkeypatch.setattr(image_automl_service, "queue_image_training_run", flaky)
    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        with pytest.raises(ImageRunError):
            image_automl_service.create_benchmark(
                db, session=session, user_id=store.owner_id,
                max_candidates=3, epochs=2, image_size=32,
                dispatch=Mock(),
            )
    assert set(_statuses(store).values()) == {"cancelled"}


def test_benchmark_dispatch_failure_rolls_back_all(store):
    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        with pytest.raises(ImageRunError) as error:
            image_automl_service.create_benchmark(
                db, session=session, user_id=store.owner_id,
                max_candidates=3, epochs=2, image_size=32,
                dispatch=Mock(side_effect=ConnectionError("broker down")),
            )
        assert error.value.status_code == 503
    assert set(_statuses(store).values()) == {"cancelled"}


# --- CR3-17 -------------------------------------------------------------

def test_queue_dispatch_failure_fails_run_not_stuck(store):
    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        with pytest.raises(ImageRunError) as error:
            queue_image_training_run(
                db, session=session, user_id=store.owner_id,
                config=_config(),
                dispatch=Mock(side_effect=ConnectionError("broker down")),
            )
        assert error.value.status_code == 503
    assert set(_statuses(store).values()) == {"failed"}


def test_idempotency_replay_requires_identical_config(store):
    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        first = queue_image_training_run(
            db, session=session, user_id=store.owner_id,
            config=_config(), idempotency_key="key-1", dispatch=None,
        )
        replay = queue_image_training_run(
            db, session=session, user_id=store.owner_id,
            config=_config(), idempotency_key="key-1", dispatch=None,
        )
        assert replay.id == first.id
        with pytest.raises(ImageRunError) as error:
            queue_image_training_run(
                db, session=session, user_id=store.owner_id,
                config=_config(epochs=5), idempotency_key="key-1",
                dispatch=None,
            )
        assert error.value.status_code == 409


def test_benchmark_does_not_bypass_caps_when_other_work_active(store):
    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        queue_image_training_run(
            db, session=session, user_id=store.owner_id,
            config=_config(), dispatch=None,
        )
        # One image run already fills IMAGE_TRAIN_MAX_ACTIVE_PER_USER=1;
        # a benchmark must not bypass it.
        with pytest.raises(ImageRunError) as error:
            image_automl_service.create_benchmark(
                db, session=session, user_id=store.owner_id,
                max_candidates=2, epochs=2, image_size=32, dispatch=None,
            )
        assert error.value.status_code in {409, 429}
    # Only the original run exists; no partial benchmark leaked.
    assert len(_statuses(store)) == 1


def test_extra_config_cannot_overwrite_internal_keys(store):
    with store.factory() as db:
        session = db.get(SessionModel, store.session_id)
        with pytest.raises(ImageRunError):
            queue_image_training_run(
                db, session=session, user_id=store.owner_id,
                config=_config(), dispatch=None,
                extra_config={"execution_kind": "agent"},
            )
