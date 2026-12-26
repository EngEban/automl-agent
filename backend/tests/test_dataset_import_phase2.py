import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import Session as SessionModel, User
from app.services import dataset_import_service, image_dataset_service, session_service


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="import-owner@example.test", hashed_password="x")
        db.add(owner)
        db.commit()
        owner_id = owner.id
    storage = tmp_path / "storage"
    (storage / "sessions").mkdir(parents=True)
    (storage / "uploads").mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "UPLOAD_DIR", storage / "uploads")
    monkeypatch.setattr(session_service, "SESSIONS_DIR", storage / "sessions")
    monkeypatch.setattr(image_dataset_service, "SESSIONS_DIR", storage / "sessions")
    return factory, owner_id


def test_async_sample_import_idempotency_and_completion(store):
    factory, owner_id = store
    dispatched = []
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "async sample"}, idempotency_key="k1",
            dispatch=dispatched.append,
        )
        again = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "async sample"}, idempotency_key="k1",
        )
        assert again.id == job.id and dispatched == [str(job.id)]
        result = dataset_import_service.execute_import_job(db, str(job.id))
        assert result["status"] == "succeeded" and result["progress_percent"] == 100
        assert result["session_id"]
        assert db.scalar(select(SessionModel.id).where(SessionModel.id == result["session_id"]))


def test_async_cancel_queued_and_retry_failure(store, monkeypatch):
    factory, owner_id = store
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "cancel me"},
        )
        cancelled = dataset_import_service.cancel_import_job(db, job)
        assert cancelled.status == "cancelled"
        assert db.scalars(select(SessionModel)).all() == []

        failing = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="url",
            request={"name": "bad", "url": "https://example.test/x.csv"},
        )
        monkeypatch.setattr(
            session_service, "create_session_from_url",
            lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")),
        )
        result = dataset_import_service.execute_import_job(db, str(failing.id))
        assert result["status"] == "failed" and result["error_message"] == "boom"
        retried = dataset_import_service.retry_import_job(db, failing)
        assert retried.status == "queued"
