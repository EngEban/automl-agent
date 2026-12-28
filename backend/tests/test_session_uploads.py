"""Focused reliability and idempotency coverage for session uploads."""
from __future__ import annotations

import io
import os
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
from pathlib import Path
import threading
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import sessions as session_routes
from app.config.settings import Settings, settings
from app.db.base import Base
from app.db.models import Session as SessionModel, User
from app.services import session_service


class MemoryUpload:
    def __init__(self, filename: str | None, content: bytes, *, size: int | None = None) -> None:
        self.filename = filename
        self.content = io.BytesIO(content)
        outer = self

        class _File:
            def read(self, size=-1):
                outer.read_count += 1
                return outer.content.read(size)

            def close(self):
                outer.closed = True
                outer.content.close()

        self.file = _File()
        self.size = size
        self.read_count = 0
        self.closed = False

    async def read(self, size: int) -> bytes:
        self.read_count += 1
        return self.content.read(size)

    async def close(self) -> None:
        self.closed = True
        self.content.close()


def run_immediate(coroutine):
    if not hasattr(coroutine, "send"):
        return coroutine
    while True:
        try:
            yielded = coroutine.send(None)
        except StopIteration as completed:
            return completed.value
        if yielded is not None:
            raise AssertionError("Upload test unexpectedly scheduled async I/O")


@pytest.fixture
def upload_store(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="upload-owner@example.test", hashed_password="test-only")
        other = User(email="upload-other@example.test", hashed_password="test-only")
        db.add_all([owner, other])
        db.commit()
        owner_id, other_id = owner.id, other.id

    storage = tmp_path / "storage"
    uploads = storage / "uploads"
    sessions = storage / "sessions"
    uploads.mkdir(parents=True)
    sessions.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 1)
    monkeypatch.setattr(session_service, "SESSIONS_DIR", sessions)
    result = SimpleNamespace(
        engine=engine,
        factory=factory,
        owner_id=owner_id,
        other_id=other_id,
        uploads=uploads,
        sessions=sessions,
    )
    try:
        yield result
    finally:
        engine.dispose()


def user(user_id: str):
    return SimpleNamespace(id=user_id)


def stored_uploads(store):
    return [path for path in store.uploads.iterdir() if path.name != ".upload-recovery"]


def upload(
    store,
    db,
    *,
    filename: str | None = "customers.csv",
    content: bytes = b"age,churned\n31,no\n44,yes\n",
    owner_id: str | None = None,
    key: str = "11111111-1111-4111-8111-111111111111",
    name: str = "Customers",
    target: str | None = "churned",
    size: int | None = None,
):
    return run_immediate(
        session_routes.create_from_upload(
            db,
            user(owner_id or store.owner_id),
            name,
            MemoryUpload(filename, content, size=size),
            target,
            None,
            key,
        )
    )


def test_session_upload_is_replayed_for_same_owner_and_request(upload_store):
    with upload_store.factory() as db:
        first = upload(upload_store, db)
        replay = upload(upload_store, db)

        assert first.id == replay.id
        assert db.scalar(select(func.count()).select_from(SessionModel).where(
            SessionModel.upload_idempotency_key == "11111111-1111-4111-8111-111111111111"
        )) == 1
        assert len(stored_uploads(upload_store)) == 1
        assert (upload_store.sessions / first.id / "raw.pkl").is_file()


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("dataset.exe", b"anything"),
        ("dataset.xlsx", b"not-a-zip"),
        (None, b"age,churned\n31,no\n"),
    ],
)
def test_session_upload_rejects_unsupported_or_missing_filename_and_cleans_partial(
    upload_store, filename, content
):
    with upload_store.factory() as db:
        with pytest.raises(HTTPException) as error:
            upload(upload_store, db, filename=filename, content=content)
        assert error.value.status_code == 400
        assert stored_uploads(upload_store) == []
        assert db.scalar(select(func.count()).select_from(SessionModel)) == 0


def test_session_upload_sanitizes_path_filename_and_preserves_user_ownership(upload_store):
    with upload_store.factory() as db:
        result = upload(upload_store, db, filename=r"..\..\customers.csv")
        saved = db.get(SessionModel, result.id)
        assert saved is not None
        assert saved.user_id == upload_store.owner_id
        assert saved.dataset_meta["original_filename"] == "customers.csv"
        assert Path(saved.source_path).parent == upload_store.uploads
        with pytest.raises(HTTPException) as error:
            session_routes.get_session(result.id, db, user(upload_store.other_id))
        assert error.value.status_code == 404


def test_declared_size_rejects_before_copying_the_uploaded_file(upload_store):
    with upload_store.factory() as db:
        oversized = MemoryUpload("large.csv", b"age,churned\n", size=1024 * 1024 + 1)
        with pytest.raises(HTTPException) as error:
            run_immediate(session_routes.create_from_upload(
                db,
                user(upload_store.owner_id),
                "Large",
                oversized,
                None,
                None,
                "11111111-1111-4111-8111-111111111111",
            ))
        assert error.value.status_code == 413
        assert oversized.read_count == 0
        assert oversized.closed
        assert stored_uploads(upload_store) == []


def test_stream_size_limit_removes_partial_upload(upload_store, monkeypatch):
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 0)
    with upload_store.factory() as db:
        oversized = MemoryUpload("large.csv", b"x")
        with pytest.raises(HTTPException) as error:
            run_immediate(session_routes.create_from_upload(
                db,
                user(upload_store.owner_id),
                "Large",
                oversized,
                None,
                None,
                "11111111-1111-4111-8111-111111111111",
            ))
        assert error.value.status_code == 413
        assert oversized.closed
        assert stored_uploads(upload_store) == []


def test_same_key_with_different_content_or_user_is_conflict(upload_store):
    key = "11111111-1111-4111-8111-111111111111"
    with upload_store.factory() as db:
        original = upload(upload_store, db, key=key)
        for kwargs in (
            {"content": b"age,churned\n99,no\n"},
            {"owner_id": upload_store.other_id},
        ):
            with pytest.raises(HTTPException) as error:
                upload(upload_store, db, key=key, **kwargs)
            assert error.value.status_code == 409
        assert db.scalar(select(func.count()).select_from(SessionModel)) == 1
        assert (upload_store.uploads / Path(db.get(SessionModel, original.id).source_path).name).is_file()
        assert len(stored_uploads(upload_store)) == 1


def test_partial_upload_is_cleaned_when_storage_promotion_fails(upload_store, monkeypatch):
    def fail_replace(*_args, **_kwargs):
        raise OSError("synthetic storage failure")

    monkeypatch.setattr(session_service.os, "replace", fail_replace)
    with upload_store.factory() as db:
        with pytest.raises(HTTPException) as error:
            upload(upload_store, db)
        assert error.value.status_code == 500
        assert stored_uploads(upload_store) == []
        assert list(upload_store.sessions.iterdir()) == []
        assert db.scalar(select(func.count()).select_from(SessionModel)) == 0


def test_database_failure_cleans_promoted_file_and_session_artifacts(upload_store, monkeypatch):
    def fail_create(*_args, **_kwargs):
        raise RuntimeError("synthetic database failure")

    monkeypatch.setattr(session_service, "create_session", fail_create)
    with upload_store.factory() as db:
        with pytest.raises(HTTPException) as error:
            upload(upload_store, db)
        assert error.value.status_code == 500
        assert stored_uploads(upload_store) == []
        assert list(upload_store.sessions.iterdir()) == []
        assert db.scalar(select(func.count()).select_from(SessionModel)) == 0


def test_unresolved_commit_keeps_manifest_for_later_orphan_reconciliation(
    upload_store, monkeypatch
):
    lookups = 0

    def uncertain_lookup(*_args, **_kwargs):
        nonlocal lookups
        lookups += 1
        if lookups == 1:
            return None
        raise OSError("database lookup unavailable")

    def uncertain_commit(*_args, **_kwargs):
        raise RuntimeError("commit uncertain")

    monkeypatch.setattr(session_service, "_existing_upload_for_key", uncertain_lookup)
    monkeypatch.setattr(session_service, "create_session", uncertain_commit)
    with upload_store.factory() as db:
        with pytest.raises(HTTPException) as error:
            upload(upload_store, db)
        assert error.value.status_code == 500

        operation_manifests = list(
            (upload_store.uploads / ".upload-recovery" / "operations").glob("*.json")
        )
        assert len(operation_manifests) == 1
        assert len(stored_uploads(upload_store)) == 1
        assert len(list(upload_store.sessions.iterdir())) == 1

        result = session_service.reconcile_abandoned_uploads(
            db, grace_period_seconds=1, now=operation_manifests[0].stat().st_mtime + 2
        )

        assert result["removed"] == 1
        assert not operation_manifests[0].exists()
        assert stored_uploads(upload_store) == []
        assert list(upload_store.sessions.iterdir()) == []


def test_retry_recovers_session_after_commit_acknowledgement_is_lost(upload_store, monkeypatch):
    real_create = session_service.create_session
    calls = 0

    def commit_then_lose_acknowledgement(db, **values):
        nonlocal calls
        calls += 1
        created = real_create(db, **values)
        if calls == 1:
            raise RuntimeError("simulated lost commit acknowledgement")
        return created

    monkeypatch.setattr(session_service, "create_session", commit_then_lose_acknowledgement)
    with upload_store.factory() as db:
        created = upload(upload_store, db)
        retried = upload(upload_store, db)
        assert created.id == retried.id
        assert calls == 1
        assert db.scalar(select(func.count()).select_from(SessionModel)) == 1
        assert len(stored_uploads(upload_store)) == 1


def test_retry_recovers_a_concurrent_winner_and_removes_losing_artifacts(upload_store, monkeypatch):
    real_create = session_service.create_session
    winner_id = "a3333333-3333-4333-8333-333333333333"

    def concurrent_winner(db, **values):
        winner_file = upload_store.uploads / "winner.csv"
        winner_file.write_bytes(b"age,churned\n31,no\n44,yes\n")
        winner_dir = upload_store.sessions / winner_id
        winner_dir.mkdir()
        (winner_dir / "raw.pkl").write_bytes(b"winner dataset")
        winner = real_create(
            db,
            **{
                **values,
                "id": winner_id,
                "source_path": str(winner_file),
            },
        )
        assert winner.id == winner_id
        raise RuntimeError("simulated concurrent unique-key winner")

    monkeypatch.setattr(session_service, "create_session", concurrent_winner)
    with upload_store.factory() as db:
        replay = upload(upload_store, db)
        assert replay.id == winner_id
        assert db.scalar(select(func.count()).select_from(SessionModel)) == 1
        assert [item.name for item in stored_uploads(upload_store)] == ["winner.csv"]
        assert [item.name for item in upload_store.sessions.iterdir()] == [winner_id]


def test_repeated_retry_key_is_validated_as_a_uuid_without_creating_files(upload_store):
    with upload_store.factory() as db:
        with pytest.raises(HTTPException) as error:
            upload(upload_store, db, key="../private.csv")
        assert error.value.status_code == 400
        assert stored_uploads(upload_store) == []


def create_recovery_artifacts(
    store,
    *,
    key: str = "44444444-4444-4444-8444-444444444444",
    session_id: str = "b4444444-4444-4444-8444-444444444444",
    owner_id: str | None = None,
    request_hash: str = "a" * 64,
    modified_at: float = 1_700_000_000,
):
    stored = store.uploads / f"{session_id}.csv"
    stored.write_bytes(b"orphan or recoverable upload")
    session_dir = store.sessions / session_id
    session_dir.mkdir(exist_ok=True)
    (session_dir / "raw.pkl").write_bytes(b"cached dataset")
    manifest = session_service._write_upload_manifest(
        idempotency_key=key,
        request_hash=request_hash,
        user_id=owner_id or store.owner_id,
        session_id=session_id,
        stored_name=stored.name,
    )
    os.utime(manifest, (modified_at, modified_at))
    return SimpleNamespace(
        key=key,
        session_id=session_id,
        request_hash=request_hash,
        stored=stored,
        session_dir=session_dir,
        manifest=manifest,
        modified_at=modified_at,
    )


def test_reconciliation_preserves_files_for_a_committed_session(upload_store):
    with upload_store.factory() as db:
        committed = upload(upload_store, db, key="44444444-4444-4444-8444-444444444444")
        session = db.get(SessionModel, committed.id)
        stored = Path(session.source_path)
        manifest = session_service._write_upload_manifest(
            idempotency_key=session.upload_idempotency_key,
            request_hash=session.upload_request_hash,
            user_id=session.user_id,
            session_id=session.id,
            stored_name=stored.name,
        )
        os.utime(manifest, (1_700_000_000, 1_700_000_000))

        result = session_service.reconcile_abandoned_uploads(
            db, grace_period_seconds=10, now=1_700_000_020
        )

        assert result["preserved"] == 1
        assert stored.is_file()
        assert (upload_store.sessions / session.id / "raw.pkl").is_file()
        assert not manifest.exists()


def test_confirmed_orphan_files_are_removed_only_after_grace_period(upload_store):
    marker = create_recovery_artifacts(upload_store)
    with upload_store.factory() as db:
        recent = session_service.reconcile_abandoned_uploads(
            db, grace_period_seconds=10, now=marker.modified_at + 9
        )
        assert recent["recent"] == 1
        assert marker.stored.is_file()
        assert marker.manifest.is_file()

        cleaned = session_service.reconcile_abandoned_uploads(
            db, grace_period_seconds=10, now=marker.modified_at + 11
        )
        repeated = session_service.reconcile_abandoned_uploads(
            db, grace_period_seconds=10, now=marker.modified_at + 12
        )

    assert cleaned["removed"] == 1
    assert repeated["removed"] == 0
    assert not marker.stored.exists()
    assert not marker.session_dir.exists()
    assert not marker.manifest.exists()


def test_database_unavailability_never_deletes_recovery_artifacts(upload_store):
    marker = create_recovery_artifacts(upload_store)

    class UnavailableDatabase:
        def get(self, *_args, **_kwargs):
            raise OSError("database unavailable")

        def rollback(self):
            pass

    result = session_service.reconcile_abandoned_uploads(
        UnavailableDatabase(),
        grace_period_seconds=1,
        now=marker.modified_at + 10,
    )

    assert result["database_unavailable"] == 1
    assert marker.stored.is_file()
    assert marker.session_dir.is_dir()
    assert marker.manifest.is_file()


def test_active_upload_lock_prevents_reconciliation_and_file_corruption(upload_store):
    marker = create_recovery_artifacts(upload_store)
    upload_started = threading.Event()
    finish_upload = threading.Event()

    def concurrent_upload_operation():
        with session_service._upload_operation_lock(marker.key):
            upload_started.set()
            assert finish_upload.wait(timeout=5)
            marker.stored.write_bytes(b"active upload completed its atomic update")

    with ThreadPoolExecutor(max_workers=1) as pool:
        upload_future = pool.submit(concurrent_upload_operation)
        assert upload_started.wait(timeout=5)
        try:
            with upload_store.factory() as db:
                with pytest.raises(HTTPException) as busy:
                    upload(upload_store, db, key=marker.key)
                assert busy.value.status_code == 503
                result = session_service.reconcile_abandoned_uploads(
                    db, grace_period_seconds=1, now=marker.modified_at + 10
                )
                assert result["active"] == 1
                assert marker.manifest.is_file()
                assert marker.stored.read_bytes() == b"orphan or recoverable upload"
        finally:
            finish_upload.set()
        upload_future.result(timeout=5)

    assert marker.stored.read_bytes() == b"active upload completed its atomic update"
    assert marker.session_dir.is_dir()


def test_upload_reconciliation_grace_period_is_configurable():
    config = Settings(UPLOAD_RECONCILIATION_GRACE_SECONDS=3600)
    assert config.UPLOAD_RECONCILIATION_GRACE_SECONDS == 3600


def test_concurrent_reconciliation_attempts_serialize_safely(upload_store):
    marker = create_recovery_artifacts(upload_store)
    database_entered = threading.Event()
    release_database = threading.Event()

    class EmptyResult:
        def first(self):
            return None

    class SlowDatabase:
        def get(self, *_args, **_kwargs):
            database_entered.set()
            assert release_database.wait(timeout=5)
            return None

        def scalars(self, *_args, **_kwargs):
            return EmptyResult()

        def rollback(self):
            pass

    now = marker.modified_at + 20
    slow_db = SlowDatabase()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            session_service.reconcile_abandoned_uploads,
            slow_db,
            grace_period_seconds=1,
            now=now,
        )
        assert database_entered.wait(timeout=5)
        second = pool.submit(
            session_service.reconcile_abandoned_uploads,
            slow_db,
            grace_period_seconds=1,
            now=now,
        )
        second_result = second.result(timeout=5)
        release_database.set()
        first_result = first.result(timeout=5)

    assert second_result["active"] == 1
    assert first_result["removed"] == 1
    assert not marker.stored.exists()
    assert not marker.session_dir.exists()
    assert not marker.manifest.exists()


