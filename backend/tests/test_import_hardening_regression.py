"""Regression tests for the async-import security/async hardening batch.

Covers: signed-URL/userinfo sanitisation, CAS claiming, stale-job
recovery, enqueue limits + Kaggle download bounds, idempotency
hashing/races, and Grad-CAM cache ownership/atomicity.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import create_engine, select, update
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.core.connectors.kaggle import KaggleConnector, KaggleDownloadError
from app.core.source_url import safe_source_url
from app.db.base import Base
from app.db.models import (
    DatasetImportJob,
    DatasetVersion,
    Session as SessionModel,
    User,
)
from app.services import (
    dataset_import_service,
    dataset_version_service,
    image_error_analysis,
    image_import_service,
    session_service,
)
from app.services.rate_limit import limit_for_path

SIGNED = "https://user:s3cret@data.example.test:8443/dir/data.csv?sig=abc123#frag"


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
        owner = User(email="hardening@example.test", hashed_password="x")
        other = User(email="other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.commit()
        owner_id, other_id = owner.id, other.id
    storage = tmp_path / "storage"
    (storage / "sessions").mkdir(parents=True)
    (storage / "uploads" / "imports").mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "UPLOAD_DIR", storage / "uploads")
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(
        settings, "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
        Fernet.generate_key().decode(),
    )
    monkeypatch.setattr(session_service, "SESSIONS_DIR", storage / "sessions")
    return factory, owner_id, other_id, storage


def _stage(storage: Path, content: bytes) -> Path:
    import uuid

    root = storage / "uploads" / "imports" / str(uuid.uuid4())
    root.mkdir(parents=True)
    staged = root / "archive.part"
    staged.write_bytes(content)
    return staged


def _age_job(db, job_id, *, seconds: int, status: str | None = None):
    values = {"updated_at": datetime.now(timezone.utc) - timedelta(seconds=seconds)}
    if status:
        values["status"] = status
    db.execute(
        update(DatasetImportJob).where(DatasetImportJob.id == job_id).values(**values)
    )
    db.commit()
    db.expire_all()


# ----------------------------------------------------------------------
# 1. Signed URL / userinfo / sensitive fields
# ----------------------------------------------------------------------

def test_safe_source_url_strips_userinfo_query_fragment():
    assert safe_source_url(SIGNED) == "https://data.example.test:8443/dir/data.csv"
    assert image_import_service._safe_source_url(SIGNED) == (
        "https://data.example.test:8443/dir/data.csv"
    )


def test_signed_url_job_stores_only_encrypted_secret_and_allowlist(store):
    factory, owner_id, _other, _storage = store
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="url",
            request={
                "name": "signed", "url": SIGNED,
                "token": "plain-token", "password": "plain-pass",
                "payload": {"api_key": "nested-secret"},
            },
        )
        assert job.request_json["url"] == "https://data.example.test:8443/dir/data.csv"
        assert "token" not in job.request_json
        assert "password" not in job.request_json
        assert "payload" not in job.request_json
        blob = json.dumps(job.request_json)
        assert "s3cret" not in blob and "abc123" not in blob
        assert job.secret_ciphertext and "s3cret" not in job.secret_ciphertext


def test_userinfo_only_url_is_encrypted_not_stored_plain(store):
    factory, owner_id, _other, _storage = store
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="url",
            request={"name": "userinfo", "url": "https://user:pw@host.test/x.csv"},
        )
        assert job.request_json["url"] == "https://host.test/x.csv"
        assert job.secret_ciphertext


def test_tabular_execution_never_persists_signed_url(store, monkeypatch):
    factory, owner_id, _other, _storage = store
    seen = {}

    def fake_load(url, **_kwargs):
        seen["url"] = url
        return pd.DataFrame({"a": [1, 2], "target": [0, 1]})

    monkeypatch.setattr(session_service, "load_from_url", fake_load)
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="url",
            request={"name": "signed", "url": SIGNED, "target_column": "target"},
        )
        result = dataset_import_service.execute_import_job(db, str(job.id))
        assert result["status"] == "succeeded"
        # The worker still receives the full signed URL in memory.
        assert seen["url"] == SIGNED
        session = db.get(SessionModel, result["session_id"])
        assert session.source_path == "https://data.example.test:8443/dir/data.csv"
        versions = db.scalars(select(DatasetVersion)).all()
        assert versions and all(
            v.source_path == "https://data.example.test:8443/dir/data.csv"
            for v in versions
        )
        refreshed = db.get(DatasetImportJob, job.id)
        assert refreshed.secret_ciphertext is None


def test_legacy_signed_source_path_sanitised_in_version_snapshot(store):
    factory, owner_id, _other, _storage = store
    with factory() as db:
        session = SessionModel(
            user_id=owner_id, name="legacy", source_type="url",
            source_path=SIGNED,
            dataset_meta={"source": {"url": SIGNED, "token": "abc"}},
        )
        db.add(session)
        db.commit()
        version = dataset_version_service.ensure_current_version(db, session)
        db.commit()
        assert version.source_path == "https://data.example.test:8443/dir/data.csv"
        blob = json.dumps(version.metadata_json)
        assert "s3cret" not in blob and "abc123" not in blob and "abc" not in blob


# ----------------------------------------------------------------------
# 2. Atomic claim / cancellation races
# ----------------------------------------------------------------------

def test_duplicate_delivery_creates_one_session(store):
    factory, owner_id, _other, _storage = store
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "once"},
        )
        first = dataset_import_service.execute_import_job(db, str(job.id), task_id="t1")
        second = dataset_import_service.execute_import_job(db, str(job.id), task_id="t2")
        assert first["status"] == second["status"] == "succeeded"
        assert first["session_id"] == second["session_id"]
        assert len(db.scalars(select(SessionModel)).all()) == 1
        refreshed = db.get(DatasetImportJob, job.id)
        assert refreshed.attempt_count == 1


def test_running_job_claimed_by_other_worker_is_not_reexecuted(store):
    factory, owner_id, _other, _storage = store
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "claimed"},
        )
        db.execute(update(DatasetImportJob).where(DatasetImportJob.id == job.id)
                   .values(status="running", task_id="other-worker"))
        db.commit()
        result = dataset_import_service.execute_import_job(db, str(job.id), task_id="t9")
        assert result["status"] == "running"
        assert db.scalars(select(SessionModel)).all() == []


def test_task_id_written_on_claim(store, monkeypatch):
    factory, owner_id, _other, _storage = store
    seen = {}
    real_execute = dataset_import_service._execute

    def spy(db, job):
        db.expire_all()
        seen["task_id"] = db.get(DatasetImportJob, job.id).task_id
        return real_execute(db, job)

    monkeypatch.setattr(dataset_import_service, "_execute", spy)
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "token"},
        )
        result = dataset_import_service.execute_import_job(
            db, str(job.id), task_id="celery-123"
        )
        assert result["status"] == "succeeded"
        assert seen["task_id"] == "celery-123"


def test_cancel_during_execution_wins_and_removes_session(store, monkeypatch):
    factory, owner_id, _other, _storage = store

    def fake_execute(db, job):
        # Cancellation lands while the worker is busy.
        dataset_import_service.cancel_import_job(db, job)
        session = SessionModel(
            user_id=owner_id, name="raced", source_type="url",
            source_path="https://host.test/x.csv",
        )
        db.add(session)
        db.commit()
        db.refresh(session)
        return session

    monkeypatch.setattr(dataset_import_service, "_execute", fake_execute)
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="url",
            request={"name": "raced", "url": "https://host.test/x.csv"},
        )
        result = dataset_import_service.execute_import_job(db, str(job.id))
        assert result["status"] == "cancelled"
        assert result["session_id"] is None
        assert db.scalars(select(SessionModel)).all() == []


def test_cancelled_queued_job_is_not_executed(store):
    factory, owner_id, _other, _storage = store
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "cancelled"},
        )
        dataset_import_service.cancel_import_job(db, job)
        result = dataset_import_service.execute_import_job(db, str(job.id))
        assert result["status"] == "cancelled"
        assert db.scalars(select(SessionModel)).all() == []


# ----------------------------------------------------------------------
# 3. Recovery
# ----------------------------------------------------------------------

def test_recovery_sweeper_handles_stale_states(store, monkeypatch):
    factory, owner_id, _other, _storage = store
    monkeypatch.setattr(settings, "DATASET_IMPORT_MAX_ACTIVE_PER_USER", 100)
    dispatched = []
    with factory() as db:
        queued = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "stale queued"},
        )
        running = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "stale running"},
        )
        cancelling = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "stale cancelling"},
        )
        fresh = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "fresh"},
        )
        _age_job(db, queued.id, seconds=settings.DATASET_IMPORT_STALE_QUEUED_SECONDS + 60)
        _age_job(db, running.id,
                 seconds=settings.DATASET_IMPORT_STALE_RUNNING_SECONDS + 60,
                 status="running")
        _age_job(db, cancelling.id,
                 seconds=settings.DATASET_IMPORT_STALE_RUNNING_SECONDS + 60,
                 status="cancelling")
        counts = dataset_import_service.recover_stale_import_jobs(
            db, user_id=owner_id, dispatch=dispatched.append
        )
        # Batch 03: a dead-heartbeat running job is requeued and
        # re-dispatched for restart (attempt cap not reached), not
        # failed outright; cancelling finalises promptly.
        assert counts == {"redispatched": 2, "failed": 0, "cancelled": 1}
        assert set(dispatched) == {str(queued.id), str(running.id)}
        assert db.get(DatasetImportJob, running.id).status == "queued"
        assert db.get(DatasetImportJob, cancelling.id).status == "cancelled"
        assert db.get(DatasetImportJob, fresh.id).status == "queued"
        # The redispatched job is fresh now: a second sweep is a no-op.
        counts = dataset_import_service.recover_stale_import_jobs(
            db, user_id=owner_id, dispatch=dispatched.append
        )
        assert counts == {"redispatched": 0, "failed": 0, "cancelled": 0}


def test_retry_dispatch_failure_marks_failed_not_stuck(store):
    factory, owner_id, _other, _storage = store

    def broken_dispatch(_job_id):
        raise RuntimeError("broker down")

    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "retry me"},
        )
        dataset_import_service.cancel_import_job(db, job)
        with pytest.raises(dataset_import_service.DatasetImportError) as exc:
            dataset_import_service.retry_import_job(db, job, dispatch=broken_dispatch)
        assert exc.value.status_code == 503
        refreshed = db.get(DatasetImportJob, job.id)
        assert refreshed.status == "failed"
        assert refreshed.error_code == "dispatch_failed"


def test_create_dispatch_failure_marks_failed(store):
    factory, owner_id, _other, _storage = store
    with factory() as db:
        with pytest.raises(dataset_import_service.DatasetImportError):
            dataset_import_service.create_import_job(
                db, user_id=owner_id, modality="image", source_kind="sample",
                request={"name": "no broker"},
                dispatch=lambda _id: (_ for _ in ()).throw(RuntimeError("down")),
            )
        job = db.scalars(select(DatasetImportJob)).one()
        assert job.status == "failed" and job.error_code == "dispatch_failed"


# ----------------------------------------------------------------------
# 4. Limits / quota / Kaggle bound
# ----------------------------------------------------------------------

def test_active_job_limit(store, monkeypatch):
    factory, owner_id, _other, _storage = store
    monkeypatch.setattr(settings, "DATASET_IMPORT_MAX_ACTIVE_PER_USER", 1)
    with factory() as db:
        dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "first"},
        )
        with pytest.raises(dataset_import_service.DatasetImportError) as exc:
            dataset_import_service.create_import_job(
                db, user_id=owner_id, modality="image", source_kind="sample",
                request={"name": "second"},
            )
        assert exc.value.status_code == 429


def test_creation_rate_limit(store, monkeypatch):
    factory, owner_id, _other, _storage = store
    monkeypatch.setattr(settings, "DATASET_IMPORT_MAX_ACTIVE_PER_USER", 100)
    monkeypatch.setattr(settings, "DATASET_IMPORT_MAX_PER_MINUTE", 2)
    with factory() as db:
        for index in range(2):
            dataset_import_service.create_import_job(
                db, user_id=owner_id, modality="image", source_kind="sample",
                request={"name": f"job {index}"},
            )
        with pytest.raises(dataset_import_service.DatasetImportError) as exc:
            dataset_import_service.create_import_job(
                db, user_id=owner_id, modality="image", source_kind="sample",
                request={"name": "third"},
            )
        assert exc.value.status_code == 429


def test_staged_upload_limit_and_orphan_cleanup(store, monkeypatch):
    factory, owner_id, _other, storage = store
    monkeypatch.setattr(settings, "DATASET_IMPORT_MAX_ACTIVE_PER_USER", 100)
    monkeypatch.setattr(settings, "DATASET_IMPORT_MAX_STAGED_UPLOADS_PER_USER", 1)
    with factory() as db:
        first = _stage(storage, b"a,b\n1,2\n")
        dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="upload",
            request={"name": "one", "original_filename": "a.csv"},
            staged_path=str(first),
        )
        second = _stage(storage, b"a,b\n3,4\n")
        with pytest.raises(dataset_import_service.DatasetImportError) as exc:
            dataset_import_service.create_import_job(
                db, user_id=owner_id, modality="tabular", source_kind="upload",
                request={"name": "two", "original_filename": "b.csv"},
                staged_path=str(second),
            )
        assert exc.value.status_code == 429
        assert not second.exists()  # rejected staging is not orphaned


def test_quota_checked_at_enqueue(store, monkeypatch):
    factory, owner_id, _other, _storage = store
    dispatched = []
    monkeypatch.setattr(settings, "MAX_DATASETS_PER_USER", 0)
    with factory() as db:
        with pytest.raises(dataset_import_service.DatasetImportError) as exc:
            dataset_import_service.create_import_job(
                db, user_id=owner_id, modality="image", source_kind="sample",
                request={"name": "over quota"}, dispatch=dispatched.append,
            )
        assert exc.value.status_code == 429
        assert dispatched == []
        assert db.scalars(select(DatasetImportJob)).all() == []


def test_import_jobs_are_rate_limit_marked():
    assert limit_for_path("/api/sessions/import-jobs", "POST") == (
        settings.RATE_LIMIT_EXPENSIVE_PER_MINUTE
    )
    assert limit_for_path("/api/sessions/import-jobs/upload", "POST") is not None


def _bare_connector(api) -> KaggleConnector:
    connector = KaggleConnector.__new__(KaggleConnector)
    connector.api = api
    connector._download_cap_bytes = None
    return connector


def test_kaggle_declared_size_rejected_before_download(tmp_path):
    calls = []

    class FakeApi:
        def dataset_list_files(self, reference):
            return SimpleNamespace(
                dataset_files=[SimpleNamespace(total_bytes=10_000_000)]
            )

        def dataset_download_files(self, *args, **kwargs):
            calls.append(args)

    connector = _bare_connector(FakeApi())
    with pytest.raises(KaggleDownloadError):
        connector.download_archive_to_staging(
            "owner/dataset", tmp_path, max_bytes=1_000_000
        )
    assert calls == []


def test_kaggle_oversized_archive_removed_after_download(tmp_path):
    class FakeApi:
        def dataset_download_files(self, reference, path, unzip):
            (Path(path) / "dataset.zip").write_bytes(b"x" * 2_000_000)

    connector = _bare_connector(FakeApi())
    with pytest.raises(KaggleDownloadError):
        connector.download_archive_to_staging(
            "owner/dataset", tmp_path, max_bytes=1_000_000
        )
    assert list(tmp_path.glob("*.zip")) == []


def test_kaggle_content_length_rejected_before_transfer(tmp_path):
    calls = []

    class FakeApi:
        def download_file(self, *args, **kwargs):
            calls.append(args)

    connector = _bare_connector(FakeApi())
    connector._configure_http_timeouts()
    connector._download_cap_bytes = 1_000
    response = SimpleNamespace(headers={"Content-Length": "5000"})
    with pytest.raises(KaggleDownloadError):
        connector.api.download_file(response, str(tmp_path / "d.zip"), object())
    assert calls == []


# ----------------------------------------------------------------------
# 5. Idempotency
# ----------------------------------------------------------------------

def test_idempotency_hash_covers_signed_query(store):
    factory, owner_id, _other, _storage = store
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="url",
            request={"name": "signed", "url": SIGNED},
            idempotency_key="key-1",
        )
        again = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="url",
            request={"name": "signed", "url": SIGNED},
            idempotency_key="key-1",
        )
        assert again.id == job.id
        with pytest.raises(dataset_import_service.DatasetImportError) as exc:
            dataset_import_service.create_import_job(
                db, user_id=owner_id, modality="tabular", source_kind="url",
                request={
                    "name": "signed",
                    "url": SIGNED.replace("sig=abc123", "sig=different"),
                },
                idempotency_key="key-1",
            )
        assert exc.value.status_code == 409


def test_idempotency_hash_covers_staged_content(store):
    factory, owner_id, _other, storage = store
    with factory() as db:
        first = _stage(storage, b"a,b\n1,2\n")
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="upload",
            request={"name": "upload", "original_filename": "a.csv"},
            idempotency_key="up-1", staged_path=str(first),
        )
        # Same content replayed: same job, duplicate staging removed.
        replay = _stage(storage, b"a,b\n1,2\n")
        again = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="upload",
            request={"name": "upload", "original_filename": "a.csv"},
            idempotency_key="up-1", staged_path=str(replay),
        )
        assert again.id == job.id
        assert not replay.exists()
        # Different content under the same key: conflict, no orphan.
        different = _stage(storage, b"a,b\n9,9\n")
        with pytest.raises(dataset_import_service.DatasetImportError) as exc:
            dataset_import_service.create_import_job(
                db, user_id=owner_id, modality="tabular", source_kind="upload",
                request={"name": "upload", "original_filename": "a.csv"},
                idempotency_key="up-1", staged_path=str(different),
            )
        assert exc.value.status_code == 409
        assert not different.exists()


def test_idempotency_integrity_race_returns_winner(store, monkeypatch):
    factory, owner_id, _other, storage = store
    with factory() as db:
        staged = _stage(storage, b"a,b\n1,2\n")
        winner = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="upload",
            request={"name": "upload", "original_filename": "a.csv"},
            idempotency_key="race-1", staged_path=str(staged),
        )
        # Simulate the pre-check missing the winner (concurrent insert),
        # so creation hits the unique constraint.
        real_find = dataset_import_service._find_existing
        calls = {"count": 0}

        def flaky_find(db_, user_id_, key_):
            calls["count"] += 1
            if calls["count"] == 1:
                return None
            return real_find(db_, user_id_, key_)

        monkeypatch.setattr(dataset_import_service, "_find_existing", flaky_find)
        duplicate = _stage(storage, b"a,b\n1,2\n")
        result = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="tabular", source_kind="upload",
            request={"name": "upload", "original_filename": "a.csv"},
            idempotency_key="race-1", staged_path=str(duplicate),
        )
        assert result.id == winner.id
        assert not duplicate.exists()


# ----------------------------------------------------------------------
# 6. Grad-CAM cache ownership / key / atomicity
# ----------------------------------------------------------------------

@pytest.fixture
def gradcam_env(store, monkeypatch, tmp_path):
    _factory, owner_id, other_id, _storage = store
    image_path = tmp_path / "cat.png"
    from PIL import Image

    Image.new("RGB", (32, 32), (200, 40, 40)).save(image_path)
    session = SimpleNamespace(id="session-1", user_id=owner_id)
    record = SimpleNamespace(
        session=SimpleNamespace(id="session-1"),
        metadata=SimpleNamespace(
            architecture="resnet18",
            class_names=["cats", "dogs"],
            checkpoint=SimpleNamespace(sha256="a" * 64),
            preprocessing=SimpleNamespace(image_size=32),
        ),
    )
    calls = {"gradcam": 0, "load": 0}

    monkeypatch.setattr(
        image_error_analysis, "resolve_preview_image",
        lambda _session, _rel: (image_path, "image/png"),
    )
    monkeypatch.setattr(
        image_error_analysis, "get_image_model_record",
        lambda db, user_id, model_id, require_active=False: record,
    )

    def fake_load(db, user_id, model_id, require_active=False):
        calls["load"] += 1
        return SimpleNamespace(record=record, model=object())

    def fake_gradcam(model, architecture, image, *, preprocessing, target_class=None):
        calls["gradcam"] += 1
        return {
            "architecture": architecture,
            "predicted_class_index": 0,
            "target_class_index": 0 if target_class is None else target_class,
            "confidence": 0.9,
            "heatmap": [[0.5]],
            "overlay_png_base64": "AAAA",
        }

    monkeypatch.setattr(image_error_analysis, "load_image_model", fake_load)
    monkeypatch.setattr(image_error_analysis, "gradcam_overlay", fake_gradcam)
    return owner_id, other_id, session, image_path, calls


def test_gradcam_cache_after_ownership_and_atomic(gradcam_env):
    owner_id, other_id, session, _image, calls = gradcam_env
    result = image_error_analysis.explain_model_image(
        None, user_id=owner_id, model_version_id="model-1",
        session=session, relative_path="cats/cat.png",
    )
    assert result["predicted_class"] == "cats"
    assert calls == {"gradcam": 1, "load": 1}
    cache_dir = settings.REPORT_DIR / "image" / "gradcam"
    assert len(list(cache_dir.glob("*.json"))) == 1
    assert list(cache_dir.glob("*.tmp")) == []

    # Second call is served from cache without loading weights.
    again = image_error_analysis.explain_model_image(
        None, user_id=owner_id, model_version_id="model-1",
        session=session, relative_path="cats/cat.png",
    )
    assert again == result
    assert calls == {"gradcam": 1, "load": 1}

    # Another user never receives the cached explanation.
    with pytest.raises(image_error_analysis.ImageExplanationError) as exc:
        image_error_analysis.explain_model_image(
            None, user_id=other_id, model_version_id="model-1",
            session=session, relative_path="cats/cat.png",
        )
    assert exc.value.status_code == 404


def test_gradcam_cache_key_includes_image_content(gradcam_env):
    owner_id, _other, session, image_path, calls = gradcam_env
    image_error_analysis.explain_model_image(
        None, user_id=owner_id, model_version_id="model-1",
        session=session, relative_path="cats/cat.png",
    )
    from PIL import Image

    Image.new("RGB", (32, 32), (10, 200, 40)).save(image_path)
    image_error_analysis.explain_model_image(
        None, user_id=owner_id, model_version_id="model-1",
        session=session, relative_path="cats/cat.png",
    )
    assert calls["gradcam"] == 2
    cache_dir = settings.REPORT_DIR / "image" / "gradcam"
    assert len(list(cache_dir.glob("*.json"))) == 2


def test_gradcam_corrupt_cache_is_recomputed(gradcam_env):
    owner_id, _other, session, _image, calls = gradcam_env
    image_error_analysis.explain_model_image(
        None, user_id=owner_id, model_version_id="model-1",
        session=session, relative_path="cats/cat.png",
    )
    cache_file = next((settings.REPORT_DIR / "image" / "gradcam").glob("*.json"))
    cache_file.write_text("{partial", encoding="utf-8")
    result = image_error_analysis.explain_model_image(
        None, user_id=owner_id, model_version_id="model-1",
        session=session, relative_path="cats/cat.png",
    )
    assert result["predicted_class"] == "cats"
    assert calls["gradcam"] == 2
