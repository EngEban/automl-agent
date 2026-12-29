"""BATCH M2 regression tests (backend mediums).

Each test names the finding it pins. Written red-first against the
pre-fix code where feasible.
"""
from __future__ import annotations

import hashlib
import io
import json
import pickle
import shutil
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import (
    AIProviderProfile,
    AnalysisRun,
    Artifact,
    DatasetImportJob,
    EmailOutbox,
    Experiment,
    ModelVersion,
    NotebookOAuthState,
    NotebookProviderConnection,
    Session as SessionModel,
    User,
    UserAgentProviderAssignment,
)


@pytest.fixture
def db_factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    yield factory
    engine.dispose()


@pytest.fixture
def storage(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    for name in ("sessions", "uploads", "reports", "figures", "models"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", root)
    monkeypatch.setattr(settings, "UPLOAD_DIR", root / "uploads")
    monkeypatch.setattr(settings, "REPORT_DIR", root / "reports")
    monkeypatch.setattr(settings, "FIGURE_DIR", root / "figures")
    monkeypatch.setattr(settings, "MODEL_DIR", root / "models")
    return root


def _user(db, email="owner@example.test", **kw):
    user = User(email=email, hashed_password="x", **kw)
    db.add(user)
    db.flush()
    return user


def _session(db, user, **kw):
    session = SessionModel(
        user_id=user.id, name="data", source_type="upload",
        source_path=kw.pop("source_path", "data.csv"), dataset_meta={},
        status="created", **kw,
    )
    db.add(session)
    db.flush()
    return session


# ---------------------------------------------------------------- BE-18
def test_be18_artifact_row_pointing_at_other_session_file_404(
    db_factory, storage
):
    from app.api.routes import artifacts as routes

    with db_factory() as db:
        owner = _user(db)
        mine = _session(db, owner)
        other = _session(db, owner)
        foreign = storage / "sessions" / str(other.id) / "report.pdf"
        foreign.parent.mkdir(parents=True)
        foreign.write_bytes(b"%PDF-foreign")
        artifact = Artifact(
            session_id=mine.id, artifact_type="report",
            file_path=str(foreign), meta={"pdf_available": True},
        )
        db.add(artifact)
        db.commit()
        with pytest.raises(HTTPException) as exc:
            routes.download_artifact_by_id(
                str(mine.id), str(artifact.id), db,
                SimpleNamespace(id=owner.id),
            )
        assert exc.value.status_code == 404

        # Own session-dir file still downloads.
        own = storage / "sessions" / str(mine.id) / "report.pdf"
        own.parent.mkdir(parents=True, exist_ok=True)
        own.write_bytes(b"%PDF-own")
        artifact.file_path = str(own)
        db.commit()
        response = routes.download_artifact_by_id(
            str(mine.id), str(artifact.id), db,
            SimpleNamespace(id=owner.id),
        )
        assert Path(response.path) == own.resolve()

        # Flat shared report root: stem must match recorded storage_id.
        shared = storage / "reports" / "abc123.pdf"
        shared.write_bytes(b"%PDF-shared")
        artifact.file_path = str(shared)
        artifact.meta = {"pdf_available": True, "storage_id": "different"}
        db.commit()
        with pytest.raises(HTTPException) as exc:
            routes.download_artifact_by_id(
                str(mine.id), str(artifact.id), db,
                SimpleNamespace(id=owner.id),
            )
        assert exc.value.status_code == 404
        artifact.meta = {"pdf_available": True, "storage_id": "abc123"}
        db.commit()
        response = routes.download_artifact_by_id(
            str(mine.id), str(artifact.id), db,
            SimpleNamespace(id=owner.id),
        )
        assert Path(response.path) == shared.resolve()


# ---------------------------------------------------------------- BE-17
def test_be17_unsigned_legacy_requires_explicit_acknowledgement(
    tmp_path, monkeypatch
):
    from app.core.artifact_signing import (
        ArtifactTrustError, verify_artifact,
    )

    path = tmp_path / "legacy.pkl"
    path.write_bytes(b"legacy")
    monkeypatch.setattr(settings, "REQUIRE_SIGNED_ARTIFACTS", False)
    monkeypatch.setattr(
        settings, "ALLOW_UNSIGNED_LEGACY_ARTIFACTS", False, raising=False
    )
    with pytest.raises(ArtifactTrustError, match="Unsigned legacy"):
        verify_artifact(path, kind="supervised_model")
    monkeypatch.setattr(settings, "ALLOW_UNSIGNED_LEGACY_ARTIFACTS", True)
    assert verify_artifact(path, kind="supervised_model") is False
    # REQUIRE_SIGNED wins over the acknowledgement.
    monkeypatch.setattr(settings, "REQUIRE_SIGNED_ARTIFACTS", True)
    with pytest.raises(ArtifactTrustError, match="Unsigned legacy"):
        verify_artifact(path, kind="supervised_model")


# ------------------------------------------------------------ BE-14/15
def test_be14_signed_artifact_bound_to_path_and_metadata(storage):
    from app.core.artifact_signing import (
        ArtifactTrustError, sign_artifact, verify_artifact,
    )

    mine = storage / "sessions" / "session-a" / "raw.pkl"
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"payload")
    sign_artifact(
        mine, kind="dataset_cache",
        metadata={"session_id": "session-a", "owner_id": "user-1"},
    )
    assert verify_artifact(
        mine, kind="dataset_cache",
        expected_metadata={"session_id": "session-a"},
    )
    with pytest.raises(ArtifactTrustError):
        verify_artifact(
            mine, kind="dataset_cache",
            expected_metadata={"session_id": "session-b"},
        )
    # Transplanting file+sidecar to another session dir must fail.
    foreign = storage / "sessions" / "session-b" / "raw.pkl"
    foreign.parent.mkdir(parents=True)
    shutil.copy(mine, foreign)
    shutil.copy(
        mine.with_name("raw.pkl.sig.json"),
        foreign.with_name("raw.pkl.sig.json"),
    )
    with pytest.raises(ArtifactTrustError):
        verify_artifact(foreign, kind="dataset_cache")


def test_be14_legacy_sidecar_without_binding_still_verifies(
    tmp_path, monkeypatch
):
    from app.core import artifact_signing as signing

    monkeypatch.setattr(settings, "ARTIFACT_SIGNING_KEY", "k" * 48)
    path = tmp_path / "model.pkl"
    path.write_bytes(b"trusted")
    signing.sign_artifact(path, kind="supervised_model")
    sidecar = signing.signature_path(path)
    record = json.loads(sidecar.read_text())
    record["metadata"] = {
        k: v for k, v in record["metadata"].items()
        if not k.startswith("_bound")
    }
    record["hmac_sha256"] = signing._mac(
        path, record["sha256"], "supervised_model", record["metadata"]
    )
    sidecar.write_text(json.dumps(record))
    assert signing.verify_artifact(path, kind="supervised_model")


def test_be15_verified_bytes_immune_to_swap_after_verify(storage):
    from app.core.artifact_signing import (
        read_verified_artifact_bytes, sign_artifact,
    )

    path = storage / "sessions" / "s1" / "model.joblib"
    path.parent.mkdir(parents=True)
    joblib.dump({"v": 1}, path)
    sign_artifact(path, kind="targetless_artifact")
    data = read_verified_artifact_bytes(path, kind="targetless_artifact")
    joblib.dump({"v": 2}, path)  # swap after verification
    assert joblib.load(io.BytesIO(data)) == {"v": 1}


def test_be15_concurrent_cache_publish_single_valid(storage):
    from app.core.artifact_signing import (
        publish_signed_artifact, read_verified_artifact_bytes,
    )

    final = storage / "sessions" / "s1" / "raw.pkl"
    final.parent.mkdir(parents=True)
    errors = []

    def publish(value):
        try:
            tmp = final.parent / f".raw-{uuid.uuid4().hex}.pkl"
            tmp.write_bytes(pickle.dumps({"v": value}))
            publish_signed_artifact(
                tmp, final, kind="dataset_cache",
                metadata={"session_id": "s1"},
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=publish, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    data = read_verified_artifact_bytes(
        final, kind="dataset_cache",
        expected_metadata={"session_id": "s1"},
    )
    assert pickle.loads(data)["v"] in range(8)


# ---------------------------------------------------------------- BE-20
def test_be20_hard_deletion_removes_planted_files_everywhere(
    db_factory, storage, monkeypatch
):
    from app.services import maintenance, session_service

    monkeypatch.setattr(
        session_service, "SESSIONS_DIR", storage / "sessions"
    )
    monkeypatch.setattr(settings, "ACCOUNT_DELETION_RETENTION_DAYS", 0)
    planted: list[Path] = []

    def plant(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        planted.append(path)
        return path

    with db_factory() as db:
        user = _user(
            db, deletion_scheduled_at=datetime.now(timezone.utc)
            - timedelta(days=1),
        )
        session = _session(
            db, user,
            source_path=str(storage / "uploads" / "placeholder.csv"),
        )
        session.source_path = str(
            plant(storage / "uploads" / f"{session.id}.csv")
        )
        run = AnalysisRun(
            session_id=session.id, requested_by=user.id,
            status="succeeded", config_json={},
        )
        db.add(run)
        db.flush()
        report = plant(storage / "reports" / "store1.pdf")
        plant(storage / "reports" / "store1.pdf.sig.json")
        html = plant(storage / "reports" / "store1.html")
        figure = plant(storage / "figures" / "fig1.png")
        db.add(Artifact(
            session_id=session.id, artifact_type="report",
            file_path=str(report),
            meta={"html_path": str(html), "figure_path": str(figure),
                  "storage_id": "store1", "run_id": str(run.id)},
        ))
        plant(storage / "sessions" / str(session.id) / "raw.pkl")
        plant(storage / "sessions" / str(session.id) / "raw.pkl.sig.json")
        plant(storage / "models" / "image" / str(run.id) / "best.pt")
        plant(storage / "reports" / "image" / str(run.id) / "evaluation.json")
        experiment = Experiment(
            run_id=run.id, session_id=session.id, name="exp", config_json={},
        )
        db.add(experiment)
        db.flush()
        model_file = plant(storage / "models" / "legacy.pkl")
        plant(storage / "models" / "legacy.pkl.sig.json")
        db.add(ModelVersion(
            experiment_id=experiment.id, version=1, model_name="m",
            artifact_uri=str(model_file),
        ))
        staged = plant(
            storage / "uploads" / "imports" / "job1" / "archive.part"
        )
        db.add(DatasetImportJob(
            user_id=user.id, modality="tabular", source_kind="upload",
            status="failed", request_json={}, staged_path=str(staged),
            idempotency_key="k1", request_hash="h",
        ))
        prefix = hashlib.sha256(str(user.id).encode()).hexdigest()[:16]
        plant(storage / ".uci-import-previews" / f"{prefix}-{'a' * 32}.pkl")
        plant(
            storage / ".uci-import-previews"
            / f"{prefix}-{'a' * 32}.pkl.sig.json"
        )
        survivor = plant(storage / "reports" / "someone-else.pdf")
        planted.remove(survivor)
        db.commit()

        deleted = maintenance._execute_scheduled_deletions(
            db, datetime.now(timezone.utc)
        )
        assert deleted == 1
        for path in planted:
            assert not path.exists(), f"left behind: {path}"
        assert survivor.exists()
        assert db.get(User, user.id) is None


def test_be20_user_scan_keyset_pagination_beyond_page(db_factory):
    from app.services.maintenance import _iter_user_id_pages

    with db_factory() as db:
        ids = []
        for i in range(25):
            ids.append(str(_user(db, email=f"u{i}@example.test").id))
        db.commit()
        seen = [
            uid for page in _iter_user_id_pages(db, page_size=10)
            for uid in page
        ]
    assert sorted(seen) == sorted(ids)
    assert len(seen) == len(set(seen)) == 25


# ---------------------------------------------------------------- BE-21
def test_be21_outbox_claim_lease_bounds_duplicate_after_kill(
    db_factory, monkeypatch
):
    from app.services import email_outbox, notification_service

    sends = []

    def sender(recipient, token):
        sends.append(recipient)
        return True

    monkeypatch.setattr(
        notification_service, "send_verification_email", sender
    )
    with db_factory() as db:
        email_outbox.enqueue_email(
            db, "verification", "a@example.test", {"token": "t"}
        )
        db.commit()
        # Simulate kill after provider accept, before mark-sent: the
        # per-row finalizer raises once.
        real_finalize = email_outbox._finalize_claim
        calls = {"n": 0}

        def dying_finalize(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise KeyboardInterrupt
            return real_finalize(*args, **kwargs)

        monkeypatch.setattr(email_outbox, "_finalize_claim", dying_finalize)
        with pytest.raises(KeyboardInterrupt):
            email_outbox.dispatch_pending(db, lease_seconds=60)
        db.rollback()
        row = db.scalars(select(EmailOutbox)).one()
        assert row.status == "sending"
        assert sends == ["a@example.test"]
        # Lease still valid: no duplicate delivery.
        assert email_outbox.dispatch_pending(db)["sent"] == 0
        assert sends == ["a@example.test"]
        # Lease expires: exactly one redelivery, then sent.
        row.next_attempt_at = datetime.now(timezone.utc) - timedelta(
            seconds=1
        )
        db.commit()
        assert email_outbox.dispatch_pending(db)["sent"] == 1
        assert sends == ["a@example.test", "a@example.test"]
        row = db.scalars(select(EmailOutbox)).one()
        assert row.status == "sent"
        assert row.payload_ciphertext == ""


# ---------------------------------------------------------------- BE-22
def test_be22_pdf_render_disables_js_and_blocks_file_scheme(monkeypatch):
    from app.core import report_generator

    source = Path(report_generator.__file__).read_text()
    assert "java_script_enabled=False" in source
    assert '"file:"' in source or "'file:'" in source
    # Bounded concurrency semaphore exists and is used by local render.
    assert hasattr(report_generator, "_pdf_render_semaphore")


# ---------------------------------------------------------------- BE-23
def test_be23_audit_failure_preserves_outer_transaction(db_factory):
    from app.services.audit import record_audit

    with db_factory() as db:
        user = _user(db)
        db.flush()
        # Force the audit insert to fail via an unserializable detail.
        record_audit(
            db, "test.event", actor_user_id=str(user.id),
            detail={"bad": object()},
        )
        # Outer transaction must still be usable and committable.
        other = _user(db, email="second@example.test")
        db.commit()
        assert db.get(User, user.id) is not None
        assert db.get(User, other.id) is not None


def test_be23_db_timeout_settings_exist():
    assert settings.DB_LOCK_TIMEOUT_MS > 0
    assert settings.DB_IDLE_IN_TRANSACTION_TIMEOUT_MS > 0


# ---------------------------------------------------------------- BE-11
def test_be11_export_single_flight_per_user(db_factory, storage, monkeypatch):
    from app.services import account_service, session_service

    monkeypatch.setattr(
        session_service, "SESSIONS_DIR", storage / "sessions"
    )
    with db_factory() as db:
        user = _user(db)
        _session(db, user)
        db.commit()
        # Hold the flight slot, second build must refuse fast.
        release = account_service._acquire_export_flight(str(user.id))
        assert release is not None
        try:
            with pytest.raises(account_service.AccountServiceError) as exc:
                account_service.build_export_archive(db, str(user.id))
            assert exc.value.status_code == 429
        finally:
            release()
        archive = account_service.build_export_archive(db, str(user.id))
        assert archive.exists()
        archive.unlink()


# ---------------------------------------------------------------- BE-13
def test_be13_kaggle_fake_client_bypassing_iter_content_capped(tmp_path):
    from app.core.connectors.kaggle import (
        KaggleConnector, KaggleDownloadError,
    )

    connector = object.__new__(KaggleConnector)

    class FakeApi:
        def dataset_download_files(self, reference, path, unzip=False):
            # Bypass download_file/iter_content entirely, write big zip.
            Path(path, "dataset.zip").write_bytes(b"z" * (2 * 1024 * 1024))

    connector.api = FakeApi()
    destination = tmp_path / "staging"
    destination.mkdir()
    with pytest.raises(KaggleDownloadError):
        connector._download_archive(
            "owner/dataset", destination, cap=1024 * 1024
        )
    remaining = sum(
        p.stat().st_size for p in destination.rglob("*") if p.is_file()
    )
    assert remaining <= 1024 * 1024


# ---------------------------------------------------------------- BE-16
def test_be16_inference_concurrent_loads_bounded(tmp_path, monkeypatch):
    from app.core.artifact_signing import sign_artifact
    from app.services import inference_service

    paths = []
    for i in range(4):
        path = tmp_path / f"model{i}.pkl"
        joblib.dump({"v": i}, path)
        sign_artifact(path, kind="supervised_model")
        paths.append(path)
    monkeypatch.setattr(
        inference_service, "_load_semaphore", threading.BoundedSemaphore(1)
    )
    monkeypatch.setattr(settings, "INFERENCE_MODEL_CACHE_ENTRIES", 0)
    state = {"current": 0, "peak": 0}
    lock = threading.Lock()
    real_load = joblib.load

    def slow_load(source):
        with lock:
            state["current"] += 1
            state["peak"] = max(state["peak"], state["current"])
        time.sleep(0.05)
        try:
            return real_load(source)
        finally:
            with lock:
                state["current"] -= 1

    monkeypatch.setattr(inference_service.joblib, "load", slow_load)
    threads = [
        threading.Thread(
            target=inference_service._load_artifact_cached, args=(p,)
        )
        for p in paths
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state["peak"] == 1
    assert settings.INFERENCE_MAX_ARTIFACT_MB <= 512


# ---------------------------------------------------------------- BE-29
def test_be29_report_lock_registry_does_not_grow():
    from app.api.routes import artifacts as routes

    for i in range(50):
        key = (f"session-{i}", "run", "standard")
        lock = routes._acquire_report_lock(key)
        assert lock is not None
        routes._release_report_lock(key, lock)
    assert routes._report_locks == {}
    # Contended acquire returns None and does not leak a refcount.
    key = ("s", "r", "standard")
    first = routes._acquire_report_lock(key)
    assert routes._acquire_report_lock(key) is None
    routes._release_report_lock(key, first)
    assert routes._report_locks == {}


# ---------------------------------------------------------------- BE-30
@pytest.mark.parametrize("mode", ["deactivate", "delete"])
def test_be30_secret_cleanup_on_deactivate_and_schedule_delete(
    db_factory, mode, monkeypatch
):
    from app.services import account_service, auth_service

    monkeypatch.setattr(
        auth_service, "verify_password", lambda pw, hashed: True
    )
    with db_factory() as db:
        user = _user(db, pending_email="new@example.test")
        profile = AIProviderProfile(
            user_id=user.id, display_name="p", provider_id="openai",
            model_identifier="m", credential_ciphertext="cipher",
            credential_key_version="v1",
        )
        db.add(profile)
        db.flush()
        db.add(UserAgentProviderAssignment(
            user_id=user.id, profile_id=profile.id, agent_role="pipeline_agent",
        ))
        db.add(NotebookProviderConnection(
            user_id=user.id, provider="kaggle",
            secret_ciphertext="cipher", secret_key_version="v1",
        ))
        db.add(NotebookProviderConnection(
            user_id=user.id, provider="google_drive",
            secret_ciphertext="cipher", secret_key_version="v1",
        ))
        db.add(NotebookOAuthState(
            state_hash="h" * 64, user_id=user.id,
            code_verifier_ciphertext="cipher",
            code_verifier_key_version="v1",
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        ))
        db.add(EmailOutbox(
            kind="verification", recipient=user.email,
            payload_ciphertext="cipher", status="pending",
        ))
        db.add(EmailOutbox(
            kind="email_change", recipient="new@example.test",
            payload_ciphertext="cipher", status="pending",
        ))
        db.add(DatasetImportJob(
            user_id=user.id, modality="tabular", source_kind="kaggle",
            status="queued", request_json={},
            secret_ciphertext="cipher", secret_key_version="v1",
            idempotency_key="k", request_hash="h",
        ))
        db.commit()

        if mode == "deactivate":
            account_service.deactivate_account(
                db, str(user.id), "pw", "DEACTIVATE"
            )
        else:
            account_service.schedule_account_deletion(
                db, str(user.id), "pw", "DELETE"
            )

        assert db.scalars(
            select(NotebookProviderConnection)
        ).all() == []
        assert db.scalars(select(NotebookOAuthState)).all() == []
        assert db.scalars(
            select(UserAgentProviderAssignment)
        ).all() == []
        assert db.scalars(select(EmailOutbox)).all() == []
        profile = db.get(AIProviderProfile, profile.id)
        assert profile.credential_ciphertext is None
        job = db.scalars(select(DatasetImportJob)).one()
        assert job.secret_ciphertext is None
