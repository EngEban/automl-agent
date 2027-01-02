"""Batch 03: application shutdown & recovery.

- Active-work counts ride in desktop /health (sanitized, omitted
  when unknown) so the shell can warn before closing stops work.
- POST /health/shutdown is the graceful channel: desktop-local,
  loopback, per-launch secret, registered handler only.
- Benchmarks orphaned by a lost broker message are re-dispatched
  by a bounded sweeper (previously only an idempotent replay could
  recover them).
- Imports carry an execution heartbeat: a running job whose worker
  died is reclaimed and restarted by the next delivery instead of
  sitting non-terminal until the Celery hard time limit, bounded
  by an attempt cap; a live owner's job is never re-executed.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, update
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    DatasetImportJob,
    FeatureSelectionBenchmark,
    Session as SessionModel,
    User,
)
from app.main import app
from app.services import dataset_import_service, desktop_shutdown
from app.services.desktop_active_work import active_work_counts
from app.services.desktop_launch import health_payload
from app.services.feature_selection_benchmark import recover_stale_benchmarks

LAUNCH_SECRET = "s" * 64
INSTANCE_ID = "test-instance-" + "b" * 32


@pytest.fixture
def factory(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    make = sessionmaker(bind=engine, expire_on_commit=False)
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
    from app.services import session_service

    monkeypatch.setattr(session_service, "SESSIONS_DIR", storage / "sessions")
    yield make
    engine.dispose()


def _owner(factory):
    with factory() as db:
        owner = User(email=f"{uuid4()}@example.test", hashed_password="x")
        db.add(owner)
        db.flush()
        dataset = SessionModel(
            user_id=owner.id, name="t", source_type="upload",
            source_path="x.csv",
        )
        db.add(dataset)
        db.commit()
        return owner.id, dataset.id


def _benchmark(db, owner_id, dataset_id, *, status, updated_age=0,
               heartbeat_age=None):
    now = datetime.now(timezone.utc)
    row = FeatureSelectionBenchmark(
        id=str(uuid4()), user_id=owner_id, session_id=dataset_id,
        status=status, request_json={}, request_digest="a" * 64,
        config_json={}, config_fingerprint="b" * 64,
        benchmark_fingerprint="c" * 64, target_column="target",
        task_type="classification", model_name="LogisticRegression",
        cv_folds=3, cv_scoring="F1_Weighted", random_state=42,
        dataset_fingerprint_algorithm="sha256:melyron-dataframe-v1",
        dataset_fingerprint_status="unavailable",
        dataset_fingerprint_reason="test",
        dataset_row_count=100, dataset_column_count=5,
        training_row_count=80, holdout_row_count=20,
        feature_column_count=4,
        created_at=now - timedelta(seconds=updated_age + 60),
        updated_at=now - timedelta(seconds=updated_age),
        heartbeat_at=(
            None if heartbeat_age is None
            else now - timedelta(seconds=heartbeat_age)
        ),
    )
    db.add(row)
    db.flush()
    return row


# --- active-work counts ---------------------------------------------------


def test_active_work_counts_only_non_terminal(factory):
    owner_id, dataset_id = _owner(factory)
    with factory() as db:
        for status in ("queued", "running", "cancelling", "succeeded"):
            db.add(AnalysisRun(
                session_id=dataset_id, requested_by=owner_id,
                status=status, config_json={},
            ))
        for status in ("running", "failed"):
            db.add(DatasetImportJob(
                user_id=owner_id, modality="tabular", source_kind="upload",
                status=status, request_json={},
            ))
        _benchmark(db, owner_id, dataset_id, status="queued")
        _benchmark(db, owner_id, dataset_id, status="completed")
        db.commit()
        assert active_work_counts(db) == {
            "runs": 3, "imports": 1, "benchmarks": 1, "total": 5,
        }


def test_active_work_counts_unknown_on_db_failure():
    class Broken:
        def scalar(self, *_args):
            raise RuntimeError("db gone")

    assert active_work_counts(Broken()) is None


def _desktop_settings(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "desktop")
    monkeypatch.setattr(settings, "APP_BASE_URL", "http://127.0.0.1:8100")
    monkeypatch.setattr(settings, "FRONTEND_URL", "http://tauri.localhost")
    monkeypatch.setattr(settings, "DEPLOYMENT_MODE", "auto")
    monkeypatch.setattr(settings, "MELYRON_DESKTOP_LAUNCH_SECRET", LAUNCH_SECRET)
    monkeypatch.setattr(settings, "MELYRON_DESKTOP_INSTANCE_ID", INSTANCE_ID)
    return settings


def test_health_payload_carries_active_work_on_desktop(monkeypatch):
    config = _desktop_settings(monkeypatch)
    monkeypatch.setattr(
        "app.services.desktop_active_work.active_work_counts",
        lambda: {"runs": 1, "imports": 0, "benchmarks": 2, "total": 3},
    )
    payload = health_payload(config, "0.1.0", None)
    assert payload["active_work"]["total"] == 3
    assert payload["status"] == "healthy"


def test_health_payload_omits_active_work_when_unknown(monkeypatch):
    config = _desktop_settings(monkeypatch)
    monkeypatch.setattr(
        "app.services.desktop_active_work.active_work_counts",
        lambda: None,
    )
    payload = health_payload(config, "0.1.0", None)
    assert "active_work" not in payload
    assert payload["status"] == "healthy"


def test_health_payload_web_unchanged(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    payload = health_payload(settings, "0.1.0", None)
    assert payload == {"status": "healthy", "version": "0.1.0"}


# --- graceful shutdown endpoint -------------------------------------------


@pytest.fixture
def shutdown_client(monkeypatch, tmp_path):
    _desktop_settings(monkeypatch)
    monkeypatch.setattr(
        settings, "REDIS_STATE_URL", f"sqlite:///{tmp_path}/state.db"
    )

    @asynccontextmanager
    async def isolated_lifespan(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", isolated_lifespan)
    desktop_shutdown.register_shutdown_handler(None)
    with TestClient(
        app, base_url="http://127.0.0.1:8100", client=("127.0.0.1", 50000)
    ) as client:
        yield client
    desktop_shutdown.register_shutdown_handler(None)


def test_shutdown_requires_launch_secret(shutdown_client):
    calls = []
    desktop_shutdown.register_shutdown_handler(lambda: calls.append(1))
    response = shutdown_client.post("/health/shutdown")
    assert response.status_code == 403
    response = shutdown_client.post(
        "/health/shutdown",
        headers={"X-Melyron-Desktop-Launch-Secret": "wrong" * 16},
    )
    assert response.status_code == 403
    assert calls == []


def test_shutdown_invokes_handler_once(shutdown_client):
    calls = []
    desktop_shutdown.register_shutdown_handler(lambda: calls.append(1))
    headers = {"X-Melyron-Desktop-Launch-Secret": LAUNCH_SECRET}
    first = shutdown_client.post("/health/shutdown", headers=headers)
    second = shutdown_client.post("/health/shutdown", headers=headers)
    assert first.status_code == second.status_code == 202
    assert calls == [1]


def test_shutdown_unavailable_without_handler(shutdown_client):
    response = shutdown_client.post(
        "/health/shutdown",
        headers={"X-Melyron-Desktop-Launch-Secret": LAUNCH_SECRET},
    )
    assert response.status_code == 503


def test_shutdown_invisible_off_desktop(shutdown_client, monkeypatch):
    desktop_shutdown.register_shutdown_handler(lambda: None)
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    response = shutdown_client.post(
        "/health/shutdown",
        headers={"X-Melyron-Desktop-Launch-Secret": LAUNCH_SECRET},
    )
    assert response.status_code == 404


# --- benchmark recovery sweeper -------------------------------------------


def test_benchmark_sweeper_redispatches_orphans(factory):
    owner_id, dataset_id = _owner(factory)
    dispatched = []
    with factory() as db:
        stale_queued = _benchmark(
            db, owner_id, dataset_id, status="queued", updated_age=3600
        )
        fresh_queued = _benchmark(
            db, owner_id, dataset_id, status="queued", updated_age=10
        )
        dead_running = _benchmark(
            db, owner_id, dataset_id, status="running",
            updated_age=3600, heartbeat_age=3600,
        )
        live_running = _benchmark(
            db, owner_id, dataset_id, status="running",
            updated_age=3600, heartbeat_age=5,
        )
        dead_cancelling = _benchmark(
            db, owner_id, dataset_id, status="cancelling",
            updated_age=3600, heartbeat_age=None,
        )
        completed = _benchmark(
            db, owner_id, dataset_id, status="completed", updated_age=3600
        )
        db.commit()
        counts = recover_stale_benchmarks(db, dispatch=dispatched.append)
        assert counts == {"redispatched": 3, "dispatch_failed": 0}
        assert set(dispatched) == {
            stale_queued.id, dead_running.id, dead_cancelling.id,
        }
        assert fresh_queued.id not in dispatched
        assert live_running.id not in dispatched
        assert completed.id not in dispatched
        # CAS touch bounds overlapping sweepers: immediate re-sweep
        # dispatches nothing again.
        counts = recover_stale_benchmarks(db, dispatch=dispatched.append)
        assert counts["redispatched"] == 0


def test_benchmark_sweeper_without_dispatcher_is_noop(factory):
    owner_id, dataset_id = _owner(factory)
    with factory() as db:
        _benchmark(
            db, owner_id, dataset_id, status="queued", updated_age=3600
        )
        db.commit()
        assert recover_stale_benchmarks(db) == {
            "redispatched": 0, "dispatch_failed": 0,
        }


# --- import heartbeat reclaim ----------------------------------------------


def _sample_job(factory, owner_id):
    with factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=owner_id, modality="image", source_kind="sample",
            request={"name": "reclaim"},
        )
        return str(job.id)


def _age_import(factory, job_id, *, seconds, status=None, attempts=None):
    values = {
        "updated_at": datetime.now(timezone.utc) - timedelta(seconds=seconds)
    }
    if status is not None:
        values["status"] = status
    if attempts is not None:
        values["attempt_count"] = attempts
    with factory() as db:
        db.execute(
            update(DatasetImportJob)
            .where(DatasetImportJob.id == job_id)
            .values(**values)
        )
        db.commit()


def test_import_redelivery_reclaims_dead_worker(factory):
    owner_id, _ = _owner(factory)
    job_id = _sample_job(factory, owner_id)
    # Previous worker claimed it, then the app closed: running with
    # a heartbeat far past the stale window.
    _age_import(factory, job_id, seconds=3600, status="running", attempts=1)
    with factory() as db:
        result = dataset_import_service.execute_import_job(
            db, job_id, task_id="original-task"
        )
        assert result["status"] == "succeeded"
        job = db.get(DatasetImportJob, job_id)
        assert job.attempt_count == 2
        assert len(db.scalars(select(SessionModel)).all()) == 2  # owner + import


def test_import_redelivery_never_races_live_worker(factory):
    owner_id, _ = _owner(factory)
    job_id = _sample_job(factory, owner_id)
    _age_import(factory, job_id, seconds=10, status="running", attempts=1)
    with factory() as db:
        result = dataset_import_service.execute_import_job(
            db, job_id, task_id="duplicate"
        )
        assert result["status"] == "running"
        assert db.get(DatasetImportJob, job_id).attempt_count == 1


def test_import_reclaim_attempt_cap_fails_for_manual_retry(factory):
    owner_id, _ = _owner(factory)
    job_id = _sample_job(factory, owner_id)
    _age_import(
        factory, job_id, seconds=3600, status="running",
        attempts=dataset_import_service.IMPORT_MAX_AUTO_ATTEMPTS,
    )
    with factory() as db:
        result = dataset_import_service.execute_import_job(
            db, job_id, task_id="original-task"
        )
        assert result["status"] == "failed"
        assert result["error_code"] == "stale_running"


def test_import_sweeper_redispatches_dead_running(factory):
    owner_id, _ = _owner(factory)
    job_id = _sample_job(factory, owner_id)
    _age_import(factory, job_id, seconds=3600, status="running", attempts=1)
    dispatched = []
    with factory() as db:
        counts = dataset_import_service.recover_stale_import_jobs(
            db, user_id=owner_id, dispatch=dispatched.append
        )
        assert counts["redispatched"] == 1
        assert dispatched == [job_id]
        # Requeued under CAS; the redelivery claims it normally.
        assert db.get(DatasetImportJob, job_id).status == "queued"


def test_import_sweeper_finalises_dead_cancelling_promptly(factory):
    owner_id, _ = _owner(factory)
    job_id = _sample_job(factory, owner_id)
    _age_import(
        factory, job_id, seconds=3600, status="cancelling", attempts=1
    )
    with factory() as db:
        counts = dataset_import_service.recover_stale_import_jobs(
            db, user_id=owner_id, dispatch=lambda _id: None
        )
        assert counts["cancelled"] == 1
        assert db.get(DatasetImportJob, job_id).status == "cancelled"
