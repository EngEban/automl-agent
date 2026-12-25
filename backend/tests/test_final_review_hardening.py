from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.core.trainer import _calculate_metrics
from app.db import crud
from app.db.models import AnalysisRun, Base, Session, User
from app.services import session_service


def _factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


def _user_session(db):
    user = User(email="final@example.test", hashed_password="x", is_active=True)
    db.add(user)
    db.commit()
    db.refresh(user)
    session = Session(user_id=user.id, name="d", source_type="upload", source_path="x")
    db.add(session)
    db.commit()
    db.refresh(session)
    return user, session


def test_sweeper_fails_only_stale_undispatched_queued_runs():
    factory = _factory()
    now = datetime.now(timezone.utc)
    with factory() as db:
        user, session = _user_session(db)
        stale = AnalysisRun(session_id=session.id, requested_by=user.id, status="queued", config_json={}, created_at=now - timedelta(hours=2))
        dispatched = AnalysisRun(session_id=session.id, requested_by=user.id, status="queued", task_id="t-1", config_json={}, created_at=now - timedelta(hours=2))
        fresh = AnalysisRun(session_id=session.id, requested_by=user.id, status="queued", config_json={}, created_at=now)
        running = AnalysisRun(session_id=session.id, requested_by=user.id, status="running", config_json={}, created_at=now - timedelta(hours=5))
        db.add_all([stale, dispatched, fresh, running])
        db.commit()
        swept = crud.sweep_stale_queued_runs(db, requested_by=user.id, older_than_seconds=3600, now=now)
        assert [r.id for r in swept] == [stale.id]
        for run in (stale, dispatched, fresh, running):
            db.refresh(run)
        assert stale.status == "failed" and stale.error_code == "task_dispatch_failed"
        assert dispatched.status == "queued"
        assert fresh.status == "queued"
        assert running.status == "running"


def test_probability_metrics_binary_and_absent_without_proba():
    y = [0, 0, 1, 1]
    pred = [0, 1, 1, 1]
    metrics = _calculate_metrics(y, pred, "classification", probabilities=[[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.1, 0.9]], classes=[0, 1])
    assert metrics["ROC_AUC"] == pytest.approx(1.0)
    assert 0.0 < metrics["PR_AUC"] <= 1.0
    plain = _calculate_metrics(y, pred, "classification")
    assert "ROC_AUC" not in plain and "PR_AUC" not in plain


def test_dataset_quota_blocks_second_import(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MAX_DATASETS_PER_USER", 1)
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(session_service, "SESSIONS_DIR", tmp_path / "sessions")
    factory = _factory()
    csv = b"a,b\n1,2\n3,4\n"
    with factory() as db:
        user, _session = _user_session(db)
        with pytest.raises(session_service.DatasetQuotaExceeded):
            session_service.create_session_from_upload(
                db, user_id=user.id, name="second", content=csv,
                original_filename="data.csv",
            )
