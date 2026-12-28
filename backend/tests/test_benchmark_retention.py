"""Benchmark retention policy tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import (
    FeatureSelectionBenchmark,
    FeatureSelectionBenchmarkCandidate,
    FeatureSelectionRecommendation,
    Session,
    User,
)
from app.services.feature_selection_benchmark import prune_benchmarks


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    yield session
    session.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def _owner(db):
    owner = User(email=f"{uuid4()}@example.test", is_active=True)
    db.add(owner)
    db.flush()
    dataset = Session(
        user_id=owner.id, name="retention", source_type="upload",
        source_path="/not-read", target_column="target", status="ready",
        dataset_meta={},
    )
    db.add(dataset)
    db.commit()
    return owner, dataset


def _benchmark(db, owner, dataset, *, status="completed", age_days=0):
    row = FeatureSelectionBenchmark(
        id=str(uuid4()), user_id=owner.id, session_id=dataset.id,
        status=status, request_json={}, request_digest="a" * 64,
        config_json={}, config_fingerprint="b" * 64,
        benchmark_fingerprint="c" * 64, target_column="target",
        task_type="classification", model_name="LogisticRegression",
        cv_folds=3, cv_scoring="F1_Weighted", random_state=42,
        dataset_fingerprint_algorithm="sha256:melyron-dataframe-v1",
        dataset_fingerprint_status="unavailable",
        dataset_fingerprint_reason="test",
        dataset_row_count=100, dataset_column_count=5,
        training_row_count=80, holdout_row_count=20, feature_column_count=4,
        created_at=datetime.now(timezone.utc) - timedelta(days=age_days),
    )
    db.add(row)
    db.flush()
    return row


def _ids(db):
    return set(db.scalars(select(FeatureSelectionBenchmark.id)))


def test_prune_by_age_keeps_active_and_recent(db, monkeypatch):
    monkeypatch.setattr(settings, "FS_BENCHMARK_RETENTION_DAYS", 90)
    owner, dataset = _owner(db)
    old = _benchmark(db, owner, dataset, age_days=120)
    recent = _benchmark(db, owner, dataset, age_days=1)
    active_old = _benchmark(db, owner, dataset, status="running", age_days=200)
    db.commit()
    assert prune_benchmarks(db, owner_id=owner.id) == 1
    db.commit()
    assert _ids(db) == {recent.id, active_old.id}
    assert old.id not in _ids(db)


def test_prune_by_count_keeps_newest(db, monkeypatch):
    monkeypatch.setattr(settings, "FS_BENCHMARK_RETENTION_MAX_PER_USER", 2)
    monkeypatch.setattr(settings, "FS_BENCHMARK_RETENTION_DAYS", 3650)
    owner, dataset = _owner(db)
    rows = [_benchmark(db, owner, dataset, age_days=age) for age in (30, 20, 10, 1)]
    db.commit()
    assert prune_benchmarks(db, owner_id=owner.id) == 2
    db.commit()
    assert _ids(db) == {rows[2].id, rows[3].id}


def test_prune_never_deletes_adopted(db, monkeypatch):
    monkeypatch.setattr(settings, "FS_BENCHMARK_RETENTION_DAYS", 1)
    owner, dataset = _owner(db)
    adopted = _benchmark(db, owner, dataset, age_days=100)
    recommendation = FeatureSelectionRecommendation(
        id=str(uuid4()), user_id=owner.id, session_id=dataset.id,
        status="pending", request_mode="advanced", request_json={},
        request_digest="d" * 64, context_digest="d" * 64,
        applicability_status="applicable", applicability_reason="test",
        decision_reason="test", decision_inputs_json={},
        planned_fallback_chain_json=[],
        dataset_fingerprint_algorithm="sha256:melyron-dataframe-v1",
        dataset_fingerprint_status="unavailable",
        dataset_fingerprint_reason="test",
        dataset_row_count=100, dataset_column_count=5,
        expires_at=datetime.now(timezone.utc) + timedelta(days=1),
    )
    db.add(recommendation)
    db.flush()
    db.add(FeatureSelectionBenchmarkCandidate(
        id=str(uuid4()), benchmark_id=adopted.id, user_id=owner.id,
        session_id=dataset.id, position=0, method="baseline",
        configuration_json=None, configuration_fingerprint="e" * 64,
        status="completed", recommendation_id=recommendation.id,
    ))
    db.commit()
    assert prune_benchmarks(db, owner_id=owner.id) == 0
    assert adopted.id in _ids(db)
