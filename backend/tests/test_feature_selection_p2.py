"""P2 Advanced Recommendation: reserved/release, fallback chain, integrity.

Concurrency races run on a file-backed SQLite database with separate
connections (conditional updates are the atomicity mechanism there). When a
disposable PostgreSQL database is explicitly configured through
FEATURE_SELECTION_TEST_DATABASE_URL + FEATURE_SELECTION_TEST_DATABASE_DISPOSABLE=1
the same races run against PostgreSQL, where SELECT FOR UPDATE also applies.
No PostgreSQL was available in the P2 execution environment, so the
PostgreSQL variant is present but unexecuted there.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sklearn.dummy import DummyClassifier

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.agents.pipeline_agent.agent import _apply_trusted_options
from app.agents.pipeline_agent.planning import prepare_request_plan
from app.core import trainer
from app.core.feature_selection import FeatureSelectionError
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    Experiment,
    FeatureSelectionRecommendation,
    Session as DatasetSession,
    User,
)
from app.schemas.chat import AnalysisOptions
from app.schemas.feature_selection import FeatureSelectionConfig
from app.schemas.feature_selection_recommendation import (
    FeatureSelectionRecommendationRequest,
)
from app.services import core_execution_service
from app.services import feature_selection_recommendation as service
from app.services.model_registry import _feature_selection_execution_projection
from app.services.rate_limit import limit_for_path


def _frame(rows: int = 180) -> pd.DataFrame:
    values = np.arange(rows)
    data = {
        f"feature_{index}": (values * (index + 3) + index * 11) % (37 + index % 13)
        for index in range(40)
    }
    data["target"] = (values % 7 < 3).astype(int)
    return pd.DataFrame(data)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _owner_session(db) -> tuple[User, DatasetSession]:
    owner = User(email=f"{uuid4()}@example.test", is_active=True)
    db.add(owner)
    db.flush()
    dataset = DatasetSession(
        user_id=owner.id,
        name="p2 test",
        source_type="upload",
        source_path="/not-read-by-test",
        target_column="target",
        status="ready",
        dataset_meta={},
    )
    db.add(dataset)
    db.commit()
    return owner, dataset


def _approved(db, owner, dataset, frame):
    pending = service.create_persisted_recommendation(
        db,
        owner_id=owner.id,
        request=FeatureSelectionRecommendationRequest.model_validate(
            {
                "session_id": dataset.id,
                "selection_request": {"mode": "auto"},
                "options": {"target_column": "target"},
            }
        ),
        frame=frame,
        stored_target="target",
    )
    service.approve_recommendation(
        db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    return pending


def _advanced_run(db, owner, dataset) -> AnalysisRun:
    run = AnalysisRun(
        session_id=dataset.id,
        requested_by=owner.id,
        status="running",
        config_json={"mode": "advanced", "analysis_options": {"target_column": "target"}},
        task_id=str(uuid4()),
    )
    db.add(run)
    db.commit()
    return run


def _reserve(db, owner, dataset, run, recommendation_id, frame):
    return service.reserve_recommendation_for_training(
        db,
        recommendation_id=recommendation_id,
        owner_id=owner.id,
        session_id=dataset.id,
        run_id=run.id,
        training_arguments={"target_column": "target"},
        frame=frame,
    )


def test_release_after_failure_restores_approval_for_reuse(db):
    owner, dataset = _owner_session(db)
    frame = _frame()
    pending = _approved(db, owner, dataset, frame)
    run = _advanced_run(db, owner, dataset)
    _reserve(db, owner, dataset, run, pending.recommendation_id, frame)

    released = service.release_reserved_recommendation(
        db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        run_id=run.id,
        reason="training_failed",
    )
    assert released == "approved"
    record = db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    assert record.status == "approved"
    assert record.training_run_id is None
    assert record.last_training_run_id == run.id
    assert record.released_at is not None
    assert record.release_reason == "training_failed"
    assert record.consumed_at is None
    # Idempotent release for the same run.
    assert service.release_reserved_recommendation(
        db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        run_id=run.id,
        reason="training_failed",
    ) == "approved"

    # The same approval can be reserved again for a new run under the same
    # conditions, with freshness re-checked at reservation.
    retry_run = _advanced_run(db, owner, dataset)
    reserved = _reserve(db, owner, dataset, retry_run, pending.recommendation_id, frame)
    assert reserved.reservation_count == 2
    assert service.finalize_reserved_recommendation(
        db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        run_id=retry_run.id,
    )
    record = db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    assert record.status == "consumed"
    assert record.training_run_id == retry_run.id


def test_released_approval_rechecks_freshness_before_reuse(db):
    owner, dataset = _owner_session(db)
    frame = _frame()
    pending = _approved(db, owner, dataset, frame)
    run = _advanced_run(db, owner, dataset)
    _reserve(db, owner, dataset, run, pending.recommendation_id, frame)
    service.release_reserved_recommendation(
        db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        run_id=run.id,
        reason="training_cancelled",
    )
    changed = _frame()
    changed.loc[0, "feature_0"] += 100
    retry_run = _advanced_run(db, owner, dataset)
    with pytest.raises(service.RecommendationLifecycleError, match="no longer matches"):
        _reserve(db, owner, dataset, retry_run, pending.recommendation_id, changed)
    record = db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    assert record.status == "stale"
    assert record.stale_reason == "dataset_fingerprint_changed"


def test_release_after_expiry_expires_instead_of_restoring(db):
    owner, dataset = _owner_session(db)
    frame = _frame()
    pending = _approved(db, owner, dataset, frame)
    run = _advanced_run(db, owner, dataset)
    _reserve(db, owner, dataset, run, pending.recommendation_id, frame)
    record = db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    record.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    db.commit()
    assert service.release_reserved_recommendation(
        db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        run_id=run.id,
        reason="training_failed",
    ) == "expired"
    assert db.get(FeatureSelectionRecommendation, pending.recommendation_id).status == "expired"


def test_terminal_run_recovers_orphaned_reservation(db):
    owner, dataset = _owner_session(db)
    frame = _frame()
    pending = _approved(db, owner, dataset, frame)
    run = _advanced_run(db, owner, dataset)
    _reserve(db, owner, dataset, run, pending.recommendation_id, frame)
    # Simulate a crash: run failed, nobody released the reservation.
    run.status = "failed"
    db.commit()
    response = service.get_recommendation(
        db, recommendation_id=pending.recommendation_id, owner_id=owner.id
    )
    assert response.lifecycle_status == "approved"
    assert response.release_reason == "run_terminal_recovered"
    assert response.training_run_id is None
    assert response.last_training_run_id == run.id

    retry_run = _advanced_run(db, owner, dataset)
    _reserve(db, owner, dataset, retry_run, pending.recommendation_id, frame)
    retry_run.status = "completed"
    db.commit()
    response = service.get_recommendation(
        db, recommendation_id=pending.recommendation_id, owner_id=owner.id
    )
    assert response.lifecycle_status == "consumed"
    assert response.execution_status == "authorization_consumed"


def test_training_run_link_is_a_real_fk_with_unique_index(db):
    owner, dataset = _owner_session(db)
    frame = _frame()
    first = _approved(db, owner, dataset, frame)
    second = _approved(db, owner, dataset, frame)
    run = _advanced_run(db, owner, dataset)
    _reserve(db, owner, dataset, run, first.recommendation_id, frame)
    # A second recommendation cannot link to the same run.
    other = db.get(FeatureSelectionRecommendation, second.recommendation_id)
    other.status = "reserved"
    other.training_run_id = run.id
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
    # Nor to a run that does not exist.
    other = db.get(FeatureSelectionRecommendation, second.recommendation_id)
    other.status = "reserved"
    other.training_run_id = str(uuid4())
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_not_applicable_proposal_is_not_persisted_as_pending(db):
    owner, dataset = _owner_session(db)
    frame = _frame()
    frame["target"] = np.linspace(0.0, 10.0, len(frame))
    with pytest.raises(service.RecommendationGenerationError, match="classification"):
        service.create_persisted_recommendation(
            db,
            owner_id=owner.id,
            request=FeatureSelectionRecommendationRequest.model_validate(
                {
                    "session_id": dataset.id,
                    "selection_request": {
                        "mode": "manual",
                        "config": {"method": "chi2", "top_k": 5},
                    },
                    "options": {"target_column": "target", "task_type": "regression"},
                }
            ),
            frame=frame,
            stored_target="target",
        )
    assert db.query(FeatureSelectionRecommendation).count() == 0


def test_materialized_attempts_match_the_approved_chain():
    proposal = FeatureSelectionConfig.model_validate(
        {"method": "mutual_information", "top_k": 50}
    )
    attempts = service.materialize_planned_attempts(
        proposal,
        ["mutual_information", "univariate_test", "variance_filter", "baseline"],
        {"mutual_information_dense_safe": True},
    )
    assert [attempt["method"] for attempt in attempts] == [
        "mutual_information",
        "univariate_test",
        "variance_filter",
        "baseline",
    ]
    assert attempts[1]["configuration"]["method"] == "univariate_test"
    assert attempts[1]["configuration"]["top_k"] == 50
    assert attempts[2]["configuration"]["method"] == "variance_filter"
    assert attempts[2]["configuration"]["threshold"] == 0.0
    assert attempts[-1]["configuration"] is None

    # Dense-unsafe Mutual Information is omitted, exactly as in Simple Auto.
    proposal = FeatureSelectionConfig.model_validate(
        {"method": "univariate_test", "top_k": 50}
    )
    attempts = service.materialize_planned_attempts(
        proposal,
        ["mutual_information", "univariate_test", "variance_filter", "baseline"],
        {"mutual_information_dense_safe": False},
    )
    assert [attempt["method"] for attempt in attempts] == [
        "univariate_test",
        "variance_filter",
        "baseline",
    ]

    # A manual proposal authorizes only itself (no silent substitution).
    manual = FeatureSelectionConfig.model_validate({"method": "rfe", "top_k": 5})
    attempts = service.materialize_planned_attempts(manual, [], {})
    assert [attempt["method"] for attempt in attempts] == ["rfe"]


def test_recommendation_option_is_exclusive_and_trusted():
    with pytest.raises(ValueError, match="cannot be combined"):
        AnalysisOptions.model_validate(
            {
                "feature_selection_recommendation_id": str(uuid4()),
                "feature_selection": {"method": "rfe", "top_k": 5},
            }
        )
    plan = prepare_request_plan(
        session_id="s", user_message="Train a model", mode="advanced"
    )
    recommendation_id = str(uuid4())
    arguments = _apply_trusted_options(
        "train_models",
        {
            "feature_selection": {"method": "rfe", "top_k": 5},
            "feature_selection_recommendation_id": str(uuid4()),
        },
        {"feature_selection_recommendation_id": recommendation_id},
        plan,
    )
    # Only the trusted Advanced option survives; model proposals are dropped.
    assert arguments["feature_selection_recommendation_id"] == recommendation_id
    assert "feature_selection" not in arguments


def test_recommendation_endpoints_are_rate_limited():
    assert limit_for_path("/api/feature-selection/recommendation", "POST") is not None
    assert (
        limit_for_path("/api/feature-selection/recommendations/x/approve", "POST")
        is not None
    )
    assert limit_for_path("/api/feature-selection/recommendations/x", "GET") is None


# --- Core fallback-chain execution -----------------------------------------


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        owner = User(email="p2-owner@example.test", hashed_password="x")
        session.add(owner)
        session.flush()
        dataset = DatasetSession(
            user_id=owner.id,
            name="p2 fixture",
            source_type="upload",
            source_path="p2-fixture.csv",
            target_column="label",
        )
        session.add(dataset)
        session.commit()
        result = SimpleNamespace(
            factory=factory, owner_id=owner.id, session_id=dataset.id
        )
    try:
        yield result
    finally:
        engine.dispose()


def _wide_frame(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(41)
    values = rng.normal(size=(rows, 40))
    frame = pd.DataFrame(values, columns=[f"feature_{i}" for i in range(40)])
    frame["label"] = np.where(
        values[:, 0] + rng.normal(scale=0.35, size=rows) > 0, "yes", "no"
    )
    return frame


def _plan() -> dict:
    configuration = FeatureSelectionConfig.model_validate(
        {"method": "univariate_test", "top_k": 10}
    ).model_dump(mode="json", exclude_none=True)
    return {
        "recommendation_id": str(uuid4()),
        "request_mode": "auto",
        "configuration": configuration,
        "attempts": service.materialize_planned_attempts(
            FeatureSelectionConfig.model_validate(configuration),
            ["univariate_test", "variance_filter", "baseline"],
            {"mutual_information_dense_safe": True},
        ),
        "planned_fallback_chain": ["univariate_test", "variance_filter", "baseline"],
        "policy_version": "1",
        "policy_rule_id": "R4",
        "decision_reason": "Estimated transformed width is between 26 and 150 inclusive.",
        "dataset_fingerprint": {
            "status": "available",
            "algorithm": "sha256:melyron-dataframe-v1",
            "sha256": "a" * 64,
            "reason": None,
            "row_count": 120,
            "column_count": 41,
        },
        "reservation_count": 1,
    }


def _train_with_plan(store, monkeypatch, tmp_path, failing_methods: set[str]):
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda _task_type, **_kwargs: [
            ("dummy_classifier", DummyClassifier(strategy="most_frequent"))
        ],
    )
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_a: "chart")
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_a: "chart")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_a: "chart")
    original = core_execution_service.run_training_evaluation

    def flaky(*args, **kwargs):
        config = (kwargs.get("trainer_options") or {}).get("feature_selection_config")
        if config and config.get("method") in failing_methods:
            raise trainer.AutoPolicySelectorFailure(
                config["method"],
                "fit",
                FeatureSelectionError("selector could not complete safely"),
            )
        return original(*args, **kwargs)

    monkeypatch.setattr(core_execution_service, "run_training_evaluation", flaky)
    with store.factory() as session:
        run = AnalysisRun(
            session_id=store.session_id,
            requested_by=store.owner_id,
            status="running",
            config_json={"execution_kind": "agent", "mode": "advanced", "analysis_options": {}},
        )
        session.add(run)
        session.commit()
        run_id = run.id
    plan = _plan()
    arguments = {
        "target_column": "label",
        "task_type": "classification",
        "model_selection": ["LogisticRegression"],
        "cv_folds": 2,
        "tuning_enabled": False,
        "feature_selection": plan["configuration"],
    }
    context = core_execution_service.CoreExecutionContext(
        dataset_loader=lambda _db, _sid: _wide_frame(),
        session_dir=tmp_path / "p2",
        check_cancellation=lambda _rid: None,
        cancellation_requested=lambda _rid: False,
        session_factory=store.factory,
    )
    with store.factory() as session:
        result = core_execution_service.execute_training(
            store.session_id,
            arguments,
            session,
            run_id=run_id,
            user_id=store.owner_id,
            context=context,
            feature_selection_recommendation_plan=plan,
        )
        run = session.get(AnalysisRun, run_id)
        experiment = session.scalar(
            select(Experiment).where(Experiment.run_id == run_id)
        )
    return result, run, experiment


def test_approved_chain_falls_back_to_next_selector_with_record(
    store, monkeypatch, tmp_path
):
    result, run, experiment = _train_with_plan(
        store, monkeypatch, tmp_path, {"univariate_test"}
    )
    execution = result["feature_selection_execution"]
    assert execution["source"] == "advanced_recommendation"
    assert execution["outcome"] == "selector_applied_after_fallback"
    assert execution["fallback_used"] is True
    assert [attempt["method"] for attempt in execution["attempts"]] == [
        "univariate_test",
        "variance_filter",
    ]
    assert execution["attempts"][0]["status"] == "selector_failed"
    assert execution["attempts"][0]["failure_category"]
    assert execution["effective"]["method"] == "variance_filter"
    assert execution["policy"]["applied"] is True
    record = run.config_json["feature_selection_recommendation_execution"]
    assert record["status"] == "completed"
    assert record["outcome"] == "selector_applied_after_fallback"
    assert record["planned_attempts"][-1]["method"] == "baseline"
    assert experiment.config_json["feature_selection"]["method"] == "variance_filter"
    projection = _feature_selection_execution_projection(execution)
    assert projection["source"] == "advanced_recommendation"
    assert projection["fallback_used"] is True
    assert projection["recommendation_id"] == execution["recommendation_id"]


def test_approved_chain_returns_to_baseline_last(store, monkeypatch, tmp_path):
    result, run, experiment = _train_with_plan(
        store, monkeypatch, tmp_path, {"univariate_test", "variance_filter"}
    )
    execution = result["feature_selection_execution"]
    assert execution["outcome"] == "baseline_after_selection_failures"
    assert execution["fallback_used"] is True
    assert [attempt["method"] for attempt in execution["attempts"]] == [
        "univariate_test",
        "variance_filter",
        "baseline",
    ]
    assert execution["attempts"][-1]["status"] == "baseline_used"
    assert execution["effective"]["applied"] is False
    assert result["feature_selection"] == {"enabled": False}
    # The model was produced by the baseline, not the approved selector.
    assert experiment.config_json["feature_selection"] is None
    record = run.config_json["feature_selection_recommendation_execution"]
    assert record["status"] == "completed"
    assert record["fallback_used"] is True


# --- Concurrency races -------------------------------------------------------


def _race_factory(tmp_path: Path):
    """File SQLite by default; disposable PostgreSQL when explicitly set."""
    database_url = os.environ.get("FEATURE_SELECTION_TEST_DATABASE_URL")
    if (
        database_url
        and os.environ.get("FEATURE_SELECTION_TEST_DATABASE_DISPOSABLE") == "1"
    ):
        engine = create_engine(database_url, pool_pre_ping=True)
        Base.metadata.drop_all(engine)
        Base.metadata.create_all(engine)
        return engine, sessionmaker(bind=engine, expire_on_commit=False)
    engine = create_engine(
        f"sqlite+pysqlite:///{tmp_path / 'race.db'}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def _pragmas(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, expire_on_commit=False)


def _race_setup(factory):
    frame = _frame()
    with factory() as session:
        owner, dataset = _owner_session(session)
        owner_id, dataset_id = owner.id, dataset.id
    with factory() as session:
        owner = session.get(User, owner_id)
        dataset = session.get(DatasetSession, dataset_id)
        pending = _approved(session, owner, dataset, frame)
    return owner_id, dataset_id, pending.recommendation_id, frame


def test_concurrent_reservation_has_exactly_one_winner(tmp_path):
    engine, factory = _race_factory(tmp_path)
    try:
        owner_id, dataset_id, recommendation_id, frame = _race_setup(factory)
        run_ids = []
        with factory() as session:
            owner = session.get(User, owner_id)
            dataset = session.get(DatasetSession, dataset_id)
            for _ in range(2):
                run_ids.append(_advanced_run(session, owner, dataset).id)
        barrier = threading.Barrier(2)

        def attempt(run_id):
            with factory() as session:
                barrier.wait(timeout=30)
                try:
                    _reserve(
                        session,
                        SimpleNamespace(id=owner_id),
                        SimpleNamespace(id=dataset_id),
                        SimpleNamespace(id=run_id),
                        recommendation_id,
                        frame,
                    )
                    return "reserved"
                except service.RecommendationLifecycleError:
                    return "refused"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(attempt, run_ids))
        assert sorted(outcomes) == ["refused", "reserved"]
        with factory() as session:
            record = session.get(FeatureSelectionRecommendation, recommendation_id)
            assert record.status == "reserved"
            assert record.training_run_id in run_ids
            assert record.reservation_count == 1
    finally:
        engine.dispose()


def test_concurrent_approve_and_reject_has_exactly_one_winner(tmp_path):
    engine, factory = _race_factory(tmp_path)
    try:
        frame = _frame()
        with factory() as session:
            owner, dataset = _owner_session(session)
            owner_id, dataset_id = owner.id, dataset.id
            pending = service.create_persisted_recommendation(
                session,
                owner_id=owner_id,
                request=FeatureSelectionRecommendationRequest.model_validate(
                    {
                        "session_id": dataset_id,
                        "selection_request": {"mode": "auto"},
                        "options": {"target_column": "target"},
                    }
                ),
                frame=frame,
                stored_target="target",
            )
            recommendation_id = pending.recommendation_id
        barrier = threading.Barrier(2)

        def approve():
            with factory() as session:
                barrier.wait(timeout=30)
                try:
                    service.approve_recommendation(
                        session,
                        recommendation_id=recommendation_id,
                        owner_id=owner_id,
                        dataset_loader=lambda _db, _sid: frame,
                    )
                    return "approved"
                except service.RecommendationLifecycleError:
                    return "refused"

        def reject():
            with factory() as session:
                barrier.wait(timeout=30)
                try:
                    service.reject_recommendation(
                        session,
                        recommendation_id=recommendation_id,
                        owner_id=owner_id,
                    )
                    return "rejected"
                except service.RecommendationLifecycleError:
                    return "refused"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda fn: fn(), [approve, reject]))
        assert outcomes.count("refused") == 1
        with factory() as session:
            record = session.get(FeatureSelectionRecommendation, recommendation_id)
            assert record.status in {"approved", "rejected"}
    finally:
        engine.dispose()


def test_concurrent_finalize_and_release_has_exactly_one_winner(tmp_path):
    engine, factory = _race_factory(tmp_path)
    try:
        owner_id, dataset_id, recommendation_id, frame = _race_setup(factory)
        with factory() as session:
            owner = session.get(User, owner_id)
            dataset = session.get(DatasetSession, dataset_id)
            run = _advanced_run(session, owner, dataset)
            run_id = run.id
            _reserve(session, owner, dataset, run, recommendation_id, frame)
        barrier = threading.Barrier(2)

        def finalize():
            with factory() as session:
                barrier.wait(timeout=30)
                return service.finalize_reserved_recommendation(
                    session,
                    recommendation_id=recommendation_id,
                    owner_id=owner_id,
                    run_id=run_id,
                )

        def release():
            with factory() as session:
                barrier.wait(timeout=30)
                return service.release_reserved_recommendation(
                    session,
                    recommendation_id=recommendation_id,
                    owner_id=owner_id,
                    run_id=run_id,
                    reason="training_failed",
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            finalized, released = list(pool.map(lambda fn: fn(), [finalize, release]))
        # Exactly one transition wins; the loser observes the settled state.
        assert (finalized is True) != (released == "approved")
        with factory() as session:
            record = session.get(FeatureSelectionRecommendation, recommendation_id)
            assert record.status in {"consumed", "approved"}
            if record.status == "consumed":
                assert record.training_run_id == run_id
            else:
                assert record.training_run_id is None
    finally:
        engine.dispose()


# --- Migration on a disposable database -------------------------------------


def test_migration_cleans_orphans_and_duplicates_then_downgrades(tmp_path):
    import importlib.util

    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'migration.db'}")
    now = datetime.now(timezone.utc)
    owner_id, session_id = str(uuid4()), str(uuid4())
    run_id, orphan_run_id = str(uuid4()), str(uuid4())
    kept_id, duplicate_id, orphan_id, pending_id = (str(uuid4()) for _ in range(4))
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE users (id CHAR(36) PRIMARY KEY)"))
        connection.execute(
            text(
                "CREATE TABLE sessions (id CHAR(36) PRIMARY KEY, "
                "user_id CHAR(36) NOT NULL, UNIQUE (id, user_id))"
            )
        )
        connection.execute(
            text("CREATE TABLE analysis_runs (id CHAR(36) PRIMARY KEY)")
        )
        connection.execute(
            text(
                "CREATE TABLE feature_selection_recommendations ("
                "id CHAR(36) PRIMARY KEY, user_id CHAR(36) NOT NULL, "
                "session_id CHAR(36) NOT NULL, status VARCHAR(20) NOT NULL, "
                "schema_version VARCHAR(100) NOT NULL, request_mode VARCHAR(20) NOT NULL, "
                "request_json JSON NOT NULL, request_digest VARCHAR(64) NOT NULL, "
                "context_digest VARCHAR(64) NOT NULL, proposed_configuration_json JSON, "
                "policy_version VARCHAR(100), policy_rule_id VARCHAR(100), "
                "applicability_status VARCHAR(20) NOT NULL, applicability_reason TEXT NOT NULL, "
                "decision_reason TEXT NOT NULL, decision_inputs_json JSON NOT NULL, "
                "planned_fallback_chain_json JSON NOT NULL, estimated_transformed_width INTEGER, "
                "dataset_fingerprint_algorithm VARCHAR(100) NOT NULL, "
                "dataset_fingerprint_status VARCHAR(20) NOT NULL, "
                "dataset_fingerprint_sha256 VARCHAR(64), dataset_fingerprint_reason VARCHAR(200), "
                "dataset_row_count INTEGER NOT NULL, dataset_column_count INTEGER NOT NULL, "
                "idempotency_key_hash VARCHAR(64), created_at DATETIME NOT NULL, "
                "expires_at DATETIME NOT NULL, approved_at DATETIME, approved_by CHAR(36), "
                "rejected_at DATETIME, rejected_by CHAR(36), expired_at DATETIME, "
                "stale_at DATETIME, stale_reason VARCHAR(100), consumed_at DATETIME, "
                "training_run_id CHAR(36), "
                "CONSTRAINT ck_feature_selection_recommendations_status CHECK "
                "(status IN ('pending','approved','rejected','expired','stale','consumed')))"
            )
        )
        connection.execute(text("INSERT INTO users VALUES (:id)"), {"id": owner_id})
        connection.execute(
            text("INSERT INTO sessions VALUES (:id, :user_id)"),
            {"id": session_id, "user_id": owner_id},
        )
        connection.execute(text("INSERT INTO analysis_runs VALUES (:id)"), {"id": run_id})
        insert = text(
            "INSERT INTO feature_selection_recommendations ("
            "id, user_id, session_id, status, schema_version, request_mode, "
            "request_json, request_digest, context_digest, applicability_status, "
            "applicability_reason, decision_reason, decision_inputs_json, "
            "planned_fallback_chain_json, dataset_fingerprint_algorithm, "
            "dataset_fingerprint_status, dataset_fingerprint_sha256, "
            "dataset_row_count, dataset_column_count, created_at, expires_at, "
            "consumed_at, training_run_id) VALUES ("
            ":id, :user_id, :session_id, :status, 'v2', 'auto', '{}', :digest, "
            ":digest, 'applicable', 'ok', 'reason', '{}', '[]', 'algo', "
            "'available', :digest, 10, 3, :created_at, :expires_at, "
            ":consumed_at, :training_run_id)"
        )
        base = {
            "user_id": owner_id,
            "session_id": session_id,
            "digest": "a" * 64,
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(hours=2)).isoformat(),
        }
        connection.execute(insert, {**base, "id": kept_id, "status": "consumed",
                                    "consumed_at": now.isoformat(), "training_run_id": run_id})
        connection.execute(insert, {**base, "id": duplicate_id, "status": "consumed",
                                    "consumed_at": (now + timedelta(minutes=5)).isoformat(),
                                    "training_run_id": run_id})
        connection.execute(insert, {**base, "id": orphan_id, "status": "consumed",
                                    "consumed_at": now.isoformat(), "training_run_id": orphan_run_id})
        connection.execute(insert, {**base, "id": pending_id, "status": "pending",
                                    "consumed_at": None, "training_run_id": run_id})

    migration_path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "b7c2e91a4f08_fs_recommendation_reserved_release.py"
    )
    spec = importlib.util.spec_from_file_location("p2_migration", migration_path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    with engine.begin() as connection:
        context = MigrationContext.configure(connection)
        with Operations.context(context):
            migration.upgrade()
    with engine.connect() as connection:
        rows = {
            row.id: row
            for row in connection.execute(
                text(
                    "SELECT id, status, training_run_id, last_training_run_id, "
                    "reservation_count FROM feature_selection_recommendations"
                )
            )
        }
        # Earliest consumed row keeps the run link; duplicate and orphan
        # links are cleared without deleting rows or changing status.
        assert rows[kept_id].training_run_id == run_id
        assert rows[kept_id].last_training_run_id == run_id
        assert rows[duplicate_id].status == "consumed"
        assert rows[duplicate_id].training_run_id is None
        assert rows[orphan_id].status == "consumed"
        assert rows[orphan_id].training_run_id is None
        assert rows[pending_id].status == "pending"
        assert rows[pending_id].training_run_id is None
        assert all(row.reservation_count == 0 for row in rows.values())
        indexes = {
            row.name
            for row in connection.execute(
                text("PRAGMA index_list('feature_selection_recommendations')")
            )
        }
        assert "uq_feature_selection_recommendations_training_run" in indexes

    with engine.begin() as connection:
        context = MigrationContext.configure(connection)
        with Operations.context(context):
            migration.downgrade()
    with engine.connect() as connection:
        columns = {
            row.name
            for row in connection.execute(
                text("PRAGMA table_info('feature_selection_recommendations')")
            )
        }
        assert "reserved_at" not in columns
        assert "last_training_run_id" not in columns
        kept = connection.execute(
            text(
                "SELECT status, training_run_id FROM "
                "feature_selection_recommendations WHERE id = :id"
            ),
            {"id": kept_id},
        ).one()
        assert kept.status == "consumed"
        assert kept.training_run_id == run_id
    engine.dispose()
