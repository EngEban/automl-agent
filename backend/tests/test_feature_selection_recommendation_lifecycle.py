from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session as DBSession, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import AnalysisRun, FeatureSelectionRecommendation, Session, User
from app.schemas.feature_selection_recommendation import FeatureSelectionRecommendationRequest
from app.services import feature_selection_recommendation as service


def _frame(rows: int = 180) -> pd.DataFrame:
    values = np.arange(rows)
    data = {
        f"feature_{index}": (values * (index + 3) + index * 11) % (37 + index % 13)
        for index in range(40)
    }
    data["target"] = (values % 7 < 3).astype(int)
    return pd.DataFrame(data)


@pytest.fixture
def lifecycle_db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


def _owner_session(db: DBSession) -> tuple[User, Session]:
    owner = User(email=f"{uuid4()}@example.test", is_active=True)
    db.add(owner)
    db.flush()
    dataset = Session(
        user_id=owner.id,
        name="lifecycle test",
        source_type="upload",
        source_path="/not-read-by-test",
        target_column="target",
        status="ready",
        dataset_meta={},
    )
    db.add(dataset)
    db.commit()
    return owner, dataset


def _request(session_id: str, *, cv_folds: int | None = None):
    options = {"target_column": "target"}
    if cv_folds is not None:
        options["cv_folds"] = cv_folds
    return FeatureSelectionRecommendationRequest.model_validate(
        {
            "session_id": session_id,
            "selection_request": {"mode": "auto"},
            "options": options,
        }
    )


def _create(db, owner: User, dataset: Session, frame: pd.DataFrame, **kwargs):
    return service.create_persisted_recommendation(
        db,
        owner_id=owner.id,
        request=_request(dataset.id),
        frame=frame,
        stored_target=dataset.target_column,
        **kwargs,
    )


def _running_advanced_run(db: DBSession, owner: User, dataset: Session) -> AnalysisRun:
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


def test_create_persists_pending_and_explicit_idempotency_does_not_merge_other_requests(
    lifecycle_db,
):
    owner, dataset = _owner_session(lifecycle_db)
    frame = _frame()
    first = _create(lifecycle_db, owner, dataset, frame)
    second = _create(lifecycle_db, owner, dataset, frame)
    replay = _create(
        lifecycle_db,
        owner,
        dataset,
        frame,
        idempotency_key="request-retry-1",
    )
    retry = _create(
        lifecycle_db,
        owner,
        dataset,
        frame,
        idempotency_key="request-retry-1",
    )

    assert first.recommendation_id != second.recommendation_id
    assert first.lifecycle_status == "pending"
    assert first.proposal_status == "proposal_only"
    assert first.execution_status == "not_executed"
    assert replay.recommendation_id == retry.recommendation_id
    assert lifecycle_db.query(FeatureSelectionRecommendation).count() == 3

    with pytest.raises(service.RecommendationLifecycleError, match="different recommendation"):
        service.create_persisted_recommendation(
            lifecycle_db,
            owner_id=owner.id,
            request=_request(dataset.id, cv_folds=5),
            frame=frame,
            stored_target=dataset.target_column,
            idempotency_key="request-retry-1",
        )


def test_owner_read_and_session_binding_are_checked(lifecycle_db):
    owner, dataset = _owner_session(lifecycle_db)
    response = _create(lifecycle_db, owner, dataset, _frame())
    other_owner = User(email=f"{uuid4()}@example.test", is_active=True)
    lifecycle_db.add(other_owner)
    lifecycle_db.commit()

    assert service.get_recommendation(
        lifecycle_db,
        recommendation_id=response.recommendation_id,
        owner_id=other_owner.id,
    ) is None

    other_dataset = Session(
        user_id=other_owner.id,
        name="other session",
        source_type="upload",
        source_path="/not-read-by-test",
        status="ready",
        dataset_meta={},
    )
    lifecycle_db.add(other_dataset)
    lifecycle_db.commit()
    other_run = _running_advanced_run(lifecycle_db, other_owner, other_dataset)
    with pytest.raises(service.RecommendationLifecycleError, match="not available"):
        service.reserve_recommendation_for_training(
            lifecycle_db,
            recommendation_id=response.recommendation_id,
            owner_id=other_owner.id,
            session_id=other_dataset.id,
            run_id=other_run.id,
            training_arguments={"target_column": "target"},
            frame=_frame(),
        )


def test_approval_records_actor_and_rejection_prevents_approval(lifecycle_db):
    owner, dataset = _owner_session(lifecycle_db)
    pending = _create(lifecycle_db, owner, dataset, _frame())
    approved = service.approve_recommendation(
        lifecycle_db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _session_id: _frame(),
    )
    assert approved.lifecycle_status == "approved"
    assert approved.approved_by == owner.id
    assert approved.approved_at is not None
    with pytest.raises(service.RecommendationLifecycleError, match="pending"):
        service.reject_recommendation(
            lifecycle_db,
            recommendation_id=pending.recommendation_id,
            owner_id=owner.id,
        )

    other = _create(lifecycle_db, owner, dataset, _frame())
    rejected = service.reject_recommendation(
        lifecycle_db,
        recommendation_id=other.recommendation_id,
        owner_id=owner.id,
    )
    assert rejected.lifecycle_status == "rejected"
    assert rejected.rejected_by == owner.id
    with pytest.raises(service.RecommendationLifecycleError, match="pending"):
        service.approve_recommendation(
            lifecycle_db,
            recommendation_id=other.recommendation_id,
            owner_id=owner.id,
            dataset_loader=lambda _db, _session_id: _frame(),
        )


def test_expiry_and_changed_dataset_transition_pending_to_terminal_states(lifecycle_db):
    owner, dataset = _owner_session(lifecycle_db)
    expired = _create(lifecycle_db, owner, dataset, _frame())
    expired_record = lifecycle_db.get(FeatureSelectionRecommendation, expired.recommendation_id)
    expired_record.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    lifecycle_db.commit()

    assert service.get_recommendation(
        lifecycle_db,
        recommendation_id=expired.recommendation_id,
        owner_id=owner.id,
    ).lifecycle_status == "expired"
    with pytest.raises(service.RecommendationLifecycleError, match="pending"):
        service.approve_recommendation(
            lifecycle_db,
            recommendation_id=expired.recommendation_id,
            owner_id=owner.id,
            dataset_loader=lambda _db, _session_id: _frame(),
        )

    stale = _create(lifecycle_db, owner, dataset, _frame())
    changed = _frame()
    changed.loc[0, "feature_0"] += 100
    with pytest.raises(service.RecommendationLifecycleError, match="Request a new"):
        service.approve_recommendation(
            lifecycle_db,
            recommendation_id=stale.recommendation_id,
            owner_id=owner.id,
            dataset_loader=lambda _db, _session_id: changed,
        )
    stale_record = lifecycle_db.get(FeatureSelectionRecommendation, stale.recommendation_id)
    assert stale_record.status == "stale"
    assert stale_record.stale_reason == "dataset_fingerprint_changed"


def test_unavailable_fingerprint_and_policy_change_cannot_be_approved(lifecycle_db, monkeypatch):
    owner, dataset = _owner_session(lifecycle_db)
    frame = _frame()
    original_fingerprint = service.compute_dataset_fingerprint

    monkeypatch.setattr(
        service,
        "compute_dataset_fingerprint",
        lambda _frame: (_ for _ in ()).throw(TypeError("private detail")),
    )
    unavailable = _create(lifecycle_db, owner, dataset, frame)
    assert unavailable.dataset_fingerprint.status == "unavailable"
    with pytest.raises(service.RecommendationLifecycleError, match="Request a new"):
        service.approve_recommendation(
            lifecycle_db,
            recommendation_id=unavailable.recommendation_id,
            owner_id=owner.id,
            dataset_loader=lambda _db, _session_id: frame,
        )
    assert lifecycle_db.get(
        FeatureSelectionRecommendation, unavailable.recommendation_id
    ).stale_reason == "fingerprint_unavailable_at_creation"

    monkeypatch.setattr(service, "compute_dataset_fingerprint", original_fingerprint)
    policy_record = _create(lifecycle_db, owner, dataset, frame)
    monkeypatch.setattr(
        service.feature_selection_resolution,
        "POLICY_VERSION",
        service.feature_selection_resolution.POLICY_VERSION + ".changed",
    )
    with pytest.raises(service.RecommendationLifecycleError, match="Request a new"):
        service.approve_recommendation(
            lifecycle_db,
            recommendation_id=policy_record.recommendation_id,
            owner_id=owner.id,
            dataset_loader=lambda _db, _session_id: frame,
        )
    assert lifecycle_db.get(
        FeatureSelectionRecommendation, policy_record.recommendation_id
    ).stale_reason == "policy_version_changed"


def test_reservation_uses_stored_configuration_once_and_rejects_substitution(lifecycle_db):
    owner, dataset = _owner_session(lifecycle_db)
    frame = _frame()
    pending = _create(lifecycle_db, owner, dataset, frame)
    service.approve_recommendation(
        lifecycle_db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _session_id: frame,
    )
    run = _running_advanced_run(lifecycle_db, owner, dataset)
    with pytest.raises(service.RecommendationLifecycleError, match="cannot replace"):
        service.reserve_recommendation_for_training(
            lifecycle_db,
            recommendation_id=pending.recommendation_id,
            owner_id=owner.id,
            session_id=dataset.id,
            run_id=run.id,
            training_arguments={
                "target_column": "target",
                "feature_selection": {"method": "variance_filter", "threshold": 1.0},
            },
            frame=frame,
        )
    assert lifecycle_db.get(
        FeatureSelectionRecommendation, pending.recommendation_id
    ).status == "approved"

    stored = lifecycle_db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    expected = stored.proposed_configuration_json
    reserved = service.reserve_recommendation_for_training(
        lifecycle_db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        session_id=dataset.id,
        run_id=run.id,
        training_arguments={
            "target_column": "target",
            "feature_selection": expected,
        },
        frame=frame,
    )
    actual = (
        reserved.configuration.model_dump(mode="json", exclude_none=True)
        if reserved.configuration is not None
        else None
    )
    assert actual == expected
    assert reserved.attempts[0]["configuration"] == expected
    assert reserved.attempts[-1]["method"] == "baseline"
    held = lifecycle_db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    # Reserved for the run, not yet consumed: consumption waits for success.
    assert held.status == "reserved"
    assert held.training_run_id == run.id
    assert held.reserved_at is not None
    assert held.consumed_at is None
    assert held.reservation_count == 1
    assert lifecycle_db.get(AnalysisRun, run.id).config_json[
        "feature_selection_recommendation_id"
    ] == pending.recommendation_id

    # Re-reserving for the same run is an idempotent tool retry.
    again = service.reserve_recommendation_for_training(
        lifecycle_db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        session_id=dataset.id,
        run_id=run.id,
        training_arguments={"target_column": "target"},
        frame=frame,
    )
    assert again.reservation_count == 1
    # A different run cannot take the held approval.
    replay_run = _running_advanced_run(lifecycle_db, owner, dataset)
    with pytest.raises(service.RecommendationLifecycleError, match="approved"):
        service.reserve_recommendation_for_training(
            lifecycle_db,
            recommendation_id=pending.recommendation_id,
            owner_id=owner.id,
            session_id=dataset.id,
            run_id=replay_run.id,
            training_arguments={"target_column": "target"},
            frame=frame,
        )
    # Final consumption happens only after training succeeds.
    assert service.finalize_reserved_recommendation(
        lifecycle_db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        run_id=run.id,
    )
    consumed = lifecycle_db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    assert consumed.status == "consumed"
    assert consumed.consumed_at is not None
    with pytest.raises(service.RecommendationLifecycleError, match="approved"):
        service.reserve_recommendation_for_training(
            lifecycle_db,
            recommendation_id=pending.recommendation_id,
            owner_id=owner.id,
            session_id=dataset.id,
            run_id=replay_run.id,
            training_arguments={"target_column": "target"},
            frame=frame,
        )


def test_approved_recommendation_that_expires_cannot_be_reserved(lifecycle_db):
    owner, dataset = _owner_session(lifecycle_db)
    frame = _frame()
    pending = _create(lifecycle_db, owner, dataset, frame)
    service.approve_recommendation(
        lifecycle_db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _session_id: frame,
    )
    record = lifecycle_db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    record.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    lifecycle_db.commit()
    run = _running_advanced_run(lifecycle_db, owner, dataset)

    with pytest.raises(service.RecommendationLifecycleError, match="approved"):
        service.reserve_recommendation_for_training(
            lifecycle_db,
            recommendation_id=pending.recommendation_id,
            owner_id=owner.id,
            session_id=dataset.id,
            run_id=run.id,
            training_arguments={"target_column": "target"},
            frame=frame,
        )
    assert lifecycle_db.get(
        FeatureSelectionRecommendation, pending.recommendation_id
    ).status == "expired"


def test_training_context_change_marks_approved_recommendation_stale(lifecycle_db):
    owner, dataset = _owner_session(lifecycle_db)
    frame = _frame()
    pending = _create(lifecycle_db, owner, dataset, frame)
    service.approve_recommendation(
        lifecycle_db,
        recommendation_id=pending.recommendation_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _session_id: frame,
    )
    run = _running_advanced_run(lifecycle_db, owner, dataset)

    with pytest.raises(service.RecommendationLifecycleError, match="training context"):
        service.reserve_recommendation_for_training(
            lifecycle_db,
            recommendation_id=pending.recommendation_id,
            owner_id=owner.id,
            session_id=dataset.id,
            run_id=run.id,
            training_arguments={"target_column": "target", "cv_folds": 5},
            frame=frame,
        )
    record = lifecycle_db.get(FeatureSelectionRecommendation, pending.recommendation_id)
    assert record.status == "stale"
    assert record.stale_reason == "training_context_changed"


def test_client_approval_flag_is_not_part_of_recommendation_contract():
    with pytest.raises(Exception):
        FeatureSelectionRecommendationRequest.model_validate(
            {
                "session_id": str(uuid4()),
                "selection_request": {"mode": "auto"},
                "options": {"target_column": "target"},
                "approved": True,
            }
        )
