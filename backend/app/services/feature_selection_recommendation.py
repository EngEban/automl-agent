"""Pure Advanced Feature Selection proposal generation."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pandas as pd
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.model_selector import is_categorical_target_schema
from app.db.models import AnalysisRun, FeatureSelectionRecommendation, Session
from app.schemas.execution_configuration import ExecutionNeedsInput
from app.schemas.feature_selection import AutoFeatureSelectionRequest, FeatureSelectionConfig
from app.schemas.feature_selection_recommendation import (
    DatasetFingerprintRead,
    FeatureSelectionRecommendationRequest,
    FeatureSelectionRecommendationResponse,
)
from app.services import feature_selection_resolution
from app.services.core_execution_service import _policy_training_partition
from app.services.dataset_fingerprint import compute_dataset_fingerprint
from app.services.execution_configuration import validate_execution_configuration
from app.workflows.tabular_workflow import TabularWorkflow


class RecommendationGenerationError(ValueError):
    """A safe, user-correctable recommendation request error."""


class RecommendationLifecycleError(ValueError):
    """A safe lifecycle conflict with an HTTP-compatible status and code."""

    def __init__(self, code: str, detail: str, *, status_code: int = 409):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status_code = status_code


RECOMMENDATION_TTL = timedelta(hours=2)
RECOMMENDATION_SCHEMA_VERSION = "melyron.feature_selection.recommendation.v2"


def generate_feature_selection_recommendation(
    request: FeatureSelectionRecommendationRequest,
    frame: pd.DataFrame,
    *,
    stored_target: str | None = None,
) -> FeatureSelectionRecommendationResponse:
    """Resolve a proposal from the exact outer training partition used by P1.

    The function never fits preprocessing, a selector, or a model, and never
    writes the recommendation into session or execution state.
    """
    if not isinstance(frame, pd.DataFrame):
        raise RecommendationGenerationError("The selected dataset is unavailable.")

    try:
        configuration = validate_execution_configuration(
            request.session_id,
            request.options,
            frame,
            stored_target=stored_target,
        )
    except (TypeError, ValueError) as exc:
        raise RecommendationGenerationError(str(exc)) from None
    if isinstance(configuration, ExecutionNeedsInput):
        raise RecommendationGenerationError(
            "Choose a target column before requesting a feature-selection recommendation."
        )

    workflow = TabularWorkflow()
    prepared = workflow.prepare_training_data(
        frame,
        configuration.target_column,
        request.options.preprocessing,
    )
    requested_task_type = (
        "auto"
        if configuration.task_type_source == "inferred"
        else configuration.task_type
    )
    X_train, y_train, resolved_task_type = _policy_training_partition(
        prepared.X,
        prepared.y,
        task_type=requested_task_type,
        target_is_categorical=is_categorical_target_schema(
            frame[configuration.target_column]
        ),
        target_name=configuration.target_column,
    )

    selection_request = request.selection_request
    width_estimate: dict[str, object] = {}
    estimated_width: int | None = None
    policy_version: str | None = None
    policy_rule_id: str | None = None
    fallback_chain: list[str] = []
    if isinstance(selection_request, AutoFeatureSelectionRequest):
        resolved = feature_selection_resolution.resolve_feature_selection(
            {"cv_folds": configuration.cv_folds or 3},
            X_train_raw=X_train,
            y_train=y_train,
            task_type=resolved_task_type,
            settings=settings,
            preprocessing_config=prepared.preprocessing_config,
        )
        proposed_configuration = resolved.config
        policy_version = resolved.policy_version
        policy_rule_id = resolved.policy_rule_id
        decision_reason = resolved.decision_reason or "No selector was proposed."
        decision_inputs = dict(resolved.policy_inputs)
        width_estimate = dict(resolved.policy_inputs["transformed_width_estimate"])
        estimated_width = int(width_estimate["estimated_transformed_width"])
        fallback_chain = list(resolved.fallback_plan)
    else:
        width_estimate = feature_selection_resolution.estimate_transformed_width(
            X_train,
            prepared.preprocessing_config,
        )
        estimated_width = int(width_estimate["estimated_transformed_width"])
        proposed_configuration = selection_request.config
        decision_reason = (
            "The supplied manual configuration is represented as a proposal and was not executed."
        )
        decision_inputs = {
            "training_rows": int(len(X_train)),
            "raw_feature_count": int(X_train.shape[1]),
            "transformed_width_estimate": width_estimate,
            "task_type": resolved_task_type,
        }

    if resolved_task_type not in {"classification", "regression"}:
        applicability_status = "unresolved"
        applicability_reason = "The target task could not be resolved safely."
    elif (
        proposed_configuration is not None
        and proposed_configuration.method == "chi2"
        and resolved_task_type != "classification"
    ):
        applicability_status = "not_applicable"
        applicability_reason = "Chi-Square selection supports classification targets only."
    else:
        applicability_status = "applicable"
        applicability_reason = (
            "The proposal is compatible with the resolved task; selector execution has not been attempted."
        )

    try:
        fingerprint = compute_dataset_fingerprint(frame)
        fingerprint_read = DatasetFingerprintRead.model_validate(fingerprint.to_dict())
    except Exception as exc:
        fingerprint_read = DatasetFingerprintRead(
            status="unavailable",
            algorithm="sha256:melyron-dataframe-v1",
            sha256=None,
            reason=f"fingerprint_error:{type(exc).__name__}",
            row_count=int(len(frame)),
            column_count=int(frame.shape[1]),
        )

    proposal_json = (
        proposed_configuration.model_dump(mode="json", exclude_none=True)
        if proposed_configuration is not None
        else None
    )
    identity = {
        "contract_version": "melyron.feature_selection.recommendation.v2",
        "session_id": request.session_id,
        "request_mode": selection_request.mode,
        "selection_request": request.model_dump(mode="json")["selection_request"],
        "options": request.options.model_dump(mode="json", exclude_none=True),
        "target_column": configuration.target_column,
        "task_type": resolved_task_type,
        "task_type_source": configuration.task_type_source,
        "normalized_preprocessing": prepared.preprocessing_config,
        "policy_version": policy_version,
        "policy_rule_id": policy_rule_id,
        "proposed_configuration": proposal_json,
        "decision_inputs": decision_inputs,
        "planned_fallback_chain": fallback_chain,
        "dataset_fingerprint": fingerprint_read.model_dump(mode="json"),
    }
    identity_bytes = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    context_digest = hashlib.sha256(identity_bytes).hexdigest()
    recommendation_id = str(UUID(hex=context_digest[:32], version=4))
    return FeatureSelectionRecommendationResponse(
        recommendation_id=recommendation_id,
        context_digest=context_digest,
        request_mode=selection_request.mode,
        proposed_configuration=proposed_configuration,
        policy_version=policy_version,
        policy_rule_id=policy_rule_id,
        decision_reason=decision_reason,
        decision_inputs=decision_inputs,
        estimated_transformed_width=estimated_width,
        planned_fallback_chain=fallback_chain,
        dataset_fingerprint=fingerprint_read,
        applicability_status=applicability_status,
        applicability_reason=applicability_reason,
    )


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _request_json(request: FeatureSelectionRecommendationRequest) -> dict:
    return request.model_dump(mode="json", exclude_none=True)


def _record_response(
    record: FeatureSelectionRecommendation,
) -> FeatureSelectionRecommendationResponse:
    fingerprint = DatasetFingerprintRead(
        status=record.dataset_fingerprint_status,
        algorithm=record.dataset_fingerprint_algorithm,
        sha256=record.dataset_fingerprint_sha256,
        reason=record.dataset_fingerprint_reason,
        row_count=record.dataset_row_count,
        column_count=record.dataset_column_count,
    )
    return FeatureSelectionRecommendationResponse(
        recommendation_id=str(record.id),
        context_digest=record.context_digest,
        request_mode=record.request_mode,
        proposed_configuration=(
            FeatureSelectionConfig.model_validate(record.proposed_configuration_json)
            if record.proposed_configuration_json is not None
            else None
        ),
        policy_version=record.policy_version,
        policy_rule_id=record.policy_rule_id,
        decision_reason=record.decision_reason,
        decision_inputs=record.decision_inputs_json,
        estimated_transformed_width=record.estimated_transformed_width,
        planned_fallback_chain=record.planned_fallback_chain_json,
        dataset_fingerprint=fingerprint,
        applicability_status=record.applicability_status,
        applicability_reason=record.applicability_reason,
        lifecycle_status=record.status,
        execution_status=(
            "authorization_consumed" if record.status == "consumed" else "not_executed"
        ),
        created_at=record.created_at,
        expires_at=record.expires_at,
        approved_at=record.approved_at,
        approved_by=record.approved_by,
        rejected_at=record.rejected_at,
        rejected_by=record.rejected_by,
        expired_at=record.expired_at,
        stale_at=record.stale_at,
        stale_reason=record.stale_reason,
        consumed_at=record.consumed_at,
        training_run_id=record.training_run_id,
    )


def create_persisted_recommendation(
    db: DBSession,
    *,
    owner_id: str,
    request: FeatureSelectionRecommendationRequest,
    frame: pd.DataFrame,
    stored_target: str | None = None,
    idempotency_key: str | None = None,
) -> FeatureSelectionRecommendationResponse:
    """Persist an independent proposal; only an explicit key deduplicates retries."""
    normalized_key = idempotency_key.strip() if idempotency_key is not None else None
    if normalized_key is not None and not normalized_key:
        raise RecommendationLifecycleError(
            "invalid_idempotency_key", "Idempotency-Key cannot be blank.", status_code=400
        )
    key_hash = (
        hashlib.sha256(normalized_key.encode("utf-8")).hexdigest()
        if normalized_key is not None
        else None
    )
    request_json = _request_json(request)
    request_digest = _canonical_digest(request_json)
    if normalized_key is not None:
        existing = db.scalars(
            select(FeatureSelectionRecommendation).where(
                FeatureSelectionRecommendation.user_id == owner_id,
                FeatureSelectionRecommendation.idempotency_key_hash == key_hash,
            )
        ).first()
        if existing is not None:
            if existing.request_digest != request_digest:
                raise RecommendationLifecycleError(
                    "idempotency_key_reused",
                    "This Idempotency-Key was already used for a different recommendation request.",
                )
            existing = _expire_if_needed(db, existing, now=datetime.now(timezone.utc))
            return _record_response(existing)

    proposal = generate_feature_selection_recommendation(
        request, frame, stored_target=stored_target
    )

    record = FeatureSelectionRecommendation(
        id=str(uuid4()),
        user_id=owner_id,
        session_id=request.session_id,
        status="pending",
        schema_version=RECOMMENDATION_SCHEMA_VERSION,
        request_mode=proposal.request_mode,
        request_json=request_json,
        request_digest=request_digest,
        context_digest=proposal.context_digest,
        proposed_configuration_json=(
            proposal.proposed_configuration.model_dump(mode="json", exclude_none=True)
            if proposal.proposed_configuration is not None
            else None
        ),
        policy_version=proposal.policy_version,
        policy_rule_id=proposal.policy_rule_id,
        applicability_status=proposal.applicability_status,
        applicability_reason=proposal.applicability_reason,
        decision_reason=proposal.decision_reason,
        decision_inputs_json=proposal.decision_inputs,
        planned_fallback_chain_json=proposal.planned_fallback_chain,
        estimated_transformed_width=proposal.estimated_transformed_width,
        dataset_fingerprint_algorithm=proposal.dataset_fingerprint.algorithm,
        dataset_fingerprint_status=proposal.dataset_fingerprint.status,
        dataset_fingerprint_sha256=proposal.dataset_fingerprint.sha256,
        dataset_fingerprint_reason=proposal.dataset_fingerprint.reason,
        dataset_row_count=proposal.dataset_fingerprint.row_count,
        dataset_column_count=proposal.dataset_fingerprint.column_count,
        idempotency_key_hash=key_hash,
        expires_at=datetime.now(timezone.utc) + RECOMMENDATION_TTL,
    )
    db.add(record)
    try:
        db.commit()
        db.refresh(record)
    except IntegrityError:
        db.rollback()
        if normalized_key is None:
            raise
        existing = db.scalars(
            select(FeatureSelectionRecommendation).where(
                FeatureSelectionRecommendation.user_id == owner_id,
                FeatureSelectionRecommendation.idempotency_key_hash == key_hash,
            )
        ).first()
        if existing is None:
            raise
        if existing.request_digest != request_digest:
            raise RecommendationLifecycleError(
                "idempotency_key_reused",
                "This Idempotency-Key was already used for a different recommendation request.",
            ) from None
        existing = _expire_if_needed(db, existing, now=datetime.now(timezone.utc))
        return _record_response(existing)
    return _record_response(record)


def _owned_record(
    db: DBSession,
    recommendation_id: str,
    owner_id: str,
    *,
    for_update: bool = False,
) -> FeatureSelectionRecommendation | None:
    try:
        parsed = str(UUID(recommendation_id))
    except (ValueError, TypeError, AttributeError):
        return None
    statement = select(FeatureSelectionRecommendation).where(
        FeatureSelectionRecommendation.id == parsed,
        FeatureSelectionRecommendation.user_id == owner_id,
    )
    if for_update:
        statement = statement.with_for_update()
    return db.scalars(statement).first()


def _owned_session_for_update(
    db: DBSession, session_id: str, owner_id: str
) -> Session | None:
    statement = (
        select(Session)
        .where(Session.id == session_id, Session.user_id == owner_id)
        .with_for_update()
    )
    return db.scalars(statement).first()


def _expire_if_needed(
    db: DBSession,
    record: FeatureSelectionRecommendation,
    *,
    now: datetime,
) -> FeatureSelectionRecommendation:
    expires_at = record.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if record.status not in {"pending", "approved"} or expires_at > now:
        return record
    db.execute(
        update(FeatureSelectionRecommendation)
        .where(
            FeatureSelectionRecommendation.id == record.id,
            FeatureSelectionRecommendation.status == record.status,
        )
        .values(status="expired", expired_at=now)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    db.refresh(record)
    return record


def get_recommendation(
    db: DBSession, *, recommendation_id: str, owner_id: str
) -> FeatureSelectionRecommendationResponse | None:
    record = _owned_record(db, recommendation_id, owner_id)
    if record is None:
        return None
    session = db.get(Session, record.session_id)
    if session is None or str(session.user_id) != str(owner_id):
        return None
    return _record_response(
        _expire_if_needed(db, record, now=datetime.now(timezone.utc))
    )


def _freshness_failure(
    record: FeatureSelectionRecommendation,
    *,
    session: Session,
    frame: pd.DataFrame,
) -> str | None:
    if record.schema_version != RECOMMENDATION_SCHEMA_VERSION:
        return "schema_version_unsupported"
    if session.archived_at is not None:
        return "dataset_archived"
    if record.dataset_fingerprint_status != "available":
        return "fingerprint_unavailable_at_creation"
    try:
        request = FeatureSelectionRecommendationRequest.model_validate(record.request_json)
        current = generate_feature_selection_recommendation(
            request, frame, stored_target=session.target_column
        )
    except (TypeError, ValueError):
        return "request_context_invalid"
    if current.dataset_fingerprint.status != "available":
        return "fingerprint_unavailable"
    if (
        current.dataset_fingerprint.algorithm != record.dataset_fingerprint_algorithm
        or current.dataset_fingerprint.sha256 != record.dataset_fingerprint_sha256
    ):
        return "dataset_fingerprint_changed"
    if current.policy_version != record.policy_version:
        return "policy_version_changed"
    if current.context_digest != record.context_digest:
        return "request_context_changed"
    proposed_json = (
        current.proposed_configuration.model_dump(mode="json", exclude_none=True)
        if current.proposed_configuration is not None
        else None
    )
    if (
        current.applicability_status != "applicable"
        or proposed_json != record.proposed_configuration_json
    ):
        return "proposal_no_longer_compatible"
    return None


def _mark_stale(
    db: DBSession,
    record: FeatureSelectionRecommendation,
    *,
    reason: str,
    expected_status: str,
    now: datetime,
) -> None:
    db.execute(
        update(FeatureSelectionRecommendation)
        .where(
            FeatureSelectionRecommendation.id == record.id,
            FeatureSelectionRecommendation.status == expected_status,
        )
        .values(status="stale", stale_at=now, stale_reason=reason)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    db.refresh(record)


def approve_recommendation(
    db: DBSession,
    *,
    recommendation_id: str,
    owner_id: str,
    dataset_loader,
) -> FeatureSelectionRecommendationResponse:
    record = _owned_record(db, recommendation_id, owner_id, for_update=True)
    if record is None:
        raise RecommendationLifecycleError(
            "recommendation_not_found", "Recommendation not found.", status_code=404
        )
    record = _expire_if_needed(db, record, now=datetime.now(timezone.utc))
    if record.status != "pending":
        raise RecommendationLifecycleError(
            "invalid_transition", "Only a pending recommendation can be approved."
        )
    session = _owned_session_for_update(db, record.session_id, owner_id)
    if session is None:
        raise RecommendationLifecycleError(
            "recommendation_not_found", "Recommendation not found.", status_code=404
        )
    try:
        frame = dataset_loader(db, session.id)
    except Exception:
        failure = "dataset_unavailable"
    else:
        failure = _freshness_failure(record, session=session, frame=frame)
    now = datetime.now(timezone.utc)
    if failure is not None:
        _mark_stale(db, record, reason=failure, expected_status="pending", now=now)
        raise RecommendationLifecycleError(
            "recommendation_stale",
            "The dataset or training context changed. Request a new recommendation.",
        )
    result = db.execute(
        update(FeatureSelectionRecommendation)
        .where(
            FeatureSelectionRecommendation.id == record.id,
            FeatureSelectionRecommendation.user_id == owner_id,
            FeatureSelectionRecommendation.status == "pending",
            FeatureSelectionRecommendation.expires_at > now,
        )
        .values(status="approved", approved_at=now, approved_by=owner_id)
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        db.rollback()
        raise RecommendationLifecycleError(
            "invalid_transition", "Recommendation is no longer pending or has expired."
        )
    db.commit()
    db.refresh(record)
    return _record_response(record)


def reject_recommendation(
    db: DBSession, *, recommendation_id: str, owner_id: str
) -> FeatureSelectionRecommendationResponse:
    record = _owned_record(db, recommendation_id, owner_id, for_update=True)
    if record is None:
        raise RecommendationLifecycleError(
            "recommendation_not_found", "Recommendation not found.", status_code=404
        )
    session = _owned_session_for_update(db, record.session_id, owner_id)
    if session is None:
        raise RecommendationLifecycleError(
            "recommendation_not_found", "Recommendation not found.", status_code=404
        )
    record = _expire_if_needed(db, record, now=datetime.now(timezone.utc))
    if record.status != "pending":
        raise RecommendationLifecycleError(
            "invalid_transition", "Only a pending recommendation can be rejected."
        )
    now = datetime.now(timezone.utc)
    result = db.execute(
        update(FeatureSelectionRecommendation)
        .where(
            FeatureSelectionRecommendation.id == record.id,
            FeatureSelectionRecommendation.user_id == owner_id,
            FeatureSelectionRecommendation.status == "pending",
            FeatureSelectionRecommendation.expires_at > now,
        )
        .values(status="rejected", rejected_at=now, rejected_by=owner_id)
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        db.rollback()
        raise RecommendationLifecycleError(
            "invalid_transition", "Recommendation is no longer pending or has expired."
        )
    db.commit()
    db.refresh(record)
    return _record_response(record)


def consume_recommendation_for_training(
    db: DBSession,
    *,
    recommendation_id: str,
    owner_id: str,
    session_id: str,
    run_id: str,
    training_arguments: dict,
    frame: pd.DataFrame,
) -> FeatureSelectionConfig | None:
    """Atomically consume an approved proposal for this already-claimed run."""
    record = _owned_record(db, recommendation_id, owner_id, for_update=True)
    run = db.scalars(
        select(AnalysisRun)
        .where(
            AnalysisRun.id == run_id,
            AnalysisRun.requested_by == owner_id,
            AnalysisRun.session_id == session_id,
        )
        .with_for_update()
    ).first()
    session = _owned_session_for_update(db, session_id, owner_id)
    if (
        record is None
        or run is None
        or session is None
        or str(run.requested_by) != str(owner_id)
        or str(run.session_id) != str(session_id)
        or str(record.session_id) != str(session_id)
        or run.status != "running"
        or not isinstance(run.config_json, dict)
        or run.config_json.get("mode") != "advanced"
    ):
        raise RecommendationLifecycleError(
            "recommendation_not_found", "Approved recommendation is not available for this run.", status_code=404
        )
    now = datetime.now(timezone.utc)
    record = _expire_if_needed(db, record, now=now)
    if record.status != "approved":
        raise RecommendationLifecycleError(
            "recommendation_not_approved", "Only an approved, unexpired recommendation can authorize training."
        )
    if record.schema_version != RECOMMENDATION_SCHEMA_VERSION:
        _mark_stale(
            db,
            record,
            reason="schema_version_unsupported",
            expected_status="approved",
            now=now,
        )
        raise RecommendationLifecycleError(
            "recommendation_stale", "This recommendation format is no longer supported. Request a new recommendation."
        )
    if session.archived_at is not None:
        _mark_stale(db, record, reason="dataset_archived", expected_status="approved", now=now)
        raise RecommendationLifecycleError(
            "recommendation_stale", "The dataset changed. Request a new recommendation."
        )

    stored_request = FeatureSelectionRecommendationRequest.model_validate(record.request_json)
    training_options = {
        key: value
        for key, value in training_arguments.items()
        if key not in {"feature_selection_recommendation_id", "feature_selection"}
    }
    if training_options.get("task_type") == "auto":
        training_options.pop("task_type")
    candidate_payload = {
        "session_id": session_id,
        "selection_request": stored_request.selection_request.model_dump(
            mode="json", exclude_none=True
        ),
        "options": training_options,
    }
    try:
        candidate_request = FeatureSelectionRecommendationRequest.model_validate(
            candidate_payload
        )
        current = generate_feature_selection_recommendation(
            candidate_request, frame, stored_target=session.target_column
        )
    except (TypeError, ValueError):
        current = None
    stale_reason = None
    if current is None:
        stale_reason = "request_context_invalid"
    elif current.dataset_fingerprint.status != "available":
        stale_reason = "fingerprint_unavailable"
    elif (
        current.dataset_fingerprint.algorithm != record.dataset_fingerprint_algorithm
        or current.dataset_fingerprint.sha256 != record.dataset_fingerprint_sha256
    ):
        stale_reason = "dataset_fingerprint_changed"
    elif current.policy_version != record.policy_version:
        stale_reason = "policy_version_changed"
    elif current.context_digest != record.context_digest:
        stale_reason = "training_context_changed"
    if stale_reason is not None:
        _mark_stale(db, record, reason=stale_reason, expected_status="approved", now=now)
        raise RecommendationLifecycleError(
            "recommendation_stale",
            "The training context no longer matches this recommendation. Request a new recommendation.",
        )
    stored_configuration = (
        FeatureSelectionConfig.model_validate(record.proposed_configuration_json)
        if record.proposed_configuration_json is not None
        else None
    )
    supplied_configuration = training_arguments.get("feature_selection")
    if supplied_configuration is not None:
        supplied = FeatureSelectionConfig.model_validate(supplied_configuration)
        if supplied != stored_configuration:
            raise RecommendationLifecycleError(
                "configuration_mismatch",
                "Training options cannot replace the approved Feature Selection configuration.",
            )

    config = dict(run.config_json or {})
    config["feature_selection_recommendation_id"] = str(record.id)
    run.config_json = config
    result = db.execute(
        update(FeatureSelectionRecommendation)
        .where(
            FeatureSelectionRecommendation.id == record.id,
            FeatureSelectionRecommendation.user_id == owner_id,
            FeatureSelectionRecommendation.session_id == session_id,
            FeatureSelectionRecommendation.status == "approved",
            FeatureSelectionRecommendation.expires_at > now,
            FeatureSelectionRecommendation.training_run_id.is_(None),
        )
        .values(
            status="consumed",
            consumed_at=now,
            training_run_id=run_id,
        )
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        db.rollback()
        raise RecommendationLifecycleError(
            "recommendation_already_consumed",
            "This recommendation has already been used or is no longer available.",
        )
    db.commit()
    db.refresh(record)
    return stored_configuration
