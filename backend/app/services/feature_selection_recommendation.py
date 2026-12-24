"""Pure Advanced Feature Selection proposal generation."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from app.config.settings import settings
from app.core.model_selector import is_categorical_target_schema
from app.schemas.execution_configuration import ExecutionNeedsInput
from app.schemas.feature_selection import AutoFeatureSelectionRequest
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
        "contract_version": "melyron.feature_selection.recommendation.v1",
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
    recommendation_id = "fsrec_v1_" + hashlib.sha256(identity_bytes).hexdigest()
    return FeatureSelectionRecommendationResponse(
        recommendation_id=recommendation_id,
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
