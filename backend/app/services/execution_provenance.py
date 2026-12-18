"""Versioned provenance snapshots and verifiable AI-plan approval receipts."""
from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from jose import JWTError, jwt
from pydantic import ValidationError
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import AnalysisRun
from app.schemas.execution_configuration import (
    CanonicalExecutionConfiguration,
    ExecutionConfiguration,
    TargetlessExecutionConfiguration,
)
from app.schemas.execution_provenance import (
    EffectiveConfigurationSnapshot,
    ExecutionProvenance,
    ExecutionProvenanceRead,
    PlanningAttribution,
    ProvenanceProviderAttribution,
)
from app.services.run_service import append_execution_configuration_snapshot

_PLAN_RECEIPT_PURPOSE = "standard_execution_plan_approval"
_PLAN_RECEIPT_TTL = timedelta(hours=2)


class PlanningReceiptError(ValueError):
    """The supplied AI planning approval could not be verified."""


def canonical_configuration_digest(
    configuration: CanonicalExecutionConfiguration,
) -> str:
    encoded = json.dumps(
        configuration.model_dump(mode="json"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def issue_planning_approval_receipt(
    *,
    plan_id: str,
    user_id: str,
    session_id: str,
    configuration: ExecutionConfiguration,
    provider_attribution: dict[str, Any],
) -> tuple[str, str]:
    attribution = ProvenanceProviderAttribution.model_validate(provider_attribution)
    if attribution.agent_role != "pipeline_agent":
        raise ValueError("Execution planning attribution must be from the Pipeline Agent.")
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "purpose": _PLAN_RECEIPT_PURPOSE,
            "sub": str(user_id),
            "session_id": str(session_id),
            "plan_id": plan_id,
            "configuration_digest": canonical_configuration_digest(configuration),
            "provider_attribution": attribution.model_dump(mode="json"),
            "iat": now,
            "exp": now + _PLAN_RECEIPT_TTL,
        },
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM,
    )
    return token, plan_id


def verify_planning_approval_receipt(
    token: str,
    *,
    user_id: str,
    session_id: str,
    configuration: ExecutionConfiguration,
) -> PlanningAttribution:
    try:
        claims = jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[settings.ALGORITHM],
            options={"require_exp": True, "require_iat": True, "require_sub": True},
        )
        if (
            claims.get("purpose") != _PLAN_RECEIPT_PURPOSE
            or str(claims.get("sub")) != str(user_id)
            or str(claims.get("session_id")) != str(session_id)
            or not isinstance(claims.get("plan_id"), str)
            or not hmac.compare_digest(
                str(claims.get("configuration_digest", "")),
                canonical_configuration_digest(configuration),
            )
        ):
            raise PlanningReceiptError("The planning approval does not match this configuration.")
        provider = ProvenanceProviderAttribution.model_validate(
            claims.get("provider_attribution")
        )
        if provider.agent_role != "pipeline_agent":
            raise PlanningReceiptError("The planning provider attribution is invalid.")
        return PlanningAttribution(plan_id=claims["plan_id"], provider=provider)
    except PlanningReceiptError:
        raise
    except (JWTError, ValidationError, KeyError, TypeError, ValueError):
        raise PlanningReceiptError(
            "The planning approval is invalid or expired. Generate a new plan before approving it."
        ) from None


def new_execution_provenance(
    *,
    run_id: str,
    session_id: str,
    origin: str,
    execution_provider_required: bool,
    effective_configuration: CanonicalExecutionConfiguration | None = None,
    planning: PlanningAttribution | None = None,
    rerun_of: str | None = None,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    now = created_at or datetime.now(timezone.utc)
    snapshots: list[EffectiveConfigurationSnapshot] = []
    if effective_configuration is not None:
        configuration_digest = (
            canonical_configuration_digest(effective_configuration)
            if isinstance(effective_configuration, TargetlessExecutionConfiguration)
            else None
        )
        snapshots.append(
            EffectiveConfigurationSnapshot(
                execution_id=str(uuid.uuid4()),
                validated_at=now,
                configuration=effective_configuration,
                configuration_digest=configuration_digest,
            )
        )
    serialized = ExecutionProvenance(
        run_id=str(run_id),
        session_id=str(session_id),
        origin=origin,  # type: ignore[arg-type]
        created_at=now,
        execution_provider_required=execution_provider_required,
        planning=planning,
        rerun_of=str(rerun_of) if rerun_of else None,
        effective_configurations=snapshots,
    ).model_dump(mode="json")
    # The field is additive for targetless snapshots; do not add null-valued
    # digest keys to existing supervised provenance records.
    if not isinstance(effective_configuration, TargetlessExecutionConfiguration):
        for snapshot in serialized.get("effective_configurations", []):
            snapshot.pop("configuration_digest", None)
    return serialized


def record_effective_configuration(
    db: DBSession,
    *,
    run: AnalysisRun,
    configuration: CanonicalExecutionConfiguration,
    origin_if_missing: str | None = None,
) -> str | None:
    """Reuse a Standard record or append an Agent snapshot when origin is trusted."""
    if str(run.session_id) != str(configuration.session_id):
        raise ValueError("Execution provenance session does not match the run.")
    root = dict(run.config_json or {})
    provenance_data = root.get("execution_provenance")
    provenance_missing = not isinstance(provenance_data, dict)
    if not isinstance(provenance_data, dict):
        # The Core Agent adapter supplies its trusted call origin. A historical
        # run entering through another adapter remains unclassified.
        if origin_if_missing != "agent":
            return None
        provenance_data = new_execution_provenance(
            run_id=str(run.id),
            session_id=str(run.session_id),
            origin="agent",
            execution_provider_required=True,
            rerun_of=root.get("_rerun_of"),
            created_at=run.created_at,
        )
        root["execution_provenance"] = provenance_data

    provenance = ExecutionProvenance.model_validate(provenance_data)
    if provenance.run_id != str(run.id) or provenance.session_id != str(run.session_id):
        raise ValueError("Persisted execution provenance does not match its run.")

    if provenance.origin in {"standard_manual", "standard_ai_assisted"}:
        for snapshot in provenance.effective_configurations:
            if snapshot.configuration == configuration:
                return snapshot.execution_id
        raise ValueError("The Standard run has no matching immutable configuration snapshot.")

    attempt_id = root.get("_execution_attempt_id")
    provider_attributions = root.get("_provider_attributions", [])
    provider_attribution = None
    if isinstance(provider_attributions, list) and isinstance(attempt_id, str):
        for item in provider_attributions:
            if isinstance(item, dict) and item.get("execution_attempt_id") == attempt_id:
                safe = {
                    key: item.get(key)
                    for key in (
                        "agent_role",
                        "provider_id",
                        "provider_name",
                        "profile_id",
                        "profile_name",
                        "model_identifier",
                        "resolved_at",
                    )
                }
                provider_attribution = ProvenanceProviderAttribution.model_validate(safe)
                break

    snapshot = EffectiveConfigurationSnapshot(
        execution_id=str(uuid.uuid4()),
        validated_at=datetime.now(timezone.utc),
        configuration=configuration,
        execution_provider=provider_attribution,
        configuration_digest=(
            canonical_configuration_digest(configuration)
            if isinstance(configuration, TargetlessExecutionConfiguration)
            else None
        ),
    )
    snapshot_data = snapshot.model_dump(mode="json")
    if snapshot.configuration_digest is None:
        snapshot_data.pop("configuration_digest", None)
    append_execution_configuration_snapshot(
        db,
        str(run.id),
        expected_owner_id=str(run.requested_by),
        expected_session_id=str(run.session_id),
        snapshot=snapshot_data,
        provenance_if_missing=provenance_data if provenance_missing else None,
    )
    return snapshot.execution_id


def public_execution_provenance(
    value: Any,
    *,
    run_id: str,
    session_id: str,
    experiment_ids: list[str] | None = None,
) -> ExecutionProvenanceRead | None:
    """Allowlist stored provenance; malformed legacy snapshots are omitted."""
    if not isinstance(value, dict):
        return None
    try:
        provenance = ExecutionProvenance.model_validate(value)
        if provenance.run_id != str(run_id) or provenance.session_id != str(session_id):
            return None
        return ExecutionProvenanceRead(
            **provenance.model_dump(),
            experiment_ids=[str(item) for item in (experiment_ids or [])],
        )
    except (ValidationError, TypeError, ValueError):
        return None
