"""
Executes tool calls from the agent by running the core pipeline steps.
All results are JSON-serialisable dicts.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.utils.csv_safety import sanitize_frame_for_csv
from app.core import preprocessing as prep_mod
from app.core import trainer as trainer_mod
from app.core.code_generator import generate_notebook
from app.core.data_loader import describe, load_from_path, load_from_url
from app.core.data_profiler import profile_dataset
from app.core.memory import estimate_dataframe_memory
from app.core.model_selector import (
    auto_detect_target,
    is_categorical_target_schema,
    validate_target_column,
)
from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
from app.agents.pipeline_agent.tools import ToolValidationError, validate_tool_arguments
from app.services import core_execution_service
from app.core.artifact_signing import (
    publish_signed_artifact,
    read_verified_artifact_bytes,
)
from app.services.core_execution_service import (
    CoreExecutionContext,
    ModelRegistryPersistenceError,
    OperationCancelled,
)
from app.schemas.execution_configuration import TargetlessExecutionConfiguration, TargetlessExecutionOptions
from app.schemas.reports import ReportMode
from app.services.execution_configuration import validate_targetless_execution_configuration
from app.services.execution_provenance import canonical_configuration_digest, record_effective_configuration
from app.services.standard_report_service import generate_report_safely
from app.services.targetless_execution_service import execute_targetless_configuration
from app.db.crud import (
    create_artifact, create_operation, get_run, get_session, list_artifacts, list_operations,
    update_session, create_experiment, create_model_version, create_plan,
    get_latest_run_for_session, list_model_versions, create_dataset_source,
    next_model_version,
    get_latest_plan_for_run,
)
from app.db.session import SessionLocal
from app.services.notification_service import send_completion_email
from app.services.report_training_state import load_report_training_state
from app.services.run_service import emit_event, is_cancellation_requested
from app.services.provider_runtime import ProviderRuntimeError
from app.workflows.tabular_workflow import TabularWorkflow

logger = logging.getLogger(__name__)


class ReportPrerequisiteError(ValueError):
    """Raised when a requested report lacks the saved inputs it requires."""


def _check_run_cancellation(run_id: str | None) -> None:
    if is_cancellation_requested(run_id):
        raise OperationCancelled("Cancellation was requested before the next stage.")

SESSIONS_DIR = settings.STORAGE_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def _require_training_run(
    db: DBSession,
    session_id: str,
    run_id: str | None,
    user_id: str | None = None,
):
    if not run_id:
        raise ValueError(
            "Training requires an explicit AnalysisRun context; no experiment "
            "was registered."
        )

    run = get_run(db, run_id)
    if run is None:
        raise ValueError(
            f"AnalysisRun '{run_id}' was not found; no experiment was registered."
        )
    if str(run.session_id) != str(session_id):
        raise ValueError(
            f"AnalysisRun '{run_id}' does not belong to session '{session_id}'; "
            "no experiment was registered."
        )
    if user_id is not None and str(run.requested_by) != str(user_id):
        raise PermissionError("The AnalysisRun does not belong to the authenticated user.")
    return run


# ---------- path helpers ----------
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _session_dir(session_id: str) -> Path:
    # Validate + contain: a hostile/internal session_id must never
    # write outside the sessions root (CR3-23).
    if not _SESSION_ID_RE.match(str(session_id)):
        raise ValueError("Invalid session identifier.")
    path = (SESSIONS_DIR / str(session_id)).resolve()
    if SESSIONS_DIR.resolve() not in path.parents:
        raise ValueError("Invalid session identifier.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _state_path(session_id: str) -> Path:
    return _session_dir(session_id) / "pipeline_state.json"


def _load_state(session_id: str) -> dict[str, Any]:
    path = _state_path(session_id)
    if not path.exists() or path.stat().st_size > 1024 * 1024:
        return {}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Ignoring corrupted pipeline state for session")
        return {}
    return state if isinstance(state, dict) else {}


def _save_state(session_id: str, state: dict[str, Any]) -> None:
    _atomic_write_bytes(
        _state_path(session_id),
        json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8"))


def _load_raw(db: DBSession, session_id: str) -> pd.DataFrame:
    session = get_session(db, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")
    cache = _session_dir(session_id) / "raw.pkl"
    if cache.exists():
        try:
            data = read_verified_artifact_bytes(
                cache, kind="dataset_cache",
                expected_metadata={
                    "session_id": str(session_id),
                    "owner_id": str(session.user_id),
                },
            )
            return pd.read_pickle(io.BytesIO(data))
        except Exception:
            logger.warning("Discarding unverified dataset cache and rebuilding it")
            cache.unlink(missing_ok=True)
    try:
        df = load_from_url(session.source_path) if session.source_type == "url" else load_from_path(session.source_path)
    except Exception as exc:
        if session.source_type == "url":
            raise ValueError(
                "The dataset source URL could not be reloaded (signed "
                "URLs are not retained); re-import the dataset."
            ) from exc
        raise
    tmp_cache = cache.with_name(f".raw-{uuid.uuid4().hex}.pkl")
    try:
        df.to_pickle(tmp_cache)
        publish_signed_artifact(
            tmp_cache, cache, kind="dataset_cache",
            metadata={
                "session_id": str(session_id),
                "owner_id": str(session.user_id),
            },
        )
    finally:
        tmp_cache.unlink(missing_ok=True)
    return df


# ---------- tool implementations ----------
def _tool_get_session_status(session_id: str, args: dict, db: DBSession) -> dict:
    session = get_session(db, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")
    state = _load_state(session_id)
    artifacts = [{"type": artifact.artifact_type} for artifact in list_artifacts(db, session_id)]
    session_files = [path.name for path in _session_dir(session_id).iterdir()]
    return {
        "session_id": session_id,
        "name": session.name,
        "status": session.status,
        "modality": getattr(session, "modality", "tabular") or "tabular",
        "target_column": session.target_column,
        "task_type": session.task_type,
        "steps_run": {
            "eda": "eda_summary.json" in session_files,
            "preprocessing": "preprocessor.pkl" in session_files,
            "training": "training_results.json" in session_files,
            "report": any(item["type"] == "report" for item in artifacts),
        },
        "best_model": state.get("best_model"),
        "best_score": state.get("best_score"),
        "metric": state.get("metric"),
        "evaluation": state.get("evaluation"),
        "report_status": state.get("report_status"),
        "artifacts": artifacts,
    }


def _tool_inspect_dataset(session_id: str, args: dict, db: DBSession) -> dict:
    """Return structural view and data quality profile."""
    df = _load_raw(db, session_id)
    info = describe(df)
    session = get_session(db, session_id)
    target = session.target_column if session else None
    task_type = session.task_type if session else None
    profile = profile_dataset(df, target=target, task_type=task_type)
    stored_metadata = session.dataset_meta if session and isinstance(session.dataset_meta, dict) else {}
    loading_metadata = info.get("loading_metadata") or stored_metadata.get("loading_metadata")
    if isinstance(loading_metadata, dict):
        loading_metadata = dict(loading_metadata)
        profile_scope = (
            "loaded sample"
            if loading_metadata.get("sampling_applied")
            else "complete source"
        )
    else:
        loading_metadata = {
            "original_row_count": None,
            "loaded_row_count": int(len(df)),
            "sampling_applied": None,
            "sampling_limit": int(settings.MAX_ROWS_SAMPLE),
            "sampling_method": "unknown for this existing session",
            "sampling_seed": None,
            "chunk_size": None,
        }
        profile_scope = "loaded rows; original source size is unavailable"
    input_memory_bytes = (
        int(profile.memory_usage_bytes)
        if profile.memory_usage_bytes is not None
        else int(estimate_dataframe_memory(df)["bytes"])
    )
    input_memory = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "bytes": input_memory_bytes,
        "megabytes": round(input_memory_bytes / (1024 * 1024), 3),
    }
    input_memory_summary = {
        "source_dataset": input_memory,
        "dataset_warning_threshold_mb": int(settings.DATASET_MEMORY_WARNING_MB),
        "dataset_warning": (
            input_memory["bytes"] > settings.DATASET_MEMORY_WARNING_MB * 1024 * 1024
        ),
        "full_memory_loading": True,
    }
    
    profile_path = _session_dir(session_id) / "dataset_profile.json"
    profile_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    result = {
        "shape": info["n_rows"],
        "loading_metadata": loading_metadata,
        "profile_scope": profile_scope,
        "columns": info["columns"],
        "dtypes": info["dtypes"],
        "missing_total": info["missing_total"],
        "duplicate_rows": info["duplicate_rows"],
        "quality_score": profile.quality_score,
        "memory_summary": input_memory_summary,
        "warnings": profile.warnings[:20],
        "warning_count": len(profile.warnings),
        "profile_summary": {
            "numeric_columns": profile.numeric_count,
            "categorical_columns": profile.categorical_count,
            "boolean_columns": profile.boolean_count,
            "date_columns": profile.date_count,
            "missing_count": profile.missing_count,
            "missing_percentage": profile.missing_percentage,
            "duplicate_rows": profile.duplicate_row_count,
            "memory_usage_bytes": profile.memory_usage_bytes,
            "target": profile.target_info,
        },
        "columns_to_review": [
            {
                "name": column.name,
                "detected_type": column.detected_type,
                "missing_percentage": column.missing_percentage,
                "unique_count": column.unique_count,
                "cardinality_percentage": column.cardinality_percentage,
                "constant": column.is_constant,
                "near_constant": column.is_near_constant,
                "likely_identifier": column.likely_id,
                "high_cardinality": column.is_high_cardinality,
                "date_like": column.is_date_like,
                "issues": column.potential_issues,
            }
            for column in profile.columns if column.potential_issues
        ][:20],
        "target_suggestions": auto_detect_target(df),
    }
    if loading_metadata.get("sampling_applied"):
        result["warnings"] = [
            f"Profiling statistics describe the deterministic sample of "
            f"{loading_metadata['loaded_row_count']:,} loaded rows from "
            f"{loading_metadata['original_row_count']:,} source rows."
        ] + result["warnings"]
        result["warning_count"] = len(result["warnings"])

    # Raw rows are deliberately never returned to an LLM provider. Users can
    # inspect examples in the authenticated dataset UI instead.

    return result


def _tool_run_eda(session_id: str, args: dict, db: DBSession) -> dict:
    df = _load_raw(db, session_id)
    session = get_session(db, session_id)
    target = args.get("target_column") or (session.target_column if session else None)
    task_type = session.task_type if session else None
    result = TabularWorkflow().run_eda(df, target, task_type=task_type)
    session_dir = _session_dir(session_id)
    (session_dir / "eda_summary.json").write_text(json.dumps(result["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    (session_dir / "eda_figures.json").write_text(json.dumps(result["figures"], ensure_ascii=False), encoding="utf-8")
    update_session(db, session_id, status="eda_done")
    create_operation(db, session_id=session_id, op_type="eda", details={"target": target})
    return {
        "shape": result["summary"]["shape"],
        "readiness": result["summary"]["readiness"],
        "important_findings": result["summary"].get("important_findings", []),
        "target_profile": result["summary"].get("profile", {}).get("target_info"),
        "task_type": task_type,
        "n_figures": len(result["figures"]),
    }


def _tool_run_preprocessing(
    session_id: str,
    args: dict,
    db: DBSession,
    run_id: str | None = None,
) -> dict:
    df = _load_raw(db, session_id)
    target = args.get("target_column")
    if not target:
        raise ValueError("target_column is required for preprocessing.")

    # Export rows with nonlearning cleanup only. Missing-value statistics are
    # fitted later inside each training/CV pipeline, never on this full dataset.
    session_dir = _session_dir(session_id)
    if run_id:
        run_key = hashlib.sha256(run_id.encode("utf-8")).hexdigest()
        cleaned_path = session_dir / "training_runs" / run_key / "cleaned_data.csv"
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        cleaned_path = session_dir / "cleaned_data.csv"

    def write_cleaned_data(X: pd.DataFrame, y: pd.Series) -> None:
        cleaned_features = X.copy()
        for column in cleaned_features.columns:
            values = cleaned_features[column]
            if pd.api.types.is_numeric_dtype(values.dtype):
                cleaned_features[column] = values.replace([np.inf, -np.inf], np.nan)
        cleaned_data = cleaned_features.reset_index(drop=True)
        cleaned_data[target] = y.reset_index(drop=True).to_numpy()
        # BE-41: this CSV is a user download; escape formula-leading
        # text cells (shared safe_cell) before writing.
        sanitize_frame_for_csv(cleaned_data).to_csv(
            cleaned_path, index=False, encoding="utf-8-sig"
        )

    prepared = TabularWorkflow().prepare_training_data(
        df,
        target,
        args.get("preprocessing"),
        before_preprocessor_build=write_cleaned_data,
    )
    y = prepared.y
    target_ops = prepared.target_operations
    preprocessing_config = prepared.preprocessing_config
    preprocessor = prepared.preprocessor
    prep_ops = prepared.preprocessing_operations
    # Run-scoped artifacts when a run context exists, so concurrent
    # runs cannot mix target/preprocessor state (CR3-23).
    artifact_dir = cleaned_path.parent if run_id else session_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    y.to_frame(name="__target__").to_pickle(artifact_dir / "target.pkl")
    tmp_prep = artifact_dir / f".preprocessor-{uuid.uuid4().hex}.pkl"
    try:
        joblib.dump(preprocessor, tmp_prep)
        if tmp_prep.exists():
            os.replace(tmp_prep, artifact_dir / "preprocessor.pkl")
    finally:
        tmp_prep.unlink(missing_ok=True)

    state = _load_state(session_id)
    state["target_column"] = target
    # Task type is resolved once by the trainer using its training-only probe.
    state["task_type"] = None
    _save_state(session_id, state)

    all_ops = target_ops + prep_ops
    for operation in all_ops:
        create_operation(db, session_id=session_id, op_type=operation.get("type", "unknown"), details=operation)

    artifact_meta = {
        "target_column": target,
        "imputed": False,
        "imputation_fit": "inside training folds and production training only",
    }
    if run_id:
        artifact_meta["run_id"] = run_id
    cleaned_artifact = create_artifact(
        db,
        session_id=session_id,
        artifact_type="cleaned_data",
        file_path=str(cleaned_path),
        meta=artifact_meta,
    )
    update_session(db, session_id, target_column=target, task_type=None, status="preprocessed")
    # Artifact ID/name only: absolute server paths must not reach the
    # LLM provider through tool results (ML-2).
    return {
        "operations": all_ops,
        "preprocessing_config": preprocessing_config,
        "task_type": None,
        "task_type_status": "pending_training_inference",
        "cleaned_data_artifact_id": (
            str(cleaned_artifact.id)
            if getattr(cleaned_artifact, "id", None) is not None else None
        ),
        "cleaned_data_name": cleaned_path.name,
    }


def _tool_train_models(
    session_id: str,
    args: dict,
    db: DBSession,
    run_id: str | None = None,
    user_id: str | None = None,
) -> dict:
    """Adapt the Agent tool call to the provider-free Core service."""
    args = dict(args)
    recommendation_id = args.pop("feature_selection_recommendation_id", None)
    dataset_frame = None
    recommendation_plan = None
    if recommendation_id is not None:
        if not run_id or not user_id:
            raise PermissionError("Approved recommendations require an authenticated Advanced Agent run.")
        _check_run_cancellation(run_id)
        from app.services.feature_selection_recommendation import (
            RecommendationLifecycleError,
            reserve_recommendation_for_training,
        )

        dataset_frame = _load_raw(db, session_id)
        try:
            # Reserve, do not consume: the approval is finalized only after
            # training succeeds and released on failure/cancellation, so a
            # failed run never burns it.
            reserved = reserve_recommendation_for_training(
                db,
                recommendation_id=str(recommendation_id),
                owner_id=str(user_id),
                session_id=session_id,
                run_id=run_id,
                training_arguments=args,
                frame=dataset_frame,
            )
        except RecommendationLifecycleError as exc:
            raise ValueError(exc.detail) from None
        recommendation_plan = reserved.execution_plan()
        if reserved.configuration is None:
            args.pop("feature_selection", None)
        else:
            args["feature_selection"] = reserved.configuration.model_dump(
                mode="json", exclude_none=True
            )
        args.pop("feature_selection_opt_out", None)

    context = CoreExecutionContext(
        dataset_loader=(
            (lambda _db, requested_session_id: dataset_frame)
            if dataset_frame is not None
            else _load_raw
        ),
        session_dir=_session_dir,
        load_state=_load_state,
        save_state=_save_state,
        get_session=get_session,
        get_run=get_run,
        require_training_run=_require_training_run,
        check_cancellation=_check_run_cancellation,
        cancellation_requested=is_cancellation_requested,
        emit_event=emit_event,
        session_factory=SessionLocal,
        workflow_factory=TabularWorkflow,
        update_session=update_session,
        create_operation=create_operation,
        create_experiment=create_experiment,
        create_model_version=create_model_version,
        next_model_version=next_model_version,
    )
    if recommendation_plan is None:
        return core_execution_service.execute_training(
            session_id, args, db, run_id=run_id, user_id=user_id, context=context
        )

    from app.services.feature_selection_recommendation import (
        finalize_reserved_recommendation,
        release_reserved_recommendation,
    )

    try:
        result = core_execution_service.execute_training(
            session_id,
            args,
            db,
            run_id=run_id,
            user_id=user_id,
            context=context,
            feature_selection_recommendation_plan=recommendation_plan,
        )
    except Exception:
        try:
            release_reserved_recommendation(
                db,
                recommendation_id=str(recommendation_id),
                owner_id=str(user_id),
                run_id=str(run_id),
                reason="training_failed",
            )
        except Exception:
            logger.warning(
                "Could not release the reserved Feature Selection recommendation "
                "after training failure; terminal-run recovery will reconcile it."
            )
        raise
    status = result.get("status") if isinstance(result, dict) else None
    try:
        if status in {"cancelled", "needs_input", "failed", "error"}:
            release_reserved_recommendation(
                db,
                recommendation_id=str(recommendation_id),
                owner_id=str(user_id),
                run_id=str(run_id),
                reason=f"training_{status}",
            )
        elif not finalize_reserved_recommendation(
            db,
            recommendation_id=str(recommendation_id),
            owner_id=str(user_id),
            run_id=str(run_id),
        ):
            logger.warning(
                "Reserved Feature Selection recommendation was not finalized "
                "after training; terminal-run recovery will reconcile it."
            )
    except Exception:
        logger.warning(
            "Could not settle the reserved Feature Selection recommendation; "
            "terminal-run recovery will reconcile it."
        )
    return result


def _tool_run_clustering(
    session_id: str,
    args: dict,
    db: DBSession,
    *,
    run_id: str | None,
    user_id: str | None,
) -> dict[str, Any]:
    """Execute explicit Agent clustering through the targetless core service."""
    if not run_id or not user_id:
        raise ValueError("Clustering requires an authenticated Agent AnalysisRun.")
    _check_run_cancellation(run_id)
    run = get_run(db, run_id)
    session = get_session(db, session_id)
    if (
        run is None
        or session is None
        or str(run.session_id) != str(session_id)
        or str(run.requested_by) != str(user_id)
        or str(session.user_id) != str(user_id)
    ):
        raise PermissionError("Clustering run and dataset ownership do not match.")
    if session.archived_at is not None:
        raise ValueError("The dataset is archived. Restore it before clustering.")
    config_root = run.config_json if isinstance(run.config_json, dict) else {}
    if isinstance(config_root.get("agent_targetless_execution"), dict):
        raise ValueError("This Agent run already completed one targetless operation. Start a new explicit targetless request.")

    frame = core_execution_service.load_dataset(db, session_id)
    request = {
        "operation_kind": "targetless",
        "task_type": "clustering",
        "estimator_id": args["estimator_id"],
        "feature_columns": args["feature_columns"],
        "estimator_parameters": args.get("estimator_parameters", {}),
        **({"evaluation_target_column": args["evaluation_target_column"]} if args.get("evaluation_target_column") else {}),
        **({"feature_selection": args["feature_selection"]} if args.get("feature_selection") else {}),
    }
    configuration: TargetlessExecutionConfiguration = validate_targetless_execution_configuration(
        session_id, request, frame, stored_target_column=session.target_column
    )
    execution_id = record_effective_configuration(
        db,
        run=get_run(db, run_id),
        configuration=configuration,
        origin_if_missing="agent",
    )

    def progress(step: str, percent: int, message: str) -> None:
        _check_run_cancellation(run_id)
        emit_event(
            db,
            run_id,
            "run.progress",
            step=f"clustering_{step}",
            progress=percent,
            message=message,
            payload={"operation_kind": "targetless", "task_type": "clustering", "origin": "agent"},
        )

    result = execute_targetless_configuration(
        configuration,
        db,
        run_id=run_id,
        user_id=user_id,
        cancellation_requested=lambda: is_cancellation_requested(run_id),
        progress=progress,
    )
    persisted_run = get_run(db, run_id)
    if persisted_run is None:
        raise ValueError("The clustering run could not be finalized.")
    updated_config = dict(persisted_run.config_json or {})
    updated_config["agent_targetless_execution"] = {
        "operation_kind": "targetless",
        "task_type": "clustering",
        "estimator_id": configuration.estimator_id,
        "configuration_digest": canonical_configuration_digest(configuration),
        "execution_id": execution_id,
        "execution_configuration": configuration.model_dump(mode="json"),
    }
    updated_config["targetless_result"] = result
    persisted_run.config_json = updated_config
    db.commit()
    return {
        "operation_kind": "targetless",
        "task_type": "clustering",
        "estimator_id": result["estimator_id"],
        "estimator_name": result["estimator_name"],
        "processed_row_count": result["processed_row_count"],
        "input_feature_count": result["input_feature_count"],
        "clustering_summary": result.get("clustering_summary", {}),
        "feature_selection": result.get("execution_metadata", {}).get("feature_selection"),
        "warnings": result.get("warnings", []),
        "result_artifact_id": result.get("result_artifact_id"),
        "model_artifact_id": result.get("model_artifact_id"),
    }

def _tool_run_anomaly_detection(
    session_id: str,
    args: dict,
    db: DBSession,
    *,
    run_id: str | None,
    user_id: str | None,
) -> dict[str, Any]:
    """Execute explicit Agent anomaly detection through the targetless core service."""
    if not run_id or not user_id:
        raise ValueError("Anomaly detection requires an authenticated Agent AnalysisRun.")
    _check_run_cancellation(run_id)
    run = get_run(db, run_id)
    session = get_session(db, session_id)
    if (
        run is None
        or session is None
        or str(run.session_id) != str(session_id)
        or str(run.requested_by) != str(user_id)
        or str(session.user_id) != str(user_id)
    ):
        raise PermissionError("Anomaly detection run and dataset ownership do not match.")
    if session.archived_at is not None:
        raise ValueError("The dataset is archived. Restore it before anomaly detection.")
    config_root = run.config_json if isinstance(run.config_json, dict) else {}
    if isinstance(config_root.get("agent_targetless_execution"), dict):
        raise ValueError("This Agent run already completed one targetless operation. Start a new explicit targetless request.")

    frame = core_execution_service.load_dataset(db, session_id)
    request = {
        "operation_kind": "targetless",
        "task_type": "anomaly_detection",
        "estimator_id": args["estimator_id"],
        "feature_columns": args["feature_columns"],
        "estimator_parameters": args.get("estimator_parameters", {}),
        **(
            {"evaluation_target_column": args["evaluation_target_column"]}
            if args.get("evaluation_target_column")
            else {}
        ),
        **(
            {"evaluation_anomaly_label_value": args["anomaly_label_value"]}
            if "anomaly_label_value" in args
            else {}
        ),
        **({"feature_selection": args["feature_selection"]} if args.get("feature_selection") else {}),
    }
    configuration: TargetlessExecutionConfiguration = validate_targetless_execution_configuration(
        session_id, request, frame, stored_target_column=session.target_column
    )
    execution_id = record_effective_configuration(
        db,
        run=get_run(db, run_id),
        configuration=configuration,
        origin_if_missing="agent",
    )

    def progress(step: str, percent: int, message: str) -> None:
        _check_run_cancellation(run_id)
        emit_event(
            db,
            run_id,
            "run.progress",
            step=f"anomaly_detection_{step}",
            progress=percent,
            message=message,
            payload={"operation_kind": "targetless", "task_type": "anomaly_detection", "origin": "agent"},
        )

    result = execute_targetless_configuration(
        configuration,
        db,
        run_id=run_id,
        user_id=user_id,
        cancellation_requested=lambda: is_cancellation_requested(run_id),
        progress=progress,
    )
    persisted_run = get_run(db, run_id)
    if persisted_run is None:
        raise ValueError("The anomaly detection run could not be finalized.")
    updated_config = dict(persisted_run.config_json or {})
    updated_config["agent_targetless_execution"] = {
        "operation_kind": "targetless",
        "task_type": "anomaly_detection",
        "estimator_id": configuration.estimator_id,
        "configuration_digest": canonical_configuration_digest(configuration),
        "execution_id": execution_id,
        "execution_configuration": configuration.model_dump(mode="json"),
    }
    updated_config["targetless_result"] = result
    persisted_run.config_json = updated_config
    db.commit()
    return {
        "operation_kind": "targetless",
        "task_type": "anomaly_detection",
        "estimator_id": result["estimator_id"],
        "estimator_name": result["estimator_name"],
        "processed_row_count": result["processed_row_count"],
        "input_feature_count": result["input_feature_count"],
        "anomaly_summary": result.get("anomaly_summary", {}),
        "feature_selection": result.get("execution_metadata", {}).get("feature_selection"),
        "warnings": result.get("warnings", []),
        "result_artifact_id": result.get("result_artifact_id"),
        "model_artifact_id": result.get("model_artifact_id"),
    }


def _dimensionality_reduction_configuration(session_id: str, args: dict, db: DBSession):
    frame = core_execution_service.load_dataset(db, session_id)
    session = get_session(db, session_id)
    return validate_targetless_execution_configuration(
        session_id,
        {"operation_kind": "targetless", **args},
        frame,
        stored_target_column=session.target_column if session is not None else None,
    )


def _tool_propose_dimensionality_reduction_plan(
    session_id: str, args: dict, db: DBSession, *, run_id: str | None, user_id: str | None,
) -> dict[str, Any]:
    if not run_id or not user_id or get_run(db, run_id) is None:
        raise ValueError("A dimensionality reduction plan requires an active Agent run.")
    configuration = _dimensionality_reduction_configuration(session_id, args, db)
    options = TargetlessExecutionOptions.model_validate({"operation_kind": "targetless", **args})
    existing = get_latest_plan_for_run(db, run_id)
    if existing is not None and existing.approval_status == "pending":
        if not isinstance(existing.plan_json, dict) or existing.plan_json.get("execution_configuration") != configuration.model_dump(mode="json"):
            raise ValueError("A different plan is already waiting for approval. Start a new request to change it.")
        return {"status": "awaiting_approval", "plan_id": str(existing.id),
                "task_type": "dimensionality_reduction", "estimator_id": configuration.estimator_id}
    plan = create_plan(db, run_id=run_id, approval_status="pending", plan_json={
        "task_type": "dimensionality_reduction",
        "options": options.model_dump(mode="json", exclude_none=True),
        "execution_configuration": configuration.model_dump(mode="json"),
    })
    emit_event(db, run_id, "run.awaiting_approval", step="awaiting_approval",
               message="The dimensionality reduction plan is waiting for user approval.",
               payload={"plan_id": plan.id})
    return {"status": "awaiting_approval", "plan_id": str(plan.id),
            "task_type": "dimensionality_reduction", "estimator_id": configuration.estimator_id}


def _tool_run_dimensionality_reduction(
    session_id: str, args: dict, db: DBSession, *, run_id: str | None, user_id: str | None,
) -> dict[str, Any]:
    if not run_id or not user_id:
        raise ValueError("Dimensionality reduction requires an active Agent run.")
    _check_run_cancellation(run_id)
    run = get_run(db, run_id)
    if run is None:
        raise ValueError("The dimensionality reduction run is unavailable.")
    if isinstance((run.config_json or {}).get("agent_targetless_execution"), dict):
        raise ValueError("This Agent run already completed a targetless operation.")
    configuration = _dimensionality_reduction_configuration(session_id, args, db)
    plan = get_latest_plan_for_run(db, run_id)
    if plan is not None and isinstance(plan.plan_json, dict):
        if plan.plan_json.get("task_type") == "dimensionality_reduction":
            if plan.approval_status != "approved":
                raise ValueError("Review and approve the dimensionality reduction plan before running it.")
            approved = plan.plan_json.get("execution_configuration")
            if approved != configuration.model_dump(mode="json"):
                raise ValueError("The requested configuration differs from the approved plan. Review and approve a new plan.")

    execution_id = record_effective_configuration(db, run=run, configuration=configuration, origin_if_missing="agent")

    def progress(step: str, percent: int, message: str) -> None:
        _check_run_cancellation(run_id)
        emit_event(db, run_id, "run.progress", step=f"dimensionality_reduction_{step}",
                   progress=percent, message=message,
                   payload={"operation_kind": "targetless", "task_type": "dimensionality_reduction", "origin": "agent"})

    result = execute_targetless_configuration(
        configuration, db, run_id=run_id, user_id=user_id,
        cancellation_requested=lambda: is_cancellation_requested(run_id), progress=progress,
    )
    persisted_run = get_run(db, run_id)
    if persisted_run is None:
        raise ValueError("The dimensionality reduction run could not be finalized.")
    updated = dict(persisted_run.config_json or {})
    updated["agent_targetless_execution"] = {
        "operation_kind": "targetless", "task_type": "dimensionality_reduction",
        "estimator_id": configuration.estimator_id,
        "configuration_digest": canonical_configuration_digest(configuration), "execution_id": execution_id,
        "execution_configuration": configuration.model_dump(mode="json"),
    }
    updated["targetless_result"] = result
    persisted_run.config_json = updated
    db.commit()
    from app.services.dimensionality_reduction_visualization import diagnostic_view

    summary = result["dimensionality_reduction_summary"]
    metadata = result.get("execution_metadata", {})
    return {
        "operation_kind": "targetless", "task_type": "dimensionality_reduction", "run_id": run_id,
        "status": "success", "estimator_id": result["estimator_id"], "estimator_name": result["estimator_name"],
        "fitted_row_count": summary["fitted_row_count"],
        "raw_selected_feature_count": summary["raw_selected_feature_count"],
        "prepared_feature_count": summary["prepared_feature_count"],
        "output_component_count": summary["output_component_count"],
        "output_component_names": summary["output_feature_names_preview"][:50],
        "diagnostics": diagnostic_view(result["estimator_id"], summary["estimator_statistics"], limit=8),
        "warnings": [str(value)[:400] for value in result.get("warnings", [])[:20]],
        "resource_usage": dict(list(result.get("resource_usage", {}).items())[:40]),
        "model_artifact_id": result.get("model_artifact_id"), "result_artifact_id": result.get("result_artifact_id"),
        "report_available": bool(metadata.get("report_artifact_id")),
        "notebook_available": bool(metadata.get("notebook_artifact_id")),
        "results_reference": {"session_id": session_id, "run_id": run_id},
        "visualization_reference": {"session_id": session_id, "run_id": run_id},
    }


def _composition_configuration(session_id: str, args: dict, db: DBSession):
    from app.schemas.targetless_composition import TargetlessCompositionConfiguration
    from app.services.execution_configuration import _targetless_resource_limits
    from app.services.targetless_composition_execution import (
        exclude_stored_target_from_composition,
        resolve_composition,
    )

    session = get_session(db, session_id)
    stored_target = session.target_column if session is not None else None
    configuration = TargetlessCompositionConfiguration(
        operation_kind="targetless_composition", session_id=session_id,
        feature_columns=args["feature_columns"], preprocessing=args["preprocessing"],
        feature_selection=args.get("feature_selection"),
        resource_limits=_targetless_resource_limits(),
        stages=(
            {"stage": "dimensionality_reduction", "estimator_id": args["dr_estimator_id"],
             "estimator_parameters": args.get("dr_parameters", {}),
             "output_component_count": args["output_component_count"]},
            {"stage": "clustering", "estimator_id": args["clustering_estimator_id"],
             "estimator_parameters": args.get("clustering_parameters", {}),
             "evaluation": {"max_metric_rows": args.get("max_metric_rows", 2000)}},
        ),
    )
    configuration = exclude_stored_target_from_composition(
        configuration, stored_target
    )
    resolve_composition(
        configuration,
        session_id,
        core_execution_service.load_dataset(db, session_id),
        stored_target_column=stored_target,
    )
    return configuration


def _tool_propose_composition_plan(session_id, args, db, *, run_id, user_id):
    if not run_id or not user_id or get_run(db, run_id) is None:
        raise ValueError("A composition plan requires an active Agent run.")
    configuration = _composition_configuration(session_id, args, db)
    serialized = configuration.model_dump(mode="json")
    existing = get_latest_plan_for_run(db, run_id)
    if existing is not None and existing.approval_status == "pending":
        if not isinstance(existing.plan_json, dict) or existing.plan_json.get("execution_configuration") != serialized:
            raise ValueError("A different plan is already waiting for approval.")
        return {"status": "awaiting_approval", "plan_id": str(existing.id), "task_type": "targetless_composition"}
    plan = create_plan(db, run_id=run_id, approval_status="pending", plan_json={
        "task_type": "targetless_composition", "execution_configuration": serialized,
    })
    emit_event(db, run_id, "run.awaiting_approval", step="awaiting_approval",
               message="The composite plan is waiting for user approval.", payload={"plan_id": plan.id})
    return {"status": "awaiting_approval", "plan_id": str(plan.id), "task_type": "targetless_composition"}


def _tool_run_composition(session_id, args, db, *, run_id, user_id):
    from datetime import datetime, timezone
    from app.schemas.targetless_composition import CompositionProvenance, TargetlessCompositionConfiguration

    if not run_id or not user_id:
        raise ValueError("Composition requires an active Agent run.")
    _check_run_cancellation(run_id)
    run = get_run(db, run_id)
    plan = get_latest_plan_for_run(db, run_id)
    if (run is None or plan is None or plan.approval_status != "approved"
            or not isinstance(plan.plan_json, dict) or plan.plan_json.get("task_type") != "targetless_composition"):
        raise ValueError("Review and approve the composite plan before running it.")
    configuration = TargetlessCompositionConfiguration.model_validate(plan.plan_json["execution_configuration"])
    if configuration.session_id != str(session_id):
        raise ValueError("The approved plan belongs to a different dataset.")
    updated = dict(run.config_json or {})
    if updated.get("execution_configuration") is not None:
        raise ValueError("This run already has an execution configuration.")
    updated.update({
        "execution_kind": "targetless", "execution_configuration": configuration.model_dump(mode="json"),
        "targetless_execution_identity": {"execution_id": str(uuid.uuid4()),
            "configuration_digest": canonical_configuration_digest(configuration), "origin": "agent",
            "created_at": datetime.now(timezone.utc).isoformat()},
        "composition_provenance": CompositionProvenance.from_configuration(configuration, run_id).model_dump(mode="json"),
    })
    run.config_json = updated
    db.commit()

    def progress(step, percent, message):
        _check_run_cancellation(run_id)
        emit_event(db, run_id, "run.progress", step=f"composition_{step}", progress=percent, message=message,
                   payload={"operation_kind": "targetless_composition", "origin": "agent"})

    result = execute_targetless_configuration(
        configuration, db, run_id=run_id, user_id=user_id,
        cancellation_requested=lambda: is_cancellation_requested(run_id), progress=progress,
    )
    persisted = get_run(db, run_id)
    snapshot = CompositionProvenance.model_validate(persisted.config_json["composition_provenance"])
    cluster = result.get("clustering_summary") or {}
    return {
        "operation_kind": "targetless_composition", "run_id": run_id, "session_id": session_id,
        "status": snapshot.status, "dr_estimator_id": snapshot.stages[0].estimator_id,
        "clustering_estimator_id": snapshot.stages[1].estimator_id,
        "fitted_row_count": snapshot.row_alignment.row_count if snapshot.row_alignment else None,
        "prepared_feature_count": snapshot.resources.prepared_dimensions.columns if snapshot.resources and snapshot.resources.prepared_dimensions else None,
        "dr_component_count": snapshot.component_schema.component_count if snapshot.component_schema else None,
        "cluster_summary": {key: cluster[key] for key in ("cluster_count", "noise_count", "noise_ratio") if key in cluster},
        "warnings": [str(value)[:400] for value in result.get("warnings", [])[:20]],
        "stages": [stage.model_dump(mode="json", include={"stage", "status", "artifacts"}) for stage in snapshot.stages],
        "results_reference": {"session_id": session_id, "run_id": run_id},
        "visualization_reference": {"session_id": session_id, "run_id": run_id},
        "report_available": bool(result.get("execution_metadata", {}).get("report_artifact_id")),
        "notebook_available": bool(result.get("execution_metadata", {}).get("notebook_artifact_id")),
    }


def _tool_generate_report(
    session_id: str,
    args: dict,
    db: DBSession,
    run_id: str | None = None,
    user_id: str | None = None,
    report_mode: ReportMode = "standard",
    allow_eda_only: bool = False,
) -> dict:
    _check_run_cancellation(run_id)
    if report_mode != "standard":
        raise ValueError("Only standard report generation is supported.")
    session = get_session(db, session_id)
    if session is None or (user_id is not None and str(session.user_id) != str(user_id)):
        raise PermissionError("Session is not available to its authenticated owner.")
    owner_id = str(session.user_id)
    emit_report_events = False
    if run_id:
        run = get_run(db, run_id)
        if (
            run is None
            or str(run.session_id) != str(session_id)
            or str(run.requested_by) != owner_id
            or (user_id is not None and str(run.requested_by) != str(user_id))
        ):
            raise PermissionError("Analysis run is not available to its session owner.")
        emit_report_events = run.status in ACTIVE_RUN_STATUSES
    if (getattr(session, "modality", "tabular") or "tabular") == "image":
        from app.services.image_agent_service import latest_image_run
        from app.services.image_report_service import generate_image_report

        image_run = latest_image_run(db, session_id)
        if image_run is None or image_run.status not in {
            "succeeded", "partially_completed", "completed",
        }:
            raise ValueError(
                "An image report needs a completed image training run; "
                "finish training first. No metrics are invented."
            )
        result = generate_image_report(
            db, session=session, run=image_run, user_id=owner_id
        )
        return {
            **result,
            "modality": "image",
            "report_status": result.get("status"),
        }
    session_dir = _session_dir(session_id)
    state = {} if allow_eda_only else _load_state(session_id)
    legacy_run_state = False
    run_record = None
    if run_id:
        run_record = get_run(db, run_id)
        run_state = load_report_training_state(session_id, run_id)
        if run_state is not None:
            state = run_state
        elif state.get("run_id") == run_id and state.get("results"):
            legacy_run_state = True
        elif not state.get("run_id") and state.get("results"):
            latest_run = get_latest_run_for_session(db, session_id)
            if latest_run is None or str(latest_run.id) != str(run_id):
                state = {}
            else:
                legacy_run_state = True
        else:
            state = {}

    # Registry version belonging to this run (never simply the first/latest
    # version of the session). Its saved metrics/config also backfill
    # feature-selection facts for snapshots recorded before they were stored
    # in the snapshot itself.
    experiment_info = {}
    registry_info = {}
    registry_scope = "unavailable"
    run_version = None
    try:
        registered_versions = list_model_versions(db, session_id)
        if run_id:
            run_version = next(
                (
                    item
                    for item in registered_versions
                    if str(getattr(getattr(item, "experiment", None), "run_id", ""))
                    == str(run_id)
                ),
                None,
            )
            registry_scope = "training_run" if run_version is not None else "unavailable"
        elif registered_versions:
            run_version = registered_versions[0]
            registry_scope = "session"
        if run_version is not None:
            experiment = getattr(run_version, "experiment", None)
            experiment_info = {
                "id": getattr(experiment, "id", None),
                "name": getattr(experiment, "name", None),
            }
            registry_info = {
                "version_id": getattr(run_version, "id", None),
                "model_name": getattr(run_version, "model_name", None),
                "lifecycle_status": getattr(run_version, "lifecycle_status", None),
            }
    except Exception as exc:
        logger.warning("Optional Model Registry report facts unavailable (error_type=%s)", type(exc).__name__)

    if run_id and state.get("results"):
        # Backfill only missing facts, from records saved with this run:
        # its config_json policy records and its registry version. Current
        # session/UI settings are never a source.
        raw_run_config = getattr(run_record, "config_json", None)
        run_config = raw_run_config if isinstance(raw_run_config, dict) else {}
        for record_key in (
            "feature_selection_auto_policy",
            "feature_selection_recommendation_execution",
        ):
            record = run_config.get(record_key)
            if isinstance(record, dict) and isinstance(record.get("execution"), dict):
                state.setdefault("feature_selection_execution", record["execution"])
        if run_version is not None:
            metrics = (
                run_version.metrics_json
                if isinstance(getattr(run_version, "metrics_json", None), dict)
                else {}
            )
            for key in (
                "feature_selection",
                "feature_selection_execution",
                "feature_selection_shadow",
                "preprocessing_config",
                "training_controls",
            ):
                if state.get(key) is None and metrics.get(key) is not None:
                    state[key] = metrics[key]
            experiment = getattr(run_version, "experiment", None)
            experiment_config = (
                experiment.config_json
                if experiment is not None
                and isinstance(getattr(experiment, "config_json", None), dict)
                else {}
            )
            if state.get("feature_selection_config") is None and isinstance(
                experiment_config.get("feature_selection"), dict
            ):
                state["feature_selection_config"] = experiment_config[
                    "feature_selection"
                ]
            if not state.get("target_column") and experiment_config.get("target"):
                state["target_column"] = experiment_config["target"]
            if not state.get("task_type") and experiment_config.get("task_type"):
                state["task_type"] = experiment_config["task_type"]
        execution_config = run_config.get("execution_configuration")
        if isinstance(execution_config, dict):
            if not state.get("target_column") and execution_config.get("target_column"):
                state["target_column"] = execution_config["target_column"]
            if state.get("feature_selection_config") is None and isinstance(
                execution_config.get("feature_selection"), dict
            ):
                state["feature_selection_config"] = execution_config[
                    "feature_selection"
                ]

    # Figures/EDA/profile/operations are run-scoped when a snapshot exists.
    # Legacy runs without a snapshot keep the session files, labeled as
    # latest-session scope; a run with no record at all gets none of them
    # rather than a later run's values.
    session_scoped = allow_eda_only or legacy_run_state or not run_id
    figures: dict = {}
    if isinstance(state.get("eda_figures"), dict):
        figures.update(state["eda_figures"])
    if isinstance(state.get("report_figures"), dict):
        figures.update(state["report_figures"])
    if session_scoped:
        figures_path = session_dir / "eda_figures.json"
        if figures_path.exists():
            session_figures = json.loads(figures_path.read_text(encoding="utf-8"))
            if isinstance(session_figures, dict):
                figures = {**session_figures, **figures}
        if not isinstance(state.get("report_figures"), dict) and state.get("results"):
            for chart_name, filename in (
                ("model_comparison", "training_chart.json"),
                ("feature_importance", "importance_chart.json"),
            ):
                chart_path = session_dir / filename
                if chart_path.exists():
                    figures[chart_name] = json.loads(chart_path.read_text(encoding="utf-8"))
            extra_charts_path = session_dir / "extra_charts.json"
            if extra_charts_path.exists():
                figures.update(json.loads(extra_charts_path.read_text(encoding="utf-8")))

    df = _load_raw(db, session_id)
    data_desc = describe(df)
    if not data_desc.get("loading_metadata"):
        session = get_session(db, session_id)
        stored_metadata = session.dataset_meta if session and isinstance(session.dataset_meta, dict) else {}
        if stored_metadata.get("loading_metadata"):
            data_desc["loading_metadata"] = stored_metadata["loading_metadata"]
    eda_summary = {"summary": {"readiness": {}}, "figures": figures}
    if isinstance(state.get("eda_summary"), dict):
        eda_summary["summary"] = state["eda_summary"]
        eda_scope = "training_run_snapshot"
    elif session_scoped:
        summary_path = session_dir / "eda_summary.json"
        if summary_path.exists():
            eda_summary["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
        eda_scope = "session_latest" if legacy_run_state else "session"
    else:
        eda_scope = "unavailable"
    if isinstance(state.get("dataset_profile"), dict):
        data_desc["profile"] = state["dataset_profile"]
    elif session_scoped:
        profile_path = session_dir / "dataset_profile.json"
        if profile_path.exists():
            data_desc["profile"] = json.loads(profile_path.read_text(encoding="utf-8"))

    if isinstance(state.get("operations"), list) and state["operations"]:
        operations = [item for item in state["operations"] if isinstance(item, dict)]
        operations_scope = "training_run_snapshot"
    elif run_id and not session_scoped:
        operations = [
            {"type": operation.op_type, "details": operation.details}
            for operation in list_operations(db, session_id)
            if isinstance(operation.details, dict)
            and str(operation.details.get("run_id")) == str(run_id)
        ]
        operations_scope = "training_run_tagged"
    else:
        seen_ops = set()
        operations = []
        for operation in list_operations(db, session_id):
            operation_key = f"{operation.op_type}_{json.dumps(operation.details, sort_keys=True)}"
            if operation_key not in seen_ops:
                seen_ops.add(operation_key)
                operations.append({"type": operation.op_type, "details": operation.details})
        operations_scope = "session_latest" if legacy_run_state else "session"

    training_payload = {
        "results": state.get("results", []),
        "best_model_name": state.get("best_model"),
        "best_score": state.get("best_score"),
        "metric": state.get("metric"),
        "metric_names": state.get("metric_names", []),
        "cv_selection_score": state.get("cv_selection_score", state.get("best_score")),
        "selection_metric": state.get("selection_metric", state.get("metric")),
        "evaluation": state.get("evaluation"),
        "final_test_metrics": state.get("final_test_metrics"),
        "preprocessing_operations": state.get("preprocessing_operations", []),
        "memory_summary": state.get("memory_summary", {}),
        "failures": state.get("training_failures", []),
        "tuning_params": state.get("tuning_params", {}),
        "loading_metadata": state.get("loading_metadata", {}),
        "feature_selection": state.get("feature_selection", {"enabled": False}),
        "feature_selection_config": state.get("feature_selection_config"),
        "feature_selection_execution": state.get("feature_selection_execution"),
        "feature_selection_shadow": state.get("feature_selection_shadow"),
        "training_controls": state.get("training_controls", {}),
        "preprocessing_config": state.get("preprocessing_config"),
    }

    storage_id = uuid.uuid4().hex
    report_result = core_execution_service.generate_and_register_report(
        db,
        session_id=session_id,
        run_id=run_id,
        report_mode=report_mode,
        storage_id=storage_id,
        user_id=user_id,
        report_inputs={
            "report_type": str(args.get("report_type", "machine_learning_analysis")),
            "language": str(args.get("language", "English")),
            "data": data_desc,
            "eda": eda_summary,
            "operations": operations,
            "scope_notes": {
                "operations": operations_scope,
                "eda": eda_scope,
                "registry": registry_scope,
            },
            "training": training_payload,
            # A run-scoped report never borrows a later run's session
            # target/task; session values are used only for session reports.
            "task_type": state.get("task_type")
            or (getattr(session, "task_type", None) if session_scoped else None)
            or "unknown",
            "target_column": state.get("target_column")
            or (getattr(session, "target_column", None) if session_scoped else None)
            or "",
            "experiment": experiment_info,
            "model_registry": registry_info,
            "expected_user_id": owner_id,
        },
        emit_events=emit_report_events,
        report_generator=generate_report_safely,
        artifact_creator=create_artifact,
        event_emitter=emit_event,
        session_getter=get_session,
        run_getter=get_run,
        report_dir=settings.REPORT_DIR,
        cancellation_check=_check_run_cancellation,
    )
    pdf_path = report_result.get("pdf_path")
    report_status = report_result.get("status")
    session = get_session(db, session_id)
    notebook_path = None
    notebook_artifact_id = None
    notebook_error = None
    if session:
        metadata = session.dataset_meta if isinstance(session.dataset_meta, dict) else {}
        dataset_filename = metadata.get("original_filename", session.name)
        dataset_filename = Path(str(dataset_filename or "")).name
        if not dataset_filename or dataset_filename in {".", ".."}:
            dataset_filename = Path(str(session.source_path or "")).name

        run_key = hashlib.sha256(
            (run_id or uuid.uuid4().hex).encode("utf-8")
        ).hexdigest()
        notebook_dir = session_dir / "training_runs" / run_key
        try:
            # The notebook reproduces this run from its recorded resolved
            # configuration. An unknown model or a missing recorded
            # preprocessing configuration is an explicit error, never a
            # silently substituted model or hardcoded preprocessing; the
            # report itself remains valid without a notebook.
            notebook_path = generate_notebook(
                session_id=session_id,
                dataset_filename=dataset_filename,
                target_column=state.get("target_column", ""),
                task_type=state.get("task_type", ""),
                best_model_name=state.get("best_model", ""),
                tuning_params=state.get("tuning_params"),
                feature_selection=state.get("feature_selection", {"enabled": False}),
                feature_selection_config=state.get("feature_selection_config"),
                feature_selection_execution=state.get("feature_selection_execution"),
                feature_selection_shadow=state.get("feature_selection_shadow"),
                preprocessing_config=state.get("preprocessing_config"),
                training_controls=state.get("training_controls"),
                evaluation=state.get("evaluation"),
                dataset_name=str(session.name or ""),
                output_dir=notebook_dir,
            )
        except ValueError as exc:
            notebook_error = str(exc)
            logger.warning(
                "Notebook generation unavailable for this run (session_id=%s): %s",
                session_id,
                notebook_error,
            )
            notebook_path = None
        if notebook_path is not None and not notebook_path.is_file():
            logger.warning("Generated notebook file is missing (session_id=%s)", session_id)
            notebook_path = None
            notebook_error = "The generated notebook file is missing."

        if notebook_path is not None:
            notebook_artifact = create_artifact(
                db,
                session_id=session_id,
                artifact_type="notebook",
                file_path=str(notebook_path),
                meta={"run_id": run_id},
            )
            notebook_artifact_id = (
                str(notebook_artifact.id)
                if getattr(notebook_artifact, "id", None) is not None
                else None
            )

    if (
        report_status in {"success", "html_only"}
        and report_result.get("artifact_registered") is True
    ):
        update_session(db, session_id, status="reported")
    # report_path/notebook_path stay for internal consumers only; the
    # provider boundary strips every *_path key (ML-2), and artifact
    # IDs/names are what the agent may reference.
    return {
        **report_result,
        "report_path": str(pdf_path) if pdf_path else None,
        "report_name": Path(str(pdf_path)).name if pdf_path else None,
        "notebook_path": str(notebook_path) if notebook_path else None,
        "notebook_artifact_id": notebook_artifact_id,
        "notebook_name": notebook_path.name if notebook_path else None,
        "notebook_error": notebook_error,
    }


def _tool_get_operations_log(session_id: str, args: dict, db: DBSession) -> dict:
    operations = list_operations(db, session_id)
    return {"count": len(operations), "operations": [{"type": o.op_type, "details": o.details, "status": o.status, "at": o.created_at.isoformat()} for o in operations]}


def _tool_set_target_column(session_id: str, args: dict, db: DBSession) -> dict:
    column = args.get("column")
    if column is None:
        raise ValueError("column is required.")
    df = _load_raw(db, session_id)
    validate_target_column(df, column)
    update_session(db, session_id, target_column=column)
    state = _load_state(session_id)
    state["target_column"] = column
    _save_state(session_id, state)
    return {"target_column": column, "note": "rerun the pipeline to apply."}


def _tool_propose_plan(
    session_id: str,
    args: dict,
    db: DBSession,
    run_id: str | None = None,
) -> dict:
    """Save the plan and return a message asking for approval (Phase 4)."""
    run = get_run(db, run_id) if run_id else get_latest_run_for_session(db, session_id)
    if not run:
        raise ValueError("No active run found for this session.")
    if str(run.session_id) != str(session_id):
        raise PermissionError("The analysis plan does not belong to this session.")
    df = _load_raw(db, session_id)
    target = validate_target_column(df, args.get("target_column"))
    task_type = args.get("task_type", "auto")
    if task_type not in {"classification", "regression", "auto"}:
        raise ValueError("A plan task type must be classification, regression, or auto.")
    if task_type == "auto":
        X, y, _ = prep_mod.prepare_xy_for_training(df, target)
        _, _, y_probe, _, _ = trainer_mod._task_inference_training_partition(X, y)
        task_type = trainer_mod._infer_task_type_from_training_data(
            y_probe,
            target_is_categorical=is_categorical_target_schema(df[target]),
            target_name=target,
        )
    elif task_type == "regression" and not pd.api.types.is_numeric_dtype(df[target].dtype):
        raise ValueError(
            "Regression requires a numeric target. Choose classification or select a numeric target."
        )

    feature_selection = trainer_mod.selector_config_dict(args.get("feature_selection"))
    preprocessing_config = prep_mod.normalize_preprocessing_config(
        args.get("preprocessing")
    )
    requested_models = args.get("model_selection")
    if requested_models is not None:
        trainer_mod.get_candidate_models(task_type, requested_models=requested_models)
    training_controls = {
        key: args.get(key)
        for key in (
            "model_selection", "cv_folds", "cv_scoring",
            "tuning_enabled", "tuning_trials",
            "split_strategy", "group_column", "time_column", "random_state",
        )
        if args.get(key) is not None
    }
    plan_data = {**args, "target_column": target, "task_type": task_type}
    if feature_selection is not None:
        plan_data["feature_selection"] = feature_selection
    if preprocessing_config:
        plan_data["preprocessing"] = preprocessing_config
    plan_data.update(training_controls)
    plan = create_plan(db, run_id=run.id, plan_json=plan_data, approval_status="pending")
    emit_event(
        db,
        run.id,
        "run.awaiting_approval",
        step="awaiting_approval",
        progress=int(run.progress_percent or 0),
        message="The analysis plan is waiting for user approval.",
        payload={"plan_id": plan.id},
    )
    return {
        "status": "awaiting_approval",
        "plan_id": plan.id,
        "target_column": target,
        "task_type": task_type,
        "feature_selection": feature_selection,
        "preprocessing": preprocessing_config,
        "training_controls": training_controls,
        "message": f"I have proposed a plan to predict '{target}' using {task_type}. Please approve it to continue."
    }


def _tool_load_from_kaggle(session_id: str, args: dict, db: DBSession) -> dict:
    """Download a Kaggle dataset as a new dataset version of the session.

    The download lands in a fresh directory (never reusing stale
    files), partial failures clean up and leave the previous dataset
    untouched, and target/task state resets for the new data
    (CR3-23).  The previous version remains in dataset version
    history.
    """
    kaggle_ref = args.get("kaggle_ref")
    if not kaggle_ref:
        raise ValueError("kaggle_ref is required.")

    from app.core.connectors.kaggle import KaggleConnector

    session = get_session(db, session_id)
    if not session:
        raise ValueError(f"Session '{session_id}' not found.")
    connector = KaggleConnector()
    if not connector.validate_reference(kaggle_ref):
        raise ValueError("Invalid Kaggle reference. Use 'owner/dataset-name'.")

    dest_dir = _session_dir(session_id) / f"kaggle_download-{uuid.uuid4().hex[:12]}"
    try:
        provenance = connector.download_to_staging(kaggle_ref, dest_dir)
        file_path = Path(provenance["file_path"])
        if file_path.stat().st_size > settings.MAX_STORAGE_BYTES_PER_USER:
            raise ValueError("The Kaggle dataset exceeds the storage quota.")
        df = load_from_path(file_path)
    except BaseException:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise
    raw_cache = _session_dir(session_id) / "raw.pkl"
    tmp_cache = raw_cache.with_name(f".raw-{uuid.uuid4().hex}.pkl")
    try:
        df.to_pickle(tmp_cache)
        publish_signed_artifact(
            tmp_cache, raw_cache, kind="dataset_cache",
            metadata={
                "session_id": str(session_id),
                "owner_id": str(session.user_id),
            },
        )
    finally:
        tmp_cache.unlink(missing_ok=True)
    dataset_metadata = dict(session.dataset_meta) if isinstance(session.dataset_meta, dict) else {}
    dataset_metadata.update(describe(df))
    dataset_metadata["original_filename"] = file_path.name
    dataset_metadata["kaggle_ref"] = kaggle_ref
    base_name = re.sub(r"\s*\(Kaggle:.*\)\s*$", "", session.name or "")
    update_session(
        db, session_id,
        source_type="kaggle",
        source_path=str(file_path),
        name=f"{base_name} (Kaggle: {kaggle_ref})",
        dataset_meta=dataset_metadata,
        target_column=None,
        task_type=None,
        status="created",
    )
    try:
        from app.services.dataset_version_service import ensure_current_version

        refreshed = get_session(db, session_id)
        if refreshed is not None:
            ensure_current_version(db, refreshed)
    except Exception:
        logger.warning("Dataset version snapshot after Kaggle load failed",
                       exc_info=True)
    try:
        create_dataset_source(
            db,
            session_id=session_id,
            provider=provenance["provider"],
            source_id=provenance["source_id"],
            license=provenance.get("license"),
        )
    except Exception as exc:
        logger.warning(f"Failed to save dataset source: {exc}")
    return {
        "status": "success",
        "message": f"Dataset '{kaggle_ref}' downloaded and cached ({len(df)} rows).",
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "loading_metadata": df.attrs.get("loading_metadata", {}),
        "target_reset": True,
    }


def _tool_rerun_pipeline(
    session_id: str,
    args: dict,
    db: DBSession,
    run_id: str | None = None,
    user_id: str | None = None,
    report_mode: str = "standard",
) -> dict:
    _check_run_cancellation(run_id)
    requested_task_type = args.get("task_type")
    if requested_task_type is not None and requested_task_type not in {
        "classification", "regression", "auto"
    }:
        raise ValueError(
            f"Unsupported task type '{requested_task_type}'. Choose classification, regression, or auto."
        )

    approved_plan = None
    plan_run = get_run(db, run_id) if run_id else get_latest_run_for_session(db, session_id)
    if plan_run is not None:
        from app.db.crud import get_latest_plan_for_run

        candidate_plan = get_latest_plan_for_run(db, plan_run.id)
        if candidate_plan is not None and candidate_plan.approval_status == "approved":
            approved_plan = candidate_plan.plan_json

    feature_selection_for_rerun = args.get("feature_selection")
    if feature_selection_for_rerun is None:
        feature_selection_for_rerun = (approved_plan or {}).get("feature_selection")

    preprocessing_for_rerun = args.get("preprocessing")
    if preprocessing_for_rerun is None:
        preprocessing_for_rerun = (approved_plan or {}).get("preprocessing")
    preprocessing_for_rerun = prep_mod.normalize_preprocessing_config(
        preprocessing_for_rerun
    )

    training_controls = {}
    for key in (
        "model_selection", "cv_folds", "cv_scoring",
        "tuning_enabled", "tuning_trials",
            "split_strategy", "group_column", "time_column", "random_state",
    ):
        if key in args:
            training_controls[key] = args[key]
        elif approved_plan and approved_plan.get(key) is not None:
            training_controls[key] = approved_plan[key]

    if args.get("target_column") is not None:
        target_override = args["target_column"]
    else:
        target_override = (approved_plan or {}).get("target_column")
    if target_override is not None:
        _tool_set_target_column(session_id, {"column": target_override}, db)

    session = get_session(db, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")

    target = session.target_column
    if not target:
        df = _load_raw(db, session_id)
        target_info = TabularWorkflow().detect_target_column(df)
        target = target_info["selected"]
        if not target:
            suggestions = [
                item.get("column")
                for item in target_info.get("candidates", [])
                if isinstance(item, dict) and item.get("column")
            ]
            return {
                "status": "needs_input",
                "error": target_info["message"],
                "error_type": "TargetSelectionRequired",
                "target_candidates": suggestions,
                "task_type": None,
            }
        _tool_set_target_column(session_id, {"column": target}, db)

    _check_run_cancellation(run_id)
    if run_id:
        emit_event(
            db,
            run_id,
            "profiling_started",
            step="profiling",
            progress=0,
            message="Dataset profiling started.",
        )
    eda_result = _tool_run_eda(session_id, {"target_column": target}, db)
    if "error" in eda_result:
        if run_id:
            emit_event(
                db,
                run_id,
                "profiling_failed",
                step="profiling",
                progress=0,
                message="Dataset profiling failed.",
            )
        return {"step": "eda", "error": eda_result["error"]}
    if run_id:
        emit_event(
            db,
            run_id,
            "profiling_completed",
            step="profiling",
            progress=0,
            message="Dataset profiling completed.",
        )
    _check_run_cancellation(run_id)
    if run_id:
        emit_event(
            db,
            run_id,
            "preprocessing_started",
            step="preprocessing",
            progress=0,
            message="Preprocessing started.",
        )
    prep_result = _tool_run_preprocessing(
        session_id,
        {"target_column": target, "preprocessing": preprocessing_for_rerun},
        db,
        run_id=run_id,
    )
    if "error" in prep_result:
        if run_id:
            emit_event(
                db,
                run_id,
                "preprocessing_failed",
                step="preprocessing",
                progress=0,
                message="Preprocessing failed.",
            )
        return {"step": "preprocessing", "error": prep_result["error"]}
    if run_id:
        emit_event(
            db,
            run_id,
            "preprocessing_completed",
            step="preprocessing",
            progress=0,
            message="Preprocessing completed.",
        )
    _check_run_cancellation(run_id)
    training_arguments = {
        "task_type": (
            requested_task_type
            if requested_task_type in {"classification", "regression"}
            else (approved_plan or {}).get("task_type", "auto")
        ),
    }
    if args.get("feature_selection_opt_out") is True:
        training_arguments["feature_selection_opt_out"] = True
    elif feature_selection_for_rerun is not None:
        training_arguments["feature_selection"] = feature_selection_for_rerun
    if preprocessing_for_rerun:
        training_arguments["preprocessing"] = preprocessing_for_rerun
    training_arguments.update(training_controls)
    train_result = _tool_train_models(
        session_id,
        training_arguments,
        db,
        run_id=run_id,
        user_id=user_id,
    )
    if train_result.get("status") == "cancelled":
        return train_result
    if "error" in train_result:
        return {"step": "training", "error": train_result["error"]}
    _check_run_cancellation(run_id)
    report_result = _tool_generate_report(
        session_id,
        {
            "report_type": args.get("report_type", "machine_learning_analysis"),
            "language": args.get("language", "English"),
            "report_mode": report_mode,
        },
        db,
        run_id=run_id,
        user_id=user_id,
        report_mode=report_mode,
    )
    state = _load_state(session_id)
    state["report_status"] = report_result.get("status", "failed")
    state["pdf_status"] = report_result.get("pdf_status", "not_run")
    _save_state(session_id, state)

    try:
        from app.db.models import User
        session = get_session(db, session_id)
        if session:
            user = db.get(User, session.user_id)
            if user and user.email:
                send_completion_email(email=user.email, session_id=session_id, best_model=str(train_result.get("best_model")))
    except Exception as exc:
        logger.error("Email notification failed: %s", exc)

    report_succeeded = report_result.get("status") == "success"
    return {
        "status": "success" if report_succeeded else "partial_success",
        "analysis_status": "success",
        "target": target,
        "task_type": train_result.get("task_type"),
        "best_model": train_result.get("best_model"),
        "report_path": report_result.get("report_path"),
        "report_status": report_result.get("status", "failed"),
        "pdf_status": report_result.get("pdf_status", "not_run"),
        "report": report_result,
        "notebook_path": report_result.get("notebook_path"),
        "notebook_artifact_id": report_result.get("notebook_artifact_id"),
        "notebook_name": report_result.get("notebook_name"),
    }


def _tool_recommend_feature_selection(
    session_id: str,
    args: dict,
    db: DBSession,
    *,
    run_id: str | None,
    user_id: str | None,
) -> dict:
    """Resolve an Advanced proposal using trusted run options only."""
    from app.schemas.feature_selection_recommendation import (
        FeatureSelectionRecommendationRequest,
    )
    from app.services.feature_selection_recommendation import create_persisted_recommendation

    if not run_id or not user_id:
        raise ValueError("Feature-selection recommendations require an Advanced Agent run.")
    run = get_run(db, run_id)
    session = get_session(db, session_id)
    if (
        run is None
        or session is None
        or str(run.session_id) != str(session_id)
        or (user_id is not None and str(run.requested_by) != str(user_id))
        or (user_id is not None and str(session.user_id) != str(user_id))
    ):
        raise PermissionError("The recommendation request is not available for this session.")
    run_config = run.config_json if isinstance(run.config_json, dict) else {}
    if run_config.get("mode") != "advanced":
        raise PermissionError("Melyron recommendations are available only in Advanced Mode.")
    analysis_options = run_config.get("analysis_options", {})
    if not isinstance(analysis_options, dict):
        raise ValueError("Advanced analysis options are invalid.")
    # Existing manual Feature Selection stays a separate training control.
    # It is intentionally excluded from the read-only recommendation context.
    option_payload = {
        key: value
        for key, value in analysis_options.items()
        if key
        not in {
            "feature_selection",
            "feature_selection_opt_out",
            "feature_selection_recommendation_id",
        }
    }
    if not option_payload.get("target_column") and session.target_column:
        option_payload["target_column"] = session.target_column
    recommendation_request = FeatureSelectionRecommendationRequest.model_validate(
        {
            "session_id": session_id,
            "selection_request": {"mode": "auto"},
            "options": option_payload,
        }
    )
    result = create_persisted_recommendation(
        db,
        owner_id=str(user_id),
        request=recommendation_request,
        frame=_load_raw(db, session_id),
        stored_target=session.target_column,
    )
    return result.model_dump(mode="json")


# ---------- image classification tools (Phase 10) ----------
# Same unified Agent, same dispatch.  Every helper re-checks modality
# and ownership; training is proposal-first with an explicit approval
# gate, and no tool uploads externally, registers, or deletes a model.
def _image_session(session_id: str, db: DBSession, user_id: str | None):
    from app.services.image_agent_service import require_image_session

    session = get_session(db, session_id)
    if session is None or (
        user_id is not None and str(session.user_id) != str(user_id)
    ):
        raise PermissionError("Session is not available to the authenticated user.")
    require_image_session(session)
    return session


def _owned_session(session_id: str, db: DBSession, user_id: str | None):
    """Owned session of either modality (shared versions/imports tools)."""
    session = get_session(db, session_id)
    if session is None or (
        user_id is not None and str(session.user_id) != str(user_id)
    ):
        raise PermissionError("Session is not available to the authenticated user.")
    return session


def _tool_inspect_image_dataset(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import inspect_image_dataset

    return inspect_image_dataset(_image_session(session_id, db, user_id))


def _tool_recommend_image_config(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import recommend_image_config

    session = _image_session(session_id, db, user_id)
    return recommend_image_config(session, args.get("preference", "balanced"))


def _tool_propose_image_training_plan(
    session_id, args, db, *, run_id=None, user_id=None
):
    from app.services.image_agent_service import PLAN_KIND, build_plan_config

    session = _image_session(session_id, db, user_id)
    run = get_run(db, run_id) if run_id else get_latest_run_for_session(db, session_id)
    if run is None or str(run.session_id) != str(session_id):
        raise ValueError("No active run found for this session.")
    if user_id is not None and str(run.requested_by) != str(user_id):
        raise PermissionError("The analysis plan does not belong to this user.")
    config = build_plan_config(session, args)
    plan = create_plan(
        db,
        run_id=run.id,
        plan_json={
            "kind": PLAN_KIND,
            "task_type": "image_classification",
            "modality": "image",
            "image_config": config.model_dump(mode="json"),
            "requires_explicit_approval": True,
        },
        approval_status="pending",
    )
    emit_event(
        db,
        run.id,
        "run.awaiting_approval",
        step="awaiting_approval",
        progress=int(run.progress_percent or 0),
        message="The image training plan is waiting for user approval.",
        payload={"plan_id": plan.id, "kind": PLAN_KIND},
    )
    return {
        "status": "awaiting_approval",
        "plan_id": plan.id,
        "modality": "image",
        "architecture": config.architecture,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "image_size": config.preprocessing.image_size,
        "class_names": list(config.class_names),
        "message": (
            f"I prepared an image training plan ({config.architecture}, "
            f"{config.epochs} epochs, {len(config.class_names)} classes). "
            "Training will not start until you explicitly approve this plan."
        ),
    }


def _tool_start_image_training(session_id, args, db, *, run_id=None, user_id=None):
    from app.services.image_agent_service import start_approved_image_training

    session = _image_session(session_id, db, user_id)
    return start_approved_image_training(
        db,
        session=session,
        user_id=str(user_id or session.user_id),
        agent_run_id=run_id,
    )


def _tool_get_image_training_status(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import image_training_status

    return image_training_status(db, _image_session(session_id, db, user_id))


def _tool_explain_image_results(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import explain_image_results

    return explain_image_results(db, _image_session(session_id, db, user_id))


def _tool_list_image_models(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import list_registered_image_models

    session = _image_session(session_id, db, user_id)
    return list_registered_image_models(
        db, session, str(user_id or session.user_id)
    )


def _tool_image_prediction_help(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import image_prediction_guidance

    session = _image_session(session_id, db, user_id)
    return image_prediction_guidance(db, session, str(user_id or session.user_id))


def _tool_profile_image_dataset(session_id, args, db, *, user_id=None):
    from app.services.image_profile_service import image_profile

    return image_profile(_image_session(session_id, db, user_id))


def _tool_recommend_image_automl(session_id, args, db, *, user_id=None):
    from app.services.image_automl_service import recommend_candidates

    session = _image_session(session_id, db, user_id)
    return recommend_candidates(
        session,
        max_candidates=int(args.get("max_candidates") or 6),
        epochs=int(args.get("epochs") or 8),
    )


def _tool_compare_image_runs(session_id, args, db, *, user_id=None):
    from app.services.image_automl_service import compare_runs

    session = _image_session(session_id, db, user_id)
    return compare_runs(
        db, user_id=str(user_id or session.user_id), session_id=str(session.id)
    )


def _tool_inspect_dataset_versions(session_id, args, db, *, user_id=None):
    from app.services.dataset_version_service import ensure_current_version, list_versions, version_payload
    session = _owned_session(session_id, db, user_id)
    ensure_current_version(db, session)
    db.commit()
    return {"versions": [version_payload(v) for v in list_versions(
        db, session_id=str(session.id), user_id=str(user_id or session.user_id))]}


def _tool_get_dataset_import_status(session_id, args, db, *, user_id=None):
    from sqlalchemy import select
    from app.db.models import DatasetImportJob
    from app.services.dataset_import_service import job_payload
    session = _owned_session(session_id, db, user_id)
    rows = db.scalars(select(DatasetImportJob).where(
        DatasetImportJob.user_id == str(user_id or session.user_id)
    ).order_by(DatasetImportJob.created_at.desc()).limit(20)).all()
    return {"import_jobs": [job_payload(row) for row in rows]}


def _tool_analyze_image_errors(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import latest_image_run
    from app.services.image_error_analysis import get_run_error_analysis
    session = _image_session(session_id, db, user_id)
    run = latest_image_run(db, str(session.id))
    if run is None:
        return {"available": False, "reason": "No image run exists yet."}
    try:
        return get_run_error_analysis(
            db, user_id=str(user_id or session.user_id), run_id=str(run.id), limit=20)
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _tool_image_resume_guidance(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import latest_image_run
    from app.services.image_run_service import resume_checkpoint_path_for
    session = _image_session(session_id, db, user_id)
    run = latest_image_run(db, str(session.id))
    if run is None:
        return {"resumable": False, "reason": "No image run exists yet."}
    available = resume_checkpoint_path_for(str(run.id)).is_file()
    return {"run_id": str(run.id), "status": run.status,
            "resumable": bool(available and run.status in {"failed", "cancelled", "partially_completed"}),
            "requires_explicit_user_approval": True,
            "note": "Resume starts training and is never started from chat without explicit approval."}


def _tool_image_export_readiness(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import list_registered_image_models
    from app.services.image_onnx_service import deployment_readiness
    session = _image_session(session_id, db, user_id)
    models = list_registered_image_models(db, session, str(user_id or session.user_id))
    items = models.get("models") or models.get("items") or []
    if not items:
        return {"available": False, "reason": "No registered image model exists yet."}
    model_id = items[0].get("id") or items[0].get("model_version_id")
    return deployment_readiness(db, user_id=str(user_id or session.user_id), model_version_id=str(model_id))


def _tool_generate_image_notebook(session_id, args, db, *, user_id=None):
    from app.services.image_agent_service import generate_image_notebook_info

    return generate_image_notebook_info(db, _image_session(session_id, db, user_id))


_IMAGE_TOOLS = frozenset({
    "inspect_image_dataset", "recommend_image_config",
    "propose_image_training_plan", "start_image_training",
    "get_image_training_status", "explain_image_results",
    "list_image_models", "image_prediction_help", "generate_image_notebook",
    "profile_image_dataset", "recommend_image_automl", "compare_image_runs",
    "analyze_image_errors", "image_resume_guidance", "image_export_readiness",
})

# Shared tabular+image read-only tools; dispatched with ownership like
# the image tools, but never gated on image modality.
_SHARED_TOOLS = frozenset({
    "inspect_dataset_versions", "get_dataset_import_status",
})


# ---------- dispatcher ----------
_DISPATCH = {
    "get_session_status": _tool_get_session_status,
    "inspect_dataset": _tool_inspect_dataset,
    "run_eda": _tool_run_eda,
    "run_preprocessing": _tool_run_preprocessing,
    "train_models": _tool_train_models,
    "recommend_feature_selection": _tool_recommend_feature_selection,
    "run_clustering": _tool_run_clustering,
    "run_anomaly_detection": _tool_run_anomaly_detection,
    "run_dimensionality_reduction": _tool_run_dimensionality_reduction,
    "propose_dimensionality_reduction_plan": _tool_propose_dimensionality_reduction_plan,
    "propose_composition_plan": _tool_propose_composition_plan,
    "run_composition": _tool_run_composition,
    "generate_report": _tool_generate_report,
    "get_operations_log": _tool_get_operations_log,
    "set_target_column": _tool_set_target_column,
    "rerun_pipeline": _tool_rerun_pipeline,
    "propose_plan": _tool_propose_plan,
    "load_from_kaggle": _tool_load_from_kaggle,
    "inspect_image_dataset": _tool_inspect_image_dataset,
    "recommend_image_config": _tool_recommend_image_config,
    "propose_image_training_plan": _tool_propose_image_training_plan,
    "start_image_training": _tool_start_image_training,
    "get_image_training_status": _tool_get_image_training_status,
    "explain_image_results": _tool_explain_image_results,
    "list_image_models": _tool_list_image_models,
    "image_prediction_help": _tool_image_prediction_help,
    "generate_image_notebook": _tool_generate_image_notebook,
    "profile_image_dataset": _tool_profile_image_dataset,
    "recommend_image_automl": _tool_recommend_image_automl,
    "compare_image_runs": _tool_compare_image_runs,
    "inspect_dataset_versions": _tool_inspect_dataset_versions,
    "get_dataset_import_status": _tool_get_dataset_import_status,
    "analyze_image_errors": _tool_analyze_image_errors,
    "image_resume_guidance": _tool_image_resume_guidance,
    "image_export_readiness": _tool_image_export_readiness,
}


def execute_tool(
    session_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    db: DBSession,
    run_id: str | None = None,
    user_id: str | None = None,
    report_mode: str = "standard",
) -> dict[str, Any]:
    try:
        arguments = validate_tool_arguments(tool_name, arguments)
        function = _DISPATCH.get(tool_name)
        if function is None:
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"Unknown tool '{tool_name}'.",
                "error_type": "UnknownToolError",
            }
        if user_id is not None:
            session = get_session(db, session_id)
            if session is None or str(session.user_id) != str(user_id):
                raise PermissionError("Session not found for the authenticated user.")
            if run_id is not None:
                run = get_run(db, run_id)
                if (
                    run is None
                    or str(run.session_id) != str(session_id)
                    or str(run.requested_by) != str(user_id)
                ):
                    raise PermissionError("AnalysisRun not found for the authenticated session.")
        _session_row = get_session(db, session_id)
        if (
            _session_row is not None
            and (getattr(_session_row, "modality", "tabular") or "tabular") == "image"
            and tool_name in {
                "inspect_dataset", "run_eda", "run_preprocessing",
                "train_models", "recommend_feature_selection",
                "run_clustering", "run_anomaly_detection",
                "run_dimensionality_reduction",
                "propose_dimensionality_reduction_plan",
                "propose_composition_plan", "run_composition",
                "set_target_column", "rerun_pipeline", "propose_plan",
                "load_from_kaggle",
            }
        ):
            raise ValueError(
                "This is an image classification dataset; tabular tools "
                "do not apply. Use the image tools instead."
            )
        if tool_name in _IMAGE_TOOLS or tool_name in _SHARED_TOOLS:
            if tool_name in {"propose_image_training_plan", "start_image_training"}:
                result = function(
                    session_id, arguments, db, run_id=run_id, user_id=user_id,
                )
            else:
                result = function(session_id, arguments, db, user_id=user_id)
        elif tool_name in {"train_models", "recommend_feature_selection", "run_clustering", "run_anomaly_detection", "run_dimensionality_reduction", "propose_dimensionality_reduction_plan", "propose_composition_plan", "run_composition", "rerun_pipeline", "propose_plan", "generate_report", "run_preprocessing"}:
            if tool_name == "train_models":
                arguments = dict(arguments)
            if tool_name == "generate_report":
                result = function(
                    session_id, arguments, db, run_id=run_id, user_id=user_id,
                    report_mode=report_mode,
                )
            elif tool_name == "rerun_pipeline":
                result = function(
                    session_id, arguments, db, run_id=run_id, user_id=user_id,
                    report_mode=report_mode,
                )
            elif tool_name == "recommend_feature_selection":
                result = function(
                    session_id, arguments, db, run_id=run_id, user_id=user_id,
                )
            elif tool_name == "run_clustering":
                result = function(
                    session_id, arguments, db, run_id=run_id, user_id=user_id,
                )
            elif tool_name in {"run_anomaly_detection", "run_dimensionality_reduction", "propose_dimensionality_reduction_plan", "propose_composition_plan", "run_composition"}:
                result = function(
                    session_id, arguments, db, run_id=run_id, user_id=user_id,
                )
            else:
                result = function(session_id, arguments, db, run_id=run_id)
        else:
            result = function(session_id, arguments, db)
        if not isinstance(result, dict):
            raise TypeError(f"Tool returned {type(result).__name__}; expected a dictionary.")
        if result.get("error"):
            return {"ok": False, "tool": tool_name, "error": str(result["error"]), "error_type": result.get("error_type", "ToolError"), **{k: v for k, v in result.items() if k != "error"}}
        return {"ok": True, "tool": tool_name, **result}
    except Exception as exc:
        logger.exception("Tool '%s' failed", tool_name)
        if isinstance(exc, PermissionError):
            message = "This session or analysis run is not available to the authenticated user."
        elif isinstance(exc, FileNotFoundError):
            message = "The dataset file for this session is unavailable. Reopen the session or upload the dataset again."
        elif isinstance(exc, MemoryError):
            message = "The operation exceeded available memory. Reduce the dataset size or use the configured sampling limits."
        elif isinstance(exc, TimeoutError):
            message = "The operation timed out. Check its recorded status before requesting another run."
        elif isinstance(exc, ToolValidationError):
            message = str(exc)
        elif isinstance(exc, (ValueError, TypeError)):
            message = str(exc)
        elif isinstance(exc, ModelRegistryPersistenceError):
            message = str(exc)
        elif isinstance(exc, ProviderRuntimeError):
            message = str(exc)
        else:
            message = "The backend operation failed unexpectedly. Check the run status and server logs."
        return {
            "ok": False,
            "tool": tool_name,
            "error": message,
            "error_type": type(exc).__name__,
        }
