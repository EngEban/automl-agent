"""
Executes tool calls from the agent by running the core pipeline steps.
All results are JSON-serialisable dicts.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core import preprocessing as prep_mod
from app.core import trainer as trainer_mod
from app.core.code_generator import generate_notebook
from app.core.data_loader import describe, load_from_path, load_from_url
from app.core.data_profiler import profile_dataset
from app.core.memory import estimate_dataframe_memory
from app.core.model_feature_schema import make_stored_feature_schema
from app.core.model_selector import (
    auto_detect_target,
    is_categorical_target_schema,
    validate_target_column,
)
from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
from app.agents.pipeline_agent.tools import ToolValidationError, validate_tool_arguments
from app.services import core_execution_service
from app.services.core_execution_service import (
    CoreExecutionContext,
    ModelRegistryPersistenceError,
    OperationCancelled,
)
from app.services.standard_report_service import generate_report_safely
from app.db.crud import (
    create_artifact, create_operation, get_run, get_session, list_artifacts, list_operations,
    update_session, create_experiment, create_model_version, create_plan,
    get_latest_run_for_session, list_model_versions, create_dataset_source,
    next_model_version,
)
from app.db.session import SessionLocal
from app.services.notification_service import send_completion_email
from app.services.report_training_state import load_report_training_state, save_report_training_state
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
def _session_dir(session_id: str) -> Path:
    path = SESSIONS_DIR / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _state_path(session_id: str) -> Path:
    return _session_dir(session_id) / "pipeline_state.json"


def _load_state(session_id: str) -> dict[str, Any]:
    path = _state_path(session_id)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(session_id: str, state: dict[str, Any]) -> None:
    _state_path(session_id).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_raw(db: DBSession, session_id: str) -> pd.DataFrame:
    session = get_session(db, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")
    cache = _session_dir(session_id) / "raw.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    df = load_from_url(session.source_path) if session.source_type == "url" else load_from_path(session.source_path)
    df.to_pickle(cache)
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

    # Handle explicit opt-in for sample rows (privacy)
    if args.get("include_sample_rows"):
        result["sample_rows"] = df.head(5).to_dict(orient="records")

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
        cleaned_data.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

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
    y.to_frame(name="__target__").to_pickle(session_dir / "target.pkl")
    # Keep only the schema blueprint here. The model trainer creates fresh
    # copies and fits them inside each CV fold and the final training split.
    joblib.dump(preprocessor, session_dir / "preprocessor.pkl")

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
    create_artifact(
        db,
        session_id=session_id,
        artifact_type="cleaned_data",
        file_path=str(cleaned_path),
        meta=artifact_meta,
    )
    update_session(db, session_id, target_column=target, task_type=None, status="preprocessed")
    return {
        "operations": all_ops,
        "preprocessing_config": preprocessing_config,
        "task_type": None,
        "task_type_status": "pending_training_inference",
        "cleaned_data_path": str(cleaned_path),
    }


def _tool_train_models(
    session_id: str,
    args: dict,
    db: DBSession,
    run_id: str | None = None,
    user_id: str | None = None,
) -> dict:
    """Adapt the Agent tool call to the provider-free Core service."""
    context = CoreExecutionContext(
        dataset_loader=_load_raw,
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
    return core_execution_service.execute_training(
        session_id, args, db, run_id=run_id, user_id=user_id, context=context
    )

def _tool_generate_report(
    session_id: str,
    args: dict,
    db: DBSession,
    run_id: str | None = None,
    user_id: str | None = None,
    report_mode: str = "standard",
    allow_eda_only: bool = False,
) -> dict:
    _check_run_cancellation(run_id)
    if report_mode not in {"standard", "ai"}:
        raise ValueError("A report mode must be standard or ai.")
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
    session_dir = _session_dir(session_id)
    state = {} if allow_eda_only else _load_state(session_id)
    if run_id:
        run_state = load_report_training_state(session_id, run_id)
        if run_state is not None:
            state = run_state
        elif state.get("run_id") == run_id and state.get("results"):
            pass
        elif not state.get("run_id") and state.get("results"):
            latest_run = get_latest_run_for_session(db, session_id)
            if latest_run is None or str(latest_run.id) != str(run_id):
                state = {}
        else:
            state = {}
        if not state.get("results") and report_mode == "ai":
            raise ReportPrerequisiteError(
                "Saved training results for this run are unavailable. Run analysis again before generating this report."
            )
    elif report_mode == "ai" and not state.get("results"):
        raise ReportPrerequisiteError(
            "AI-Enhanced Reports require completed model training results."
        )

    figures = {}
    figures_path = session_dir / "eda_figures.json"
    if figures_path.exists():
        figures = json.loads(figures_path.read_text(encoding="utf-8"))
    if isinstance(state.get("report_figures"), dict):
        figures.update(state["report_figures"])
    elif state.get("results"):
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
    summary_path = session_dir / "eda_summary.json"
    if summary_path.exists():
        eda_summary["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    profile_path = session_dir / "dataset_profile.json"
    if profile_path.exists():
        data_desc["profile"] = json.loads(profile_path.read_text(encoding="utf-8"))

    seen_ops = set()
    operations = []
    for operation in list_operations(db, session_id):
        operation_key = f"{operation.op_type}_{json.dumps(operation.details, sort_keys=True)}"
        if operation_key not in seen_ops:
            seen_ops.add(operation_key)
            operations.append({"type": operation.op_type, "details": operation.details})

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
        "training_controls": state.get("training_controls", {}),
        "preprocessing_config": state.get("preprocessing_config", {}),
    }

    experiment_info = {}
    registry_info = {}
    try:
        registered_versions = list_model_versions(db, session_id)
        if registered_versions:
            version = registered_versions[0]
            experiment = getattr(version, "experiment", None)
            experiment_info = {
                "id": getattr(experiment, "id", None),
                "name": getattr(experiment, "name", None),
            }
            registry_info = {
                "version_id": getattr(version, "id", None),
                "model_name": getattr(version, "model_name", None),
                "lifecycle_status": getattr(version, "lifecycle_status", None),
            }
    except Exception as exc:
        logger.warning("Optional Model Registry report facts unavailable (error_type=%s)", type(exc).__name__)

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
            "training": training_payload,
            "task_type": state.get("task_type") or getattr(session, "task_type", None) or "unknown",
            "target_column": state.get("target_column") or getattr(session, "target_column", None) or "",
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
    html_path = report_result.get("html_path")
    report_status = report_result.get("status")
    session = get_session(db, session_id)
    notebook_path = None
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
        notebook_path = generate_notebook(
            session_id=session_id,
            dataset_filename=dataset_filename,
            target_column=state.get("target_column", ""),
            task_type=state.get("task_type", "classification"),
            best_model_name=state.get("best_model", ""),
            tuning_params=state.get("tuning_params"),
            feature_selection=state.get("feature_selection", {"enabled": False}),
            dataset_name=str(session.name or ""),
            output_dir=notebook_dir,
        )
        if not notebook_path.is_file():
            logger.warning("Generated notebook file is missing (session_id=%s)", session_id)
            notebook_path = None

        if notebook_path is not None:
            create_artifact(
                db,
                session_id=session_id,
                artifact_type="notebook",
                file_path=str(notebook_path),
                meta={"run_id": run_id},
            )

    if (
        report_status in {"success", "html_only"}
        and report_result.get("artifact_registered") is True
    ):
        update_session(db, session_id, status="reported")
    return {
        **report_result,
        "report_path": str(pdf_path) if pdf_path else None,
        "notebook_path": str(notebook_path) if notebook_path else None,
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
    """Download a dataset from Kaggle into the current session (Phase 5)."""
    kaggle_ref = args.get("kaggle_ref")
    if not kaggle_ref:
        raise ValueError("kaggle_ref is required.")
    
    from app.core.connectors.kaggle import KaggleConnector
    
    session = get_session(db, session_id)
    if not session:
        raise ValueError(f"Session '{session_id}' not found.")
    
    # Download into session folder
    dest_dir = _session_dir(session_id) / "kaggle_download"
    connector = KaggleConnector()
    if not connector.validate_reference(kaggle_ref):
        raise ValueError("Invalid Kaggle reference. Use 'owner/dataset-name'.")
    
    provenance = connector.download_to_staging(kaggle_ref, dest_dir)
    file_path = Path(provenance["file_path"])
    
    # Re-cache raw dataset for this session
    df = load_from_path(file_path)
    df.to_pickle(_session_dir(session_id) / "raw.pkl")
    dataset_metadata = dict(session.dataset_meta) if isinstance(session.dataset_meta, dict) else {}
    dataset_metadata.update(describe(df))
    dataset_metadata["original_filename"] = file_path.name
    
    # Update session to reflect new source
    update_session(
        db, session_id, 
        source_type="kaggle",
        source_path=str(file_path),
        name=f"{session.name} (Kaggle: {kaggle_ref})",
        dataset_meta=dataset_metadata,
    )
    
    # Save provenance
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
    if feature_selection_for_rerun is not None:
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
    if "error" in train_result: return {"step": "training", "error": train_result["error"]}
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
    }


# ---------- dispatcher ----------
_DISPATCH = {
    "get_session_status": _tool_get_session_status,
    "inspect_dataset": _tool_inspect_dataset,
    "run_eda": _tool_run_eda,
    "run_preprocessing": _tool_run_preprocessing,
    "train_models": _tool_train_models,
    "generate_report": _tool_generate_report,
    "get_operations_log": _tool_get_operations_log,
    "set_target_column": _tool_set_target_column,
    "rerun_pipeline": _tool_rerun_pipeline,
    "propose_plan": _tool_propose_plan,
    "load_from_kaggle": _tool_load_from_kaggle,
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
        if tool_name in {"train_models", "rerun_pipeline", "propose_plan", "generate_report", "run_preprocessing"}:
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
