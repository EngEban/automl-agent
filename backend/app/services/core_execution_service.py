"""Provider-free application services for deterministic tabular execution.

Pipeline Agent tools adapt validated requests into this module. Backend callers
can invoke the same operations directly; this module has no Agent, provider, or
chat-session dependency. The legacy analysis worker shares only deterministic
training/evaluation and standard report generation because its task-ID artifact
and retry lifecycle differ from Agent Model Registry persistence.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import joblib
import pandas as pd
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.artifact_manifest import build_training_manifest
from app.core import preprocessing as prep_mod
from app.core import trainer as trainer_mod
from app.core.data_loader import load_from_path, load_from_url
from app.core.data_profiler import profile_dataset
from app.core.memory import estimate_dataframe_memory
from app.core.model_feature_schema import make_stored_feature_schema
from app.core.model_selector import is_categorical_target_schema
from app.db.crud import (
    create_artifact,
    create_experiment,
    create_model_version,
    create_operation,
    get_run,
    get_session,
    next_model_version,
    update_session,
)
from app.db.session import SessionLocal
from app.schemas.execution_configuration import (
    ExecutionConfiguration,
    ExecutionNeedsInput,
    ExecutionOptions,
)
from app.schemas.reports import ReportMode
from app.services.execution_configuration import (
    adapt_tool_arguments,
    options_from_execution_configuration,
    validate_execution_configuration,
)
from app.services import standard_report_service
from app.services.report_training_state import save_report_training_state
from app.services.run_service import emit_event, is_cancellation_requested
from app.services.execution_provenance import record_effective_configuration
from app.workflows.tabular_workflow import TabularWorkflow

logger = logging.getLogger(__name__)
SESSIONS_DIR = settings.STORAGE_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


class OperationCancelled(RuntimeError):
    """A cancellation request was observed at a safe execution checkpoint."""


class ModelRegistryPersistenceError(RuntimeError):
    """Raised when a trained model cannot be registered atomically."""


@dataclass(frozen=True)
class CoreExecutionContext:
    """Optional application ports for callers with existing storage/test seams.

    Direct callers can omit this object. The Agent adapter supplies its existing
    dataset/state/event helpers so their established tool behavior stays stable.
    """

    dataset_loader: Callable[[DBSession, str], pd.DataFrame] | None = None
    session_dir: Path | Callable[[str], Path] | None = None
    load_state: Callable[[str], dict[str, Any]] | None = None
    save_state: Callable[[str, dict[str, Any]], None] | None = None
    get_session: Callable[[DBSession, str], Any] | None = None
    get_run: Callable[[DBSession, str], Any] | None = None
    require_training_run: Callable[..., Any] | None = None
    check_cancellation: Callable[[str | None], None] | None = None
    cancellation_requested: Callable[[str | None], bool] | None = None
    emit_event: Callable[..., Any] | None = None
    session_factory: Callable[[], DBSession] | None = None
    workflow_factory: Callable[[], TabularWorkflow] | None = None
    update_session: Callable[..., Any] | None = None
    create_operation: Callable[..., Any] | None = None
    create_experiment: Callable[..., Any] | None = None
    create_model_version: Callable[..., Any] | None = None
    next_model_version: Callable[..., int] | None = None
    training_function: Callable[..., dict[str, Any]] | None = None


def _port(context: CoreExecutionContext, name: str, default: Any) -> Any:
    value = getattr(context, name)
    return value if value is not None else default


def _session_dir(session_id: str) -> Path:
    path = SESSIONS_DIR / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _context_session_dir(context: CoreExecutionContext, session_id: str) -> Path:
    value = context.session_dir
    if callable(value):
        path = Path(value(session_id))
    elif value is not None:
        path = Path(value)
    else:
        return _session_dir(session_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_state(session_id: str) -> dict[str, Any]:
    path = _session_dir(session_id) / "pipeline_state.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(session_id: str, state: dict[str, Any]) -> None:
    path = _session_dir(session_id) / "pipeline_state.json"
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def load_dataset(db: DBSession, session_id: str) -> pd.DataFrame:
    """Load a session's cached source or use the existing Core data loaders."""
    session = get_session(db, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")
    cache = _session_dir(session_id) / "raw.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    frame = (
        load_from_url(session.source_path)
        if session.source_type == "url"
        else load_from_path(session.source_path)
    )
    frame.to_pickle(cache)
    return frame


def _check_run_cancellation(run_id: str | None) -> None:
    if is_cancellation_requested(run_id):
        raise OperationCancelled("Cancellation was requested before the next stage.")


def require_training_run(
    db: DBSession,
    session_id: str,
    run_id: str | None,
    user_id: str | None = None,
    *,
    get_session_fn: Callable[[DBSession, str], Any] = get_session,
    get_run_fn: Callable[[DBSession, str], Any] = get_run,
) -> Any:
    """Validate the explicit session, owner, and AnalysisRun context."""
    session = get_session_fn(db, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")
    if user_id is not None and str(session.user_id) != str(user_id):
        raise PermissionError("The dataset session does not belong to the authenticated user.")
    if not run_id:
        raise ValueError(
            "Training requires an explicit AnalysisRun context; no experiment was registered."
        )
    run = get_run_fn(db, run_id)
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
    if str(run.requested_by) != str(session.user_id):
        raise PermissionError("The AnalysisRun owner does not match its dataset session.")
    return run


def run_training_evaluation(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor: Any,
    task_type: str | None,
    *,
    target_is_categorical: bool | None,
    target_name: str | None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
    trainer_options: Mapping[str, Any] | None = None,
    trainer: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the existing deterministic trainer with shared execution controls.

    Agent and legacy callers keep their own persistence and lifecycle rules while
    using this one Core training/evaluation boundary.
    """
    options = dict(trainer_options or {})
    options["target_is_categorical"] = target_is_categorical
    options["target_name"] = target_name
    if cancel_check is not None:
        options["cancel_check"] = cancel_check
    if progress_callback is not None:
        options["progress_callback"] = progress_callback
    training_callable = trainer or trainer_mod.train_and_evaluate
    return training_callable(X, y, preprocessor, task_type, **options)


def execute_training(
    session_id: str,
    arguments: Mapping[str, Any],
    db: DBSession,
    *,
    run_id: str | None,
    user_id: str | None = None,
    context: CoreExecutionContext | None = None,
) -> dict[str, Any]:
    """Compatibility adapter for the existing Agent tool argument mapping."""
    return _execute_training(
        session_id,
        adapt_tool_arguments(arguments),
        db,
        run_id=run_id,
        user_id=user_id,
        context=context,
        provenance_origin="agent",
    )


def execute_training_configuration(
    configuration: ExecutionConfiguration,
    db: DBSession,
    *,
    run_id: str | None,
    user_id: str | None = None,
    context: CoreExecutionContext | None = None,
) -> dict[str, Any]:
    """Execute an already-built canonical configuration after data revalidation."""
    if not isinstance(configuration, ExecutionConfiguration):
        raise TypeError("configuration must be an ExecutionConfiguration.")
    return _execute_training(
        configuration.session_id,
        configuration,
        db,
        run_id=run_id,
        user_id=user_id,
        context=context,
        provenance_origin=None,
    )


def _execute_training(
    session_id: str,
    source_options: ExecutionOptions | ExecutionConfiguration,
    db: DBSession,
    *,
    run_id: str | None,
    user_id: str | None = None,
    context: CoreExecutionContext | None = None,
    provenance_origin: str | None = None,
) -> dict[str, Any]:
    """Execute deterministic training/evaluation and register its run outputs.

    The Agent mapping adapter and the canonical entry point both cross this
    typed boundary before the shared execution work begins. It persists model
    artifacts and Experiment/ModelVersion rows but leaves terminal run
    transitions to the caller's Agent or task lifecycle.
    """
    context = context or CoreExecutionContext()
    provided_configuration = (
        source_options if isinstance(source_options, ExecutionConfiguration) else None
    )
    options = (
        options_from_execution_configuration(source_options)
        if provided_configuration is not None
        else source_options
    )
    get_session_fn = _port(context, "get_session", get_session)
    get_run_fn = _port(context, "get_run", get_run)
    session = get_session_fn(db, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")
    run_validator = context.require_training_run
    if run_validator is not None:
        run = run_validator(db, session_id, run_id, user_id)
    else:
        run = require_training_run(
            db,
            session_id,
            run_id,
            user_id,
            get_session_fn=get_session_fn,
            get_run_fn=get_run_fn,
        )
    check_cancellation = _port(context, "check_cancellation", _check_run_cancellation)
    check_cancellation(run_id)

    session_dir = _context_session_dir(context, session_id)
    dataset_loader = _port(context, "dataset_loader", load_dataset)
    df = dataset_loader(db, session_id)
    workflow = _port(context, "workflow_factory", TabularWorkflow)()
    configuration = validate_execution_configuration(
        session_id,
        options,
        df,
        stored_target=session.target_column,
        workflow=workflow,
        report_mode=(
            provided_configuration.report_mode
            if provided_configuration is not None
            else None
        ),
    )
    if isinstance(configuration, ExecutionNeedsInput):
        return configuration.model_dump(mode="json")
    if (
        provided_configuration is not None
        and configuration != provided_configuration
    ):
        raise ValueError(
            "Execution configuration no longer matches the selected Dataset. "
            "Revalidate the configuration before training."
        )

    execution_provenance_id = None
    if run_id is not None:
        execution_provenance_id = record_effective_configuration(
            db,
            run=run,
            configuration=configuration,
            origin_if_missing=provenance_origin,
        )

    feature_selection_config = trainer_mod.selector_config_dict(
        configuration.feature_selection
    )
    preprocessing_config = prep_mod.normalize_preprocessing_config(
        configuration.preprocessing
    )
    training_controls = {
        key: getattr(configuration, key)
        for key in (
            "model_selection",
            "cv_folds",
            "cv_scoring",
            "tuning_enabled",
            "tuning_trials",
        )
        if getattr(configuration, key) is not None
    }
    target = configuration.target_column
    if target != session.target_column:
        update_session_fn = _port(context, "update_session", update_session)
        update_session_fn(db, session_id, target_column=target)

    prepared = workflow.prepare_training_data(df, target, preprocessing_config)
    X = prepared.X
    y = prepared.y
    preprocessor = prepared.preprocessor
    preprocessing_config = prepared.preprocessing_config
    load_state_fn = _port(context, "load_state", _load_state)
    save_state_fn = _port(context, "save_state", _save_state)
    state = load_state_fn(session_id)
    task_type = (
        "auto"
        if configuration.task_type_source == "inferred"
        else configuration.task_type
    )
    target_is_categorical = is_categorical_target_schema(df[target])
    check_cancellation(run_id)

    event_emitter = _port(context, "emit_event", emit_event)
    if run_id:
        event_emitter(
            db,
            run_id,
            "training.started",
            step="training",
            progress=0,
            message="Candidate model evaluation started.",
        )
    db.close()

    cancellation_requested = _port(
        context, "cancellation_requested", is_cancellation_requested
    )
    training_function = context.training_function
    try:
        progress_callback = None
        cancel_callback = None
        if run_id is not None:
            def cancel_callback() -> bool:
                return cancellation_requested(run_id)

            def progress_callback(event_type: str, details: dict[str, Any]) -> None:
                event_db = _port(context, "session_factory", SessionLocal)()
                try:
                    model_name = str(details.get("model", "candidate"))[:100]
                    event_emitter(
                        event_db,
                        run_id,
                        event_type,
                        step="training",
                        progress=0,
                        message=f"Candidate model {model_name} was evaluated.",
                        payload=details,
                    )
                finally:
                    event_db.close()

        trainer_options: dict[str, Any] = {}
        if feature_selection_config is not None:
            trainer_options["feature_selection_config"] = feature_selection_config
        trainer_options["preprocessing_config"] = preprocessing_config
        trainer_options.update(training_controls)
        training = run_training_evaluation(
            X,
            y,
            preprocessor,
            task_type,
            target_is_categorical=target_is_categorical,
            target_name=target,
            cancel_check=cancel_callback,
            progress_callback=progress_callback,
            trainer_options=trainer_options,
            trainer=training_function,
        )
    except trainer_mod.TrainingCancelled:
        if run_id:
            event_emitter(
                db,
                run_id,
                "training.cancelled",
                step="training",
                progress=0,
                message="Training stopped at a safe cancellation checkpoint.",
            )
        return {
            "status": "cancelled",
            "error": "Training stopped at a safe cancellation checkpoint.",
            "error_type": "CancellationRequested",
        }

    if run_id:
        event_emitter(
            db,
            run_id,
            "training.completed",
            step="training",
            progress=0,
            message="Candidate evaluation and production model fitting completed.",
            payload={"best_model": training.get("best_model_name")},
        )
    task_type = training.get("task_type", task_type)
    target_encoder = training.get("target_encoder")
    preprocessing_operations = training.get("preprocessing_operations", [])
    feature_selection = training.get("feature_selection", {"enabled": False})

    state["preprocessing_operations"] = preprocessing_operations
    state["feature_selection"] = feature_selection
    create_operation_fn = _port(context, "create_operation", create_operation)
    for operation in preprocessing_operations:
        create_operation_fn(
            db,
            session_id=session_id,
            op_type=operation.get("type", "preprocessing_decision"),
            details=operation,
        )

    profile = profile_dataset(df, target=target, task_type=task_type)
    source_memory_bytes = (
        int(profile.memory_usage_bytes)
        if profile.memory_usage_bytes is not None
        else int(estimate_dataframe_memory(df)["bytes"])
    )
    memory_summary = dict(training.get("memory_summary") or {})
    memory_summary.update(
        {
            "source_dataset": {
                "rows": int(len(df)),
                "columns": int(df.shape[1]),
                "bytes": source_memory_bytes,
                "megabytes": round(source_memory_bytes / (1024 * 1024), 3),
            },
            "dataset_warning_threshold_mb": int(settings.DATASET_MEMORY_WARNING_MB),
            "dataset_warning": (
                source_memory_bytes > settings.DATASET_MEMORY_WARNING_MB * 1024 * 1024
            ),
            "full_memory_loading": True,
        }
    )
    training["memory_summary"] = memory_summary
    loading_metadata = (
        dict(df.attrs.get("loading_metadata", {}))
        if isinstance(df.attrs.get("loading_metadata"), dict)
        else {}
    )
    if not loading_metadata:
        session_metadata = getattr(session, "dataset_meta", None)
        stored_metadata = session_metadata if isinstance(session_metadata, dict) else {}
        loading_metadata = dict(stored_metadata.get("loading_metadata", {}))
    profile_path = session_dir / "dataset_profile.json"
    profile_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    eda_summary_path = session_dir / "eda_summary.json"
    if eda_summary_path.exists():
        eda_summary = json.loads(eda_summary_path.read_text(encoding="utf-8"))
        eda_summary.update(
            {
                "profile": profile.model_dump(mode="json"),
                "important_findings": profile.warnings[:12],
                "target": target,
                "task_type": task_type,
            }
        )
        eda_summary_path.write_text(
            json.dumps(eda_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    state["task_type"] = task_type
    state["best_model"] = training["best_model_name"]
    state["best_score"] = training["best_score"]
    state["metric"] = training["metric"]
    state["metric_names"] = training["metric_names"]
    state["results"] = training["results"]
    state["cv_selection_score"] = training.get("cv_selection_score", training["best_score"])
    state["selection_metric"] = training.get("selection_metric", training["metric"])
    state["evaluation"] = training.get("evaluation")
    state["final_test_metrics"] = training.get("final_test_metrics")
    state["memory_summary"] = memory_summary
    state["training_failures"] = training.get("failures", [])
    state["training_controls"] = training.get("training_controls", training_controls)
    state["preprocessing_config"] = training.get(
        "preprocessing_config", preprocessing_config
    )
    state["loading_metadata"] = loading_metadata
    state["tuning_params"] = training.get("tuning_params", {})
    state["run_id"] = run_id
    state["training_completed"] = bool(training.get("results"))
    report_figures: dict[str, Any] = {}
    if training.get("comparison_chart"):
        report_figures["model_comparison"] = training["comparison_chart"]
    if training.get("importance_chart"):
        report_figures["feature_importance"] = training["importance_chart"]
    if isinstance(training.get("extra_charts"), dict):
        report_figures.update(training["extra_charts"])
    save_state_fn(session_id, state)
    if run_id:
        save_report_training_state(
            session_id,
            run_id,
            {**state, "report_figures": report_figures},
        )

    if training.get("comparison_chart"):
        (session_dir / "training_chart.json").write_text(
            json.dumps(training["comparison_chart"], ensure_ascii=False), encoding="utf-8"
        )
    if training.get("importance_chart"):
        (session_dir / "importance_chart.json").write_text(
            json.dumps(training["importance_chart"], ensure_ascii=False), encoding="utf-8"
        )
    if training.get("extra_charts"):
        (session_dir / "extra_charts.json").write_text(
            json.dumps(training["extra_charts"], ensure_ascii=False), encoding="utf-8"
        )

    run_key = hashlib.sha256(str(run.id).encode("utf-8")).hexdigest()
    model_run_dir = session_dir / "training_runs" / run_key
    model_run_dir.mkdir(parents=True, exist_ok=True)
    model_artifact_path = model_run_dir / "best_model.pkl"
    model_manifest = build_training_manifest(
        training["best_model"], training["best_model_name"], task_type
    )
    artifact_bundle = {
        "artifact_format_version": 1,
        "pipeline": training["best_model"],
        "target_encoder": target_encoder,
        "task_type": task_type,
        "input_columns": list(X.columns),
        "feature_selection": feature_selection,
        "preprocessing_config": training.get(
            "preprocessing_config", preprocessing_config
        ),
    }
    if model_manifest is not None:
        artifact_bundle["model_manifest"] = model_manifest
    joblib.dump(artifact_bundle, model_artifact_path)
    (session_dir / "training_results.json").write_text(
        json.dumps(
            {
                "results": training["results"],
                "best": training["best_model_name"],
                "score": training["best_score"],
                "cv_selection_score": training.get(
                    "cv_selection_score", training["best_score"]
                ),
                "selection_metric": training.get(
                    "selection_metric", training["metric"]
                ),
                "metric": training["metric"],
                "evaluation": training.get("evaluation"),
                "final_test_metrics": training.get("final_test_metrics"),
                "preprocessing_operations": preprocessing_operations,
                "memory_summary": memory_summary,
                "failures": training.get("failures", []),
                "loading_metadata": loading_metadata,
                "feature_selection": feature_selection,
                "training_controls": training.get("training_controls", training_controls),
                "preprocessing_config": training.get(
                    "preprocessing_config", preprocessing_config
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    update_session_fn = _port(context, "update_session", update_session)
    update_session_fn(db, session_id, task_type=task_type, status="trained")

    try:
        artifact_uri = str(model_artifact_path)
        input_dtypes = {col: str(dtype) for col, dtype in X.dtypes.items()}
        input_schema = make_stored_feature_schema(
            input_dtypes, training.get("best_model")
        )
        metrics = {
            "best_score": training["best_score"],
            "metric": training["metric"],
            "metric_names": training.get("metric_names", []),
            "results": training.get("results", []),
            "cv_selection_score": training.get(
                "cv_selection_score", training["best_score"]
            ),
            "selection_metric": training.get("selection_metric", training["metric"]),
            "evaluation": training.get("evaluation"),
            "final_test_metrics": training.get("final_test_metrics"),
            "memory_summary": memory_summary,
            "failures": training.get("failures", []),
            "loading_metadata": loading_metadata,
            "feature_selection": feature_selection,
            "training_controls": state.get("training_controls", {}),
            "preprocessing_config": state.get("preprocessing_config", {}),
        }
        if model_manifest is not None:
            # Existing JSON storage avoids a migration and lets the Registry
            # expose capabilities without deserializing the model artifact.
            metrics["artifact_metadata"] = {
                "artifact_format_version": 1,
                "model_manifest": model_manifest,
            }
        create_experiment_fn = _port(context, "create_experiment", create_experiment)
        create_model_version_fn = _port(
            context, "create_model_version", create_model_version
        )
        next_model_version_fn = _port(context, "next_model_version", next_model_version)
        experiment = create_experiment_fn(
            db,
            run_id=run.id,
            session_id=session.id,
            name=f"Experiment_{training['best_model_name']}",
            config_json={
                "target": target,
                "task_type": task_type,
                "feature_selection": feature_selection_config,
                "execution_provenance_id": execution_provenance_id,
                "training_controls": training.get("training_controls", training_controls),
                "preprocessing_config": training.get(
                    "preprocessing_config", preprocessing_config
                ),
            },
            commit=False,
        )
        version = next_model_version_fn(
            db,
            session_id=str(session.id),
            model_name=training["best_model_name"],
            task_type=task_type,
            target_column=target,
        )
        create_model_version_fn(
            db,
            experiment_id=experiment.id,
            version=version,
            model_name=training["best_model_name"],
            artifact_uri=artifact_uri,
            schema_json=input_schema,
            metrics_json=metrics,
            parameters_json=training.get("tuning_params", {}),
            lifecycle_status="candidate",
            commit=False,
        )
        db.commit()
        logger.info("Registered model version in DB.")
    except Exception as exc:
        db.rollback()
        logger.exception(
            "Failed to register model version for run %s and session %s",
            run.id,
            session.id,
        )
        raise ModelRegistryPersistenceError(
            f"Model Registry persistence failed for AnalysisRun '{run.id}' "
            f"and session '{session.id}'."
        ) from exc

    return {
        "best_model": training["best_model_name"],
        "task_type": task_type,
        "best_score": round(training["best_score"], 4),
        "metric": training["metric"],
        "results": training["results"],
        "cv_selection_score": training.get(
            "cv_selection_score", training["best_score"]
        ),
        "selection_metric": training.get("selection_metric", training["metric"]),
        "evaluation": training.get("evaluation"),
        "final_test_metrics": training.get("final_test_metrics"),
        "preprocessing_operations": preprocessing_operations,
        "feature_selection": feature_selection,
        "training_controls": training.get("training_controls", training_controls),
        "preprocessing_config": training.get(
            "preprocessing_config", preprocessing_config
        ),
        "memory_summary": memory_summary,
        "failures": training.get("failures", []),
        "loading_metadata": loading_metadata,
    }


def generate_standard_report(**report_inputs: Any) -> dict[str, Any]:
    """Call the existing deterministic standard report generator."""
    return standard_report_service.generate_report_safely(**report_inputs)


def generate_and_register_report(
    db: DBSession,
    *,
    session_id: str,
    run_id: str | None,
    report_mode: ReportMode,
    storage_id: str,
    report_inputs: Mapping[str, Any],
    emit_events: bool,
    user_id: str | None = None,
    report_generator: Callable[..., dict[str, Any]] | None = None,
    artifact_creator: Callable[..., Any] | None = None,
    event_emitter: Callable[..., Any] | None = None,
    session_getter: Callable[[DBSession, str], Any] | None = None,
    run_getter: Callable[[DBSession, str], Any] | None = None,
    report_dir: Path | None = None,
    cancellation_check: Callable[[str | None], None] | None = None,
) -> dict[str, Any]:
    """Generate a report, validate its file, and register its run-scoped row."""
    if report_mode != "standard":
        raise ValueError("Only standard report generation is supported.")
    (cancellation_check or _check_run_cancellation)(run_id)
    session = (session_getter or get_session)(db, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")
    if user_id is not None and str(session.user_id) != str(user_id):
        raise PermissionError("Session is not available to its authenticated owner.")
    if run_id:
        run = (run_getter or get_run)(db, run_id)
        if (
            run is None
            or str(run.session_id) != str(session_id)
            or str(run.requested_by) != str(session.user_id)
            or (user_id is not None and str(run.requested_by) != str(user_id))
        ):
            raise PermissionError("Analysis run is not available to its session owner.")
    event_emitter = event_emitter or emit_event
    artifact_creator = artifact_creator or create_artifact
    report_generator = report_generator or generate_standard_report
    report_root = Path(report_dir or settings.REPORT_DIR).resolve()
    inputs = {
        **dict(report_inputs),
        "report_id": session_id,
        "storage_id": storage_id,
        "analysis_id": run_id or session_id,
        "report_mode": report_mode,
        "session_id": session_id,
        "run_id": run_id,
    }
    if emit_events and run_id:
        event_emitter(
            db,
            run_id,
            "report.started",
            step="report",
            progress=0,
            message="Report generation started.",
        )
    db.close()
    report_result = report_generator(**inputs)

    report_artifact_exists = False
    for candidate in (report_result.get("pdf_path"), report_result.get("html_path")):
        if not candidate:
            continue
        try:
            artifact_path = Path(str(candidate)).resolve()
            artifact_path.relative_to(report_root)
        except (OSError, ValueError):
            continue
        if artifact_path.is_file():
            report_artifact_exists = True
            break
    if report_result.get("status") in {"success", "html_only"} and not report_artifact_exists:
        report_result = {
            **report_result,
            "status": "failed",
            "error_code": "report_artifact_missing",
            "message": "The analysis completed, but no report artifact was found.",
            "pdf_path": None,
            "html_path": None,
        }

    pdf_path = report_result.get("pdf_path")
    html_path = report_result.get("html_path")
    report_status = report_result.get("status")
    if report_status in {"success", "html_only"} and report_artifact_exists:
        try:
            artifact = artifact_creator(
                db,
                session_id=session_id,
                artifact_type="report",
                file_path=str(pdf_path or html_path),
                meta={
                    "format": "pdf" if pdf_path else "html",
                    "pdf_available": bool(pdf_path),
                    "provider": report_result.get("provider"),
                    "model": report_result.get("model"),
                    "report_type": report_result.get("report_type"),
                    "language": report_result.get("language"),
                    "report_mode": report_mode,
                    "generator": report_result.get("generator"),
                    "generation_status": report_status,
                    "validation_status": report_result.get("validation_status"),
                    "generated_at": report_result.get("generated_at"),
                    "storage_id": report_result.get("storage_id") or storage_id,
                    "run_id": run_id,
                    "html_path": html_path,
                    "metadata_path": report_result.get("metadata_path"),
                },
            )
            report_result["artifact_id"] = getattr(artifact, "id", None)
        except Exception as exc:
            logger.warning(
                "Generated report artifact could not be registered (error_type=%s)",
                type(exc).__name__,
            )
            report_result = {
                **report_result,
                "status": "failed",
                "error_code": "report_artifact_registration_failed",
                "message": "The report was generated but could not be registered for this session.",
                "pdf_path": None,
                "html_path": None,
                "artifact_registered": False,
            }
        else:
            report_result["artifact_registered"] = True
    else:
        report_result["artifact_registered"] = False

    if emit_events and run_id:
        report_completed = (
            report_result.get("status") in {"success", "html_only"}
            and report_result.get("artifact_registered") is True
        )
        event_emitter(
            db,
            run_id,
            "report.completed" if report_completed else "report.failed",
            step="report",
            progress=0,
            message=(
                "A report artifact was generated and registered for this session."
                if report_completed
                else "Report generation or registration failed; completed analysis results remain available."
            ),
            payload={"report_status": report_result.get("status", "failed")},
        )
    report_result["report_mode"] = report_mode
    return report_result
