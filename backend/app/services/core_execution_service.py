"""Provider-free application services for deterministic tabular execution.

Pipeline Agent tools adapt validated requests into this module. Backend callers
can invoke the same operations directly; this module has no Agent, provider, or
chat-session dependency. The legacy analysis worker shares only deterministic
training/evaluation and standard report generation because its task-ID artifact
and retry lifecycle differ from Agent Model Registry persistence.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import joblib
import pandas as pd
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.artifact_manifest import build_training_manifest
from app.core.artifact_signing import (
    publish_signed_artifact,
    read_verified_artifact_bytes,
    sign_artifact,
)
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
from app.services import feature_selection_resolution as feature_selection_resolution_service
from app.services.dataset_fingerprint import (
    dataset_file_version,
    get_or_compute_cached_fingerprint,
)
from app.workflows.tabular_workflow import TabularWorkflow

logger = logging.getLogger(__name__)
SESSIONS_DIR = settings.STORAGE_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


class OperationCancelled(RuntimeError):
    """A cancellation request was observed at a safe execution checkpoint."""


class ModelRegistryPersistenceError(RuntimeError):
    """Raised when a trained model cannot be registered atomically."""


def _feature_selection_opt_out(run: Any, configuration: Any = None) -> dict[str, Any] | None:
    """Return the recorded user opt-out of Auto selection, if any.

    Sources, in order: the run-level record persisted by the Agent when the
    user refused feature selection in words, the structured UI toggle in
    analysis options, and the validated execution configuration. A refusal
    is never inferred from absence; only an explicit True counts.
    """
    config = getattr(run, "config_json", None)
    if isinstance(config, dict):
        raw = config.get("feature_selection_opt_out")
        if raw is True:
            return {
                "opted_out": True,
                "source": "run_config",
                "reason": "Automatic feature selection was turned off at the user's request.",
            }
        if isinstance(raw, dict) and raw.get("opted_out") is True:
            return {
                "opted_out": True,
                "source": str(raw.get("source") or "run_config")[:100],
                "reason": str(
                    raw.get("reason")
                    or "Automatic feature selection was turned off at the user's request."
                )[:500],
            }
        analysis_options = config.get("analysis_options")
        if (
            isinstance(analysis_options, dict)
            and analysis_options.get("feature_selection_opt_out") is True
        ):
            return {
                "opted_out": True,
                "source": "analysis_options",
                "reason": "Automatic feature selection was turned off at the user's request.",
            }
    if getattr(configuration, "feature_selection_opt_out", None) is True:
        return {
            "opted_out": True,
            "source": "execution_configuration",
            "reason": "Automatic feature selection was turned off at the user's request.",
        }
    return None


def _simple_agent_base_eligible(run: Any, feature_selection_config: Any) -> bool:
    """Simple Agent contract, before applying any user opt-out.

    The one analysis option Simple may carry is the opt-out toggle itself;
    any other option means the run is not the plain Simple contract.
    """
    if feature_selection_config is not None:
        return False
    config = getattr(run, "config_json", None)
    if not isinstance(config, dict):
        return False
    analysis_options = config.get("analysis_options", {})
    return (
        config.get("execution_kind") == "agent"
        and config.get("mode") == "simple"
        and isinstance(analysis_options, dict)
        and set(analysis_options) <= {"feature_selection_opt_out"}
    )


def _simple_agent_auto_policy_eligible(
    run: Any, feature_selection_config: Any, configuration: Any = None
) -> bool:
    """Enable automatic selection only for Simple Agent without an opt-out."""
    return _simple_agent_base_eligible(run, feature_selection_config) and (
        _feature_selection_opt_out(run, configuration) is None
    )


def _persist_run_config_record(
    db: DBSession, run: Any, key: str, record: dict[str, Any]
) -> bool:
    """Persist one Feature Selection record on the Training Run's config."""
    import copy as _copy

    from app.db.models import AnalysisRun

    persisted = db.get(AnalysisRun, run.id)
    if persisted is None:
        return False
    config = _copy.deepcopy(persisted.config_json or {})
    config[key] = _copy.deepcopy(record)
    persisted.config_json = config
    db.commit()
    run.config_json = config
    return True


def _persist_auto_policy_record(
    db: DBSession, run: Any, record: dict[str, Any]
) -> bool:
    """Persist the Auto-policy record on the Training Run's config.

    Written before training starts so the resolved decision survives a
    training failure, cancellation, or crash; updated afterwards with the
    actual outcome. Returns False when the run row cannot be found (the
    caller decides whether that blocks execution).
    """
    import copy as _copy

    from app.db.models import AnalysisRun

    persisted = db.get(AnalysisRun, run.id)
    if persisted is None:
        return False
    config = _copy.deepcopy(persisted.config_json or {})
    config["feature_selection_auto_policy"] = _copy.deepcopy(record)
    opt_out = record.get("opt_out")
    if isinstance(opt_out, dict) and opt_out.get("opted_out") is True:
        config["feature_selection_opt_out"] = _copy.deepcopy(opt_out)
    persisted.config_json = config
    db.commit()
    run.config_json = config
    return True


def _shadow_fingerprint(df: pd.DataFrame, session_dir: Path) -> dict[str, Any]:
    """Return best-effort fingerprint telemetry that cannot block training."""
    try:
        raw_cache = session_dir / "raw.pkl"
        version = dataset_file_version(raw_cache) if raw_cache.is_file() else None
        cached = get_or_compute_cached_fingerprint(
            df,
            cache_path=session_dir / "dataset_fingerprint.json" if version else None,
            dataset_version=version,
        )
        return cached.to_dict()
    except Exception as exc:
        return {
            "status": "unavailable",
            "algorithm": "sha256:melyron-dataframe-v1",
            "sha256": None,
            "reason": f"fingerprint_error:{type(exc).__name__}",
            "row_count": int(len(df)) if hasattr(df, "__len__") else 0,
            "column_count": int(df.shape[1]) if hasattr(df, "shape") else 0,
            "cache_hit": False,
            "computation_seconds": 0.0,
            "cache_write_available": False,
        }


def _policy_training_partition(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    task_type: str,
    target_is_categorical: bool,
    target_name: str,
    split_strategy: str = "random",
    split_column: str | None = None,
    split_values: Any = None,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series, str]:
    """Reproduce the trainer's outer split and return only its training rows.

    Group/time runs use the same leakage-safe holdout as the trainer
    (CR2): the policy/recommendation decision never sees held-out
    groups or future rows, and the split column is never a feature.

    ML-H1: ``random_state`` is the run's effective seed — the same
    seed the trainer splits with. Defaulting to the deployment seed
    here put ~20% holdout rows in the selector's partition whenever
    a run used a custom seed.
    """
    effective_seed = (
        int(settings.RANDOM_STATE) if random_state is None else int(random_state)
    )
    if split_strategy != "random":
        from app.core.split_strategy import holdout_indices, validate_split_column

        if not split_column:
            raise ValueError(
                f"split_strategy '{split_strategy}' requires a split column."
            )
        # The trainer rejects auto task inference for group/time; the
        # policy partition must not silently invent a different split.
        trainer_mod.infer_task_type(y, explicit_task_type=task_type)
        values = (
            list(split_values)
            if split_values is not None
            else X[split_column].tolist()
        )
        if len(values) != len(X):
            raise ValueError("split_values must align with the training rows.")
        split_frame = pd.DataFrame({split_column: values})
        validate_split_column(
            split_frame,
            strategy=split_strategy,
            split_column=split_column,
            target_column=target_name,
        )
        train_idx, _test_idx, _metadata = holdout_indices(
            split_frame,
            y,
            strategy=split_strategy,
            split_column=split_column,
            task_type=task_type,
            test_size=float(settings.TEST_SIZE),
            random_state=effective_seed,
        )
        features = X.drop(columns=[split_column]) if split_column in X.columns else X
        return features.iloc[train_idx], y.iloc[train_idx], task_type
    if task_type == "auto":
        X_train, _X_test, y_train, _y_test, resolved_task = (
            trainer_mod._split_data_after_training_inference(
                X,
                y,
                target_is_categorical=target_is_categorical,
                target_name=target_name,
                random_state=effective_seed,
            )
        )
        return X_train, y_train, resolved_task

    trainer_mod.infer_task_type(y, explicit_task_type=task_type)
    X_train, _X_test, y_train, _y_test = trainer_mod._split_data(
        X, y, task_type, random_state=effective_seed
    )
    return X_train, y_train, task_type


def _selector_failure_category(exc: trainer_mod.AutoPolicySelectorFailure) -> str:
    """Return a stable safe label without persisting exception text or data."""
    message = str(exc).lower()
    if "dense" in message and ("limit" in message or "budget" in message):
        return "dense_conversion_budget"
    if "converg" in message or "iteration" in message:
        return "selector_convergence"
    if any(term in message for term in ("too few", "insufficient", "requires at least")):
        return "insufficient_training_partition"
    return "selector_failed_safely"


def _auto_policy_feature_summary(training: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize fitted selector outputs using fitted preprocessor metadata."""
    feature_selection = training.get("feature_selection") or {}
    if not feature_selection.get("enabled"):
        return {
            "feature_mapping_available": False,
            "selected_original_feature_names": [],
            "excluded_original_feature_names": [],
            "transformed_selected_feature_names": [],
            "selected_feature_count": 0,
            "excluded_feature_count": 0,
        }

    pipeline = training.get("best_model")
    preprocessor = getattr(pipeline, "named_steps", {}).get("prep")
    if preprocessor is None:
        return {
            "feature_mapping_available": False,
            "selected_original_feature_names": [],
            "excluded_original_feature_names": [],
            "transformed_selected_feature_names": [],
            "selected_feature_count": int(feature_selection.get("retained_features", 0)),
            "excluded_feature_count": int(
                feature_selection.get("input_features", 0)
                - feature_selection.get("retained_features", 0)
            ),
        }

    # Prefer the full map the trainer already saved in the summary; rebuild
    # from fitted metadata only for training records that predate it.
    mapping = feature_selection.get("original_feature_mapping")
    if not isinstance(mapping, dict):
        mapping = feature_selection_resolution_service.build_original_feature_map(preprocessor)
    selected_transformed = [
        str(item.get("name"))
        for item in feature_selection.get("selected_features", [])
        if isinstance(item, dict) and item.get("name") is not None
    ]
    if not mapping.get("available"):
        return {
            "feature_mapping_available": False,
            "original_feature_mapping": mapping,
            "selected_original_feature_names": [],
            "excluded_original_feature_names": [],
            "transformed_selected_feature_names": [],
            "selected_feature_count": int(feature_selection.get("retained_features", 0)),
            "excluded_feature_count": int(
                feature_selection.get("input_features", 0)
                - feature_selection.get("retained_features", 0)
            ),
        }

    selected_set = set(selected_transformed)
    selected_original: list[str] = []
    excluded_original: list[str] = []
    for item in mapping.get("original_to_transformed", []):
        original = str(item.get("original_feature"))
        outputs = [str(value) for value in item.get("transformed_features", [])]
        if any(value in selected_set for value in outputs):
            selected_original.append(original)
        else:
            excluded_original.append(original)
    return {
        "feature_mapping_available": True,
        "original_feature_mapping": mapping,
        "selected_original_feature_names": selected_original,
        "excluded_original_feature_names": excluded_original,
        "transformed_selected_feature_names": selected_transformed,
        "selected_feature_count": int(feature_selection.get("retained_features", 0)),
        "excluded_feature_count": int(
            feature_selection.get("input_features", 0)
            - feature_selection.get("retained_features", 0)
        ),
        "feature_mapping_method": mapping.get("mapping_method"),
    }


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
        try:
            # BE-15: deserialize the verified bytes, never reopen.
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
    frame = (
        load_from_url(session.source_path)
        if session.source_type == "url"
        else load_from_path(session.source_path)
    )
    # BE-15: temp -> sign (bound to final path/owner/session) ->
    # atomic publish; never publish unsigned then sign in place.
    tmp_cache = cache.with_name(f".raw-{uuid.uuid4().hex}.pkl")
    try:
        frame.to_pickle(tmp_cache)
        publish_signed_artifact(
            tmp_cache, cache, kind="dataset_cache",
            metadata={
                "session_id": str(session_id),
                "owner_id": str(session.user_id),
            },
        )
    finally:
        tmp_cache.unlink(missing_ok=True)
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


def _run_selector_attempt_plan(
    attempt_plan: list[dict[str, Any]],
    *,
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor: Any,
    task_type: str | None,
    target_is_categorical: bool | None,
    target_name: str | None,
    cancel_callback: Callable[[], bool] | None,
    relay_progress: Callable[[str, dict[str, Any]], None],
    run_id: str | None,
    trainer_options: Mapping[str, Any],
    training_function: Callable[..., dict[str, Any]] | None,
    attempts: list[dict[str, Any]],
    log_label: str,
    compare_with_baseline: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute a planned selector chain with recorded, non-silent fallback.

    Shared by Simple Auto and Advanced approved recommendations. Only
    selector-boundary failures the trainer marks fallback-eligible advance
    to the next planned attempt; every attempt is recorded in ``attempts``
    (mutated in place so failure records keep what actually happened), and
    progress events from failed attempts are never relayed. A single-attempt
    plan (manual proposal) keeps plain manual failure semantics.

    ML-8: with ``compare_with_baseline`` (Simple Auto, where the user did
    not choose a selector) a successful selector is additionally compared
    against the no-selector baseline trained with identical options, so
    both use the same deterministic CV folds and selection metric.  The
    better CV score is kept (ties keep the selector); both scores are
    recorded.  The holdout never decides.  Advanced approved
    recommendations execute exactly as approved, without comparison.
    """
    totals = {
        "fit_calls": 0,
        "transform_calls": 0,
        "fit_seconds": 0.0,
        "transform_seconds": 0.0,
    }

    def add_timing(timing: Mapping[str, Any]) -> None:
        totals["fit_seconds"] += float(timing.get("fit_seconds", 0.0))
        totals["transform_seconds"] += float(timing.get("transform_seconds", 0.0))
        totals["fit_calls"] += int(timing.get("fit_calls", 0))
        totals["transform_calls"] += int(timing.get("transform_calls", 0))

    for index, attempt in enumerate(attempt_plan, start=1):
        attempt_options = dict(trainer_options)
        attempt_progress: list[tuple[str, dict[str, Any]]] = []
        attempt_options.pop("feature_selection_config", None)
        if attempt["configuration"] is not None:
            attempt_options["feature_selection_config"] = attempt["configuration"]
            if len(attempt_plan) > 1:
                attempt_options["auto_policy_feature_selection"] = True
            else:
                attempt_options.pop("auto_policy_feature_selection", None)
        else:
            attempt_options.pop("auto_policy_feature_selection", None)
        attempt_record = {
            "attempt": index,
            "method": attempt["method"],
            "configuration": attempt["configuration"],
            "policy_selected": bool(attempt["policy_selected"]),
        }
        selector_timing: dict[str, Any] = {}
        try:
            with trainer_mod.measure_auto_policy_selector_execution() as selector_timing:
                candidate_training = run_training_evaluation(
                    X,
                    y,
                    preprocessor,
                    task_type,
                    target_is_categorical=target_is_categorical,
                    target_name=target_name,
                    cancel_check=cancel_callback,
                    progress_callback=(
                        lambda event_type, details, _progress=attempt_progress: _progress.append(
                            (event_type, details)
                        )
                    ) if run_id is not None else None,
                    trainer_options=attempt_options,
                    trainer=training_function,
                )
        except trainer_mod.AutoPolicySelectorFailure as exc:
            timing = dict(selector_timing)
            add_timing(timing)
            attempt_record.update({
                "status": "selector_failed",
                "failure_phase": exc.phase,
                "failure_category": _selector_failure_category(exc),
                "failure_reason": (
                    "The selector could not complete safely on the training partition."
                ),
                "selector_timing": timing,
                "final_effective_method": False,
            })
            attempts.append(attempt_record)
            if not getattr(exc, "fallback_eligible", False) or index == len(attempt_plan):
                raise
            logger.warning(
                "%s attempt failed; advancing to planned fallback "
                "(method=%s phase=%s category=%s)",
                log_label,
                exc.method,
                exc.phase,
                attempt_record["failure_category"],
            )
            continue

        timing = dict(selector_timing)
        add_timing(timing)
        actual_feature_selection = candidate_training.get("feature_selection") or {}
        is_baseline = attempt["method"] == "baseline"
        actually_applied = bool(actual_feature_selection.get("enabled"))
        baseline_attempt = next(
            (item for item in attempt_plan[index:]
             if item["method"] == "baseline"),
            None,
        )
        if (
            compare_with_baseline
            and actually_applied
            and not is_baseline
            and baseline_attempt is not None
        ):
            return _compare_selector_with_baseline(
                selector_training=candidate_training,
                selector_record=attempt_record,
                selector_timing=timing,
                selector_progress=attempt_progress,
                baseline_attempt=baseline_attempt,
                baseline_index=attempt_plan.index(baseline_attempt) + 1,
                X=X, y=y, preprocessor=preprocessor,
                task_type=task_type,
                target_is_categorical=target_is_categorical,
                target_name=target_name,
                cancel_callback=cancel_callback,
                relay_progress=relay_progress,
                run_id=run_id,
                trainer_options=trainer_options,
                training_function=training_function,
                attempts=attempts,
                totals=totals,
                add_timing=add_timing,
            )
        attempt_record.update({
            "status": "selector_applied" if actually_applied else (
                "baseline_used" if is_baseline else "training_succeeded_without_selector_record"
            ),
            "selector_timing": timing,
            "final_effective_method": actually_applied,
        })
        attempts.append(attempt_record)
        for event_type, details in attempt_progress:
            relay_progress(event_type, details)
        totals["fit_seconds"] = round(totals["fit_seconds"], 6)
        totals["transform_seconds"] = round(totals["transform_seconds"], 6)
        return candidate_training, totals

    raise RuntimeError(
        "Feature Selection exhausted its planned attempts without a baseline attempt."
    )


def _cv_comparison_score(training: Mapping[str, Any]) -> float | None:
    """Selection-metric CV score oriented so higher is better."""
    metric = training.get("selection_metric") or training.get("metric")
    value = training.get("cv_selection_score", training.get("best_score"))
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if score != score or score in {float("inf"), float("-inf")}:
        return None
    return -score if metric in {"RMSE", "MAE"} else score


def _compare_selector_with_baseline(
    *,
    selector_training: dict[str, Any],
    selector_record: dict[str, Any],
    selector_timing: dict[str, Any],
    selector_progress: list[tuple[str, dict[str, Any]]],
    baseline_attempt: dict[str, Any],
    baseline_index: int,
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor: Any,
    task_type: str | None,
    target_is_categorical: bool | None,
    target_name: str | None,
    cancel_callback: Callable[[], bool] | None,
    relay_progress: Callable[[str, dict[str, Any]], None],
    run_id: str | None,
    trainer_options: Mapping[str, Any],
    training_function: Callable[..., dict[str, Any]] | None,
    attempts: list[dict[str, Any]],
    totals: dict[str, Any],
    add_timing: Callable[[Mapping[str, Any]], None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """ML-8: keep whichever of selector/baseline wins on identical CV."""
    selector_score = _cv_comparison_score(selector_training)
    metric = (
        selector_training.get("selection_metric")
        or selector_training.get("metric")
    )
    baseline_attempts: list[dict[str, Any]] = []
    baseline_training: dict[str, Any] | None = None
    baseline_error_type: str | None = None
    baseline_progress: list[tuple[str, dict[str, Any]]] = []
    try:
        baseline_training, baseline_totals = _run_selector_attempt_plan(
            [baseline_attempt],
            X=X, y=y, preprocessor=preprocessor, task_type=task_type,
            target_is_categorical=target_is_categorical,
            target_name=target_name, cancel_callback=cancel_callback,
            relay_progress=lambda et, d: baseline_progress.append((et, d)),
            run_id=run_id,
            trainer_options=trainer_options,
            training_function=training_function,
            attempts=baseline_attempts,
            log_label="Automatic Feature Selection baseline comparison",
        )
        for key in ("fit_calls", "transform_calls"):
            totals[key] += int(baseline_totals.get(key, 0))
        add_timing(baseline_totals)
    except trainer_mod.TrainingCancelled:
        raise
    except Exception as exc:  # comparison must not sink a good selector
        baseline_error_type = type(exc).__name__
        logger.warning(
            "Baseline comparison training failed; keeping the selector "
            "(error_type=%s)", baseline_error_type,
        )
    baseline_score = (
        _cv_comparison_score(baseline_training)
        if baseline_training is not None else None
    )
    baseline_wins = (
        baseline_training is not None
        and selector_score is not None
        and baseline_score is not None
        and baseline_score > selector_score + 1e-12
    )
    comparison: dict[str, Any] = {
        "metric": metric,
        "selector_method": selector_record["method"],
        "selector_cv_score": (
            selector_training.get("cv_selection_score")
            if selector_score is not None else None
        ),
        "baseline_cv_score": (
            baseline_training.get("cv_selection_score")
            if baseline_training is not None and baseline_score is not None
            else None
        ),
        "same_cv_folds": True,
        "cv_folds": (
            (selector_training.get("training_controls") or {}).get("cv_folds")
        ),
        "selected": "baseline" if baseline_wins else "selector",
        "decision_basis": "cross_validation_only_holdout_not_used",
    }
    if baseline_error_type is not None:
        comparison["baseline_comparison_error_type"] = baseline_error_type
    elif baseline_score is None or selector_score is None:
        comparison["baseline_comparison_unavailable"] = (
            "cv_score_unavailable"
        )

    selector_record.update({
        "status": (
            "selector_not_selected_baseline_better"
            if baseline_wins else "selector_applied"
        ),
        "selector_timing": selector_timing,
        "final_effective_method": not baseline_wins,
        "cv_score": comparison["selector_cv_score"],
        "selection_metric": metric,
    })
    attempts.append(selector_record)
    if baseline_attempts:
        baseline_record = baseline_attempts[-1]
        baseline_record["attempt"] = baseline_index
        baseline_record.update({
            "status": (
                "baseline_used" if baseline_wins
                else "baseline_compared_not_selected"
            ),
            "final_effective_method": baseline_wins,
            "cv_score": comparison["baseline_cv_score"],
            "selection_metric": metric,
        })
        attempts.append(baseline_record)
    winner = baseline_training if baseline_wins else selector_training
    assert winner is not None
    winner["feature_selection_baseline_comparison"] = comparison
    for event_type, details in (
        baseline_progress if baseline_wins else selector_progress
    ):
        relay_progress(event_type, details)
    totals["fit_seconds"] = round(totals["fit_seconds"], 6)
    totals["transform_seconds"] = round(totals["transform_seconds"], 6)
    return winner, totals


def execute_training(
    session_id: str,
    arguments: Mapping[str, Any],
    db: DBSession,
    *,
    run_id: str | None,
    user_id: str | None = None,
    context: CoreExecutionContext | None = None,
    feature_selection_recommendation_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compatibility adapter for the existing Agent tool argument mapping.

    ``feature_selection_recommendation_plan`` is a server-built approved
    plan (never client-supplied) whose attempts Core executes with recorded
    fallback; the caller owns reservation finalize/release.
    """
    return _execute_training(
        session_id,
        adapt_tool_arguments(arguments),
        db,
        run_id=run_id,
        user_id=user_id,
        context=context,
        provenance_origin="agent",
        feature_selection_recommendation_plan=feature_selection_recommendation_plan,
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
    feature_selection_recommendation_plan: Mapping[str, Any] | None = None,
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
    feature_selection_opt_out = _feature_selection_opt_out(run, configuration)
    simple_agent_base_eligible = _simple_agent_base_eligible(
        run, feature_selection_config
    )
    feature_selection_auto_enabled = (
        simple_agent_base_eligible and feature_selection_opt_out is None
    )
    # The user refused selection inside the Simple contract: train the
    # baseline and record that the refusal — not the policy — decided.
    feature_selection_opted_out = (
        simple_agent_base_eligible and feature_selection_opt_out is not None
    )
    recommendation_plan = (
        dict(feature_selection_recommendation_plan)
        if feature_selection_recommendation_plan is not None
        else None
    )
    if recommendation_plan is not None:
        # The approved plan is the only selector authority for this run: it
        # must match the validated configuration and never combine with the
        # Simple Auto policy or an opt-out.
        attempts_plan = recommendation_plan.get("attempts")
        if (
            not isinstance(attempts_plan, list)
            or not attempts_plan
            or recommendation_plan.get("configuration") != feature_selection_config
            or feature_selection_auto_enabled
            or feature_selection_opt_out is not None
        ):
            raise ValueError(
                "The approved Feature Selection plan does not match this "
                "training configuration."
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
            "split_strategy",
            "group_column",
            "time_column",
            "random_state",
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
    _split_column = configuration.group_column or configuration.time_column
    if _split_column is not None and _split_column in X.columns:
        # The split identity is never a predictor: extract it for the
        # trainer's leakage-safe split and rebuild the preprocessor
        # blueprint without it.
        training_controls["split_values"] = X[_split_column].tolist()
        X = X.drop(columns=[_split_column])
        preprocessor, _ = prep_mod.build_preprocessor(X, preprocessing_config)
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
    auto_policy_resolution = None
    auto_policy_attempt_plan: list[dict[str, Any]] = []
    resolver_execution_seconds = 0.0
    auto_policy_record: dict[str, Any] | None = None
    auto_policy_fingerprint: dict[str, Any] | None = None
    auto_policy_attempts: list[dict[str, Any]] = []
    recommendation_record: dict[str, Any] | None = None
    recommendation_attempts: list[dict[str, Any]] = []
    if recommendation_plan is not None:
        # Persist the approved plan on the run before training, mirroring
        # the Simple Auto decision record: it survives failure/cancel and
        # shows exactly which fallback attempts the approval authorized.
        recommendation_record = {
            "schema_version": 1,
            "source": "advanced_recommendation",
            "status": "planned",
            "recorded_before_training": True,
            "execution_provenance_id": execution_provenance_id,
            "recommendation_id": recommendation_plan.get("recommendation_id"),
            "request_mode": recommendation_plan.get("request_mode"),
            "approved_configuration": recommendation_plan.get("configuration"),
            "planned_fallback_chain": recommendation_plan.get(
                "planned_fallback_chain", []
            ),
            "planned_attempts": recommendation_plan.get("attempts", []),
            "policy_version": recommendation_plan.get("policy_version"),
            "policy_rule_id": recommendation_plan.get("policy_rule_id"),
            "decision_reason": recommendation_plan.get("decision_reason"),
            "dataset_fingerprint": recommendation_plan.get("dataset_fingerprint"),
            "reservation_count": recommendation_plan.get("reservation_count"),
            "benchmark_provenance": (
                recommendation_plan.get("provenance")
                if isinstance(recommendation_plan.get("provenance"), dict)
                and recommendation_plan["provenance"].get("source")
                == "feature_selection_benchmark"
                else None
            ),
        }
        if not _persist_run_config_record(
            db,
            run,
            "feature_selection_recommendation_execution",
            recommendation_record,
        ):
            raise RuntimeError(
                "The approved Feature Selection plan could not be persisted "
                "on the Training Run before training."
            )
    if feature_selection_opted_out:
        auto_policy_fingerprint = _shadow_fingerprint(df, session_dir)
        auto_policy_record = {
            "schema_version": 1,
            "source": "simple_agent_auto_policy",
            "status": "opted_out",
            "recorded_before_training": True,
            "execution_provenance_id": execution_provenance_id,
            "opt_out": feature_selection_opt_out,
            "policy": {
                "config": None,
                "source": "simple_agent_auto_policy",
                "policy_rule_id": None,
                "policy_inputs": {},
                "policy_version": feature_selection_resolution_service.POLICY_VERSION,
                "applied": False,
                "fallback_plan": [],
                "decision_reason": (
                    "Automatic feature selection was not applied because "
                    "the user opted out."
                ),
            },
            "planned_fallback_chain": [
                {"method": "baseline", "configuration": None, "policy_selected": False}
            ],
            "dataset_fingerprint": auto_policy_fingerprint,
        }
        _persist_auto_policy_record(db, run, auto_policy_record)
    if feature_selection_auto_enabled:
        X_policy_train, y_policy_train, policy_task_type = _policy_training_partition(
            X,
            y,
            task_type=task_type,
            target_is_categorical=target_is_categorical,
            target_name=target,
            split_strategy=configuration.split_strategy or "random",
            split_column=_split_column,
            split_values=training_controls.get("split_values"),
            random_state=configuration.effective_training.random_state,
        )
        resolver_started = time.perf_counter()
        auto_policy_resolution = feature_selection_resolution_service.resolve_feature_selection(
            {"cv_folds": training_controls.get("cv_folds", 3)},
            X_train_raw=X_policy_train,
            y_train=y_policy_train,
            task_type=policy_task_type,
            settings=settings,
            preprocessing_config=preprocessing_config,
        )
        resolver_execution_seconds = round(
            time.perf_counter() - resolver_started, 6
        )
        auto_policy_attempt_plan = (
            feature_selection_resolution_service.feature_selection_attempt_plan(
                auto_policy_resolution
            )
        )
        # Persist the resolved decision on the Training Run BEFORE any
        # training attempt, so it survives failure/cancellation/crash and
        # provenance never claims feature_selection=None for a selector
        # that was planned and may have run.
        auto_policy_fingerprint = _shadow_fingerprint(df, session_dir)
        planned_policy = auto_policy_resolution.to_dict()
        planned_policy["source"] = "simple_agent_auto_policy"
        planned_policy["applied"] = False
        auto_policy_record = {
            "schema_version": 1,
            "source": "simple_agent_auto_policy",
            "status": "planned",
            "recorded_before_training": True,
            "execution_provenance_id": execution_provenance_id,
            "opt_out": None,
            "policy": planned_policy,
            "planned_fallback_chain": auto_policy_attempt_plan,
            "resolver_execution_seconds": resolver_execution_seconds,
            "dataset_fingerprint": auto_policy_fingerprint,
        }
        if not _persist_auto_policy_record(db, run, auto_policy_record):
            raise RuntimeError(
                "The resolved Feature Selection decision could not be "
                "persisted on the Training Run before training."
            )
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
        def relay_progress(event_type: str, details: dict[str, Any]) -> None:
            if run_id is None:
                return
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

        if run_id is not None:
            def cancel_callback() -> bool:
                return cancellation_requested(run_id)

            def progress_callback(event_type: str, details: dict[str, Any]) -> None:
                relay_progress(event_type, details)

        trainer_options: dict[str, Any] = {}
        if feature_selection_config is not None:
            trainer_options["feature_selection_config"] = feature_selection_config
        trainer_options["preprocessing_config"] = preprocessing_config
        trainer_options.update(training_controls)
        # Split values are row data: never persist them in run state.
        training_controls.pop("split_values", None)
        feature_selection_execution = None
        feature_selection_shadow = None
        if feature_selection_auto_enabled and auto_policy_resolution is not None:
            attempts = auto_policy_attempts
            training, selector_totals = _run_selector_attempt_plan(
                auto_policy_attempt_plan,
                X=X,
                y=y,
                preprocessor=preprocessor,
                task_type=task_type,
                target_is_categorical=target_is_categorical,
                target_name=target,
                cancel_callback=cancel_callback,
                relay_progress=relay_progress,
                run_id=run_id,
                trainer_options=trainer_options,
                training_function=training_function,
                attempts=attempts,
                log_label="Automatic Feature Selection",
                compare_with_baseline=True,
            )
            actual_feature_selection = training.get("feature_selection") or {}
            actual_applied = bool(actual_feature_selection.get("enabled"))
            baseline_comparison = training.get(
                "feature_selection_baseline_comparison"
            )
            if actual_applied:
                outcome = "selector_applied"
            elif (
                isinstance(baseline_comparison, dict)
                and baseline_comparison.get("selected") == "baseline"
            ):
                outcome = "baseline_better_than_selector"
            elif attempts and any(item["status"] == "selector_failed" for item in attempts):
                outcome = "baseline_after_selection_failures"
            elif auto_policy_resolution.policy_rule_id in {"R0", "R1"}:
                outcome = "no_selection_required"
            else:
                outcome = "baseline_policy"
            feature_details = _auto_policy_feature_summary(training)
            policy_record = auto_policy_resolution.to_dict()
            policy_record["source"] = "simple_agent_auto_policy"
            # The resolver proposal is never applied by itself; only now, with
            # a fitted selector record, may the persisted copy claim applied.
            policy_record["applied"] = actual_applied
            feature_selection_execution = {
                "schema_version": 1,
                "source": "simple_agent_auto_policy",
                "policy": policy_record,
                "resolver_execution_seconds": resolver_execution_seconds,
                "attempts": attempts,
                "outcome": outcome,
                "baseline_comparison": baseline_comparison,
                "effective": {
                    "applied": actual_applied,
                    "method": actual_feature_selection.get("method"),
                    "configuration": actual_feature_selection.get("configuration"),
                    **feature_details,
                },
                "selector_timing": selector_totals,
                "dataset_fingerprint": auto_policy_fingerprint,
            }
            training["feature_selection_execution"] = feature_selection_execution
        elif recommendation_plan is not None:
            # Advanced approved recommendation: execute exactly the approved
            # configuration, then only the planned fallback chain the owner
            # saw at approval, baseline last. Every attempt is recorded;
            # fallback is explicit in the outcome, never silent.
            attempts = recommendation_attempts
            training, selector_totals = _run_selector_attempt_plan(
                list(recommendation_plan["attempts"]),
                X=X,
                y=y,
                preprocessor=preprocessor,
                task_type=task_type,
                target_is_categorical=target_is_categorical,
                target_name=target,
                cancel_callback=cancel_callback,
                relay_progress=relay_progress,
                run_id=run_id,
                trainer_options=trainer_options,
                training_function=training_function,
                attempts=attempts,
                log_label="Approved Feature Selection recommendation",
            )
            actual_feature_selection = training.get("feature_selection") or {}
            actual_applied = bool(actual_feature_selection.get("enabled"))
            fallback_used = any(
                item["status"] == "selector_failed" for item in attempts
            )
            if actual_applied and fallback_used:
                outcome = "selector_applied_after_fallback"
            elif actual_applied:
                outcome = "selector_applied"
            elif fallback_used:
                outcome = "baseline_after_selection_failures"
            elif recommendation_plan.get("configuration") is None:
                outcome = "no_selection_required"
            else:
                outcome = "baseline_approved"
            feature_details = _auto_policy_feature_summary(training)
            feature_selection_execution = {
                "schema_version": 1,
                "source": "advanced_recommendation",
                "recommendation_id": recommendation_plan.get("recommendation_id"),
                "request_mode": recommendation_plan.get("request_mode"),
                "policy": {
                    "config": recommendation_plan.get("configuration"),
                    "source": "advanced_recommendation",
                    "policy_rule_id": recommendation_plan.get("policy_rule_id"),
                    "policy_version": recommendation_plan.get("policy_version"),
                    "applied": actual_applied,
                    "fallback_plan": recommendation_plan.get(
                        "planned_fallback_chain", []
                    ),
                    "decision_reason": recommendation_plan.get("decision_reason"),
                },
                "attempts": attempts,
                "outcome": outcome,
                "fallback_used": fallback_used,
                "effective": {
                    "applied": actual_applied,
                    "method": actual_feature_selection.get("method"),
                    "configuration": actual_feature_selection.get("configuration"),
                    **feature_details,
                },
                "selector_timing": selector_totals,
                "dataset_fingerprint": recommendation_plan.get(
                    "dataset_fingerprint"
                ),
                "benchmark_provenance": (
                    recommendation_plan.get("provenance")
                    if isinstance(recommendation_plan.get("provenance"), dict)
                    and recommendation_plan["provenance"].get("source")
                    == "feature_selection_benchmark"
                    else None
                ),
            }
            training["feature_selection_execution"] = feature_selection_execution
        elif feature_selection_opted_out:
            # The user refused selection: baseline pipeline, no Auto, and
            # no shadow proposal either — the refusal is the record.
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
            feature_selection_execution = {
                "schema_version": 1,
                "source": "simple_agent_auto_policy",
                "policy": dict(auto_policy_record["policy"]) if auto_policy_record else {},
                "opt_out": feature_selection_opt_out,
                "attempts": [],
                "outcome": "opted_out",
                "effective": {
                    "applied": False,
                    "method": None,
                    "configuration": None,
                    "feature_mapping_available": False,
                    "selected_original_feature_names": [],
                    "excluded_original_feature_names": [],
                    "transformed_selected_feature_names": [],
                    "selected_feature_count": None,
                    "excluded_feature_count": 0,
                },
                "dataset_fingerprint": auto_policy_fingerprint,
            }
            training["feature_selection_execution"] = feature_selection_execution
        else:
            # P0 Shadow: whenever the Simple Auto policy is not actually
            # applying a selector (manual config, Advanced, Standard, ...),
            # record what the policy would have proposed. The trainer
            # resolves it read-only on the training partition; it never
            # enters the pipeline and cannot change results or metrics.
            trainer_options["feature_selection_shadow_request"] = {
                "cv_folds": training_controls.get("cv_folds", 3),
                "manual_feature_selection_configured": (
                    feature_selection_config is not None
                ),
                "dataset_fingerprint": _shadow_fingerprint(df, session_dir),
            }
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
            shadow_record = training.get("feature_selection_shadow")
            feature_selection_shadow = (
                shadow_record if isinstance(shadow_record, dict) else None
            )
    except trainer_mod.TrainingCancelled:
        if auto_policy_record is not None:
            # The pre-training decision stays on the run; only its status
            # moves, with the attempts that actually happened.
            try:
                _persist_auto_policy_record(db, run, {
                    **auto_policy_record,
                    "status": "cancelled",
                    "attempts": auto_policy_attempts,
                })
            except Exception:
                logger.warning(
                    "Could not update the Auto Feature Selection record after cancellation."
                )
        if recommendation_record is not None:
            try:
                _persist_run_config_record(
                    db,
                    run,
                    "feature_selection_recommendation_execution",
                    {
                        **recommendation_record,
                        "status": "cancelled",
                        "attempts": recommendation_attempts,
                    },
                )
            except Exception:
                logger.warning(
                    "Could not update the approved Feature Selection record after cancellation."
                )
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
    except Exception as exc:
        if auto_policy_record is not None:
            try:
                _persist_auto_policy_record(db, run, {
                    **auto_policy_record,
                    "status": "failed",
                    "attempts": auto_policy_attempts,
                    "error_type": type(exc).__name__,
                })
            except Exception:
                logger.warning(
                    "Could not update the Auto Feature Selection record after failure."
                )
        if recommendation_record is not None:
            try:
                _persist_run_config_record(
                    db,
                    run,
                    "feature_selection_recommendation_execution",
                    {
                        **recommendation_record,
                        "status": "failed",
                        "attempts": recommendation_attempts,
                        "error_type": type(exc).__name__,
                    },
                )
            except Exception:
                logger.warning(
                    "Could not update the approved Feature Selection record after failure."
                )
        raise

    if auto_policy_record is not None and feature_selection_execution is not None:
        # Replace the planned record with the actual outcome, keeping the
        # planned fallback chain and pre-training provenance link.
        try:
            _persist_auto_policy_record(db, run, {
                **auto_policy_record,
                "status": "completed",
                "outcome": feature_selection_execution.get("outcome"),
                "attempts": feature_selection_execution.get("attempts", []),
                "execution": feature_selection_execution,
            })
        except Exception:
            logger.warning(
                "Could not update the Auto Feature Selection record after training; "
                "the pre-training decision remains on the run."
            )

    if recommendation_record is not None and feature_selection_execution is not None:
        try:
            _persist_run_config_record(
                db,
                run,
                "feature_selection_recommendation_execution",
                {
                    **recommendation_record,
                    "status": "completed",
                    "outcome": feature_selection_execution.get("outcome"),
                    "fallback_used": feature_selection_execution.get("fallback_used"),
                    "attempts": feature_selection_execution.get("attempts", []),
                    "execution": feature_selection_execution,
                },
            )
        except Exception:
            logger.warning(
                "Could not update the approved Feature Selection record after training; "
                "the pre-training plan remains on the run."
            )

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
    # The report/notebook for this run must cite the target and the resolved
    # selector configuration that actually executed, never later session
    # settings. ``feature_selection_config`` is the input configuration of
    # the effective attempt (manual, Auto, or approved recommendation), or
    # None when the baseline produced the model.
    state["target_column"] = target
    # Record the exact feature columns training consumed so the portable
    # notebook can reproduce this run; without them export must refuse
    # rather than guess every non-target column (which could leak).
    state["feature_columns"] = list(X.columns)
    if feature_selection_execution is not None:
        state["feature_selection_config"] = next(
            (
                attempt["configuration"]
                for attempt in feature_selection_execution.get("attempts", [])
                if attempt.get("final_effective_method")
                and attempt.get("configuration")
            ),
            None,
        )
    else:
        state["feature_selection_config"] = feature_selection_config
    # This per-session document reflects the latest run: exactly one of the
    # Auto execution record or the Shadow record describes its policy, and a
    # stale record from a previous run must never survive.
    if feature_selection_execution is not None:
        state["feature_selection_execution"] = feature_selection_execution
    else:
        state.pop("feature_selection_execution", None)
    if feature_selection_shadow is not None:
        state["feature_selection_shadow"] = feature_selection_shadow
    else:
        state.pop("feature_selection_shadow", None)
    create_operation_fn = _port(context, "create_operation", create_operation)
    for operation in preprocessing_operations:
        # Tag the operation with its run so a later report regeneration can
        # scope operations to that run instead of the whole session.
        details = (
            {**operation, "run_id": str(run_id)}
            if run_id is not None and isinstance(operation, dict)
            else operation
        )
        create_operation_fn(
            db,
            session_id=session_id,
            op_type=operation.get("type", "preprocessing_decision"),
            details=details,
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
    # ML-17: permutation importance mean + std persist with the run.
    state["feature_importances"] = training.get("feature_importances", {})
    state["feature_importance_std"] = training.get("feature_importance_std", {})
    state["baseline_fallback"] = bool(training.get("baseline_fallback"))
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
        # Run-scoped report inputs captured at training time: the profile and
        # findings computed for this run's target/task, and this run's
        # preprocessing operations. Regenerating an old report must not pick
        # up a later run's EDA summary, profile, or session operations.
        save_report_training_state(
            session_id,
            run_id,
            {
                **state,
                "report_figures": report_figures,
                "eda_summary": {
                    "profile": profile.model_dump(mode="json"),
                    "important_findings": profile.warnings[:12],
                    "target": target,
                    "task_type": task_type,
                },
                "dataset_profile": profile.model_dump(mode="json"),
                "operations": [
                    {
                        "type": operation.get("type", "preprocessing_decision"),
                        "details": operation,
                    }
                    for operation in preprocessing_operations
                    if isinstance(operation, dict)
                ],
            },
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
        **(
            {"feature_selection_execution": feature_selection_execution}
            if feature_selection_execution is not None
            else {}
        ),
        **(
            {"feature_selection_shadow": feature_selection_shadow}
            if feature_selection_shadow is not None
            else {}
        ),
        "preprocessing_config": training.get(
            "preprocessing_config", preprocessing_config
        ),
    }
    if model_manifest is not None:
        artifact_bundle["model_manifest"] = model_manifest
    joblib.dump(artifact_bundle, model_artifact_path)
    sign_artifact(
        model_artifact_path,
        kind="supervised_model",
        metadata={
            "task_type": task_type,
            "session_id": str(session.id),
            "run_id": str(run.id),
            "owner_id": str(session.user_id),
        },
    )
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
                **(
                    {"feature_selection_execution": feature_selection_execution}
                    if feature_selection_execution is not None
                    else {}
                ),
                **(
                    {"feature_selection_shadow": feature_selection_shadow}
                    if feature_selection_shadow is not None
                    else {}
                ),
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
            **(
                {"feature_selection_execution": feature_selection_execution}
                if feature_selection_execution is not None
                else {}
            ),
            **(
                {"feature_selection_shadow": feature_selection_shadow}
                if feature_selection_shadow is not None
                else {}
            ),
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
                # Never document feature_selection=None for a run where the
                # Auto policy actually fitted a selector: record the
                # effective configuration that produced this model.
                "feature_selection": (
                    next(
                        (
                            attempt["configuration"]
                            for attempt in feature_selection_execution.get("attempts", [])
                            if attempt.get("final_effective_method")
                            and attempt.get("configuration")
                        ),
                        {
                            "method": feature_selection_execution["effective"].get("method"),
                            **(feature_selection_execution["effective"].get("configuration") or {}),
                        },
                    )
                    if feature_selection_execution is not None
                    and feature_selection_execution.get("effective", {}).get("applied")
                    # An execution record with no applied selector means the
                    # baseline produced this model (opt-out, policy, or an
                    # approved plan that fell back to baseline): document
                    # None, not the approved-but-unused configuration.
                    else None
                    if feature_selection_execution is not None
                    else feature_selection_config
                ),
                **({"feature_selection_result": feature_selection}
                   if feature_selection.get("method") == "sfs" else {}),
                **(
                    {"feature_selection_execution": feature_selection_execution}
                    if feature_selection_execution is not None
                    else {}
                ),
                **(
                    {"feature_selection_shadow": feature_selection_shadow}
                    if feature_selection_shadow is not None
                    else {}
                ),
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
        "feature_selection_config": state.get("feature_selection_config"),
        **(
            {"feature_selection_execution": feature_selection_execution}
            if feature_selection_execution is not None
            else {}
        ),
        **(
            {"feature_selection_shadow": feature_selection_shadow}
            if feature_selection_shadow is not None
            else {}
        ),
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
