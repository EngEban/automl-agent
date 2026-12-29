"""Celery task: full analysis pipeline."""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

import joblib
from celery.exceptions import Retry
from sqlalchemy import select

from app.core.artifact_signing import sign_artifact
from app.config.settings import settings
from app.core.data_loader import DataSourceTimeout, describe, load_from_path, load_from_url
from app.core.model_selector import is_categorical_target_schema
from app.core.memory import estimate_dataframe_memory
from app.core.trainer import TrainingCancelled, train_and_evaluate
from app.db import crud
from app.db.models import AnalysisRun, Artifact
from app.db.session import SessionLocal
from app.schemas.reports import ReportMode
from app.schemas.execution_configuration import ExecutionNeedsInput
from app.services.report_training_state import save_report_training_state
from app.services.core_execution_service import (
    generate_standard_report as generate_report_safely,
    run_training_evaluation,
)
from app.services.execution_configuration import (
    adapt_legacy_analysis_options,
    validate_execution_configuration,
)
from app.services.session_service import persist_legacy_analysis_dataset
from app.services.run_lease import RunExecutionLease
from app.services.run_service import (
    claim_run,
    emit_event,
    is_cancellation_requested,
    schedule_run_retry,
)
from app.workflows.tabular_workflow import TabularWorkflow
from app.worker.worker import celery_app

logger = logging.getLogger(__name__)
MAX_DATA_SOURCE_TIMEOUT_RETRIES = 2


def _check_legacy_cancellation(run_id: str) -> None:
    if is_cancellation_requested(run_id):
        raise TrainingCancelled("Analysis stopped at a safe cancellation checkpoint.")


def _claim_legacy_analysis(
    task_id: str,
    execution_attempt_id: str | None = None,
) -> tuple[str, str, str, RunExecutionLease] | None:
    """Atomically claim a queued legacy run.

    Returns None for duplicate delivery or any state that is no longer queued.
    """
    if not task_id:
        raise RuntimeError("The analysis task has no ownership record.")

    db = SessionLocal()
    try:
        run = crud.get_run_by_task_id(db, task_id)
        if run is None:
            raise RuntimeError("The analysis task has no ownership record.")

        session = crud.get_session(db, run.session_id)
        if session is None or str(session.user_id) != str(run.requested_by):
            raise RuntimeError("The analysis task ownership record is invalid.")

        if run.status != "queued":
            return None
        attempt_id = execution_attempt_id or uuid.uuid4().hex
        lease = RunExecutionLease(run.id, task_id, attempt_id)
        if not lease.acquire():
            return None

        run, claimed = claim_run(
            db,
            run.id,
            execution_attempt_id=attempt_id,
        )
        if run is None:
            lease.close()
            raise RuntimeError("The analysis task has no ownership record.")
        if not claimed:
            lease.close()
            return None

        lease.start_heartbeat()

        session.status = "running"
        db.commit()
        return str(session.id), str(session.user_id), str(run.id), lease
    except Exception:
        db.rollback()
        if "lease" in locals():
            lease.close()
        raise
    finally:
        db.close()


def _update_legacy_progress(task_id: str, step: str, progress: int) -> None:
    """Update progress only while the run is still active; never revive a cancelled run."""
    db = SessionLocal()
    try:
        run = crud.get_run_by_task_id(db, task_id)
        if run is None:
            return
        emit_event(
            db,
            run.id,
            "step.progress",
            step=step,
            progress=progress,
            message=f"Analysis is {step.replace('_', ' ')}.",
            payload={"legacy_analysis": True},
        )
    except Exception:
        db.rollback()
        logger.warning("Could not persist legacy analysis progress")
    finally:
        db.close()


def _finish_legacy_analysis(
    task_id: str,
    *,
    status: str,
    target_column: str | None = None,
    task_type: str | None = None,
) -> str | None:
    """Finish a run through the same locked lifecycle path used by Agent tasks."""
    db = SessionLocal()
    try:
        run = db.scalars(
            select(AnalysisRun)
            .where(AnalysisRun.task_id == task_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).first()
        if run is None:
            return None
        if run.status in {"succeeded", "partially_completed", "failed", "cancelled"}:
            return run.status

        if run.status == "cancelling":
            status = "cancelled"
        cancelled = status == "cancelled" or (
            status == "failed" and run.status == "cancelling"
        )
        event_type = (
            "run.succeeded"
            if status == "succeeded"
            else "run.cancelled"
            if cancelled
            else "run.failed"
        )
        message = (
            "Analysis completed."
            if status == "succeeded"
            else "Analysis was cancelled."
            if cancelled
            else "Analysis failed. Check server logs for details."
        )
        emit_event(
            db,
            run.id,
            event_type,
            step="finished" if status == "succeeded" else "cancelled" if cancelled else "failed",
            progress=100 if status == "succeeded" else int(run.progress_percent or 0),
            message=message,
            payload=(
                {}
                if status == "succeeded" or cancelled
                else {"error_code": "analysis_failed"}
            ),
        )
        db.refresh(run)
        if run.status not in {"succeeded", "failed", "cancelled"}:
            return run.status

        session = crud.get_session(db, run.session_id)
        if (
            session is None
            or str(session.user_id) != str(run.requested_by)
        ):
            db.rollback()
            logger.warning("Could not update legacy session state: ownership mismatch")
            return run.status

        session.status = (
            "completed"
            if run.status == "succeeded"
            else "cancelled"
            if run.status == "cancelled"
            else "failed"
        )
        if target_column is not None:
            session.target_column = target_column
        if task_type is not None:
            session.task_type = task_type
        db.commit()
        return run.status
    except Exception:
        db.rollback()
        logger.warning("Could not persist legacy analysis completion state")
        raise
    finally:
        db.close()


def _cleanup_cancelled_outputs(
    task_id: str,
    *,
    model_path: Path | None,
    report_result: dict | None,
) -> None:
    """Remove generated files and registrations when cancellation wins."""
    paths: list[tuple[str, Path]] = []
    if model_path is not None:
        paths.append(("model", model_path))
    if isinstance(report_result, dict):
        for key in ("pdf_path", "html_path", "metadata_path"):
            value = report_result.get(key)
            if isinstance(value, str) and value:
                paths.append(("report", Path(value)))

    contained: list[tuple[str, Path]] = []
    for artifact_type, path in paths:
        root = settings.MODEL_DIR if artifact_type == "model" else settings.REPORT_DIR
        try:
            resolved_root = Path(root).resolve()
            resolved_path = path.resolve()
            resolved_path.relative_to(resolved_root)
        except (OSError, RuntimeError, TypeError, ValueError):
            logger.warning(
                "Could not clean cancelled legacy %s output outside its storage directory",
                artifact_type,
            )
            continue
        contained.append((artifact_type, resolved_path))

    if not contained:
        return

    db = SessionLocal()
    try:
        run = crud.get_run_by_task_id(db, task_id)
        if run is not None:
            session = crud.get_session(db, run.session_id)
            if session is not None and str(session.user_id) == str(run.requested_by):
                for artifact in crud.list_artifacts(db, session.id):
                    for artifact_type, path in contained:
                        if artifact.artifact_type != artifact_type:
                            continue
                        try:
                            if Path(artifact.file_path).resolve() == path:
                                db.delete(artifact)
                        except (OSError, RuntimeError, TypeError, ValueError):
                            continue
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Could not remove cancelled legacy artifact registrations")
        raise
    finally:
        db.close()

    for _artifact_type, path in contained:
        try:
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".sig.json").unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove cancelled legacy artifact file")
            raise


def _record_legacy_artifact(
    task_id: str,
    artifact_type: str,
    file_path: Path,
    metadata: dict | None = None,
) -> None:
    """Persist a generated artifact against the run's owned session."""
    allowed_root = settings.MODEL_DIR if artifact_type == "model" else settings.REPORT_DIR
    try:
        root = Path(allowed_root).resolve()
        resolved = Path(file_path).resolve()
        resolved.relative_to(root)
        if not resolved.is_file():
            return

        db = SessionLocal()
        try:
            run = crud.get_run_by_task_id(db, task_id)
            if run is None:
                return

            session = crud.get_session(db, run.session_id)
            if session is None or str(session.user_id) != str(run.requested_by):
                return

            existing = [
                artifact
                for artifact in crud.list_artifacts(db, session.id)
                if artifact.artifact_type == artifact_type
                and Path(artifact.file_path).resolve() == resolved
            ]
            if not existing:
                db.add(
                    Artifact(
                        session_id=session.id,
                        artifact_type=artifact_type,
                        file_path=str(resolved),
                        meta={"legacy_analysis": True, **(metadata or {})},
                    )
                )
                db.commit()
        finally:
            db.close()
    except (OSError, RuntimeError, ValueError):
        logger.warning("Legacy %s artifact was outside its storage directory", artifact_type)
    except Exception as exc:
        logger.warning(
            "Could not register legacy %s artifact (error_type=%s)",
            artifact_type,
            type(exc).__name__,
        )


@celery_app.task(bind=True, name="analyze_dataset", soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS, time_limit=max(settings.CELERY_TASK_TIME_LIMIT_SECONDS, settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10))
def analyze_dataset(
    self,
    source_type: str,
    source: str,
    target_column: str | None = None,
    report_mode: ReportMode = "standard",
) -> dict:
    """Run the legacy full-dataset analysis pipeline.

    source_type must be "upload" (local file path) or "url".
    """
    task_id = str(self.request.id or "")
    session_id: str | None = None
    lease: RunExecutionLease | None = None
    model_path: Path | None = None
    report_result: dict | None = None

    try:
        attempt_id = uuid.uuid4().hex
        claim = _claim_legacy_analysis(task_id, attempt_id)
        if claim is None:
            return {"status": "already_running", "task_id": task_id}

        session_id, owner_id, run_id, lease = claim

        if source_type not in {"upload", "url"}:
            raise ValueError("source_type must be either 'upload' or 'url'.")
        if not source:
            raise ValueError("A dataset source is required.")

        self.update_state(state="PROGRESS", meta={"step": "loading", "progress": 5})
        _update_legacy_progress(task_id, "loading", 5)
        df = load_from_url(source) if source_type == "url" else load_from_path(source)

        with SessionLocal() as db:
            persist_legacy_analysis_dataset(db, session_id=session_id, df=df)

        self.update_state(
            state="PROGRESS",
            meta={"step": "detecting_target", "progress": 12},
        )
        _update_legacy_progress(task_id, "detecting_target", 12)
        legacy_options = adapt_legacy_analysis_options(
            {"target_column": target_column, "report_mode": report_mode}
        )
        execution_configuration = validate_execution_configuration(
            session_id,
            legacy_options,
            df,
        )
        if isinstance(execution_configuration, ExecutionNeedsInput):
            raise ValueError(execution_configuration.error)
        target = execution_configuration.target_column
        report_mode = execution_configuration.report_mode

        with SessionLocal() as db:
            session = crud.get_session(db, session_id)
            if session is not None and str(session.user_id) == owner_id:
                session.target_column = target
                db.commit()
            else:
                raise RuntimeError("The analysis session is no longer available.")

        self.update_state(
            state="PROGRESS",
            meta={"step": "preprocessing", "progress": 40},
        )
        _update_legacy_progress(task_id, "preprocessing", 40)
        prepared = TabularWorkflow().prepare_training_data(df, target)
        X = prepared.X
        y = prepared.y
        target_ops = prepared.target_operations
        preprocessor = prepared.preprocessor
        prep_ops = prepared.preprocessing_operations

        self.update_state(
            state="PROGRESS",
            meta={"step": "task_detection", "progress": 45},
        )
        _update_legacy_progress(task_id, "task_detection", 45)
        target_is_categorical = is_categorical_target_schema(df[target])
        self.update_state(state="PROGRESS", meta={"step": "training", "progress": 55})
        _update_legacy_progress(task_id, "training", 55)
        _check_legacy_cancellation(run_id)
        # Share the deterministic Core boundary while retaining this worker's
        # task-ID artifact, lease, retry, and legacy Artifact persistence rules.
        training = run_training_evaluation(
            X,
            y,
            preprocessor,
            (
                "auto"
                if execution_configuration.task_type_source == "inferred"
                else execution_configuration.task_type
            ),
            target_is_categorical=target_is_categorical,
            target_name=target,
            cancel_check=lambda: is_cancellation_requested(run_id),
            trainer=train_and_evaluate,
        )
        _check_legacy_cancellation(run_id)
        task_type = training["task_type"]

        with SessionLocal() as db:
            session = crud.get_session(db, session_id)
            if session is not None and str(session.user_id) == owner_id:
                session.task_type = task_type
                db.commit()
            else:
                raise RuntimeError("The analysis session is no longer available.")

        source_memory = estimate_dataframe_memory(df)
        memory_summary = dict(training.get("memory_summary") or {})
        memory_summary.update(
            {
                "source_dataset": source_memory,
                "dataset_warning_threshold_mb": int(
                    settings.DATASET_MEMORY_WARNING_MB
                ),
                "dataset_warning": (
                    source_memory["bytes"]
                    > settings.DATASET_MEMORY_WARNING_MB * 1024 * 1024
                ),
                "full_memory_loading": True,
            }
        )
        training["memory_summary"] = memory_summary
        target_encoder = training.get("target_encoder")
        all_ops = target_ops + prep_ops + training.get("preprocessing_operations", [])

        # Full-dataset EDA is descriptive only and runs after evaluation, once
        # Task 07 has resolved the task type from the training partition.
        _check_legacy_cancellation(run_id)
        self.update_state(state="PROGRESS", meta={"step": "eda", "progress": 75})
        _update_legacy_progress(task_id, "eda", 75)
        eda = TabularWorkflow().run_eda(df, target, task_type=task_type)
        eda["figures"]["model_comparison"] = training["comparison_chart"]
        report_loading_metadata = (
            dict(df.attrs.get("loading_metadata", {}))
            if isinstance(df.attrs.get("loading_metadata"), dict)
            else {}
        )
        save_report_training_state(
            session_id,
            run_id,
            {
                "results": training.get("results", []),
                "best_model": training.get("best_model_name"),
                "best_score": training.get("best_score"),
                "metric": training.get("metric"),
                "metric_names": training.get("metric_names", []),
                "cv_selection_score": training.get(
                    "cv_selection_score", training.get("best_score")
                ),
                "selection_metric": training.get(
                    "selection_metric", training.get("metric")
                ),
                "evaluation": training.get("evaluation"),
                "final_test_metrics": training.get("final_test_metrics"),
                "preprocessing_operations": training.get(
                    "preprocessing_operations", []
                ),
                "feature_selection": training.get("feature_selection", {}),
                "memory_summary": memory_summary,
                "training_failures": training.get("failures", []),
                "training_controls": training.get("training_controls", {}),
                "preprocessing_config": training.get(
                    "preprocessing_config", prepared.preprocessing_config
                ),
                "loading_metadata": report_loading_metadata,
                "tuning_params": training.get("tuning_params", {}),
                "task_type": task_type,
                "target_column": target,
                "report_figures": {
                    **(
                        {"model_comparison": training["comparison_chart"]}
                        if training.get("comparison_chart")
                        else {}
                    ),
                    **(
                        {"feature_importance": training["importance_chart"]}
                        if training.get("importance_chart")
                        else {}
                    ),
                    **(
                        training["extra_charts"]
                        if isinstance(training.get("extra_charts"), dict)
                        else {}
                    ),
                },
            },
        )

        _check_legacy_cancellation(run_id)
        self.update_state(
            state="PROGRESS",
            meta={"step": "saving_model", "progress": 85},
        )
        _update_legacy_progress(task_id, "saving_model", 85)
        settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = settings.MODEL_DIR / f"{task_id}.pkl"
        temporary_model_path = model_path.with_suffix(model_path.suffix + ".tmp")
        try:
            joblib.dump(
                {
                    "artifact_format_version": 1,
                    "pipeline": training["best_model"],
                    "target_encoder": target_encoder,
                    "task_type": task_type,
                    "input_columns": list(X.columns),
                },
                temporary_model_path,
            )
            temporary_model_path.replace(model_path)
            sign_artifact(
                model_path, kind="supervised_model",
                metadata={"task_id": str(task_id)},
            )
        finally:
            if temporary_model_path.exists():
                temporary_model_path.unlink()

        _check_legacy_cancellation(run_id)
        _record_legacy_artifact(task_id, "model", model_path)

        _check_legacy_cancellation(run_id)
        self.update_state(
            state="PROGRESS",
            meta={"step": "generating_report", "progress": 92},
        )
        _update_legacy_progress(task_id, "generating_report", 92)
        storage_id = uuid.uuid4().hex
        report_result = generate_report_safely(
            report_id=task_id,
            storage_id=storage_id,
            analysis_id=task_id,
            report_mode=report_mode,
            session_id=session_id,
            expected_user_id=owner_id,
            run_id=run_id,
            data=describe(df),
            eda=eda,
            operations=all_ops,
            training=training,
            task_type=task_type,
            target_column=target,
        )
        _check_legacy_cancellation(run_id)

        # Check and register each report format independently. A valid HTML
        # report should not be ignored just because the PDF was not generated.
        valid_report_paths: list[Path] = []
        for artifact in (report_result.get("pdf_path"), report_result.get("html_path")):
            if not artifact:
                continue
            try:
                resolved = Path(str(artifact)).resolve()
                resolved.relative_to(Path(settings.REPORT_DIR).resolve())
            except (OSError, RuntimeError, ValueError):
                continue
            if resolved.is_file():
                valid_report_paths.append(resolved)

        report_artifact_exists = bool(valid_report_paths)
        report_status = (
            "success"
            if report_result.get("status") == "success" and report_artifact_exists
            else "failed"
        )
        if report_result.get("status") == "success" and not report_artifact_exists:
            report_result = {
                **report_result,
                "status": "failed",
                "error_code": "report_artifact_missing",
                "message": "The analysis completed, but no report artifact was found.",
            }

        for report_artifact in valid_report_paths:
            _record_legacy_artifact(
                task_id,
                "report",
                report_artifact,
                metadata={
                    "format": report_artifact.suffix.removeprefix("."),
                    "pdf_available": report_artifact.suffix.casefold() == ".pdf",
                    "report_mode": report_result.get("report_mode", report_mode),
                    "generator": report_result.get("generator"),
                    "generation_status": report_status,
                    "report_type": report_result.get("report_type"),
                    "storage_id": report_result.get("storage_id") or storage_id,
                    "run_id": run_id,
                    "generated_at": report_result.get("generated_at"),
                },
            )

        if not lease.renew_once():
            raise RuntimeError("The run execution lease was lost.")
        final_status = _finish_legacy_analysis(
            task_id,
            status="succeeded",
            target_column=target,
            task_type=task_type,
        )
        if final_status == "cancelled":
            _cleanup_cancelled_outputs(
                task_id,
                model_path=model_path,
                report_result=report_result,
            )
            return {"status": "cancelled", "task_id": task_id}

        return {
            "status": "success",
            "analysis_status": "success",
            "report_status": report_status,
            "report": report_result,
            "report_path": report_result.get("pdf_path"),
            "model_path": str(model_path),
            "best_model": training["best_model_name"],
            "task_type": task_type,
            "target_column": target,
            "memory_summary": memory_summary,
            "loading_metadata": dict(df.attrs.get("loading_metadata", {})),
        }

    except Retry:
        # Celery's retry signal is control flow; it must not become run.failed.
        raise
    except TrainingCancelled:
        if lease is None or not lease.renew_once():
            raise RuntimeError("The run execution lease was lost during cancellation.") from None
        final_status = _finish_legacy_analysis(task_id, status="cancelled")
        _cleanup_cancelled_outputs(
            task_id,
            model_path=model_path,
            report_result=report_result,
        )
        if final_status != "cancelled":
            raise RuntimeError("The legacy analysis could not be finalized as cancelled.") from None
        return {"status": "cancelled", "task_id": task_id}
    except Exception as exc:
        retry_number = None
        if isinstance(exc, DataSourceTimeout) and session_id is not None and lease is not None:
            try:
                with SessionLocal() as db:
                    retry_number = schedule_run_retry(
                        db,
                        run_id,
                        task_id,
                        lease.attempt_id,
                        max_retries=MAX_DATA_SOURCE_TIMEOUT_RETRIES,
                    )
            except Exception:
                logger.warning(
                    "Could not schedule transient data-source retry (run_id=%s)",
                    run_id,
                    exc_info=True,
                )

        if retry_number is not None:
            # The old token is finished before Celery can start the next
            # delivery. A failed release leaves the run queued and is not
            # converted to a terminal failure on uncertain lease data.
            if lease.close():
                raise self.retry(
                    exc=exc,
                    countdown=1,
                    max_retries=MAX_DATA_SOURCE_TIMEOUT_RETRIES,
                ) from exc
            logger.warning(
                "Transient retry is queued but its old lease could not be released (run_id=%s)",
                run_id,
            )
            raise

        if session_id is not None and lease is not None and lease.renew_once():
            final_status = _finish_legacy_analysis(
                task_id,
                status="failed",
            )
            if final_status == "cancelled":
                _cleanup_cancelled_outputs(
                    task_id,
                    model_path=model_path,
                    report_result=report_result,
                )
        logger.exception("Analysis failed (task_id=%s)", task_id)
        raise
    finally:
        if lease is not None:
            lease.close()
