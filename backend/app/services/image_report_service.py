"""Image classification reports inside the existing report structure.

A report is generated only from records saved with the run itself: the
dataset metadata snapshot, the recorded training config, and the
registered model version (metadata/evaluation/history).  Current UI or
session settings are never used to reconstruct an old run, and no image
bytes or filesystem paths are embedded.

The generated HTML (and PDF when the existing Chromium renderer is
available) is registered as an ordinary ``report`` artifact with
``meta.run_id`` set, so the existing report download endpoints serve it
exactly like tabular/targetless reports.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core import report_generator
from app.db import crud
from app.db.models import Experiment, ModelVersion
from app.services.image_contracts import (
    ImageContractError,
    parse_dataset_meta,
    parse_run_config,
)
from app.services.image_model_registry import (
    parse_image_config,
    parse_image_evaluation,
)
from app.services.image_contracts import parse_model_metadata

logger = logging.getLogger(__name__)


class ImageReportError(ValueError):
    """Report cannot be generated from the recorded facts (HTTP-ish)."""

    def __init__(self, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


def _model_version_for_run(
    db: DBSession, session_id: str, run_id: str
) -> ModelVersion | None:
    return db.scalars(
        select(ModelVersion)
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .where(
            Experiment.session_id == str(session_id),
            Experiment.run_id == str(run_id),
            ModelVersion.modality == "image",
        )
        .order_by(ModelVersion.version.desc())
    ).first()


def build_image_report_payload(
    db: DBSession, *, session: Any, run: Any
) -> dict[str, Any]:
    """Assemble the report payload strictly from recorded run facts."""
    config_json = run.config_json if isinstance(run.config_json, dict) else {}
    if config_json.get("execution_kind") != "image_classification":
        raise ImageReportError(
            "This run is not an image classification run."
        )
    try:
        config = parse_run_config(config_json)
    except ImageContractError as exc:
        raise ImageReportError(
            "The recorded image training configuration is unavailable, so "
            "a faithful report cannot be generated."
        ) from exc
    try:
        meta = parse_dataset_meta(session.dataset_meta)
        dataset = {
            "total_images": meta.total_images,
            "class_count": len(meta.classes),
            "classes": [
                {"name": entry.name, "count": entry.count}
                for entry in meta.classes
            ],
            "imbalance_ratio": meta.imbalance_ratio,
            "duplicate_group_count": meta.duplicate_group_count,
            "cross_class_duplicate_count": meta.cross_class_duplicate_count,
            "dataset_fingerprint": meta.dataset_fingerprint,
        }
    except ImageContractError:
        # The recorded config still pins classes + fingerprint; report
        # those and say counts are unavailable rather than inventing them.
        dataset = {
            "total_images": None,
            "class_count": len(config.class_names),
            "classes": [
                {"name": name, "count": None} for name in config.class_names
            ],
            "imbalance_ratio": None,
            "duplicate_group_count": 0,
            "cross_class_duplicate_count": 0,
            "dataset_fingerprint": config.dataset_fingerprint or "N/A",
        }

    version = _model_version_for_run(db, str(session.id), str(run.id))
    warnings: list[str] = []
    model: dict[str, Any] = {
        "architecture": config.architecture,
        "version": None,
        "lifecycle_status": "unregistered",
    }
    evaluation: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {
        "run_id": str(run.id),
        "seed": config.seed,
        "dataset_fingerprint": config.dataset_fingerprint,
        "pretrained_requested": config.pretrained,
        "pretrained_weights": config.pretrained_weights,
    }
    if version is None:
        warnings.append(
            "No registered model version was found for this run; model "
            "and evaluation sections reflect the recorded config only."
        )
    else:
        model.update(
            {
                "version": version.version,
                "lifecycle_status": version.lifecycle_status,
                "model_version_id": str(version.id),
            }
        )
        try:
            metadata = parse_model_metadata(version.schema_json)
            provenance.update(
                {
                    "checkpoint_format": metadata.checkpoint.format,
                    "checkpoint_sha256": metadata.checkpoint.sha256,
                    "checkpoint_epoch": metadata.checkpoint.epoch,
                    "best_metric_name": metadata.checkpoint.best_metric_name,
                    "best_metric_value": metadata.checkpoint.best_metric_value,
                    "pretrained_loaded": metadata.provenance.pretrained,
                    "library_versions": metadata.provenance.library_versions,
                }
            )
        except ImageContractError:
            warnings.append(
                "The registered model metadata no longer validates; "
                "checkpoint provenance is unavailable."
            )
        recorded_config = parse_image_config(
            version.parameters_json, None
        )
        if recorded_config is not None and recorded_config != config:
            warnings.append(
                "The model version config differs from the run config; "
                "this report shows the run's recorded configuration."
            )
        summary = parse_image_evaluation(version.metrics_json)
        if summary is not None:
            evaluation = summary.model_dump(mode="json")
        parameters = (
            version.parameters_json
            if isinstance(version.parameters_json, dict)
            else {}
        )
        training = parameters.get("image_training")
        if isinstance(training, dict):
            raw_history = training.get("history")
            if isinstance(raw_history, list):
                history = [
                    record for record in raw_history if isinstance(record, dict)
                ]
            provenance.update(
                {
                    "best_epoch": training.get("best_epoch"),
                    "stopped_early": training.get("stopped_early"),
                    "device": training.get("device"),
                    "effective_batch_size": training.get(
                        "effective_batch_size"
                    ),
                }
            )
    if not evaluation:
        warnings.append(
            "No held-out evaluation was recorded for this run."
        )
    return {
        "dataset_name": session.name,
        "dataset": dataset,
        "model": model,
        "config": config.model_dump(mode="json"),
        "evaluation": evaluation,
        "history": history,
        "provenance": provenance,
        "warnings": warnings,
    }


def generate_image_report(
    db: DBSession, *, session: Any, run: Any, user_id: str
) -> dict[str, Any]:
    """Generate + register an image report; same result shape as tabular.

    Returns the dict the artifacts report endpoint already consumes
    (``status``/``pdf_path``/``html_path``/``artifact_registered``/...).
    """
    if str(session.user_id) != str(user_id) or str(run.requested_by) != str(
        user_id
    ):
        raise ImageReportError("Session or analysis run not found.", 404)
    payload = build_image_report_payload(db, session=session, run=run)
    generated_at = datetime.now(timezone.utc).isoformat()
    storage_id = uuid.uuid4().hex
    try:
        pdf_path, html_path = report_generator.generate_image_report(
            storage_id, payload
        )
    except Exception:
        logger.exception(
            "Image report generation failed (run_id=%s)", run.id
        )
        return {
            "status": "failed",
            "pdf_path": None,
            "html_path": None,
            "artifact_registered": False,
            "artifact_id": None,
            "analysis_id": str(run.id),
            "generated_at": generated_at,
            "error_code": "report_generation_failed",
            "message": "The image report could not be generated.",
        }
    report_root = Path(settings.REPORT_DIR).resolve()
    for candidate in (pdf_path, html_path):
        if candidate is not None:
            Path(candidate).resolve().relative_to(report_root)
    primary = pdf_path or html_path
    artifact = crud.create_artifact(
        db,
        session_id=session.id,
        artifact_type="report",
        file_path=str(primary),
        meta={
            "run_id": str(run.id),
            "report_mode": "standard",
            "report_type": "image_classification",
            "generator": "image_report_generator",
            # Same generation_status vocabulary as tabular/targetless
            # reports, so list/latest projection is uniform (Gate 5).
            "generation_status": (
                "success" if pdf_path is not None else "html_only"
            ),
            "modality": "image",
            "architecture": payload["model"].get("architecture"),
            "model_version_id": payload["model"].get("model_version_id"),
            "html_path": str(html_path) if html_path else None,
            "pdf_available": pdf_path is not None,
            "generated_at": generated_at,
        },
    )
    return {
        "status": "success" if pdf_path is not None else "html_only",
        "pdf_path": str(pdf_path) if pdf_path else None,
        "html_path": str(html_path) if html_path else None,
        "artifact_registered": True,
        "artifact_id": str(artifact.id),
        "analysis_id": str(run.id),
        "generated_at": generated_at,
        "error_code": None,
        "message": None,
    }
