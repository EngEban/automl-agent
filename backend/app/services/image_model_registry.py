"""Registry-side access to image model versions (Phase 7).

Image models are ordinary ``ModelVersion`` rows with ``modality="image"``;
this module is the single place that turns such a row back into a usable
model, enforcing every check before any weights are touched:

- ownership (session owner *and* run requester, like the tabular
  registry; another user's model is indistinguishable from a missing one),
- the versioned metadata/config/evaluation contracts, cross-checked for
  architecture / class-order / preprocessing consistency,
- the checkpoint path contained under ``MODEL_DIR/image/<run_id>/`` with
  the exact recorded filename (no traversal, no symlink escape, no
  borrowing another run's checkpoint),
- recorded size and SHA-256 verified before loading, and
- ``state_dict``-only loading with ``weights_only=True`` — a checkpoint
  can never smuggle arbitrary pickled code into the process.

Nothing here imports torch at module level; the tabular registry stays
usable in environments without the torch wheels.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import AnalysisRun, Experiment, ModelVersion, Session
from app.schemas.image_classification import (
    ImageEvaluationSummary,
    ImageModelMetadata,
    ImageTrainingConfig,
)
from app.services.image_contracts import (
    ImageContractError,
    parse_model_metadata,
    parse_run_config,
)


class ImageModelError(ValueError):
    """Image model cannot be used; carries an HTTP-ish status for routes."""

    def __init__(self, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ImageModelRecord:
    """Validated registry facts for one image model version (no weights)."""

    model_version: ModelVersion
    experiment: Experiment
    session: Session
    run: AnalysisRun
    metadata: ImageModelMetadata
    config: ImageTrainingConfig | None
    evaluation: ImageEvaluationSummary | None

    @property
    def architecture(self) -> str:
        return self.metadata.architecture

    @property
    def class_names(self) -> list[str]:
        return list(self.metadata.class_names)


@dataclass
class LoadedImageModel:
    """A registry record plus its in-memory, eval-mode torch model."""

    record: ImageModelRecord
    model: Any
    checkpoint_path: Path
    device: str = "cpu"

    @property
    def class_names(self) -> list[str]:
        return self.record.class_names

    @property
    def architecture(self) -> str:
        return self.record.architecture


def parse_image_evaluation(
    metrics_json: dict[str, Any] | None,
) -> ImageEvaluationSummary | None:
    """Validated evaluation summary, or None when absent/invalid."""
    raw = (metrics_json or {}).get("image")
    if not isinstance(raw, dict):
        return None
    try:
        return ImageEvaluationSummary.model_validate(raw)
    except Exception:
        return None


def parse_image_config(
    parameters_json: dict[str, Any] | None,
    experiment_config: dict[str, Any] | None = None,
) -> ImageTrainingConfig | None:
    """Recorded training config from parameters, falling back to experiment."""
    for source in (parameters_json, experiment_config):
        if isinstance(source, dict) and isinstance(source.get("image"), dict):
            try:
                return parse_run_config(source)
            except ImageContractError:
                return None
    return None


def validate_image_record_consistency(
    metadata: ImageModelMetadata,
    config: ImageTrainingConfig | None,
    evaluation: ImageEvaluationSummary | None,
) -> None:
    """Cross-check the recorded contracts; drift means the row is corrupt."""
    if config is not None:
        if config.architecture != metadata.architecture:
            raise ImageModelError(
                "Recorded training config architecture does not match the "
                "registered model architecture."
            )
        if config.class_names and config.class_names != metadata.class_names:
            raise ImageModelError(
                "Recorded training config class order does not match the "
                "registered model classes."
            )
        if config.preprocessing != metadata.preprocessing:
            raise ImageModelError(
                "Recorded training preprocessing does not match the "
                "registered model preprocessing."
            )
        if (
            config.dataset_fingerprint
            and config.dataset_fingerprint
            != metadata.provenance.dataset_fingerprint
        ):
            raise ImageModelError(
                "Recorded dataset fingerprint does not match the model "
                "provenance."
            )
    if evaluation is not None and evaluation.class_names:
        if evaluation.class_names != metadata.class_names:
            raise ImageModelError(
                "Recorded evaluation class order does not match the "
                "registered model classes."
            )


def checkpoint_root_for_run(run_id: str) -> Path:
    """The only directory an image checkpoint for this run may live in."""
    return (Path(settings.MODEL_DIR) / "image" / str(run_id)).resolve()


def resolve_image_checkpoint_path(
    model_version: ModelVersion,
    run_id: str,
    metadata: ImageModelMetadata,
    *,
    verify_sha256: bool = True,
) -> Path:
    """Resolve and verify the checkpoint file for a registered image model.

    Raises :class:`ImageModelError` (409) for a missing file, a path
    outside the run's checkpoint directory, a filename/size mismatch, or
    a SHA-256 mismatch.  The stored ``artifact_uri`` is never trusted
    beyond being a candidate path inside the permitted root.
    """
    raw_uri = getattr(model_version, "artifact_uri", None)
    if not isinstance(raw_uri, str) or not raw_uri.strip():
        raise ImageModelError("The image model checkpoint is unavailable.")
    root = checkpoint_root_for_run(run_id)
    try:
        resolved = Path(raw_uri).resolve()
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ImageModelError(
            "The image model checkpoint path is invalid."
        ) from exc
    if resolved.name != metadata.checkpoint.filename:
        raise ImageModelError(
            "The image model checkpoint filename does not match its metadata."
        )
    if not resolved.is_file():
        raise ImageModelError("The image model checkpoint is unavailable.")
    size = resolved.stat().st_size
    if metadata.checkpoint.size_bytes and size != metadata.checkpoint.size_bytes:
        raise ImageModelError(
            "The image model checkpoint size does not match its metadata."
        )
    if size > settings.IMAGE_TRAIN_MAX_CHECKPOINT_MB * 1024 * 1024:
        raise ImageModelError(
            "The image model checkpoint exceeds the configured size limit."
        )
    if verify_sha256:
        digest = hashlib.sha256()
        with resolved.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != metadata.checkpoint.sha256:
            raise ImageModelError(
                "The image model checkpoint failed its SHA-256 integrity check."
            )
    return resolved


def image_checkpoint_available(
    model_version: ModelVersion,
    run_id: str,
    metadata: ImageModelMetadata | None,
) -> bool:
    """Cheap availability probe for registry listings (no hashing)."""
    if metadata is None:
        return False
    try:
        resolve_image_checkpoint_path(
            model_version, run_id, metadata, verify_sha256=False
        )
    except ImageModelError:
        return False
    return True


def _base_version(version: str) -> str:
    return version.split("+", 1)[0].strip()


def image_dependency_compatibility(
    metadata: ImageModelMetadata | None,
) -> tuple[str, dict[str, str]]:
    """Compare recorded torch/torchvision versions with this environment."""
    if metadata is None:
        return "incompatible", {}
    recorded = {
        key: value
        for key, value in metadata.provenance.library_versions.items()
        if isinstance(value, str) and value
    }
    if not recorded.get("torch") or not recorded.get("torchvision"):
        return "unverified", recorded
    for distribution in ("torch", "torchvision"):
        try:
            current = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            return "incompatible", recorded
        if _base_version(current) != _base_version(recorded[distribution]):
            return "incompatible", recorded
    return "verified", recorded


def _owner_scoped_image_row(
    db: DBSession, owner_id: str, model_version_id: str
):
    return db.execute(
        select(ModelVersion, Experiment, Session, AnalysisRun)
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .join(Session, Session.id == Experiment.session_id)
        .join(
            AnalysisRun,
            and_(
                AnalysisRun.id == Experiment.run_id,
                AnalysisRun.session_id == Experiment.session_id,
            ),
        )
        .where(
            ModelVersion.id == model_version_id,
            Session.user_id == owner_id,
            AnalysisRun.requested_by == owner_id,
        )
        .limit(1)
    ).first()


def get_image_model_record(
    db: DBSession,
    owner_id: str,
    model_version_id: str,
    *,
    require_active: bool = False,
) -> ImageModelRecord:
    """Owner-scoped, contract-validated record for an image model version.

    Raises 404 for a missing or other-owned version (indistinguishable),
    409 for a tabular version, an archived version when ``require_active``
    is set, or inconsistent recorded contracts.
    """
    row = _owner_scoped_image_row(db, str(owner_id), str(model_version_id))
    if row is None:
        raise ImageModelError("Model version not found.", 404)
    model_version, experiment, session, run = row
    if getattr(model_version, "modality", "tabular") != "image":
        raise ImageModelError(
            "This model version is not an image classification model."
        )
    if (
        require_active
        and getattr(model_version, "lifecycle_status", "candidate") == "archived"
    ):
        raise ImageModelError(
            "Archived model versions must be restored before use."
        )
    try:
        metadata = parse_model_metadata(model_version.schema_json)
    except ImageContractError as exc:
        raise ImageModelError(
            "The registered image model metadata is invalid."
        ) from exc
    config = parse_image_config(
        model_version.parameters_json, experiment.config_json
    )
    evaluation = parse_image_evaluation(model_version.metrics_json)
    # Present-but-invalid contracts are corruption, not absence
    # (CR3-19): consistency checks must not be skipped silently.
    def _has_image_payload(payload) -> bool:
        return isinstance(payload, dict) and isinstance(
            payload.get("image"), dict)

    if config is None and (
        _has_image_payload(model_version.parameters_json)
        or _has_image_payload(experiment.config_json)
    ):
        raise ImageModelError(
            "The registered image model config is invalid.")
    if evaluation is None and _has_image_payload(model_version.metrics_json):
        raise ImageModelError(
            "The registered image model evaluation is invalid.")
    validate_image_record_consistency(metadata, config, evaluation)
    return ImageModelRecord(
        model_version=model_version,
        experiment=experiment,
        session=session,
        run=run,
        metadata=metadata,
        config=config,
        evaluation=evaluation,
    )


def load_image_model(
    db: DBSession,
    owner_id: str,
    model_version_id: str,
    *,
    require_active: bool = True,
    device: str = "cpu",
) -> LoadedImageModel:
    """Rebuild the exact architecture and load verified ``state_dict`` weights.

    Loading always uses ``weights_only=True`` (via
    :func:`app.services.image_training.load_checkpoint`) after the path,
    size, and SHA-256 checks, so a tampered or swapped checkpoint fails
    closed with a clear 409 instead of executing or predicting garbage.
    """
    from app.services.image_training import (
        ImageTrainingError,
        build_model,
        load_checkpoint,
    )

    record = get_image_model_record(
        db, owner_id, model_version_id, require_active=require_active
    )
    compatibility, _recorded = image_dependency_compatibility(record.metadata)
    if compatibility == "incompatible":
        raise ImageModelError(
            "The image model was trained with incompatible "
            "torch/torchvision versions for this environment.")
    checkpoint_path = resolve_image_checkpoint_path(
        record.model_version, str(record.run.id), record.metadata
    )
    try:
        model, _info = build_model(
            record.metadata.architecture, len(record.metadata.class_names)
        )
        # SHA already verified by resolve_image_checkpoint_path above;
        # do not hash the checkpoint twice.
        load_checkpoint(model, checkpoint_path, device=device)
    except ImageTrainingError as exc:
        raise ImageModelError(
            "The image model checkpoint could not be loaded safely."
        ) from exc
    except Exception as exc:  # corrupt state_dict shapes, torch errors, ...
        raise ImageModelError(
            "The image model checkpoint could not be loaded safely."
        ) from exc
    model.to(device)
    model.eval()
    return LoadedImageModel(
        record=record, model=model, checkpoint_path=checkpoint_path, device=device
    )


def verify_checkpoint_for_registration(
    *,
    checkpoint_path: Path,
    run_id: str,
    metadata: ImageModelMetadata,
) -> Path:
    """Registration gate: only a verified in-root checkpoint may register."""
    candidate = ModelVersion(artifact_uri=str(checkpoint_path))
    return resolve_image_checkpoint_path(candidate, run_id, metadata)
