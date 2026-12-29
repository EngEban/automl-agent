"""Image classification Playground inference (Phase 8).

Contract:

- Single and batch prediction against one explicitly selected image
  model *version* (ownership, lifecycle, checkpoint integrity, and
  ``weights_only=True`` loading all come from Phase 7).
- Uploads are validated like dataset images (extension whitelist +
  magic bytes + full Pillow decode under pixel/dimension ceilings,
  animated/multi-frame rejected) and decoded **in memory only**: no
  dataset, session, or run is created and no image bytes are retained.
- Batch failures are per-image: one corrupt/oversized upload never
  corrupts the successful predictions around it.
- Only bounded result metadata is recorded, through the existing
  prediction-history service (single: prediction + class probabilities;
  batch: row summary).  History failure never invalidates a prediction.
- Inference preprocessing is the recorded eval transform, byte-for-byte
  the same builder used for validation/test evaluation.
"""
from __future__ import annotations

import io
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, UnidentifiedImageError
from sqlalchemy import and_, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import AnalysisRun, Experiment, ModelVersion, Session
from app.schemas.predict import (
    ImageClassProbability,
    ImageModelOption,
    ImagePredictionItem,
    ImagePredictionResponse,
)
from app.schemas.prediction_history import (
    PredictionHistoryBatchSummary,
    PredictionHistoryCreate,
    PredictionHistoryModelInput,
    PredictionHistoryResultInput,
)
from app.services import prediction_history as history_service
from app.services.image_model_registry import (
    ImageModelError,
    get_image_model_record,
    image_checkpoint_available,
    load_image_model,
    parse_image_evaluation,
    resolve_image_checkpoint_path,
)
from app.services.image_preprocessing import (
    check_image_dimensions,
    convert_to_rgb,
)
from app.services.image_contracts import parse_model_metadata, ImageContractError

logger = logging.getLogger(__name__)

# Same whitelist as dataset ingestion (Phase 2).
_EXTENSION_FORMATS = {
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".png": "png",
    ".webp": "webp",
    ".bmp": "bmp",
}
_PIL_FORMATS = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp", "BMP": "bmp"}


class ImagePlaygroundError(ValueError):
    """Whole-request rejection with an HTTP-ish status for routes."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class UploadedImage:
    """One upload as read (bounded) by the route layer."""

    filename: str
    data: bytes
    # Set when the route already knows the upload exceeded the per-image
    # byte ceiling while streaming; data then holds only a prefix.
    oversized: bool = False


def _display_filename(filename: str) -> str:
    name = Path(str(filename or "image")).name
    name = "".join(
        "_" if ord(char) < 32 or ord(char) == 127 else char for char in name
    ).strip()
    return (name or "image")[:255]


def _magic_format(prefix: bytes) -> str | None:
    if prefix[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if prefix[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if prefix[:4] == b"RIFF" and prefix[8:12] == b"WEBP":
        return "webp"
    if prefix[:2] == b"BM":
        return "bmp"
    return None


def decode_uploaded_image(upload: UploadedImage) -> Image.Image:
    """Validate and fully decode one upload; raise ValueError with a
    user-clear message on any problem (per-image failure in batches)."""
    display = _display_filename(upload.filename)
    max_bytes = settings.IMAGE_PREDICT_MAX_IMAGE_SIZE_MB * 1024 * 1024
    if upload.oversized or len(upload.data) > max_bytes:
        raise ValueError(
            f"{display!r} exceeds the per-image limit of "
            f"{settings.IMAGE_PREDICT_MAX_IMAGE_SIZE_MB} MB."
        )
    if not upload.data:
        raise ValueError(f"{display!r} is empty.")
    suffix = Path(display).suffix.casefold()
    expected = _EXTENSION_FORMATS.get(suffix)
    if expected is None:
        raise ValueError(
            f"{display!r} has an unsupported extension; upload a "
            "jpg, jpeg, png, webp, or bmp image."
        )
    if _magic_format(upload.data[:16]) != expected:
        raise ValueError(
            f"{display!r} content does not match its extension."
        )
    # No process-global MAX_IMAGE_PIXELS / warnings mutation (CR3-13):
    # the header size is checked explicitly before pixel allocation,
    # and the decoded image goes through the exact training
    # ``convert_to_rgb`` (EXIF transpose + alpha composited on white),
    # so playground predictions match training preprocessing (CR3-05).
    try:
        with Image.open(io.BytesIO(upload.data)) as image:
            detected = _PIL_FORMATS.get(image.format or "")
            if detected != expected:
                raise ValueError(
                    f"{display!r} content does not match its "
                    f"extension (detected {image.format or 'unknown'})."
                )
            check_image_dimensions(
                image, max_pixels=settings.IMAGE_MAX_PIXELS,
                max_dimension=settings.IMAGE_MAX_DIMENSION,
                display=display)
            if getattr(image, "n_frames", 1) > 1:
                raise ValueError(
                    f"{display!r} is animated/multi-frame; only "
                    "still images are supported."
                )
            image.load()  # full decode: catches truncated data
            return convert_to_rgb(image).copy()
    except ValueError:
        raise
    except Image.DecompressionBombError as exc:
        raise ValueError(
            f"{display!r} exceeds the pixel limit of "
            f"{settings.IMAGE_MAX_PIXELS} pixels."
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(
            f"{display!r} is corrupted or not a valid {expected} image."
        ) from exc


def list_image_model_options(
    db: DBSession,
    owner_id: str,
    *,
    session_id: str | None = None,
    limit: int = 100,
) -> list[ImageModelOption]:
    """Selectable (owned, non-archived) image model versions, newest first."""
    query = (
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
            Session.user_id == str(owner_id),
            AnalysisRun.requested_by == str(owner_id),
            ModelVersion.modality == "image",
            ModelVersion.lifecycle_status != "archived",
        )
        .order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc())
        .limit(max(1, min(limit, 100)))
    )
    if session_id is not None:
        query = query.where(Session.id == str(session_id))
    options: list[ImageModelOption] = []
    for model, _experiment, session, run in db.execute(query).all():
        try:
            metadata = parse_model_metadata(model.schema_json)
        except ImageContractError:
            continue  # corrupt rows are not selectable
        evaluation = parse_image_evaluation(model.metrics_json)
        options.append(
            ImageModelOption(
                model_version_id=str(model.id),
                model_name=model.model_name,
                version=model.version,
                lifecycle_status=model.lifecycle_status,
                architecture=metadata.architecture,
                class_names=list(metadata.class_names),
                session_id=str(session.id),
                dataset_name=session.name,
                accuracy=evaluation.accuracy if evaluation else None,
                macro_f1=evaluation.macro_f1 if evaluation else None,
                artifact_available=image_checkpoint_available(
                    model, str(run.id), metadata
                ),
            )
        )
    return options


def _record_history(
    db: DBSession,
    *,
    owner_id: str,
    model_version_id: str,
    operation_type: str,
    items: list[ImagePredictionItem],
    class_names: list[str],
    duration_ms: int,
) -> str | None:
    """Best-effort history through the existing service; never raises."""
    successful = [item for item in items if item.status == "success"]
    failed = len(items) - len(successful)
    try:
        if operation_type == "single":
            item = items[0]
            if item.status == "success":
                payload = PredictionHistoryCreate(
                    operation_type="single",
                    status="success",
                    duration_ms=duration_ms,
                    models=[
                        PredictionHistoryModelInput(
                            model_version_id=model_version_id,
                            status="success",
                            duration_ms=duration_ms,
                            result=PredictionHistoryResultInput(
                                prediction=item.predicted_class or "",
                                class_labels=list(class_names),
                                probabilities=[
                                    entry.probability
                                    for entry in item.probabilities
                                ],
                            ),
                        )
                    ],
                )
            else:
                payload = PredictionHistoryCreate(
                    operation_type="single",
                    status="failed",
                    duration_ms=duration_ms,
                    models=[
                        PredictionHistoryModelInput(
                            model_version_id=model_version_id,
                            status="failed",
                            duration_ms=duration_ms,
                            error_code="invalid_input",
                        )
                    ],
                )
        else:
            status = (
                "success" if failed == 0
                else "failed" if not successful
                else "partial"
            )
            payload = PredictionHistoryCreate(
                operation_type="batch",
                status=status,  # type: ignore[arg-type]
                duration_ms=duration_ms,
                batch_summary=PredictionHistoryBatchSummary(
                    total_rows=len(items),
                    successful_rows=len(successful),
                    failed_rows=failed,
                ),
                models=[
                    PredictionHistoryModelInput(
                        model_version_id=model_version_id,
                        status="success" if successful else "failed",
                        duration_ms=duration_ms,
                        error_code=None if successful else "invalid_input",
                    )
                ],
            )
        operation = history_service.create_prediction_history(
            db, owner_id=str(owner_id), payload=payload
        )
        return str(operation.id)
    except Exception:
        db.rollback()
        logger.warning(
            "Image prediction history could not be recorded "
            "(model_version_id=%s)",
            model_version_id,
            exc_info=True,
        )
        return None

# One-entry in-process model cache (CR3-05): the checkpoint SHA-256 is
# re-verified on every request (resolve_image_checkpoint_path hashes
# the file), and ownership/lifecycle are re-checked via the record, so
# a swapped checkpoint or archived/other-owned version can never be
# served from cache.  Inference holds the lock because the cached
# module object is shared across request threads.
_MODEL_CACHE: dict[tuple[str, str], object] = {}
_MODEL_CACHE_LOCK = threading.Lock()


def _load_model_cached(db: DBSession, owner_id: str, model_version_id: str):
    record = get_image_model_record(
        db, owner_id, model_version_id, require_active=True)
    resolve_image_checkpoint_path(
        record.model_version, str(record.run.id), record.metadata)
    key = (model_version_id, record.metadata.checkpoint.sha256)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
    if cached is not None:
        cached.record = record  # fresh ownership/lifecycle snapshot
        return cached
    loaded = load_image_model(db, owner_id, model_version_id,
                              require_active=True)
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = loaded
    return loaded


def predict_images(
    db: DBSession,
    *,
    owner_id: str,
    model_version_id: str,
    uploads: Sequence[UploadedImage],
    operation_type: str,
) -> ImagePredictionResponse:
    """Predict 1..N uploaded images with one selected model version.

    Whole-request failures (unknown/other-owned/tabular/archived model,
    checkpoint integrity, count/total-size ceilings) raise
    :class:`ImagePlaygroundError`/:class:`ImageModelError`; per-image
    decode failures are reported inline and never affect successes.
    """
    if operation_type not in {"single", "batch"}:
        raise ImagePlaygroundError("Unknown prediction operation.")
    if not uploads:
        raise ImagePlaygroundError("Upload at least one image.")
    if operation_type == "single" and len(uploads) != 1:
        raise ImagePlaygroundError("Single prediction accepts exactly one image.")
    if len(uploads) > settings.IMAGE_PREDICT_MAX_IMAGES:
        raise ImagePlaygroundError(
            f"Too many images. Maximum {settings.IMAGE_PREDICT_MAX_IMAGES} "
            "per request.",
            413,
        )
    total_bytes = sum(len(upload.data) for upload in uploads)
    if total_bytes > settings.IMAGE_PREDICT_MAX_TOTAL_SIZE_MB * 1024 * 1024:
        raise ImagePlaygroundError(
            "The uploaded images exceed the total limit of "
            f"{settings.IMAGE_PREDICT_MAX_TOTAL_SIZE_MB} MB.",
            413,
        )

    started = time.monotonic()
    loaded = _load_model_cached(db, str(owner_id), str(model_version_id))
    record = loaded.record
    class_names = record.class_names

    # Stream in inference-sized chunks: decode -> predict -> release,
    # so a maximal batch never holds every decoded image at once
    # (32 x 25MP RGB was ~2.4GB; CR3-05).  Per-image errors stay inline.
    items: list[ImagePredictionItem | None] = [None] * len(uploads)
    try:
        import torch

        from app.services.image_preprocessing import build_inference_transform

        transform = build_inference_transform(record.metadata.preprocessing)
        batch_size = max(1, settings.IMAGE_PREDICT_BATCH_SIZE)
        with _MODEL_CACHE_LOCK, torch.no_grad():
            for start in range(0, len(uploads), batch_size):
                chunk_indexes: list[int] = []
                tensors = []
                for index in range(start, min(start + batch_size, len(uploads))):
                    upload = uploads[index]
                    try:
                        image = decode_uploaded_image(upload)
                    except ValueError as exc:
                        items[index] = ImagePredictionItem(
                            index=index,
                            filename=_display_filename(upload.filename),
                            status="error", error=str(exc))
                        continue
                    try:
                        tensors.append(transform(image))
                    finally:
                        image.close()
                    chunk_indexes.append(index)
                if not chunk_indexes:
                    continue
                logits = loaded.model(torch.stack(tensors).to(loaded.device))
                probabilities = torch.softmax(logits, dim=1).cpu()
                del tensors, logits
                for index, row in zip(chunk_indexes, probabilities, strict=True):
                    probs = [float(value) for value in row]
                    best = max(range(len(probs)), key=probs.__getitem__)
                    items[index] = ImagePredictionItem(
                        index=index,
                        filename=_display_filename(uploads[index].filename),
                        status="success",
                        predicted_class=class_names[best],
                        confidence=probs[best],
                        confidence_note=(
                            "Uncalibrated softmax probability; not a "
                            "calibrated confidence."),
                        probabilities=[
                            ImageClassProbability(
                                class_name=class_names[position],
                                probability=probs[position])
                            for position in range(len(class_names))
                        ],
                    )
    except ImageModelError:
        raise
    except Exception as exc:
        logger.exception(
            "Image inference failed (model_version_id=%s)", model_version_id)
        raise ImagePlaygroundError(
            "Image prediction failed due to an internal error.", 500) from exc

    complete = [item for item in items if item is not None]
    duration_ms = int((time.monotonic() - started) * 1000)
    history_id = _record_history(
        db,
        owner_id=str(owner_id),
        model_version_id=str(record.model_version.id),
        operation_type=operation_type,
        items=complete,
        class_names=class_names,
        duration_ms=duration_ms,
    )
    successful = sum(item.status == "success" for item in complete)
    return ImagePredictionResponse(
        model_version_id=str(record.model_version.id),
        model_name=record.model_version.model_name,
        model_version=record.model_version.version,
        architecture=record.architecture,
        class_names=class_names,
        total_images=len(complete),
        successful_images=successful,
        failed_images=len(complete) - successful,
        predictions=complete,
        history_id=history_id,
        duration_ms=duration_ms,
    )
