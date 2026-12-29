"""
Session management endpoints.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
import pandas as pd

from app.core.artifact_signing import read_verified_artifact_bytes
from app.api.deps import DB, CurrentUser
from app.config.settings import settings
from app.core.connectors.kaggle import (
    KaggleAuthenticationError,
    KaggleConfigurationError,
    KaggleDownloadError,
    KaggleSourceTimeout,
    KaggleSourceUnavailable,
)
from app.core.data_loader import (
    DataLoadError,
    DataSourceChanged,
    DataSourceTimeout,
    DataSourceUnavailable,
)
from app.core.uci_import import (
    UCIClientUnavailable,
    UCIDatasetNotFound,
    UCIDatasetUnsupported,
    UCIImportConnectionError,
    UCIImportFailure,
    UCIImportTimeout,
    UCIImportTooLarge,
    UCIInvalidReference,
    UCIPreviewInvalidTarget,
    UCIPreviewNotFound,
)
from app.core.upload_validation import safe_upload_name, validate_upload_content
from app.db import crud
from app.schemas.session import (
    ImageArchivePreviewRead,
    ImageImportKaggleRequest,
    ImageImportUCIRequest,
    ImageImportURLRequest,
    ImageSampleRequest,
    SessionQuotaRead,
    SessionCreateURL,
    SessionListItem,
    SessionRead,
    SessionCreateKaggle,
    SessionURLPreviewRead,
    SessionURLPreviewRequest,
    UCIImportCreateRequest,
    UCIImportPreviewRead,
    UCIImportPreviewRequest,
    SessionRename,
    SessionDeleteResult,
    SessionDeletePreview,
    SessionDeleteRequest,
    SessionRecentDismissalResult,
)
from app.schemas.feature_analysis import FeatureAnalysisRead, FeatureAnalysisRequest
from app.schemas.image_classification import ImageDatasetMeta
from app.services import dataset_import_service, dataset_version_service, image_dataset_service, image_import_service, image_profile_service, session_service
from app.services.account_service import AccountServiceError
from app.services.uci_import_service import (
    URLPreviewNotFound,
    preview_uci_dataset,
)

logger = logging.getLogger(__name__)
router = APIRouter()
UPLOAD_CHUNK_SIZE = 1024 * 1024


def _session_creation_error(exc: Exception) -> HTTPException:
    logger.warning("Session creation failed (error_type=%s)", type(exc).__name__)
    if isinstance(exc, AccountServiceError):
        return HTTPException(exc.status_code, exc.detail)
    if isinstance(exc, session_service.DatasetQuotaExceeded):
        return HTTPException(429, str(exc))
    if isinstance(exc, DataSourceChanged):
        return HTTPException(
            409,
            "The remote dataset changed after preview. Preview it again before importing.",
        )
    if isinstance(exc, DataSourceTimeout):
        return HTTPException(504, "The remote dataset source timed out. Please try again.")
    if isinstance(exc, DataSourceUnavailable):
        return HTTPException(502, "The remote dataset source could not be reached.")
    if isinstance(exc, (URLPreviewNotFound, UCIPreviewNotFound)):
        return HTTPException(409, "The URL dataset preview expired or is no longer valid. Preview it again.")
    if isinstance(exc, UCIImportTooLarge):
        return HTTPException(413, "The dataset preview exceeds the configured import size limit.")
    if isinstance(exc, KaggleSourceTimeout):
        return HTTPException(504, "The Kaggle dataset request timed out. Please try again.")
    if isinstance(exc, KaggleSourceUnavailable):
        return HTTPException(502, "The Kaggle dataset source could not be reached.")
    if isinstance(exc, KaggleAuthenticationError):
        return HTTPException(503, "Kaggle credentials are invalid or unavailable.")
    if isinstance(exc, KaggleConfigurationError):
        return HTTPException(503, "Kaggle is not configured for dataset imports.")
    if isinstance(exc, (DataLoadError, KaggleDownloadError, ValueError)):
        return HTTPException(422, "The dataset could not be loaded. Check the file or source.")
    return HTTPException(500, "The session could not be created. Please try again.")


def _uci_import_error(exc: Exception) -> HTTPException:
    logger.warning("UCI import failed (error_type=%s)", type(exc).__name__)
    if isinstance(exc, UCIInvalidReference):
        return HTTPException(422, "Enter a valid UCI dataset ID, name, or official dataset URL.")
    if isinstance(exc, UCIDatasetNotFound):
        return HTTPException(404, "No UCI dataset matched the supplied ID or name.")
    if isinstance(exc, UCIImportTimeout):
        return HTTPException(504, "The UCI Repository request timed out. Please try again.")
    if isinstance(exc, UCIClientUnavailable):
        return HTTPException(503, "The UCI Repository importer is not available on this server.")
    if isinstance(exc, UCIImportConnectionError):
        return HTTPException(502, "The UCI Repository could not be reached.")
    if isinstance(exc, UCIImportTooLarge):
        return HTTPException(413, "The UCI dataset exceeds the configured import size limit.")
    if isinstance(exc, (UCIPreviewNotFound, UCIPreviewInvalidTarget)):
        return HTTPException(409, "The UCI preview expired or is no longer valid. Preview the dataset again.")
    if isinstance(exc, UCIImportFailure):
        return HTTPException(422, "The UCI dataset could not be processed safely.")
    return HTTPException(500, "The UCI import could not be completed.")


@router.post("", response_model=SessionRead, status_code=201)
def create_from_url(payload: SessionCreateURL, db: DB, current_user: CurrentUser) -> SessionRead:
    """Create a session from a direct URL."""
    try:
        obj = session_service.create_session_from_url(
            db, user_id=current_user.id, name=payload.name, url=payload.url,
            target_column=payload.target_column, notes=payload.notes,
            delimiter=payload.delimiter,
            has_header=payload.has_header,
            archive_member=payload.archive_member,
            expected_sha256=payload.expected_sha256,
            preview_id=payload.preview_id,
        )
    except Exception as exc:
        raise _session_creation_error(exc) from None
    return SessionRead.model_validate(obj)


@router.post("/url-preview", response_model=SessionURLPreviewRead)
def preview_from_url(payload: SessionURLPreviewRequest, current_user: CurrentUser) -> SessionURLPreviewRead:
    """Preview a bounded sample without creating a session."""
    try:
        frame, archive_members, source_sha256, preview_id = session_service.preview_session_from_url(
            user_id=current_user.id,
            url=payload.url,
            delimiter=payload.delimiter,
            has_header=payload.has_header,
            archive_member=payload.archive_member,
        )
    except Exception as exc:
        raise _session_creation_error(exc) from None

    if frame is None:
        return SessionURLPreviewRead(
            archive_members=archive_members,
            requires_archive_member=True,
            source_sha256=source_sha256,
            preview_id=None,
        )
    metadata = frame.attrs.get("loading_metadata", {})
    row_count = metadata.get("original_row_count", len(frame))
    sample_rows = json.loads(frame.head(5).to_json(orient="records", date_format="iso"))
    return SessionURLPreviewRead(
        archive_members=archive_members,
        requires_archive_member=False,
        row_count=int(row_count),
        columns=[str(column) for column in frame.columns],
        sample_rows=sample_rows,
        source_sha256=source_sha256,
        preview_id=preview_id,
    )


@router.post("/uci-preview", response_model=UCIImportPreviewRead)
def preview_uci(
    payload: UCIImportPreviewRequest,
    current_user: CurrentUser,
) -> UCIImportPreviewRead:
    try:
        preview_id, result = preview_uci_dataset(
            user_id=current_user.id,
            reference=payload.reference,
        )
    except UCIDatasetUnsupported:
        return UCIImportPreviewRead(
            import_supported=False,
            fallback_required=True,
            message=(
                "The UCI Repository record is not available through its official "
                "Python importer. Use the existing URL / ZIP importer for a direct "
                "file URL or a ZIP archive."
            ),
        )
    except Exception as exc:
        raise _uci_import_error(exc) from None

    frame = result.frame
    missing_per_column = {
        str(column): int(count)
        for column, count in frame.isna().sum().items()
        if int(count) > 0
    }
    return UCIImportPreviewRead(
        preview_id=preview_id,
        uci_id=result.uci_id,
        name=result.name,
        description=result.description,
        row_count=int(frame.shape[0]),
        column_count=int(frame.shape[1]),
        columns=result.columns,
        target_columns=result.target_columns,
        suggested_target=result.target_columns[0] if result.target_columns else None,
        id_columns=result.id_columns,
        missing_total=int(frame.isna().sum().sum()),
        missing_per_column=missing_per_column,
        sample_rows=json.loads(frame.head(5).to_json(orient="records", date_format="iso")),
        metadata=result.metadata,
        variables=result.variables,
    )


@router.post("/uci-import", response_model=SessionRead, status_code=201)
def create_from_uci(
    payload: UCIImportCreateRequest,
    db: DB,
    current_user: CurrentUser,
) -> SessionRead:
    try:
        obj = session_service.create_session_from_uci(
            db,
            user_id=current_user.id,
            name=payload.name,
            preview_id=payload.preview_id,
            target_column=payload.target_column,
            notes=payload.notes,
        )
    except Exception as exc:
        raise _uci_import_error(exc) from None
    return SessionRead.model_validate(obj)


@router.post("/upload", response_model=SessionRead, status_code=201)
def create_from_upload(
    db: DB,
    current_user: CurrentUser,
    name: str = Form(..., min_length=1, max_length=255),
    file: UploadFile = File(...),
    target_column: Optional[str] = Form(None, max_length=255),
    notes: Optional[str] = Form(None, max_length=5000),
    idempotency_key: str = Header(..., alias="Idempotency-Key"),
) -> SessionRead:
    """Create or safely replay a session created from an uploaded file."""
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    partial_path: Path | None = None

    try:
        try:
            canonical_key = str(uuid.UUID(idempotency_key))
        except (AttributeError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Idempotency-Key is invalid") from exc
        if not name.strip():
            raise HTTPException(status_code=400, detail="Dataset name is required")
        normalized_name = name.strip()
        normalized_target = target_column.strip() or None if target_column else None
        original_filename, extension = safe_upload_name(file.filename)

        declared_size = getattr(file, "size", None)
        if declared_size is not None and declared_size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {settings.MAX_FILE_SIZE_MB} MB.",
            )

        settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".upload-",
            suffix=".part",
            dir=settings.UPLOAD_DIR,
            delete=False,
        ) as partial_file:
            partial_path = Path(partial_file.name)
            total_bytes = 0
            digest = hashlib.sha256()
            prefix = bytearray()
            while chunk := file.file.read(UPLOAD_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {settings.MAX_FILE_SIZE_MB} MB.",
                    )
                partial_file.write(chunk)
                digest.update(chunk)
                if len(prefix) < 8192:
                    prefix.extend(chunk[: 8192 - len(prefix)])

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded dataset is empty")
        validate_upload_content(bytes(prefix), extension)
        request_fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "content_sha256": digest.hexdigest(),
                    "name": normalized_name,
                    "original_filename": original_filename,
                    "target_column": normalized_target,
                    "notes": notes,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        obj = session_service.create_session_from_upload(
            db, user_id=current_user.id, name=normalized_name,
            original_filename=original_filename,
            temporary_path=partial_path,
            target_column=normalized_target, notes=notes,
            idempotency_key=canonical_key,
            request_hash=request_fingerprint,
        )
    except session_service.UploadIdempotencyConflict:
        raise HTTPException(
            status_code=409,
            detail="The upload retry key is already associated with a different request.",
        ) from None
    except session_service.UploadOperationInProgress:
        raise HTTPException(
            status_code=503,
            detail="This upload operation is already being processed. Retry with the same key.",
        ) from None
    except HTTPException:
        raise
    except Exception as exc:
        raise _session_creation_error(exc) from None
    finally:
        if partial_path is not None:
            try:
                partial_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(
                    "Could not remove a partial session upload (error_type=%s)",
                    type(exc).__name__,
                )
        file.file.close()
    return SessionRead.model_validate(obj)


@router.post("/image-upload", response_model=SessionRead, status_code=201)
def create_image_dataset_from_upload(
    db: DB,
    current_user: CurrentUser,
    name: str = Form(..., min_length=1, max_length=255),
    file: UploadFile = File(...),
    notes: Optional[str] = Form(None, max_length=5000),
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
) -> SessionRead:
    """Create an image-classification dataset from a class-folder ZIP.

    Layout: one folder per class with jpg/png/webp/bmp images directly
    inside, optionally under a single wrapper folder.  The archive is
    treated as untrusted (traversal/symlink/zip-bomb/magic-byte/Pillow
    validation in the service) and any failure rolls back fully.
    """
    max_bytes = settings.IMAGE_MAX_ARCHIVE_SIZE_MB * 1024 * 1024
    partial_path: Path | None = None
    try:
        if not name.strip():
            raise HTTPException(status_code=400, detail="Dataset name is required")
        original_filename = Path(str(file.filename or "")).name
        if not original_filename.lower().endswith(".zip"):
            raise HTTPException(
                status_code=422,
                detail="Image datasets must be uploaded as a .zip archive "
                "with one folder per class.",
            )
        canonical_key: str | None = None
        if idempotency_key is not None:
            try:
                canonical_key = str(uuid.UUID(idempotency_key))
            except (AttributeError, TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=400, detail="Idempotency-Key is invalid"
                ) from exc
        declared_size = getattr(file, "size", None)
        if declared_size is not None and declared_size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Archive exceeds {settings.IMAGE_MAX_ARCHIVE_SIZE_MB} MB.",
            )
        settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".image-upload-",
            suffix=".part",
            dir=settings.UPLOAD_DIR,
            delete=False,
        ) as partial_file:
            partial_path = Path(partial_file.name)
            total_bytes = 0
            digest = hashlib.sha256()
            prefix = bytearray()
            while chunk := file.file.read(UPLOAD_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Archive exceeds "
                            f"{settings.IMAGE_MAX_ARCHIVE_SIZE_MB} MB."
                        ),
                    )
                partial_file.write(chunk)
                digest.update(chunk)
                if len(prefix) < 4:
                    prefix.extend(chunk[: 4 - len(prefix)])
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded archive is empty")
        if bytes(prefix[:2]) != b"PK":
            raise HTTPException(
                status_code=422, detail="The uploaded file is not a ZIP archive."
            )
        request_hash = None
        if canonical_key is not None:
            request_hash = hashlib.sha256(
                json.dumps(
                    {
                        "content_sha256": digest.hexdigest(),
                        "name": name.strip(),
                        "original_filename": original_filename,
                        "notes": notes,
                        "modality": "image",
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
        obj = image_dataset_service.create_image_session_from_zip(
            db,
            user_id=current_user.id,
            name=name.strip(),
            archive_path=partial_path,
            original_filename=original_filename,
            notes=notes,
            idempotency_key=canonical_key,
            request_hash=request_hash,
        )
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    except session_service.DatasetQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except AccountServiceError as exc:
        raise HTTPException(exc.status_code, exc.detail) from None
    except HTTPException:
        raise
    except Exception as exc:
        raise _session_creation_error(exc) from None
    finally:
        if partial_path is not None:
            try:
                partial_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(
                    "Could not remove a partial image upload (error_type=%s)",
                    type(exc).__name__,
                )
        file.file.close()
    return SessionRead.model_validate(obj)


@router.get("/{session_id}/image-summary", response_model=ImageDatasetMeta)
def get_image_dataset_summary(
    session_id: str, db: DB, current_user: CurrentUser
) -> ImageDatasetMeta:
    """Class distribution / dimensions / duplicates for an image dataset."""
    session = image_dataset_service.get_owned_image_session(
        db, session_id=session_id, user_id=current_user.id
    )
    if session is None:
        raise HTTPException(404, "Session not found")
    try:
        return image_dataset_service.image_summary(session)
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


@router.get("/{session_id}/image-preview")
def get_image_dataset_preview(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    relative_path: str = Query(..., min_length=1, max_length=1024),
) -> Response:
    """Serve one dataset image, allowlisted by the dataset manifest."""
    session = image_dataset_service.get_owned_image_session(
        db, session_id=session_id, user_id=current_user.id
    )
    if session is None:
        raise HTTPException(404, "Session not found")
    try:
        # Re-encoded preview: EXIF orientation applied, GPS/metadata
        # stripped; the stored original is never served (CR3-13).
        content, media_type = image_dataset_service.render_preview_image(
            session, relative_path
        )
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=300",
            "Content-Disposition": "inline",
        },
    )


def _image_import_error(exc: Exception) -> HTTPException:
    if isinstance(exc, image_dataset_service.ImageDatasetError):
        return HTTPException(status_code=exc.status_code, detail=str(exc))
    if isinstance(exc, session_service.DatasetQuotaExceeded):
        return HTTPException(status_code=429, detail=str(exc))
    return _session_creation_error(exc)


@router.post("/image-url", response_model=SessionRead, status_code=201)
def create_image_from_url(payload: ImageImportURLRequest, db: DB, current_user: CurrentUser) -> SessionRead:
    """Import an image ZIP dataset from a public URL."""
    try:
        obj = image_import_service.create_image_session_from_url(
            db, user_id=current_user.id, name=payload.name, url=payload.url, notes=payload.notes,
        )
    except Exception as exc:
        raise _image_import_error(exc) from None
    return SessionRead.model_validate(obj)


@router.post("/image-kaggle", response_model=SessionRead, status_code=201)
def create_image_from_kaggle(payload: ImageImportKaggleRequest, db: DB, current_user: CurrentUser) -> SessionRead:
    """Import an image dataset from Kaggle."""
    try:
        obj = image_import_service.create_image_session_from_kaggle(
            db, user_id=current_user.id, name=payload.name,
            kaggle_ref=payload.kaggle_ref, notes=payload.notes,
        )
    except Exception as exc:
        raise _image_import_error(exc) from None
    return SessionRead.model_validate(obj)


@router.post("/image-uci", response_model=SessionRead, status_code=201)
def create_image_from_uci(payload: ImageImportUCIRequest, db: DB, current_user: CurrentUser) -> SessionRead:
    """Import a UCI image dataset where an official ZIP archive exists."""
    try:
        obj = image_import_service.create_image_session_from_uci(
            db, user_id=current_user.id, name=payload.name,
            reference=payload.reference, notes=payload.notes,
        )
    except Exception as exc:
        if isinstance(exc, image_dataset_service.ImageDatasetError):
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
        raise _uci_import_error(exc) from None
    return SessionRead.model_validate(obj)


@router.post("/image-sample", response_model=SessionRead, status_code=201)
def create_image_sample(payload: ImageSampleRequest, db: DB, current_user: CurrentUser) -> SessionRead:
    """Create the built-in synthetic image sample dataset."""
    try:
        obj = image_import_service.create_image_sample_session(
            db, user_id=current_user.id, name=payload.name, notes=payload.notes,
        )
    except Exception as exc:
        raise _image_import_error(exc) from None
    return SessionRead.model_validate(obj)


@router.post("/image-preview", response_model=ImageArchivePreviewRead)
def preview_image_archive(
    current_user: CurrentUser,
    file: UploadFile = File(...),
) -> ImageArchivePreviewRead:
    """Dry-run an image ZIP layout without creating a dataset."""
    max_bytes = settings.IMAGE_MAX_ARCHIVE_SIZE_MB * 1024 * 1024
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=".image-preview-", suffix=".part",
            dir=settings.UPLOAD_DIR, delete=False,
        ) as partial:
            partial_path = Path(partial.name)
            total = 0
            while chunk := file.file.read(UPLOAD_CHUNK_SIZE):
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(413, f"Archive exceeds {settings.IMAGE_MAX_ARCHIVE_SIZE_MB} MB.")
                partial.write(chunk)
        return ImageArchivePreviewRead.model_validate(
            image_dataset_service.preview_image_archive(partial_path)
        )
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    finally:
        if partial_path is not None:
            partial_path.unlink(missing_ok=True)
        file.file.close()


@router.get("/quota", response_model=SessionQuotaRead)
def get_session_quota(db: DB, current_user: CurrentUser) -> SessionQuotaRead:
    """Dataset/storage quota usage for the current user."""
    from sqlalchemy import func as _func, select as _select
    from app.db.models import Session as _SessionModel

    rows = db.execute(
        _select(_SessionModel.modality, _func.count(_SessionModel.id))
        .where(_SessionModel.user_id == current_user.id)
        .group_by(_SessionModel.modality)
    ).all()
    by_modality = {str(m): int(c) for m, c in rows}
    return SessionQuotaRead(
        datasets_used=sum(by_modality.values()),
        datasets_limit=settings.MAX_DATASETS_PER_USER,
        storage_bytes_used=session_service.user_storage_usage_bytes(db, current_user.id),
        storage_bytes_limit=settings.MAX_STORAGE_BYTES_PER_USER,
        image_datasets=by_modality.get("image", 0),
        tabular_datasets=by_modality.get("tabular", 0),
    )


def _owned_image_or_404(db, session_id: str, user_id: str):
    session = image_dataset_service.get_owned_image_session(
        db, session_id=session_id, user_id=user_id
    )
    if session is None:
        raise HTTPException(404, "Session not found")
    return session


@router.get("/{session_id}/image-samples", response_model=dict)
def get_image_samples(
    session_id: str, db: DB, current_user: CurrentUser,
    class_name: str | None = Query(default=None, max_length=255),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=100_000),
):
    session = _owned_image_or_404(db, session_id, current_user.id)
    try:
        return image_dataset_service.image_samples(
            session, class_name=class_name, limit=limit, offset=offset
        )
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


@router.get("/{session_id}/image-profile", response_model=dict)
def get_image_profile(session_id: str, db: DB, current_user: CurrentUser):
    session = _owned_image_or_404(db, session_id, current_user.id)
    try:
        return image_profile_service.image_profile(session)
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


@router.get("/{session_id}/image-integrity", response_model=dict)
def get_image_integrity(session_id: str, db: DB, current_user: CurrentUser):
    session = _owned_image_or_404(db, session_id, current_user.id)
    try:
        return image_dataset_service.image_integrity(session)
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


@router.post("/{session_id}/clone", response_model=SessionRead, status_code=201)
def clone_image_dataset(session_id: str, db: DB, current_user: CurrentUser) -> SessionRead:
    session = _owned_image_or_404(db, session_id, current_user.id)
    try:
        clone = image_dataset_service.clone_image_session(
            db, session=session, user_id=current_user.id
        )
    except session_service.DatasetQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    return SessionRead.model_validate(clone)


@router.get("/{session_id}/image-export")
def export_image_dataset(session_id: str, db: DB, current_user: CurrentUser):
    """Download the dataset as a class-folder ZIP built from the manifest.

    The archive is built in a temporary file, never fully in memory
    (CR2-27), entries are containment-checked, and the download
    filename is sanitized.
    """
    import re as _re
    import zipfile as _zipfile
    from pathlib import PurePosixPath as _PurePosixPath

    from starlette.background import BackgroundTask as _BackgroundTask

    session = _owned_image_or_404(db, session_id, current_user.id)
    try:
        manifest = image_dataset_service.load_manifest(session)
    except image_dataset_service.ImageDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    images_dir = (
        image_dataset_service.SESSIONS_DIR / str(session.id)
        / image_dataset_service.IMAGES_DIRNAME
    )
    images_root = images_dir.resolve(strict=False)
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=".image-export-", suffix=".zip",
        dir=settings.UPLOAD_DIR, delete=False,
    ) as handle:
        archive_path = Path(handle.name)
    try:
        with _zipfile.ZipFile(archive_path, "w", _zipfile.ZIP_DEFLATED) as archive:
            for entry in manifest["images"]:
                if not isinstance(entry, dict):
                    continue
                rel = str(entry.get("relative_path") or "")
                parts = _PurePosixPath(rel.replace("\\", "/")).parts
                if not parts or ".." in parts or rel.startswith("/"):
                    continue
                path = images_dir.joinpath(*parts)
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    path.resolve(strict=True).relative_to(images_root)
                except (OSError, ValueError):
                    continue
                archive.write(path, "/".join(parts))
            archive.writestr(
                "image_manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=1),
            )
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise
    safe_name = _re.sub(
        r"[^A-Za-z0-9._-]+", "_", str(session.name or "dataset")
    ).strip("._") or "dataset"
    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename=f"{safe_name}-images.zip",
        headers={"X-Content-Type-Options": "nosniff"},
        background=_BackgroundTask(archive_path.unlink, missing_ok=True),
    )


@router.post("/kaggle", response_model=SessionRead, status_code=201)
def create_from_kaggle(
    payload: SessionCreateKaggle, db: DB, current_user: CurrentUser
) -> SessionRead:
    """Create a session by downloading a dataset from Kaggle."""
    try:
        obj = session_service.create_session_from_kaggle(
            db, user_id=current_user.id, name=payload.name, kaggle_ref=payload.kaggle_ref,
            target_column=payload.target_column, notes=payload.notes,
        )
    except Exception as exc:
        raise _session_creation_error(exc) from None
    return SessionRead.model_validate(obj)


@router.get("", response_model=list[SessionListItem])
def list_sessions(
    db: DB,
    current_user: CurrentUser,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=100_000),
    search: str | None = Query(default=None, max_length=100),
    archived_only: bool = False,
    modality: str | None = Query(default=None, pattern="^(tabular|image)$"),
    source_type: str | None = Query(default=None, max_length=50),
    response: Response = None,
) -> list[SessionListItem]:
    """List active sessions or, for Dataset management, archived sessions."""
    # Read-only: deletion reconciliation runs in scheduled maintenance
    # (CR2-14), not inside this GET.
    clean_search = search.strip() if isinstance(search, str) and search.strip() else None
    modality = modality if isinstance(modality, str) else None
    source_type = source_type if isinstance(source_type, str) else None
    items = crud.list_sessions(
        db,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
        search=clean_search,
        archived_only=archived_only,
        modality=modality,
        source_type=source_type,
    )
    if response is not None:
        response.headers["X-Total-Count"] = str(crud.count_sessions(
            db, user_id=current_user.id, search=clean_search,
            archived_only=archived_only, modality=modality,
            source_type=source_type,
        ))
    return [SessionListItem.model_validate(x) for x in items]


@router.get("/recommendations", response_model=list[SessionListItem])
def recommend_sessions(db: DB, current_user: CurrentUser) -> list[SessionListItem]:
    """Return up to five owned sessions used most recently and not dismissed."""
    items = crud.list_recommended_sessions(db, user_id=current_user.id, limit=5)
    return [SessionListItem.model_validate(item) for item in items]


@router.post("/{session_id}/use", response_model=SessionListItem)
def use_session(session_id: str, db: DB, current_user: CurrentUser) -> SessionListItem:
    """Record explicit use of an owned Dataset Session."""
    item = crud.use_session(db, user_id=current_user.id, session_id=session_id)
    if item is None:
        existing = crud.get_session(db, session_id)
        if (
            existing is not None
            and str(existing.user_id) == str(current_user.id)
            and existing.archived_at is not None
        ):
            raise HTTPException(409, "Restore this archived dataset before selecting it for new analysis.")
        raise HTTPException(404, "Session not found")
    return SessionListItem.model_validate(item)


@router.delete("/{session_id}/recent", response_model=SessionRecentDismissalResult)
def dismiss_session_recent(
    session_id: str, db: DB, current_user: CurrentUser
) -> SessionRecentDismissalResult:
    """Dismiss only the session's recent suggestion; preserve all session data."""
    dismissed = crud.dismiss_session_recent(
        db,
        user_id=current_user.id,
        session_id=session_id,
    )
    if dismissed is None:
        raise HTTPException(404, "Session not found")
    return SessionRecentDismissalResult(dismissed=dismissed)


def _dispatch_import(job_id: str) -> None:
    from app.tasks.dataset_import_tasks import run_dataset_import_task
    run_dataset_import_task.apply_async(args=[job_id])


@router.post("/import-jobs", status_code=202, response_model=dict)
def create_import_job(payload: dict, db: DB, current_user: CurrentUser,
                      idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    try:
        job = dataset_import_service.create_import_job(
            db, user_id=current_user.id,
            modality=str(payload.get("modality") or ""),
            source_kind=str(payload.get("source_kind") or ""),
            request=dict(payload.get("request") or {}),
            idempotency_key=idempotency_key, dispatch=_dispatch_import,
        )
    except dataset_import_service.DatasetImportError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None
    return dataset_import_service.job_payload(job)


@router.post("/import-jobs/upload", status_code=202, response_model=dict)
def create_import_upload_job(
    db: DB, current_user: CurrentUser,
    modality: str = Form(...), name: str = Form(..., min_length=1, max_length=255),
    file: UploadFile = File(...), notes: Optional[str] = Form(None, max_length=5000),
    target_column: Optional[str] = Form(None, max_length=255),
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
):
    if modality not in {"tabular", "image"}:
        raise HTTPException(422, "modality must be tabular or image")
    # Enqueue bounds/quota are checked before staging any bytes; the
    # service re-checks under the user-row lock at job creation.
    try:
        dataset_import_service.assert_import_capacity(
            db, str(current_user.id), staged_upload=True
        )
    except dataset_import_service.DatasetImportError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None
    if not dataset_import_service.reserve_staged_upload(str(current_user.id)):
        raise HTTPException(
            429, "Too many staged uploads are already in progress."
        )
    max_mb = settings.IMAGE_MAX_ARCHIVE_SIZE_MB if modality == "image" else settings.MAX_FILE_SIZE_MB
    max_bytes = max_mb * 1024 * 1024
    staging_root = settings.UPLOAD_DIR / "imports" / str(uuid.uuid4())
    staging_root.mkdir(parents=True, exist_ok=False)
    staged = staging_root / "archive.part"
    try:
        total = 0
        digest = hashlib.sha256()
        with staged.open("wb") as handle:
            while chunk := file.file.read(UPLOAD_CHUNK_SIZE):
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(413, f"File exceeds {max_mb} MB.")
                digest.update(chunk)
                handle.write(chunk)
        if total == 0:
            raise HTTPException(400, "The uploaded dataset is empty")
        job = dataset_import_service.create_import_job(
            db, user_id=current_user.id, modality=modality, source_kind="upload",
            request={"name": name, "notes": notes, "target_column": target_column,
                     "original_filename": Path(file.filename or "dataset").name},
            idempotency_key=idempotency_key, staged_path=str(staged),
            staged_digest=(digest.hexdigest(), total),
            dispatch=_dispatch_import,
        )
        return dataset_import_service.job_payload(job)
    except dataset_import_service.DatasetImportError as exc:
        staged.unlink(missing_ok=True)
        try:
            staging_root.rmdir()
        except OSError:
            pass
        raise HTTPException(exc.status_code, str(exc)) from None
    except HTTPException:
        staged.unlink(missing_ok=True)
        try:
            staging_root.rmdir()
        except OSError:
            pass
        raise
    finally:
        dataset_import_service.release_staged_upload(str(current_user.id))
        file.file.close()


@router.get("/import-jobs", response_model=list[dict])
def list_import_jobs(db: DB, current_user: CurrentUser):
    # Read-only: stale-job recovery runs in scheduled maintenance.
    from sqlalchemy import select as _select
    from app.db.models import DatasetImportJob as _Job
    rows = db.scalars(_select(_Job).where(_Job.user_id == current_user.id)
                      .order_by(_Job.created_at.desc()).limit(100)).all()
    return [dataset_import_service.job_payload(row) for row in rows]


@router.get("/import-jobs/{job_id}", response_model=dict)
def get_import_job(job_id: str, db: DB, current_user: CurrentUser):
    job = dataset_import_service.get_owned_job(db, job_id=job_id, user_id=current_user.id)
    if job is None:
        raise HTTPException(404, "Import job not found")
    return dataset_import_service.job_payload(job)


@router.post("/import-jobs/{job_id}/cancel", response_model=dict)
def cancel_import_job(job_id: str, db: DB, current_user: CurrentUser):
    job = dataset_import_service.get_owned_job(db, job_id=job_id, user_id=current_user.id)
    if job is None:
        raise HTTPException(404, "Import job not found")
    return dataset_import_service.job_payload(dataset_import_service.cancel_import_job(db, job))


@router.post("/import-jobs/{job_id}/retry", status_code=202, response_model=dict)
def retry_import_job(job_id: str, db: DB, current_user: CurrentUser):
    job = dataset_import_service.get_owned_job(db, job_id=job_id, user_id=current_user.id)
    if job is None:
        raise HTTPException(404, "Import job not found")
    try:
        job = dataset_import_service.retry_import_job(db, job, dispatch=_dispatch_import)
    except dataset_import_service.DatasetImportError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None
    return dataset_import_service.job_payload(job)


@router.get("/{session_id}/versions", response_model=list[dict])
def list_dataset_versions(
    session_id: str, db: DB, current_user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    include_metadata: bool = False,
):
    # Read-only (CR2-14): the current version is ensured at session /
    # run creation, not written by this GET.
    obj = crud.get_session(db, session_id)
    if obj is None or obj.user_id != current_user.id:
        raise HTTPException(404, "Session not found")
    return [
        dataset_version_service.version_payload(
            v, include_metadata=include_metadata
        )
        for v in dataset_version_service.list_versions(
            db, session_id=session_id, user_id=current_user.id,
            limit=limit, offset=offset,
        )
    ]


@router.post("/{session_id}/versions", status_code=201, response_model=dict)
def create_dataset_version(session_id: str, db: DB, current_user: CurrentUser):
    obj = crud.get_session(db, session_id)
    if obj is None or obj.user_id != current_user.id:
        raise HTTPException(404, "Session not found")
    try:
        version = dataset_version_service.create_version(
            db, obj, metadata={"created_via": "api_snapshot"}
        )
    except dataset_version_service.DatasetVersionError as exc:
        db.rollback()
        raise HTTPException(429, str(exc)) from None
    return dataset_version_service.version_payload(version)


@router.get("/{session_id}/versions/{version_id}", response_model=dict)
def get_dataset_version(session_id: str, version_id: str, db: DB, current_user: CurrentUser):
    version = dataset_version_service.get_owned_version(db, session_id=session_id, version_id=version_id, user_id=current_user.id)
    if version is None:
        raise HTTPException(404, "Dataset version not found")
    return dataset_version_service.version_payload(version)


@router.get("/{session_id}", response_model=SessionRead)
def get_session(session_id: str, db: DB, current_user: CurrentUser) -> SessionRead:
    """Fetch a single session (owned by the current user)."""
    obj = crud.get_session(db, session_id)
    if obj is None or obj.user_id != current_user.id:
        raise HTTPException(404, "Session not found")
    return SessionRead.model_validate(obj)


@router.post("/{session_id}/archive", response_model=SessionRead)
def archive_session(session_id: str, db: DB, current_user: CurrentUser) -> SessionRead:
    """Archive an owned Dataset Session without changing its existing history."""
    try:
        session = session_service.archive_owned_session(
            db, session_id=session_id, user_id=current_user.id
        )
    except session_service.SessionNotFound as exc:
        raise HTTPException(404, "Session not found") from exc
    except session_service.SessionMutationUnavailable as exc:
        raise HTTPException(503, "The dataset could not be archived safely.") from exc
    return SessionRead.model_validate(session)


@router.post("/{session_id}/restore", response_model=SessionRead)
def restore_session(session_id: str, db: DB, current_user: CurrentUser) -> SessionRead:
    """Restore an archived owner Dataset Session without re-importing it."""
    try:
        session = session_service.restore_owned_session(
            db, session_id=session_id, user_id=current_user.id
        )
    except session_service.SessionNotFound as exc:
        raise HTTPException(404, "Session not found") from exc
    except session_service.SessionMutationUnavailable as exc:
        raise HTTPException(503, "The dataset could not be restored safely.") from exc
    return SessionRead.model_validate(session)


@router.get("/{session_id}/delete-preview", response_model=SessionDeletePreview)
def preview_delete_session(
    session_id: str, db: DB, current_user: CurrentUser
) -> SessionDeletePreview:
    """Show owner-only records and files that permanent deletion would affect."""
    try:
        preview = session_service.preview_owned_session_deletion(
            db, session_id=session_id, user_id=current_user.id
        )
    except session_service.SessionNotFound as exc:
        raise HTTPException(404, "Session not found") from exc
    except session_service.SessionStorageUnsafe as exc:
        raise HTTPException(409, "Dataset storage could not be verified safely.") from exc
    return SessionDeletePreview.model_validate(preview)


@router.post(
    "/{session_id}/feature-analysis",
    response_model=FeatureAnalysisRead,
)
def analyze_session_features(
    session_id: str,
    payload: FeatureAnalysisRequest,
    db: DB,
    current_user: CurrentUser,
) -> FeatureAnalysisRead:
    """Return a bounded profile and optional training-only selector comparison."""
    try:
        canonical_id = str(uuid.UUID(session_id))
    except (TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc

    session = crud.get_session_for_update(db, canonical_id)
    if session is None or str(session.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    if session.archived_at is not None:
        raise HTTPException(
            status_code=409,
            detail="Restore this archived dataset before running feature analysis.",
        )
    if getattr(session, "modality", "tabular") == "image":
        raise HTTPException(
            status_code=422,
            detail="Feature analysis is for tabular datasets; use image profile for image datasets.",
        )

    sessions_root = (settings.STORAGE_DIR / "sessions").resolve()
    try:
        session_dir = (sessions_root / canonical_id).resolve(strict=True)
        session_dir.relative_to(sessions_root)
        dataset_path = session_dir / "raw.pkl"
        resolved_path = dataset_path.resolve(strict=True)
        resolved_path.relative_to(session_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=409,
            detail="The saved dataset is unavailable for feature analysis.",
        ) from exc
    if not resolved_path.is_file():
        raise HTTPException(
            status_code=409,
            detail="The saved dataset is unavailable for feature analysis.",
        )

    try:
        data = read_verified_artifact_bytes(
            resolved_path, kind="dataset_cache",
            expected_metadata={
                "session_id": canonical_id,
                "owner_id": str(session.user_id),
            },
        )
        frame = pd.read_pickle(io.BytesIO(data))
        from app.core.feature_explorer import explore_features

        target_column = (
            payload.target_column
            if "target_column" in payload.model_fields_set
            else session.target_column
        )
        task_type = (
            payload.task_type
            if "task_type" in payload.model_fields_set
            else session.task_type
        )
        result = explore_features(
            frame,
            target_column=target_column,
            task_type=task_type,
            max_features=payload.max_features,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Feature analysis request is invalid for this dataset.",
        ) from exc
    except Exception as exc:
        logger.warning(
            "Feature analysis failed for an owned session (error_type=%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Feature analysis could not be completed for this dataset.",
        ) from exc
    return FeatureAnalysisRead.model_validate(result)


@router.patch("/{session_id}", response_model=SessionRead)
def rename_session(
    session_id: str,
    payload: SessionRename,
    db: DB,
    current_user: CurrentUser,
) -> SessionRead:
    """Rename an owned dataset session without changing its ID or data."""
    try:
        session = session_service.rename_owned_session(
            db,
            session_id=session_id,
            user_id=current_user.id,
            name=payload.name,
            notes=payload.notes,
            update_notes="notes" in payload.model_fields_set,
        )
    except session_service.SessionNotFound as exc:
        raise HTTPException(404, "Session not found") from exc
    except ValueError as exc:
        raise HTTPException(422, "Dataset name is invalid.") from exc
    except session_service.SessionMutationUnavailable as exc:
        raise HTTPException(503, "The dataset name could not be updated safely.") from exc
    return SessionRead.model_validate(session)


@router.delete("/{session_id}", response_model=SessionDeleteResult)
def delete_session(
    session_id: str,
    payload: SessionDeleteRequest,
    db: DB,
    current_user: CurrentUser,
) -> SessionDeleteResult:
    """Permanently delete an owned session after a reviewed dependency preview."""
    try:
        cleanup_pending, preserved_history = session_service.delete_owned_session(
            db,
            session_id=session_id,
            user_id=current_user.id,
            confirmation_phrase=payload.confirmation_phrase,
            dependency_fingerprint=payload.dependency_fingerprint,
        )
    except session_service.SessionNotFound as exc:
        raise HTTPException(404, "Session not found") from exc
    except session_service.SessionMutationConflict as exc:
        details = {
            "active_runs": "Dataset deletion is blocked while a Run is active. Use the existing safe cancellation flow and retry after it reaches a terminal state.",
            "active_session": "Dataset deletion is blocked while the session is still processing.",
            "stale_preview": "The dataset dependencies changed after the preview. Review a refreshed preview before deleting.",
            "confirmation": "The permanent deletion confirmation phrase does not match the reviewed dataset.",
        }
        detail = {"code": exc.code, "message": details.get(exc.code, "Dataset deletion is blocked.")}
        detail.update(exc.details)
        raise HTTPException(409, detail) from exc
    except session_service.SessionStorageUnsafe as exc:
        raise HTTPException(409, "Dataset storage could not be verified safely.") from exc
    except session_service.SessionMutationUnavailable as exc:
        raise HTTPException(503, "Dataset deletion could not be completed safely.") from exc
    return SessionDeleteResult(
        deleted=True,
        cleanup_pending=cleanup_pending,
        preserved_prediction_history_count=preserved_history,
    )
