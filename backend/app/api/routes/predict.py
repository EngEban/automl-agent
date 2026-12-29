from __future__ import annotations

import csv
import io
import logging
import math
import re
from decimal import Decimal, InvalidOperation

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.db.crud import (
    get_experiment,
    get_model_version,
    get_session,
    list_model_versions,
)
from app.core.model_feature_schema import unpack_stored_feature_schema
from app.schemas.predict import (
    BatchCsvPredictionResponse,
    BatchCsvPredictionRow,
    ImageModelOption,
    ImagePredictionResponse,
    LocalPredictionExplanationRequest,
    LocalPredictionExplanationResponse,
    PredictRequest,
    PredictResponse,
    PredictSingleRequest,
)
from app.services import inference_service
from app.services.image_model_registry import ImageModelError
from app.services.image_playground import (
    ImagePlaygroundError,
    UploadedImage,
    list_image_model_options,
    predict_images,
)

logger = logging.getLogger(__name__)
router = APIRouter()

_MAX_PREDICT_RECORDS = 10_000
_CSV_READ_CHUNK_SIZE = 64 * 1024
_CSV_NUMERIC_LITERAL = re.compile(
    r"^[+-]?(?:(?:\d+\.?\d*)|(?:\.\d+))(?:[eE][+-]?\d+)?$"
)


def _owned_session_or_404(db: DB, session_id: str, user_id: str):
    session = get_session(db, session_id)
    if session is None or str(session.user_id) != str(user_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


def _owned_model_version_or_404(
    db: DB,
    model_version_id: str,
    user_id: str,
    *,
    require_active: bool = False,
):
    model_version = get_model_version(db, model_version_id)
    if model_version is None:
        raise HTTPException(status_code=404, detail="Model version not found.")
    experiment = get_experiment(db, model_version.experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Model version not found.")
    try:
        _owned_session_or_404(db, experiment.session_id, user_id)
    except HTTPException as exc:
        # Do not reveal whether another user's model identifier is valid.
        raise HTTPException(status_code=404, detail="Model version not found.") from exc
    if require_active and getattr(model_version, "lifecycle_status", "candidate") == "archived":
        raise HTTPException(
            status_code=409,
            detail="Archived model versions must be restored before use.",
        )
    if getattr(model_version, "modality", "tabular") == "image":
        # Tabular record inference can never serve an image model; point
        # at the image Playground endpoints instead of failing obscurely
        # inside the tabular artifact loader.
        raise HTTPException(
            status_code=409,
            detail=(
                "This is an image classification model. Use the image "
                "prediction endpoints (/predict/image/...) with image uploads."
            ),
        )
    return model_version


def _csv_feature_value(value: str, dtype: str):
    """Convert one CSV cell to the value types expected by fitted inference."""
    normalized = value.strip()
    if not normalized:
        return None
    kind = dtype.casefold()
    if inference_service.is_numeric_feature_dtype(kind):
        if not _CSV_NUMERIC_LITERAL.fullmatch(normalized):
            raise inference_service.InvalidPredictionInput(
                "Numeric features must be entered as numbers."
            )
        if kind.startswith(("int", "uint", "long", "short")):
            try:
                exact_number = Decimal(normalized)
            except InvalidOperation as exc:
                raise inference_service.InvalidPredictionInput(
                    "Numeric features must be entered as numbers."
                ) from exc
            if exact_number.is_finite() and exact_number == exact_number.to_integral_value():
                if abs(exact_number) > Decimal(2**53 - 1):
                    raise inference_service.InvalidPredictionInput(
                        "Whole-number features must be within the safe integer range."
                    )
                return int(exact_number)
        number = float(normalized)
        if not math.isfinite(number):
            raise inference_service.InvalidPredictionInput(
                "Numeric features must be finite."
            )
        if number == 0 and re.search(r"[1-9]", normalized):
            raise inference_service.InvalidPredictionInput(
                "Numeric features must be representable finite numbers."
            )
        return number
    if kind in {"bool", "boolean"}:
        lowered = normalized.casefold()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        raise inference_service.InvalidPredictionInput(
            "Boolean features must be true or false."
        )
    return normalized


def _predict_records(
    model_version_id: str,
    records: list[dict],
    db: DB,
    current_user: CurrentUser,
    *,
    strict_schema: bool = False,
) -> PredictResponse:
    """Run inference only for a model owned by the authenticated user."""
    _owned_model_version_or_404(
        db, model_version_id, current_user.id, require_active=True
    )
    
    if len(records) > _MAX_PREDICT_RECORDS:
        raise HTTPException(
            status_code=413,
            detail=f"Too many records. Maximum {_MAX_PREDICT_RECORDS} per request.",
        )

    try:
        if strict_schema:
            return inference_service.run_inference(
                db,
                model_version_id,
                records,
                strict_schema=True,
                user_id=str(current_user.id),
            )
        return inference_service.run_inference(
            db, model_version_id, records, user_id=str(current_user.id)
        )
    except inference_service.InferenceBusyError as exc:
        raise HTTPException(
            status_code=429,
            detail={"code": "inference_busy", "message": str(exc)},
            headers={"Retry-After": "5"},
        ) from exc
    except inference_service.ModelArtifactUnavailable as exc:
        raise HTTPException(status_code=409, detail="The selected model artifact is unavailable.") from exc
    except inference_service.UnsupportedModelOperation as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc
    except inference_service.ModelArtifactCompatibilityError as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc
    except inference_service.InvalidPredictionInput as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Model version not found.") from exc
    except Exception as exc:
        logger.exception("Prediction failed for model version %s", model_version_id)
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from exc


# ---------------------------------------------------------------------------
# Image classification Playground (Phase 8)
# ---------------------------------------------------------------------------

_IMAGE_READ_CHUNK_SIZE = 64 * 1024


def _read_image_upload(file: UploadFile) -> UploadedImage:
    """Read one upload with a hard per-image byte ceiling (memory only)."""
    max_bytes = settings.IMAGE_PREDICT_MAX_IMAGE_SIZE_MB * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    oversized = False
    try:
        while chunk := file.file.read(_IMAGE_READ_CHUNK_SIZE):
            total += len(chunk)
            if total > max_bytes:
                oversized = True
                break
            chunks.append(chunk)
    finally:
        file.file.close()
    return UploadedImage(
        filename=file.filename or "image",
        data=b"".join(chunks),
        oversized=oversized,
    )


def _predict_images_or_http(
    model_version_id: str,
    uploads: list[UploadedImage],
    operation_type: str,
    db: DB,
    current_user: CurrentUser,
) -> ImagePredictionResponse:
    try:
        return predict_images(
            db,
            owner_id=str(current_user.id),
            model_version_id=model_version_id,
            uploads=uploads,
            operation_type=operation_type,
        )
    except (ImageModelError, ImagePlaygroundError) as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=str(exc)
        ) from exc


@router.get("/image/models", response_model=list[ImageModelOption])
def list_image_models(
    db: DB,
    current_user: CurrentUser,
    session_id: str | None = None,
) -> list[ImageModelOption]:
    """Selectable owned image model versions for the Playground."""
    if session_id is not None:
        _owned_session_or_404(db, session_id, current_user.id)
    return list_image_model_options(
        db, str(current_user.id), session_id=session_id
    )


@router.post(
    "/image/{model_version_id}/single",
    response_model=ImagePredictionResponse,
)
def predict_image_single(
    model_version_id: str,
    db: DB,
    current_user: CurrentUser,
    file: UploadFile = File(...),
) -> ImagePredictionResponse:
    """Predict one uploaded image; invalid images are a clear 422."""
    response = _predict_images_or_http(
        model_version_id, [_read_image_upload(file)], "single", db, current_user
    )
    item = response.predictions[0]
    if item.status == "error":
        raise HTTPException(status_code=422, detail=item.error)
    return response


@router.post(
    "/image/{model_version_id}/batch",
    response_model=ImagePredictionResponse,
)
def predict_image_batch(
    model_version_id: str,
    db: DB,
    current_user: CurrentUser,
    files: list[UploadFile] = File(...),
) -> ImagePredictionResponse:
    """Predict a batch of uploaded images with per-image results.

    Count/total-size ceilings reject the whole request (413); individual
    invalid images are reported inline without affecting successes.
    """
    if len(files) > settings.IMAGE_PREDICT_MAX_IMAGES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Too many images. Maximum "
                f"{settings.IMAGE_PREDICT_MAX_IMAGES} per request."
            ),
        )
    uploads = [_read_image_upload(file) for file in files]
    return _predict_images_or_http(
        model_version_id, uploads, "batch", db, current_user
    )


@router.post(
    "/{model_version_id}/batch-csv",
    response_model=BatchCsvPredictionResponse,
)
def predict_csv_batch(
    model_version_id: str,
    db: DB,
    current_user: CurrentUser,
    file: UploadFile = File(...),
) -> BatchCsvPredictionResponse:
    """Validate a bounded CSV and infer valid rows in one batch operation."""
    text_stream: io.TextIOWrapper | None = None
    try:
        model_version = _owned_model_version_or_404(
            db, model_version_id, current_user.id, require_active=True
        )
        if not (file.filename or "").casefold().endswith(".csv"):
            raise HTTPException(status_code=415, detail="Upload a CSV file.")

        max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
        total_bytes = 0
        while chunk := file.file.read(_CSV_READ_CHUNK_SIZE):
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {settings.MAX_FILE_SIZE_MB} MB.",
                )
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded CSV is empty.")
        file.file.seek(0)

        feature_schema, feature_metadata = unpack_stored_feature_schema(
            model_version.schema_json
        )
        if (
            not isinstance(feature_schema, dict)
            or not feature_schema
            or len(feature_schema) > inference_service.MAX_PREDICTION_FEATURES
            or not all(
                isinstance(name, str) and isinstance(dtype, str)
                for name, dtype in feature_schema.items()
            )
        ):
            raise HTTPException(
                status_code=422,
                detail="The registered model input schema is unavailable or unsupported.",
            )

        text_stream = io.TextIOWrapper(file.file, encoding="utf-8-sig", newline="")
        reader = csv.reader(text_stream, strict=True)
        try:
            input_columns = next(reader)
        except StopIteration as exc:
            raise HTTPException(status_code=400, detail="The uploaded CSV has no header.") from exc
        except (csv.Error, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=422, detail="The uploaded CSV is malformed or is not UTF-8.") from exc

        if (
            not input_columns
            or any(not column.strip() for column in input_columns)
            or len(set(input_columns)) != len(input_columns)
        ):
            raise HTTPException(
                status_code=422,
                detail="CSV headers must be non-empty and unique.",
            )

        expected_columns = list(feature_schema)
        missing_columns = [name for name in expected_columns if name not in input_columns]
        if missing_columns:
            unexpected_columns = [
                name for name in input_columns if name not in feature_schema
            ]
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "The CSV is missing required model features.",
                    "missing_columns": missing_columns,
                    "unexpected_columns": unexpected_columns,
                },
            )
        ignored_columns = [
            name for name in input_columns if name not in feature_schema
        ]
        column_positions = {name: index for index, name in enumerate(input_columns)}

        row_results: list[BatchCsvPredictionRow | None] = []
        valid_records: list[dict] = []
        valid_row_indexes: list[int] = []
        try:
            for raw_row in reader:
                if len(row_results) >= _MAX_PREDICT_RECORDS:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Too many records. Maximum {_MAX_PREDICT_RECORDS} per request.",
                    )
                row_number = len(row_results) + 1
                if len(raw_row) != len(input_columns):
                    row_results.append(BatchCsvPredictionRow(
                        row_number=row_number,
                        status="error",
                        error="This CSV row does not contain the same number of cells as the header.",
                    ))
                    continue

                record: dict = {}
                try:
                    for name, dtype in feature_schema.items():
                        cell = raw_row[column_positions[name]]
                        record[name] = _csv_feature_value(cell, dtype)
                    inference_service.validate_prediction_record(model_version, record)
                except inference_service.InvalidPredictionInput as exc:
                    row_results.append(BatchCsvPredictionRow(
                        row_number=row_number,
                        status="error",
                        error=str(exc),
                    ))
                    continue

                row_results.append(None)
                valid_row_indexes.append(len(row_results) - 1)
                valid_records.append(record)
        except csv.Error as exc:
            raise HTTPException(status_code=422, detail="The uploaded CSV is malformed.") from exc
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=422, detail="The uploaded CSV is not valid UTF-8.") from exc

        if not row_results:
            raise HTTPException(status_code=422, detail="The uploaded CSV contains no prediction rows.")

        class_labels = None
        if valid_records:
            try:
                response = _predict_records(
                    model_version_id,
                    valid_records,
                    db,
                    current_user,
                )
                class_labels = response.class_labels
                for prediction_index, row_index in enumerate(valid_row_indexes):
                    if prediction_index >= len(response.predictions):
                        row_results[row_index] = BatchCsvPredictionRow(
                            row_number=row_index + 1,
                            status="error",
                            error="The model returned no prediction for this row.",
                        )
                        continue
                    probabilities = (
                        response.probabilities[prediction_index]
                        if response.probabilities is not None
                        and prediction_index < len(response.probabilities)
                        else None
                    )
                    row_results[row_index] = BatchCsvPredictionRow(
                        row_number=row_index + 1,
                        status="success",
                        prediction=response.predictions[prediction_index],
                        probabilities=probabilities,
                    )
            except HTTPException as exc:
                if exc.status_code == 429 or (
                    exc.status_code == 409
                    and isinstance(exc.detail, dict)
                    and isinstance(exc.detail.get("code"), str)
                ):
                    raise
                safe_error = (
                    str(exc.detail)
                    if exc.status_code < 500 and isinstance(exc.detail, str)
                    else "Batch prediction could not be completed for valid rows."
                )
                for row_index in valid_row_indexes:
                    row_results[row_index] = BatchCsvPredictionRow(
                        row_number=row_index + 1,
                        status="error",
                        error=safe_error,
                    )
            except Exception:
                logger.exception("Batch CSV prediction failed for model version %s", model_version_id)
                for row_index in valid_row_indexes:
                    row_results[row_index] = BatchCsvPredictionRow(
                        row_number=row_index + 1,
                        status="error",
                        error="Batch prediction could not be completed for valid rows.",
                    )

        complete_rows = [row for row in row_results if row is not None]
        successful_rows = sum(row.status == "success" for row in complete_rows)
        return BatchCsvPredictionResponse(
            model_version_id=model_version_id,
            total_rows=len(complete_rows),
            successful_rows=successful_rows,
            failed_rows=len(complete_rows) - successful_rows,
            input_columns=input_columns,
            ignored_columns=ignored_columns,
            class_labels=class_labels,
            rows=complete_rows,
        )
    finally:
        if text_stream is not None:
            try:
                text_stream.detach()
            except (ValueError, OSError):
                pass
        file.file.close()


@router.post("/{model_version_id}", response_model=PredictResponse)
def predict(
    model_version_id: str,
    payload: PredictRequest,
    db: DB,
    current_user: CurrentUser,
) -> PredictResponse:
    """Compatibility batch endpoint; the Model Playground uses the single-record route."""
    return _predict_records(model_version_id, payload.records, db, current_user)


@router.post("/{model_version_id}/single", response_model=PredictResponse)
def predict_single(
    model_version_id: str,
    payload: PredictSingleRequest,
    db: DB,
    current_user: CurrentUser,
) -> PredictResponse:
    """Predict one record after exact schema and value validation."""
    return _predict_records(
        model_version_id,
        [payload.record],
        db,
        current_user,
        strict_schema=True,
    )


@router.post(
    "/{model_version_id}/explain",
    response_model=LocalPredictionExplanationResponse,
)
def explain_single_prediction(
    model_version_id: str,
    payload: LocalPredictionExplanationRequest,
    db: DB,
    current_user: CurrentUser,
) -> LocalPredictionExplanationResponse:
    """Explain one owned model prediction without retaining its input."""
    _owned_model_version_or_404(
        db, model_version_id, current_user.id, require_active=True
    )
    try:
        return inference_service.explain_prediction(
            db,
            model_version_id,
            payload.record,
            payload.prediction,
            user_id=str(current_user.id),
        )
    except inference_service.InferenceBusyError as exc:
        raise HTTPException(
            status_code=429,
            detail={"code": "inference_busy", "message": str(exc)},
            headers={"Retry-After": "5"},
        ) from exc
    except inference_service.InvalidPredictionInput as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Model version not found.") from exc
    except inference_service.ModelArtifactCompatibilityError as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc


@router.get("/models/{session_id}", response_model=list[dict])
def list_models_for_session(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=500)] = 500,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> list[dict]:
    """List registered models only for a session owned by the user."""
    _owned_session_or_404(db, session_id, current_user.id)
    models = [
        model
        for model in list_model_versions(db, session_id, limit, offset)
        if getattr(model, "lifecycle_status", "candidate") != "archived"
    ]
    return [
        {
            "id": model.id,
            "model_name": model.model_name,
            "version": model.version,
            "modality": getattr(model, "modality", "tabular") or "tabular",
            "metrics": model.metrics_json,
            "status": model.lifecycle_status,
        }
        for model in models
    ]
