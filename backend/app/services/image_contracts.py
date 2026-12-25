"""Mapping helpers between image contracts and existing table columns.

No parallel ``image_*`` tables: image payloads live under the ``"image"``
key of the existing JSON columns, next to the explicit ``modality``
columns used for filtering.  Every read path validates through the
Pydantic schemas so a corrupted or hand-edited payload fails loudly
instead of being trusted.
"""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from app.schemas.image_classification import (
    ImageDatasetMeta,
    ImageEvaluationSummary,
    ImageModelMetadata,
    ImageTrainingConfig,
)

IMAGE_PAYLOAD_KEY = "image"


class ImageContractError(ValueError):
    """A stored image payload is missing or does not match its schema."""


def dataset_meta_payload(meta: ImageDatasetMeta) -> dict[str, Any]:
    """Value for ``Session.dataset_meta`` of an image dataset session."""
    return {IMAGE_PAYLOAD_KEY: meta.model_dump(mode="json")}


def parse_dataset_meta(dataset_meta: dict[str, Any] | None) -> ImageDatasetMeta:
    raw = (dataset_meta or {}).get(IMAGE_PAYLOAD_KEY)
    if not isinstance(raw, dict):
        raise ImageContractError("Session has no image dataset metadata.")
    try:
        return ImageDatasetMeta.model_validate(raw)
    except ValidationError as exc:
        raise ImageContractError(
            f"Stored image dataset metadata is invalid: {exc.errors()[0]['msg']}"
        ) from exc


def run_config_payload(config: ImageTrainingConfig) -> dict[str, Any]:
    """Value merged into ``AnalysisRun.config_json`` / ``Experiment.config_json``."""
    return {IMAGE_PAYLOAD_KEY: config.model_dump(mode="json")}


def parse_run_config(config_json: dict[str, Any] | None) -> ImageTrainingConfig:
    raw = (config_json or {}).get(IMAGE_PAYLOAD_KEY)
    if not isinstance(raw, dict):
        raise ImageContractError("Run has no image training configuration.")
    try:
        return ImageTrainingConfig.model_validate(raw)
    except ValidationError as exc:
        raise ImageContractError(
            f"Stored image training configuration is invalid: {exc.errors()[0]['msg']}"
        ) from exc


def model_version_payloads(
    metadata: ImageModelMetadata,
    evaluation: ImageEvaluationSummary | None,
    config: ImageTrainingConfig,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """``(schema_json, parameters_json, metrics_json)`` for a ModelVersion row."""
    schema_json = {IMAGE_PAYLOAD_KEY: metadata.model_dump(mode="json")}
    parameters_json = {IMAGE_PAYLOAD_KEY: config.model_dump(mode="json")}
    metrics_json: dict[str, Any] = {}
    if evaluation is not None:
        metrics_json[IMAGE_PAYLOAD_KEY] = evaluation.model_dump(mode="json")
        # Flat headline metrics keep generic registry/report code working
        # without image-specific knowledge.
        metrics_json["accuracy"] = evaluation.accuracy
        metrics_json["macro_f1"] = evaluation.macro_f1
    return schema_json, parameters_json, metrics_json


def parse_model_metadata(schema_json: dict[str, Any] | None) -> ImageModelMetadata:
    raw = (schema_json or {}).get(IMAGE_PAYLOAD_KEY)
    if not isinstance(raw, dict):
        raise ImageContractError("Model version has no image model metadata.")
    try:
        return ImageModelMetadata.model_validate(raw)
    except ValidationError as exc:
        raise ImageContractError(
            f"Stored image model metadata is invalid: {exc.errors()[0]['msg']}"
        ) from exc
