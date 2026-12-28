"""Backward-compatible storage helpers for registered model input schemas."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


_SCHEMA_VERSION_KEY = "__melyron_schema_version__"
_FEATURES_KEY = "__melyron_features__"
_FEATURE_METADATA_KEY = "__melyron_feature_metadata__"
_SCHEMA_VERSION = 2


def make_stored_feature_schema(
    feature_dtypes: Mapping[str, str], fitted_pipeline: Any
) -> dict[str, Any]:
    """Keep the legacy dtype map when possible; annotate fitted date-like inputs."""
    named_steps = getattr(fitted_pipeline, "named_steps", {})
    preprocessor = named_steps.get("prep") if isinstance(named_steps, Mapping) else None
    date_columns = getattr(preprocessor, "date_columns_", ())
    if not date_columns and isinstance(named_steps, Mapping):
        # CR37: SFS pipelines carry prep="passthrough"; the fitted date
        # metadata lives on the selector's final preprocessor.
        selector = named_steps.get("feature_selection")
        final_preprocessor = getattr(selector, "final_preprocessor_", None)
        date_columns = getattr(final_preprocessor, "date_columns_", ())
    feature_names = set(feature_dtypes)
    date_features = {
        name: {"logical_type": "date_like"}
        for name in date_columns
        if isinstance(name, str) and name in feature_names
    }
    if not date_features:
        return dict(feature_dtypes)
    return {
        _SCHEMA_VERSION_KEY: _SCHEMA_VERSION,
        _FEATURES_KEY: dict(feature_dtypes),
        _FEATURE_METADATA_KEY: date_features,
    }


def unpack_stored_feature_schema(schema: object) -> tuple[object, object]:
    """Return feature dtypes and annotations from legacy or annotated storage."""
    if isinstance(schema, dict) and schema.get(_SCHEMA_VERSION_KEY) == _SCHEMA_VERSION:
        return schema.get(_FEATURES_KEY), schema.get(_FEATURE_METADATA_KEY, {})
    # Previously registered models store the dtype map directly.
    return schema, {}


def has_date_like_metadata(metadata: object, feature_name: str) -> bool:
    if not isinstance(metadata, dict):
        return False
    feature_metadata = metadata.get(feature_name)
    return (
        isinstance(feature_metadata, dict)
        and feature_metadata.get("logical_type") == "date_like"
    )
