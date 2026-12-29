"""Owned, read-only visualization data endpoints for the Results workspace."""
from __future__ import annotations

import hashlib
import io
import logging
import math
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import numpy as np
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response

from app.core.artifact_signing import read_verified_artifact_bytes
from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.db import crud
from app.schemas.visualizations import (
    ClusteringVisualizationResponse,
    CompositeVisualizationResponse,
    DimensionalityReductionVisualizationResponse,
    VisualizationResponse,
)
from app.schemas.anomaly_detection import AnomalyVisualizationResponse
from app.services.core_execution_service import load_dataset
from app.services.report_training_state import load_report_training_state
from app.services.targetless_artifacts import (
    TargetlessArtifactError,
    load_dimensionality_reduction_result_artifact,
    load_targetless_model_artifact,
    load_targetless_result_artifact,
)
from app.services.visualization_service import CHART_TYPES, build_visualization, column_summaries
from app.services.dimensionality_reduction_visualization import (
    DEFAULT_DR_VISUALIZATION_POINTS,
    diagnostic_view,
    sample_projection,
    sample_composite_projection,
)
from app.schemas.targetless_composition import CompositionProvenance
from app.core import model_catalog

logger = logging.getLogger(__name__)
router = APIRouter()


def _owned_session(session_id: str, db: DB, current_user: CurrentUser):
    try:
        canonical_id = str(uuid.UUID(session_id))
    except (TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    session = crud.get_session(db, canonical_id)
    if session is None or str(session.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    return session, canonical_id


# Bounded frame cache (P-04): chart changes used to re-read and
# unpickle the full dataset on every request. Keyed by
# (session, mtime, size) so a replaced dataset reloads; bounded by
# both entry count and estimated bytes. Signature verification
# still runs on every load (cache hit included) on the exact bytes
# that would be deserialized, before the cached frame is returned.
_frame_cache: "OrderedDict[tuple[str, str, int], tuple[pd.DataFrame, int]]" = OrderedDict()
_frame_cache_lock = threading.Lock()
_frame_cache_bytes = 0


def _owned_raw_path(session_id: str) -> Path:
    sessions_root = Path(settings.STORAGE_DIR, "sessions").resolve()
    try:
        session_dir = (sessions_root / session_id).resolve(strict=True)
        session_dir.relative_to(sessions_root)
        raw_path = (session_dir / "raw.pkl").resolve(strict=True)
        raw_path.relative_to(session_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.") from exc
    if not raw_path.is_file():
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.")
    return raw_path


def _load_owned_frame(session_id: str) -> pd.DataFrame:
    raw_path = _owned_raw_path(session_id)
    try:
        # BE-15: verified bytes are the bytes deserialized below;
        # the frame-cache key is their content hash.
        data = read_verified_artifact_bytes(
            raw_path, kind="dataset_cache",
            expected_metadata={"session_id": str(session_id)},
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Visualization dataset could not be read (error_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.") from exc
    capacity = int(settings.VISUALIZATION_FRAME_CACHE_ENTRIES)
    key = (session_id, hashlib.sha256(data).hexdigest(), len(data))
    if capacity > 0:
        with _frame_cache_lock:
            cached = _frame_cache.get(key)
            if cached is not None:
                _frame_cache.move_to_end(key)
                # Shallow copy: callers may add columns to their
                # working frame; cached blocks stay untouched.
                return cached[0].copy(deep=False)
    try:
        frame = pd.read_pickle(io.BytesIO(data))
    except Exception as exc:
        logger.warning("Visualization dataset could not be read (error_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.") from exc
    if not isinstance(frame, pd.DataFrame):
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.")
    if capacity > 0:
        global _frame_cache_bytes
        try:
            estimated = int(frame.memory_usage(deep=True).sum())
        except Exception:
            estimated = len(data)
        max_bytes = int(settings.VISUALIZATION_FRAME_CACHE_MAX_MB) * 1024 * 1024
        if max_bytes <= 0 or estimated <= max_bytes:
            with _frame_cache_lock:
                if not _frame_cache:
                    _frame_cache_bytes = 0
                previous = _frame_cache.pop(key, None)
                if previous is not None:
                    _frame_cache_bytes -= previous[1]
                _frame_cache[key] = (frame, estimated)
                _frame_cache_bytes += estimated
                while len(_frame_cache) > capacity or (
                    max_bytes > 0 and _frame_cache_bytes > max_bytes
                ):
                    _evicted_key, (_evicted, evicted_bytes) = _frame_cache.popitem(
                        last=False
                    )
                    _frame_cache_bytes -= evicted_bytes
        return frame.copy(deep=False)
    return frame


def _visualization_etag(session_id: str, request: Request) -> str | None:
    """Strong validator for one visualization request (P-04).

    Derived from the dataset file identity plus the full query
    string, so any dataset replacement or parameter change yields a
    different tag. Returns None when the file cannot be stat'ed
    (the handler then proceeds without conditional handling).
    """
    try:
        stat = _owned_raw_path(session_id).stat()
    except Exception:
        return None
    digest = hashlib.sha256(
        f"{session_id}|{stat.st_mtime_ns}|{stat.st_size}|"
        f"{request.url.query}".encode()
    ).hexdigest()
    return f'"{digest}"'


@router.get("/{session_id}", response_model=VisualizationResponse)
def get_visualization(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    request: Request,
    response: Response,
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    chart: Literal["histogram", "density", "category_frequency", "box", "scatter", "correlation", "missingness", "evaluation"] = "histogram",
    x: str | None = Query(default=None, max_length=255),
    y: str | None = Query(default=None, max_length=255),
    group: str | None = Query(default=None, max_length=255),
    size: str | None = Query(default=None, max_length=255),
    bins: int = Query(default=24, ge=5, le=80),
    bin_width: float | None = Query(default=None, gt=0, allow_inf_nan=False),
    histogram_mode: Literal["count", "density"] = "count",
    value_min: float | None = Query(default=None, allow_inf_nan=False),
    value_max: float | None = Query(default=None, allow_inf_nan=False),
    x_min: float | None = Query(default=None, allow_inf_nan=False),
    x_max: float | None = Query(default=None, allow_inf_nan=False),
    y_min: float | None = Query(default=None, allow_inf_nan=False),
    y_max: float | None = Query(default=None, allow_inf_nan=False),
    group_a: str | None = Query(default=None, max_length=255),
    group_b: str | None = Query(default=None, max_length=255),
    fit: Literal["none", "normal"] = "none",
    features: list[str] | None = Query(default=None, max_length=255),
    limit: int = Query(default=2000, ge=100, le=2000),
    run_id: str | None = Query(default=None, max_length=128),
) -> VisualizationResponse:
    session, canonical_id = _owned_session(session_id, db, current_user)
    # With a run_id the payload also reflects live training state,
    # which the dataset fingerprint cannot capture: no validator.
    etag = _visualization_etag(canonical_id, request) if run_id is None else None
    if etag is not None:
        response.headers["ETag"] = etag
        # Private: the payload is owner-scoped; revalidate always so
        # a replaced dataset is never served stale.
        response.headers["Cache-Control"] = "private, no-cache"
        if if_none_match is not None and if_none_match.strip() == etag:
            return Response(status_code=304, headers={"ETag": etag})
    if run_id is not None:
        run = crud.get_run(db, run_id)
        if run is None or str(run.session_id) != canonical_id or str(run.requested_by) != str(current_user.id):
            raise HTTPException(status_code=404, detail="Analysis run not found")
    frame = _load_owned_frame(canonical_id)
    training_state = load_report_training_state(canonical_id, run_id) if run_id else None
    try:
        chart_result = build_visualization(
            frame,
            chart=chart,
            x=x,
            y=y,
            group=group,
            size=size,
            bins=bins,
            bin_width=bin_width,
            histogram_mode=histogram_mode,
            value_min=value_min,
            value_max=value_max,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            group_a=group_a,
            group_b=group_b,
            fit=fit,
            limit=limit,
            features=[item.strip() for item in features if item.strip()] if features is not None else None,
            training_state=training_state,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return VisualizationResponse(
        session_id=canonical_id,
        run_id=run_id,
        target_column=session.target_column,
        task_type=session.task_type,
        columns=column_summaries(frame),
        available_charts=list(CHART_TYPES),
        **chart_result,
    )


@router.get("/{session_id}/composite", response_model=CompositeVisualizationResponse)
def get_composite_visualization(
    session_id: str, db: DB, current_user: CurrentUser,
    run_id: str = Query(min_length=1, max_length=128),
    x: int = Query(default=0, ge=0, le=9999),
    y: int | None = Query(default=None, ge=0, le=9999),
    limit: int = Query(default=DEFAULT_DR_VISUALIZATION_POINTS, ge=1, le=2000),
) -> CompositeVisualizationResponse:
    _, canonical_id = _owned_session(session_id, db, current_user)
    run = crud.get_run(db, run_id)
    if run is None or str(run.session_id) != canonical_id or str(run.requested_by) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Analysis run not found")
    try:
        provenance = CompositionProvenance.model_validate((run.config_json or {}).get("composition_provenance"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=409, detail="Composite description is unavailable") from None
    if run.status != "succeeded" or provenance.status != "completed" or provenance.run_id != run_id or provenance.session_id != canonical_id:
        raise HTTPException(status_code=409, detail="Composite run is incomplete")
    dr, cluster = provenance.stages
    if not dr.artifacts.result_artifact_id or not cluster.artifacts.result_artifact_id:
        raise HTTPException(status_code=409, detail="Composite results are unavailable")
    try:
        projection = load_dimensionality_reduction_result_artifact(
            db, session_id=canonical_id, artifact_id=dr.artifacts.result_artifact_id, user_id=str(current_user.id))
        assignments = load_targetless_result_artifact(
            db, session_id=canonical_id, artifact_id=cluster.artifacts.result_artifact_id, user_id=str(current_user.id))
        artifact = crud.get_artifact(
            db, canonical_id, cluster.artifacts.result_artifact_id
        )
        if artifact is None:
            raise ValueError("Composite clustering result is unavailable.")
        meta = artifact.meta or {}
        link = (meta.get("targetless_metadata") or {}).get("composition") or {}
        if (str(projection["run"].id) != run_id or meta.get("run_id") != run_id
            or projection["manifest"]["estimator_id"] != dr.estimator_id
            or assignments.get("estimator_id") != cluster.estimator_id
            or assignments.get("model_artifact_id") != cluster.artifacts.model_artifact_id
            or assignments.get("source_row_scope") != projection["source_row_scope"]
            or meta.get("model_artifact_id") != cluster.artifacts.model_artifact_id
            or (projection["artifact"].meta or {}).get("model_artifact_id") != dr.artifacts.model_artifact_id
            or link.get("input_result_artifact_id") != dr.artifacts.result_artifact_id
            or link.get("input_model_artifact_id") != dr.artifacts.model_artifact_id):
            raise ValueError("Composite stage references do not match.")
        contract = projection["manifest"]["dimensionality_reduction"]
        names = contract["output_feature_names"]
        if y is None and len(names) > 1:
            y = next(index for index in range(len(names)) if index != x)
        points = sample_composite_projection(
            projection["matrix"], projection["source_row_mapping"], assignments["source_row_mapping"],
            assignments["fitted_row_outputs"]["fit_predict"], names, x, y, limit)
    except TargetlessArtifactError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from None
    except (KeyError, TypeError, ValueError):
        raise HTTPException(status_code=409, detail="Composite results could not be aligned.") from None
    return CompositeVisualizationResponse(
        session_id=canonical_id, run_id=run_id, result_artifact_id=dr.artifacts.result_artifact_id,
        dr_model_artifact_id=dr.artifacts.model_artifact_id, clustering_result_artifact_id=cluster.artifacts.result_artifact_id,
        estimator_id=dr.estimator_id, estimator_name=model_catalog.get_estimator_spec(dr.estimator_id).display_name,
        clustering_estimator_id=cluster.estimator_id, row_count=len(projection["source_row_mapping"]),
        sample_count=len(points), sampled=len(projection["source_row_mapping"]) > limit,
        source_row_scope=projection["source_row_scope"], component_names=names, x_index=x, y_index=y,
        diagnostics=diagnostic_view(dr.estimator_id, contract["estimator_statistics"]), data=points)


@router.get("/{session_id}/dimensionality-reduction", response_model=DimensionalityReductionVisualizationResponse)
def get_dimensionality_reduction_visualization(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    run_id: str = Query(min_length=1, max_length=128),
    x: int = Query(default=0, ge=0, le=9999),
    y: int | None = Query(default=None, ge=0, le=9999),
    limit: int = Query(default=DEFAULT_DR_VISUALIZATION_POINTS, ge=1, le=2000),
) -> DimensionalityReductionVisualizationResponse:
    """Return selected coordinates from a bounded sample of the fitted projection."""
    _, canonical_id = _owned_session(session_id, db, current_user)
    run = crud.get_run(db, run_id)
    if run is None or str(run.session_id) != canonical_id or str(run.requested_by) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Analysis run not found")
    config = run.config_json if isinstance(run.config_json, dict) else {}
    result = config.get("targetless_result")
    if config.get("execution_kind") != "targetless" or not isinstance(result, dict) or result.get("task_type") != "dimensionality_reduction":
        raise HTTPException(status_code=404, detail="Dimensionality reduction results are unavailable")
    artifact_id = result.get("result_artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise HTTPException(status_code=404, detail="Fitted projection is unavailable")
    try:
        loaded = load_dimensionality_reduction_result_artifact(
            db, session_id=canonical_id, artifact_id=artifact_id, user_id=str(current_user.id)
        )
    except TargetlessArtifactError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from None
    if str(loaded["run"].id) != str(run.id):
        raise HTTPException(status_code=404, detail="Fitted projection is unavailable")
    contract = loaded["manifest"]["dimensionality_reduction"]
    names = contract["output_feature_names"]
    if y is None and len(names) > 1:
        y = next((index for index in range(len(names)) if index != x), None)
    try:
        points = sample_projection(loaded["matrix"], loaded["source_row_mapping"], names, x, y, limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    total = int(loaded["matrix"].shape[0])
    return DimensionalityReductionVisualizationResponse(
        session_id=canonical_id, run_id=str(run.id), result_artifact_id=artifact_id,
        estimator_id=loaded["manifest"]["estimator_id"], estimator_name=str(result.get("estimator_name") or ""),
        row_count=total, sample_count=len(points), sampled=total > limit,
        source_row_scope=loaded["source_row_scope"], component_names=names, x_index=x, y_index=y,
        diagnostics=diagnostic_view(loaded["manifest"]["estimator_id"], contract["estimator_statistics"]),
        data=points,
    )


@router.get("/{session_id}/clustering", response_model=ClusteringVisualizationResponse)
def get_clustering_visualization(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    run_id: str = Query(min_length=1, max_length=128),
    x: str = Query(min_length=1, max_length=255),
    y: str = Query(min_length=1, max_length=255),
    limit: int = Query(default=1500, ge=100, le=2000),
) -> ClusteringVisualizationResponse:
    """Return a source-aligned, bounded scatter sample for one owned clustering run."""
    session, canonical_id = _owned_session(session_id, db, current_user)
    run = crud.get_run(db, run_id)
    if run is None or str(run.session_id) != canonical_id or str(run.requested_by) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Analysis run not found")
    config = run.config_json if isinstance(run.config_json, dict) else {}
    result = config.get("targetless_result")
    if config.get("execution_kind") != "targetless" or not isinstance(result, dict) or result.get("task_type") != "clustering":
        raise HTTPException(status_code=404, detail="Clustering results are not available for this run")
    result_artifact_id = result.get("result_artifact_id") or result.get("artifact_id")
    artifact = crud.get_artifact(db, canonical_id, str(result_artifact_id))
    if artifact is not None and artifact.artifact_type != "targetless_result":
        artifact = None
    if artifact is None:
        raise HTTPException(status_code=404, detail="Fitted clustering results are unavailable")
    try:
        bundle = load_targetless_result_artifact(
            db, session_id=canonical_id, artifact_id=str(artifact.id), user_id=str(current_user.id)
        )
    except TargetlessArtifactError as exc:
        detail: dict[str, Any] = {"code": exc.code, "message": str(exc)}
        if exc.diagnostics is not None:
            detail["diagnostics"] = exc.diagnostics
        raise HTTPException(status_code=409, detail=detail) from None
    artifact_meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    targetless_meta = artifact_meta.get("targetless_metadata")
    targetless_meta = targetless_meta if isinstance(targetless_meta, dict) else {}
    features = targetless_meta.get("input_columns")
    if not isinstance(features, list) or not features or any(not isinstance(item, str) for item in features):
        raise HTTPException(status_code=409, detail={"code": "invalid_artifact_schema", "message": "The clustering artifact does not contain a supported feature schema."})
    if x not in features or y not in features or x == y:
        raise HTTPException(status_code=422, detail="Choose two different fitted features for the scatter plot.")
    labels_by_operation = bundle.get("fitted_row_outputs")
    labels_by_operation = labels_by_operation if isinstance(labels_by_operation, dict) else {}
    label_name = next((name for name in ("fit_predict", "predict") if name in labels_by_operation), None)
    labels = labels_by_operation.get(label_name) if label_name else None
    mapping = bundle.get("source_row_mapping")
    if labels is None or not isinstance(mapping, list) or len(labels) != len(mapping):
        raise HTTPException(status_code=409, detail={"code": "invalid_fitted_outputs", "message": "Cluster labels do not align with the fitted-row mapping."})
    try:
        frame = load_dataset(db, canonical_id)
    except Exception as exc:
        logger.warning("Clustering visualization data unavailable (error_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=409, detail="The dataset rows for this clustering visualization are unavailable.") from None
    if not isinstance(frame, pd.DataFrame):
        raise HTTPException(status_code=409, detail="The dataset rows for this clustering visualization are unavailable.")
    source_ids = frame.attrs.get("_source_row_ids")
    if not isinstance(source_ids, (list, tuple)) or len(source_ids) != len(frame):
        raise HTTPException(status_code=409, detail={"code": "source_mapping_unavailable", "message": "The source-row identifiers needed to align this visualization are unavailable."})

    def source_key(value: Any) -> tuple[str, str]:
        if hasattr(value, "item"):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
        return type(value).__name__, repr(value)

    positions = {source_key(value): index for index, value in enumerate(source_ids)}
    aligned_positions = [positions.get(source_key(value)) for value in mapping]
    if any(position is None for position in aligned_positions):
        raise HTTPException(status_code=409, detail={"code": "source_mapping_mismatch", "message": "The saved fitted-row mapping no longer matches the loaded dataset. Open the fitted-row artifact for its preserved mapping."})
    if not pd.api.types.is_numeric_dtype(frame[x]) or not pd.api.types.is_numeric_dtype(frame[y]):
        raise HTTPException(status_code=422, detail="Scatter axes must be numeric fitted features.")
    total = len(mapping)
    sample_count = min(total, limit)
    if total > sample_count:
        sample_indices = np.linspace(0, total - 1, num=sample_count, dtype=np.int64).tolist()
    else:
        sample_indices = list(range(total))
    points: list[dict[str, Any]] = []
    for result_index in sample_indices:
        frame_position = aligned_positions[result_index]
        if frame_position is None:
            continue
        try:
            x_value = float(frame.iloc[frame_position][x])
            y_value = float(frame.iloc[frame_position][y])
            cluster_id = int(labels[result_index])
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(x_value) or not math.isfinite(y_value):
            continue
        source_row_id = mapping[result_index]
        if hasattr(source_row_id, "item"):
            source_row_id = source_row_id.item()
        if not isinstance(source_row_id, (str, int, float, bool, type(None))):
            source_row_id = str(source_row_id)
        points.append({"row_index": result_index, "source_row_id": source_row_id, "cluster_id": cluster_id, "x": x_value, "y": y_value})
    summary = result.get("clustering_summary")
    summary = summary if isinstance(summary, dict) else {}
    centers: list[dict[str, Any]] = []
    center_dimensions: list[str] = []
    centers_truncated = False
    raw_centers = bundle.get("cluster_centers")
    model_artifact_id = bundle.get("model_artifact_id")
    model_artifact = crud.get_artifact(db, canonical_id, str(model_artifact_id))
    if model_artifact is not None and model_artifact.artifact_type != "targetless_model":
        model_artifact = None
    if model_artifact is not None and raw_centers is not None:
        try:
            model_bundle = load_targetless_model_artifact(
                db, session_id=canonical_id, artifact_id=str(model_artifact.id), user_id=str(current_user.id)
            )
            center_matrix = np.asarray(raw_centers)
            processed_names = model_bundle.get("processed_feature_names")
            if center_matrix.ndim == 2 and isinstance(processed_names, list) and len(processed_names) == center_matrix.shape[1]:
                center_dimensions = [str(name) for name in processed_names[:20]]
                centers_truncated = center_matrix.shape[0] > 50 or center_matrix.shape[1] > 20
                for cluster_index, center in enumerate(center_matrix[:50, :20]):
                    centers.append({
                        "cluster_id": cluster_index,
                        "coordinates": {name: float(value) for name, value in zip(center_dimensions, center, strict=False) if math.isfinite(float(value))},
                    })
        except TargetlessArtifactError as exc:
            detail: dict[str, Any] = {"code": exc.code, "message": str(exc)}
            if exc.diagnostics is not None:
                detail["diagnostics"] = exc.diagnostics
            raise HTTPException(status_code=409, detail=detail) from None
    return ClusteringVisualizationResponse(
        session_id=canonical_id,
        run_id=str(run.id),
        estimator_id=str(result.get("estimator_id") or artifact_meta.get("estimator_id") or ""),
        x=x,
        y=y,
        row_count=total,
        sample_count=len(points),
        sampled=total > limit,
        source_row_scope=str(targetless_meta.get("source_row_scope") or "unknown"),
        features=list(features),
        cluster_summary=summary,
        center_dimensions=center_dimensions,
        centers=centers,
        centers_truncated=centers_truncated,
        data=points,
        limitations=["Scatter plot shows the selected two fitted features; it is not a dimensionality reduction projection.", "Displayed points are a bounded deterministic sample of the fitted-row results."],
    )


@router.get("/{session_id}/anomaly", response_model=AnomalyVisualizationResponse)
def get_anomaly_visualization(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    run_id: str = Query(min_length=1, max_length=128),
    x: str | None = Query(default=None, max_length=255),
    y: str | None = Query(default=None, max_length=255),
    limit: int = Query(default=1500, ge=100, le=2000),
) -> AnomalyVisualizationResponse:
    """Return bounded, source-aligned anomaly plots for one owned run."""
    session, canonical_id = _owned_session(session_id, db, current_user)
    run = crud.get_run(db, run_id)
    if run is None or str(run.session_id) != canonical_id or str(run.requested_by) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Analysis run not found")
    config = run.config_json if isinstance(run.config_json, dict) else {}
    result = config.get("targetless_result")
    if config.get("execution_kind") != "targetless" or not isinstance(result, dict) or result.get("task_type") != "anomaly_detection":
        raise HTTPException(status_code=404, detail="Anomaly results are not available for this run")
    if y is not None and x is None:
        raise HTTPException(status_code=422, detail="Choose a feature for the horizontal axis before choosing a second feature.")
    result_artifact_id = result.get("result_artifact_id") or result.get("artifact_id")
    artifact = crud.get_artifact(db, canonical_id, str(result_artifact_id))
    if artifact is not None and artifact.artifact_type != "targetless_result":
        artifact = None
    if artifact is None:
        raise HTTPException(status_code=404, detail="Fitted anomaly results are unavailable")
    try:
        bundle = load_targetless_result_artifact(
            db, session_id=canonical_id, artifact_id=str(artifact.id), user_id=str(current_user.id)
        )
    except TargetlessArtifactError as exc:
        detail: dict[str, Any] = {"code": exc.code, "message": str(exc)}
        if exc.diagnostics is not None:
            detail["diagnostics"] = exc.diagnostics
        raise HTTPException(status_code=409, detail=detail) from None
    artifact_meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    targetless_meta = artifact_meta.get("targetless_metadata")
    targetless_meta = targetless_meta if isinstance(targetless_meta, dict) else {}
    features = targetless_meta.get("input_columns")
    if not isinstance(features, list) or not features or any(not isinstance(item, str) for item in features):
        raise HTTPException(status_code=409, detail={"code": "invalid_artifact_schema", "message": "The anomaly artifact does not contain a supported feature schema."})
    if x is not None and (x not in features or (y is not None and (y not in features or y == x))):
        raise HTTPException(status_code=422, detail="Choose distinct features from the fitted input schema.")

    anomaly = bundle.get("anomaly_outputs")
    anomaly = anomaly if isinstance(anomaly, dict) else {}
    mapping = bundle.get("source_row_mapping")
    if not isinstance(mapping, list):
        raise HTTPException(status_code=409, detail={"code": "invalid_fitted_outputs", "message": "The anomaly source-row mapping is unavailable."})
    summary = result.get("anomaly_summary")
    summary = summary if isinstance(summary, dict) else {}
    threshold = anomaly.get("threshold") if isinstance(anomaly.get("threshold"), dict) else summary.get("threshold", {})
    threshold = threshold if isinstance(threshold, dict) else {}
    labels = anomaly.get("model_label")
    raw_scores = anomaly.get("raw_score")
    anomaly_scores = anomaly.get("anomaly_score")
    fitted_available = labels is not None and raw_scores is not None and anomaly_scores is not None
    source_scope = str(bundle.get("source_row_scope") or "unknown")
    score_method = anomaly.get("raw_score_method") if isinstance(anomaly.get("raw_score_method"), str) else summary.get("raw_score_method")
    score_direction = anomaly.get("raw_score_direction") if isinstance(anomaly.get("raw_score_direction"), str) else summary.get("raw_score_direction")
    if not fitted_available:
        return AnomalyVisualizationResponse(
            session_id=canonical_id,
            run_id=str(run.id),
            estimator_id=str(result.get("estimator_id") or artifact_meta.get("estimator_id") or ""),
            row_count=len(mapping),
            sample_count=0,
            sampled=len(mapping) > limit,
            source_row_scope=source_scope,
            features=list(features),
            x=x,
            y=y,
            fitted_row_outputs_available=False,
            model_score_method=score_method if isinstance(score_method, str) else None,
            model_score_direction=score_direction if isinstance(score_direction, str) else None,
            threshold=threshold,
            distribution={},
            anomaly_percentage=None,
            external_evaluation=summary.get("external_evaluation") if isinstance(summary.get("external_evaluation"), dict) else None,
            limitations=["LOF novelty mode fits a reference model but does not score its fitted rows. Visualization requires unseen records to be scored in Playground."],
        )

    if not (len(mapping) == len(labels) == len(raw_scores) == len(anomaly_scores)):
        raise HTTPException(status_code=409, detail={"code": "invalid_fitted_outputs", "message": "Anomaly labels and scores do not align with the source-row mapping."})
    if x is not None and y is not None and x == y:
        raise HTTPException(status_code=422, detail="Choose two different fitted features for the scatter plot.")
    frame: pd.DataFrame | None = None
    aligned_positions: list[int] = []
    if x is not None:
        if y is not None and x == y:
            raise HTTPException(status_code=422, detail="Choose two different fitted features for the scatter plot.")
        try:
            frame = load_dataset(db, canonical_id)
        except Exception as exc:
            logger.warning("Anomaly visualization data unavailable (error_type=%s)", type(exc).__name__)
            raise HTTPException(status_code=409, detail="The saved dataset rows for this anomaly visualization are unavailable.") from None
        if not isinstance(frame, pd.DataFrame):
            raise HTTPException(status_code=409, detail="The saved dataset rows for this anomaly visualization are unavailable.")
        source_ids = frame.attrs.get("_source_row_ids")
        if not isinstance(source_ids, (list, tuple)) or len(source_ids) != len(frame):
            raise HTTPException(status_code=409, detail={"code": "source_mapping_unavailable", "message": "Source-row identifiers needed to align this visualization are unavailable."})

        def source_key(value: Any) -> tuple[str, str]:
            if hasattr(value, "item"):
                try:
                    value = value.item()
                except (TypeError, ValueError):
                    pass
            return type(value).__name__, repr(value)

        positions = {source_key(value): index for index, value in enumerate(source_ids)}
        aligned_positions = [positions.get(source_key(value), -1) for value in mapping]
        if any(position < 0 for position in aligned_positions):
            raise HTTPException(status_code=409, detail={"code": "source_mapping_mismatch", "message": "The saved anomaly mapping does not match the loaded dataset."})
        for feature in (x, y):
            if feature is not None and (feature not in frame or not pd.api.types.is_numeric_dtype(frame[feature])):
                raise HTTPException(status_code=422, detail=f"Feature '{feature}' must be a numeric fitted feature for this plot.")

    labels_array = np.asarray(labels, dtype=np.int8)
    scores_array = np.asarray(anomaly_scores, dtype=np.float64)
    anomaly_count = int(np.count_nonzero(labels_array == -1))
    inlier_count = int(np.count_nonzero(labels_array == 1))
    histogram_count = min(24, max(5, int(math.sqrt(len(scores_array)))))
    counts, edges = np.histogram(scores_array, bins=histogram_count)
    histogram = [
        {"start": float(edges[index]), "end": float(edges[index + 1]), "count": int(counts[index])}
        for index in range(len(counts))
    ]
    quantiles = {
        "min": float(np.min(scores_array)),
        "p05": float(np.quantile(scores_array, 0.05)),
        "p25": float(np.quantile(scores_array, 0.25)),
        "p50": float(np.quantile(scores_array, 0.5)),
        "p75": float(np.quantile(scores_array, 0.75)),
        "p95": float(np.quantile(scores_array, 0.95)),
        "p99": float(np.quantile(scores_array, 0.99)),
        "max": float(np.max(scores_array)),
    }
    total = len(mapping)
    base_sample = np.linspace(0, total - 1, num=min(total, limit), dtype=np.int64)
    top_indices = np.argsort(-scores_array, kind="stable")[: min(50, total)]
    sample_indices = np.asarray(sorted(set(base_sample.tolist()) | set(top_indices.tolist())), dtype=np.int64)
    if len(sample_indices) > limit:
        sample_indices = sample_indices[:limit]

    def safe_source_id(value: Any) -> Any:
        if hasattr(value, "item"):
            value = value.item()
        return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)

    def point(result_index: int, *, include_features: bool) -> dict[str, Any]:
        item: dict[str, Any] = {
            "row_index": result_index,
            "source_row_id": safe_source_id(mapping[result_index]),
            "normalized_label": "anomaly" if int(labels_array[result_index]) == -1 else "inlier",
            "anomaly_score": float(scores_array[result_index]),
        }
        if include_features and frame is not None:
            frame_position = aligned_positions[result_index]
            def finite_feature_value(feature: str | None) -> float | None:
                if feature is None:
                    return None
                value = float(frame.iloc[frame_position][feature])
                return value if math.isfinite(value) else None

            item["x_value"] = finite_feature_value(x)
            item["y_value"] = finite_feature_value(y)
        return item

    data = [point(int(index), include_features=x is not None) for index in sample_indices]
    top_anomalies = [point(int(index), include_features=False) for index in top_indices[:25]]
    raw_distribution = summary.get("normal_anomalous_distribution")
    distribution = raw_distribution if isinstance(raw_distribution, dict) else {"inlier": inlier_count, "anomaly": anomaly_count}
    raw_quantiles = summary.get("anomaly_score_quantiles")
    if isinstance(raw_quantiles, dict):
        quantiles = {
            str(key): float(value)
            for key, value in raw_quantiles.items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
    return AnomalyVisualizationResponse(
        session_id=canonical_id,
        run_id=str(run.id),
        estimator_id=str(result.get("estimator_id") or artifact_meta.get("estimator_id") or ""),
        row_count=total,
        sample_count=len(data),
        sampled=total > len(data),
        source_row_scope=source_scope,
        features=list(features),
        x=x,
        y=y,
        fitted_row_outputs_available=True,
        model_score_method=score_method if isinstance(score_method, str) else None,
        model_score_direction=score_direction if isinstance(score_direction, str) else None,
        threshold=threshold,
        distribution={"inlier": int(distribution.get("inlier", inlier_count)), "anomaly": int(distribution.get("anomaly", anomaly_count))},
        anomaly_percentage=float(distribution.get("anomaly", anomaly_count)) * 100.0 / total if total else 0.0,
        score_quantiles=quantiles,
        score_histogram=histogram,
        top_anomalies=top_anomalies,
        data=data,
        external_evaluation=summary.get("external_evaluation") if isinstance(summary.get("external_evaluation"), dict) else None,
        limitations=[
            "Normalized anomaly scores are not probabilities and are not directly comparable across estimators.",
            "Points are a bounded deterministic sample; source-row IDs remain aligned with fitted outputs.",
        ],
    )
