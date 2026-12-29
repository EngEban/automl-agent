"""Stage publication using the existing targetless artifact formats."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from app.core.artifact_signing import sign_artifact
from app.core.artifact_manifest import build_model_manifest
from app.db.models import Artifact
from app.services.targetless_execution_service import _artifact_directory, _sha256_file
from app.services.targetless_clustering_artifacts import clustering_result_bundle

logger = logging.getLogger(__name__)


class StagePublication:
    """Coordinate one database transaction and compensate this attempt's files.

    File renames are individually atomic. A process crash can leave unregistered
    files, since the database and filesystem do not share a transaction.
    """

    def __init__(self, db):
        self.db = db
        self.paths: list[Path] = []

    def track(self, *paths: Path):
        self.paths.extend(paths)

    def commit(self):
        self.db.commit()
        self.paths.clear()

    def rollback(self):
        self.db.rollback()
        for path in self.paths:
            try:
                path.unlink(missing_ok=True)
                path.with_name(path.name + ".sig.json").unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove an unpublished stage file")
        self.paths.clear()


def persist_clustering_stage(
    db,
    *,
    publication: StagePublication,
    run,
    spec,
    parameters,
    outcome,
    dr_model_id: str,
    dr_result_id: str,
    input_dtype: str,
    checkpoint,
):
    """Write the same fitted-model/result envelopes used by standalone clustering."""
    import os

    run_id, session_id = str(run.id), str(run.session_id)
    directory = _artifact_directory(session_id, run_id)
    nonce = uuid.uuid4().hex
    model_path = directory / f"clustering_model_{nonce}.joblib"
    result_path = directory / f"clustering_result_{nonce}.joblib"
    pending_model = directory / f".{nonce}.model.pending"
    pending_result = directory / f".{nonce}.result.pending"
    publication.track(model_path, result_path, pending_model, pending_result)
    manifest = build_model_manifest(
        spec, outcome.estimator, "clustering", estimator_parameters=dict(parameters)
    )
    names = list(outcome.feature_names)
    schema = {name: input_dtype for name in names}
    alignment = outcome.row_alignment
    link = {
        "operation_kind": "targetless_composition",
        "stage": "clustering",
        "input_stage": "dimensionality_reduction",
        "input_model_artifact_id": dr_model_id,
        "input_result_artifact_id": dr_result_id,
        "evaluation_space": "dr_components",
    }
    summary = {
        "cluster_count": int(outcome.evaluation["cluster_count"]),
        "cluster_size_distribution": dict(
            list(outcome.evaluation["cluster_size_distribution"].items())[:50]
        ),
        "cluster_size_distribution_truncated": len(
            outcome.evaluation["cluster_size_distribution"]
        )
        > 50,
        "noise_count": int(outcome.evaluation["noise_count"]),
        "noise_ratio": float(outcome.evaluation["noise_ratio"]),
        "evaluation_scope": outcome.evaluation["evaluation_scope"],
        "metric_sample_rows": int(outcome.evaluation["metric_sample_rows"]),
        "metrics": dict(outcome.evaluation["metrics"]),
        "warnings": list(outcome.evaluation["warnings"][:20]),
    }
    metadata = {
        "operation_kind": "targetless",
        "task_type": "clustering",
        "estimator_id": spec.id,
        "input_columns": names,
        "input_feature_schema": schema,
        "processed_feature_names": names,
        "output_scope": "fitted_rows",
        "output_operations": ["fit_predict"],
        "source_row_scope": alignment.scope,
        "source_row_id_kind": alignment.id_kind,
        "source_row_count": len(alignment.mapping),
        "source_row_mapping_sha256": alignment.mapping_sha256,
        "clustering_summary": summary,
        "effective_parameters": dict(parameters),
        "composition": link,
    }
    # The clustering model consumes components. This identity pipeline describes
    # that input space and does not implement composed inference.
    identity = Pipeline(
        [("components", FunctionTransformer(feature_names_out="one-to-one"))]
    )
    identity.fit(np.empty((0, len(names))))
    bundle = {
        "artifact_format_version": 1,
        "artifact_kind": "fitted_model",
        "pipeline": identity,
        "estimator": outcome.estimator,
        "task_type": "clustering",
        "input_columns": names,
        "feature_schema": schema,
        "processed_feature_names": names,
        "model_manifest": manifest,
        "targetless_metadata": metadata,
    }
    checkpoint("clustering model serialization")
    joblib.dump(bundle, pending_model)
    model_digest = _sha256_file(pending_model)
    model = Artifact(
        session_id=session_id,
        artifact_type="targetless_model",
        file_path=str(model_path),
        meta={
            "run_id": run_id,
            "operation_kind": "targetless",
            "artifact_format_version": 1,
            "task_type": "clustering",
            "estimator_id": spec.id,
            "supported_operations": sorted(
                set(manifest["training_operations"] + manifest["new_row_operations"])
            ),
            "output_semantics": manifest["output_semantics"],
            "model_manifest": manifest,
            "targetless_metadata": metadata,
            "artifact_sha256": model_digest,
        },
    )
    db.add(model)
    db.flush()
    result_bundle = clustering_result_bundle(
        run_id=run_id,
        model_id=model.id,
        estimator_id=spec.id,
        manifest=manifest,
        assignments=outcome.assignments,
        evaluation=outcome.evaluation,
        estimator=outcome.estimator,
        mapping=alignment.mapping,
        row_scope=alignment.scope,
        row_id_kind=alignment.id_kind,
    )
    checkpoint("clustering result serialization")
    joblib.dump(result_bundle, pending_result)
    result_digest = _sha256_file(pending_result)
    checkpoint("clustering artifact publication")
    os.replace(pending_model, model_path)
    sign_artifact(
        model_path, kind="targetless_artifact",
        metadata={
            "session_id": session_id, "run_id": run_id,
            "owner_id": str(run.requested_by),
        },
    )
    os.replace(pending_result, result_path)
    sign_artifact(
        result_path, kind="targetless_artifact",
        metadata={
            "session_id": session_id, "run_id": run_id,
            "owner_id": str(run.requested_by),
        },
    )
    result = Artifact(
        session_id=session_id,
        artifact_type="targetless_result",
        file_path=str(result_path),
        meta={
            "run_id": run_id,
            "operation_kind": "targetless",
            "artifact_format_version": 1,
            "task_type": "clustering",
            "estimator_id": spec.id,
            "model_artifact_id": str(model.id),
            "supported_operations": ["fit_predict"],
            "output_semantics": result_bundle["output_semantics"],
            "model_manifest": manifest,
            "targetless_metadata": metadata,
            "artifact_sha256": result_digest,
        },
    )
    db.add(result)
    db.flush()
    model.meta = {**model.meta, "result_artifact_id": str(result.id)}
    return {
        "model_artifact_id": str(model.id),
        "result_artifact_id": str(result.id),
        "model_artifact_sha256": model_digest,
        "result_artifact_sha256": result_digest,
    }
