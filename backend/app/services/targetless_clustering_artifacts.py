"""Shared fitted-result envelope for standalone and composed clustering."""

import numpy as np


def _finite_centers(estimator, name):
    value = getattr(estimator, name, None)
    if value is None:
        return None
    array = np.asarray(value)
    return array if array.ndim == 2 and np.isfinite(array).all() else None


def clustering_result_bundle(
    *,
    run_id,
    model_id,
    estimator_id,
    manifest,
    assignments,
    evaluation,
    estimator,
    mapping,
    row_scope,
    row_id_kind,
):
    return {
        "artifact_format_version": 1,
        "artifact_kind": "fitted_dataset_results",
        "run_id": str(run_id),
        "model_artifact_id": str(model_id),
        "task_type": "clustering",
        "estimator_id": estimator_id,
        "model_manifest": manifest,
        "output_scope": "fitted_rows",
        "output_semantics": {
            "fit_predict": manifest["output_semantics"]["fit_predict"]
        },
        "fitted_row_outputs": {"fit_predict": assignments},
        "clustering_evaluation": evaluation,
        "cluster_centers": _finite_centers(estimator, "cluster_centers_"),
        "subcluster_centers": _finite_centers(estimator, "subcluster_centers_"),
        "source_row_mapping": list(mapping),
        "source_row_scope": row_scope,
        "source_row_id_kind": row_id_kind,
    }
