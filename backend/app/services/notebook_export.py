"""Build portable notebook exports from a run's recorded configuration.

Sources, in authority order, are only records saved with the run itself:
the supervised report-training snapshot, the canonical
``execution_configuration`` in ``AnalysisRun.config_json``, and the
targetless/composition provenance recorded with the run. Current session
or UI settings are never used to reconstruct an old run.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config.settings import settings
from app.core import model_catalog
from app.core.portable_notebook import (
    Environment,
    PortableNotebookError,
    build_image_portable_notebook,
    build_portable_notebook,
)
from app.services.image_contracts import ImageContractError, parse_run_config
from app.services.image_training import KNOWN_PRETRAINED_WEIGHTS
from app.services.report_training_state import load_report_training_state


def _model_record(identifier: str, task_type: str, params: dict | None, seed: int | None = None) -> dict[str, Any]:
    try:
        spec = model_catalog.get_estimator_spec(identifier, task_type=task_type)
    except (ValueError, KeyError) as exc:
        raise PortableNotebookError(
            f"Recorded model {identifier!r} is not in the {task_type} "
            "estimator catalog; no fallback model is substituted."
        ) from exc
    merged = dict(spec.notebook_parameters)
    merged.update(model_catalog.effective_estimator_parameters(spec, params or {}))
    # Catalog factories resolve this placeholder from server settings; the
    # recorded split seed is the portable equivalent.
    # Recorded seed wins over the server default (CR3-27).
    merged = {
        k: ((int(seed) if seed is not None else int(settings.RANDOM_STATE))
            if v == "__RANDOM_STATE__" else v)
        for k, v in merged.items()
    }
    return {
        "name": spec.display_name,
        "id": spec.id,
        "module": spec.sklearn_module,
        "class": spec.estimator_class,
        "params": merged,
    }


def _fs_provenance(
    summary: Any, execution: Any, shadow: Any = None
) -> dict[str, Any]:
    summary = summary if isinstance(summary, dict) else {}
    execution = execution if isinstance(execution, dict) else {}
    # H1: the headline summary describes the production refit on ALL
    # rows (holdout included); embedding its selected names in a
    # notebook that refits on training rows only leaks holdout
    # information into the expected selection.  Export the
    # evaluation-pipeline summary (training partition only) instead,
    # and refuse when only the production-refit names were recorded
    # or when the recorded names were truncated at the metadata cap
    # (a partial list would silently select a different feature set).
    evaluation_summary = summary.get("evaluation_summary")
    if isinstance(evaluation_summary, dict) and evaluation_summary:
        summary = evaluation_summary
    elif summary.get("summary_scope") == "production_refit":
        raise PortableNotebookError(
            "Only the production-refit feature selection (fit on all "
            "rows, holdout included) was recorded for this run; "
            "exporting it would leak holdout information into the "
            "notebook, so no notebook is generated.",
            code="missing_reproducibility_metadata",
        )
    truncated = summary.get("selected_feature_names_truncated")
    if isinstance(truncated, int) and truncated > 0:
        raise PortableNotebookError(
            "The recorded selected-feature list was truncated at the "
            f"metadata cap ({truncated} name(s) omitted), so the "
            "notebook cannot reproduce the recorded selection "
            "faithfully; no partial feature list is exported.",
            code="missing_reproducibility_metadata",
        )
    policy = execution.get("policy") if isinstance(execution.get("policy"), dict) else {}
    benchmark = (
        execution.get("benchmark_provenance")
        if isinstance(execution.get("benchmark_provenance"), dict)
        else {}
    )
    provenance: dict[str, Any] = {
        "enabled": bool(summary.get("enabled")),
        "method": summary.get("method"),
        "selected_feature_names": summary.get("selected_feature_names"),
        "selected_feature_names_truncated": truncated,
        "summary_scope": summary.get("summary_scope"),
        "fit_partition": summary.get("fit_partition"),
        "retained_features": summary.get("retained_features"),
        "excluded_feature_names": summary.get("excluded_feature_names"),
        "selection_order": summary.get("selection_order"),
        "ranking": summary.get("ranking") or summary.get("feature_ranking"),
        "original_feature_mapping": summary.get("original_feature_mapping"),
        "source": execution.get("source"),
        "decision_reason": policy.get("decision_reason") or execution.get("decision_reason"),
        "policy_version": policy.get("policy_version"),
        "policy_rule_id": policy.get("policy_rule_id"),
        "benchmark_id": benchmark.get("benchmark_id"),
        "benchmark_fingerprint": benchmark.get("benchmark_fingerprint"),
        "attempts": execution.get("attempts"),
        "outcome": execution.get("outcome"),
    }
    if execution.get("outcome") not in (None, "applied", "opted_out"):
        provenance["fallback"] = {
            "outcome": execution.get("outcome"),
            "attempts": execution.get("attempts"),
        }
    if isinstance(shadow, dict) and shadow:
        provenance["shadow"] = {
            "status": shadow.get("status"),
            "policy_version": shadow.get("policy_version"),
            "decision_reason": shadow.get("decision_reason"),
            "config": shadow.get("config"),
        }
    return {k: v for k, v in provenance.items() if v is not None}


def _supervised_recorded(session, run) -> dict[str, Any] | None:
    state = load_report_training_state(str(session.id), str(run.id))
    config = run.config_json if isinstance(run.config_json, dict) else {}
    execution_config = (
        config.get("execution_configuration")
        if isinstance(config.get("execution_configuration"), dict)
        else {}
    )
    if state is None and not execution_config:
        return None
    state = state or {}
    task_type = state.get("task_type") or execution_config.get("task_type")
    if task_type not in {"classification", "regression"}:
        return None
    evaluation = state.get("evaluation") if isinstance(state.get("evaluation"), dict) else {}
    effective = (
        execution_config.get("effective_training")
        if isinstance(execution_config.get("effective_training"), dict)
        else {}
    )
    split = {
        "test_size": evaluation.get("test_size", effective.get("test_size")),
        "random_state": evaluation.get("random_state", effective.get("random_state")),
        "method": evaluation.get("split_method") or "holdout",
        "test_rows": evaluation.get("test_rows"),
    }
    model_name = state.get("best_model")
    if not model_name:
        candidates = effective.get("model_candidates") or []
        model_name = candidates[0] if len(candidates) == 1 else None
    if not model_name:
        raise PortableNotebookError(
            "The recorded best model was not saved with this run; no "
            "fallback model is substituted.",
            code="missing_reproducibility_metadata",
        )
    fs_config = state.get("feature_selection_config") or execution_config.get(
        "feature_selection"
    )
    execution = state.get("feature_selection_execution")
    if execution is None:
        for key in (
            "feature_selection_auto_policy",
            "feature_selection_recommendation_execution",
        ):
            record = config.get(key)
            if isinstance(record, dict) and isinstance(record.get("execution"), dict):
                execution = record["execution"]
                break
    preprocessing = state.get("preprocessing_config")
    if preprocessing is None:
        preprocessing = execution_config.get("preprocessing")
    if preprocessing is None:
        raise PortableNotebookError(
            "The recorded preprocessing configuration was not saved with "
            "this run, so full reproduction is unavailable for it.",
            code="missing_reproducibility_metadata",
        )
    return {
        "task_type": task_type,
        "target_column": state.get("target_column") or execution_config.get("target_column"),
        "feature_columns": execution_config.get("feature_columns")
        or state.get("feature_columns"),
        "preprocessing_config": preprocessing,
        "feature_selection_config": fs_config,
        "feature_selection": _fs_provenance(
            state.get("feature_selection"), execution, state.get("feature_selection_shadow")
        ),
        "model": _model_record(str(model_name), task_type, state.get("tuning_params"), seed=split.get("random_state")),
        "split": split,
        "seed": split.get("random_state"),
        "training_controls": state.get("training_controls") or {},
        "evaluation": {
            "metric": state.get("metric"),
            "best_score": state.get("best_score"),
            "final_test_metrics": state.get("final_test_metrics"),
        },
    }


def _targetless_recorded(session, run) -> dict[str, Any] | None:
    config = run.config_json if isinstance(run.config_json, dict) else {}
    execution_config = (
        config.get("execution_configuration")
        if isinstance(config.get("execution_configuration"), dict)
        else {}
    )
    result = config.get("targetless_result") if isinstance(config.get("targetless_result"), dict) else {}
    provenance = (
        config.get("composition_provenance")
        if isinstance(config.get("composition_provenance"), dict)
        else None
    )
    if execution_config.get("operation_kind") == "targetless_composition" or provenance:
        stages_config = execution_config.get("stages") or []
        stages: list[dict[str, Any]] = []
        if len(stages_config) == 2:
            task_by_stage = {
                "dimensionality_reduction": "dimensionality_reduction",
                "clustering": "clustering",
            }
            for stage in stages_config:
                stages.append(
                    {
                        "stage": stage.get("stage"),
                        "model": _model_record(
                            str(stage.get("estimator_id") or ""),
                            task_by_stage.get(stage.get("stage"), "clustering"),
                            stage.get("estimator_parameters"),
                        ),
                    }
                )
        elif provenance and isinstance(provenance.get("stages"), list):
            task_by_stage = {
                "dimensionality_reduction": "dimensionality_reduction",
                "clustering": "clustering",
            }
            for stage in provenance["stages"]:
                stages.append(
                    {
                        "stage": stage.get("stage"),
                        "model": _model_record(
                            str(stage.get("estimator_id") or ""),
                            task_by_stage.get(stage.get("stage"), "clustering"),
                            stage.get("approved_parameters"),
                        ),
                    }
                )
        feature_columns = execution_config.get("feature_columns")
        if not feature_columns:
            raise PortableNotebookError(
                "The recorded composite feature columns were not saved with "
                "this run, so full reproduction is unavailable for it.",
                code="missing_reproducibility_metadata",
            )
        tracking = (provenance or {}).get("feature_selection") or {}
        return {
            "task_type": "dr_clustering_composite",
            "feature_columns": list(feature_columns),
            "preprocessing_config": execution_config.get("preprocessing") or {},
            "feature_selection_config": execution_config.get("feature_selection"),
            "feature_selection": _fs_provenance(
                {
                    "enabled": tracking.get("status") == "applied",
                    "selected_feature_names": [
                        item.get("name")
                        for item in tracking.get("selected") or []
                        if isinstance(item, dict) and item.get("name")
                    ]
                    or None,
                    "fallback": tracking.get("fallback"),
                },
                {"outcome": tracking.get("status")},
            ),
            "stages": stages,
            "excluded_session_target_column": execution_config.get(
                "excluded_session_target_column"
            ),
            "seed": int(settings.RANDOM_STATE),
        }
    if execution_config.get("operation_kind") != "targetless":
        return None
    task_type = execution_config.get("task_type")
    if task_type not in {"clustering", "anomaly_detection", "dimensionality_reduction"}:
        raise PortableNotebookError(
            f"Unsupported recorded targetless task type: {task_type!r}."
        )
    tracking = {}
    metadata = result.get("execution_metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("feature_selection"), dict):
        tracking = metadata["feature_selection"]
    return {
        "task_type": task_type,
        "feature_columns": execution_config.get("feature_columns"),
        "preprocessing_config": execution_config.get("preprocessing") or {},
        "feature_selection_config": execution_config.get("feature_selection"),
        "feature_selection": _fs_provenance(
            {
                "enabled": tracking.get("status") == "applied",
                "selected_feature_names": [
                    item.get("name")
                    for item in tracking.get("selected") or []
                    if isinstance(item, dict) and item.get("name")
                ]
                or None,
                "fallback": tracking.get("fallback"),
            },
            {"outcome": tracking.get("status")},
        ),
        "model": _model_record(
            str(execution_config.get("estimator_id") or ""),
            task_type,
            execution_config.get("estimator_parameters"),
        ),
        "evaluation_target_column": execution_config.get("evaluation_target_column"),
        "evaluation_anomaly_label_value": execution_config.get(
            "evaluation_anomaly_label_value"
        ),
        "excluded_session_target_column": execution_config.get(
            "excluded_session_target_column"
        ),
        "seed": int(settings.RANDOM_STATE),
    }


def _image_recorded(session, run) -> dict[str, Any] | None:
    """Recorded image config only; never current session/UI settings."""
    config_json = run.config_json if isinstance(run.config_json, dict) else {}
    if config_json.get("execution_kind") != "image_classification":
        return None
    try:
        config = parse_run_config(config_json)
    except ImageContractError as exc:
        raise PortableNotebookError(
            "The recorded image training configuration is invalid, so a "
            "faithful notebook cannot be generated.",
            code="missing_reproducibility_metadata",
        ) from exc
    if len(config.class_names) < 2 or not config.dataset_fingerprint:
        raise PortableNotebookError(
            "The recorded image class names/dataset fingerprint were not "
            "saved with this run; no settings are invented from the "
            "current session.",
            code="missing_reproducibility_metadata",
        )
    if config.pretrained and (
        config.pretrained_weights
        not in KNOWN_PRETRAINED_WEIGHTS.get(config.architecture, {})
    ):
        raise PortableNotebookError(
            f"Recorded pretrained weights {config.pretrained_weights!r} "
            f"are not a known identifier for {config.architecture}; no "
            "fallback weights are substituted."
        )
    # The backend dataset fingerprint also covers source_split and
    # original_path, which a portable notebook cannot reconstruct from a
    # supplied folder/ZIP.  Embed the content fingerprint (class + content
    # SHA-256, the exact formula the notebook recomputes) derived from the
    # session manifest instead.  load_manifest returns the manifest dict;
    # any failure to read/parse it, or a manifest that no longer matches
    # the recorded run, fails the export loudly rather than emitting a
    # notebook whose fingerprint check can never pass (ML-1).
    import hashlib as _hashlib
    import re as _re

    from app.services.image_dataset_service import (
        ImageDatasetError,
        load_manifest,
    )

    try:
        manifest = load_manifest(session)
    except ImageDatasetError as exc:
        raise PortableNotebookError(
            "The image dataset manifest for this run is unavailable, so "
            "the notebook cannot verify the exact recorded dataset; no "
            "unverifiable notebook is generated.",
            code="missing_reproducibility_metadata",
        ) from exc
    if manifest.get("dataset_fingerprint") != config.dataset_fingerprint:
        raise PortableNotebookError(
            "The current image dataset no longer matches the fingerprint "
            "recorded with this run, so a faithful notebook cannot be "
            "generated from it.",
            code="missing_reproducibility_metadata",
        )
    entries = manifest.get("images")
    if not isinstance(entries, list) or not entries:
        raise PortableNotebookError(
            "The image dataset manifest lists no images, so the recorded "
            "dataset cannot be verified in a portable notebook.",
            code="missing_reproducibility_metadata",
        )
    pairs: list[tuple[str, str]] = []
    for entry in entries:
        class_name = entry.get("class_name") if isinstance(entry, dict) else None
        sha256 = entry.get("sha256") if isinstance(entry, dict) else None
        if (
            not isinstance(class_name, str)
            or class_name not in config.class_names
            or not isinstance(sha256, str)
            or not _re.fullmatch(r"[a-f0-9]{64}", sha256)
        ):
            raise PortableNotebookError(
                "The image dataset manifest contains an entry without a "
                "valid class name/content hash, so the recorded dataset "
                "cannot be verified in a portable notebook.",
                code="missing_reproducibility_metadata",
            )
        pairs.append((class_name, sha256))
    # Ingestion stores each (class, content) once; dedupe defensively so
    # the embedded fingerprint matches notebook discovery exactly.
    content_fingerprint = _hashlib.sha256("".join(
        f"{class_name}\0{sha256}\n" for class_name, sha256 in sorted(set(pairs))
    ).encode("utf-8")).hexdigest()
    return {
        "task_type": "image_classification",
        "config": config.model_dump(mode="json"),
        "dataset": {
            "layout": "class folders, split/class folders, wrapper, "
                      "ZIP, or labels.csv manifest",
            "class_names": list(config.class_names),
            "dataset_fingerprint": config.dataset_fingerprint,
            "content_fingerprint": content_fingerprint,
            "extensions": ["jpg", "jpeg", "png", "webp", "bmp"],
        },
        "seed": config.seed,
    }


def recorded_configuration(session, run) -> dict[str, Any]:
    """Return the recorded configuration or raise an explicit export error."""
    recorded = (
        _image_recorded(session, run)
        or _targetless_recorded(session, run)
        or _supervised_recorded(session, run)
    )
    if recorded is None:
        raise PortableNotebookError(
            "Full reproduction is unavailable for this run: its recorded "
            "configuration was not saved. No settings were invented from "
            "the current session or UI.",
            code="missing_reproducibility_metadata",
        )
    return recorded


def export_notebook(session, run, environment: Environment) -> tuple[dict[str, Any], str]:
    """Return (notebook dict, download filename) for an owned run.

    Download, Colab, and Kaggle all render through this one function, so
    the direct handoff (Drive/Kaggle transfer of the notebook file only,
    never the dataset) works for image runs exactly as for tabular runs.
    """
    recorded = recorded_configuration(session, run)
    if recorded.get("task_type") == "image_classification":
        notebook = build_image_portable_notebook(
            environment=environment,
            run_id=str(run.id),
            recorded=recorded,
        )
    else:
        metadata = (
            session.dataset_meta if isinstance(session.dataset_meta, dict) else {}
        )
        dataset_filename = (
            metadata.get("original_filename")
            or metadata.get("filename")
            or Path(str(session.source_path or "data.csv")).name
            or "data.csv"
        )
        notebook = build_portable_notebook(
            environment=environment,
            run_id=str(run.id),
            dataset_filename=str(dataset_filename),
            recorded=recorded,
        )
    suffix = {"download": "notebook", "colab": "colab", "kaggle": "kaggle"}[environment]
    filename = f"melyron-{suffix}-{str(run.id).replace(chr(45), chr(95))[:16]}.ipynb"
    return notebook, filename
