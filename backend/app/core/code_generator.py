"""Generate portable, reproducible Jupyter notebooks for trained models."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path, PurePosixPath

from app.config.settings import settings
from app.core.model_catalog import EstimatorSpec, get_estimator_spec
from app.utils.filenames import dataset_artifact_filename

logger = logging.getLogger(__name__)


def _source_lines(source: str) -> list[str]:
    """Return notebook source in Jupyter's preferred line-oriented format."""
    return source.splitlines(keepends=True)


def _quoted(value: str) -> str:
    """Serialize a value as a safe Python string literal."""
    return json.dumps(str(value), ensure_ascii=False)


def _portable_filename(dataset_filename: str) -> str:
    """Return a safe basename that preserves the uploaded filename where possible."""
    raw_filename = str(dataset_filename or "").replace("\x00", "")
    filename = PurePosixPath(raw_filename.replace("\\", "/")).name
    filename = re.sub(r'[\x00-\x1f\x7f<>:"|?*]', "_", filename)
    filename = filename.rstrip(" .")
    return filename if filename not in {"", ".", ".."} else "data.csv"


def _notebook_estimator_spec(task_type: str, model_name: str) -> EstimatorSpec:
    """Resolve the catalog entry; unknown models are an explicit error.

    A reproduction notebook must never silently substitute a fallback
    estimator for the model the run actually trained.
    """
    if task_type not in {"classification", "regression"}:
        raise ValueError("Notebook generation supports supervised tasks only.")
    try:
        return get_estimator_spec(model_name, task_type=task_type)
    except ValueError as exc:
        raise ValueError(
            f"Recorded model {model_name!r} is not in the {task_type} "
            "estimator catalog, so no reproduction notebook can be "
            "generated for it. No fallback model was substituted."
        ) from exc



def _recorded_selector_config(
    feature_selection: dict | None,
    feature_selection_config: dict | None,
    feature_selection_execution: dict | None,
) -> dict | None:
    """Resolve the selector configuration that actually executed.

    Authority order: the resolved configuration saved with the run, then the
    final effective attempt of the Auto/recommendation execution record. A
    fitted summary without a recorded input configuration cannot be refit
    faithfully, so that case is an explicit error instead of a guess.
    """
    if isinstance(feature_selection_config, dict) and feature_selection_config:
        return dict(feature_selection_config)
    execution = (
        feature_selection_execution
        if isinstance(feature_selection_execution, dict)
        else {}
    )
    for attempt in execution.get("attempts") or []:
        if (
            isinstance(attempt, dict)
            and attempt.get("final_effective_method")
            and isinstance(attempt.get("configuration"), dict)
        ):
            return dict(attempt["configuration"])
    summary = feature_selection if isinstance(feature_selection, dict) else {}
    if summary.get("enabled") is True:
        raise ValueError(
            "The recorded run applied feature selection "
            f"({summary.get('method') or 'unknown method'}) but its resolved "
            "selector configuration was not saved with the run, so a "
            "reproduction notebook cannot refit it faithfully."
        )
    return None


def _notebook_fs_markdown(
    *,
    selector_config: dict | None,
    feature_selection: dict | None,
    feature_selection_execution: dict | None,
    feature_selection_shadow: dict | None,
) -> str:
    summary = feature_selection if isinstance(feature_selection, dict) else {}
    execution = (
        feature_selection_execution
        if isinstance(feature_selection_execution, dict)
        else {}
    )
    shadow = (
        feature_selection_shadow
        if isinstance(feature_selection_shadow, dict)
        else {}
    )
    lines = ["## Feature selection (recorded with the training run)", ""]
    if selector_config is not None:
        lines.append(
            f"- Applied selector: `{selector_config.get('method')}` with "
            f"recorded parameters `{json.dumps(selector_config, sort_keys=True)}`."
        )
        if summary.get("input_features") is not None:
            # ML-9: the headline summary describes the delivered
            # production refit (all rows after evaluation); the
            # evaluation-pipeline selection reproduced below is the
            # separately labelled evaluation_summary.
            evaluation_summary = summary.get("evaluation_summary")
            if isinstance(evaluation_summary, dict) and evaluation_summary:
                lines.append(
                    "- Delivered model: selector refit on all rows after "
                    f"evaluation ({summary.get('fit_rows', 'unknown')} rows): "
                    f"{summary.get('input_features')} transformed features in, "
                    f"{summary.get('retained_features', 'unknown')} retained. "
                    "The evaluation-pipeline selection (training partition "
                    "only, holdout excluded) is reproduced and checked below."
                )
            else:
                lines.append(
                    f"- Fitted on the training partition only "
                    f"({summary.get('fit_rows', 'unknown')} rows): "
                    f"{summary.get('input_features')} transformed features in, "
                    f"{summary.get('retained_features', 'unknown')} retained. "
                    "Holdout rows were excluded from selection."
                )
        if summary.get("method") == "sfs":
            lines.append(
                "- SFS has no importance ranking; the recorded selection "
                "order is reproduced and checked below."
            )
    elif execution.get("outcome") == "opted_out":
        opt_out = execution.get("opt_out") or {}
        lines.append(
            "- Not applied: the user opted out of automatic feature "
            f"selection ({opt_out.get('reason') or 'recorded opt-out'}). "
            "This notebook reproduces the baseline pipeline."
        )
    elif execution.get("outcome") == "baseline_better_than_selector":
        lines.append(
            "- Not applied: the proposed selector was compared with the "
            "no-selector baseline on the same cross-validation folds and "
            "the baseline scored better, so it was kept. This notebook "
            "reproduces the baseline pipeline."
        )
    elif execution.get("outcome") == "baseline_after_selection_failures":
        lines.append(
            "- Not applied: every planned selector attempt failed and the "
            "baseline was trained. The failed attempts are recorded below; "
            "this notebook reproduces the baseline pipeline."
        )
    elif execution:
        lines.append(
            f"- Not applied (outcome: `{execution.get('outcome')}`). "
            "This notebook reproduces the baseline pipeline."
        )
    else:
        lines.append(
            "- Not applied: no selector was configured for this run. This "
            "notebook reproduces the baseline pipeline."
        )
    policy = execution.get("policy") if isinstance(execution.get("policy"), dict) else {}
    if execution:
        lines.append(
            f"- Source: `{execution.get('source')}`"
            + (
                f" · policy rule `{policy.get('policy_rule_id')}`"
                f" · policy version `{policy.get('policy_version')}`"
                if policy.get("policy_version") is not None
                else ""
            )
            + (
                f" · recommendation `{execution.get('recommendation_id')}`"
                if execution.get("recommendation_id")
                else ""
            )
            + "."
        )
        if policy.get("decision_reason"):
            lines.append(f"- Decision reason: {policy['decision_reason']}")
        attempts = execution.get("attempts") or []
        if attempts:
            rendered = "; ".join(
                f"#{attempt.get('attempt')} {attempt.get('method')} → "
                f"{attempt.get('status')}"
                + (
                    f" ({attempt.get('failure_category')})"
                    if attempt.get("failure_category")
                    else ""
                )
                for attempt in attempts
                if isinstance(attempt, dict)
            )
            lines.append(f"- Recorded attempts (fallback is explicit): {rendered}.")
        benchmark = execution.get("benchmark_provenance")
        if isinstance(benchmark, dict) and benchmark.get("benchmark_id"):
            lines.append(
                f"- Benchmark provenance: benchmark `{benchmark['benchmark_id']}`"
                f" · candidate `{benchmark.get('candidate_id')}`"
                f" · benchmark fingerprint `{benchmark.get('benchmark_fingerprint')}`"
                f" · rank {benchmark.get('rank')} under the recorded "
                "benchmark conditions. The configuration was adopted as a "
                "pending recommendation and approved before training."
            )
        fingerprint = execution.get("dataset_fingerprint")
        if isinstance(fingerprint, dict) and fingerprint.get("sha256"):
            lines.append(
                f"- Dataset fingerprint: `{fingerprint['sha256']}` "
                f"({fingerprint.get('algorithm')})."
            )
    if shadow:
        shadow_config = shadow.get("config") if isinstance(shadow.get("config"), dict) else {}
        lines.append(
            "- Shadow proposal (audit only, never applied): "
            f"`{shadow_config.get('method') or 'none'}`"
            f" · status `{shadow.get('status')}`"
            f" · policy version `{shadow.get('policy_version')}`. "
            f"{shadow.get('decision_reason') or ''}"
        )
        fingerprint = shadow.get("dataset_fingerprint")
        if isinstance(fingerprint, dict) and fingerprint.get("sha256"):
            lines.append(
                f"- Dataset fingerprint: `{fingerprint['sha256']}` "
                f"({fingerprint.get('algorithm')})."
            )
    return "\n".join(lines)


def generate_notebook(
    session_id: str,
    dataset_filename: str,
    target_column: str,
    task_type: str,
    best_model_name: str,
    tuning_params: dict | None = None,
    feature_selection: dict | None = None,
    dataset_name: str | None = None,
    output_dir: Path | None = None,
    *,
    feature_selection_config: dict | None = None,
    feature_selection_execution: dict | None = None,
    feature_selection_shadow: dict | None = None,
    preprocessing_config: dict | None = None,
    training_controls: dict | None = None,
    evaluation: dict | None = None,
) -> Path:
    """Generate a Melyron-backed reproduction notebook for one training run.

    The notebook refits the recorded preprocessing configuration and the
    recorded feature selector through the same production code paths
    (``prepare_xy_for_training``, ``build_preprocessor``,
    ``build_training_pipeline``) with the run's recorded holdout split. It
    requires a Melyron backend checkout, like the targetless notebooks.
    An unknown model, a missing recorded preprocessing configuration, or a
    missing recorded split is an explicit error: nothing is silently
    substituted with hardcoded preprocessing or a fallback estimator.
    """
    from app.core.feature_selection import selector_config_dict
    from app.core.preprocessing import normalize_preprocessing_config

    expected_filename = _portable_filename(dataset_filename)
    if task_type not in {"classification", "regression"}:
        raise ValueError(
            "Notebook generation requires the run's recorded supervised "
            f"task type; got {task_type!r}."
        )
    if not str(target_column or "").strip():
        raise ValueError(
            "Notebook generation requires the run's recorded target column."
        )
    if not str(best_model_name or "").strip():
        raise ValueError(
            "Notebook generation requires the run's recorded best model; "
            "no fallback model is substituted."
        )
    model_spec = _notebook_estimator_spec(task_type, best_model_name)
    if preprocessing_config is None:
        raise ValueError(
            "The recorded preprocessing configuration was not saved with "
            "this run, so a reproduction notebook cannot be generated "
            "without inventing preprocessing settings."
        )
    if not isinstance(preprocessing_config, dict):
        raise ValueError("The recorded preprocessing configuration is invalid.")
    recorded_preprocessing = normalize_preprocessing_config(preprocessing_config)
    selector_config = selector_config_dict(
        _recorded_selector_config(
            feature_selection,
            feature_selection_config,
            feature_selection_execution,
        )
    )
    evaluation_record = evaluation if isinstance(evaluation, dict) else {}
    test_size = evaluation_record.get("test_size")
    random_state = evaluation_record.get("random_state")
    if not isinstance(test_size, (int, float)) or isinstance(test_size, bool):
        raise ValueError(
            "The recorded holdout split (test_size) was not saved with this "
            "run, so a reproduction notebook cannot recreate its split."
        )
    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise ValueError(
            "The recorded holdout split (random_state) was not saved with "
            "this run, so a reproduction notebook cannot recreate its split."
        )
    split_method = evaluation_record.get("split_method") or "holdout"
    controls = training_controls if isinstance(training_controls, dict) else {}
    # CR1: group/time runs must reproduce their leakage-safe holdout,
    # never fall back to a random split with the split column as a
    # predictor. The column comes from evaluation metadata, falling
    # back to the recorded training controls.
    split_strategy = (
        evaluation_record.get("split_strategy")
        or controls.get("split_strategy")
        or ("group" if split_method == "group_holdout"
            else "time" if split_method == "time_holdout" else "random")
    )
    split_column = (
        evaluation_record.get("group_column")
        or evaluation_record.get("time_column")
        or controls.get("group_column")
        or controls.get("time_column")
    )
    if split_strategy in {"group", "time"} and not split_column:
        raise ValueError(
            f"The recorded {split_strategy} holdout split column was not "
            "saved with this run, so a reproduction notebook cannot "
            "recreate its split without leaking."
        )
    summary = feature_selection if isinstance(feature_selection, dict) else {}
    # ML-9: the notebook refits the evaluation pipeline, so its expected
    # selection comes from the evaluation summary, not the production
    # refit summary.
    evaluation_summary = summary.get("evaluation_summary")
    expected_summary = (
        evaluation_summary
        if isinstance(evaluation_summary, dict) and evaluation_summary
        else summary
    )
    recorded = {
        "target_column": str(target_column),
        "task_type": task_type,
        "model_name": str(best_model_name),
        "estimator_id": model_spec.id,
        "tuning_params": tuning_params or {},
        "preprocessing_config": recorded_preprocessing,
        "feature_selection_config": selector_config,
        "split": {
            "method": split_method,
            "strategy": split_strategy,
            "split_column": split_column,
            "test_size": float(test_size),
            "random_state": int(random_state),
            "test_rows": evaluation_record.get("test_rows"),
        },
        "training_controls": {
            key: controls.get(key)
            for key in ("cv_folds", "cv_scoring")
            if controls.get(key) is not None
        },
        "expected_selected_feature_names": expected_summary.get("selected_feature_names"),
        "expected_selection_order": expected_summary.get("selection_order"),
        "expected_retained_features": expected_summary.get("retained_features"),
        "expected_input_features": expected_summary.get("input_features"),
    }
    recorded_json = json.dumps(recorded, ensure_ascii=False, sort_keys=True)

    intro = (
        "# Melyron reproduction notebook\n\n"
        f"Target: `{target_column}`\n\n"
        f"Task: `{task_type}`\n\n"
        f"Model: `{best_model_name}` (`{model_spec.id}`)\n\n"
        "This notebook requires the Melyron backend checkout (run it with "
        "`backend/` as the working directory, or an installed checkout on "
        "`PYTHONPATH`). It refits the run's recorded preprocessing "
        "configuration and feature selector through the production code "
        "paths and recreates the recorded holdout split; it does not load "
        "the fitted model artifact and does not substitute hardcoded "
        "preprocessing or a fallback model.\n\n"
        f"Place the original dataset file `{expected_filename}` beside the "
        "notebook (or set `DATASET_PATH` below). Use the same file the run "
        "was trained on; a different file will not reproduce the recorded "
        "selection."
    )
    fs_markdown = _notebook_fs_markdown(
        selector_config=selector_config,
        feature_selection=feature_selection,
        feature_selection_execution=feature_selection_execution,
        feature_selection_shadow=feature_selection_shadow,
    )

    config_cell = f'''# Recorded resolved configuration of the original training run.
import json
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from IPython.display import display
except ImportError:  # plain Python execution
    display = print
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

from app.config.settings import settings
from app.core.data_loader import load_from_bytes
from app.core.model_catalog import get_estimator_spec
from app.core.model_selector import is_categorical_target_schema
from app.core.preprocessing import build_preprocessor, prepare_xy_for_training
from app.core.split_strategy import holdout_indices, validate_split_column
from app.core.trainer import (
    apply_training_class_weights,
    build_training_pipeline,
    feature_selection_summary,
    split_training_data,
    split_training_data_after_inference,
)

RECORDED = json.loads({json.dumps(recorded_json, ensure_ascii=False)})
DATASET_PATH = Path({expected_filename!r})
print("Recorded configuration loaded:", json.dumps(RECORDED, indent=2, sort_keys=True))
'''

    load_cell = '''# 1. Load the dataset through Melyron's production loader (same parsing
# and column normalization as the original run).
if not DATASET_PATH.is_file():
    raise FileNotFoundError(
        f"Dataset file {DATASET_PATH} was not found. Place the original "
        "dataset beside this notebook or set DATASET_PATH to it."
    )
df = load_from_bytes(DATASET_PATH.read_bytes(), DATASET_PATH.name)
target_col = RECORDED["target_column"]
if target_col not in df.columns:
    raise KeyError(f"Target column {target_col!r} not found in the dataset.")
print(f"Dataset shape: {df.shape}")
display(df.head())
'''

    split_cell = '''# 2. Prepare X/y and recreate the recorded holdout split. The selector
# and preprocessing are fitted on the training partition only.
X, y, target_operations = prepare_xy_for_training(df, target_col)
split = RECORDED["split"]
if split.get("strategy") in {"group", "time"}:
    # Reproduce the recorded leakage-safe holdout exactly; the split
    # column is identity/time, never a predictor.
    split_column = split["split_column"]
    if split_column not in X.columns:
        raise KeyError(
            f"Split column {split_column!r} not found in the dataset."
        )
    validate_split_column(
        X, strategy=split["strategy"], split_column=split_column,
        target_column=target_col,
    )
    train_idx, test_idx, _split_metadata = holdout_indices(
        X, y, strategy=split["strategy"], split_column=split_column,
        task_type=RECORDED["task_type"],
        test_size=float(split["test_size"]),
        random_state=int(split["random_state"]),
    )
    X = X.drop(columns=[split_column])
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
elif split["method"] == "training_inference_probe_holdout":
    # The original run inferred the task type from a training probe before
    # drawing the holdout; reproduce that exact split and verify the
    # recorded split settings still match this backend's configuration.
    if float(settings.TEST_SIZE) != float(split["test_size"]) or int(settings.RANDOM_STATE) != int(split["random_state"]):
        raise RuntimeError(
            "This backend's TEST_SIZE/RANDOM_STATE differ from the recorded "
            "split, so the inference-probe holdout cannot be recreated here."
        )
    X_train, X_test, y_train, y_test, inferred_task = split_training_data_after_inference(
        X, y, target_name=target_col
    )
    if inferred_task != RECORDED["task_type"]:
        raise RuntimeError(
            f"Inferred task type {inferred_task!r} differs from the recorded "
            f"{RECORDED['task_type']!r}; the dataset does not match the run."
        )
else:
    X_train, X_test, y_train, y_test = split_training_data(
        X,
        y,
        RECORDED["task_type"],
        test_size=float(split["test_size"]),
        random_state=int(split["random_state"]),
    )
if split.get("test_rows") is not None and len(X_test) != int(split["test_rows"]):
    raise RuntimeError(
        f"Holdout has {len(X_test)} rows but the run recorded "
        f"{split['test_rows']}; the dataset does not match the run."
    )

# Fit the target-label mapping on training labels only, as training did.
target_encoder = None
if RECORDED["task_type"] == "classification" and is_categorical_target_schema(y):
    target_encoder = LabelEncoder()
    target_encoder.fit(y_train)
    y_train = pd.Series(target_encoder.transform(y_train), index=y_train.index, name=y.name)
    y_test = pd.Series(target_encoder.transform(y_test), index=y_test.index, name=y.name)
print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
'''

    pipeline_cell = '''# 3. Rebuild preprocessing + feature selection + model from the recorded
# configuration through the production pipeline builder. No hardcoded
# preprocessing and no fallback model: an unknown estimator raises.
preprocessor, preprocessing_operations = build_preprocessor(
    X, RECORDED["preprocessing_config"]
)
spec = get_estimator_spec(RECORDED["model_name"], task_type=RECORDED["task_type"])
if spec.id != RECORDED["estimator_id"]:
    raise RuntimeError(
        f"Recorded model {RECORDED['model_name']!r} now resolves to "
        f"{spec.id!r}, not the recorded {RECORDED['estimator_id']!r}."
    )
model = spec.factory()
if RECORDED["tuning_params"]:
    model.set_params(**RECORDED["tuning_params"])
[(model_name, model)], imbalance_operation = apply_training_class_weights(
    [(RECORDED["model_name"], model)], y_train, RECORDED["task_type"]
)
pipeline = build_training_pipeline(
    preprocessor,
    model,
    feature_selection_config=RECORDED["feature_selection_config"],
    task_type=RECORDED["task_type"],
    cv_folds=RECORDED["training_controls"].get("cv_folds"),
    cv_scoring=RECORDED["training_controls"].get("cv_scoring"),
    projected_rows=len(X),
)
print("Pipeline steps:", [name for name, _ in pipeline.steps])
pipeline.fit(X_train, y_train)
print("Model trained successfully.")
'''

    selection_cell = '''# 4. Inspect the reproduced feature selection and compare it with the
# recorded result. A mismatch means the dataset or environment differs
# from the original run; it is reported, never hidden.
reproduced = feature_selection_summary(pipeline, fit_rows=len(X_train))
if reproduced.get("enabled"):
    print(f"Selector: {reproduced['method']} · {reproduced['input_features']} transformed features in, {reproduced['retained_features']} retained")
    print("Selected:", reproduced["selected_feature_names"])
    if reproduced.get("selection_order"):
        print("Selection order:", reproduced["selection_order"])
    mapping = reproduced.get("original_feature_mapping") or {}
    if mapping.get("available"):
        display(pd.DataFrame(mapping["original_to_transformed"]))
    else:
        print("Original-to-transformed mapping unavailable in this reproduction.")
    expected = RECORDED.get("expected_selected_feature_names")
    if expected is not None:
        matches = list(expected) == list(reproduced["selected_feature_names"])
        print("Selected features match the recorded run:", matches)
        if not matches:
            raise RuntimeError(
                "Reproduced selected features differ from the recorded run. "
                "Use the exact dataset and dependency versions of the run."
            )
    expected_order = RECORDED.get("expected_selection_order")
    if expected_order is not None and list(expected_order) != list(reproduced.get("selection_order") or []):
        raise RuntimeError(
            "Reproduced SFS selection order differs from the recorded run."
        )
else:
    print("No feature selector was applied for this run (baseline pipeline).")
'''

    evaluation_cell = '''# 5. Evaluate on the recreated holdout.
y_pred = pipeline.predict(X_test)
if RECORDED["task_type"] == "classification":
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1 score: {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
else:
    print(f"R2 score: {r2_score(y_test, y_pred):.4f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
'''

    notebook_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": _source_lines(intro)},
        {"cell_type": "markdown", "metadata": {}, "source": _source_lines(fs_markdown)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(config_cell)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(load_cell)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(split_cell)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(pipeline_cell)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(selection_cell)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(evaluation_cell)},
    ]

    notebook = {
        "cells": notebook_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"codemirror_mode": {"name": "ipython", "version": 3}, "file_extension": ".py", "mimetype": "text/x-python", "name": "python", "nbconvert_exporter": "python", "pygments_lexer": "ipython3", "version": "3.11.9"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    session_dir = (settings.STORAGE_DIR / "sessions" / session_id).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    try:
        destination_dir.relative_to(session_dir)
    except ValueError as exc:
        raise ValueError("Notebook output directory must remain inside its session storage.") from exc
    notebook_name = dataset_name or Path(dataset_filename).stem
    output_path = destination_dir / dataset_artifact_filename(notebook_name, "notebook")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as notebook_file:
        json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
        notebook_file.write("\n")

    logger.info("Generated Jupyter Notebook: %s", output_path)
    return output_path


def _targetless_feature_selection_cells(tracking: dict | None) -> list[dict]:
    """Notebook cells that display and verify recorded FS tracking (P6)."""
    if not isinstance(tracking, dict) or not tracking:
        return []
    tracking_json = json.dumps(
        json.dumps(tracking, ensure_ascii=False, sort_keys=True), ensure_ascii=False
    )
    code_source = (
        "import json\n"
        f"RECORDED_FEATURE_SELECTION = json.loads({tracking_json})\n"
        + """reproduced_tracking = prepared.feature_selection_tracking
if reproduced_tracking["status"] != RECORDED_FEATURE_SELECTION["status"]:
    raise ValueError(
        "Feature-selection status differs from the saved run: "
        f"saved={RECORDED_FEATURE_SELECTION['status']}, "
        f"current={reproduced_tracking['status']}."
    )
if (
    RECORDED_FEATURE_SELECTION["status"] == "applied"
    and RECORDED_FEATURE_SELECTION["selected_count"] <= 100
):
    recorded_selected = [
        item["name"] for item in RECORDED_FEATURE_SELECTION["selected"]
    ]
    reproduced_selected = [
        item["name"] for item in reproduced_tracking["selected"]
    ]
    if recorded_selected != reproduced_selected:
        raise ValueError("Selected features differ from the saved run.")
if RECORDED_FEATURE_SELECTION["status"] == "fallback_baseline":
    print("Recorded fallback:", RECORDED_FEATURE_SELECTION["fallback"])
print(json.dumps(RECORDED_FEATURE_SELECTION, indent=2, ensure_ascii=False)[:6000])
"""
    )
    return [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _source_lines(
                "## Feature selection (targetless)\n\n"
                "Only label-free variance/correlation filtering is used. "
                "The recorded status, selected/dropped features with scores "
                "and reasons, original-feature mapping, truncation counts, "
                "any baseline fallback, and the excluded stored session "
                "target are verified against the reproduced preparation."
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _source_lines(code_source),
        },
    ]


def generate_clustering_notebook(
    *,
    session_id: str,
    dataset_name: str,
    configuration,
    model_manifest: dict,
    source_row_scope: str,
    source_row_count: int | None,
    processed_row_count: int,
    source_row_mapping_sha256: str,
    metric_sample_rows: int,
    output_dir: Path | None = None,
    feature_selection_tracking: dict | None = None,
) -> Path:
    """Generate a Melyron-backed reproducibility notebook for clustering.

    The notebook calls the same loader, canonical validator, feature-only
    preparation and metric service as the worker. It intentionally requires a
    compatible Melyron backend environment instead of copying preprocessing
    logic into generated code.
    """
    from app.schemas.execution_configuration import TargetlessExecutionConfiguration
    from app.core import model_catalog

    canonical = (
        configuration
        if isinstance(configuration, TargetlessExecutionConfiguration)
        else TargetlessExecutionConfiguration.model_validate(configuration)
    )
    if canonical.task_type != "clustering":
        raise ValueError("Clustering notebook generation requires a clustering configuration.")
    spec = model_catalog.get_estimator_spec(canonical.estimator_id, task_type="clustering")
    if spec.id != canonical.estimator_id or spec.requires_target:
        raise ValueError("Notebook generation requires a targetless catalog estimator ID.")
    if not isinstance(model_manifest, dict):
        raise ValueError("A persisted model manifest is required for clustering notebooks.")
    if model_manifest.get("estimator_id") != spec.id or model_manifest.get("task_type") != "clustering":
        raise ValueError("The model manifest does not match the clustering configuration.")
    if not isinstance(model_manifest.get("dependency_versions"), dict):
        raise ValueError("The model manifest does not contain dependency compatibility metadata.")
    dependency_versions = model_manifest["dependency_versions"]
    expected_dependency_keys = {"python", "scikit_learn", "numpy", "scipy", "joblib"}
    if set(dependency_versions) != expected_dependency_keys or any(
        not isinstance(value, str) or not value.strip()
        for value in dependency_versions.values()
    ):
        raise ValueError("The model manifest has incomplete dependency compatibility metadata.")
    if (
        not isinstance(source_row_mapping_sha256, str)
        or len(source_row_mapping_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_row_mapping_sha256.casefold())
    ):
        raise ValueError("A valid source-row mapping SHA-256 is required for clustering notebooks.")

    options = canonical.model_dump(
        mode="json",
        exclude={"session_id", "resource_limits", "excluded_session_target_column"},
    )
    config_json = json.dumps(options, ensure_ascii=False, sort_keys=True)
    dependency_json = json.dumps(
        model_manifest["dependency_versions"], ensure_ascii=False, sort_keys=True
    )
    supports_predict = "predict" in model_manifest.get("new_row_operations", [])
    safe_name = str(dataset_name or "dataset").replace("\\", "/").rsplit("/", 1)[-1]
    safe_name = Path(safe_name).stem[:120] or "dataset"
    original_source_rows = source_row_count if source_row_count is not None else processed_row_count
    loaded_rows = original_source_rows
    row_scope = source_row_scope if source_row_scope in {"full_source", "loaded_sample", "provided_frame"} else "provided_frame"
    prediction_section = """
if NEW_ROWS_PATH:
    new_rows_path = Path(NEW_ROWS_PATH).expanduser()
    if not new_rows_path.is_file():
        raise FileNotFoundError(f"New-rows CSV was not found: {new_rows_path}")
    new_rows = load_from_bytes(new_rows_path.read_bytes(), new_rows_path.name)
    missing = [name for name in EXPECTED_FEATURE_COLUMNS if name not in new_rows.columns]
    if missing:
        raise KeyError(f"New rows are missing selected feature columns: {missing}")
    transformed_new_rows = prepared.fitted_pipeline.transform(
        new_rows.loc[:, EXPECTED_FEATURE_COLUMNS]
    )
    new_predictions = estimator.predict(transformed_new_rows)
    pd.DataFrame({"input_row_position": range(len(new_predictions)), "cluster_label": new_predictions}).to_csv(
        "new_row_cluster_predictions.csv", index=False
    )
    print("Saved new_row_cluster_predictions.csv")
else:
    print("Set NEW_ROWS_PATH to request new-row cluster predictions.")
""" if supports_predict else ""
    prediction_markdown = (
        "This catalog manifest declares `predict` for new rows. The optional cell transforms new rows with the "
        "same fitted Melyron pipeline before calling the estimator."
        if supports_predict
        else "This catalog manifest does not declare new-row prediction. This notebook only reports fitted-row labels."
    )
    scope_note = (
        f"The original run used a loaded sample of {processed_row_count} rows from {original_source_rows} source rows. "
        "Use the same source file, Melyron loader settings, and random "
        "state so the loaded rows and their source mapping match. The notebook verifies the mapping hash and "
        "stops if the selected rows differ."
        if row_scope == "loaded_sample"
        else "The original run covered the full source rows available to Melyron's loader. The notebook verifies "
        "that the reconstructed source-row mapping matches the run."
    )

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _source_lines(
                f"# Clustering reproduction: {safe_name}\n\n"
                f"Estimator: `{spec.display_name}` (`{spec.id}`)\n\n"
                f"Task: `clustering`\n\n"
                "This notebook requires the Melyron backend checkout and a Python environment whose "
                "recorded dependency versions match the saved artifact manifest. It re-fits the estimator "
                "from the supplied dataset using the recorded configuration; it does not load the fitted model.\n\n"
                f"Data scope: `{row_scope}` ({processed_row_count} loaded/fitted rows; {original_source_rows} source rows). {scope_note}\n\n"
                "The optional evaluation column is used only as an exclusion name. Its values are never read, "
                "preprocessed, or passed to fitting. Duplicate observations and row order are retained."
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Check the exact dependency versions saved in the artifact before importing Melyron or scikit-learn.\nimport importlib.metadata as package_metadata\nimport json\nimport platform\nfrom pathlib import Path\n\nEXPECTED_DEPENDENCIES = {dependency_json}\nDISTRIBUTIONS = {{"scikit_learn": "scikit-learn", "numpy": "numpy", "scipy": "scipy", "joblib": "joblib"}}\ncurrent_dependencies = {{"python": platform.python_version()}}\nfor key, distribution in DISTRIBUTIONS.items():\n    current_dependencies[key] = package_metadata.version(distribution)\nversion_mismatches = {{\n    key: {{"saved": expected, "current": current_dependencies.get(key)}}\n    for key, expected in EXPECTED_DEPENDENCIES.items()\n    if current_dependencies.get(key) != expected\n}}\nif version_mismatches:\n    raise RuntimeError(\n        "This notebook requires the artifact's exact Python, scikit-learn, NumPy, SciPy, and joblib "\n        f"versions. Mismatches: {{json.dumps(version_mismatches, sort_keys=True)}}"\n    )\nprint("Dependency versions match the saved Melyron artifact manifest.")\n'''),
        },
        {
            "cell_type": "markdown", "metadata": {},
            "source": _source_lines(
                "## Dataset and Melyron environment\n\n"
                "Open the notebook from the Melyron backend environment (with `backend/` as the working "
                "directory, or an installed checkout on `PYTHONPATH`). Set `DATASET_PATH` below to the "
                "original file used by the run. No developer-specific path is embedded.\n\n"
                f"{prediction_markdown}"
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines('''# Configure local paths; keep the input file unchanged.\nDATASET_PATH = Path("replace/with/dataset.csv")\nOUTPUT_PATH = Path("clustering_fitted_rows.csv")\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Load through Melyron's production data loader to preserve its parsing, column normalization, duplicate rows, and sampling policy.\nimport hashlib\nimport json\nimport numpy as np\nimport pandas as pd\nfrom scipy import sparse\nfrom IPython.display import display\n\nfrom app.core.data_loader import load_from_bytes\nfrom app.core.model_catalog import get_estimator_spec\nfrom app.schemas.execution_configuration import TargetlessExecutionOptions\nfrom app.services.clustering_evaluation import evaluate_clustering\nfrom app.services.execution_configuration import validate_targetless_execution_configuration\nfrom app.services.targetless_preparation import prepare_targetless_features\n\nif not DATASET_PATH.is_file():\n    raise FileNotFoundError(f"Set DATASET_PATH to the input dataset; not found: {{DATASET_PATH}}")\ndf = load_from_bytes(DATASET_PATH.read_bytes(), DATASET_PATH.name)\nEXPECTED_FEATURE_COLUMNS = {json.dumps(canonical.feature_columns, ensure_ascii=False)}\nEXPECTED_SOURCE_ROW_SCOPE = {row_scope!r}\nEXPECTED_SOURCE_ROW_COUNT = {loaded_rows}\nEXPECTED_PROCESSED_ROWS = {processed_row_count}\nEXPECTED_SOURCE_MAPPING_SHA256 = {source_row_mapping_sha256!r}\nif len(df) != EXPECTED_PROCESSED_ROWS:\n    raise ValueError(\n        f"Loaded {{len(df)}} rows but this run fitted {{EXPECTED_PROCESSED_ROWS}}. "\n        "Use the same Melyron-loaded dataset or sample settings as the original run."\n    )\nmissing_features = [name for name in EXPECTED_FEATURE_COLUMNS if name not in df.columns]\nif missing_features:\n    raise KeyError(f"Selected features are missing: {{missing_features}}")\nprint(f"Loaded {{len(df)}} rows; selected features in saved order: {{EXPECTED_FEATURE_COLUMNS}}")\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Validate the canonical configuration and use Melyron's feature-only preprocessing implementation.\nSAVED_OPTIONS = json.loads({json.dumps(config_json, ensure_ascii=False)})\noptions = TargetlessExecutionOptions.model_validate(SAVED_OPTIONS)\nconfiguration = validate_targetless_execution_configuration("notebook-reproduction", options, df)\nif configuration.feature_columns != EXPECTED_FEATURE_COLUMNS:\n    raise ValueError("Resolved feature order differs from the saved run configuration.")\nprepared = prepare_targetless_features(df, configuration)\nif prepared.output_row_count != EXPECTED_PROCESSED_ROWS:\n    raise ValueError("Prepared row count differs from the saved run.")\nif prepared.source_row_scope != EXPECTED_SOURCE_ROW_SCOPE:\n    raise ValueError(\n        f"Source row scope differs: saved={{EXPECTED_SOURCE_ROW_SCOPE}}, "\n        f"current={{prepared.source_row_scope}}. Use the same data and loader settings."\n    )\nsource_mapping_json = json.dumps(\n    list(prepared.source_row_mapping), ensure_ascii=False, separators=(",", ":"), default=str\n)\nsource_mapping_hash = hashlib.sha256(source_mapping_json.encode("utf-8")).hexdigest()\nif source_mapping_hash != EXPECTED_SOURCE_MAPPING_SHA256:\n    raise ValueError(\n        "Source-row mapping differs from the original run. Use the exact Melyron-loaded dataset "\n        "and sampling settings before exporting fitted-row outputs."\n    )\nprint(f"Prepared matrix: {{prepared.matrix.shape}} ({{prepared.representation}})")\nprint(f"Source-row scope: {{prepared.source_row_scope}}; original rows: {{prepared.original_source_row_count}}")\n'''),
        },
        {
            "cell_type": "markdown", "metadata": {},
            "source": _source_lines(
                "## Fit the saved estimator and inspect clustering quality\n\n"
                "The saved stable catalog ID and effective parameters are used directly. Metrics are internal "
                "clustering diagnostics; no target-based or supervised scores are computed."
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''ESTIMATOR_ID = {canonical.estimator_id!r}\nESTIMATOR_PARAMETERS = {json.dumps(canonical.estimator_parameters, ensure_ascii=False, sort_keys=True)}\nMETRIC_SAMPLE_ROWS = {int(metric_sample_rows)}\nspec = get_estimator_spec(ESTIMATOR_ID, task_type="clustering")\nif spec.id != ESTIMATOR_ID:\n    raise ValueError("The saved estimator ID is no longer present in the Melyron catalog.")\nestimator = spec.factory()\nestimator.set_params(**ESTIMATOR_PARAMETERS)\nif "fit_predict" not in spec.supported_methods or not callable(getattr(estimator, "fit_predict", None)):\n    raise RuntimeError(f"{{ESTIMATOR_ID}} no longer supports fit_predict.")\nlabels = estimator.fit_predict(prepared.matrix)\nevaluation = evaluate_clustering(\n    ESTIMATOR_ID, prepared.matrix, labels, estimator=estimator,\n    max_metric_rows=max(2, METRIC_SAMPLE_ROWS),\n)\nprint(f"Clusters: {{evaluation['cluster_count']}}")\nprint(f"Cluster sizes (including any algorithm-specific noise label): {{evaluation['cluster_size_distribution']}}")\nprint(f"Noise rows: {{evaluation['noise_count']}} ({{evaluation['noise_ratio']:.1%}})")\nprint(f"Quality metrics: {{evaluation['metrics']}}")\nprint(f"Metric warnings: {{evaluation['warnings']}}")\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines('''# Export labels beside their exact source-row identifiers; raw source columns are not copied.\nlabels = np.asarray(labels).reshape(-1)\nif len(labels) != len(prepared.source_row_mapping):\n    raise ValueError("Fitted labels and source-row mapping are misaligned.")\noutput = pd.DataFrame({\n    "source_row_id": list(prepared.source_row_mapping),\n    "cluster_label": labels,\n})\noutput.to_csv(OUTPUT_PATH, index=False)\nprint(f"Saved {OUTPUT_PATH} ({len(output)} fitted rows; source scope={prepared.source_row_scope})")\ndisplay(output.head())\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines('''# Plot a deterministic bounded sample from the first two transformed features.\nimport matplotlib.pyplot as plt\nplot_rows = np.linspace(0, prepared.output_row_count - 1, min(5000, prepared.output_row_count), dtype=int)\nplot_width = min(2, prepared.output_feature_count)\nplot_values = prepared.matrix[plot_rows, :plot_width]\nif sparse.issparse(plot_values):\n    plot_values = plot_values.toarray()\nelse:\n    plot_values = np.asarray(plot_values)\nplot_labels = labels[plot_rows]\nplt.figure(figsize=(8, 6))\nif plot_width >= 2:\n    plt.scatter(plot_values[:, 0], plot_values[:, 1], c=plot_labels, s=18, alpha=0.75, cmap="tab20")\n    plt.xlabel(prepared.output_feature_names[0])\n    plt.ylabel(prepared.output_feature_names[1])\nelse:\n    plt.scatter(plot_rows, plot_values[:, 0], c=plot_labels, s=18, alpha=0.75, cmap="tab20")\n    plt.xlabel("Fitted-row position")\n    plt.ylabel(prepared.output_feature_names[0])\nplt.title("Fitted-row cluster assignments (bounded display sample)")\nplt.colorbar(label="Cluster label")\nplt.tight_layout()\nplt.show()\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines('''# Cluster centers are aggregate outputs when the estimator supplies them.\ncenters = getattr(estimator, "cluster_centers_", None)\nif centers is not None:\n    centers = np.asarray(centers)\n    print(f"Cluster centers shape: {centers.shape}")\n    display(pd.DataFrame(centers[:100], columns=prepared.output_feature_names[:centers.shape[1]]))\nif hasattr(estimator, "inertia_"):\n    print(f"Inertia: {float(estimator.inertia_)}")\n'''),
        },
    ]
    cells.extend(_targetless_feature_selection_cells(feature_selection_tracking))
    if supports_predict:
        cells.extend([
            {
                "cell_type": "markdown", "metadata": {},
                "source": _source_lines("## Optional new-row predictions\n\n" + prediction_markdown),
            },
            {
                "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": _source_lines(f'''NEW_ROWS_PATH = ""  # Optional CSV path; leave empty to skip.\n{prediction_section}'''),
            },
        ])

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    session_dir = (settings.STORAGE_DIR / "sessions" / str(session_id)).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    try:
        destination_dir.relative_to(session_dir)
    except ValueError as exc:
        raise ValueError("Notebook output directory must remain inside its session storage.") from exc
    output_path = destination_dir / "clustering_reproduction.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{os.urandom(8).hex()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as notebook_file:
            json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
            notebook_file.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    logger.info("Generated clustering reproduction notebook: %s", output_path)
    return output_path


def generate_anomaly_notebook(
    *,
    session_id: str,
    dataset_name: str,
    configuration,
    model_manifest: dict,
    source_row_scope: str,
    source_row_count: int | None,
    processed_row_count: int,
    source_row_mapping_sha256: str,
    output_dir: Path | None = None,
    feature_selection_tracking: dict | None = None,
) -> Path:
    """Generate a Melyron-backed anomaly reproduction notebook."""
    from app.schemas.execution_configuration import TargetlessExecutionConfiguration
    from app.core import model_catalog

    canonical = (
        configuration
        if isinstance(configuration, TargetlessExecutionConfiguration)
        else TargetlessExecutionConfiguration.model_validate(configuration)
    )
    if canonical.task_type != "anomaly_detection":
        raise ValueError("Anomaly notebook generation requires an anomaly detection configuration.")
    spec = model_catalog.get_estimator_spec(canonical.estimator_id, task_type="anomaly_detection")
    if spec.id != canonical.estimator_id or spec.requires_target:
        raise ValueError("Notebook generation requires a targetless anomaly catalog estimator ID.")
    if not isinstance(model_manifest, dict) or model_manifest.get("estimator_id") != spec.id or model_manifest.get("task_type") != "anomaly_detection":
        raise ValueError("The anomaly manifest does not match the saved configuration.")
    dependency_versions = model_manifest.get("dependency_versions")
    expected_dependency_keys = {"python", "scikit_learn", "numpy", "scipy", "joblib"}
    if not isinstance(dependency_versions, dict) or set(dependency_versions) != expected_dependency_keys or any(
        not isinstance(value, str) or not value.strip() for value in dependency_versions.values()
    ):
        raise ValueError("The anomaly manifest has incomplete dependency compatibility metadata.")
    if (
        not isinstance(source_row_mapping_sha256, str)
        or len(source_row_mapping_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_row_mapping_sha256.casefold())
    ):
        raise ValueError("A valid source-row mapping SHA-256 is required for anomaly notebooks.")
    contract = model_manifest.get("anomaly_output_contract")
    expected_contract = model_catalog.anomaly_output_contract(spec, canonical.estimator_parameters)
    if contract != expected_contract:
        raise ValueError("The anomaly manifest output contract does not match the saved configuration.")

    options = canonical.model_dump(mode="json", exclude={"session_id", "resource_limits", "excluded_session_target_column"})
    config_json = json.dumps(options, ensure_ascii=False, sort_keys=True)
    safe_name = str(dataset_name or "dataset").replace("\\", "/").rsplit("/", 1)[-1]
    safe_name = Path(safe_name).stem[:120] or "dataset"
    original_source_rows = source_row_count if source_row_count is not None else processed_row_count
    row_scope = source_row_scope if source_row_scope in {"full_source", "loaded_sample", "provided_frame"} else "provided_frame"
    novelty = contract.get("novelty")
    fitted_output_note = (
        "LOF novelty mode fits the reference data only. It does not call predict, decision_function, or score_samples on the fitted rows."
        if spec.id == "anomaly_detection.local_outlier_factor" and novelty is True
        else "Fitted-row labels and scores are reproduced with the catalog-declared training operations."
    )
    score_methods = [
        operation for operation in model_manifest.get("new_row_operations", [])
        if operation in {"score_samples", "decision_function"}
        and operation in contract.get("raw_score_directions", {})
    ]
    output_operations = list(model_manifest.get("new_row_operations", []))
    scope_note = (
        f"The run processed {processed_row_count} loaded sample rows out of {original_source_rows} source rows. Use the same loader and sampling settings."
        if row_scope == "loaded_sample"
        else f"The run processed {processed_row_count} source rows with scope {row_scope}."
    )

    def replace_tokens(template: str) -> str:
        replacements = {
            "__CONFIG_JSON__": json.dumps(config_json, ensure_ascii=False),
            "__DEPENDENCIES__": json.dumps(dependency_versions, ensure_ascii=False, sort_keys=True),
            "__ESTIMATOR_ID__": json.dumps(spec.id),
            "__PARAMETERS__": json.dumps(canonical.estimator_parameters, ensure_ascii=False, sort_keys=True),
            "__FEATURES__": json.dumps(canonical.feature_columns, ensure_ascii=False),
            "__SOURCE_SCOPE__": json.dumps(row_scope),
            "__SOURCE_COUNT__": str(int(original_source_rows)),
            "__PROCESSED_ROWS__": str(int(processed_row_count)),
            "__MAPPING_SHA256__": json.dumps(source_row_mapping_sha256),
            "__NEW_OPERATIONS__": json.dumps(output_operations),
            "__SCORE_METHODS__": json.dumps(score_methods),
        }
        for token, value in replacements.items():
            template = template.replace(token, value)
        return template

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _source_lines(
                f"# Anomaly detection reproduction: {safe_name}\n\n"
                f"Estimator: `{spec.display_name}` (`{spec.id}`)\n\n"
                f"Data scope: `{row_scope}` ({processed_row_count} processed rows; {original_source_rows} source rows). {scope_note}\n\n"
                f"{fitted_output_note} The notebook uses the exact Melyron feature order, saved preprocessing, estimator parameters, source-row mapping, and score orientation.\n\n"
                "Higher normalized anomaly scores mean more anomalous. Scores are not probabilities and are not directly comparable across model families."
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''# Verify the versions recorded in the artifact manifest before fitting.
import importlib.metadata as package_metadata
import json
import platform
from pathlib import Path

EXPECTED_DEPENDENCIES = __DEPENDENCIES__
DISTRIBUTIONS = {"scikit_learn": "scikit-learn", "numpy": "numpy", "scipy": "scipy", "joblib": "joblib"}
current_dependencies = {"python": platform.python_version()}
for key, distribution in DISTRIBUTIONS.items():
    current_dependencies[key] = package_metadata.version(distribution)
version_mismatches = {
    key: {"saved": expected, "current": current_dependencies.get(key)}
    for key, expected in EXPECTED_DEPENDENCIES.items()
    if current_dependencies.get(key) != expected
}
if version_mismatches:
    raise RuntimeError(f"Install the artifact's recorded dependencies before reproducing this run: {json.dumps(version_mismatches, sort_keys=True)}")
print("Recorded dependency versions match.")
''')),
        },
        {
            "cell_type": "markdown", "metadata": {},
            "source": _source_lines(
                "## Dataset and feature-only preparation\n\n"
                "Set `DATASET_PATH` to the input file. Open this notebook in the Melyron backend environment; no developer-specific path or credentials are embedded. The optional evaluation label is excluded from preparation and fitting."
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''DATASET_PATH = Path("replace/with/dataset.csv")
OUTPUT_PATH = Path("anomaly_fitted_rows.csv")

import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse
from IPython.display import display

from app.core.data_loader import load_from_bytes
from app.schemas.execution_configuration import TargetlessExecutionOptions
from app.services.execution_configuration import validate_targetless_execution_configuration
from app.services.targetless_preparation import prepare_targetless_features

if not DATASET_PATH.is_file():
    raise FileNotFoundError(f"Set DATASET_PATH to the original input file: {DATASET_PATH}")
df = load_from_bytes(DATASET_PATH.read_bytes(), DATASET_PATH.name)
EXPECTED_FEATURE_COLUMNS = __FEATURES__
EXPECTED_SOURCE_ROW_SCOPE = __SOURCE_SCOPE__
EXPECTED_SOURCE_ROW_COUNT = __SOURCE_COUNT__
EXPECTED_PROCESSED_ROWS = __PROCESSED_ROWS__
EXPECTED_SOURCE_MAPPING_SHA256 = __MAPPING_SHA256__
if len(df) != EXPECTED_PROCESSED_ROWS:
    raise ValueError(f"Loaded {len(df)} rows, but the saved run processed {EXPECTED_PROCESSED_ROWS}. Use the same source and sampling settings.")
missing = [name for name in EXPECTED_FEATURE_COLUMNS if name not in df.columns]
if missing:
    raise KeyError(f"Saved feature columns are missing: {missing}")

SAVED_OPTIONS = json.loads(__CONFIG_JSON__)
configuration = validate_targetless_execution_configuration(
    "notebook-reproduction", TargetlessExecutionOptions.model_validate(SAVED_OPTIONS), df
)
if configuration.feature_columns != EXPECTED_FEATURE_COLUMNS:
    raise ValueError("Resolved feature order differs from the saved run.")
prepared = prepare_targetless_features(df, configuration)
if prepared.output_row_count != EXPECTED_PROCESSED_ROWS or prepared.source_row_scope != EXPECTED_SOURCE_ROW_SCOPE:
    raise ValueError("Prepared rows or source scope differ from the saved run.")
mapping_json = json.dumps(list(prepared.source_row_mapping), ensure_ascii=False, separators=(",", ":"), default=str)
if hashlib.sha256(mapping_json.encode("utf-8")).hexdigest() != EXPECTED_SOURCE_MAPPING_SHA256:
    raise ValueError("Source-row mapping differs from the original run; verify the exact dataset and loader settings.")
print(f"Prepared {prepared.output_row_count} rows and {prepared.output_feature_count} transformed features.")
''')),
        },
        {
            "cell_type": "markdown", "metadata": {},
            "source": _source_lines("## Fit, label, score, and interpret the threshold\n\n" + fitted_output_note),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''from app.core.artifact_manifest import validate_model_manifest
from app.core.model_catalog import anomaly_output_contract, get_estimator_spec
from app.services.anomaly_evaluation import build_threshold_metadata, evaluate_external_anomaly_labels, orient_anomaly_scores

ESTIMATOR_ID = __ESTIMATOR_ID__
ESTIMATOR_PARAMETERS = __PARAMETERS__
NEW_ROW_OPERATIONS = __NEW_OPERATIONS__
NEW_ROW_SCORE_METHODS = __SCORE_METHODS__
SAVED_MANIFEST = json.loads(__MANIFEST_JSON__)
validated_manifest = validate_model_manifest(SAVED_MANIFEST)
spec = get_estimator_spec(ESTIMATOR_ID, task_type="anomaly_detection")
contract = anomaly_output_contract(spec, ESTIMATOR_PARAMETERS)
if contract != validated_manifest["anomaly_output_contract"]:
    raise ValueError("The current catalog contract differs from the saved manifest.")
estimator = spec.factory()
estimator.set_params(**ESTIMATOR_PARAMETERS)

if ESTIMATOR_ID == "anomaly_detection.local_outlier_factor" and contract["novelty"] is True:
    estimator.fit(prepared.matrix)
    model_labels = raw_scores = anomaly_scores = None
    print("LOF novelty mode fitted the reference data only; fitted-row scoring methods were not called.")
else:
    model_labels = np.asarray(estimator.fit_predict(prepared.matrix)).reshape(-1)
    if len(model_labels) != prepared.output_row_count or not set(np.unique(model_labels)).issubset({-1, 1}):
        raise ValueError("Estimator labels are malformed or misaligned.")
    score_method = contract["primary_raw_score_method"]
    raw_values = getattr(estimator, score_method) if score_method == "negative_outlier_factor_" else getattr(estimator, score_method)(prepared.matrix)
    raw_scores = np.asarray(raw_values, dtype=np.float64).reshape(-1)
    if len(raw_scores) != len(model_labels) or not np.isfinite(raw_scores).all():
        raise ValueError("Estimator scores are malformed or misaligned.")
    anomaly_scores = orient_anomaly_scores(raw_scores, contract["raw_score_direction"])
    if not np.array_equal(np.asarray(model_labels), np.where(np.asarray(model_labels) == -1, -1, 1)):
        raise ValueError("Estimator labels must be +1 for inliers and -1 for anomalies.")
    print(f"Fitted rows: {len(model_labels)}; anomalies: {int(np.count_nonzero(model_labels == -1))}; inliers: {int(np.count_nonzero(model_labels == 1))}.")

threshold = build_threshold_metadata(
    estimator, spec, ESTIMATOR_PARAMETERS,
    raw_score_method=contract["primary_raw_score_method"],
)
print(f"Raw score method: {contract['primary_raw_score_method']}; direction: {contract['raw_score_direction']}")
print(f"Threshold metadata: {threshold}")
print("Normalized anomaly scores are not probabilities.")
''').replace("__MANIFEST_JSON__", json.dumps(json.dumps(model_manifest, ensure_ascii=False, sort_keys=True), ensure_ascii=False))),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''external_evaluation = None
if configuration.evaluation_target_column is not None and configuration.evaluation_anomaly_label_value is not None:
    if model_labels is None or anomaly_scores is None:
        external_evaluation = {
            "status": "skipped",
            "warning": "No fitted-row outputs are available for this estimator mode.",
        }
    else:
        # The evaluation column is read only after fitting and never enters prepared.matrix.
        external_evaluation = evaluate_external_anomaly_labels(
            df[configuration.evaluation_target_column].to_numpy(),
            model_labels,
            anomaly_scores,
            anomaly_label_value=configuration.evaluation_anomaly_label_value,
            evaluation_scope="in_sample_fitted_rows",
        )
    print("Optional evaluation is post-fit and in-sample:", external_evaluation)
else:
    print("No explicit anomaly-label mapping was supplied; external evaluation is omitted.")

if model_labels is not None:
    output = pd.DataFrame({
        "source_row_id": list(prepared.source_row_mapping),
        "model_label": np.asarray(model_labels, dtype=int),
        "normalized_label": np.where(np.asarray(model_labels) == -1, "anomaly", "inlier"),
        "raw_score": raw_scores,
        "raw_score_method": contract["primary_raw_score_method"],
        "raw_score_direction": contract["raw_score_direction"],
        "anomaly_score": anomaly_scores,
    })
    output.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH} with {len(output)} aligned fitted rows.")
    display(output.head())
else:
    output = None
    print("No fitted-row output file was created for this LOF novelty mode.")
''')),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''import matplotlib.pyplot as plt

if anomaly_scores is not None and len(anomaly_scores):
    plt.figure(figsize=(8, 4.5))
    plt.hist(anomaly_scores, bins=min(40, max(8, int(np.sqrt(len(anomaly_scores))))), color="#567a69", edgecolor="white")
    threshold_value = threshold.get("anomaly_score_threshold") if threshold.get("available") else None
    if isinstance(threshold_value, (int, float)) and np.isfinite(threshold_value):
        plt.axvline(float(threshold_value), color="#a84f3f", linestyle="--", label="Oriented estimator threshold")
        plt.legend()
    plt.xlabel("Normalized anomaly score (higher = more anomalous)")
    plt.ylabel("Rows")
    plt.title("Anomaly score distribution; scores are not probabilities")
    plt.tight_layout()
    plt.show()

    numeric_features = [name for name in EXPECTED_FEATURE_COLUMNS if pd.api.types.is_numeric_dtype(df[name])]
    if numeric_features:
        first_feature = numeric_features[0]
        plot_positions = np.linspace(0, len(anomaly_scores) - 1, num=min(3000, len(anomaly_scores)), dtype=int)
        # Reproduction data uses the same loaded row order when it is not sampled; for sampled runs use the saved mapping lookup.
        source_ids = df.attrs.get("_source_row_ids", list(range(len(df))))
        def source_key(value):
            return (type(value.item() if hasattr(value, "item") else value).__name__, repr(value.item() if hasattr(value, "item") else value))
        positions_by_id = {source_key(value): index for index, value in enumerate(source_ids)}
        aligned = [positions_by_id.get(source_key(value), -1) for value in prepared.source_row_mapping]
        valid_positions = [pos for pos in plot_positions if aligned[pos] >= 0]
        if valid_positions:
            x_values = [float(df.iloc[aligned[pos]][first_feature]) for pos in valid_positions]
            plt.figure(figsize=(8, 4.5))
            plt.scatter(x_values, anomaly_scores[valid_positions], c=np.asarray(model_labels)[valid_positions] == -1, s=15, alpha=0.7, cmap="coolwarm")
            plt.xlabel(first_feature)
            plt.ylabel("Normalized anomaly score (higher = more anomalous)")
            plt.title("Feature versus anomaly score (bounded sample)")
            plt.tight_layout()
            plt.show()
        if len(numeric_features) >= 2 and model_labels is not None:
            left, right = numeric_features[:2]
            x_values = [float(df.iloc[aligned[pos]][left]) for pos in valid_positions]
            y_values = [float(df.iloc[aligned[pos]][right]) for pos in valid_positions]
            colors = np.asarray(model_labels)[valid_positions] == -1
            plt.figure(figsize=(7, 5.5))
            plt.scatter(x_values, y_values, c=colors, s=16, alpha=0.7, cmap="coolwarm")
            plt.xlabel(left)
            plt.ylabel(right)
            plt.title("Selected features colored by anomaly label")
            plt.tight_layout()
            plt.show()
else:
    print("Fitted-row score visualizations are unavailable in LOF novelty mode.")
''')),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''if "predict" not in NEW_ROW_OPERATIONS:
    print("The saved manifest does not support new-row anomaly scoring for this estimator mode.")
else:
    NEW_ROWS_PATH = ""  # Optional CSV containing exactly the saved input feature columns.
    if NEW_ROWS_PATH:
        new_path = Path(NEW_ROWS_PATH).expanduser()
        if not new_path.is_file():
            raise FileNotFoundError(f"New-row file was not found: {new_path}")
        new_rows = load_from_bytes(new_path.read_bytes(), new_path.name)
        missing = [name for name in EXPECTED_FEATURE_COLUMNS if name not in new_rows.columns]
        if missing:
            raise KeyError(f"New rows are missing features: {missing}")
        transformed = prepared.fitted_pipeline.transform(new_rows.loc[:, EXPECTED_FEATURE_COLUMNS])
        new_labels = np.asarray(estimator.predict(transformed), dtype=int).reshape(-1)
        new_results = pd.DataFrame({
            "input_row_position": np.arange(len(new_labels)),
            "model_label": new_labels,
            "normalized_label": np.where(new_labels == -1, "anomaly", "inlier"),
        })
        for method in NEW_ROW_SCORE_METHODS:
            raw_new = np.asarray(getattr(estimator, method)(transformed), dtype=float).reshape(-1)
            direction = contract["raw_score_directions"][method]
            new_results[f"{method}_raw_score"] = raw_new
            new_results[f"{method}_anomaly_score"] = orient_anomaly_scores(raw_new, direction)
        new_results.to_csv("anomaly_new_rows.csv", index=False)
        print("Saved anomaly_new_rows.csv. Scores are not probabilities.")
        display(new_results.head())
    else:
        print("Set NEW_ROWS_PATH to score unseen records; the fitted pipeline will be reused.")
''')),
        },
    ]

    cells.extend(_targetless_feature_selection_cells(feature_selection_tracking))
    manifest_json = json.dumps(json.dumps(model_manifest, ensure_ascii=False, sort_keys=True), ensure_ascii=False)
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["source"] = [line.replace("__MANIFEST_JSON__", manifest_json) for line in cell["source"]]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    session_dir = (settings.STORAGE_DIR / "sessions" / str(session_id)).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    try:
        destination_dir.relative_to(session_dir)
    except ValueError as exc:
        raise ValueError("Notebook output directory must remain inside its session storage.") from exc
    output_path = destination_dir / "anomaly_reproduction.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{os.urandom(8).hex()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as notebook_file:
            json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
            notebook_file.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    logger.info("Generated anomaly reproduction notebook: %s", output_path)
    return output_path


def generate_dimensionality_reduction_notebook(
    *, session_id: str, dataset_name: str, configuration, model_manifest: dict,
    source_row_scope: str, source_row_count: int | None, processed_row_count: int,
    source_row_mapping_sha256: str, output_dir: Path | None = None,
    feature_selection_tracking: dict | None = None,
) -> Path:
    """Generate a notebook that reuses the targetless preparation and DR execution services."""
    import hashlib

    from app.core.artifact_manifest import validate_model_manifest
    from app.schemas.execution_configuration import TargetlessExecutionConfiguration

    canonical = configuration if isinstance(configuration, TargetlessExecutionConfiguration) else TargetlessExecutionConfiguration.model_validate(configuration)
    manifest = validate_model_manifest(model_manifest)
    if canonical.task_type != "dimensionality_reduction" or manifest["estimator_id"] != canonical.estimator_id:
        raise ValueError("The DR notebook configuration and manifest must identify the same estimator.")
    contract = manifest["dimensionality_reduction"]
    if contract["input_columns"] != canonical.feature_columns:
        raise ValueError("The DR notebook feature order differs from the manifest.")
    if any(contract["estimator_parameters"].get(key) != value for key, value in canonical.estimator_parameters.items()):
        raise ValueError("The DR notebook estimator parameters differ from the manifest.")
    if not isinstance(source_row_mapping_sha256, str) or len(source_row_mapping_sha256) != 64:
        raise ValueError("A source-row mapping digest is required.")

    def schema_digest(names):
        encoded = json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    saved = {
        "options": canonical.model_dump(mode="json", exclude={"session_id", "resource_limits", "excluded_session_target_column"}),
        "limits": canonical.resource_limits.model_dump(mode="json"),
        "dependencies": manifest["dependency_versions"],
        "parameters": contract["estimator_parameters"],
        "features": contract["input_columns"],
        "input_schema_digest": schema_digest([
            [name, contract["input_feature_schema"][name]] for name in contract["input_columns"]
        ]),
        "prepared_schema_digest": schema_digest(contract["prepared_feature_names"]),
        "prepared_count": len(contract["prepared_feature_names"]),
        "component_count": len(contract["output_feature_names"]),
        "output_schema_digest": schema_digest(contract["output_feature_names"]),
        "output_shape": contract["output_shape"],
        "source_scope": source_row_scope,
        "source_row_count": source_row_count,
        "source_mapping_digest": source_row_mapping_sha256,
        "inverse_available": contract["capabilities"]["inverse_transform"],
    }
    saved_json = json.dumps(json.dumps(saved, ensure_ascii=False, sort_keys=True), ensure_ascii=False)
    title = _portable_filename(dataset_name)
    cells = []

    def markdown(source):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": _source_lines(source)})

    def code(source):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(source.replace("__SAVED_JSON__", saved_json))})

    markdown(f"# Dimensionality reduction reproduction · {title}\n\n"
             f"Estimator `{canonical.estimator_id}`. Open this notebook in the Melyron backend environment. "
             "Supply the original dataset and use the same loader settings. Fitting may vary numerically across environments.")
    markdown("## 1. Environment and dependencies")
    code('''import hashlib
import importlib.metadata as package_metadata
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from app.core.model_catalog import get_estimator_spec
from app.core.data_loader import load_from_bytes
from app.schemas.execution_configuration import TargetlessExecutionOptions, TargetlessResourceLimits
from app.services.execution_configuration import validate_targetless_execution_configuration
from app.services.targetless_preparation import prepare_targetless_features
from app.services.dimensionality_reduction_execution import execute_dimensionality_reduction
from app.services.targetless_report_service import source_row_mapping_sha256

def schema_digest(names):
    return hashlib.sha256(json.dumps(list(names), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()

saved = json.loads(__SAVED_JSON__)
versions = {"python": platform.python_version()}
for key, package in {"scikit_learn": "scikit-learn", "numpy": "numpy", "scipy": "scipy", "joblib": "joblib"}.items():
    versions[key] = package_metadata.version(package)
if versions != saved["dependencies"]:
    raise RuntimeError(f"Use the recorded dependencies. Saved: {saved['dependencies']}; current: {versions}")
''')
    markdown("## 2. Load the original dataset\n\nSet the path to the original file. No dataset rows are embedded here.")
    code('''DATASET_PATH = Path("replace/with/dataset.csv")
if not DATASET_PATH.is_file():
    raise FileNotFoundError("Set DATASET_PATH to the original dataset.")
df = load_from_bytes(DATASET_PATH.read_bytes(), DATASET_PATH.name)
''')
    markdown("## 3. Validate input schema and feature order")
    code('''features = saved["features"]
missing = [name for name in features if name not in df.columns]
if missing:
    raise ValueError(f"Missing selected features: {missing}")
if schema_digest([[name, str(df[name].dtype)] for name in features]) != saved["input_schema_digest"]:
    raise ValueError("Input feature types differ from the saved run.")
options = TargetlessExecutionOptions.model_validate(saved["options"])
configuration = validate_targetless_execution_configuration("notebook-reproduction", options, df)
if configuration.feature_columns != features or configuration.estimator_parameters != saved["parameters"]:
    raise ValueError("The resolved feature order or estimator parameters differ from the saved run.")
configuration = configuration.model_copy(update={"resource_limits": TargetlessResourceLimits.model_validate(saved["limits"])})
selected = df.loc[:, features]
''')
    markdown("## 4. Reproduce preprocessing\n\nMelyron applies the saved feature selection and preprocessing, including explicit NMF non-negative scaling when configured.")
    code('''prepared = prepare_targetless_features(df, configuration, defer_dense_conversion=True)
if prepared.output_feature_count != saved["prepared_count"] or schema_digest(prepared.output_feature_names) != saved["prepared_schema_digest"]:
    raise ValueError("Prepared feature schema differs from the saved run.")
if prepared.output_row_count != saved["output_shape"][0] or prepared.source_row_scope != saved["source_scope"]:
    raise ValueError("Fitted row count or source scope differs from the saved run.")
if saved["source_row_count"] is not None and prepared.original_source_row_count != saved["source_row_count"]:
    raise ValueError("Original source row count differs from the saved run.")
if source_row_mapping_sha256(prepared.source_row_mapping) != saved["source_mapping_digest"]:
    raise ValueError("Source-row identity or ordering differs from the saved run.")
''')
    markdown("## 5. Create and fit the catalogued estimator\n\nThe shared execution service handles Incremental PCA batches and bounded dense conversion for FastICA.")
    code('''spec = get_estimator_spec(configuration.estimator_id, task_type="dimensionality_reduction")
def make_estimator():
    estimator = spec.factory()
    estimator.set_params(**saved["parameters"])
    return estimator

if spec.id == "dimensionality_reduction.nmf":
    values = prepared.matrix.data if sparse.issparse(prepared.matrix) else np.asarray(prepared.matrix)
    if np.any(values < 0):
        raise ValueError("NMF requires non-negative prepared input.")
outcome = execute_dimensionality_reduction(spec, prepared, configuration, prepare_estimator=make_estimator, checkpoint=lambda stage: None)
projection = outcome.transformed_values
''')
    markdown("## 6. Verify the projection\n\nShape, finite values and schema are checked. Floating-point coordinates can vary with numerical libraries and need not be byte-identical.")
    code('''if list(projection.shape) != saved["output_shape"] or projection.shape[1] != saved["component_count"]:
    raise ValueError("Unexpected output shape.")
if not np.isfinite(projection).all() or schema_digest(outcome.output_feature_names) != saved["output_schema_digest"]:
    raise ValueError("Non-finite values or unexpected component schema.")
print("Verified shape:", projection.shape)
''')
    markdown("## 7. Estimator diagnostics\n\nVariance ratios apply to PCA, Incremental PCA and Truncated SVD. SVD does not center its input. Kernel eigenvalues, NMF reconstruction error and ICA convergence have distinct meanings. ICA signs and ordering can vary.")
    code('''from app.services.dimensionality_reduction_visualization import diagnostic_view, sample_positions
diagnostics = diagnostic_view(spec.id, outcome.estimator_statistics)
print(diagnostics)
''')
    markdown("## 8. Visualize fitted components\n\nThe plot uses an evenly spaced bounded sample. A single component is displayed as a strip.")
    code('''import matplotlib.pyplot as plt
positions = sample_positions(len(projection), 1500)
plt.figure(figsize=(7, 5))
if projection.shape[1] >= 2:
    plt.scatter(projection[positions, 0], projection[positions, 1], s=12, alpha=0.7)
    plt.ylabel(outcome.output_feature_names[1])
else:
    plt.scatter(projection[positions, 0], np.zeros(len(positions)), s=12, alpha=0.7)
    plt.yticks([])
plt.xlabel(outcome.output_feature_names[0])
plt.title(f"{spec.display_name} · {len(positions)} fitted rows")
plt.tight_layout()
plt.show()
''')
    markdown("## 9. Export fitted coordinates\n\nSource-row identifiers follow the verified fitted mapping.")
    code('''output = pd.DataFrame(projection, columns=outcome.output_feature_names)
output.insert(0, "source_row_id", list(prepared.source_row_mapping))
output.to_csv("dimensionality_reduction_fitted_rows.csv", index=False)
''')
    markdown("## 10. Optional inverse transformation\n\nWhen supported, inverse output is in prepared-feature space and may lose information. It does not necessarily recover raw records.")
    code('''if saved["inverse_available"]:
    reconstructed = outcome.estimator.inverse_transform(projection[positions[:10]])
    print("Prepared-space reconstruction shape:", reconstructed.shape)
else:
    print("The saved estimator configuration does not support inverse transformation.")
''')
    cells.extend(_targetless_feature_selection_cells(feature_selection_tracking))
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3"}}, "nbformat": 4, "nbformat_minor": 5}
    session_dir = (settings.STORAGE_DIR / "sessions" / str(session_id)).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    destination_dir.relative_to(session_dir)
    output_path = destination_dir / "dimensionality_reduction_reproduction.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{os.urandom(8).hex()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as notebook_file:
            json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
            notebook_file.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path


def generate_composition_notebook(
    *,
    session_id: str,
    dataset_name: str,
    configuration,
    feature_selection_tracking: dict | None = None,
    source_row_scope: str,
    processed_row_count: int,
    source_row_mapping_sha256: str,
    output_dir: Path | None = None,
) -> Path:
    """Generate a notebook reproducing shared preparation + DR + clustering.

    The notebook reuses Melyron's canonical validator, feature-only
    preparation (including label-free feature selection and its recorded
    fallback), DR execution service, and clustering evaluation, so the
    composite run is reproducible end to end (P6).
    """
    from app.schemas.targetless_composition import TargetlessCompositionConfiguration

    canonical = (
        configuration
        if isinstance(configuration, TargetlessCompositionConfiguration)
        else TargetlessCompositionConfiguration.model_validate(configuration)
    )
    if (
        not isinstance(source_row_mapping_sha256, str)
        or len(source_row_mapping_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in source_row_mapping_sha256.casefold()
        )
    ):
        raise ValueError("A valid source-row mapping SHA-256 is required.")
    saved = {
        "configuration": canonical.model_dump(mode="json"),
        "feature_selection_tracking": feature_selection_tracking or {},
        "source_row_scope": source_row_scope,
        "processed_row_count": processed_row_count,
        "source_row_mapping_sha256": source_row_mapping_sha256,
    }
    saved_json = json.dumps(
        json.dumps(saved, ensure_ascii=False, sort_keys=True), ensure_ascii=False
    )
    title = _portable_filename(dataset_name)
    cells: list[dict] = []

    def markdown(source: str) -> None:
        cells.append(
            {"cell_type": "markdown", "metadata": {}, "source": _source_lines(source)}
        )

    def code(source: str) -> None:
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _source_lines(source.replace("__SAVED_JSON__", saved_json)),
            }
        )

    markdown(
        f"# Composite reproduction · {title}\n\n"
        "Shared targetless preparation (preprocessing + optional label-free "
        "feature selection) → dimensionality reduction → clustering in "
        "component space. Open this notebook in the Melyron backend "
        "environment and supply the original dataset. No target column is "
        "used; a stored session target recorded as excluded must stay out "
        "of the feature list."
    )
    markdown("## 1. Load the original dataset")
    code(
        '''import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.data_loader import load_from_bytes
from app.core.model_catalog import get_estimator_spec
from app.schemas.targetless_composition import TargetlessCompositionConfiguration
from app.services.clustering_evaluation import evaluate_clustering
from app.services.dimensionality_reduction_execution import (
    execute_dimensionality_reduction,
)
from app.services.targetless_composition_execution import resolve_composition
from app.services.targetless_preparation import prepare_targetless_features
from app.services.targetless_report_service import source_row_mapping_sha256

saved = json.loads(__SAVED_JSON__)
configuration = TargetlessCompositionConfiguration.model_validate(saved["configuration"])
DATASET_PATH = Path("replace/with/dataset.csv")
if not DATASET_PATH.is_file():
    raise FileNotFoundError("Set DATASET_PATH to the original dataset.")
df = load_from_bytes(DATASET_PATH.read_bytes(), DATASET_PATH.name)
print(f"Loaded {len(df)} rows; shared features: {list(configuration.feature_columns)}")
'''
    )
    markdown(
        "## 2. Resolve and reproduce shared preparation\n\n"
        "Feature selection is label-free (variance/correlation only). If "
        "the recorded run fell back to the baseline, the same fallback "
        "must reproduce here and is verified below."
    )
    code(
        '''dr_configuration, clustering_parameters = resolve_composition(
    configuration, configuration.session_id, df
)
excluded_target = (
    dr_configuration.excluded_session_target_column
    or configuration.excluded_session_target_column
)
if excluded_target and excluded_target in dr_configuration.feature_columns:
    raise ValueError("The excluded stored session target leaked into the features.")
prepared = prepare_targetless_features(
    df, dr_configuration, defer_dense_conversion=True
)
if prepared.output_row_count != saved["processed_row_count"]:
    raise ValueError("Prepared row count differs from the saved run.")
if prepared.source_row_scope != saved["source_row_scope"]:
    raise ValueError("Source-row scope differs from the saved run.")
if source_row_mapping_sha256(prepared.source_row_mapping) != saved["source_row_mapping_sha256"]:
    raise ValueError("Source-row identity or ordering differs from the saved run.")
print(f"Prepared matrix: {prepared.matrix.shape} ({prepared.representation})")
print("Prepared features:", list(prepared.output_feature_names))
'''
    )
    cells.extend(_targetless_feature_selection_cells(feature_selection_tracking))
    markdown("## 3. Fit dimensionality reduction")
    code(
        '''dr_stage = configuration.stages[0]
dr_spec = get_estimator_spec(dr_stage.estimator_id, task_type="dimensionality_reduction")


def make_dr_estimator():
    estimator = dr_spec.factory()
    estimator.set_params(**dr_configuration.estimator_parameters)
    return estimator


dr_outcome = execute_dimensionality_reduction(
    dr_spec,
    prepared,
    dr_configuration,
    prepare_estimator=make_dr_estimator,
    checkpoint=lambda stage: None,
)
projection = dr_outcome.transformed_values
if projection.shape[1] != dr_stage.output_component_count:
    raise ValueError("Component count differs from the saved run.")
print("Projection shape:", projection.shape, dr_outcome.output_feature_names)
'''
    )
    markdown("## 4. Fit clustering on the components")
    code(
        '''clustering_stage = configuration.stages[1]
clustering_spec = get_estimator_spec(
    clustering_stage.estimator_id, task_type="clustering"
)
clustering_estimator = clustering_spec.factory()
clustering_estimator.set_params(**clustering_parameters)
labels = clustering_estimator.fit_predict(projection)
evaluation = evaluate_clustering(
    clustering_stage.estimator_id,
    projection,
    labels,
    estimator=clustering_estimator,
    max_metric_rows=clustering_stage.evaluation.max_metric_rows,
)
print(f"Clusters: {evaluation['cluster_count']}")
print(f"Cluster sizes: {evaluation['cluster_size_distribution']}")
print(f"Quality metrics (component space): {evaluation['metrics']}")
'''
    )
    markdown("## 5. Export fitted-row assignments")
    code(
        '''output = pd.DataFrame(
    {
        "source_row_id": list(prepared.source_row_mapping),
        "cluster_label": np.asarray(labels).reshape(-1),
    }
)
for index, name in enumerate(dr_outcome.output_feature_names):
    output[name] = projection[:, index]
output.to_csv("composition_fitted_rows.csv", index=False)
print(f"Saved composition_fitted_rows.csv ({len(output)} fitted rows)")
'''
    )
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    session_dir = (settings.STORAGE_DIR / "sessions" / str(session_id)).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    destination_dir.relative_to(session_dir)
    output_path = destination_dir / "composition_reproduction.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.name}.{os.urandom(8).hex()}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8") as notebook_file:
            json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
            notebook_file.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    logger.info("Generated composition reproduction notebook: %s", output_path)
    return output_path
