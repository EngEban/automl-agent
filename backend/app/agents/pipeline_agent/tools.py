"""Allowlisted Pipeline Agent tools and argument validation."""
from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from typing import Any

from app.core.model_catalog import get_estimator_spec, list_estimators, validate_estimator_parameters
from app.schemas.execution_configuration import (
    TargetlessExecutionOptions,
    TargetlessFeatureSelectionConfig,
)


class ToolValidationError(ValueError):
    """A tool call does not match the registered tool contract."""


class UnknownToolError(ToolValidationError):
    """The model requested a tool outside the allowlisted registry."""


_NO_ARGS = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
_FEATURE_SELECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "method": {"type": "string", "enum": [
            "variance_filter", "correlation_filter", "mutual_information",
            "univariate_test", "chi2", "extra_trees", "l1_model", "rfe", "sfs",
        ]},
        "threshold": {"type": "number", "minimum": 0},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 300},
        "min_features": {"type": "integer", "minimum": 1, "maximum": 300},
        "n_estimators": {"type": "integer", "minimum": 10, "maximum": 200},
        "alpha": {"type": "number", "exclusiveMinimum": 0, "maximum": 1000},
        "C": {"type": "number", "exclusiveMinimum": 0, "maximum": 1000},
        "max_iter": {"type": "integer", "minimum": 100, "maximum": 20000},
        "step": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
        "direction": {"type": "string", "enum": ["forward", "backward"]},
    },
    "required": ["method"],
    "additionalProperties": False,
}

# P6: unsupervised tasks accept only the two label-free methods. Supervised
# methods are deliberately absent so they are not executable options here.
_TARGETLESS_FEATURE_SELECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "method": {
            "type": "string",
            "enum": ["variance_filter", "correlation_filter"],
            "description": (
                "Label-free feature selection only. Supervised methods "
                "(mutual_information, univariate_test, chi2, extra_trees, "
                "l1_model, rfe, sfs) are not available for targetless tasks."
            ),
        },
        "threshold": {
            "type": "number",
            "minimum": 0,
            "description": (
                "Variance threshold (prepared/scaled units) or correlation "
                "threshold in [0, 1], depending on method."
            ),
        },
        "top_k": {"type": "integer", "minimum": 1, "maximum": 300},
        "min_features": {"type": "integer", "minimum": 1, "maximum": 300},
    },
    "required": ["method"],
    "additionalProperties": False,
    "description": (
        "Optional targetless feature selection applied once to the shared "
        "prepared features. If the selector cannot retain enough features, "
        "the run falls back to the recorded baseline without selection."
    ),
}

_MODEL_SELECTION_ITEMS = list(dict.fromkeys(
    identifier
    for entry in list_estimators()
    if entry.task_type in {"classification", "regression"}
    for identifier in (entry.id, entry.legacy_name, *entry.aliases)
))
_CLUSTERING_SPECS = list_estimators("clustering")
_ANOMALY_SPECS = list_estimators("anomaly_detection")
_DR_SPECS = list_estimators("dimensionality_reduction")


def _clustering_parameter_schema() -> dict[str, Any]:
    parameters: dict[str, dict[str, Any]] = {}
    for entry in _CLUSTERING_SPECS:
        for parameter in entry.parameter_schemas:
            current = parameters.get(parameter.name)
            candidate: dict[str, Any] = {"type": parameter.value_type}
            if parameter.minimum is not None:
                candidate["minimum"] = parameter.minimum
            if parameter.maximum is not None:
                candidate["maximum"] = parameter.maximum
            if parameter.allowed_values:
                candidate["enum"] = list(parameter.allowed_values)
            if current is None:
                parameters[parameter.name] = candidate
            else:
                if "minimum" in candidate:
                    current["minimum"] = min(current.get("minimum", candidate["minimum"]), candidate["minimum"])
                if "maximum" in candidate:
                    current["maximum"] = max(current.get("maximum", candidate["maximum"]), candidate["maximum"])
                if "enum" in current and "enum" in candidate:
                    current["enum"] = list(dict.fromkeys([*current["enum"], *candidate["enum"]]))
                elif "enum" in candidate:
                    current["enum"] = list(candidate["enum"])
    return {"type": "object", "properties": parameters, "required": [], "additionalProperties": False}


_CLUSTERING_PARAMETERS_SCHEMA = _clustering_parameter_schema()


def _catalog_parameter_schema(specs) -> dict[str, Any]:
    parameters: dict[str, list[dict[str, Any]]] = {}
    for entry in specs:
        for parameter in entry.parameter_schemas:
            value_type = parameter.value_type
            numeric = {"type": "number"}
            integer = {"type": "integer", "minimum": 1}
            if value_type == "integer":
                candidate = {"type": "integer"}
            elif value_type == "number":
                candidate = numeric.copy()
            elif value_type == "boolean":
                candidate = {"type": "boolean"}
            elif value_type == "string":
                candidate = {"type": "string"}
            elif value_type == "number_or_auto":
                candidate = {"anyOf": [numeric.copy(), {"type": "string", "enum": ["auto"]}]}
            elif value_type == "number_or_mode":
                candidate = {"anyOf": [numeric.copy(), {"type": "string", "enum": list(parameter.allowed_values)}]}
            elif value_type in {"integer_or_fraction", "integer_fraction_or_auto"}:
                options = [integer.copy(), {"type": "number", "exclusiveMinimum": 0, "maximum": 1}]
                if value_type == "integer_fraction_or_auto":
                    options.append({"type": "string", "enum": list(parameter.allowed_values)})
                candidate = {"anyOf": options}
            else:
                continue
            if parameter.allow_none:
                candidate = {"anyOf": [candidate, {"type": "null"}]}
            if parameter.minimum is not None:
                if candidate.get("type") in {"integer", "number"}:
                    candidate["minimum"] = parameter.minimum
                else:
                    candidate["description"] = f"Minimum numeric value: {parameter.minimum}."
            if parameter.maximum is not None and candidate.get("type") in {"integer", "number"}:
                candidate["maximum"] = parameter.maximum
            parameters.setdefault(parameter.name, []).append(candidate)
    return {
        "type": "object",
        "properties": {
            name: options[0] if len(options) == 1 else {"anyOf": options}
            for name, options in parameters.items()
        },
        "required": [],
        "additionalProperties": False,
    }


_ANOMALY_PARAMETERS_SCHEMA = _catalog_parameter_schema(_ANOMALY_SPECS)
_DR_PARAMETERS_SCHEMA = _catalog_parameter_schema(_DR_SPECS)
# ML-22: Balanced_Accuracy is a supported classification selection
# metric in the trainer; the agent enum must offer it too.
_CV_SCORING_ITEMS = [
    "Accuracy", "F1_Weighted", "F1_Macro", "Balanced_Accuracy",
    "R2", "RMSE", "MAE",
]
_PREPROCESSING_SCHEMA = {
    "type": "object",
    "properties": {
        "numeric_imputation": {
            "type": "string",
            "enum": ["median", "mean", "most_frequent", "constant"],
        },
        "numeric_fill_value": {"type": "number"},
        "numeric_missing_indicator": {"type": "boolean"},
        "categorical_imputation": {
            "type": "string", "enum": ["most_frequent", "constant"],
        },
        "categorical_fill_value": {"type": "string"},
        "categorical_missing_indicator": {"type": "boolean"},
        "scaling": {
            "type": "string", "enum": ["automatic", "standard", "none"],
        },
        "categorical_unknown_handling": {
            "type": "string", "enum": ["infrequent_if_exist", "ignore"],
        },
        "rare_threshold": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        "max_categories": {"type": "integer", "minimum": 2, "maximum": 500},
    },
    "additionalProperties": False,
}


def _TRAINING_CONTROLS_SCHEMA() -> dict[str, object]:
    return {
        "model_selection": {
            "type": "array",
            "items": {"type": "string", "enum": _MODEL_SELECTION_ITEMS},
            "minItems": 1,
            "uniqueItems": True,
            "description": "Optional ordered list of compatible registered model candidates. Explicit combinations are checked against task, dataset-size, and resource limits.",
        },
        "cv_folds": {
            "type": "integer", "minimum": 2, "maximum": 5,
            "description": "Optional training-only cross-validation fold count.",
        },
        "cv_scoring": {
            "type": "string", "enum": _CV_SCORING_ITEMS,
            "description": "Optional metric used to compare candidates within training folds.",
        },
        "tuning_enabled": {
            "type": "boolean",
            "description": "Enable or disable the existing bounded Optuna search.",
        },
        "tuning_trials": {
            "type": "integer", "minimum": 1, "maximum": 10,
            "description": "Optional Optuna trial count within the safe server limit.",
        },
        "split_strategy": {
            "type": "string", "enum": ["random", "group", "time"],
            "description": "Optional leakage-safe holdout/CV strategy. Set group/time only on an explicit user signal naming the entity/time column; never choose it automatically. Requires explicit task_type.",
        },
        "group_column": {
            "type": "string",
            "description": "Entity column for split_strategy=group; no group appears in both training and holdout.",
        },
        "time_column": {
            "type": "string",
            "description": "Sortable time column for split_strategy=time; holdout is strictly in the future.",
        },
        "random_state": {
            "type": "integer", "minimum": 0, "maximum": 2147483647,
            "description": "Optional per-run seed for splits, CV, and estimator randomness. Omit for the deployment default; the effective seed is recorded in run provenance.",
        },
    }

TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "get_session_status",
            "description": (
                "Read this session's current pipeline state, target, task type, "
                "latest model metrics, and available artifact types. Does not "
                "change data or start work."
            ),
            "parameters": copy.deepcopy(_NO_ARGS),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_feature_selection",
            "description": (
                "In Advanced Mode, resolve a Melyron Feature Selection proposal "
                "from the current dataset and trusted analysis settings. Returns "
                "a durable recommendation ID that is pending owner approval. Does not "
                "approve it, execute a selector, or train a model."
            ),
            "parameters": copy.deepcopy(_NO_ARGS),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_dataset",
            "description": (
                "Profile the selected session's dataset: shape, columns, data "
                "types, missing values, cardinality, identifiers, dates, "
                "quality warnings, and centralized target suggestions. Raw "
                "sample values are never returned to the model."
            ),
            "parameters": copy.deepcopy(_NO_ARGS),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_eda",
            "description": (
                "Run descriptive exploratory analysis and save its summary and "
                "figures. Does not fit training preprocessing or train models. "
                "Use only when the user requests profiling or exploratory analysis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_column": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional existing target column to focus the descriptive analysis on.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_preprocessing",
            "description": (
                "Prepare and save the existing AutoML preprocessing blueprint "
                "for a validated target. Learned imputation and encoding values "
                "are fit only within training folds and the final training fit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_column": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Existing column to predict.",
                    },
                    "preprocessing": {
                        **copy.deepcopy(_PREPROCESSING_SCHEMA),
                        "description": "Validated overrides for the existing leakage-safe preprocessing pipeline.",
                    },
                },
                "required": ["target_column"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "train_models",
            "description": (
                "Train the supported candidate models for this session and "
                "return cross-validation selection metrics plus an independent "
                "holdout evaluation. Requires a validated target and trusted "
                "AnalysisRun context. Task type may be classification, "
                "regression, or auto (training-only inference)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_type": {
                        "type": "string",
                        "enum": ["classification", "regression", "auto"],
                        "description": "Optional task type; auto uses Task 07 inference inside the training workflow.",
                    },
                    "target_column": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional exact target selected by the user or trusted Advanced Mode request.",
                    },
                    "feature_selection": {
                        **copy.deepcopy(_FEATURE_SELECTION_SCHEMA),
                        "description": "Trusted Advanced Mode feature-selection configuration. User settings override model-proposed values.",
                    },
                    "feature_selection_opt_out": {
                        "type": "boolean",
                        "description": "Trusted user opt-out of the Simple-mode automatic feature selector. Set only by the backend from the user's request or UI toggle.",
                    },
                    "feature_selection_recommendation_id": {
                        "type": "string",
                        "format": "uuid",
                        "description": "Optional durable recommendation ID. The backend accepts it only after the owner explicitly approved that stored recommendation; the server uses the stored configuration.",
                    },
                    "preprocessing": {
                        **copy.deepcopy(_PREPROCESSING_SCHEMA),
                        "description": "Trusted Advanced Mode preprocessing configuration.",
                    },
                    **_TRAINING_CONTROLS_SCHEMA(),
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_clustering",
            "description": (
                "Fit one explicitly requested, implemented clustering estimator "
                "on selected feature columns with no target. Use only when the "
                "user explicitly asks to cluster or group the dataset. The "
                "backend validates parameters, resource limits, and feature-only "
                "preprocessing; results describe fitted rows."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "estimator_id": {
                        "type": "string",
                        "enum": [entry.id for entry in _CLUSTERING_SPECS],
                        "description": "Stable ID of an implemented clustering model from the backend catalog.",
                    },
                    "feature_columns": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                        "uniqueItems": True,
                        "description": "Exact dataset columns used as clustering features, in the desired fit order.",
                    },
                    "evaluation_target_column": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional external evaluation label. It is excluded from preprocessing and fitting.",
                    },
                    "estimator_parameters": {
                        **copy.deepcopy(_CLUSTERING_PARAMETERS_SCHEMA),
                        "description": "Optional catalog-supported parameters; values are checked against the selected estimator's schema.",
                    },
                    "feature_selection": copy.deepcopy(
                        _TARGETLESS_FEATURE_SELECTION_SCHEMA
                    ),
                },
                "required": ["estimator_id", "feature_columns"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_anomaly_detection",
            "description": (
                "Fit one explicitly requested anomaly detector on selected feature columns with no training target. "
                "Use only when the user clearly asks to detect anomalies or outliers. Evaluation labels are optional, "
                "excluded from fitting, and require an explicit value that means anomaly."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "estimator_id": {
                        "type": "string",
                        "enum": [entry.id for entry in _ANOMALY_SPECS],
                        "description": "Stable ID of an implemented anomaly estimator from the backend catalog.",
                    },
                    "feature_columns": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                        "uniqueItems": True,
                        "description": "Exact feature columns, in fit order.",
                    },
                    "evaluation_target_column": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional evaluation-only label column, excluded from preprocessing and fitting.",
                    },
                    "anomaly_label_value": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "number"},
                            {"type": "boolean"},
                        ],
                        "description": "Explicit value in the evaluation label column that denotes an anomaly. Do not guess this mapping.",
                    },
                    "estimator_parameters": {
                        **copy.deepcopy(_ANOMALY_PARAMETERS_SCHEMA),
                        "description": "Optional catalog-supported parameters; the backend validates them for the selected estimator.",
                    },
                    "feature_selection": copy.deepcopy(
                        _TARGETLESS_FEATURE_SELECTION_SCHEMA
                    ),
                },
                "required": ["estimator_id", "feature_columns"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": (
                "Generate a report from an already completed analysis. Does not "
                "train a model. The result keeps report status separate from "
                "analysis status."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "report_type": {
                        "type": "string",
                        "enum": [
                            "machine_learning_analysis", "data_analysis",
                            "model_comparison", "technical_report",
                            "executive_summary",
                        ],
                    },
                    "language": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Report language; defaults to English.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_operations_log",
            "description": "Read the transformations recorded for this session without changing the dataset.",
            "parameters": copy.deepcopy(_NO_ARGS),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_target_column",
            "description": (
                "Set an existing, validated target column explicitly. This "
                "changes session settings but does not start training."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Exact existing column name chosen by the user.",
                    },
                },
                "required": ["column"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_plan",
            "description": (
                "Save a target and task type plan for user approval. Does not "
                "train. Use only when the user asks to prepare or approve a plan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_column": {"type": "string", "minLength": 1},
                    "task_type": {
                        "type": "string",
                        "enum": ["classification", "regression", "auto"],
                        "description": "Use auto to infer the task through Task 07 on training-only rows.",
                    },
                    "reasoning": {"type": "string", "minLength": 1},
                    "feature_selection": {
                        **copy.deepcopy(_FEATURE_SELECTION_SCHEMA),
                        "description": "Trusted user-selected feature selection to include in the proposed plan.",
                    },
                    "preprocessing": {
                        **copy.deepcopy(_PREPROCESSING_SCHEMA),
                        "description": "Trusted user-selected preprocessing configuration to include in the proposed plan.",
                    },
                    **_TRAINING_CONTROLS_SCHEMA(),
                },
                "required": ["target_column", "task_type", "reasoning"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rerun_pipeline",
            "description": (
                "Run the established end-to-end flow in order: EDA, preprocessing, "
                "training with Task 06 leakage protections, then report and "
                "notebook generation. Use only after an explicit user request "
                "to run the full analysis. Requires trusted AnalysisRun context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_column": {"type": "string", "minLength": 1},
                    "task_type": {
                        "type": "string",
                        "enum": ["classification", "regression", "auto"],
                    },
                    "report_type": {
                        "type": "string",
                        "enum": [
                            "machine_learning_analysis", "data_analysis",
                            "model_comparison", "technical_report",
                            "executive_summary",
                        ],
                    },
                    "language": {"type": "string", "minLength": 1},
                    "feature_selection": {
                        **copy.deepcopy(_FEATURE_SELECTION_SCHEMA),
                        "description": "Trusted Advanced Mode feature-selection configuration.",
                    },
                    "feature_selection_opt_out": {
                        "type": "boolean",
                        "description": "Trusted user opt-out of the Simple-mode automatic feature selector.",
                    },
                    "preprocessing": {
                        **copy.deepcopy(_PREPROCESSING_SCHEMA),
                        "description": "Trusted Advanced Mode preprocessing configuration.",
                    },
                    **_TRAINING_CONTROLS_SCHEMA(),
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_from_kaggle",
            "description": (
                "Download the user-requested Kaggle dataset into this session. "
                "Requires Kaggle credentials and replaces the session's current "
                "dataset source; call only after the user explicitly requests it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kaggle_ref": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 200,
                        "description": "Kaggle dataset reference in owner/dataset-name format.",
                    },
                },
                "required": ["kaggle_ref"],
                "additionalProperties": False,
            },
        },
    },
)

_DR_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "task_type": {"type": "string", "enum": ["dimensionality_reduction"]},
        "estimator_id": {"type": "string", "enum": [entry.id for entry in _DR_SPECS]},
        "feature_columns": {
            "type": "array", "items": {"type": "string", "minLength": 1},
            "minItems": 1, "uniqueItems": True,
            "description": "Exact input columns in the desired fit order.",
        },
        "estimator_parameters": {
            **copy.deepcopy(_DR_PARAMETERS_SCHEMA),
            "description": "Parameters supported by the selected catalog estimator.",
        },
        "preprocessing": {
            **copy.deepcopy(_PREPROCESSING_SCHEMA),
            "properties": {
                **copy.deepcopy(_PREPROCESSING_SCHEMA["properties"]),
                "nonnegative_transform": {"type": "string", "enum": ["minmax"]},
            },
            "description": "Explicit feature preprocessing. NMF requires nonnegative prepared values.",
        },
        "feature_selection": copy.deepcopy(_TARGETLESS_FEATURE_SELECTION_SCHEMA),
    },
    "required": ["task_type", "estimator_id", "feature_columns"],
    "additionalProperties": False,
}
TOOL_SCHEMAS = (*TOOL_SCHEMAS,
    {"type": "function", "function": {
        "name": "run_dimensionality_reduction",
        "description": (
            "Fit an explicitly requested dimensionality reduction estimator and transform fitted rows "
            "to continuous component coordinates. This creates no labels, predictions, clusters, "
            "or anomaly scores. Reduction may lose information. Use the selected catalog estimator."
        ),
        "parameters": copy.deepcopy(_DR_TOOL_PARAMETERS),
    }},
    {"type": "function", "function": {
        "name": "propose_dimensionality_reduction_plan",
        "description": "Save a dimensionality reduction configuration for user approval. This does not fit an estimator.",
        "parameters": copy.deepcopy(_DR_TOOL_PARAMETERS),
    }},
)

_COMPOSITION_PARAMETERS = {
    "type": "object",
    "properties": {
        "feature_columns": copy.deepcopy(_DR_TOOL_PARAMETERS["properties"]["feature_columns"]),
        "preprocessing": copy.deepcopy(_DR_TOOL_PARAMETERS["properties"]["preprocessing"]),
        "dr_estimator_id": {"type": "string", "enum": [entry.id for entry in _DR_SPECS]},
        "dr_parameters": copy.deepcopy(_DR_PARAMETERS_SCHEMA),
        "output_component_count": {"type": "integer", "minimum": 1, "maximum": 10000},
        "clustering_estimator_id": {"type": "string", "enum": [entry.id for entry in _CLUSTERING_SPECS]},
        "clustering_parameters": copy.deepcopy(_CLUSTERING_PARAMETERS_SCHEMA),
        "max_metric_rows": {"type": "integer", "minimum": 2, "maximum": 2000},
        "feature_selection": copy.deepcopy(_TARGETLESS_FEATURE_SELECTION_SCHEMA),
    },
    "required": ["feature_columns", "preprocessing", "dr_estimator_id", "output_component_count", "clustering_estimator_id"],
    "additionalProperties": False,
}
TOOL_SCHEMAS = (*TOOL_SCHEMAS,
    {"type": "function", "function": {
        "name": "propose_composition_plan",
        "description": "Propose ordered dimensionality reduction followed by clustering for user approval. Uses the selected session.",
        "parameters": _COMPOSITION_PARAMETERS,
    }},
    {"type": "function", "function": {
        "name": "run_composition",
        "description": "Execute the already approved composite configuration without changes.",
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
)

# --- Image classification tools (Phase 10, unified Agent) -------------
# Same registry/loop as tabular; planning only enables these for image
# sessions.  Training is proposal-first: propose_image_training_plan
# saves a pending plan and start_image_training executes only an
# owner-approved plan, so a chat message alone never starts costly
# training, uploads anything externally, registers, or deletes a model.
_IMAGE_PLAN_PARAMETERS = {
    "type": "object",
    "properties": {
        "preference": {
            "type": "string",
            "enum": ["balanced", "speed", "accuracy"],
            "description": "Recommendation preference before overrides.",
        },
        "architecture": {
            "type": "string",
            "enum": ["resnet18", "mobilenet_v3_small", "efficientnet_b0"],
        },
        "epochs": {"type": "integer", "minimum": 1, "maximum": 50},
        "batch_size": {"type": "integer", "minimum": 1, "maximum": 64},
        "image_size": {"type": "integer", "minimum": 32, "maximum": 384},
        "learning_rate": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        "weight_decay": {"type": "number", "minimum": 0, "maximum": 1},
        "optimizer": {"type": "string", "enum": ["adamw", "sgd"]},
        "training_mode": {
            "type": "string",
            "enum": ["transfer", "feature_extraction", "fine_tuning"],
        },
        "loss": {"type": "string", "enum": ["cross_entropy", "focal"]},
        "label_smoothing": {"type": "number", "minimum": 0, "maximum": 0.99},
        "class_weighting": {"type": "string", "enum": ["none", "balanced"]},
        "freeze_backbone_epochs": {"type": "integer", "minimum": 0, "maximum": 50},
        "early_stopping_patience": {"type": "integer", "minimum": 1, "maximum": 100},
        "device": {"type": "string", "enum": ["auto", "cpu", "cuda"]},
        "seed": {"type": "integer", "minimum": 0},
    },
    "required": [],
    "additionalProperties": False,
}
TOOL_SCHEMAS = (*TOOL_SCHEMAS,
    {"type": "function", "function": {
        "name": "inspect_image_dataset",
        "description": (
            "Inspect an image classification dataset: class distribution, "
            "imbalance, formats, dimensions, duplicates, and data-quality "
            "issues. Read-only; never deletes or relabels anything."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "recommend_image_config",
        "description": (
            "Recommend an image architecture and training configuration "
            "for this dataset with rationale. Does not train. Pretrained "
            "weights stay off unless the user explicitly chooses them."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "preference": {
                    "type": "string",
                    "enum": ["balanced", "speed", "accuracy"],
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    }},
    {"type": "function", "function": {
        "name": "propose_image_training_plan",
        "description": (
            "Save an image training workflow (recommended config plus "
            "bounded overrides) as a pending plan for explicit user "
            "approval. This never starts training."
        ),
        "parameters": copy.deepcopy(_IMAGE_PLAN_PARAMETERS),
    }},
    {"type": "function", "function": {
        "name": "start_image_training",
        "description": (
            "Queue image training from the already owner-approved plan "
            "for this run, without changes. Refuses when no approved "
            "plan exists."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "get_image_training_status",
        "description": (
            "Monitor the latest image training run: status, progress, "
            "and recorded per-epoch metrics."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "explain_image_results",
        "description": (
            "Explain the newest registered image model's recorded "
            "evaluation: accuracy, macro F1, per-class metrics, and top "
            "confusions. Never invents metrics."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "list_image_models",
        "description": (
            "List registered image model versions for this dataset. "
            "Read-only; activation/archiving/deletion need explicit "
            "user action in the registry."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "image_prediction_help",
        "description": (
            "Explain how to predict with a registered image model in "
            "the Playground (single/batch) and which models are ready. "
            "Chat itself does not run image inference."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "profile_image_dataset",
        "description": (
            "Profile image dataset quality and visual representation: "
            "quality score, issues, near-duplicates, brightness/aspect "
            "distributions, PCA/clustering/anomaly summary. Read-only."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "recommend_image_automl",
        "description": (
            "Recommend a bounded AutoML candidate set (architectures, "
            "learning rates, augmentation) for fair benchmark comparison. "
            "Does not train; benchmark needs explicit user confirmation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "max_candidates": {"type": "integer", "minimum": 2, "maximum": 6},
                "epochs": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "required": [],
            "additionalProperties": False,
        },
    }},
    {"type": "function", "function": {
        "name": "compare_image_runs",
        "description": (
            "Compare recorded image training/benchmark runs for this "
            "dataset on evaluation metrics and configuration. Read-only; "
            "never invents metrics."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "inspect_dataset_versions",
        "description": "List immutable dataset versions and lineage for this dataset. Read-only.",
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "get_dataset_import_status",
        "description": "Show recent asynchronous dataset import jobs for the owner. Read-only; never cancels or retries.",
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "analyze_image_errors",
        "description": "Inspect recorded image errors and per-class FP/FN for the latest completed run. Read-only.",
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "image_resume_guidance",
        "description": "Explain whether an interrupted image run can resume and what approval is required. Does not resume training.",
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "image_export_readiness",
        "description": "Report ONNX/deployment readiness for the latest registered image model. Read-only; does not export.",
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
    {"type": "function", "function": {
        "name": "generate_image_notebook",
        "description": (
            "Generate the portable notebook locally from a completed "
            "image run's recorded configuration. Never uploads the "
            "dataset or notebook externally; Colab/Kaggle handoff needs "
            "explicit user action."
        ),
        "parameters": copy.deepcopy(_NO_ARGS),
    }},
)

_TOOLS_BY_NAME = {
    item["function"]["name"]: item
    for item in TOOL_SCHEMAS
}
_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def get_tool_schemas(allowed_names: set[str] | None = None) -> list[dict[str, Any]]:
    """Return copies of the registered schemas, optionally restricted by intent."""
    return [
        copy.deepcopy(tool)
        for tool in TOOL_SCHEMAS
        if allowed_names is None or tool["function"]["name"] in allowed_names
    ]


def _validate_value(name: str, value: Any, definition: dict[str, Any],
                    tool_name: str, depth: int = 0) -> None:
    """Recursive JSON-schema subset: types, enum, numeric/string/array
    bounds, nested objects, anyOf (CR3-22)."""
    if depth > 8:
        raise ToolValidationError(f"Argument '{name}' for '{tool_name}' is too deeply nested.")
    if isinstance(definition.get("anyOf"), list):
        errors = []
        for candidate in definition["anyOf"]:
            if not isinstance(candidate, dict):
                continue
            try:
                _validate_value(name, value, candidate, tool_name, depth + 1)
                return
            except ToolValidationError as exc:
                errors.append(str(exc))
        raise ToolValidationError(
            f"Argument '{name}' for '{tool_name}' is invalid: "
            + ("; ".join(errors) or "no alternative matched"))
    if "enum" in definition and value not in definition["enum"]:
        choices = ", ".join(str(c) for c in definition["enum"])
        raise ToolValidationError(
            f"Argument '{name}' for '{tool_name}' must be one of: {choices}.")
    expected = definition.get("type")
    checkers = {
        "string": lambda v: isinstance(v, str),
        "boolean": lambda v: isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: (isinstance(v, (int, float))
                             and not isinstance(v, bool)
                             and math.isfinite(float(v))),
        "object": lambda v: isinstance(v, Mapping),
        "array": lambda v: isinstance(v, list),
        "null": lambda v: v is None,
    }
    if expected is not None:
        checker = checkers.get(expected)
        if checker is None or not checker(value):
            raise ToolValidationError(
                f"Argument '{name}' for '{tool_name}' must be {expected}.")
    if isinstance(value, str):
        if len(value) < int(definition.get("minLength", 0)):
            raise ToolValidationError(f"Argument '{name}' for '{tool_name}' cannot be empty.")
        # Hard cap even where a schema forgot maxLength.
        max_length = definition.get("maxLength", 10000)
        if max_length is not None and len(value) > int(max_length):
            raise ToolValidationError(
                f"Argument '{name}' for '{tool_name}' exceeds {max_length} characters.")
        pattern = definition.get("pattern")
        if pattern and not re.search(pattern, value):
            raise ToolValidationError(f"Argument '{name}' for '{tool_name}' has an invalid format.")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in definition and value < definition["minimum"]:
            raise ToolValidationError(
                f"Argument '{name}' for '{tool_name}' must be >= {definition['minimum']}.")
        if "maximum" in definition and value > definition["maximum"]:
            raise ToolValidationError(
                f"Argument '{name}' for '{tool_name}' must be <= {definition['maximum']}.")
        if "exclusiveMinimum" in definition and value <= definition["exclusiveMinimum"]:
            raise ToolValidationError(
                f"Argument '{name}' for '{tool_name}' must be > {definition['exclusiveMinimum']}.")
        if "exclusiveMaximum" in definition and value >= definition["exclusiveMaximum"]:
            raise ToolValidationError(
                f"Argument '{name}' for '{tool_name}' must be < {definition['exclusiveMaximum']}.")
    if isinstance(value, list):
        if len(value) < int(definition.get("minItems", 0)):
            raise ToolValidationError(f"Argument '{name}' for '{tool_name}' has too few items.")
        max_items = definition.get("maxItems")
        if max_items is not None and len(value) > int(max_items):
            raise ToolValidationError(
                f"Argument '{name}' for '{tool_name}' exceeds {max_items} items.")
        if definition.get("uniqueItems"):
            seen = [json.dumps(v, sort_keys=True, default=str) for v in value]
            if len(seen) != len(set(seen)):
                raise ToolValidationError(
                    f"Argument '{name}' for '{tool_name}' must contain unique items.")
        item_def = definition.get("items")
        if isinstance(item_def, dict):
            for item in value:
                _validate_value(name, item, item_def, tool_name, depth + 1)
    if isinstance(value, Mapping):
        properties = definition.get("properties") or {}
        if properties or definition.get("additionalProperties") is False:
            extra = set(value) - set(properties)
            if extra and definition.get("additionalProperties") is False \
                    and not name.endswith("estimator_parameters"):
                # estimator_parameters keys are validated against the
                # selected catalog estimator below, with its message.
                raise ToolValidationError(
                    f"Unsupported argument '{name}' for '{tool_name}': unsupported "
                    f"field(s): {', '.join(sorted(str(k) for k in extra))}.")
            for required in definition.get("required", []):
                if required not in value:
                    raise ToolValidationError(
                        f"Missing required argument '{required}' for '{tool_name}'.")
            for key, item in value.items():
                if key in properties:
                    _validate_value(f"{name}.{key}", item, properties[key],
                                    tool_name, depth + 1)


def validate_tool_arguments(tool_name: str, arguments: Any) -> dict[str, Any]:
    """Validate a decoded argument object against the allowlisted JSON schema."""
    tool = _TOOLS_BY_NAME.get(tool_name)
    if tool is None:
        raise UnknownToolError(f"Unknown tool '{tool_name}'.")
    if not isinstance(arguments, Mapping):
        raise ToolValidationError("Tool arguments must be a JSON object.")
    schema = tool["function"]["parameters"]
    _validate_value(tool_name, dict(arguments), schema, tool_name)
    if tool_name in {
        "run_clustering",
        "run_anomaly_detection",
        "run_dimensionality_reduction",
        "propose_dimensionality_reduction_plan",
        "propose_composition_plan",
    } and "feature_selection" in arguments:
        try:
            TargetlessFeatureSelectionConfig.model_validate(
                arguments["feature_selection"]
            )
        except ValueError as exc:
            raise ToolValidationError(
                f"Invalid feature_selection for '{tool_name}': {exc}"
            ) from exc
    if tool_name in {"run_dimensionality_reduction", "propose_dimensionality_reduction_plan"}:
        try:
            options = TargetlessExecutionOptions.model_validate({"operation_kind": "targetless", **arguments})
            spec = get_estimator_spec(options.estimator_id, task_type="dimensionality_reduction")
            validate_estimator_parameters(spec, options.estimator_parameters)
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc
    return dict(arguments)


def validate_tool_registry() -> None:
    """Raise when a published tool definition is malformed or duplicated."""
    names: set[str] = set()
    for tool in TOOL_SCHEMAS:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("Every Agent tool must use a function schema.")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise ValueError("Every Agent tool must define a function object.")
        name = function.get("name")
        if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name) or name in names:
            raise ValueError("Agent tool names must be unique and match the supported identifier format.")
        names.add(name)
        parameters = function.get("parameters")
        if (
            not isinstance(parameters, dict)
            or parameters.get("type") != "object"
            or not isinstance(parameters.get("properties"), dict)
            or not isinstance(parameters.get("required"), list)
            or parameters.get("additionalProperties") is not False
        ):
            raise ValueError(f"Tool '{name}' must have a closed object argument schema.")
        if not set(parameters["required"]) <= set(parameters["properties"]):
            raise ValueError(f"Tool '{name}' requires an argument absent from its schema.")
        if not isinstance(function.get("description"), str) or not function["description"].strip():
            raise ValueError(f"Tool '{name}' needs a useful description.")


validate_tool_registry()
