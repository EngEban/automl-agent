"""Focused contract tests for the explicit targetless configuration foundation."""
from __future__ import annotations

import os
from dataclasses import replace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pandas as pd
import pytest
from pydantic import ValidationError

from app.config.settings import settings
from app.core import model_catalog
from app.core.model_catalog import EstimatorParameterSpec
from app.schemas.execution_configuration import (
    ExecutionConfiguration,
    ExecutionOptions,
    TargetlessExecutionConfiguration,
    TargetlessExecutionOptions,
)
from app.schemas.execution_provenance import (
    EffectiveConfigurationSnapshot,
    ExecutionProvenance,
)
from app.services.execution_configuration import (
    targetless_feature_frame,
    validate_execution_configuration,
    validate_targetless_execution_configuration,
)
from app.services.execution_provenance import new_execution_provenance


def _classification_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"signal": list(range(100)), "label": ["negative", "positive"] * 50}
    )


def _future_clustering_spec():
    """Build metadata only; this test fixture is not added to the public catalog."""
    return replace(
        model_catalog.get_estimator_spec("classification.decision_tree"),
        id="clustering.test_only",
        task_type="clustering",
        requires_target=False,
        supported_methods=("fit", "fit_predict"),
        tuning_parameters=("n_clusters",),
        parameter_schemas=(EstimatorParameterSpec("n_clusters", "integer"),),
        factory=lambda: pytest.fail("Configuration validation must not instantiate."),
    )


def _install_future_clustering_spec(monkeypatch):
    spec = _future_clustering_spec()

    def resolve(identifier: str, *, task_type: str | None = None):
        if identifier != spec.id:
            raise ValueError(f"Unsupported model candidate: {identifier}.")
        if task_type is not None and task_type != spec.task_type:
            raise ValueError(f"Model candidate '{identifier}' is incompatible with {task_type}.")
        return spec

    monkeypatch.setattr(model_catalog, "get_estimator_spec", resolve)
    return spec


def _targetless_options(**overrides) -> dict:
    return {
        "operation_kind": "targetless",
        "task_type": "clustering",
        "estimator_id": "clustering.test_only",
        **overrides,
    }


def test_supervised_configuration_contract_and_missing_target_behavior_are_unchanged():
    missing_target = validate_execution_configuration(
        "session-1",
        {},
        pd.DataFrame({"alpha": list(range(30)), "beta": list(range(100, 130))}),
    )

    assert missing_target.status == "needs_input"
    assert missing_target.error_type == "TargetSelectionRequired"
    supervised = validate_execution_configuration(
        "session-1",
        {
            "target_column": "label",
            "task_type": "classification",
            "tuning_enabled": False,
        },
        _classification_frame(),
    )
    assert isinstance(supervised, ExecutionConfiguration)
    assert supervised.target_column == "label"
    assert "operation_kind" not in supervised.model_dump()


def test_supervised_options_do_not_implicitly_accept_targetless_requests():
    with pytest.raises(ValidationError):
        ExecutionOptions.model_validate(
            {"operation_kind": "targetless", "task_type": "clustering"}
        )
    with pytest.raises(ValidationError):
        TargetlessExecutionOptions.model_validate(
            {"task_type": "clustering", "estimator_id": "clustering.test_only"}
        )
    with pytest.raises(ValidationError):
        TargetlessExecutionOptions.model_validate(
            _targetless_options(task_type="classification")
        )
    with pytest.raises(ValidationError):
        TargetlessExecutionOptions.model_validate(
            _targetless_options(task_type="unknown_task")
        )


def test_only_five_implemented_clusterers_are_public_and_unimplemented_ones_are_rejected():
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": [3, 4, 5, 6, 7, 8]})
    assert {item.id for item in model_catalog.list_estimators("clustering")} == {
        "clustering.kmeans",
        "clustering.minibatch_kmeans",
        "clustering.dbscan",
        "clustering.agglomerative",
        "clustering.birch",
    }
    assert len(model_catalog.list_estimators("classification")) == 17
    assert len(model_catalog.list_estimators("regression")) == 16
    assert len(model_catalog.list_estimators()) == 48
    assert len(model_catalog.list_estimators("anomaly_detection")) == 4

    with pytest.raises(ValueError, match="is not implemented"):
        validate_targetless_execution_configuration(
            "session-2", _targetless_options(estimator_id="clustering.optics"), frame
        )


def test_dimensionality_reduction_requires_explicit_task_and_keeps_evaluation_labels_out():
    frame = pd.DataFrame({
        "first": [1.0, 2.0, 3.0, 4.0],
        "second": [4.0, 3.0, 2.0, 1.0],
        "evaluation": ["a", "b", "a", "b"],
    })
    config = validate_targetless_execution_configuration(
        "session-dr",
        {
            "operation_kind": "targetless",
            "task_type": "dimensionality_reduction",
            "estimator_id": "dimensionality_reduction.pca",
            "feature_columns": "all",
            "evaluation_target_column": "evaluation",
        },
        frame,
    )

    assert config.task_type == "dimensionality_reduction"
    assert config.feature_columns == ["first", "second"]
    assert "target_column" not in config.model_dump()
    assert targetless_feature_frame(frame, config).columns.tolist() == ["first", "second"]


def test_nmf_requires_explicit_persisted_nonnegative_preprocessing():
    frame = pd.DataFrame({"first": [-1.0, 0.0, 1.0], "second": [1.0, 2.0, 3.0]})
    base = {
        "operation_kind": "targetless",
        "task_type": "dimensionality_reduction",
        "estimator_id": "dimensionality_reduction.nmf",
        "feature_columns": ["first", "second"],
    }

    with pytest.raises(ValueError, match="nonnegative_transform='minmax'"):
        validate_targetless_execution_configuration("session-nmf", base, frame)

    config = validate_targetless_execution_configuration(
        "session-nmf",
        {**base, "preprocessing": {"nonnegative_transform": "minmax"}},
        frame,
    )
    assert config.preprocessing.nonnegative_transform == "minmax"


def test_dimensionality_reduction_parameter_cross_validation_runs_at_configuration_time():
    frame = pd.DataFrame({"first": [1.0] * 8, "second": [2.0] * 8, "third": [3.0] * 8})
    base = {
        "operation_kind": "targetless",
        "task_type": "dimensionality_reduction",
        "estimator_id": "dimensionality_reduction.incremental_pca",
        "feature_columns": ["first", "second", "third"],
        "estimator_parameters": {"n_components": 3, "batch_size": 2},
    }
    with pytest.raises(ValueError, match="batch_size"):
        validate_targetless_execution_configuration("session-dr", base, frame)

    with pytest.raises(ValueError, match="require solver='mu'"):
        validate_targetless_execution_configuration(
            "session-dr",
            {
                **base,
                "estimator_id": "dimensionality_reduction.nmf",
                "estimator_parameters": {"solver": "cd", "beta_loss": "kullback-leibler"},
                "preprocessing": {"nonnegative_transform": "minmax"},
            },
            frame,
        )


def test_targetless_all_features_are_resolved_and_external_target_is_excluded(monkeypatch):
    _install_future_clustering_spec(monkeypatch)
    frame = pd.DataFrame(
        {"first": [1, 2, 3], "reference": ["a", "b", "a"], "last": [4, 5, 6]}
    )
    config = validate_targetless_execution_configuration(
        "session-3",
        _targetless_options(
            feature_columns="all", evaluation_target_column="reference"
        ),
        frame,
    )

    assert isinstance(config, TargetlessExecutionConfiguration)
    assert config.operation_kind == "targetless"
    assert config.task_type == "clustering"
    assert config.feature_columns == ["first", "last"]
    assert config.evaluation_target_column == "reference"
    assert "target_column" not in config.model_dump()
    assert targetless_feature_frame(frame, config).columns.tolist() == ["first", "last"]
    assert "reference" not in targetless_feature_frame(frame, config).columns


def test_explicit_feature_order_is_preserved_and_missing_columns_are_rejected(monkeypatch):
    _install_future_clustering_spec(monkeypatch)
    frame = pd.DataFrame({"first": [1, 2], "second": [3, 4], "third": [5, 6]})
    config = validate_targetless_execution_configuration(
        "session-4",
        _targetless_options(feature_columns=["third", "first"]),
        frame,
    )
    assert config.feature_columns == ["third", "first"]
    assert targetless_feature_frame(frame, config).columns.tolist() == ["third", "first"]

    with pytest.raises(ValueError, match="do not exist"):
        validate_targetless_execution_configuration(
            "session-4",
            _targetless_options(feature_columns=["missing"]),
            frame,
        )


def test_duplicate_empty_and_evaluation_target_feature_selections_are_rejected():
    with pytest.raises(ValidationError, match="must be unique"):
        TargetlessExecutionOptions.model_validate(
            _targetless_options(feature_columns=["x", "x"])
        )
    with pytest.raises(ValidationError):
        TargetlessExecutionOptions.model_validate(
            _targetless_options(feature_columns=[])
        )
    with pytest.raises(ValidationError, match="cannot also be selected"):
        TargetlessExecutionOptions.model_validate(
            _targetless_options(
                feature_columns=["reference"], evaluation_target_column="reference"
            )
        )


def test_empty_resolved_features_and_unknown_evaluation_target_are_rejected(monkeypatch):
    _install_future_clustering_spec(monkeypatch)
    only_reference = pd.DataFrame({"reference": ["a", "b"]})
    with pytest.raises(ValueError, match="at least one eligible feature"):
        validate_targetless_execution_configuration(
            "session-5",
            _targetless_options(evaluation_target_column="reference"),
            only_reference,
        )
    with pytest.raises(ValueError, match="does not exist"):
        validate_targetless_execution_configuration(
            "session-5",
            _targetless_options(evaluation_target_column="missing"),
            only_reference,
        )


def test_estimator_task_and_parameter_allowlists_are_enforced(monkeypatch):
    _install_future_clustering_spec(monkeypatch)
    frame = pd.DataFrame({"x": [1, 2, 3]})

    with pytest.raises(ValueError, match="incompatible with anomaly_detection"):
        validate_targetless_execution_configuration(
            "session-6",
            _targetless_options(task_type="anomaly_detection"),
            frame,
        )
    with pytest.raises(ValueError, match="Unsupported estimator parameter"):
        validate_targetless_execution_configuration(
            "session-6",
            _targetless_options(estimator_parameters={"random_state": 42}),
            frame,
        )
    with pytest.raises(ValidationError, match="finite JSON values"):
        TargetlessExecutionOptions.model_validate(
            _targetless_options(estimator_parameters={"n_clusters": float("nan")})
        )
    with pytest.raises(ValueError, match="must have type 'integer'"):
        validate_targetless_execution_configuration(
            "session-6",
            _targetless_options(estimator_parameters={"n_clusters": "3"}),
            frame,
        )
    config = validate_targetless_execution_configuration(
        "session-6",
        _targetless_options(estimator_parameters={"n_clusters": 3}),
        frame,
    )
    assert config.estimator_parameters == {"n_clusters": 3}


def test_request_cannot_override_server_resource_limits(monkeypatch):
    _install_future_clustering_spec(monkeypatch)
    frame = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(ValidationError):
        TargetlessExecutionOptions.model_validate(
            _targetless_options(resource_limits={"max_rows": 1_000_000})
        )

    monkeypatch.setattr(settings, "TARGETLESS_MAX_EXECUTION_SECONDS", 17)
    config = validate_targetless_execution_configuration(
        "session-7", _targetless_options(), frame
    )
    assert config.resource_limits.max_execution_seconds == 17
    assert config.resource_limits.max_rows == min(
        settings.TARGETLESS_MAX_ROWS, settings.MAX_ROWS_SAMPLE
    )


@pytest.mark.parametrize(
    ("setting_name", "setting_value", "frame", "message"),
    [
        (
            "TARGETLESS_MAX_ROWS",
            2,
            pd.DataFrame({"x": [1, 2, 3]}),
            "limited to 2 rows",
        ),
        (
            "TARGETLESS_MAX_FEATURES",
            1,
            pd.DataFrame({"x": [1], "y": [2]}),
            "limited to 1 features",
        ),
        (
            "TARGETLESS_MAX_MEMORY_MB",
            1,
            pd.DataFrame({"x": ["a" * 1_200_000]}),
            "server limit is 1 MiB",
        ),
    ],
    ids=["rows", "features", "input-memory"],
)
def test_server_row_feature_and_memory_limits_are_enforced(
    monkeypatch, setting_name, setting_value, frame, message
):
    _install_future_clustering_spec(monkeypatch)
    monkeypatch.setattr(settings, setting_name, setting_value)
    with pytest.raises(ValueError, match=message):
        validate_targetless_execution_configuration(
            "session-8", _targetless_options(), frame
        )


def test_supervised_and_targetless_provenance_snapshots_are_backward_compatible(monkeypatch):
    supervised = validate_execution_configuration(
        "session-9",
        {
            "target_column": "label",
            "task_type": "classification",
            "tuning_enabled": False,
        },
        _classification_frame(),
    )
    assert isinstance(supervised, ExecutionConfiguration)
    legacy_snapshot = EffectiveConfigurationSnapshot.model_validate(
        {
            "execution_id": "execution-1",
            "validated_at": "2026-01-01T00:00:00Z",
            "configuration": supervised.model_dump(mode="json"),
        }
    )
    assert isinstance(legacy_snapshot.configuration, ExecutionConfiguration)
    assert "operation_kind" not in legacy_snapshot.configuration.model_dump()

    _install_future_clustering_spec(monkeypatch)
    targetless = validate_targetless_execution_configuration(
        "session-9",
        _targetless_options(),
        pd.DataFrame({"x": [1, 2]}),
    )
    provenance = ExecutionProvenance.model_validate(
        new_execution_provenance(
            run_id="run-1",
            session_id="session-9",
            origin="standard_manual",
            execution_provider_required=False,
            effective_configuration=targetless,
        )
    )
    assert isinstance(
        provenance.effective_configurations[0].configuration,
        TargetlessExecutionConfiguration,
    )
