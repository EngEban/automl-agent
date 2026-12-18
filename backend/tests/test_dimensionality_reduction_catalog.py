"""Catalog contracts for Phase 4.4-A dimensionality reduction estimators."""
from __future__ import annotations

from importlib import import_module
from unittest.mock import Mock

import pytest

from app.core import model_catalog


EXPECTED_DIMENSIONALITY_REDUCTION_IDS = {
    "dimensionality_reduction.pca",
    "dimensionality_reduction.incremental_pca",
    "dimensionality_reduction.truncated_svd",
    "dimensionality_reduction.kernel_pca",
    "dimensionality_reduction.nmf",
    "dimensionality_reduction.fast_ica",
}


def test_six_reducers_are_registered_under_their_stable_task_ids():
    entries = model_catalog.list_estimators("dimensionality_reduction")

    assert {entry.id for entry in entries} == EXPECTED_DIMENSIONALITY_REDUCTION_IDS
    assert all(entry.task_type == "dimensionality_reduction" for entry in entries)
    assert all(entry.requires_target is False for entry in entries)
    assert all(entry.dimensionality_reduction is not None for entry in entries)
    assert all(entry.optional_dependency is None for entry in entries)
    assert "umap" not in {entry.legacy_name.casefold() for entry in entries}


def test_catalog_listing_and_api_projection_do_not_construct_estimators(monkeypatch):
    from app.services.model_catalog import list_model_catalog

    import_spy = Mock(wraps=import_module)
    monkeypatch.setattr(model_catalog, "import_module", import_spy)

    assert len(model_catalog.list_estimators("dimensionality_reduction")) == 6
    api_entries = list_model_catalog("dimensionality_reduction")
    assert len(api_entries) == 6
    import_spy.assert_not_called()

    selected = model_catalog.get_estimator_spec("dimensionality_reduction.pca")
    assert type(selected.factory()).__name__ == "PCA"
    import_spy.assert_called_once_with("sklearn.decomposition")


@pytest.mark.parametrize("estimator_id", sorted(EXPECTED_DIMENSIONALITY_REDUCTION_IDS))
def test_parameter_schemas_match_public_factory_parameters(estimator_id):
    spec = model_catalog.get_estimator_spec(estimator_id)
    schema_names = {schema.name for schema in spec.parameter_schemas}
    factory_parameters = set(spec.factory().get_params(deep=False))

    assert schema_names
    assert schema_names <= factory_parameters
    assert schema_names == set(dict(spec.default_parameters))
    assert set(dict(spec.default_parameters)) <= factory_parameters


@pytest.mark.parametrize(
    ("estimator_id", "parameters", "message"),
    [
        ("dimensionality_reduction.pca", {"n_components": 0}, "at least 1"),
        ("dimensionality_reduction.pca", {"svd_solver": "invalid"}, "one of"),
        ("dimensionality_reduction.incremental_pca", {"random_state": 7}, "Unsupported estimator parameter"),
        ("dimensionality_reduction.incremental_pca", {"n_components": 4, "batch_size": 3}, "batch_size"),
        ("dimensionality_reduction.truncated_svd", {"n_iter": 0}, "at least 1"),
        ("dimensionality_reduction.kernel_pca", {"n_jobs": -1}, "Unsupported estimator parameter"),
        (
            "dimensionality_reduction.nmf",
            {"solver": "cd", "beta_loss": "kullback-leibler"},
            "require solver='mu'",
        ),
        ("dimensionality_reduction.fast_ica", {"max_iter": 0}, "at least 1"),
    ],
)
def test_parameter_validation_rejects_invalid_or_unsupported_values(
    estimator_id, parameters, message
):
    spec = model_catalog.get_estimator_spec(estimator_id)

    with pytest.raises(ValueError, match=message):
        model_catalog.validate_estimator_parameters(spec, parameters)


def test_operation_capabilities_and_estimator_specific_semantics():
    by_id = {
        entry.id: entry
        for entry in model_catalog.list_estimators("dimensionality_reduction")
    }
    for entry in by_id.values():
        contract = entry.dimensionality_reduction
        assert contract is not None
        assert contract.supports_fit_transform is True
        assert contract.supports_transform is True
        assert contract.supports_inverse_transform is True
        assert "fit_transform" in entry.supported_methods
        assert "transform" in entry.supported_methods
        assert "transform" in model_catalog.operation_capabilities(entry)["new_row_operations"]
        assert contract.output_representation == "dense"
        assert contract.output_size_estimate == "rows_times_components"

    pca = by_id["dimensionality_reduction.pca"].dimensionality_reduction
    incremental = by_id["dimensionality_reduction.incremental_pca"].dimensionality_reduction
    svd = by_id["dimensionality_reduction.truncated_svd"].dimensionality_reduction
    kernel = by_id["dimensionality_reduction.kernel_pca"].dimensionality_reduction
    nmf = by_id["dimensionality_reduction.nmf"].dimensionality_reduction
    ica = by_id["dimensionality_reduction.fast_ica"].dimensionality_reduction

    assert pca.supports_inverse_transform and pca.supports_explained_variance
    assert incremental.supports_partial_fit and incremental.supports_explained_variance
    assert incremental.supports_random_state is False
    assert svd.supports_explained_variance
    assert svd.explained_variance_semantics == "variance_of_uncentered_input_projection"
    assert svd.component_metadata_type == "right_singular_vectors"
    assert kernel.supports_explained_variance is False
    assert kernel.inverse_transform_requires == ("fit_inverse_transform=True",)
    assert nmf.supports_explained_variance is False
    assert nmf.supports_reconstruction_error is True
    assert ica.supports_explained_variance is False
    assert ica.component_metadata_type == "ica_mixing_and_unmixing"


def test_kernel_pca_inverse_transform_is_only_available_when_configured():
    spec = model_catalog.get_estimator_spec("dimensionality_reduction.kernel_pca")

    assert "inverse_transform" not in model_catalog.supported_methods_for(spec)
    assert "inverse_transform" in model_catalog.supported_methods_for(
        spec, {"fit_inverse_transform": True}
    )
    assert "inverse_transform" not in model_catalog.operation_capabilities(spec)["new_row_operations"]
    assert "inverse_transform" in model_catalog.operation_capabilities(
        spec, {"fit_inverse_transform": True}
    )["new_row_operations"]


def test_pca_sparse_solver_and_component_constraints_are_explicit():
    valid = model_catalog.validate_dimensionality_reduction_input(
        "dimensionality_reduction.pca",
        n_samples=12,
        n_features=5,
        input_format="sparse",
        parameters={"n_components": 2, "svd_solver": "arpack"},
    )
    assert valid.id == "dimensionality_reduction.pca"

    for solver in ("full", "randomized", "auto"):
        with pytest.raises(ValueError, match="PCA sparse input requires"):
            model_catalog.validate_dimensionality_reduction_input(
                "dimensionality_reduction.pca",
                n_samples=12,
                n_features=5,
                input_format="sparse",
                parameters={"n_components": 2, "svd_solver": solver},
            )

    with pytest.raises(ValueError, match="requires n_components <"):
        model_catalog.validate_dimensionality_reduction_input(
            "dimensionality_reduction.pca",
            n_samples=2,
            n_features=2,
            input_format="dense",
            parameters={"n_components": 2, "svd_solver": "arpack"},
        )


def test_incremental_pca_exposes_batch_memory_and_rejects_sparse_random_state():
    spec = model_catalog.get_estimator_spec("dimensionality_reduction.incremental_pca")
    assert spec.supports_sparse_input is True
    assert "random_state" not in {schema.name for schema in spec.parameter_schemas}
    assert spec.dimensionality_reduction.resource_profile == "incremental_dense_batches"
    assert any("dense batches" in note for note in spec.dimensionality_reduction.sparse_input_restrictions)

    with pytest.raises(ValueError, match="batch_size"):
        model_catalog.validate_dimensionality_reduction_input(
            spec.id,
            n_samples=20,
            n_features=5,
            input_format="sparse",
            parameters={"n_components": 4, "batch_size": 3},
        )


def test_truncated_svd_accepts_sparse_and_keeps_uncentered_variance_semantics():
    spec = model_catalog.validate_dimensionality_reduction_input(
        "dimensionality_reduction.truncated_svd",
        n_samples=12,
        n_features=5,
        input_format="sparse",
        parameters={"n_components": 2},
    )
    assert spec.dimensionality_reduction.explained_variance_semantics == "variance_of_uncentered_input_projection"
    assert "not centered" in " ".join(spec.dimensionality_reduction.resource_notes)


def test_nmf_requires_nonnegative_input_and_rejects_incompatible_beta_loss():
    with pytest.raises(ValueError, match="nonnegative"):
        model_catalog.validate_dimensionality_reduction_input(
            "dimensionality_reduction.nmf",
            n_samples=10,
            n_features=4,
            input_format="dense",
            contains_negative_values=True,
        )

    model_catalog.validate_estimator_parameters(
        model_catalog.get_estimator_spec("dimensionality_reduction.nmf"),
        {"solver": "mu", "beta_loss": "kullback-leibler"},
    )


def test_fastica_is_dense_only_and_does_not_claim_safe_densification():
    spec = model_catalog.get_estimator_spec("dimensionality_reduction.fast_ica")
    assert spec.supports_dense_input is True
    assert spec.supports_sparse_input is False
    assert any("Do not densify" in note for note in spec.dimensionality_reduction.sparse_input_restrictions)

    with pytest.raises(ValueError, match="does not support sparse input"):
        model_catalog.validate_dimensionality_reduction_input(
            spec.id,
            n_samples=10,
            n_features=4,
            input_format="sparse",
        )


def test_catalog_api_projects_dr_contract_without_mapping_to_anomaly_fields():
    from app.services.model_catalog import list_model_catalog

    entries = {entry.id: entry for entry in list_model_catalog("dimensionality_reduction")}
    assert set(entries) == EXPECTED_DIMENSIONALITY_REDUCTION_IDS
    assert entries["dimensionality_reduction.kernel_pca"].dimensionality_reduction.inverse_transform_requires == [
        "fit_inverse_transform=True"
    ]
    assert entries["dimensionality_reduction.nmf"].requires_nonnegative_input is True
    assert entries["dimensionality_reduction.nmf"].raw_score_methods == []
    assert entries["dimensionality_reduction.nmf"].raw_score_direction is None

    regression_entry = list_model_catalog("regression")[0]
    assert regression_entry.dimensionality_reduction is None

