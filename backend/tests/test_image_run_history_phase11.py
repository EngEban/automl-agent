"""Phase 11: run-history metadata exposes image runs to the frontend."""
from app.services.run_history import _TASK_TYPES, _operation_metadata


def test_image_run_metadata():
    metadata = _operation_metadata(
        {
            "execution_kind": "image_classification",
            "image": {"architecture": "resnet18"},
        },
        None,
    )
    assert metadata == {
        "operation_kind": "image_classification",
        "task_type": "image_classification",
        "estimator_id": "resnet18",
    }
    assert "image_classification" in _TASK_TYPES


def test_tabular_metadata_unchanged():
    assert _operation_metadata(
        {"execution_kind": "agent"}, "classification"
    )["operation_kind"] == "agent"
    assert _operation_metadata({}, None)["task_type"] is None
