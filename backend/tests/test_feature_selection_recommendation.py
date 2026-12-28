from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from app.agents.pipeline_agent import executor
from app.api.routes import feature_selection as recommendation_route
from app.core.feature_selection import TrainingFeatureSelector
from app.core.preprocessing import IntelligentPreprocessor
from app.schemas.execution_configuration import ExecutionOptions
from app.schemas.feature_selection import (
    AutoFeatureSelectionRequest,
    FeatureSelectionConfig,
    FeatureSelectionRequest,
    ManualFeatureSelectionRequest,
)
from app.schemas.feature_selection_recommendation import (
    FeatureSelectionRecommendationRequest,
    FeatureSelectionRecommendationResponse,
)
from app.services import feature_selection_recommendation as recommendation_service
from app.services import feature_selection_resolution


def make_classification_frame(rows: int = 180, width: int = 40) -> pd.DataFrame:
    indexes = np.arange(rows)
    data = {
        f"feature_{index}": (indexes * (index + 3) + index * 11) % (37 + index % 13)
        for index in range(width)
    }
    data["target"] = (indexes % 9 < 4).astype(int)
    return pd.DataFrame(data)


def make_request(
    *,
    session_id: str | None = None,
    selection_request: dict | None = None,
    options: dict | None = None,
) -> FeatureSelectionRecommendationRequest:
    return FeatureSelectionRecommendationRequest.model_validate(
        {
            "session_id": session_id or str(uuid4()),
            "selection_request": selection_request or {"mode": "auto"},
            "options": options or {"target_column": "target"},
        }
    )


def test_legacy_manual_config_and_new_discriminated_requests_round_trip():
    old_options = ExecutionOptions.model_validate(
        {"feature_selection": {"method": "univariate_test", "top_k": 8}}
    )
    assert old_options.feature_selection == FeatureSelectionConfig(
        method="univariate_test",
        top_k=8,
    )

    adapter = TypeAdapter(FeatureSelectionRequest)
    manual = adapter.validate_python(
        {
            "mode": "manual",
            "config": {"method": "mutual_information", "top_k": 9},
        }
    )
    automatic = adapter.validate_python({"mode": "auto"})
    assert isinstance(manual, ManualFeatureSelectionRequest)
    assert isinstance(automatic, AutoFeatureSelectionRequest)
    dumped_manual = adapter.dump_python(manual, mode="json", exclude_none=True)
    assert dumped_manual == {
        "mode": "manual",
        "config": {"method": "mutual_information", "min_features": 1, "top_k": 9},
    }
    assert adapter.dump_python(automatic, mode="json") == {"mode": "auto"}
    assert adapter.validate_python(dumped_manual) == manual


@pytest.mark.parametrize(
    "payload",
    [
        {"mode": "other"},
        {"mode": "manual"},
        {"mode": "auto", "config": {"method": "variance_filter"}},
    ],
)
def test_discriminated_request_rejects_malformed_or_cross_mode_payloads(payload):
    with pytest.raises(ValidationError):
        TypeAdapter(FeatureSelectionRequest).validate_python(payload)


def test_recommendation_request_rejects_legacy_selector_ambiguity():
    with pytest.raises(ValidationError, match="options.feature_selection"):
        make_request(
            selection_request={
                "mode": "manual",
                "config": {"method": "variance_filter"},
            },
            options={
                "target_column": "target",
                "feature_selection": {"method": "variance_filter"},
            },
        )


def test_auto_recommendation_reuses_training_only_policy_without_fitting(monkeypatch):
    frame = make_classification_frame()
    original = frame.copy(deep=True)
    captured: dict[str, object] = {}
    real_partition = recommendation_service._policy_training_partition
    real_resolver = feature_selection_resolution.resolve_feature_selection

    def capture_partition(*args, **kwargs):
        result = real_partition(*args, **kwargs)
        captured["partition"] = result
        return result

    def capture_resolver(*args, **kwargs):
        captured["resolver_X"] = kwargs["X_train_raw"].copy()
        captured["resolver_y"] = kwargs["y_train"].copy()
        return real_resolver(*args, **kwargs)

    def fail_if_called(*args, **kwargs):
        pytest.fail("A proposal must not fit preprocessing, a selector, or a model.")

    monkeypatch.setattr(
        recommendation_service, "_policy_training_partition", capture_partition
    )
    monkeypatch.setattr(
        feature_selection_resolution, "resolve_feature_selection", capture_resolver
    )
    monkeypatch.setattr(
        feature_selection_resolution, "feature_selection_attempt_plan", fail_if_called
    )
    monkeypatch.setattr(TrainingFeatureSelector, "fit", fail_if_called)
    monkeypatch.setattr(IntelligentPreprocessor, "fit", fail_if_called)

    result = recommendation_service.generate_feature_selection_recommendation(
        make_request(),
        frame,
    )

    expected_X, expected_y, task_type = captured["partition"]
    pd.testing.assert_frame_equal(captured["resolver_X"], expected_X)
    pd.testing.assert_series_equal(captured["resolver_y"], expected_y)
    pd.testing.assert_frame_equal(frame, original)
    assert len(expected_X) < len(frame)
    assert task_type == "classification"
    assert result.policy_version == feature_selection_resolution.POLICY_VERSION
    assert result.policy_rule_id == "R4"
    assert result.proposed_configuration.method == "univariate_test"
    assert result.planned_fallback_chain == [
        "univariate_test",
        "variance_filter",
        "baseline",
    ]
    assert result.proposal_status == "proposal_only"
    assert result.execution_status == "not_executed"
    assert not hasattr(result, "approved")
    assert result.dataset_fingerprint.status == "available"
    assert FeatureSelectionRecommendationResponse.model_validate(
        result.model_dump(mode="json")
    ) == result


def test_recommendation_identity_changes_with_dataset_context_and_policy(monkeypatch):
    frame = make_classification_frame()
    request = make_request()
    first = recommendation_service.generate_feature_selection_recommendation(
        request, frame
    )
    repeated = recommendation_service.generate_feature_selection_recommendation(
        request, frame.copy(deep=True)
    )
    changed_frame = frame.copy(deep=True)
    changed_frame.loc[0, "feature_0"] += 1
    changed_dataset = recommendation_service.generate_feature_selection_recommendation(
        request, changed_frame
    )
    changed_context = recommendation_service.generate_feature_selection_recommendation(
        make_request(
            session_id=request.session_id,
            options={"target_column": "target", "cv_folds": 5},
        ),
        frame,
    )
    assert first.recommendation_id == repeated.recommendation_id
    assert first.recommendation_id != changed_dataset.recommendation_id
    assert first.recommendation_id != changed_context.recommendation_id

    monkeypatch.setattr(
        feature_selection_resolution,
        "POLICY_VERSION",
        feature_selection_resolution.POLICY_VERSION + ".next",
    )
    changed_policy = recommendation_service.generate_feature_selection_recommendation(
        request, frame
    )
    assert changed_policy.recommendation_id != first.recommendation_id
    assert changed_policy.policy_version.endswith(".next")


def test_unsupported_fingerprint_does_not_block_proposal(monkeypatch):
    frame = make_classification_frame()

    def unavailable(_frame):
        raise TypeError("internal fingerprint detail")

    monkeypatch.setattr(
        recommendation_service, "compute_dataset_fingerprint", unavailable
    )
    result = recommendation_service.generate_feature_selection_recommendation(
        make_request(), frame
    )

    assert result.dataset_fingerprint.status == "unavailable"
    assert result.dataset_fingerprint.reason == "fingerprint_error:TypeError"
    assert result.proposed_configuration is not None
    assert result.proposal_status == "proposal_only"


def test_manual_chi_square_proposal_reports_regression_incompatibility():
    indexes = np.arange(180)
    frame = pd.DataFrame(
        {
            "feature_a": indexes % 23,
            "feature_b": (indexes * 3) % 29,
            "target": indexes.astype(float) + np.sin(indexes),
        }
    )
    request = make_request(
        selection_request={
            "mode": "manual",
            "config": {"method": "chi2", "top_k": 2},
        },
        options={"target_column": "target", "task_type": "regression"},
    )

    result = recommendation_service.generate_feature_selection_recommendation(
        request, frame
    )

    assert result.request_mode == "manual"
    assert result.policy_version is None
    assert result.policy_rule_id is None
    assert result.applicability_status == "not_applicable"
    assert result.proposal_status == "proposal_only"
    assert result.execution_status == "not_executed"


def test_advanced_agent_tool_uses_shared_contract_and_never_applies_manual_config(
    monkeypatch,
):
    session_id = str(uuid4())
    run_id = str(uuid4())
    user_id = str(uuid4())
    frame = make_classification_frame()
    fake_run = SimpleNamespace(
        session_id=session_id,
        requested_by=user_id,
        config_json={
            "mode": "advanced",
            "analysis_options": {
                "target_column": "target",
                "feature_selection": {"method": "variance_filter"},
            },
        },
    )
    fake_session = SimpleNamespace(
        user_id=user_id,
        target_column="target",
    )
    monkeypatch.setattr(executor, "get_run", lambda _db, _run_id: fake_run)
    monkeypatch.setattr(executor, "get_session", lambda _db, _session_id: fake_session)
    monkeypatch.setattr(executor, "_load_raw", lambda _db, _session_id: frame)
    monkeypatch.setattr(
        recommendation_service,
        "create_persisted_recommendation",
        lambda _db, **kwargs: recommendation_service.generate_feature_selection_recommendation(
            kwargs["request"], kwargs["frame"], stored_target=kwargs["stored_target"]
        ),
    )

    result = executor._tool_recommend_feature_selection(
        session_id,
        {},
        object(),
        run_id=run_id,
        user_id=user_id,
    )

    assert result["request_mode"] == "auto"
    assert result["proposal_status"] == "proposal_only"
    assert result["execution_status"] == "not_executed"
    assert result["lifecycle_status"] == "pending"
    assert result["recommendation_id"]
    assert result["proposed_configuration"]["method"] == "univariate_test"


def test_agent_recommendation_tool_refuses_simple_mode(monkeypatch):
    session_id = str(uuid4())
    user_id = str(uuid4())
    monkeypatch.setattr(
        executor,
        "get_run",
        lambda _db, _run_id: SimpleNamespace(
            session_id=session_id,
            requested_by=user_id,
            config_json={"mode": "simple", "analysis_options": {}},
        ),
    )
    monkeypatch.setattr(
        executor,
        "get_session",
        lambda _db, _session_id: SimpleNamespace(
            user_id=user_id, target_column="target"
        ),
    )

    with pytest.raises(PermissionError, match="Advanced Mode"):
        executor._tool_recommend_feature_selection(
            session_id,
            {},
            object(),
            run_id=str(uuid4()),
            user_id=user_id,
        )


def test_recommendation_request_requires_discriminated_selection_request():
    with pytest.raises(ValidationError):
        FeatureSelectionRecommendationRequest.model_validate(
            {"session_id": str(uuid4())}
        )


def test_recommendation_endpoint_checks_owner_before_loading_dataset(monkeypatch):
    session_id = str(uuid4())
    monkeypatch.setattr(
        recommendation_route.crud,
        "get_session",
        lambda _db, _session_id: SimpleNamespace(
            user_id=str(uuid4()), archived_at=None
        ),
    )

    def should_not_load(*args, **kwargs):
        pytest.fail("The endpoint must check ownership before dataset access.")

    monkeypatch.setattr(recommendation_route, "load_dataset", should_not_load)
    with pytest.raises(HTTPException) as error:
        recommendation_route.recommend_feature_selection(
            make_request(session_id=session_id),
            object(),
            SimpleNamespace(id=str(uuid4())),
        )
    assert error.value.status_code == 404


def test_recommendation_endpoint_returns_proposal_without_creating_run(monkeypatch):
    session_id = str(uuid4())
    user_id = str(uuid4())
    frame = make_classification_frame()
    monkeypatch.setattr(
        recommendation_route.crud,
        "get_session",
        lambda _db, _session_id: SimpleNamespace(
            user_id=user_id,
            archived_at=None,
            target_column="target",
            id=session_id,
        ),
    )
    monkeypatch.setattr(
        recommendation_route, "load_dataset", lambda _db, _session_id: frame
    )
    monkeypatch.setattr(
        recommendation_route,
        "create_persisted_recommendation",
        lambda _db, **kwargs: recommendation_service.generate_feature_selection_recommendation(
            kwargs["request"], kwargs["frame"], stored_target=kwargs["stored_target"]
        ),
    )

    response = recommendation_route.recommend_feature_selection(
        make_request(session_id=session_id),
        object(),
        SimpleNamespace(id=user_id),
    )

    assert response.proposal_status == "proposal_only"
    assert response.execution_status == "not_executed"
    assert response.request_mode == "auto"
    assert response.lifecycle_status == "pending"
