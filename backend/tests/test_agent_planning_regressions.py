"""Regressions from the E2E stabilization audit (agent intent planning).

Explicit user negation must never authorize an expensive tool, a
targetless request must never fall back to the stored supervised
target, and ambiguous multi-operation requests must clarify instead
of silently dropping one operation.
"""
from __future__ import annotations

import pytest

from app.agents.pipeline_agent.planning import prepare_request_plan

EXPENSIVE = {
    "train_models", "rerun_pipeline", "run_clustering",
    "run_anomaly_detection", "run_dimensionality_reduction",
    "run_composition", "load_from_kaggle",
}


def _plan(message: str):
    return prepare_request_plan(
        session_id="s", user_message=message, mode="advanced",
        current_target="y",
    )


@pytest.mark.parametrize("message", [
    "I don't want you to train a model",
    "I don't want you to run clustering",
    "Do not under any circumstances train a model",
    "لا أريدك أن تقوم بتدريب نموذج",
    "مش حابب إنك تدرب نموذج",
    "ما بدي إياك تشغل التجميع",
])
def test_explicit_negation_authorizes_no_expensive_tool(message):
    plan = _plan(message)
    assert not (plan.allowed_tools & EXPENSIVE), plan
    assert not plan.requires_expensive_execution


@pytest.mark.parametrize("message", [
    "Analyze the dataset without a target",
    "حلل البيانات بدون هدف",
])
def test_targetless_request_never_uses_stored_target(message):
    plan = _plan(message)
    assert plan.target_column is None
    assert not (plan.allowed_tools & EXPENSIVE)
    assert plan.missing_information


@pytest.mark.parametrize("message", [
    "درب نموذج بدون أي اختيار للميزات",
    "درب نموذج من غير اختيار ميزات",
])
def test_arabic_feature_selection_opt_out_variants(message):
    plan = _plan(message)
    assert plan.feature_selection_opt_out is True
    assert plan.intent == "train_models"


@pytest.mark.parametrize("message", [
    "قلل الأبعاد ثم شغل التجميع",
    "خفّض الأبعاد وبعدها اعمل تجميع",
])
def test_arabic_dr_clustering_composition(message):
    plan = _plan(message)
    assert plan.intent == "plan_composition", plan


def test_command_then_explain_still_executes_command():
    plan = _plan("شغّل التجميع ثم اشرح النتائج")
    assert plan.intent == "run_clustering"


@pytest.mark.parametrize("message,expected", [
    ("target is price and train a model", "price"),
    ("الهدف هو price ودرب نموذج", "price"),
])
def test_target_capture_stops_at_following_clause(message, expected):
    assert _plan(message).target_column == expected


@pytest.mark.parametrize("message", [
    "Run clustering and detect anomalies",
    "Train a model and run clustering",
])
def test_multi_operation_request_clarifies(message):
    plan = _plan(message)
    assert not (plan.allowed_tools & EXPENSIVE), plan
    assert plan.missing_information
