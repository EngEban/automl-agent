"""Adversarial-audit Mediums, ML batch: ML-M1..ML-M5 regressions."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.agents.pipeline_agent import agent as agent_module
from app.agents.pipeline_agent.llm import estimate_token_count, extract_usage
from app.agents.pipeline_agent.memory import _scrub_paths, format_tool_result
from app.config.settings import settings
from app.core import trainer
from app.core.preprocessing import prepare_xy_for_training
from app.services.image_evaluation import evaluate_predictions


# ---------------------------------------------------------------- ML-M1
def _conflicting_frame(n_groups=40):
    rows = []
    for group in range(n_groups):
        # Identical features, conflicting labels, repeated.
        rows.append({"a": group % 5, "b": group, "target": group % 2})
        rows.append({"a": group % 5, "b": group, "target": 1 - group % 2})
        rows.append({"a": group % 5, "b": group, "target": group % 2})
    return pd.DataFrame(rows)


def test_ml_m1_identical_features_never_straddle_holdout():
    frame = _conflicting_frame()
    X, y, operations = prepare_xy_for_training(frame, "target")
    # Conflicting-label rows retained (not first-label deduped);
    # only the exact-duplicate third row per group is removed.
    assert len(X) == 80
    record = next(
        op for op in operations if op["type"] == "duplicate_feature_groups"
    )
    assert record["conflicting_label_groups"] == 40

    X_train, X_test, y_train, y_test = trainer.split_training_data(
        X, y, "classification"
    )
    train_keys = set(map(tuple, X_train.to_numpy().tolist()))
    test_keys = set(map(tuple, X_test.to_numpy().tolist()))
    assert train_keys.isdisjoint(test_keys)
    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}


def test_ml_m1_identical_features_never_straddle_auto_split_or_cv():
    frame = _conflicting_frame(60)
    X, y, _ = prepare_xy_for_training(frame, "target")
    X_train, X_test, _y_train, _y_test, task_type = (
        trainer.split_training_data_after_inference(X, y)
    )
    assert task_type == "classification"
    train_keys = set(map(tuple, X_train.to_numpy().tolist()))
    test_keys = set(map(tuple, X_test.to_numpy().tolist()))
    assert train_keys.isdisjoint(test_keys)

    groups = trainer._feature_group_ids(X_train)
    assert groups is not None  # duplicates survive into training
    splitter = trainer.StratifiedGroupKFold(
        n_splits=3, shuffle=True, random_state=1
    )
    for fold_train, fold_val in splitter.split(X_train, _y_train, groups):
        assert set(groups[fold_train]).isdisjoint(set(groups[fold_val]))


def test_ml_m1_unique_features_keep_ordinary_split():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    y = pd.Series([0, 1] * 50, name="target")
    assert trainer._feature_group_ids(X) is None
    X_train, X_test, y_train, y_test = trainer.split_training_data(
        X, y, "classification"
    )
    assert len(X_test) == 20
    assert y_test.value_counts().tolist() == [10, 10]


# ---------------------------------------------------------------- ML-M2
def test_ml_m2_exact_copies_dropped_relabelled_copy_warned():
    frame = pd.DataFrame({
        "signal": np.linspace(0, 1, 20),
        "copy": [0, 1] * 10,
        "renamed": ["no", "yes"] * 10,
        "scaled": [5.0, 15.0] * 10,
        "target": [0, 1] * 10,
    })
    X, _y, operations = prepare_xy_for_training(frame, "target")
    # Exact copy dropped; affine copy + bijective relabelling
    # retained with a warning (could be legitimate perfect
    # predictors — indistinguishable from copies by values alone).
    assert list(X.columns) == ["signal", "renamed", "scaled"]
    record = next(
        op for op in operations
        if op["type"] == "drop_target_leakage_columns"
    )
    assert {item["column"] for item in record["columns"]} == {"copy"}
    assert "leak" in record["warning"]
    warning = next(
        op for op in operations if op["type"] == "target_leakage_warning"
    )
    assert {item["column"] for item in warning["columns"]} == {"renamed", "scaled"}


def test_ml_m2_strong_but_imperfect_predictor_is_kept():
    rng = np.random.default_rng(3)
    target = np.array([0, 1] * 50)
    frame = pd.DataFrame({
        "signal": target + rng.normal(0, 0.3, 100),
        "target": target,
    })
    X, _y, operations = prepare_xy_for_training(frame, "target")
    assert list(X.columns) == ["signal"]
    assert not any(
        op["type"] == "drop_target_leakage_columns" for op in operations
    )


def test_ml_m2_all_features_copied_target_is_an_error():
    frame = pd.DataFrame({"copy": [0, 1, 0, 1], "target": [0, 1, 0, 1]})
    with pytest.raises(ValueError, match="deterministic copy"):
        prepare_xy_for_training(frame, "target")


# ---------------------------------------------------------------- ML-M3
def test_ml_m3_binary_and_multiclass_brier_parity_tabular_vs_image():
    y = [0, 0, 1, 1, 0, 1]
    probs = [[0.9, 0.1], [0.4, 0.6], [0.3, 0.7],
             [0.1, 0.9], [0.8, 0.2], [0.45, 0.55]]
    tabular = trainer._calculate_metrics(
        y, [int(p[1] >= 0.5) for p in probs], "classification",
        probabilities=probs, classes=[0, 1],
    )
    image = evaluate_predictions(y, probs, class_names=["neg", "pos"])
    assert image.brier_score == pytest.approx(tabular["Brier_Score"])

    y3 = [0, 1, 2, 2, 1, 0]
    probs3 = [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6],
              [0.2, 0.2, 0.6], [0.3, 0.5, 0.2], [0.6, 0.3, 0.1]]
    tabular3 = trainer._calculate_metrics(
        y3, [int(np.argmax(p)) for p in probs3], "classification",
        probabilities=probs3, classes=[0, 1, 2],
    )
    image3 = evaluate_predictions(
        y3, probs3, class_names=["a", "b", "c"]
    )
    assert image3.brier_score == pytest.approx(tabular3["Brier_Score"])


# ---------------------------------------------------------------- ML-M4
def test_ml_m4_provider_total_never_below_prompt_plus_completion():
    usage = extract_usage(SimpleNamespace(usage=SimpleNamespace(
        prompt_tokens=100, completion_tokens=50, total_tokens=10,
    )))
    assert usage["total_tokens"] == 150


def test_ml_m4_estimate_counts_tools_and_arabic_densely():
    arabic = "هذا نص عربي طويل للاختبار" * 10
    ascii_text = "a" * len(arabic)
    assert estimate_token_count(arabic) > estimate_token_count(ascii_text) * 2
    tools = [{"type": "function", "function": {
        "name": "inspect_dataset", "description": "x" * 400,
        "parameters": {"type": "object", "properties": {}},
    }}]
    assert estimate_token_count([], tools) > estimate_token_count([]) + 50


def test_ml_m4_agent_caps_completion_and_refuses_over_budget_prompt(
    monkeypatch,
):
    monkeypatch.setattr(settings, "AGENT_TURN_TOKEN_BUDGET", 3000)
    seen = {}

    async def fake_chat(*, messages, tools, provider=None, max_tokens=None):
        seen["max_tokens"] = max_tokens
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="done", tool_calls=None))],
            usage=SimpleNamespace(
                prompt_tokens=100, completion_tokens=10, total_tokens=110),
        )

    with (
        patch.object(agent_module, "chat", side_effect=fake_chat),
        patch.object(agent_module, "create_message",
                     side_effect=lambda db, **kw: SimpleNamespace(**kw)),
        patch.object(agent_module, "load_history", return_value=[]),
        patch.object(agent_module, "get_tool_schemas", return_value=[]),
        patch.object(agent_module, "SessionLocal",
                     type("S", (), {"close": lambda self: None})),
        patch.object(agent_module, "is_cancellation_requested",
                     return_value=False),
    ):
        result = asyncio.run(agent_module.run_agent(
            session_id="session-1",
            user_message="Inspect the dataset.",
            db=object(),
        ))
    # Completion capped to budget minus estimated prompt (>0, <3000).
    assert seen["max_tokens"] is not None
    assert 0 < seen["max_tokens"] < 3000
    assert result["token_usage"]["used"] == 110

    # A budget below the estimated prompt refuses the call entirely.
    monkeypatch.setattr(settings, "AGENT_TURN_TOKEN_BUDGET", 100)
    seen.clear()
    with (
        patch.object(agent_module, "chat", side_effect=fake_chat),
        patch.object(agent_module, "create_message",
                     side_effect=lambda db, **kw: SimpleNamespace(**kw)),
        patch.object(agent_module, "load_history", return_value=[]),
        patch.object(agent_module, "get_tool_schemas", return_value=[]),
        patch.object(agent_module, "SessionLocal",
                     type("S", (), {"close": lambda self: None})),
        patch.object(agent_module, "is_cancellation_requested",
                     return_value=False),
    ):
        result = asyncio.run(agent_module.run_agent(
            session_id="session-1",
            user_message="Inspect the dataset.",
            db=object(),
        ))
    assert "max_tokens" not in seen  # chat never called
    assert result["status"] in {"incomplete", "partial_success"}
    assert "budget" in result["content"].lower()


def test_ml_m4_generation_parameters_apply_max_tokens_cap():
    from app.services.provider_runtime import (
        RuntimeProvider, _generation_parameters,
    )

    provider = RuntimeProvider(
        user_id="u", agent_role="pipeline_agent", provider_id="openai",
        model_identifier="gpt-test", model="openai/gpt-test",
        endpoint_url=None, configuration={}, capabilities={},
        unknown_required_capabilities=(),
    )
    params = _generation_parameters(
        provider, role="pipeline_agent", timeout=10, max_tokens=123,
    )
    assert params["max_tokens"] == 123
    # Cap only lowers: a larger cap keeps the configured default.
    params = _generation_parameters(
        provider, role="pipeline_agent", timeout=10, max_tokens=10**9,
    )
    assert params["max_tokens"] == settings.LLM_MAX_TOKENS


# ---------------------------------------------------------------- ML-M5
@pytest.mark.parametrize("leaked", [
    "saved to C:/melyron/storage/cleaned.csv ok",
    r"saved to storage\sessions\abc\cleaned.csv ok",
    r"sessions\cleaned.csv",
    r"..\private\data.csv",
    "$HOME/private/data.csv",
    "under $HOME/private/data.csv ok",
    "under ${HOME}/private/data.csv ok",
    r"%USERPROFILE%\private\data.csv",
    "saved to storage/sessions/abc/cleaned.csv for later",
    "saved to ./storage/cleaned.csv for later",
    "saved to ../private/data.csv for later",
    "saved to some/dir/cleaned.csv for later",
    "~deploy/private/data.csv",
])
def test_ml_m5_path_bypasses_are_scrubbed(leaked):
    scrubbed = _scrub_paths(leaked)
    for fragment in (
        "C:/", "storage", "sessions", "private", "$HOME", "${HOME}",
        "%USERPROFILE%", "cleaned.csv", "data.csv", "~deploy",
    ):
        assert fragment not in scrubbed, (leaked, scrubbed)


def test_ml_m5_legitimate_text_survives():
    text = (
        "see https://example.com/a/b.csv on 2026/12/29, ratio 1/2/3, "
        "accuracy 95% and/or recall improved"
    )
    assert _scrub_paths(text) == text
    formatted = format_tool_result("inspect_dataset", {
        "note": "wrote C:/srv/storage/x.csv and $HOME/y.csv",
        "best_model": "RandomForest",
    })
    assert "C:/" not in formatted and "$HOME" not in formatted
    assert "RandomForest" in formatted
