"""Batch M3 (ML/agent mediums) regression tests: ML-6..ML-15."""
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.tree import DecisionTreeClassifier

from app.agents.pipeline_agent import agent as agent_module
from app.config.settings import settings
from app.core import trainer
from app.core.preprocessing import build_preprocessor
from app.schemas.image_classification import (
    ImageAugmentationConfig,
    ImageDatasetMeta,
    ImagePreprocessingConfig,
    ImageSplitConfig,
    ImageTrainingConfig,
)
from app.services import core_execution_service
from app.services.image_agent_service import recommend_image_config
from app.services.image_preprocessing import (
    ManifestImage,
    augmentation_label_safety,
    build_train_transform,
    preprocessing_provenance,
    split_images,
)
from app.services.image_training import (
    EarlyStopper,
    macro_f1_score,
    train_drop_last,
)


def _quiet(monkeypatch):
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_, **_kw: "cm")
    monkeypatch.setattr(trainer, "_plot_regression_eval", lambda *_, **_kw: ("a", "b"))
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_, **_kw: "imp")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_, **_kw: "cmp")
    monkeypatch.setattr(
        trainer, "permutation_importance",
        lambda _m, X, *_a, **_k: SimpleNamespace(
            importances_mean=np.zeros(X.shape[1])),
    )


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


# ---------------------------------------------------------------- ML-6
def test_ml6_default_metric_is_macro_f1_only_when_imbalanced_and_unset():
    imbalanced = pd.Series([0] * 900 + [1] * 100)
    balanced = pd.Series([0] * 50 + [1] * 50)
    assert trainer._validated_cv_scoring(
        "classification", None, imbalanced) == "F1_Macro"
    assert trainer._validated_cv_scoring(
        "classification", None, balanced) == "F1_Weighted"
    # An explicit user choice always wins.
    assert trainer._validated_cv_scoring(
        "classification", "F1_Weighted", imbalanced) == "F1_Weighted"
    assert trainer._validated_cv_scoring("regression", None, None) == "R2"


def test_ml6_imbalanced_winner_differs_from_weighted_winner(monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "signal": np.concatenate(
            [rng.normal(0, 1, 900), rng.normal(1.4, 0.6, 100)]),
        "noise": rng.normal(size=1000),
    })
    y = pd.Series([0] * 900 + [1] * 100, name="target")
    monkeypatch.setattr(
        trainer, "get_candidate_models",
        lambda *_a, **_k: [
            ("MajorityDummy", DummyClassifier(strategy="most_frequent")),
            ("BalancedTree", DecisionTreeClassifier(
                class_weight="balanced", max_depth=2, random_state=42)),
        ],
    )
    _quiet(monkeypatch)
    result = trainer.train_and_evaluate(
        X, y, build_preprocessor(X)[0], "classification",
        cv_folds=3, tuning_enabled=False,
    )
    by_weighted = max(result["results"], key=lambda r: r["F1_Weighted"])
    by_macro = max(result["results"], key=lambda r: r["F1_Macro"])
    assert by_weighted["model"] != by_macro["model"]  # fixture sanity
    assert result["selection_metric"] == "F1_Macro"
    assert result["best_model_name"] == by_macro["model"]
    disclosure = result["selection_metric_disclosure"]
    assert disclosure["source"] == "default_imbalanced_macro_f1"
    assert disclosure["imbalance_ratio"] >= 3
    assert "macro" in disclosure["note"].lower()


# ---------------------------------------------------------------- ML-7
def test_ml7_binary_calibration_metrics_match_sklearn_references():
    y = [0, 0, 1, 1, 0, 1]
    probs = [[0.9, 0.1], [0.4, 0.6], [0.3, 0.7],
             [0.1, 0.9], [0.8, 0.2], [0.45, 0.55]]
    pred = [int(p[1] >= 0.5) for p in probs]
    metrics = trainer._calculate_metrics(
        y, pred, "classification", probabilities=probs, classes=[0, 1])
    assert metrics["Brier_Score"] == pytest.approx(
        brier_score_loss(y, [p[1] for p in probs]))
    assert metrics["Log_Loss"] == pytest.approx(
        log_loss(y, probs, labels=[0, 1]))
    # ECE: 10 equal-width confidence bins, |accuracy - confidence| weighted.
    bins: dict[int, list[tuple[float, int]]] = {}
    for truth, p in zip(y, probs, strict=True):
        conf = max(p)
        bins.setdefault(min(9, int(conf * 10)), []).append(
            (conf, int(int(p[1] >= 0.5) == truth)))
    ece = sum(len(rows) / len(y) * abs(
        sum(r[1] for r in rows) / len(rows)
        - sum(r[0] for r in rows) / len(rows)) for rows in bins.values())
    assert metrics["Expected_Calibration_Error"] == pytest.approx(ece)
    macro_pr = np.mean([
        average_precision_score([int(t == c) for t in y],
                                [p[c] for p in probs])
        for c in (0, 1)
    ])
    assert metrics["PR_AUC_Macro"] == pytest.approx(macro_pr)
    assert metrics["PR_AUC"] == pytest.approx(
        average_precision_score(y, [p[1] for p in probs]))


def test_ml7_multiclass_and_missing_class_are_safe():
    y = [0, 1, 2, 2, 1, 0]
    probs = [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6],
             [0.2, 0.2, 0.6], [0.3, 0.5, 0.2], [0.6, 0.3, 0.1]]
    pred = [int(np.argmax(p)) for p in probs]
    metrics = trainer._calculate_metrics(
        y, pred, "classification", probabilities=probs, classes=[0, 1, 2])
    assert metrics["Log_Loss"] == pytest.approx(
        log_loss(y, probs, labels=[0, 1, 2]))
    one_hot = np.eye(3)[y]
    assert metrics["Brier_Score"] == pytest.approx(
        float(np.mean(np.sum((np.asarray(probs) - one_hot) ** 2, axis=1))))
    assert metrics["PR_AUC"] == pytest.approx(metrics["PR_AUC_Macro"])
    assert 0.0 <= metrics["Expected_Calibration_Error"] <= 1.0

    # Holdout missing a training class: calibration still defined.
    metrics2 = trainer._calculate_metrics(
        [0, 0, 1], [0, 1, 1], "classification",
        probabilities=[[0.8, 0.1, 0.1], [0.3, 0.6, 0.1], [0.2, 0.7, 0.1]],
        classes=[0, 1, 2])
    assert "Brier_Score" in metrics2 and "Log_Loss" in metrics2
    notes = trainer._probability_metric_notes(
        [0, 0, 1], [[0.8, 0.1, 0.1]] * 3, [0, 1, 2])
    assert "PR_AUC" not in notes["unavailable"]
    assert notes["threshold_tuning"]["performed"] is False

    plain = trainer._calculate_metrics(y, pred, "classification")
    for key in ("Brier_Score", "Log_Loss", "Expected_Calibration_Error",
                "PR_AUC_Macro"):
        assert key not in plain
    absent = trainer._probability_metric_notes(y, None, None)
    assert "Brier_Score" in absent["unavailable"]


# ---------------------------------------------------------------- ML-8
def test_ml8_selector_hurts_dataset_retains_baseline(monkeypatch):
    _quiet(monkeypatch)
    rng = np.random.default_rng(7)
    values = rng.normal(size=(300, 30))
    X = pd.DataFrame(values, columns=[f"f{i}" for i in range(30)])
    # Signal is spread over 20 features; keeping only 2 must hurt.
    y = pd.Series((values[:, :20].sum(axis=1) > 0).astype(int),
                  name="target")
    attempts: list[dict] = []
    training, _totals = core_execution_service._run_selector_attempt_plan(
        [
            {"method": "univariate_test",
             "configuration": {"method": "univariate_test", "top_k": 2},
             "policy_selected": True},
            {"method": "baseline", "configuration": None,
             "policy_selected": False},
        ],
        X=X, y=y, preprocessor=build_preprocessor(X)[0],
        task_type="classification", target_is_categorical=False,
        target_name="target", cancel_callback=None,
        relay_progress=lambda *_a: None, run_id=None,
        trainer_options={
            "model_selection": ["LogisticRegression"],
            "cv_folds": 2, "tuning_enabled": False,
        },
        training_function=None, attempts=attempts,
        log_label="test", compare_with_baseline=True,
    )
    comparison = training["feature_selection_baseline_comparison"]
    assert comparison["baseline_cv_score"] > comparison["selector_cv_score"]
    assert comparison["selected"] == "baseline"
    assert comparison["same_cv_folds"] is True
    assert training["feature_selection"] == {"enabled": False}
    by_method = {a["method"]: a for a in attempts}
    assert by_method["baseline"]["final_effective_method"] is True
    assert by_method["univariate_test"]["final_effective_method"] is False
    assert by_method["baseline"]["cv_score"] == pytest.approx(
        comparison["baseline_cv_score"])
    assert by_method["univariate_test"]["cv_score"] == pytest.approx(
        comparison["selector_cv_score"])


def test_ml8_selector_kept_when_it_beats_baseline():
    def fake_trainer(X, y, preprocessor, task_type, **options):
        selected = "feature_selection_config" in options
        return {
            "feature_selection": (
                {"enabled": True, "method": "univariate_test"}
                if selected else {"enabled": False}),
            "cv_selection_score": 0.9 if selected else 0.7,
            "selection_metric": "F1_Macro",
            "training_controls": {"cv_folds": 3},
        }

    attempts: list[dict] = []
    training, _ = core_execution_service._run_selector_attempt_plan(
        [
            {"method": "univariate_test",
             "configuration": {"method": "univariate_test", "top_k": 2},
             "policy_selected": True},
            {"method": "baseline", "configuration": None,
             "policy_selected": False},
        ],
        X=pd.DataFrame({"a": [1, 2]}), y=pd.Series([0, 1]),
        preprocessor=object(), task_type="classification",
        target_is_categorical=False, target_name="target",
        cancel_callback=None, relay_progress=lambda *_a: None,
        run_id=None, trainer_options={}, training_function=fake_trainer,
        attempts=attempts, log_label="test", compare_with_baseline=True,
    )
    assert training["feature_selection"]["enabled"] is True
    assert training["feature_selection_baseline_comparison"][
        "selected"] == "selector"
    assert {a["method"]: a["final_effective_method"]
            for a in attempts} == {"univariate_test": True,
                                  "baseline": False}


# ---------------------------------------------------------------- ML-9
def test_ml9_summary_comes_from_production_refit(monkeypatch):
    rng = np.random.default_rng(3)
    n = 200
    y = pd.Series([0, 1] * (n // 2), name="target")
    X = pd.DataFrame({
        "feature_a": rng.normal(size=n),
        "feature_b": rng.normal(size=n),
        "noise": rng.normal(size=n),
    })
    # Replicate the trainer holdout so relevance can flip between the
    # evaluation partition (feature_a) and the full data (feature_b).
    X_train, X_test, _y_train, _y_test = trainer._split_data(
        X, y, "classification")
    sign = np.where(y.to_numpy() == 1, 1.0, -1.0)
    a = rng.normal(scale=0.1, size=n)
    b = rng.normal(scale=0.1, size=n)
    a[X_train.index] += 2.0 * sign[X_train.index]
    a[X_test.index] -= 6.0 * sign[X_test.index]
    b[X_test.index] += 6.0 * sign[X_test.index]
    X["feature_a"], X["feature_b"] = a, b

    monkeypatch.setattr(
        trainer, "get_candidate_models",
        lambda *_a, **_k: [("DecisionTree",
                            DecisionTreeClassifier(random_state=42))],
    )
    _quiet(monkeypatch)
    result = trainer.train_and_evaluate(
        X, y, build_preprocessor(X)[0], "classification",
        feature_selection_config={"method": "univariate_test", "top_k": 1},
        cv_folds=2, tuning_enabled=False,
    )
    summary = result["feature_selection"]
    assert summary["summary_scope"] == "production_refit"
    assert summary["fit_partition"] == "all_rows_after_evaluation"
    assert summary["fit_rows"] == n
    assert any("feature_b" in name
               for name in summary["selected_feature_names"])
    evaluation_summary = summary["evaluation_summary"]
    assert evaluation_summary["summary_scope"] == "evaluation_pipeline"
    assert evaluation_summary["fit_partition"] == (
        "training_partition_excluding_holdout")
    assert evaluation_summary["fit_rows"] == len(X_train)
    assert any("feature_a" in name
               for name in evaluation_summary["selected_feature_names"])
    # The delivered pipeline is the production one the summary describes.
    selector = result["best_model"].named_steps["feature_selection"]
    assert int(selector.n_features_selected_) == summary["retained_features"]


# --------------------------------------------------------------- ML-10
def test_ml10_augmentation_label_safety_flag_and_crop_disable():
    # M5: defaults are label-safe (risky transforms off).
    config = ImageAugmentationConfig()
    assert config.random_resized_crop_enabled is False
    assert config.horizontal_flip_p == 0.0
    assert config.rotation_degrees == 0.0
    assert config.label_safety_confirmed is False
    safety = augmentation_label_safety(config)
    assert safety["requires_confirmation"] is False
    risky = ImageAugmentationConfig(
        horizontal_flip_p=0.5, rotation_degrees=15.0,
        random_resized_crop_enabled=True)
    safety = augmentation_label_safety(risky)
    assert safety["requires_confirmation"] is True
    assert safety["confirmed"] is False
    assert set(safety["transforms_at_risk"]) == {
        "horizontal_flip", "rotation", "random_resized_crop"}
    assert any("label" in warning.lower()
               for warning in safety["warnings"])

    safe = ImageAugmentationConfig(
        horizontal_flip_p=0.0, rotation_degrees=0.0,
        random_resized_crop_enabled=False)
    assert augmentation_label_safety(safe)["requires_confirmation"] is False

    confirmed = ImageAugmentationConfig(label_safety_confirmed=True)
    assert augmentation_label_safety(confirmed)["confirmed"] is True

    # Disabling the crop really removes it from the train transform.
    preprocessing = ImagePreprocessingConfig(
        image_size=32,
        augmentation=ImageAugmentationConfig(
            random_resized_crop_enabled=False))
    transform = build_train_transform(preprocessing)
    names = [type(step).__name__ for step in transform.transforms]
    assert "RandomResizedCrop" not in names
    assert "Resize" in names and "CenterCrop" in names

    provenance = preprocessing_provenance(
        ImagePreprocessingConfig(image_size=32),
        split_images(_image_items(), ImageSplitConfig()))
    assert provenance["augmentation_label_safety"][
        "requires_confirmation"] is False
    assert "random_resized_crop" not in provenance["train_transform"]


def test_ml10_agent_recommendation_warns_about_label_safety():
    meta = ImageDatasetMeta(
        classes=[{"name": "cats", "count": 60},
                 {"name": "dogs", "count": 60}],
        total_images=120, total_bytes=1200, imbalance_ratio=1.0,
        dataset_fingerprint="a" * 64,
    )
    session = SimpleNamespace(
        modality="image", name="pets",
        dataset_meta={"image": meta.model_dump(mode="json")})
    recommendation = recommend_image_config(session)
    safety = recommendation["augmentation_label_safety"]
    # M5: recommendation defaults label-risky transforms off.
    assert safety["requires_confirmation"] is False
    assert safety["confirmed"] is False
    assert any("label" in line.lower()
               for line in recommendation["rationale"])
    augmentation = recommendation["recommended_config"]["augmentation"]
    assert augmentation["label_safety_confirmed"] is False
    assert augmentation["random_resized_crop_enabled"] is False
    assert augmentation["horizontal_flip_p"] == 0.0


# --------------------------------------------------------------- ML-11/15
def _image_items(per_class: int = 20, *, dated: bool = False,
                 source: bool = False):
    items = []
    start = date(2024, 1, 1)
    for class_name in ("cats", "dogs"):
        for index in range(per_class):
            if dated:
                day = (start + timedelta(days=index)).strftime("%Y%m%d")
                path = f"{class_name}/img_{day}.png"
            else:
                path = f"{class_name}/grp{index}-img.png"
            items.append(ManifestImage(
                path, class_name, _hash(f"{class_name}-{index}"),
                source_split=(
                    "train" if index < 14 else
                    "val" if index < 17 else "test") if source else None,
                phash=_hash(f"phash-{class_name}-{index}")[:16],
            ))
    return items


def _split_of(result, path: str) -> str:
    return next(name for name, group in result.splits.items()
                for item in group if item.relative_path == path)


@pytest.mark.parametrize("strategy,kwargs", [
    ("stratified", {}),
    ("group", {"group_by": "filename_prefix"}),
    ("time", {}),
    ("source_split", {}),
])
def test_ml11_near_duplicate_pair_shares_split_all_strategies(
        strategy, kwargs):
    dated = strategy == "time"
    items = _image_items(dated=dated, source=strategy == "source_split")
    # Near-duplicate pair (phash Hamming distance 1), different bytes,
    # different groups/classes/dates/source splits.
    first = items[0]    # cats, earliest / train
    last = items[-1]    # dogs, latest / test
    items[0] = ManifestImage(
        first.relative_path, first.class_name, first.sha256,
        source_split=first.source_split, phash="0123456789abcdef")
    items[-1] = ManifestImage(
        last.relative_path, last.class_name, last.sha256,
        source_split=last.source_split, phash="0123456789abcdee")
    config = ImageSplitConfig(strategy=strategy, **kwargs)
    result = split_images(items, config, ["cats", "dogs"])
    assert _split_of(result, first.relative_path) == _split_of(
        result, last.relative_path)
    assert "near" in result.provenance()["duplicate_grouping"]


def test_ml15_time_split_discloses_per_class_filename_dates():
    result = split_images(
        _image_items(dated=True), ImageSplitConfig(strategy="time"),
        ["cats", "dogs"])
    provenance = result.provenance()
    assert provenance["split_semantics"] == (
        "per_class_chronological_by_filename_date")
    assert provenance["date_source"] == "filename_inferred"
    assert provenance["filename_inferred_date_warning"] is True
    assert "filename" in provenance["date_warning"].lower()
    assert "per-class" in provenance["date_warning"].lower()


# --------------------------------------------------------------- ML-12
def test_ml12_checkpoint_selection_by_macro_f1_not_loss():
    # Loss improves every epoch; macro-F1 peaks at epoch 1 then falls.
    stopper = EarlyStopper(patience=2, higher_is_better=True)
    outcomes = [stopper.update(epoch, value) for epoch, value in
                enumerate([0.50, 0.80, 0.70, 0.60])]
    assert [improved for improved, _ in outcomes] == [
        True, True, False, False]
    assert stopper.best_epoch == 1
    assert outcomes[-1][1] is True  # patience exhausted
    # Default patience is sane, not disabled.
    assert ImageTrainingConfig().early_stopping_patience == 5
    # Macro-F1 helper matches the per-class definition.
    assert macro_f1_score([0, 0, 1, 1], [0, 1, 1, 1], 2) == pytest.approx(
        (2 / 3 + 0.8) / 2)


# --------------------------------------------------------------- ML-13
def test_ml13_token_budget_setting_and_usage_extraction():
    assert settings.AGENT_TURN_TOKEN_BUDGET > 0
    from app.agents.pipeline_agent.llm import extract_usage

    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(
            content="hi", tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=25,
                              total_tokens=125),
    )
    usage = extract_usage(response)
    assert usage["total_tokens"] == 125
    assert usage["estimated"] is False
    missing = extract_usage(SimpleNamespace(choices=[]))
    assert missing["total_tokens"] == 0 and missing["estimated"] is True


def test_ml13_agent_stops_when_turn_token_budget_exceeded(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_TURN_TOKEN_BUDGET", 20000)
    calls = {"chat": 0, "tool": 0}

    def response(call_id):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(
                    id=call_id, type="function",
                    function=SimpleNamespace(
                        name="inspect_dataset", arguments="{}"))],
            ))],
            usage=SimpleNamespace(prompt_tokens=10000,
                                  completion_tokens=2000,
                                  total_tokens=12000),
        )

    async def fake_chat(*, messages, tools, provider=None, max_tokens=None):
        calls["chat"] += 1
        return response(f"call_{calls['chat']}")

    def fake_execute_tool(session_id, tool_name, arguments, db,
                          report_mode="standard"):
        calls["tool"] += 1
        return {"ok": True, "tool": tool_name, "status": "completed"}

    with (
        patch.object(agent_module, "chat", side_effect=fake_chat),
        patch.object(agent_module, "execute_tool",
                     side_effect=fake_execute_tool),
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
    # 12000 + 12000 tokens crosses the 20000 budget on iteration 2:
    # no third LLM call and the second tool batch is not executed.
    assert calls == {"chat": 2, "tool": 1}
    assert result["status"] in {"incomplete", "partial_success"}
    assert result["token_usage"]["budget"] == 20000
    assert result["token_usage"]["used"] == 24000
    assert "budget" in result["content"].lower()


# --------------------------------------------------------------- ML-14
def test_ml14_optuna_default_baseline_keeps_first_trial_improvement(
        monkeypatch):
    rng = np.random.default_rng(1)
    values = rng.normal(size=(400, 20))
    y_values = (values[:, 0] + values[:, 1] > 0).astype(int)
    flip = rng.random(400) < 0.25
    y_values = np.where(flip, 1 - y_values, y_values)
    X = pd.DataFrame(values, columns=[f"f{i}" for i in range(20)])
    y = pd.Series(y_values, name="target")

    class Trial:
        def suggest_int(self, name, low, high):
            return {"n_estimators": 50, "max_depth": 3,
                    "min_samples_split": 10}[name]

        def suggest_float(self, name, low, high, **kwargs):
            return low

        def suggest_categorical(self, name, choices):
            return choices[0]

    class Study:
        def __init__(self):
            self.trials = []
            self.best_params = {}
            self.best_value = None

        def enqueue_trial(self, params):
            raise AssertionError("default must not rely on enqueue")

        def optimize(self, objective, **kwargs):
            value = objective(Trial())
            self.trials = [SimpleNamespace(value=value)]
            self.best_value = value
            self.best_params = {"n_estimators": 50, "max_depth": 3,
                                "min_samples_split": 10}

    monkeypatch.setattr(trainer.optuna, "create_study",
                        lambda **_kw: Study())
    tuned, params = trainer._tune_with_optuna(
        build_preprocessor(X)[0],
        RandomForestClassifier(random_state=42),
        X, y, "classification", "F1_Weighted",
        requested_folds=3, n_trials=1,
    )
    # The single (first) tuned trial beats the true default CV score, so
    # the improvement is retained instead of discarded as "the default".
    assert params == {"n_estimators": 50, "max_depth": 3,
                      "min_samples_split": 10}
    assert tuned.max_depth == 3
    assert json.dumps(params)


def test_train_drop_last_avoids_single_sample_batch():
    assert train_drop_last(17, 8) is True
    assert train_drop_last(16, 8) is False
    assert train_drop_last(8, 8) is False
    assert train_drop_last(9, 1) is False
