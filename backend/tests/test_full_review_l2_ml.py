"""BATCH L2 ML-lows regressions (ML-16..ML-23)."""
from __future__ import annotations

import asyncio
import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from app.agents.pipeline_agent import agent as agent_module
from app.agents.pipeline_agent.tools import validate_tool_arguments
from app.config.settings import settings
from app.core import trainer
from app.schemas.execution_configuration import ExecutionOptions
from app.schemas.image_classification import (
    ImagePreprocessingConfig,
    ImageSplitConfig,
    ImageTrainingConfig,
)
from app.services.image_preprocessing import ManifestImage, seed_everything
from app.services.image_training import (
    ImageTrainingError,
    load_resume_checkpoint,
    make_loader,
    resume_checkpoint_path,
    seed_worker,
    train_image_classifier,
    training_config_warnings,
)

torch = pytest.importorskip("torch", reason="torch CPU wheel not installed")


def _classification_frame(rows: int = 120):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows)})
    y = pd.Series((X["a"] + X["b"] > 0).astype(int), name="target")
    preprocessor = ColumnTransformer(
        [("num", StandardScaler(), ["a", "b"])]
    )
    return X, y, preprocessor


# ML-16 / ML-17 / ML-21 ---------------------------------------------------


def test_dummy_baseline_row_cv_details_and_seed_provenance():
    X, y, preprocessor = _classification_frame()
    result = trainer.train_and_evaluate(
        X, y, preprocessor, "classification",
        tuning_enabled=False, random_state=7,
    )
    baseline = result["results"][0]
    assert baseline["model"] == "Dummy baseline (majority class)"
    assert baseline["is_baseline"] is True
    assert baseline["selectable"] is False
    assert baseline["baseline_strategy"] == "majority_class"
    # The baseline is a reference, never the selected model while a
    # real candidate succeeds.
    assert result["best_model_name"] != baseline["model"]
    assert result["baseline_fallback"] is False
    # ML-17: every row persists fold metrics and spread.
    for row in result["results"]:
        assert len(row["cv_fold_metrics"]) == result["training_controls"]["cv_folds"]
        assert row["cv_fold_metrics"][0]["validation_rows"] > 0
        assert set(row["cv_metric_std"]) >= {"Accuracy", "F1_Macro"}
        assert row["cv_metric_std"]["F1_Macro"] >= 0
    # Permutation importance std persists beside the mean.
    assert set(result["feature_importance_std"]) == set(result["feature_importances"])
    assert all(value >= 0 for value in result["feature_importance_std"].values())
    # ML-21: per-run seed recorded in provenance.
    assert result["random_state"] == 7
    assert result["random_state_source"] == "per_run"
    assert result["training_controls"]["random_state"] == 7
    assert result["evaluation"]["random_state"] == 7
    assert "Balanced_Accuracy" in result["metric_names"]
    assert "cv_fold_metrics" not in result["metric_names"]


def test_seed_defaults_to_settings_and_is_validated():
    X, y, preprocessor = _classification_frame(80)
    result = trainer.train_and_evaluate(
        X, y, preprocessor, "classification", tuning_enabled=False,
    )
    assert result["random_state"] == int(settings.RANDOM_STATE)
    assert result["random_state_source"] == "settings_default"
    with pytest.raises(ValueError, match="random_state"):
        trainer.train_and_evaluate(
            X, y, preprocessor, "classification", random_state=-1,
        )
    with pytest.raises(ValueError, match="random_state"):
        trainer.train_and_evaluate(
            X, y, preprocessor, "classification", random_state=True,
        )


def test_regression_dummy_baseline_is_mean():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    y = pd.Series(2 * X["a"] - X["b"] + rng.normal(scale=0.1, size=100))
    preprocessor = ColumnTransformer([("num", StandardScaler(), ["a", "b"])])
    result = trainer.train_and_evaluate(
        X, y, preprocessor, "regression", tuning_enabled=False,
    )
    baseline = result["results"][0]
    assert baseline["model"] == "Dummy baseline (mean)"
    assert baseline["baseline_strategy"] == "mean"
    assert result["best_model_name"] != baseline["model"]


class _FailingClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise RuntimeError("synthetic candidate failure")

    def predict(self, X):  # pragma: no cover - fit always fails
        return np.zeros(len(X), dtype=int)


def test_baseline_selected_only_when_all_candidates_fail(monkeypatch):
    X, y, preprocessor = _classification_frame(80)
    monkeypatch.setattr(
        trainer, "get_candidate_models",
        lambda task_type, **kwargs: [("Failing", _FailingClassifier())],
    )
    result = trainer.train_and_evaluate(
        X, y, preprocessor, "classification", tuning_enabled=False,
    )
    assert result["baseline_fallback"] is True
    assert result["best_model_name"] == "Dummy baseline (majority class)"
    assert result["evaluation"]["baseline_fallback"] is True
    assert "dummy baseline was delivered" in (
        result["selection_metric_disclosure"]["note"]
    )
    assert any(item["model"] == "Failing" for item in result["failures"])
    # The delivered pipeline still predicts.
    predictions = result["best_model"].predict(X.head(3))
    assert len(predictions) == 3


# ML-22 -------------------------------------------------------------------


def test_agent_cv_scoring_accepts_balanced_accuracy():
    arguments = validate_tool_arguments(
        "train_models",
        {"task_type": "classification", "cv_scoring": "Balanced_Accuracy"},
    )
    assert arguments["cv_scoring"] == "Balanced_Accuracy"
    options = ExecutionOptions(
        task_type="classification", cv_scoring="Balanced_Accuracy",
        random_state=11,
    )
    assert options.cv_scoring == "Balanced_Accuracy"
    assert options.random_state == 11
    with pytest.raises(ValueError):
        ExecutionOptions(task_type="regression", cv_scoring="Balanced_Accuracy")


# ML-23 -------------------------------------------------------------------


def test_inflight_expensive_registry_blocks_until_done():
    async def scenario():
        session_id = "session-ml23"
        future = asyncio.get_running_loop().create_future()
        agent_module._record_inflight_expensive(
            session_id, "train_models", future
        )
        assert agent_module._inflight_expensive_tool(session_id) == "train_models"
        # Other sessions are unaffected; non-expensive tools never record.
        assert agent_module._inflight_expensive_tool("other") is None
        agent_module._record_inflight_expensive(
            session_id, "inspect_dataset", asyncio.get_running_loop().create_future()
        )
        future.set_result({"ok": True})
        await asyncio.sleep(0)
        assert agent_module._inflight_expensive_tool(session_id) is None

    asyncio.run(scenario())


# ML-18 / ML-19 / ML-20 ---------------------------------------------------


def _image_dataset(root, per_class=10):
    items = []
    for class_name, color in (("cats", (220, 40, 40)), ("dogs", (40, 40, 220))):
        directory = root / class_name
        directory.mkdir(parents=True)
        for index in range(per_class):
            path = directory / f"{index}.png"
            Image.new(
                "RGB", (40, 40), tuple(min(255, c + index) for c in color)
            ).save(path)
            items.append(ManifestImage(
                f"{class_name}/{index}.png", class_name,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            ))
    return items


def _image_config(**overrides) -> ImageTrainingConfig:
    values = dict(
        architecture="mobilenet_v3_small",
        epochs=2,
        batch_size=8,
        learning_rate=1e-3,
        training_mode="fine_tuning",
        deterministic_algorithms=True,
        preprocessing=ImagePreprocessingConfig(image_size=32),
        splits=ImageSplitConfig(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15),
        class_names=["cats", "dogs"],
        dataset_fingerprint="b" * 64,
    )
    values.update(overrides)
    return ImageTrainingConfig(**values)


def test_two_seeded_deterministic_cpu_runs_match(tmp_path):
    items = _image_dataset(tmp_path / "images")
    histories = []
    for run in ("run1", "run2"):
        result = train_image_classifier(
            items=items, images_root=tmp_path / "images",
            class_names=["cats", "dogs"], config=_image_config(),
            checkpoint_path=tmp_path / run / "best.pt",
        )
        histories.append([
            (row.epoch, row.train_loss, row.train_accuracy, row.val_macro_f1)
            for row in result.history
        ])
        # ML-19 disclosure: batch/LR/determinism in provenance.
        assert result.provenance["batch_size"] == 8
        assert result.provenance["learning_rate"] == pytest.approx(1e-3)
        assert result.provenance["deterministic_algorithms"] is True
        assert result.provenance["seeded"]["deterministic_applied"] is True
        assert result.provenance["dataloader_worker_seeding"] == "seed_plus_worker_id"
    assert histories[0] == histories[1]


def test_worker_seeding_and_loader_worker_init():
    seed_worker(2, base_seed=40)
    first = (np.random.rand(), torch.rand(1).item())
    seed_worker(2, base_seed=40)
    second = (np.random.rand(), torch.rand(1).item())
    assert first == second
    loader = make_loader(
        [(torch.zeros(1), 0)], batch_size=1, shuffle=False,
        seed=42, num_workers=0,
    )
    assert loader.worker_init_fn is not None


def test_seed_everything_deterministic_flag_resets():
    seeded = seed_everything(3, deterministic=True)
    assert seeded["deterministic_applied"] is True
    assert torch.are_deterministic_algorithms_enabled()
    seed_everything(3, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()


def test_resume_refuses_any_config_change(tmp_path):
    items = _image_dataset(tmp_path / "images")
    checkpoint = tmp_path / "run" / "best.pt"
    train_image_classifier(
        items=items, images_root=tmp_path / "images",
        class_names=["cats", "dogs"], config=_image_config(),
        checkpoint_path=checkpoint,
    )
    resume = resume_checkpoint_path(checkpoint)
    # Identical config resumes.
    payload = load_resume_checkpoint(
        resume, config=_image_config(), class_names=["cats", "dogs"]
    )
    assert payload["next_epoch"] == 2
    # Fields outside the old hand-picked subset now refuse too, and
    # only the differing field names are reported.
    for overrides, field in (
        ({"learning_rate": 2e-3}, "learning_rate"),
        ({"batch_size": 4}, "batch_size"),
        ({"freeze_backbone_epochs": 1}, "freeze_backbone_epochs"),
        ({"deterministic_algorithms": False}, "deterministic_algorithms"),
    ):
        with pytest.raises(ImageTrainingError, match=field):
            load_resume_checkpoint(
                resume, config=_image_config(**overrides),
                class_names=["cats", "dogs"],
            )


def test_training_config_warnings_normalization_and_freeze():
    pretrained = _image_config(
        pretrained=True,
        pretrained_weights="MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        training_mode="transfer",
        freeze_backbone_epochs=0,
        preprocessing=ImagePreprocessingConfig(
            image_size=32,
            normalize_mean=(0.5, 0.5, 0.5),
            normalize_std=(0.5, 0.5, 0.5),
        ),
    )
    warnings = training_config_warnings(pretrained)
    assert any("non-ImageNet normalization" in item for item in warnings)
    assert any("fine-tuning in effect" in item for item in warnings)

    clean = _image_config(
        pretrained=True,
        pretrained_weights="MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        training_mode="transfer",
        freeze_backbone_epochs=1,
    )
    assert training_config_warnings(clean) == []
    # No pretrained weights: custom normalization is the user's choice.
    scratch = _image_config(
        preprocessing=ImagePreprocessingConfig(
            image_size=32, normalize_mean=(0.5, 0.5, 0.5),
            normalize_std=(0.5, 0.5, 0.5),
        )
    )
    assert training_config_warnings(scratch) == []
