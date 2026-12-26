"""Regression tests for deep image/tabular parity review findings."""
from __future__ import annotations

import hashlib

from app.schemas.image_classification import ImageSplitConfig, ImageTrainingConfig
from app.schemas.run import PendingImagePlan
from app.services.image_agent_service import _config_summary, _expand_summary
from app.services.image_preprocessing import ManifestImage, split_images
from app.services.image_training import set_backbone_frozen
from app.services.run_replay import can_rerun_run, reusable_image_config


def _item(path: str, class_name: str) -> ManifestImage:
    return ManifestImage(
        relative_path=path,
        class_name=class_name,
        sha256=hashlib.sha256(path.encode()).hexdigest(),
        original_path=path,
    )


def test_non_stratified_split_targets_global_sizes_only():
    items = [_item(f"cats/{i}.png", "cats") for i in range(18)]
    items += [_item(f"dogs/{i}.png", "dogs") for i in range(2)]
    result = split_images(
        items,
        ImageSplitConfig(
            train_ratio=0.5, val_ratio=0.25, test_ratio=0.25,
            stratify=False, seed=7,
        ),
        ["cats", "dogs"],
    )
    assert {name: len(rows) for name, rows in result.splits.items()} == {
        "train": 10, "val": 5, "test": 5,
    }
    assert result.provenance()["stratify"] is False


def test_agent_recommendation_summary_preserves_augmentation():
    config = ImageTrainingConfig()
    config.preprocessing.augmentation.rotation_degrees = 33
    summary = _config_summary(config)
    expanded = _expand_summary(summary)
    restored = ImageTrainingConfig.model_validate(expanded)
    assert restored.preprocessing.augmentation.rotation_degrees == 33


def test_pending_image_plan_contract_is_bounded_summary():
    plan = PendingImagePlan(
        plan_id="plan-1", architecture="resnet18", epochs=3,
        batch_size=8, image_size=96, class_names=["cats", "dogs"],
        training_mode="transfer", augmentation={"rotation_degrees": 20},
    )
    assert plan.class_names == ["cats", "dogs"]
    assert plan.augmentation["rotation_degrees"] == 20


def test_image_run_is_rerunnable_from_recorded_config():
    config = {
        "execution_kind": "image_classification",
        "image": ImageTrainingConfig(epochs=2).model_dump(mode="json"),
    }
    assert reusable_image_config(config)["epochs"] == 2
    assert can_rerun_run("succeeded", config) is True
    assert can_rerun_run("running", config) is False


def test_frozen_backbone_batchnorm_stays_eval():
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm2d(3)
            self.fc = nn.Linear(3, 2)

        def forward(self, value):
            return self.fc(value)

    model = Tiny()
    model.train()
    set_backbone_frozen(model, "resnet18", True)
    assert model.bn.training is False
    assert model.fc.weight.requires_grad is True
    assert model.bn.weight.requires_grad is False
    # A training epoch calls model.train(True); the epoch helper reapplies
    # the freeze, and set_backbone_frozen itself remains idempotent.
    model.train(True)
    set_backbone_frozen(model, "resnet18", True)
    assert model.bn.training is False
    assert isinstance(torch.__version__, str)


def test_advanced_evaluation_metrics_and_selection_split_warning():
    from app.services.image_evaluation import evaluate_predictions

    summary = evaluate_predictions(
        [0, 0, 1, 1],
        [[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9]],
        class_names=["cats", "dogs"],
        evaluated_on="val",
        selection_split="val",
    )
    assert summary.balanced_accuracy == 0.75
    assert summary.top_3_accuracy == 1.0
    assert summary.matthews_correlation is not None
    assert summary.expected_calibration_error is not None
    assert summary.evaluation_is_selection_split is True


def test_convert_to_rgb_composites_alpha_on_white():
    from PIL import Image

    from app.services.image_preprocessing import convert_to_rgb

    image = Image.new("RGBA", (2, 2), (255, 0, 0, 0))
    converted = convert_to_rgb(image)
    assert converted.mode == "RGB"
    assert converted.getpixel((0, 0)) == (255, 255, 255)
