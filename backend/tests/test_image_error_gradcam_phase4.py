from types import SimpleNamespace

import pytest
from PIL import Image

from app.schemas.image_classification import ImagePreprocessingConfig
from app.services.image_error_analysis import analyze_errors, build_error_examples, gradcam_overlay
from app.services.image_training import build_model


def test_error_analysis_filters_and_per_class_counts():
    items = [SimpleNamespace(relative_path=f"{i}.png") for i in range(3)]
    examples = build_error_examples(
        items, [0, 0, 1], [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]],
        class_names=["cats", "dogs"], split="test", run_id="run-1",
    )
    result = analyze_errors(examples, true_class="cats")
    assert result["total_errors"] == 2 and result["filtered_total"] == 1
    assert result["per_class"]["cats"]["false_negatives"] == 1
    assert result["per_class"]["dogs"]["false_positives"] == 1
    assert result["examples"][0]["predicted_class"] == "dogs"


@pytest.mark.parametrize("architecture", ["resnet18", "mobilenet_v3_small", "efficientnet_b0"])
def test_gradcam_supported_architectures(architecture):
    model, _ = build_model(architecture, 2)
    result = gradcam_overlay(
        model, architecture, Image.new("RGB", (64, 64), (200, 40, 40)),
        preprocessing=ImagePreprocessingConfig(image_size=64),
    )
    assert result["architecture"] == architecture
    assert result["heatmap"] and result["overlay_png_base64"]
    assert 0 <= result["confidence"] <= 1
