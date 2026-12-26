import pytest

from app.schemas.image_classification import ImagePreprocessingConfig
from app.services.image_onnx_service import export_model_to_onnx
from app.services.image_training import build_model

pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


def test_onnx_export_validates_against_pytorch(tmp_path):
    model, _ = build_model("mobilenet_v3_small", 2)
    result = export_model_to_onnx(
        model, architecture="mobilenet_v3_small", class_names=["cats", "dogs"],
        preprocessing=ImagePreprocessingConfig(image_size=64),
        output_path=tmp_path / "model.onnx",
    )
    assert result["validated"] is True
    assert result["max_abs_diff"] <= result["tolerance"]
    assert result["class_names"] == ["cats", "dogs"]
    assert (tmp_path / "model.onnx").is_file()
    assert (tmp_path / "model.json").is_file()
