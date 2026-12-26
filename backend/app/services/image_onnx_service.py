"""ONNX export and deployment readiness for image models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.services.image_model_registry import ImageModelError, load_image_model

SUPPORTED_ARCHITECTURES = {"resnet18", "mobilenet_v3_small", "efficientnet_b0"}
OPSET = 17
TOLERANCE = 1e-4


class ImageExportError(ValueError):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def export_path_for(run_id: str) -> Path:
    return Path(settings.MODEL_DIR) / "image" / str(run_id) / "exports" / "model.onnx"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_model_to_onnx(model, *, architecture: str, class_names: list[str],
                         preprocessing, output_path: Path) -> dict[str, Any]:
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ImageExportError(f"ONNX export is not supported for {architecture}.")
    try:
        import onnx
        import onnxruntime as ort
        import torch
    except ImportError as exc:
        raise ImageExportError(
            "ONNX export dependencies are not installed on this worker.", 503) from exc
    size = int(preprocessing.image_size)
    dummy = torch.zeros(1, 3, size, size)
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".onnx.tmp")
    try:
        with torch.no_grad():
            expected = model(dummy).cpu().numpy()
            torch.onnx.export(
                model, dummy, str(tmp_path), input_names=["image"],
                output_names=["logits"], opset_version=OPSET,
                dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                do_constant_folding=True,
            )
        proto = onnx.load(str(tmp_path))
        onnx.checker.check_model(proto)
        metadata = {
            "architecture": architecture, "class_names": class_names,
            "preprocessing": preprocessing.model_dump(mode="json"),
            "input": {"name": "image", "shape": ["batch", 3, size, size],
                      "dtype": "float32", "layout": "NCHW"},
            "output": {"name": "logits", "shape": ["batch", len(class_names)]},
            "opset": OPSET,
        }
        for key, value in metadata.items():
            prop = proto.metadata_props.add()
            prop.key = f"melyron.{key}"
            prop.value = json.dumps(value)
        onnx.save(proto, str(tmp_path))
        session = ort.InferenceSession(str(tmp_path), providers=["CPUExecutionProvider"])
        actual = session.run(None, {"image": dummy.numpy()})[0]
        max_abs_diff = float(abs(expected - actual).max())
        if max_abs_diff > TOLERANCE:
            raise ImageExportError(
                f"ONNX output differs from PyTorch by {max_abs_diff:.6g}, above tolerance {TOLERANCE}.")
        tmp_path.replace(output_path)
    except ImageExportError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise ImageExportError(f"ONNX export failed: {exc}") from exc
    result = {**metadata, "filename": output_path.name,
              "sha256": _sha256(output_path), "size_bytes": output_path.stat().st_size,
              "max_abs_diff": max_abs_diff, "tolerance": TOLERANCE,
              "validated": True}
    output_path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def export_registered_model(db: DBSession, *, user_id: str, model_version_id: str) -> dict:
    try:
        loaded = load_image_model(db, user_id, model_version_id, require_active=False)
    except ImageModelError as exc:
        raise ImageExportError(str(exc), 404) from exc
    path = export_path_for(str(loaded.record.run.id))
    result = export_model_to_onnx(
        loaded.model, architecture=loaded.record.metadata.architecture,
        class_names=loaded.record.metadata.class_names,
        preprocessing=loaded.record.metadata.preprocessing, output_path=path,
    )
    result.update({"model_version_id": str(model_version_id),
                   "run_id": str(loaded.record.run.id), "status": "ready",
                   "download_url": f"/api/image-automl/models/{model_version_id}/onnx/download"})
    return result


def deployment_readiness(db: DBSession, *, user_id: str, model_version_id: str) -> dict:
    try:
        loaded = load_image_model(db, user_id, model_version_id, require_active=False)
    except ImageModelError as exc:
        raise ImageExportError(str(exc), 404) from exc
    path = export_path_for(str(loaded.record.run.id))
    return {
        "model_version_id": str(model_version_id),
        "architecture": loaded.record.metadata.architecture,
        "class_names": loaded.record.metadata.class_names,
        "preprocessing": loaded.record.metadata.preprocessing.model_dump(mode="json"),
        "onnx_supported": loaded.record.metadata.architecture in SUPPORTED_ARCHITECTURES,
        "onnx_exported": path.is_file(),
        "serving": {
            "playground": "existing image Playground prediction API",
            "production_deployment_claimed": False,
            "note": "ONNX artifact is deployment-ready; no separate production serving platform is created.",
        },
    }
