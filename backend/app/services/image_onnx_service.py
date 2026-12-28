"""ONNX export and deployment readiness for image models."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
import warnings
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.services.image_model_registry import (
    ImageModelError,
    get_image_model_record,
    load_image_model,
)

SUPPORTED_ARCHITECTURES = {"resnet18", "mobilenet_v3_small", "efficientnet_b0"}
OPSET = 17
TOLERANCE = 1e-4


class ImageExportError(ValueError):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def export_path_for(run_id: str, model_version_id: str | None = None) -> Path:
    # Per-version path (CR3-19): versions of one run never overwrite
    # each other's export.
    name = f"model-{model_version_id}.onnx" if model_version_id else "model.onnx"
    return Path(settings.MODEL_DIR) / "image" / str(run_id) / "exports" / name


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(".json")


def read_verified_export(path: Path, *, model_version_id: str,
                         checkpoint_sha256: str) -> dict | None:
    """Sidecar metadata iff the export matches this version+checkpoint.

    A stale export (checkpoint replaced, different version) returns
    None instead of being downloadable (CR3-19).
    """
    sidecar = _sidecar_path(path)
    if not path.is_file() or not sidecar.is_file():
        return None
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(metadata, dict):
        return None
    if str(metadata.get("model_version_id")) != str(model_version_id):
        return None
    if metadata.get("checkpoint_sha256") != checkpoint_sha256:
        return None
    if metadata.get("sha256") != _sha256(path):
        return None
    if metadata.get("size_bytes") != path.stat().st_size:
        return None
    return metadata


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
    # Validation inputs: zeros, ones, and seeded random — not zeros
    # alone, which can hide broken branches (CR3-19).
    generator = torch.Generator().manual_seed(42)
    validation_inputs = [
        dummy,
        torch.ones(1, 3, size, size),
        torch.randn(2, 3, size, size, generator=generator),
    ]
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(
        f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with torch.no_grad():
            expected = [model(item).cpu().numpy() for item in validation_inputs]
            # Torch 2.7's legacy exporter internally calls a deprecated
            # typing_extensions helper; that warning is not actionable
            # here and must not fail export under -W error. Revisit when
            # the manifest-constrained torch pin is upgraded (D-04).
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="The feature will be removed.*",
                    category=DeprecationWarning,
                )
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
        max_abs_diff = 0.0
        for item, expected_output in zip(validation_inputs, expected, strict=False):
            actual = session.run(None, {"image": item.numpy()})[0]
            max_abs_diff = max(
                max_abs_diff, float(abs(expected_output - actual).max()))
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
              "validated": True,
              "validation_inputs": ["zeros", "ones", "seeded_random"]}
    # Base sidecar; export_registered_model republishes it atomically
    # with model_version_id + checkpoint_sha256 for download checks.
    _sidecar_path(output_path).write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    return result


def export_registered_model(db: DBSession, *, user_id: str, model_version_id: str) -> dict:
    try:
        loaded = load_image_model(db, user_id, model_version_id, require_active=False)
    except ImageModelError as exc:
        raise ImageExportError(str(exc), 404) from exc
    path = export_path_for(str(loaded.record.run.id), str(model_version_id))
    result = export_model_to_onnx(
        loaded.model, architecture=loaded.record.metadata.architecture,
        class_names=loaded.record.metadata.class_names,
        preprocessing=loaded.record.metadata.preprocessing, output_path=path,
    )
    result.update({"model_version_id": str(model_version_id),
                   "run_id": str(loaded.record.run.id), "status": "ready",
                   "checkpoint_sha256": loaded.record.metadata.checkpoint.sha256,
                   "download_url": f"/api/image-automl/models/{model_version_id}/onnx/download"})
    # Sidecar published atomically; download verifies it (CR3-19).
    sidecar = _sidecar_path(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".onnx-meta-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(result, indent=2))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, sidecar)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return result


def deployment_readiness(db: DBSession, *, user_id: str, model_version_id: str) -> dict:
    """Readiness from the record + verified sidecar; no model load."""
    try:
        record = get_image_model_record(
            db, user_id, model_version_id, require_active=False)
    except ImageModelError as exc:
        raise ImageExportError(str(exc), 404) from exc
    path = export_path_for(str(record.run.id), str(model_version_id))
    verified = read_verified_export(
        path, model_version_id=str(model_version_id),
        checkpoint_sha256=record.metadata.checkpoint.sha256)
    return {
        "model_version_id": str(model_version_id),
        "architecture": record.metadata.architecture,
        "class_names": record.metadata.class_names,
        "preprocessing": record.metadata.preprocessing.model_dump(mode="json"),
        "onnx_supported": record.metadata.architecture in SUPPORTED_ARCHITECTURES,
        "onnx_exported": verified is not None,
        "onnx_stale_or_unverified": path.is_file() and verified is None,
        "onnx_sha256": verified.get("sha256") if verified else None,
        "serving": {
            "playground": "existing image Playground prediction API",
            "production_deployment_claimed": False,
            "note": "ONNX artifact is deployment-ready; no separate production serving platform is created.",
        },
    }
