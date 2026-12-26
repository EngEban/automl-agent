"""Image error analysis and Grad-CAM explanations."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import AnalysisRun, Artifact
from app.services.image_dataset_service import resolve_preview_image
from app.services.image_model_registry import (
    ImageModelError,
    get_image_model_record,
    load_image_model,
)
from app.services.image_preprocessing import build_eval_transform

SUPPORTED_GRADCAM = {"resnet18", "mobilenet_v3_small", "efficientnet_b0"}
MAX_ERROR_EXAMPLES = 500


class ImageExplanationError(ValueError):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def build_error_examples(items, y_true, y_prob, *, class_names, split,
                         run_id, model_version_id=None) -> list[dict[str, Any]]:
    examples = []
    for item, true_label, probs in zip(items, y_true, y_prob):
        predicted = max(range(len(probs)), key=lambda i: probs[i])
        examples.append({
            "relative_path": item.relative_path,
            "true_class": class_names[int(true_label)],
            "predicted_class": class_names[predicted],
            "confidence": float(probs[predicted]),
            "true_class_probability": float(probs[int(true_label)]),
            "probabilities": {name: float(probs[i]) for i, name in enumerate(class_names)},
            "correct": int(true_label) == predicted,
            "split": split, "run_id": str(run_id),
            "model_version_id": str(model_version_id) if model_version_id else None,
        })
        if len(examples) >= MAX_ERROR_EXAMPLES:
            break
    return examples


def analyze_errors(examples: Sequence[dict], *, true_class=None, predicted_class=None,
                   min_confidence=0.0, max_confidence=1.0, only_errors=True,
                   limit=100, offset=0) -> dict[str, Any]:
    classes = sorted({e["true_class"] for e in examples} | {e["predicted_class"] for e in examples})
    per_class = {}
    for name in classes:
        per_class[name] = {
            "false_positives": sum(1 for e in examples if e["predicted_class"] == name and e["true_class"] != name),
            "false_negatives": sum(1 for e in examples if e["true_class"] == name and e["predicted_class"] != name),
            "support": sum(1 for e in examples if e["true_class"] == name),
            "errors": sum(1 for e in examples if e["true_class"] == name and not e["correct"]),
        }
    confusion: dict[str, dict[str, int]] = {}
    for e in examples:
        confusion.setdefault(e["true_class"], {}).setdefault(e["predicted_class"], 0)
        confusion[e["true_class"]][e["predicted_class"]] += 1
    filtered = [e for e in examples
                if (not only_errors or not e["correct"])
                and (true_class is None or e["true_class"] == true_class)
                and (predicted_class is None or e["predicted_class"] == predicted_class)
                and min_confidence <= e["confidence"] <= max_confidence]
    filtered.sort(key=lambda e: -e["confidence"])
    return {
        "total_examples": len(examples),
        "total_errors": sum(1 for e in examples if not e["correct"]),
        "filtered_total": len(filtered),
        "per_class": per_class, "confusion": confusion,
        "examples": filtered[offset:offset + max(1, min(limit, 200))],
    }


def get_run_error_analysis(db: DBSession, *, user_id: str, run_id: str, **filters) -> dict:
    run = db.scalars(select(AnalysisRun).where(
        AnalysisRun.id == run_id, AnalysisRun.requested_by == user_id)).first()
    if run is None:
        raise ImageExplanationError("Run not found.", 404)
    artifact = db.scalars(select(Artifact).where(
        Artifact.session_id == run.session_id,
        Artifact.artifact_type == "image_evaluation",
    ).order_by(Artifact.created_at.desc())).first()
    # Artifact meta carries run_id; select exact run, not merely latest.
    artifacts = db.scalars(select(Artifact).where(
        Artifact.session_id == run.session_id,
        Artifact.artifact_type == "image_evaluation",
    ).order_by(Artifact.created_at.desc())).all()
    artifact = next((a for a in artifacts if (a.meta or {}).get("run_id") == str(run_id)), None)
    if artifact is None or not Path(artifact.file_path).is_file():
        raise ImageExplanationError("Error analysis is not available for this run.", 404)
    import json
    payload = json.loads(Path(artifact.file_path).read_text(encoding="utf-8"))
    examples = payload.get("error_analysis", {}).get("examples") or []
    result = analyze_errors(examples, **filters)
    result.update({"run_id": str(run_id), "session_id": str(run.session_id),
                   "model_version_id": payload.get("model_version_id")})
    return result


def _target_layer(model, architecture: str):
    if architecture == "resnet18":
        return model.layer4[-1]
    if architecture in {"mobilenet_v3_small", "efficientnet_b0"}:
        return model.features[-1]
    raise ImageExplanationError(f"Grad-CAM is not supported for {architecture}.", 422)


def gradcam_overlay(model, architecture: str, image: Image.Image, *,
                    preprocessing, target_class: int | None = None) -> dict[str, Any]:
    """Return heatmap grid + overlay PNG data URI; weights are not modified."""
    if architecture not in SUPPORTED_GRADCAM:
        raise ImageExplanationError(f"Grad-CAM is not supported for {architecture}.", 422)
    import torch
    import torch.nn.functional as F

    layer = _target_layer(model, architecture)
    activations: dict[str, Any] = {}

    def forward_hook(_module, _inputs, output):
        activations["value"] = output
        output.retain_grad()

    handle = layer.register_forward_hook(forward_hook)
    try:
        tensor = build_eval_transform(preprocessing)(image).unsqueeze(0)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted = int(torch.argmax(probabilities).item())
        target = predicted if target_class is None else int(target_class)
        if not 0 <= target < logits.shape[1]:
            raise ImageExplanationError("target_class is outside the model class range.")
        model.zero_grad(set_to_none=True)
        logits[0, target].backward()
        activation = activations["value"].detach()[0]
        gradient = activations["value"].grad.detach()[0]
        weights = gradient.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=0))
        if float(cam.max()) > 0:
            cam = cam / cam.max()
        size = preprocessing.image_size
        heat = F.interpolate(cam[None, None], size=(size, size), mode="bilinear",
                             align_corners=False)[0, 0].cpu().numpy()
    finally:
        handle.remove()
    base = image.convert("RGB").resize((size, size))
    overlay = base.copy()
    pixels = overlay.load()
    for y in range(size):
        for x in range(size):
            value = float(heat[y, x])
            r, g, b = pixels[x, y]
            pixels[x, y] = (
                int(r * (1 - 0.55 * value) + 255 * 0.55 * value),
                int(g * (1 - 0.55 * value)),
                int(b * (1 - 0.55 * value)),
            )
    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG")
    return {
        "architecture": architecture, "predicted_class_index": predicted,
        "target_class_index": target,
        "confidence": float(probabilities[predicted].item()),
        "heatmap": [[round(float(v), 4) for v in row] for row in heat[:: max(1, size // 32), :: max(1, size // 32)]],
        "overlay_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def explain_model_image(db: DBSession, *, user_id: str, model_version_id: str,
                        session, relative_path: str, target_class: int | None = None) -> dict:
    # Ownership first: the session must belong to the caller and the
    # model record is owner-scoped.  No cache entry is read or written
    # before both checks pass, so a cached explanation can never leak
    # across users or sessions.
    if str(getattr(session, "user_id", "")) != str(user_id):
        raise ImageExplanationError("Model does not belong to this dataset session.", 404)
    path, _media = resolve_preview_image(session, relative_path)
    try:
        record = get_image_model_record(
            db, user_id, model_version_id, require_active=False
        )
    except ImageModelError as exc:
        raise ImageExplanationError(str(exc), 404) from exc
    if str(record.session.id) != str(session.id):
        raise ImageExplanationError("Model does not belong to this dataset session.", 404)
    image_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    cache_key = hashlib.sha256(json.dumps({
        "user_id": str(user_id),
        "session_id": str(session.id),
        "model_version_id": str(model_version_id),
        "checkpoint_sha256": record.metadata.checkpoint.sha256,
        "architecture": record.metadata.architecture,
        "image_size": record.metadata.preprocessing.image_size,
        "relative_path": relative_path,
        "image_sha256": image_sha256,
        "target_class": target_class,
    }, sort_keys=True).encode()).hexdigest()
    cache_path = Path(settings.REPORT_DIR) / "image" / "gradcam" / f"{cache_key}.json"
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        if (
            isinstance(cached, dict)
            and str(cached.get("model_version_id")) == str(model_version_id)
            and str(cached.get("session_id")) == str(session.id)
            and cached.get("relative_path") == relative_path
        ):
            return cached
    try:
        loaded = load_image_model(db, user_id, model_version_id, require_active=False)
    except ImageModelError as exc:
        raise ImageExplanationError(str(exc), 404) from exc
    if str(loaded.record.session.id) != str(session.id):
        raise ImageExplanationError("Model does not belong to this dataset session.", 404)
    with Image.open(path) as image:
        result = gradcam_overlay(
            loaded.model, loaded.record.metadata.architecture, image.copy(),
            preprocessing=loaded.record.metadata.preprocessing,
            target_class=target_class,
        )
    class_names = loaded.record.metadata.class_names
    result.update({
        "model_version_id": str(model_version_id), "session_id": str(session.id),
        "relative_path": relative_path,
        "predicted_class": class_names[result["predicted_class_index"]],
        "target_class": class_names[result["target_class_index"]],
    })
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic publish: concurrent readers never observe a partial file.
    fd, tmp_name = tempfile.mkstemp(
        dir=cache_path.parent, prefix=".gradcam-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(result))
        os.replace(tmp_name, cache_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return result
