"""Image classification training engine (Phase 4).

Design contract:

- Architectures: ResNet18 / MobileNetV3-Small / EfficientNet-B0 with the
  classifier head replaced for the dataset's class count.  Binary and
  multiclass share one path (``num_classes`` logits + cross-entropy /
  focal loss); there is no separate binary head to drift.
- Modes: ``feature_extraction`` (backbone frozen, head only),
  ``fine_tuning`` (all trainable), ``transfer`` (backbone frozen for
  ``freeze_backbone_epochs`` then unfrozen).
- Pretrained weights are explicit opt-in: the config must name the exact
  weights identifier (enforced by the schema) and it must be a known
  identifier for the architecture.  Nothing downloads unless the user
  asked for it; if the download/load fails the run falls back to random
  initialization and records that fallback in the result provenance and
  history callback -- never silently.
- Checkpoints are ``state_dict`` only, written atomically (temp file +
  rename), hashed with SHA-256, and restored with ``weights_only=True``.
  The best epoch by validation macro-F1 (the declared selection
  metric, ML-12; training macro-F1 when there is no validation split)
  is the checkpoint that survives.  Validation loss is recorded per
  epoch but does not select the checkpoint.
- Early stopping monitors the same macro-F1 with configurable
  patience (default 5) and min-delta.  The validation split is thus
  reused for checkpoint selection and early stopping; that reuse is
  disclosed in the result provenance and the test split stays
  untouched by selection.
- torch/torchvision are imported lazily; config validation, class
  weights, early stopping, and provenance stay usable without them.
  Cancellation is cooperative: ``should_cancel`` is polled per batch.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import multiprocessing
import random
import shutil
import os
import tempfile
import uuid
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from app.config.settings import is_desktop_local, settings
from app.schemas.image_classification import (
    ImageCheckpointMetadata,
    ImageTrainingConfig,
)
from app.services.image_preprocessing import (
    ImageClassificationDataset,
    ManifestImage,
    SplitResult,
    build_eval_transform,
    build_train_transform,
    library_versions,
    preprocessing_provenance,
    seed_everything,
    split_images,
)

logger = logging.getLogger(__name__)

# The only pretrained identifiers V1 will ever resolve.  Anything else is
# rejected instead of being passed through to a downloader.
KNOWN_PRETRAINED_WEIGHTS: dict[str, dict[str, str]] = {
    "resnet18": {
        "ResNet18_Weights.IMAGENET1K_V1": "ResNet18_Weights",
    },
    "mobilenet_v3_small": {
        "MobileNet_V3_Small_Weights.IMAGENET1K_V1": "MobileNet_V3_Small_Weights",
    },
    "efficientnet_b0": {
        "EfficientNet_B0_Weights.IMAGENET1K_V1": "EfficientNet_B0_Weights",
    },
}


# ML-20: every known pretrained identifier is an ImageNet1K weight
# set, whose expected input normalization is the ImageNet mean/std
# (the schema defaults).  A different normalization silently shifts
# the input distribution the backbone was trained on.
IMAGENET_NORMALIZE_MEAN = (0.485, 0.456, 0.406)
IMAGENET_NORMALIZE_STD = (0.229, 0.224, 0.225)


def training_config_warnings(config: ImageTrainingConfig) -> list[str]:
    """Non-blocking config warnings recorded in run provenance (ML-20)."""
    warnings: list[str] = []
    if config.pretrained:
        mean = tuple(config.preprocessing.normalize_mean)
        std = tuple(config.preprocessing.normalize_std)
        if any(
            abs(actual - expected) > 1e-6
            for actual, expected in zip(mean, IMAGENET_NORMALIZE_MEAN, strict=True)
        ) or any(
            abs(actual - expected) > 1e-6
            for actual, expected in zip(std, IMAGENET_NORMALIZE_STD, strict=True)
        ):
            warnings.append(
                "Pretrained ImageNet weights are combined with a "
                "non-ImageNet normalization "
                f"(mean={list(mean)}, std={list(std)}); the backbone "
                "was trained with mean="
                f"{list(IMAGENET_NORMALIZE_MEAN)}, std="
                f"{list(IMAGENET_NORMALIZE_STD)}, so features may be "
                "shifted. Keep the ImageNet normalization unless the "
                "change is deliberate."
            )
    if config.training_mode == "transfer" and config.freeze_backbone_epochs == 0:
        warnings.append(
            "training_mode='transfer' with freeze_backbone_epochs=0 "
            "never freezes the backbone, so this run is fine-tuning "
            "in effect. Set freeze_backbone_epochs above 0 for a "
            "frozen-backbone warm-up, or choose fine_tuning to name "
            "the behaviour directly."
        )
    if (
        config.training_mode == "feature_extraction"
        and config.freeze_backbone_epochs
    ):
        warnings.append(
            "freeze_backbone_epochs is ignored in feature_extraction "
            "mode; the backbone stays frozen for the whole run."
        )
    return warnings


class ImageTrainingError(RuntimeError):
    """Training cannot start or continue (config, limits, checkpoint)."""


class TrainingCancelled(RuntimeError):
    """Cooperative cancellation was requested at a safe checkpoint."""


@dataclass(frozen=True)
class ImageTrainingLimits:
    max_epochs: int
    max_batch_size: int
    max_image_size: int
    max_runtime_seconds: int
    max_dataloader_workers: int
    max_checkpoint_bytes: int
    max_images: int

    @classmethod
    def from_settings(cls) -> "ImageTrainingLimits":
        return cls(
            max_epochs=settings.IMAGE_TRAIN_MAX_EPOCHS,
            max_batch_size=settings.IMAGE_TRAIN_MAX_BATCH_SIZE,
            max_image_size=settings.IMAGE_TRAIN_MAX_IMAGE_SIZE,
            max_runtime_seconds=settings.IMAGE_TRAIN_MAX_RUNTIME_SECONDS,
            max_dataloader_workers=settings.IMAGE_TRAIN_MAX_DATALOADER_WORKERS,
            max_checkpoint_bytes=settings.IMAGE_TRAIN_MAX_CHECKPOINT_MB * 1024 * 1024,
            max_images=settings.IMAGE_MAX_IMAGES,
        )


def validate_training_config(
    config: ImageTrainingConfig,
    *,
    class_names: Sequence[str],
    total_images: int,
    limits: ImageTrainingLimits | None = None,
) -> None:
    """Reject configs above server ceilings before any compute is spent."""
    limits = limits or ImageTrainingLimits.from_settings()
    if len(class_names) < 2:
        raise ImageTrainingError("Image classification needs at least 2 classes.")
    if config.class_names and list(config.class_names) != list(class_names):
        raise ImageTrainingError(
            "Training config class_names do not match the dataset classes."
        )
    if config.epochs > limits.max_epochs:
        raise ImageTrainingError(
            f"epochs={config.epochs} exceeds the server limit of {limits.max_epochs}."
        )
    if config.batch_size > limits.max_batch_size:
        raise ImageTrainingError(
            f"batch_size={config.batch_size} exceeds the server limit of "
            f"{limits.max_batch_size}."
        )
    if config.preprocessing.image_size > limits.max_image_size:
        raise ImageTrainingError(
            f"image_size={config.preprocessing.image_size} exceeds the server "
            f"limit of {limits.max_image_size}."
        )
    if total_images > limits.max_images:
        raise ImageTrainingError(
            f"Dataset has {total_images} images, above the training limit of "
            f"{limits.max_images}."
        )
    if config.pretrained:
        known = KNOWN_PRETRAINED_WEIGHTS.get(config.architecture, {})
        if config.pretrained_weights not in known:
            raise ImageTrainingError(
                f"Unknown pretrained weights {config.pretrained_weights!r} for "
                f"{config.architecture}; known identifiers: {sorted(known)}."
            )
    if config.training_mode == "feature_extraction" and not config.pretrained:
        # Allowed (random frozen features are weak but valid); the result
        # provenance records it so nobody mistakes it for transfer learning.
        pass


def balanced_class_weights(counts: Sequence[int]) -> list[float]:
    """Inverse-frequency weights normalized to mean 1.0."""
    if not counts or any(count <= 0 for count in counts):
        raise ImageTrainingError("Class counts must all be positive.")
    total = sum(counts)
    weights = [total / (len(counts) * count) for count in counts]
    mean = sum(weights) / len(weights)
    return [weight / mean for weight in weights]


def macro_f1_score(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> float:
    """Macro F1 over all classes (zero-division counts as 0)."""
    if num_classes < 1 or len(y_true) != len(y_pred) or not y_true:
        return 0.0
    f1s = []
    for index in range(num_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True)
                 if t == index and p == index)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True)
                 if t != index and p == index)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True)
                 if t == index and p != index)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
    return sum(f1s) / len(f1s)


class EarlyStopper:
    """Patience/min-delta early stopping on a monitored metric."""

    def __init__(
        self,
        patience: int | None,
        min_delta: float = 0.0,
        *,
        higher_is_better: bool = False,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.higher_is_better = higher_is_better
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self.epochs_without_improvement = 0

    def update(self, epoch: int, value: float) -> tuple[bool, bool]:
        """Return ``(improved, should_stop)`` for this epoch's metric."""
        if not math.isfinite(value):
            raise ImageTrainingError(f"Non-finite training metric: {value!r}")
        if self.best_value is None:
            improved = True
        elif self.higher_is_better:
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta
        if improved:
            self.best_value = value
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        should_stop = (
            self.patience is not None
            and self.epochs_without_improvement >= self.patience
        )
        return improved, should_stop


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float | None
    val_accuracy: float | None
    learning_rate: float
    backbone_frozen: bool
    duration_seconds: float
    is_best: bool = False
    train_macro_f1: float | None = None
    val_macro_f1: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_accuracy": self.train_accuracy,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
            "train_macro_f1": self.train_macro_f1,
            "val_macro_f1": self.val_macro_f1,
            "learning_rate": self.learning_rate,
            "backbone_frozen": self.backbone_frozen,
            "duration_seconds": round(self.duration_seconds, 3),
            "is_best": self.is_best,
        }


@dataclass
class TrainingResult:
    history: list[EpochRecord]
    checkpoint: ImageCheckpointMetadata
    checkpoint_path: Path
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    stopped_early: bool
    class_names: list[str]
    split_provenance: dict[str, Any]
    provenance: dict[str, Any]
    device: str = "cpu"
    effective_batch_size: int | None = None
    # Predictions of the best checkpoint on the evaluation split, filled
    # by the caller/evaluation phase when requested.
    evaluation_split: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def history_dicts(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self.history]


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised without torch
        raise ImageTrainingError(
            "PyTorch is not installed in this environment; image training "
            "requires the pinned torch/torchvision CPU (or CUDA) wheels."
        ) from exc
    return torch


def _head_modules(model: Any, architecture: str) -> list[Any]:
    if architecture == "resnet18":
        return [model.fc]
    # mobilenet_v3_small / efficientnet_b0 both expose .classifier
    return [model.classifier]


def build_model(
    architecture: str,
    num_classes: int,
    *,
    pretrained: bool = False,
    pretrained_weights: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build a V1 architecture; returns ``(model, pretrained_info)``.

    ``pretrained_info`` records exactly what happened: requested, loaded,
    or fell back to random init (with the reason).  A fallback is data
    for the run record, never a silent substitution.
    """
    _require_torch()
    from torch import nn
    from torchvision import models

    info: dict[str, Any] = {
        "requested": bool(pretrained),
        "weights": pretrained_weights if pretrained else None,
        "loaded": False,
        "fallback_reason": None,
    }
    weights = None
    if pretrained:
        known = KNOWN_PRETRAINED_WEIGHTS.get(architecture, {})
        enum_name = known.get(pretrained_weights or "")
        if enum_name is None:
            raise ImageTrainingError(
                f"Unknown pretrained weights {pretrained_weights!r} for {architecture}."
            )
        weights = getattr(models, enum_name).IMAGENET1K_V1
        # No silent large download: only load from local cache unless
        # the operator explicitly allows downloads.
        import os
        from pathlib import Path as _P
        try:
            import torch as _t
            cache = _P(_t.hub.get_dir()) / "checkpoints" / _P(weights.url).name
        except Exception:
            cache = None
        info["weights_cached"] = bool(cache and cache.exists())
        if not info["weights_cached"] and os.environ.get("MELYRON_PRETRAINED_DOWNLOAD", "").lower() != "allow":
            raise ImageTrainingError(
                "Pretrained weights are not in the local cache and downloads are not enabled "
                "(set MELYRON_PRETRAINED_DOWNLOAD=allow to permit, or train from scratch explicitly).")

    builders = {
        "resnet18": models.resnet18,
        "mobilenet_v3_small": models.mobilenet_v3_small,
        "efficientnet_b0": models.efficientnet_b0,
    }
    builder = builders.get(architecture)
    if builder is None:
        raise ImageTrainingError(f"Unsupported architecture {architecture!r}.")
    try:
        model = builder(weights=weights)
        info["loaded"] = bool(pretrained)
    except Exception as exc:
        if not pretrained:
            raise
        # Explicit failure (CR3-15): a run that asked for pretrained
        # weights must not silently succeed from random init.  The
        # reason is sanitized (no URLs/paths from downloader errors).
        raise ImageTrainingError(
            "Pretrained weights could not be downloaded/loaded "
            f"({type(exc).__name__}); the run was not started from "
            "random initialization. Retry, or queue explicitly "
            "without pretrained weights."
        ) from exc

    if architecture == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture == "mobilenet_v3_small":
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
    else:  # efficientnet_b0
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
    return model, info


def set_backbone_frozen(model: Any, architecture: str, frozen: bool) -> dict[str, int]:
    """Freeze/unfreeze everything except the classifier head."""
    head_params = {
        id(param)
        for module in _head_modules(model, architecture)
        for param in module.parameters()
    }
    # BatchNorm running statistics are buffers, not parameters: freezing
    # requires_grad alone would still let model.train() mutate them.
    head_module_ids = {id(module) for module in _head_modules(model, architecture)}
    for module in model.modules():
        if module.__class__.__name__.startswith(("BatchNorm", "Dropout")) and id(module) not in head_module_ids:
            if frozen:
                module.eval()
            else:
                module.train()
    trainable = frozen_count = 0
    for param in model.parameters():
        if id(param) in head_params:
            param.requires_grad = True
            trainable += param.numel()
        else:
            param.requires_grad = not frozen
            if frozen:
                frozen_count += param.numel()
            else:
                trainable += param.numel()
    return {"trainable_params": trainable, "frozen_params": frozen_count}


def backbone_frozen_for_epoch(config: ImageTrainingConfig, epoch: int) -> bool:
    if config.training_mode == "feature_extraction":
        return True
    if config.training_mode == "fine_tuning":
        return False
    return epoch < config.freeze_backbone_epochs  # transfer


def _backbone_head_params(model: Any, architecture: str):
    """``(backbone_params, head_params)`` in ``named_parameters`` order."""
    head_ids = {
        id(param)
        for module in _head_modules(model, architecture)
        for param in module.parameters()
    }
    backbone, head = [], []
    for param in model.parameters():
        (head if id(param) in head_ids else backbone).append(param)
    return backbone, head


def build_optimizer(model: Any, config: ImageTrainingConfig,
                    architecture: str | None = None):
    """Build the optimizer with a shape that never changes mid-run.

    With ``architecture`` the optimizer always has exactly two param
    groups (backbone, head) containing *all* parameters; freezing is
    expressed only through ``requires_grad`` (frozen params get no
    gradient and are skipped by the step, weight decay included).
    Rebuilding the optimizer at the unfreeze boundary — the old
    behaviour — changed the param-group shape, so a resume checkpoint
    saved while frozen could not load into the unfrozen optimizer.
    """
    torch = _require_torch()
    if architecture is not None:
        backbone, head = _backbone_head_params(model, architecture)
        if not head:
            raise ImageTrainingError("Model has no classifier head parameters.")
        params: Any = [
            {"params": backbone, "group_name": "backbone"},
            {"params": head, "group_name": "head"},
        ]
    else:
        params = [param for param in model.parameters() if param.requires_grad]
        if not params:
            raise ImageTrainingError("No trainable parameters for this configuration.")
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=config.learning_rate,
            momentum=0.9,
            nesterov=True,
            weight_decay=config.weight_decay,
        )
    return torch.optim.AdamW(
        params, lr=config.learning_rate, weight_decay=config.weight_decay
    )


def load_optimizer_state(optimizer: Any, state: dict[str, Any], *,
                         model: Any, architecture: str) -> None:
    """Load optimizer state, migrating legacy single-group checkpoints.

    Checkpoints saved before the fixed two-group optimizer hold one
    param group: either head-only (saved while the backbone was
    frozen) or all parameters in ``model.parameters()`` order (saved
    unfrozen).  Both map deterministically onto the backbone/head
    groups; anything else is rejected instead of guessed.
    """
    groups = state.get("param_groups") or []
    backbone, head = _backbone_head_params(model, architecture)
    counts = [len(backbone), len(head)]
    if len(groups) == 2 and [len(g.get("params") or []) for g in groups] == counts:
        names = [g.get("group_name") for g in groups]
        if names not in ([None, None], ["backbone", "head"]):
            raise ImageTrainingError(
                "Resume checkpoint optimizer param groups do not match.")
        optimizer.load_state_dict(state)
        return
    if len(groups) != 1:
        raise ImageTrainingError(
            "Resume checkpoint optimizer state is incompatible.")
    saved_params = list(groups[0].get("params") or [])
    saved_state = state.get("state") or {}
    if len(saved_params) == len(head):
        # Head-only legacy group: every saved entry belongs to the head.
        targets = [(1, position) for position in range(len(head))]
    elif len(saved_params) == len(backbone) + len(head):
        # Full legacy group in model order = backbone params then head
        # params for every V1 architecture (head modules come last).
        targets = (
            [(0, position) for position in range(len(backbone))]
            + [(1, position) for position in range(len(head))]
        )
    else:
        raise ImageTrainingError(
            "Resume checkpoint optimizer state is incompatible.")
    migrated_state: dict[int, Any] = {}
    for saved_id, (group_index, position) in zip(saved_params, targets, strict=False):
        if saved_id in saved_state:
            migrated_state[sum(counts[:group_index]) + position] = saved_state[saved_id]
    base = {key: value for key, value in groups[0].items() if key != "params"}
    migrated = {
        "state": migrated_state,
        "param_groups": [
            {**base, "group_name": "backbone",
             "params": list(range(counts[0]))},
            {**base, "group_name": "head",
             "params": list(range(counts[0], counts[0] + counts[1]))},
        ],
    }
    optimizer.load_state_dict(migrated)


def build_loss(config: ImageTrainingConfig, class_weights: Sequence[float] | None):
    torch = _require_torch()
    from torch import nn

    weight = (
        torch.tensor(list(class_weights), dtype=torch.float32)
        if class_weights
        else None
    )
    if config.loss == "focal":
        gamma = 2.0
        label_smoothing = config.label_smoothing

        class FocalLoss(nn.Module):
            def forward(self, logits, targets):
                log_probs = torch.log_softmax(logits, dim=1)
                probs = log_probs.exp()
                one_hot = torch.zeros_like(probs).scatter_(
                    1, targets.unsqueeze(1), 1.0
                )
                if label_smoothing:
                    one_hot = one_hot * (1 - label_smoothing) + (
                        label_smoothing / logits.shape[1]
                    )
                focal = (1 - probs) ** gamma
                per_sample = -(focal * one_hot * log_probs).sum(dim=1)
                if weight is not None:
                    per_sample = per_sample * weight.to(logits.device)[targets]
                return per_sample.mean()

        return FocalLoss()
    return nn.CrossEntropyLoss(
        weight=weight, label_smoothing=config.label_smoothing
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    model: Any,
    path: Path,
    *,
    architecture: str,
    class_names: Sequence[str],
    epoch: int,
    best_metric_name: str,
    best_metric_value: float,
    max_bytes: int | None = None,
) -> ImageCheckpointMetadata:
    """Atomically save ``state_dict`` only; return hashed metadata."""
    torch = _require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(state, tmp_path)
    size = tmp_path.stat().st_size
    if max_bytes is not None and size > max_bytes:
        tmp_path.unlink(missing_ok=True)
        raise ImageTrainingError(
            f"Checkpoint of {size} bytes exceeds the limit of {max_bytes} bytes."
        )
    os.replace(tmp_path, path)
    return ImageCheckpointMetadata(
        filename=path.name,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        architecture=architecture,  # type: ignore[arg-type]
        class_names=list(class_names),
        epoch=epoch,
        best_metric_name=best_metric_name,
        best_metric_value=best_metric_value,
    )


def load_checkpoint(
    model: Any,
    path: Path,
    *,
    expected_sha256: str | None = None,
    device: str = "cpu",
) -> None:
    """Restore a state_dict checkpoint with ``weights_only=True``."""
    torch = _require_torch()
    if path.stat().st_size > settings.IMAGE_TRAIN_MAX_CHECKPOINT_MB * 1024 * 1024:
        raise ImageTrainingError("Checkpoint exceeds the configured size limit.")
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ImageTrainingError("Checkpoint SHA-256 does not match its metadata.")
    state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, dict):
        raise ImageTrainingError("Checkpoint is not a state_dict.")
    model.load_state_dict(state)


def resume_checkpoint_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name("resume.pt")


def _rng_state() -> dict[str, Any]:
    torch = _require_torch()
    state: dict[str, Any] = {
        "python": [list(part) if isinstance(part, tuple) else part for part in random.getstate()],
        "torch": torch.get_rng_state(),
    }
    try:
        import numpy as np
        name, keys, pos, has_gauss, cached = np.random.get_state()
        state["numpy"] = {"name": name, "keys": keys.tolist(), "pos": int(pos),
                          "has_gauss": int(has_gauss), "cached_gaussian": float(cached)}
    except ImportError:
        pass
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    torch = _require_torch()
    python_state = state.get("python")
    if isinstance(python_state, list) and len(python_state) == 3:
        random.setstate((python_state[0], tuple(python_state[1]), python_state[2]))
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"].cpu())
    numpy_state = state.get("numpy")
    if isinstance(numpy_state, dict):
        try:
            import numpy as np
            np.random.set_state((numpy_state["name"], np.array(numpy_state["keys"], dtype=np.uint32),
                                 numpy_state["pos"], numpy_state["has_gauss"],
                                 numpy_state["cached_gaussian"]))
        except ImportError:
            pass
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_resume_checkpoint(path: Path, *, model, optimizer, epoch: int,
                           global_step: int, config: ImageTrainingConfig,
                           class_names: Sequence[str], history: list[EpochRecord],
                           stopper: EarlyStopper, best_checkpoint,
                           split_provenance: dict) -> dict[str, Any]:
    """Atomically persist full resumable training state beside best.pt."""
    torch = _require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "melyron_image_resume_v1",
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": {"type": "constant", "learning_rate": config.learning_rate},
        "epoch": epoch, "next_epoch": epoch + 1, "global_step": global_step,
        "config": config.model_dump(mode="json"), "class_names": list(class_names),
        "dataset_fingerprint": config.dataset_fingerprint,
        "preprocessing": config.preprocessing.model_dump(mode="json"),
        "history": [record.as_dict() for record in history],
        "early_stopping": {"best_value": stopper.best_value, "best_epoch": stopper.best_epoch,
                           "epochs_without_improvement": stopper.epochs_without_improvement,
                           "monitor_metric": getattr(
                               stopper, "monitor_metric", None
                           )},
        "best_checkpoint": best_checkpoint.model_dump(mode="json") if best_checkpoint else None,
        "split_provenance": split_provenance, "rng_state": _rng_state(),
    }
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, tmp)
        size = tmp.stat().st_size
        max_bytes = settings.IMAGE_TRAIN_MAX_CHECKPOINT_MB * 1024 * 1024 * 2
        if size > max_bytes:
            raise ImageTrainingError(
                f"Resume checkpoint of {size} bytes exceeds the limit "
                f"of {max_bytes} bytes.")
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    metadata = {"filename": path.name, "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size, "epoch": epoch,
                "next_epoch": epoch + 1, "global_step": global_step,
                "split_assignment_fingerprint": (
                    split_provenance.get("splits", {}).get(
                        "assignment_fingerprint")
                    if isinstance(split_provenance, dict) else None)}
    # Metadata published atomically after the checkpoint it describes.
    meta_path = path.with_suffix(".json")
    fd, meta_tmp = tempfile.mkstemp(dir=path.parent, prefix=".resume-meta-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(metadata, indent=2))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(meta_tmp, meta_path)
    except BaseException:
        Path(meta_tmp).unlink(missing_ok=True)
        raise
    return metadata


def load_resume_checkpoint(path: Path, *, config: ImageTrainingConfig,
                           class_names: Sequence[str],
                           split_provenance: dict | None = None) -> dict[str, Any]:
    torch = _require_torch()
    if not path.is_file():
        raise ImageTrainingError("Resume checkpoint is missing.")
    if path.stat().st_size > settings.IMAGE_TRAIN_MAX_CHECKPOINT_MB * 1024 * 1024 * 2:
        raise ImageTrainingError("Resume checkpoint exceeds the size limit.")
    metadata_path = path.with_suffix(".json")
    if not metadata_path.is_file():
        # No integrity record: refuse rather than load unverified
        # state (CR3-16).  weights_only=True limits code execution,
        # not training on tampered weights/history.
        raise ImageTrainingError(
            "Resume checkpoint metadata is missing; integrity cannot "
            "be verified, so resume is refused.")
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ImageTrainingError("Resume checkpoint metadata is corrupted.") from exc
        if metadata.get("sha256") != sha256_file(path):
            raise ImageTrainingError("Resume checkpoint SHA-256 does not match its metadata.")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ImageTrainingError("Resume checkpoint is corrupted or incompatible.") from exc
    if not isinstance(payload, dict) or payload.get("format") != "melyron_image_resume_v1":
        raise ImageTrainingError("Resume checkpoint format is incompatible.")
    if payload.get("class_names") != list(class_names):
        raise ImageTrainingError("Resume checkpoint class mapping does not match the dataset.")
    if payload.get("dataset_fingerprint") != config.dataset_fingerprint:
        raise ImageTrainingError("Resume checkpoint dataset fingerprint does not match.")
    # ML-18: compare the full config dump, not a hand-picked subset.
    # Learning rate, batch size, freeze epochs, splits, augmentation
    # etc. all shape the resumed run; silently resuming under changed
    # values would produce a run that matches neither config.  The
    # saved dump is re-validated first so fields added since the
    # checkpoint was written take their defaults instead of failing
    # every older resume.  Only differing key names are reported —
    # values (e.g. a group manifest) never leak into the error.
    saved = payload.get("config") or {}
    try:
        saved_dump = ImageTrainingConfig.model_validate(saved).model_dump(
            mode="json"
        )
    except Exception as exc:
        raise ImageTrainingError(
            "Resume checkpoint config is invalid; resume is refused."
        ) from exc
    current_dump = config.model_dump(mode="json")
    if saved_dump != current_dump:
        differing = sorted(
            key for key in set(saved_dump) | set(current_dump)
            if saved_dump.get(key) != current_dump.get(key)
        )
        raise ImageTrainingError(
            "Resume checkpoint config does not match the run config "
            f"(differing fields: {', '.join(differing)}); resume with "
            "the original config or start a new run."
        )
    # Payload shape validation (CR3-16): history/next_epoch/stopper
    # drive the resumed run and must be sane.
    next_epoch = payload.get("next_epoch")
    if not isinstance(next_epoch, int) or not 0 < next_epoch <= config.epochs:
        raise ImageTrainingError("Resume checkpoint next_epoch is invalid.")
    history = payload.get("history")
    if not isinstance(history, list) or len(history) > config.epochs:
        raise ImageTrainingError("Resume checkpoint history is invalid.")
    for row in history:
        if not isinstance(row, dict) or not isinstance(row.get("epoch"), int):
            raise ImageTrainingError("Resume checkpoint history is invalid.")
    early = payload.get("early_stopping")
    if early is not None and not isinstance(early, dict):
        raise ImageTrainingError("Resume checkpoint early-stopping state is invalid.")
    if split_provenance is not None:
        saved_split = payload.get("split_provenance") or {}
        saved_fp = (saved_split.get("splits", {}) or {}).get(
            "assignment_fingerprint") or saved_split.get("assignment_fingerprint")
        current_fp = (split_provenance.get("splits", {}) or {}).get(
            "assignment_fingerprint") or split_provenance.get(
                "assignment_fingerprint")
        if saved_fp and current_fp and saved_fp != current_fp:
            raise ImageTrainingError(
                "Resume checkpoint split assignment does not match the "
                "recomputed split; refusing to resume on different data.")
    return payload


def effective_dataloader_workers(requested: int) -> int:
    """Clamp DataLoader workers to what this process may spawn.

    Celery prefork workers are daemonic processes, and daemonic
    processes may not have children, so any ``num_workers > 0`` makes
    image training fail outright under the default worker pool.
    Loading then happens in-process (0); non-daemonic contexts keep
    the requested parallelism. Desktop is always in-process: the
    frozen Windows sidecar's solo/thread Celery pools are not
    daemonic, but DataLoader workers would re-execute the sidecar
    binary via multiprocessing spawn and hang or fail.
    """
    if requested <= 0:
        return 0
    if is_desktop_local(settings):
        return 0
    if multiprocessing.current_process().daemon:
        return 0
    return requested


def train_drop_last(train_size: int, batch_size: int) -> bool:
    """Drop a final single-sample training batch (BatchNorm cannot
    train on one sample per channel); shuffling rotates which sample
    is omitted each epoch."""
    return batch_size > 1 and train_size > batch_size and (
        train_size % batch_size == 1
    )


def seed_worker(worker_id: int, base_seed: int = 0) -> None:
    """ML-19: seed every RNG a DataLoader worker might draw from.

    Augmentation transforms run inside workers; without an explicit
    ``worker_init_fn`` their randomness depends on fork timing and
    worker count, so the same seed does not reproduce the same run.
    """
    worker_seed = (int(base_seed) + int(worker_id)) % (2**31 - 1)
    random.seed(worker_seed)
    try:
        import numpy as np

        np.random.seed(worker_seed % (2**32))
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(worker_seed)
    except ImportError:
        pass


def make_loader(dataset: Any, *, batch_size: int, shuffle: bool, seed: int,
                 num_workers: int, drop_last: bool = False):
    torch = _require_torch()
    from functools import partial

    from torch.utils.data import DataLoader

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=effective_dataloader_workers(num_workers),
        generator=generator if shuffle else None,
        drop_last=drop_last,
        worker_init_fn=partial(seed_worker, base_seed=int(seed)),
    )


def _run_epoch(model, loader, *, device, criterion, optimizer=None,
               should_cancel=None, architecture=None,
               backbone_frozen=False, deadline: float | None = None,
               ) -> tuple[float, float, int, float]:
    torch = _require_torch()
    training = optimizer is not None
    model.train(training)
    if training and backbone_frozen and architecture:
        # model.train() re-enables BatchNorm updates; restore frozen BN.
        set_backbone_frozen(model, architecture, True)
    total_loss = 0.0
    correct = 0
    seen = 0
    epoch_true: list[int] = []
    epoch_pred: list[int] = []
    num_classes = 0
    for inputs, targets in loader:
        if should_cancel is not None and should_cancel():
            raise TrainingCancelled("Cancellation requested during training.")
        if deadline is not None and time.monotonic() > deadline:
            # Runtime ceiling enforced inside the epoch, not only at
            # epoch boundaries (CR3-15).
            raise ImageTrainingError(
                "Training exceeded its runtime limit during an epoch.")
        inputs = inputs.to(device)
        targets = targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(inputs)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        batch = int(targets.shape[0])
        total_loss += float(loss.detach().cpu()) * batch
        predictions = logits.argmax(dim=1)
        correct += int((predictions == targets).sum().cpu())
        epoch_true.extend(int(value) for value in targets.detach().cpu())
        epoch_pred.extend(int(value) for value in predictions.detach().cpu())
        num_classes = max(num_classes, int(logits.shape[1]))
        seen += batch
    if seen == 0:
        raise ImageTrainingError("A data split produced no batches.")
    return (
        total_loss / seen,
        correct / seen,
        seen,
        macro_f1_score(epoch_true, epoch_pred, num_classes),
    )


def collect_predictions(model, loader, *, device: str,
                        should_cancel=None,
                        deadline: float | None = None,
                        ) -> tuple[list[int], list[list[float]]]:
    """Return ``(y_true, y_prob)`` for an evaluation loader.

    Probabilities accumulate as float32 arrays (not Python float
    lists) and cancellation/deadline are polled per batch (CR3-15/17).
    """
    torch = _require_torch()
    import numpy as np

    model.eval()
    y_true: list[int] = []
    chunks: list[Any] = []
    with torch.no_grad():
        for inputs, targets in loader:
            if should_cancel is not None and should_cancel():
                raise TrainingCancelled(
                    "Cancellation requested during evaluation.")
            if deadline is not None and time.monotonic() > deadline:
                raise ImageTrainingError(
                    "Evaluation exceeded its runtime limit.")
            logits = model(inputs.to(device))
            chunks.append(
                torch.softmax(logits, dim=1).cpu().numpy().astype("float32"))
            y_true.extend(int(value) for value in targets)
    if not chunks:
        return [], []
    matrix = np.concatenate(chunks, axis=0)
    return y_true, matrix.tolist()


def train_image_classifier(
    *,
    items: Sequence[ManifestImage],
    images_root: Path,
    class_names: Sequence[str],
    config: ImageTrainingConfig,
    checkpoint_path: Path,
    device: str = "cpu",
    effective_batch_size: int | None = None,
    num_workers: int = 0,
    limits: ImageTrainingLimits | None = None,
    on_epoch: Callable[[EpochRecord], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    split_result: SplitResult | None = None,
    device_info: dict[str, Any] | None = None,
    resume_from: Path | None = None,
) -> TrainingResult:
    """Train end-to-end and persist the best state_dict checkpoint."""
    torch = _require_torch()
    limits = limits or ImageTrainingLimits.from_settings()
    validate_training_config(
        config, class_names=class_names, total_images=len(items), limits=limits
    )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ImageTrainingError(
            "CUDA was requested but is not available on this worker."
        )
    batch_size = effective_batch_size or config.batch_size
    if batch_size < 1 or batch_size > limits.max_batch_size:
        raise ImageTrainingError(f"Invalid effective batch size {batch_size}.")
    workers = effective_dataloader_workers(
        max(0, min(num_workers, limits.max_dataloader_workers))
    )

    seeded = seed_everything(
        config.seed, deterministic=config.deterministic_algorithms
    )
    config_warnings = training_config_warnings(config)
    for warning in config_warnings:
        logger.warning("Image training config warning: %s", warning)
    splits = split_result or split_images(items, config.splits, class_names)
    if not splits.splits["train"]:
        raise ImageTrainingError("Training split is empty.")
    has_val = bool(splits.splits["val"])
    # ML-12: checkpoint selection and early stopping monitor the
    # declared selection metric (macro-F1), not validation loss.
    monitor_name = "val_macro_f1" if has_val else "train_macro_f1"

    train_dataset = ImageClassificationDataset(
        splits.splits["train"],
        images_root=images_root,
        class_names=class_names,
        transform=build_train_transform(config.preprocessing),
    )
    val_dataset = (
        ImageClassificationDataset(
            splits.splits["val"],
            images_root=images_root,
            class_names=class_names,
            transform=build_eval_transform(config.preprocessing),
        )
        if has_val
        else None
    )

    model, pretrained_info = build_model(
        config.architecture,
        len(class_names),
        pretrained=config.pretrained,
        pretrained_weights=config.pretrained_weights,
    )
    model.to(device)
    resume_payload = None
    start_epoch = 0
    global_step = 0
    if resume_from is not None:
        resume_payload = load_resume_checkpoint(
            resume_from, config=config, class_names=class_names,
            split_provenance=preprocessing_provenance(
                config.preprocessing, splits))
        try:
            model.load_state_dict(resume_payload["model_state_dict"])
        except Exception as exc:
            raise ImageTrainingError("Resume checkpoint model state is incompatible.") from exc
        start_epoch = int(resume_payload["next_epoch"])
        global_step = int(resume_payload.get("global_step") or 0)
        if start_epoch >= config.epochs:
            raise ImageTrainingError("Resume checkpoint already completed all configured epochs.")

    absent = [name for name in class_names
              if splits.counts["train"][name] == 0]
    if absent:
        raise ImageTrainingError(
            f"Class(es) {absent} have no training images in this split; "
            "adjust ratios/strategy so every class can be learned.")
    class_weights = None
    if config.class_weighting == "balanced":
        counts = [
            splits.counts["train"][name] for name in class_names
        ]
        class_weights = balanced_class_weights(counts)
    criterion = build_loss(config, class_weights)
    if class_weights:
        criterion = criterion.to(device) if hasattr(criterion, "to") else criterion

    stopper = EarlyStopper(
        config.early_stopping_patience, config.early_stopping_min_delta,
        higher_is_better=True,
    )
    stopper.monitor_metric = monitor_name  # type: ignore[attr-defined]
    history: list[EpochRecord] = []
    best_checkpoint: ImageCheckpointMetadata | None = None
    if resume_payload is not None:
        history = [EpochRecord(**row) for row in resume_payload.get("history", [])]
        early = resume_payload.get("early_stopping") or {}
        if early.get("monitor_metric") != monitor_name:
            raise ImageTrainingError(
                "Resume checkpoint was recorded under a different "
                "checkpoint-selection metric; refusing to resume."
            )
        stopper.best_value = early.get("best_value")
        stopper.best_epoch = early.get("best_epoch")
        stopper.epochs_without_improvement = int(early.get("epochs_without_improvement") or 0)
        if resume_payload.get("best_checkpoint"):
            best_checkpoint = ImageCheckpointMetadata.model_validate(
                resume_payload["best_checkpoint"])
        _restore_rng_state(resume_payload.get("rng_state") or {})
        if best_checkpoint is not None and resume_from is not None:
            # Filename must be a plain name inside the resume dir, and
            # the recorded SHA must match before copying (CR3-16) —
            # never re-hash whatever happens to be there into trust.
            if Path(best_checkpoint.filename).name != best_checkpoint.filename:
                raise ImageTrainingError(
                    "Resume checkpoint best-checkpoint filename is invalid.")
            previous_best = resume_from.with_name(best_checkpoint.filename)
            if previous_best.is_file() and previous_best.resolve() != checkpoint_path.resolve():
                if sha256_file(previous_best) != best_checkpoint.sha256:
                    raise ImageTrainingError(
                        "Previous best checkpoint failed its SHA-256 check.")
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(previous_best, checkpoint_path)
    stopped_early = False
    started = time.monotonic()
    current_frozen: bool | None = None
    # One optimizer for the whole run (fixed backbone/head groups);
    # freeze/unfreeze only toggles requires_grad, so resume state has
    # the same shape on both sides of the unfreeze boundary and head
    # momentum survives it.
    optimizer = build_optimizer(model, config, config.architecture)
    if resume_payload is not None:
        optimizer_state = resume_payload.get("optimizer_state_dict")
        if optimizer_state is not None:
            try:
                load_optimizer_state(
                    optimizer, optimizer_state,
                    model=model, architecture=config.architecture,
                )
            except ImageTrainingError:
                raise
            except Exception as exc:
                raise ImageTrainingError(
                    "Resume checkpoint optimizer state is incompatible.") from exc

    for epoch in range(start_epoch, config.epochs):
        if should_cancel is not None and should_cancel():
            raise TrainingCancelled("Cancellation requested before epoch start.")
        if time.monotonic() - started > limits.max_runtime_seconds:
            raise ImageTrainingError(
                f"Training exceeded the runtime limit of "
                f"{limits.max_runtime_seconds} seconds."
            )
        frozen = backbone_frozen_for_epoch(config, epoch)
        if frozen != current_frozen:
            set_backbone_frozen(model, config.architecture, frozen)
            current_frozen = frozen
        epoch_started = time.monotonic()
        train_loader = make_loader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            seed=config.seed + epoch,
            num_workers=workers,
            drop_last=train_drop_last(
                len(splits.splits["train"]), batch_size
            ),
        )
        train_loss, train_accuracy, _, train_macro_f1 = _run_epoch(
            model, train_loader, device=device, criterion=criterion,
            optimizer=optimizer, should_cancel=should_cancel,
            architecture=config.architecture, backbone_frozen=frozen,
            deadline=started + limits.max_runtime_seconds,
        )
        val_loss = val_accuracy = val_macro_f1 = None
        if val_dataset is not None:
            val_loader = make_loader(
                val_dataset, batch_size=batch_size, shuffle=False,
                seed=config.seed, num_workers=workers,
            )
            val_loss, val_accuracy, _, val_macro_f1 = _run_epoch(
                model, val_loader, device=device, criterion=criterion,
                should_cancel=should_cancel,
                deadline=started + limits.max_runtime_seconds,
            )
        monitor_value = val_macro_f1 if has_val else train_macro_f1
        assert monitor_value is not None
        improved, should_stop = stopper.update(epoch, monitor_value)
        record = EpochRecord(
            epoch=epoch,
            train_loss=train_loss,
            train_accuracy=train_accuracy,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            learning_rate=config.learning_rate,
            train_macro_f1=train_macro_f1,
            val_macro_f1=val_macro_f1,
            backbone_frozen=frozen,
            duration_seconds=time.monotonic() - epoch_started,
            is_best=improved,
        )
        history.append(record)
        global_step += max(1, (len(splits.splits["train"]) + batch_size - 1) // batch_size)
        if improved:
            best_checkpoint = save_checkpoint(
                model,
                checkpoint_path,
                architecture=config.architecture,
                class_names=class_names,
                epoch=epoch,
                best_metric_name=monitor_name,
                best_metric_value=monitor_value,
                max_bytes=limits.max_checkpoint_bytes,
            )
        save_resume_checkpoint(
            resume_checkpoint_path(checkpoint_path), model=model, optimizer=optimizer,
            epoch=epoch, global_step=global_step, config=config,
            class_names=class_names, history=history, stopper=stopper,
            best_checkpoint=best_checkpoint, split_provenance=splits.provenance(),
        )
        if on_epoch is not None:
            on_epoch(record)
        if should_stop:
            stopped_early = True
            break

    if best_checkpoint is None or stopper.best_epoch is None:
        raise ImageTrainingError("Training produced no checkpoint.")
    # Restore best weights into the returned checkpoint's model state is
    # the caller's job via load_checkpoint; the file already holds them.
    provenance = {
        "seed": config.seed,
        "seeded": seeded,
        "architecture": config.architecture,
        "training_mode": config.training_mode,
        "pretrained": pretrained_info,
        "optimizer": config.optimizer,
        "loss": config.loss,
        "label_smoothing": config.label_smoothing,
        "class_weighting": config.class_weighting,
        "class_weights": class_weights,
        "device": device,
        "device_info": device_info,
        "requested_batch_size": config.batch_size,
        "effective_batch_size": batch_size,
        "batch_size_adjusted": batch_size != config.batch_size,
        # ML-19 disclosure: effective batch size and learning rate
        # are first-class provenance, not only buried in the config
        # dump, because both change what a seed reproduces.
        "batch_size": batch_size,
        "learning_rate": config.learning_rate,
        "deterministic_algorithms": bool(config.deterministic_algorithms),
        "dataloader_worker_seeding": "seed_plus_worker_id",
        "warnings": config_warnings,
        "dataloader_workers": workers,
        "monitor_metric": monitor_name,
        "checkpoint_selection": {
            "metric": monitor_name,
            "selection_split": "val" if has_val else "train",
            "early_stopping_patience": config.early_stopping_patience,
            "best_epoch": stopper.best_epoch,
            "best_value": stopper.best_value,
            "val_reuse_disclosure": (
                "The validation split is reused for checkpoint "
                "selection and early stopping (macro-F1), so "
                "validation metrics are selection-biased; the test "
                "split was not used for selection."
                if has_val else
                "No validation split: checkpoint selection and early "
                "stopping used training macro-F1."
            ),
        },
        "library_versions": library_versions(),
        "preprocessing": preprocessing_provenance(config.preprocessing, splits),
        "config": config.model_dump(mode="json"),
        "resumed_from_epoch": start_epoch if resume_payload is not None else None,
        "global_step": global_step,
    }
    return TrainingResult(
        history=history,
        checkpoint=best_checkpoint,
        checkpoint_path=checkpoint_path,
        best_epoch=stopper.best_epoch,
        best_metric_name=monitor_name,
        best_metric_value=float(stopper.best_value or 0.0),
        stopped_early=stopped_early,
        class_names=list(class_names),
        split_provenance=splits.provenance(),
        provenance=provenance,
        device=device,
        effective_batch_size=batch_size,
    )
