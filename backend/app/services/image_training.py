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
  The best epoch (lowest validation loss, or training loss when there
  is no validation split) is the checkpoint that survives.
- Early stopping monitors the same metric with configurable patience
  and min-delta.
- torch/torchvision are imported lazily; config validation, class
  weights, early stopping, and provenance stay usable without them.
  Cancellation is cooperative: ``should_cancel`` is polled per batch.
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from app.config.settings import settings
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


class EarlyStopper:
    """Patience/min-delta early stopping on a lower-is-better metric."""

    def __init__(self, patience: int | None, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self.epochs_without_improvement = 0

    def update(self, epoch: int, value: float) -> tuple[bool, bool]:
        """Return ``(improved, should_stop)`` for this epoch's metric."""
        if not math.isfinite(value):
            raise ImageTrainingError(f"Non-finite training metric: {value!r}")
        improved = (
            self.best_value is None or value < self.best_value - self.min_delta
        )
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_accuracy": self.train_accuracy,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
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
    except Exception as exc:  # download/cache failure: documented fallback
        if not pretrained:
            raise
        info["fallback_reason"] = f"{type(exc).__name__}: {exc}"[:500]
        model = builder(weights=None)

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
        if module.__class__.__name__.startswith("BatchNorm") and id(module) not in head_module_ids:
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


def build_optimizer(model: Any, config: ImageTrainingConfig):
    torch = _require_torch()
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
    tmp_path = path.with_suffix(path.suffix + ".tmp")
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
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ImageTrainingError("Checkpoint SHA-256 does not match its metadata.")
    state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, dict):
        raise ImageTrainingError("Checkpoint is not a state_dict.")
    model.load_state_dict(state)


def make_loader(dataset: Any, *, batch_size: int, shuffle: bool, seed: int,
                 num_workers: int):
    torch = _require_torch()
    from torch.utils.data import DataLoader

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator if shuffle else None,
        drop_last=False,
    )


def _run_epoch(model, loader, *, device, criterion, optimizer=None,
               should_cancel=None, architecture=None,
               backbone_frozen=False) -> tuple[float, float, int]:
    torch = _require_torch()
    training = optimizer is not None
    model.train(training)
    if training and backbone_frozen and architecture:
        # model.train() re-enables BatchNorm updates; restore frozen BN.
        set_backbone_frozen(model, architecture, True)
    total_loss = 0.0
    correct = 0
    seen = 0
    for inputs, targets in loader:
        if should_cancel is not None and should_cancel():
            raise TrainingCancelled("Cancellation requested during training.")
        inputs = inputs.to(device)
        targets = targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(inputs)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
        batch = int(targets.shape[0])
        total_loss += float(loss.detach().cpu()) * batch
        correct += int((logits.argmax(dim=1) == targets).sum().cpu())
        seen += batch
    if seen == 0:
        raise ImageTrainingError("A data split produced no batches.")
    return total_loss / seen, correct / seen, seen


def collect_predictions(model, loader, *, device: str) -> tuple[list[int], list[list[float]]]:
    """Return ``(y_true, y_prob)`` for an evaluation loader."""
    torch = _require_torch()
    model.eval()
    y_true: list[int] = []
    y_prob: list[list[float]] = []
    with torch.no_grad():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            probs = torch.softmax(logits, dim=1).cpu()
            y_prob.extend([[float(value) for value in row] for row in probs])
            y_true.extend(int(value) for value in targets)
    return y_true, y_prob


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
    workers = max(0, min(num_workers, limits.max_dataloader_workers))

    seeded = seed_everything(config.seed)
    splits = split_result or split_images(items, config.splits, class_names)
    if not splits.splits["train"]:
        raise ImageTrainingError("Training split is empty.")
    has_val = bool(splits.splits["val"])
    monitor_name = "val_loss" if has_val else "train_loss"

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
        config.early_stopping_patience, config.early_stopping_min_delta
    )
    history: list[EpochRecord] = []
    best_checkpoint: ImageCheckpointMetadata | None = None
    stopped_early = False
    started = time.monotonic()
    current_frozen: bool | None = None
    optimizer = None

    for epoch in range(config.epochs):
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
            # Rebuild the optimizer so newly unfrozen params are included
            # (and frozen ones excluded) from this epoch onward.
            optimizer = build_optimizer(model, config)
            current_frozen = frozen
        assert optimizer is not None
        epoch_started = time.monotonic()
        train_loader = make_loader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            seed=config.seed + epoch,
            num_workers=workers,
        )
        train_loss, train_accuracy, _ = _run_epoch(
            model, train_loader, device=device, criterion=criterion,
            optimizer=optimizer, should_cancel=should_cancel,
            architecture=config.architecture, backbone_frozen=frozen,
        )
        val_loss = val_accuracy = None
        if val_dataset is not None:
            val_loader = make_loader(
                val_dataset, batch_size=batch_size, shuffle=False,
                seed=config.seed, num_workers=workers,
            )
            val_loss, val_accuracy, _ = _run_epoch(
                model, val_loader, device=device, criterion=criterion,
                should_cancel=should_cancel,
            )
        monitor_value = val_loss if has_val else train_loss
        assert monitor_value is not None
        improved, should_stop = stopper.update(epoch, monitor_value)
        record = EpochRecord(
            epoch=epoch,
            train_loss=train_loss,
            train_accuracy=train_accuracy,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            learning_rate=config.learning_rate,
            backbone_frozen=frozen,
            duration_seconds=time.monotonic() - epoch_started,
            is_best=improved,
        )
        history.append(record)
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
        "dataloader_workers": workers,
        "monitor_metric": monitor_name,
        "library_versions": library_versions(),
        "preprocessing": preprocessing_provenance(config.preprocessing, splits),
        "config": config.model_dump(mode="json"),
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
