"""Image preprocessing, augmentation, and leakage-safe splits (Phase 3).

Split contract:

- stratified by class with a seeded, deterministic assignment (same
  manifest + same config => identical splits, on any machine);
- exact duplicates (same content SHA-256) are grouped and assigned to
  a single split, including cross-class duplicates, so identical bytes
  can never leak across train/val/test;
- every positive-ratio split receives at least one image per class
  when the class has enough images.

Transform contract:

- train: RGB -> RandomResizedCrop -> flip/rotation/color jitter ->
  tensor -> normalize (augmentation is train-only);
- val/test/inference: RGB -> Resize -> CenterCrop -> tensor ->
  normalize, built by the *same* function so inference preprocessing
  can never drift from evaluation preprocessing.

torch/torchvision are imported lazily inside the transform builders:
split logic and provenance stay usable (and testable) without them.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image

from app.schemas.image_classification import (
    ImagePreprocessingConfig,
    ImageSplitConfig,
)

SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class ManifestImage:
    relative_path: str
    class_name: str
    sha256: str


@dataclass
class SplitResult:
    splits: dict[str, list[ManifestImage]]
    class_names: list[str]
    config: ImageSplitConfig
    # counts[split][class_name]
    counts: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def assignment_fingerprint(self) -> str:
        """Stable hash of the full assignment, for run provenance."""
        lines = sorted(
            f"{split}\0{item.relative_path}\0{item.sha256}"
            for split, items in self.splits.items()
            for item in items
        )
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()

    def provenance(self) -> dict[str, Any]:
        return {
            "seed": self.config.seed,
            "ratios": {
                "train": self.config.train_ratio,
                "val": self.config.val_ratio,
                "test": self.config.test_ratio,
            },
            "stratify": self.config.stratify,
            "group_duplicates": self.config.group_duplicates,
            "class_names": list(self.class_names),
            "counts": {split: dict(self.counts[split]) for split in SPLIT_NAMES},
            "assignment_fingerprint": self.assignment_fingerprint,
        }


def manifest_images(manifest: dict[str, Any]) -> list[ManifestImage]:
    """Parse manifest dicts (Phase 2) into typed items, validating shape."""
    items: list[ManifestImage] = []
    for entry in manifest.get("images", []):
        if not isinstance(entry, dict):
            raise ValueError("Image manifest entry is invalid.")
        relative_path = str(entry.get("relative_path") or "")
        class_name = str(entry.get("class_name") or "")
        sha256 = str(entry.get("sha256") or "")
        if (
            not relative_path
            or relative_path.startswith("/")
            or ".." in Path(relative_path).parts
            or not class_name
            or len(sha256) != 64
        ):
            raise ValueError(f"Image manifest entry is invalid: {relative_path!r}")
        items.append(
            ManifestImage(
                relative_path=relative_path, class_name=class_name, sha256=sha256
            )
        )
    if not items:
        raise ValueError("Image manifest contains no images.")
    return items


def _class_targets(count: int, ratios: dict[str, float]) -> dict[str, int]:
    """Per-class split targets: >=1 per positive split when possible."""
    positive = [name for name in SPLIT_NAMES if ratios[name] > 0]
    targets = {name: 0 for name in SPLIT_NAMES}
    if count <= 0:
        return targets
    remaining = count
    if count >= len(positive):
        for name in positive:
            targets[name] = 1
        remaining -= len(positive)
    # Largest-remainder distribution of the rest, deterministic ties
    # broken by SPLIT_NAMES order.
    raw = {name: remaining * ratios[name] for name in positive}
    for name in positive:
        targets[name] += int(raw[name])
    leftover = count - sum(targets.values())
    by_remainder = sorted(
        positive,
        key=lambda name: (-(raw[name] - int(raw[name])), SPLIT_NAMES.index(name)),
    )
    index = 0
    while leftover > 0:
        targets[by_remainder[index % len(by_remainder)]] += 1
        leftover -= 1
        index += 1
    return targets


def split_images(
    items: Sequence[ManifestImage],
    config: ImageSplitConfig,
    class_names: Sequence[str] | None = None,
) -> SplitResult:
    """Deterministic stratified split with duplicate grouping."""
    if not items:
        raise ValueError("Cannot split an empty image dataset.")
    classes = list(class_names) if class_names else sorted({i.class_name for i in items})
    if len(classes) < 2:
        raise ValueError("Image classification needs at least 2 classes.")
    unknown = {item.class_name for item in items} - set(classes)
    if unknown:
        raise ValueError(f"Manifest contains unknown classes: {sorted(unknown)}")

    ratios = {
        "train": config.train_ratio,
        "val": config.val_ratio,
        "test": config.test_ratio,
    }
    class_counts = {name: 0 for name in classes}
    for item in items:
        class_counts[item.class_name] += 1
    targets = {
        name: _class_targets(class_counts[name], ratios) for name in classes
    }
    # remaining[class][split]
    remaining = {name: dict(targets[name]) for name in classes}

    # Group duplicates by content hash (or singletons when disabled).
    groups: dict[str, list[ManifestImage]] = {}
    for item in items:
        key = item.sha256 if config.group_duplicates else item.relative_path
        groups.setdefault(key, []).append(item)

    def seeded_order(key: str) -> str:
        return hashlib.sha256(f"{config.seed}\0{key}".encode("utf-8")).hexdigest()

    def group_key(group: list[ManifestImage]) -> str:
        first = group[0]
        return seeded_order(
            first.sha256 if config.group_duplicates else first.relative_path
        )

    ordered_groups = sorted(groups.values(), key=group_key)
    # Cross-class groups first: they constrain several classes at once.
    ordered_groups.sort(
        key=lambda g: 0 if len({i.class_name for i in g}) > 1 else 1
    )

    splits: dict[str, list[ManifestImage]] = {name: [] for name in SPLIT_NAMES}
    for group in ordered_groups:
        group_classes = [item.class_name for item in group]

        def deficit(split: str) -> float:
            # Normalized remaining need across the group's classes.
            score = 0.0
            for class_name in group_classes:
                target = targets[class_name][split]
                if target > 0:
                    score += remaining[class_name][split] / target
                elif ratios[split] > 0:
                    score -= 1.0
            return score

        candidates = [name for name in SPLIT_NAMES if ratios[name] > 0]
        chosen = max(
            candidates,
            key=lambda split: (deficit(split), -SPLIT_NAMES.index(split)),
        )
        splits[chosen].extend(group)
        for item in group:
            remaining[item.class_name][chosen] -= 1

    for split in SPLIT_NAMES:
        splits[split].sort(key=lambda item: item.relative_path)
    counts = {
        split: {
            name: sum(1 for item in splits[split] if item.class_name == name)
            for name in classes
        }
        for split in SPLIT_NAMES
    }
    return SplitResult(
        splits=splits, class_names=classes, config=config, counts=counts
    )


def convert_to_rgb(image: Image.Image) -> Image.Image:
    """Module-level (picklable for DataLoader workers) RGB conversion."""
    return image.convert("RGB")


def _interpolation_mode(name: str):
    from torchvision.transforms import InterpolationMode

    return {
        "bilinear": InterpolationMode.BILINEAR,
        "bicubic": InterpolationMode.BICUBIC,
        "nearest": InterpolationMode.NEAREST,
    }[name]


def build_train_transform(config: ImagePreprocessingConfig):
    """Augmenting training transform (never used for inference)."""
    from torchvision import transforms

    augmentation = config.augmentation
    interpolation = _interpolation_mode(config.interpolation)
    return transforms.Compose(
        [
            transforms.Lambda(convert_to_rgb),
            transforms.RandomResizedCrop(
                config.image_size,
                scale=(augmentation.random_resized_crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
                interpolation=interpolation,
            ),
            transforms.RandomHorizontalFlip(p=augmentation.horizontal_flip_p),
            transforms.RandomRotation(augmentation.rotation_degrees),
            transforms.ColorJitter(
                brightness=augmentation.color_jitter_brightness,
                contrast=augmentation.color_jitter_contrast,
                saturation=augmentation.color_jitter_saturation,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=list(config.normalize_mean), std=list(config.normalize_std)
            ),
        ]
    )


def build_eval_transform(config: ImagePreprocessingConfig):
    """Deterministic val/test transform."""
    from torchvision import transforms

    interpolation = _interpolation_mode(config.interpolation)
    resize_size = int(round(config.image_size * 1.14))
    return transforms.Compose(
        [
            transforms.Lambda(convert_to_rgb),
            transforms.Resize(resize_size, interpolation=interpolation),
            transforms.CenterCrop(config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=list(config.normalize_mean), std=list(config.normalize_std)
            ),
        ]
    )


def build_inference_transform(config: ImagePreprocessingConfig):
    """Inference preprocessing — identical to evaluation by construction."""
    return build_eval_transform(config)


def preprocessing_provenance(
    config: ImagePreprocessingConfig, split_result: SplitResult
) -> dict[str, Any]:
    """Snapshot stored with the run config for reproducibility."""
    return {
        "image_size": config.image_size,
        "normalize_mean": list(config.normalize_mean),
        "normalize_std": list(config.normalize_std),
        "interpolation": config.interpolation,
        "augmentation": config.augmentation.model_dump(mode="json"),
        "train_transform": [
            "rgb",
            "random_resized_crop",
            "random_horizontal_flip",
            "random_rotation",
            "color_jitter",
            "to_tensor",
            "normalize",
        ],
        "eval_transform": [
            "rgb",
            "resize",
            "center_crop",
            "to_tensor",
            "normalize",
        ],
        "splits": split_result.provenance(),
    }


class ImageClassificationDataset:
    """Map-style dataset over manifest items (DataLoader-compatible).

    Duck-typed instead of subclassing ``torch.utils.data.Dataset`` so
    importing this module never requires torch; DataLoader accepts any
    object with ``__len__``/``__getitem__``.
    """

    def __init__(
        self,
        items: Sequence[ManifestImage],
        *,
        images_root: Path,
        class_names: Sequence[str],
        transform=None,
    ) -> None:
        self.items = list(items)
        self.images_root = Path(images_root)
        self.class_names = list(class_names)
        self.class_to_index = {name: i for i, name in enumerate(self.class_names)}
        self.transform = transform
        for item in self.items:
            if item.class_name not in self.class_to_index:
                raise ValueError(f"Unknown class {item.class_name!r} in dataset.")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        path = (self.images_root / item.relative_path).resolve()
        root = self.images_root.resolve()
        if root not in path.parents:
            raise ValueError(f"Image path escapes the dataset: {item.relative_path!r}")
        with Image.open(path) as image:
            loaded = image.copy()
        if self.transform is not None:
            loaded = self.transform(loaded)
        return loaded, self.class_to_index[item.class_name]


def seed_everything(seed: int) -> dict[str, Any]:
    """Seed python/numpy/torch RNGs; report what was actually seeded."""
    random.seed(seed)
    seeded: dict[str, Any] = {"seed": seed, "python": True, "numpy": False,
                              "torch": False, "cuda": False}
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
        seeded["numpy"] = True
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        seeded["torch"] = True
        seeded["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            seeded["cuda"] = True
    except ImportError:
        pass
    return seeded


def library_versions() -> dict[str, str]:
    """Versions recorded in model provenance (missing libs omitted)."""
    versions: dict[str, str] = {}
    for module_name in ("torch", "torchvision", "PIL", "numpy"):
        try:
            module = __import__(module_name)
            versions[module_name.lower()] = str(getattr(module, "__version__", "?"))
        except ImportError:
            continue
    return versions


def iter_split_items(result: SplitResult, split: str) -> Iterable[ManifestImage]:
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {split!r}.")
    return result.splits[split]
