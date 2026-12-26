"""Image preprocessing, augmentation, and leakage-safe splits (Phase 3).

Split contract:

- stratified by class with a seeded, deterministic assignment (same
  manifest + same config => identical splits, on any machine);
- exact duplicates (same content SHA-256) are grouped and assigned to
  a single split, including cross-class duplicates, so identical bytes
  can never leak across train/val/test; group/time strategies link
  groups transitively with union-find over shared hashes, time
  positions a duplicate component by its earliest dated member, and
  wholly undated time components join train only (undated duplicates
  of dated images follow their component);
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
import re
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageOps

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
    source_split: str | None = None
    original_path: str | None = None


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
            "strategy": self.config.strategy,
            "group_by": self.config.group_by,
            "group_duplicates": self.config.group_duplicates,
            "duplicate_grouping": (
                "union_find_exact_hash" if self.config.group_duplicates
                else "disabled"
            ),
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
                relative_path=relative_path, class_name=class_name, sha256=sha256,
                source_split=entry.get("source_split"),
                original_path=entry.get("original_path"),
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



def _finish_split(splits, classes, config):
    for split in SPLIT_NAMES:
        splits[split].sort(key=lambda item: item.relative_path)
    counts = {
        split: {
            name: sum(1 for item in splits[split] if item.class_name == name)
            for name in classes
        }
        for split in SPLIT_NAMES
    }
    if not splits["train"]:
        raise ValueError("Split strategy produced an empty training split.")
    return SplitResult(splits=splits, class_names=classes, config=config, counts=counts)


def _split_source(items, classes, config):
    splits = {name: [] for name in SPLIT_NAMES}
    # Duplicate bytes across recorded splits move together to train.
    hash_splits: dict[str, set[str]] = {}
    for item in items:
        if item.source_split in SPLIT_NAMES:
            hash_splits.setdefault(item.sha256, set()).add(item.source_split)
    for item in items:
        target = item.source_split
        if target not in SPLIT_NAMES:
            raise ValueError(
                "source_split strategy requires recorded train/val/test folders."
            )
        if len(hash_splits.get(item.sha256, set())) > 1:
            target = "train"
        splits[target].append(item)
    if not splits["test"] and not splits["val"]:
        raise ValueError("Recorded source splits contain no validation/test images.")
    return _finish_split(splits, classes, config)


def _union_find_components(keys: list, links: Iterable[tuple]) -> dict:
    """Group ``keys`` into components linked by shared link values.

    ``links`` yields ``(key, link_value)`` pairs; keys sharing a link
    value (here: an exact-duplicate content hash) end up in one
    component, transitively — A~B and B~C put A, B, C together even
    when A and C share no hash directly.  Returns ``{root: [keys]}``
    with keys in input order.
    """
    parent = {key: key for key in keys}

    def find(key):
        root = key
        while parent[root] != root:
            root = parent[root]
        while parent[key] != root:
            parent[key], key = root, parent[key]
        return root

    first_by_link: dict = {}
    for key, link in links:
        if link in first_by_link:
            root_a, root_b = find(first_by_link[link]), find(key)
            if root_a != root_b:
                parent[root_b] = root_a
        else:
            first_by_link[link] = key
    components: dict = {}
    for key in keys:
        components.setdefault(find(key), []).append(key)
    return components


def _group_key(item, config):
    if config.group_by == "duplicate":
        return item.sha256
    if config.group_by == "source_split":
        return item.source_split or "unsplit"
    stem = Path(item.relative_path).stem
    prefix = re.split(r"[-_]", stem, maxsplit=1)[0]
    return f"{item.class_name}:{prefix}" if prefix else item.relative_path


def _split_group(items, classes, config, ratios):
    groups: dict[str, list[ManifestImage]] = {}
    for item in items:
        groups.setdefault(_group_key(item, config), []).append(item)
    if len(groups) < 3:
        raise ValueError("Group split needs at least 3 distinct groups.")
    # Duplicate hashes must never straddle groups/splits.  Union-find
    # over groups linked by a shared hash: linkage is transitive, so
    # A~B (hash 1) and B~C (hash 2) keep A, B, C in one component —
    # a per-group canonical key would split C away and leak hash 2.
    if config.group_duplicates:
        components = _union_find_components(
            list(groups),
            ((key, item.sha256) for key, group in groups.items() for item in group),
        )
    else:
        components = {key: [key] for key in groups}
    merged: dict[str, list[ManifestImage]] = {}
    for component_keys in components.values():
        canonical = min(component_keys)
        for key in component_keys:
            merged.setdefault(canonical, []).extend(groups[key])
    targets = {
        name: _class_targets(
            sum(1 for i in items if i.class_name == name), ratios
        ) for name in classes
    }
    remaining = {name: dict(targets[name]) for name in classes}
    splits = {name: [] for name in SPLIT_NAMES}
    ordered = [
        group for _canonical, group in sorted(
            merged.items(),
            key=lambda pair: hashlib.sha256(
                f"{config.seed}\0{pair[0]}".encode()
            ).hexdigest(),
        )
    ]
    for group in ordered:
        def deficit(split):
            score = 0.0
            for item in group:
                target = targets[item.class_name][split]
                if target > 0:
                    score += remaining[item.class_name][split] / target
            return score
        candidates = [n for n in SPLIT_NAMES if ratios[n] > 0]
        chosen = max(candidates, key=lambda sp: (deficit(sp), -SPLIT_NAMES.index(sp)))
        splits[chosen].extend(group)
        for item in group:
            remaining[item.class_name][chosen] -= 1
    return _finish_split(splits, classes, config)


_DATE_PATTERNS = [
    (re.compile(r"(20\d{2})[-_]?(0[1-9]|1[0-2])[-_]?([0-3]\d)"), "%Y%m%d"),
    (re.compile(r"(20\d{2})-(0[1-9]|1[0-2])-([0-3]\d)"), "%Y-%m-%d"),
]


def _filename_time(item) -> float | None:
    name = Path(item.original_path or item.relative_path).name
    for pattern, _fmt in _DATE_PATTERNS:
        match = pattern.search(name)
        if match:
            try:
                return datetime(
                    int(match.group(1)), int(match.group(2)), int(match.group(3)),
                    tzinfo=timezone.utc,
                ).timestamp()
            except ValueError:
                continue
    epoch = re.search(r"(1[5-9]\d{8}|20\d{8})", name)
    if epoch:
        value = int(epoch.group(1))
        return float(value if value < 2_000_000_000 else value / 1000)
    return None


def _split_time(items, classes, config, ratios):
    """Chronological split that exact duplicates can never straddle.

    Duplicate components (union-find over content hashes) are assigned
    as one unit, positioned by their earliest dated member — the
    content existed from that moment, so later copies follow it
    instead of leaking into a future split.  Components are walked in
    chronological order and placed in the earliest split that still
    needs one of their classes (per-class targets, so every class is
    represented); this preserves per-class chronology exactly for
    single-class components and as closely as possible for cross-class
    duplicates, which may overfill a class target by the component
    size rather than split identical bytes.

    Undated handling: an undated image that duplicates a dated one
    follows its component (splitting it into train would leak).  A
    wholly undated component joins train only — never val/test, where
    unknown-age content could be future leakage.
    """
    times = {id(item): _filename_time(item) for item in items}
    known = [item for item in items if times[id(item)] is not None]
    if len(known) < max(6, int(len(items) * 0.8)):
        raise ValueError(
            "Time split needs dates (YYYYMMDD) or epoch timestamps in "
            "filenames for at least 80% of images."
        )
    if config.group_duplicates:
        components = _union_find_components(
            list(range(len(items))),
            ((index, item.sha256) for index, item in enumerate(items)),
        )
        groups = [[items[index] for index in indices]
                  for indices in components.values()]
    else:
        groups = [[item] for item in items]

    def component_time(group) -> float | None:
        dated = [times[id(item)] for item in group
                 if times[id(item)] is not None]
        return min(dated) if dated else None

    dated_groups = []
    splits = {name: [] for name in SPLIT_NAMES}
    for group in groups:
        when = component_time(group)
        if when is None:
            splits["train"].extend(group)
        else:
            dated_groups.append((when, group))
    dated_groups.sort(
        key=lambda pair: (pair[0], min(i.relative_path for i in pair[1])))

    dated_items = [item for _when, group in dated_groups for item in group]
    targets = {
        name: _class_targets(
            sum(1 for i in dated_items if i.class_name == name), ratios)
        for name in classes
    }
    remaining = {name: dict(targets[name]) for name in classes}
    candidates = [name for name in SPLIT_NAMES if ratios[name] > 0]
    for _when, group in dated_groups:
        group_classes = {item.class_name for item in group}
        chosen = next(
            (split for split in candidates
             if any(remaining[name][split] > 0 for name in group_classes)),
            candidates[-1],
        )
        splits[chosen].extend(group)
        for item in group:
            remaining[item.class_name][chosen] -= 1
    return _finish_split(splits, classes, config)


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
    if config.strategy == "source_split":
        return _split_source(items, classes, config)
    if config.strategy == "group":
        return _split_group(items, classes, config, ratios)
    if config.strategy == "time":
        return _split_time(items, classes, config, ratios)
    class_counts = {name: 0 for name in classes}
    for item in items:
        class_counts[item.class_name] += 1
    if config.stratify:
        targets = {
            name: _class_targets(class_counts[name], ratios) for name in classes
        }
    else:
        # Non-stratified assignment targets only the global split sizes;
        # class proportions are deliberately allowed to vary.
        global_targets = _class_targets(len(items), ratios)
        targets = {
            name: {split: global_targets[split] for split in SPLIT_NAMES}
            for name in classes
        }
    # remaining[class][split] when stratified; global remaining otherwise.
    remaining = {name: dict(targets[name]) for name in classes}
    global_remaining = (
        None if config.stratify else _class_targets(len(items), ratios)
    )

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
            if global_remaining is not None:
                target = _class_targets(len(items), ratios)[split]
                return global_remaining[split] / target if target else -1.0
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
        if global_remaining is not None:
            global_remaining[chosen] -= len(group)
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
    """EXIF-correct, alpha-composite on white, then convert to RGB.

    Module-level (picklable for DataLoader workers) and shared by train,
    evaluation, and inference so orientation/transparency cannot drift.
    """
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in {"RGBA", "LA"} or (
        oriented.mode == "P" and "transparency" in oriented.info
    ):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return oriented.convert("RGB")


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
