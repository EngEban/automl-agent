"""Phase 3: preprocessing, augmentation, leakage-safe splits."""
from __future__ import annotations

import hashlib

import pytest
from PIL import Image

from app.schemas.image_classification import (
    ImagePreprocessingConfig,
    ImageSplitConfig,
)
from app.services.image_preprocessing import (
    ManifestImage,
    build_eval_transform,
    build_inference_transform,
    build_train_transform,
    manifest_images,
    preprocessing_provenance,
    seed_everything,
    split_images,
    ImageClassificationDataset,
)


def _items(per_class=20, classes=("cats", "dogs")):
    items = []
    for class_name in classes:
        for index in range(per_class):
            digest = hashlib.sha256(f"{class_name}-{index}".encode()).hexdigest()
            items.append(
                ManifestImage(
                    relative_path=f"{class_name}/{index:03d}.png",
                    class_name=class_name,
                    sha256=digest,
                )
            )
    return items


def _assignment(result):
    return {
        item.relative_path: split
        for split, items in result.splits.items()
        for item in items
    }


def test_split_is_deterministic_and_seed_sensitive():
    items = _items()
    first = split_images(items, ImageSplitConfig(seed=42))
    second = split_images(list(reversed(items)), ImageSplitConfig(seed=42))
    assert _assignment(first) == _assignment(second)
    assert first.assignment_fingerprint == second.assignment_fingerprint
    other = split_images(items, ImageSplitConfig(seed=7))
    assert _assignment(other) != _assignment(first)


def test_split_is_stratified_and_complete():
    items = _items(per_class=20)
    result = split_images(items, ImageSplitConfig(seed=42))
    assert sum(len(v) for v in result.splits.values()) == 40
    # 20/class at 0.7/0.15/0.15 -> close to 14/3/3 per class.
    for class_name in ("cats", "dogs"):
        assert result.counts["train"][class_name] == pytest.approx(14, abs=1)
        assert result.counts["val"][class_name] == pytest.approx(3, abs=1)
        assert result.counts["test"][class_name] == pytest.approx(3, abs=1)
    seen = [item.relative_path for v in result.splits.values() for item in v]
    assert len(seen) == len(set(seen))


def test_small_classes_still_reach_every_split():
    result = split_images(_items(per_class=3), ImageSplitConfig(seed=1))
    for split in ("train", "val", "test"):
        assert result.counts[split] == {"cats": 1, "dogs": 1}


def test_duplicates_never_leak_across_splits():
    items = _items(per_class=10)
    shared = hashlib.sha256(b"shared-bytes").hexdigest()
    items.append(ManifestImage("cats/dup-a.png", "cats", shared))
    items.append(ManifestImage("cats/dup-b.png", "cats", shared))
    items.append(ManifestImage("dogs/dup-c.png", "dogs", shared))  # cross-class
    for seed in range(10):
        result = split_images(items, ImageSplitConfig(seed=seed))
        homes = {
            split
            for split, group in result.splits.items()
            for item in group
            if item.sha256 == shared
        }
        assert len(homes) == 1, f"duplicate leaked across splits (seed={seed})"
        # No hash appears in two splits at all.
        hash_homes: dict[str, str] = {}
        for split, group in result.splits.items():
            for item in group:
                assert hash_homes.setdefault(item.sha256, split) == split


def test_zero_ratio_split_stays_empty_and_provenance_is_complete():
    config = ImageSplitConfig(train_ratio=0.8, val_ratio=0.2, test_ratio=0.0, seed=3)
    result = split_images(_items(per_class=10), config)
    assert result.splits["test"] == []
    provenance = preprocessing_provenance(ImagePreprocessingConfig(image_size=64), result)
    assert provenance["splits"]["seed"] == 3
    assert provenance["splits"]["assignment_fingerprint"] == result.assignment_fingerprint
    assert provenance["eval_transform"][-1] == "normalize"
    assert "random_horizontal_flip" in provenance["train_transform"]
    assert "random_horizontal_flip" not in provenance["eval_transform"]


def test_manifest_parsing_and_dataset_labels(tmp_path):
    manifest = {
        "images": [
            {"relative_path": "cats/a.png", "class_name": "cats", "sha256": "a" * 64},
            {"relative_path": "dogs/b.png", "class_name": "dogs", "sha256": "b" * 64},
        ]
    }
    items = manifest_images(manifest)
    for item in items:
        path = tmp_path / item.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (8, 8), 128).save(path)
    dataset = ImageClassificationDataset(
        items, images_root=tmp_path, class_names=["dogs", "cats"]
    )
    assert len(dataset) == 2
    image, label = dataset[0]
    assert label == 1  # ordered class_names drive label indices
    assert image.mode == "L"
    with pytest.raises(ValueError):
        manifest_images({"images": [{"relative_path": "../x.png",
                                     "class_name": "cats", "sha256": "a" * 64}]})


def test_seed_everything_reports_components():
    seeded = seed_everything(123)
    assert seeded["python"] is True
    assert seeded["numpy"] is True


def _sample_image(mode="RGBA", size=(40, 30)):
    color = (200, 100, 50, 128) if mode == "RGBA" else 90
    return Image.new(mode, size, color)


def test_eval_and_inference_transforms_are_identical_and_deterministic():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    config = ImagePreprocessingConfig(image_size=32)
    eval_transform = build_eval_transform(config)
    inference_transform = build_inference_transform(config)
    first = eval_transform(_sample_image())
    second = inference_transform(_sample_image())
    assert tuple(first.shape) == (3, 32, 32)  # RGBA -> RGB
    assert bool((first == second).all())
    gray = eval_transform(_sample_image(mode="L"))
    assert tuple(gray.shape) == (3, 32, 32)


def test_train_transform_shape_and_augmentation_config():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    config = ImagePreprocessingConfig(image_size=32)
    transform = build_train_transform(config)
    torch.manual_seed(0)
    output = transform(_sample_image())
    assert tuple(output.shape) == (3, 32, 32)
    assert output.dtype == torch.float32
