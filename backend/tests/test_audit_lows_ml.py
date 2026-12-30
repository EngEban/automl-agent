"""Audit ML Low findings: near-duplicate bound, notebook source_split
parity at group_duplicates=False, and macro-metric absent-class parity.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from app.core.feature_selection import _make_sfs_scorer
from app.core.portable_notebook import build_image_portable_notebook
from app.core.trainer import _calculate_metrics
from app.schemas.image_classification import (
    ImageSplitConfig,
    ImageTrainingConfig,
)
from app.services.image_evaluation import evaluate_predictions
from app.services.image_preprocessing import (
    ManifestImage,
    _duplicate_components_with_info,
    split_images,
)
from app.services.image_training import macro_f1_score


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _phash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _large_items(count: int = 4002) -> list[ManifestImage]:
    items = []
    for index in range(count):
        class_name = "cats" if index % 2 == 0 else "dogs"
        items.append(ManifestImage(
            relative_path=f"{class_name}/img-{index:05d}.png",
            class_name=class_name,
            sha256=_sha(f"large-{index}"),
            phash=_phash(f"phash-{index}"),
        ))
    # Near-duplicate pair (Hamming distance 2), different bytes/classes,
    # at opposite ends of the dataset.
    first, last = items[0], items[-1]
    items[0] = ManifestImage(
        first.relative_path, first.class_name, first.sha256,
        phash="0123456789abcdef")
    items[-1] = ManifestImage(
        last.relative_path, last.class_name, last.sha256,
        phash="0123456789abcdee")
    return items


def test_near_duplicate_grouping_exact_above_4000_hashed_images():
    items = _large_items()
    components, info = _duplicate_components_with_info(items)
    assert info["mode"] == "banded_exact"
    assert info["degraded"] is False
    assert info["warning"] is None
    assert info["hashed_image_count"] == len(items)
    pair = next(c for c in components if 0 in c)
    assert len(items) - 1 in pair

    result = split_images(items, ImageSplitConfig(), ["cats", "dogs"])
    split_of = {
        item.relative_path: name
        for name, group in result.splits.items() for item in group
    }
    assert split_of[items[0].relative_path] == split_of[items[-1].relative_path]
    provenance = result.provenance()
    assert provenance["duplicate_grouping"] == (
        "union_find_exact_and_near_duplicate_phash")
    grouping = provenance["near_duplicate_grouping"]
    assert grouping["mode"] == "banded_exact"
    assert grouping["degraded"] is False
    assert grouping["hashed_image_count"] == len(items)


def test_near_duplicate_degradation_is_disclosed_not_silent():
    # Adversarially correlated hashes: every phash shares the first
    # band, so the candidate-pair upper bound exceeds the budget and
    # grouping must degrade -- explicitly, in provenance.
    items = []
    for index in range(4002):
        class_name = "cats" if index % 2 == 0 else "dogs"
        # Fixed top 13 bits; remaining bits spread the index out.
        value = (0x1555 << 51) | (index * 0x9E3779B1 & ((1 << 51) - 1))
        items.append(ManifestImage(
            relative_path=f"{class_name}/img-{index:05d}.png",
            class_name=class_name,
            sha256=_sha(f"correlated-{index}"),
            phash=f"{value:016x}",
        ))
    # A near pair that degraded grouping cannot link (different hashes),
    # plus an identical-phash pair that still groups.
    first, second, third = items[0], items[1], items[2]
    items[0] = ManifestImage(
        first.relative_path, first.class_name, first.sha256,
        phash="a123456789abcdef")
    items[1] = ManifestImage(
        second.relative_path, second.class_name, second.sha256,
        phash="a123456789abcdee")
    items[2] = ManifestImage(
        third.relative_path, third.class_name, third.sha256,
        phash="a123456789abcdef")
    components, info = _duplicate_components_with_info(items)
    assert info["mode"] == "identical_phash_only"
    assert info["degraded"] is True
    assert info["candidate_pair_upper_bound"] > info["candidate_pair_budget"]
    assert "degraded" in info["warning"]
    assert "degraded" in info["duplicate_grouping"]
    component_of_first = next(c for c in components if 0 in c)
    assert 2 in component_of_first  # identical phash still groups
    assert 1 not in component_of_first  # near pair unlinked, but disclosed

    result = split_images(items, ImageSplitConfig(), ["cats", "dogs"])
    provenance = result.provenance()
    assert provenance["near_duplicate_grouping"]["degraded"] is True
    assert provenance["duplicate_grouping"] == info["duplicate_grouping"]


def _recorded(splits: dict) -> dict:
    config = ImageTrainingConfig(
        class_names=["cats", "dogs"],
        dataset_fingerprint=_sha("pets"),
        splits=ImageSplitConfig.model_validate(splits),
    )
    return {
        "task_type": "image_classification",
        "config": config.model_dump(mode="json"),
        "dataset": {
            "class_names": ["cats", "dogs"],
            "dataset_fingerprint": config.dataset_fingerprint,
            "content_fingerprint": _sha("content"),
        },
        "seed": config.seed,
    }


def _notebook_namespace(recorded: dict) -> dict:
    notebook = build_image_portable_notebook(
        environment="download", run_id="r", recorded=recorded)
    namespace: dict = {}
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "def discover_dataset" in source:
            exec(compile(source, "<image-runtime>", "exec"), namespace)
            break
    return namespace


def test_notebook_source_split_matches_backend_group_duplicates_false():
    items = []
    for split, count in (("train", 6), ("val", 3), ("test", 3)):
        for cls in ("cats", "dogs"):
            for i in range(count):
                items.append({
                    "relative_path": f"{split}/{cls}/{cls}-{i}.png",
                    "class_name": cls,
                    "sha256": _sha(f"{split}-{cls}-{i}"),
                    "source_split": split,
                })
    # Same bytes in train (cats) and test (dogs).
    items.append({
        "relative_path": "test/dogs/leaked.png", "class_name": "dogs",
        "sha256": _sha("train-cats-0"), "source_split": "test",
    })
    for group_duplicates in (True, False):
        config = {
            "strategy": "source_split", "seed": 42,
            "group_duplicates": group_duplicates,
        }
        namespace = _notebook_namespace(_recorded(config))
        notebook_splits = namespace["split_images"]([dict(i) for i in items])
        notebook = {
            name: sorted(i["relative_path"] for i in group)
            for name, group in notebook_splits.items()
        }
        backend_result = split_images(
            [ManifestImage(
                relative_path=i["relative_path"],
                class_name=i["class_name"], sha256=i["sha256"],
                source_split=i["source_split"]) for i in items],
            ImageSplitConfig.model_validate(config), ["cats", "dogs"],
        )
        backend = {
            name: sorted(i.relative_path for i in group)
            for name, group in backend_result.splits.items()
        }
        assert notebook == backend
        leaked_split = next(
            name for name, paths in notebook.items()
            if "test/dogs/leaked.png" in paths)
        # Grouping on: both copies move to train.  Off: the recorded
        # source split is honoured exactly, in both implementations.
        assert leaked_split == ("train" if group_duplicates else "test")


def test_notebook_near_duplicate_above_4000_and_disclosure():
    items = [
        {
            "relative_path": item.relative_path,
            "class_name": item.class_name,
            "sha256": item.sha256,
            "source_split": None,
            "phash": item.phash,
        }
        for item in _large_items()
    ]
    recorded = _recorded({"strategy": "stratified", "seed": 42})
    notebook = build_image_portable_notebook(
        environment="download", run_id="r", recorded=recorded)
    markdown = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "markdown").lower()
    assert "4000" in markdown
    assert "degrades to identical" in markdown
    namespace = _notebook_namespace(recorded)
    splits = namespace["split_images"](items)
    split_of = {
        item["relative_path"]: name
        for name, group in splits.items() for item in group
    }
    assert split_of[items[0]["relative_path"]] == split_of[
        items[-1]["relative_path"]]


def test_macro_metrics_absent_class_parity_tabular_image():
    # Class "c"/2 absent from the evaluated split; present classes are
    # predicted perfectly, so every macro metric over the full label
    # universe is 2/3 in both modalities.
    summary = evaluate_predictions(
        [0, 0, 1, 1],
        [[0.9, 0.05, 0.05], [0.9, 0.05, 0.05],
         [0.05, 0.9, 0.05], [0.05, 0.9, 0.05]],
        class_names=["a", "b", "c"],
    )
    tabular = _calculate_metrics(
        [0, 0, 1, 1], [0, 0, 1, 1], "classification", labels=[0, 1, 2])
    assert summary.macro_f1 == pytest.approx(2 / 3)
    assert summary.macro_f1 == pytest.approx(tabular["F1_Macro"])
    assert summary.macro_recall == pytest.approx(2 / 3)
    assert summary.balanced_accuracy == pytest.approx(2 / 3)
    assert summary.balanced_accuracy == pytest.approx(
        tabular["Balanced_Accuracy"])
    assert summary.undefined_metric_classes == ["c"]
    assert macro_f1_score([0, 0, 1, 1], [0, 0, 1, 1], 3) == pytest.approx(2 / 3)


def test_sfs_macro_scorer_uses_full_label_universe():
    class _AllZero:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    y_universe = np.array([0, 0, 1, 1, 2, 2])
    # Validation fold missing class 2 entirely; predictions all class 0.
    X_val = np.zeros((4, 1))
    y_val = np.array([0, 0, 1, 1])
    f1 = _make_sfs_scorer("F1_Macro", "f1_macro", y_universe)
    # Class 0 F1 = 2/3, classes 1 and 2 score 0 -> macro 2/9, not the
    # fold-present-only 1/3 sklearn's f1_macro would report.
    assert f1(_AllZero(), X_val, y_val) == pytest.approx(2 / 9)
    balanced = _make_sfs_scorer(
        "Balanced_Accuracy", "balanced_accuracy", y_universe)
    assert balanced(_AllZero(), X_val, y_val) == pytest.approx(1 / 3)
