"""Batch H2 regression tests: ML/agent High findings ML-1..ML-5."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.agents.pipeline_agent.memory import _message_to_llm, format_tool_result
from app.core.feature_selection import TrainingFeatureSelector
from app.core.portable_notebook import (
    PortableNotebookError,
    build_image_portable_notebook,
    build_portable_notebook,
)
from app.schemas.image_classification import ImageSplitConfig, ImageTrainingConfig
from app.services import image_dataset_service
from app.services.image_preprocessing import ManifestImage
from app.services.image_preprocessing import split_images as backend_split_images
from app.services.notebook_export import _image_recorded, _model_record


# ---------------------------------------------------------------- ML-1

def _image_fixture(tmp_path, monkeypatch, *, manifest_images=None):
    """Exact dataset on disk + manifest dict as load_manifest returns it."""
    contents = {
        ("cats", "a.png"): b"cat-one",
        ("cats", "b.png"): b"cat-two",
        ("dogs", "c.png"): b"dog-one",
        ("dogs", "d.png"): b"dog-two",
    }
    root = tmp_path / "dataset"
    images = []
    for (class_name, name), data in contents.items():
        path = root / class_name / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        images.append({
            "relative_path": f"{class_name}/{name}",
            "source_split": None,
            "original_path": f"orig/{class_name}/{name}",
            "class_name": class_name,
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    # Backend fingerprint formula (image_preprocessing ingestion meta):
    # class + sha + source_split + original_path.
    backend_fingerprint = hashlib.sha256("".join(
        f"{i['class_name']}\0{i['sha256']}\0{i['source_split'] or ''}"
        f"\0{i['original_path'] or ''}\n"
        for i in sorted(images, key=lambda i: (i["class_name"], i["sha256"]))
    ).encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": 1,
        "dataset_fingerprint": backend_fingerprint,
        "classes": ["cats", "dogs"],
        "images": manifest_images if manifest_images is not None else images,
    }
    monkeypatch.setattr(
        image_dataset_service, "load_manifest", lambda session: manifest
    )
    config = ImageTrainingConfig(
        class_names=["cats", "dogs"],
        dataset_fingerprint=backend_fingerprint,
    )
    run = SimpleNamespace(
        id="run-1",
        config_json={
            "execution_kind": "image_classification",
            "image": config.model_dump(mode="json"),
        },
    )
    session = SimpleNamespace(id="session-1")
    return root, session, run, images


def _image_runtime_namespace(notebook, dataset_root):
    namespace: dict = {}
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "def discover_dataset" in source:
            exec(compile(source, "<image-runtime>", "exec"), namespace)
            break
    namespace["DATASET_PATH"] = str(dataset_root)
    return namespace


def test_ml1_image_content_fingerprint_matches_notebook_formula(
    tmp_path, monkeypatch
):
    root, session, run, images = _image_fixture(tmp_path, monkeypatch)
    recorded = _image_recorded(session, run)
    expected = hashlib.sha256("".join(
        f"{i['class_name']}\0{i['sha256']}\n"
        for i in sorted(images, key=lambda i: (i["class_name"], i["sha256"]))
    ).encode("utf-8")).hexdigest()
    assert recorded["dataset"]["content_fingerprint"] == expected

    notebook = build_image_portable_notebook(
        environment="download", run_id="run-1", recorded=recorded
    )
    namespace = _image_runtime_namespace(notebook, root)
    items, fingerprint = namespace["discover_dataset"]()
    assert fingerprint == expected
    assert len(items) == 4

    # Altered dataset still mismatches loudly.
    (root / "cats" / "a.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="fingerprint differs"):
        namespace["discover_dataset"]()


def test_ml1_image_manifest_parse_error_fails_loudly(tmp_path, monkeypatch):
    _root, session, run, _images = _image_fixture(
        tmp_path, monkeypatch,
        manifest_images=[{"class_name": "cats"}],  # missing sha256
    )
    with pytest.raises(PortableNotebookError):
        _image_recorded(session, run)


def test_ml1_image_manifest_missing_fails_loudly(tmp_path, monkeypatch):
    _root, session, run, _images = _image_fixture(tmp_path, monkeypatch)

    def _missing(session):
        raise image_dataset_service.ImageDatasetError("manifest is missing")

    monkeypatch.setattr(image_dataset_service, "load_manifest", _missing)
    with pytest.raises(PortableNotebookError):
        _image_recorded(session, run)


# ---------------------------------------------------------------- ML-2

def test_ml2_tool_result_contains_no_absolute_paths():
    result = {
        "status": "success",
        "cleaned_data_path": "/srv/melyron/storage/sessions/abc/cleaned.csv",
        "report_path": "/srv/melyron/storage/reports/r.pdf",
        "notebook_path": "C:\\melyron\\storage\\nb.ipynb",
        "output_dir": "/srv/melyron/storage/out",
        "nested": {
            "model_path": "/home/user/models/m.pkl",
            "artifact_id": "art-123",
            "note": "saved to /srv/melyron/storage/x.csv for later",
            "windows_note": "see D:\\private\\data.csv",
            "home_note": "under ~/private/data.csv",
            "url": "file:///srv/private/data.csv",
        },
        "artifacts": [{"file_path": "/srv/a.csv", "name": "a.csv"}],
        "best_model": "RandomForest",
        "date": "2026/12/29",
    }
    formatted = format_tool_result("run_full_pipeline", result)
    for leaked in (
        "/srv/", "C:\\", "D:\\", "/home/user", "~/private", "file://",
        "cleaned_data_path", "report_path", "notebook_path", "output_dir",
        "model_path", "file_path",
    ):
        assert leaked not in formatted, leaked
    assert "art-123" in formatted
    assert "RandomForest" in formatted
    assert "2026/12/29" in formatted


def test_ml2_history_replay_strips_paths_from_stored_tool_result():
    stored = (
        "[preprocess_data; untrusted tool data] "
        + json.dumps({
            "cleaned_data_path": "/srv/private/cleaned.csv",
            "note": "wrote /srv/private/cleaned.csv",
            "operations": 3,
        })
    )
    msg = SimpleNamespace(
        role="tool",
        content=stored,
        tool_calls=None,
        tool_results={"tool_call_id": "call-1"},
    )
    converted = _message_to_llm(msg)
    assert converted and "/srv/" not in converted[0]["content"]
    assert "cleaned_data_path" not in converted[0]["content"]


# ---------------------------------------------------------------- ML-3

def test_ml3_correlation_ranking_invariant_to_label_permutation():
    rng = np.random.default_rng(7)
    n_per_class = 60
    y = np.repeat([0, 1, 2], n_per_class)
    # Feature 0 marks class 0, feature 1 marks class 1, feature 2 is noise
    # with large variance; a duplicated copy of feature 0 forces the
    # correlation filter to choose by ranking.
    f0 = (y == 0).astype(float) + rng.normal(0, 0.05, len(y))
    f1 = (y == 1).astype(float) + rng.normal(0, 0.05, len(y))
    f2 = rng.normal(0, 5.0, len(y))
    X = np.column_stack([f0, f1, f2, f0.copy()])

    def fit(labels):
        return TrainingFeatureSelector(
            method="correlation_filter", task_type="classification",
            threshold=0.95,
        ).fit(X, labels)

    base = fit(y)
    permuted = fit(np.array([2, 0, 1])[y])  # relabel classes cyclically
    named = fit(np.array(["a", "b", "c"])[y])
    renamed = fit(np.array(["c", "a", "b"])[y])
    np.testing.assert_allclose(base.scores_, permuted.scores_, rtol=1e-9)
    np.testing.assert_allclose(base.scores_, named.scores_, rtol=1e-9)
    np.testing.assert_allclose(base.scores_, renamed.scores_, rtol=1e-9)
    assert base.support_.tolist() == permuted.support_.tolist()
    # Signal features outrank pure noise.
    assert base.scores_[0] > base.scores_[2]
    assert base.scores_[1] > base.scores_[2]
    assert base.score_kind_ != "abs_target_correlation"


def test_ml3_binary_and_regression_keep_pearson_ranking():
    rng = np.random.default_rng(3)
    signal = np.linspace(-2, 2, 80)
    X = np.column_stack([signal, rng.normal(size=80)])
    binary = TrainingFeatureSelector(
        method="correlation_filter", task_type="classification", threshold=0.99,
    ).fit(X, (signal > 0).astype(int))
    assert binary.score_kind_ == "abs_target_correlation"
    regression = TrainingFeatureSelector(
        method="correlation_filter", task_type="regression", threshold=0.99,
    ).fit(X, signal * 3 + rng.normal(0, 0.01, 80))
    assert regression.score_kind_ == "abs_target_correlation"
    assert regression.scores_[0] > 0.99


# ---------------------------------------------------------------- ML-4

def _image_recorded_dict(splits: dict) -> dict:
    config = ImageTrainingConfig(
        class_names=["cats", "dogs"],
        dataset_fingerprint=hashlib.sha256(b"pets").hexdigest(),
        splits=ImageSplitConfig.model_validate(splits),
    )
    return {
        "task_type": "image_classification",
        "config": config.model_dump(mode="json"),
        "dataset": {
            "class_names": ["cats", "dogs"],
            "dataset_fingerprint": config.dataset_fingerprint,
            "content_fingerprint": hashlib.sha256(b"content").hexdigest(),
        },
        "seed": config.seed,
    }


def _notebook_split(recorded, items):
    notebook = build_image_portable_notebook(
        environment="download", run_id="r", recorded=recorded
    )
    namespace = _image_runtime_namespace(notebook, ".")
    splits = namespace["split_images"]([dict(i) for i in items])
    return {
        name: sorted(i["relative_path"] for i in group)
        for name, group in splits.items()
    }


def _backend_split(splits_config, items):
    result = backend_split_images(
        [
            ManifestImage(
                relative_path=i["relative_path"],
                class_name=i["class_name"],
                sha256=i["sha256"],
                source_split=i.get("source_split"),
                phash=i.get("phash"),
            )
            for i in items
        ],
        ImageSplitConfig.model_validate(splits_config),
        class_names=["cats", "dogs"],
    )
    return {
        name: sorted(i.relative_path for i in group)
        for name, group in result.splits.items()
    }


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_ml4_golden_stratified_split_matches_backend():
    items = [
        {
            "relative_path": f"{cls}/{cls}-{i:02d}.png",
            "class_name": cls,
            "sha256": _sha(f"{cls}-{i}"),
            "source_split": None,
        }
        for cls in ("cats", "dogs") for i in range(20)
    ]
    # Cross-class exact duplicate must stay in one split in both.
    items.append({
        "relative_path": "dogs/cats-00-copy.png", "class_name": "dogs",
        "sha256": _sha("cats-0"), "source_split": None,
    })
    config = {"strategy": "stratified", "seed": 42}
    assert _notebook_split(_image_recorded_dict(config), items) == \
        _backend_split(config, items)


def test_ml4_golden_source_split_matches_backend():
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
    # Same bytes recorded in train (cats) and test (dogs): backend moves
    # both copies to train so identical bytes cannot leak.
    items.append({
        "relative_path": "test/dogs/leaked.png", "class_name": "dogs",
        "sha256": _sha("train-cats-0"), "source_split": "test",
    })
    config = {"strategy": "source_split", "seed": 42}
    notebook = _notebook_split(_image_recorded_dict(config), items)
    assert notebook == _backend_split(config, items)
    assert "test/dogs/leaked.png" in notebook["train"]


def test_ml4_golden_group_and_time_splits_match_backend():
    group_items = [
        {
            "relative_path": f"{cls}/subj{i % 6}_img{i}.png",
            "class_name": cls,
            "sha256": _sha(f"g-{cls}-{i}"),
            "source_split": None,
        }
        for cls in ("cats", "dogs") for i in range(18)
    ]
    group_config = {"strategy": "group", "group_by": "filename_prefix",
                    "seed": 42}
    assert _notebook_split(_image_recorded_dict(group_config), group_items) == \
        _backend_split(group_config, group_items)

    time_items = [
        {
            "relative_path": f"{cls}/{cls}_202601{1 + i:02d}.png",
            "class_name": cls,
            "sha256": _sha(f"t-{cls}-{i}"),
            "source_split": None,
        }
        for cls in ("cats", "dogs") for i in range(15)
    ]
    time_config = {"strategy": "time", "seed": 42}
    assert _notebook_split(_image_recorded_dict(time_config), time_items) == \
        _backend_split(time_config, time_items)


def test_ml4_explicit_group_manifest_run_is_refused():
    recorded = _image_recorded_dict({
        "strategy": "group", "group_by": "explicit",
        "group_manifest": {"a.png": "g1", "b.png": "g2", "c.png": "g3"},
    })
    with pytest.raises(PortableNotebookError, match="explicit"):
        build_image_portable_notebook(
            environment="download", run_id="r", recorded=recorded
        )


def test_ml4_image_notebook_discloses_split_divergences():
    notebook = build_image_portable_notebook(
        environment="download", run_id="r",
        recorded=_image_recorded_dict({"strategy": "group", "seed": 42}),
    )
    markdown = "\n".join(
        "".join(c["source"]) for c in notebook["cells"]
        if c["cell_type"] == "markdown"
    ).lower()
    for phrase in (
        "known differences", "explicit", "near-duplicate",
        "renamed", "source_split",
    ):
        assert phrase in markdown, phrase


# ---------------------------------------------------------------- ML-5

def _tabular_recorded(**overrides):
    recorded = {
        "task_type": "classification",
        "target_column": "y",
        "feature_columns": ["a", "b"],
        "preprocessing_config": {"scaling": "standard"},
        "feature_selection_config": None,
        "feature_selection": {"enabled": False},
        "model": _model_record("RandomForest", "classification", {}),
        "split": {"test_size": 0.25, "random_state": 42},
        "seed": 42,
    }
    recorded.update(overrides)
    return recorded


def test_ml5_disclosures_present_for_imbalanced_duplicated_dataset(
    tmp_path, monkeypatch
):
    rows = [
        {"a": float(i), "b": float(i % 5), "y": "majority"} for i in range(60)
    ]
    rows += [dict(rows[i]) for i in range(30)]  # exact duplicates
    rows += [
        {"a": 100.0 + i, "b": float(i % 3), "y": "minority"} for i in range(10)
    ]
    dataset = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)

    notebook = build_portable_notebook(
        environment="download", run_id="r", dataset_filename="data.csv",
        recorded=_tabular_recorded(),
    )
    markdown = "\n".join(
        "".join(c["source"]) for c in notebook["cells"]
        if c["cell_type"] == "markdown"
    ).lower()
    for phrase in (
        "duplicate", "class_weight", "refit", "label", "variance",
    ):
        assert phrase in markdown, phrase

    monkeypatch.setenv("MELYRON_DATASET_PATH", str(dataset))
    namespace: dict = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "<nb>", "exec"), namespace)
    # Dedupe mirrored: 100 rows -> 70 unique; balanced class_weight applied
    # for the imbalanced (60/10) training labels like the backend.
    assert len(namespace["work"]) == 70
    assert namespace["model"].get_params()["class_weight"] == "balanced"


def test_ml5_variance_threshold_uses_raw_variance_like_backend(
    tmp_path, monkeypatch
):
    # Column a: huge mean, tiny raw variance (normalized score ~0 but raw
    # variance 0.01); column b: raw variance ~25. With threshold 1.0 the
    # backend keeps only b (raw-variance threshold); ranking stays
    # scale-free normalized variance.
    rows = [
        {
            "a": 1000.0 + (0.1 if i % 2 else -0.1),
            "b": float((i % 10) - 5),
            # Mean 0, raw variance 0.25, normalized variance 1.0: the
            # backend raw-variance threshold drops it, a normalized-score
            # threshold would keep it.
            "c": 0.5 if i % 2 else -0.5,
            "y": int(i % 2),
        }
        for i in range(80)
    ]
    dataset = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)
    recorded = _tabular_recorded(
        feature_columns=["a", "b", "c"],
        preprocessing_config={"scaling": "automatic"},
        feature_selection_config={
            "method": "variance_filter", "threshold": 1.0, "min_features": 1,
        },
        feature_selection={"enabled": True, "method": "variance_filter"},
    )
    notebook = build_portable_notebook(
        environment="download", run_id="r", dataset_filename="data.csv",
        recorded=recorded,
    )
    monkeypatch.setenv("MELYRON_DATASET_PATH", str(dataset))
    namespace: dict = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "<nb>", "exec"), namespace)
    assert namespace["selected_names"] == ["num__b"] or \
        namespace["selected_names"] == ["b"]
