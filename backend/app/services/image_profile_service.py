"""Image dataset profiling, quality, and visual representation (parity).

Tabular parity equivalent of EDA / feature exploration: bounded,
deterministic statistics over a capped sample — per-class color,
brightness, contrast, sharpness, aspect ratio, perceptual-hash
near-duplicates, a quality score with issues, and an unsupervised
representation summary (PCA variance, KMeans clustering, isolation
anomaly rate) over statistical image features.  No training, no
external calls, owner checks happen in the route layer.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from PIL import Image

from app.db.models import Session as SessionModel
from app.config.settings import settings
from app.services.image_dataset_service import (
    IMAGES_DIRNAME,
    SESSIONS_DIR,
    image_summary,
    load_manifest,
)
from app.services.image_preprocessing import (
    average_hash,
    check_image_dimensions,
    convert_to_rgb,
)

MAX_PROFILE_IMAGES = 500
_THUMB = 32


def _perceptual_hash(image: Image.Image) -> str:
    return average_hash(image)


def _hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def _image_features(path: Path) -> dict[str, Any] | None:
    try:
        with Image.open(path) as image:
            # Pixel cap (a swapped file must not decode unbounded) and
            # the training view: EXIF transpose + alpha on white.
            check_image_dimensions(
                image, max_pixels=settings.IMAGE_MAX_PIXELS,
                max_dimension=settings.IMAGE_MAX_DIMENSION,
                display=path.name)
            rgb = convert_to_rgb(image)
            width, height = rgb.size
            thumb = rgb.resize((_THUMB, _THUMB))
            raw = thumb.tobytes()
            pixels = [tuple(raw[i:i + 3]) for i in range(0, len(raw), 3)]
    except (OSError, ValueError):
        return None
    count = len(pixels)
    channels = list(zip(*pixels, strict=False))
    means = [sum(c) / count for c in channels]
    stds = [pstdev(c) if count > 1 else 0.0 for c in channels]
    brightness = sum(means) / 3
    contrast = sum(stds) / 3
    # Sharpness proxy: mean absolute horizontal gradient on luminance.
    gray = [0.299 * r + 0.587 * g + 0.114 * b for r, g, b in pixels]
    gradients = [
        abs(gray[y * _THUMB + x + 1] - gray[y * _THUMB + x])
        for y in range(_THUMB) for x in range(_THUMB - 1)
    ]
    sharpness = mean(gradients) if gradients else 0.0
    return {
        "width": width,
        "height": height,
        "aspect_ratio": width / height if height else 1.0,
        "mean_rgb": means,
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "phash": _perceptual_hash(rgb),
        "feature_vector": [
            *[m / 255 for m in means],
            *[s / 128 for s in stds],
            brightness / 255,
            contrast / 128,
            min(sharpness / 64, 2.0),
            min(width, height) / max(width, height),
        ],
    }


def _histogram(values: list[float], bins: int = 8) -> list[int]:
    if not values:
        return [0] * bins
    low, high = min(values), max(values)
    if high == low:
        out = [0] * bins
        out[0] = len(values)
        return out
    out = [0] * bins
    for value in values:
        index = min(bins - 1, int((value - low) / (high - low) * bins))
        out[index] += 1
    return out


def _representation(vectors: list[list[float]], labels: list[str]) -> dict[str, Any]:
    """PCA / clustering / anomaly summary over statistical features."""
    result: dict[str, Any] = {
        "feature_names": [
            "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
            "brightness", "contrast", "sharpness", "aspect_balance",
        ],
        "sample_count": len(vectors),
        "pca_explained_variance_ratio": [],
        "clustering": None,
        "anomaly": None,
    }
    if len(vectors) < 6:
        return result
    try:
        import numpy as np
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.ensemble import IsolationForest
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        matrix = StandardScaler().fit_transform(np.asarray(vectors, dtype=float))
        components = min(3, matrix.shape[1], matrix.shape[0] - 1)
        if components >= 1:
            pca = PCA(n_components=components, random_state=42).fit(matrix)
            result["pca_explained_variance_ratio"] = [
                round(float(v), 4) for v in pca.explained_variance_ratio_
            ]
        class_count = len(set(labels))
        k = max(2, min(class_count, 8, len(vectors) // 3))
        if len(vectors) >= k * 2:
            clusters = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(matrix)
            sizes = {str(i): int((clusters == i).sum()) for i in range(k)}
            silhouette = None
            if 1 < len(set(clusters.tolist())) < len(vectors):
                silhouette = round(float(silhouette_score(matrix, clusters)), 4)
            result["clustering"] = {
                "algorithm": "kmeans",
                "k": k,
                "cluster_sizes": sizes,
                "silhouette": silhouette,
            }
        # contamination is a prior, not a measurement: the flagged
        # share is ~5% by construction and is labelled as such.
        forest = IsolationForest(contamination=0.05, random_state=42)
        flags = forest.fit_predict(matrix)
        result["anomaly"] = {
            "algorithm": "isolation_forest",
            "anomaly_count": int((flags == -1).sum()),
            "anomaly_rate": round(float((flags == -1).mean()), 4),
            "contamination_prior": 0.05,
            "note": "Flagged share follows the contamination prior; "
                    "treat as candidates for review, not defects.",
        }
    except Exception:  # representation is advisory; profile must not fail
        result["representation_error"] = "unavailable"
    return result


def image_profile(session: SessionModel) -> dict[str, Any]:
    """Bounded deterministic profile + quality assessment."""
    meta = image_summary(session)
    manifest = load_manifest(session)
    images_dir = SESSIONS_DIR / str(session.id) / IMAGES_DIRNAME
    entries = [e for e in manifest["images"] if isinstance(e, dict)]
    # Stratified deterministic sample (CR3-26): every class is
    # represented, proportionally with a per-class floor, so a small
    # contiguous minority class can never be skipped entirely.
    if len(entries) > MAX_PROFILE_IMAGES:
        by_class: dict[str, list[dict]] = {}
        for entry in entries:
            by_class.setdefault(str(entry.get("class_name") or ""), []).append(entry)
        sampled_entries: list[dict] = []
        for class_name in sorted(by_class):
            group = sorted(by_class[class_name],
                           key=lambda e: str(e.get("relative_path") or ""))
            quota = max(1, round(MAX_PROFILE_IMAGES * len(group) / len(entries)))
            quota = min(quota, len(group))
            step = len(group) / quota
            sampled_entries.extend(group[int(i * step)] for i in range(quota))
        entries = sampled_entries[:MAX_PROFILE_IMAGES] if len(
            sampled_entries) > MAX_PROFILE_IMAGES else sampled_entries
        # Trimming above could drop a class only if quotas overshoot
        # by more than the floor allocations; re-add any missing class.
        present = {str(e.get("class_name") or "") for e in entries}
        for class_name in sorted(by_class):
            if class_name not in present and by_class[class_name]:
                entries.append(by_class[class_name][0])

    per_class: dict[str, list[dict[str, Any]]] = {}
    vectors: list[list[float]] = []
    labels: list[str] = []
    phashes: list[tuple[str, str, str]] = []
    unreadable = 0
    for entry in entries:
        rel = str(entry.get("relative_path") or "")
        path = images_dir / rel
        try:
            path.resolve().relative_to(images_dir.resolve())
        except (OSError, RuntimeError, ValueError):
            unreadable += 1
            continue
        if path.is_symlink() or not path.is_file():
            unreadable += 1
            continue
        features = _image_features(path)
        if features is None:
            unreadable += 1
            continue
        class_name = str(entry.get("class_name") or "")
        per_class.setdefault(class_name, []).append(features)
        vectors.append(features["feature_vector"])
        labels.append(class_name)
        phashes.append((features["phash"], class_name, rel))

    # Near-duplicate groups by perceptual hash (bounded pairwise on sample).
    near_duplicate_pairs = 0
    cross_class_near = 0
    for i in range(len(phashes)):
        for j in range(i + 1, len(phashes)):
            if _hamming(phashes[i][0], phashes[j][0]) <= 4:
                near_duplicate_pairs += 1
                if phashes[i][1] != phashes[j][1]:
                    cross_class_near += 1

    class_profiles: dict[str, Any] = {}
    all_brightness: list[float] = []
    all_aspect: list[float] = []
    blurry = 0
    dark = 0
    bright = 0
    for class_name, items in sorted(per_class.items()):
        brightness = [i["brightness"] for i in items]
        all_brightness.extend(brightness)
        all_aspect.extend(i["aspect_ratio"] for i in items)
        blurry += sum(1 for i in items if i["sharpness"] < 2.0)
        dark += sum(1 for i in items if i["brightness"] < 40)
        bright += sum(1 for i in items if i["brightness"] > 220)
        class_profiles[class_name] = {
            "sampled": len(items),
            "mean_rgb": [round(mean(i["mean_rgb"][c] for i in items), 2) for c in range(3)],
            "brightness_mean": round(mean(brightness), 2),
            "contrast_mean": round(mean(i["contrast"] for i in items), 2),
            "sharpness_mean": round(mean(i["sharpness"] for i in items), 2),
            "aspect_ratio_mean": round(mean(i["aspect_ratio"] for i in items), 3),
        }

    sampled = len(vectors)
    issues: list[dict[str, Any]] = []
    score = 100.0
    if meta.imbalance_ratio >= 3:
        issues.append({"code": "class_imbalance", "severity": "warning",
                       "message": f"Class imbalance ratio is {meta.imbalance_ratio:.1f}:1."})
        score -= min(25.0, (meta.imbalance_ratio - 2) * 5)
    smallest = min((c.count for c in meta.classes), default=0)
    if smallest < 10:
        issues.append({"code": "small_class", "severity": "warning",
                       "message": f"Smallest class has {smallest} images."})
        score -= 10
    if meta.cross_class_duplicate_count:
        issues.append({"code": "cross_class_duplicates", "severity": "error",
                       "message": f"{meta.cross_class_duplicate_count} exact duplicate(s) span classes."})
        score -= 15
    if cross_class_near:
        issues.append({"code": "near_duplicates_cross_class", "severity": "warning",
                       "message": f"{cross_class_near} near-duplicate pair(s) span classes in the sample."})
        score -= min(15.0, cross_class_near * 2)
    if sampled and blurry / sampled > 0.2:
        issues.append({"code": "blurry_images", "severity": "warning",
                       "message": f"{blurry} sampled image(s) look blurry."})
        score -= 10
    if unreadable:
        issues.append({"code": "unreadable_images", "severity": "error",
                       "message": f"{unreadable} sampled image(s) could not be read."})
        score -= 20
    if not issues:
        issues.append({"code": "ok", "severity": "info",
                       "message": "No major quality issues detected in the sample."})

    return {
        "dataset_fingerprint": meta.dataset_fingerprint,
        "total_images": meta.total_images,
        "sampled_images": sampled,
        "unreadable_images": unreadable,
        "quality_score": round(max(0.0, min(100.0, score)), 1),
        "quality_score_kind": "heuristic_indicator_not_a_verdict",
        "issues": issues,
        "imbalance_ratio": meta.imbalance_ratio,
        "duplicate_group_count": meta.duplicate_group_count,
        "cross_class_duplicate_count": meta.cross_class_duplicate_count,
        "near_duplicate_pairs_sampled": near_duplicate_pairs,
        "cross_class_near_duplicate_pairs_sampled": cross_class_near,
        "blurry_sampled": blurry,
        "dark_sampled": dark,
        "bright_sampled": bright,
        "brightness_histogram": _histogram(all_brightness),
        "aspect_ratio_histogram": _histogram(all_aspect),
        "per_class": class_profiles,
        "representation": _representation(vectors, labels),
        "profile_fingerprint": hashlib.sha256(
            f"{meta.dataset_fingerprint}:{sampled}:{round(score, 1)}".encode()
        ).hexdigest(),
    }
