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

from app.core.group_manifest import resolve_explicit_groups
from app.core.group_manifest import parse_group_manifest_csv as parse_group_manifest_csv  # re-exported
from app.schemas.image_classification import (
    ImageAugmentationConfig,
    ImagePreprocessingConfig,
    ImageSplitConfig,
)

SPLIT_NAMES = ("train", "val", "test")

# Near-duplicate (phash Hamming <= 4) grouping bounds.  At or below
# the pairwise limit every hashed pair is compared directly.  Above
# it an exact banded search runs instead (see _near_duplicate_links);
# only when the banded candidate-pair upper bound exceeds the budget
# does grouping degrade to identical phashes, and that degradation is
# recorded in split provenance instead of happening silently.
_NEAR_DUPLICATE_PAIRWISE_LIMIT = 4000
_NEAR_DUPLICATE_CANDIDATE_BUDGET = 8_000_000
_NEAR_DUPLICATE_MAX_HAMMING = 4
# Five bands partition the 64 phash bits; two hashes within Hamming
# distance 4 differ in at most four bands, so at least one band is
# identical (pigeonhole) and band buckets contain every near pair.
_PHASH_BANDS = ((51, 13), (38, 13), (25, 13), (12, 13), (0, 12))


@dataclass(frozen=True)
class ManifestImage:
    relative_path: str
    class_name: str
    sha256: str
    source_split: str | None = None
    original_path: str | None = None
    # Optional perceptual (average) hash recorded at ingestion; used to
    # keep near-duplicates in one split (CR3-14).  Older manifests omit it.
    phash: str | None = None
    group_id: str | None = None


@dataclass
class SplitResult:
    splits: dict[str, list[ManifestImage]]
    class_names: list[str]
    config: ImageSplitConfig
    # counts[split][class_name]
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    # How near-duplicate grouping actually ran for this split (mode,
    # hashed count, degraded flag); surfaced verbatim in provenance.
    duplicate_grouping_info: dict[str, Any] | None = None

    @property
    def assignment_fingerprint(self) -> str:
        """Stable hash of the full assignment, for run provenance."""
        lines = sorted(
            f"{split}\0{item.class_name}\0{item.relative_path}\0{item.sha256}"
            for split, items in self.splits.items()
            for item in items
        )
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()

    def provenance(self) -> dict[str, Any]:
        grouping_info = self._duplicate_grouping_info()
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
            "explicit_group_count": len(set(self.config.group_manifest.values())) if self.config.group_by == "explicit" else None,
            "group_duplicates": self.config.group_duplicates,
            "duplicate_grouping": grouping_info["duplicate_grouping"],
            "near_duplicate_grouping": grouping_info,
            "class_names": list(self.class_names),
            "missing_classes": {
                split: [name for name in self.class_names
                        if self.counts[split][name] == 0]
                for split in SPLIT_NAMES
            },
            "counts": {split: dict(self.counts[split]) for split in SPLIT_NAMES},
            "assignment_fingerprint": self.assignment_fingerprint,
            **self._strategy_disclosure(),
        }

    def _duplicate_grouping_info(self) -> dict[str, Any]:
        """Near-duplicate grouping mode actually used, for provenance.

        The split strategies record the info from the component build;
        a manually constructed result recomputes the plan from its
        items so provenance never claims near-duplicate protection
        that the bounded search did not provide.
        """
        if not self.config.group_duplicates:
            return {
                "mode": "disabled",
                "duplicate_grouping": "disabled",
                "hashed_image_count": 0,
                "distinct_phash_count": 0,
                "pairwise_limit": _NEAR_DUPLICATE_PAIRWISE_LIMIT,
                "candidate_pair_budget": _NEAR_DUPLICATE_CANDIDATE_BUDGET,
                "candidate_pair_upper_bound": 0,
                "degraded": False,
                "warning": None,
            }
        if self.duplicate_grouping_info is not None:
            return dict(self.duplicate_grouping_info)
        hashed = _hashed_items(
            [item for items in self.splits.values() for item in items]
        )
        _links, info = _near_duplicate_links(hashed)
        return info

    def _strategy_disclosure(self) -> dict[str, Any]:
        """ML-15: name what the time strategy actually does.

        It is per-class chronological (each class fills train/val/test
        in date order), not one global time cutoff, and the dates are
        inferred from filenames, which may not be capture dates.
        """
        if self.config.strategy != "time":
            return {}
        return {
            "split_semantics": "per_class_chronological_by_filename_date",
            "date_source": "filename_inferred",
            "filename_inferred_date_warning": True,
            "date_warning": (
                "Time split is per-class chronological: each class is "
                "ordered by filename-inferred date and fills "
                "train/val/test in that order; it is not a single "
                "global time cutoff, and filename dates may not be "
                "the true capture dates."
            ),
        }


_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_PHASH_RE = re.compile(r"^[a-f0-9]{16}$")


def manifest_images(manifest: dict[str, Any]) -> list[ManifestImage]:
    """Parse manifest dicts (Phase 2) into typed items, validating shape.

    Strict on purpose (CR3-14): duplicate relative paths, non-hex
    hashes, backslash/absolute/traversal paths, and unknown
    ``source_split`` values are rejected instead of silently loading
    the same file twice or splitting on garbage provenance.
    """
    entries = manifest.get("images", [])
    if not isinstance(entries, list):
        raise ValueError("Image manifest is invalid.")
    items: list[ManifestImage] = []
    seen_paths: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Image manifest entry is invalid.")
        relative_path = entry.get("relative_path")
        class_name = entry.get("class_name")
        sha256 = entry.get("sha256")
        source_split = entry.get("source_split")
        original_path = entry.get("original_path")
        phash = entry.get("phash")
        group_id = entry.get("group_id")
        if (
            not isinstance(relative_path, str) or not relative_path
            or relative_path.startswith("/") or "\\" in relative_path
            or ".." in Path(relative_path).parts
            or not isinstance(class_name, str) or not class_name
            or not isinstance(sha256, str) or not _SHA256_RE.match(sha256)
            or (source_split is not None and source_split not in SPLIT_NAMES)
            or (original_path is not None and not isinstance(original_path, str))
            or (phash is not None
                and not (isinstance(phash, str) and _PHASH_RE.match(phash)))
            or (group_id is not None and not (isinstance(group_id, str) and group_id.strip()))
        ):
            raise ValueError(f"Image manifest entry is invalid: {relative_path!r}")
        if relative_path in seen_paths:
            raise ValueError(
                f"Image manifest lists {relative_path!r} more than once.")
        seen_paths.add(relative_path)
        items.append(
            ManifestImage(
                relative_path=relative_path, class_name=class_name,
                sha256=sha256, source_split=source_split,
                original_path=original_path, phash=phash, group_id=group_id,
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



def _finish_split(splits, classes, config, duplicate_grouping_info=None):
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
    ratios = {"train": config.train_ratio, "val": config.val_ratio,
              "test": config.test_ratio}
    positive = [name for name in SPLIT_NAMES if ratios[name] > 0]
    if config.strategy != "source_split":
        # A positive-ratio split that ends up empty (huge groups, one
        # duplicate component, ...) would silently produce no
        # validation/test evaluation; fail loudly instead (CR3-14).
        empty = [name for name in positive if not splits[name]]
        if empty:
            raise ValueError(
                "Split strategy produced empty split(s) "
                f"{empty}; use smaller groups, different ratios, or "
                "the stratified strategy."
            )
        # Every class with enough images must appear in every positive
        # split when the strategy can honour it.  Group/time may make
        # this impossible; that is an explicit error, not a silently
        # biased evaluation.
        totals = {name: sum(counts[split][name] for split in SPLIT_NAMES)
                  for name in classes}
        missing = [
            f"{name} missing from {split}"
            for split in positive for name in classes
            if counts[split][name] == 0 and totals[name] >= len(positive)
        ]
        if missing and config.strategy in {"group", "time"}:
            raise ValueError(
                "Split strategy cannot represent every class in every "
                "split (" + "; ".join(missing[:6]) + "); adjust groups/"
                "ratios or use the stratified strategy."
            )
    return SplitResult(splits=splits, class_names=classes, config=config, counts=counts,
                       duplicate_grouping_info=duplicate_grouping_info)


def _split_source(items, classes, config):
    splits = {name: [] for name in SPLIT_NAMES}
    for item in items:
        if item.source_split not in SPLIT_NAMES:
            raise ValueError(
                "source_split strategy requires recorded train/val/test folders."
            )
    # ML-11: a duplicate component (exact or near-duplicate) spanning
    # recorded splits moves together to train, so no copy leaks into
    # validation/test.
    forced_train: set[int] = set()
    grouping_info = None
    if config.group_duplicates:
        components, grouping_info = _duplicate_components_with_info(items)
        for component in components:
            recorded = {items[index].source_split for index in component}
            if len(recorded) > 1:
                forced_train.update(component)
    for index, item in enumerate(items):
        target = "train" if index in forced_train else item.source_split
        splits[target].append(item)
    if not splits["test"] and not splits["val"]:
        raise ValueError("Recorded source splits contain no validation/test images.")
    return _finish_split(splits, classes, config, grouping_info)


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


def _hashed_items(
    items: Sequence[ManifestImage],
) -> list[tuple[int, str]]:
    """(index, phash) pairs eligible for near-duplicate grouping.

    Degenerate average hashes (all-0/all-1, e.g. solid-colour images)
    carry no spatial information: a solid red and a solid blue image
    share phash ffff... without being near-duplicates.  They still
    link by exact content hash in the component builder.
    """
    return [(index, item.phash) for index, item in enumerate(items)
            if item.phash
            and item.phash not in {"0000000000000000",
                                   "ffffffffffffffff"}]


def _near_duplicate_links(
    hashed: list[tuple[int, str]],
) -> tuple[list[tuple[int, str]], dict[str, Any]]:
    """Union-find links for phash near-duplicates + grouping provenance.

    Exact at any dataset size the candidate budget allows: at or
    below the pairwise limit all pairs are compared; above it,
    identical phashes collapse to one representative each and a
    five-band pigeonhole search (see _PHASH_BANDS) enumerates every
    pair that could be within Hamming distance 4.  Only when the
    candidate-pair upper bound exceeds the budget -- adversarially
    correlated hashes -- does grouping degrade to identical phashes
    only, and the returned info then says so explicitly (mode,
    degraded flag, warning) for split provenance instead of the
    protection weakening silently.
    """
    links: list[tuple[int, str]] = []
    distinct = len({phash for _index, phash in hashed})
    info: dict[str, Any] = {
        "mode": "pairwise_exact",
        "duplicate_grouping": "union_find_exact_and_near_duplicate_phash",
        "hashed_image_count": len(hashed),
        "distinct_phash_count": distinct,
        "pairwise_limit": _NEAR_DUPLICATE_PAIRWISE_LIMIT,
        "candidate_pair_budget": _NEAR_DUPLICATE_CANDIDATE_BUDGET,
        "candidate_pair_upper_bound": len(hashed) * (len(hashed) - 1) // 2,
        "degraded": False,
        "warning": None,
    }
    values = [(index, int(phash, 16)) for index, phash in hashed]
    if len(hashed) <= _NEAR_DUPLICATE_PAIRWISE_LIMIT:
        for a in range(len(values)):
            for b in range(a + 1, len(values)):
                if (values[a][1] ^ values[b][1]).bit_count() <= (
                        _NEAR_DUPLICATE_MAX_HAMMING):
                    links.append((values[a][0], f"near:{values[b][0]}"))
                    links.append((values[b][0], f"near:{values[b][0]}"))
        return links, info
    # Large datasets: identical phashes always group together.
    links.extend((index, f"phash:{phash}") for index, phash in hashed)
    representatives: dict[str, tuple[int, int]] = {}
    for (index, phash), (_i, value) in zip(hashed, values, strict=True):
        representatives.setdefault(phash, (index, value))
    reps = list(representatives.values())
    buckets: dict[tuple[int, int], list[int]] = {}
    for position, (_index, value) in enumerate(reps):
        for band, (shift, width) in enumerate(_PHASH_BANDS):
            key = (band, (value >> shift) & ((1 << width) - 1))
            buckets.setdefault(key, []).append(position)
    upper_bound = sum(
        len(bucket) * (len(bucket) - 1) // 2 for bucket in buckets.values()
    )
    info["candidate_pair_upper_bound"] = upper_bound
    if upper_bound > _NEAR_DUPLICATE_CANDIDATE_BUDGET:
        info.update({
            "mode": "identical_phash_only",
            "duplicate_grouping": (
                "union_find_exact_and_identical_phash_only_"
                "near_duplicate_degraded"
            ),
            "degraded": True,
            "warning": (
                f"Near-duplicate grouping degraded: {len(hashed)} hashed "
                f"images produced a candidate-pair upper bound of "
                f"{upper_bound}, above the budget of "
                f"{_NEAR_DUPLICATE_CANDIDATE_BUDGET}; only exact "
                "duplicates and identical perceptual hashes were grouped, "
                "so near-duplicates with different hashes may straddle "
                "splits."
            ),
        })
        return links, info
    info["mode"] = "banded_exact"
    candidates: set[tuple[int, int]] = set()
    for bucket in buckets.values():
        for a in range(len(bucket)):
            for b in range(a + 1, len(bucket)):
                candidates.add((bucket[a], bucket[b]))
    for a, b in candidates:
        if (reps[a][1] ^ reps[b][1]).bit_count() <= (
                _NEAR_DUPLICATE_MAX_HAMMING):
            links.append((reps[a][0], f"near:{reps[b][0]}"))
            links.append((reps[b][0], f"near:{reps[b][0]}"))
    return links, info


def _duplicate_components_with_info(
    items: Sequence[ManifestImage],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Union-find components over exact + near duplicates (ML-11).

    Exact duplicates link by content hash; near-duplicates link when
    their perceptual (average) hashes are within Hamming distance 4
    (see _near_duplicate_links for the bounded exact search and its
    disclosed degradation).  Every split strategy uses these
    components so near-duplicates cannot leak in group/time/source
    splits the way they already could not in stratified splits.
    """
    links: list[tuple[int, str]] = [
        (index, f"sha:{item.sha256}") for index, item in enumerate(items)
    ]
    near_links, info = _near_duplicate_links(_hashed_items(items))
    links.extend(near_links)
    components = _union_find_components(list(range(len(items))), links)
    return list(components.values()), info


def _duplicate_components(
    items: Sequence[ManifestImage],
) -> list[list[int]]:
    components, _info = _duplicate_components_with_info(items)
    return components


def _group_key(item, config, resolved_groups=None):
    if config.group_by == "explicit":
        gid = (resolved_groups or {}).get(item.relative_path) or item.group_id
        if not gid:
            raise ValueError(
                f"Explicit group split: no group_id for {item.relative_path!r}."
            )
        return f"explicit:{gid}"
    if config.group_by == "duplicate":
        return item.sha256
    if config.group_by == "source_split":
        return item.source_split or "unsplit"
    stem = Path(item.relative_path).stem
    prefix = re.split(r"[-_]", stem, maxsplit=1)[0]
    return f"{item.class_name}:{prefix}" if prefix else item.relative_path


def _split_group(items, classes, config, ratios):
    resolved_groups = None
    if config.group_by == "explicit":
        # Manifest keys (relative path or unambiguous bare filename)
        # resolve against the actual dataset; unknown/ambiguous/
        # conflicting entries fail here, before any split. Items with
        # a recorded group_id need no manifest entry.
        resolved_groups = resolve_explicit_groups(
            [i.relative_path for i in items],
            config.group_manifest,
            required_paths=[i.relative_path for i in items if not i.group_id],
        )
    groups: dict[str, list[ManifestImage]] = {}
    for item in items:
        groups.setdefault(_group_key(item, config, resolved_groups), []).append(item)
    if len(groups) < 3:
        raise ValueError("Group split needs at least 3 distinct groups.")
    # Duplicate components must never straddle groups/splits.
    # Union-find over groups linked by a shared exact hash or a
    # near-duplicate phash pair (ML-11): linkage is transitive, so
    # A~B and B~C keep A, B, C in one component — a per-group
    # canonical key would split C away and leak.
    grouping_info = None
    if config.group_duplicates:
        group_key_by_index: dict[int, str] = {}
        index_by_id = {id(item): index for index, item in enumerate(items)}
        for key, group in groups.items():
            for item in group:
                group_key_by_index[index_by_id[id(item)]] = key
        links: list[tuple[str, str]] = [
            (key, f"sha:{item.sha256}")
            for key, group in groups.items() for item in group
        ]
        duplicate_components, grouping_info = (
            _duplicate_components_with_info(items))
        for component in duplicate_components:
            if len(component) > 1:
                marker = f"component:{min(component)}"
                links.extend(
                    (group_key_by_index[index], marker)
                    for index in component
                )
        components = _union_find_components(list(groups), links)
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
        def deficit(split, group=group):
            # Mean (not sum) so a large group does not outvote small
            # ones purely by size (CR3-14).
            score = 0.0
            for item in group:
                target = targets[item.class_name][split]
                if target > 0:
                    score += remaining[item.class_name][split] / target
            return score / max(1, len(group))
        candidates = [n for n in SPLIT_NAMES if ratios[n] > 0]
        chosen = max(candidates, key=lambda sp: (deficit(sp), -SPLIT_NAMES.index(sp)))
        splits[chosen].extend(group)
        for item in group:
            remaining[item.class_name][chosen] -= 1
    return _finish_split(splits, classes, config, grouping_info)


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
    grouping_info = None
    if config.group_duplicates:
        # ML-11: near-duplicates follow their component too, positioned
        # by its earliest dated member.
        components, grouping_info = _duplicate_components_with_info(items)
        groups = [[items[index] for index in indices]
                  for indices in components]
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
    return _finish_split(splits, classes, config, grouping_info)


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

    # Group exact + near duplicates into components (or singletons
    # when disabled) via the shared helper every strategy uses.
    component_size_by_path: dict[str, int] = {}
    grouping_info = None
    if config.group_duplicates:
        groups = {}
        components, grouping_info = _duplicate_components_with_info(items)
        for indices in components:
            group = [items[index] for index in indices]
            groups[f"component:{indices[0]}"] = group
            for item in group:
                component_size_by_path[item.relative_path] = len(group)
    else:
        groups = {}
        for item in items:
            groups.setdefault(item.relative_path, []).append(item)
            component_size_by_path[item.relative_path] = 1

    def seeded_order(key: str) -> str:
        return hashlib.sha256(f"{config.seed}\0{key}".encode()).hexdigest()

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

        def deficit(split: str, group_classes=group_classes) -> float:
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

    # Repair pass (CR3-14): a positive-ratio split must not end up
    # empty (tiny classes round to all-train), and a class with enough
    # images should appear in every positive split.  Move singleton
    # items (never splitting an exact/near-duplicate component, ML-11)
    # from splits that can spare them; _finish_split raises if that
    # is impossible.
    def _movable(split: str, class_name: str | None):
        for item in splits[split]:
            if class_name is not None and item.class_name != class_name:
                continue
            if config.group_duplicates and (
                component_size_by_path.get(item.relative_path, 1) > 1
            ):
                continue
            donor_class_count = sum(
                1 for other in splits[split]
                if other.class_name == item.class_name)
            if donor_class_count > 1 or len(splits[split]) > len(classes):
                return item
        return None

    positive = [name for name in SPLIT_NAMES if ratios[name] > 0]
    for split in positive:
        if splits[split]:
            continue
        for donor in sorted(positive, key=lambda n: -len(splits[n])):
            if donor == split:
                continue
            item = _movable(donor, None)
            if item is not None:
                splits[donor].remove(item)
                splits[split].append(item)
                break
    if config.stratify:
        totals = {name: sum(1 for i in items if i.class_name == name)
                  for name in classes}
        for split in positive:
            for class_name in classes:
                if totals[class_name] < len(positive):
                    continue
                if any(i.class_name == class_name for i in splits[split]):
                    continue
                for donor in sorted(positive, key=lambda n: -len(splits[n])):
                    if donor == split:
                        continue
                    item = _movable(donor, class_name)
                    if item is not None:
                        splits[donor].remove(item)
                        splits[split].append(item)
                        break
    return _finish_split(splits, classes, config, grouping_info)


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


def check_image_dimensions(image: Image.Image, *, max_pixels: int,
                           max_dimension: int, display: str = "image") -> None:
    """Explicit pixel/dimension ceiling from the parsed header.

    Deliberately does NOT mutate the process-global
    ``Image.MAX_IMAGE_PIXELS`` or the warnings registry (CR3-13):
    concurrent decodes with different ceilings must not affect each
    other.  The header size is known before any pixel allocation, so
    rejecting here is a complete decompression-bomb guard for the
    configured ceiling; Pillow's own (larger) global still raises
    ``DecompressionBombError`` for absurd headers at open time.
    """
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError(f"{display!r} has no pixels.")
    if width > max_dimension or height > max_dimension:
        raise ValueError(
            f"{display!r} is {width}x{height}; the limit is "
            f"{max_dimension}px per side."
        )
    if width * height > max_pixels:
        raise ValueError(
            f"{display!r} has {width * height} pixels; the limit is "
            f"{max_pixels}."
        )


def average_hash(image: Image.Image) -> str:
    """64-bit average hash (16 hex chars) of the training-view image."""
    gray = convert_to_rgb(image).convert("L").resize((8, 8))
    pixels = list(gray.tobytes())
    avg = sum(pixels) / len(pixels)
    bits = "".join("1" if p >= avg else "0" for p in pixels)
    return f"{int(bits, 2):016x}"


def eval_geometry_image(image: Image.Image,
                        config: ImagePreprocessingConfig) -> Image.Image:
    """PIL image in exactly the geometry the eval transform sees.

    ``convert_to_rgb`` (EXIF + alpha-on-white) -> Resize(smaller edge
    to ``round(size*1.14)``) -> CenterCrop(size).  Grad-CAM overlays
    and previews built on this align pixel-for-pixel with the model
    input (CR3-06).
    """
    rgb = convert_to_rgb(image)
    resize_size = int(round(config.image_size * 1.14))
    width, height = rgb.size
    scale = resize_size / min(width, height)
    resized = rgb.resize(
        (max(resize_size, round(width * scale)),
         max(resize_size, round(height * scale))),
        Image.BILINEAR,
    )
    left = (resized.width - config.image_size) // 2
    top = (resized.height - config.image_size) // 2
    return resized.crop(
        (left, top, left + config.image_size, top + config.image_size))


def _interpolation_mode(name: str):
    from torchvision.transforms import InterpolationMode

    return {
        "bilinear": InterpolationMode.BILINEAR,
        "bicubic": InterpolationMode.BICUBIC,
        "nearest": InterpolationMode.NEAREST,
    }[name]


def augmentation_label_safety(
    augmentation: ImageAugmentationConfig,
) -> dict[str, Any]:
    """ML-10: disclose augmentation transforms that can change the label.

    Horizontal flip, rotation, and random resized crop are label-safe
    for many natural-image tasks but not for text, laterality,
    orientation-sensitive defects, or small objects a crop can remove.
    The config carries an explicit confirmation flag; until it is set,
    provenance and agent recommendations surface this warning.
    """
    at_risk: list[str] = []
    if augmentation.horizontal_flip_p > 0:
        at_risk.append("horizontal_flip")
    if augmentation.rotation_degrees > 0:
        at_risk.append("rotation")
    if augmentation.random_resized_crop_enabled:
        at_risk.append("random_resized_crop")
    confirmed = bool(augmentation.label_safety_confirmed)
    warnings = []
    if at_risk and not confirmed:
        warnings.append(
            "Augmentation transforms "
            + ", ".join(at_risk)
            + " can change the label for some datasets (text, "
            "laterality, orientation-sensitive features, or small "
            "objects a crop can remove). Confirm they preserve the "
            "label for this dataset, or disable them "
            "(flip probability 0, rotation 0, random resized crop off)."
        )
    return {
        "transforms_at_risk": at_risk,
        "requires_confirmation": bool(at_risk) and not confirmed,
        "confirmed": confirmed,
        "warnings": warnings,
    }


def build_train_transform(config: ImagePreprocessingConfig):
    """Augmenting training transform (never used for inference)."""
    from torchvision import transforms

    augmentation = config.augmentation
    interpolation = _interpolation_mode(config.interpolation)
    if augmentation.random_resized_crop_enabled:
        geometry = [
            transforms.RandomResizedCrop(
                config.image_size,
                scale=(augmentation.random_resized_crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
                interpolation=interpolation,
            )
        ]
    else:
        # ML-10: deterministic eval geometry when the crop is disabled,
        # so disabling it cannot change the input size/distribution
        # beyond removing the random crop itself.
        resize_size = int(round(config.image_size * 1.14))
        geometry = [
            transforms.Resize(resize_size, interpolation=interpolation),
            transforms.CenterCrop(config.image_size),
        ]
    return transforms.Compose(
        [
            transforms.Lambda(convert_to_rgb),
            *geometry,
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
        "augmentation_label_safety": augmentation_label_safety(
            config.augmentation
        ),
        "train_transform": [
            "rgb",
            *(
                ["random_resized_crop"]
                if config.augmentation.random_resized_crop_enabled
                else ["resize", "center_crop"]
            ),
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
        self._root = Path(images_root).resolve()
        self._paths: dict[str, Path] = {}
        for item in self.items:
            if item.class_name not in self.class_to_index:
                raise ValueError(f"Unknown class {item.class_name!r} in dataset.")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        path = self._paths.get(item.relative_path)
        if path is None:
            # Resolve+contain once per item, not once per epoch.
            raw = self.images_root / item.relative_path
            if raw.is_symlink():
                raise ValueError(
                    f"Image path escapes the dataset: {item.relative_path!r}")
            path = raw.resolve()
            if self._root not in path.parents:
                raise ValueError(
                    f"Image path escapes the dataset: {item.relative_path!r}")
            self._paths[item.relative_path] = path
        with Image.open(path) as image:
            # A file swapped after ingestion must not decode unbounded.
            from app.config.settings import settings

            check_image_dimensions(
                image, max_pixels=settings.IMAGE_MAX_PIXELS,
                max_dimension=settings.IMAGE_MAX_DIMENSION,
                display=item.relative_path)
            loaded = image.copy()
        if self.transform is not None:
            loaded = self.transform(loaded)
        return loaded, self.class_to_index[item.class_name]


def seed_everything(seed: int, deterministic: bool = False) -> dict[str, Any]:
    """Seed python/numpy/torch RNGs; report what was actually seeded.

    ML-19: ``deterministic`` additionally requests torch deterministic
    algorithms (warn-only, so an op without a deterministic kernel
    warns instead of crashing the run) and disables cuDNN benchmark
    autotuning.  The flag is applied on every call so a previous
    deterministic run in the same worker process cannot leak its
    global state into a later non-deterministic one.
    """
    random.seed(seed)
    seeded: dict[str, Any] = {"seed": seed, "python": True, "numpy": False,
                              "torch": False, "cuda": False,
                              "deterministic_algorithms": bool(deterministic),
                              "deterministic_applied": False}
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
        try:
            torch.use_deterministic_algorithms(
                bool(deterministic), warn_only=True
            )
            seeded["deterministic_applied"] = bool(deterministic)
        except Exception:
            seeded["deterministic_applied"] = False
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
