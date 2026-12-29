"""Secure image-dataset ZIP ingestion (Phase 2).

Layout contract: one folder per class, images directly inside it,
optionally wrapped in a single top-level folder::

    cats/001.jpg  dogs/001.jpg          (or)  dataset/cats/001.jpg ...

Security model — the archive is fully untrusted:

- entry names: no absolute paths, drive letters, ``..``, backslashes,
  hidden files, or symlinks/non-regular entries;
- ceilings from settings: compressed size (route), entry count, total
  and per-file uncompressed size, compression ratio (zip-bomb guard),
  class/image counts, per-image bytes/pixels/dimensions;
- extension whitelist (jpg/jpeg/png/webp/bmp) *and* magic bytes *and*
  a full Pillow decode with a pixel ceiling — extension alone is
  never trusted;
- extraction is streamed in chunks with actual-byte accounting (the
  declared sizes in the central directory are not trusted either);
- any failure rolls back the whole session directory and creates no
  DB row; quota (dataset count + stored bytes) is enforced under the
  user-row lock exactly like tabular imports.

Exact duplicates within a class are stored once and counted; the same
bytes under two classes are kept but counted as cross-class duplicates
so Phase 3 splitting can group by content hash and never leak them
across train/val/test.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import shutil
import stat
import time
import unicodedata
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError
from sqlalchemy import func, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import DatasetSource, Session as SessionModel
from app.schemas.image_classification import (
    ImageClassStats,
    ImageDatasetMeta,
    ImageDimensionStats,
    ImagePreviewItem,
)
from app.services.account_service import lock_active_user
from app.services.image_contracts import dataset_meta_payload, parse_dataset_meta
from app.services.session_service import (
    SESSIONS_DIR,
    DatasetQuotaExceeded,
    normalize_session_name,
    user_storage_usage_bytes,
)

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "image_manifest.json"
IMAGES_DIRNAME = "images"
_CHUNK_SIZE = 1024 * 1024
# Ratio checks only apply above this uncompressed size; tiny files can
# legitimately compress extremely well (e.g. solid-color BMPs).
_RATIO_FLOOR_BYTES = 1024 * 1024

_EXTENSION_FORMATS = {
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".png": "png",
    ".webp": "webp",
    ".bmp": "bmp",
}
_PIL_FORMATS = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp", "BMP": "bmp"}
_MEDIA_TYPES = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "bmp": "image/bmp",
}
# OS junk that is ignored rather than rejected.
_IGNORED_BASENAMES = {".ds_store", "thumbs.db", "desktop.ini"}
_DRIVE_PATTERN = re.compile(r"^[a-zA-Z]:")


class ImageDatasetError(ValueError):
    """Base class; ``status_code`` is the HTTP mapping for routes."""

    status_code = 422


class ImageArchiveTooLarge(ImageDatasetError):
    status_code = 413


class ImageUploadConflict(ImageDatasetError):
    status_code = 409


@dataclass(frozen=True)
class ImageDatasetLimits:
    max_uncompressed_bytes: int
    max_images: int
    max_classes: int
    min_images_per_class: int
    max_image_bytes: int
    max_pixels: int
    max_dimension: int
    max_compression_ratio: int
    preview_per_class: int

    @classmethod
    def from_settings(cls) -> "ImageDatasetLimits":
        return cls(
            max_uncompressed_bytes=settings.IMAGE_MAX_UNCOMPRESSED_SIZE_MB * 1024 * 1024,
            max_images=settings.IMAGE_MAX_IMAGES,
            max_classes=settings.IMAGE_MAX_CLASSES,
            min_images_per_class=settings.IMAGE_MIN_IMAGES_PER_CLASS,
            max_image_bytes=settings.IMAGE_MAX_IMAGE_SIZE_MB * 1024 * 1024,
            max_pixels=settings.IMAGE_MAX_PIXELS,
            max_dimension=settings.IMAGE_MAX_DIMENSION,
            max_compression_ratio=settings.IMAGE_MAX_COMPRESSION_RATIO,
            preview_per_class=settings.IMAGE_PREVIEW_PER_CLASS,
        )


@dataclass
class _StoredImage:
    class_name: str
    relative_path: str  # "<class>/<filename>" inside the images dir
    sha256: str
    width: int
    height: int
    format: str
    size_bytes: int
    source_split: str | None = None
    original_path: str | None = None
    phash: str = ""


_SPLIT_TOKENS = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val", "dev": "val",
    "test": "test", "testing": "test", "eval": "test", "evaluation": "test",
}
_METADATA_EXTENSIONS = {".csv", ".txt", ".md", ".json", ".yaml", ".yml", ".xml", ".gitkeep"}
_LABELS_BASENAMES = {"labels.csv", "metadata.csv", "annotations.csv"}


def _magic_format(prefix: bytes) -> str | None:
    if prefix[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if prefix[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if prefix[:4] == b"RIFF" and prefix[8:12] == b"WEBP":
        return "webp"
    if prefix[:2] == b"BM":
        return "bmp"
    return None


def _validate_entry_name(name: str) -> list[str] | None:
    """Return path parts for a file entry, or None for ignored junk.

    Raises ImageDatasetError for anything unsafe.
    """
    if "\\" in name:
        raise ImageDatasetError(
            f"Archive entry {name!r} uses backslash separators; "
            "re-create the ZIP with standard path separators."
        )
    if name.startswith("/") or _DRIVE_PATTERN.match(name):
        raise ImageDatasetError(f"Archive entry {name!r} is an absolute path.")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ImageDatasetError(f"Archive entry {name!r} escapes the dataset folder.")
    if not parts:
        return None
    if parts[0] == "__MACOSX" or parts[-1].lower() in _IGNORED_BASENAMES:
        return None
    if parts[-1].startswith("._"):
        return None
    if any(part.startswith(".") for part in parts):
        raise ImageDatasetError(
            f"Archive entry {name!r} is hidden; remove hidden files and retry."
        )
    return parts


def _check_entry_type(info: zipfile.ZipInfo) -> None:
    if info.flag_bits & 0x1:
        raise ImageDatasetError("Encrypted ZIP entries are not supported.")
    mode = (info.external_attr >> 16) & 0xFFFF
    if mode:
        file_type = stat.S_IFMT(mode)
        if file_type and file_type not in (stat.S_IFREG, stat.S_IFDIR):
            raise ImageDatasetError(
                f"Archive entry {info.filename!r} is not a regular file "
                "(symlinks and special files are rejected)."
            )


_WINDOWS_RESERVED = (
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def _safe_filename(filename: str) -> str:
    cleaned = "".join(
        "_"
        if ord(char) < 32 or ord(char) == 127 or char in '<>:"|?*'
        else char
        for char in unicodedata.normalize("NFC", filename)
    ).strip(" .")
    cleaned = cleaned or "image"
    stem, dot, extension = cleaned.rpartition(".")
    if dot and stem.casefold() in _WINDOWS_RESERVED:
        cleaned = f"_{cleaned}"
        stem, dot, extension = cleaned.rpartition(".")
    # Cap at 200 UTF-8 bytes so os.replace never hits ENAMETOOLONG on
    # multibyte names, preserving the extension (CR3-12).
    if len(cleaned.encode("utf-8")) > 200:
        suffix = f".{extension}" if dot else ""
        budget = 200 - len(suffix.encode("utf-8"))
        stem = (stem if dot else cleaned).encode("utf-8")[:budget].decode(
            "utf-8", errors="ignore").strip(" .") or "image"
        cleaned = f"{stem}{suffix}"
    return cleaned


def _validate_class_name(name: str) -> str:
    cleaned = unicodedata.normalize("NFC", name).strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or len(cleaned) > 100
        or any(ord(char) < 32 or ord(char) == 127 for char in cleaned)
        or cleaned != _safe_filename(cleaned)
    ):
        raise ImageDatasetError(
            f"Class folder name {name!r} is not usable; rename it to a "
            "plain folder name (max 100 characters, no special characters)."
        )
    return cleaned


def _decode_image(path: Path, expected_format: str, limits: ImageDatasetLimits,
                  display_name: str) -> tuple[int, int, str, str]:
    """Fully decode under explicit ceilings; return (w, h, format, phash).

    No process-global ``MAX_IMAGE_PIXELS``/warnings mutation (CR3-13):
    header dimensions are checked before pixel allocation.
    """
    from app.services.image_preprocessing import (
        average_hash,
        check_image_dimensions,
    )

    try:
        with Image.open(path) as image:
            pil_format = _PIL_FORMATS.get(image.format or "")
            if pil_format != expected_format:
                raise ImageDatasetError(
                    f"{display_name!r} content does not match its "
                    f"extension (detected {image.format or 'unknown'})."
                )
            try:
                check_image_dimensions(
                    image, max_pixels=limits.max_pixels,
                    max_dimension=limits.max_dimension, display=display_name)
            except ValueError as exc:
                raise ImageArchiveTooLarge(str(exc)) from exc
            width, height = image.size
            if getattr(image, "n_frames", 1) > 1:
                raise ImageDatasetError(
                    f"{display_name!r} is animated/multi-frame; "
                    "only still images are supported."
                )
            image.load()  # full decode: catches truncated/corrupt data
            phash = average_hash(image)
    except ImageDatasetError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageArchiveTooLarge(
            f"{display_name!r} exceeds the pixel limit of "
            f"{limits.max_pixels} pixels."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageDatasetError(
            f"{display_name!r} is corrupted or not a valid "
            f"{expected_format} image."
        ) from exc
    return width, height, expected_format, phash


def _stream_entry(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    destination: Path,
    limits: ImageDatasetLimits,
    budget: list[int],
) -> tuple[str, int, bytes]:
    """Stream one entry to disk; return (sha256, size, magic prefix)."""
    digest = hashlib.sha256()
    size = 0
    prefix = bytearray()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        source: BinaryIO = archive.open(info, "r")
    except (RuntimeError, zipfile.BadZipFile) as exc:
        raise ImageDatasetError(
            f"Archive entry {info.filename!r} could not be opened."
        ) from exc
    with source, open(destination, "wb") as sink:
        while chunk := source.read(_CHUNK_SIZE):
            size += len(chunk)
            budget[0] += len(chunk)
            if size > limits.max_image_bytes:
                raise ImageArchiveTooLarge(
                    f"{info.filename!r} exceeds the per-image limit of "
                    f"{limits.max_image_bytes // (1024 * 1024)} MB."
                )
            if budget[0] > limits.max_uncompressed_bytes:
                raise ImageArchiveTooLarge(
                    "The archive expands beyond the configured "
                    f"{limits.max_uncompressed_bytes // (1024 * 1024)} MB limit."
                )
            if len(prefix) < 16:
                prefix.extend(chunk[: 16 - len(prefix)])
            digest.update(chunk)
            sink.write(chunk)
    return digest.hexdigest(), size, bytes(prefix)


def _read_labels_manifest(archive, rows):
    """Return {path-or-basename: class} from a labels CSV, or None."""
    label_rows = [(i, parts) for i, parts in rows if parts[-1].lower() in _LABELS_BASENAMES]
    if not label_rows:
        return None
    if len(label_rows) > 1:
        raise ImageDatasetError(
            "The archive contains multiple labels manifests; keep exactly one.")
    info, _ = label_rows[0]
    if info.file_size > 10 * 1024 * 1024:
        raise ImageDatasetError("The labels manifest exceeds the 10 MB limit.")
    try:
        raw = archive.read(info)
        text = raw.decode("utf-8-sig")
    except (OSError, RuntimeError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        raise ImageDatasetError("The labels manifest could not be read as UTF-8 CSV.") from exc
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ImageDatasetError("The labels manifest has no header row.")
    fields = {str(f).strip().lower(): f for f in reader.fieldnames if f}
    path_field = next((fields[k] for k in ("filename", "file", "path", "image", "image_path", "filepath") if k in fields), None)
    label_field = next((fields[k] for k in ("label", "class", "target", "category", "class_name") if k in fields), None)
    if path_field is None or label_field is None:
        raise ImageDatasetError(
            "The labels manifest needs a filename/path column and a label/class column."
        )
    mapping: dict[str, str] = {}
    for row in reader:
        name = str(row.get(path_field) or "").strip().replace(chr(92), "/").lstrip("/")
        label = str(row.get(label_field) or "").strip()
        if not name or not label:
            continue
        if ".." in Path(name).parts:
            raise ImageDatasetError("The labels manifest contains an unsafe path.")
        if name in mapping and mapping[name] != label:
            raise ImageDatasetError(
                f"The labels manifest assigns conflicting labels to {name!r}.")
        mapping[name] = label
        basename = Path(name).name
        if basename in mapping and mapping[basename] != label:
            # Ambiguous basename fallback: mark it unusable rather
            # than silently picking one class (CR3-12).
            mapping[basename] = ""
        else:
            mapping.setdefault(basename, label)
    if not mapping:
        raise ImageDatasetError("The labels manifest contains no usable rows.")
    return mapping


def _plan_entries(
    archive: zipfile.ZipFile, limits: ImageDatasetLimits
) -> list[tuple[zipfile.ZipInfo, str, str, str | None, str]]:
    """Validate the central directory.

    Returns (info, class, filename, source_split, original_path) rows.
    Supported layouts: class/file, wrapper/class/file,
    split/class/file, wrapper/split/class/file, and flat/nested images
    described by a labels.csv/metadata.csv/annotations.csv manifest.
    Bounded non-image metadata files (README, CSV/JSON/YAML notes) are
    ignored rather than rejecting an otherwise valid dataset.
    """
    infos = archive.infolist()
    if len(infos) > limits.max_images + limits.max_classes + 64:
        raise ImageArchiveTooLarge(
            f"The archive has {len(infos)} entries; the limit is "
            f"{limits.max_images} images."
        )
    rows: list[tuple[zipfile.ZipInfo, list[str]]] = []
    total_declared = 0
    total_compressed = 0
    for info in infos:
        _check_entry_type(info)
        if info.is_dir():
            _validate_entry_name(info.filename.rstrip("/"))
            continue
        parts = _validate_entry_name(info.filename)
        if parts is None:
            continue
        extension = Path(parts[-1]).suffix.lower()
        is_labels = parts[-1].lower() in _LABELS_BASENAMES
        if extension in _METADATA_EXTENSIONS and not is_labels:
            continue
        if extension not in _EXTENSION_FORMATS and not is_labels:
            raise ImageDatasetError(
                f"{info.filename!r} is not a supported image "
                "(allowed: jpg, jpeg, png, webp, bmp)."
            )
        if info.file_size > limits.max_image_bytes and not is_labels:
            raise ImageArchiveTooLarge(
                f"{info.filename!r} exceeds the per-image limit of "
                f"{limits.max_image_bytes // (1024 * 1024)} MB."
            )
        if (
            info.file_size > _RATIO_FLOOR_BYTES
            and info.compress_size > 0
            and info.file_size / info.compress_size > limits.max_compression_ratio
        ):
            raise ImageArchiveTooLarge(
                f"{info.filename!r} has a suspicious compression ratio "
                f"({info.file_size / info.compress_size:.0f}:1); refusing "
                "a possible zip bomb."
            )
        total_declared += info.file_size
        total_compressed += info.compress_size
        rows.append((info, parts))
    labels = _read_labels_manifest(archive, rows)
    image_rows = [
        (info, parts) for info, parts in rows
        if Path(parts[-1]).suffix.lower() in _EXTENSION_FORMATS
    ]
    if not image_rows:
        raise ImageDatasetError(
            "The archive contains no images. Expected one folder per class "
            "with jpg/png/webp/bmp images inside, split/class folders, or "
            "images plus a labels.csv manifest."
        )
    if len(image_rows) > limits.max_images:
        raise ImageArchiveTooLarge(
            f"The archive contains {len(image_rows)} images; the limit is "
            f"{limits.max_images}."
        )
    if total_declared > limits.max_uncompressed_bytes:
        raise ImageArchiveTooLarge(
            "The archive expands beyond the configured "
            f"{limits.max_uncompressed_bytes // (1024 * 1024)} MB limit."
        )
    if (
        total_declared > _RATIO_FLOOR_BYTES
        and total_compressed > 0
        and total_declared / total_compressed > limits.max_compression_ratio
    ):
        raise ImageArchiveTooLarge(
            "The archive has a suspicious overall compression ratio; "
            "refusing a possible zip bomb."
        )

    # Layout facts computed once, not per image (was O(n^2); CR3-12).
    depths = {len(p) for _i, p in image_rows}
    first_parts = {p[0] for _i, p in image_rows if len(p) >= 3}
    layout_ok = (
        depths == {2}
        or (depths == {3} and all(
            p[0].lower() in _SPLIT_TOKENS for _i, p in image_rows))
        or (depths == {3} and len(first_parts) == 1)
        or (depths == {4} and len(first_parts) == 1 and all(
            p[1].lower() in _SPLIT_TOKENS for _i, p in image_rows))
    )
    planned: list[tuple[zipfile.ZipInfo, str, str, str | None, str]] = []
    for info, parts in image_rows:
        original_path = "/".join(parts)
        filename = parts[-1]
        source_split = None
        if labels is not None:
            label = labels.get(original_path) or labels.get(filename)
            if not label:
                # Manifest paths may omit a wrapper/split prefix:
                # try progressively shorter suffixes (dict lookups,
                # not a scan of the whole mapping per image).
                label = None
                segments = original_path.split("/")
                for start in range(1, len(segments)):
                    candidate = labels.get("/".join(segments[start:]))
                    if candidate:
                        label = candidate
                        break
            if label is None:
                raise ImageDatasetError(
                    f"{info.filename!r} has no row in the labels manifest."
                )
            class_name = _validate_class_name(label)
            for part in parts[:-1]:
                if part.lower() in _SPLIT_TOKENS:
                    source_split = _SPLIT_TOKENS[part.lower()]
        else:
            if len(parts) < 2:
                raise ImageDatasetError(
                    f"{info.filename!r} is not inside a class folder. Expected "
                    "layout: one folder per class with images directly inside "
                    "(optionally under a wrapper and/or train/val/test split "
                    "folders), or images plus a labels.csv manifest."
                )
            prefix = parts[:-2]
            if not layout_ok:
                raise ImageDatasetError(
                    f"{info.filename!r} is not inside a class folder. Expected "
                    "layout: one folder per class with images directly inside "
                    "(optionally under a wrapper and/or train/val/test split "
                    "folders), or images plus a labels.csv manifest."
                )
            for part in prefix:
                if part.lower() in _SPLIT_TOKENS:
                    source_split = _SPLIT_TOKENS[part.lower()]
            class_name = _validate_class_name(parts[-2])
        planned.append((info, class_name, filename, source_split, original_path))

    class_names = {class_name for _, class_name, _, _, _ in planned}
    if len(class_names) < 2:
        raise ImageDatasetError(
            "Image classification needs at least 2 class folders; "
            f"found {len(class_names)}."
        )
    if len(class_names) > limits.max_classes:
        raise ImageArchiveTooLarge(
            f"The archive has {len(class_names)} classes; the limit is "
            f"{limits.max_classes}."
        )
    lowered: dict[str, str] = {}
    for class_name in class_names:
        key = class_name.lower()
        if key in lowered and lowered[key] != class_name:
            raise ImageDatasetError(
                f"Class folders {lowered[key]!r} and {class_name!r} differ "
                "only by case; rename one of them."
            )
        lowered[key] = class_name
    return planned


def _extract(
    archive_path: Path, session_dir: Path, limits: ImageDatasetLimits
) -> tuple[list[_StoredImage], tuple[int, int], int]:
    """Extract+validate; return (stored images, duplicate copies, cross-class)."""
    images_dir = session_dir / IMAGES_DIRNAME
    images_dir.mkdir(parents=True, exist_ok=True)
    try:
        archive = zipfile.ZipFile(archive_path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ImageDatasetError("The uploaded file is not a valid ZIP archive.") from exc
    stored: list[_StoredImage] = []
    seen_in_class: set[tuple[str, str]] = set()
    duplicate_groups: set[tuple[str, str]] = set()
    classes_by_hash: dict[str, set[str]] = {}
    used_paths: set[str] = set()
    duplicate_copies = 0
    budget = [0]
    total_pixels = 0
    decode_deadline = time.monotonic() + 1800
    with archive:
        planned = _plan_entries(archive, limits)
        for info, class_name, filename, source_split, original_path in planned:
            extension = Path(filename).suffix.lower()
            expected_format = _EXTENSION_FORMATS[extension]
            safe_name = _safe_filename(filename)
            stem, _, _ = safe_name.rpartition(".")
            candidate = f"{class_name}/{safe_name}"
            staging = images_dir / class_name / f".staging-{uuid.uuid4().hex}{extension}"
            try:
                sha256, size, prefix = _stream_entry(
                    archive, info, staging, limits, budget
                )
                if _magic_format(prefix) != expected_format:
                    raise ImageDatasetError(
                        f"{info.filename!r} content does not match its "
                        f"{extension} extension."
                    )
                if (class_name, sha256) in seen_in_class:
                    duplicate_copies += 1
                    duplicate_groups.add((class_name, sha256))
                    staging.unlink(missing_ok=True)
                    continue
                width, height, image_format, phash = _decode_image(
                    staging, expected_format, limits, info.filename
                )
                total_pixels += width * height
                if total_pixels > settings.IMAGE_MAX_TOTAL_PIXELS:
                    raise ImageArchiveTooLarge(
                        "The archive exceeds the total pixel decode budget "
                        f"({settings.IMAGE_MAX_TOTAL_PIXELS} pixels).")
                if time.monotonic() > decode_deadline:
                    raise ImageArchiveTooLarge(
                        "Image import exceeded its decode time budget.")
                # Case/Unicode-insensitive collision guard (Windows/
                # macOS filesystems): compare NFC casefolded paths.
                if unicodedata.normalize("NFC", candidate).casefold() in used_paths:
                    candidate = f"{class_name}/{stem}-{sha256[:8]}{extension}"
                if unicodedata.normalize("NFC", candidate).casefold() in used_paths:
                    candidate = f"{class_name}/{stem}-{sha256[:16]}{extension}"
                destination = images_dir / candidate
                os.replace(staging, destination)
            except BaseException:
                staging.unlink(missing_ok=True)
                raise
            used_paths.add(unicodedata.normalize("NFC", candidate).casefold())
            seen_in_class.add((class_name, sha256))
            classes_by_hash.setdefault(sha256, set()).add(class_name)
            stored.append(
                _StoredImage(
                    class_name=class_name,
                    relative_path=candidate,
                    sha256=sha256,
                    width=width,
                    height=height,
                    format=image_format,
                    size_bytes=size,
                    source_split=source_split,
                    original_path=original_path,
                    phash=phash,
                )
            )
    cross_class = sum(1 for classes in classes_by_hash.values() if len(classes) > 1)
    return stored, (duplicate_copies, len(duplicate_groups)), cross_class


def _build_meta(
    stored: list[_StoredImage],
    duplicates: tuple[int, int],
    cross_class: int,
    limits: ImageDatasetLimits,
) -> ImageDatasetMeta:
    by_class: dict[str, list[_StoredImage]] = {}
    for image in stored:
        by_class.setdefault(image.class_name, []).append(image)
    for class_name, images in sorted(by_class.items()):
        if len(images) < limits.min_images_per_class:
            raise ImageDatasetError(
                f"Class {class_name!r} has {len(images)} usable image(s); "
                f"at least {limits.min_images_per_class} per class are "
                "required for train/val/test splitting."
            )
    classes = [
        ImageClassStats(name=name, count=len(by_class[name]))
        for name in sorted(by_class)
    ]
    counts = [item.count for item in classes]
    format_counts: dict[str, int] = {}
    for image in stored:
        format_counts[image.format] = format_counts.get(image.format, 0) + 1
    fingerprint = hashlib.sha256(
        "".join(
            f"{image.class_name}\0{image.sha256}\0{image.source_split or ''}"
            f"\0{image.original_path or ''}\n"
            for image in sorted(stored, key=lambda item: (item.class_name, item.sha256))
        ).encode("utf-8")
    ).hexdigest()
    preview: list[ImagePreviewItem] = []
    for name in sorted(by_class):
        for image in sorted(by_class[name], key=lambda item: item.relative_path)[
            : limits.preview_per_class
        ]:
            preview.append(
                ImagePreviewItem(class_name=name, relative_path=image.relative_path)
            )
    widths = [image.width for image in stored]
    heights = [image.height for image in stored]
    duplicate_copies, duplicate_groups = duplicates
    return ImageDatasetMeta(
        classes=classes,
        total_images=len(stored),
        total_bytes=sum(image.size_bytes for image in stored),
        format_counts=format_counts,
        dimensions=ImageDimensionStats(
            min_width=min(widths),
            max_width=max(widths),
            mean_width=sum(widths) / len(widths),
            min_height=min(heights),
            max_height=max(heights),
            mean_height=sum(heights) / len(heights),
        ),
        imbalance_ratio=max(counts) / min(counts),
        duplicate_group_count=duplicate_groups,
        duplicate_image_count=duplicate_copies,
        cross_class_duplicate_count=cross_class,
        dataset_fingerprint=fingerprint,
        manifest_filename=MANIFEST_FILENAME,
        preview=preview,
    )


def _write_manifest(session_dir: Path, meta: ImageDatasetMeta,
                    stored: list[_StoredImage]) -> None:
    payload = {
        "schema_version": 1,
        "dataset_fingerprint": meta.dataset_fingerprint,
        "classes": meta.class_names,
        "images": [
            {
                "relative_path": image.relative_path,
                "source_split": image.source_split,
                "original_path": image.original_path,
                "class_name": image.class_name,
                "sha256": image.sha256,
                "width": image.width,
                "height": image.height,
                "format": image.format,
                "size_bytes": image.size_bytes,
                "phash": image.phash or None,
            }
            for image in sorted(stored, key=lambda item: item.relative_path)
        ],
    }
    (session_dir / MANIFEST_FILENAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def load_manifest(session: SessionModel) -> dict:
    """Read the per-image manifest for an owned image session."""
    session_dir = SESSIONS_DIR / str(session.id)
    manifest_path = session_dir / MANIFEST_FILENAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ImageDatasetError("Image dataset manifest is missing.")
    if manifest_path.stat().st_size > 64 * 1024 * 1024:
        raise ImageDatasetError("Image dataset manifest is too large.")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ImageDatasetError("Image dataset manifest is unreadable.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
        raise ImageDatasetError("Image dataset manifest is invalid.")
    if len(payload["images"]) > settings.IMAGE_MAX_IMAGES:
        raise ImageDatasetError("Image dataset manifest is invalid.")
    return payload


def create_image_session_from_zip(
    db: DBSession,
    *,
    user_id: str,
    name: str,
    archive_path: Path,
    original_filename: str,
    notes: str | None = None,
    idempotency_key: str | None = None,
    request_hash: str | None = None,
    limits: ImageDatasetLimits | None = None,
    source_type: str = "image_zip",
    source_provenance: dict | None = None,
    dataset_source: dict | None = None,
) -> SessionModel:
    """Ingest an image ZIP into a new owned Session (modality='image')."""
    name = normalize_session_name(name)
    limits = limits or ImageDatasetLimits.from_settings()
    if (idempotency_key is None) != (request_hash is None):
        raise ValueError("Idempotency key and request hash must be supplied together.")
    if idempotency_key is not None:
        existing = db.scalars(
            select(SessionModel).where(
                SessionModel.user_id == user_id,
                SessionModel.upload_idempotency_key == idempotency_key,
            )
        ).first()
        if existing is not None:
            if existing.user_id == user_id and existing.upload_request_hash == request_hash:
                return existing
            raise ImageUploadConflict(
                "This upload key is already associated with a different request."
            )

    # Cheap pre-checks before doing extraction work.
    owned = int(
        db.scalar(
            select(func.count(SessionModel.id)).where(SessionModel.user_id == user_id)
        )
        or 0
    )
    if owned >= settings.MAX_DATASETS_PER_USER:
        raise DatasetQuotaExceeded(
            "Dataset quota reached. Delete an existing dataset before importing another."
        )
    usage = user_storage_usage_bytes(db, user_id)
    if usage >= settings.MAX_STORAGE_BYTES_PER_USER:
        raise DatasetQuotaExceeded(
            "Storage quota reached. Delete an existing dataset before importing another."
        )
    # Declared-size pre-check (CR3-12): a user near quota is rejected
    # before extraction/decode, not after gigabytes of work.  Declared
    # sizes are only a pre-check; exact accounting still runs under
    # the user-row lock after extraction.
    try:
        with zipfile.ZipFile(archive_path) as _archive:
            declared = sum(info.file_size for info in _archive.infolist())
    except (zipfile.BadZipFile, OSError):
        declared = 0  # _extract raises the precise error
    if declared and usage + declared > settings.MAX_STORAGE_BYTES_PER_USER:
        raise DatasetQuotaExceeded(
            "Storage quota would be exceeded by this archive "
            f"({usage + declared} of {settings.MAX_STORAGE_BYTES_PER_USER} "
            "bytes). Delete an existing dataset before importing another."
        )

    session_id = str(uuid.uuid4())
    session_dir = SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=False)
    try:
        stored, duplicates, cross_class = _extract(
            archive_path, session_dir, limits
        )
        meta = _build_meta(stored, duplicates, cross_class, limits)
        _write_manifest(session_dir, meta, stored)

        # Exact quota enforcement under the user-row lock, mirroring
        # tabular imports (concurrent imports cannot both pass).
        lock_active_user(db, user_id)
        owned = int(
            db.scalar(
                select(func.count(SessionModel.id)).where(
                    SessionModel.user_id == user_id
                )
            )
            or 0
        )
        if owned >= settings.MAX_DATASETS_PER_USER:
            raise DatasetQuotaExceeded(
                "Dataset quota reached. Delete an existing dataset before importing another."
            )
        # BE-26: fresh usage under the user lock (see session_service).
        existing_bytes = user_storage_usage_bytes(db, user_id, force=True)
        incoming_bytes = sum(
            path.stat().st_size
            for path in session_dir.rglob("*")
            if path.is_file() and not path.is_symlink()
        )
        if existing_bytes + incoming_bytes > settings.MAX_STORAGE_BYTES_PER_USER:
            raise DatasetQuotaExceeded(
                "Storage quota reached "
                f"({existing_bytes + incoming_bytes} of "
                f"{settings.MAX_STORAGE_BYTES_PER_USER} bytes would be used). "
                "Delete an existing dataset before importing another."
            )

        from app.core.source_url import scrub_sensitive

        safe_original = str(scrub_sensitive(
            Path(str(original_filename or "archive.zip")).name))[:255]
        dataset_meta = dataset_meta_payload(meta)
        dataset_meta["original_filename"] = safe_original
        archive_bytes = archive_path.stat().st_size if archive_path.is_file() else 0
        archive_sha = hashlib.sha256()
        if archive_path.is_file():
            with archive_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                    archive_sha.update(chunk)
        provenance = dict(source_provenance or {})
        provenance.setdefault("type", source_type)
        provenance.setdefault("original_filename", safe_original)
        provenance["archive_sha256"] = archive_sha.hexdigest()
        provenance["archive_size_bytes"] = archive_bytes
        dataset_meta["source"] = provenance
        # Duplicate warning (never a hard block): same content fingerprint
        # already owned by this user.
        for other in db.scalars(
            select(SessionModel).where(
                SessionModel.user_id == user_id,
                SessionModel.modality == "image",
            )
        ).all():
            other_meta = (other.dataset_meta or {}).get("image") or {}
            if other_meta.get("dataset_fingerprint") == meta.dataset_fingerprint:
                dataset_meta["duplicate_of"] = str(other.id)
                break
        session = SessionModel(
            id=session_id,
            user_id=user_id,
            name=name,
            modality="image",
            source_type=source_type,
            source_path=str(session_dir / IMAGES_DIRNAME),
            target_column=None,
            task_type="image_classification",
            status="created",
            dataset_meta=dataset_meta,
            notes=notes,
            upload_idempotency_key=idempotency_key,
            upload_request_hash=request_hash,
        )
        db.add(session)
        db.flush()
        from app.services.dataset_version_service import ensure_current_version
        ensure_current_version(db, session)
        if dataset_source:
            db.add(DatasetSource(
                session_id=session_id,
                provider=str(dataset_source.get("provider") or source_type)[:50],
                source_id=str(dataset_source.get("source_id") or original_filename)[:255],
                revision=(str(dataset_source["revision"])[:50] if dataset_source.get("revision") else None),
                license=(str(dataset_source["license"])[:100] if dataset_source.get("license") else None),
                checksum=archive_sha.hexdigest(),
            ))
        db.commit()
        db.refresh(session)
        logger.info(
            "Image session created: %s by user %s (%d images, %d classes)",
            session_id,
            user_id,
            meta.total_images,
            len(meta.classes),
        )
        return session
    except BaseException:
        db.rollback()
        shutil.rmtree(session_dir, ignore_errors=True)
        raise


def get_owned_image_session(
    db: DBSession, *, session_id: str, user_id: str
) -> SessionModel | None:
    session = db.get(SessionModel, session_id)
    if session is None or session.user_id != user_id:
        return None
    if getattr(session, "modality", "tabular") != "image":
        return None
    return session


def image_summary(session: SessionModel) -> ImageDatasetMeta:
    if getattr(session, "modality", "tabular") != "image":
        raise ImageDatasetError("This dataset is not an image dataset.")
    return parse_dataset_meta(session.dataset_meta)


def resolve_preview_image(session: SessionModel, relative_path: str) -> tuple[Path, str]:
    """Resolve a preview path strictly against the manifest allowlist."""
    manifest = load_manifest(session)
    entry = next(
        (
            item
            for item in manifest["images"]
            if isinstance(item, dict) and item.get("relative_path") == relative_path
        ),
        None,
    )
    if entry is None:
        raise ImageDatasetError("Preview image not found in this dataset.")
    images_dir = (SESSIONS_DIR / str(session.id) / IMAGES_DIRNAME).resolve()
    raw_candidate = images_dir / relative_path
    if raw_candidate.is_symlink():
        raise ImageDatasetError("Preview image path is not allowed.")
    candidate = raw_candidate.resolve()
    if images_dir not in candidate.parents:
        raise ImageDatasetError("Preview image path is not allowed.")
    if not candidate.is_file():
        raise ImageDatasetError("Preview image file is missing.")
    return candidate, _MEDIA_TYPES.get(str(entry.get("format")), "application/octet-stream")


def render_preview_image(session: SessionModel, relative_path: str) -> tuple[bytes, str]:
    """Re-encoded preview bytes: EXIF applied, metadata stripped.

    The stored original (which may carry GPS EXIF) is never served
    directly (CR3-13); orientation matches training preprocessing.
    """
    import io as _io

    from app.services.image_preprocessing import (
        check_image_dimensions,
        convert_to_rgb,
    )

    path, _media = resolve_preview_image(session, relative_path)
    try:
        with Image.open(path) as image:
            check_image_dimensions(
                image, max_pixels=settings.IMAGE_MAX_PIXELS,
                max_dimension=settings.IMAGE_MAX_DIMENSION,
                display=relative_path)
            rgb = convert_to_rgb(image)
    except (OSError, ValueError) as exc:
        raise ImageDatasetError("Preview image could not be decoded.") from exc
    buffer = _io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue(), "image/jpeg"


def preview_image_archive(
    archive_path: Path, limits: ImageDatasetLimits | None = None
) -> dict:
    """Dry-run an image ZIP: layout/classes/counts without persisting.

    Honest scope (CR3-12): entry layout, declared sizes, magic bytes,
    and within-class duplicate detection (by CRC+size) are checked;
    full pixel decode happens only at import, so ``importable`` is an
    estimate and is labelled as such.  Counts are after dedupe,
    matching what import would store.
    """
    limits = limits or ImageDatasetLimits.from_settings()
    try:
        archive = zipfile.ZipFile(archive_path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ImageDatasetError("The uploaded file is not a valid ZIP archive.") from exc
    classes: dict[str, int] = {}
    splits: dict[str, int] = {}
    seen: set[tuple[str, int, int]] = set()
    duplicates = 0
    invalid_magic = 0
    with archive:
        planned = _plan_entries(archive, limits)
        for info, class_name, _fn, source_split, _orig in planned:
            key = (class_name, info.CRC, info.file_size)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            try:
                with archive.open(info, "r") as handle:
                    prefix = handle.read(16)
            except (OSError, RuntimeError, zipfile.BadZipFile):
                invalid_magic += 1
                continue
            expected = _EXTENSION_FORMATS[Path(info.filename).suffix.lower()]
            if _magic_format(prefix) != expected:
                invalid_magic += 1
                continue
            classes[class_name] = classes.get(class_name, 0) + 1
            if source_split:
                splits[source_split] = splits.get(source_split, 0) + 1
    too_small = {k: v for k, v in classes.items() if v < limits.min_images_per_class}
    return {
        "total_images": sum(classes.values()),
        "classes": [{"name": k, "count": classes[k]} for k in sorted(classes)],
        "source_splits": splits,
        "min_images_per_class": limits.min_images_per_class,
        "classes_below_minimum": too_small,
        "duplicate_images": duplicates,
        "invalid_images": invalid_magic,
        "validated": "layout_magic_and_duplicates_only",
        "importable": not too_small and invalid_magic == 0 and len(classes) >= 2,
        "importable_is_estimate": True,
    }


def image_samples(
    session: SessionModel, *, class_name: str | None = None,
    limit: int = 50, offset: int = 0,
) -> dict:
    """Paginated manifest samples, optionally filtered by class."""
    manifest = load_manifest(session)
    items = [
        {
            "relative_path": e.get("relative_path"),
            "class_name": e.get("class_name"),
            "source_split": e.get("source_split"),
            "width": e.get("width"),
            "height": e.get("height"),
            "format": e.get("format"),
            "size_bytes": e.get("size_bytes"),
        }
        for e in manifest["images"] if isinstance(e, dict)
        and (class_name is None or e.get("class_name") == class_name)
    ]
    items.sort(key=lambda e: str(e["relative_path"]))
    return {
        "total": len(items),
        "limit": limit,
        "offset": offset,
        "items": items[offset:offset + limit],
    }


def image_integrity(session: SessionModel) -> dict:
    """Verify manifest images exist and match recorded hashes."""
    manifest = load_manifest(session)
    images_dir = SESSIONS_DIR / str(session.id) / IMAGES_DIRNAME
    missing: list[str] = []
    mismatched: list[str] = []
    checked = 0
    for entry in manifest["images"]:
        if not isinstance(entry, dict):
            continue
        rel = str(entry.get("relative_path") or "")
        path = images_dir / rel
        try:
            path.resolve().relative_to(images_dir.resolve())
        except (OSError, RuntimeError, ValueError):
            missing.append(rel)
            continue
        if path.is_symlink() or not path.is_file():
            missing.append(rel)
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
        checked += 1
        if digest.hexdigest() != entry.get("sha256"):
            mismatched.append(rel)
    return {
        "ok": not missing and not mismatched,
        "checked": checked,
        "missing": missing[:50],
        "mismatched": mismatched[:50],
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
    }


def clone_image_session(
    db: DBSession, *, session: SessionModel, user_id: str, name: str | None = None
) -> SessionModel:
    """Independent copy (new files) with lineage; original untouched."""
    if str(session.user_id) != str(user_id) or getattr(session, "modality", "") != "image":
        raise ImageDatasetError("Session not found.")
    source_dir = SESSIONS_DIR / str(session.id)
    if not (source_dir / MANIFEST_FILENAME).is_file():
        raise ImageDatasetError("Image dataset manifest is missing.")
    lock_active_user(db, user_id)
    owned = int(db.scalar(select(func.count(SessionModel.id)).where(
        SessionModel.user_id == user_id)) or 0)
    if owned >= settings.MAX_DATASETS_PER_USER:
        raise DatasetQuotaExceeded("Dataset quota reached.")
    incoming = sum(p.stat().st_size for p in source_dir.rglob("*")
                   if p.is_file() and not p.is_symlink())
    if user_storage_usage_bytes(db, user_id, force=True) + incoming > settings.MAX_STORAGE_BYTES_PER_USER:
        raise DatasetQuotaExceeded("Storage quota reached.")
    new_id = str(uuid.uuid4())
    dest = SESSIONS_DIR / new_id
    try:
        # Copy only the manifest + images tree, never following
        # symlinks and never dragging unrelated artifacts along
        # (CR3-12).  A symlink anywhere aborts the clone.
        dest.mkdir(parents=True, exist_ok=False)
        shutil.copy2(source_dir / MANIFEST_FILENAME, dest / MANIFEST_FILENAME)
        source_images = source_dir / IMAGES_DIRNAME
        for path in source_images.rglob("*"):
            if path.is_symlink():
                raise ImageDatasetError(
                    "Dataset contains a symbolic link; clone refused.")
        shutil.copytree(source_images, dest / IMAGES_DIRNAME, symlinks=True)
        actual = sum(p.stat().st_size for p in dest.rglob("*")
                     if p.is_file() and not p.is_symlink())
        if user_storage_usage_bytes(db, user_id, force=True) + actual > settings.MAX_STORAGE_BYTES_PER_USER:
            raise DatasetQuotaExceeded("Storage quota reached.")
        meta = dict(session.dataset_meta or {})
        source = dict(meta.get("source") or {})
        source["cloned_from"] = str(session.id)
        meta["source"] = source
        clone = SessionModel(
            id=new_id, user_id=user_id,
            name=normalize_session_name(name or f"{session.name} copy"),
            modality="image", source_type="image_clone",
            source_path=str(dest / IMAGES_DIRNAME), target_column=None,
            task_type="image_classification", status="created",
            dataset_meta=meta, notes=session.notes,
        )
        db.add(clone)
        db.flush()
        from app.services.dataset_version_service import ensure_current_version
        parent = ensure_current_version(db, session)
        ensure_current_version(db, clone, parent_version_id=parent.id)
        db.commit()
        db.refresh(clone)
        return clone
    except BaseException:
        db.rollback()
        shutil.rmtree(dest, ignore_errors=True)
        raise
