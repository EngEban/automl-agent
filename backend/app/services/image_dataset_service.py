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

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import unicodedata
import uuid
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError
from sqlalchemy import func, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import Session as SessionModel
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


def _safe_filename(filename: str) -> str:
    cleaned = "".join(
        "_"
        if ord(char) < 32 or ord(char) == 127 or char in '<>:"|?*'
        else char
        for char in filename
    ).strip(" .")
    return cleaned or "image"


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
                  display_name: str) -> tuple[int, int, str]:
    """Fully decode with Pillow under a pixel ceiling; return (w, h, format)."""
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = limits.max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            try:
                with Image.open(path) as image:
                    pil_format = _PIL_FORMATS.get(image.format or "")
                    if pil_format != expected_format:
                        raise ImageDatasetError(
                            f"{display_name!r} content does not match its "
                            f"extension (detected {image.format or 'unknown'})."
                        )
                    width, height = image.size
                    if width < 1 or height < 1:
                        raise ImageDatasetError(f"{display_name!r} has no pixels.")
                    if width > limits.max_dimension or height > limits.max_dimension:
                        raise ImageDatasetError(
                            f"{display_name!r} is {width}x{height}; the limit is "
                            f"{limits.max_dimension}px per side."
                        )
                    if width * height > limits.max_pixels:
                        raise ImageDatasetError(
                            f"{display_name!r} has {width * height} pixels; "
                            f"the limit is {limits.max_pixels}."
                        )
                    if getattr(image, "n_frames", 1) > 1:
                        raise ImageDatasetError(
                            f"{display_name!r} is animated/multi-frame; "
                            "only still images are supported."
                        )
                    image.load()  # full decode: catches truncated/corrupt data
            except ImageDatasetError:
                raise
            except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                raise ImageDatasetError(
                    f"{display_name!r} exceeds the pixel limit of "
                    f"{limits.max_pixels} pixels."
                ) from exc
            except (
                UnidentifiedImageError,
                OSError,
                ValueError,
                SyntaxError,
            ) as exc:
                raise ImageDatasetError(
                    f"{display_name!r} is corrupted or not a valid "
                    f"{expected_format} image."
                ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit
    return width, height, expected_format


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


def _plan_entries(
    archive: zipfile.ZipFile, limits: ImageDatasetLimits
) -> list[tuple[zipfile.ZipInfo, str, str]]:
    """Validate the central directory; return (info, class, filename) rows."""
    infos = archive.infolist()
    if len(infos) > limits.max_images + limits.max_classes + 16:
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
        if info.file_size > limits.max_image_bytes:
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
    if not rows:
        raise ImageDatasetError(
            "The archive contains no images. Expected one folder per class "
            "with jpg/png/webp/bmp images inside."
        )
    if len(rows) > limits.max_images:
        raise ImageArchiveTooLarge(
            f"The archive contains {len(rows)} images; the limit is "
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

    # Optional single wrapper folder: dataset/<class>/<file>.
    depths = {len(parts) for _, parts in rows}
    if depths == {3} and len({parts[0] for _, parts in rows}) == 1:
        rows = [(info, parts[1:]) for info, parts in rows]
    planned: list[tuple[zipfile.ZipInfo, str, str]] = []
    for info, parts in rows:
        if len(parts) != 2:
            raise ImageDatasetError(
                f"{info.filename!r} is not inside a class folder. Expected "
                "layout: one folder per class with images directly inside "
                "(optionally under one wrapper folder)."
            )
        class_name = _validate_class_name(parts[0])
        filename = parts[1]
        extension = Path(filename).suffix.lower()
        if extension not in _EXTENSION_FORMATS:
            raise ImageDatasetError(
                f"{info.filename!r} is not a supported image "
                "(allowed: jpg, jpeg, png, webp, bmp)."
            )
        planned.append((info, class_name, filename))

    class_names = {class_name for _, class_name, _ in planned}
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
    with archive:
        planned = _plan_entries(archive, limits)
        for info, class_name, filename in planned:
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
                width, height, image_format = _decode_image(
                    staging, expected_format, limits, info.filename
                )
                if candidate in used_paths:
                    candidate = f"{class_name}/{stem}-{sha256[:8]}{extension}"
                if candidate in used_paths:  # pragma: no cover - hash collision guard
                    candidate = f"{class_name}/{stem}-{sha256[:16]}{extension}"
                destination = images_dir / candidate
                os.replace(staging, destination)
            except BaseException:
                staging.unlink(missing_ok=True)
                raise
            used_paths.add(candidate)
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
            f"{image.class_name}\0{image.sha256}\n"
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
                "class_name": image.class_name,
                "sha256": image.sha256,
                "width": image.width,
                "height": image.height,
                "format": image.format,
                "size_bytes": image.size_bytes,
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
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ImageDatasetError("Image dataset manifest is unreadable.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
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
) -> SessionModel:
    """Ingest an image ZIP into a new owned Session (modality='image')."""
    name = normalize_session_name(name)
    limits = limits or ImageDatasetLimits.from_settings()
    if (idempotency_key is None) != (request_hash is None):
        raise ValueError("Idempotency key and request hash must be supplied together.")
    if idempotency_key is not None:
        existing = db.scalars(
            select(SessionModel).where(
                SessionModel.upload_idempotency_key == idempotency_key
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
    if user_storage_usage_bytes(db, user_id) >= settings.MAX_STORAGE_BYTES_PER_USER:
        raise DatasetQuotaExceeded(
            "Storage quota reached. Delete an existing dataset before importing another."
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
        existing_bytes = user_storage_usage_bytes(db, user_id)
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

        dataset_meta = dataset_meta_payload(meta)
        dataset_meta["original_filename"] = original_filename
        session = SessionModel(
            id=session_id,
            user_id=user_id,
            name=name,
            modality="image",
            source_type="image_zip",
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
    candidate = (images_dir / relative_path).resolve()
    if images_dir not in candidate.parents or candidate.is_symlink():
        raise ImageDatasetError("Preview image path is not allowed.")
    if not candidate.is_file():
        raise ImageDatasetError("Preview image file is missing.")
    return candidate, _MEDIA_TYPES.get(str(entry.get("format")), "application/octet-stream")
