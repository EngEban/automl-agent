"""Image dataset import sources beyond local ZIP upload (parity stage 1).

URL / Kaggle / UCI / built-in sample all funnel into the same secure
``create_image_session_from_zip`` ingestion, so layout validation,
quota, ownership, and rollback behave identically for every source.
External operations happen only on explicit user request; no dataset
is ever uploaded anywhere by this module.  Provenance stored on the
session never contains credentials or signed query strings.
"""
from __future__ import annotations

import io
import logging
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.data_loader import download_url_to_temp
from app.core.source_url import safe_source_url
from app.db.models import Session as SessionModel
from app.services import image_dataset_service
from app.services.image_dataset_service import ImageDatasetError

logger = logging.getLogger(__name__)


def _safe_source_url(url: str) -> str:
    """Scheme/host/path only — drop userinfo/query/fragment (secrets)."""
    return safe_source_url(url)


def _ingest_archive(
    db: DBSession,
    *,
    user_id: str,
    name: str,
    archive_path: Path,
    original_filename: str,
    notes: str | None,
    source_type: str,
    provenance: dict,
    dataset_source: dict | None = None,
) -> SessionModel:
    if archive_path.stat().st_size > settings.IMAGE_MAX_ARCHIVE_SIZE_MB * 1024 * 1024:
        raise ImageDatasetError(
            f"Archive exceeds {settings.IMAGE_MAX_ARCHIVE_SIZE_MB} MB."
        )
    with archive_path.open("rb") as handle:
        if handle.read(2) != b"PK":
            raise ImageDatasetError("The downloaded file is not a ZIP archive.")
    return image_dataset_service.create_image_session_from_zip(
        db,
        user_id=user_id,
        name=name,
        archive_path=archive_path,
        original_filename=original_filename,
        notes=notes,
        source_type=source_type,
        source_provenance=provenance,
        dataset_source=dataset_source,
    )


def create_image_session_from_url(
    db: DBSession, *, user_id: str, name: str, url: str, notes: str | None = None
) -> SessionModel:
    """Import an image ZIP from a public URL (SSRF-hardened download)."""
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=".image-url-", suffix=".zip",
        dir=settings.UPLOAD_DIR, delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        try:
            final_url = download_url_to_temp(
                url, handle,
                max_bytes=settings.IMAGE_MAX_ARCHIVE_SIZE_MB * 1024 * 1024,
            )
        except BaseException:
            handle.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        filename = Path(urlsplit(final_url).path).name or "image-dataset.zip"
        if not filename.lower().endswith(".zip"):
            filename += ".zip"
        return _ingest_archive(
            db, user_id=user_id, name=name, archive_path=temp_path,
            original_filename=filename, notes=notes,
            source_type="image_url",
            provenance={"type": "image_url", "url": _safe_source_url(final_url)},
            dataset_source={
                "provider": "url",
                "source_id": _safe_source_url(final_url),
            },
        )
    finally:
        temp_path.unlink(missing_ok=True)


def create_image_session_from_kaggle(
    db: DBSession, *, user_id: str, name: str, kaggle_ref: str,
    notes: str | None = None, connector=None,
) -> SessionModel:
    """Import an image dataset from Kaggle (server-configured credentials)."""
    from app.core.connectors.kaggle import KaggleConnector, normalize_kaggle_reference

    reference = normalize_kaggle_reference(kaggle_ref)
    from app.services.session_service import assert_kaggle_shared_quota

    assert_kaggle_shared_quota(db, user_id)
    connector = connector or KaggleConnector()
    with tempfile.TemporaryDirectory(prefix="melyron-image-kaggle-") as staging:
        result = connector.download_archive_to_staging(
            reference, Path(staging),
            max_bytes=settings.IMAGE_MAX_ARCHIVE_SIZE_MB * 1024 * 1024,
        )
        archive_path = Path(result["archive_path"])
        return _ingest_archive(
            db, user_id=user_id, name=name, archive_path=archive_path,
            original_filename=archive_path.name, notes=notes,
            source_type="image_kaggle",
            provenance={
                "type": "image_kaggle",
                "kaggle_ref": reference,
                "url": "https://www.kaggle.com/datasets/" + (
                    f"{reference.rsplit('/', 1)[0]}/versions/{reference.rsplit('/', 1)[1]}"
                    if reference.count("/") == 2 else reference),
            },
            dataset_source={
                "provider": "kaggle",
                "source_id": reference,
                "license": result.get("license"),
            },
        )


def create_image_session_from_uci(
    db: DBSession, *, user_id: str, name: str, reference: str,
    notes: str | None = None, fetcher=None, downloader=None,
) -> SessionModel:
    """Import a UCI image dataset where an official ZIP archive exists.

    The official ucimlrepo importer is tabular; image datasets are only
    supported when the repository record exposes a ZIP ``data_url`` on
    the official archive host.  Otherwise the caller gets an explicit
    fallback message (URL/ZIP import), never a silent failure.
    """
    from app.core.uci_import import (
        UCIDatasetUnsupported,
        parse_uci_reference,
    )

    parsed = parse_uci_reference(reference)
    if fetcher is not None:
        try:
            result = fetcher(parsed)
        except UCIDatasetUnsupported as exc:
            raise ImageDatasetError(
                "This UCI dataset is not available as an official ZIP archive. "
                "Use URL or ZIP import for its direct archive link instead."
            ) from exc
        metadata = result.metadata or {}
        uci_id, repo_url, ds_name = result.uci_id, result.repository_url, result.name
    else:
        # Metadata only (CR3-04): never download/parse the tabular CSV
        # just to find the ZIP URL; image datasets often have no CSV.
        from app.core.uci_import import fetch_uci_metadata

        try:
            metadata = fetch_uci_metadata(parsed)
        except UCIDatasetUnsupported as exc:
            raise ImageDatasetError(
                "This UCI dataset is not available as an official ZIP archive. "
                "Use URL or ZIP import for its direct archive link instead."
            ) from exc
        uci_id = metadata.get("uci_id")
        repo_url = f"https://archive.ics.uci.edu/dataset/{uci_id}"
        ds_name = metadata.get("name")
    data_url = str(metadata.get("data_url") or "")
    split = urlsplit(data_url)
    try:
        port = split.port
    except ValueError:
        port = -1
    if (
        split.scheme != "https"
        or (split.hostname or "").lower() != "archive.ics.uci.edu"
        or split.username is not None or split.password is not None
        or port not in (None, 443) or split.query or split.fragment
        or not split.path.lower().endswith(".zip")
    ):
        raise ImageDatasetError(
            "This UCI dataset does not expose an official ZIP archive of "
            "images. Use URL or ZIP import for its direct archive link instead."
        )
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=".image-uci-", suffix=".zip",
        dir=settings.UPLOAD_DIR, delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        try:
            download = downloader or download_url_to_temp
            download(
                data_url, handle,
                max_bytes=settings.IMAGE_MAX_ARCHIVE_SIZE_MB * 1024 * 1024,
            )
        except BaseException:
            handle.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        return _ingest_archive(
            db, user_id=user_id, name=name, archive_path=temp_path,
            original_filename=Path(split.path).name or "uci-image-dataset.zip",
            notes=notes,
            source_type="image_uci",
            provenance={
                "type": "image_uci",
                "uci_id": uci_id,
                "url": repo_url,
                "name": ds_name,
            },
            dataset_source={
                "provider": "uci",
                "source_id": str(uci_id),
            },
        )
    finally:
        temp_path.unlink(missing_ok=True)


def _sample_archive_bytes() -> bytes:
    """Deterministic synthetic shapes dataset (circles/squares/triangles)."""
    buffer = io.BytesIO()
    palette = {
        "circles": (198, 74, 52),
        "squares": (46, 110, 84),
        "triangles": (52, 84, 160),
    }
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for class_name, color in palette.items():
            for index in range(12):
                image = Image.new("RGB", (64, 64), (244, 241, 234))
                draw = ImageDraw.Draw(image)
                offset = 8 + (index % 4) * 4
                size = 30 + (index % 3) * 6
                box = [offset, offset, offset + size, offset + size]
                shade = tuple(max(0, min(255, c + (index - 6) * 4)) for c in color)
                if class_name == "circles":
                    draw.ellipse(box, fill=shade)
                elif class_name == "squares":
                    draw.rectangle(box, fill=shade)
                else:
                    draw.polygon(
                        [(offset + size // 2, offset), (offset, offset + size),
                         (offset + size, offset + size)],
                        fill=shade,
                    )
                png = io.BytesIO()
                image.save(png, format="PNG")
                archive.writestr(f"{class_name}/{class_name}-{index:02d}.png", png.getvalue())
    return buffer.getvalue()


def create_image_sample_session(
    db: DBSession, *, user_id: str, name: str = "Sample shapes",
    notes: str | None = None,
) -> SessionModel:
    """Built-in synthetic sample so image workflows can start instantly."""
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=".image-sample-", suffix=".zip",
        dir=settings.UPLOAD_DIR, delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        handle.write(_sample_archive_bytes())
    try:
        return _ingest_archive(
            db, user_id=user_id, name=name, archive_path=temp_path,
            original_filename="melyron-sample-shapes.zip", notes=notes,
            source_type="image_sample",
            provenance={"type": "image_sample", "synthetic": True},
            dataset_source={"provider": "melyron_sample", "source_id": "shapes-v1"},
        )
    finally:
        temp_path.unlink(missing_ok=True)
