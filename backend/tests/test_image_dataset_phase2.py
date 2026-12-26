"""Phase 2: secure image ZIP ingestion."""
from __future__ import annotations

import asyncio
import io
import json
import stat
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import sessions as session_routes
from app.config.settings import settings
from app.db.base import Base
from app.db.models import Session as SessionModel, User
from app.services import image_dataset_service as image_service
from app.services import session_service
from app.services.image_dataset_service import (
    ImageArchiveTooLarge,
    ImageDatasetError,
    ImageDatasetLimits,
    ImageUploadConflict,
)


def _image_bytes(color=(200, 30, 30), size=(16, 12), fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def _valid_entries(per_class=3, wrapper=""):
    entries = {}
    for index in range(per_class):
        entries[f"{wrapper}cats/cat{index}.png"] = _image_bytes(
            (200 - index * 40, 30, 30)
        )
        entries[f"{wrapper}dogs/dog{index}.jpg"] = _image_bytes(
            (30, 30, 200 - index * 40), fmt="JPEG"
        )
    return entries


def _write_zip(path: Path, entries: dict) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="img-owner@example.test", hashed_password="x")
        other = User(email="img-other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.commit()
        owner_id, other_id = owner.id, other.id
    storage = tmp_path / "storage"
    sessions = storage / "sessions"
    uploads = storage / "uploads"
    sessions.mkdir(parents=True)
    uploads.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(session_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(image_service, "SESSIONS_DIR", sessions)
    return SimpleNamespace(
        factory=factory,
        owner_id=owner_id,
        other_id=other_id,
        sessions=sessions,
        uploads=uploads,
        tmp=tmp_path,
    )


def _create(store, entries, name="pets", **kwargs):
    archive = _write_zip(store.tmp / f"{name}-{len(list(store.tmp.glob('*.zip')))}.zip", entries)
    with store.factory() as db:
        return image_service.create_image_session_from_zip(
            db,
            user_id=store.owner_id,
            name=name,
            archive_path=archive,
            original_filename="pets.zip",
            **kwargs,
        )


def _session_count(store) -> int:
    with store.factory() as db:
        return int(db.scalar(select(func.count(SessionModel.id))) or 0)


def test_valid_zip_with_wrapper_creates_image_session(store):
    session = _create(store, _valid_entries(wrapper="dataset/"))
    assert session.modality == "image"
    assert session.source_type == "image_zip"
    assert session.task_type == "image_classification"
    summary = image_service.image_summary(session)
    assert summary.class_names == ["cats", "dogs"]
    assert summary.total_images == 6
    assert summary.format_counts == {"png": 3, "jpeg": 3}
    assert summary.imbalance_ratio == 1.0
    assert summary.dimensions.min_width == 16
    assert len(summary.preview) == 6
    manifest = image_service.load_manifest(session)
    assert manifest["dataset_fingerprint"] == summary.dataset_fingerprint
    assert len(manifest["images"]) == 6
    path, media = image_service.resolve_preview_image(
        session, summary.preview[0].relative_path
    )
    assert path.is_file() and media in {"image/png", "image/jpeg"}
    with pytest.raises(ImageDatasetError):
        image_service.resolve_preview_image(session, "../image_manifest.json")
    # Ownership: another user cannot fetch it.
    with store.factory() as db:
        assert image_service.get_owned_image_session(
            db, session_id=session.id, user_id=store.other_id
        ) is None


def test_duplicates_counted_and_stored_once(store):
    entries = _valid_entries()
    entries["cats/cat-copy.png"] = entries["cats/cat0.png"]  # same class dup
    entries["dogs/cat-in-dogs.png"] = entries["cats/cat1.png"]  # cross-class
    session = _create(store, entries)
    summary = image_service.image_summary(session)
    assert summary.total_images == 7  # 8 entries, 1 same-class copy removed
    assert summary.duplicate_image_count == 1
    assert summary.duplicate_group_count == 1
    assert summary.cross_class_duplicate_count == 1
    counts = {item.name: item.count for item in summary.classes}
    assert counts == {"cats": 3, "dogs": 4}
    assert summary.imbalance_ratio == pytest.approx(4 / 3)


@pytest.mark.parametrize(
    "bad_name",
    [
        "../evil.png",
        "cats/../../evil.png",
        "/abs/cats/a.png",
        "C:/cats/a.png",
        "cats\\a.png",
        ".hidden/a.png",
        "cats/.hidden.png",
    ],
)
def test_unsafe_entry_names_rejected_with_rollback(store, bad_name):
    entries = _valid_entries()
    entries[bad_name] = _image_bytes()
    with pytest.raises(ImageDatasetError):
        _create(store, entries)
    assert _session_count(store) == 0
    assert list(store.sessions.iterdir()) == []


def test_symlink_entry_rejected(store):
    archive = store.tmp / "link.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in _valid_entries().items():
            zf.writestr(name, data)
        info = zipfile.ZipInfo("cats/link.png")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with store.factory() as db:
        with pytest.raises(ImageDatasetError, match="not a regular file"):
            image_service.create_image_session_from_zip(
                db, user_id=store.owner_id, name="x", archive_path=archive,
                original_filename="link.zip",
            )
    assert _session_count(store) == 0
    assert list(store.sessions.iterdir()) == []


def test_zip_bomb_ratio_rejected(store):
    entries = _valid_entries()
    entries["cats/bomb.png"] = b"\x89PNG\r\n\x1a\n" + b"\0" * (3 * 1024 * 1024)
    with pytest.raises(ImageArchiveTooLarge, match="compression ratio"):
        _create(store, entries)
    assert _session_count(store) == 0


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda e: e.update({"cats/bad.png": b"\x89PNG\r\n\x1a\n" + b"garbage"}),
         "corrupted"),
        (lambda e: e.update({"cats/fake.jpg": _image_bytes(fmt="PNG")}),
         "does not match"),
        (lambda e: e.update({"cats/payload.exe": b"hello"}), "not a supported image"),
        (lambda e: e.update({"loose.png": _image_bytes()}), "not inside a class folder"),
        (lambda e: e.update({"cats/nested/deep.png": _image_bytes()}),
         "not inside a class folder"),
    ],
)
def test_invalid_content_rejected_with_rollback(store, mutate, match):
    entries = _valid_entries()
    mutate(entries)
    with pytest.raises(ImageDatasetError, match=match):
        _create(store, entries)
    assert _session_count(store) == 0
    assert list(store.sessions.iterdir()) == []


def test_layout_requirements(store):
    with pytest.raises(ImageDatasetError, match="at least 2 class"):
        _create(store, {f"cats/c{i}.png": _image_bytes((i * 50, 0, 0)) for i in range(3)})
    entries = _valid_entries()
    del entries["dogs/dog2.jpg"]
    with pytest.raises(ImageDatasetError, match="at least 3 per class"):
        _create(store, entries)
    with pytest.raises(ImageDatasetError, match="not a valid ZIP"):
        bad = store.tmp / "bad.zip"
        bad.write_bytes(b"not a zip at all")
        with store.factory() as db:
            image_service.create_image_session_from_zip(
                db, user_id=store.owner_id, name="x", archive_path=bad,
                original_filename="bad.zip",
            )


def test_limits_enforced(store):
    limits = ImageDatasetLimits.from_settings()
    small = ImageDatasetLimits(**{**limits.__dict__, "max_images": 4})
    with pytest.raises(ImageArchiveTooLarge, match="limit is 4"):
        _create(store, _valid_entries(), limits=small)
    tiny_pixels = ImageDatasetLimits(**{**limits.__dict__, "max_pixels": 100})
    with pytest.raises(ImageDatasetError, match="pixels"):
        _create(store, _valid_entries(), limits=tiny_pixels)
    assert _session_count(store) == 0
    assert list(store.sessions.iterdir()) == []


def test_quotas_and_idempotency(store, monkeypatch):
    session = _create(
        store, _valid_entries(),
        idempotency_key="12345678-1234-5678-1234-567812345678",
        request_hash="f" * 64,
    )
    replay = _create(
        store, _valid_entries(),
        idempotency_key="12345678-1234-5678-1234-567812345678",
        request_hash="f" * 64,
    )
    assert replay.id == session.id
    assert _session_count(store) == 1
    with pytest.raises(ImageUploadConflict):
        _create(
            store, _valid_entries(),
            idempotency_key="12345678-1234-5678-1234-567812345678",
            request_hash="e" * 64,
        )
    monkeypatch.setattr(settings, "MAX_DATASETS_PER_USER", 1)
    with pytest.raises(session_service.DatasetQuotaExceeded):
        _create(store, _valid_entries(), name="second")
    monkeypatch.setattr(settings, "MAX_DATASETS_PER_USER", 100)
    monkeypatch.setattr(settings, "MAX_STORAGE_BYTES_PER_USER", 10)
    with pytest.raises(session_service.DatasetQuotaExceeded):
        _create(store, _valid_entries(), name="third")
    assert _session_count(store) == 1


def test_upload_and_summary_routes(store):
    from starlette.datastructures import UploadFile

    archive = _write_zip(store.tmp / "route.zip", _valid_entries())
    upload = UploadFile(
        filename="pets.zip", file=io.BytesIO(archive.read_bytes())
    )
    user = SimpleNamespace(id=store.owner_id)
    with store.factory() as db:
        created = asyncio.run(
            session_routes.create_image_dataset_from_upload(
                db=db, current_user=user, name="route pets", file=upload,
                notes=None, idempotency_key=None,
            )
        )
    assert created.modality == "image"
    assert created.dataset_meta["image"]["total_images"] == 6
    with store.factory() as db:
        summary = session_routes.get_image_dataset_summary(
            created.id, db=db, current_user=user
        )
    assert summary.class_names == ["cats", "dogs"]
    # Non-zip upload is rejected usefully.
    bad = UploadFile(filename="pets.csv", file=io.BytesIO(b"a,b\n1,2\n"))
    with store.factory() as db:
        with pytest.raises(Exception) as excinfo:
            asyncio.run(
                session_routes.create_image_dataset_from_upload(
                    db=db, current_user=user, name="bad", file=bad,
                    notes=None, idempotency_key=None,
                )
            )
    assert getattr(excinfo.value, "status_code", None) == 422
    # Manifest on disk is valid JSON with hashes.
    manifest_path = store.sessions / created.id / "image_manifest.json"
    payload = json.loads(manifest_path.read_text())
    assert all(len(item["sha256"]) == 64 for item in payload["images"])
