"""Image parity stages 1-2: import sources, layouts, dataset management."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db import crud
from app.db.base import Base
from app.db.models import DatasetSource, Session as SessionModel, User
from app.services import image_dataset_service as image_service
from app.services import image_import_service, image_profile_service, session_service


def _img(color, fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (24, 18), color).save(buffer, format=fmt)
    return buffer.getvalue()


def _entries(per_class=3, prefix=""):
    entries = {}
    for i in range(per_class):
        entries[f"{prefix}cats/cat{i}.png"] = _img((200 - i * 30, 40, 40))
        entries[f"{prefix}dogs/dog{i}.png"] = _img((40, 40, 200 - i * 30))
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
        owner = User(email="parity-owner@example.test", hashed_password="x")
        other = User(email="parity-other@example.test", hashed_password="x")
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
    monkeypatch.setattr(image_profile_service, "SESSIONS_DIR", sessions)
    return SimpleNamespace(
        factory=factory, owner_id=owner_id, other_id=other_id,
        sessions=sessions, uploads=uploads, tmp=tmp_path,
    )


def _create(store, entries, name="pets", **kwargs):
    archive = _write_zip(
        store.tmp / f"{name}-{len(list(store.tmp.glob('*.zip')))}.zip", entries
    )
    with store.factory() as db:
        return image_service.create_image_session_from_zip(
            db, user_id=store.owner_id, name=name, archive_path=archive,
            original_filename="pets.zip", **kwargs,
        )


def test_split_folder_layout_merges_classes_and_records_source_split(store):
    entries = {}
    entries.update(_entries(2, prefix="train/"))
    entries.update({k.replace("cat0", "cat9").replace("dog0", "dog9")
                    .replace("cat1", "cat8").replace("dog1", "dog8"): v
                    for k, v in _entries(2, prefix="test/").items()})
    # distinct bytes per split to avoid duplicate collapsing
    entries["test/cats/cat9.png"] = _img((10, 200, 10))
    entries["test/dogs/dog9.png"] = _img((10, 10, 200))
    session = _create(store, entries)
    summary = image_service.image_summary(session)
    assert summary.class_names == ["cats", "dogs"]
    manifest = image_service.load_manifest(session)
    splits = {e["source_split"] for e in manifest["images"]}
    assert splits == {"train", "test"}


def test_labels_csv_layout_and_metadata_files_ignored(store):
    entries = {"README.md": b"# dataset", "notes.txt": b"hi"}
    rows = ["filename,label"]
    for i in range(3):
        entries[f"images/a{i}.png"] = _img((200 - i * 20, 30, 30))
        entries[f"images/b{i}.png"] = _img((30, 30, 200 - i * 20))
        rows.append(f"a{i}.png,cats")
        rows.append(f"b{i}.png,dogs")
    entries["labels.csv"] = ("\n".join(rows) + "\n").encode()
    session = _create(store, entries)
    assert image_service.image_summary(session).total_images == 6


def test_preview_archive_does_not_persist(store):
    archive = _write_zip(store.tmp / "preview.zip", _entries())
    preview = image_service.preview_image_archive(archive)
    assert preview["importable"] is True
    assert preview["total_images"] == 6
    assert {c["name"] for c in preview["classes"]} == {"cats", "dogs"}
    with store.factory() as db:
        assert db.scalars(select(SessionModel)).all() == []


def test_url_import_uses_safe_downloader_and_provenance(store, monkeypatch):
    archive = _write_zip(store.tmp / "remote.zip", _entries())

    def fake_download(url, handle, max_bytes=None):
        handle.write(archive.read_bytes())
        return "https://example.test/data/pets.zip?signature=secret"

    monkeypatch.setattr(image_import_service, "download_url_to_temp", fake_download)
    with store.factory() as db:
        session = image_import_service.create_image_session_from_url(
            db, user_id=store.owner_id, name="remote",
            url="https://example.test/data/pets.zip?signature=secret",
        )
        assert session.source_type == "image_url"
        source = session.dataset_meta["source"]
        assert source["url"] == "https://example.test/data/pets.zip"
        assert "secret" not in str(session.dataset_meta)
        rows = db.scalars(select(DatasetSource)).all()
        assert len(rows) == 1 and rows[0].provider == "url"


def test_kaggle_import_with_fake_connector(store):
    archive = _write_zip(store.tmp / "kaggle.zip", _entries(prefix="dataset/train/"))

    class FakeConnector:
        def download_archive_to_staging(self, reference, destination, max_bytes=None):
            target = Path(destination) / "dataset.zip"
            target.write_bytes(archive.read_bytes())
            return {"provider": "kaggle", "source_id": reference,
                    "license": "test", "archive_path": str(target)}

    with store.factory() as db:
        session = image_import_service.create_image_session_from_kaggle(
            db, user_id=store.owner_id, name="kaggle pets",
            kaggle_ref="owner/pets", connector=FakeConnector(),
        )
        assert session.source_type == "image_kaggle"
        assert session.dataset_meta["source"]["kaggle_ref"] == "owner/pets"


def test_uci_import_zip_and_fallback(store):
    archive = _write_zip(store.tmp / "uci.zip", _entries())

    def fake_fetch(reference):
        return SimpleNamespace(
            uci_id=123, name="Pets", repository_url="https://archive.ics.uci.edu/dataset/123",
            metadata={"data_url": "https://archive.ics.uci.edu/static/public/123/pets.zip"},
        )

    def fake_download(url, handle, max_bytes=None):
        handle.write(archive.read_bytes())
        return url

    with store.factory() as db:
        session = image_import_service.create_image_session_from_uci(
            db, user_id=store.owner_id, name="uci pets", reference="123",
            fetcher=fake_fetch, downloader=fake_download,
        )
        assert session.source_type == "image_uci"

    def unsupported_fetch(reference):
        return SimpleNamespace(
            uci_id=9, name="Tabular", repository_url="https://archive.ics.uci.edu/dataset/9",
            metadata={"data_url": "https://archive.ics.uci.edu/static/public/9/data.csv"},
        )

    with store.factory() as db:
        with pytest.raises(image_service.ImageDatasetError, match="ZIP"):
            image_import_service.create_image_session_from_uci(
                db, user_id=store.owner_id, name="nope", reference="9",
                fetcher=unsupported_fetch, downloader=fake_download,
            )


def test_sample_dataset_and_duplicate_warning(store):
    with store.factory() as db:
        first = image_import_service.create_image_sample_session(
            db, user_id=store.owner_id
        )
        assert first.source_type == "image_sample"
        assert image_service.image_summary(first).total_images == 36
        second = image_import_service.create_image_sample_session(
            db, user_id=store.owner_id, name="Sample again"
        )
        assert second.dataset_meta["duplicate_of"] == str(first.id)


def test_profile_samples_integrity_clone(store):
    session = _create(store, _entries(per_class=6))
    profile = image_profile_service.image_profile(session)
    assert profile["sampled_images"] == 12
    assert 0 <= profile["quality_score"] <= 100
    assert profile["representation"]["feature_names"]
    assert profile["representation"]["clustering"] is not None
    samples = image_service.image_samples(session, class_name="cats", limit=2)
    assert samples["total"] == 6 and len(samples["items"]) == 2
    assert image_service.image_integrity(session)["ok"] is True
    with store.factory() as db:
        clone = image_service.clone_image_session(
            db, session=session, user_id=store.owner_id
        )
        assert clone.id != session.id
        assert clone.dataset_meta["source"]["cloned_from"] == str(session.id)
        assert image_service.image_integrity(clone)["ok"] is True


def test_modality_filter_and_count(store):
    _create(store, _entries(), name="img1")
    with store.factory() as db:
        items = crud.list_sessions(db, user_id=store.owner_id, modality="image")
        assert len(items) == 1
        assert crud.count_sessions(db, user_id=store.owner_id, modality="tabular") == 0
        assert crud.count_sessions(db, user_id=store.owner_id, modality="image") == 1
