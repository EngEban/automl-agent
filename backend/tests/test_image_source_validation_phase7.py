"""Phase 7 source validation with controlled fixtures (not live integrations)."""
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
from app.core.connectors import kaggle as kaggle_module
from app.core import uci_import
from app.db.base import Base
from app.db.models import Session as SessionModel, User
from app.services import dataset_import_service, image_dataset_service, image_import_service, session_service


def _archive(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for class_name, color in (("cats", (220, 40, 40)), ("dogs", (40, 40, 220))):
            for index in range(3):
                buffer = io.BytesIO()
                Image.new("RGB", (24, 24), tuple(min(255, c + index) for c in color)).save(buffer, format="PNG")
                archive.writestr(f"{class_name}/{index}.png", buffer.getvalue())
    return path


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="sources@example.test", hashed_password="x")
        other = User(email="sources-other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.commit()
        owner_id, other_id = owner.id, other.id
    storage = tmp_path / "storage"
    (storage / "sessions").mkdir(parents=True)
    (storage / "uploads" / "imports").mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "UPLOAD_DIR", storage / "uploads")
    monkeypatch.setattr(session_service, "SESSIONS_DIR", storage / "sessions")
    monkeypatch.setattr(image_dataset_service, "SESSIONS_DIR", storage / "sessions")
    return SimpleNamespace(factory=factory, owner_id=owner_id, other_id=other_id,
                           tmp=tmp_path, storage=storage)


def _run_job(store, modality, source, request, staged=None):
    with store.factory() as db:
        job = dataset_import_service.create_import_job(
            db, user_id=store.owner_id, modality=modality, source_kind=source,
            request=request, staged_path=str(staged) if staged else None)
        return dataset_import_service.execute_import_job(db, str(job.id))


def test_all_image_sources_with_controlled_fixtures(store, monkeypatch):
    archive = _archive(store.tmp / "pets.zip")
    staged_dir = store.storage / "uploads" / "imports" / "job-upload"
    staged_dir.mkdir(parents=True)
    staged = staged_dir / "archive.part"
    staged.write_bytes(archive.read_bytes())
    assert _run_job(store, "image", "upload", {"name": "upload", "original_filename": "pets.zip"}, staged)["status"] == "succeeded"
    assert not staged.exists()

    monkeypatch.setattr(image_import_service, "download_url_to_temp",
                        lambda url, handle, max_bytes=None: (handle.write(archive.read_bytes()), url)[1])
    assert _run_job(store, "image", "url", {"name": "url", "url": "https://example.test/pets.zip"})["status"] == "succeeded"

    class FakeKaggle:
        def download_archive_to_staging(self, reference, destination, max_bytes=None):
            target = Path(destination) / "pets.zip"
            target.write_bytes(archive.read_bytes())
            return {"archive_path": str(target), "license": "test"}
    monkeypatch.setattr(kaggle_module, "KaggleConnector", FakeKaggle)
    assert _run_job(store, "image", "kaggle", {"name": "kaggle", "kaggle_ref": "owner/pets"})["status"] == "succeeded"

    monkeypatch.setattr(uci_import, "fetch_uci_dataset", lambda ref: SimpleNamespace(
        uci_id=123, name="Pets", repository_url="https://archive.ics.uci.edu/dataset/123",
        metadata={"data_url": "https://archive.ics.uci.edu/static/public/123/pets.zip"}))
    assert _run_job(store, "image", "uci", {"name": "uci", "reference": "123"})["status"] == "succeeded"
    assert _run_job(store, "image", "sample", {"name": "sample"})["status"] == "succeeded"

    with store.factory() as db:
        sessions = db.scalars(select(SessionModel)).all()
        assert len(sessions) == 5
        assert all(s.current_dataset_version_id for s in sessions)
        assert dataset_import_service.get_owned_job(db, job_id="missing", user_id=store.other_id) is None
