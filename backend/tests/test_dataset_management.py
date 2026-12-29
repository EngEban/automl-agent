"""Focused ownership, rename, safe deletion, and import integration tests."""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import sessions as session_routes
from app.config.settings import settings
from app.core.connectors.kaggle import KaggleAuthenticationError
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    Artifact,
    DatasetSource,
    Experiment,
    Message,
    ModelVersion,
    Operation,
    RunEvent,
    Session as SessionModel,
    User,
)
from app.schemas.session import SessionCreateKaggle, SessionDeleteRequest, SessionRename
from app.services import session_service


@pytest.fixture
def dataset_store(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="dataset-owner@example.test", hashed_password="test-only")
        other = User(email="dataset-other@example.test", hashed_password="test-only")
        db.add_all([owner, other])
        db.commit()
        owner_id, other_id = owner.id, other.id

    storage = tmp_path / "storage"
    sessions = storage / "sessions"
    uploads = storage / "uploads"
    reports = storage / "reports"
    models = storage / "models"
    figures = storage / "figures"
    for directory in (sessions, uploads, reports, models, figures):
        directory.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(settings, "REPORT_DIR", reports)
    monkeypatch.setattr(settings, "MODEL_DIR", models)
    monkeypatch.setattr(settings, "FIGURE_DIR", figures)
    monkeypatch.setattr(session_service, "SESSIONS_DIR", sessions)
    result = SimpleNamespace(
        engine=engine,
        factory=factory,
        owner_id=owner_id,
        other_id=other_id,
        storage=storage,
        sessions=sessions,
        uploads=uploads,
        reports=reports,
        models=models,
    )
    try:
        yield result
    finally:
        engine.dispose()


def _user(user_id):
    return SimpleNamespace(id=user_id)


def _preview_and_delete(session_id, db, user):
    preview = session_routes.preview_delete_session(session_id, db, user)
    return session_routes.delete_session(
        session_id,
        SessionDeleteRequest(
            confirmation_phrase=preview.confirmation_phrase,
            dependency_fingerprint=preview.dependency_fingerprint,
        ),
        db,
        user,
    )


def _create_session(db, store, *, owner_id=None, source_type="url", source_path="https://example.test/data.csv", status="created"):
    obj = SessionModel(
        id=str(uuid.uuid4()),
        user_id=owner_id or store.owner_id,
        name="Before rename",
        source_type=source_type,
        source_path=source_path,
        status=status,
        dataset_meta={},
    )
    db.add(obj)
    db.commit()
    return obj


def test_rename_normalizes_name_preserves_session_and_data(dataset_store):
    with dataset_store.factory() as db:
        session = _create_session(db, dataset_store)
        raw_path = dataset_store.sessions / session.id
        raw_path.mkdir()
        raw_data = raw_path / "raw.pkl"
        raw_data.write_bytes(b"unchanged dataset bytes")

        renamed = session_routes.rename_session(
            session.id,
            SessionRename(name="  New display name  "),
            db,
            _user(dataset_store.owner_id),
        )

        assert renamed.id == session.id
        assert renamed.name == "New display name"
        assert raw_data.read_bytes() == b"unchanged dataset bytes"


@pytest.mark.parametrize("name", ["   ", "invalid\nname", "x" * 256])
def test_rename_rejects_empty_control_and_oversized_names(dataset_store, name):
    with dataset_store.factory() as db:
        session = _create_session(db, dataset_store)
        with pytest.raises(HTTPException) as exc_info:
            session_routes.rename_session(
                session.id,
                SessionRename.model_construct(name=name),
                db,
                _user(dataset_store.owner_id),
            )
        assert exc_info.value.status_code == 422
        assert db.get(SessionModel, session.id).name == "Before rename"


def test_rename_and_delete_hide_sessions_from_other_owners(dataset_store):
    with dataset_store.factory() as db:
        session = _create_session(db, dataset_store)
        for operation in (
            lambda: session_routes.rename_session(
                session.id, SessionRename(name="Private"), db, _user(dataset_store.other_id)
            ),
            lambda: session_routes.delete_session(
                session.id,
                SessionDeleteRequest(confirmation_phrase="DELETE x", dependency_fingerprint="0" * 64),
                db,
                _user(dataset_store.other_id),
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                operation()
            assert exc_info.value.status_code == 404
        assert db.get(SessionModel, session.id) is not None


def test_library_listing_is_owner_scoped_and_paginates(dataset_store):
    with dataset_store.factory() as db:
        own_first = _create_session(db, dataset_store, source_type="upload")
        own_second = _create_session(db, dataset_store, source_type="kaggle")
        other = _create_session(db, dataset_store, owner_id=dataset_store.other_id)

        first_page = session_routes.list_sessions(
            db, _user(dataset_store.owner_id), limit=1, offset=0
        )
        second_page = session_routes.list_sessions(
            db, _user(dataset_store.owner_id), limit=1, offset=1
        )

        assert len(first_page) == len(second_page) == 1
        assert {first_page[0].id, second_page[0].id} == {own_first.id, own_second.id}
        assert {first_page[0].source_type, second_page[0].source_type} == {"upload", "kaggle"}
        assert other.id not in {first_page[0].id, second_page[0].id}


def test_kaggle_authentication_errors_are_safe_api_responses(dataset_store, monkeypatch, caplog):
    def fail_with_secret(*_args, **_kwargs):
        raise KaggleAuthenticationError("token=must-not-be-reflected")

    monkeypatch.setattr(session_service, "create_session_from_kaggle", fail_with_secret)
    with dataset_store.factory() as db:
        with pytest.raises(HTTPException) as exc_info:
            session_routes.create_from_kaggle(
                SessionCreateKaggle(name="Private dataset", kaggle_ref="owner/dataset"),
                db,
                _user(dataset_store.owner_id),
            )

        assert exc_info.value.status_code == 503
        assert "credentials" in exc_info.value.detail.lower()
        assert "must-not-be-reflected" not in exc_info.value.detail
        assert "must-not-be-reflected" not in caplog.text


def test_url_import_uses_secure_existing_loader_and_normalizes_name(dataset_store, monkeypatch):
    loaded = pd.DataFrame({"feature": [1, 2], "target": ["no", "yes"]})
    monkeypatch.setattr(session_service, "load_from_url", lambda url: loaded if url.endswith("data.csv") else None)
    with dataset_store.factory() as db:
        created = session_service.create_session_from_url(
            db,
            user_id=dataset_store.owner_id,
            name="  Remote data  ",
            url="https://public.example.test/data.csv",
        )
        assert created.name == "Remote data"
        assert created.source_type == "url"
        assert created.source_path == "https://public.example.test/data.csv"
        assert (dataset_store.sessions / created.id / "raw.pkl").is_file()


def test_kaggle_import_normalizes_url_and_commits_session_with_provenance_atomically(
    dataset_store, monkeypatch
):
    observed_references = []

    class FakeConnector:
        def download_to_staging(self, reference, destination, max_bytes=None):
            observed_references.append(reference)
            destination.mkdir(parents=True, exist_ok=True)
            csv_path = destination / "dataset.csv"
            csv_path.write_text("feature,target\n1,no\n2,yes\n", encoding="utf-8")
            return {
                "provider": "kaggle",
                "source_id": reference,
                "license": "Kaggle API",
                "file_path": str(csv_path),
            }

    monkeypatch.setattr(session_service, "KaggleConnector", FakeConnector)
    with dataset_store.factory() as db:
        created = session_service.create_session_from_kaggle(
            db,
            user_id=dataset_store.owner_id,
            name="Kaggle import",
            kaggle_ref="https://www.kaggle.com/datasets/Owner/Dataset/versions/2",
        )
        provenance = db.scalars(
            select(DatasetSource).where(DatasetSource.session_id == created.id)
        ).one()
        assert observed_references == ["owner/dataset/2"]
        assert created.source_type == "kaggle"
        assert provenance.source_id == "owner/dataset/2"
        assert (dataset_store.sessions / created.id / "raw.pkl").is_file()


def test_kaggle_database_failure_rolls_back_session_and_provenance_together(
    dataset_store, monkeypatch
):
    class FakeConnector:
        def download_to_staging(self, reference, destination, max_bytes=None):
            destination.mkdir(parents=True, exist_ok=True)
            csv_path = destination / "dataset.csv"
            csv_path.write_text("feature\n1\n2\n", encoding="utf-8")
            return {
                "provider": "kaggle",
                "source_id": reference,
                "license": "Kaggle API",
                "file_path": str(csv_path),
            }

    monkeypatch.setattr(session_service, "KaggleConnector", FakeConnector)
    with dataset_store.factory() as db:
        monkeypatch.setattr(db, "commit", lambda: (_ for _ in ()).throw(RuntimeError("db unavailable")))
        with pytest.raises(RuntimeError):
            session_service.create_session_from_kaggle(
                db,
                user_id=dataset_store.owner_id,
                name="Kaggle import",
                kaggle_ref="owner/dataset",
            )
        assert db.scalar(select(func.count()).select_from(SessionModel)) == 0
        assert db.scalar(select(func.count()).select_from(DatasetSource)) == 0
        assert list(dataset_store.sessions.iterdir()) == []


def test_kaggle_import_keeps_files_when_commit_succeeded_but_acknowledgement_was_lost(
    dataset_store, monkeypatch
):
    class FakeConnector:
        def download_to_staging(self, reference, destination, max_bytes=None):
            destination.mkdir(parents=True, exist_ok=True)
            csv_path = destination / "dataset.csv"
            csv_path.write_text("feature\n1\n2\n", encoding="utf-8")
            return {
                "provider": "kaggle",
                "source_id": reference,
                "license": "Kaggle API",
                "file_path": str(csv_path),
            }

    monkeypatch.setattr(session_service, "KaggleConnector", FakeConnector)
    with dataset_store.factory() as db:
        commit = db.commit

        def commit_then_raise():
            # Fresh-review M3: the Kaggle attempt reservation commits
            # its own audit-log row before staging. Only the final
            # session/provenance commit loses its acknowledgement.
            loses_ack = any(
                isinstance(obj, (SessionModel, DatasetSource))
                for obj in db.new
            )
            commit()
            if loses_ack:
                raise RuntimeError("lost commit acknowledgement")

        monkeypatch.setattr(db, "commit", commit_then_raise)
        created = session_service.create_session_from_kaggle(
            db,
            user_id=dataset_store.owner_id,
            name="Kaggle import",
            kaggle_ref="owner/dataset",
        )
        assert db.get(SessionModel, created.id) is not None
        assert db.scalar(select(func.count()).select_from(DatasetSource)) == 1
        assert (dataset_store.sessions / created.id / "raw.pkl").is_file()


def test_delete_removes_only_owned_session_storage_and_exact_upload_copy(dataset_store):
    with dataset_store.factory() as db:
        session_id = str(uuid.uuid4())
        upload_copy = dataset_store.uploads / f"{session_id}.csv"
        upload_copy.write_bytes(b"age,value\n1,2\n")
        session_dir = dataset_store.sessions / session_id
        session_dir.mkdir()
        raw_path = session_dir / "raw.pkl"
        raw_path.write_bytes(b"cached dataframe")
        outside_file = dataset_store.storage / "keep.csv"
        outside_file.write_bytes(b"do not remove")
        session = SessionModel(
            id=session_id,
            user_id=dataset_store.owner_id,
            name="Disposable input",
            source_type="upload",
            source_path=str(upload_copy),
            status="created",
            dataset_meta={},
        )
        db.add(session)
        db.commit()

        result = _preview_and_delete(session_id, db, _user(dataset_store.owner_id))

        assert result.deleted is True
        assert result.cleanup_pending is False
        assert db.get(SessionModel, session_id) is None
        assert not session_dir.exists()
        assert not upload_copy.exists()
        assert outside_file.read_bytes() == b"do not remove"


def test_delete_blocks_active_session_without_touching_storage(dataset_store):
    with dataset_store.factory() as db:
        session = _create_session(db, dataset_store, status="running")
        session_dir = dataset_store.sessions / session.id
        session_dir.mkdir()
        raw_path = session_dir / "raw.pkl"
        raw_path.write_bytes(b"keep while active")

        with pytest.raises(HTTPException) as exc_info:
            _preview_and_delete(session.id, db, _user(dataset_store.owner_id))

        assert exc_info.value.status_code == 409
        assert raw_path.read_bytes() == b"keep while active"
        assert db.get(SessionModel, session.id) is not None


def test_delete_preserves_runs_models_artifacts_messages_and_operations(dataset_store):
    with dataset_store.factory() as db:
        session = _create_session(db, dataset_store)
        run = AnalysisRun(
            id=str(uuid.uuid4()),
            session_id=session.id,
            requested_by=dataset_store.owner_id,
            status="succeeded",
            progress_percent=100,
            config_json={},
        )
        db.add(run)
        db.flush()
        experiment = Experiment(
            id=str(uuid.uuid4()),
            run_id=run.id,
            session_id=session.id,
            name="Keep this model history",
            config_json={},
        )
        db.add(experiment)
        db.add_all([
            RunEvent(run_id=run.id, sequence=1, event_type="completed", progress_percent=100, payload={}),
            ModelVersion(
                experiment_id=experiment.id,
                version=1,
                model_name="Saved model",
                artifact_uri=str(dataset_store.sessions / session.id / "model.pkl"),
                schema_json={},
                metrics_json={},
                parameters_json={},
            ),
            Artifact(
                session_id=session.id,
                artifact_type="report",
                file_path=str(dataset_store.reports / "report.json"),
                meta={},
            ),
            Message(session_id=session.id, role="assistant", content="Saved analysis history"),
            Operation(session_id=session.id, op_type="feature_selection", details={}),
            DatasetSource(session_id=session.id, provider="kaggle", source_id="owner/dataset"),
        ])
        db.commit()

        preview = session_routes.preview_delete_session(
            session.id, db, _user(dataset_store.owner_id)
        )
        assert len(preview.runs) == 1
        assert len(preview.experiments) == 1
        assert len(preview.model_versions) == 1
        assert len(preview.artifacts) == 1
        result = session_routes.delete_session(
            session.id,
            SessionDeleteRequest(
                confirmation_phrase=preview.confirmation_phrase,
                dependency_fingerprint=preview.dependency_fingerprint,
            ),
            db,
            _user(dataset_store.owner_id),
        )
        assert result.deleted is True
        assert db.get(SessionModel, session.id) is None
        assert db.get(AnalysisRun, run.id) is None
        assert db.scalar(select(func.count()).select_from(ModelVersion)) == 0
        assert db.scalar(select(func.count()).select_from(Artifact)) == 0
        assert db.scalar(select(func.count()).select_from(Message)) == 0
        assert db.scalar(select(func.count()).select_from(Operation)) == 0


def test_delete_rejects_uncontained_upload_source_path(dataset_store):
    with dataset_store.factory() as db:
        outside = dataset_store.storage / "other-user.csv"
        outside.write_bytes(b"not this session")
        session = _create_session(
            db,
            dataset_store,
            source_type="upload",
            source_path=str(outside),
        )

        preview = session_routes.preview_delete_session(
            session.id, db, _user(dataset_store.owner_id)
        )
        assert preview.safe_to_delete is False
        with pytest.raises(HTTPException) as exc_info:
            session_routes.delete_session(
                session.id,
                SessionDeleteRequest(
                    confirmation_phrase=preview.confirmation_phrase,
                    dependency_fingerprint=preview.dependency_fingerprint,
                ),
                db,
                _user(dataset_store.owner_id),
            )

        assert exc_info.value.status_code == 409
        assert outside.read_bytes() == b"not this session"
        assert db.get(SessionModel, session.id) is not None


def test_partial_cleanup_is_reported_and_retried_by_maintenance(dataset_store, monkeypatch):
    with dataset_store.factory() as db:
        session = _create_session(db, dataset_store)
        session_dir = dataset_store.sessions / session.id
        session_dir.mkdir()
        (session_dir / "raw.pkl").write_bytes(b"dataset")
        real_rmtree = session_service.shutil.rmtree

        def fail_tombstone_cleanup(path, *args, **kwargs):
            if ".dataset-delete-" in Path(path).name:
                raise PermissionError("synthetic cleanup failure")
            return real_rmtree(path, *args, **kwargs)

        monkeypatch.setattr(session_service.shutil, "rmtree", fail_tombstone_cleanup)
        result = _preview_and_delete(session.id, db, _user(dataset_store.owner_id))
        tombstones = list(dataset_store.sessions.glob(f".dataset-delete-{session.id}-*"))
        assert result.cleanup_pending is True
        assert db.get(SessionModel, session.id) is None
        assert len(tombstones) == 1

        monkeypatch.setattr(session_service.shutil, "rmtree", real_rmtree)
        # GET no longer runs global cleanup (CR2-14); scheduled
        # maintenance retries the tombstone removal.
        session_service.reconcile_session_deletion_storage(db)
        assert not tombstones[0].exists()


def test_delete_restores_storage_when_commit_fails_before_row_removal(dataset_store, monkeypatch):
    with dataset_store.factory() as db:
        session_id = str(uuid.uuid4())
        upload_copy = dataset_store.uploads / f"{session_id}.csv"
        upload_copy.write_bytes(b"source data")
        session_dir = dataset_store.sessions / session_id
        session_dir.mkdir()
        raw_path = session_dir / "raw.pkl"
        raw_path.write_bytes(b"cached dataset")
        session = SessionModel(
            id=session_id,
            user_id=dataset_store.owner_id,
            name="Keep on rollback",
            source_type="upload",
            source_path=str(upload_copy),
            status="created",
            dataset_meta={},
        )
        db.add(session)
        db.commit()

        monkeypatch.setattr(db, "commit", lambda: (_ for _ in ()).throw(RuntimeError("db failure")))
        with pytest.raises(HTTPException) as exc_info:
            _preview_and_delete(session_id, db, _user(dataset_store.owner_id))

        assert exc_info.value.status_code == 503
        assert db.get(SessionModel, session_id) is not None
        assert raw_path.read_bytes() == b"cached dataset"
        assert upload_copy.read_bytes() == b"source data"


def test_delete_handles_lost_commit_acknowledgement_without_restoring_deleted_data(dataset_store, monkeypatch):
    with dataset_store.factory() as db:
        session = _create_session(db, dataset_store)
        session_dir = dataset_store.sessions / session.id
        session_dir.mkdir()
        (session_dir / "raw.pkl").write_bytes(b"deleted dataset")
        real_commit = db.commit

        def commit_then_raise():
            real_commit()
            raise RuntimeError("acknowledgement lost")

        monkeypatch.setattr(db, "commit", commit_then_raise)
        result = _preview_and_delete(session.id, db, _user(dataset_store.owner_id))

        assert result.deleted is True
        assert db.get(SessionModel, session.id) is None
        assert not session_dir.exists()


def test_deletion_reconciliation_restores_when_database_keeps_the_session(dataset_store, monkeypatch):
    with dataset_store.factory() as db:
        session_id = str(uuid.uuid4())
        original = dataset_store.sessions / session_id
        original.mkdir()
        (original / "raw.pkl").write_bytes(b"still owned")
        session = SessionModel(
            id=session_id,
            user_id=dataset_store.owner_id,
            name="Recover after interruption",
            source_type="upload",
            source_path=str(dataset_store.uploads / f"{session_id}.csv"),
            status="created",
            dataset_meta={},
        )
        db.add(session)
        db.commit()
        original_upload = dataset_store.uploads / f"{session_id}.csv"
        original_upload.write_bytes(b"upload copy")
        token = "a" * 32
        dir_tombstone = dataset_store.sessions / f".{session_id}.deleting-{token}"
        upload_tombstone = dataset_store.uploads / f".{session_id}.deleting-{token}.csv"
        os.replace(original, dir_tombstone)
        os.replace(original_upload, upload_tombstone)

        session_service.reconcile_session_deletion_storage(db)

        assert (original / "raw.pkl").read_bytes() == b"still owned"
        assert original_upload.read_bytes() == b"upload copy"
        assert not dir_tombstone.exists()
        assert not upload_tombstone.exists()


def test_deletion_reconciliation_uses_session_row_lock(dataset_store, monkeypatch):
    with dataset_store.factory() as db:
        session_id = str(uuid.uuid4())
        session = SessionModel(
            id=session_id,
            user_id=dataset_store.owner_id,
            name="Wait for delete transaction",
            source_type="url",
            source_path="https://example.test/data.csv",
            status="created",
            dataset_meta={},
        )
        db.add(session)
        db.commit()
        tombstone = dataset_store.sessions / f".{session_id}.deleting-{'a' * 32}"
        tombstone.mkdir()
        (tombstone / "raw.pkl").write_bytes(b"keep until transaction resolves")

        original_scalars = db.scalars
        lock_flags = []

        def record_lock(statement):
            lock_flags.append(statement._for_update_arg is not None)
            return original_scalars(statement)

        monkeypatch.setattr(db, "scalars", record_lock)
        session_service.reconcile_session_deletion_storage(db)

        assert lock_flags == [True]
        assert not tombstone.exists()
        assert (dataset_store.sessions / session_id / "raw.pkl").read_bytes() == (
            b"keep until transaction resolves"
        )


def test_deletion_reconciliation_never_removes_storage_when_database_is_unavailable(
    dataset_store, monkeypatch
):
    with dataset_store.factory() as db:
        session_id = str(uuid.uuid4())
        tombstone = dataset_store.sessions / f".{session_id}.deleting-{'b' * 32}"
        tombstone.mkdir()
        content = tombstone / "raw.pkl"
        content.write_bytes(b"retain until database is available")

        def unavailable(_statement):
            raise RuntimeError("database unavailable")

        monkeypatch.setattr(db, "scalars", unavailable)
        session_service.reconcile_session_deletion_storage(db)

        assert content.read_bytes() == b"retain until database is available"
