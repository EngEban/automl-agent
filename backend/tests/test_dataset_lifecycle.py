from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import sessions as session_routes
from app.api.routes import chat as chat_routes
from app.api.routes import model_registry as model_registry_routes
from app.config.settings import settings
from app.db.base import Base
from app.db.models import (
    AnalysisPlan,
    AnalysisRun,
    Artifact,
    Experiment,
    Message,
    ModelVersion,
    Operation,
    PredictionHistoryModelResult,
    PredictionHistoryOperation,
    RunEvent,
    Session as SessionModel,
    SessionRecentUsage,
    User,
)
from app.schemas.session import SessionDeleteRequest
from app.schemas.feature_analysis import FeatureAnalysisRequest
from app.services import session_service


@pytest.fixture
def lifecycle_store(tmp_path, monkeypatch):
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
        owner = User(email="lifecycle-owner@example.test", hashed_password="test-only")
        other = User(email="lifecycle-other@example.test", hashed_password="test-only")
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
    for name, value in (
        ("STORAGE_DIR", storage),
        ("UPLOAD_DIR", uploads),
        ("REPORT_DIR", reports),
        ("MODEL_DIR", models),
        ("FIGURE_DIR", figures),
    ):
        monkeypatch.setattr(settings, name, value)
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


def _user(user_id: str):
    return SimpleNamespace(id=user_id)


def _session(db, store, *, owner_id=None, name="Dataset", source_type="url", status="created"):
    item = SessionModel(
        id=str(uuid.uuid4()),
        user_id=owner_id or store.owner_id,
        name=name,
        source_type=source_type,
        source_path="https://example.test/data.csv",
        status=status,
        dataset_meta={"original_filename": "data.csv"},
    )
    db.add(item)
    db.commit()
    return item


def _delete_request(preview):
    return SessionDeleteRequest(
        confirmation_phrase=preview.confirmation_phrase,
        dependency_fingerprint=preview.dependency_fingerprint,
    )


def test_archive_restore_are_owner_scoped_and_control_active_listing(lifecycle_store):
    with lifecycle_store.factory() as db:
        active = _session(db, lifecycle_store, name="Active")
        archived = _session(db, lifecycle_store, name="Archived")
        foreign = _session(db, lifecycle_store, owner_id=lifecycle_store.other_id, name="Foreign")

        archived_result = session_routes.archive_session(
            archived.id, db, _user(lifecycle_store.owner_id)
        )
        assert archived_result.archived_at is not None
        active_items = session_routes.list_sessions(
            db, _user(lifecycle_store.owner_id), limit=50, offset=0
        )
        assert {item.id for item in active_items} == {active.id}, [
            (item.id, item.name, item.archived_at) for item in active_items
        ]
        assert [item.id for item in session_routes.list_sessions(
            db, _user(lifecycle_store.owner_id), limit=50, offset=0, archived_only=True
        )] == [archived.id]

        with pytest.raises(HTTPException) as exc_info:
            session_routes.archive_session(foreign.id, db, _user(lifecycle_store.owner_id))
        assert exc_info.value.status_code == 404

        restored = session_routes.restore_session(archived.id, db, _user(lifecycle_store.owner_id))
        assert restored.archived_at is None
        assert {item.id for item in session_routes.list_sessions(
            db, _user(lifecycle_store.owner_id), limit=50, offset=0
        )} == {active.id, archived.id}
        assert db.get(SessionModel, foreign.id) is not None


def test_archived_sessions_are_excluded_from_recent_use_and_new_selection(lifecycle_store):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store)
        db.add(SessionRecentUsage(
            user_id=lifecycle_store.owner_id,
            session_id=item.id,
            last_used_at=datetime.now(timezone.utc),
        ))
        db.commit()
        session_routes.archive_session(item.id, db, _user(lifecycle_store.owner_id))

        assert session_routes.recommend_sessions(db, _user(lifecycle_store.owner_id)) == []
        with pytest.raises(HTTPException) as exc_info:
            session_routes.use_session(item.id, db, _user(lifecycle_store.owner_id))
        assert exc_info.value.status_code == 409
        assert db.get(SessionRecentUsage, (lifecycle_store.owner_id, item.id)) is not None


def test_archiving_keeps_history_accessible_and_rejects_new_analysis(lifecycle_store):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store)
        session_dir = lifecycle_store.sessions / item.id
        session_dir.mkdir()
        model_path = session_dir / "model.joblib"
        model_path.write_bytes(b"model")
        run = AnalysisRun(
            session_id=item.id,
            requested_by=lifecycle_store.owner_id,
            status="awaiting_approval",
            config_json={},
        )
        db.add(run)
        db.flush()
        experiment = Experiment(run_id=run.id, session_id=item.id, name="History", config_json={})
        db.add(experiment)
        db.flush()
        model = ModelVersion(
            experiment_id=experiment.id,
            version=1,
            model_name="Historical model",
            artifact_uri=str(model_path),
            schema_json={},
            metrics_json={},
            parameters_json={},
        )
        db.add_all([
            model,
            Message(session_id=item.id, role="assistant", content="Historical result"),
        ])
        db.commit()

        session_routes.archive_session(item.id, db, _user(lifecycle_store.owner_id))

        assert session_routes.get_session(item.id, db, _user(lifecycle_store.owner_id)).archived_at is not None
        assert chat_routes.list_messages(item.id, db, _user(lifecycle_store.owner_id))[0].content == "Historical result"
        assert model_registry_routes.get_registered_model(
            uuid.UUID(model.id), db, _user(lifecycle_store.owner_id)
        ).id == model.id
        assert db.get(AnalysisRun, run.id).status == "awaiting_approval"
        with pytest.raises(HTTPException) as exc_info:
            chat_routes.lock_active_session_for_new_analysis(
                db, item.id, lifecycle_store.owner_id
            )
        assert exc_info.value.status_code == 409
        with pytest.raises(HTTPException) as feature_exc:
            session_routes.analyze_session_features(
                item.id,
                FeatureAnalysisRequest(max_features=1),
                db,
                _user(lifecycle_store.owner_id),
            )
        assert feature_exc.value.status_code == 409
        assert db.scalar(select(func.count()).select_from(AnalysisRun)) == 1


def test_postgresql_archive_and_new_run_requests_serialize_on_session_lock():
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from uuid import uuid4

    from sqlalchemy import create_engine, select, text
    from sqlalchemy.engine import make_url
    from sqlalchemy.orm import sessionmaker

    from app.db import crud

    database_url = os.environ.get("MODEL_REGISTRY_TEST_DATABASE_URL")
    if (
        not database_url
        or os.environ.get("MODEL_REGISTRY_TEST_DATABASE_DISPOSABLE") != "1"
        or make_url(database_url).database != "melyron_registry_test"
    ):
        pytest.skip("Requires the explicitly disposable melyron_registry_test PostgreSQL database.")

    engine = create_engine(database_url, pool_pre_ping=True)
    with engine.connect() as connection:
        if connection.scalar(text("SELECT current_database()")) != "melyron_registry_test":
            engine.dispose()
            pytest.skip("The configured PostgreSQL URL did not connect to melyron_registry_test.")
        # The database is migrated to head by conftest provisioning; accept
        # any revision at or past the lifecycle migration by checking the
        # migrated schema itself instead of pinning one historical revision.
        has_lifecycle_column = connection.scalar(
            text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'sessions' AND column_name = 'archived_at'"
            )
        )
        if not has_lifecycle_column:
            engine.dispose()
            pytest.skip("The dedicated PostgreSQL database has not been upgraded to the lifecycle migration.")

    factory = sessionmaker(bind=engine, expire_on_commit=False)
    owner_id = None
    session_id = str(uuid.uuid4())
    barrier = threading.Barrier(2)
    try:
        with factory() as db:
            owner = User(email=f"lifecycle-race-{uuid4()}@example.test", hashed_password="test-only")
            db.add(owner)
            db.flush()
            owner_id = str(owner.id)
            item = SessionModel(
                id=session_id,
                user_id=owner_id,
                name="Concurrent archive and run",
                source_type="url",
                source_path="https://example.test/data.csv",
                status="created",
                dataset_meta={},
            )
            db.add(item)
            db.commit()

        def archive():
            with factory() as db:
                barrier.wait(timeout=15)
                session_service.archive_owned_session(db, session_id=session_id, user_id=owner_id)
            return "archived"

        def start_run():
            with factory() as db:
                barrier.wait(timeout=15)
                try:
                    chat_routes.lock_active_session_for_new_analysis(db, session_id, owner_id)
                    db.add(AnalysisRun(
                        session_id=session_id,
                        requested_by=owner_id,
                        status="queued",
                        config_json={"message": "Concurrent request"},
                    ))
                    db.commit()
                    return "created"
                except HTTPException as exc:
                    assert exc.status_code == 409
                    return "rejected"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda fn: fn(), (archive, start_run)))

        assert outcomes[0] == "archived"
        with factory() as db:
            stored = crud.get_session(db, session_id)
            assert stored is not None and stored.archived_at is not None
            runs = db.scalars(select(AnalysisRun).where(AnalysisRun.session_id == session_id)).all()
            assert len(runs) <= 1
            if runs:
                assert runs[0].status == "queued"
                # The archive operation must not cancel or rewrite an existing run.
                assert outcomes[1] == "created"
            else:
                assert outcomes[1] == "rejected"
    finally:
        if owner_id is not None:
            with factory() as db:
                owner = db.get(User, owner_id)
                if owner is not None:
                    db.delete(owner)
                    db.commit()
        engine.dispose()


def test_delete_preview_lists_dependencies_files_and_preserved_prediction_snapshots(lifecycle_store):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store, source_type="upload")
        upload = lifecycle_store.uploads / f"{item.id}.csv"
        upload.write_text("feature,target\n1,2\n", encoding="utf-8")
        item.source_path = str(upload)
        session_dir = lifecycle_store.sessions / item.id
        session_dir.mkdir()
        (session_dir / "raw.pkl").write_bytes(b"dataset-cache")
        report = lifecycle_store.reports / "owned-report.pdf"
        report.write_bytes(b"pdf")
        html_report = lifecycle_store.reports / "owned-report.html"
        html_report.write_text("<p>report</p>", encoding="utf-8")

        run = AnalysisRun(
            session_id=item.id,
            requested_by=lifecycle_store.owner_id,
            status="succeeded",
            config_json={},
        )
        db.add(run)
        db.flush()
        experiment = Experiment(run_id=run.id, session_id=item.id, name="Experiment", config_json={})
        db.add(experiment)
        db.flush()
        model = ModelVersion(
            experiment_id=experiment.id,
            version=1,
            model_name="Saved estimator",
            artifact_uri=str(session_dir / "model.joblib"),
            schema_json={},
            metrics_json={},
            parameters_json={},
        )
        db.add_all([
            model,
            Artifact(
                session_id=item.id,
                artifact_type="report",
                file_path=str(report),
                meta={"html_path": str(lifecycle_store.reports / "owned-report.html"), "run_id": run.id},
            ),
            Message(session_id=item.id, role="assistant", content="History"),
            Operation(session_id=item.id, op_type="cleanup", details={}),
            RunEvent(run_id=run.id, sequence=1, event_type="completed", payload={}),
            AnalysisPlan(run_id=run.id, version=1, plan_json={}, confidence=1.0),
            SessionRecentUsage(user_id=lifecycle_store.owner_id, session_id=item.id),
        ])
        history = PredictionHistoryOperation(
            user_id=lifecycle_store.owner_id,
            operation_type="single",
            status="success",
            summary_json={},
        )
        db.add(history)
        db.flush()
        db.add(PredictionHistoryModelResult(
            operation_id=history.id,
            position=0,
            model_version_ref=model.id,
            model_name=model.model_name,
            model_version=model.version,
            status="success",
        ))
        db.commit()

        preview = session_routes.preview_delete_session(
            item.id, db, _user(lifecycle_store.owner_id)
        )

        assert preview.session.id == item.id
        assert [row.id for row in preview.runs] == [run.id]
        assert [row.id for row in preview.experiments] == [experiment.id]
        assert [row.id for row in preview.model_versions] == [model.id]
        assert {row.artifact_type for row in preview.artifacts} == {"report"}
        assert preview.record_counts.messages == 1
        assert preview.record_counts.operations == 1
        assert preview.record_counts.recent_usage_entries == 1
        assert preview.preserved_prediction_history_count == 1
        assert {row.name for row in preview.storage_files} >= {
            "sessions/" + item.id + "/raw.pkl",
            "uploads/" + item.id + ".csv",
            "reports/owned-report.pdf",
            "reports/owned-report.html",
        }
        assert preview.blocking_runs == []
        assert preview.confirmation_phrase == f"DELETE {item.id}"
        assert len(preview.dependency_fingerprint) == 64


def test_delete_requires_exact_confirmation_and_rejects_stale_preview(lifecycle_store):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store)
        preview = session_routes.preview_delete_session(item.id, db, _user(lifecycle_store.owner_id))

        with pytest.raises(HTTPException) as exc_info:
            session_routes.delete_session(
                item.id,
                SessionDeleteRequest(
                    confirmation_phrase="DELETE wrong",
                    dependency_fingerprint=preview.dependency_fingerprint,
                ),
                db,
                _user(lifecycle_store.owner_id),
            )
        assert exc_info.value.status_code == 409
        assert db.get(SessionModel, item.id) is not None

        db.add(Message(session_id=item.id, role="assistant", content="Added after preview"))
        db.commit()
        with pytest.raises(HTTPException) as stale:
            session_routes.delete_session(item.id, _delete_request(preview), db, _user(lifecycle_store.owner_id))
        assert stale.value.status_code == 409
        assert db.get(SessionModel, item.id) is not None


def test_active_run_blocks_delete_with_run_identity_and_never_cancels(lifecycle_store):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store)
        run = AnalysisRun(
            session_id=item.id,
            requested_by=lifecycle_store.owner_id,
            status="awaiting_approval",
            config_json={},
        )
        db.add(run)
        db.commit()
        preview = session_routes.preview_delete_session(item.id, db, _user(lifecycle_store.owner_id))

        assert [(blocker.id, blocker.status) for blocker in preview.blocking_runs] == [
            (run.id, "awaiting_approval")
        ]
        with pytest.raises(HTTPException) as exc_info:
            session_routes.delete_session(item.id, _delete_request(preview), db, _user(lifecycle_store.owner_id))
        assert exc_info.value.status_code == 409
        assert run.status == "awaiting_approval"
        assert db.get(SessionModel, item.id) is not None

        run.status = "failed"
        db.commit()
        terminal_preview = session_routes.preview_delete_session(
            item.id, db, _user(lifecycle_store.owner_id)
        )
        result = session_routes.delete_session(
            item.id, _delete_request(terminal_preview), db, _user(lifecycle_store.owner_id)
        )
        assert result.deleted is True
        assert db.get(SessionModel, item.id) is None


def test_delete_cascades_session_history_but_preserves_prediction_snapshots(lifecycle_store):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store, source_type="upload")
        upload = lifecycle_store.uploads / f"{item.id}.csv"
        upload.write_bytes(b"uploaded source")
        item.source_path = str(upload)
        session_dir = lifecycle_store.sessions / item.id
        session_dir.mkdir()
        (session_dir / "raw.pkl").write_bytes(b"dataset")
        report = lifecycle_store.reports / "session-report.pdf"
        report.write_bytes(b"session report")
        run = AnalysisRun(
            session_id=item.id,
            requested_by=lifecycle_store.owner_id,
            status="succeeded",
            config_json={},
        )
        db.add(run)
        db.flush()
        experiment = Experiment(run_id=run.id, session_id=item.id, name="Experiment", config_json={})
        db.add(experiment)
        db.flush()
        model = ModelVersion(
            experiment_id=experiment.id,
            version=1,
            model_name="Stored model",
            artifact_uri=str(session_dir / "model.joblib"),
            schema_json={},
            metrics_json={},
            parameters_json={},
        )
        db.add_all([
            model,
            Artifact(session_id=item.id, artifact_type="report", file_path=str(report), meta={}),
            Message(session_id=item.id, role="assistant", content="History"),
            Operation(session_id=item.id, op_type="transform", details={}),
            RunEvent(run_id=run.id, sequence=1, event_type="completed", payload={}),
            AnalysisPlan(run_id=run.id, version=1, plan_json={}, confidence=1.0),
        ])
        history = PredictionHistoryOperation(
            user_id=lifecycle_store.owner_id,
            operation_type="single",
            status="success",
            summary_json={"dataset_session_id": item.id},
        )
        db.add(history)
        db.flush()
        history_result = PredictionHistoryModelResult(
            operation_id=history.id,
            position=0,
            model_version_ref=model.id,
            model_name=model.model_name,
            model_version=model.version,
            status="success",
        )
        db.add(history_result)
        db.commit()
        preview = session_routes.preview_delete_session(item.id, db, _user(lifecycle_store.owner_id))

        result = session_routes.delete_session(
            item.id, _delete_request(preview), db, _user(lifecycle_store.owner_id)
        )

        assert result.deleted is True
        assert not session_dir.exists()
        assert not upload.exists()
        assert not report.exists()
        assert db.scalar(select(func.count()).select_from(AnalysisRun)) == 0
        assert db.scalar(select(func.count()).select_from(Experiment)) == 0
        assert db.scalar(select(func.count()).select_from(ModelVersion)) == 0
        assert db.scalar(select(func.count()).select_from(Artifact)) == 0
        assert db.scalar(select(func.count()).select_from(Message)) == 0
        assert db.scalar(select(func.count()).select_from(Operation)) == 0
        assert db.scalar(select(func.count()).select_from(RunEvent)) == 0
        assert db.scalar(select(func.count()).select_from(AnalysisPlan)) == 0
        assert db.get(PredictionHistoryOperation, history.id) is not None
        assert db.get(PredictionHistoryModelResult, history_result.id) is not None


def test_delete_hides_foreign_sessions_and_blocks_unsafe_artifact_paths(lifecycle_store):
    with lifecycle_store.factory() as db:
        foreign = _session(db, lifecycle_store, owner_id=lifecycle_store.other_id)
        for operation in (
            lambda: session_routes.preview_delete_session(
                foreign.id, db, _user(lifecycle_store.owner_id)
            ),
            lambda: session_routes.archive_session(
                foreign.id, db, _user(lifecycle_store.owner_id)
            ),
            lambda: session_routes.restore_session(
                foreign.id, db, _user(lifecycle_store.owner_id)
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                operation()
            assert exc_info.value.status_code == 404

        owned = _session(db, lifecycle_store)
        outside = lifecycle_store.storage.parent / "unrelated.pdf"
        outside.write_bytes(b"keep")
        db.add(Artifact(session_id=owned.id, artifact_type="report", file_path=str(outside), meta={}))
        db.commit()
        preview = session_routes.preview_delete_session(owned.id, db, _user(lifecycle_store.owner_id))
        assert preview.safe_to_delete is False
        assert preview.unsafe_storage_paths
        with pytest.raises(HTTPException) as exc_info:
            session_routes.delete_session(
                owned.id, _delete_request(preview), db, _user(lifecycle_store.owner_id)
            )
        assert exc_info.value.status_code == 409
        assert outside.read_bytes() == b"keep"
        assert db.get(SessionModel, owned.id) is not None


def test_delete_retains_a_registered_file_shared_by_another_session(lifecycle_store):
    with lifecycle_store.factory() as db:
        owned = _session(db, lifecycle_store, name="Selected")
        other = _session(db, lifecycle_store, name="Other session")
        shared_file = lifecycle_store.reports / "shared.pdf"
        shared_file.write_bytes(b"shared report")
        db.add_all([
            Artifact(session_id=owned.id, artifact_type="report", file_path=str(shared_file), meta={}),
            Artifact(session_id=other.id, artifact_type="report", file_path=str(shared_file), meta={}),
        ])
        db.commit()

        preview = session_routes.preview_delete_session(
            owned.id, db, _user(lifecycle_store.owner_id)
        )
        assert preview.safe_to_delete is True
        assert preview.artifacts[0].shared_with_other_sessions is True
        assert next(item for item in preview.storage_files if item.name.endswith("shared.pdf")).shared_with_other_sessions

        session_routes.delete_session(
            owned.id, _delete_request(preview), db, _user(lifecycle_store.owner_id)
        )

        assert shared_file.read_bytes() == b"shared report"
        assert db.get(SessionModel, other.id) is not None
        assert db.scalar(select(func.count()).select_from(Artifact).where(Artifact.session_id == other.id)) == 1


def test_archive_and_delete_serialize_on_the_session_row(lifecycle_store, monkeypatch):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store)
        original = db.scalars
        observed = []

        def track(statement):
            observed.append(statement._for_update_arg is not None)
            return original(statement)

        monkeypatch.setattr(db, "scalars", track)
        session_routes.archive_session(item.id, db, _user(lifecycle_store.owner_id))
        assert observed and all(observed)


def test_delete_rolls_files_back_when_database_commit_fails(lifecycle_store, monkeypatch):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store, source_type="upload")
        upload = lifecycle_store.uploads / f"{item.id}.csv"
        upload.write_bytes(b"source")
        item.source_path = str(upload)
        session_dir = lifecycle_store.sessions / item.id
        session_dir.mkdir()
        raw = session_dir / "raw.pkl"
        raw.write_bytes(b"cached data")
        db.commit()
        preview = session_routes.preview_delete_session(item.id, db, _user(lifecycle_store.owner_id))
        monkeypatch.setattr(db, "commit", lambda: (_ for _ in ()).throw(RuntimeError("database unavailable")))

        with pytest.raises(HTTPException) as exc_info:
            session_routes.delete_session(
                item.id, _delete_request(preview), db, _user(lifecycle_store.owner_id)
            )

        assert exc_info.value.status_code == 503
        assert db.get(SessionModel, item.id) is not None
        assert raw.read_bytes() == b"cached data"
        assert upload.read_bytes() == b"source"
        assert not list(lifecycle_store.storage.glob(".session-deletions/*.json"))


def test_deletion_manifest_reconciliation_restores_or_finishes_cleanup(lifecycle_store):
    with lifecycle_store.factory() as db:
        item = _session(db, lifecycle_store)
        original = lifecycle_store.sessions / item.id
        original.mkdir()
        (original / "raw.pkl").write_bytes(b"recover")
        tombstone = lifecycle_store.sessions / f".dataset-delete-{item.id}-{'a' * 32}-0"
        original.replace(tombstone)
        manifest_dir = lifecycle_store.storage / ".session-deletions"
        manifest_dir.mkdir()
        manifest = manifest_dir / f"{item.id}-{'a' * 32}.json"
        manifest.write_text(
            '{"version":1,"session_id":"' + item.id + '","token":"' + "a" * 32
            + '","entries":[{"original":"sessions/' + item.id
            + '","tombstone":"sessions/' + tombstone.name + '"}]}',
            encoding="utf-8",
        )

        session_service.reconcile_session_deletion_storage(db)
        assert (original / "raw.pkl").read_bytes() == b"recover"
        assert not tombstone.exists()
        assert not manifest.exists()

        db.delete(db.get(SessionModel, item.id))
        db.commit()
        tombstone = lifecycle_store.sessions / f".dataset-delete-{item.id}-{'b' * 32}-0"
        original.replace(tombstone)
        manifest = manifest_dir / f"{item.id}-{'b' * 32}.json"
        manifest.write_text(
            '{"version":1,"session_id":"' + item.id + '","token":"' + "b" * 32
            + '","entries":[{"original":"sessions/' + item.id
            + '","tombstone":"sessions/' + tombstone.name + '"}]}',
            encoding="utf-8",
        )

        session_service.reconcile_session_deletion_storage(db)
        assert not tombstone.exists()
        assert not manifest.exists()
