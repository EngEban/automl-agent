"""Phase 9 regression tests: performance/scale (P-01..P-11).

Dependency/docs/CI findings (T/D/DOC) are covered in
test_repair_phase9_platform.py.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture()
def db():
    from app.db.base import Base
    import app.db.models  # noqa: F401

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        session.info["engine"] = engine
        yield session


def _user(db):
    from app.db.models import User

    user = User(
        id=str(uuid.uuid4()),
        email=f"{uuid.uuid4().hex[:8]}@example.com",
        hashed_password="x",
        is_active=True,
    )
    db.add(user)
    db.commit()
    return user


def _session(db, user, source_path="/storage/a.csv"):
    from app.db.models import Session as SessionModel

    row = SessionModel(
        id=str(uuid.uuid4()),
        user_id=user.id,
        name="dataset",
        source_type="upload",
        source_path=source_path,
        status="ready",
        dataset_meta={},
    )
    db.add(row)
    db.commit()
    return row


# --- P-01: sync work off the event loop -----------------------------------

def test_rate_limit_middleware_offloads_redis_check():
    source = (REPO / "backend/app/main.py").read_text()
    assert "await asyncio.to_thread(\n        check_rate_limit_detailed" in source
    assert "limit_for_path(request.url.path, request.method) is None" in source


def test_async_routes_offload_sync_db():
    providers = (REPO / "backend/app/api/routes/ai_providers.py").read_text()
    assert "await asyncio.to_thread(_load_profile)" in providers
    runs = (REPO / "backend/app/api/routes/runs.py").read_text()
    assert "await asyncio.to_thread(_validate_stream)" in runs


def test_gzip_excludes_event_streams():
    source = (REPO / "backend/app/main.py").read_text()
    assert "_GZipExceptEventStreams" in source
    assert 'endswith(\n            "/events"\n        )' in source


# --- P-02/P-10: queues, workers, result lifecycle --------------------------

def test_celery_queue_isolation():
    from app.worker.worker import celery_app

    routes = celery_app.conf.task_routes
    assert routes["run_standard_automl_task"]["queue"] == "training"
    assert routes["run_image_training_task"]["queue"] == "training"
    assert routes["dataset_import.execute"]["queue"] == "imports"
    assert routes["run_agent_task"]["queue"] == "agent"
    assert routes["maintenance.run"]["queue"] == "light"
    assert routes["reports.render_pdf"]["queue"] == "light"
    assert celery_app.conf.task_default_queue == "light"
    assert celery_app.conf.result_expires == 3600
    assert celery_app.conf.task_acks_late is True


def test_compose_split_workers_and_api_workers():
    compose = (REPO / "docker/docker-compose.yml").read_text()
    assert "--queues=training" in compose
    assert "--queues=imports,agent,light" in compose
    assert "autodata-worker-light" in compose
    assert "API_WORKERS" in compose
    assert "REPORT_RENDER_MODE: worker" in compose
    assert "target: runtime\n" in compose
    assert "target: runtime-worker" in compose
    dockerfile = (REPO / "docker/backend.Dockerfile").read_text()
    assert "--workers ${API_WORKERS:-2}" in dockerfile
    assert "AS runtime-worker" in dockerfile


# --- P-03: candidate-scoped path references --------------------------------

def test_path_reference_set_is_candidate_scoped(db, tmp_path):
    from app.db.models import Artifact
    from app.services.session_service import _path_reference_set

    user = _user(db)
    mine = _session(db, user)
    shared = tmp_path / "shared.csv"
    other = _session(db, user, source_path=str(shared))
    # Many unrelated rows that the old implementation materialized.
    for index in range(30):
        _session(db, user, source_path=f"/storage/unrelated-{index}.csv")
    artifact = Artifact(
        id=str(uuid.uuid4()),
        session_id=other.id,
        artifact_type="report",
        file_path=str(tmp_path / "only-mine.pdf"),
        meta={"figure_path": str(tmp_path / "meta-shared.png")},
    )
    db.add(artifact)
    db.commit()

    candidates = {
        shared.resolve(),
        (tmp_path / "meta-shared.png").resolve(),
        (tmp_path / "not-referenced.bin").resolve(),
    }
    referenced = _path_reference_set(db, mine.id, candidates)
    assert referenced == {
        shared.resolve(),
        (tmp_path / "meta-shared.png").resolve(),
    }
    assert _path_reference_set(db, mine.id, set()) == set()


def test_path_indexes_exist_in_models_and_migration():
    from app.db.models import Artifact, ModelVersion, Session as SessionModel

    for model, index_name in (
        (SessionModel, "ix_sessions_source_path"),
        (Artifact, "ix_artifacts_file_path"),
        (ModelVersion, "ix_model_versions_artifact_uri"),
    ):
        names = {index.name for index in model.__table__.indexes}
        assert index_name in names
    migration = (
        REPO
        / "backend/alembic/versions/f9a2c7d41b03_repair_phase9_path_indexes.py"
    ).read_text()
    assert "postgresql_concurrently=True" in migration
    assert 'down_revision: Union[str, None] = "e8a1c4f07b52"' in migration


# --- P-04: bounded caches + ETag -------------------------------------------

def test_inference_cache_byte_ceiling(tmp_path, monkeypatch):
    import joblib

    from app.services import inference_service

    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": "x" * 5000}, path)
    monkeypatch.setattr(
        inference_service,
        "read_verified_artifact_bytes",
        lambda p, **_k: p.read_bytes(),
    )
    inference_service._artifact_cache.clear()
    monkeypatch.setattr(settings, "INFERENCE_MODEL_CACHE_MAX_MB", 0)
    # 0 disables the byte bound: cached as before.
    first = inference_service._load_artifact_cached(path)
    assert inference_service._load_artifact_cached(path) is first
    inference_service._artifact_cache.clear()
    # A budget smaller than the artifact serves it uncached.
    monkeypatch.setattr(
        settings, "INFERENCE_MODEL_CACHE_MAX_MB", 1
    )
    monkeypatch.setattr(
        inference_service.settings, "INFERENCE_MODEL_CACHE_ENTRIES", 4
    )
    big = tmp_path / "big.joblib"
    joblib.dump({"pipeline": "y" * (2 * 1024 * 1024)}, big)
    loaded = inference_service._load_artifact_cached(big)
    assert loaded is not None
    assert len(inference_service._artifact_cache) == 0


def test_visualization_frame_cache_and_etag(tmp_path, monkeypatch):
    import pandas as pd

    from app.api.routes import visualizations
    from app.core.artifact_signing import sign_artifact

    session_id = str(uuid.uuid4())
    session_dir = Path(settings.STORAGE_DIR) / "sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    raw = session_dir / "raw.pkl"
    frame.to_pickle(raw)
    sign_artifact(raw, kind="dataset_cache")

    visualizations._frame_cache.clear()
    first = visualizations._load_owned_frame(session_id)
    assert list(first["a"]) == [1, 2, 3]
    assert len(visualizations._frame_cache) == 1
    second = visualizations._load_owned_frame(session_id)
    assert second is not first  # shallow copy, cached blocks untouched
    second["c"] = 9
    third = visualizations._load_owned_frame(session_id)
    assert "c" not in third.columns

    class _Request:
        class url:
            query = "chart=histogram&x=a"

    etag = visualizations._visualization_etag(session_id, _Request())
    assert etag is not None and etag.startswith('"')


# --- P-05: storage backend seam --------------------------------------------

def test_storage_backend_local_only(monkeypatch):
    from app.services.storage_backend import get_storage_backend

    backend = get_storage_backend()
    inside = Path(settings.STORAGE_DIR) / "sessions" / "x" / "raw.pkl"
    assert backend.resolve_within_roots(inside) == inside.resolve()
    with pytest.raises(ValueError):
        backend.resolve_within_roots("/etc/passwd")
    monkeypatch.setattr(settings, "STORAGE_BACKEND", "s3")
    with pytest.raises(RuntimeError, match="not implemented"):
        get_storage_backend()


# --- P-06: bounded lists ----------------------------------------------------

def test_crud_list_ceilings(db):
    from app.db import crud
    from app.db.models import Artifact, Message

    user = _user(db)
    session = _session(db, user)
    for index in range(5):
        db.add(
            Artifact(
                id=str(uuid.uuid4()),
                session_id=session.id,
                artifact_type="report",
                file_path=f"/storage/{index}.pdf",
                meta={},
            )
        )
        db.add(
            Message(
                id=str(uuid.uuid4()),
                session_id=session.id,
                role="user",
                content=f"m{index}",
            )
        )
    db.commit()
    assert len(crud.list_artifacts(db, session.id, limit=2)) == 2
    assert len(crud.list_artifacts(db, session.id)) == 5
    # Absurd limits are clamped, never unbounded or negative-SQL.
    assert len(crud.list_messages(db, session.id, limit=10**9)) == 5
    assert crud.MAX_LIST_ARTIFACTS == 5_000
    assert crud.MAX_LIST_MESSAGES == 500


def test_latest_image_run_single_query(db):
    from app.db.models import AnalysisRun
    from app.services.image_agent_service import latest_image_run

    user = _user(db)
    session = _session(db, user)
    for kind in ("standard", "image_classification", "standard"):
        db.add(
            AnalysisRun(
                id=str(uuid.uuid4()),
                session_id=session.id,
                requested_by=user.id,
                status="succeeded",
                config_json={"execution_kind": kind},
            )
        )
    db.commit()
    run = latest_image_run(db, session.id)
    assert run is not None
    assert run.config_json["execution_kind"] == "image_classification"


def test_account_export_reports_truncation(db, monkeypatch):
    from app.services import account_service

    user = _user(db)
    _session(db, user)
    export = account_service.export_user_metadata(db, user.id)
    assert export["truncated"]["datasets"] is False
    assert export["truncation_limit_per_section"] == 10_000
    monkeypatch.setattr(account_service, "EXPORT_MAX_ROWS_PER_SECTION", 0)
    export = account_service.export_user_metadata(db, user.id)
    assert export["datasets"] == []
    assert export["truncated"]["datasets"] is True


# --- P-07: pool sizing is explicit ------------------------------------------

def test_db_pool_settings_explicit():
    assert settings.DB_POOL_SIZE > 0
    assert settings.DB_MAX_OVERFLOW >= 0
    assert settings.API_THREADPOOL_TOKENS > 0
    env_example = (REPO / ".env.example").read_text()
    for name in (
        "DB_POOL_SIZE",
        "API_WORKERS",
        "ESTIMATOR_MAX_JOBS",
        "REPORT_RENDER_MODE",
    ):
        assert name in env_example


# --- P-08: SSE backoff -------------------------------------------------------

def test_sse_poll_backoff():
    from app.api.routes.runs import _sse_poll_delay

    delays = [_sse_poll_delay(i) for i in range(6)]
    assert delays[0] == settings.SSE_POLL_INITIAL_SECONDS
    assert delays == sorted(delays)
    assert delays[-1] == settings.SSE_POLL_MAX_SECONDS


# --- P-09: estimator job ceiling ---------------------------------------------

def test_catalog_n_jobs_capped(monkeypatch):
    from app.core import model_catalog

    monkeypatch.setattr(settings, "ESTIMATOR_MAX_JOBS", 2)
    spec = None
    for candidate in model_catalog.list_estimators():
        estimator = candidate.factory()
        if getattr(estimator, "n_jobs", None) is not None:
            spec = candidate
            assert estimator.n_jobs <= 2, candidate.id
    assert spec is not None


# --- P-11: batched metrics + query-count guard -------------------------------

def test_run_metrics_batch_query_count(db):
    from app.db.models import AnalysisRun, Experiment, ModelVersion
    from app.services.image_automl_service import _run_metrics_batch

    user = _user(db)
    session = _session(db, user)
    runs = []
    for index in range(6):
        run = AnalysisRun(
            id=str(uuid.uuid4()),
            session_id=session.id,
            requested_by=user.id,
            status="succeeded",
            config_json={"execution_kind": "image_classification"},
        )
        experiment = Experiment(
            id=str(uuid.uuid4()),
            session_id=session.id,
            run_id=run.id,
            name=f"exp-{index}",
        )
        version = ModelVersion(
            id=str(uuid.uuid4()),
            experiment_id=experiment.id,
            version=1,
            model_name="m",
            artifact_uri=f"/storage/m{index}.joblib",
            schema_json={},
            metrics_json={"image": {"accuracy": 0.9}},
            parameters_json={},
        )
        db.add_all([run, experiment, version])
        runs.append(run)
    db.commit()

    engine = db.info["engine"]
    statements = []

    @event.listens_for(engine, "before_cursor_execute")
    def _count(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    try:
        metrics = _run_metrics_batch(db, runs)
    finally:
        event.remove(engine, "before_cursor_execute", _count)
    assert all(value and value["accuracy"] == 0.9 for value in metrics.values())
    # Experiments + versions (+ no event fallback needed): bounded,
    # independent of run count. The old path issued 2-3 per run.
    assert len(statements) <= 3


# --- D-06: PDF rendering dispatch --------------------------------------------

def test_report_render_worker_dispatch(tmp_path, monkeypatch):
    from app.core import report_generator

    output = tmp_path / "report.pdf"
    calls = {}

    class _Result:
        def get(self, timeout=None, propagate=None):
            calls["timeout"] = timeout
            output.write_bytes(b"%PDF-fake")
            return {"status": "ok"}

    class _Task:
        @staticmethod
        def apply_async(args=None):
            calls["args"] = args
            return _Result()

    import app.tasks.report_tasks as report_tasks

    monkeypatch.setattr(report_tasks, "render_pdf_task", _Task)
    monkeypatch.setattr(settings, "REPORT_RENDER_MODE", "worker")
    report_generator._render_pdf_in_worker("<html></html>", output)
    assert output.read_bytes() == b"%PDF-fake"
    # HTML travelled via shared storage file, since removed.
    assert calls["args"][0].endswith(".render.html")
    assert not Path(calls["args"][0]).exists()
