"""Repair phase 4 regressions: API/Services/DB/Celery (CR2-04/07/09-28)."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import jwt
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import Session as UserSession, User


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        user = User(email="owner@example.test", hashed_password="x", is_active=True)
        other = User(email="other@example.test", hashed_password="x", is_active=True)
        db.add_all([user, other])
        db.flush()
        session = UserSession(
            user_id=user.id, name="ds", source_type="upload",
            source_path="local.csv", status="created",
        )
        db.add(session)
        db.commit()
        ids = SimpleNamespace(
            factory=factory, user_id=user.id, other_id=other.id,
            session_id=session.id,
        )
    try:
        yield ids
    finally:
        engine.dispose()


def _exp_minutes(token: str) -> float:
    claims = jwt.decode(
        token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM],
        audience=settings.JWT_AUDIENCE, issuer=settings.JWT_ISSUER,
        options={"verify_exp": False},
    )
    return (claims["exp"] - datetime.now(timezone.utc).timestamp()) / 60


# --- CR2-04: email-link tokens have independent lifetimes ---------------

def test_email_token_lifetimes_are_independent_of_access_token():
    from app.services import auth_service

    access = auth_service.create_access_token({"sub": "u", "type": "access"})
    verify = auth_service.create_access_token(
        {"sub": "u", "type": "verify"},
        expires_minutes=settings.EMAIL_VERIFICATION_TOKEN_EXPIRE_MINUTES,
    )
    reset = auth_service.create_access_token(
        {"sub": "u", "type": "password_reset"},
        expires_minutes=settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES,
    )
    assert _exp_minutes(access) == pytest.approx(
        settings.ACCESS_TOKEN_EXPIRE_MINUTES, abs=1
    )
    # A verification link opened two hours later is still valid.
    assert _exp_minutes(verify) > 120
    assert _exp_minutes(reset) == pytest.approx(60, abs=1)
    assert settings.EMAIL_CHANGE_TOKEN_EXPIRE_MINUTES >= 1440


def test_register_queues_email_via_outbox(store, monkeypatch):
    # Phase 8 (M-01): registration enqueues into the email outbox;
    # delivery failure is retried by the dispatcher, not reported
    # synchronously (and the response stays neutral for duplicates).
    from app.api.routes import auth
    from app.db.models import EmailOutbox
    from app.schemas.user import UserCreate

    with store.factory() as db:
        result = auth.register(
            UserCreate(
                email="new@example.com", password="password-123",
                terms_accepted=True,
            ),
            db,
        )
        queued = db.query(EmailOutbox).count()
    assert result["email_sent"] is True
    assert result["email_queued"] is True
    assert queued == 1


# --- CR2-20: mail failure is counted/logged, remote startup refuses -----

def test_notification_failure_is_counted(monkeypatch):
    from app.services import notification_service

    monkeypatch.setattr(settings, "RESEND_API_KEY", "")
    before = notification_service.email_delivery_status()["not_configured"]
    assert notification_service.send_password_reset_email("a@b.test", "t") is False
    status = notification_service.email_delivery_status()
    assert status["configured"] is False
    assert status["not_configured"] == before + 1


def test_remote_deployment_without_email_is_refused():
    from app.config.settings import Settings, validate_security_settings

    config = Settings(
        ENVIRONMENT="production",
        REGISTRATION_MODE="closed",
        SECRET_KEY="s" * 40,
        DATABASE_URL="postgresql+psycopg2://u:p@db:5432/app",
        CORS_ORIGINS=["https://app.example.test"],
        RESEND_API_KEY="",
    )
    with pytest.raises(RuntimeError, match="RESEND_API_KEY"):
        validate_security_settings(config)


# --- CR2-21: password reset completion locks + revokes sessions ---------

def test_password_reset_completion_revokes_sessions_and_is_single_use(store):
    from app.api.routes import auth
    from app.db.models import RefreshSession
    from app.schemas.user import PasswordResetRequest
    from app.services import auth_service

    with store.factory() as db:
        user = db.get(User, store.user_id)
        user.hashed_password = auth_service.get_password_hash("old-password-1")
        db.add(RefreshSession(
            id=str(uuid.uuid4()), user_id=user.id,
            current_jti_hash="h", expires_at=datetime.now(timezone.utc) + timedelta(days=1),
        ))
        db.commit()
        token = auth_service.create_access_token(
            {"sub": user.id, "type": "password_reset",
             "pwf": auth._password_fingerprint(user)},
            expires_minutes=settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES,
        )
    with store.factory() as db:
        result = auth.complete_password_reset(
            PasswordResetRequest(token=token, password="new-password-1"), db
        )
        assert "Password updated" in result["message"]
        rows = db.query(RefreshSession).all()
        assert rows and all(r.revoked_at is not None for r in rows)
    # Same token again: fingerprint changed, rejected.
    with store.factory() as db:
        with pytest.raises(HTTPException) as exc:
            auth.complete_password_reset(
                PasswordResetRequest(token=token, password="third-password-1"), db
            )
        assert exc.value.status_code == 400


# --- CR2-17: google rate limit + push endpoint validation ---------------

def test_google_oauth_paths_are_rate_limited():
    from app.services.rate_limit import limit_for_path

    assert limit_for_path("/api/auth/google/start", "GET") is not None
    assert limit_for_path("/api/auth/google/callback", "GET") is not None
    assert limit_for_path("/api/auth/google/callback", "POST") is not None


def test_push_subscription_endpoint_must_be_known_https_service():
    from pydantic import ValidationError

    from app.schemas.user import PushSubscription, UserRead

    ok = PushSubscription(
        endpoint="https://fcm.googleapis.com/fcm/send/abc",
        keys={"p256dh": "k" * 88, "auth": "a" * 22},
    )
    assert ok.endpoint.startswith("https://fcm.googleapis.com")
    for bad in (
        "http://fcm.googleapis.com/fcm/send/abc",
        "https://169.254.169.254/latest/meta-data",
        "https://push.example.com/abc",
        "https://user:pass@fcm.googleapis.com/abc",
    ):
        with pytest.raises(ValidationError):
            PushSubscription(endpoint=bad, keys={"p256dh": "k", "auth": "a"})
    assert "push_subscription" not in UserRead.model_fields


# --- CR2-28: health errors, email normalization, restore deactivated ----

def test_agent_config_failure_is_503_not_not_configured(store, monkeypatch):
    from app.api.routes import health
    from app.services import provider_assignments

    def boom(*_a, **_k):
        raise RuntimeError("db down")

    monkeypatch.setattr(provider_assignments, "get_assignment", boom)
    with store.factory() as db:
        user = db.get(User, store.user_id)
        with pytest.raises(HTTPException) as exc:
            health.agent_config(db, user)
    assert exc.value.status_code == 503


def test_email_normalization_is_one_rule():
    from app.db.crud import get_user_by_email  # noqa: F401  (import surface)
    from app.schemas.user import UserCreate
    from app.utils.emails import normalize_email

    # casefold vs lower differ for ß; every path must agree.
    assert normalize_email("  Straße@Example.COM ") == "strasse@example.com"
    created = UserCreate(email="Straße@Example.COM", password="long-password-1")
    assert created.email == "strasse@example.com"


def test_restore_session_rejects_deactivated_account(store):
    from types import SimpleNamespace as NS

    from app.api.routes import auth
    from app.services import auth_service

    with store.factory() as db:
        user = db.get(User, store.user_id)
        user.deactivated_at = datetime.now(timezone.utc)
        db.commit()
        token = auth_service.create_access_token(
            {"sub": user.id, "type": "access", "sid": str(uuid.uuid4())}
        )
        request = NS(cookies={auth.ACCESS_COOKIE: token})
        with pytest.raises(HTTPException) as exc:
            auth.restore_session(request, NS(), db)
    assert exc.value.status_code == 401


# --- CR2-09: crud propagates DB errors -----------------------------------

def test_crud_db_failure_propagates_not_404(store):
    from sqlalchemy.exc import OperationalError

    from app.db import crud

    class BrokenDB:
        def get(self, *_a):
            raise OperationalError("select", {}, Exception("down"))

        def rollback(self):
            pass

    with pytest.raises(OperationalError):
        crud.get_session(BrokenDB(), store.session_id)
    with pytest.raises(OperationalError):
        crud.get_run(BrokenDB(), str(uuid.uuid4()))
    # Malformed id rejected by the DB still reads as not-found.
    assert crud.get_session(BrokenDB(), "not-a-uuid") is None


def test_update_session_failure_propagates(store, monkeypatch):
    from sqlalchemy.exc import OperationalError

    from app.db import crud

    with store.factory() as db:
        def boom():
            raise OperationalError("update", {}, Exception("down"))

        monkeypatch.setattr(db, "commit", boom)
        with pytest.raises(OperationalError):
            crud.update_session(db, store.session_id, status="failed")


def test_database_error_handler_is_503():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.exc import OperationalError

    from app.api.errors import install_error_handlers

    app = FastAPI()
    install_error_handlers(app)

    @app.get("/boom")
    def boom():
        raise OperationalError("select", {}, Exception("down"))

    response = TestClient(app, raise_server_exceptions=False).get("/boom")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


# --- CR2-18: safe codes pass, response_model contract --------------------

def test_safe_error_code_passes_with_fixed_message():
    from app.api.errors import _safe_http_detail

    detail = _safe_http_detail(
        409, {"code": "modality_mismatch", "message": "secret-ish free text"}
    )
    assert detail["code"] == "modality_mismatch"
    assert "secret-ish" not in detail["message"]


def test_every_handler_has_response_model_or_is_file_redirect_sse():
    import ast
    import pathlib

    # Handlers returning files/redirects/SSE/204 legitimately have no
    # JSON response_model; everything else must declare one (CR2-18).
    allowlist = {
        "download_report", "download_model", "download_artifact_by_id",
        "download_targetless_anomaly_results",
        "export_dimensionality_reduction_csv", "download_report_html",
        "download_notebook", "export_portable_notebook", "download_dataset",
        "download_cleaned_dataset", "verify_email", "verify_email_change",
        "google_login_start", "google_callback",
        "google_callback_get", "google_callback_post",
        "reject_legacy_google_code_exchange", "export_data",
        "download_registered_model_artifact", "download_image_model_onnx",
        "export_image_dataset", "get_image_dataset_preview",
        "stream_run_events", "delete_history", "delete_provider_profile",
        "clear_provider_assignment", "google_disconnect", "export_archive",
        "kaggle_disconnect",
    }
    routes_dir = pathlib.Path(__file__).resolve().parents[1] / "app/api/routes"
    missing = []
    for path in sorted(routes_dir.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for deco in node.decorator_list:
                if (
                    isinstance(deco, ast.Call)
                    and isinstance(deco.func, ast.Attribute)
                    and deco.func.attr in {"get", "post", "put", "patch", "delete", "api_route"}
                    and "response_model" not in {k.arg for k in deco.keywords}
                    and node.name not in allowlist
                ):
                    missing.append(f"{path.name}:{node.name}")
    assert missing == []


# --- CR2-19: no sync-work async handlers ---------------------------------

def test_sync_handlers_are_not_async():
    import inspect

    from app.api.routes import analysis, chat, sessions

    for module, names in (
        (chat, ["send_message"]),
        (analysis, ["analyze_upload", "analyze_url", "get_status",
                    "download_report", "download_model"]),
        (sessions, ["create_from_upload", "create_image_dataset_from_upload",
                    "preview_image_archive", "create_import_upload_job"]),
    ):
        for name in names:
            assert not inspect.iscoroutinefunction(getattr(module, name)), name


# --- CR2-23: pagination caps ----------------------------------------------

def test_pagination_params_are_capped():
    from app.main import app

    spec = app.openapi()
    capped = {}
    for path, operations in spec["paths"].items():
        for operation in operations.values():
            for param in operation.get("parameters", []):
                if param["name"] in {"page", "offset", "limit", "page_size"}:
                    schema = param.get("schema", {})
                    capped.setdefault(param["name"], []).append(
                        (path, schema.get("maximum"))
                    )
    for name, entries in capped.items():
        assert all(maximum is not None for _p, maximum in entries), (name, entries)


# --- CR2-07: report generation guards ------------------------------------

def test_report_path_is_rate_limited():
    from app.services.rate_limit import limit_for_path

    assert limit_for_path("/api/artifacts/abc/report", "POST") is not None
    # BE-9: the report GET is an expensive download and is limited too
    # (previously the check sat below the mutating-method gate).
    assert limit_for_path("/api/artifacts/abc/report", "GET") is not None


def test_report_concurrent_generation_rejected(store, monkeypatch):
    from types import SimpleNamespace as NS

    from app.api.routes import artifacts as artifact_routes
    from app.schemas.reports import ReportGenerationRequest

    key = (store.session_id, "", "standard")
    held = artifact_routes._acquire_report_lock(key)
    assert held is not None
    try:
        with store.factory() as db:
            with pytest.raises(HTTPException) as exc:
                artifact_routes.create_report(
                    store.session_id,
                    ReportGenerationRequest(),
                    db,
                    NS(id=store.user_id),
                    NS(status_code=200, headers={}),
                )
        assert exc.value.status_code == 409
    finally:
        held.release()


def test_report_quota_checked_before_generation(store, monkeypatch):
    from types import SimpleNamespace as NS

    from app.api.routes import artifacts as artifact_routes
    from app.schemas.reports import ReportGenerationRequest
    from app.services import session_service

    monkeypatch.setattr(
        session_service, "user_storage_usage_bytes",
        lambda *_a: settings.MAX_STORAGE_BYTES_PER_USER,
    )
    with store.factory() as db:
        with pytest.raises(HTTPException) as exc:
            artifact_routes.create_report(
                store.session_id, ReportGenerationRequest(), db,
                NS(id=store.user_id), NS(status_code=200, headers={}),
            )
    assert exc.value.status_code == 429


# --- CR2-10: inference cache + per-record columns -------------------------

def test_inference_artifact_cache_loads_once(tmp_path, monkeypatch):
    import joblib

    from app.services import inference_service

    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": "x"}, path)
    monkeypatch.setattr(
        inference_service, "read_verified_artifact_bytes",
        lambda path, **_k: path.read_bytes(),
    )
    inference_service._artifact_cache.clear()
    first = inference_service._load_artifact_cached(path)
    second = inference_service._load_artifact_cached(path)
    assert first is second
    # Replaced artifact (size/mtime change) is reloaded.
    joblib.dump({"pipeline": "yy"}, path)
    third = inference_service._load_artifact_cached(path)
    assert third is not first


def test_inference_batch_record_missing_column_rejected(store, tmp_path, monkeypatch):
    # Covered at unit level via run_inference with a stubbed registry:
    # a record missing a column another record supplied is rejected.
    from app.services import inference_service

    class FakePipeline:
        named_steps = {"model": object()}

        def predict(self, frame):
            return [0] * len(frame)

    artifact = {
        "artifact_format_version": 1,
        "pipeline": FakePipeline(),
        "target_encoder": None,
        "task_type": "classification",
        "model_manifest": None,
        "input_columns": ["a", "b"],
    }
    model_version = SimpleNamespace(
        id=str(uuid.uuid4()), artifact_uri=str(tmp_path / "m.joblib"),
        schema_json={"a": "float64", "b": "float64"}, model_name="fake",
    )
    (tmp_path / "m.joblib").write_bytes(b"x")
    monkeypatch.setattr(
        inference_service, "get_model_version", lambda *_a: model_version
    )
    monkeypatch.setattr(
        inference_service, "_preflight_artifact_compatibility", lambda *_a: None
    )
    monkeypatch.setattr(
        inference_service, "_validated_artifact_path", lambda p: tmp_path / "m.joblib"
    )
    monkeypatch.setattr(
        inference_service, "_load_artifact_cached", lambda *_a: artifact
    )
    monkeypatch.setattr(
        inference_service, "_resolve_artifact_manifest",
        lambda *_a, **_k: (None, None, "classification"),
    )
    # M8: batch JSON is schema-validated like single/CSV before predict.
    with pytest.raises(
        inference_service.InvalidPredictionInput,
        match="All model input features are required",
    ):
        inference_service.run_inference(
            object(), model_version.id,
            [{"a": 1, "b": 2}, {"a": 3}],
        )


# --- CR2-11: artifact pagination + direct lookup --------------------------

def test_artifact_list_pagination_and_direct_lookup(store):
    from app.db import crud
    from app.db.models import Artifact

    with store.factory() as db:
        for i in range(5):
            db.add(Artifact(
                session_id=store.session_id,
                artifact_type="report" if i % 2 else "model",
                file_path=f"/tmp/a{i}.pdf", meta={"run_id": "r1"},
            ))
        db.commit()
        page = crud.list_artifacts(db, store.session_id, limit=2, offset=0)
        assert len(page) == 2
        assert crud.count_artifacts(db, store.session_id) == 5
        assert crud.count_artifacts(
            db, store.session_id, artifact_type="report"
        ) == 2
        one = crud.get_artifact(db, store.session_id, str(page[0].id))
        assert one is not None and str(one.id) == str(page[0].id)
        assert crud.get_artifact(db, store.session_id, str(uuid.uuid4())) is None
        latest = crud.latest_artifact(
            db, store.session_id, "report", run_id="r1"
        )
        assert latest is not None and latest.artifact_type == "report"
        assert crud.latest_artifact(
            db, store.session_id, "report", run_id="nope"
        ) is None


# --- CR2-12/13/14/15/16: storage, import, maintenance, versions, caps ---

def test_storage_usage_cache_and_invalidation(store, tmp_path, monkeypatch):
    from app.services import session_service

    monkeypatch.setattr(session_service, "SESSIONS_DIR", tmp_path)
    session_dir = tmp_path / store.session_id
    session_dir.mkdir(parents=True)
    (session_dir / "raw.pkl").write_bytes(b"x" * 100)
    session_service.invalidate_storage_usage(store.user_id)
    with store.factory() as db:
        first = session_service.user_storage_usage_bytes(db, store.user_id)
        (session_dir / "more.bin").write_bytes(b"y" * 50)
        cached = session_service.user_storage_usage_bytes(db, store.user_id)
        forced = session_service.user_storage_usage_bytes(
            db, store.user_id, force=True
        )
    assert first == 100
    assert cached == 100  # TTL cache: no second walk
    assert forced == 150
    session_service.invalidate_storage_usage(store.user_id)


def test_staged_upload_reservation_bounds_concurrency():
    from app.services import dataset_import_service as svc

    user = f"reserve-{uuid.uuid4()}"
    cap = settings.DATASET_IMPORT_MAX_STAGED_UPLOADS_PER_USER
    assert [svc.reserve_staged_upload(user) for _ in range(cap)] == [True] * cap
    assert svc.reserve_staged_upload(user) is False
    svc.release_staged_upload(user)
    assert svc.reserve_staged_upload(user) is True
    for _ in range(cap):
        svc.release_staged_upload(user)


def test_maintenance_prunes_terminal_import_secrets(store, tmp_path, monkeypatch):
    from app.db.models import DatasetImportJob
    from app.services import maintenance

    staged = tmp_path / "imports" / "job1" / "archive.part"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"data")
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    old = datetime.now(timezone.utc) - timedelta(days=30)
    with store.factory() as db:
        job = DatasetImportJob(
            user_id=store.user_id, modality="tabular", source_kind="upload",
            status="failed", request_json={"name": "x"},
            secret_ciphertext="cipher", secret_key_version="v1",
            staged_path=str(staged), finished_at=old,
        )
        db.add(job)
        db.commit()
        job_id = job.id
        summary = maintenance.run_maintenance(db)
        refreshed = db.get(DatasetImportJob, job_id)
        assert refreshed is not None  # record kept
        assert refreshed.secret_ciphertext is None
        assert refreshed.staged_path is None
    assert not staged.exists()
    assert summary["import_retention"]["secrets_cleared"] == 1


def test_get_handlers_do_not_run_maintenance():
    import inspect

    from app.api.routes import runs, sessions

    assert "reconcile_session_deletion_storage" not in inspect.getsource(
        sessions.list_sessions
    )
    assert "recover_stale_import_jobs" not in inspect.getsource(
        sessions.list_import_jobs
    )
    assert "ensure_current_version" not in inspect.getsource(
        sessions.list_dataset_versions
    )
    assert "sweep_stale_queued_runs" not in inspect.getsource(
        runs.get_run_history
    )


def test_dataset_version_duplicate_snapshot_and_light_list(store):
    from app.services import dataset_version_service as svc

    with store.factory() as db:
        from app.db.models import Session as SessionModel

        session = db.get(SessionModel, store.session_id)
        first = svc.create_version(db, session, metadata={"created_via": "t"})
        second = svc.create_version(db, session, metadata={"created_via": "t"})
        assert str(first.id) == str(second.id)  # unchanged: no duplicate
        versions = svc.list_versions(
            db, session_id=store.session_id, user_id=store.user_id, limit=1
        )
        assert len(versions) == 1
        light = svc.version_payload(versions[0], include_metadata=False)
        assert light["metadata"] == {}


def test_prediction_history_cap_rotates_oldest(store, monkeypatch):
    from app.db.models import (
        Experiment, ModelVersion, PredictionHistoryOperation,
        AnalysisRun,
    )
    from app.schemas.prediction_history import PredictionHistoryCreate
    from app.services import prediction_history as history

    monkeypatch.setattr(settings, "PREDICTION_HISTORY_MAX_PER_USER", 2)
    with store.factory() as db:
        run = AnalysisRun(
            session_id=store.session_id, requested_by=store.user_id,
            status="succeeded", config_json={},
        )
        db.add(run)
        db.flush()
        experiment = Experiment(
            run_id=run.id, session_id=store.session_id, name="e",
            config_json={},
        )
        db.add(experiment)
        db.flush()
        model = ModelVersion(
            experiment_id=experiment.id, model_name="m",
            artifact_uri="/tmp/m.pkl", schema_json={}, metrics_json={},
            parameters_json={},
        )
        db.add(model)
        db.commit()
        model_id = str(model.id)
        payload = PredictionHistoryCreate(
            operation_type="single", status="success",
            models=[{
                "model_version_id": model_id, "status": "success",
                "result": {"prediction": 1},
            }],
        )
        for _ in range(3):
            history.create_prediction_history(
                db, owner_id=store.user_id, payload=payload
            )
        rows = db.query(PredictionHistoryOperation).all()
        assert len(rows) == 2
        assert rows[0].summary_json["_source"] == "client_reported"


# --- CR2-22/24/25/26/27 ---

def test_upload_idempotency_key_is_per_user(store):
    from app.db.models import Session as SessionModel

    key = f"shared-{uuid.uuid4()}"
    with store.factory() as db:
        first = db.get(SessionModel, store.session_id)
        first.upload_idempotency_key = key
        first.upload_request_hash = "hash-a"
        other_user = User(
            id=str(uuid.uuid4()), email=f"o-{uuid.uuid4().hex[:8]}@example.com",
            hashed_password="x",
        )
        db.add(other_user)
        db.flush()
        second = SessionModel(
            user_id=other_user.id, name="other", source_type="upload", source_path="/tmp/o.pkl",
            upload_idempotency_key=key, upload_request_hash="hash-b",
        )
        db.add(second)
        db.commit()  # same key, different user: allowed


def test_experiment_family_columns_populated_and_indexed(store):
    from app.db import crud
    from app.db.models import AnalysisRun, Experiment

    with store.factory() as db:
        run = AnalysisRun(
            session_id=store.session_id, requested_by=store.user_id,
            status="succeeded", config_json={},
        )
        db.add(run)
        db.commit()
        experiment = crud.create_experiment(
            db, run_id=run.id, session_id=store.session_id, name="e",
            config_json={"task_type": "classification", "target": "label"},
        )
        assert experiment.task_type == "classification"
        assert experiment.target_column == "label"
    index_names = {i.name for i in Experiment.__table__.indexes}
    assert "ix_experiments_session_family" in index_names
    from app.db.models import AnalysisRun as RunModel, Artifact

    assert "ix_analysis_runs_requested_by_status" in {
        i.name for i in RunModel.__table__.indexes
    }
    assert "ix_artifacts_session_type_created" in {
        i.name for i in Artifact.__table__.indexes
    }


def test_targetless_task_limits_come_from_settings():
    from app.tasks.targetless_tasks import run_targetless_task

    assert (
        run_targetless_task.soft_time_limit
        == settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS
    )
    assert run_targetless_task.time_limit == max(
        settings.CELERY_TASK_TIME_LIMIT_SECONDS,
        settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10,
    )


def test_preview_signing_failure_leaves_no_orphan(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app.services import uci_import_service as svc

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    # M2: signing+publishing is one atomic publish_signed_artifact
    # call; a failure there must still leave no orphan temp/preview.
    monkeypatch.setattr(
        svc, "publish_signed_artifact",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sign failed")),
    )
    with pytest.raises(RuntimeError):
        svc._store_preview(
            user_id="u1",
            result=SimpleNamespace(frame=None),
            max_bytes=10_000_000,
        )
    leftovers = [
        p for p in tmp_path.rglob("*")
        if p.is_file() and p.name != ".preview-store.lock"
    ]
    assert leftovers == []
