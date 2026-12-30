"""BATCH L1 backend-lows regressions (BE-31..BE-44)."""
from __future__ import annotations

import io
import socket
import stat
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import httpx
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.body_limit import BodyLimitMiddleware
from app.api.errors import _validation_detail, install_error_handlers
from app.config.settings import settings
from app.core import data_loader
from app.core.connectors.kaggle import KaggleDownloadError, _safe_extract_zip
from app.core.source_url import safe_source_url, url_has_secret
from app.db.base import Base
from app.db.models import AuditLog, EmailOutbox, RefreshSession, User
from app.db.session import get_db
from app.main import app
from app.schemas.user import UserLogin
from app.services import account_service, auth_service, email_outbox
from app.services.provider_endpoint_security import resolve_and_pin_endpoint
from app.services.provider_errors import ProviderManagementError
from app.services.provider_runtime import (
    ProviderRuntimeError,
    _BoundedSyncByteStream,
)
from app.utils.csv_safety import safe_cell, sanitize_frame_for_csv

PASSWORD = "password-123"


@pytest.fixture
def auth_client(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine, future=True)
    db = testing_session()
    user = User(
        email="lows@example.com",
        hashed_password=auth_service.get_password_hash(PASSWORD),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "FRONTEND_URL", "http://localhost:3000")
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "open")

    @asynccontextmanager
    async def isolated_lifespan(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", isolated_lifespan)
    with TestClient(app) as client:
        yield client, db, user
    app.dependency_overrides.pop(get_db, None)
    db.close()


def _login(client, email="lows@example.com"):
    return client.post(
        "/api/auth/login", json={"email": email, "password": PASSWORD}
    )


def _refresh_headers(csrf):
    return {
        "X-CSRF-Token": csrf,
        "X-Refresh-Idempotency-Key": "22222222-2222-4222-8222-222222222222",
        "Origin": "http://localhost:3000",
    }


# BE-31 / BE-32 -----------------------------------------------------------

def test_register_response_identical_for_new_and_existing(auth_client):
    client, db, _user = auth_client
    payload = {
        "email": "new@example.com",
        "password": PASSWORD,
        "terms_accepted": True,
    }
    first = client.post("/api/auth/register", json=payload)
    second = client.post("/api/auth/register", json=payload)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert set(first.json()) == {"message", "email_sent", "email_queued"}
    # Only the real registration queued mail.
    assert len(db.scalars(select(EmailOutbox)).all()) == 1


def test_resend_and_reset_neutral_with_dummy_work(auth_client, monkeypatch):
    client, db, _user = auth_client
    dummy_calls = []
    real_dummy = email_outbox.dummy_enqueue

    def counting_dummy(session, kind):
        dummy_calls.append(kind)
        return real_dummy(session, kind)

    monkeypatch.setattr(email_outbox, "dummy_enqueue", counting_dummy)

    unknown_reset = client.post(
        "/api/auth/password-reset/request",
        json={"email": "ghost@example.com"},
    )
    known_reset = client.post(
        "/api/auth/password-reset/request",
        json={"email": "lows@example.com"},
    )
    assert unknown_reset.status_code == known_reset.status_code == 200
    assert unknown_reset.json() == known_reset.json()

    unknown_resend = client.post(
        "/api/auth/resend-verification",
        json={"email": "ghost@example.com"},
    )
    # The known account is already active: same neutral response.
    active_resend = client.post(
        "/api/auth/resend-verification",
        json={"email": "lows@example.com"},
    )
    assert unknown_resend.json() == active_resend.json()
    assert dummy_calls == ["password_reset", "verification", "verification"]
    # Dummy work persisted nothing; only the real reset queued mail.
    rows = db.scalars(select(EmailOutbox)).all()
    assert [row.kind for row in rows] == ["password_reset"]


# BE-33 / BE-34 -----------------------------------------------------------

def test_refresh_cookie_path_covers_v1_alias(auth_client):
    client, _db, _user = auth_client
    response = _login(client)
    assert response.status_code == 200
    refresh_cookie = [
        header for header in response.headers.get_list("set-cookie")
        if header.startswith("automl_refresh=")
        and "Max-Age=0" not in header
    ]
    # Narrow per-prefix paths only; never the broad Path=/api.
    assert {h.split("Path=")[1].split(";")[0] for h in refresh_cookie} == {
        "/api/auth", "/api/v1/auth",
    }
    csrf = client.cookies.get("automl_csrf")
    # Cookie jar must actually send the refresh cookie to /api/v1.
    refreshed = client.post(
        "/api/v1/auth/refresh", headers=_refresh_headers(csrf)
    )
    assert refreshed.status_code == 200


def test_refresh_rejects_and_revokes_deactivated(auth_client):
    client, db, user = auth_client
    assert _login(client).status_code == 200
    csrf = client.cookies.get("automl_csrf")
    user.is_active = False
    user.deactivated_at = datetime.now(timezone.utc)
    db.commit()
    response = client.post(
        "/api/auth/refresh", headers=_refresh_headers(csrf)
    )
    assert response.status_code == 401
    db.expire_all()
    rows = db.scalars(select(RefreshSession)).all()
    assert rows and all(row.revoked_at is not None for row in rows)
    cleared = [
        header for header in response.headers.get_list("set-cookie")
        if header.startswith("automl_refresh=")
    ]
    assert cleared and "Max-Age=0" in cleared[0]


# BE-35 -------------------------------------------------------------------

def test_verify_email_consumes_token_even_when_already_active(auth_client):
    client, _db, user = auth_client
    token = auth_service.create_access_token(
        {"sub": str(user.id), "type": "verify"}, expires_minutes=30
    )
    first = client.get(
        "/api/auth/verify-email", params={"token": token},
        follow_redirects=False,
    )
    assert first.status_code in (302, 307)
    second = client.get(
        "/api/auth/verify-email", params={"token": token},
        follow_redirects=False,
    )
    assert second.status_code == 400


def test_email_change_consumption_is_atomic_with_change(auth_client):
    client, db, user = auth_client
    user.pending_email = "moved@example.com"
    db.commit()
    token = auth_service.create_access_token(
        {"sub": str(user.id), "type": "email_change",
         "email": "moved@example.com"},
        expires_minutes=30,
    )
    # Pre-consume: confirmation must fail AND leave email/pending intact.
    payload = auth_service.decode_token(token)
    assert auth_service.consume_one_time_token(db, payload, "email_change")
    db.commit()
    response = client.get(
        "/api/auth/verify-email-change", params={"token": token},
        follow_redirects=False,
    )
    assert response.status_code == 400
    db.refresh(user)
    assert user.email == "lows@example.com"
    assert user.pending_email == "moved@example.com"


def test_email_change_replay_rejected(auth_client):
    client, db, user = auth_client
    user.pending_email = "moved2@example.com"
    db.commit()
    token = auth_service.create_access_token(
        {"sub": str(user.id), "type": "email_change",
         "email": "moved2@example.com"},
        expires_minutes=30,
    )
    first = client.get(
        "/api/auth/verify-email-change", params={"token": token},
        follow_redirects=False,
    )
    assert first.status_code in (302, 307)
    second = client.get(
        "/api/auth/verify-email-change", params={"token": token},
        follow_redirects=False,
    )
    assert second.status_code == 400
    db.refresh(user)
    assert user.email == "moved2@example.com"


# BE-36 -------------------------------------------------------------------

def test_invite_code_quota_and_audit(auth_client, monkeypatch):
    client, db, _user = auth_client
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "invite")
    monkeypatch.setattr(settings, "REGISTRATION_INVITE_CODES", ["let-me-in"])
    monkeypatch.setattr(settings, "REGISTRATION_INVITE_MAX_USES", 1)
    base = {"password": PASSWORD, "terms_accepted": True,
            "invite_code": "let-me-in"}
    first = client.post(
        "/api/auth/register", json={**base, "email": "one@example.com"}
    )
    assert first.status_code == 200
    second = client.post(
        "/api/auth/register", json={**base, "email": "two@example.com"}
    )
    assert second.status_code == 403
    uses = db.scalars(
        select(AuditLog).where(AuditLog.event == "auth.invite_used")
    ).all()
    assert len(uses) == 1
    assert "let-me-in" not in (uses[0].target or "")


def test_google_signup_closed_in_invite_mode(auth_client, monkeypatch):
    _client, db, _user = auth_client
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "invite")
    with pytest.raises(auth_service.RegistrationClosed):
        auth_service.get_or_create_google_user(db, {
            "email": "googler@example.com",
            "id": "google-subject-1",
            "email_verified": True,
        })


# BE-37 -------------------------------------------------------------------

def test_refresh_session_cap_prune_and_pagination(auth_client, monkeypatch):
    client, db, user = auth_client
    monkeypatch.setattr(settings, "MAX_ACTIVE_REFRESH_SESSIONS_PER_USER", 3)
    expired = RefreshSession(
        user_id=str(user.id),
        current_jti_hash="e" * 64,
        expires_at=datetime.now(timezone.utc) - timedelta(days=1),
    )
    db.add(expired)
    db.commit()
    expired_id = expired.id
    for _ in range(5):
        assert _login(client).status_code == 200
    db.expire_all()
    rows = db.scalars(select(RefreshSession)).all()
    active = [row for row in rows if row.revoked_at is None]
    assert len(active) == 3
    assert db.get(RefreshSession, expired_id) is None  # pruned
    page = account_service.list_active_sessions(
        db, str(user.id), str(active[0].id), limit=2, offset=0
    )
    assert len(page) == 2
    page2 = account_service.list_active_sessions(
        db, str(user.id), str(active[0].id), limit=2, offset=2
    )
    assert len(page2) == 1


# BE-38 -------------------------------------------------------------------

def test_login_password_max_length_schema(auth_client):
    with pytest.raises(ValidationError):
        UserLogin(email="a@example.com", password="x" * 73)
    with pytest.raises(ValidationError):
        # 40 chars but 160 UTF-8 bytes.
        UserLogin(email="a@example.com", password="\U0001f600" * 40)
    client, _db, _user = auth_client
    response = client.post(
        "/api/auth/login",
        json={"email": "lows@example.com", "password": "x" * 200},
    )
    assert response.status_code == 422


# BE-39 -------------------------------------------------------------------

def test_detect_format_ignores_host_and_query():
    assert data_loader._detect_format(
        "https://csv.example.test/download?format=json"
    ) is None
    assert data_loader._detect_format(
        "https://example.test/files/data.json?next=.csv"
    ) == ".json"
    assert data_loader._detect_format(
        "https://example.test/data.csv"
    ) == ".csv"


def test_sniff_format_magic_and_text():
    assert data_loader._sniff_format(io.BytesIO(b"a,b\n1,2\n")) == ".csv"
    assert data_loader._sniff_format(io.BytesIO(b"a\tb\n1\t2\n")) == ".tsv"
    assert data_loader._sniff_format(io.BytesIO(b'[{"a": 1}]')) == ".json"
    assert data_loader._sniff_format(
        io.BytesIO(b'{"a": 1}\n{"a": 2}\n')
    ) == ".jsonl"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.csv", "a,b\n1,2\n")
    assert data_loader._sniff_format(io.BytesIO(buffer.getvalue())) == ".zip"
    xlsx = io.BytesIO()
    with zipfile.ZipFile(xlsx, "w") as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
    assert data_loader._sniff_format(io.BytesIO(xlsx.getvalue())) == ".xlsx"
    with pytest.raises(data_loader.DataLoadError):
        data_loader._sniff_format(io.BytesIO(b"\x00\x01\x02binary"))


def test_source_url_redacts_high_entropy_path_segment():
    token = "aGVsbG8td29ybGQtc2VjcmV0LXRva2VuLTEyMzQ1Njc4OTA"
    url = f"https://files.example.test/dl/{token}/data.csv?sig=abc"
    cleaned = safe_source_url(url)
    assert token not in cleaned
    assert cleaned.endswith("/[redacted]/data.csv")
    assert url_has_secret(url) is True
    # Ordinary readable paths survive untouched.
    normal = "https://files.example.test/reports/quarterly-sales-2026.csv"
    assert safe_source_url(normal) == normal
    assert url_has_secret(normal) is False


# BE-40 -------------------------------------------------------------------

def test_sync_dns_resolution_has_deadline(monkeypatch):
    def slow_dns(*_args, **_kwargs):
        time.sleep(3)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 ("93.184.216.34", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", slow_dns)
    monkeypatch.setattr(settings, "PROVIDER_TEST_TIMEOUT_SECONDS", 1)
    started = time.monotonic()
    with pytest.raises(ProviderManagementError) as error:
        resolve_and_pin_endpoint(
            "custom_openai_compatible", "https://custom.example/v1"
        )
    assert error.value.code == "endpoint_dns_timeout"
    assert time.monotonic() - started < 2.5


def test_bounded_stream_byte_cap_and_deadline():
    stream = _BoundedSyncByteStream(
        [b"x" * 10], deadline=time.monotonic() + 60, max_bytes=5
    )
    with pytest.raises(ProviderRuntimeError):
        list(stream)
    stream = _BoundedSyncByteStream(
        [b"x"], deadline=time.monotonic() - 1, max_bytes=100
    )
    with pytest.raises(httpx.ReadTimeout):
        list(stream)


# BE-41 -------------------------------------------------------------------

def _zip_with_entry(path, name, external_attr):
    with zipfile.ZipFile(path, "w") as archive:
        info = zipfile.ZipInfo(name)
        info.external_attr = external_attr
        archive.writestr(info, "target")


def test_kaggle_zip_rejects_symlink_and_fifo(tmp_path):
    for mode in (stat.S_IFLNK | 0o777, stat.S_IFIFO | 0o644,
                 stat.S_IFCHR | 0o644):
        archive_path = tmp_path / "bad.zip"
        _zip_with_entry(archive_path, "link.csv", mode << 16)
        with pytest.raises(KaggleDownloadError):
            _safe_extract_zip(archive_path, tmp_path / "out")
    good = tmp_path / "good.zip"
    _zip_with_entry(good, "data.csv", (stat.S_IFREG | 0o644) << 16)
    _safe_extract_zip(good, tmp_path / "out2")
    assert (tmp_path / "out2" / "data.csv").exists()


def test_cleaned_csv_formula_sanitization():
    frame = pd.DataFrame({
        "=cmd": ["=2+5", "+SUM(A1)", "plain", -3],
        "value": [1.5, -2.5, 3.5, 4.5],
    })
    cleaned = sanitize_frame_for_csv(frame)
    assert list(cleaned.columns)[0] == "'=cmd"
    assert cleaned.iloc[0, 0] == "'=2+5"
    assert cleaned.iloc[1, 0] == "'+SUM(A1)"
    assert cleaned.iloc[2, 0] == "plain"
    assert cleaned["value"].tolist() == [1.5, -2.5, 3.5, 4.5]
    assert safe_cell("@mention") == "'@mention"
    assert safe_cell(42) == 42


# BE-42 -------------------------------------------------------------------

def test_export_model_projection_allowlist():
    item = {
        "id": "1", "model_name": "m", "artifact_uri": "/secret/path",
        "credential_ciphertext": "x", "internal_state": {"a": 1},
        "metrics": {"accuracy": 0.9},
    }
    projected = account_service._export_model_projection(item)
    assert "artifact_uri" not in projected
    assert "credential_ciphertext" not in projected
    assert "internal_state" not in projected
    assert projected["metrics"] == {"accuracy": 0.9}


def _run_revision(module_name, engine, direction):
    import importlib.util
    from pathlib import Path

    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    path = (
        Path(__file__).resolve().parents[1]
        / "alembic" / "versions" / f"{module_name}.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with engine.begin() as connection:
        context = MigrationContext.configure(connection)
        with Operations.context(context):
            getattr(module, direction)()


def test_email_lower_unique_migration_isolated(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/mig.db")
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE users (id VARCHAR PRIMARY KEY, email VARCHAR)"
        ))
        connection.execute(text(
            "INSERT INTO users VALUES ('1', 'User@example.com'),"
            " ('2', 'other@example.com')"
        ))
    _run_revision("b7e1c9a04d52_users_email_lower_unique", engine, "upgrade")
    # Rerun is idempotent.
    _run_revision("b7e1c9a04d52_users_email_lower_unique", engine, "upgrade")
    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO users VALUES ('3', 'user@example.com')"
            ))
    _run_revision("b7e1c9a04d52_users_email_lower_unique", engine, "downgrade")


def test_email_lower_migration_refuses_duplicates(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/dup.db")
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE users (id VARCHAR PRIMARY KEY, email VARCHAR)"
        ))
        connection.execute(text(
            "INSERT INTO users VALUES ('1', 'User@example.com'),"
            " ('2', 'user@example.com')"
        ))
    with pytest.raises(RuntimeError, match="duplicate"):
        _run_revision(
            "b7e1c9a04d52_users_email_lower_unique", engine, "upgrade"
        )


# BE-43 -------------------------------------------------------------------

def test_concurrent_index_migration_rerun_safe_isolated(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/idx.db")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE sessions (source_path VARCHAR)"))
        connection.execute(text("CREATE TABLE artifacts (file_path VARCHAR)"))
        connection.execute(text(
            "CREATE TABLE model_versions (artifact_uri VARCHAR)"
        ))
    _run_revision("f9a2c7d41b03_repair_phase9_path_indexes", engine, "upgrade")
    _run_revision("f9a2c7d41b03_repair_phase9_path_indexes", engine, "upgrade")
    _run_revision(
        "f9a2c7d41b03_repair_phase9_path_indexes", engine, "downgrade"
    )
    _run_revision(
        "f9a2c7d41b03_repair_phase9_path_indexes", engine, "downgrade"
    )


# BE-44 -------------------------------------------------------------------

def test_validation_loc_retains_camelcase():
    detail = _validation_detail([{
        "loc": ("body", "expirationTime"),
        "msg": "missing",
        "type": "missing",
    }])
    assert detail[0]["loc"] == ["body", "expirationTime"]


def test_sqlalchemy_error_mapping():
    mini = FastAPI()
    install_error_handlers(mini)

    @mini.get("/integrity")
    def _integrity():
        raise IntegrityError("INSERT", {}, Exception("dup"))

    @mini.get("/operational")
    def _operational():
        raise OperationalError("SELECT", {}, Exception("down"))

    @mini.get("/other")
    def _other():
        raise SQLAlchemyError("boom")

    with TestClient(mini, raise_server_exceptions=False) as client:
        integrity = client.get("/integrity")
        operational = client.get("/operational")
        other = client.get("/other")
    assert integrity.status_code == 409
    assert integrity.json()["error"]["code"] == "conflict"
    assert operational.status_code == 503
    assert operational.headers.get("retry-after") == "5"
    assert other.status_code == 500
    for response in (integrity, operational, other):
        assert set(response.json()) == {"detail", "error"}


def test_body_limit_standard_error_shape(monkeypatch):
    mini = FastAPI()

    @mini.post("/echo")
    def _echo():
        return {"ok": True}

    mini.add_middleware(BodyLimitMiddleware)
    monkeypatch.setattr(settings, "MAX_REQUEST_BODY_MB", 1)
    with TestClient(mini) as client:
        too_large = client.post(
            "/echo", content=b"x" * (1024 * 1024 + 1),
            headers={"content-type": "application/json"},
        )
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "payload_too_large"
    assert "detail" in too_large.json()

    monkeypatch.setattr(settings, "MAX_CONCURRENT_BODY_SPOOLS", 0)
    with TestClient(mini) as client:
        busy = client.post("/echo", json={"a": 1})
    assert busy.status_code == 429
    assert busy.json()["error"]["code"] == "rate_limited"
    assert busy.headers.get("retry-after") == "5"
