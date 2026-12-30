"""Audit-Low backend regressions (adversarial audit 2026-12-29, BE lows).

Each test names the audit item it pins. Items verified already fixed
by earlier medium/fresh-review work are noted in the program report,
not re-tested here.
"""
from __future__ import annotations

import pytest
from cryptography.fernet import Fernet

from app.config.settings import Settings, settings, validate_security_settings


# --- Low 1: XFF short chain must not take the spoofable leftmost -----------

def test_xff_short_chain_falls_back_to_peer(monkeypatch):
    from app.services.rate_limit import trusted_client_ip

    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.0/8")
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 2)
    # One entry but two trusted hops configured: that entry may be
    # client-supplied, so the peer (trusted proxy) is the identity.
    assert trusted_client_ip("10.0.0.6", "203.0.113.7") == "10.0.0.6"
    # Full chain still resolves from the right.
    assert (
        trusted_client_ip("10.0.0.6", "203.0.113.7, 10.0.0.5")
        == "203.0.113.7"
    )
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 3)
    assert (
        trusted_client_ip("10.0.0.6", "1.1.1.1, 203.0.113.7")
        == "10.0.0.6"
    )


# --- Low 2: encryption/signing key purpose separation ----------------------

def _remote_settings(tmp_path, **overrides):
    values = {
        "ENVIRONMENT": "production",
        "REGISTRATION_MODE": "closed",
        "SECRET_KEY": "s" * 48,
        "PROVIDER_CREDENTIAL_ENCRYPTION_KEY": Fernet.generate_key().decode(),
        "ARTIFACT_SIGNING_KEY": "k" * 48,
        "DATABASE_URL": "postgresql+psycopg://u:pw@db.example.org/automl",
        "APP_BASE_URL": "https://api.example.org",
        "FRONTEND_URL": "https://app.example.org",
        "CORS_ORIGINS": ["https://app.example.org"],
        "RESEND_API_KEY": "re_test",
        "NOTEBOOK_HANDOFF_ENCRYPTION_KEY": Fernet.generate_key().decode(),
        "JWT_ACCESS_KEY": "1" * 48,
        "JWT_REFRESH_KEY": "2" * 48,
        "JWT_EMAIL_KEY": "3" * 48,
        "CELERY_BROKER_URL": "rediss://:pw@redis.example.org:6379/0",
        "CELERY_RESULT_BACKEND": "rediss://:pw@redis.example.org:6379/1",
        "REDIS_STATE_URL": "rediss://:pw@redis.example.org:6379/2",
        "STORAGE_DIR": tmp_path / "store",
    }
    values.update(overrides)
    return Settings(**values)


def test_remote_key_purpose_separation_complete(tmp_path):
    validate_security_settings(_remote_settings(tmp_path))
    # ARTIFACT_SIGNING equal to a JWT key (previously unchecked).
    with pytest.raises(RuntimeError, match="ARTIFACT_SIGNING_KEY"):
        validate_security_settings(
            _remote_settings(tmp_path, ARTIFACT_SIGNING_KEY="1" * 48)
        )
    # Handoff key equal to SECRET_KEY (previously unchecked).
    secret_fernet = Fernet.generate_key().decode()
    with pytest.raises(RuntimeError, match="NOTEBOOK_HANDOFF"):
        validate_security_settings(
            _remote_settings(
                tmp_path,
                SECRET_KEY=secret_fernet,
                NOTEBOOK_HANDOFF_ENCRYPTION_KEY=secret_fernet,
            )
        )
    # Refresh-response key equal to a JWT key (previously unchecked).
    with pytest.raises(RuntimeError, match="REFRESH_RESPONSE"):
        validate_security_settings(
            _remote_settings(
                tmp_path, REFRESH_RESPONSE_ENCRYPTION_KEY="2" * 48
            )
        )
    # A rotation (previous) key equal to another purpose's key.
    handoff = Fernet.generate_key().decode()
    with pytest.raises(RuntimeError, match="must differ from PROVIDER_CREDENTIAL"):
        validate_security_settings(
            _remote_settings(
                tmp_path,
                NOTEBOOK_HANDOFF_ENCRYPTION_KEY=handoff,
                PROVIDER_CREDENTIAL_PREVIOUS_KEYS=handoff,
            )
        )


def test_local_key_fallbacks_still_allowed(tmp_path):
    # Dev/test posture is unchanged: no remote key requirements.
    local = Settings(
        ENVIRONMENT="development",
        APP_BASE_URL="http://localhost:8100",
        FRONTEND_URL="http://localhost:3000",
        CORS_ORIGINS=["http://localhost:3000"],
        STORAGE_DIR=tmp_path / "store",
    )
    validate_security_settings(local)


# --- Low 7: dummy email must have no side effect ---------------------------

def test_dummy_email_does_not_dispatch_broker_task(monkeypatch):
    from app.api.routes import auth as auth_routes
    from app.tasks import maintenance_tasks

    dispatched = []
    monkeypatch.setattr(
        maintenance_tasks.dispatch_email_outbox_task,
        "apply_async",
        lambda *a, **k: dispatched.append(True),
    )
    enqueued = []
    monkeypatch.setattr(
        auth_routes.email_outbox,
        "dummy_enqueue",
        lambda db, kind: enqueued.append(kind),
    )
    auth_routes._queue_dummy_email(object(), "password_reset")
    assert enqueued == ["password_reset"]
    assert dispatched == []


# --- Low 4: backup token_length bound + pg_dump URL parameters -------------

def test_backup_chunk_token_length_bounded_to_real_maximum():
    import io

    from app.services import backup_service

    # A header declaring more than any legitimate chunk token (but
    # under the old 64 MiB ceiling) is rejected before reading it.
    blob = (
        backup_service._MAGIC_V2
        + b"\x00" * 16
        + (backup_service._MAX_TOKEN_BYTES + 1).to_bytes(8, "big")
    )
    with pytest.raises(ValueError, match="chunk size"):
        backup_service._decrypt_stream(io.BytesIO(blob), io.BytesIO(), "pw")
    # Zero-length token is corruption, not a terminator.
    blob = backup_service._MAGIC_V2 + b"\x00" * 16 + (0).to_bytes(8, "big")
    with pytest.raises(ValueError, match="chunk size"):
        backup_service._decrypt_stream(io.BytesIO(blob), io.BytesIO(), "pw")
    # Round-trip still works at chunk scale.
    data = b"x" * 100_000
    out = io.BytesIO()
    backup_service._encrypt_stream(io.BytesIO(data), out, "pw")
    assert backup_service.decrypt_bytes(out.getvalue(), "pw") == data


def test_pg_dump_forwards_libpq_url_parameters(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from app.services import backup_service

    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        "postgresql+psycopg://dbuser:pw@dbhost:5433/automl"
        "?sslmode=verify-full&sslrootcert=/etc/ssl/ca.pem"
        "&connect_timeout=7&application_name=melyron"
        "&options=-csearch_path%3Dapp&prepare_threshold=5",
    )
    captured = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["env"] = kwargs.get("env") or {}
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(backup_service.subprocess, "run", fake_run)
    assert backup_service._dump_database(tmp_path / "d.dump") == "pg_dump-custom"
    env = captured["env"]
    assert env["PGSSLMODE"] == "verify-full"
    assert env["PGSSLROOTCERT"] == "/etc/ssl/ca.pem"
    assert env["PGCONNECT_TIMEOUT"] == "7"
    assert env["PGAPPNAME"] == "melyron"
    assert env["PGOPTIONS"] == "-csearch_path=app"
    # Driver-specific parameter is not forwarded and does not fail.
    assert "prepare_threshold" not in env
    assert all("pw" not in arg for arg in captured["argv"])


def test_pg_dump_socket_host_from_query(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from app.services import backup_service

    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        "postgresql+psycopg:///automl?host=/var/run/postgresql&user=dbuser",
    )
    captured = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(backup_service.subprocess, "run", fake_run)
    backup_service._dump_database(tmp_path / "d.dump")
    argv = captured["argv"]
    assert argv[argv.index("--host") + 1] == "/var/run/postgresql"
    assert argv[argv.index("--username") + 1] == "dbuser"


# --- Low 5: quadratic CPU in the JSON array scan ---------------------------

def test_json_array_scan_decode_attempts_are_geometric(monkeypatch):
    import io
    import json as json_module

    from app.core import data_loader

    attempts = {"count": 0}
    real_decoder = json_module.JSONDecoder

    class CountingDecoder(real_decoder):
        def raw_decode(self, s, idx=0):
            attempts["count"] += 1
            return super().raw_decode(s, idx)

    monkeypatch.setattr(data_loader.json, "JSONDecoder", CountingDecoder)
    monkeypatch.setattr(data_loader, "DOWNLOAD_CHUNK_SIZE", 1024)
    # One 256 KiB string record: fixed-chunk retries would re-decode
    # ~256 times from the element start (quadratic); geometric
    # growth needs only O(log N) attempts.
    payload = json_module.dumps([{"a": "x" * (256 * 1024)}]).encode()
    assert data_loader._scan_json_array(io.BytesIO(payload)) is True
    assert attempts["count"] <= 20


# --- Low 6: migration index definitions + SQLite lower() ASCII -------------

def _run_revision(module_name, engine, direction="upgrade"):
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


def test_index_verification_migration_repairs_wrong_definitions(tmp_path):
    from sqlalchemy import create_engine, text
    from sqlalchemy.exc import IntegrityError

    engine = create_engine(f"sqlite:///{tmp_path}/mig.db")
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE users (id VARCHAR PRIMARY KEY, email VARCHAR,"
            " pending_email VARCHAR)"
        ))
        connection.execute(text(
            "CREATE TABLE sessions (source_path VARCHAR, other VARCHAR)"
        ))
        connection.execute(text("CREATE TABLE artifacts (file_path VARCHAR)"))
        connection.execute(text(
            "CREATE TABLE model_versions (artifact_uri VARCHAR)"
        ))
        # Wrong definitions squatting on the expected names: non-unique
        # plain-email index (IF NOT EXISTS in b7e1 would accept it)
        # and a path index on the wrong column.
        connection.execute(text(
            "CREATE INDEX ux_users_email_lower ON users (email)"
        ))
        connection.execute(text(
            "CREATE INDEX ix_sessions_source_path ON sessions (other)"
        ))
        connection.execute(text(
            "INSERT INTO users VALUES"
            " ('1', 'Élise@Example.com', 'New@Example.com'),"
            " ('2', 'other@example.com', NULL)"
        ))
    module = "e5f7a9b2c431_verify_index_definitions_email_casefold"
    _run_revision(module, engine)
    _run_revision(module, engine)  # rerun is idempotent
    with engine.connect() as connection:
        rows = connection.execute(text(
            "SELECT email, pending_email FROM users ORDER BY id"
        )).all()
        # Non-ASCII uppercase canonicalized by casefold (SQLite
        # lower() alone would have left É untouched).
        assert rows[0] == ("élise@example.com", "new@example.com")
        definitions = dict(connection.execute(text(
            "SELECT name, sql FROM sqlite_master WHERE type = 'index'"
        )).all())
    assert "UNIQUE" in definitions["ux_users_email_lower"].upper()
    assert "lower(email)" in definitions["ux_users_email_lower"]
    assert "(source_path)" in definitions["ix_sessions_source_path"]
    assert "ix_artifacts_file_path" in definitions
    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO users VALUES ('3', 'OTHER@example.com', NULL)"
            ))
    _run_revision(module, engine, "downgrade")  # documented no-op


def test_index_verification_migration_refuses_casefold_duplicates(tmp_path):
    from sqlalchemy import create_engine, text

    engine = create_engine(f"sqlite:///{tmp_path}/dup.db")
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE users (id VARCHAR PRIMARY KEY, email VARCHAR)"
        ))
        # Duplicate only under Unicode casefold; SQLite lower()
        # considers these distinct.
        connection.execute(text(
            "INSERT INTO users VALUES ('1', 'Élise@example.com'),"
            " ('2', 'élise@example.com')"
        ))
    with pytest.raises(RuntimeError, match="duplicate"):
        _run_revision(
            "e5f7a9b2c431_verify_index_definitions_email_casefold", engine
        )


# --- Low 8: account deletion commits DB before unlinking files -------------

def _deletion_setup(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db.base import Base
    from app.db.models import Session as SessionModel, User

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    root = tmp_path / "storage"
    for name in ("sessions", "uploads", "reports", "figures", "models"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", root)
    monkeypatch.setattr(settings, "UPLOAD_DIR", root / "uploads")
    monkeypatch.setattr(settings, "REPORT_DIR", root / "reports")
    monkeypatch.setattr(settings, "FIGURE_DIR", root / "figures")
    monkeypatch.setattr(settings, "MODEL_DIR", root / "models")
    db = factory()
    user = User(
        email="gone@example.test",
        hashed_password="x",
        is_active=False,
        deletion_scheduled_at=datetime.now(timezone.utc)
        - timedelta(days=settings.ACCOUNT_DELETION_RETENTION_DAYS + 1),
    )
    db.add(user)
    db.flush()
    session = SessionModel(
        user_id=user.id, name="data", source_type="upload",
        source_path=str(root / "sessions" / "pending" / "data.csv"),
    )
    db.add(session)
    db.commit()
    session_dir = root / "sessions" / str(session.id)
    session_dir.mkdir(parents=True)
    planted = session_dir / "data.csv"
    planted.write_text("a,b\n1,2\n")
    return db, factory, user, planted


def test_account_deletion_unlinks_files_only_after_db_commit(
    tmp_path, monkeypatch
):
    from datetime import datetime, timezone

    from app.db.models import User
    from app.services import maintenance

    db, factory, user, planted = _deletion_setup(tmp_path, monkeypatch)
    user_id = str(user.id)
    observed = {}
    real_delete = maintenance._delete_collected_user_files

    def checking_delete(plan):
        # At unlink time the account row must already be committed
        # away (visible from a fresh session).
        with factory() as fresh:
            observed["user_gone"] = fresh.get(User, user_id) is None
        observed["file_present_at_unlink"] = planted.exists()
        return real_delete(plan)

    monkeypatch.setattr(
        maintenance, "_delete_collected_user_files", checking_delete
    )
    deleted = maintenance._execute_scheduled_deletions(
        db, datetime.now(timezone.utc)
    )
    assert deleted == 1
    assert observed == {"user_gone": True, "file_present_at_unlink": True}
    assert not planted.exists()
    db.close()


def test_account_deletion_failure_leaves_account_and_files(
    tmp_path, monkeypatch
):
    from datetime import datetime, timezone

    from app.db.models import User
    from app.services import audit, maintenance

    db, _factory, user, planted = _deletion_setup(tmp_path, monkeypatch)
    user_id = str(user.id)

    def failing_audit(*args, **kwargs):
        raise RuntimeError("audit store unavailable")

    monkeypatch.setattr(audit, "record_audit", failing_audit)
    with pytest.raises(RuntimeError, match="audit store"):
        maintenance._execute_scheduled_deletions(
            db, datetime.now(timezone.utc)
        )
    db.rollback()
    assert db.get(User, user_id) is not None
    assert planted.exists()
    db.close()


# --- Low 9: provider gzip / DNS limits -------------------------------------

def test_provider_encoded_response_rejected_before_decompression():
    import httpx

    from app.services.provider_endpoint_security import (
        content_encoding_is_identity,
        openai_compatible_headers,
        PinnedEndpoint,
    )
    from app.services.provider_runtime import (
        ProviderRuntimeError,
        _BoundedSyncTransport,
        _decode_bounded_response,
    )
    from types import SimpleNamespace

    assert content_encoding_is_identity(httpx.Headers({}))
    assert content_encoding_is_identity(
        httpx.Headers({"content-encoding": "identity"})
    )
    assert not content_encoding_is_identity(
        httpx.Headers({"content-encoding": "gzip"})
    )
    endpoint = PinnedEndpoint(
        base_url="https://93.184.216.34/v1",
        host_header="api.example.org",
        sni_hostname="api.example.org",
        scheme="https",
        pinned_ip="93.184.216.34",
    )
    headers = openai_compatible_headers(endpoint, credential="k")
    assert headers["Accept-Encoding"] == "identity"

    provider = SimpleNamespace(provider_id="custom")
    response = httpx.Response(
        200,
        headers={"content-encoding": "gzip"},
        stream=httpx.ByteStream(b"not-really-gzip"),
        request=httpx.Request("POST", "https://api.example.org/v1"),
    )
    with pytest.raises(ProviderRuntimeError, match="encoded"):
        _decode_bounded_response(response, provider)

    # Managed-path bounded transport rejects encoded replies too.
    def handler(request):
        return httpx.Response(
            200, headers={"content-encoding": "br"},
            stream=httpx.ByteStream(b"x"),
        )

    transport = _BoundedSyncTransport(timeout=5)
    transport._inner = httpx.MockTransport(handler)
    with pytest.raises(ProviderRuntimeError, match="encoded"):
        transport.handle_request(
            httpx.Request("POST", "https://api.openai.com/v1")
        )


def test_dns_resolution_slots_and_result_cap(monkeypatch):
    import socket as socket_module
    import threading

    from app.services import provider_endpoint_security as security
    from app.services.provider_errors import ProviderManagementError

    # Result cap: a huge answer is truncated before validation.
    many = [
        (socket_module.AF_INET, socket_module.SOCK_STREAM, 6, "",
         (f"93.184.216.{i % 250 + 1}", 443))
        for i in range(500)
    ]
    monkeypatch.setattr(
        security.socket, "getaddrinfo", lambda *a, **k: list(many)
    )
    results = security._getaddrinfo_with_deadline("api.example.org", 443)
    assert len(results) == security._MAX_DNS_RESULTS

    # Slot cap: with every slot held, resolution fails fast instead
    # of spawning another resolver thread.
    slots = threading.BoundedSemaphore(1)
    assert slots.acquire(blocking=False)
    monkeypatch.setattr(security, "_DNS_RESOLUTION_SLOTS", slots)
    with pytest.raises(ProviderManagementError, match="busy"):
        security._getaddrinfo_with_deadline("api.example.org", 443)
    slots.release()
