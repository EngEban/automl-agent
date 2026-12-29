"""Regression tests for full-review Batch H1 (backend High findings).

BE-1 spool budget, BE-2 deployment mode, BE-3 parse preflight,
BE-4 Celery visibility timeout, BE-5 local provider endpoints,
BE-6 backup safety.
"""
from __future__ import annotations

import asyncio
import fcntl
import io
import json
import sqlite3
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from app.config.settings import (
    Settings,
    is_remote_deployment,
    settings,
    validate_security_settings,
)

MB = 1024 * 1024


def bare_settings(**overrides) -> Settings:
    values = {
        "ENVIRONMENT": "development",
        "APP_BASE_URL": "http://localhost:8100",
        "FRONTEND_URL": "http://localhost:3000",
        "CORS_ORIGINS": ["http://localhost:3000"],
    }
    values.update(overrides)
    return Settings(**values)


# --- BE-4: Celery visibility timeout ---------------------------------------

def test_celery_visibility_timeout_exceeds_hard_time_limit():
    from app.worker.worker import celery_app

    options = celery_app.conf.broker_transport_options or {}
    visibility = options.get("visibility_timeout")
    assert visibility is not None, "visibility_timeout must be set explicitly"
    assert visibility > celery_app.conf.task_time_limit
    # Margin for ack/redelivery bookkeeping beyond the hard limit.
    assert visibility >= celery_app.conf.task_time_limit + 600


# --- BE-2: explicit deployment mode -----------------------------------------

def test_deployment_mode_auto_keeps_current_inference():
    assert is_remote_deployment(bare_settings()) is False
    assert is_remote_deployment(
        bare_settings(APP_BASE_URL="https://api.example.org")
    ) is True
    assert is_remote_deployment(bare_settings(ENVIRONMENT="production")) is True


def test_deployment_mode_remote_forces_remote_posture():
    config = bare_settings(DEPLOYMENT_MODE="remote")
    assert is_remote_deployment(config) is True


def test_deployment_mode_local_forces_local_posture():
    config = bare_settings(
        DEPLOYMENT_MODE="local",
        DEPLOYMENT_LOCAL_ACKNOWLEDGED=True,
        ENVIRONMENT="production",
        APP_BASE_URL="https://api.example.org",
    )
    assert is_remote_deployment(config) is False
    validate_security_settings(config)  # acknowledged local choice is allowed


def test_deployment_mode_local_requires_acknowledgement():
    config = bare_settings(DEPLOYMENT_MODE="local")
    with pytest.raises(RuntimeError, match="DEPLOYMENT_LOCAL_ACKNOWLEDGED"):
        validate_security_settings(config)


def test_deployment_mode_rejects_unknown_value():
    with pytest.raises(Exception, match="DEPLOYMENT_MODE"):
        bare_settings(DEPLOYMENT_MODE="banana")


# --- BE-5: local provider endpoints forbidden remotely -----------------------

def test_remote_deployment_rejects_allow_local_provider_endpoints():
    config = bare_settings(
        DEPLOYMENT_MODE="remote", ALLOW_LOCAL_PROVIDER_ENDPOINTS=True
    )
    with pytest.raises(RuntimeError, match="ALLOW_LOCAL_PROVIDER_ENDPOINTS"):
        validate_security_settings(config)


def test_local_deployment_allows_local_provider_endpoints_flag():
    config = bare_settings(ALLOW_LOCAL_PROVIDER_ENDPOINTS=True)
    validate_security_settings(config)  # local + flag: ok


# --- BE-1: body spool budget / concurrency / unauthenticated ceiling ---------

def _run_middleware(requests):
    """Run BodyLimitMiddleware requests concurrently; return statuses."""
    from app.api.body_limit import BodyLimitMiddleware

    async def main():
        async def app(scope, receive, send):
            while True:
                msg = await receive()
                if not msg.get("more_body"):
                    break
            await send({"type": "http.response.start", "status": 200,
                        "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        async def one(payload: bytes, headers):
            sent = [False]

            async def receive():
                if sent[0]:
                    return {"type": "http.request", "body": b"",
                            "more_body": False}
                sent[0] = True
                return {"type": "http.request", "body": payload,
                        "more_body": False}

            statuses = []

            async def send(msg):
                if msg["type"] == "http.response.start":
                    statuses.append(msg["status"])

            scope = {
                "type": "http", "method": "POST",
                "path": "/api/sessions/upload",
                "headers": [(b"content-type", b"multipart/form-data")]
                + headers,
            }
            await BodyLimitMiddleware(app)(scope, receive, send)
            return statuses[0]

        return await asyncio.gather(
            *[one(payload, headers) for payload, headers in requests]
        )

    # Bounded: a middleware regression must fail, not hang CI.
    return asyncio.run(asyncio.wait_for(main(), timeout=15))


def _auth_headers():
    # BE-M6: only a verifiably valid access token raises the ceiling;
    # a forged Bearer/cookie value no longer counts as credentials.
    from app.services.auth_service import create_access_token

    token = create_access_token({"sub": "user-1", "type": "access"})
    return [(b"authorization", f"Bearer {token}".encode())]


def test_unauthenticated_upload_gets_lower_ceiling(monkeypatch):
    monkeypatch.setattr(settings, "MAX_UNAUTHENTICATED_BODY_MB", 1)
    payload = b"x" * (2 * MB)
    assert _run_middleware([(payload, [])]) == [413]
    forged = [(b"authorization", b"Bearer test-token")]
    assert _run_middleware([(payload, forged)]) == [413]
    assert _run_middleware([(payload, _auth_headers())]) == [200]
    from app.services.auth_service import create_access_token

    token = create_access_token({"sub": "user-1", "type": "access"})
    cookie = [(b"cookie", f"automl_access={token}".encode())]
    assert _run_middleware([(payload, cookie)]) == [200]


def _spool_scenario(first_payload, second_payload):
    """Hold the first request mid-spool while a second one arrives.

    BE-M6: the concurrency slot frees once spooling finishes and the
    byte budget frees once the replay is consumed, so neither cap is
    held through downstream processing any more. The caps therefore
    only bite while the first body is still arriving (slow client),
    which is what this scenario models: the first chunk is delivered,
    then the client stalls until released. Bounded by wait_for so a
    regression fails fast instead of hanging the suite.
    """
    from app.api.body_limit import BodyLimitMiddleware

    async def main():
        release = asyncio.Event()
        spooling = asyncio.Event()

        async def app(scope, receive, send):
            while True:
                msg = await receive()
                if not msg.get("more_body"):
                    break
            await send({"type": "http.response.start", "status": 200,
                        "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        def make(payload, *, slow=False):
            calls = [0]

            async def receive():
                calls[0] += 1
                if calls[0] == 1:
                    return {"type": "http.request", "body": payload,
                            "more_body": slow}
                if slow and calls[0] == 2:
                    # First chunk reserved; stall mid-body.
                    spooling.set()
                    await release.wait()
                return {"type": "http.request", "body": b"",
                        "more_body": False}

            statuses = []

            async def send(msg):
                if msg["type"] == "http.response.start":
                    statuses.append(msg["status"])

            scope = {
                "type": "http", "method": "POST",
                "path": "/api/sessions/upload",
                "headers": [(b"content-type", b"multipart/form-data")]
                + _auth_headers(),
            }
            return BodyLimitMiddleware(app)(scope, receive, send), statuses

        first, first_status = make(first_payload, slow=True)
        task = asyncio.create_task(first)
        await spooling.wait()  # first spool holds slot + reserved bytes
        second, second_status = make(second_payload)
        await second
        release.set()
        await task
        # Caps are released after completion: a new upload succeeds.
        third, third_status = make(second_payload)
        await third
        return first_status, second_status, third_status

    return asyncio.run(asyncio.wait_for(main(), timeout=15))


def test_global_spool_budget_rejects_excess_with_429(monkeypatch):
    monkeypatch.setattr(settings, "MAX_BODY_SPOOL_TOTAL_MB", 1)
    monkeypatch.setattr(settings, "MAX_CONCURRENT_BODY_SPOOLS", 8)
    # 600 KiB held mid-spool + 600 KiB arriving exceeds the 1 MiB budget.
    first, second, third = _spool_scenario(
        b"a" * (600 * 1024), b"b" * (600 * 1024)
    )
    assert first == [200]
    assert second == [429]
    assert third == [200]


def test_spool_concurrency_cap_rejects_excess_with_429(monkeypatch):
    monkeypatch.setattr(settings, "MAX_BODY_SPOOL_TOTAL_MB", 64)
    monkeypatch.setattr(settings, "MAX_CONCURRENT_BODY_SPOOLS", 1)
    first, second, third = _spool_scenario(b"small", b"small")
    assert first == [200]
    assert second == [429]
    assert third == [200]


# --- BE-3: Excel / JSON parse preflight --------------------------------------

def test_xlsx_zip_entry_count_limit(monkeypatch):
    from app.core.data_loader import DataLoadError, load_from_bytes

    monkeypatch.setattr(settings, "MAX_XLSX_ZIP_ENTRIES", 5)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for index in range(20):
            archive.writestr(f"xl/worksheets/sheet{index}.xml", "<x/>")
    with pytest.raises(DataLoadError, match="too many entries"):
        load_from_bytes(buffer.getvalue(), "book.xlsx")


def test_xlsx_uncompressed_size_limit(monkeypatch):
    from app.core.data_loader import DataLoadError, load_from_bytes

    monkeypatch.setattr(settings, "MAX_XLSX_UNCOMPRESSED_BYTES", 1024)
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("xl/sharedStrings.xml", "A" * 100_000)
    assert len(buffer.getvalue()) < 10_000  # tiny compressed, huge inflated
    with pytest.raises(DataLoadError, match="uncompressed"):
        load_from_bytes(buffer.getvalue(), "book.xlsx")


def test_valid_xlsx_still_loads():
    from app.core.data_loader import load_from_bytes

    buffer = io.BytesIO()
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(
        buffer, index=False
    )
    frame = load_from_bytes(buffer.getvalue(), "book.xlsx")
    assert frame.shape == (2, 2)


def test_json_array_row_cap_before_materialization(monkeypatch):
    from app.core.data_loader import DataLoadError, load_from_bytes

    monkeypatch.setattr(settings, "MAX_JSON_ROWS", 5)
    payload = json.dumps([{"a": i} for i in range(50)]).encode()
    with pytest.raises(DataLoadError, match="too many rows"):
        load_from_bytes(payload, "data.json")
    ok = json.dumps([{"a": i} for i in range(3)]).encode()
    assert len(load_from_bytes(ok, "data.json")) == 3


def test_json_array_scan_across_chunk_boundaries(monkeypatch):
    from app.core import data_loader

    # Tiny read chunks split numbers/strings/literals mid-token; the
    # scanner must still count records correctly and load the data.
    monkeypatch.setattr(data_loader, "DOWNLOAD_CHUNK_SIZE", 4)
    payload = json.dumps(
        [{"a": 123456, "b": "hello world", "c": True},
         {"a": 7, "b": "x", "c": False}]
    ).encode()
    frame = data_loader.load_from_bytes(payload, "data.json")
    assert frame["a"].tolist() == [123456, 7]
    assert frame["b"].tolist() == ["hello world", "x"]


def test_jsonl_row_cap_and_valid_load(monkeypatch):
    from app.core.data_loader import DataLoadError, load_from_bytes

    monkeypatch.setattr(settings, "MAX_JSON_ROWS", 5)
    payload = b"\n".join(
        json.dumps({"a": i}).encode() for i in range(50)
    )
    with pytest.raises(DataLoadError, match="too many rows"):
        load_from_bytes(payload, "data.jsonl")
    ok = b"\n".join(json.dumps({"a": i}).encode() for i in range(3))
    assert len(load_from_bytes(ok, "data.jsonl")) == 3


def test_json_nonarray_size_cap(monkeypatch):
    from app.core.data_loader import DataLoadError, load_from_bytes

    monkeypatch.setattr(settings, "MAX_JSON_NONARRAY_BYTES", 1024)
    payload = json.dumps({"a": list(range(5000))}).encode()
    with pytest.raises(DataLoadError, match="too large"):
        load_from_bytes(payload, "data.json")
    small = json.dumps({"a": [1, 2]}).encode()
    assert len(load_from_bytes(small, "data.json")) == 2


# --- BE-6: backup safety ------------------------------------------------------

def test_pg_dump_password_not_in_argv(monkeypatch, tmp_path):
    from app.services import backup_service

    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        "postgresql+psycopg2://dbuser:s3cr3t-pw@dbhost:5433/automl",
    )
    captured = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["env"] = kwargs.get("env") or {}
        Path(argv[argv.index("--file") + 1]).write_bytes(b"dump")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(backup_service.subprocess, "run", fake_run)
    kind = backup_service._dump_database(tmp_path / "database.dump")
    assert kind == "pg_dump-custom"
    assert all("s3cr3t-pw" not in arg for arg in captured["argv"])
    assert captured["env"].get("PGPASSWORD") == "s3cr3t-pw"
    assert "dbhost" in captured["argv"]
    assert "dbuser" in captured["argv"]
    assert "automl" in captured["argv"]


def test_sqlite_backup_uses_online_backup(tmp_path, monkeypatch):
    from app.services import backup_service

    source = tmp_path / "app.db"
    conn = sqlite3.connect(source)
    conn.execute("CREATE TABLE t (v INTEGER)")
    conn.execute("INSERT INTO t VALUES (42)")
    conn.commit()
    # Keep a WAL-mode writer open: a plain file copy could miss rows,
    # the online backup API must produce a consistent snapshot.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("INSERT INTO t VALUES (43)")
    conn.commit()
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{source}")
    target = tmp_path / "database.dump"
    kind = backup_service._dump_database(target)
    conn.close()
    assert kind == "sqlite-file"
    restored = sqlite3.connect(target)
    assert restored.execute("SELECT v FROM t ORDER BY v").fetchall() == [
        (42,), (43,),
    ]
    restored.close()


def test_backup_single_flight_and_free_space(tmp_path, monkeypatch):
    from app.services.backup_service import create_backup

    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "f.txt").write_text("hello")
    monkeypatch.setattr(settings, "BACKUP_OFFSITE_DIR", "")
    destination = tmp_path / "backups"
    destination.mkdir()

    lock_handle = (destination / ".backup.lock").open("w")
    fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(RuntimeError, match="already in progress"):
            create_backup(
                backup_dir=destination, passphrase="pw",
                storage_dir=storage,
            )
    finally:
        lock_handle.close()

    from app.services import backup_service

    monkeypatch.setattr(
        backup_service.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=100, used=99, free=1),
    )
    with pytest.raises(RuntimeError, match="free space"):
        create_backup(
            backup_dir=destination, passphrase="pw", storage_dir=storage
        )


def test_backup_streaming_format_and_v1_compat(tmp_path, monkeypatch):
    from app.services.backup_service import (
        create_backup,
        decrypt_bytes,
        encrypt_bytes,
        verify_backup,
    )

    # Legacy v1 blobs remain decryptable.
    assert decrypt_bytes(encrypt_bytes(b"legacy", "pw"), "pw") == b"legacy"

    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "big.bin").write_bytes(b"z" * (3 * MB))
    # audit-high real db: empty/missing DB backups now fail loudly.
    _db = tmp_path / "app.db"
    _conn = sqlite3.connect(_db)
    _conn.execute("CREATE TABLE t (v INTEGER)")
    _conn.commit()
    _conn.close()
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{_db}")
    monkeypatch.setattr(settings, "BACKUP_OFFSITE_DIR", "")
    result = create_backup(
        backup_dir=tmp_path / "backups", passphrase="pw",
        storage_dir=storage,
    )
    archive = Path(result["path"])
    assert archive.read_bytes()[:18].startswith(b"MELYRON-BACKUP-v2")
    manifest = verify_backup(archive, "pw")
    assert "storage/big.bin" in manifest["files"]
    with pytest.raises(Exception):
        verify_backup(archive, "wrong")
