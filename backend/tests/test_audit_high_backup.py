"""INF-H1/H2/H3: restore path, backup temp location, consistency."""
from __future__ import annotations

import io
import json
import os
import sqlite3
import tarfile
from pathlib import Path

import pytest

from app.config.settings import settings


def _make_db(tmp_path, monkeypatch):
    db = tmp_path / "app.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (v INTEGER)")
    conn.execute("INSERT INTO t VALUES (42)")
    conn.commit()
    conn.close()
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{db}")
    monkeypatch.setattr(settings, "BACKUP_OFFSITE_DIR", "")
    return db


def _storage(tmp_path):
    storage = tmp_path / "storage"
    (storage / "sessions").mkdir(parents=True)
    (storage / "sessions" / "data.csv").write_bytes(b"a,b\n1,2\n")
    (storage / "model.bin").write_bytes(b"\x00\x01" * 5000)
    return storage


def test_backup_restore_roundtrip(tmp_path, monkeypatch):
    from app.services.backup_service import create_backup, restore_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    result = create_backup(
        backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
    )
    target = tmp_path / "restored"
    manifest = restore_backup(result["path"], "pw", target)
    assert manifest["database"] == "sqlite-file"
    assert manifest["alembic_head"]  # recorded for restore compatibility
    assert (target / "storage/sessions/data.csv").read_bytes() == b"a,b\n1,2\n"
    assert (target / "storage/model.bin").read_bytes() == b"\x00\x01" * 5000
    conn = sqlite3.connect(target / "database.dump")
    assert conn.execute("SELECT v FROM t").fetchall() == [(42,)]
    conn.close()
    # Refuses to restore over a non-empty target.
    with pytest.raises(RuntimeError, match="not empty"):
        restore_backup(result["path"], "pw", target)
    with pytest.raises(Exception):
        restore_backup(result["path"], "wrong", tmp_path / "r2")


def test_backup_temp_not_in_system_tmp(tmp_path, monkeypatch):
    """INF-H2: staging must live on the destination volume, not /tmp."""
    from app.services.backup_service import create_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    bogus_tmp = tmp_path / "no-such-tmp"
    monkeypatch.setenv("TMPDIR", str(bogus_tmp))
    result = create_backup(
        backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
    )
    assert Path(result["path"]).is_file()


def test_backup_consistent_under_live_mutation(tmp_path, monkeypatch):
    """INF-H3: live writes after the DB dump abort the backup loudly
    rather than archiving a DB/storage pair that never coexisted
    (hash equality would not prove temporal consistency)."""
    from app.services import backup_service

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    real_dump = backup_service._dump_database

    def mutating_dump(target):
        kind = real_dump(target)
        # Live writer changes + adds files after the dump.
        (storage / "sessions" / "data.csv").write_bytes(b"changed,content\n")
        (storage / "new-after-dump.txt").write_text("new")
        return kind

    monkeypatch.setattr(backup_service, "_dump_database", mutating_dump)
    with pytest.raises(RuntimeError, match="changed|tree changed"):
        backup_service.create_backup(
            backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
        )
    assert not list((tmp_path / "backups").glob("*.tar.enc"))


def test_backup_refuses_missing_storage_or_db(tmp_path, monkeypatch):
    from app.services.backup_service import create_backup

    _make_db(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="storage"):
        create_backup(
            backup_dir=tmp_path / "b1", passphrase="pw",
            storage_dir=tmp_path / "missing",
        )
    monkeypatch.setattr(
        settings, "DATABASE_URL", f"sqlite:///{tmp_path/'absent.db'}"
    )
    with pytest.raises(RuntimeError, match="database"):
        create_backup(
            backup_dir=tmp_path / "b2", passphrase="pw",
            storage_dir=_storage(tmp_path),
        )


def test_restore_rejects_path_traversal(tmp_path, monkeypatch):
    from app.services.backup_service import encrypt_bytes, restore_backup

    _make_db(tmp_path, monkeypatch)
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as tar:
        evil = b"evil"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(evil)
        tar.addfile(info, io.BytesIO(evil))
        manifest = json.dumps(
            {"database": "sqlite-file", "files": {"../escape.txt": "0" * 64}}
        ).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(manifest)
        tar.addfile(info, io.BytesIO(manifest))
    archive = tmp_path / "evil.tar.enc"
    archive.write_bytes(encrypt_bytes(payload.getvalue(), "pw"))
    with pytest.raises(ValueError, match="unsafe"):
        restore_backup(archive, "pw", tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_prune_keeps_at_least_two(tmp_path, monkeypatch):
    from app.services import backup_service

    monkeypatch.setattr(settings, "BACKUP_RETENTION_DAYS", 1)
    directory = tmp_path / "backups"
    directory.mkdir()
    old = 1_000_000_000
    for name in ("melyron-backup-20200101T000000Z.tar.enc",
                  "melyron-backup-20200102T000000Z.tar.enc",
                  "melyron-backup-20200103T000000Z.tar.enc"):
        path = directory / name
        path.write_bytes(b"x")
        os.utime(path, (old, old))
    backup_service._prune(directory)
    remaining = sorted(p.name for p in directory.glob("*.tar.enc"))
    assert len(remaining) == 2  # newest may be corrupt; keep a fallback


def _mutate_during_staging(monkeypatch, mutate):
    """Run ``mutate`` once, mid-copy, via the staging hash hook."""
    from app.services import backup_service

    real_sha256 = backup_service.hashlib.sha256
    fired = {"done": False}

    class HookedDigest:
        def __init__(self):
            self._digest = real_sha256()

        def update(self, data):
            if not fired["done"]:
                fired["done"] = True
                mutate()
            return self._digest.update(data)

        def hexdigest(self):
            return self._digest.hexdigest()

    def hooked_sha256(*args, **kwargs):
        return HookedDigest()

    monkeypatch.setattr(backup_service.hashlib, "sha256", hooked_sha256)


def test_backup_aborts_on_file_update_during_staging(tmp_path, monkeypatch):
    """INF-H3: in-place update mid-copy must fail loudly, never archive
    torn bytes whose hash merely matches the torn copy."""
    from app.services.backup_service import create_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    target = storage / "model.bin"

    def mutate():
        with target.open("r+b") as handle:
            handle.write(b"\xff" * 4096)

    _mutate_during_staging(monkeypatch, mutate)
    with pytest.raises(RuntimeError, match="changed during backup|tree changed"):
        create_backup(
            backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
        )
    assert not list((tmp_path / "backups").glob("*.tar.enc"))


def test_backup_aborts_on_file_delete_during_staging(tmp_path, monkeypatch):
    """INF-H3: deletion mid-staging aborts; no mismatched pair archived."""
    from app.services.backup_service import create_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)

    _mutate_during_staging(
        monkeypatch, lambda: (storage / "sessions" / "data.csv").unlink()
    )
    with pytest.raises(RuntimeError, match="vanished|tree changed"):
        create_backup(
            backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
        )
    assert not list((tmp_path / "backups").glob("*.tar.enc"))


def test_backup_aborts_on_file_add_during_staging(tmp_path, monkeypatch):
    """INF-H3: a file appearing mid-staging aborts rather than silently
    archiving a tree that never existed at one instant."""
    from app.services.backup_service import create_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)

    _mutate_during_staging(
        monkeypatch,
        lambda: (storage / "late.txt").write_text("late"),
    )
    with pytest.raises(RuntimeError, match="tree changed"):
        create_backup(
            backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
        )
    assert not list((tmp_path / "backups").glob("*.tar.enc"))


def _mutate_after_dump(monkeypatch, mutate):
    """Run ``mutate`` deterministically in the dump->inventory window:
    after the DB dump has fully succeeded, before storage inventory
    begins (INF-H3 edge case)."""
    from app.services import backup_service

    real_dump = backup_service._dump_database

    def dump_then_mutate(target):
        kind = real_dump(target)
        mutate()
        return kind

    monkeypatch.setattr(backup_service, "_dump_database", dump_then_mutate)


def test_backup_aborts_on_file_delete_between_dump_and_inventory(
    tmp_path, monkeypatch
):
    """INF-H3 edge: file referenced by the dump deleted after the dump
    but before inventory must not yield a 'successful' archive whose DB
    references a missing file."""
    from app.services.backup_service import create_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    _mutate_after_dump(
        monkeypatch, lambda: (storage / "sessions" / "data.csv").unlink()
    )
    with pytest.raises(RuntimeError, match="vanished|changed|tree changed"):
        create_backup(
            backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
        )
    assert not list((tmp_path / "backups").glob("*.tar.enc"))


def test_backup_aborts_on_file_update_between_dump_and_inventory(
    tmp_path, monkeypatch
):
    """INF-H3 edge: content updated in the dump->inventory window is
    newer than the DB snapshot; archiving it silently pairs mismatched
    versions, so the backup must fail loudly."""
    from app.services.backup_service import create_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    _mutate_after_dump(
        monkeypatch,
        lambda: (storage / "sessions" / "data.csv").write_bytes(
            b"newer,content,here\n"
        ),
    )
    with pytest.raises(RuntimeError, match="changed|tree changed"):
        create_backup(
            backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
        )
    assert not list((tmp_path / "backups").glob("*.tar.enc"))


def test_backup_aborts_on_file_add_between_dump_and_inventory(
    tmp_path, monkeypatch
):
    """INF-H3 edge: a file appearing in the dump->inventory window was
    not part of the tree at dump time; abort rather than archive a
    tree that never coexisted with the DB snapshot."""
    from app.services.backup_service import create_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    _mutate_after_dump(
        monkeypatch, lambda: (storage / "late.txt").write_text("late")
    )
    with pytest.raises(RuntimeError, match="tree changed"):
        create_backup(
            backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
        )
    assert not list((tmp_path / "backups").glob("*.tar.enc"))


def test_backup_aborts_on_mutation_during_inventory(tmp_path, monkeypatch):
    """INF-H3 edge: a single inventory walk is not atomic; deletion
    mid-walk must be caught by the double-inventory stability check."""
    from app.services import backup_service

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    real_inventory = backup_service._inventory
    calls = {"n": 0}

    def inventory_then_delete(path):
        result = real_inventory(path)
        calls["n"] += 1
        if calls["n"] == 1:
            (storage / "sessions" / "data.csv").unlink()
        return result

    monkeypatch.setattr(backup_service, "_inventory", inventory_then_delete)
    with pytest.raises(RuntimeError, match="changed during backup"):
        backup_service.create_backup(
            backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
        )
    assert not list((tmp_path / "backups").glob("*.tar.enc"))


def test_manifest_records_consistency_window(tmp_path, monkeypatch):
    from app.services.backup_service import create_backup, verify_backup

    _make_db(tmp_path, monkeypatch)
    storage = _storage(tmp_path)
    result = create_backup(
        backup_dir=tmp_path / "backups", passphrase="pw", storage_dir=storage
    )
    manifest = verify_backup(result["path"], "pw")
    assert manifest["storage_inventory_at"] <= manifest["dump_started_at"]
    assert manifest["dump_started_at"] <= manifest["dump_finished_at"]
    assert manifest["dump_finished_at"] <= manifest["storage_staged_started_at"]
    assert (
        manifest["storage_staged_started_at"]
        <= manifest["storage_staged_finished_at"]
    )
