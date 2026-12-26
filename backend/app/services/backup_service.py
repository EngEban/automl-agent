"""Scheduled, encrypted, off-site-capable backups (H-05).

One archive contains a consistent pair: a database dump
(``pg_dump`` custom format for PostgreSQL, file copy for SQLite)
plus a tar of the storage tree, with a SHA-256 manifest. The
archive is encrypted with a passphrase-derived Fernet key
(PBKDF2-HMAC-SHA256, random salt in the header) before it leaves
the process; ``BACKUP_OFFSITE_DIR`` (a mounted/object-synced
directory) receives a copy. Retention prunes old archives.

Secrets/keys are deliberately NOT in the archive: they belong in
a separate vault (see docs/operations/RUNBOOKS.md). Without the
vaulted keys a restored backup cannot decrypt credentials — that
is by design, and the runbook says so explicitly.

RPO = BACKUP_INTERVAL_HOURS (default 24h); RTO is measured by the
restore drill (backend/scripts/backup_restore_drill.py).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from app.config.settings import settings

logger = logging.getLogger(__name__)
_MAGIC = b"MELYRON-BACKUP-v1\n"
_PBKDF2_ITERATIONS = 600_000


def _fernet(passphrase: str, salt: bytes) -> Fernet:
    key = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=_PBKDF2_ITERATIONS,
    ).derive(passphrase.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(key))


def encrypt_bytes(data: bytes, passphrase: str) -> bytes:
    salt = os.urandom(16)
    return _MAGIC + salt + _fernet(passphrase, salt).encrypt(data)


def decrypt_bytes(blob: bytes, passphrase: str) -> bytes:
    if not blob.startswith(_MAGIC):
        raise ValueError("Not a Melyron backup archive.")
    salt = blob[len(_MAGIC):len(_MAGIC) + 16]
    return _fernet(passphrase, salt).decrypt(blob[len(_MAGIC) + 16:])


def _dump_database(target: Path) -> str:
    url = settings.DATABASE_URL
    if url.startswith("sqlite"):
        source = url.split("///", 1)[-1]
        if source and source != ":memory:" and Path(source).is_file():
            shutil.copy2(source, target)
            return "sqlite-file"
        target.write_bytes(b"")
        return "sqlite-empty"
    # PostgreSQL: pg_dump custom format (restore with pg_restore).
    env = dict(os.environ)
    result = subprocess.run(
        ["pg_dump", "--format=custom", "--file", str(target), url],
        capture_output=True, text=True, timeout=3600, env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"pg_dump failed (exit {result.returncode}): "
            f"{(result.stderr or '')[-500:]}"
        )
    return "pg_dump-custom"


def create_backup(
    *,
    backup_dir: str | Path | None = None,
    passphrase: str | None = None,
    storage_dir: str | Path | None = None,
) -> dict:
    """Create one encrypted backup archive; prune by retention."""
    destination = Path(backup_dir or settings.BACKUP_DIR)
    if not str(destination):
        raise RuntimeError("BACKUP_DIR is not configured.")
    secret = passphrase if passphrase is not None else settings.BACKUP_PASSPHRASE
    if not secret:
        raise RuntimeError(
            "BACKUP_PASSPHRASE is required; backups are never written "
            "unencrypted."
        )
    destination.mkdir(parents=True, exist_ok=True)
    storage = Path(storage_dir or settings.STORAGE_DIR)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_name = f"melyron-backup-{stamp}.tar.enc"
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="melyron-backup-") as tmp:
        tmp_path = Path(tmp)
        dump_path = tmp_path / "database.dump"
        dump_kind = _dump_database(dump_path)
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "database": dump_kind,
            "files": {},
        }
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            tar.add(dump_path, arcname="database.dump")
            manifest["files"]["database.dump"] = hashlib.sha256(
                dump_path.read_bytes()
            ).hexdigest()
            if storage.is_dir():
                for file_path in sorted(storage.rglob("*")):
                    if file_path.is_file() and not file_path.is_symlink():
                        arcname = "storage/" + str(
                            file_path.relative_to(storage)
                        )
                        tar.add(file_path, arcname=arcname)
                        manifest["files"][arcname] = hashlib.sha256(
                            file_path.read_bytes()
                        ).hexdigest()
            manifest_bytes = json.dumps(manifest, indent=2).encode()
            info = tarfile.TarInfo("manifest.json")
            info.size = len(manifest_bytes)
            tar.addfile(info, io.BytesIO(manifest_bytes))
        encrypted = encrypt_bytes(buffer.getvalue(), secret)
    archive_path = destination / archive_name
    temporary = destination / f".{archive_name}.tmp"
    temporary.write_bytes(encrypted)
    os.replace(temporary, archive_path)
    offsite = (settings.BACKUP_OFFSITE_DIR or "").strip()
    if offsite:
        offsite_path = Path(offsite)
        offsite_path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive_path, offsite_path / archive_name)
    pruned = _prune(destination)
    if offsite:
        _prune(Path(offsite))
    logger.info(
        "Backup written: %s (%d bytes, %.1fs, pruned %d)",
        archive_name, len(encrypted), time.monotonic() - started, pruned,
    )
    return {
        "archive": archive_name,
        "path": str(archive_path),
        "bytes": len(encrypted),
        "pruned": pruned,
    }


def _prune(directory: Path) -> int:
    cutoff = time.time() - settings.BACKUP_RETENTION_DAYS * 86400
    pruned = 0
    archives = sorted(directory.glob("melyron-backup-*.tar.enc"))
    for archive in archives[:-1]:  # always keep the newest
        if archive.stat().st_mtime < cutoff:
            archive.unlink(missing_ok=True)
            pruned += 1
    return pruned


def verify_backup(path: str | Path, passphrase: str) -> dict:
    """Decrypt + check manifest hashes; returns the manifest."""
    data = decrypt_bytes(Path(path).read_bytes(), passphrase)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tar:
        manifest = json.loads(tar.extractfile("manifest.json").read())
        for arcname, expected in manifest["files"].items():
            member = tar.extractfile(arcname)
            if member is None:
                raise ValueError(f"Backup is missing {arcname}")
            actual = hashlib.sha256(member.read()).hexdigest()
            if actual != expected:
                raise ValueError(f"Backup checksum mismatch for {arcname}")
    return manifest
