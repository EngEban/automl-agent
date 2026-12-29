"""Scheduled, encrypted, off-site-capable backups (H-05).

One archive contains a consistent pair: a database dump
(``pg_dump`` custom format for PostgreSQL, online-backup snapshot
for SQLite) plus a tar of the storage tree, with a SHA-256
manifest. The archive is encrypted with a passphrase-derived
Fernet key (PBKDF2-HMAC-SHA256, random salt in the header) before
it leaves the process; ``BACKUP_OFFSITE_DIR`` (a mounted/object-
synced directory) receives a copy. Retention prunes old archives.

Format v2 (BE-6) streams: the tar is written to a temp file and
encrypted in sequence-numbered Fernet chunks, so peak memory is
one chunk regardless of archive size. ``decrypt_bytes`` and
``verify_backup`` still read legacy v1 whole-blob archives, so
backups taken before this change remain restorable. Truncation or
reordering of v2 chunks is detected via the sequence numbers and
a mandatory empty final chunk.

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
import sqlite3
import subprocess
import tarfile
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from app.config.settings import settings

logger = logging.getLogger(__name__)
_MAGIC = b"MELYRON-BACKUP-v1\n"
_MAGIC_V2 = b"MELYRON-BACKUP-v2\n"
_PBKDF2_ITERATIONS = 600_000
_CHUNK_BYTES = 8 * 1024 * 1024
_FREE_SPACE_MARGIN = 16 * 1024 * 1024


def _fernet(passphrase: str, salt: bytes) -> Fernet:
    key = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=_PBKDF2_ITERATIONS,
    ).derive(passphrase.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(key))


def encrypt_bytes(data: bytes, passphrase: str) -> bytes:
    """Legacy v1 whole-blob encryption (kept for compatibility)."""
    salt = os.urandom(16)
    return _MAGIC + salt + _fernet(passphrase, salt).encrypt(data)


def _encrypt_stream(source, destination, passphrase: str) -> None:
    """Write a v2 archive: magic, salt, length-prefixed Fernet chunks.

    Each chunk's plaintext is an 8-byte sequence number followed by
    data; a final chunk with empty data terminates the archive, so
    truncation/reordering cannot produce a valid shorter archive.
    """
    salt = os.urandom(16)
    fernet = _fernet(passphrase, salt)
    destination.write(_MAGIC_V2 + salt)
    sequence = 0
    while True:
        chunk = source.read(_CHUNK_BYTES)
        token = fernet.encrypt(sequence.to_bytes(8, "big") + chunk)
        destination.write(len(token).to_bytes(8, "big") + token)
        sequence += 1
        if not chunk:
            break


def _decrypt_stream(source, destination, passphrase: str) -> None:
    magic = source.read(len(_MAGIC))
    if magic == _MAGIC:
        # Legacy v1: one whole-blob Fernet token (materializes, as
        # it always did; v2 archives never take this path).
        salt = source.read(16)
        destination.write(_fernet(passphrase, salt).decrypt(source.read()))
        return
    if magic != _MAGIC_V2:
        raise ValueError("Not a Melyron backup archive.")
    salt = source.read(16)
    if len(salt) != 16:
        raise ValueError("Truncated Melyron backup archive.")
    fernet = _fernet(passphrase, salt)
    sequence = 0
    while True:
        header = source.read(8)
        if len(header) != 8:
            raise ValueError("Truncated Melyron backup archive.")
        token_length = int.from_bytes(header, "big")
        token = source.read(token_length)
        if len(token) != token_length:
            raise ValueError("Truncated Melyron backup archive.")
        try:
            plaintext = fernet.decrypt(token)
        except InvalidToken:
            raise ValueError(
                "Backup decryption failed (wrong passphrase or "
                "corrupt archive)."
            ) from None
        if len(plaintext) < 8 or int.from_bytes(plaintext[:8], "big") != sequence:
            raise ValueError("Corrupt Melyron backup archive (chunk order).")
        sequence += 1
        data = plaintext[8:]
        if not data:
            break
        destination.write(data)
    if source.read(1):
        raise ValueError("Corrupt Melyron backup archive (trailing data).")


def decrypt_bytes(blob: bytes, passphrase: str) -> bytes:
    """Decrypt a v1 or v2 archive held in memory."""
    output = io.BytesIO()
    _decrypt_stream(io.BytesIO(blob), output, passphrase)
    return output.getvalue()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sqlite_path(url: str) -> str | None:
    """Filesystem path from a SQLAlchemy SQLite URL, None for memory."""
    remainder = url.split("://", 1)[-1].split("?", 1)[0]
    if remainder.startswith("//"):
        path = unquote(remainder[1:])  # sqlite:////abs/path
    elif remainder.startswith("/"):
        path = unquote(remainder[1:])  # sqlite:///relative/path
    else:
        path = unquote(remainder)
    if not path or path == ":memory:":
        return None
    return path


def _dump_database(target: Path) -> str:
    url = settings.DATABASE_URL
    scheme = url.split("://", 1)[0].split("+", 1)[0].lower()
    if scheme == "sqlite":
        source = _sqlite_path(url)
        if source and Path(source).is_file():
            # Online backup API (BE-6): a plain file copy can miss
            # WAL-resident rows or capture a torn page mid-write.
            source_conn = sqlite3.connect(
                f"file:{quote(source)}?mode=ro", uri=True
            )
            try:
                target_conn = sqlite3.connect(target)
                try:
                    source_conn.backup(target_conn)
                finally:
                    target_conn.close()
            finally:
                source_conn.close()
            return "sqlite-file"
        target.write_bytes(b"")
        return "sqlite-empty"
    if scheme not in {"postgres", "postgresql"}:
        raise RuntimeError(f"Unsupported DATABASE_URL scheme for backup: {scheme}")
    # PostgreSQL: pg_dump custom format (restore with pg_restore).
    # The password travels via PGPASSWORD, never argv (BE-6): argv is
    # world-readable in `ps` output on multi-user hosts.
    parsed = urlsplit(url)
    env = dict(os.environ)
    if parsed.password:
        env["PGPASSWORD"] = unquote(parsed.password)
    sslmode = parse_qs(parsed.query).get("sslmode", [None])[0]
    if sslmode:
        env["PGSSLMODE"] = sslmode
    argv = ["pg_dump", "--format=custom", "--file", str(target)]
    if parsed.hostname:
        argv += ["--host", parsed.hostname]
    if parsed.port:
        argv += ["--port", str(parsed.port)]
    if parsed.username:
        argv += ["--username", unquote(parsed.username)]
    database = unquote(parsed.path.lstrip("/"))
    if database:
        argv += ["--dbname", database]
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=3600, env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"pg_dump failed (exit {result.returncode}): "
            f"{(result.stderr or '')[-500:]}"
        )
    return "pg_dump-custom"


@contextmanager
def _single_flight(destination: Path):
    """Refuse overlapping backups into the same directory (BE-6).

    Beat is single-instance by design, but a manual run racing the
    scheduled one could interleave temp/archive writes; an advisory
    file lock makes the second caller fail fast instead.
    """
    lock_path = destination / ".backup.lock"
    handle = lock_path.open("a+")
    try:
        try:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # pragma: no cover - non-POSIX fallback
            pass
        except OSError:
            raise RuntimeError(
                "A backup is already in progress for this directory."
            ) from None
        yield
    finally:
        handle.close()


def _require_free_space(path: Path, needed: int, label: str) -> None:
    free = shutil.disk_usage(path).free
    if free < needed + _FREE_SPACE_MARGIN:
        raise RuntimeError(
            f"Insufficient free space for backup in {label}: "
            f"{free} bytes free, ~{needed + _FREE_SPACE_MARGIN} required."
        )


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
    with _single_flight(destination):
        storage_files: list[tuple[Path, str]] = []
        storage_bytes = 0
        if storage.is_dir():
            for file_path in sorted(storage.rglob("*")):
                if file_path.is_file() and not file_path.is_symlink():
                    arcname = "storage/" + str(file_path.relative_to(storage))
                    storage_files.append((file_path, arcname))
                    storage_bytes += file_path.stat().st_size
        # Dump-size estimate for the free-space precheck (BE-6):
        # exact for SQLite, last archive's size as a proxy for
        # pg_dump (whose output size is not knowable up front).
        scheme = settings.DATABASE_URL.split("://", 1)[0].split("+", 1)[0].lower()
        if scheme == "sqlite":
            sqlite_source = _sqlite_path(settings.DATABASE_URL)
            dump_estimate = (
                Path(sqlite_source).stat().st_size
                if sqlite_source and Path(sqlite_source).is_file()
                else 0
            )
        else:
            existing = sorted(destination.glob("melyron-backup-*.tar.enc"))
            dump_estimate = existing[-1].stat().st_size if existing else 0
        estimate = storage_bytes + dump_estimate
        # Temp holds dump + tar; destination holds the encrypted
        # archive. Check both before writing anything.
        _require_free_space(
            Path(tempfile.gettempdir()), estimate + dump_estimate, "temp dir"
        )
        _require_free_space(destination, estimate, "backup dir")
        offsite = (settings.BACKUP_OFFSITE_DIR or "").strip()
        if offsite:
            Path(offsite).mkdir(parents=True, exist_ok=True)
            _require_free_space(Path(offsite), estimate, "offsite dir")

        with tempfile.TemporaryDirectory(prefix="melyron-backup-") as tmp:
            tmp_path = Path(tmp)
            dump_path = tmp_path / "database.dump"
            dump_kind = _dump_database(dump_path)
            manifest = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "database": dump_kind,
                "files": {"database.dump": _sha256_file(dump_path)},
            }
            for file_path, arcname in storage_files:
                manifest["files"][arcname] = _sha256_file(file_path)
            tar_path = tmp_path / "backup.tar"
            with tar_path.open("wb") as tar_handle:
                with tarfile.open(fileobj=tar_handle, mode="w") as tar:
                    tar.add(dump_path, arcname="database.dump")
                    for file_path, arcname in storage_files:
                        tar.add(file_path, arcname=arcname)
                    manifest_bytes = json.dumps(manifest, indent=2).encode()
                    info = tarfile.TarInfo("manifest.json")
                    info.size = len(manifest_bytes)
                    tar.addfile(info, io.BytesIO(manifest_bytes))
            archive_path = destination / archive_name
            temporary = destination / f".{archive_name}.tmp"
            try:
                with tar_path.open("rb") as tar_handle, temporary.open(
                    "wb"
                ) as archive_handle:
                    _encrypt_stream(tar_handle, archive_handle, secret)
                os.replace(temporary, archive_path)
            finally:
                temporary.unlink(missing_ok=True)
        archive_bytes = archive_path.stat().st_size
        if offsite:
            shutil.copy2(archive_path, Path(offsite) / archive_name)
        pruned = _prune(destination)
        if offsite:
            _prune(Path(offsite))
    logger.info(
        "Backup written: %s (%d bytes, %.1fs, pruned %d)",
        archive_name, archive_bytes, time.monotonic() - started, pruned,
    )
    return {
        "archive": archive_name,
        "path": str(archive_path),
        "bytes": archive_bytes,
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
    with tempfile.TemporaryFile(mode="w+b") as decrypted:
        with Path(path).open("rb") as archive_handle:
            _decrypt_stream(archive_handle, decrypted, passphrase)
        decrypted.seek(0)
        with tarfile.open(fileobj=decrypted, mode="r") as tar:
            manifest_member = tar.extractfile("manifest.json")
            if manifest_member is None:
                raise ValueError("Backup is missing manifest.json")
            manifest = json.loads(manifest_member.read())
            for arcname, expected in manifest["files"].items():
                member = tar.extractfile(arcname)
                if member is None:
                    raise ValueError(f"Backup is missing {arcname}")
                digest = hashlib.sha256()
                while chunk := member.read(1024 * 1024):
                    digest.update(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Backup checksum mismatch for {arcname}")
    return manifest
