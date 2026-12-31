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
restore drill. INF-H1: ``restore_backup`` (CLI:
backend/scripts/backup_restore.py) is the official decrypt +
verify + extract path for v1 and v2 archives; ``verify_backup``
alone never writes files. INF-H2: all staging (dump, staged storage
copies, tar) lives in a temp directory on the destination volume,
never the system temp dir (compose tmpfs is capped). INF-H3: storage
is inventoried BEFORE the database dump, then staged against that
inventory — any file added, deleted, or modified anywhere in the
inventory->dump->staging window aborts the backup loudly instead of
archiving a DB snapshot paired with a storage tree that never
coexisted with it (hash equality alone never proves temporal
consistency). The tar is built from the staged copies, so manifest
hashes always describe the archived bytes. Residual: there is no
writer quiesce, so a backup under active writes may abort and must
be retried; see RUNBOOKS.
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
# Largest legitimate v2 chunk token: Fernet overhead (version +
# timestamp + IV + HMAC = 57 bytes) plus PKCS7-padded ciphertext for
# one chunk + its 8-byte sequence prefix, base64url-encoded. The
# decryptor rejects a declared token_length above this before
# allocating/reading, instead of trusting the header (audit Low:
# the previous 64 MiB ceiling allowed ~6x the real maximum).
_MAX_TOKEN_BYTES = 4 * (
    (57 + ((_CHUNK_BYTES + 8) // 16 + 1) * 16 + 2) // 3
)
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
        if token_length == 0 or token_length > _MAX_TOKEN_BYTES:
            raise ValueError("Corrupt Melyron backup archive (chunk size).")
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
    if remainder.startswith("/file:"):
        # Desktop URI form: sqlite:///file:/abs/path?uri=true
        path = unquote(remainder[len("/file:"):])
        return path or None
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
    # Forward every libpq-recognized URL parameter (audit Low: only
    # sslmode used to survive, so e.g. sslrootcert/connect_timeout/
    # options silently changed the connection pg_dump made versus
    # the application). Values travel via PG* environment variables,
    # never argv. Unrecognized parameters are named in a warning
    # (names only) instead of being dropped silently; driver-specific
    # options (psycopg prepare_threshold etc.) have no pg_dump
    # meaning and must not fail the backup.
    query = parse_qs(parsed.query)
    _libpq_env = {
        "sslmode": "PGSSLMODE",
        "sslcert": "PGSSLCERT",
        "sslkey": "PGSSLKEY",
        "sslrootcert": "PGSSLROOTCERT",
        "sslcrl": "PGSSLCRL",
        "sslcrldir": "PGSSLCRLDIR",
        "sslsni": "PGSSLSNI",
        "connect_timeout": "PGCONNECT_TIMEOUT",
        "application_name": "PGAPPNAME",
        "options": "PGOPTIONS",
        "channel_binding": "PGCHANNELBINDING",
        "gssencmode": "PGGSSENCMODE",
        "krbsrvname": "PGKRBSRVNAME",
        "target_session_attrs": "PGTARGETSESSIONATTRS",
        "load_balance_mode": "PGLOADBALANCEMODE",
        "service": "PGSERVICE",
        "passfile": "PGPASSFILE",
    }
    unforwarded = []
    for name, values in query.items():
        if name in {"host", "port", "user", "password", "dbname"}:
            continue  # handled as argv/PGPASSWORD below
        env_name = _libpq_env.get(name)
        if env_name is None:
            unforwarded.append(name)
        elif values and values[0]:
            env[env_name] = values[0]
    if unforwarded:
        logger.warning(
            "pg_dump: DATABASE_URL parameter(s) not forwarded "
            "(no libpq equivalent): %s",
            ", ".join(sorted(unforwarded)),
        )
    argv = ["pg_dump", "--format=custom", "--file", str(target)]
    # SQLAlchemy-style ?host=/socket/dir (or a query host override)
    # names the real endpoint when the URL authority is empty.
    host = query.get("host", [None])[0] or parsed.hostname
    if host:
        argv += ["--host", host]
    port = query.get("port", [None])[0] or parsed.port
    if port:
        argv += ["--port", str(port)]
    username = query.get("user", [None])[0] or (
        unquote(parsed.username) if parsed.username else None
    )
    if username:
        argv += ["--username", username]
    if not parsed.password and query.get("password", [None])[0]:
        env["PGPASSWORD"] = query["password"][0]
    database = query.get("dbname", [None])[0] or unquote(
        parsed.path.lstrip("/")
    )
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


_ENCRYPTED_EXPANSION = 1.4  # Fernet token + base64 overhead (INF-H2)


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _alembic_head() -> str:
    """Current migration head(s) for restore compatibility checks."""
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        backend_root = Path(__file__).resolve().parents[2]
        config = Config(str(backend_root / "alembic.ini"))
        config.set_main_option("script_location", str(backend_root / "alembic"))
        heads = ScriptDirectory.from_config(config).get_heads()
        return ",".join(heads) if heads else "unknown"
    except Exception:
        return "unknown"


def _inventory(storage: Path) -> dict[str, tuple[int, int, int]]:
    """(size, mtime_ns, inode) per storage file, keyed by arcname."""
    entries: dict[str, tuple[int, int, int]] = {}
    for file_path in sorted(storage.rglob("*")):
        if file_path.is_symlink() or not file_path.is_file():
            continue
        stat = file_path.stat()
        arcname = "storage/" + file_path.relative_to(storage).as_posix()
        entries[arcname] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    return entries


def _stage_storage(
    storage: Path,
    staging: Path,
    expected_inventory: dict[str, tuple[int, int, int]] | None = None,
) -> dict[str, str]:
    """Copy storage into staging, hashing the copied bytes (INF-H3).

    Hash equality only proves the archive matches the staged bytes;
    it says nothing about DB/storage temporal consistency. The
    caller inventories storage BEFORE the DB dump and passes that
    inventory here, so the comparison covers the whole window:
    a file deleted after the dump but before staging (which a
    staging-time inventory would never see, silently archiving a DB
    reference to a missing file), updated, or added at any point
    from inventory to end of staging aborts the backup loudly.
    Strict point-in-time consistency still requires quiescing
    writers; see RUNBOOKS.
    """
    before = expected_inventory if expected_inventory is not None else _inventory(storage)
    hashes: dict[str, str] = {}
    for arcname, expected_stat in before.items():
        relative = arcname.removeprefix("storage/")
        file_path = storage / relative
        staged = staging / relative
        staged.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        try:
            source = file_path.open("rb")
        except FileNotFoundError:
            raise RuntimeError(
                f"Storage file vanished during backup: {arcname}. "
                "Backup aborted rather than archiving an inconsistent pair."
            ) from None
        copied = 0
        with source, staged.open("wb") as sink:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                sink.write(chunk)
                copied += len(chunk)
        try:
            after_stat = file_path.stat()
        except FileNotFoundError:
            raise RuntimeError(
                f"Storage file vanished during backup: {arcname}. "
                "Backup aborted rather than archiving an inconsistent pair."
            ) from None
        observed = (after_stat.st_size, after_stat.st_mtime_ns, after_stat.st_ino)
        if observed != expected_stat or copied != expected_stat[0]:
            raise RuntimeError(
                f"Storage file changed during backup: {arcname}. "
                "Backup aborted rather than archiving an inconsistent pair."
            )
        hashes[arcname] = digest.hexdigest()
    if _inventory(storage) != before:
        raise RuntimeError(
            "Storage tree changed during backup (file added, removed, "
            "or modified while staging). Backup aborted rather than "
            "archiving an inconsistent pair."
        )
    return hashes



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
    storage = Path(storage_dir or settings.STORAGE_DIR)
    if not storage.is_dir():
        # INF-H3: a missing storage tree must fail loudly, never
        # produce a "successful" empty archive.
        raise RuntimeError(f"Backup storage directory does not exist: {storage}")
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_name = f"melyron-backup-{stamp}.tar.enc"
    started = time.monotonic()
    with _single_flight(destination):
        storage_bytes = sum(
            f.stat().st_size
            for f in storage.rglob("*")
            if f.is_file() and not f.is_symlink()
        )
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
        plain_estimate = storage_bytes + dump_estimate
        encrypted_estimate = int(plain_estimate * _ENCRYPTED_EXPANSION)
        # INF-H2: staging (dump + staged storage + tar) and the
        # encrypted archive all live on the destination volume.
        staging_estimate = storage_bytes + 2 * dump_estimate + plain_estimate
        _require_free_space(
            destination, staging_estimate + encrypted_estimate, "backup dir"
        )
        offsite = (settings.BACKUP_OFFSITE_DIR or "").strip()
        if offsite:
            Path(offsite).mkdir(parents=True, exist_ok=True)
            _require_free_space(Path(offsite), encrypted_estimate, "offsite dir")

        with tempfile.TemporaryDirectory(
            prefix=".melyron-backup-", dir=destination
        ) as tmp:
            tmp_path = Path(tmp)
            dump_path = tmp_path / "database.dump"
            # INF-H3: inventory BEFORE the dump. Staging compares
            # against this, so a referenced file deleted/updated (or
            # a file added) between dump completion and staging —
            # invisible to a staging-time inventory — aborts loudly.
            storage_inventory_at = datetime.now(timezone.utc).isoformat()
            # Double inventory: a single walk is not atomic, so a
            # file deleted/updated mid-walk could be absent/stale in
            # it while the dump still references it. Two identical
            # walks prove the tree was stable across the inventory.
            first_inventory = _inventory(storage)
            pre_dump_inventory = _inventory(storage)
            if pre_dump_inventory != first_inventory:
                raise RuntimeError(
                    "Storage tree changed during backup inventory. "
                    "Backup aborted rather than archiving an "
                    "inconsistent pair."
                )
            dump_started_at = datetime.now(timezone.utc).isoformat()
            dump_kind = _dump_database(dump_path)
            dump_finished_at = datetime.now(timezone.utc).isoformat()
            if dump_kind == "sqlite-empty" or dump_path.stat().st_size == 0:
                raise RuntimeError(
                    "Backup database dump is empty or the database file "
                    "is missing; refusing to write an empty backup."
                )
            staged_storage = tmp_path / "storage"
            staged_storage.mkdir()
            storage_staged_started_at = datetime.now(timezone.utc).isoformat()
            storage_hashes = _stage_storage(
                storage, staged_storage, pre_dump_inventory
            )
            storage_staged_finished_at = datetime.now(timezone.utc).isoformat()
            manifest = {
                "format_version": 2,
                "created_at": datetime.now(timezone.utc).isoformat(),
                # INF-H3: storage was inventoried before the dump and
                # staging verified the tree unchanged across this
                # whole recorded window; any mutation aborts.
                "storage_inventory_at": storage_inventory_at,
                "dump_started_at": dump_started_at,
                "dump_finished_at": dump_finished_at,
                "storage_staged_started_at": storage_staged_started_at,
                "storage_staged_finished_at": storage_staged_finished_at,
                "database": dump_kind,
                "alembic_head": _alembic_head(),
                "files": {"database.dump": _sha256_file(dump_path)},
                "sizes": {"database.dump": dump_path.stat().st_size},
            }
            manifest["files"].update(storage_hashes)
            for arcname in storage_hashes:
                manifest["sizes"][arcname] = (
                    staged_storage / arcname.removeprefix("storage/")
                ).stat().st_size
            tar_path = tmp_path / "backup.tar"
            with tar_path.open("wb") as tar_handle:
                with tarfile.open(fileobj=tar_handle, mode="w") as tar:
                    tar.add(dump_path, arcname="database.dump")
                    for arcname in sorted(storage_hashes):
                        tar.add(
                            staged_storage / arcname.removeprefix("storage/"),
                            arcname=arcname,
                        )
                    manifest_bytes = json.dumps(manifest, indent=2).encode()
                    info = tarfile.TarInfo("manifest.json")
                    info.size = len(manifest_bytes)
                    tar.addfile(info, io.BytesIO(manifest_bytes))
                tar_handle.flush()
                os.fsync(tar_handle.fileno())
            archive_path = destination / archive_name
            temporary = destination / f".{archive_name}.tmp"
            try:
                with tar_path.open("rb") as tar_handle, temporary.open(
                    "wb"
                ) as archive_handle:
                    _encrypt_stream(tar_handle, archive_handle, secret)
                    archive_handle.flush()
                    os.fsync(archive_handle.fileno())
                os.replace(temporary, archive_path)
                _fsync_dir(destination)
            finally:
                temporary.unlink(missing_ok=True)
        archive_bytes = archive_path.stat().st_size
        if offsite:
            # INF-H3: publish offsite via temp name + fsync + replace,
            # never write the final name directly (partial copies).
            offsite_dir = Path(offsite)
            offsite_tmp = offsite_dir / f".{archive_name}.tmp"
            try:
                shutil.copy2(archive_path, offsite_tmp)
                _fsync_file(offsite_tmp)
                os.replace(offsite_tmp, offsite_dir / archive_name)
                _fsync_dir(offsite_dir)
            finally:
                offsite_tmp.unlink(missing_ok=True)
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
    # INF-H3: always keep the two newest — the newest may be corrupt,
    # and pruning must not delete the last known-good fallback.
    for archive in archives[:-2]:
        if archive.stat().st_mtime < cutoff:
            archive.unlink(missing_ok=True)
            pruned += 1
    return pruned


def _read_manifest(tar: tarfile.TarFile) -> dict:
    member = tar.extractfile("manifest.json")
    if member is None:
        raise ValueError("Backup is missing manifest.json")
    manifest = json.loads(member.read())
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("Backup manifest has no file entries")
    return manifest


def _check_member_name(name: str) -> None:
    parts = Path(name).parts
    if (
        not name
        or name.startswith(("/", "\\"))
        or ".." in parts
        or ":" in parts[0]
    ):
        raise ValueError(f"Backup contains unsafe member name: {name!r}")


def verify_backup(path: str | Path, passphrase: str) -> dict:
    """Decrypt + check manifest hashes; returns the manifest."""
    with tempfile.TemporaryFile(mode="w+b") as decrypted:
        with Path(path).open("rb") as archive_handle:
            _decrypt_stream(archive_handle, decrypted, passphrase)
        decrypted.seek(0)
        with tarfile.open(fileobj=decrypted, mode="r") as tar:
            manifest = _read_manifest(tar)
            for arcname, expected in manifest["files"].items():
                _check_member_name(arcname)
                member = tar.extractfile(arcname)
                if member is None:
                    raise ValueError(f"Backup is missing {arcname}")
                digest = hashlib.sha256()
                while chunk := member.read(1024 * 1024):
                    digest.update(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Backup checksum mismatch for {arcname}")
    return manifest


def restore_backup(
    path: str | Path,
    passphrase: str,
    target_dir: str | Path,
) -> dict:
    """INF-H1: official restore — decrypt, verify hashes, extract.

    Extracts ``database.dump`` and ``storage/`` into ``target_dir``,
    which must not exist or must be empty (never restore over a live
    tree). Extraction goes to a staging directory first and is only
    moved into place after every manifest hash verifies, so a
    corrupt archive leaves no partial restore behind. For
    PostgreSQL archives the extracted dump is pg_dump custom format:
    load it with ``pg_restore`` (see RUNBOOKS). Returns the manifest.
    """
    target = Path(target_dir)
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(
            f"Restore target is not empty: {target}. "
            "Restore into an isolated empty directory."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".melyron-restore-", dir=target.parent
    ) as tmp:
        staging = Path(tmp) / "tree"
        staging.mkdir()
        decrypted_path = Path(tmp) / "backup.tar"
        with Path(path).open("rb") as archive_handle, decrypted_path.open(
            "wb"
        ) as decrypted:
            _decrypt_stream(archive_handle, decrypted, passphrase)
        with tarfile.open(decrypted_path, mode="r") as tar:
            manifest = _read_manifest(tar)
            members = {m.name: m for m in tar.getmembers()}
            for name, member in members.items():
                _check_member_name(name)
                if not (member.isfile() or member.isdir()):
                    raise ValueError(
                        f"Backup contains unsafe member type: {name!r}"
                    )
            expected = set(manifest["files"]) | {"manifest.json"}
            unexpected = set(members) - expected
            if unexpected:
                raise ValueError(
                    f"Backup contains unlisted members: {sorted(unexpected)}"
                )
            for arcname, expected_hash in manifest["files"].items():
                member = members.get(arcname)
                if member is None or not member.isfile():
                    raise ValueError(f"Backup is missing {arcname}")
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"Backup is missing {arcname}")
                destination = staging / arcname
                destination.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with destination.open("wb") as sink:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        sink.write(chunk)
                    sink.flush()
                    os.fsync(sink.fileno())
                if digest.hexdigest() != expected_hash:
                    raise ValueError(f"Backup checksum mismatch for {arcname}")
            manifest_member = tar.extractfile("manifest.json")
            if manifest_member is not None:
                (staging / "manifest.json").write_bytes(manifest_member.read())
        target.mkdir(parents=True, exist_ok=True)
        for child in staging.iterdir():
            os.replace(child, target / child.name)
        _fsync_dir(target)
    return manifest
