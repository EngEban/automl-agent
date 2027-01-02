"""Desktop sidecar entrypoint (PyInstaller target).

Subcommands:
  serve  --data-dir <dir> --port <n>   API + worker/beat supervision
  worker --data-dir <dir> --queues <csv> --concurrency <n> --pool <p>
  beat   --data-dir <dir>              Celery beat (maintenance clock)
  smoke-light-task --data-dir <dir>    real light-queue round trip
  smoke-desktop-token --data-dir <dir> local session token (smoke)
  self-check [--data-dir <dir>]        frozen-bundle completeness probe

Stdlib-only at module level on purpose: the desktop profile must be in
the environment *before* any app module imports Settings. The profile
derivation mirrors app.config.settings.desktop_profile_defaults (a
parity test keeps them in sync) because importing that module would
freeze web defaults into the Settings singleton first.

The profile is forced, not defaulted: a stray inherited environment
(a copied web .env exported in the shell that launched the app) must
never redirect the database, open registration, enable docs/metrics,
or substitute weaker secrets. Secrets are generated on first run into
<data-dir>/secrets.env (owner-only where the OS supports it), validated
on every run, and never baked into the installer or passed on a
command line.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import errno
import json
import multiprocessing
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

VERSION = "0.1.0"

SECRET_KEYS = (
    "SECRET_KEY",
    "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
    "NOTEBOOK_HANDOFF_ENCRYPTION_KEY",
    "ARTIFACT_SIGNING_KEY",
    "REFRESH_RESPONSE_ENCRYPTION_KEY",
)
_FERNET_KEYS = {
    "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
    "NOTEBOOK_HANDOFF_ENCRYPTION_KEY",
}
_LOCK_FILE_NAME = ".melyron.lock"
_MIGRATION_STATE_NAME = ".migration-state.json"


def _log_stderr(message: str) -> None:
    """Best-effort stderr log line; never raise into lifecycle code.

    The sidecar's stderr is a pipe owned by the Tauri shell. When the
    shell is force-killed that pipe breaks, so the parent watchdog's
    "parent is gone" print raises BrokenPipeError -- and if that
    exception escapes before ``os._exit(0)`` the watchdog thread dies
    and the sidecar (plus worker/beat, whose stderr is the same pipe)
    survives as an orphan holding the SQLite files. Logging must
    therefore be unable to veto process teardown.
    """
    try:
        print(message, file=sys.stderr, flush=True)
    except (BrokenPipeError, OSError, ValueError):
        pass


def _sqlite_url(prefix: str, path: Path) -> str:
    # SQLite URI filename form, percent-encoded: the plain form cannot
    # represent '?', '#', or '%' in a real app-data path, and
    # SQLAlchemy does not unquote escapes outside URI mode.
    # Mirrors settings._sqlite_url.
    return f"{prefix}:///file:{quote(Path(path).as_posix(), safe='/:')}?uri=true"


def desktop_env(data_dir: Path, port: int) -> dict[str, str]:
    """Mirror of settings.desktop_profile_defaults, as env strings,
    plus the env-only desktop decisions (pretrained download, torch
    cache, no bytecode/user-site writes into the install dir)."""
    data_dir = Path(data_dir).expanduser().resolve()
    return {
        "ENVIRONMENT": "desktop",
        "DEPLOYMENT_MODE": "auto",
        "STORAGE_BACKEND": "local",
        "API_HOST": "127.0.0.1",
        "API_PORT": str(port),
        "DATABASE_URL": _sqlite_url("sqlite", data_dir / "melyron.db"),
        "STORAGE_DIR": str(data_dir / "storage"),
        # Forced like STORAGE_DIR: settings only derives these from
        # STORAGE_DIR when unset, so an inherited UPLOAD_DIR etc.
        # would otherwise write user data outside the data dir.
        "UPLOAD_DIR": str(data_dir / "storage" / "uploads"),
        "REPORT_DIR": str(data_dir / "storage" / "reports"),
        "FIGURE_DIR": str(data_dir / "storage" / "figures"),
        "MODEL_DIR": str(data_dir / "storage" / "models"),
        "CELERY_BROKER_URL": _sqlite_url("sqla+sqlite", data_dir / "broker.db"),
        "CELERY_RESULT_BACKEND": _sqlite_url("db+sqlite", data_dir / "results.db"),
        "REDIS_STATE_URL": _sqlite_url("sqlite", data_dir / "state.db"),
        "APP_BASE_URL": f"http://127.0.0.1:{port}",
        "FRONTEND_URL": "http://tauri.localhost",
        "CORS_ORIGINS": (
            '["http://tauri.localhost","https://tauri.localhost",'
            f'"tauri://localhost","http://127.0.0.1:{port}"]'
        ),
        "REGISTRATION_MODE": "closed",
        "ALLOW_PUBLIC_REGISTRATION": "false",
        "REGISTRATION_INVITE_CODES": "[]",
        "REPORT_RENDER_MODE": "local",
        "ENABLE_API_DOCS": "false",
        "ENABLE_METRICS": "false",
        "GOOGLE_CLIENT_ID": "",
        "GOOGLE_CLIENT_SECRET": "",
        "GOOGLE_DRIVE_CLIENT_ID": "",
        "GOOGLE_DRIVE_CLIENT_SECRET": "",
        "RESEND_API_KEY": "",
        "BACKUP_DIR": "",
        "BACKUP_OFFSITE_DIR": "",
        "BACKUP_PASSPHRASE": "",
        "ALLOW_UNSIGNED_LEGACY_ARTIFACTS": "false",
        "AUTH_COOKIE_DOMAIN": "",
        "TRUSTED_PROXY_IPS": "",
        "TRUSTED_PROXY_HOPS": "0",
        "IMAGE_TRAIN_MAX_DATALOADER_WORKERS": "0",
        # Estimator parallelism spawns joblib/loky workers; in the
        # frozen sidecar that re-executes the binary (and oversubscribes
        # a CPU-only laptop already running API + workers). Single-job
        # estimators on desktop; freeze_support() in main() is the
        # other half of this guard.
        "ESTIMATOR_MAX_JOBS": "1",
        # Leave cores for WebView2/API: BLAS saturating every core
        # reads as UI lag during training on CPU-only laptops.
        "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or 4) - 2)),
        "MKL_NUM_THREADS": str(max(1, (os.cpu_count() or 4) - 2)),
        "OPENBLAS_NUM_THREADS": str(max(1, (os.cpu_count() or 4) - 2)),
        "TARGETLESS_MAX_ESTIMATOR_JOBS": "1",
        "AUTH_COOKIE_SAMESITE": "none",
        "AUTH_COOKIE_SECURE": "true",
        # Pretrained weights are not bundled (installer size); the run
        # config still requires the user to explicitly opt in and name
        # the exact weights, and that opt-in is the download consent.
        # Downloads land in the data dir (TORCH_HOME) so they persist
        # across upgrades and work offline after the first fetch.
        "MELYRON_PRETRAINED_DOWNLOAD": "allow",
        "TORCH_HOME": str(data_dir / "torch"),
        # Library caches must land in the data dir, never the install
        # dir (read-only for other users, wiped on upgrade) or a
        # profile dir that may not exist in a locked-down account:
        # matplotlib font cache, Hugging Face/tokenizer downloads.
        "MPLCONFIGDIR": str(data_dir / "matplotlib"),
        "HF_HOME": str(data_dir / "huggingface"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        # UTF-8 mode for worker/beat children too (the shell sets it
        # for serve, but a direct desktop_entry run must not fall
        # back to a Windows code page for paths/logs).
        "PYTHONUTF8": "1",
    }


def _fernet_key() -> str:
    return base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")


def _generate_secret(key: str) -> str:
    return _fernet_key() if key in _FERNET_KEYS else secrets.token_urlsafe(48)


def _validate_secret_values(values: dict[str, str], path: Path) -> None:
    """Every present secret must be well-formed; values never logged."""
    for key, value in values.items():
        if key not in SECRET_KEYS:
            continue
        valid = (
            len(value) >= 32
            and not any(char.isspace() for char in value)
            and not re.search(
                r"(change[_-]?me|placeholder|example|replace[_-]?me|todo)",
                value,
                re.IGNORECASE,
            )
        )
        if valid and key in _FERNET_KEYS:
            try:
                valid = len(base64.urlsafe_b64decode(value.encode("ascii"))) == 32
            except (binascii.Error, ValueError, UnicodeEncodeError):
                valid = False
        if not valid:
            raise RuntimeError(
                f"{key} in {path} is missing or malformed. Refusing to "
                "start with a weak or corrupt desktop secret; restore "
                "secrets.env from backup, or remove the malformed line "
                "to regenerate it (regenerating an encryption key makes "
                "previously stored credentials unreadable)."
            )
    present = [values[key] for key in SECRET_KEYS if key in values]
    if len(set(present)) != len(present):
        raise RuntimeError(
            f"Desktop secrets in {path} must differ per purpose; "
            "refusing to start with a reused secret value."
        )


def _atomic_write_text(path: Path, text: str, *, owner_only: bool = False) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    if owner_only:
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass  # Windows ACLs: the app-data dir is already per-user.
    # Windows: antivirus/indexer or a just-exited reader can hold the
    # destination briefly, making replace fail with PermissionError.
    # Retry with backoff instead of failing startup over a transient
    # lock; any other error (or a persistent lock) still raises.
    delay = 0.05
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(delay)
            delay *= 2


def ensure_secrets(data_dir: Path) -> dict[str, str]:
    """Load <data-dir>/secrets.env, generating/completing it as needed.

    A partial file (crash during first-run generation, a line removed
    by hand) is completed in place, preserving every existing value;
    a malformed existing value fails loudly instead of being silently
    replaced over encrypted data.
    """
    path = Path(data_dir) / "secrets.env"
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                if key.strip() in SECRET_KEYS:
                    values[key.strip()] = value.strip()
    _validate_secret_values(values, path)
    missing = [key for key in SECRET_KEYS if key not in values]
    if not missing:
        return values
    for key in missing:
        values[key] = _generate_secret(key)
    _validate_secret_values(values, path)
    _atomic_write_text(
        path,
        "# Generated on first desktop run. Keep private; losing the\n"
        "# encryption keys makes stored provider credentials unreadable.\n"
        + "\n".join(f"{key}={values[key]}" for key in SECRET_KEYS)
        + "\n",
        owner_only=True,
    )
    return values


_LAUNCH_SECRET_ENV = "MELYRON_DESKTOP_LAUNCH_SECRET"
_INSTANCE_ID_ENV = "MELYRON_DESKTOP_INSTANCE_ID"
_LAUNCH_VALUE_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def ensure_launch_credentials() -> None:
    """Per-launch secret + instance id for this process tree.

    The Tauri shell generates both for every app launch and passes
    them through the sidecar environment; valid shell values are
    preserved verbatim (worker/beat children inherit serve's, and
    the webview was injected with the same secret). When the
    sidecar is run without the shell (manual serve, worker/beat or
    smoke CLIs), ephemeral values are generated here instead: the
    profile still boots and health still carries an identity, but
    nobody else knows the secret, so desktop-session stays closed
    rather than falling back to forgeable loopback headers.
    Malformed inherited values are replaced, never trusted.
    Values are never logged or written to disk.
    """
    secret = os.environ.get(_LAUNCH_SECRET_ENV, "").strip()
    if len(secret) < 32 or not _LAUNCH_VALUE_RE.match(secret):
        os.environ[_LAUNCH_SECRET_ENV] = secrets.token_hex(32)
    instance = os.environ.get(_INSTANCE_ID_ENV, "").strip()
    if len(instance) < 16 or not _LAUNCH_VALUE_RE.match(instance):
        os.environ[_INSTANCE_ID_ENV] = secrets.token_hex(16)


def apply_desktop_env(data_dir: Path, port: int) -> Path:
    """Force the desktop profile + stored secrets into the environment.

    Forced, not setdefault: inherited values must not weaken or
    redirect the sidecar. Returns the resolved data directory.
    """
    if not 1 <= int(port) <= 65_535:
        raise RuntimeError(f"Invalid desktop port: {port}")
    data_dir = Path(data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    for sub in (
        "storage",
        "storage/uploads",
        "storage/reports",
        "storage/figures",
        "storage/models",
        "logs",
        "backups",
        "torch",
    ):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    for key, value in desktop_env(data_dir, port).items():
        os.environ[key] = value
    for key, value in ensure_secrets(data_dir).items():
        os.environ[key] = value
    ensure_launch_credentials()
    return data_dir


class DataDirLock:
    """Exclusive single-instance lock on the data directory.

    Held by the serve process for its whole lifetime: two sidecars on
    one data dir would race migrations, the SQLite broker, and beat.
    Worker/beat children do not take it (they are serve's children).
    The OS releases the lock when the holder dies, however it dies,
    so a crashed install never needs stale-lock cleanup.
    """

    def __init__(self, data_dir: Path) -> None:
        self._path = Path(data_dir) / _LOCK_FILE_NAME
        self._handle = None

    def acquire(self) -> "DataDirLock":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self._path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError(
                "Another Melyron desktop backend is already using "
                f"{self._path.parent}. Close the other instance first."
            ) from exc
        self._handle = handle
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(f"{os.getpid()}\n".encode("ascii"))
            handle.flush()
        except OSError:
            pass  # pid stamp is diagnostic only
        return self

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            handle.close()

    def __enter__(self) -> "DataDirLock":
        return self.acquire()

    def __exit__(self, *_exc) -> None:
        self.release()


def _backend_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent


def _database_state(db_path: Path) -> tuple[set[str], list[str]]:
    """(tables, alembic revisions) of the desktop DB, empty if absent."""
    if not db_path.exists() or db_path.stat().st_size == 0:
        return set(), []
    import sqlite3

    try:
        conn = sqlite3.connect(db_path, timeout=30.0)
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            revisions: list[str] = []
            if "alembic_version" in tables:
                revisions = [
                    str(row[0])
                    for row in conn.execute(
                        "SELECT version_num FROM alembic_version"
                    )
                ]
            return tables, revisions
        finally:
            conn.close()
    except Exception as exc:
        raise RuntimeError(
            f"Desktop database {db_path} cannot be read ({type(exc).__name__}); "
            "refusing to start over it. Restore it from a backup."
        ) from exc


def _is_fresh_database(db_path: Path) -> bool:
    tables, revisions = _database_state(db_path)
    return not revisions and not (tables - {"alembic_version"})


def _alembic_config(db_path: Path):
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(_backend_root() / "alembic"))
    # Explicit target: migrations must hit the data-dir file even if
    # the Settings singleton was imported under another profile.
    # '%%' escapes configparser interpolation of percent-encoded paths.
    cfg.set_main_option(
        "sqlalchemy.url", _sqlite_url("sqlite", db_path).replace("%", "%%")
    )
    return cfg


def _migration_state_path(data_dir: Path) -> Path:
    return Path(data_dir) / _MIGRATION_STATE_NAME


def _read_migration_state(data_dir: Path) -> dict | None:
    path = _migration_state_path(data_dir)
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Migration state {path} is unreadable; refusing to guess "
            "whether a migration was interrupted."
        ) from exc
    return state if isinstance(state, dict) else None


def _write_migration_state(data_dir: Path, state: dict) -> None:
    _atomic_write_text(
        _migration_state_path(data_dir), json.dumps(state, indent=2) + "\n"
    )


def _clear_migration_state(data_dir: Path) -> None:
    _migration_state_path(data_dir).unlink(missing_ok=True)


def _remove_sqlite_sidecars(db_path: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)


def _backup_database(data_dir: Path, db_path: Path) -> Path:
    """Consistent pre-migration backup via the SQLite backup API.

    The WAL is checkpointed first and the destination is left in
    rollback-journal mode, so the backup is one self-contained file
    with no sidecars to lose.
    """
    import sqlite3

    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = (
        Path(data_dir)
        / "backups"
        / f"melyron-{stamp}-{os.getpid()}-{secrets.token_hex(3)}.db"
    )
    backup.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(db_path, timeout=30.0)
    try:
        with contextlib.suppress(sqlite3.Error):
            source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        dest = sqlite3.connect(backup, timeout=30.0)
        try:
            source.backup(dest)
            dest.execute("PRAGMA journal_mode=DELETE")
            dest.commit()
        finally:
            dest.close()
    finally:
        source.close()
    _remove_sqlite_sidecars(backup)
    return backup


def _prune_backups(data_dir: Path, keep: int = 5) -> None:
    backups = sorted((Path(data_dir) / "backups").glob("melyron-*.db"))
    for old in backups[:-keep] if len(backups) > keep else []:
        old.unlink(missing_ok=True)
        _remove_sqlite_sidecars(old)


def _restore_database_backup(backup: Path, db_path: Path) -> None:
    """Replace the DB with a backup, WAL sidecars included in the swap.

    Copying only the main file (the old behaviour) left the failed
    migration's -wal/-shm beside the restored file, and SQLite would
    replay those pages over the restore on next open.
    """
    import sqlite3

    _remove_sqlite_sidecars(db_path)
    tmp = db_path.with_name(f".{db_path.name}.{os.getpid()}.restore")
    shutil.copy2(backup, tmp)
    tmp.replace(db_path)
    _remove_sqlite_sidecars(db_path)
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        result = conn.execute("PRAGMA integrity_check").fetchone()
    finally:
        conn.close()
    if not result or result[0] != "ok":
        raise RuntimeError(
            f"Restored database {db_path} failed its integrity check."
        )


def run_migrations(data_dir: Path) -> None:
    """Fresh DB: create_all + stamp head. Existing DB: backup + upgrade.

    Historical migrations target PostgreSQL DDL (ALTER COLUMN,
    constraint alters) that SQLite cannot execute, and rewriting
    applied migration history is forbidden. A fresh desktop database
    therefore gets the current schema directly and is stamped at head;
    upgrades from a previous desktop version run only the migrations
    newer than its stamp, which must be authored SQLite-safe (batch
    mode).

    Resumable: a state file records an in-progress fresh init or
    upgrade (with its original pre-migration backup). A crash or kill
    mid-migration resumes on next start instead of treating a partial
    schema as a legacy database, and a failed upgrade restores the
    original backup (WAL sidecars removed) and exits non-zero: the
    app must never start against a half-migrated database. A database
    already at head skips both backup and upgrade.
    """
    data_dir = Path(data_dir).expanduser().resolve()
    db_path = data_dir / "melyron.db"
    os.environ.setdefault("DATABASE_URL", _sqlite_url("sqlite", db_path))
    state = _read_migration_state(data_dir)
    tables, revisions = _database_state(db_path)
    cfg = _alembic_config(db_path)
    from alembic.script import ScriptDirectory

    script = ScriptDirectory.from_config(cfg)
    heads = set(script.get_heads())
    if revisions and set(revisions) == heads:
        _clear_migration_state(data_dir)
        return
    known = {rev.revision for rev in script.walk_revisions()}
    unknown = [rev for rev in revisions if rev not in known]
    if unknown:
        raise SystemExit(
            "Desktop database was created by a newer Melyron version "
            f"(unknown migration {unknown[0]}); upgrade the app instead "
            "of starting this version against it."
        )

    fresh = not revisions and not (tables - {"alembic_version"})
    interrupted_fresh = (
        not revisions and state is not None and state.get("phase") == "fresh"
    )
    if fresh or interrupted_fresh:
        if state is None:
            _write_migration_state(
                data_dir, {"phase": "fresh", "target": sorted(heads)}
            )
        try:
            from alembic import command
            from sqlalchemy import create_engine

            from app.db import models as _models  # noqa: F401
            from app.db.base import Base

            engine = create_engine(_sqlite_url("sqlite", db_path))
            try:
                # checkfirst create_all is idempotent, so resuming a
                # partial fresh init simply completes the schema.
                Base.metadata.create_all(engine)
            finally:
                engine.dispose()
            command.stamp(cfg, "head")
        except Exception as exc:
            # Keep the state file: next start resumes the fresh init
            # instead of running historical migrations over it.
            print(
                f"Desktop database initialisation failed ({exc}); "
                "it will resume on next start.",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        _clear_migration_state(data_dir)
        return

    backup: Path | None = None
    if state is not None and state.get("phase") == "upgrade":
        recorded = state.get("backup")
        if isinstance(recorded, str) and Path(recorded).exists():
            # Resume against the original pre-migration backup, not a
            # fresh backup of the half-migrated intermediate state.
            backup = Path(recorded)
    if backup is None:
        backup = _backup_database(data_dir, db_path)
        _write_migration_state(
            data_dir,
            {
                "phase": "upgrade",
                "backup": str(backup),
                "from": revisions,
                "target": sorted(heads),
            },
        )
    try:
        from alembic import command

        command.upgrade(cfg, "head")
    except Exception as exc:
        try:
            _restore_database_backup(backup, db_path)
        except Exception as restore_exc:
            print(
                f"Migration failed ({exc}) and restoring {backup} "
                f"also failed ({restore_exc}); database left untouched "
                "for manual recovery.",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        _clear_migration_state(data_dir)
        print(
            f"Migration failed ({exc}); database restored from {backup}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    _clear_migration_state(data_dir)
    _prune_backups(data_dir)


def _child_command(*args: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *args]
    return [sys.executable, str(Path(__file__).resolve()), *args]


def _child_creation_flags(platform_name: str | None = None) -> int:
    """CREATE_NO_WINDOW on Windows: worker/beat children of the GUI
    sidecar must never flash (or own) a console window."""
    if (platform_name or os.name) == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


@dataclass(frozen=True)
class ChildSpec:
    name: str
    args: tuple[str, ...]
    extra_env: dict[str, str] = field(default_factory=dict)
    # Diagnostic identity copied into supervisor.log. These fields are
    # deliberately explicit instead of parsed back out of argv/env so
    # the health log proves the intended queue/profile configuration
    # without ever logging environment values or secrets.
    role: str | None = None
    queues: tuple[str, ...] = ()
    profile: str | None = None
    pool: str | None = None
    concurrency: int | None = None
    schedule: str | None = None


@dataclass
class _ChildState:
    spec: ChildSpec
    process: object | None = None
    restarts: int = 0
    started_at: float = 0.0
    next_restart_at: float = 0.0
    # Crash-cap circuit breaker: set when consecutive unstable
    # failures hit the cap; cleared by the half-open retry after the
    # cooldown (or by a stable run, which resets `restarts` first).
    gave_up: bool = False
    last_returncode: int | None = None
    last_pid: int | None = None
    ever_failed: bool = False
    # Distinguishes "not spawned yet" (API-first startup delay) from
    # "spawned, died, waiting out a restart backoff" in health():
    # the former is normal startup, the latter is degradation the
    # UI may need to surface.
    ever_started: bool = False


# Health log rotation ceiling, mirroring the shell's shell.log policy
# (one .1 generation). Events are a few per restart, so this is
# months of history even for a crash-looping child.
_HEALTH_LOG_MAX_BYTES = 1_000_000


class ChildSupervisor:
    """Spawn worker/beat children and restart them if they die.

    A crashed worker otherwise leaves the API up but every run queued
    forever until the user restarts the app. Restarts back off
    exponentially (capped) so a child that cannot start at all does
    not spin; a child that ran stably resets its backoff.

    Crash cap: after ``max_restarts`` consecutive unstable failures
    (spawn errors or exits before ``stable_seconds``) the child is
    given up on for ``give_up_cooldown_seconds`` instead of
    crash-looping forever — burning CPU, churning the SQLite broker,
    and flooding the log on a machine whose user cannot see stderr.
    After the cooldown one half-open retry is allowed (the cause may
    have been transient: disk freed, antivirus finished scanning the
    frozen binary); if it fails unstably again the cap re-engages.

    Health log: every lifecycle event is appended as one JSON line
    to ``health_log_path`` (``<data-dir>/logs/supervisor.log`` in
    serve) in addition to stderr, because the packaged GUI has no
    console and shell.log alone cannot answer "is the worker up, how
    often has it crashed, has the supervisor given up?". Logging is
    best-effort: a log failure never breaks supervision.
    """

    def __init__(
        self,
        specs: list[ChildSpec],
        *,
        spawn_fn=None,
        clock=time.monotonic,
        max_backoff_seconds: float = 30.0,
        stable_seconds: float = 60.0,
        max_restarts: int = 8,
        give_up_cooldown_seconds: float = 300.0,
        health_log_path: Path | None = None,
    ) -> None:
        self._states = [_ChildState(spec=spec) for spec in specs]
        self._spawn_fn = spawn_fn or self._default_spawn
        self._clock = clock
        self._max_backoff = max_backoff_seconds
        self._stable_seconds = stable_seconds
        self._max_restarts = max(1, int(max_restarts))
        self._give_up_cooldown = max(0.0, float(give_up_cooldown_seconds))
        self._health_log_path = (
            Path(health_log_path) if health_log_path is not None else None
        )
        self._health_log_lock = threading.Lock()
        self._stopping = threading.Event()
        # health() is read from the API thread (worker visibility in
        # /health) while the monitor thread mutates child state; the
        # lock keeps one snapshot internally consistent. Reentrant
        # because poll_once/start_all hold it across helpers that
        # also touch state.
        self._state_lock = threading.RLock()

    @staticmethod
    def _default_spawn(spec: ChildSpec):
        env = {**os.environ, **spec.extra_env}
        kwargs: dict = {"env": env, "stdin": subprocess.DEVNULL}
        flags = _child_creation_flags()
        if flags:
            kwargs["creationflags"] = flags
        return subprocess.Popen(_child_command(*spec.args), **kwargs)

    def _health_log(self, event: str, state: _ChildState, **fields) -> None:
        """Append one JSON health event; never raise into supervision."""
        if self._health_log_path is None:
            return
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "event": event,
            "child": state.spec.name,
            "role": state.spec.role or state.spec.name,
            "queues": list(state.spec.queues),
            "profile": state.spec.profile,
            "pool": state.spec.pool,
            "concurrency": state.spec.concurrency,
            "schedule": state.spec.schedule,
            "restarts": state.restarts,
            "restart_count": state.restarts,
            "gave_up": state.gave_up,
            "recovered": False,
            **fields,
        }
        if "reason" in record and "failure_reason" not in record:
            record["failure_reason"] = record["reason"]
        try:
            with self._health_log_lock:
                path = self._health_log_path
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if path.stat().st_size >= _HEALTH_LOG_MAX_BYTES:
                        rotated = path.with_name(path.name + ".1")
                        rotated.unlink(missing_ok=True)
                        path.replace(rotated)
                except OSError:
                    pass  # missing file or a transient Windows lock
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
        except OSError:
            pass  # health logging must not kill the supervisor

    def health(self, now: float | None = None) -> dict[str, dict]:
        """Per-child snapshot: state/running/pid/restarts/gave-up.

        ``state`` is the UI-facing lifecycle: ``starting`` (not yet
        spawned; the API-first startup delay), ``running``,
        ``restarting`` (died or failed to spawn, backoff pending),
        ``gave_up`` (crash cap hit, cooldown pending) or
        ``stopped`` (supervisor shutting down).
        ``retry_in_seconds`` is relative because ``next_restart_at``
        is a monotonic timestamp that means nothing outside this
        process; it is kept for the existing tests/log consumers.
        """
        now = self._clock() if now is None else now
        snapshot: dict[str, dict] = {}
        with self._state_lock:
            for state in self._states:
                process = state.process
                running = process is not None and process.poll() is None
                if self._stopping.is_set():
                    lifecycle = "stopped"
                elif running:
                    lifecycle = "running"
                elif state.gave_up:
                    lifecycle = "gave_up"
                elif not state.ever_started and not state.ever_failed:
                    lifecycle = "starting"
                else:
                    lifecycle = "restarting"
                snapshot[state.spec.name] = {
                    "state": lifecycle,
                    "running": running,
                    "pid": getattr(process, "pid", None),
                    "restarts": state.restarts,
                    "gave_up": state.gave_up,
                    "last_returncode": state.last_returncode,
                    "next_restart_at": (
                        state.next_restart_at if process is None else None
                    ),
                    "retry_in_seconds": (
                        max(0.0, state.next_restart_at - now)
                        if process is None
                        and lifecycle in ("restarting", "gave_up")
                        else None
                    ),
                }
        return snapshot

    def _spawn(self, state: _ChildState, now: float) -> None:
        state.process = self._spawn_fn(state.spec)
        state.ever_started = True
        state.started_at = now
        state.last_pid = getattr(state.process, "pid", None)
        self._health_log(
            "started",
            state,
            pid=state.last_pid,
            recovered=state.ever_failed,
        )

    def _schedule_retry(
        self, state: _ChildState, now: float, *, reason: str, **fields
    ) -> float:
        """Count one unstable failure; return the delay until retry.

        Past the crash cap the delay is the give-up cooldown and the
        child is marked gave_up; the retry after it is half-open
        (``restarts`` resets in poll_once when it fires).
        """
        state.ever_failed = True
        state.restarts += 1
        if state.restarts > self._max_restarts:
            state.gave_up = True
            delay = self._give_up_cooldown
            state.next_restart_at = now + delay
            _log_stderr(
                f"Desktop {state.spec.name} child failed "
                f"{state.restarts} times in a row ({reason}); giving up "
                f"for {delay:.0f}s before one retry. Queued work waits; "
                "see logs/supervisor.log.",
            )
            self._health_log(
                "gave_up", state, reason=reason,
                retry_in_seconds=delay, **fields,
            )
            return delay
        delay = min(2.0 ** (state.restarts - 1), self._max_backoff)
        state.next_restart_at = now + delay
        self._health_log(
            "restart_scheduled", state, reason=reason,
            retry_in_seconds=delay, **fields,
        )
        return delay

    def start_all(self) -> None:
        with self._state_lock:
            self._start_all_locked()

    def _start_all_locked(self) -> None:
        now = self._clock()
        for state in self._states:
            try:
                self._spawn(state, now)
            except OSError as exc:
                # API still serves; monitor retries the child.
                self._health_log(
                    "spawn_failed", state, reason=f"spawn_failed: {exc}"
                )
                delay = self._schedule_retry(
                    state, now, reason=f"spawn_failed: {exc}"
                )
                if not state.gave_up:
                    _log_stderr(
                        f"Desktop {state.spec.name} child failed to start "
                        f"({exc}); retrying in {delay:.0f}s",
                    )

    def poll_once(self, now: float | None = None) -> None:
        with self._state_lock:
            self._poll_once_locked(now)

    def _poll_once_locked(self, now: float | None = None) -> None:
        if self._stopping.is_set():
            return
        now = self._clock() if now is None else now
        for state in self._states:
            if state.process is None:
                if now >= state.next_restart_at:
                    if state.gave_up:
                        # Half-open retry after the cooldown: a fresh
                        # failure budget, so one transient cause does
                        # not disable the child for the app's lifetime.
                        state.gave_up = False
                        state.restarts = 0
                        self._health_log("retry_after_cooldown", state)
                    _log_stderr(
                        f"Restarting desktop {state.spec.name} child "
                        f"(attempt {state.restarts})",
                    )
                    try:
                        self._spawn(state, now)
                    except OSError as exc:
                        self._health_log(
                            "spawn_failed",
                            state,
                            reason=f"spawn_failed: {exc}",
                        )
                        delay = self._schedule_retry(
                            state, now, reason=f"spawn_failed: {exc}"
                        )
                        if not state.gave_up:
                            _log_stderr(
                                f"Desktop {state.spec.name} child failed to "
                                f"start ({exc}); retrying in {delay:.0f}s",
                            )
                continue
            returncode = state.process.poll()
            if returncode is None:
                continue
            uptime = now - state.started_at
            state.last_returncode = returncode
            state.last_pid = getattr(state.process, "pid", state.last_pid)
            state.process = None
            self._health_log(
                "exited",
                state,
                pid=state.last_pid,
                reason="exited",
                returncode=returncode,
                uptime_seconds=round(uptime, 3),
            )
            if uptime >= self._stable_seconds:
                state.restarts = 0
            delay = self._schedule_retry(
                state, now, reason="exited",
                returncode=returncode, uptime_seconds=round(uptime, 3),
            )
            if not state.gave_up:
                _log_stderr(
                    f"Desktop {state.spec.name} child exited "
                    f"(code {returncode}); restarting in {delay:.0f}s",
                )

    def monitor(self, stop_event: threading.Event, interval: float = 0.5) -> None:
        while not stop_event.wait(interval):
            try:
                self.poll_once()
            except Exception as exc:  # a spawn failure must not kill the API
                _log_stderr(
                    f"Desktop child supervision error ({type(exc).__name__}: {exc})",
                )

    def stop(self, timeout: float = 10.0) -> None:
        self._stopping.set()
        # Snapshot under the lock, wait outside it: health() readers
        # must not block behind a 10s child teardown.
        with self._state_lock:
            processes = [
                state.process
                for state in self._states
                if state.process is not None
            ]
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(Exception):
                    process.wait(timeout=timeout)
        with self._state_lock:
            for state in self._states:
                if state.process is not None:
                    state.last_pid = getattr(
                        state.process, "pid", state.last_pid
                    )
                state.process = None
                self._health_log("stopped", state, pid=state.last_pid)


# Win32 process access rights. WaitForSingleObject requires the
# SYNCHRONIZE right on the handle; PROCESS_QUERY_LIMITED_INFORMATION
# alone (the old mask) makes every wait fail with WAIT_FAILED, which
# the watchdog read as "parent dead" and exited cleanly (code 0)
# ~2s after every Windows launch -- the restart loop in shell.log
# with no sidecar output. Query-limited covers GetProcessTimes.
_WINDOWS_SYNCHRONIZE = 0x00100000
_WINDOWS_PROCESS_QUERY_LIMITED_INFORMATION = 0x00001000
_WINDOWS_PROCESS_ACCESS = (
    _WINDOWS_SYNCHRONIZE | _WINDOWS_PROCESS_QUERY_LIMITED_INFORMATION
)
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102
_WAIT_FAILED = 0xFFFFFFFF
_ERROR_ACCESS_DENIED = 5
_ERROR_INVALID_PARAMETER = 87


def _windows_wait_means_alive(wait_result: int) -> bool:
    """Classify a WaitForSingleObject(handle, 0) result.

    WAIT_OBJECT_0 is the only proof of death. WAIT_TIMEOUT means the
    process is still running. WAIT_FAILED is a probe error (e.g. a
    handle without SYNCHRONIZE): OpenProcess already succeeded, so
    the process existed a moment ago -- never suicide on a broken
    probe; the next poll re-checks.
    """
    return int(wait_result) != _WAIT_OBJECT_0


def _windows_open_process_means_alive(error: int) -> bool:
    """Classify a failed OpenProcess by its last-error code.

    ERROR_INVALID_PARAMETER (87) is the only OpenProcess failure
    that proves the pid does not exist. ERROR_ACCESS_DENIED (5)
    means the process exists but may not be opened. Any other
    error is indeterminate: a failed probe is not proof of parent
    death, so the sidecar must not exit on it -- the next poll
    re-checks. Keeping the Boolean interface avoids a tri-state
    None ever being read as False by a caller.
    """
    return int(error) != _ERROR_INVALID_PARAMETER


# Bounded diagnostics for indeterminate OpenProcess failures: at
# most one line per (pid, error) per minute, and the table itself
# is capped so a long-lived sidecar cannot grow it without bound.
_OPEN_PROCESS_LOG_INTERVAL_SECONDS = 60.0
_OPEN_PROCESS_LOG_MAX_ENTRIES = 128
_open_process_last_logged: dict[tuple[int, int], float] = {}


def _log_windows_open_process_error(pid: int, error: int) -> None:
    if error in (_ERROR_ACCESS_DENIED, _ERROR_INVALID_PARAMETER):
        return  # expected classifications, not anomalies
    now = time.monotonic()
    key = (int(pid), int(error))
    last = _open_process_last_logged.get(key)
    if last is not None and now - last < _OPEN_PROCESS_LOG_INTERVAL_SECONDS:
        return
    if len(_open_process_last_logged) >= _OPEN_PROCESS_LOG_MAX_ENTRIES:
        _open_process_last_logged.clear()
    _open_process_last_logged[key] = now
    _log_stderr(
        f"Parent watchdog: OpenProcess(pid={int(pid)}) failed with "
        f"unexpected error {int(error)}; treating parent as alive "
        "(probe failure is not proof of death)"
    )


def _windows_process_handle(pid: int):
    """OpenProcess handle + kernel32, or (None, kernel32, last_error)."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(_WINDOWS_PROCESS_ACCESS, False, int(pid))
    # Capture immediately: any intervening Win32 call could
    # overwrite the thread's last-error value.
    return handle, kernel32, ctypes.get_last_error()


def _windows_creation_time_from_handle(handle, kernel32) -> int | None:
    """Creation FILETIME for an already-open process handle.

    Reading it from the same handle that is later waited on ties the
    PID-reuse fence to the exact process object being monitored; a
    separate OpenProcess by pid could observe a recycled pid.
    """
    import ctypes
    from ctypes import wintypes

    class _FileTime(ctypes.Structure):
        _fields_ = [
            ("low", wintypes.DWORD),
            ("high", wintypes.DWORD),
        ]

    creation, exit_time, kernel_time, user_time = (
        _FileTime(), _FileTime(), _FileTime(), _FileTime(),
    )
    kernel32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_FileTime),
        ctypes.POINTER(_FileTime),
        ctypes.POINTER(_FileTime),
        ctypes.POINTER(_FileTime),
    ]
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    if not kernel32.GetProcessTimes(
        handle,
        ctypes.byref(creation),
        ctypes.byref(exit_time),
        ctypes.byref(kernel_time),
        ctypes.byref(user_time),
    ):
        return None
    return (creation.high << 32) | creation.low


def _windows_process_creation_time(pid: int) -> int | None:
    """Process creation FILETIME, to detect pid reuse after death."""
    handle, kernel32, _error = _windows_process_handle(pid)
    if not handle:
        return None
    try:
        return _windows_creation_time_from_handle(handle, kernel32)
    finally:
        kernel32.CloseHandle(handle)


def _windows_pid_exists(pid: int, expected_creation: int | None = None) -> bool:
    """Windows liveness via ctypes.

    Signal-0 probing is not safe on Windows: signal 0 is
    CTRL_C_EVENT territory and can terminate the target.
    OpenProcess + WaitForSingleObject is the safe check; a creation
    time mismatch means the pid was reused by an unrelated process.
    """
    from ctypes import wintypes

    handle, kernel32, error = _windows_process_handle(pid)
    if not handle:
        # Only ERROR_INVALID_PARAMETER (87) proves the pid is gone.
        # ERROR_ACCESS_DENIED (5) and every unexpected error are
        # indeterminate and must never read as parent death.
        _log_windows_open_process_error(pid, error)
        return _windows_open_process_means_alive(error)
    try:
        if expected_creation is not None:
            creation = _windows_creation_time_from_handle(handle, kernel32)
            if creation is not None and creation != expected_creation:
                return False
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        wait_result = kernel32.WaitForSingleObject(handle, 0)
        return _windows_wait_means_alive(wait_result)
    finally:
        kernel32.CloseHandle(handle)


def _pid_exists(pid: int, expected_creation: int | None = None) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        return _windows_pid_exists(pid, expected_creation)
    # POSIX: libc kill(pid, 0) is a pure existence/permission probe.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.kill(int(pid), 0) == 0:
        return True
    return ctypes.get_errno() == errno.EPERM


# Fallback liveness poll cadence. The old 2s interval chained:
# shell force-killed -> serve notices up to 2s later -> worker/beat
# notice serve's death up to 2s after that, plus process teardown,
# which overran the installer smoke's 8s orphan window on a loaded
# runner. On Windows the watchdog normally blocks on the parent
# process handle (below) and wakes the instant the parent dies; this
# interval only bounds the POSIX / probe-error fallback path.
_WATCHDOG_POLL_SECONDS = 0.5


class _WindowsParentWaiter:
    """Block on the parent process handle until it dies (Windows).

    Holding the handle also fences pid reuse: the handle references
    the original process object even if its pid is later recycled.
    ``wait`` returns True only on WAIT_OBJECT_0 (death proven),
    False on WAIT_TIMEOUT (still running), and None on WAIT_FAILED
    (probe error -- never proof of death; caller falls back to the
    polling probe for that iteration).
    """

    def __init__(
        self,
        handle,
        kernel32,
        already_dead: bool = False,
        creation_time: int | None = None,
        get_last_error=None,
    ):
        self._handle = handle
        self._kernel32 = kernel32
        self._already_dead = already_dead
        self.creation_time = creation_time
        self.last_error: int | None = None
        self._get_last_error = get_last_error
        if handle:
            import ctypes

            kernel32.WaitForSingleObject.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            kernel32.WaitForSingleObject.restype = ctypes.c_uint32

    def wait(self, timeout_ms: int) -> bool | None:
        if self._already_dead:
            return True
        result = int(
            self._kernel32.WaitForSingleObject(
                self._handle, max(0, int(timeout_ms))
            )
        )
        if result == _WAIT_OBJECT_0:
            return True
        if result == _WAIT_TIMEOUT:
            return False
        # Capture immediately, before any other Win32 call can
        # overwrite the thread's last-error value.
        if self._get_last_error is not None:
            self.last_error = int(self._get_last_error())
        return None

    def close(self) -> None:
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


def _windows_parent_waiter(pid: int) -> _WindowsParentWaiter | None:
    """Waiter for ``pid``, or None when polling must be used instead.

    ERROR_INVALID_PARAMETER (87) from OpenProcess means no such
    process: the parent is already gone. ERROR_ACCESS_DENIED (5)
    means it exists but cannot be opened, and any other error is
    indeterminate; both fall back to the polling probe, which
    treats them conservatively as alive.
    """
    handle, kernel32, error = _windows_process_handle(pid)
    if handle:
        import ctypes

        return _WindowsParentWaiter(
            handle,
            kernel32,
            creation_time=_windows_creation_time_from_handle(
                handle, kernel32
            ),
            get_last_error=getattr(ctypes, "get_last_error", None),
        )
    if error == _ERROR_INVALID_PARAMETER:
        return _WindowsParentWaiter(None, kernel32, already_dead=True)
    _log_windows_open_process_error(pid, error)
    return None


def _parent_watchdog(
    parent: int | None = None,
    *,
    poll_seconds: float = _WATCHDOG_POLL_SECONDS,
    exists_fn=None,
    ppid_fn=None,
    exit_fn=None,
    waiter_fn=None,
) -> None:
    """Exit when the supervising parent process dies.

    The Tauri shell kills the sidecar (serve) process; on Windows that
    is TerminateProcess, which cannot run serve's finally-block child
    cleanup, so worker/beat children must not outlive it as orphans
    holding the SQLite files. Serve itself watches the Tauri shell the
    same way, so force-killing the shell (no cleanup handler runs)
    still tears the whole tree down: serve exits as soon as the shell
    handle signals, then worker/beat exit as soon as serve's does.
    Liveness is probed without signal 0 (see _windows_pid_exists);
    pid reuse is fenced by the held handle / creation time on
    Windows and by reparenting (ppid change) on POSIX.
    """
    parent = os.getppid() if parent is None else parent
    if parent <= 1:
        return
    exists = exists_fn or _pid_exists
    getppid = ppid_fn or os.getppid
    exit_process = exit_fn or (lambda: os._exit(0))
    waiter = None
    if waiter_fn is not None:
        waiter = waiter_fn(parent)
    elif exists_fn is None and os.name == "nt":
        waiter = _windows_parent_waiter(parent)
    # Prefer the creation time read from the waiter's own handle.
    # Only the polling fallback needs a separate creation-time probe.
    expected_creation = getattr(waiter, "creation_time", None)
    if expected_creation is None and waiter is None and os.name == "nt":
        expected_creation = _windows_process_creation_time(parent)
    try:
        while True:
            if getppid() != parent:
                _log_stderr(
                    f"Parent watchdog: parent pid changed from {parent}; "
                    "exiting"
                )
                exit_process()
                return
            if waiter is not None:
                # Blocks until the parent dies or the slice expires;
                # death wakes it immediately, not at the next poll.
                dead = waiter.wait(int(poll_seconds * 1000))
                if dead:
                    _log_stderr(
                        f"Parent watchdog: parent pid {parent} is gone; "
                        "exiting"
                    )
                    exit_process()
                    return
                if dead is False:
                    continue
                # Probe error: fall through to the polling check.
            try:
                alive = exists(parent, expected_creation)
            except TypeError:
                alive = exists(parent)
            if not alive:
                _log_stderr(
                    f"Parent watchdog: parent pid {parent} is gone; exiting"
                )
                exit_process()
                return
            time.sleep(poll_seconds)
    finally:
        if waiter is not None:
            waiter.close()


def _start_parent_watchdog() -> None:
    threading.Thread(
        target=_parent_watchdog, name="parent-watchdog", daemon=True
    ).start()


def serve(data_dir: Path, port: int) -> int:
    data_dir = Path(data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        lock = DataDirLock(data_dir).acquire()
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    supervisor: ChildSupervisor | None = None
    stop_monitor = threading.Event()
    try:
        data_dir = apply_desktop_env(data_dir, port)
        print(
            f"Melyron desktop backend starting (pid={os.getpid()}, "
            f"parent={os.getppid()}, port={port})",
            file=sys.stderr,
            flush=True,
        )
        _start_parent_watchdog()
        run_migrations(data_dir)

        # Two worker children mirror the compose queue families. Pools
        # are Windows-safe (Celery prefork does not run on Windows):
        # training is solo/concurrency 1 (CPU-only, isolation), light
        # queues use threads. Beat is the single maintenance clock.
        supervisor = ChildSupervisor(
            [
                ChildSpec(
                    "training-worker",
                    (
                        "worker", "--data-dir", str(data_dir),
                        "--port", str(port), "--queues", "training",
                        "--concurrency", "1", "--pool", "solo",
                    ),
                    {"CELERY_WORKER_PROFILE": "training"},
                    role="training-worker",
                    queues=("training",),
                    profile="training",
                    pool="solo",
                    concurrency=1,
                ),
                ChildSpec(
                    "light-worker",
                    (
                        "worker", "--data-dir", str(data_dir),
                        "--port", str(port),
                        "--queues", "light,imports,agent",
                        "--concurrency", "2", "--pool", "threads",
                    ),
                    {"CELERY_WORKER_PROFILE": "light"},
                    role="light-worker",
                    queues=("light", "imports", "agent"),
                    profile="light",
                    pool="threads",
                    concurrency=2,
                ),
                ChildSpec(
                    "beat",
                    ("beat", "--data-dir", str(data_dir), "--port", str(port)),
                    role="beat",
                    queues=("light",),
                    profile="beat",
                    schedule="maintenance.run",
                ),
            ],
            # Packaged GUI has no console: supervisor lifecycle and
            # crash-cap state must be answerable from the data dir.
            health_log_path=data_dir / "logs" / "supervisor.log",
        )
        # Worker visibility: /health carries the sanitized supervisor
        # snapshot so a gave-up worker surfaces in the UI, not only
        # in supervisor.log. Local import (module stays stdlib-only;
        # the desktop env is already applied) and best-effort:
        # visibility must never block the API from starting.
        try:
            from app.services.worker_health import (
                register_worker_health_provider,
            )

            register_worker_health_provider(supervisor.health)
        except Exception as exc:
            _log_stderr(
                "Worker health visibility unavailable "
                f"({type(exc).__name__}: {exc}); supervisor.log remains"
            )

        def start_workers_later() -> None:
            # API-first startup: three frozen worker/beat processes
            # importing the full ML stack concurrently starved uvicorn
            # on CPU-only Windows laptops (>2 min to first paint).
            # Give the API a head start; queued work simply waits a
            # few seconds in the local broker.
            if stop_monitor.wait(12):
                return
            # Startup maintenance reconciliation, before the workers
            # come up: restore orphaned invisible broker messages and
            # fail lost runs from the previous session now, instead
            # of waiting for beat's first scheduled maintenance pass
            # (up to a full interval after launch). Best-effort by
            # contract; even an import failure only defers recovery
            # to scheduled maintenance, never blocks worker startup.
            try:
                from app.services.desktop_reconciliation import (
                    run_startup_reconciliation,
                )

                summary = run_startup_reconciliation()
                print(
                    f"Desktop startup reconciliation: {summary}",
                    file=sys.stderr,
                )
            except Exception as exc:
                print(
                    "Desktop startup reconciliation deferred "
                    f"({type(exc).__name__}: {exc}); scheduled "
                    "maintenance will retry",
                    file=sys.stderr,
                )
            if stop_monitor.is_set():
                return
            supervisor.start_all()
            supervisor.monitor(stop_monitor)

        threading.Thread(
            target=start_workers_later,
            name="child-supervisor",
            daemon=True,
        ).start()

        import uvicorn

        # Graceful shutdown channel (Batch 03): the shell POSTs
        # /health/shutdown with the per-launch secret instead of
        # force-killing the tree on every window close. Flipping
        # should_exit drains the API (bounded by
        # timeout_graceful_shutdown so a held keep-alive connection
        # cannot hang the close); serve's finally then stops the
        # supervised children in order and releases the lock. The
        # shell still force-kills after its own bounded grace if
        # this path never finishes, so no orphan survives either
        # way.
        server = uvicorn.Server(
            uvicorn.Config(
                "app.main:app",
                host="127.0.0.1",
                port=port,
                workers=1,
                access_log=False,
                proxy_headers=False,
                timeout_graceful_shutdown=5,
            )
        )
        try:
            from app.services.desktop_shutdown import (
                register_shutdown_handler,
            )

            def _request_graceful_shutdown() -> None:
                print(
                    "Desktop shutdown requested by shell; draining API",
                    file=sys.stderr,
                    flush=True,
                )
                server.should_exit = True

            register_shutdown_handler(_request_graceful_shutdown)
        except Exception as exc:
            _log_stderr(
                "Desktop shutdown handler unavailable "
                f"({type(exc).__name__}: {exc}); shell will force-kill"
            )
        server.run()
    finally:
        stop_monitor.set()
        if supervisor is not None:
            supervisor.stop()
        with contextlib.suppress(Exception):
            from app.services.desktop_shutdown import (
                register_shutdown_handler,
            )
            from app.services.worker_health import (
                register_worker_health_provider,
            )

            register_shutdown_handler(None)
            register_worker_health_provider(None)
        lock.release()
    return 0


def worker(data_dir: Path, port: int, queues: str, concurrency: int, pool: str) -> int:
    data_dir = apply_desktop_env(data_dir, port)
    _start_parent_watchdog()
    from app.worker.worker import celery_app

    celery_app.worker_main(
        [
            "worker",
            "--queues", queues,
            "--concurrency", str(concurrency),
            "--pool", pool,
            "--loglevel", "info",
            "--without-gossip",
            "--without-mingle",
        ]
    )
    return 0


def beat(data_dir: Path, port: int) -> int:
    data_dir = apply_desktop_env(data_dir, port)
    _start_parent_watchdog()
    from app.worker.worker import celery_app

    celery_app.start(
        [
            "beat",
            "--loglevel", "info",
            "--schedule", str(data_dir / "beat-schedule"),
        ]
    )
    return 0


def smoke_light_task(
    data_dir: Path,
    port: int,
    *,
    timeout_seconds: float = 120.0,
    celery_app=None,
) -> dict:
    """Prove the packaged light worker through the real SQLite broker.

    This is a local sidecar CLI, not an HTTP endpoint. It submits the
    existing desktop-disabled email-outbox task explicitly to the
    ``light`` queue and waits for its persisted result. On desktop the
    task is deterministic and side-effect free (``disabled_desktop``),
    while still travelling broker -> light worker -> result backend.
    A direct function call or eager execution would not prove that
    path, so neither is used here.
    """
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    apply_desktop_env(data_dir, port)
    if celery_app is None:
        from app.worker.worker import celery_app as imported_app

        celery_app = imported_app
    task_id = str(uuid.uuid4())
    result = celery_app.send_task(
        "maintenance.dispatch_email_outbox",
        task_id=task_id,
        queue="light",
    )
    value = result.get(timeout=timeout_seconds, propagate=True)
    status = str(getattr(result, "status", ""))
    if status != "SUCCESS" or value != {"status": "disabled_desktop"}:
        raise RuntimeError(
            "Light-worker smoke task returned an unexpected result "
            f"(status={status!r}, value={value!r})"
        )
    return {
        "task_id": task_id,
        "task": "maintenance.dispatch_email_outbox",
        "queue": "light",
        "status": status,
        "result": value,
    }


def smoke_desktop_token(data_dir: Path, port: int) -> dict:
    """Mint a local session token from data-dir access (smoke only).

    The installed-app smoke can no longer call desktop-session over
    HTTP: that endpoint now requires the per-launch secret only the
    shell and webview know, by design. This CLI is the local
    equivalent for diagnostics: it requires read access to the
    per-user data dir (secrets.env + database), which is exactly
    the same-user trust boundary the data itself already has, and
    it adds no HTTP auth path. Another local user cannot read the
    victim's data dir, so this grants them nothing. The token is
    printed as JSON for the smoke process to hold in memory; it
    must never be logged.
    """
    apply_desktop_env(data_dir, port)
    from fastapi import Response

    from app.api.routes.auth import _issue_login_tokens, _provision_desktop_user
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        user = _provision_desktop_user(db)
        access_token, _refresh_token = _issue_login_tokens(
            db, Response(), user
        )
    return {"access_token": access_token, "token_type": "bearer"}


def _probe_frozen_layout() -> str:
    if not getattr(sys, "frozen", False):
        return "not frozen (dev interpreter)"
    meipass = Path(getattr(sys, "_MEIPASS", ""))
    exe_dir = Path(sys.executable).resolve().parent
    if not meipass.is_dir():
        raise RuntimeError(f"_MEIPASS missing: {meipass}")
    # Onedir contract: _internal sits beside the sidecar executable
    # inside the install dir (Tauri resource layout). Anything else
    # means the bundle depends on files outside the install dir.
    if meipass.resolve().parent != exe_dir:
        raise RuntimeError(
            f"_internal not beside sidecar: _MEIPASS={meipass} exe_dir={exe_dir}"
        )
    return f"frozen onedir at {exe_dir}"


def _probe_metadata() -> str:
    # Variable-argument importlib.metadata lookups are invisible to
    # PyInstaller's literal-call collection; the spec copy_metadata()s
    # these distributions explicitly. Missing dist-info must fail
    # here, not after a user's first training run.
    from importlib.metadata import version

    distributions = (
        "scikit-learn", "numpy", "scipy", "joblib", "torch",
        "torchvision", "fastapi", "uvicorn", "celery", "kombu",
        "sqlalchemy", "alembic", "litellm", "playwright", "pandas",
        "optuna", "pillow", "matplotlib", "onnx", "onnxruntime", "six",
    )
    found = {name: version(name) for name in distributions}
    return f"{len(found)} distributions with metadata"


def _probe_api_stack() -> str:
    import uvicorn
    from fastapi import FastAPI
    from pydantic import create_model

    # create_model, not a local class: this module uses postponed
    # annotations, so FastAPI cannot resolve a local forward ref.
    _Item = create_model("_Item", name=(str, ...))

    app = FastAPI()

    assert _Item(name="x").name == "x"

    @app.post("/items")
    def _create(item: dict):  # local model refs break under postponed annotations
        return item

    schema = app.openapi()
    assert "/items" in schema["paths"]
    # Uvicorn protocol/loop/lifespan classes are selected by string.
    for module in (
        "uvicorn.logging", "uvicorn.loops.auto",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets.auto", "uvicorn.lifespan.on",
    ):
        __import__(module)
    config = uvicorn.Config(app, host="127.0.0.1", port=0)
    assert config.host == "127.0.0.1"
    import multipart  # noqa: F401  (python-multipart form parsing)
    import sse_starlette  # noqa: F401

    return "fastapi/pydantic/uvicorn/multipart/sse"


def _probe_task_stack() -> str:
    import celery.fixups  # noqa: F401
    from celery import Celery
    from kombu import Connection

    # Transports/backends are selected by URL scheme at runtime
    # (desktop: sqla+sqlite broker, db+sqlite results).
    for module in (
        "kombu.transport.sqlalchemy", "celery.backends.database",
        "celery.backends.redis",
    ):
        __import__(module)
    app = Celery("self-check", broker="sqla+sqlite://", backend="db+sqlite://")
    assert app.conf.broker_url.startswith("sqla+sqlite")
    connection = Connection("sqla+sqlite://")
    assert connection.transport_cls is not None
    import redis  # noqa: F401

    return "celery/kombu transports + redis client"


def _probe_database_stack() -> str:
    from alembic.config import Config
    from alembic.script import ScriptDirectory
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite://")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT 1")).scalar() == 1
    # Migrations ship as data beside the frozen executable; a bundle
    # without them cannot create or upgrade the desktop database.
    script_dir = _backend_root() / "alembic"
    if not (script_dir / "env.py").is_file():
        raise RuntimeError(f"alembic migrations missing: {script_dir}")
    cfg = Config()
    cfg.set_main_option("script_location", str(script_dir))
    heads = ScriptDirectory.from_config(cfg).get_heads()
    assert heads, "alembic script directory has no heads"
    return f"sqlalchemy sqlite + alembic heads={len(heads)}"


def _probe_ml_stack() -> str:
    import joblib
    import numpy as np
    import scipy.sparse
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTreeClassifier(random_state=0).fit(x, y)
    assert list(tree.predict(x)) == list(y)
    forest = RandomForestClassifier(n_estimators=4, random_state=0).fit(x, y)
    assert forest.predict(x).shape == (4,)
    assert scipy.sparse.csr_matrix(x).shape == (4, 1)
    import io

    buffer = io.BytesIO()
    joblib.dump({"ok": True}, buffer)
    buffer.seek(0)
    assert joblib.load(buffer) == {"ok": True}
    return "sklearn/numpy/scipy/joblib fit+predict+dump"


def _probe_torch_stack() -> str:
    import io

    import torch
    from PIL import Image
    from torchvision.models import mobilenet_v3_small

    assert float((torch.ones(2, 2) @ torch.ones(2, 2)).sum()) == 8.0
    # The exact architecture family the installed E2E trains; built
    # with weights=None so no download is involved.
    model = mobilenet_v3_small(weights=None, num_classes=2)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 3, 32, 32))
    assert tuple(output.shape) == (1, 2)
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="PNG")
    buffer.seek(0)
    assert Image.open(buffer).size == (8, 8)
    return f"torch {torch.__version__} + torchvision + PIL PNG"


def _probe_data_stack() -> str:
    import io

    import pandas as pd

    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    buffer = io.BytesIO()
    # Excel engines are loaded by name (openpyxl write, xlrd read);
    # a frozen bundle missing them fails only on user upload.
    frame.to_excel(buffer, index=False)
    buffer.seek(0)
    assert list(pd.read_excel(buffer)["a"]) == [1, 2]
    import xlrd  # noqa: F401

    return "pandas + openpyxl round trip + xlrd"


def _probe_viz_stack() -> str:
    import io
    import os
    import tempfile

    os.environ.setdefault(
        "MPLCONFIGDIR", tempfile.mkdtemp(prefix="melyron-mpl-")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn  # noqa: F401

    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    plt.close(figure)
    assert buffer.getvalue().startswith(b"\x89PNG")
    return "matplotlib Agg PNG render + seaborn"


def _probe_llm_stack() -> str:
    import litellm

    # Cost-map/tokenizer JSON ships as package data; a bundle without
    # it dies at first provider call, not at import.
    assert isinstance(litellm.model_cost, dict) and litellm.model_cost
    import tiktoken

    # tiktoken encodings resolve through the tiktoken_ext namespace
    # package; constructing the registry entry must not need network
    # for the bundled cl100k_base definition lookup itself.
    assert tiktoken.get_encoding  # registry importable
    import httpx
    import requests

    assert httpx.URL("http://127.0.0.1/").host == "127.0.0.1"
    assert requests.utils.get_environ_proxies("http://127.0.0.1") is not None
    return "litellm cost map + tiktoken + httpx/requests"


def _probe_pdf_stack() -> str:
    from playwright._impl._driver import compute_driver_executable

    # Playwright >=1.5x returns (executable, cli) tuple here.
    _driver = compute_driver_executable()
    driver = Path(_driver[0] if isinstance(_driver, tuple) else _driver)
    if not driver.is_file():
        raise RuntimeError(f"playwright driver missing: {driver}")
    from jinja2 import Template

    assert Template("hi {{ name }}").render(name="x") == "hi x"
    return f"playwright driver {driver.name} + jinja2"


def _probe_onnx_optuna() -> str:
    import onnx
    import onnxruntime as ort
    import optuna
    from onnx import helper, TensorProto

    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "self-check",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    onnx.checker.check_model(helper.make_model(graph))
    assert "CPUExecutionProvider" in ort.get_available_providers()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=2)
    assert study.best_value is not None
    return "onnx checker + onnxruntime CPU + optuna study"


def _probe_connectors_auth() -> str:
    import bcrypt
    import certifi
    import dns.resolver  # noqa: F401
    import jwt
    from cryptography.fernet import Fernet
    from email_validator import validate_email
    import contextlib
    import io as _io

    # kaggle prints an auth banner to stdout at import when no token
    # is configured; the self-check JSON must stay machine-readable.
    with contextlib.redirect_stdout(_io.StringIO()):
        from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: F401
    from ucimlrepo import fetch_ucirepo  # noqa: F401

    token = jwt.encode({"sub": "1"}, "self-check-secret-key-0123456789", algorithm="HS256")
    assert jwt.decode(
        token, "self-check-secret-key-0123456789", algorithms=["HS256"]
    )["sub"] == "1"
    fernet = Fernet(Fernet.generate_key())
    assert fernet.decrypt(fernet.encrypt(b"ok")) == b"ok"
    hashed = bcrypt.hashpw(b"pw", bcrypt.gensalt(rounds=4))
    assert bcrypt.checkpw(b"pw", hashed)
    assert validate_email("a@example.com", check_deliverability=False)
    assert Path(certifi.where()).is_file()
    import resend  # noqa: F401
    from zoneinfo import ZoneInfo

    # Windows has no system tz database: tzdata package data is the
    # only source, and it is invisible to static analysis.
    assert ZoneInfo("Asia/Hebron") is not None
    return "kaggle/ucimlrepo/jwt/cryptography/bcrypt/certifi/tzdata/resend"


def _probe_app_modules(data_dir: Path | None, port: int) -> str:
    if data_dir is None:
        return "skipped (no --data-dir)"
    apply_desktop_env(data_dir, port)
    from app.core.artifact_manifest import dependency_version_snapshot
    from app.core.model_catalog import ESTIMATOR_CATALOG
    from app.main import app as fastapi_app
    from app.worker.worker import celery_app

    snapshot = dependency_version_snapshot()
    missing = [
        key for key in ("scikit_learn", "numpy", "scipy", "joblib")
        if key not in snapshot
    ]
    if missing:
        raise RuntimeError(f"dependency versions missing: {missing}")
    # Router inclusion is lazy in current FastAPI: app.routes stays
    # near-empty until the schema is built, so count OpenAPI paths.
    routes = len(fastapi_app.openapi()["paths"])
    assert routes > 50, f"only {routes} API paths registered"
    # Task modules load by name from the worker include list; force
    # that import here so a bundle missing a task module fails now.
    celery_app.loader.import_default_modules()
    tasks = [name for name in celery_app.tasks if not name.startswith("celery.")]
    assert len(tasks) > 5, f"only {len(tasks)} celery tasks registered"
    assert len(ESTIMATOR_CATALOG) > 10
    return f"app routes={routes} tasks={len(tasks)} estimators={len(ESTIMATOR_CATALOG)}"


def self_check(data_dir: Path | None = None, port: int = 8100) -> dict:
    """Frozen-bundle completeness probe (Batch 08).

    Every subsystem the desktop sidecar can reach at runtime is
    imported and exercised with a tiny operation, so a PyInstaller
    bundle missing a dynamically loaded module, package data file,
    dist-info tree, or native library fails loudly in CI / runtime
    smoke instead of on a user's first training run. Probes never
    touch the network and never need a real provider key. With
    --data-dir the real app + Celery task registry are imported
    under the forced desktop profile as well.
    """
    probes = (
        ("frozen-layout", _probe_frozen_layout),
        ("distribution-metadata", _probe_metadata),
        ("api-stack", _probe_api_stack),
        ("task-stack", _probe_task_stack),
        ("database-stack", _probe_database_stack),
        ("ml-stack", _probe_ml_stack),
        ("torch-stack", _probe_torch_stack),
        ("data-stack", _probe_data_stack),
        ("viz-stack", _probe_viz_stack),
        ("llm-stack", _probe_llm_stack),
        ("pdf-stack", _probe_pdf_stack),
        ("onnx-optuna", _probe_onnx_optuna),
        ("connectors-auth", _probe_connectors_auth),
        ("app-modules", lambda: _probe_app_modules(data_dir, port)),
    )
    checks = []
    for name, probe in probes:
        try:
            detail = probe()
        except Exception as exc:  # report every failure, not just first
            checks.append({
                "name": name, "ok": False,
                "detail": f"{type(exc).__name__}: {exc}",
            })
        else:
            checks.append({"name": name, "ok": True, "detail": detail})
    return {
        "ok": all(check["ok"] for check in checks),
        "frozen": bool(getattr(sys, "frozen", False)),
        "version": VERSION,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    # First, before argparse: multiprocessing/joblib workers in the
    # frozen Windows sidecar re-execute this binary; freeze_support
    # intercepts those invocations instead of re-running serve/worker
    # (which would collide with the data-dir lock / spawn recursively).
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(prog="melyron-backend")
    parser.add_argument("--version", action="store_true")
    sub = parser.add_subparsers(dest="command")
    for name in ("serve", "worker", "beat", "smoke-light-task", "smoke-desktop-token"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data-dir", required=True, type=Path)
        cmd.add_argument("--port", type=int, default=8100)
        if name == "worker":
            cmd.add_argument("--queues", default="light")
            cmd.add_argument("--concurrency", type=int, default=1)
            cmd.add_argument("--pool", default="solo")
        if name == "smoke-light-task":
            cmd.add_argument("--timeout", type=float, default=120.0)
    check_cmd = sub.add_parser("self-check")
    check_cmd.add_argument("--data-dir", type=Path, default=None)
    check_cmd.add_argument("--port", type=int, default=8100)
    args = parser.parse_args(argv)
    if args.version:
        print(f"melyron-backend {VERSION}")
        return 0
    try:
        if args.command == "serve":
            return serve(args.data_dir, args.port)
        if args.command == "worker":
            return worker(args.data_dir, args.port, args.queues, args.concurrency, args.pool)
        if args.command == "beat":
            return beat(args.data_dir, args.port)
        if args.command == "smoke-light-task":
            print(
                json.dumps(
                    smoke_light_task(
                        args.data_dir,
                        args.port,
                        timeout_seconds=args.timeout,
                    ),
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "smoke-desktop-token":
            print(
                json.dumps(
                    smoke_desktop_token(args.data_dir, args.port),
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "self-check":
            report = self_check(args.data_dir, args.port)
            print(json.dumps(report, sort_keys=True))
            if not report["ok"]:
                failed = [c["name"] for c in report["checks"] if not c["ok"]]
                print(
                    f"self-check FAILED: {', '.join(failed)}",
                    file=sys.stderr,
                )
                return 1
            return 0
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
