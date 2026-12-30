"""Desktop sidecar entrypoint (PyInstaller target).

Subcommands:
  serve  --data-dir <dir> --port <n>   API + worker/beat supervision
  worker --data-dir <dir> --queues <csv> --concurrency <n> --pool <p>
  beat   --data-dir <dir>              Celery beat (maintenance clock)

Stdlib-only at module level on purpose: the desktop profile must be in
the environment *before* any app module imports Settings. The profile
derivation mirrors app.config.settings.desktop_profile_defaults (a
parity test keeps them in sync) because importing that module would
freeze web defaults into the Settings singleton first.

Secrets are generated on first run into <data-dir>/secrets.env
(owner-only where the OS supports it) and loaded on later runs. They
are never baked into the installer and never passed on a command line.
"""
from __future__ import annotations

import argparse
import base64
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

VERSION = "0.1.0"


def _sqlite_url(prefix: str, path: Path) -> str:
    return f"{prefix}:///{path.as_posix()}"


def desktop_env(data_dir: Path, port: int) -> dict[str, str]:
    """Mirror of settings.desktop_profile_defaults, as env strings."""
    return {
        "ENVIRONMENT": "desktop",
        "API_HOST": "127.0.0.1",
        "API_PORT": str(port),
        "DATABASE_URL": _sqlite_url("sqlite", data_dir / "melyron.db"),
        "STORAGE_DIR": str(data_dir / "storage"),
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
        "REPORT_RENDER_MODE": "local",
        "AUTH_COOKIE_SAMESITE": "none",
        "AUTH_COOKIE_SECURE": "true",
    }


def _fernet_key() -> str:
    return base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")


def ensure_secrets(data_dir: Path) -> dict[str, str]:
    """Load <data-dir>/secrets.env, generating it on first run."""
    path = data_dir / "secrets.env"
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
        return values
    values = {
        "SECRET_KEY": secrets.token_urlsafe(48),
        "PROVIDER_CREDENTIAL_ENCRYPTION_KEY": _fernet_key(),
        "NOTEBOOK_HANDOFF_ENCRYPTION_KEY": _fernet_key(),
        "ARTIFACT_SIGNING_KEY": secrets.token_urlsafe(48),
        "REFRESH_RESPONSE_ENCRYPTION_KEY": secrets.token_urlsafe(48),
    }
    tmp = path.with_suffix(".env.tmp")
    tmp.write_text(
        "# Generated on first desktop run. Keep private; losing the\n"
        "# encryption keys makes stored provider credentials unreadable.\n"
        + "\n".join(f"{k}={v}" for k, v in values.items())
        + "\n",
        encoding="utf-8",
    )
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass  # Windows ACLs: the app-data dir is already per-user.
    tmp.replace(path)
    return values


def apply_desktop_env(data_dir: Path, port: int) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("storage", "logs", "backups"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    # Explicit environment wins over profile defaults and stored secrets.
    for key, value in desktop_env(data_dir, port).items():
        os.environ.setdefault(key, value)
    for key, value in ensure_secrets(data_dir).items():
        os.environ.setdefault(key, value)


def _backend_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent


def _is_fresh_database(db_path: Path) -> bool:
    if not db_path.exists() or db_path.stat().st_size == 0:
        return True
    import sqlite3

    try:
        conn = sqlite3.connect(db_path)
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        finally:
            conn.close()
    except Exception:
        return False
    return not (tables - {"alembic_version"})


def run_migrations(data_dir: Path) -> None:
    """Fresh DB: create_all + stamp head. Existing DB: backup + upgrade.

    Historical migrations target PostgreSQL DDL (ALTER COLUMN,
    constraint alters) that SQLite cannot execute, and rewriting
    applied migration history is forbidden. A fresh desktop database
    therefore gets the current schema directly and is stamped at head;
    upgrades from a previous desktop version run only the migrations
    newer than its stamp, which must be authored SQLite-safe (batch
    mode). A failed upgrade restores the backup and exits non-zero:
    the app must never start against a half-migrated database.
    """
    db_path = data_dir / "melyron.db"
    if _is_fresh_database(db_path):
        from alembic import command
        from alembic.config import Config
        from sqlalchemy import create_engine

        from app.db import models as _models  # noqa: F401
        from app.db.base import Base

        engine = create_engine(os.environ["DATABASE_URL"])
        try:
            Base.metadata.create_all(engine)
        finally:
            engine.dispose()
        cfg = Config()
        cfg.set_main_option("script_location", str(_backend_root() / "alembic"))
        command.stamp(cfg, "head")
        return
    backup: Path | None = None
    if db_path.exists() and db_path.stat().st_size > 0:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = data_dir / "backups" / f"melyron-{stamp}.db"
        # SQLite backup API, not a file copy: a leftover WAL from a
        # crashed run may hold committed pages a plain copy would miss.
        import sqlite3

        source = sqlite3.connect(db_path)
        try:
            dest = sqlite3.connect(backup)
            try:
                source.backup(dest)
            finally:
                dest.close()
        finally:
            source.close()
        # Keep the five newest pre-migration backups.
        backups = sorted((data_dir / "backups").glob("melyron-*.db"))
        for old in backups[:-5]:
            old.unlink(missing_ok=True)
    try:
        from alembic import command
        from alembic.config import Config

        cfg = Config()
        cfg.set_main_option("script_location", str(_backend_root() / "alembic"))
        command.upgrade(cfg, "head")
    except Exception as exc:
        if backup is not None and backup.exists():
            shutil.copy2(backup, db_path)
            print(
                f"Migration failed ({exc}); database restored from {backup}",
                file=sys.stderr,
            )
        else:
            print(f"Migration failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _child_command(*args: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *args]
    return [sys.executable, str(Path(__file__).resolve()), *args]


def serve(data_dir: Path, port: int) -> int:
    apply_desktop_env(data_dir, port)
    run_migrations(data_dir)

    children: list[subprocess.Popen] = []

    def spawn(*args: str, extra_env: dict[str, str] | None = None) -> None:
        env = {**os.environ, **(extra_env or {})}
        children.append(subprocess.Popen(_child_command(*args), env=env))

    # Two worker children mirror the compose queue families. Pools are
    # Windows-safe (Celery prefork does not run on Windows): training
    # is solo/concurrency 1 (CPU-only, isolation), light queues use
    # threads. Beat is the single maintenance clock.
    spawn(
        "worker", "--data-dir", str(data_dir), "--port", str(port),
        "--queues", "training", "--concurrency", "1", "--pool", "solo",
        extra_env={"CELERY_WORKER_PROFILE": "training"},
    )
    spawn(
        "worker", "--data-dir", str(data_dir), "--port", str(port),
        "--queues", "light,imports,agent", "--concurrency", "2",
        "--pool", "threads",
        extra_env={"CELERY_WORKER_PROFILE": "light"},
    )
    spawn("beat", "--data-dir", str(data_dir), "--port", str(port))

    try:
        import uvicorn

        uvicorn.run("app.main:app", host="127.0.0.1", port=port, workers=1)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
    return 0


def _parent_watchdog() -> None:
    """Exit when the supervising serve process dies.

    The Tauri shell kills the sidecar (serve) process; on Windows that
    is TerminateProcess, which cannot run serve's finally-block child
    cleanup, so worker/beat children must not outlive it as orphans
    holding the SQLite files. Best effort: ppid change (Unix) or the
    parent pid no longer existing.
    """
    parent = os.getppid()
    if parent <= 1:
        return
    while True:
        time.sleep(2)
        if os.getppid() != parent:
            os._exit(0)
        try:
            os.kill(parent, 0)
        except OSError:
            os._exit(0)


def _start_parent_watchdog() -> None:
    threading.Thread(target=_parent_watchdog, daemon=True).start()


def worker(data_dir: Path, port: int, queues: str, concurrency: int, pool: str) -> int:
    apply_desktop_env(data_dir, port)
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
    apply_desktop_env(data_dir, port)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="melyron-backend")
    parser.add_argument("--version", action="store_true")
    sub = parser.add_subparsers(dest="command")
    for name in ("serve", "worker", "beat"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data-dir", required=True, type=Path)
        cmd.add_argument("--port", type=int, default=8100)
        if name == "worker":
            cmd.add_argument("--queues", default="light")
            cmd.add_argument("--concurrency", type=int, default=1)
            cmd.add_argument("--pool", default="solo")
    args = parser.parse_args(argv)
    if args.version:
        print(f"melyron-backend {VERSION}")
        return 0
    if args.command == "serve":
        return serve(args.data_dir, args.port)
    if args.command == "worker":
        return worker(args.data_dir, args.port, args.queues, args.concurrency, args.pool)
    if args.command == "beat":
        return beat(args.data_dir, args.port)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
