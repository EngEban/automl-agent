"""Unified cache/queue state backend selection (web Redis, desktop SQLite).

One interface, two profiles, selected purely by the existing settings
URLs so web behaviour is unchanged:

- Cloud/web: ``CELERY_BROKER_URL`` / ``CELERY_RESULT_BACKEND`` /
  ``REDIS_STATE_URL`` are ``redis://``/``rediss://`` (remote deployments
  are forced to authenticated Redis by ``validate_security_settings``).
- Desktop/local: the same settings point at SQLite files under the app
  data directory (``sqla+sqlite://`` broker, ``db+sqlite://`` result
  backend, ``sqlite://`` state store). No Redis process, no extra port.

This module owns the SQLite implementation of the run-execution lease
store (the Redis implementation stays in ``app.services.run_lease`` as
Lua scripts) plus the backend-kind resolution every consumer shares
(leases, rate limiting, readiness). Lease semantics mirror the Lua
scripts exactly: token-fenced register/renew/finish/inspect with
heartbeat expiry and abandoned/finished retention.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from app.config.settings import settings

REDIS_SCHEMES = {"redis", "rediss"}
SQLITE_SCHEMES = {"sqlite", "sqla+sqlite", "db+sqlite"}


def backend_kind(url: str | None) -> str:
    """Classify a broker/result/state URL: redis, sqlite, memory, other."""
    scheme = urlsplit((url or "").strip()).scheme.lower()
    if scheme in REDIS_SCHEMES:
        return "redis"
    if scheme in SQLITE_SCHEMES:
        return "sqlite"
    if scheme in {"memory", "cache+memory"}:
        return "memory"
    return "other"


def state_backend_kind() -> str:
    """Kind of the shared state store for the active profile."""
    return backend_kind(settings.REDIS_STATE_URL)


def sqlite_path_from_url(url: str) -> Path | None:
    """Filesystem path of a sqlite:// URL, or None for memory/invalid."""
    parsed = urlsplit((url or "").strip())
    if parsed.scheme.lower() not in SQLITE_SCHEMES:
        return None
    raw = unquote(parsed.path or "")
    # Desktop URI form: sqlite:///file:/abs/path?uri=true (and
    # sqlite:///file:C:/path on Windows).
    if raw.startswith("/file:"):
        raw = raw[len("/file:"):]
    if not raw or raw == "/:memory:" or ":memory:" in raw:
        return None
    # sqlite:////abs/path -> path=/abs/path (posix) after urlsplit;
    # sqlite:///C:/path -> path=/C:/path (windows drive).
    if len(raw) >= 3 and raw[0] == "/" and raw[2] == ":":
        raw = raw[1:]
    # sqlite:////abs/path leaves a leading double slash, which POSIX
    # Path preserves as an implementation-defined prefix.
    while raw.startswith("//"):
        raw = raw[1:]
    return Path(raw)


@dataclass(frozen=True)
class LeaseStatus:
    state: str
    attempt_id: str | None = None


class SqliteLeaseStore:
    """Run-execution leases in a SQLite file (desktop profile).

    Every operation runs in a ``BEGIN IMMEDIATE`` transaction so the
    check-and-write sequences the Redis Lua scripts perform atomically
    stay atomic across the API and worker processes on one machine.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_execution_leases (
                    run_id TEXT PRIMARY KEY,
                    attempt_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    heartbeat_ms INTEGER NOT NULL,
                    expires_ms INTEGER NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA busy_timeout={int(settings.SQLITE_BUSY_TIMEOUT_MS)}")
        return conn

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    def _row(self, conn: sqlite3.Connection, run_id: str):
        row = conn.execute(
            "SELECT * FROM run_execution_leases WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is not None and row["expires_ms"] <= self._now_ms():
            conn.execute(
                "DELETE FROM run_execution_leases WHERE run_id = ?", (run_id,)
            )
            return None
        return row

    def register(
        self,
        run_id: str,
        task_id: str,
        attempt_id: str,
        *,
        lease_ms: int,
        retention_seconds: int,
    ) -> bool:
        now = self._now_ms()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._row(conn, run_id)
                if row is not None:
                    if row["attempt_id"] == attempt_id:
                        conn.execute("COMMIT")
                        return False
                    if row["state"] == "active":
                        heartbeat = row["heartbeat_ms"]
                        if (
                            not heartbeat
                            or heartbeat <= 0
                            or heartbeat > now
                            or now - heartbeat < lease_ms
                        ):
                            conn.execute("COMMIT")
                            return False
                    elif row["state"] not in {"abandoned", "finished"}:
                        conn.execute("COMMIT")
                        return False
                conn.execute(
                    """
                    INSERT INTO run_execution_leases
                        (run_id, attempt_id, task_id, state, heartbeat_ms, expires_ms)
                    VALUES (?, ?, ?, 'active', ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        attempt_id = excluded.attempt_id,
                        task_id = excluded.task_id,
                        state = 'active',
                        heartbeat_ms = excluded.heartbeat_ms,
                        expires_ms = excluded.expires_ms
                    """,
                    (run_id, attempt_id, task_id, now, now + retention_seconds * 1000),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                # Guard: if COMMIT already ran (or BEGIN failed) there
                # is no transaction, and an unguarded ROLLBACK raises
                # OperationalError masking the original failure.
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def renew(
        self,
        run_id: str,
        task_id: str,
        attempt_id: str,
        *,
        lease_ms: int,
        retention_seconds: int,
    ) -> bool:
        now = self._now_ms()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._row(conn, run_id)
                if (
                    row is None
                    or row["attempt_id"] != attempt_id
                    or row["task_id"] != task_id
                    or row["state"] != "active"
                ):
                    conn.execute("COMMIT")
                    return False
                heartbeat = row["heartbeat_ms"]
                if not heartbeat or heartbeat <= 0 or heartbeat > now:
                    conn.execute("COMMIT")
                    return False
                if now - heartbeat >= lease_ms:
                    conn.execute(
                        "UPDATE run_execution_leases SET state = 'abandoned', "
                        "expires_ms = ? WHERE run_id = ?",
                        (now + retention_seconds * 1000, run_id),
                    )
                    conn.execute("COMMIT")
                    return False
                conn.execute(
                    "UPDATE run_execution_leases SET heartbeat_ms = ?, "
                    "expires_ms = ? WHERE run_id = ?",
                    (now, now + retention_seconds * 1000, run_id),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                # Guard: if COMMIT already ran (or BEGIN failed) there
                # is no transaction, and an unguarded ROLLBACK raises
                # OperationalError masking the original failure.
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def finish(
        self,
        run_id: str,
        task_id: str,
        attempt_id: str,
        *,
        retention_seconds: int,
    ) -> bool:
        now = self._now_ms()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._row(conn, run_id)
                if (
                    row is None
                    or row["attempt_id"] != attempt_id
                    or row["task_id"] != task_id
                    or row["state"] != "active"
                ):
                    conn.execute("COMMIT")
                    return False
                conn.execute(
                    "UPDATE run_execution_leases SET state = 'finished', "
                    "expires_ms = ? WHERE run_id = ?",
                    (now + retention_seconds * 1000, run_id),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                # Guard: if COMMIT already ran (or BEGIN failed) there
                # is no transaction, and an unguarded ROLLBACK raises
                # OperationalError masking the original failure.
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def inspect(
        self,
        run_id: str,
        task_id: str,
        expected_attempt_id: str | None = None,
        *,
        lease_ms: int,
        retention_seconds: int,
    ) -> LeaseStatus:
        now = self._now_ms()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._row(conn, run_id)
                if row is None:
                    conn.execute("COMMIT")
                    return LeaseStatus("missing")
                if row["task_id"] != task_id or (
                    expected_attempt_id and row["attempt_id"] != expected_attempt_id
                ):
                    conn.execute("COMMIT")
                    return LeaseStatus("unknown")
                if row["state"] == "active":
                    heartbeat = row["heartbeat_ms"]
                    if not heartbeat or heartbeat <= 0 or heartbeat > now:
                        conn.execute("COMMIT")
                        return LeaseStatus("unknown")
                    if now - heartbeat < lease_ms:
                        conn.execute("COMMIT")
                        return LeaseStatus("active", row["attempt_id"])
                    conn.execute(
                        "UPDATE run_execution_leases SET state = 'abandoned', "
                        "expires_ms = ? WHERE run_id = ?",
                        (now + retention_seconds * 1000, run_id),
                    )
                    conn.execute("COMMIT")
                    return LeaseStatus("expired", row["attempt_id"])
                conn.execute("COMMIT")
                if row["state"] == "abandoned":
                    return LeaseStatus("expired", row["attempt_id"])
                if row["state"] == "finished":
                    return LeaseStatus("finished", row["attempt_id"])
                return LeaseStatus("unknown")
            except Exception:
                # Guard: if COMMIT already ran (or BEGIN failed) there
                # is no transaction, and an unguarded ROLLBACK raises
                # OperationalError masking the original failure.
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise


_store_cache: dict[str, SqliteLeaseStore] = {}
_store_lock = threading.Lock()


def sqlite_lease_store() -> SqliteLeaseStore | None:
    """The SQLite lease store for the active profile, or None on Redis."""
    if state_backend_kind() != "sqlite":
        return None
    path = sqlite_path_from_url(settings.REDIS_STATE_URL)
    if path is None:
        return None
    key = str(path)
    with _store_lock:
        store = _store_cache.get(key)
        if store is None:
            store = SqliteLeaseStore(path)
            _store_cache[key] = store
        return store
