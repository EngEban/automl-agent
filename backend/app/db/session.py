"""SQLAlchemy engine and session factory (pool-bounded, M-05)."""
from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.config.settings import settings

logger = logging.getLogger(__name__)

def _is_sqlite_url(database_url: str) -> bool:
    return database_url.startswith("sqlite")


def _is_sqlite_file_url(database_url: str) -> bool:
    # sqlite:// and sqlite:///:memory: are in-memory; WAL needs a file.
    return _is_sqlite_url(database_url) and ":memory:" not in database_url and not database_url.rstrip("/").endswith("sqlite:")


def build_engine(database_url: str):
    """Create an engine with per-connection pragmas/timeouts applied.

    SQLite (local/desktop, BE-24): foreign_keys=ON so ON DELETE
    CASCADE actually fires, WAL for file databases, and a busy
    timeout so concurrent writers wait instead of erroring.
    PostgreSQL: statement, lock and idle-in-transaction timeouts
    per connection (BE-23).
    """
    is_sqlite = _is_sqlite_url(database_url)
    engine_kwargs: dict = {"pool_pre_ping": True, "future": True, "echo": False}
    if not is_sqlite:
        engine_kwargs.update(
            pool_size=settings.DB_POOL_SIZE,
            max_overflow=settings.DB_MAX_OVERFLOW,
            pool_timeout=settings.DB_POOL_TIMEOUT_SECONDS,
            pool_recycle=settings.DB_POOL_RECYCLE_SECONDS,
        )
    built = create_engine(database_url, **engine_kwargs)

    if is_sqlite:
        wal = _is_sqlite_file_url(database_url)
        busy_timeout_ms = int(settings.SQLITE_BUSY_TIMEOUT_MS)

        @event.listens_for(built, "connect")
        def _apply_sqlite_pragmas(dbapi_connection, _record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
                if wal:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA synchronous=NORMAL")
            finally:
                cursor.close()
    else:

        @event.listens_for(built, "connect")
        def _apply_statement_timeout(dbapi_connection, _record) -> None:
            try:
                cursor = dbapi_connection.cursor()
                cursor.execute(
                    "SET statement_timeout = %s",
                    (settings.DB_STATEMENT_TIMEOUT_MS,),
                )
                cursor.execute(
                    "SET lock_timeout = %s",
                    (settings.DB_LOCK_TIMEOUT_MS,),
                )
                cursor.execute(
                    "SET idle_in_transaction_session_timeout = %s",
                    (settings.DB_IDLE_IN_TRANSACTION_TIMEOUT_MS,),
                )
                cursor.close()
            except Exception:
                logger.warning("Could not set DB timeouts on new connection")

    return built


_is_sqlite = _is_sqlite_url(settings.DATABASE_URL)
engine = build_engine(settings.DATABASE_URL)


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    class_=Session,
)


@event.listens_for(SessionLocal, "before_flush")
def _enforce_artifact_caps(session, _flush_context, _instances) -> None:
    """Per-run artifact ceiling + cumulative counter (H-04).

    Covers every Artifact insert through the app session factory,
    including direct ``Artifact(...)`` constructions. Artifacts whose
    meta carries a run_id share that run's ceiling; all artifacts
    increment the owner's storage counter (reconciled by maintenance).

    Known race (BE-23, documented not bounded-fixed): the ceiling
    check reads existing rows/files and the counter increments in
    the same flush, but two concurrent transactions for one owner
    can both pass the check before either commits, overshooting the
    per-run ceiling by at most the concurrent inserts; the counter
    can likewise lose an increment. Serializing here would mean
    locking the user row inside before_flush for every artifact
    insert, with lock-ordering/deadlock risk against flows that
    already hold session/run locks. The overshoot is bounded by
    MAX_RUN_ARTIFACT_BYTES checks at run admission plus the
    maintenance counter reconciliation, which recomputes usage from
    disk and flags over-quota owners; a strict fix needs a
    DB-level reservation row taken at run start.
    """
    from app.db.models import Artifact, Session as SessionModel, User

    for obj in list(session.new):
        if not isinstance(obj, Artifact) or not obj.file_path:
            continue
        try:
            size = Path(obj.file_path).stat().st_size
        except OSError:
            continue
        meta = obj.meta if isinstance(obj.meta, dict) else {}
        run_id = meta.get("run_id")
        if run_id:
            existing = 0
            rows = (
                session.query(Artifact)
                .filter(Artifact.session_id == obj.session_id)
                .all()
            )
            for row in rows:
                row_meta = row.meta if isinstance(row.meta, dict) else {}
                if str(row_meta.get("run_id")) == str(run_id) and row.file_path:
                    try:
                        existing += Path(row.file_path).stat().st_size
                    except OSError:
                        pass
            if existing + size > settings.MAX_RUN_ARTIFACT_BYTES:
                raise ValueError(
                    "Run artifact quota reached "
                    f"({existing + size} of {settings.MAX_RUN_ARTIFACT_BYTES} "
                    "bytes). Delete older artifacts before generating more."
                )
        owner = (
            session.query(SessionModel.user_id)
            .filter(SessionModel.id == obj.session_id)
            .scalar()
        )
        if owner:
            user = session.get(User, str(owner))
            if user is not None:
                user.storage_bytes_used = int(user.storage_bytes_used or 0) + size


def get_db():
    """FastAPI dependency: yields a DB session, closes it afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
