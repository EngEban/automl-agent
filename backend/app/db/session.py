"""SQLAlchemy engine and session factory (pool-bounded, M-05)."""
from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.config.settings import settings

logger = logging.getLogger(__name__)

_is_sqlite = settings.DATABASE_URL.startswith("sqlite")
_engine_kwargs: dict = {"pool_pre_ping": True, "future": True, "echo": False}
if not _is_sqlite:
    _engine_kwargs.update(
        pool_size=settings.DB_POOL_SIZE,
        max_overflow=settings.DB_MAX_OVERFLOW,
        pool_timeout=settings.DB_POOL_TIMEOUT_SECONDS,
        pool_recycle=settings.DB_POOL_RECYCLE_SECONDS,
    )
engine = create_engine(settings.DATABASE_URL, **_engine_kwargs)


@event.listens_for(engine, "connect")
def _apply_statement_timeout(dbapi_connection, _record) -> None:
    if _is_sqlite:
        return
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute(
            "SET statement_timeout = %s", (settings.DB_STATEMENT_TIMEOUT_MS,)
        )
        cursor.close()
    except Exception:
        logger.warning("Could not set statement_timeout on new connection")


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
