"""Security audit log writer (M-06). Ids/event names only, no PII."""
from __future__ import annotations

import logging

from sqlalchemy.orm import Session as DBSession

from app.db.models import AuditLog

logger = logging.getLogger(__name__)


def record_audit(
    db: DBSession,
    event: str,
    *,
    actor_user_id: str | None = None,
    target: str | None = None,
    detail: dict | None = None,
    commit: bool = False,
) -> None:
    """Best-effort audit row; never breaks the audited operation.

    BE-45/BE-23: the insert runs in a SAVEPOINT. The old code called
    ``db.rollback()`` on failure, discarding the caller's whole
    transaction (including the audited change itself when audit ran
    before commit). Now only the audit insert is rolled back.
    """
    try:
        with db.begin_nested():
            db.add(
                AuditLog(
                    actor_user_id=str(actor_user_id) if actor_user_id else None,
                    event=event[:64],
                    target=(target or None) and str(target)[:128],
                    detail_json=detail,
                )
            )
            db.flush()
    except Exception as exc:  # audit must not take down auth flows
        logger.warning("Audit write failed (error_type=%s)", type(exc).__name__)
        return
    if commit:
        db.commit()
