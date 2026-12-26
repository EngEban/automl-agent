"""Transactional email outbox with retries (M-01).

Handlers enqueue a row in the same transaction as the account
change; delivery happens in a Celery task (or the maintenance
pass) with exponential backoff, so request threads never block on
the mail provider and failures are retried, not swallowed.
Payloads (which contain one-time tokens) are Fernet-encrypted at
rest with a key derived from the server secret.
"""
from __future__ import annotations

import base64
import json
import logging
from datetime import datetime, timedelta, timezone

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from sqlalchemy import select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import EmailOutbox

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 5
_SENDERS = {
    "verification": "send_verification_email",
    "password_reset": "send_password_reset_email",
    "email_change": "send_email_change_email",
    "completion": "send_completion_email",
}


def _cipher() -> Fernet:
    derived = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"melyron-email-outbox-v1",
        info=b"email-outbox-payload",
    ).derive(settings.SECRET_KEY.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(derived))


def enqueue_email(db: DBSession, kind: str, recipient: str, payload: dict) -> str:
    """Insert an outbox row (caller commits with its transaction)."""
    if kind not in _SENDERS:
        raise ValueError(f"Unknown email kind: {kind}")
    row = EmailOutbox(
        kind=kind,
        recipient=recipient,
        payload_ciphertext=_cipher()
        .encrypt(json.dumps(payload).encode("utf-8"))
        .decode("ascii"),
        status="pending",
        next_attempt_at=datetime.now(timezone.utc),
    )
    db.add(row)
    db.flush()
    return str(row.id)


def _deliver(row: EmailOutbox) -> bool:
    from app.services import notification_service

    try:
        payload = json.loads(
            _cipher().decrypt(row.payload_ciphertext.encode("ascii")).decode()
        )
    except (InvalidToken, ValueError, UnicodeDecodeError):
        return False
    sender = getattr(notification_service, _SENDERS[row.kind])
    if row.kind == "completion":
        return bool(
            sender(
                row.recipient,
                str(payload.get("session_id", "")),
                str(payload.get("best_model", "")),
            )
        )
    return bool(sender(row.recipient, str(payload.get("token", ""))))


def dispatch_pending(db: DBSession, *, limit: int = 50) -> dict[str, int]:
    """Deliver due pending rows; retry failures with backoff."""
    now = datetime.now(timezone.utc)
    rows = db.scalars(
        select(EmailOutbox)
        .where(
            EmailOutbox.status == "pending",
            (EmailOutbox.next_attempt_at.is_(None))
            | (EmailOutbox.next_attempt_at <= now),
        )
        .order_by(EmailOutbox.created_at)
        .limit(limit)
        .with_for_update(skip_locked=True)
    ).all()
    counts = {"sent": 0, "retried": 0, "failed": 0}
    for row in rows:
        row.attempts += 1
        if _deliver(row):
            row.status = "sent"
            row.sent_at = now
            # Token payload is useless after delivery; erase it.
            row.payload_ciphertext = ""
            counts["sent"] += 1
        elif row.attempts >= MAX_ATTEMPTS:
            row.status = "failed"
            row.last_error = "delivery_failed"
            row.payload_ciphertext = ""
            counts["failed"] += 1
            logger.error(
                "Email outbox %s permanently failed after %d attempts",
                row.kind, row.attempts,
            )
        else:
            row.next_attempt_at = now + timedelta(
                minutes=min(60, 2**row.attempts)
            )
            row.last_error = "delivery_failed"
            counts["retried"] += 1
    db.commit()
    return counts
