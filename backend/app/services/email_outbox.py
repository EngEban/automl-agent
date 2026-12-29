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
from sqlalchemy import or_, select, update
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


class _DummyEnqueueRollback(Exception):
    """Sentinel forcing the dummy-enqueue savepoint to roll back."""


def dummy_enqueue(db: DBSession, kind: str) -> None:
    """Outbox-shaped work that never sends (BE-32).

    Neutral auth responses (resend/reset for unknown or ineligible
    accounts) must cost about the same as the real enqueue path or
    timing enumerates accounts. This performs the same encryption +
    insert inside a savepoint, then rolls the savepoint back: no row
    persists and nothing is delivered. Best-effort: a failure here
    must never change the neutral response.
    """
    try:
        with db.begin_nested():
            enqueue_email(db, kind, "nobody@invalid", {"token": "dummy"})
            raise _DummyEnqueueRollback
    except _DummyEnqueueRollback:
        pass
    except Exception:
        logger.warning("Dummy email enqueue failed (kind=%s)", kind)


def _deliver_snapshot(kind: str, recipient: str, payload_ciphertext: str) -> bool:
    from app.services import notification_service

    try:
        payload = json.loads(
            _cipher().decrypt(payload_ciphertext.encode("ascii")).decode()
        )
    except (InvalidToken, ValueError, UnicodeDecodeError):
        return False
    sender = getattr(notification_service, _SENDERS[kind])
    if kind == "completion":
        return bool(
            sender(
                recipient,
                str(payload.get("session_id", "")),
                str(payload.get("best_model", "")),
            )
        )
    return bool(sender(recipient, str(payload.get("token", ""))))


def _deliver(row: EmailOutbox) -> bool:
    return _deliver_snapshot(row.kind, row.recipient, row.payload_ciphertext)


# BE-21: claim lease. A claimed row is status="sending" with
# next_attempt_at = lease expiry. Delivery happens outside any DB
# transaction/lock; each row is finalized in its own short update
# conditional on still holding the claim (status + attempt count).
# A process killed after the provider accepts but before finalize
# leaves the row "sending" until the lease expires, then it is
# redelivered exactly once more per kill — at-least-once with
# duplicates bounded to rows in flight at the kill, never a batch
# held under lock for the whole send loop.
CLAIM_LEASE_SECONDS = 300


def _claim_due(
    db: DBSession, *, limit: int, lease_seconds: int
) -> list[dict]:
    """Claim due rows in one short transaction; return snapshots."""
    now = datetime.now(timezone.utc)
    rows = db.scalars(
        select(EmailOutbox)
        .where(
            or_(
                EmailOutbox.status == "pending",
                EmailOutbox.status == "sending",
            ),
            (EmailOutbox.next_attempt_at.is_(None))
            | (EmailOutbox.next_attempt_at <= now),
        )
        .order_by(EmailOutbox.created_at)
        .limit(limit)
        .with_for_update(skip_locked=True)
    ).all()
    claims = []
    lease_until = now + timedelta(seconds=lease_seconds)
    for row in rows:
        row.status = "sending"
        row.attempts += 1
        row.next_attempt_at = lease_until
        claims.append({
            "id": str(row.id),
            "kind": row.kind,
            "recipient": row.recipient,
            "payload_ciphertext": row.payload_ciphertext,
            "attempts": row.attempts,
        })
    db.commit()
    return claims


def _finalize_claim(
    db: DBSession, claim: dict, delivered: bool
) -> str:
    """Per-row final update; returns sent|retried|failed|lost."""
    now = datetime.now(timezone.utc)
    values: dict = {}
    if delivered:
        outcome = "sent"
        values = {
            "status": "sent", "sent_at": now,
            # Token payload is useless after delivery; erase it.
            "payload_ciphertext": "", "next_attempt_at": None,
        }
    elif claim["attempts"] >= MAX_ATTEMPTS:
        outcome = "failed"
        values = {
            "status": "failed", "last_error": "delivery_failed",
            "payload_ciphertext": "", "next_attempt_at": None,
        }
    else:
        outcome = "retried"
        values = {
            "status": "pending",
            "next_attempt_at": now + timedelta(
                minutes=min(60, 2 ** claim["attempts"])
            ),
            "last_error": "delivery_failed",
        }
    result = db.execute(
        update(EmailOutbox)
        .where(
            EmailOutbox.id == claim["id"],
            EmailOutbox.status == "sending",
            EmailOutbox.attempts == claim["attempts"],
        )
        .values(**values)
    )
    db.commit()
    if int(result.rowcount or 0) != 1:
        return "lost"
    if outcome == "failed":
        logger.error(
            "Email outbox %s permanently failed after %d attempts",
            claim["kind"], claim["attempts"],
        )
    return outcome


def dispatch_pending(
    db: DBSession,
    *,
    limit: int = 50,
    lease_seconds: int = CLAIM_LEASE_SECONDS,
) -> dict[str, int]:
    """Claim, deliver and finalize one row at a time.

    BE-M5: claiming the whole batch up front started every row's
    300s lease at once, so a slow provider made later rows' leases
    expire mid-batch and a second dispatcher redelivered them.
    Claiming each row immediately before its send starts that row's
    lease at send time; the batch size no longer eats the lease.
    """
    counts = {"sent": 0, "retried": 0, "failed": 0}
    for _ in range(max(0, limit)):
        claims = _claim_due(db, limit=1, lease_seconds=lease_seconds)
        if not claims:
            break
        claim = claims[0]
        delivered = _deliver_snapshot(
            claim["kind"], claim["recipient"], claim["payload_ciphertext"]
        )
        outcome = _finalize_claim(db, claim, delivered)
        if outcome in counts:
            counts[outcome] += 1
    return counts
