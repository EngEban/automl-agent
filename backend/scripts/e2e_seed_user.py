"""Seed the verified product-workflow account in the disposable E2E DB.

INF-1: registration always requires email verification before login,
so the product-journey spec can never complete with a freshly
registered account. This one-shot seeder creates (or refreshes) a
single active/verified user from ``E2E_SEEDED_EMAIL`` /
``E2E_SEEDED_PASSWORD`` so CI can run the journey for real instead
of skipping it as a pass.

Fail-closed: the E2E isolation guard must pass first, so this can
only ever write to the dedicated e2e-postgres/melyron_e2e database.
The password is generated per environment (CI / scripts/e2e) and is
never committed; re-running with a new password rotates the account.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from e2e_guard import validate_e2e_environment  # noqa: E402


def main() -> int:
    validate_e2e_environment()

    email = os.getenv("E2E_SEEDED_EMAIL", "").strip()
    password = os.getenv("E2E_SEEDED_PASSWORD", "")
    if not email or not 16 <= len(password.encode("utf-8")) <= 72:
        raise SystemExit(
            "E2E seed refused: set E2E_SEEDED_EMAIL and an "
            "E2E_SEEDED_PASSWORD of 16-72 bytes (the login limit)."
        )

    from app.db.models import User
    from app.db.session import SessionLocal
    from app.services.auth_service import get_password_hash
    from app.utils.emails import normalize_email

    normalized = normalize_email(email)
    with SessionLocal() as db:
        user = db.query(User).filter(User.email == normalized).first()
        if user is None:
            user = User(email=normalized)
            db.add(user)
        # is_active is the email-verified gate login checks.
        user.hashed_password = get_password_hash(password)
        user.is_active = True
        user.deactivated_at = None
        user.deletion_scheduled_at = None
        db.commit()
    print(f"E2E seeded verified user: {normalized}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
