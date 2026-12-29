"""Refresh-response idempotency expiry (BE-19).

Revision ID: a7c3e91b4d20
Revises: f9a2c7d41b03

The stored encrypted refresh response contains a live refresh token
and was retained indefinitely. It now carries a short expiry; rows
with ciphertext but no expiry (pre-migration) are treated as expired
and cleared by maintenance / on next replay attempt.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "a7c3e91b4d20"
down_revision: Union[str, None] = "f9a2c7d41b03"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "refresh_sessions",
        sa.Column(
            "refresh_response_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("refresh_sessions", "refresh_response_expires_at")
