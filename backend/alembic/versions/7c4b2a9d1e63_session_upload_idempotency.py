"""Persist idempotency ownership and fingerprints for dataset uploads.

Revision ID: 7c4b2a9d1e63
Revises: e2a7c91d4f65
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "7c4b2a9d1e63"
down_revision: Union[str, None] = "e2a7c91d4f65"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "sessions",
        sa.Column("upload_idempotency_key", sa.String(length=36), nullable=True),
    )
    op.add_column(
        "sessions",
        sa.Column("upload_request_hash", sa.String(length=64), nullable=True),
    )
    op.create_check_constraint(
        "ck_sessions_upload_idempotency_pair",
        "sessions",
        "(upload_idempotency_key IS NULL AND upload_request_hash IS NULL) "
        "OR (upload_idempotency_key IS NOT NULL AND upload_request_hash IS NOT NULL)",
    )
    op.create_index(
        "uq_sessions_upload_idempotency_key",
        "sessions",
        ["upload_idempotency_key"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("uq_sessions_upload_idempotency_key", table_name="sessions")
    op.drop_constraint("ck_sessions_upload_idempotency_pair", "sessions", type_="check")
    op.drop_column("sessions", "upload_request_hash")
    op.drop_column("sessions", "upload_idempotency_key")
