"""Add one-time Google OAuth state tracking.

Revision ID: f1c8a7d3e902
Revises: a91c6e4f2d70
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "f1c8a7d3e902"
down_revision: Union[str, None] = "a91c6e4f2d70"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "google_oauth_states",
        sa.Column("state_hash", sa.String(length=64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("state_hash", name="pk_google_oauth_states"),
    )
    op.create_index(
        "ix_google_oauth_states_expires_at",
        "google_oauth_states",
        ["expires_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_google_oauth_states_expires_at", table_name="google_oauth_states")
    op.drop_table("google_oauth_states")
