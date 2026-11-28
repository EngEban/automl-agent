"""Track explicit account deactivation separately from email verification.

Revision ID: a91c6e4f2d70
Revises: 7c4b2a9d1e63
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a91c6e4f2d70"
down_revision: Union[str, None] = "7c4b2a9d1e63"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("users", sa.Column("deactivated_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("users", "deactivated_at")
