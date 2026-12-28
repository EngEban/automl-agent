"""Add users.pending_email for verified email changes.

Revision ID: a1b2c3d4e5f6
Revises: c4d8f2a61b93
"""
from alembic import op
import sqlalchemy as sa

revision = "a1b2c3d4e5f6"
down_revision = "c4d8f2a61b93"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("pending_email", sa.String(length=255), nullable=True))


def downgrade() -> None:
    op.drop_column("users", "pending_email")
