"""Add owner-scoped dataset session recent usage state."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b6c7d8e9f012"
down_revision: Union[str, None] = "a4e51c9d2b70"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "session_recent_usage",
        sa.Column("user_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("session_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("dismissed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_session_recent_usage_user",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            name="fk_session_recent_usage_owned_session",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "user_id",
            "session_id",
            name="pk_session_recent_usage",
        ),
    )
    op.create_index(
        "ix_session_recent_usage_owner_last_used",
        "session_recent_usage",
        ["user_id", "last_used_at", "session_id"],
        unique=False,
    )
    op.execute(
        sa.text(
            """
            INSERT INTO session_recent_usage (user_id, session_id, last_used_at)
            SELECT requested_by, session_id, MAX(updated_at)
            FROM analysis_runs
            GROUP BY requested_by, session_id
            """
        )
    )


def downgrade() -> None:
    op.drop_index(
        "ix_session_recent_usage_owner_last_used",
        table_name="session_recent_usage",
    )
    op.drop_table("session_recent_usage")
