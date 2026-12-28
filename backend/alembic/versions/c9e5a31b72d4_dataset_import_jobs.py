"""Add asynchronous dataset import jobs.

Revision ID: c9e5a31b72d4
Revises: b8d4f2a91c03
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "c9e5a31b72d4"
down_revision: Union[str, None] = "b8d4f2a91c03"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "dataset_import_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("modality", sa.String(length=20), nullable=False),
        sa.Column("source_kind", sa.String(length=30), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("progress_percent", sa.Integer(), nullable=False),
        sa.Column("message", sa.Text(), nullable=True),
        sa.Column("request_json", sa.JSON(), nullable=False),
        sa.Column("secret_ciphertext", sa.Text(), nullable=True),
        sa.Column("secret_key_version", sa.String(length=20), nullable=True),
        sa.Column("staged_path", sa.Text(), nullable=True),
        sa.Column("session_id", postgresql.UUID(as_uuid=False), nullable=True),
        sa.Column("task_id", sa.String(length=255), nullable=True),
        sa.Column("idempotency_key", sa.String(length=255), nullable=True),
        sa.Column("request_hash", sa.String(length=64), nullable=True),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(length=50), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("modality IN ('tabular', 'image')", name="ck_dataset_import_jobs_modality"),
        sa.CheckConstraint("status IN ('queued', 'running', 'cancelling', 'cancelled', 'failed', 'succeeded')", name="ck_dataset_import_jobs_status"),
        sa.CheckConstraint("progress_percent >= 0 AND progress_percent <= 100", name="ck_dataset_import_jobs_progress"),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "idempotency_key", name="uq_dataset_import_jobs_user_key"),
    )
    op.create_index("ix_dataset_import_jobs_task_id", "dataset_import_jobs", ["task_id"])
    op.create_index("ix_dataset_import_jobs_user_created", "dataset_import_jobs", ["user_id", "created_at"])
    op.create_index("ix_dataset_import_jobs_status", "dataset_import_jobs", ["status"])


def downgrade() -> None:
    op.drop_index("ix_dataset_import_jobs_status", table_name="dataset_import_jobs")
    op.drop_index("ix_dataset_import_jobs_user_created", table_name="dataset_import_jobs")
    op.drop_index("ix_dataset_import_jobs_task_id", table_name="dataset_import_jobs")
    op.drop_table("dataset_import_jobs")
