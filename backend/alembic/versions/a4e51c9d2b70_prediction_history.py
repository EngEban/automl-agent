"""Add private Playground prediction history snapshots."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a4e51c9d2b70"
down_revision: Union[str, None] = "f1c8a7d3e902"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "prediction_history_operations",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("user_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("operation_type", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("summary_json", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "operation_type IN ('single', 'comparison', 'batch')",
            name="ck_prediction_history_operation_type",
        ),
        sa.CheckConstraint(
            "status IN ('success', 'partial', 'failed')",
            name="ck_prediction_history_status",
        ),
        sa.CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name="ck_prediction_history_duration_nonnegative",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_prediction_history_owner_created",
        "prediction_history_operations",
        ["user_id", "created_at", "id"],
        unique=False,
    )

    op.create_table(
        "prediction_history_model_results",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("operation_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("model_version_ref", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("model_version", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("result_json", sa.JSON(), nullable=True),
        sa.Column("error_code", sa.String(length=50), nullable=True),
        sa.CheckConstraint(
            "status IN ('success', 'failed', 'cancelled')",
            name="ck_prediction_history_model_status",
        ),
        sa.CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name="ck_prediction_history_model_duration_nonnegative",
        ),
        sa.ForeignKeyConstraint(
            ["operation_id"],
            ["prediction_history_operations.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "operation_id",
            "position",
            name="uq_prediction_history_model_position",
        ),
    )
    op.create_index(
        "ix_prediction_history_model_ref_operation",
        "prediction_history_model_results",
        ["model_version_ref", "operation_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_prediction_history_model_ref_operation",
        table_name="prediction_history_model_results",
    )
    op.drop_table("prediction_history_model_results")
    op.drop_index(
        "ix_prediction_history_owner_created",
        table_name="prediction_history_operations",
    )
    op.drop_table("prediction_history_operations")
