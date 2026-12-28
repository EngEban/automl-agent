"""Persist Advanced Feature Selection recommendation approval lifecycle."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e3f6a8c1d204"
down_revision: Union[str, None] = "d7e0f1a2b3c4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "feature_selection_recommendations",
        sa.Column("id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="pending", nullable=False),
        sa.Column(
            "schema_version",
            sa.String(length=100),
            server_default="melyron.feature_selection.recommendation.v2",
            nullable=False,
        ),
        sa.Column("request_mode", sa.String(length=20), nullable=False),
        sa.Column("request_json", sa.JSON(), nullable=False),
        sa.Column("request_digest", sa.String(length=64), nullable=False),
        sa.Column("context_digest", sa.String(length=64), nullable=False),
        sa.Column("proposed_configuration_json", sa.JSON(), nullable=True),
        sa.Column("policy_version", sa.String(length=100), nullable=True),
        sa.Column("policy_rule_id", sa.String(length=100), nullable=True),
        sa.Column("applicability_status", sa.String(length=20), nullable=False),
        sa.Column("applicability_reason", sa.Text(), nullable=False),
        sa.Column("decision_reason", sa.Text(), nullable=False),
        sa.Column("decision_inputs_json", sa.JSON(), nullable=False),
        sa.Column("planned_fallback_chain_json", sa.JSON(), nullable=False),
        sa.Column("estimated_transformed_width", sa.Integer(), nullable=True),
        sa.Column("dataset_fingerprint_algorithm", sa.String(length=100), nullable=False),
        sa.Column("dataset_fingerprint_status", sa.String(length=20), nullable=False),
        sa.Column("dataset_fingerprint_sha256", sa.String(length=64), nullable=True),
        sa.Column("dataset_fingerprint_reason", sa.String(length=200), nullable=True),
        sa.Column("dataset_row_count", sa.Integer(), nullable=False),
        sa.Column("dataset_column_count", sa.Integer(), nullable=False),
        sa.Column("idempotency_key_hash", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("approved_by", sa.Uuid(as_uuid=False), nullable=True),
        sa.Column("rejected_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("rejected_by", sa.Uuid(as_uuid=False), nullable=True),
        sa.Column("expired_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stale_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stale_reason", sa.String(length=100), nullable=True),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("training_run_id", sa.Uuid(as_uuid=False), nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'expired', 'stale', 'consumed')",
            name="ck_feature_selection_recommendations_status",
        ),
        sa.CheckConstraint(
            "(dataset_fingerprint_status = 'available' AND dataset_fingerprint_sha256 IS NOT NULL) "
            "OR (dataset_fingerprint_status = 'unavailable' AND dataset_fingerprint_sha256 IS NULL)",
            name="ck_feature_selection_recommendations_fingerprint",
        ),
        sa.CheckConstraint(
            "dataset_fingerprint_status IN ('available', 'unavailable')",
            name="ck_feature_selection_recommendations_fingerprint_status",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["approved_by"], ["users.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["rejected_by"], ["users.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            name="fk_feature_selection_recommendations_owned_session",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_feature_selection_recommendations_owner_session_status",
        "feature_selection_recommendations",
        ["user_id", "session_id", "status"],
    )
    op.create_index(
        "uq_feature_selection_recommendations_owner_idempotency",
        "feature_selection_recommendations",
        ["user_id", "idempotency_key_hash"],
        unique=True,
    )
    op.create_index(
        "ix_feature_selection_recommendations_expires_at",
        "feature_selection_recommendations",
        ["expires_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_feature_selection_recommendations_expires_at",
        table_name="feature_selection_recommendations",
    )
    op.drop_index(
        "uq_feature_selection_recommendations_owner_idempotency",
        table_name="feature_selection_recommendations",
    )
    op.drop_index(
        "ix_feature_selection_recommendations_owner_session_status",
        table_name="feature_selection_recommendations",
    )
    op.drop_table("feature_selection_recommendations")
