"""Add explicit modality to sessions and model_versions.

Image classification reuses the existing Session / AnalysisRun /
Experiment / ModelVersion tables (detail in their JSON columns); the
explicit ``modality`` columns exist so filtering never scans JSON.
Existing rows are tabular by definition.

Revision ID: a7c3e91f2b04
Revises: f2a9c4d81b07
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a7c3e91f2b04"
down_revision: Union[str, None] = "f2a9c4d81b07"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("sessions") as batch:
        batch.add_column(
            sa.Column(
                "modality",
                sa.String(length=20),
                server_default=sa.text("'tabular'"),
                nullable=False,
            )
        )
        batch.create_check_constraint(
            "ck_sessions_modality", "modality IN ('tabular', 'image')"
        )
    op.create_index(
        "ix_sessions_user_modality", "sessions", ["user_id", "modality"], unique=False
    )

    with op.batch_alter_table("model_versions") as batch:
        batch.add_column(
            sa.Column(
                "modality",
                sa.String(length=20),
                server_default=sa.text("'tabular'"),
                nullable=False,
            )
        )
        batch.create_check_constraint(
            "ck_model_versions_modality", "modality IN ('tabular', 'image')"
        )
    op.create_index(
        "ix_model_versions_modality", "model_versions", ["modality"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_model_versions_modality", table_name="model_versions")
    with op.batch_alter_table("model_versions") as batch:
        batch.drop_constraint("ck_model_versions_modality", type_="check")
        batch.drop_column("modality")

    op.drop_index("ix_sessions_user_modality", table_name="sessions")
    with op.batch_alter_table("sessions") as batch:
        batch.drop_constraint("ck_sessions_modality", type_="check")
        batch.drop_column("modality")
