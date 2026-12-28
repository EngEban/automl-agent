"""Model-family identity columns, indexes, JSONB, per-user upload keys.

CR2-22: upload idempotency keys are unique per user, not globally.
CR2-24: experiments gain explicit task_type/target_column (backfilled
from config_json), family/run/artifact indexes, and JSON columns
become JSONB on PostgreSQL.

Revision ID: d4b6f8a2c913
Revises: c9e5a31b72d4
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "d4b6f8a2c913"
down_revision: Union[str, None] = "c9e5a31b72d4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _json_columns(bind):
    inspector = sa.inspect(bind)
    for table in inspector.get_table_names():
        for column in inspector.get_columns(table):
            if isinstance(column["type"], sa.JSON) and not str(
                column["type"]
            ).upper().startswith("JSONB"):
                yield table, column["name"]


def upgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    op.add_column("experiments", sa.Column("task_type", sa.String(50), nullable=True))
    op.add_column(
        "experiments", sa.Column("target_column", sa.String(255), nullable=True)
    )
    if dialect == "postgresql":
        op.execute(
            "UPDATE experiments SET "
            "task_type = LEFT(config_json->>'task_type', 50), "
            "target_column = LEFT(config_json->>'target', 255) "
            "WHERE config_json IS NOT NULL"
        )
    elif dialect == "sqlite":
        op.execute(
            "UPDATE experiments SET "
            "task_type = substr(json_extract(config_json, '$.task_type'), 1, 50), "
            "target_column = substr(json_extract(config_json, '$.target'), 1, 255) "
            "WHERE config_json IS NOT NULL"
        )
    op.create_index(
        "ix_experiments_session_family",
        "experiments",
        ["session_id", "task_type", "target_column"],
    )
    op.create_index(
        "ix_analysis_runs_requested_by_status",
        "analysis_runs",
        ["requested_by", "status"],
    )
    op.create_index(
        "ix_artifacts_session_type_created",
        "artifacts",
        ["session_id", "artifact_type", "created_at"],
    )

    # Per-user upload idempotency (CR2-22).
    op.drop_index("uq_sessions_upload_idempotency_key", table_name="sessions")
    op.create_index(
        "uq_sessions_user_upload_idempotency",
        "sessions",
        ["user_id", "upload_idempotency_key"],
        unique=True,
    )

    if dialect == "postgresql":
        from sqlalchemy.dialects import postgresql

        for table, column in list(_json_columns(bind)):
            op.alter_column(
                table,
                column,
                type_=postgresql.JSONB(),
                postgresql_using=f'"{column}"::jsonb',
            )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        inspector = sa.inspect(bind)
        for table in inspector.get_table_names():
            for column in inspector.get_columns(table):
                if str(column["type"]).upper().startswith("JSONB"):
                    op.alter_column(
                        table,
                        column["name"],
                        type_=sa.JSON(),
                        postgresql_using=f'"{column["name"]}"::json',
                    )
    op.drop_index("uq_sessions_user_upload_idempotency", table_name="sessions")
    op.create_index(
        "uq_sessions_upload_idempotency_key",
        "sessions",
        ["upload_idempotency_key"],
        unique=True,
    )
    op.drop_index("ix_artifacts_session_type_created", table_name="artifacts")
    op.drop_index(
        "ix_analysis_runs_requested_by_status", table_name="analysis_runs"
    )
    op.drop_index("ix_experiments_session_family", table_name="experiments")
    op.drop_column("experiments", "target_column")
    op.drop_column("experiments", "task_type")
