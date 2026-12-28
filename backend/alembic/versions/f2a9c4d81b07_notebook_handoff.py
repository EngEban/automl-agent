"""Add notebook handoff provider connections, records, and OAuth states.

Revision ID: f2a9c4d81b07
Revises: a1b2c3d4e5f6
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "f2a9c4d81b07"
down_revision: Union[str, None] = "a1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "notebook_provider_connections",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("user_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("provider", sa.String(length=20), nullable=False),
        sa.Column("secret_ciphertext", sa.Text(), nullable=False),
        sa.Column("secret_key_version", sa.String(length=16), nullable=False),
        sa.Column("account_hint", sa.String(length=255), nullable=True),
        sa.Column("scopes", sa.String(length=512), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "provider IN ('google_drive', 'kaggle')",
            name="ck_notebook_provider_connections_provider",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"],
            name="fk_notebook_provider_connections_user_id_users",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_notebook_provider_connections"),
        sa.UniqueConstraint(
            "user_id", "provider",
            name="uq_notebook_provider_connections_user_provider",
        ),
    )
    op.create_index(
        "ix_notebook_provider_connections_user_id",
        "notebook_provider_connections",
        ["user_id"],
        unique=False,
    )

    op.create_table(
        "notebook_handoff_records",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("user_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("run_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("provider", sa.String(length=20), nullable=False),
        sa.Column("external_id", sa.String(length=512), nullable=False),
        sa.Column("external_url", sa.String(length=2048), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "provider IN ('colab', 'kaggle')",
            name="ck_notebook_handoff_records_provider",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"],
            name="fk_notebook_handoff_records_user_id_users",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["analysis_runs.id"],
            name="fk_notebook_handoff_records_run_id_analysis_runs",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_notebook_handoff_records"),
        sa.UniqueConstraint(
            "user_id", "run_id", "provider",
            name="uq_notebook_handoff_records_user_run_provider",
        ),
    )
    op.create_index(
        "ix_notebook_handoff_records_user_id",
        "notebook_handoff_records",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        "ix_notebook_handoff_records_run_id",
        "notebook_handoff_records",
        ["run_id"],
        unique=False,
    )

    op.create_table(
        "notebook_oauth_states",
        sa.Column("state_hash", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("code_verifier_ciphertext", sa.Text(), nullable=False),
        sa.Column("code_verifier_key_version", sa.String(length=16), nullable=False),
        sa.Column("return_to", sa.String(length=512), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"],
            name="fk_notebook_oauth_states_user_id_users",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("state_hash", name="pk_notebook_oauth_states"),
    )
    op.create_index(
        "ix_notebook_oauth_states_expires_at",
        "notebook_oauth_states",
        ["expires_at"],
        unique=False,
    )
    op.create_index(
        "ix_notebook_oauth_states_user_id",
        "notebook_oauth_states",
        ["user_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_notebook_oauth_states_user_id", table_name="notebook_oauth_states"
    )
    op.drop_index(
        "ix_notebook_oauth_states_expires_at", table_name="notebook_oauth_states"
    )
    op.drop_table("notebook_oauth_states")
    op.drop_index(
        "ix_notebook_handoff_records_run_id", table_name="notebook_handoff_records"
    )
    op.drop_index(
        "ix_notebook_handoff_records_user_id", table_name="notebook_handoff_records"
    )
    op.drop_table("notebook_handoff_records")
    op.drop_index(
        "ix_notebook_provider_connections_user_id",
        table_name="notebook_provider_connections",
    )
    op.drop_table("notebook_provider_connections")
