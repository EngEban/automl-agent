"""Add shared immutable dataset versions.

Revision ID: b8d4f2a91c03
Revises: a7c3e91f2b04
"""
from typing import Sequence, Union
import hashlib
import json
import uuid

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "b8d4f2a91c03"
down_revision: Union[str, None] = "a7c3e91f2b04"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "dataset_versions",
        sa.Column("id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("parent_version_id", postgresql.UUID(as_uuid=False), nullable=True),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("modality", sa.String(length=20), nullable=False),
        sa.Column("source_type", sa.String(length=50), nullable=False),
        sa.Column("source_path", sa.Text(), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("modality IN ('tabular', 'image')", name="ck_dataset_versions_modality"),
        sa.CheckConstraint("version_number > 0", name="ck_dataset_versions_number_positive"),
        sa.ForeignKeyConstraint(["parent_version_id"], ["dataset_versions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["session_id", "user_id"], ["sessions.id", "sessions.user_id"], name="fk_dataset_versions_owned_session", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id", "version_number", name="uq_dataset_versions_session_number"),
        sa.UniqueConstraint("id", "session_id", "user_id", name="uq_dataset_versions_id_session_user"),
    )
    op.create_index("ix_dataset_versions_session_id", "dataset_versions", ["session_id"])
    op.create_index("ix_dataset_versions_fingerprint", "dataset_versions", ["fingerprint"])
    op.create_index("ix_dataset_versions_session_created", "dataset_versions", ["session_id", "created_at"])
    op.create_index("ix_dataset_versions_parent", "dataset_versions", ["parent_version_id"])
    with op.batch_alter_table("sessions") as batch:
        batch.add_column(sa.Column("current_dataset_version_id", postgresql.UUID(as_uuid=False), nullable=True))
        batch.create_foreign_key("fk_sessions_current_dataset_version", "dataset_versions", ["current_dataset_version_id"], ["id"], ondelete="SET NULL")
    op.create_index("ix_sessions_current_dataset_version_id", "sessions", ["current_dataset_version_id"])
    for table in ("analysis_runs", "experiments"):
        with op.batch_alter_table(table) as batch:
            batch.add_column(sa.Column("dataset_version_id", postgresql.UUID(as_uuid=False), nullable=True))
            batch.create_foreign_key(f"fk_{table}_dataset_version", "dataset_versions", ["dataset_version_id"], ["id"], ondelete="SET NULL")
        op.create_index(f"ix_{table}_dataset_version_id", table, ["dataset_version_id"])

    bind = op.get_bind()
    result = bind.execute(sa.text(
        "SELECT id, user_id, modality, source_type, source_path, target_column, task_type, dataset_meta, notes FROM sessions"
    ))
    if result is None:  # offline SQL generation; backfill runs online only
        return
    sessions = result.mappings().all()
    for row in sessions:
        meta = row["dataset_meta"] or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except ValueError:
                meta = {}
        image = meta.get("image") if isinstance(meta, dict) else {}
        fingerprint = image.get("dataset_fingerprint") if isinstance(image, dict) else None
        if not (isinstance(fingerprint, str) and len(fingerprint) == 64):
            fingerprint = hashlib.sha256(json.dumps({
                "modality": row["modality"], "source_type": row["source_type"],
                "source_path": row["source_path"], "target_column": row["target_column"],
                "task_type": row["task_type"], "dataset_meta": meta,
            }, sort_keys=True, default=str).encode()).hexdigest()
        version_id = str(uuid.uuid4())
        bind.execute(sa.text(
            "INSERT INTO dataset_versions (id, session_id, user_id, parent_version_id, version_number, modality, source_type, source_path, fingerprint, metadata_json) "
            "VALUES (:id, :session_id, :user_id, NULL, 1, :modality, :source_type, :source_path, :fingerprint, :metadata)"
        ), {
            "id": version_id, "session_id": str(row["id"]), "user_id": str(row["user_id"]),
            "modality": row["modality"], "source_type": row["source_type"],
            "source_path": row["source_path"], "fingerprint": fingerprint,
            "metadata": json.dumps({"dataset_meta": meta, "notes": row["notes"], "backfilled": True}),
        })
        bind.execute(sa.text("UPDATE sessions SET current_dataset_version_id=:vid WHERE id=:sid"),
                     {"vid": version_id, "sid": str(row["id"])})
        bind.execute(sa.text("UPDATE analysis_runs SET dataset_version_id=:vid WHERE session_id=:sid"),
                     {"vid": version_id, "sid": str(row["id"])})
        bind.execute(sa.text("UPDATE experiments SET dataset_version_id=:vid WHERE session_id=:sid"),
                     {"vid": version_id, "sid": str(row["id"])})


def downgrade() -> None:
    for table in ("experiments", "analysis_runs"):
        op.drop_index(f"ix_{table}_dataset_version_id", table_name=table)
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(f"fk_{table}_dataset_version", type_="foreignkey")
            batch.drop_column("dataset_version_id")
    op.drop_index("ix_sessions_current_dataset_version_id", table_name="sessions")
    with op.batch_alter_table("sessions") as batch:
        batch.drop_constraint("fk_sessions_current_dataset_version", type_="foreignkey")
        batch.drop_column("current_dataset_version_id")
    op.drop_index("ix_dataset_versions_parent", table_name="dataset_versions")
    op.drop_index("ix_dataset_versions_session_created", table_name="dataset_versions")
    op.drop_index("ix_dataset_versions_fingerprint", table_name="dataset_versions")
    op.drop_index("ix_dataset_versions_session_id", table_name="dataset_versions")
    op.drop_table("dataset_versions")
