"""Phase 9: indexes for candidate-scoped path cross-references (P-03).

Revision ID: f9a2c7d41b03
Revises: e8a1c4f07b52

Session-deletion previews now query only the candidate paths of the
session being deleted instead of scanning every path on the
platform; these indexes make the exact-match lookup indexed. On
PostgreSQL the indexes are built CONCURRENTLY so the migration does
not lock the tables against writes.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "f9a2c7d41b03"
down_revision: Union[str, None] = "e8a1c4f07b52"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_INDEXES = (
    ("ix_sessions_source_path", "sessions", ["source_path"]),
    ("ix_artifacts_file_path", "artifacts", ["file_path"]),
    ("ix_model_versions_artifact_uri", "model_versions", ["artifact_uri"]),
)


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        # CREATE INDEX CONCURRENTLY cannot run inside a transaction.
        with op.get_context().autocommit_block():
            for name, table, columns in _INDEXES:
                op.create_index(
                    name, table, columns, postgresql_concurrently=True
                )
    else:
        for name, table, columns in _INDEXES:
            op.create_index(name, table, columns)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        with op.get_context().autocommit_block():
            for name, table, _columns in reversed(_INDEXES):
                op.drop_index(
                    name, table_name=table, postgresql_concurrently=True
                )
    else:
        for name, table, _columns in reversed(_INDEXES):
            op.drop_index(name, table_name=table)
