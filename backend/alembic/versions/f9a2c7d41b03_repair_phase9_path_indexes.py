"""Phase 9: indexes for candidate-scoped path cross-references (P-03).

Revision ID: f9a2c7d41b03
Revises: e8a1c4f07b52

Session-deletion previews now query only the candidate paths of the
session being deleted instead of scanning every path on the
platform; these indexes make the exact-match lookup indexed. On
PostgreSQL the indexes are built CONCURRENTLY so the migration does
not lock the tables against writes.

BE-43 (rerun safety, applied semantics unchanged): this revision is
already applied in deployed databases, so the index set and names
must not change. The only change is idempotency — ``IF NOT EXISTS``
on create/drop, and an invalid index left behind by an interrupted
``CREATE INDEX CONCURRENTLY`` is detected (``pg_index.indisvalid``),
dropped concurrently, and rebuilt instead of being silently skipped
by ``IF NOT EXISTS``. Recovery procedure for operators:
docs/operations/RUNBOOKS.md (migration recovery).
"""
from typing import Sequence, Union

import sqlalchemy as sa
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


def _drop_invalid_postgres_indexes(bind) -> None:
    """Drop invalid leftovers of interrupted concurrent builds."""
    for name, _table, _columns in _INDEXES:
        invalid = bind.execute(sa.text(
            "SELECT 1 FROM pg_index i"
            " JOIN pg_class c ON c.oid = i.indexrelid"
            " WHERE c.relname = :name AND NOT i.indisvalid"
        ), {"name": name}).scalar()
        if invalid:
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS "{name}"')


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        # CREATE INDEX CONCURRENTLY cannot run inside a transaction.
        with op.get_context().autocommit_block():
            _drop_invalid_postgres_indexes(bind)
            for name, table, columns in _INDEXES:
                op.create_index(
                    name, table, columns,
                    postgresql_concurrently=True,
                    if_not_exists=True,
                )
    else:
        for name, table, columns in _INDEXES:
            op.create_index(name, table, columns, if_not_exists=True)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        with op.get_context().autocommit_block():
            for name, table, _columns in reversed(_INDEXES):
                op.drop_index(
                    name, table_name=table,
                    postgresql_concurrently=True,
                    if_exists=True,
                )
    else:
        for name, table, _columns in reversed(_INDEXES):
            op.drop_index(name, table_name=table, if_exists=True)
