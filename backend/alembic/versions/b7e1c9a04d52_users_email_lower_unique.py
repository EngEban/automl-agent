"""Case-insensitive unique email index (BE-42).

Revision ID: b7e1c9a04d52
Revises: a7c3e91b4d20

``users.email`` is unique as stored, and application code normalizes
to lowercase, but nothing at the database level stopped a direct
write (or a future code path) from creating ``User@x`` next to
``user@x`` — after which case-insensitive lookups are ambiguous.
This adds a unique index on ``lower(email)``.

Duplicate precheck: if case-insensitive duplicates already exist the
upgrade refuses with the duplicate-group count only (no addresses in
logs) — resolve them manually (merge/deactivate) and rerun. On
PostgreSQL the index is built CONCURRENTLY and an invalid leftover
from an interrupted build is dropped and rebuilt, so rerunning the
migration is safe. See docs/operations/RUNBOOKS.md (migration
recovery) for the operator procedure.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "b7e1c9a04d52"
down_revision: Union[str, None] = "a7c3e91b4d20"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_INDEX = "ux_users_email_lower"


def _duplicate_groups(bind) -> int:
    return int(bind.execute(sa.text(
        "SELECT COUNT(*) FROM ("
        "  SELECT lower(email) FROM users"
        "  GROUP BY lower(email) HAVING COUNT(*) > 1"
        ") AS dupes"
    )).scalar() or 0)


def upgrade() -> None:
    bind = op.get_bind()
    dupes = _duplicate_groups(bind)
    if dupes:
        raise RuntimeError(
            f"Cannot add {_INDEX}: {dupes} case-insensitive duplicate "
            "email group(s) exist in users. Resolve the duplicates "
            "(merge or deactivate the extra accounts) and rerun the "
            "migration. No addresses are printed here by design."
        )
    if bind.dialect.name == "postgresql":
        with op.get_context().autocommit_block():
            invalid = bind.execute(sa.text(
                "SELECT 1 FROM pg_index i"
                " JOIN pg_class c ON c.oid = i.indexrelid"
                " WHERE c.relname = :name AND NOT i.indisvalid"
            ), {"name": _INDEX}).scalar()
            if invalid:
                op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS "{_INDEX}"')
            op.execute(
                f'CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "{_INDEX}"'
                " ON users (lower(email))"
            )
    else:
        op.execute(
            f'CREATE UNIQUE INDEX IF NOT EXISTS "{_INDEX}"'
            " ON users (lower(email))"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        with op.get_context().autocommit_block():
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS "{_INDEX}"')
    else:
        op.execute(f'DROP INDEX IF EXISTS "{_INDEX}"')
