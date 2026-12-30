"""Verify index definitions and canonicalize stored emails (audit Low).

Revision ID: e5f7a9b2c431
Revises: b7e1c9a04d52

The earlier index revisions (f9a2c7d41b03, b7e1c9a04d52) create with
``IF NOT EXISTS``, which silently accepts a pre-existing index of the
same name but a different definition (wrong column, missing UNIQUE,
missing ``lower(...)``). Applied history is preserved, so this new
revision verifies each index's actual definition and repairs a
mismatch by dropping and recreating it (CONCURRENTLY on PostgreSQL).

SQLite ``lower()`` folds ASCII only, while the application
normalizes emails with Unicode ``casefold()``; a stored
``Élise@example.com`` therefore escaped both the duplicate precheck
and the unique index. This revision checks duplicates with Python
casefold (count only in the error, no addresses) and canonicalizes
stored ``email``/``pending_email`` to the application's normalized
form, so canonical values are what the index and lookups see.
Residual SQLite limitation, by design: a direct SQL write of a
non-ASCII uppercase address can still bypass ``lower(email)``
uniqueness; application writes always casefold first. PostgreSQL
``lower()`` is Unicode-aware, and canonicalization runs there too
for consistency (casefold differs from lower, e.g. ß).

Downgrade is a no-op: the indexes belong to earlier revisions and
email canonicalization is not reversible.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "e5f7a9b2c431"
down_revision: Union[str, None] = "b7e1c9a04d52"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_EMAIL_INDEX = "ux_users_email_lower"
_PATH_INDEXES = (
    ("ix_sessions_source_path", "sessions", "source_path"),
    ("ix_artifacts_file_path", "artifacts", "file_path"),
    ("ix_model_versions_artifact_uri", "model_versions", "artifact_uri"),
)


def _normalize_sql(sql: str) -> str:
    return "".join(sql.lower().replace('"', "").replace("'", "").split())


def _table_exists(bind, table: str) -> bool:
    return sa.inspect(bind).has_table(table)


def _canonicalize_emails(bind) -> None:
    """Refuse casefold duplicates, then store normalized emails."""
    if not _table_exists(bind, "users"):
        return
    columns = {c["name"] for c in sa.inspect(bind).get_columns("users")}
    rows = bind.execute(sa.text("SELECT id, email FROM users")).all()
    seen: dict[str, int] = {}
    for _id, email in rows:
        if isinstance(email, str):
            key = email.strip().casefold()
            seen[key] = seen.get(key, 0) + 1
    dupes = sum(1 for count in seen.values() if count > 1)
    if dupes:
        raise RuntimeError(
            f"Cannot verify {_EMAIL_INDEX}: {dupes} case-insensitive "
            "duplicate email group(s) exist in users (Unicode "
            "casefold). Resolve the duplicates (merge or deactivate "
            "the extra accounts) and rerun the migration. No "
            "addresses are printed here by design."
        )
    for row_id, email in rows:
        if isinstance(email, str):
            normalized = email.strip().casefold()
            if normalized != email:
                bind.execute(
                    sa.text("UPDATE users SET email = :email WHERE id = :id"),
                    {"email": normalized, "id": row_id},
                )
    if "pending_email" in columns:
        pending = bind.execute(sa.text(
            "SELECT id, pending_email FROM users "
            "WHERE pending_email IS NOT NULL"
        )).all()
        for row_id, email in pending:
            if isinstance(email, str):
                normalized = email.strip().casefold()
                if normalized != email:
                    bind.execute(
                        sa.text(
                            "UPDATE users SET pending_email = :email "
                            "WHERE id = :id"
                        ),
                        {"email": normalized, "id": row_id},
                    )


def _sqlite_index_sql(bind, name: str) -> str | None:
    row = bind.execute(sa.text(
        "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = :name"
    ), {"name": name}).scalar()
    return row if isinstance(row, str) else None


def _repair_sqlite(bind) -> None:
    if _table_exists(bind, "users"):
        sql = _sqlite_index_sql(bind, _EMAIL_INDEX)
        expected = f"createuniqueindex{_EMAIL_INDEX}onusers(lower(email))"
        if sql is None or _normalize_sql(sql) != expected:
            op.execute(f'DROP INDEX IF EXISTS "{_EMAIL_INDEX}"')
            op.execute(
                f'CREATE UNIQUE INDEX "{_EMAIL_INDEX}" '
                "ON users (lower(email))"
            )
    for name, table, column in _PATH_INDEXES:
        if not _table_exists(bind, table):
            continue
        sql = _sqlite_index_sql(bind, name)
        expected = f"createindex{name}on{table}({column})"
        if sql is None or _normalize_sql(sql) != expected:
            op.execute(f'DROP INDEX IF EXISTS "{name}"')
            op.create_index(name, table, [column])


def _postgres_index_state(bind, name: str) -> tuple[str, bool] | None:
    row = bind.execute(sa.text(
        "SELECT pg_get_indexdef(i.indexrelid), i.indisvalid "
        "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
        "WHERE c.relname = :name"
    ), {"name": name}).first()
    if row is None:
        return None
    return str(row[0]), bool(row[1])


def _postgres_definition_ok(definition: str, *, unique: bool,
                            table: str, expression: str) -> bool:
    normalized = _normalize_sql(definition)
    # pg_get_indexdef renders e.g.
    # CREATE UNIQUE INDEX ux ON public.users USING btree (lower((email)::text))
    if unique != normalized.startswith("createuniqueindex"):
        return False
    if f"on{table}using" not in normalized and f".{table}using" not in normalized:
        return False
    collapsed = normalized.replace("::text", "")
    while "((" in collapsed or "))" in collapsed:
        collapsed = collapsed.replace("((", "(").replace("))", ")")
    return _normalize_sql(expression) in collapsed


def _repair_postgres(bind) -> None:
    checks = []
    if _table_exists(bind, "users"):
        checks.append((
            _EMAIL_INDEX, True, "users", "lower(email)",
            f'CREATE UNIQUE INDEX CONCURRENTLY "{_EMAIL_INDEX}" '
            "ON users (lower(email))",
        ))
    for name, table, column in _PATH_INDEXES:
        if _table_exists(bind, table):
            checks.append((
                name, False, table, f"({column})",
                f'CREATE INDEX CONCURRENTLY "{name}" ON {table} ({column})',
            ))
    with op.get_context().autocommit_block():
        for name, unique, table, expression, create_sql in checks:
            state = _postgres_index_state(bind, name)
            if state is not None:
                definition, valid = state
                if valid and _postgres_definition_ok(
                    definition, unique=unique, table=table,
                    expression=expression,
                ):
                    continue
                op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS "{name}"')
            op.execute(create_sql)


def upgrade() -> None:
    bind = op.get_bind()
    _canonicalize_emails(bind)
    if bind.dialect.name == "postgresql":
        _repair_postgres(bind)
    else:
        _repair_sqlite(bind)


def downgrade() -> None:
    # Verification/repair only; indexes belong to earlier revisions
    # and email canonicalization is not reversible.
    pass
