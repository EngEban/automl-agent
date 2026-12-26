"""One-time scrub of legacy plaintext secrets in stored source provenance.

Rows created before the signed-URL hardening may still hold a full
signed URL (userinfo and/or query string) in ``sessions.source_path``
or ``dataset_versions.source_path``, and legacy JSON snapshots may
embed sensitive keys or signed URLs.  New writes are already
sanitised at the CRUD/service layer; this script cleans what is
already stored.

Safety properties:
- Dry-run by default: reports counts only, never prints stored values.
- ``--apply`` performs every update in a single transaction.
- Idempotent: sanitised values are fixed points, so re-running is a
  no-op and safe after a partial/failed attempt (the transaction
  either commits whole or not at all).
- Local filesystem paths pass through untouched; only http(s) URLs
  lose userinfo/query/fragment, matching ``sanitize_source_path``.

Usage:
    DATABASE_URL=... python scripts/scrub_legacy_source_paths.py
    DATABASE_URL=... python scripts/scrub_legacy_source_paths.py --apply

Take a database backup first (see docs/operations/RUNBOOKS.md).
Note: scrubbing a signed URL removes the only stored copy of its
signature; a legacy URL session that has not downloaded its data yet
will need the user to re-supply the link.  That is the intended
trade-off: a live credential must not sit in plaintext at rest.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import create_engine, text  # noqa: E402

from app.core.source_url import sanitize_source_path, scrub_sensitive  # noqa: E402

_PATH_TABLES = ("sessions", "dataset_versions")
_JSON_COLUMNS = (
    ("sessions", "dataset_meta"),
    ("dataset_versions", "metadata_json"),
    ("dataset_import_jobs", "request_json"),
)


def _existing_tables(conn) -> set[str]:
    if conn.dialect.name == "sqlite":
        return {
            row[0]
            for row in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            )
        }
    rows = conn.execute(
        text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = current_schema()"
        )
    ).scalars()
    return set(rows)


def scrub(engine, *, apply: bool) -> dict[str, int]:
    """Return per-target counts of rows that need (or received) scrubbing."""
    counts: dict[str, int] = {}
    with engine.begin() as conn:
        tables = _existing_tables(conn)
        for table in _PATH_TABLES:
            if table not in tables:
                counts[f"{table}.source_path"] = 0
                continue
            changed = 0
            rows = conn.execute(
                text(f"SELECT id, source_path FROM {table}")  # fixed identifiers
            ).fetchall()
            for row_id, value in rows:
                cleaned = sanitize_source_path(value)
                if cleaned != value:
                    changed += 1
                    if apply:
                        conn.execute(
                            text(
                                f"UPDATE {table} SET source_path = :v WHERE id = :id"
                            ),
                            {"v": cleaned, "id": row_id},
                        )
            counts[f"{table}.source_path"] = changed
        for table, column in _JSON_COLUMNS:
            key = f"{table}.{column}"
            if table not in tables:
                counts[key] = 0
                continue
            changed = 0
            rows = conn.execute(
                text(f"SELECT id, {column} FROM {table}")  # fixed identifiers
            ).fetchall()
            for row_id, value in rows:
                if isinstance(value, str):
                    try:
                        value = json.loads(value)
                    except ValueError:
                        continue
                if not isinstance(value, (dict, list)):
                    continue
                cleaned = scrub_sensitive(value)
                if cleaned != value:
                    changed += 1
                    if apply:
                        conn.execute(
                            text(f"UPDATE {table} SET {column} = :v WHERE id = :id"),
                            {"v": _json(cleaned, conn), "id": row_id},
                        )
            counts[key] = changed
        if not apply:
            conn.rollback()
    return counts


def _json(value, conn):
    if conn.dialect.name == "sqlite":
        return json.dumps(value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the scrubbed values (default: dry-run counts only)",
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL", ""),
        help="defaults to the DATABASE_URL environment variable",
    )
    args = parser.parse_args()
    if not args.database_url:
        parser.error("DATABASE_URL is required (env or --database-url)")
    engine = create_engine(args.database_url)
    counts = scrub(engine, apply=args.apply)
    mode = "applied" if args.apply else "dry-run (no writes)"
    print(f"scrub_legacy_source_paths: {mode}")
    for target, count in counts.items():
        print(f"  {target}: {count} row(s)")
    print(f"  total: {sum(counts.values())} row(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
