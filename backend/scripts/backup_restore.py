#!/usr/bin/env python3
"""Official encrypted-backup verify/restore CLI (INF-H1).

Usage (passphrase only via environment, never argv):
    BACKUP_PASSPHRASE=... python backend/scripts/backup_restore.py \
        verify /backups/melyron-backup-....tar.enc
    BACKUP_PASSPHRASE=... python backend/scripts/backup_restore.py \
        restore /backups/melyron-backup-....tar.enc /isolated/restore-dir

Restore extracts database.dump + storage/ + manifest.json into an
empty isolated directory after verifying every manifest hash. For
PostgreSQL archives, load database.dump with pg_restore; for SQLite
archives it is the database file itself. See
docs/operations/RUNBOOKS.md for the full drill.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.backup_service import restore_backup, verify_backup  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="decrypt + hash-check only")
    verify.add_argument("archive")
    restore = sub.add_parser("restore", help="decrypt + verify + extract")
    restore.add_argument("archive")
    restore.add_argument("target_dir", help="empty isolated directory")
    args = parser.parse_args()
    passphrase = os.environ.get("BACKUP_PASSPHRASE", "")
    if not passphrase:
        parser.error("BACKUP_PASSPHRASE environment variable is required")
    if args.command == "verify":
        manifest = verify_backup(args.archive, passphrase)
    else:
        manifest = restore_backup(args.archive, passphrase, args.target_dir)
    print(json.dumps(
        {k: manifest.get(k) for k in
         ("created_at", "database", "alembic_head", "format_version")},
        indent=2,
    ))
    print(f"files: {len(manifest.get('files', {}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
