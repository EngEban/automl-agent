"""Disposable backup/restore drill for a SQLite DB + storage directory.

This is a *verification tool*, not production backup infrastructure:
it proves that a database file plus its artifact storage tree can be
copied, checksummed, restored into a fresh location, and verified
(row counts per table + SHA-256 of every file). Production PostgreSQL
backup remains `pg_dump` per docs/operations/RUNBOOKS.md; run this
drill against disposable copies only. It refuses to restore over a
non-empty target and never touches paths it was not given.

Usage:
    python scripts/backup_restore_drill.py drill
    python scripts/backup_restore_drill.py backup --db app.db --storage storage --out backup-dir
    python scripts/backup_restore_drill.py restore --backup backup-dir --db restored.db --storage restored-storage
    python scripts/backup_restore_drill.py verify --backup backup-dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

MANIFEST_NAME = "manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _table_counts(db_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        for table in tables:
            counts[table] = int(
                conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            )
    return counts


def backup(db_path: Path, storage_dir: Path, out_dir: Path) -> dict:
    if not db_path.is_file():
        raise SystemExit(f"database file not found: {db_path}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"backup output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use SQLite's online backup API for a consistent copy.
    dest_db = out_dir / "database.sqlite3"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as source:
        with sqlite3.connect(dest_db) as dest:
            source.backup(dest)
    files: dict[str, str] = {"database.sqlite3": _sha256(dest_db)}
    if storage_dir.is_dir():
        for path in sorted(storage_dir.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(storage_dir)
            target = out_dir / "storage" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            files[f"storage/{relative.as_posix()}"] = _sha256(target)
    manifest = {
        "version": 1,
        "table_counts": _table_counts(dest_db),
        "files": files,
    }
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def verify(backup_dir: Path) -> dict:
    manifest_path = backup_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise SystemExit(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for relative, expected in sorted(manifest["files"].items()):
        path = backup_dir / relative
        if not path.is_file():
            problems.append(f"missing: {relative}")
        elif _sha256(path) != expected:
            problems.append(f"checksum mismatch: {relative}")
    db_path = backup_dir / "database.sqlite3"
    if db_path.is_file():
        actual = _table_counts(db_path)
        if actual != manifest["table_counts"]:
            problems.append(f"table counts differ: {actual} != {manifest['table_counts']}")
    if problems:
        raise SystemExit("verification failed:\n" + "\n".join(problems))
    return manifest


def restore(backup_dir: Path, db_path: Path, storage_dir: Path) -> dict:
    manifest = verify(backup_dir)
    if db_path.exists():
        raise SystemExit(f"refusing to overwrite existing database: {db_path}")
    if storage_dir.exists() and any(storage_dir.iterdir()):
        raise SystemExit(f"refusing to restore into non-empty storage: {storage_dir}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(backup_dir / "database.sqlite3", db_path)
    source_storage = backup_dir / "storage"
    if source_storage.is_dir():
        shutil.copytree(source_storage, storage_dir, dirs_exist_ok=True)
    else:
        storage_dir.mkdir(parents=True, exist_ok=True)
    # Verify the restored copy, not just the backup.
    restored_counts = _table_counts(db_path)
    if restored_counts != manifest["table_counts"]:
        raise SystemExit(f"restored table counts differ: {restored_counts}")
    for relative, expected in sorted(manifest["files"].items()):
        if relative == "database.sqlite3":
            actual_path = db_path
        else:
            actual_path = storage_dir / relative.removeprefix("storage/")
        if not actual_path.is_file() or _sha256(actual_path) != expected:
            raise SystemExit(f"restored file failed verification: {relative}")
    return manifest


def drill() -> dict:
    """Create disposable data, back it up, restore elsewhere, verify."""
    with tempfile.TemporaryDirectory(prefix="melyron-backup-drill-") as tmp:
        root = Path(tmp)
        db_path = root / "live" / "app.sqlite3"
        storage = root / "live" / "storage"
        (storage / "sessions" / "s1").mkdir(parents=True)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT)")
            conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, user_id TEXT)")
            conn.executemany(
                "INSERT INTO users VALUES (?, ?)",
                [("u1", "a@example.test"), ("u2", "b@example.test")],
            )
            conn.execute("INSERT INTO sessions VALUES ('s1', 'u1')")
        (storage / "sessions" / "s1" / "raw.pkl").write_bytes(b"dataset-bytes")
        (storage / "sessions" / "s1" / "raw.pkl.sig.json").write_text(
            '{"kind": "dataset_cache"}', encoding="utf-8"
        )
        manifest = backup(db_path, storage, root / "backup")
        restored = restore(
            root / "backup",
            root / "restored" / "app.sqlite3",
            root / "restored" / "storage",
        )
        assert restored["table_counts"] == {"sessions": 1, "users": 2}
        assert len(manifest["files"]) == 3
        return {
            "status": "ok",
            "table_counts": restored["table_counts"],
            "files_verified": len(restored["files"]),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("drill")
    p_backup = sub.add_parser("backup")
    p_backup.add_argument("--db", required=True)
    p_backup.add_argument("--storage", required=True)
    p_backup.add_argument("--out", required=True)
    p_restore = sub.add_parser("restore")
    p_restore.add_argument("--backup", required=True)
    p_restore.add_argument("--db", required=True)
    p_restore.add_argument("--storage", required=True)
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--backup", required=True)
    args = parser.parse_args(argv)
    if args.command == "drill":
        result = drill()
    elif args.command == "backup":
        result = backup(Path(args.db), Path(args.storage), Path(args.out))
    elif args.command == "restore":
        result = restore(Path(args.backup), Path(args.db), Path(args.storage))
    else:
        result = verify(Path(args.backup))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
