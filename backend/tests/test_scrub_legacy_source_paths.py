"""Regression tests for the legacy source_path scrub script."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import sqlalchemy as sa

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "scrub_legacy_source_paths.py"
)
_spec = importlib.util.spec_from_file_location("scrub_legacy", _SCRIPT)
scrub_legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scrub_legacy)

SIGNED = "https://user:pass@example.com/data.csv?token=abc123&sig=xyz#frag"
CLEAN = "https://example.com/data.csv"


def _engine(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path}/scrub.db")
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "CREATE TABLE sessions (id TEXT PRIMARY KEY, "
                "source_path TEXT, dataset_meta JSON)"
            )
        )
        conn.execute(
            sa.text(
                "CREATE TABLE dataset_versions (id TEXT PRIMARY KEY, "
                "source_path TEXT, metadata_json JSON)"
            )
        )
        conn.execute(
            sa.text(
                "CREATE TABLE dataset_import_jobs (id TEXT PRIMARY KEY, "
                "request_json JSON)"
            )
        )
        conn.execute(
            sa.text("INSERT INTO sessions VALUES (:i, :p, :m)"),
            [
                {"i": "s1", "p": SIGNED, "m": json.dumps({"url": SIGNED, "api_key": "k"})},
                {"i": "s2", "p": "/data/local/file.csv", "m": json.dumps({"rows": 3})},
                {"i": "s3", "p": CLEAN, "m": json.dumps({})},
            ],
        )
        conn.execute(
            sa.text("INSERT INTO dataset_versions VALUES (:i, :p, :m)"),
            [{"i": "v1", "p": SIGNED, "m": json.dumps({"source": SIGNED})}],
        )
        conn.execute(
            sa.text("INSERT INTO dataset_import_jobs VALUES (:i, :m)"),
            [{"i": "j1", "m": json.dumps({"url": SIGNED, "password": "p"})}],
        )
    return engine


def _rows(engine, sql):
    with engine.connect() as conn:
        return conn.execute(sa.text(sql)).fetchall()


def test_dry_run_counts_without_writing(tmp_path):
    engine = _engine(tmp_path)
    counts = scrub_legacy.scrub(engine, apply=False)
    assert counts["sessions.source_path"] == 1
    assert counts["dataset_versions.source_path"] == 1
    assert counts["sessions.dataset_meta"] == 1
    assert counts["dataset_versions.metadata_json"] == 1
    assert counts["dataset_import_jobs.request_json"] == 1
    assert _rows(engine, "SELECT source_path FROM sessions WHERE id='s1'")[0][0] == SIGNED


def test_apply_scrubs_and_is_idempotent(tmp_path):
    engine = _engine(tmp_path)
    scrub_legacy.scrub(engine, apply=True)
    assert _rows(engine, "SELECT source_path FROM sessions WHERE id='s1'")[0][0] == CLEAN
    assert (
        _rows(engine, "SELECT source_path FROM sessions WHERE id='s2'")[0][0]
        == "/data/local/file.csv"
    )
    assert (
        _rows(engine, "SELECT source_path FROM dataset_versions WHERE id='v1'")[0][0]
        == CLEAN
    )
    meta = json.loads(_rows(engine, "SELECT dataset_meta FROM sessions WHERE id='s1'")[0][0])
    assert meta == {"url": CLEAN}
    job = json.loads(
        _rows(engine, "SELECT request_json FROM dataset_import_jobs WHERE id='j1'")[0][0]
    )
    assert job == {"url": CLEAN}
    # Second run is a no-op everywhere.
    assert all(v == 0 for v in scrub_legacy.scrub(engine, apply=True).values())
