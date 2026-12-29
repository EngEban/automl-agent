"""INF-5: direct requirements pins must match the hashed locks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
SCRIPT = BACKEND / "scripts" / "check_requirements_lock_sync.py"

_spec = importlib.util.spec_from_file_location("check_requirements_lock_sync", SCRIPT)
assert _spec is not None and _spec.loader is not None
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


def test_repository_pins_match_locks() -> None:
    assert checker.main([]) == 0


def test_drift_missing_and_unpinned_are_reported(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        "fastapi==9.9.9\nmissing-pkg==1.0\nunpinned-thing>=1\n",
        encoding="utf-8",
    )
    lock = tmp_path / "requirements.lock.txt"
    lock.write_text(
        "fastapi==0.1 \\\n    --hash=sha256:abc\ntransitive==2.0\n",
        encoding="utf-8",
    )
    problems = checker.check_pair(requirements, lock)
    assert any("fastapi" in p and "9.9.9" in p and "0.1" in p for p in problems)
    assert any("missing-pkg" in p and "missing" in p for p in problems)
    assert any("unpinned-thing" in p and "not" in p for p in problems)
    # Transitive-only lock entries are not drift.
    assert not any("transitive" in p for p in problems)


def test_extras_local_versions_and_includes(tmp_path: Path) -> None:
    (tmp_path / "base.txt").write_text("torch==2.7.1+cpu\n", encoding="utf-8")
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        "-r base.txt\nuvicorn[standard]==0.40.0\nPyJWT[crypto]==2.15.1\n",
        encoding="utf-8",
    )
    lock = tmp_path / "requirements.lock.txt"
    lock.write_text(
        "torch==2.7.1+cpu \\\n    --hash=sha256:abc\n"
        "uvicorn==0.40.0\npyjwt==2.15.1\n",
        encoding="utf-8",
    )
    assert checker.check_pair(requirements, lock) == []
