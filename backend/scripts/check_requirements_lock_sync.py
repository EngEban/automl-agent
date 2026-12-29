"""Fail when a direct requirements pin drifts from its hashed lock.

INF-5: CI and Docker install only the hashed lockfiles
(``requirements.lock.txt`` / ``requirements-dev.lock.txt``), while
Dependabot bumps pins in ``requirements.txt``. Without this check a
Dependabot PR could merge a pin that nothing ever installs, and the
reviewed lock would silently keep shipping the old version.

Every ``name==version`` pin in a requirements file (following ``-r``
includes) must appear in the matching lock at exactly that version.
Transitive lock entries with no direct pin are fine. Direct
requirements that are not pinned with ``==`` are reported too: an
unpinned direct dependency cannot be verified against the lock.

Usage (from ``backend/``)::

    python scripts/check_requirements_lock_sync.py
    python scripts/check_requirements_lock_sync.py \
        --check requirements.txt requirements.lock.txt
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# name[extras]==version with an optional environment marker / comment.
_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9])"
    r"(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;\\]+)"
)
_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize_name(name: str) -> str:
    """PEP 503 normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirements(path: Path, _seen: set[Path] | None = None) -> tuple[dict[str, str], list[str]]:
    """Return ({normalized name: pinned version}, [problems])."""
    seen = _seen if _seen is not None else set()
    resolved = path.resolve()
    if resolved in seen:
        return {}, []
    seen.add(resolved)

    pins: dict[str, str] = {}
    problems: list[str] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("-r ", "--requirement ")):
            included = line.split(None, 1)[1].strip()
            sub_pins, sub_problems = parse_requirements(path.parent / included, seen)
            pins.update(sub_pins)
            problems.extend(sub_problems)
            continue
        if line.startswith("-"):
            # Index URLs and other pip options carry no pin to verify.
            continue
        match = _PIN_RE.match(line)
        if match:
            pins[normalize_name(match.group("name"))] = match.group("version")
            continue
        name_match = _NAME_RE.match(line)
        label = name_match.group(1) if name_match else line
        problems.append(
            f"{path.name}:{lineno}: direct requirement {label!r} is not "
            "pinned with '=='; pin it and regenerate the lock."
        )
    return pins, problems


def parse_lock(path: Path) -> dict[str, str]:
    """Return {normalized name: version} from a pip-compile hashed lock."""
    versions: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "-", "--hash")):
            continue
        match = _PIN_RE.match(line)
        if match:
            versions[normalize_name(match.group("name"))] = match.group("version")
    return versions


def check_pair(requirements: Path, lock: Path) -> list[str]:
    pins, problems = parse_requirements(requirements)
    locked = parse_lock(lock)
    for name, version in sorted(pins.items()):
        locked_version = locked.get(name)
        if locked_version is None:
            problems.append(
                f"{name}=={version} is pinned in {requirements.name} but "
                f"missing from {lock.name}."
            )
        elif locked_version != version:
            problems.append(
                f"{name}: {requirements.name} pins {version} but "
                f"{lock.name} installs {locked_version}."
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    backend_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        nargs=2,
        action="append",
        metavar=("REQUIREMENTS", "LOCK"),
        help="requirements/lock pair to verify (repeatable); "
        "defaults to the runtime and dev pairs next to this script.",
    )
    args = parser.parse_args(argv)

    pairs = (
        [(Path(req), Path(lock)) for req, lock in args.check]
        if args.check
        else [
            (backend_dir / "requirements.txt", backend_dir / "requirements.lock.txt"),
            (
                backend_dir / "requirements-dev.txt",
                backend_dir / "requirements-dev.lock.txt",
            ),
            # INF-11: the migrate image installs a hashed subset of
            # the runtime lock; every subset pin must match the
            # single source of truth (backend/requirements.lock.txt).
            (
                backend_dir.parent / "docker" / "migrate-requirements.lock.txt",
                backend_dir / "requirements.lock.txt",
            ),
        ]
    )

    problems: list[str] = []
    for requirements, lock in pairs:
        pair_problems = check_pair(requirements, lock)
        if pair_problems:
            problems.extend(pair_problems)
        else:
            print(f"OK: {requirements.name} pins match {lock.name}.")

    if problems:
        print("\nRequirements/lock drift detected:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(
            "\nRegenerate the hashed lock(s) with Python 3.12, e.g.:\n"
            "  pip-compile --allow-unsafe --generate-hashes "
            "--output-file=requirements.lock.txt requirements.txt\n"
            "  pip-compile --allow-unsafe --generate-hashes "
            "--output-file=requirements-dev.lock.txt requirements-dev.txt",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
