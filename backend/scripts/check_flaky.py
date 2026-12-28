"""Flaky-test detection harness (T-08).

Runs the given pytest targets repeatedly and reports tests whose
outcome changes between runs (fail-then-pass or pass-then-fail).
The suite is seed-stable with almost no sleeps, so any flip is a
real signal worth investigating, not noise to retry away.

Usage:
    python scripts/check_flaky.py --runs 3 tests/test_api.py
    python scripts/check_flaky.py --runs 5 -k "auth or run"

Exit code 1 when a flaky test is found, 0 when all runs agree,
2 on harness/collection errors. CI wiring is documented in
docs/operations/CI_MANUAL_CHANGES.md (nightly, not per-PR).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def _run_once(targets: list[str], report_path: Path) -> dict[str, str]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        f"--junitxml={report_path}",
        *targets,
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if not report_path.exists():
        print(completed.stdout[-4000:], file=sys.stderr)
        print(completed.stderr[-4000:], file=sys.stderr)
        raise SystemExit(2)
    import xml.etree.ElementTree as ET

    outcomes: dict[str, str] = {}
    tree = ET.parse(report_path)
    for case in tree.iter("testcase"):
        name = f"{case.get('classname')}::{case.get('name')}"
        if case.find("failure") is not None or case.find("error") is not None:
            outcomes[name] = "failed"
        elif case.find("skipped") is not None:
            outcomes[name] = "skipped"
        else:
            outcomes[name] = "passed"
    return outcomes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("targets", nargs="+", help="pytest targets/options")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")

    history: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for index in range(args.runs):
            outcomes = _run_once(args.targets, Path(tmp) / f"run-{index}.xml")
            for name, outcome in outcomes.items():
                history.setdefault(name, []).append(outcome)
            print(f"run {index + 1}/{args.runs}: {len(outcomes)} tests")

    flaky = {
        name: outcomes
        for name, outcomes in history.items()
        if len(set(outcomes)) > 1
    }
    print(json.dumps({"tests": len(history), "flaky": flaky}, indent=2))
    if flaky:
        print(f"FLAKY: {len(flaky)} test(s) changed outcome", file=sys.stderr)
        return 1
    print("No flaky tests detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
