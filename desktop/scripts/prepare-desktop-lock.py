#!/usr/bin/env python3
"""Prepare the desktop sidecar lockfile from the web lockfile.

The web lockfile (backend/requirements.lock.txt) is generated on Linux
and stays untouched, including its sync checks. The desktop build
installs with --require-hashes on Windows and Linux, so platform
differences are reconciled here, in a copy:

- Windows: uvloop (uvicorn[standard] extra) has no Windows wheels, so
  its stanza is stripped. prompt-toolkit (via celery -> click-repl)
  depends on pyreadline3 only on Windows, so that stanza is missing
  from the Linux-generated lock; append it pinned with hashes, or
  --require-hashes rejects the unpinned transitive dependency.
- Linux: the copy is identical to the web lockfile.

Usage: prepare-desktop-lock.py [src] [dst]
RUNNER_OS=Windows selects the Windows adjustments (GitHub Actions);
on a Windows developer machine os.name == "nt" also selects them.
"""

import os
import pathlib
import sys

# pyreadline3 3.5.4, hashes from the PyPI wheel + sdist (pip hash).
PYREADLINE3_STANZA = (
    "pyreadline3==3.5.4 \\\n"
    "    --hash=sha256:eaf8e6cc3c49bcccf145fc6067ba8643d1df34d604a1ec0eccbf7a18e6d3fae6 \\\n"
    "    --hash=sha256:8d57d53039a1c75adba8e50dd3d992b28143480816187ea5efbd5c78e6c885b7\n"
    "    # via prompt-toolkit (Windows only; appended by prepare-desktop-lock.py)\n"
)


def strip_stanza(lines: list[str], package: str) -> list[str]:
    out: list[str] = []
    skip = False
    for line in lines:
        if line.startswith(f"{package}=="):
            skip = True
        if skip:
            if not line.rstrip().endswith("\\"):
                skip = False
            continue
        out.append(line)
    return out


def main() -> int:
    src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "backend/requirements.lock.txt")
    dst = pathlib.Path(
        sys.argv[2] if len(sys.argv) > 2 else "backend/requirements-desktop.lock.txt"
    )
    lines = src.read_text().splitlines(True)
    is_windows = os.environ.get("RUNNER_OS") == "Windows" or os.name == "nt"
    if is_windows:
        lines = strip_stanza(lines, "uvloop")
        if not any(line.startswith("pyreadline3==") for line in lines):
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(PYREADLINE3_STANZA)
    dst.write_text("".join(lines))
    print(f"wrote {dst} ({'windows' if is_windows else 'linux'} adjustments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
