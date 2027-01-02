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
    """Remove one package stanza including its trailing comment lines.

    A pip-compile stanza is the ``name==version \\`` line, its
    ``--hash`` continuation lines, then indented ``# via ...``
    comments. The previous version stopped at the last hash line
    and left an orphan ``# via uvicorn`` comment behind -- harmless
    to pip, but it made the generated lock lie about its contents.
    """
    out: list[str] = []
    skip = False
    for line in lines:
        if line.startswith(f"{package}=="):
            skip = True
            continue
        if skip:
            if line.startswith((" ", "\t")):
                # Hash continuations and the stanza's # via comments.
                continue
            skip = False
        out.append(line)
    return out


def validate_lock(lines: list[str], *, windows: bool) -> None:
    """Fail loudly if hash pinning did not survive the transform.

    Every package stanza must carry at least one --hash (the
    desktop install uses --require-hashes; an unhashed stanza is
    either a transform bug or a lock regenerated without hashes,
    and both must stop the build here, not at pip time on a
    runner). On Windows uvloop must be gone and pyreadline3 pinned
    exactly once.
    """
    packages: dict[str, int] = {}
    current: str | None = None
    for line in lines:
        if line and not line[0].isspace() and "==" in line:
            current = line.split("==", 1)[0].strip().lower()
            if current in packages:
                raise SystemExit(f"duplicate stanza in desktop lock: {current}")
            packages[current] = 0
        elif current and "--hash=sha256:" in line:
            packages[current] += 1
    unhashed = [name for name, count in packages.items() if count == 0]
    if unhashed:
        raise SystemExit(
            "desktop lock stanzas without hashes: " + ", ".join(sorted(unhashed))
        )
    if windows:
        if "uvloop" in packages:
            raise SystemExit("uvloop stanza survived the Windows transform")
        if packages.get("pyreadline3", 0) == 0:
            raise SystemExit("pyreadline3 stanza missing from Windows lock")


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
            lines.extend(PYREADLINE3_STANZA.splitlines(True))
    validate_lock(lines, windows=is_windows)
    dst.write_text("".join(lines))
    print(f"wrote {dst} ({'windows' if is_windows else 'linux'} adjustments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
