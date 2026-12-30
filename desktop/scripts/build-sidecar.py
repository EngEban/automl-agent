#!/usr/bin/env python3
"""Build the backend sidecar with PyInstaller and stage it for Tauri.

Tauri expects bundle.externalBin binaries named with the target triple:
  desktop/src-tauri/binaries/melyron-backend-x86_64-pc-windows-msvc.exe
  desktop/src-tauri/binaries/melyron-backend-x86_64-unknown-linux-gnu

The PyInstaller output is onedir (dist/melyron-backend/); the staged
file is the exe inside it. NOTE: an onedir exe needs its sibling
_internal/ directory at runtime, so the Tauri bundle must also ship
that directory as a resource next to the sidecar (see
docs/desktop-architecture.md, packaging section). Staging only the exe
is enough for `tauri dev`-style layout checks, not for distribution.

Usage (repo root, backend venv active, PyInstaller installed):
  python desktop/scripts/build-sidecar.py [--skip-build]
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DIST_DIR = REPO_ROOT / "desktop" / "dist" / "melyron-backend"
BINARIES_DIR = REPO_ROOT / "desktop" / "src-tauri" / "binaries"


def target_triple() -> str:
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}.get(
        machine, machine
    )
    if sys.platform.startswith("win"):
        return f"{arch}-pc-windows-msvc"
    if sys.platform.startswith("linux"):
        return f"{arch}-unknown-linux-gnu"
    if sys.platform == "darwin":
        return f"{arch}-apple-darwin"
    raise SystemExit(f"Unsupported platform: {sys.platform}")


def dir_size_mb(path: Path) -> float:
    # Skip symlinks: PyInstaller links shared libs, and counting link
    # targets double-counts (232 MB reported vs 188 MB on disk once).
    total = sum(
        f.stat().st_size
        for f in path.rglob("*")
        if f.is_file() and not f.is_symlink()
    )
    return total / (1024 * 1024)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-build", action="store_true",
                        help="stage an existing desktop/dist build only")
    args = parser.parse_args()

    if not args.skip_build:
        cmd = [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm",
            "--distpath", str(REPO_ROOT / "desktop" / "dist"),
            "--workpath", str(REPO_ROOT / "desktop" / "build"),
            str(REPO_ROOT / "desktop" / "melyron-backend.spec"),
        ]
        print("+", " ".join(cmd))
        result = subprocess.run(cmd, cwd=REPO_ROOT)
        if result.returncode != 0:
            print("PyInstaller build FAILED.", file=sys.stderr)
            return result.returncode

    exe_name = "melyron-backend.exe" if sys.platform.startswith("win") else "melyron-backend"
    built_exe = DIST_DIR / exe_name
    if not built_exe.exists():
        print(f"Built sidecar not found: {built_exe}", file=sys.stderr)
        return 1

    BINARIES_DIR.mkdir(parents=True, exist_ok=True)
    staged_name = f"melyron-backend-{target_triple()}" + (
        ".exe" if sys.platform.startswith("win") else ""
    )
    staged = BINARIES_DIR / staged_name
    shutil.copy2(built_exe, staged)
    print(f"Staged sidecar: {staged}")
    print(f"Onedir size: {dir_size_mb(DIST_DIR):.0f} MB "
          f"(budget: ~1.5 GB installed; measure, trim only above that)")
    print("Reminder: ship dist/melyron-backend/_internal as a Tauri "
          "resource next to the sidecar for distribution builds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
