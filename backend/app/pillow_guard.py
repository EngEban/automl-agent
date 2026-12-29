"""Runtime boundary for CVE-2026-137940 (Pillow ImageMath overflow).

Pillow <=13.0.0 can crash (SIGFPE) on ImageMath divide/modulo with
INT32_MIN / -1; no patched release exists yet and a source pin to the
upstream fix is not reproducibly installable (native jpeg headers,
Windows, hashed lockfiles). Melyron never needs ImageMath: uploads
accept only JPEG/PNG/WEBP/BMP and decode via PIL.Image/ImageOps.

This guard is installed from ``app/__init__`` so every entry point
(API, workers, scripts importing the package) fails closed: any
attempt to import PIL.ImageMath or PIL._imagingmath -- direct or
dynamic -- raises ImportError instead of reaching vulnerable code.
The Docker runtime additionally deletes those modules from the venv.
Remove this guard only with a patched Pillow release.
"""
from __future__ import annotations

import importlib.abc
import sys

_BLOCKED = frozenset({"PIL.ImageMath", "PIL._imagingmath"})


class _BlockedImageMathFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in _BLOCKED:
            raise ImportError(
                f"{fullname} is blocked in Melyron (CVE-2026-137940); "
                "use PIL.Image/ImageOps instead"
            )
        return None


def install_pillow_guard() -> None:
    already = _BLOCKED & sys.modules.keys()
    if already:
        raise RuntimeError(
            f"{sorted(already)} loaded before the Pillow guard; "
            "refusing to start with CVE-2026-137940 reachable"
        )
    if not any(isinstance(f, _BlockedImageMathFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _BlockedImageMathFinder())
