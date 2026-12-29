#!/usr/bin/env python3
"""Verify CVE-2026-137940 mitigation inside a final runtime image.

Passes only if Pillow/Image/ImageOps work AND PIL.ImageMath is
physically absent and unimportable (direct + dynamic + find_spec).
Fails if Pillow itself is missing/broken (no false pass).
"""
import importlib
import importlib.util
import io
import sys
from pathlib import Path


def fail(msg):
    print(f"FAIL: {msg}")
    return 1


def main():
    try:
        import PIL
        from PIL import Image, ImageOps
    except Exception as e:
        return fail(f"Pillow/Image/ImageOps not importable: {e!r}")
    print(f"Pillow {getattr(PIL, '__version__', '?')} paths={list(PIL.__path__)}")
    for base in PIL.__path__:
        for p in Path(base).rglob("*"):
            if p.name.startswith(("ImageMath", "_imagingmath")) and p.suffix in (
                ".py",
                ".pyc",
                ".so",
                ".pyd",
            ):
                return fail(f"physical module present: {p}")
    if importlib.util.find_spec("PIL.ImageMath") is not None:
        return fail("find_spec('PIL.ImageMath') returned a spec")
    for label, fn in [
        ("from PIL import ImageMath", lambda: __import__("PIL.ImageMath", fromlist=["ImageMath"])),
        ("import PIL.ImageMath", lambda: importlib.import_module("PIL.ImageMath")),
        ("dynamic import", lambda: importlib.import_module("PIL." + "ImageMath")),
    ]:
        try:
            fn()
        except ModuleNotFoundError as e:
            if "ImageMath" not in str(e):
                return fail(f"{label}: wrong missing module: {e}")
        except Exception as e:
            return fail(f"{label}: unexpected error {e!r} (module must be genuinely absent)")
        else:
            return fail(f"{label}: succeeded; ImageMath is importable")
    # Normal functionality: roundtrip supported formats.
    try:
        img = ImageOps.autocontrast(Image.new("RGB", (8, 8), (10, 20, 30)))
        img = img.resize((4, 4)).crop((0, 0, 2, 2)).rotate(90)
        for fmt in ("PNG", "JPEG", "WEBP", "BMP"):
            buf = io.BytesIO(); img.save(buf, fmt); buf.seek(0)
            with Image.open(buf) as back:
                back.load()
                assert back.size == (2, 2), (fmt, back.size)
    except Exception as e:
        return fail(f"normal Pillow functionality broken: {e!r}")
    print("PASS: Pillow functional, ImageMath physically absent and unimportable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
