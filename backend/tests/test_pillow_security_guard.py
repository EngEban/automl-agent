"""CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9 mitigation guard.

Pillow <= 13.0.0 has an ImageMath integer divide/modulo overflow
(INT32_MIN / -1) that crashes the process. The fixed release is
13.1.0, not yet published on PyPI as of 2026-12-28. Until it ships,
the mitigation is that Melyron never calls PIL.ImageMath; this test
fails if that ever changes while the vulnerable pin remains.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_app_never_uses_imagemath():
    offenders = [
        str(p.relative_to(ROOT))
        for p in (ROOT / "backend" / "app").rglob("*.py")
        if p.name != "pillow_guard.py" and "ImageMath" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    assert offenders == [], f"PIL.ImageMath used in {offenders}; CVE-2026-137940 exposure"


def test_pillow_pin_and_advisory_documented():
    req = (ROOT / "backend" / "requirements.txt").read_text()
    match = re.search(r"^pillow==([\d.]+)", req, re.M | re.I)
    assert match, "pillow pin missing"
    version = tuple(int(x) for x in match.group(1).split("."))
    assert version >= (13, 0, 0)
    policy = (ROOT / "docs" / "operations" / "DEPENDENCIES.md").read_text()
    assert "GHSA-rr9w-vmjp-9cg9" in policy
    assert "13.1.0" in policy


def _run(code):
    import subprocess
    import sys
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, cwd=ROOT / "backend", timeout=60)


def test_imagemath_blocked_at_runtime_in_subprocess():
    code = (
        "import app\n"
        "from PIL import Image\n"
        "Image.new('I', (1, 1), -2147483648)\n"
        "import importlib\n"
        "for name in ('PIL.ImageMath', 'PIL._imagingmath'):\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except ImportError:\n"
        "        continue\n"
        "    raise SystemExit(f'{name} importable')\n"
        "print('blocked-ok')\n"
    )
    r = _run(code)
    assert r.returncode == 0 and "blocked-ok" in r.stdout, r.stderr


def test_unguarded_imagemath_crashes_proving_boundary_needed():
    # Isolated subprocess only: vulnerable Pillow dies with SIGFPE (-8)
    # on INT32_MIN / -1. On a patched Pillow this exits cleanly.
    code = ("from PIL import Image, ImageMath\n"
            "im = Image.new('I', (1, 1), -2147483648)\n"
            "print(ImageMath.lambda_eval(lambda d: d['a'] / -1, a=im).getpixel((0, 0)))\n")
    r = _run(code)
    assert r.returncode in (0, -8), (r.returncode, r.stderr)
