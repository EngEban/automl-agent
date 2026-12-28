"""Negative controls for scripts/security/verify_pillow_imagemath_absent.py."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/security/verify_pillow_imagemath_absent.py"

STUB_IMAGE = """
import io
class _Img:
    size=(2,2)
    def resize(self,s): self.size=s; return self
    def crop(self,b): self.size=(b[2]-b[0],b[3]-b[1]); return self
    def rotate(self,a): return self
    def save(self,buf,fmt): buf.write(b"x")
    def load(self): pass
    def __enter__(self): return self
    def __exit__(self,*a): pass
def new(mode,size,color=None):
    i=_Img(); i.size=size; return i
def open(buf): return _Img()
"""
STUB_OPS = "def autocontrast(img): return img\n"


def _fixture(tmp, imagemath=False, broken=False, pillow=True):
    if pillow:
        pkg = tmp / "PIL"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("__version__='stub'\n")
        (pkg / "Image.py").write_text(
            "raise ImportError('broken')\n" if broken else STUB_IMAGE
        )
        (pkg / "ImageOps.py").write_text(STUB_OPS)
        if imagemath:
            (pkg / "ImageMath.py").write_text("x=1\n")
    return tmp


def _run(tmp):
    env = dict(os.environ, PYTHONPATH=str(tmp), PYTHONNOUSERSITE="1")
    # -I isolated would ignore PYTHONPATH; use -S? keep env, fixture first
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def test_secure_fixture_passes(tmp_path):
    r = _run(_fixture(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr


def test_reintroduced_imagemath_fails(tmp_path):
    r = _run(_fixture(tmp_path, imagemath=True))
    assert r.returncode != 0


def test_broken_pillow_fails(tmp_path):
    r = _run(_fixture(tmp_path, broken=True))
    assert r.returncode != 0


def test_missing_pillow_fails(tmp_path):
    # Hide PIL via a sitecustomize-free blocker package shadowing PIL as broken
    pkg = tmp_path / "PIL"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise ImportError('no PIL')\n")
    r = _run(tmp_path)
    assert r.returncode != 0
