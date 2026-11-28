"""Shared filename and content checks for dataset file uploads."""
from __future__ import annotations

import codecs
import re
from pathlib import Path, PurePosixPath

from fastapi import HTTPException

from app.core.data_loader import SUPPORTED_EXTENSIONS

_INVALID_FILENAME_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def safe_upload_name(raw_name: str | None) -> tuple[str, str]:
    """Return a path-independent display basename and supported suffix."""
    if not raw_name or _INVALID_FILENAME_CHARS.search(raw_name):
        raise HTTPException(status_code=400, detail="A valid dataset filename is required")
    basename = PurePosixPath(raw_name.replace("\\", "/")).name
    if basename in {"", ".", ".."} or len(basename) > 255:
        raise HTTPException(status_code=400, detail="Invalid dataset filename")
    extension = Path(basename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported dataset file type")
    return basename, extension


def validate_upload_content(prefix: bytes, extension: str) -> None:
    """Reject obvious extension/content mismatches using a bounded prefix."""
    if extension == ".xlsx" and not prefix.startswith(b"PK\x03\x04"):
        raise HTTPException(status_code=400, detail="File contents do not match the dataset type")
    if extension == ".xls" and not prefix.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise HTTPException(status_code=400, detail="File contents do not match the dataset type")
    if extension not in {".xlsx", ".xls"}:
        if b"\x00" in prefix:
            raise HTTPException(status_code=400, detail="File contents do not match the dataset type")
        try:
            codecs.getincrementaldecoder("utf-8-sig")().decode(prefix, final=False)
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="Dataset text must use UTF-8 encoding",
            ) from exc
