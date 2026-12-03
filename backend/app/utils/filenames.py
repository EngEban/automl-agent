"""Safe user-facing filenames for dataset artifacts."""
from __future__ import annotations

import re
import unicodedata
from typing import Literal

_INVALID_FILENAME_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_WHITESPACE = re.compile(r"\s+")
_UNDERSCORES = re.compile(r"_+")
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def sanitize_dataset_name(dataset_name: object) -> str:
    """Keep dataset names readable while preventing unsafe filename components."""
    value = unicodedata.normalize("NFKC", str(dataset_name or ""))
    value = _INVALID_FILENAME_CHARACTERS.sub("_", value)
    value = "".join("_" if unicodedata.category(char).startswith("C") else char for char in value)
    value = _UNDERSCORES.sub("_", _WHITESPACE.sub("_", value)).strip(" ._")
    value = value[:180].rstrip(" ._")
    if not value:
        value = "Dataset"
    if value.upper() in _WINDOWS_RESERVED_NAMES:
        value = f"_{value}"
    return value


def dataset_artifact_filename(
    dataset_name: object,
    artifact_type: Literal["report", "notebook"],
    report_format: Literal["pdf", "html"] = "pdf",
) -> str:
    """Return a user-facing report or notebook filename."""
    safe_name = sanitize_dataset_name(dataset_name)
    if artifact_type == "notebook":
        return f"{safe_name}_notebook.ipynb"
    return f"{safe_name}_report.{report_format}"


__all__ = ["dataset_artifact_filename", "sanitize_dataset_name"]
