"""Explicit image group-manifest CSV parsing (leaf module).

Kept dependency-free so both the API schema (request validation) and
the image preprocessing service (split execution) use the exact same
parser: a manifest supplied through the application workflow is parsed
once, deterministically, and rejected when ambiguous or unsafe.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path, PurePosixPath


def _validate_manifest_key(name: str) -> None:
    """Manifest keys are dataset-relative paths or bare filenames.

    Absolute paths, backslashes, and ``..`` traversal can never match a
    dataset item; reject them at parse time instead of letting them
    fall through to a confusing unknown-entry error (or, worse, a
    basename collision).
    """
    if (
        name.startswith(("/", "\\"))
        or "\\" in name
        or ".." in PurePosixPath(name).parts
        or ":" in PurePosixPath(name).parts[0]
    ):
        raise ValueError(
            f"Group manifest filename {name!r} must be a dataset-relative "
            "path or bare filename."
        )


def parse_group_manifest_csv(text: str) -> dict[str, str]:
    """Parse a group manifest CSV ('filename,group_id' or
    'filename;group_id'); duplicates/conflicts are errors.

    The delimiter is detected from the header only: exactly one of
    comma/semicolon must yield the expected two headers, otherwise
    the manifest is rejected as ambiguous/malformed rather than
    guessed. UTF-8 BOM, CRLF, empty lines, and quoted fields
    (including quoted delimiter characters) are supported. Invalid
    quoting is rejected (``strict=True``).
    """
    if not isinstance(text, str):
        raise ValueError("Group manifest CSV must be text.")
    text = text.lstrip("\ufeff")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Group manifest is empty.")
    matches = []
    for delim in (",", ";"):
        try:
            header = next(
                csv.reader(io.StringIO(lines[0]), delimiter=delim, strict=True)
            )
        except csv.Error as exc:
            raise ValueError(f"Group manifest CSV is malformed: {exc}") from exc
        if [c.strip().lstrip("\ufeff").lower() for c in header] == [
            "filename",
            "group_id",
        ]:
            matches.append(delim)
    if len(matches) != 1:
        raise ValueError(
            "Group manifest CSV must start with header 'filename,group_id' "
            "or 'filename;group_id' (exactly one delimiter)."
        )
    delim = matches[0]
    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=delim, strict=True))
    except csv.Error as exc:
        raise ValueError(f"Group manifest CSV is malformed: {exc}") from exc
    result: dict[str, str] = {}
    for row in rows[1:]:
        if not row or all(not c.strip() for c in row):
            continue
        if len(row) != 2 or not row[0].strip() or not row[1].strip():
            raise ValueError(f"Group manifest rows must be 'filename{delim}group_id'.")
        name, gid = row[0].strip(), row[1].strip()
        _validate_manifest_key(name)
        if len(gid) > 200:
            raise ValueError("Group manifest group_id exceeds 200 characters.")
        if name in result:
            raise ValueError(
                f"Group manifest lists {name!r} more than once "
                "(duplicate/conflicting)."
            )
        result[name] = gid
    if not result:
        raise ValueError("Group manifest is empty.")
    return result


def resolve_explicit_groups(
    relative_paths: list[str],
    manifest: dict[str, str],
    required_paths: list[str] | None = None,
) -> dict[str, str]:
    """Resolve manifest keys to ``{relative_path: group_id}``.

    A key may be the full dataset-relative path or a bare filename,
    but a bare filename shared by several dataset items is ambiguous
    and rejected, as is a relative-path key and a bare-filename key
    assigning different groups to the same item. Unknown keys and
    items without a group are errors — never a silent fallback.
    """
    by_basename: dict[str, list[str]] = {}
    for path in relative_paths:
        by_basename.setdefault(Path(path).name, []).append(path)
    known = set(relative_paths)
    resolved: dict[str, str] = {}
    for key, gid in manifest.items():
        _validate_manifest_key(key)
        if key in known:
            targets = [key]
        elif "/" not in key and key in by_basename:
            targets = by_basename[key]
            if len(targets) > 1:
                raise ValueError(
                    f"Group manifest filename {key!r} matches "
                    f"{len(targets)} dataset images; use full "
                    "dataset-relative paths to disambiguate."
                )
        else:
            raise ValueError(
                f"Group manifest entry {key!r} is not in the dataset."
            )
        for target in targets:
            previous = resolved.get(target)
            if previous is not None and previous != gid:
                raise ValueError(
                    f"Group manifest assigns conflicting groups to "
                    f"{target!r}."
                )
            resolved[target] = gid
    missing = [p for p in (required_paths if required_paths is not None
                           else relative_paths) if p not in resolved]
    if missing:
        raise ValueError(
            f"Explicit group split: no group_id for {missing[0]!r} "
            f"({len(missing)} image(s) missing)."
        )
    return resolved
