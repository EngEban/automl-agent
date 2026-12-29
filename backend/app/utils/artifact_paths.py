"""Containment checks shared by authenticated artifact download routes."""
from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException


def _permitted_roots(permitted_root: Path) -> list[Path]:
    """Roots a stored path may live under (BE-M9).

    Callers pass either a narrow root (one session's directory) or
    the generic ``STORAGE_DIR``. BE-25 lets operators point
    UPLOAD/REPORT/FIGURE/MODEL dirs at external roots, and artifacts
    legitimately live there — but generic containment under
    STORAGE_DIR then 404'd every such download. So the generic root
    also permits the configured storage roots. Narrow roots are
    returned unchanged: widening a session-scoped check to whole
    configured roots would break ownership containment.
    """
    from app.config.settings import settings

    root = Path(permitted_root).resolve()
    storage_root = Path(settings.STORAGE_DIR).resolve()
    if root != storage_root:
        return [root]
    roots = [root]
    for configured in (
        settings.UPLOAD_DIR,
        settings.REPORT_DIR,
        settings.FIGURE_DIR,
        settings.MODEL_DIR,
    ):
        resolved = Path(configured).resolve()
        if resolved not in roots:
            roots.append(resolved)
    return roots


def resolve_artifact_path(
    raw_path: str,
    *,
    artifact_label: str,
    permitted_root: Path,
) -> Path:
    """Resolve a stored file and require it to remain below its allowed root."""
    try:
        resolved = Path(raw_path).resolve()
        contained = False
        for root in _permitted_roots(permitted_root):
            try:
                resolved.relative_to(root)
                contained = True
                break
            except ValueError:
                continue
        if not contained:
            raise ValueError("outside permitted root")
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=404,
            detail=f"{artifact_label} file is not available",
        ) from exc

    if not resolved.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"{artifact_label} file is missing",
        )
    return resolved
