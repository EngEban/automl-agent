"""Storage backend boundary (P-05).

All durable files (datasets, artifacts, reports, figures, models)
live under configured local roots today. This module is the single
seam for that assumption: callers that need a storage path resolve
it here instead of hard-coding filesystem layout, so an
S3-compatible backend can replace the local one without touching
route/service contracts.

Honest limits of the current local backend (see
docs/operations/SCALING.md): API and workers must share one host
filesystem (compose bind-mounts ../backend/storage into every
service), there is no cross-host replication, and horizontal API
scaling beyond one host requires the object-storage backend, which
is deliberately not implemented until a deployment needs it —
STORAGE_BACKEND accepts only "local" and fails loudly otherwise
instead of silently writing to the wrong place.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from app.config.settings import settings


class StorageBackend(Protocol):
    """Minimal surface new code should depend on."""

    def roots(self) -> tuple[Path, ...]:
        """Configured storage roots, most specific first."""
        ...

    def resolve_within_roots(self, value: str | Path) -> Path:
        """Resolve ``value`` and require it inside a storage root."""
        ...

    def ensure_ready(self) -> bool:
        """Create/verify the primary root; True when writable-ready."""
        ...


class LocalStorageBackend:
    def roots(self) -> tuple[Path, ...]:
        return (
            Path(settings.STORAGE_DIR),
            Path(settings.REPORT_DIR),
            Path(settings.FIGURE_DIR),
            Path(settings.MODEL_DIR),
            Path(settings.UPLOAD_DIR),
        )

    def resolve_within_roots(self, value: str | Path) -> Path:
        path = Path(value).resolve()
        for root in self.roots():
            try:
                path.relative_to(root.resolve())
                return path
            except ValueError:
                continue
        raise ValueError("Path is outside configured storage roots.")

    def ensure_ready(self) -> bool:
        try:
            root = Path(settings.STORAGE_DIR)
            root.mkdir(parents=True, exist_ok=True)
            return root.is_dir()
        except OSError:
            return False


def get_storage_backend() -> StorageBackend:
    backend = (settings.STORAGE_BACKEND or "local").strip().lower()
    if backend != "local":
        raise RuntimeError(
            f"STORAGE_BACKEND={backend!r} is not implemented; only "
            "'local' is supported until an object-storage deployment "
            "is provisioned (see docs/operations/SCALING.md)."
        )
    return LocalStorageBackend()
