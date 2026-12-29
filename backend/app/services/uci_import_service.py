from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.core.artifact_signing import (
    publish_signed_artifact,
    read_verified_artifact_bytes,
)
from app.config.settings import settings
from app.core.uci_import import (
    UCIDatasetUnsupported,
    UCIImportResult,
    UCIImportTooLarge,
    UCIPreviewInvalidTarget,
    UCIPreviewNotFound,
    fetch_uci_dataset,
    parse_uci_reference,
)

UCI_PREVIEW_TTL_SECONDS = 600
# Global caps bound total disk use; per-user caps stop one account from
# exhausting the shared preview store and blocking everyone else.
UCI_PREVIEW_MAX_ENTRIES = 50
UCI_PREVIEW_MAX_ENTRIES_PER_USER = 3
_PREVIEW_DIRECTORY_NAME = ".uci-import-previews"


@dataclass
class URLImportPreview:
    url: str
    delimiter: str
    has_header: bool
    archive_member: str | None
    source_sha256: str
    frame: Any


def preview_uci_dataset(*, user_id: str, reference: str) -> tuple[str, UCIImportResult]:
    parsed_reference = parse_uci_reference(reference)
    result = fetch_uci_dataset(parsed_reference)
    estimated_bytes = int(result.frame.memory_usage(index=True, deep=True).sum())
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    if estimated_bytes > max_bytes:
        raise UCIImportTooLarge

    preview_id = _store_preview(user_id=user_id, result=result, max_bytes=max_bytes)
    return preview_id, result


def store_url_preview(
    *,
    user_id: str,
    url: str,
    delimiter: str,
    has_header: bool,
    archive_member: str | None,
    source_sha256: str,
    frame: Any,
) -> str:
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    estimated_bytes = int(frame.memory_usage(index=True, deep=True).sum())
    if estimated_bytes > max_bytes:
        raise UCIImportTooLarge
    result = URLImportPreview(
        url=url,
        delimiter=delimiter,
        has_header=has_header,
        archive_member=archive_member,
        source_sha256=source_sha256,
        frame=frame,
    )
    return _store_preview(user_id=user_id, result=result, max_bytes=max_bytes)


def consume_url_preview(
    *,
    user_id: str,
    preview_id: str,
    url: str,
    delimiter: str,
    has_header: bool,
    archive_member: str | None,
) -> URLImportPreview:
    def validate(result: Any) -> None:
        if not isinstance(result, URLImportPreview) or (
            result.url != url
            or result.delimiter != delimiter
            or result.has_header != has_header
            or result.archive_member != archive_member
        ):
            raise URLPreviewNotFound

    return _consume_preview(
        user_id=user_id,
        preview_id=preview_id,
        validate=validate,
    )


def consume_uci_preview(
    *,
    user_id: str,
    preview_id: str,
    target_column: str | None,
) -> UCIImportResult:
    def validate(result: Any) -> None:
        if not isinstance(result, UCIImportResult):
            raise UCIPreviewNotFound
        if target_column and target_column not in result.frame.columns:
            raise UCIPreviewInvalidTarget

    return _consume_preview(
        user_id=user_id,
        preview_id=preview_id,
        validate=validate,
    )


class URLPreviewNotFound(Exception):
    pass


def _owner_prefix(user_id: str) -> str:
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]


_preview_thread_lock = threading.Lock()


@contextmanager
def _preview_lock(directory: Path):
    """Serialize cap-check + publish across threads and processes."""
    with _preview_thread_lock:
        lock_path = directory / ".preview-store.lock"
        handle = lock_path.open("a+b")
        try:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            handle.close()


def _store_preview(*, user_id: str, result: Any, max_bytes: int) -> str:
    directory = _preview_directory()
    with _preview_lock(directory):
        return _store_preview_locked(
            user_id=user_id, result=result, max_bytes=max_bytes,
            directory=directory,
        )


def _store_preview_locked(
    *, user_id: str, result: Any, max_bytes: int, directory: Path
) -> str:
    _remove_expired(directory)
    prefix = _owner_prefix(user_id)
    current_entries = [
        entry
        for entry in directory.glob("*.pkl")
        if not entry.is_symlink() and entry.is_file()
    ]
    own_entries = [
        entry for entry in current_entries if entry.name.startswith(f"{prefix}-")
    ]
    current_size = sum(entry.stat().st_size for entry in current_entries)
    own_size = sum(entry.stat().st_size for entry in own_entries)
    if (
        len(current_entries) >= UCI_PREVIEW_MAX_ENTRIES
        or len(own_entries) >= UCI_PREVIEW_MAX_ENTRIES_PER_USER
    ):
        raise UCIImportTooLarge

    preview_id = uuid.uuid4().hex
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=directory,
            prefix=".uci-preview-",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            # Bounded writer: abort during serialization instead of
            # materialising an oversized pickle first (CR3-11).
            budget = min(max_bytes - own_size, 2 * max_bytes - current_size)
            if budget <= 0:
                raise UCIImportTooLarge

            class _BoundedWriter:
                def __init__(self, raw):
                    self._raw = raw
                    self.written = 0

                def write(self, data):
                    self.written += len(data)
                    if self.written > budget:
                        raise UCIImportTooLarge
                    return self._raw.write(data)

                def flush(self):
                    return self._raw.flush()

            pickle.dump(
                (user_id, time.time() + UCI_PREVIEW_TTL_SECONDS, result),
                _BoundedWriter(temporary),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            temporary.flush()
            os.fsync(temporary.fileno())
        os.chmod(temporary_path, 0o600)
        final_path = directory / f"{prefix}-{preview_id}.pkl"
        # BE-15: sign the temp file bound to its final owner-scoped
        # name, then publish data+sidecar atomically (never an
        # unsigned published preview).
        publish_signed_artifact(
            temporary_path, final_path, kind="uci_preview",
            metadata={"owner_id": str(user_id)},
        )
        temporary_path = None
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return preview_id


def _consume_preview(
    *,
    user_id: str,
    preview_id: str,
    validate: Callable[[Any], None],
) -> Any:
    if len(preview_id) != 32 or any(
        character not in "0123456789abcdef" for character in preview_id
    ):
        raise UCIPreviewNotFound
    directory = _preview_directory()
    matches = [
        entry
        for entry in directory.glob(f"*-{preview_id}.pkl")
        if not entry.is_symlink() and entry.is_file()
    ]
    if len(matches) != 1:
        raise UCIPreviewNotFound
    path = matches[0]
    # Expiry from mtime before unpickling anything (CR3-11).
    try:
        if time.time() - path.stat().st_mtime > UCI_PREVIEW_TTL_SECONDS:
            path.unlink(missing_ok=True)
            (directory / f"{path.name}.sig.json").unlink(missing_ok=True)
            raise UCIPreviewNotFound
    except OSError as exc:
        raise UCIPreviewNotFound from exc
    # BE-15: read+verify from one handle, claim by atomic rename so
    # only one consumer wins, then deserialize the verified bytes —
    # a swap between verify and load can no longer be unpickled.
    try:
        data = read_verified_artifact_bytes(path, kind="uci_preview")
    except Exception as exc:
        raise UCIPreviewNotFound from exc
    claimed_path = directory / f".{preview_id}.{uuid.uuid4().hex}.consuming"
    try:
        os.replace(path, claimed_path)
    except OSError as exc:
        raise UCIPreviewNotFound from exc
    try:
        stored_user_id, expires_at, result = pickle.loads(data)
    except (EOFError, pickle.PickleError, ValueError, TypeError) as exc:
        claimed_path.unlink(missing_ok=True)
        raise UCIPreviewNotFound from exc
    if expires_at <= time.time():
        claimed_path.unlink(missing_ok=True)
        raise UCIPreviewNotFound
    if stored_user_id != user_id:
        # Wrong owner: restore for the owner but bound probing
        # attempts; after 3 the preview is destroyed (CR3-11).
        attempts_path = directory / f".{preview_id}.attempts"
        try:
            attempts = int(attempts_path.read_text()) + 1
        except (OSError, ValueError):
            attempts = 1
        if attempts > 3:
            claimed_path.unlink(missing_ok=True)
            attempts_path.unlink(missing_ok=True)
            (directory / f"{path.name}.sig.json").unlink(missing_ok=True)
        else:
            attempts_path.write_text(str(attempts))
            os.replace(claimed_path, path)
        raise UCIPreviewNotFound
    try:
        validate(result)
    except Exception:
        attempts_path = directory / f".{preview_id}.attempts"
        try:
            attempts = int(attempts_path.read_text()) + 1
        except (OSError, ValueError):
            attempts = 1
        if attempts > 3:
            claimed_path.unlink(missing_ok=True)
            attempts_path.unlink(missing_ok=True)
            (directory / f"{path.name}.sig.json").unlink(missing_ok=True)
        else:
            attempts_path.write_text(str(attempts))
            os.replace(claimed_path, path)
        raise
    claimed_path.unlink(missing_ok=True)
    (directory / f"{path.name}.sig.json").unlink(missing_ok=True)
    return result


def _preview_directory() -> Path:
    storage_root = Path(settings.STORAGE_DIR).resolve(strict=False)
    directory = Path(settings.STORAGE_DIR) / _PREVIEW_DIRECTORY_NAME
    if directory.is_symlink():
        raise UCIPreviewNotFound
    directory.mkdir(parents=True, exist_ok=True)
    resolved = directory.resolve(strict=True)
    try:
        resolved.relative_to(storage_root)
    except ValueError as exc:
        raise UCIPreviewNotFound from exc
    return resolved


def _remove_expired(directory: Path) -> None:
    for sig in directory.glob("*.sig.json"):
        if not (directory / sig.name.removesuffix(".sig.json")).exists():
            sig.unlink(missing_ok=True)
    for path in directory.glob("*.pkl"):
        if path.is_symlink():
            path.unlink(missing_ok=True)
            continue
        try:
            if time.time() - path.stat().st_mtime > UCI_PREVIEW_TTL_SECONDS:
                path.unlink(missing_ok=True)
                (path.parent / f"{path.name}.sig.json").unlink(missing_ok=True)
        except OSError:
            continue


__all__ = [
    "URLImportPreview",
    "URLPreviewNotFound",
    "UCIDatasetUnsupported",
    "UCIImportTooLarge",
    "UCIPreviewInvalidTarget",
    "UCIPreviewNotFound",
    "consume_url_preview",
    "consume_uci_preview",
    "preview_uci_dataset",
    "store_url_preview",
]
