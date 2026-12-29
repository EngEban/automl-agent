from __future__ import annotations
import logging
import re
import stat
import threading
import requests
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from app.config.settings import settings
from app.core.connectors.base import DataSourceConnector

logger = logging.getLogger(__name__)

# Hard caps to prevent zip-bomb DoS.
_MAX_EXTRACTED_BYTES = 2 * 1024 * 1024 * 1024   # 2 GiB uncompressed
_MAX_EXTRACTED_FILES = 10_000
_MAX_COMPRESSION_RATIO = 200                     # reject 200:1+
_KAGGLE_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")


class KaggleConfigurationError(RuntimeError):
    """Raised when the Kaggle API cannot be configured for an operation."""


class KaggleAuthenticationError(KaggleConfigurationError):
    """Raised when Kaggle rejects credentials configured on the server."""


class KaggleDownloadError(RuntimeError):
    """Raised when a downloaded Kaggle dataset is unsafe or invalid."""


class KaggleSourceTimeout(RuntimeError):
    """Raised when Kaggle does not respond within the configured timeout."""


class KaggleSourceUnavailable(RuntimeError):
    """Raised when Kaggle cannot complete a dataset request."""


def normalize_kaggle_reference(reference: str) -> str:
    """Accept Kaggle owner/dataset identifiers or canonical dataset URLs."""
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("Enter a Kaggle dataset identifier or URL.")
    value = reference.strip()
    if value.startswith(("kaggle.com/", "www.kaggle.com/")):
        value = "https://" + value

    if "://" in value:
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError as exc:
            raise ValueError("The Kaggle dataset URL is invalid.") from exc
        if (
            parsed.scheme.lower() != "https"
            or (parsed.hostname or "").lower() not in {"kaggle.com", "www.kaggle.com"}
            or parsed.username is not None
            or parsed.password is not None
            or port is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use a Kaggle dataset URL without credentials or extra parameters.")
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        if len(parts) not in {3, 5} or parts[0] != "datasets":
            raise ValueError("Use a Kaggle URL in the form kaggle.com/datasets/owner/dataset.")
        owner, dataset = parts[1], parts[2]
        if len(parts) == 5:
            if parts[3] != "versions" or not parts[4].isdigit() or int(parts[4]) < 1:
                raise ValueError("The Kaggle dataset URL contains an invalid version.")
            version = str(int(parts[4]))
        else:
            version = None
    else:
        parts = value.split("/")
        if len(parts) not in {2, 3}:
            raise ValueError("Use a Kaggle dataset identifier in the form owner/dataset.")
        owner, dataset = parts[:2]
        if len(parts) == 3:
            if not parts[2].isdigit() or int(parts[2]) < 1:
                raise ValueError("The Kaggle dataset identifier contains an invalid version.")
            version = str(int(parts[2]))
        else:
            version = None

    if not _KAGGLE_SLUG.fullmatch(owner) or not _KAGGLE_SLUG.fullmatch(dataset):
        raise ValueError("The Kaggle dataset identifier is invalid.")
    normalized = f"{owner.lower()}/{dataset.lower()}"
    return f"{normalized}/{version}" if version else normalized


def _safe_extract_zip(zip_path: Path, destination: Path, max_extracted_bytes: int | None = None) -> None:
    """Extract a zip with path-traversal and zip-bomb protections."""
    dest_root = destination.resolve()
    total_bytes = 0
    file_count = 0
    extracted_limit = _MAX_EXTRACTED_BYTES
    if max_extracted_bytes and max_extracted_bytes > 0:
        extracted_limit = min(_MAX_EXTRACTED_BYTES, int(max_extracted_bytes))
    seen_paths: set[str] = set()
    seen_files: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Pre-check: aggregate uncompressed size vs. compressed size ratio.
        infos = zf.infolist()
        if len(infos) > _MAX_EXTRACTED_FILES:
            raise KaggleDownloadError(
                f"Dataset contains {len(infos)} files, exceeding the {_MAX_EXTRACTED_FILES} limit."
            )
        declared_total = sum(max(0, info.file_size) for info in infos)
        declared_compressed = sum(max(0, info.compress_size) for info in infos)
        if declared_total > extracted_limit:
            raise KaggleDownloadError(
                f"Dataset would expand to {declared_total / (1024**3):.1f} GiB, "
                f"exceeding the {_MAX_EXTRACTED_BYTES / (1024**3):.0f} GiB limit."
            )
        if declared_compressed > 0 and declared_total / declared_compressed > _MAX_COMPRESSION_RATIO:
            raise KaggleDownloadError(
                f"Dataset compression ratio exceeds {_MAX_COMPRESSION_RATIO}:1; "
                "refusing to extract."
            )

        # Extract entry-by-entry, validating path and re-checking against limits.
        for info in infos:
            # BE-41: reject symlink/special entries outright. A symlink
            # entry extracted as a regular file is inert here, but a
            # later tool following it (or a FIFO/device node) must
            # never be materialized from an untrusted archive.
            mode = info.external_attr >> 16
            if stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise KaggleDownloadError(
                    "Dataset archive contains a link or special file entry."
                )
            target = (dest_root / info.filename).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError:
                raise KaggleDownloadError("Dataset contains an unsafe file path.") from None

            normalized = info.filename.replace("\\", "/").strip("/").casefold()
            parts = normalized.split("/")
            if normalized in seen_paths:
                raise KaggleDownloadError(
                    "Dataset archive contains duplicate or case-colliding paths.")
            if any("/".join(parts[:i]) in seen_files for i in range(1, len(parts))):
                raise KaggleDownloadError(
                    "Dataset archive contains a file/directory path conflict.")
            seen_paths.add(normalized)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            seen_files.add(normalized)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
            except (FileExistsError, NotADirectoryError) as exc:
                raise KaggleDownloadError(
                    "Dataset archive contains a file/directory path conflict.") from exc
            file_count += 1

            # Stream the member so we can enforce the size cap even if the
            # header lied about file_size.
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > extracted_limit:
                        raise KaggleDownloadError(
                            f"Extraction exceeded the {_MAX_EXTRACTED_BYTES / (1024**3):.0f} GiB limit."
                        )
                    dst.write(chunk)


def _tree_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
        except OSError:
            continue
    return total


class _DestinationQuotaWatchdog:
    """Filesystem quota guard for a download destination (BE-13).

    The size cap used to depend on monkey-patching the SDK's
    ``download_file``/``iter_content``; an SDK change that writes
    through another path bypassed it until the post-download check
    (after the bytes already hit disk). This watchdog polls the
    destination tree during the download and truncates the largest
    file back to the cap when exceeded, and the caller deletes
    everything new and errors afterwards — so the cap holds on disk
    regardless of which SDK code path wrote the bytes.
    """

    def __init__(
        self,
        destination: Path,
        cap: int,
        baseline: int,
        preexisting: frozenset[Path] | set[Path] = frozenset(),
    ):
        self.destination = destination
        self.cap = cap
        self.baseline = baseline
        # BE-M4: files that were in the destination before the
        # download are never truncated — the old watchdog picked the
        # largest file overall and could destroy a prior file.
        self.preexisting = frozenset(preexisting)
        self.exceeded = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="kaggle-quota-watchdog", daemon=True
        )

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)
        return False

    def _run(self) -> None:
        while not self._stop.wait(0.02):
            if _tree_bytes(self.destination) - self.baseline > self.cap:
                self.exceeded.set()
                self._truncate_largest()

    def _truncate_largest(self) -> None:
        # Only files created by this download, truncated back to the
        # remaining allowance so total new bytes stay within cap even
        # while the SDK keeps writing (repeated each poll, BE-M4).
        new_files: list[tuple[Path, int]] = []
        for path in self.destination.rglob("*"):
            if path in self.preexisting:
                continue
            try:
                if path.is_file() and not path.is_symlink():
                    new_files.append((path, path.stat().st_size))
            except OSError:
                continue
        if not new_files:
            return
        total_new = sum(size for _path, size in new_files)
        if total_new <= self.cap:
            return
        largest, largest_size = max(new_files, key=lambda item: item[1])
        allowance = max(0, largest_size - (total_new - self.cap))
        try:
            with largest.open("r+b") as handle:
                handle.truncate(allowance)
        except OSError:
            pass


class KaggleConnector(DataSourceConnector):
    def __init__(self):
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi

            self.api = KaggleApi()
            self._configure_http_timeouts()
            self.api.authenticate()
        except SystemExit as exc:
            raise KaggleConfigurationError(
                "Kaggle credentials are missing or could not be authenticated."
            ) from exc
        except requests.Timeout as exc:
            raise KaggleSourceTimeout(
                "The Kaggle authentication request timed out."
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in {401, 403}:
                raise KaggleAuthenticationError(
                    "Kaggle rejected the configured credentials."
                ) from exc
            raise KaggleSourceUnavailable(
                "Kaggle authentication could not be completed."
            ) from exc
        except requests.RequestException as exc:
            raise KaggleSourceUnavailable(
                "The Kaggle authentication service could not be reached."
            ) from exc
        except OSError as exc:
            raise KaggleConfigurationError(
                "Kaggle credentials are not configured. Configure a Kaggle API "
                "token by placing kaggle.json in ~/.kaggle or setting the "
                "KAGGLE_USERNAME and KAGGLE_KEY environment variables."
            ) from exc
        except AttributeError as exc:
            # kaggle>=2.2 without credentials prints its auth guidance and
            # then fails inside authenticate() with AttributeError
            # ('NoneType' object has no attribute 'send') instead of the
            # OSError/SystemExit older SDKs raised.  Surface it as the
            # same clean configuration error, never a bare 500.
            raise KaggleConfigurationError(
                "Kaggle credentials are missing or could not be authenticated."
            ) from exc

    def _configure_http_timeouts(self) -> None:
        """Bound calls made by the Kaggle SDK's requests-based HTTP client."""
        build_client = getattr(self.api, "build_kaggle_client", None)
        if callable(build_client):
            self._wrap_kaggle_client_builder(build_client)
        self._wrap_download_file()

    def _wrap_kaggle_client_builder(self, build_client) -> None:
        def build_timed_client():
            client = build_client()
            http_client = client.http_client()
            initialize_session = http_client._init_session

            def initialize_timed_session():
                session = initialize_session()
                if not getattr(session, "_automl_timeout_configured", False):
                    send = session.send

                    def send_with_timeout(request, **kwargs):
                        kwargs.setdefault("timeout", (5.0, 30.0))
                        return send(request, **kwargs)

                    session.send = send_with_timeout
                    session._automl_timeout_configured = True
                return session

            http_client._init_session = initialize_timed_session
            return client

        self.api.build_kaggle_client = build_timed_client

    def _wrap_download_file(self) -> None:
        """Timeout + size-cap wrapper; applied even without the new client."""
        download_file = getattr(self.api, "download_file", None)
        if callable(download_file):
            def download_with_timeout(*args, **kwargs):
                kwargs.setdefault("timeout", (5.0, 120.0))
                cap = getattr(self, "_download_cap_bytes", None)
                response = args[0] if args else kwargs.get("response")
                headers = getattr(response, "headers", None) or {}
                declared = headers.get("Content-Length") or headers.get(
                    "content-length"
                )
                if cap and declared:
                    try:
                        declared_bytes = int(declared)
                    except (TypeError, ValueError):
                        declared_bytes = 0
                    if declared_bytes > cap:
                        raise KaggleDownloadError(
                            "The Kaggle dataset exceeds the maximum "
                            f"download size of {cap // (1024 * 1024)} MB."
                        )
                # Count bytes as they stream (chunked responses have
                # no Content-Length) and bound total time (CR3-09).
                import time as _time

                deadline = _time.monotonic() + 1800
                if cap and response is not None and hasattr(response, "iter_content"):
                    original_iter = response.iter_content
                    counted = {"bytes": 0}

                    def counting_iter(chunk_size=8192, **kw):
                        for chunk in original_iter(chunk_size, **kw):
                            # BE-M4: if the watchdog saw the cap
                            # exceeded on disk (any SDK write path),
                            # stop the stream instead of letting the
                            # SDK run to completion.
                            watchdog = getattr(
                                self, "_active_watchdog", None
                            )
                            if watchdog is not None and (
                                watchdog.exceeded.is_set()
                            ):
                                raise KaggleDownloadError(
                                    "The Kaggle dataset exceeds the "
                                    "maximum download size of "
                                    f"{cap // (1024 * 1024)} MB.")
                            if _time.monotonic() > deadline:
                                raise KaggleSourceTimeout(
                                    "The Kaggle download exceeded its time limit.")
                            counted["bytes"] += len(chunk or b"")
                            if counted["bytes"] > cap:
                                raise KaggleDownloadError(
                                    "The Kaggle dataset exceeds the maximum "
                                    f"download size of {cap // (1024 * 1024)} MB.")
                            yield chunk

                    try:
                        response.iter_content = counting_iter
                    except Exception:
                        pass
                result = download_file(*args, **kwargs)
                outfile = args[1] if len(args) > 1 else kwargs.get("outfile")
                if cap and outfile and Path(outfile).is_file():
                    if Path(outfile).stat().st_size > cap:
                        Path(outfile).unlink(missing_ok=True)
                        raise KaggleDownloadError(
                            "The Kaggle dataset exceeds the maximum "
                            f"download size of {cap // (1024 * 1024)} MB."
                        )
                return result

            self.api.download_file = download_with_timeout

    def validate_reference(self, reference: str) -> bool:
        try:
            normalize_kaggle_reference(reference)
            return True
        except (TypeError, ValueError):
            return False


    @staticmethod
    def _resolve_cap(max_bytes: int | None) -> int:
        if max_bytes and max_bytes > 0:
            return int(max_bytes)
        return settings.KAGGLE_MAX_DOWNLOAD_MB * 1024 * 1024

    def _assert_declared_size(self, reference: str, cap: int) -> None:
        """Reject oversized datasets before any bytes are downloaded.

        Best-effort: when the file listing is unavailable or its shape
        is unrecognised, the Content-Length check in the download
        wrapper and the post-download size check still bound the
        transfer.  A listing that does declare sizes is authoritative.
        """
        list_files = getattr(self.api, "dataset_list_files", None)
        if not callable(list_files):
            return
        try:
            response = list_files(reference)
        except requests.Timeout as exc:
            raise KaggleSourceTimeout(
                "The Kaggle dataset request timed out.") from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in {401, 403}:
                raise KaggleAuthenticationError(
                    "Kaggle rejected the configured credentials or dataset access."
                ) from exc
            return
        except Exception:
            return
        files = None
        for attr in ("dataset_files", "files"):
            files = getattr(response, attr, None)
            if files:
                break
        if files is None and isinstance(response, dict):
            files = response.get("dataset_files") or response.get("files")
        if not files:
            return
        total = 0
        seen = False
        for entry in files:
            for attr in ("total_bytes", "totalBytes", "size_bytes", "size"):
                value = (
                    entry.get(attr) if isinstance(entry, dict)
                    else getattr(entry, attr, None)
                )
                if isinstance(value, (int, float)) and value > 0:
                    total += int(value)
                    seen = True
                    break
        if seen and total > cap:
            raise KaggleDownloadError(
                "The Kaggle dataset exceeds the maximum download size "
                f"of {cap // (1024 * 1024)} MB."
            )

    def _download_archive(
        self, reference: str, destination: Path, cap: int
    ) -> Path:
        self._assert_declared_size(reference, cap)
        self._download_cap_bytes = cap
        baseline = _tree_bytes(destination)
        preexisting = {
            path for path in destination.rglob("*") if path.is_file()
        }
        preexisting_state = {}
        for path in preexisting:
            try:
                stat_result = path.stat()
                preexisting_state[path] = (
                    stat_result.st_size, stat_result.st_mtime_ns,
                )
            except OSError:
                pass

        def remove_new_files() -> None:
            # BE-M4: every failure path cleans up this download's
            # files, not only KaggleDownloadError — timeouts and
            # unexpected SDK errors used to leave partial archives.
            for path in destination.rglob("*"):
                if path.is_file() and path not in preexisting:
                    path.unlink(missing_ok=True)

        watchdog = _DestinationQuotaWatchdog(
            destination, cap, baseline, preexisting
        )
        self._active_watchdog = watchdog
        try:
            with watchdog:
                self.api.dataset_download_files(
                    reference, path=str(destination), unzip=False,
                )
        except KaggleDownloadError:
            remove_new_files()
            raise
        except requests.Timeout as exc:
            remove_new_files()
            raise KaggleSourceTimeout(
                "The Kaggle dataset request timed out."
            ) from exc
        except requests.HTTPError as exc:
            remove_new_files()
            status = exc.response.status_code if exc.response is not None else None
            if status in {401, 403}:
                raise KaggleAuthenticationError(
                    "Kaggle rejected the configured credentials or dataset access."
                ) from exc
            if status == 404:
                raise KaggleDownloadError(
                    "The Kaggle dataset was not found or is not accessible."
                ) from exc
            raise KaggleSourceUnavailable(
                "The Kaggle dataset source could not complete the request."
            ) from exc
        except requests.RequestException as exc:
            remove_new_files()
            raise KaggleSourceUnavailable(
                "The Kaggle dataset source could not be reached."
            ) from exc
        except BaseException:
            remove_new_files()
            raise
        finally:
            self._download_cap_bytes = None
            self._active_watchdog = None
        # BE-13 post-check: whatever path the SDK wrote through, the
        # destination may not hold more than cap new bytes. Delete
        # the new files and error rather than leaving them on disk.
        if watchdog.exceeded.is_set() or (
            _tree_bytes(destination) - baseline > cap
        ):
            remove_new_files()
            raise KaggleDownloadError(
                "The Kaggle dataset exceeds the maximum download size "
                f"of {cap // (1024 * 1024)} MB."
            )
        # Only archives this download created or rewrote count: a
        # stale zip from an earlier import must not be returned as
        # this dataset (BE-M4).
        zip_candidates = []
        for path in sorted(destination.glob("*.zip")):
            if path not in preexisting:
                zip_candidates.append(path)
                continue
            try:
                stat_result = path.stat()
                state = (stat_result.st_size, stat_result.st_mtime_ns)
            except OSError:
                continue
            if preexisting_state.get(path) != state:
                zip_candidates.append(path)
        if len(zip_candidates) > 1:
            remove_new_files()
            raise KaggleDownloadError(
                "Kaggle returned multiple archives; refusing to guess.")
        zip_path = zip_candidates[0] if zip_candidates else None
        if zip_path is None:
            remove_new_files()
            raise KaggleDownloadError("Kaggle did not return a zip archive.")
        if zip_path.stat().st_size > cap:
            zip_path.unlink(missing_ok=True)
            raise KaggleDownloadError(
                "The Kaggle dataset exceeds the maximum download size "
                f"of {cap // (1024 * 1024)} MB."
            )
        return zip_path

    def download_to_staging(
        self, reference: str, destination: Path, max_bytes: int | None = None
    ) -> dict[str, Any]:
        reference = normalize_kaggle_reference(reference)
        logger.info("Downloading Kaggle dataset %s", reference)
        destination.mkdir(parents=True, exist_ok=True)
        zip_path = self._download_archive(
            reference, destination, self._resolve_cap(max_bytes)
        )

        cap = self._resolve_cap(max_bytes)
        try:
            _safe_extract_zip(zip_path, destination,
                              max_extracted_bytes=min(_MAX_EXTRACTED_BYTES, cap * 4))
        finally:
            zip_path.unlink(missing_ok=True)

        csv_files = sorted(destination.rglob("*.csv"))
        if not csv_files:
            raise ValueError("No CSV file found in the Kaggle dataset.")
        if len(csv_files) > 1:
            names = ", ".join(
                str(p.relative_to(destination)) for p in csv_files[:10])
            raise ValueError(
                f"Kaggle dataset contains multiple CSV files ({names}); "
                "refusing to guess which one to import.")

        return {
            "provider": "kaggle",
            "source_id": reference,
            "license": "Kaggle API (See dataset page)",
            "file_path": str(csv_files[0]),
            "csv_candidates": [str(p.relative_to(destination)) for p in csv_files],
        }


    def download_archive_to_staging(
        self, reference: str, destination: Path, max_bytes: int | None = None
    ) -> dict[str, Any]:
        """Download the dataset ZIP without extracting or requiring CSV.

        Image ingestion validates/extracts the archive itself with its
        own stricter limits, so this only fetches the raw archive.
        """
        reference = normalize_kaggle_reference(reference)
        destination.mkdir(parents=True, exist_ok=True)
        zip_path = self._download_archive(
            reference, destination, self._resolve_cap(max_bytes)
        )
        return {
            "provider": "kaggle",
            "source_id": reference,
            "license": "Kaggle API (See dataset page)",
            "archive_path": str(zip_path),
        }
