from __future__ import annotations
import logging
import re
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


def _safe_extract_zip(zip_path: Path, destination: Path) -> None:
    """Extract a zip with path-traversal and zip-bomb protections."""
    dest_root = destination.resolve()
    total_bytes = 0
    file_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Pre-check: aggregate uncompressed size vs. compressed size ratio.
        infos = zf.infolist()
        if len(infos) > _MAX_EXTRACTED_FILES:
            raise KaggleDownloadError(
                f"Dataset contains {len(infos)} files, exceeding the {_MAX_EXTRACTED_FILES} limit."
            )
        declared_total = sum(max(0, info.file_size) for info in infos)
        declared_compressed = sum(max(0, info.compress_size) for info in infos)
        if declared_total > _MAX_EXTRACTED_BYTES:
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
            target = (dest_root / info.filename).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError:
                raise KaggleDownloadError("Dataset contains an unsafe file path.") from None

            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            file_count += 1

            # Stream the member so we can enforce the size cap even if the
            # header lied about file_size.
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > _MAX_EXTRACTED_BYTES:
                        raise KaggleDownloadError(
                            f"Extraction exceeded the {_MAX_EXTRACTED_BYTES / (1024**3):.0f} GiB limit."
                        )
                    dst.write(chunk)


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
        try:
            self.api.dataset_download_files(
                reference, path=str(destination), unzip=False,
            )
        except requests.Timeout as exc:
            raise KaggleSourceTimeout(
                "The Kaggle dataset request timed out."
            ) from exc
        except requests.HTTPError as exc:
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
            raise KaggleSourceUnavailable(
                "The Kaggle dataset source could not be reached."
            ) from exc
        finally:
            self._download_cap_bytes = None
        zip_path = next(destination.glob("*.zip"), None)
        if zip_path is None:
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

        try:
            _safe_extract_zip(zip_path, destination)
        finally:
            zip_path.unlink(missing_ok=True)

        csv_files = sorted(destination.glob("*.csv"))
        if not csv_files:
            raise ValueError("No CSV file found in the Kaggle dataset.")

        return {
            "provider": "kaggle",
            "source_id": reference,
            "license": "Kaggle API (See dataset page)",
            "file_path": str(csv_files[0]),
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
