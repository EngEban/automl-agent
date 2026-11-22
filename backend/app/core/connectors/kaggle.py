from __future__ import annotations
import logging
import zipfile
from pathlib import Path
from typing import Any

from app.core.connectors.base import DataSourceConnector
from app.config.settings import settings

logger = logging.getLogger(__name__)

# Hard caps to prevent zip-bomb DoS.
_MAX_EXTRACTED_BYTES = 2 * 1024 * 1024 * 1024   # 2 GiB uncompressed
_MAX_EXTRACTED_FILES = 10_000
_MAX_COMPRESSION_RATIO = 200                     # reject 200:1+


class KaggleConfigurationError(RuntimeError):
    """Raised when the Kaggle API cannot be configured for an operation."""


class KaggleDownloadError(RuntimeError):
    """Raised when a downloaded Kaggle dataset is unsafe or invalid."""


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
            self.api.authenticate()
        except OSError as exc:
            raise KaggleConfigurationError(
                "Kaggle credentials are not configured. Configure a Kaggle API "
                "token by placing kaggle.json in ~/.kaggle or setting the "
                "KAGGLE_USERNAME and KAGGLE_KEY environment variables."
            ) from exc

    def validate_reference(self, reference: str) -> bool:
        return "/" in reference and not reference.startswith("http")

    def download_to_staging(self, reference: str, destination: Path) -> dict[str, Any]:
        logger.info(f"Downloading Kaggle dataset: {reference}")
        destination.mkdir(parents=True, exist_ok=True)

        self.api.dataset_download_files(reference, path=str(destination), unzip=False)

        zip_path = next(destination.glob("*.zip"), None)
        if zip_path is None:
            raise KaggleDownloadError("Kaggle did not return a zip archive.")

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