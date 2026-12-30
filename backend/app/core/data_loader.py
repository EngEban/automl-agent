"""
Data loading utilities.
Supports local files (CSV, JSON, Excel) and direct URLs.
"""
from __future__ import annotations

import codecs
import io
import hashlib
import json
import hmac
import ipaddress
import logging
import random
import tempfile
import time
import stat
import zipfile
from numbers import Integral
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urljoin, urlparse, urlunparse

import numpy as np
import pandas as pd
import httpx
import dns.exception
import dns.resolver

from app.config.settings import is_remote_deployment, settings
from app.core.ip_safety import is_public_ip

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".xls"}
URL_SUPPORTED_EXTENSIONS = SUPPORTED_EXTENSIONS | {".zip"}
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
MAX_ZIP_ENTRIES = 1000
MAX_REDIRECTS = 5
DNS_RESOLUTION_TIMEOUT_SECONDS = 2.0
BLOCKED_HOSTNAMES = {
    "localhost",
    "metadata.google.internal",
    "metadata.google.internal.",
}


class DataLoadError(Exception):
    """Raised when data cannot be loaded."""


class DataSourceTimeout(DataLoadError):
    """Raised when an external dataset source does not respond in time."""


class DataSourceUnavailable(DataLoadError):
    """Raised when an external dataset source cannot complete a request."""


class DataSourceChanged(DataLoadError):
    """Raised when a source changes between preview and confirmed import."""


def _detect_format(source: str) -> str | None:
    """Detect format from the URL *path* suffix only (BE-39).

    Host and query text must never decide the parser: a URL like
    ``https://csv.example.test/download?format=json`` previously
    sniffed as CSV/JSON from attacker-controlled substrings. Returns
    None when the path has no supported suffix; the caller then
    sniffs the downloaded bytes (magic / text shape) instead.
    """
    path = urlparse(source).path if source.startswith(("http://", "https://")) else source
    ext = Path(path).suffix.lower()
    return ext if ext in URL_SUPPORTED_EXTENSIONS else None


def _sniff_format(content) -> str:
    """Format from downloaded bytes when the URL path has no suffix.

    Requires magic bytes (ZIP/XLSX, legacy XLS OLE header) or a
    recognizable text shape (JSON opener, delimited text). Anything
    else is rejected rather than guessed as CSV (BE-39).
    """
    position = content.tell()
    try:
        content.seek(0)
        head = content.read(65_536)
    finally:
        content.seek(position)
    if head.startswith(b"PK\x03\x04"):
        # XLSX is a ZIP with a workbook part; a plain archive stays
        # a ZIP so member selection still applies.
        try:
            content.seek(0)
            with zipfile.ZipFile(content) as archive:
                names = set(archive.namelist())
            if "xl/workbook.xml" in names:
                return ".xlsx"
        except zipfile.BadZipFile:
            raise DataLoadError("The remote ZIP archive is invalid.") from None
        finally:
            content.seek(position)
        return ".zip"
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return ".xls"
    text = head.decode("utf-8-sig", errors="replace").lstrip()
    if text.startswith("["):
        return ".json"
    if text.startswith("{"):
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) > 1 and lines[1].lstrip().startswith("{"):
            return ".jsonl"
        return ".json"
    first_line = text.splitlines()[0] if text.splitlines() else ""
    if "\t" in first_line:
        return ".tsv"
    if "," in first_line or ";" in first_line or "|" in first_line:
        return ".csv"
    raise DataLoadError(
        "The remote dataset file type could not be determined; "
        "use a URL ending in a supported extension."
    )


def _positive_integer_setting(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        raise DataLoadError(
            f"Invalid configuration: {name} must be a positive integer."
        )
    return int(value)


SAMPLING_WARNING = (
    "Uniform row sampling was applied at load time: rare classes, small "
    "groups, and time-series density in the loaded sample may differ from "
    "the source (a very rare class can disappear entirely). Verify class, "
    "group, and time coverage before training, especially for group/time "
    "split strategies."
)


def _sampling_seed() -> int:
    seed = settings.RANDOM_STATE
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise DataLoadError("Invalid configuration: RANDOM_STATE must be an integer.")
    return int(seed)


def _read_csv_chunked(
    source, sep: str = ",", header: int | None = 0
) -> pd.DataFrame:
    """Parse CSV chunks and retain a deterministic uniform reservoir sample.

    Fresh-review M2: the column cap is enforced on the first chunk
    (before any row is retained) and the reservoir is bounded by a
    cumulative retained-cells budget, not just a row count -- a
    100k-row sample of a 2,000-column file previously retained
    200M cells and only failed the cell cap in post-processing,
    after the memory was already spent. Wide files now sample down
    to ``MAX_DATASET_CELLS // n_columns`` rows instead.
    """
    sample_limit = _positive_integer_setting(
        "MAX_ROWS_SAMPLE", settings.MAX_ROWS_SAMPLE
    )
    column_limit = _positive_integer_setting(
        "MAX_DATASET_COLUMNS", settings.MAX_DATASET_COLUMNS
    )
    cell_budget = _positive_integer_setting(
        "MAX_DATASET_CELLS", settings.MAX_DATASET_CELLS
    )
    chunk_size = _positive_integer_setting("CSV_CHUNK_SIZE", settings.CSV_CHUNK_SIZE)
    if chunk_size > 1_000_000:
        raise DataLoadError(
            "Invalid configuration: CSV_CHUNK_SIZE cannot exceed 1,000,000 rows."
        )
    seed = _sampling_seed()

    random_source = random.Random(int(seed))
    reservoir: list[tuple[int, tuple[Any, ...]]] = []
    columns: list[Any] | None = None
    dtype_kinds: list[set[str]] = []
    source_non_null: np.ndarray | None = None
    source_rows = 0
    # Effective reservoir size; narrowed on the first chunk once the
    # column count (and thus cells per retained row) is known.
    effective_limit = sample_limit
    try:
        with pd.read_csv(source, sep=sep, chunksize=chunk_size, header=header) as reader:
            for chunk in reader:
                if columns is None:
                    columns = list(chunk.columns)
                    if len(columns) > column_limit:
                        raise DataLoadError(
                            f"Dataset has too many columns (limit {column_limit})."
                        )
                    if len(columns) > cell_budget:
                        raise DataLoadError(
                            f"Dataset has too many cells (limit {cell_budget})."
                        )
                    if columns:
                        effective_limit = min(
                            sample_limit, cell_budget // len(columns)
                        )
                    dtype_kinds = [set() for _ in columns]
                    source_non_null = np.zeros(len(columns), dtype=bool)
                elif list(chunk.columns) != columns:
                    raise DataLoadError(
                        "CSV column headers changed between chunks; the file cannot be loaded safely."
                    )

                if len(columns or ()):
                    chunk_non_null = chunk.notna().any(axis=0).to_numpy(dtype=bool)
                    source_non_null |= chunk_non_null
                    for position, dtype in enumerate(chunk.dtypes):
                        dtype_kinds[position].add(getattr(dtype, "kind", "O"))

                for row_values in chunk.itertuples(index=False, name=None):
                    source_position = source_rows
                    if source_rows < effective_limit:
                        reservoir.append((source_position, row_values))
                    else:
                        replacement = random_source.randrange(source_rows + 1)
                        if replacement < effective_limit:
                            reservoir[replacement] = (source_position, row_values)
                    source_rows += 1
                # Do not keep a completed parser chunk alive while reading the next.
                chunk = None

        if source_rows == 0:
            raise DataLoadError("CSV contains headers but no data rows.")
        if columns is None:
            raise DataLoadError("CSV file is empty or has no header row.")

        reservoir.sort(key=lambda item: item[0])
        source_row_ids = [int(position) for position, _ in reservoir]
        sample_records = [values for _, values in reservoir]
        sampled = pd.DataFrame.from_records(
            sample_records, columns=columns
        )
        if header is None:
            sampled.columns = [f"column_{position + 1}" for position in range(len(columns))]
        reservoir.clear()
        del sample_records
        numeric_kinds = {"i", "u", "f"}
        dtype_fallback = []
        for position, kinds in enumerate(dtype_kinds):
            preserve_object = (
                not kinds
                or not kinds.issubset(numeric_kinds | {"b"})
                or ("b" in kinds and len(kinds) > 1)
                or ("i" in kinds and "u" in kinds)
            )
            promote_float = kinds.issubset(numeric_kinds) and "f" in kinds
            if preserve_object or promote_float:
                values = sampled.iloc[:, position]
                if preserve_object and values.dtype != object:
                    dtype_fallback.append((position, values.astype(object)))
                elif promote_float and not pd.api.types.is_float_dtype(values.dtype):
                    dtype_fallback.append(
                        (position, pd.to_numeric(values).astype(float))
                    )
        if hasattr(sampled, "isetitem"):
            for position, values in dtype_fallback:
                sampled.isetitem(position, values)
        elif dtype_fallback:
            rebuilt = [sampled.iloc[:, position] for position in range(sampled.shape[1])]
            for position, values in dtype_fallback:
                rebuilt[position] = values
            sampled = pd.concat(rebuilt, axis=1)
            sampled.columns = columns

        sampled.attrs["_source_non_null_mask"] = (
            source_non_null.tolist() if source_non_null is not None else []
        )
        sampled.attrs["loading_metadata"] = {
            "original_row_count": int(source_rows),
            "loaded_row_count": int(len(sampled)),
            "sampling_applied": source_rows > effective_limit,
            "sampling_limit": effective_limit,
            "sampling_method": "reservoir" if source_rows > effective_limit else "none",
            "sampling_seed": int(seed),
            "sampling_warning": SAMPLING_WARNING if source_rows > effective_limit else None,
            "chunk_size": chunk_size,
        }
        sampled.attrs["_source_row_ids"] = source_row_ids
        sampled.attrs["_source_row_id_kind"] = "source_row_position"
        sampled.attrs["_source_row_scope"] = (
            "loaded_sample" if source_rows > effective_limit else "full_source"
        )
        return sampled
    except DataLoadError:
        raise
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError, ValueError) as exc:
        raise DataLoadError(f"Failed to read CSV data: {exc}") from exc
    except Exception as exc:
        raise DataLoadError(f"Failed to read CSV data: {exc}") from exc


def _ensure_seekable(source):
    """Return a seekable binary stream, spooling to disk if needed.

    Parse preflight (BE-3) inspects the payload before pandas reads
    it, so the stream must support rewinding. All current callers
    already pass seekable streams; spooling is the safe fallback and
    is itself size-capped.
    """
    seekable = getattr(source, "seekable", None)
    if callable(seekable) and seekable():
        return source
    if hasattr(source, "seek") and hasattr(source, "tell"):
        try:
            source.tell()
            return source
        except (OSError, ValueError):
            pass
    limit = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    spooled = tempfile.TemporaryFile(mode="w+b")
    total = 0
    while chunk := source.read(DOWNLOAD_CHUNK_SIZE):
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        total += len(chunk)
        if total > limit:
            spooled.close()
            raise DataLoadError("File too large.")
        spooled.write(chunk)
    spooled.seek(0)
    return spooled


def _source_size(source) -> int:
    position = source.tell()
    source.seek(0, io.SEEK_END)
    size = source.tell()
    source.seek(position)
    return size


def _check_parse_size_cap(source) -> int:
    size = _source_size(source)
    if size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise DataLoadError("File too large.")
    return size


def _preflight_xlsx(source) -> None:
    """Bound XLSX zip expansion before openpyxl materializes it (BE-3).

    A small .xlsx can declare gigabytes of uncompressed XML; the zip
    central directory states entry count and uncompressed sizes up
    front, so reject from metadata without inflating anything.
    """
    try:
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            if len(entries) > settings.MAX_XLSX_ZIP_ENTRIES:
                raise DataLoadError(
                    "Excel workbook has too many entries "
                    f"(limit {settings.MAX_XLSX_ZIP_ENTRIES})."
                )
            total_uncompressed = 0
            for entry in entries:
                if entry.flag_bits & 0x1:
                    raise DataLoadError(
                        "Encrypted Excel workbooks are not supported."
                    )
                total_uncompressed += entry.file_size
                if total_uncompressed > settings.MAX_XLSX_UNCOMPRESSED_BYTES:
                    raise DataLoadError(
                        "Excel workbook uncompressed size exceeds the "
                        f"{settings.MAX_XLSX_UNCOMPRESSED_BYTES // (1024 * 1024)} MB limit."
                    )
    except zipfile.BadZipFile as exc:
        raise DataLoadError(
            "Failed to read data (.xlsx): invalid Excel workbook."
        ) from exc
    finally:
        source.seek(0)


def _scan_json_array(source) -> bool:
    """Stream-count a top-level JSON array without retaining records.

    Returns False when the payload is not a JSON array (column/split
    orientations are handled by the caller under a byte ceiling).
    Row/column/cell caps are enforced during the scan (BE-3), so the
    subsequent ``pd.read_json`` materialization is already bounded.
    Each decoded element is discarded immediately; peak memory is
    one element plus a bounded lookahead buffer.
    """
    decoder = json.JSONDecoder()
    text_decoder = codecs.getincrementaldecoder("utf-8-sig")()
    buffer = ""
    pos = 0
    eof = False

    def fill(min_new: int = 0) -> None:
        nonlocal buffer, pos, eof
        if pos > 65_536:
            buffer = buffer[pos:]
            pos = 0
        # Audit Low (quadratic CPU): a large single element used to
        # be re-decoded from its start after every fixed-size chunk,
        # so scanning an N-byte record cost O(N^2 / chunk). Callers
        # retrying an incomplete element pass min_new >= the pending
        # element size, doubling the buffer each retry; total decode
        # and copy work is then O(N). Parts are joined once per fill
        # for the same reason.
        parts: list[str] = []
        gained = 0
        try:
            while not eof and gained <= min_new:
                chunk = source.read(DOWNLOAD_CHUNK_SIZE)
                if not chunk:
                    eof = True
                    parts.append(text_decoder.decode(b"", final=True))
                else:
                    if isinstance(chunk, str):
                        chunk = chunk.encode("utf-8")
                    decoded = text_decoder.decode(chunk)
                    parts.append(decoded)
                    gained += len(decoded)
        except UnicodeDecodeError as exc:
            raise DataLoadError(
                f"Failed to read data (.json): {exc}"
            ) from exc
        if parts:
            buffer += "".join(parts)

    def peek_non_ws() -> str:
        nonlocal pos
        while True:
            while pos < len(buffer) and buffer[pos] in " \t\r\n":
                pos += 1
            if pos < len(buffer):
                return buffer[pos]
            if eof:
                return ""
            fill()

    try:
        if peek_non_ws() != "[":
            return False
        pos += 1
        rows = 0
        max_columns = 0
        if peek_non_ws() == "]":
            pos += 1
        else:
            while True:
                # Decode one element, refilling while it is incomplete.
                while True:
                    peek_non_ws()
                    try:
                        value, end = decoder.raw_decode(buffer, pos)
                    except json.JSONDecodeError as exc:
                        if eof:
                            raise DataLoadError(
                                f"Failed to read data (.json): {exc}"
                            ) from exc
                        if len(buffer) - pos > settings.MAX_JSON_NONARRAY_BYTES:
                            raise DataLoadError(
                                "JSON record is too large to load safely."
                            ) from exc
                        fill(min_new=len(buffer) - pos)
                        continue
                    except RecursionError as exc:
                        raise DataLoadError(
                            "Failed to read data (.json): "
                            "nesting is too deep."
                        ) from exc
                    if end == len(buffer) and not eof:
                        # A scalar (e.g. a number) may continue in the
                        # next chunk; refill and decode it whole.
                        fill(min_new=end - pos)
                        continue
                    break
                pos = end
                rows += 1
                if rows > settings.MAX_JSON_ROWS:
                    raise DataLoadError(
                        f"Dataset has too many rows "
                        f"(limit {settings.MAX_JSON_ROWS})."
                    )
                if isinstance(value, dict):
                    max_columns = max(max_columns, len(value))
                    if max_columns > settings.MAX_DATASET_COLUMNS:
                        raise DataLoadError(
                            "Dataset has too many columns "
                            f"(limit {settings.MAX_DATASET_COLUMNS})."
                        )
                del value
                if rows * max(1, max_columns) > settings.MAX_DATASET_CELLS:
                    raise DataLoadError(
                        "Dataset has too many cells "
                        f"(limit {settings.MAX_DATASET_CELLS})."
                    )
                delimiter = peek_non_ws()
                if delimiter == ",":
                    pos += 1
                    continue
                if delimiter == "]":
                    pos += 1
                    break
                raise DataLoadError(
                    "Failed to read data (.json): invalid JSON array."
                )
        if peek_non_ws() != "":
            raise DataLoadError(
                "Failed to read data (.json): trailing content after array."
            )
        return True
    finally:
        source.seek(0)


def _read_jsonl_capped(source) -> pd.DataFrame:
    """Read JSONL in chunks, enforcing row/column/cell caps (BE-3)."""
    chunks: list[pd.DataFrame] = []
    rows = 0
    with pd.read_json(source, lines=True, chunksize=10_000) as reader:
        for chunk in reader:
            rows += len(chunk)
            if rows > settings.MAX_JSON_ROWS:
                raise DataLoadError(
                    f"Dataset has too many rows "
                    f"(limit {settings.MAX_JSON_ROWS})."
                )
            if chunk.shape[1] > settings.MAX_DATASET_COLUMNS:
                raise DataLoadError(
                    "Dataset has too many columns "
                    f"(limit {settings.MAX_DATASET_COLUMNS})."
                )
            if rows * max(1, chunk.shape[1]) > settings.MAX_DATASET_CELLS:
                raise DataLoadError(
                    "Dataset has too many cells "
                    f"(limit {settings.MAX_DATASET_CELLS})."
                )
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame()
    if len(chunks) == 1:
        return chunks[0]
    return pd.concat(chunks, ignore_index=True)


def _read_source(
    source,
    fmt: str,
    *,
    delimiter: str = "auto",
    has_header: bool = True,
) -> pd.DataFrame:
    """Read one supported source, chunking CSV/TSV and preflighting others."""
    if fmt in {".csv", ".tsv"}:
        sep = delimiter
        if sep == "auto":
            sep = "\t" if fmt == ".tsv" else ","
        return _read_csv_chunked(source, sep=sep, header=0 if has_header else None)
    try:
        if fmt in (".xlsx", ".xls"):
            source = _ensure_seekable(source)
            _check_parse_size_cap(source)
            if fmt == ".xlsx":
                _preflight_xlsx(source)
            # Legacy .xls (OLE) has no zip directory to preflight; it
            # remains bounded by the file-size cap above.
            source.seek(0)
            return pd.read_excel(source)
        if fmt == ".json":
            source = _ensure_seekable(source)
            size = _check_parse_size_cap(source)
            if not _scan_json_array(source):
                # Column/split orientations cannot be streamed with
                # the stdlib decoder; bound them by bytes instead.
                if size > settings.MAX_JSON_NONARRAY_BYTES:
                    raise DataLoadError(
                        "JSON dataset is too large to load safely "
                        f"(limit {settings.MAX_JSON_NONARRAY_BYTES // (1024 * 1024)} MB "
                        "for non-array JSON; use a JSON array of records "
                        "or JSONL for larger datasets)."
                    )
            source.seek(0)
            return pd.read_json(source)
        if fmt == ".jsonl":
            source = _ensure_seekable(source)
            _check_parse_size_cap(source)
            source.seek(0)
            return _read_jsonl_capped(source)
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError(f"Failed to read data ({fmt}): {exc}") from exc
    raise DataLoadError(f"Unsupported format: {fmt}")


def _read_bytes(content: bytes, fmt: str) -> pd.DataFrame:
    """Read raw bytes through the same format-specific loader as local files."""
    return _read_source(io.BytesIO(content), fmt)


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, disambiguating collisions deterministically.

    ``"a b"`` and ``"a_b"`` both normalize to ``a_b``; silently keeping
    duplicate labels loses a column downstream (CR4). Later collisions
    get ``__2``, ``__3``... suffixes and every rename is recorded in
    ``df.attrs["column_renames"]`` for loading metadata.
    """
    # Renaming the axis does not mutate the caller's frame; a shallow view
    # avoids copying every loaded cell solely to normalize column names.
    df = df.copy(deep=False)
    normalized = [
        str(c).strip().replace(" ", "_") or f"unnamed_{position}"
        for position, c in enumerate(df.columns)
    ]
    taken = set(normalized)
    used: set[str] = set()
    cleaned: list[str] = []
    renames: list[dict[str, str]] = []
    for original, name in zip(df.columns, normalized, strict=False):
        candidate = name
        if candidate in used:
            suffix = 2
            candidate = f"{name}__{suffix}"
            while candidate in used or candidate in taken:
                suffix += 1
                candidate = f"{name}__{suffix}"
        used.add(candidate)
        cleaned.append(candidate)
        if candidate != str(original):
            renames.append({"from": str(original), "to": candidate})
    df.columns = cleaned
    if renames:
        df.attrs["column_renames"] = renames
    return df


def _post_process(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Light cleaning after loading."""
    loading_metadata = dict(df.attrs.get("loading_metadata", {}))
    source_non_null_mask = df.attrs.get("_source_non_null_mask")
    source_row_ids = df.attrs.get("_source_row_ids")
    source_row_id_kind = df.attrs.get("_source_row_id_kind")
    source_row_scope = df.attrs.get("_source_row_scope")
    if not isinstance(source_row_ids, (list, tuple)) or len(source_row_ids) != len(df):
        source_row_ids = list(range(len(df)))
        sampled_before_postprocess = bool(
            loading_metadata.get("sampling_applied", False)
        )
        source_row_id_kind = (
            "loaded_row_position" if sampled_before_postprocess else "source_row_position"
        )
        source_row_scope = "loaded_sample" if sampled_before_postprocess else "full_source"
    sample_limit = _positive_integer_setting(
        "MAX_ROWS_SAMPLE", settings.MAX_ROWS_SAMPLE
    )
    original_row_count = int(loading_metadata.get("original_row_count", len(df)))
    if df.empty:
        raise DataLoadError("Dataset is empty.")
    if df.shape[1] > settings.MAX_DATASET_COLUMNS:
        raise DataLoadError(
            f"Dataset has too many columns (limit {settings.MAX_DATASET_COLUMNS})."
        )
    if df.shape[0] * df.shape[1] > settings.MAX_DATASET_CELLS:
        raise DataLoadError(
            f"Dataset has too many cells (limit {settings.MAX_DATASET_CELLS})."
        )

    df = _clean_columns(df)
    if isinstance(source_non_null_mask, list) and len(source_non_null_mask) == df.shape[1]:
        keep_columns = [
            position
            for position, is_non_null in enumerate(source_non_null_mask)
            if is_non_null
        ]
        if len(keep_columns) != df.shape[1]:
            df = df.iloc[:, keep_columns]
    else:
        df = df.dropna(axis=1, how="all")

    if not loading_metadata and len(df) > sample_limit:
        logger.info("Sampling %d rows from %d", sample_limit, len(df))
        selected_positions = sorted(
            random.Random(_sampling_seed()).sample(range(len(df)), sample_limit)
        )
        source_row_ids = [source_row_ids[position] for position in selected_positions]
        df = df.iloc[selected_positions].reset_index(drop=True)

    # CR13: elementwise cleanup. ``astype(str)`` turned real missing values
    # into the category "None" and erased legitimate "nan"/"None" strings.
    def _clean_object_value(value):
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        try:
            if value is None or bool(pd.isna(value)):
                return None
        except (TypeError, ValueError):
            pass
        return value

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].map(_clean_object_value)

    if not loading_metadata:
        sampled = original_row_count > sample_limit
        loading_metadata = {
            "original_row_count": original_row_count,
            "loaded_row_count": int(len(df)),
            "sampling_applied": sampled,
            "sampling_limit": sample_limit,
            "sampling_method": "uniform_random_sample" if sampled else "none",
            "sampling_seed": _sampling_seed(),
            "sampling_warning": SAMPLING_WARNING if sampled else None,
            "chunk_size": None,
        }
    else:
        loading_metadata["loaded_row_count"] = int(len(df))
        if loading_metadata.get("sampling_applied"):
            loading_metadata.setdefault("sampling_warning", SAMPLING_WARNING)
    if len(source_row_ids) != len(df):
        raise DataLoadError("Source row identity metadata does not match the loaded rows.")
    sampled = bool(loading_metadata.get("sampling_applied", False))
    df.attrs["_source_row_ids"] = list(source_row_ids)
    df.attrs["_source_row_id_kind"] = str(source_row_id_kind or "source_row_position")
    df.attrs["_source_row_scope"] = (
        "loaded_sample" if sampled else str(source_row_scope or "full_source")
    )
    column_renames = df.attrs.get("column_renames")
    if column_renames:
        loading_metadata["column_renames"] = column_renames
    df.attrs["loading_metadata"] = loading_metadata

    source_label = (
        "remote URL"
        if source.startswith(("http://", "https://"))
        else source
    )
    logger.info("Loaded %s: shape=%s", source_label, df.shape)
    return df


def load_from_bytes(content: bytes, filename: str) -> pd.DataFrame:
    """Load a DataFrame from uploaded bytes."""
    fmt = Path(filename).suffix.lower()
    if fmt not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(f"Unsupported extension: {fmt}")
    df = _read_bytes(content, fmt)
    return _post_process(df, source=f"upload:{filename}")


def _pinned_url(parsed, pinned_ip: str, port: int, default_port: int) -> str:
    """Build the SSRF-pinned URL; IPv6 literals need brackets in netloc (CR26)."""
    host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    netloc = host if port == default_port else f"{host}:{port}"
    return urlunparse((
        parsed.scheme, netloc, parsed.path, parsed.params,
        parsed.query, parsed.fragment,
    ))


def download_url_to_temp(
    url: str,
    content,
    max_bytes: int | None = None,
    *,
    transport=None,
    clock=None,
) -> str:
    """Download a URL into a size-bounded temp file (SSRF-hardened).

    Shared by tabular URL import and image ZIP URL import; callers pass
    their own ceiling.  Returns the final URL after redirects.

    BE-12: bounded by a total monotonic deadline across redirects and
    a minimum average throughput after a grace period, on top of the
    per-read timeout — a source trickling one chunk per read window
    cannot hold the worker indefinitely. ``transport``/``clock`` are
    test seams only.
    """
    if max_bytes is None:
        max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    monotonic = clock or time.monotonic
    started_at = monotonic()
    total_timeout = float(settings.URL_DOWNLOAD_TOTAL_TIMEOUT_SECONDS)
    min_throughput = float(settings.URL_DOWNLOAD_MIN_THROUGHPUT_BPS)
    grace = float(settings.URL_DOWNLOAD_THROUGHPUT_GRACE_SECONDS)

    def _check_deadline(downloaded: int) -> None:
        elapsed = monotonic() - started_at
        if elapsed > total_timeout:
            raise DataSourceTimeout(
                "The remote dataset source timed out "
                f"(exceeded the {int(total_timeout)}s download deadline)."
            )
        if (
            min_throughput > 0
            and elapsed > grace
            and downloaded / elapsed < min_throughput
        ):
            raise DataSourceTimeout(
                "The remote dataset source is too slow "
                f"(below {int(min_throughput)} bytes/s average throughput)."
            )

    current_url = url
    downloaded_bytes = 0
    for redirect_number in range(MAX_REDIRECTS + 1):
        _check_deadline(downloaded_bytes)
        _validate_remote_file_type(current_url)
        pinned_ip = _validate_remote_url(current_url)
        parsed = urlparse(current_url)
        hostname = parsed.hostname
        scheme = parsed.scheme.lower()

        default_port = 443 if scheme == "https" else 80
        try:
            port = parsed.port or default_port
        except ValueError as exc:
            raise DataLoadError("URL contains an invalid port.") from exc

        if parsed.username or parsed.password:
            # CR26: userinfo was silently dropped by pinning; reject it
            # explicitly instead of fetching a different URL than supplied.
            raise DataLoadError(
                "URLs with embedded credentials are not supported for import; "
                "remove the userinfo and retry."
            )
        pinned_url = _pinned_url(parsed, pinned_ip, port, default_port)

        host_header = hostname if ":" not in hostname else f"[{hostname}]"
        if port != default_port:
            host_header += f":{port}"
        extensions: dict[str, str] = {}
        if scheme == "https":
            extensions["sni_hostname"] = hostname

        try:
            with httpx.Client(
                timeout=httpx.Timeout(
                    60.0,
                    connect=5.0,
                    read=60.0,
                    write=10.0,
                    pool=5.0,
                ),
                follow_redirects=False,
                trust_env=False,
                transport=transport,
                limits=httpx.Limits(max_connections=1, max_keepalive_connections=0),
            ) as client:
                with client.stream(
                    "GET",
                    pinned_url,
                    headers={"Host": host_header},
                    extensions=extensions,
                ) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = (
                            response.headers.get("Location")
                            or response.headers.get("location")
                        )
                        if not location:
                            raise DataLoadError(
                                "URL redirect did not provide a destination."
                            )
                        if redirect_number >= MAX_REDIRECTS:
                            raise DataLoadError("Too many URL redirects.")
                        current_url = urljoin(current_url, location)
                        continue

                    response.raise_for_status()
                    content_length = (
                        response.headers.get("Content-Length")
                        or response.headers.get("content-length")
                    )
                    if content_length:
                        try:
                            if int(content_length) > max_bytes:
                                raise DataLoadError(
                                    f"File exceeds {max_bytes // (1024 * 1024)} MB."
                                )
                        except ValueError:
                            logger.warning(
                                "Ignoring invalid Content-Length header from a remote dataset source"
                            )

                    for chunk in response.iter_bytes(chunk_size=DOWNLOAD_CHUNK_SIZE):
                        if not chunk:
                            continue
                        downloaded_bytes += len(chunk)
                        _check_deadline(downloaded_bytes)
                        if downloaded_bytes > max_bytes:
                            raise DataLoadError(
                                f"File exceeds {max_bytes // (1024 * 1024)} MB."
                            )
                        content.write(chunk)
                    return current_url
        except DataLoadError:
            raise
        except httpx.TimeoutException as exc:
            raise DataSourceTimeout(
                "The remote dataset source timed out."
            ) from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429 or exc.response.status_code >= 500:
                raise DataSourceUnavailable(
                    "The remote dataset source returned an error."
                ) from exc
            raise DataLoadError(
                "The remote dataset source rejected the request."
            ) from exc
        except httpx.RequestError as exc:
            raise DataSourceUnavailable(
                "The remote dataset source could not be reached."
            ) from exc
    raise DataLoadError("Too many URL redirects.")


_download_url_to_temp = download_url_to_temp


def _zip_dataset_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    entries = archive.infolist()
    if len(entries) > MAX_ZIP_ENTRIES:
        raise DataLoadError("ZIP archive contains too many entries.")
    members: list[zipfile.ZipInfo] = []
    seen_names: set[str] = set()
    for info in entries:
        name = info.filename.replace("\\", "/")
        path_name = name[:-1] if info.is_dir() and name.endswith("/") else name
        path = PurePosixPath(path_name)
        mode = info.external_attr >> 16
        if (
            not name
            or len(name) > 1024
            or "\x00" in name
            or name.startswith("/")
            or path.is_absolute()
            or any(part in {"", ".", ".."} for part in path_name.split("/"))
            or (path.parts and ":" in path.parts[0])
            or (stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)))
        ):
            raise DataLoadError("ZIP archive contains an unsafe entry.")
        if info.is_dir():
            continue
        if name in seen_names:
            raise DataLoadError("ZIP archive contains duplicate file names.")
        seen_names.add(name)
        suffix = Path(name).suffix.lower()
        if suffix in SUPPORTED_EXTENSIONS:
            if info.flag_bits & 0x1:
                raise DataLoadError("Encrypted ZIP entries are not supported.")
            if info.compress_type not in {
                zipfile.ZIP_STORED,
                zipfile.ZIP_DEFLATED,
                zipfile.ZIP_BZIP2,
                zipfile.ZIP_LZMA,
            }:
                raise DataLoadError("ZIP archive uses an unsupported compression method.")
            members.append(info)
    if len(members) > 100:
        raise DataLoadError("ZIP archive contains too many supported data files.")
    return members


def _load_url_frame(
    url: str,
    *,
    delimiter: str,
    has_header: bool,
    archive_member: str | None,
    expected_sha256: str | None = None,
) -> tuple[pd.DataFrame | None, list[str], str]:
    if delimiter not in {"auto", ",", "\t", ";", "|"}:
        raise DataLoadError("Unsupported dataset delimiter.")
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    with tempfile.TemporaryFile(mode="w+b") as content:
        final_url = _download_url_to_temp(url, content)
        digest = hashlib.sha256()
        content.seek(0)
        while chunk := content.read(DOWNLOAD_CHUNK_SIZE):
            digest.update(chunk)
        content_sha256 = digest.hexdigest()
        content.seek(0)
        if expected_sha256 and not hmac.compare_digest(expected_sha256, content_sha256):
            raise DataSourceChanged(
                "The remote dataset changed after preview. Preview it again before importing."
            )
        fmt = _detect_format(final_url) or _sniff_format(content)
        content.seek(0)
        if fmt != ".zip":
            return _post_process(
                _read_source(
                    content,
                    fmt,
                    delimiter=delimiter,
                    has_header=has_header,
                ),
                source=url,
            ), [], content_sha256

        try:
            with zipfile.ZipFile(content) as archive:
                members = _zip_dataset_members(archive)
                member_names = [info.filename.replace("\\", "/") for info in members]
                if not members:
                    raise DataLoadError(
                        "ZIP archive contains no supported dataset files."
                    )
                if archive_member is None and len(members) > 1:
                    return None, member_names, content_sha256
                chosen_index = 0 if archive_member is None else next(
                    (
                        index for index, name in enumerate(member_names)
                        if name == archive_member
                    ),
                    -1,
                )
                if chosen_index < 0:
                    raise DataLoadError(
                        "Selected file is not a supported member of the ZIP archive."
                    )
                selected = members[chosen_index]
                if selected.flag_bits & 0x1:
                    raise DataLoadError("Encrypted ZIP entries are not supported.")
                if selected.file_size > max_bytes:
                    raise DataLoadError(
                        f"Uncompressed dataset exceeds {settings.MAX_FILE_SIZE_MB} MB."
                    )
                with archive.open(selected) as zipped_source:
                    with tempfile.TemporaryFile(mode="w+b") as extracted:
                        extracted_bytes = 0
                        while chunk := zipped_source.read(DOWNLOAD_CHUNK_SIZE):
                            extracted_bytes += len(chunk)
                            if extracted_bytes > max_bytes:
                                raise DataLoadError(
                                    f"Uncompressed dataset exceeds {settings.MAX_FILE_SIZE_MB} MB."
                                )
                            extracted.write(chunk)
                        extracted.seek(0)
                        frame = _read_source(
                            extracted,
                            Path(member_names[chosen_index]).suffix.lower(),
                            delimiter=delimiter,
                            has_header=has_header,
                        )
        except zipfile.BadZipFile as exc:
            raise DataLoadError("The remote ZIP archive is invalid.") from exc
    return _post_process(frame, source=url), [], content_sha256


def preview_from_url(
    url: str,
    *,
    delimiter: str = "auto",
    has_header: bool = True,
    archive_member: str | None = None,
) -> tuple[pd.DataFrame | None, list[str], str]:
    """Load a safe preview or return supported ZIP members for selection."""
    return _load_url_frame(
        url,
        delimiter=delimiter,
        has_header=has_header,
        archive_member=archive_member,
    )


def load_from_url(
    url: str,
    *,
    delimiter: str = "auto",
    has_header: bool = True,
    archive_member: str | None = None,
    expected_sha256: str | None = None,
) -> pd.DataFrame:
    """Load a DataFrame from a URL after SSRF and size checks.

    DNS is resolved once, validated, and then pinned: the actual request
    targets the validated IP while preserving the original Host header and
    TLS SNI. This prevents DNS rebinding between validation and connection.
    """
    frame, members, _content_sha256 = _load_url_frame(
        url,
        delimiter=delimiter,
        has_header=has_header,
        archive_member=archive_member,
        expected_sha256=expected_sha256,
    )
    if frame is None:
        raise DataLoadError(
            f"ZIP archive contains multiple supported files: {', '.join(members)}"
        )
    return frame


def _validate_remote_url(url: str) -> str:
    """Reject non-web URLs and destinations that resolve to local networks.

    Returns the resolved IP address to pin. Callers MUST use this IP in the
    actual request (with a Host header) to prevent DNS rebinding.
    """
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise DataLoadError("URL must use http:// or https://")
    if scheme == "http" and is_remote_deployment(settings):
        # Plain HTTP import is a local-dev convenience only (M-03):
        # remotely it allows interception/tampering of the source.
        raise DataLoadError(
            "URL must use https:// on a remotely accessible deployment."
        )
    if not parsed.hostname:
        raise DataLoadError("URL must include a hostname.")
    # Only standard web ports (M-03): the platform must not be usable
    # to probe arbitrary public services.
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise DataLoadError("URL contains an invalid port.") from exc
    if explicit_port is not None and explicit_port not in {80, 443}:
        raise DataLoadError("URL port must be 80 or 443.")
    if explicit_port is not None and (
        (scheme == "https" and explicit_port == 80)
        or (scheme == "http" and explicit_port == 443)
    ):
        raise DataLoadError("URL port does not match its scheme.")
    logger.info(
        "Remote import destination host=%s scheme=%s",
        parsed.hostname, scheme,
    )

    hostname = parsed.hostname.rstrip(".").lower()
    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(".localhost"):
        raise DataLoadError("URL hostname is not allowed.")

    try:
        # Accessing .port validates malformed ports; requests use a separately
        # pinned URL below.
        _ = parsed.port
    except ValueError as exc:
        raise DataLoadError("URL contains an invalid port.") from exc

    # Literal IPs: validate directly.
    try:
        literal_ip = ipaddress.ip_address(hostname)
        if _is_blocked_ip(literal_ip):
            raise DataLoadError("URL resolves to a blocked address.")
        return str(literal_ip)
    except ValueError:
        pass

    # Resolve both address families within one total deadline. dnspython's
    # lifetime bounds the blocking resolver operation itself; socket timeout
    # handling after getaddrinfo would not provide this guarantee.
    deadline = time.monotonic() + DNS_RESOLUTION_TIMEOUT_SECONDS
    resolver = dns.resolver.Resolver(configure=True)
    resolved_ips: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
    try:
        for record_type in ("A", "AAAA"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise dns.exception.Timeout
            answer = resolver.resolve(
                f"{hostname}.",
                record_type,
                lifetime=remaining,
                search=False,
                raise_on_no_answer=False,
            )
            for record in answer:
                address = getattr(record, "address", None)
                if address:
                    resolved_ips.add(ipaddress.ip_address(address))
    except (TimeoutError, dns.exception.Timeout) as exc:
        raise DataSourceTimeout(
            "The remote dataset source hostname lookup timed out."
        ) from exc
    except (dns.exception.DNSException, OSError, ValueError) as exc:
        raise DataSourceUnavailable(
            "The remote dataset source hostname could not be resolved."
        ) from exc

    if not resolved_ips:
        raise DataLoadError("URL hostname did not resolve to an address.")

    blocked_ip = next(
        (address for address in resolved_ips if _is_blocked_ip(address)),
        None,
    )
    if blocked_ip is not None:
        raise DataLoadError("URL resolves to a blocked address.")

    # Pick the first valid IP; pin it for the actual request.
    pinned = next(iter(resolved_ips))
    return str(pinned)


def _validate_remote_file_type(url: str) -> None:
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix and suffix not in URL_SUPPORTED_EXTENSIONS:
        raise DataLoadError("The remote dataset file type is not supported.")


def _is_blocked_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return whether an address is not a public unicast destination.

    Shared predicate (fresh-review M1): requires ``is_global`` plus
    explicit denies for CGNAT, site-local, NAT64 and metadata
    addresses, with IPv4-mapped forms unwrapped -- the previous
    flag list missed 100.64.0.0/10 and fec0::/10 entirely.
    """
    return not is_public_ip(address)


def load_from_path(path: str | Path, format_hint: str | None = None) -> pd.DataFrame:
    """Load a DataFrame from a local path (used in tests)."""
    p = Path(path)
    if not p.exists():
        raise DataLoadError(f"File not found: {p}")
    if p.stat().st_size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise DataLoadError("File too large.")
    fmt = (format_hint or p.suffix).lower()
    if fmt and not fmt.startswith("."):
        fmt = f".{fmt}"
    if fmt not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(f"Unsupported extension: {fmt}")
    with p.open("rb") as source:
        df = _read_source(source, fmt)
    return _post_process(df, source=str(p))


def describe(df: pd.DataFrame) -> dict[str, Any]:
    """Structural description of the loaded data."""
    description = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "numeric_columns": list(df.select_dtypes(include="number").columns),
        "categorical_columns": list(df.select_dtypes(include="object").columns),
        "missing_total": int(df.isna().sum().sum()),
        "missing_per_column": {
            c: int(v) for c, v in df.isna().sum().items() if v > 0
        },
        "duplicate_rows": int(df.duplicated().sum()),
    }
    loading_metadata = df.attrs.get("loading_metadata")
    if isinstance(loading_metadata, dict):
        description["loading_metadata"] = dict(loading_metadata)
    return description
