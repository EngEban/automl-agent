"""Canonical, bounded-memory fingerprints for loaded tabular datasets."""
from __future__ import annotations

import hashlib
import os
import struct
import time
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time as datetime_time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


FINGERPRINT_ALGORITHM = "sha256:melyron-dataframe-v1"
FINGERPRINT_CACHE_VERSION = 1
_HASH_MAGIC = b"MELYRON-DATASET\x00FINGERPRINT\x00V1\x00"
_HASH_CHUNK_ROWS = 8192
_STRING_CHUNK_CHARS = 8192


@dataclass(frozen=True)
class DatasetFingerprintResult:
    """A content fingerprint or a safe explanation for why it is unavailable."""

    status: Literal["available", "unavailable"]
    algorithm: str
    sha256: str | None
    reason: str | None
    row_count: int
    column_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "algorithm": self.algorithm,
            "sha256": self.sha256,
            "reason": self.reason,
            "row_count": self.row_count,
            "column_count": self.column_count,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DatasetFingerprintResult":
        status = value.get("status")
        digest = value.get("sha256")
        reason = value.get("reason")
        if status not in {"available", "unavailable"}:
            raise ValueError("Fingerprint cache status is invalid.")
        if status == "available" and (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or reason is not None
        ):
            raise ValueError("Fingerprint cache digest is invalid.")
        if status == "unavailable" and (digest is not None or not isinstance(reason, str)):
            raise ValueError("Fingerprint cache unavailable result is invalid.")
        rows = value.get("row_count")
        columns = value.get("column_count")
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
            raise ValueError("Fingerprint cache row count is invalid.")
        if isinstance(columns, bool) or not isinstance(columns, int) or columns < 0:
            raise ValueError("Fingerprint cache column count is invalid.")
        return cls(
            status=status,
            algorithm=FINGERPRINT_ALGORITHM,
            sha256=digest,
            reason=reason,
            row_count=rows,
            column_count=columns,
        )


@dataclass(frozen=True)
class CachedFingerprintResult:
    """Fingerprint result and bounded cache timing metadata."""

    fingerprint: DatasetFingerprintResult
    cache_hit: bool
    computation_seconds: float
    cache_write_available: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.fingerprint.to_dict(),
            "cache_hit": self.cache_hit,
            "computation_seconds": round(float(self.computation_seconds), 6),
            "cache_write_available": self.cache_write_available,
        }


class _UnsupportedValue(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def compute_dataset_fingerprint(frame: pd.DataFrame) -> DatasetFingerprintResult:
    """Hash supported DataFrame content and schema without copying the full frame.

    Column order and row order are significant because preprocessing and feature
    selection tie-breaking use source column positions. The DataFrame index is
    omitted because the training path resets it and does not use it as a feature.
    Numeric arrays are converted in bounded row chunks to canonical little-endian
    values; object values use explicit typed encodings rather than ``repr`` or
    pickle. All supported missing scalars use the same marker within a column.
    """
    if not isinstance(frame, pd.DataFrame):
        return _unavailable("unsupported_input_type", frame)
    if frame.columns.has_duplicates:
        return _unavailable("duplicate_column_names", frame)

    digest = hashlib.sha256()
    digest.update(_HASH_MAGIC)
    _update_u64(digest, len(frame))
    _update_u64(digest, frame.shape[1])

    try:
        for column_index, column_name in enumerate(frame.columns):
            series = frame.iloc[:, column_index]
            dtype = series.dtype
            _update_u64(digest, column_index)
            _hash_column_name(digest, column_name)
            _hash_text(digest, str(dtype))
            _hash_dtype_metadata(digest, series)
            _hash_column_values(digest, series, column_index)
    except _UnsupportedValue as exc:
        return _unavailable(exc.reason, frame)
    except (TypeError, ValueError, OverflowError, UnicodeError) as exc:
        # An ambiguous or unsupported dataset identity must not become a
        # training error. Keep the reason bounded and free of cell contents.
        return _unavailable(f"fingerprint_encoding_failed:{type(exc).__name__}", frame)

    return DatasetFingerprintResult(
        status="available",
        algorithm=FINGERPRINT_ALGORITHM,
        sha256=digest.hexdigest(),
        reason=None,
        row_count=int(len(frame)),
        column_count=int(frame.shape[1]),
    )


def dataset_file_version(path: Path) -> dict[str, int] | None:
    """Return the loaded raw-cache identity used to invalidate session metadata."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return {
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "ctime_ns": int(stat.st_ctime_ns),
        "file_id": int(getattr(stat, "st_ino", 0)),
    }


def get_or_compute_cached_fingerprint(
    frame: pd.DataFrame,
    *,
    cache_path: Path | None,
    dataset_version: dict[str, int] | None,
) -> CachedFingerprintResult:
    """Reuse a per-session result only while that session's raw cache is unchanged."""
    if cache_path is not None and dataset_version is not None:
        cached = _read_cache(cache_path, dataset_version)
        if cached is not None:
            return CachedFingerprintResult(
                fingerprint=cached,
                cache_hit=True,
                computation_seconds=0.0,
                cache_write_available=True,
            )

    started = time.perf_counter()
    result = compute_dataset_fingerprint(frame)
    elapsed = time.perf_counter() - started
    write_available = False
    if cache_path is not None and dataset_version is not None:
        write_available = _write_cache(cache_path, dataset_version, result)
    return CachedFingerprintResult(
        fingerprint=result,
        cache_hit=False,
        computation_seconds=elapsed,
        cache_write_available=write_available,
    )


def _read_cache(
    cache_path: Path,
    dataset_version: dict[str, int],
) -> DatasetFingerprintResult | None:
    try:
        import json

        value = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            not isinstance(value, dict)
            or value.get("cache_version") != FINGERPRINT_CACHE_VERSION
            or value.get("algorithm") != FINGERPRINT_ALGORITHM
            or value.get("dataset_version") != dataset_version
        ):
            return None
        result = value.get("result")
        return DatasetFingerprintResult.from_dict(result) if isinstance(result, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _write_cache(
    cache_path: Path,
    dataset_version: dict[str, int],
    result: DatasetFingerprintResult,
) -> bool:
    import json

    temporary_path = cache_path.with_name(
        f".{cache_path.name}.{uuid.uuid4().hex}.tmp"
    )
    payload = {
        "cache_version": FINGERPRINT_CACHE_VERSION,
        "algorithm": FINGERPRINT_ALGORITHM,
        "dataset_version": dataset_version,
        "result": result.to_dict(),
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary_path, cache_path)
        return True
    except OSError:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _unavailable(reason: str, frame: Any) -> DatasetFingerprintResult:
    shape = getattr(frame, "shape", (0, 0))
    rows = int(shape[0]) if len(shape) > 0 else 0
    columns = int(shape[1]) if len(shape) > 1 else 0
    return DatasetFingerprintResult(
        status="unavailable",
        algorithm=FINGERPRINT_ALGORITHM,
        sha256=None,
        reason=reason,
        row_count=rows,
        column_count=columns,
    )


def _hash_dtype_metadata(digest, series: pd.Series) -> None:
    dtype = series.dtype
    _hash_text(digest, getattr(dtype, "name", str(dtype)))
    if isinstance(dtype, pd.CategoricalDtype):
        digest.update(b"CATEGORICAL\x00")
        digest.update(b"1" if dtype.ordered else b"0")
        _hash_text(digest, str(dtype.categories.dtype))
        _update_u64(digest, len(dtype.categories))
        for category in dtype.categories:
            _hash_scalar(digest, category)
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        digest.update(b"DATETIME\x00")
        timezone_value = getattr(dtype, "tz", None)
        _hash_timezone(digest, timezone_value, None)
    elif pd.api.types.is_timedelta64_dtype(dtype):
        digest.update(b"TIMEDELTA\x00")
    elif isinstance(dtype, np.dtype):
        _hash_text(digest, dtype.str)
    elif pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        numpy_dtype = getattr(dtype, "numpy_dtype", None)
        _hash_text(digest, np.dtype(numpy_dtype).str if numpy_dtype is not None else str(dtype))
    elif not (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
    ):
        raise _UnsupportedValue(f"unsupported_dtype:{type(dtype).__module__}.{type(dtype).__qualname__}")
    storage = getattr(dtype, "storage", None)
    if storage is not None:
        _hash_text(digest, str(storage))


def _hash_column_values(digest, series: pd.Series, column_index: int) -> None:
    dtype = series.dtype
    row_count = len(series)
    digest.update(b"VALUES\x00")
    _update_u64(digest, row_count)

    if isinstance(dtype, pd.CategoricalDtype):
        codes = series.cat.codes
        for start in range(0, row_count, _HASH_CHUNK_ROWS):
            values = codes.iloc[start : start + _HASH_CHUNK_ROWS].to_numpy(dtype=np.int64, copy=True)
            missing = values == -1
            values[missing] = 0
            _update_numeric_chunk(digest, values, missing)
        return

    if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
        for start in range(0, row_count, _HASH_CHUNK_ROWS):
            subset = series.iloc[start : start + _HASH_CHUNK_ROWS]
            try:
                values = np.asarray(subset.array.asi8, dtype=np.int64).copy()
            except (AttributeError, TypeError, ValueError) as exc:
                raise _UnsupportedValue(
                    f"unsupported_datetime_storage:column_index={column_index}"
                ) from exc
            missing = values == np.iinfo(np.int64).min
            values[missing] = 0
            _update_numeric_chunk(digest, values, missing)
        return

    if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        numpy_dtype = getattr(dtype, "numpy_dtype", None)
        base_dtype = np.dtype(numpy_dtype) if numpy_dtype is not None else np.dtype(dtype)
        if base_dtype.kind not in "biufc":
            raise _UnsupportedValue(
                f"unsupported_numeric_dtype:column_index={column_index}"
            )
        canonical_dtype = base_dtype.newbyteorder("<")
        for start in range(0, row_count, _HASH_CHUNK_ROWS):
            subset = series.iloc[start : start + _HASH_CHUNK_ROWS]
            try:
                values = subset.to_numpy(
                    dtype=base_dtype,
                    na_value=0,
                    copy=True,
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise _UnsupportedValue(
                    f"unsupported_numeric_values:column_index={column_index}"
                ) from exc
            missing = np.asarray(subset.isna(), dtype=bool)
            if base_dtype.kind in "fc":
                missing = missing | np.isnan(values)
            if missing.any():
                values[missing] = 0
            values = np.ascontiguousarray(values.astype(canonical_dtype, copy=False))
            _update_numeric_chunk(digest, values, missing)
        return

    for value in series.array:
        try:
            _hash_scalar(digest, value)
        except _UnsupportedValue as exc:
            raise _UnsupportedValue(
                f"{exc.reason}:column_index={column_index}"
            ) from exc


def _update_numeric_chunk(digest, values: np.ndarray, missing: np.ndarray) -> None:
    mask = np.packbits(np.asarray(missing, dtype=np.uint8), bitorder="big")
    digest.update(b"CHUNK\x00")
    _update_u64(digest, len(values))
    _update_u64(digest, len(mask))
    digest.update(memoryview(np.ascontiguousarray(mask)).cast("B"))
    _update_u64(digest, int(values.nbytes))
    digest.update(memoryview(np.ascontiguousarray(values)).cast("B"))


def _hash_scalar(digest, value: Any) -> None:
    if _is_missing(value):
        digest.update(b"MISSING\x00")
        return
    if isinstance(value, np.datetime64):
        unit, count = np.datetime_data(value.dtype)
        _hash_text(digest, "numpy_datetime64")
        _hash_text(digest, unit)
        _update_i64(digest, int(count))
        _update_i64(digest, int(value.astype("int64")))
        return
    if isinstance(value, np.timedelta64):
        unit, count = np.datetime_data(value.dtype)
        _hash_text(digest, "numpy_timedelta64")
        _hash_text(digest, unit)
        _update_i64(digest, int(count))
        _update_i64(digest, int(value.astype("int64")))
        return
    if isinstance(value, np.generic):
        digest.update(b"NUMPY_SCALAR\x00")
        _hash_text(digest, value.dtype.str)
        value = value.item()
        if _is_missing(value):
            digest.update(b"MISSING\x00")
            return
    if isinstance(value, bool):
        digest.update(b"BOOL\x00")
        digest.update(b"1" if value else b"0")
        return
    if isinstance(value, int):
        _hash_bytes(digest, b"INT\x00", str(value).encode("ascii"))
        return
    if isinstance(value, float):
        digest.update(b"FLOAT64\x00")
        digest.update(struct.pack(">d", value))
        return
    if isinstance(value, complex):
        digest.update(b"COMPLEX128\x00")
        digest.update(struct.pack(">dd", value.real, value.imag))
        return
    if isinstance(value, str):
        _hash_text(digest, value)
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        _hash_bytes(digest, b"BYTES\x00", bytes(value))
        return
    if isinstance(value, Decimal):
        _hash_bytes(digest, b"DECIMAL\x00", str(value).encode("ascii"))
        return
    if isinstance(value, pd.Timestamp):
        digest.update(b"PANDAS_TIMESTAMP\x00")
        _update_i64(digest, int(value.value))
        _hash_timezone(digest, value.tzinfo, value.to_pydatetime())
        return
    if isinstance(value, datetime):
        digest.update(b"DATETIME_OBJECT\x00")
        _hash_text(digest, value.isoformat(timespec="microseconds"))
        _update_u64(digest, int(value.fold))
        _hash_timezone(digest, value.tzinfo, value)
        return
    if isinstance(value, date):
        _hash_text(digest, "DATE_OBJECT")
        _hash_text(digest, value.isoformat())
        return
    if isinstance(value, datetime_time):
        digest.update(b"TIME_OBJECT\x00")
        _hash_text(digest, value.isoformat(timespec="microseconds"))
        _update_u64(digest, int(value.fold))
        _hash_timezone(digest, value.tzinfo, value)
        return
    if isinstance(value, timedelta):
        digest.update(b"TIMEDELTA_OBJECT\x00")
        _update_i64(
            digest,
            value.days * 86_400_000_000 + value.seconds * 1_000_000 + value.microseconds,
        )
        return
    raise _UnsupportedValue(
        f"unsupported_object_value_type:{type(value).__module__}.{type(value).__qualname__}"
    )


def _hash_column_name(digest, value: Any) -> None:
    """Keep typed missing-looking labels distinct from missing cell values."""
    if _is_missing(value):
        digest.update(b"COLUMN_LABEL_MISSING\x00")
        _hash_text(digest, f"{type(value).__module__}.{type(value).__qualname__}")
        if isinstance(value, (float, np.floating)):
            # NaN payloads do not affect pandas label lookup semantics.
            digest.update(b"FLOAT_NAN_LABEL\x00")
        elif isinstance(value, (complex, np.complexfloating)):
            digest.update(b"COMPLEX_NAN_LABEL\x00")
        return
    digest.update(b"COLUMN_LABEL_VALUE\x00")
    _hash_scalar(digest, value)


def _hash_timezone(digest, tzinfo, value: datetime | datetime_time | None) -> None:
    if tzinfo is None:
        digest.update(b"TIMEZONE_NAIVE\x00")
        return
    if isinstance(tzinfo, ZoneInfo):
        digest.update(b"TIMEZONE_ZONEINFO\x00")
        _hash_text(digest, tzinfo.key)
    elif isinstance(tzinfo, timezone):
        digest.update(b"TIMEZONE_FIXED_OFFSET\x00")
        _hash_text(digest, tzinfo.tzname(value))
    elif isinstance(getattr(tzinfo, "zone", None), str):
        digest.update(b"TIMEZONE_NAMED\x00")
        _hash_text(digest, tzinfo.zone)
    else:
        raise _UnsupportedValue(
            f"unsupported_timezone_type:{type(tzinfo).__module__}.{type(tzinfo).__qualname__}"
        )
    if value is not None:
        offset = value.utcoffset()
        if offset is None:
            raise _UnsupportedValue("timezone_offset_unavailable")
        _update_i64(digest, int(offset.total_seconds() * 1_000_000))


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating, complex, np.complexfloating)):
        return bool(np.isnan(value))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    if isinstance(value, Decimal):
        return value.is_nan()
    return False


def _hash_text(digest, value: str) -> None:
    if not isinstance(value, str):
        raise _UnsupportedValue("text_metadata_is_not_a_string")
    digest.update(b"TEXT\x00")
    _update_u64(digest, len(value))
    for start in range(0, len(value), _STRING_CHUNK_CHARS):
        digest.update(value[start : start + _STRING_CHUNK_CHARS].encode("utf-8"))


def _hash_bytes(digest, tag: bytes, value: bytes) -> None:
    digest.update(tag)
    _update_u64(digest, len(value))
    digest.update(value)


def _update_u64(digest, value: int) -> None:
    digest.update(struct.pack(">Q", int(value)))


def _update_i64(digest, value: int) -> None:
    digest.update(struct.pack(">q", int(value)))
