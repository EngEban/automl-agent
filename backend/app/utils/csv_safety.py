"""Spreadsheet formula-injection guard for exported CSV cells."""
from __future__ import annotations

from typing import Any

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def safe_cell(value: Any) -> Any:
    """Prefix formula-leading strings so spreadsheets treat them as text."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def sanitize_frame_for_csv(frame):
    """Copy of ``frame`` with formula-leading text cells/headers escaped.

    Only object/text columns are touched; numeric dtypes pass through
    unchanged so negative numbers are not mangled (BE-41).
    """
    import pandas as pd

    cleaned = frame.copy()
    cleaned.columns = [safe_cell(str(column)) for column in cleaned.columns]
    for column in cleaned.columns:
        values = cleaned[column]
        if values.dtype == object or isinstance(
            values.dtype, pd.StringDtype
        ):
            cleaned[column] = values.map(safe_cell)
    return cleaned
