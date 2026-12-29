"""Leakage-safe feature preprocessing and operation logging."""
from __future__ import annotations

import logging
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from app.core.data_profiler import date_parse_rate, is_date_like_series
from app.core.model_selector import (
    model_requires_nonnegative_input,
    model_requires_scaling,
    validate_target_column,
)
from app.schemas.preprocessing import PreprocessingConfig

logger = logging.getLogger(__name__)

MAX_CARDINALITY = 50
# M7: total transformed width cap (per-column caps alone allow
# unbounded width across many columns).
MAX_TRANSFORMED_FEATURES = 20_000
RARE_THRESHOLD = 0.05
_DATE_PARTS = ("year", "month", "day", "day_of_week")


def normalize_preprocessing_config(config: dict[str, Any] | PreprocessingConfig | None) -> dict[str, Any]:
    """Validate and normalize optional overrides without fitting any transformer."""
    if config is None:
        return {}
    if isinstance(config, PreprocessingConfig):
        validated = config
    else:
        validated = PreprocessingConfig.model_validate(config)
    normalized = validated.model_dump(exclude_none=True)
    if "numeric_fill_value" in normalized and not np.isfinite(normalized["numeric_fill_value"]):
        raise ValueError("numeric_fill_value must be finite.")
    return normalized


def validate_preprocessing_compatibility(
    config: dict[str, Any] | PreprocessingConfig | None,
    candidates: list[tuple[str, Any]],
) -> dict[str, Any]:
    """Reject explicit preprocessing choices that conflict with selected estimators."""
    normalized = normalize_preprocessing_config(config)
    if normalized.get("scaling") == "none":
        incompatible = [
            str(name) for name, model in candidates if model_requires_scaling(model)
        ]
        if incompatible:
            raise ValueError(
                "Scaling 'none' is incompatible with the selected model candidate(s) "
                "that use scale-sensitive estimators: "
                + ", ".join(incompatible)
                + ". Choose automatic or standard scaling, or select scale-insensitive models."
            )
    nonnegative_models = [
        str(name) for name, model in candidates
        if model_requires_nonnegative_input(model)
    ]
    if normalized.get("scaling") in {"none", "standard"} and nonnegative_models:
        raise ValueError(
            "Complement Naive Bayes requires nonnegative numeric features, so the "
            f"scaling choice '{normalized['scaling']}' is incompatible with "
            f"{', '.join(nonnegative_models)}. Choose automatic scaling."
        )
    return normalized


def _replace_infinite_values(values):
    """Replace infinities without learning statistics from the input rows."""
    if isinstance(values, pd.DataFrame):
        return values.replace([np.inf, -np.inf], np.nan)
    array = np.asarray(values, dtype=float).copy()
    array[~np.isfinite(array)] = np.nan
    return array


def _categorical_strings(values):
    """Normalize heterogeneous category values while preserving missingness."""
    frame = values if isinstance(values, pd.DataFrame) else pd.DataFrame(values)
    return frame.apply(
        lambda column: column.map(
            lambda value: np.nan if pd.isna(value) else str(value)
        )
    )


def prepare_xy(
    df: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.Series, list[dict[str, Any]]]:
    """Legacy helper returning X/y and cleaning operations.

    Deprecated (CR36): it encodes the target on all rows, which leaks if
    used before a split. Training code must use prepare_xy_for_training.
    """
    X, y, operations, _ = prepare_xy_with_target_encoder(df, target)
    return X, y, operations


def prepare_xy_with_target_encoder(
    df: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.Series, list[dict[str, Any]], LabelEncoder | None]:
    """Legacy eager-encoding helper; model training uses the split-safe helper.

    Deprecated (CR36): the target encoder is fitted on every row, so using
    the result across a train/holdout split leaks holdout label mapping.
    """
    warnings.warn(
        "prepare_xy_with_target_encoder fits the target encoder on all rows "
        "and can leak across a split; use prepare_xy_for_training and fit "
        "the encoder on training rows only.",
        DeprecationWarning, stacklevel=2,
    )
    X, y, operations = prepare_xy_for_training(df, target)
    target_encoder: LabelEncoder | None = None
    if y.dtype == "object" or y.dtype.name == "category" or pd.api.types.is_string_dtype(y.dtype):
        target_encoder = LabelEncoder()
        y = pd.Series(target_encoder.fit_transform(y), name=target)
        operations.append({
            "type": "target_encoding", "method": "LabelEncoder",
            "classes": [str(value) for value in target_encoder.classes_],
        })
    return X, y, operations, target_encoder


def _target_leakage_columns(
    frame: pd.DataFrame, target: str
) -> list[dict[str, Any]]:
    """Feature columns that are the target in disguise (ML-M2).

    Detects, conservatively and exactly: a verbatim copy of ``y``
    (including stringified values, at any size), a bijective
    relabelling of ``y`` (same cardinality, each feature value maps
    to exactly one target value and back), and a numeric affine
    copy (``a*y + b``, |correlation| indistinguishable from 1).
    The relabelling/affine checks require enough rows to be
    evidence rather than coincidence: a 3-row frame or a regression
    target with all-distinct values is trivially "bijective" with
    any distinct feature, so they need >=20 rows, a low-cardinality
    target, and >=5 rows per class.  A merely predictive or
    post-outcome column that is not a deterministic copy of the
    target cannot be recognised from values alone and is not flagged.
    Exact copies are dropped; affine copies and bijective
    relabellings are only warned about, because a legitimate
    predictor can be perfectly (even deterministically) related to
    the target in-sample — a synthetic ``y = 2*x + 1`` regression is
    indistinguishable from a scaled copy of ``y`` — and the user
    must judge whether it is available at prediction time.
    """
    y = frame[target]
    findings: list[dict[str, Any]] = []
    y_numeric = pd.to_numeric(y, errors="coerce")
    y_is_numeric = bool(y_numeric.notna().all()) and y_numeric.nunique() > 1
    enough_evidence = (
        len(frame) >= 20
        and y.nunique(dropna=True) <= 20
        and int(y.value_counts(dropna=False).min()) >= 5
    )
    for column in frame.columns:
        if column == target:
            continue
        series = frame[column]
        if series.isna().any():
            continue
        reason: str | None = None
        try:
            if bool((series.to_numpy() == y.to_numpy()).all()):
                reason = "exact copy of the target"
        except (TypeError, ValueError):
            pass
        if reason is None and bool(
            (series.astype(str).to_numpy() == y.astype(str).to_numpy()).all()
        ):
            reason = "exact copy of the target (stringified values)"
        if reason is None and len(frame) >= 20 and y_is_numeric:
            x_numeric = pd.to_numeric(series, errors="coerce")
            if x_numeric.notna().all() and x_numeric.nunique() > 1:
                corr = float(np.corrcoef(x_numeric, y_numeric)[0, 1])
                if np.isfinite(corr) and abs(corr) >= 1.0 - 1e-9:
                    reason = "numeric affine copy of the target"
        if reason is None and enough_evidence and series.nunique(dropna=True) == y.nunique(dropna=True):
            pairs = pd.DataFrame({"f": series.to_numpy(), "y": y.to_numpy()})
            if (
                pairs.groupby("f", dropna=False)["y"].nunique().max() == 1
                and pairs.groupby("y", dropna=False)["f"].nunique().max() == 1
            ):
                reason = "bijective relabelling of the target"
        if reason is not None:
            findings.append({
                "column": str(column),
                "reason": reason,
                "action": (
                    "drop" if reason.startswith("exact copy") else "warn"
                ),
            })
    return findings


def prepare_xy_for_training(
    df: pd.DataFrame, target: str, *, drop_duplicate_rows: bool = True
) -> tuple[pd.DataFrame, pd.Series, list[dict[str, Any]]]:
    """Prepare rows without fitting a target-label mapping before the split.

    Exact-duplicate removal (CR11) defaults on so identical rows cannot
    straddle train/holdout, but it changes the evaluated population and
    the decision sees all rows; the operation record states this plainly
    and callers with legitimate repeated measurements can opt out with
    ``drop_duplicate_rows=False``.

    Identical-feature rows with different labels are NOT dropped
    (ML-M1): with low-cardinality features they are legitimate
    population rows, and keeping only the first label would distort
    the label distribution.  Instead the trainer's holdout/CV splits
    group by the full feature tuple so such rows never straddle a
    split; the conflicting groups are recorded here.  Feature columns
    that are a deterministic copy of the target are dropped with a
    recorded warning (ML-M2) instead of training silently to ~1.00.
    """
    validate_target_column(df, target)
    operations: list[dict[str, Any]] = []
    before = len(df)
    cleaned = df.dropna(subset=[target]).reset_index(drop=True)
    dropped = before - len(cleaned)
    if dropped:
        operations.append({"type": "drop_missing_target", "count": dropped})
    duplicates = int(cleaned.duplicated().sum())
    if duplicates and drop_duplicate_rows:
        rows_before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        operations.append({
            "type": "drop_duplicates",
            "count": duplicates,
            "rows_before": rows_before,
            "rows_after": int(len(cleaned)),
            "duplicate_fraction": round(duplicates / max(1, rows_before), 6),
            "warning": (
                "Exact duplicate rows were removed before splitting, so "
                "metrics describe the deduplicated population, not the raw "
                "dataset; repeated legitimate measurements are removed too."
            ),
        })
    elif duplicates:
        operations.append({
            "type": "duplicate_rows_retained",
            "count": duplicates,
            "warning": (
                "Exact duplicate rows were retained by explicit choice; "
                "identical rows may appear in both training and holdout."
            ),
        })
    # ML-M2: drop deterministic copies of the target before they can
    # train silently to a near-perfect, meaningless score.
    leakage = _target_leakage_columns(cleaned, target)
    dropped_leakage = [i for i in leakage if i["action"] == "drop"]
    warned_leakage = [i for i in leakage if i["action"] == "warn"]
    if dropped_leakage:
        leaked = [item["column"] for item in dropped_leakage]
        if len(leaked) >= len(cleaned.columns) - 1:
            raise ValueError(
                "Every feature column is a deterministic copy of the "
                f"target ({', '.join(leaked)}); there is nothing "
                "legitimate to train on. Remove the copied target "
                "column(s) and add real predictors."
            )
        cleaned = cleaned.drop(columns=leaked).reset_index(drop=True)
        operations.append({
            "type": "drop_target_leakage_columns",
            "columns": dropped_leakage,
            "warning": (
                "Feature column(s) that are a deterministic copy of "
                "the target were removed before training: "
                + ", ".join(
                    f"{item['column']} ({item['reason']})"
                    for item in dropped_leakage
                )
                + ". Keeping them would leak the answer and report a "
                "near-perfect but meaningless score. Post-outcome "
                "columns that are not exact copies cannot be detected "
                "automatically; review feature timing manually."
            ),
        })
    if warned_leakage:
        operations.append({
            "type": "target_leakage_warning",
            "columns": warned_leakage,
            "warning": (
                "Feature column(s) perfectly determine the target in "
                "this dataset (possible target leakage): "
                + ", ".join(
                    f"{item['column']} ({item['reason']})"
                    for item in warned_leakage
                )
                + ". They were retained because a legitimate "
                "predictor can separate classes perfectly in-sample; "
                "verify each is known at prediction time and is not "
                "derived from the outcome, or remove it and retrain."
            ),
        })
    # ML-M1: record identical-feature groups whose labels conflict.
    # Rows are retained; the trainer groups them into one split side.
    feature_columns = [c for c in cleaned.columns if c != target]
    if feature_columns and len(cleaned) > 1 and cleaned.columns.is_unique:
        try:
            grouped = cleaned.groupby(
                feature_columns, dropna=False, sort=False
            )[target]
            sizes = grouped.size()
        except (TypeError, ValueError):
            grouped = None
            sizes = pd.Series(dtype=int)
        if grouped is not None:
            repeated = sizes[sizes > 1]
            if len(repeated):
                label_counts = grouped.nunique(dropna=False)
                conflicting = int((label_counts.loc[repeated.index] > 1).sum())
                operations.append({
                    "type": "duplicate_feature_groups",
                    "groups": int(len(repeated)),
                    "rows": int(repeated.sum()),
                    "conflicting_label_groups": conflicting,
                    "warning": (
                        "Rows with identical features were retained (they "
                        "may be legitimate repeated measurements); "
                        "holdout and cross-validation splits group by the "
                        "full feature tuple so identical features never "
                        "appear on both sides of a split."
                        + (
                            f" {conflicting} group(s) carry conflicting "
                            "labels, which bounds achievable accuracy."
                            if conflicting else ""
                        )
                    ),
                })
    return cleaned.drop(columns=[target]), cleaned[target], operations


def _is_categorical(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_bool_dtype(series.dtype)
    )


def _looks_like_identifier(column: Any) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", str(column).casefold()))
    return bool(tokens & {"id", "uuid", "guid", "key", "index", "identifier"})


def _numeric_from_training_values(series: pd.Series, column: Any) -> bool:
    """Recognize numeric text using only values in the current fit partition."""
    if (
        pd.api.types.is_numeric_dtype(series.dtype)
        or pd.api.types.is_bool_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or _looks_like_identifier(column)
    ):
        return False
    values = series.dropna()
    if values.empty:
        return False
    text = values.astype("string").str.strip()
    if text.str.match(r"^0\d+$").any():
        return False
    parsed = pd.to_numeric(values, errors="coerce")
    return bool(parsed.notna().mean() >= 0.95)


class IntelligentPreprocessor(BaseEstimator, TransformerMixin):
    """Fit feature decisions on each training partition and retain them for inference."""

    def __init__(
        self,
        feature_columns: list[Any],
        max_categories: int = MAX_CARDINALITY,
        rare_threshold: float = RARE_THRESHOLD,
        scale_numeric: bool = True,
        numeric_imputation: str = "median",
        numeric_fill_value: float = 0.0,
        numeric_missing_indicator: bool = False,
        categorical_imputation: str = "most_frequent",
        categorical_fill_value: str = "__MISSING__",
        categorical_missing_indicator: bool = False,
        scaling: str = "automatic",
        categorical_unknown_handling: str = "infrequent_if_exist",
        requires_nonnegative_input: bool = False,
        keep_identifier_columns: bool = False,
        dense_limit_mb: float | None = None,
    ):
        self.feature_columns = feature_columns
        self.max_categories = max_categories
        self.rare_threshold = rare_threshold
        self.scale_numeric = scale_numeric
        self.numeric_imputation = numeric_imputation
        self.numeric_fill_value = numeric_fill_value
        self.numeric_missing_indicator = numeric_missing_indicator
        self.categorical_imputation = categorical_imputation
        self.categorical_fill_value = categorical_fill_value
        self.categorical_missing_indicator = categorical_missing_indicator
        self.scaling = scaling
        self.categorical_unknown_handling = categorical_unknown_handling
        self.requires_nonnegative_input = requires_nonnegative_input
        self.keep_identifier_columns = keep_identifier_columns
        self.dense_limit_mb = dense_limit_mb

    def _as_frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            if list(X.columns) == list(self.feature_columns):
                return X
            return X.reindex(columns=self.feature_columns)
        else:
            frame = pd.DataFrame(X, columns=self.feature_columns)
        for column in self.feature_columns:
            if column not in frame.columns:
                frame[column] = np.nan
        return frame.loc[:, self.feature_columns]

    def _expand_dates(self, frame: pd.DataFrame) -> pd.DataFrame:
        # CR4: expanded keys must be unique even when distinct source
        # columns stringify identically (``1`` vs ``"1"``) or a user
        # column squats on the internal ``__automl_date_`` prefix.
        # ``expanded_feature_sources_`` is the authoritative mapping
        # back to source columns; names are never parsed for meaning.
        output: dict[str, Any] = {}
        sources: dict[str, Any] = {}
        date_keys: set[str] = set()
        feature_names = {str(column) for column in self.feature_columns}

        def unique_key(base: str) -> str:
            candidate = base
            suffix = 2
            while candidate in output:
                candidate = f"{base}__{suffix}"
                suffix += 1
            return candidate

        for index, column in enumerate(self.kept_columns_):
            values = frame[column]
            if column in self.date_columns_:
                parsed = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
                for part in _DATE_PARTS:
                    key = f"__automl_date_{index}_{part}"
                    while key in feature_names or key in output:
                        key = f"_{key}"
                    sources[key] = column
                    date_keys.add(key)
                    if part == "day_of_week":
                        output[key] = parsed.dt.dayofweek.astype(float)
                    else:
                        output[key] = getattr(parsed.dt, part).astype(float)
            elif column in self.numeric_source_columns_:
                key = unique_key(str(column))
                sources[key] = column
                output[key] = pd.to_numeric(values, errors="coerce")
            else:
                key = unique_key(str(column))
                sources[key] = column
                output[key] = values
        self.expanded_feature_sources_ = sources
        self.date_feature_keys_ = date_keys
        return pd.DataFrame(output, index=frame.index)

    def _fit_transform_state(self, X, y=None, **fit_params):
        frame = self._as_frame(X)
        if self.numeric_imputation not in {"median", "mean", "most_frequent", "constant"}:
            raise ValueError(f"Unsupported numeric imputation strategy: {self.numeric_imputation}")
        if self.categorical_imputation not in {"most_frequent", "constant"}:
            raise ValueError(f"Unsupported categorical imputation strategy: {self.categorical_imputation}")
        if self.scaling not in {"automatic", "standard", "none"}:
            raise ValueError(f"Unsupported scaling strategy: {self.scaling}")
        if self.categorical_unknown_handling not in {"infrequent_if_exist", "ignore"}:
            raise ValueError(
                "Unsupported categorical unknown handling: "
                f"{self.categorical_unknown_handling}"
            )
        if self.numeric_imputation == "constant" and not np.isfinite(float(self.numeric_fill_value)):
            raise ValueError("numeric_fill_value must be finite.")
        self.effective_scale_numeric_ = (
            bool(self.scale_numeric)
            if self.scaling == "automatic"
            else self.scaling == "standard"
        )
        self.effective_nonnegative_numeric_ = bool(self.requires_nonnegative_input)
        self.n_features_in_ = len(self.feature_columns)
        self.feature_names_in_ = np.asarray(self.feature_columns, dtype=object)
        self.removed_constant_columns_ = []
        self.removed_identifier_columns_ = []
        self.retained_identifier_columns_ = []
        self.removed_duplicate_columns_ = []
        self.near_constant_columns_ = []
        self.kept_columns_ = []
        self.date_columns_ = []
        self.numeric_string_columns_ = []
        self.numeric_identifier_columns_ = []
        seen_series: list[tuple[Any, pd.Series]] = []

        for column in self.feature_columns:
            values = frame[column]
            if int(values.nunique(dropna=False)) <= 1:
                self.removed_constant_columns_.append(column)
                continue
            duplicate_of = next(
                (prior for prior, prior_values in seen_series if values.equals(prior_values)),
                None,
            )
            if duplicate_of is not None:
                self.removed_duplicate_columns_.append({"column": column, "duplicate_of": duplicate_of})
                continue
            # CR6: clear identifiers (id/uuid/key-like name with more
            # distinct values than the one-hot cap, or near-unique) are
            # dropped by default instead of one-hot memorization; a
            # low-cardinality id-like column (e.g. group_id with few
            # groups) is retained with a recorded warning. Explicit
            # keep_identifier_columns=True overrides the drop.
            if _looks_like_identifier(column):
                unique_count = int(values.nunique(dropna=True))
                near_unique = len(values) >= 20 and unique_count / max(1, len(values)) >= 0.9
                if not self.keep_identifier_columns and (near_unique or unique_count > self.max_categories):
                    self.removed_identifier_columns_.append(column)
                    continue
                self.retained_identifier_columns_.append(column)
            seen_series.append((column, values))
            self.kept_columns_.append(column)
            counts = values.value_counts(dropna=True)
            if len(counts) > 1 and counts.iloc[0] / max(1, counts.sum()) >= 0.99:
                self.near_constant_columns_.append(column)
            if is_date_like_series(values):
                self.date_columns_.append(column)
            elif pd.api.types.is_numeric_dtype(values.dtype) and _looks_like_identifier(column):
                self.numeric_identifier_columns_.append(column)
            elif _numeric_from_training_values(values, column):
                self.numeric_string_columns_.append(column)

        if not self.kept_columns_:
            raise ValueError(
                "No usable feature columns remain after constant and duplicate columns are removed."
            )

        self.numeric_source_columns_ = [
            column for column in self.kept_columns_
            if column not in self.date_columns_
            and column not in self.numeric_identifier_columns_
            and (
                pd.api.types.is_numeric_dtype(frame[column].dtype)
                or column in self.numeric_string_columns_
            )
        ]
        expanded = self._expand_dates(frame)
        self.numeric_features_ = [
            column for column in expanded.columns
            if column in self.date_feature_keys_
            or (
                self.expanded_feature_sources_.get(column)
                not in self.numeric_identifier_columns_
                and not _is_categorical(expanded[column])
            )
        ]
        self.categorical_features_ = [
            column for column in expanded.columns if column not in self.numeric_features_
        ]

        transformers = []
        if self.numeric_features_:
            numeric_pipe = Pipeline([
                ("replace_infinity", FunctionTransformer(
                    _replace_infinite_values,
                    feature_names_out="one-to-one",
                    validate=False,
                )),
                ("imputer", SimpleImputer(
                    strategy=self.numeric_imputation,
                    fill_value=self.numeric_fill_value if self.numeric_imputation == "constant" else None,
                    add_indicator=self.numeric_missing_indicator,
                    keep_empty_features=True,
                )),
                ("scaler", (
                    MinMaxScaler(clip=True)
                    if self.effective_nonnegative_numeric_
                    else StandardScaler() if self.effective_scale_numeric_ else "passthrough"
                )),
            ])
            transformers.append(("num", numeric_pipe, self.numeric_features_))
        if self.categorical_features_:
            categorical_pipe = Pipeline([
                ("categorical_strings", FunctionTransformer(
                    _categorical_strings,
                    feature_names_out="one-to-one",
                    validate=False,
                )),
                ("imputer", SimpleImputer(
                    strategy=self.categorical_imputation,
                    fill_value=self.categorical_fill_value if self.categorical_imputation == "constant" else None,
                    add_indicator=self.categorical_missing_indicator,
                    keep_empty_features=True,
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown=self.categorical_unknown_handling,
                    sparse_output=True,
                    min_frequency=self.rare_threshold,
                    max_categories=self.max_categories,
                )),
            ])
            transformers.append(("cat", categorical_pipe, self.categorical_features_))
        if not transformers:
            raise ValueError("No supported feature columns remain after preprocessing decisions.")

        self.column_transformer_ = ColumnTransformer(
            transformers, remainder="drop", sparse_threshold=1.0
        )
        # CR25: numeric-only output is dense (density 1.0) and would be
        # allocated before any downstream dense guard sees it. Estimate
        # and refuse above the dense limit before fit_transform.
        if not self.categorical_features_:
            if self.dense_limit_mb is not None:
                limit_mb = float(self.dense_limit_mb)
            else:
                from app.config.settings import settings as _settings
                limit_mb = float(_settings.MAX_DENSE_CONVERSION_MB)
            width = len(self.numeric_features_) + (
                len(self.numeric_features_) if self.numeric_missing_indicator else 0
            )
            estimated_bytes = int(len(expanded)) * int(width) * 8
            if estimated_bytes > limit_mb * 1024 * 1024:
                raise ValueError(
                    "Preprocessing would produce a dense matrix estimated at "
                    f"{estimated_bytes / (1024 ** 2):.1f} MiB "
                    f"({len(expanded):,} rows x {width:,} numeric features), "
                    f"above the configured {limit_mb:g} MiB dense limit. "
                    "Reduce rows/features or raise MAX_DENSE_CONVERSION_MB "
                    "after checking available memory."
                )
        # M7: bound total transformed width before allocating it.
        _estimated_width = len(self.numeric_features_) * (
            2 if self.numeric_missing_indicator else 1
        )
        for _column in self.categorical_features_:
            _estimated_width += min(
                int(expanded[_column].nunique(dropna=True)),
                int(self.max_categories),
            ) + (1 if self.categorical_missing_indicator else 0)
            if _estimated_width > MAX_TRANSFORMED_FEATURES:
                raise ValueError(
                    "Preprocessing would produce more than "
                    f"{MAX_TRANSFORMED_FEATURES:,} transformed features; "
                    "reduce categorical columns/cardinality or select "
                    "features before training."
                )
        transformed = self.column_transformer_.fit_transform(expanded, y, **fit_params)
        if transformed.shape[1] > MAX_TRANSFORMED_FEATURES:
            raise ValueError(
                "Preprocessing produced "
                f"{transformed.shape[1]:,} transformed features, above "
                f"the {MAX_TRANSFORMED_FEATURES:,} cap; reduce "
                "categorical columns/cardinality or select features "
                "before training."
            )
        self.operations_ = self._fitted_operations(frame)
        self.operations_.append({
            "type": "encoded_matrix_format",
            "format": (
                f"{transformed.format.upper()} sparse"
                if sparse.issparse(transformed)
                else "dense"
            ),
            "reason": "Sparse output is retained when it reduces preprocessing memory.",
        })
        return transformed

    def fit(self, X, y=None):
        self._fit_transform_state(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        return self._fit_transform_state(X, y, **fit_params)

    def transform(self, X):
        if not hasattr(self, "column_transformer_"):
            raise ValueError("IntelligentPreprocessor must be fitted before transform.")
        frame = self._as_frame(X)
        return self.column_transformer_.transform(self._expand_dates(frame))

    @property
    def named_transformers_(self):
        return self.column_transformer_.named_transformers_

    def get_feature_names_out(self, input_features=None):
        return self.column_transformer_.get_feature_names_out()

    def _fitted_operations(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        operations: list[dict[str, Any]] = [{
            "type": "numeric_scaling",
            "columns": [str(column) for column in self.numeric_features_],
            "method": (
                "MinMaxScaler(clip=True)"
                if self.effective_nonnegative_numeric_
                else "StandardScaler" if self.effective_scale_numeric_
                else "None (configured or model is scale-insensitive)"
            ),
            "strategy": self.scaling,
            "required_for_nonnegative_model": self.effective_nonnegative_numeric_,
        }]
        source_numeric = [
            str(column) for column in self.kept_columns_
            if column not in self.date_columns_
            and column not in self.numeric_identifier_columns_
            and (column in self.numeric_string_columns_ or not _is_categorical(frame[column]))
        ]
        if self.numeric_features_:
            operations.append({
                "type": "numeric_imputation",
                "columns": source_numeric + [str(column) for column in self.date_columns_],
                "method": f"{self.numeric_imputation} fitted on each training fold; empty learned features use the sklearn safe fill.",
                "fill_value": self.numeric_fill_value if self.numeric_imputation == "constant" else None,
                "missing_indicator": bool(self.numeric_missing_indicator),
            })
        source_categorical = [
            str(column) for column in self.kept_columns_
            if column not in self.date_columns_
            and (column in self.numeric_identifier_columns_ or _is_categorical(frame[column]))
        ]
        if self.categorical_features_:
            operations.append({
                "type": "categorical_imputation_encoding",
                "columns": source_categorical,
                "imputation": f"{self.categorical_imputation} fitted on each training fold.",
                "fill_value": self.categorical_fill_value if self.categorical_imputation == "constant" else None,
                "missing_indicator": bool(self.categorical_missing_indicator),
                "encoding": "One-hot sparse output; rare categories are grouped and unknown values are handled safely.",
                "unknown_handling": self.categorical_unknown_handling,
                "max_categories": self.max_categories,
                "rare_threshold": self.rare_threshold,
            })
        if self.removed_constant_columns_:
            operations.append({
                "type": "drop_constant_features",
                "columns": [str(column) for column in self.removed_constant_columns_],
                "reason": "Constant within the training rows; the feature has no learned signal.",
            })
        if self.removed_duplicate_columns_:
            operations.append({
                "type": "drop_duplicate_features",
                "columns": [
                    {"name": str(item["column"]), "duplicate_of": str(item["duplicate_of"])}
                    for item in self.removed_duplicate_columns_
                ],
                "reason": "Exact duplicate feature values within the training rows.",
            })
        if self.near_constant_columns_:
            operations.append({
                "type": "review_near_constant_features",
                "columns": [str(column) for column in self.near_constant_columns_],
                "reason": "Retained because low-frequency values can still be informative.",
            })
        if getattr(self, "removed_identifier_columns_", None):
            operations.append({
                "type": "drop_identifier_features",
                "columns": [str(c) for c in self.removed_identifier_columns_],
                "reason": (
                    "Identifier-like columns with many distinct values were "
                    "dropped instead of one-hot encoded, to avoid identity "
                    "memorization. Set keep_identifier_columns to retain them."
                ),
            })
        if getattr(self, "retained_identifier_columns_", None):
            operations.append({
                "type": "identifier_features_retained",
                "columns": [str(c) for c in self.retained_identifier_columns_],
                "warning": (
                    "Identifier-like columns were retained (low cardinality "
                    "or explicit keep_identifier_columns); repeated identities "
                    "can inflate random-split metrics."
                ),
            })
        if self.date_columns_:
            parse_rates = {
                str(column): (
                    round(rate, 6) if (rate := date_parse_rate(frame[column])) is not None else None
                )
                for column in self.date_columns_
            }
            operations.append({
                "type": "date_feature_extraction",
                "columns": [str(column) for column in self.date_columns_],
                "features": list(_DATE_PARTS),
                "parse_rates": parse_rates,
                "warning": (
                    "Values that do not parse as dates become missing in the "
                    "extracted date features; see parse_rates per column."
                    if any(rate is not None and rate < 0.999 for rate in parse_rates.values())
                    else None
                ),
                "reason": "Reliable date parsing was confirmed using this fitted training partition.",
            })

        high_cardinality = []
        for column in self.categorical_features_:
            source_column = next(
                (candidate for candidate in self.kept_columns_
                 if candidate == column and candidate not in self.date_columns_),
                None,
            )
            if source_column is None:
                continue
            values = frame[source_column]
            unique_count = int(values.nunique(dropna=True))
            if unique_count > self.max_categories:
                likely_id = _looks_like_identifier(source_column) or (
                    len(values) >= 20 and unique_count / len(values) >= 0.95
                )
                high_cardinality.append({
                    "name": str(source_column),
                    "unique_count": unique_count,
                    "likely_identifier": bool(likely_id),
                    "strategy": "Rare values are grouped and one-hot output is capped at "
                    f"{self.max_categories}; feature retained.",
                })
        if high_cardinality:
            operations.append({
                "type": "high_cardinality_handling",
                "columns": high_cardinality[:20],
                "additional_columns": max(0, len(high_cardinality) - 20),
                "rare_threshold": self.rare_threshold,
                "max_categories": self.max_categories,
            })
        return operations


def build_preprocessor(
    X: pd.DataFrame,
    config: dict[str, Any] | PreprocessingConfig | None = None,
) -> tuple[IntelligentPreprocessor, list[dict[str, Any]]]:
    """Build a schema-only blueprint; all value-based decisions happen in fit."""
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after cleaning.")

    normalized = normalize_preprocessing_config(config)
    numeric_imputation = normalized.get("numeric_imputation", "median")
    categorical_imputation = normalized.get("categorical_imputation", "most_frequent")
    scaling = normalized.get("scaling", "automatic")
    categorical_unknown_handling = normalized.get(
        "categorical_unknown_handling", "infrequent_if_exist"
    )
    max_categories = normalized.get("max_categories", MAX_CARDINALITY)
    rare_threshold = normalized.get("rare_threshold", RARE_THRESHOLD)
    numeric_missing_indicator = normalized.get("numeric_missing_indicator", False)
    categorical_missing_indicator = normalized.get("categorical_missing_indicator", False)
    operations = [{
        "type": "preprocessing_blueprint",
        "columns": [str(column) for column in X.columns],
        "method": "Feature types and value-based decisions are determined during each training-fold fit.",
        "numeric_imputation": numeric_imputation,
        "numeric_missing_indicator": numeric_missing_indicator,
        "categorical_imputation": categorical_imputation,
        "categorical_missing_indicator": categorical_missing_indicator,
        "categorical_unknown_handling": categorical_unknown_handling,
        "max_categories": max_categories,
        "rare_threshold": rare_threshold,
        "scaling": scaling,
        "date_features": list(_DATE_PARTS),
    }]
    preprocessor = IntelligentPreprocessor(
        list(X.columns),
        max_categories=max_categories,
        rare_threshold=rare_threshold,
        numeric_imputation=numeric_imputation,
        numeric_fill_value=normalized.get("numeric_fill_value", 0.0),
        numeric_missing_indicator=numeric_missing_indicator,
        categorical_imputation=categorical_imputation,
        categorical_fill_value=normalized.get("categorical_fill_value", "__MISSING__"),
        categorical_missing_indicator=categorical_missing_indicator,
        scaling=scaling,
        categorical_unknown_handling=categorical_unknown_handling,
        keep_identifier_columns=bool(normalized.get("keep_identifier_columns", False)),
    )
    return preprocessor, operations
