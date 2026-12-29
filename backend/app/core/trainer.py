"""
Train candidate models, evaluate them, tune the winner, and generate advanced charts.
"""
from __future__ import annotations

import base64
import copy
import contextvars
import hashlib
import logging
import math
import time
from contextlib import contextmanager
from io import BytesIO
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay, f1_score, log_loss,
    mean_absolute_error,
    mean_squared_error, precision_recall_fscore_support, r2_score, roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold,
    StratifiedKFold, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from app.config.settings import settings
from app.core.model_catalog import get_estimator_spec_for_instance
from app.core.model_selector import (
    get_candidate_models,
    infer_task_type,
    is_categorical_target_schema,
    model_max_dense_features,
    model_requires_scaling,
    model_requires_nonnegative_input,
    model_supports_sparse_input,
)
from app.core.memory import SparseToDenseGuard, estimate_dataframe_memory
from app.core.preprocessing import (
    normalize_preprocessing_config,
    validate_preprocessing_compatibility,
)
from app.core.report_generator import BRAND, CHART_PALETTE, report_chart_style
from app.core.feature_selection import (
    L1_MAX_CONVERGENCE_ITERATIONS,
    RFE_MAX_ELIMINATION_CYCLES,
    SFS_MAX_ESTIMATOR_FITS,
    FeatureSelectionError,
    TrainingFeatureSelector,
    sfs_cost_estimate,
    selector_config_dict,
)
from app.core.split_strategy import (
    cv_splitter as _strategy_cv_splitter,
    holdout_indices as _strategy_holdout_indices,
    normalize_split_options,
    validate_split_column,
)
from app.services.feature_selection_resolution import (
    POLICY_VERSION,
    SHADOW_POLICY_SOURCE,
    build_original_feature_map,
    resolve_feature_selection,
)

logger = logging.getLogger(__name__)
# CR35: never mutate global matplotlib state at import; chart functions
# run inside a local rc_context (see _styled_chart below).


def _safe_candidate_error(exc: BaseException) -> str:
    """Category-only candidate failure text; never raw str(exc) (CR30).

    sklearn messages can embed dataset values, so results/reports carry a
    stable category instead. Dense-limit failures keep their actionable
    token so existing guidance still triggers.
    """
    text = str(exc).lower()
    if "dense" in text and ("limit" in text or "matrix" in text or "input" in text):
        return (
            "DenseConversionLimitError: dense input exceeds the configured "
            "limit (MAX_DENSE_CONVERSION_MB); details withheld."
        )
    if isinstance(exc, MemoryError):
        return "MemoryError: candidate exceeded available memory; details withheld."
    return f"{type(exc).__name__}: candidate failed during cross-validation; details withheld."


def _resolve_random_state(random_state: int | None) -> tuple[int, str]:
    """ML-21: per-run seed, defaulting to the deployment setting.

    Returns ``(effective_seed, source)`` so provenance can record both
    the value actually used and where it came from.
    """
    if random_state is None:
        return int(settings.RANDOM_STATE), "settings_default"
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError("random_state must be an integer seed.")
    if not 0 <= random_state <= 2**31 - 1:
        raise ValueError("random_state must be between 0 and 2**31 - 1.")
    return int(random_state), "per_run"


def _cv_fold_summary(fold_metrics, fold_sizes):
    """ML-17: weighted fold means plus per-fold rows and spread.

    Means keep the CR8 size weighting (RMSE pools as the square root of
    the size-weighted mean of squared fold RMSEs).  The standard
    deviation is the size-weighted spread of fold values around that
    weighted mean, so unequal group/time folds stay consistent.
    """
    weights = np.asarray(fold_sizes, dtype=float)
    weights = weights / weights.sum()
    metrics: dict[str, float] = {}
    std: dict[str, float] = {}
    for metric in fold_metrics[0]:
        values = np.asarray([fold[metric] for fold in fold_metrics], dtype=float)
        if metric == "RMSE":
            mean = float(np.sqrt(np.sum(weights * values ** 2)))
        else:
            mean = float(np.sum(weights * values))
        metrics[metric] = mean
        std[metric] = float(np.sqrt(np.sum(weights * (values - mean) ** 2)))
    fold_rows = [
        {
            "fold": index + 1,
            "validation_rows": int(fold_sizes[index]),
            **{metric: float(value) for metric, value in fold.items()},
        }
        for index, fold in enumerate(fold_metrics)
    ]
    return metrics, {"cv_fold_metrics": fold_rows, "cv_metric_std": std}


# ML-16: the dummy baseline is a reference row in every comparison.  It
# is never selected while a real candidate succeeds; it only becomes
# the delivered model when every candidate fails (non-memory) CV.
BASELINE_MODEL_NAMES = {
    "classification": "Dummy baseline (majority class)",
    "regression": "Dummy baseline (mean)",
}


def _dummy_baseline_row(X, y, task_type, splitter, groups=None, cancel_check=None):
    """Cross-validated dummy-baseline comparison row (ML-16/ML-17)."""
    fold_metrics = []
    fold_sizes = []
    for train_indices, validation_indices in splitter.split(X, y, groups=groups):
        _raise_if_cancelled(cancel_check)
        y_fold_train = y.iloc[train_indices]
        y_fold_validation = y.iloc[validation_indices]
        if task_type == "classification":
            dummy = DummyClassifier(strategy="most_frequent")
        else:
            dummy = DummyRegressor(strategy="mean")
        dummy.fit(np.zeros((len(y_fold_train), 1)), y_fold_train)
        predictions = dummy.predict(np.zeros((len(y_fold_validation), 1)))
        fold_metrics.append(
            _calculate_metrics(
                y_fold_validation, predictions, task_type,
                labels=_label_universe(y) if task_type == "classification" else None,
            )
        )
        fold_sizes.append(len(y_fold_validation))
    metrics, details = _cv_fold_summary(fold_metrics, fold_sizes)
    strategy = "majority_class" if task_type == "classification" else "mean"
    row = {
        "model": BASELINE_MODEL_NAMES[task_type],
        **metrics,
        "is_baseline": True,
        "selectable": False,
        "baseline_strategy": strategy,
        **details,
    }
    return row, metrics


class TrainingCancelled(RuntimeError):
    """Training reached a safe checkpoint after a run cancellation request."""


def _raise_if_cancelled(cancel_check) -> None:
    if cancel_check is not None and cancel_check():
        raise TrainingCancelled("Training stopped at a safe cancellation checkpoint.")


def _report_progress(progress_callback, event_type: str, details: dict[str, Any]) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(event_type, details)
    except Exception as exc:
        logger.warning("Training progress event failed (error_type=%s)", type(exc).__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)
MAX_PERMUTATION_IMPORTANCE_ROWS = 2_000
# M7: permutation importance cost is rows x columns x repeats scored
# predictions; cap the product, shrinking rows/repeats first and
# skipping (recorded) when even the floor exceeds the budget.
MAX_PERMUTATION_IMPORTANCE_CELLS = 2_000_000
MAX_TRANSFORMED_FEATURES = 20_000
MAX_FEATURE_SELECTION_METADATA_FEATURES = 300

def _to_b64(fig: plt.Figure) -> str:
    buf = BytesIO()
    try:
        fig.savefig(buf, format="png", bbox_inches="tight")
    finally:
        plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _styled_chart(function):
    """Run a chart builder inside a local rc_context (CR35)."""
    from functools import wraps

    @wraps(function)
    def wrapper(*args, **kwargs):
        with matplotlib.rc_context(report_chart_style()):
            return function(*args, **kwargs)

    return wrapper


def _clone_or_copy(value: Any) -> Any:
    try:
        return clone(value)
    except Exception:
        return copy.deepcopy(value)


class AutoPolicySelectorFailure(FeatureSelectionError):
    """A typed failure raised only at the automatic selector boundary."""

    def __init__(self, method: str, phase: str, cause: FeatureSelectionError) -> None:
        super().__init__(str(cause))
        self.method = method
        self.phase = phase
        self.fallback_eligible = True


_AUTO_POLICY_SELECTOR_TIMINGS: contextvars.ContextVar[dict[str, Any] | None] = (
    contextvars.ContextVar("auto_policy_selector_timings", default=None)
)


@contextmanager
def measure_auto_policy_selector_execution():
    """Collect selector fit/transform calls for one automatic policy attempt."""
    totals: dict[str, Any] = {
        "fit_calls": 0,
        "transform_calls": 0,
        "fit_seconds": 0.0,
        "transform_seconds": 0.0,
    }
    token = _AUTO_POLICY_SELECTOR_TIMINGS.set(totals)
    try:
        yield totals
    finally:
        _AUTO_POLICY_SELECTOR_TIMINGS.reset(token)


def _record_auto_policy_selector_time(phase: str, elapsed: float) -> None:
    totals = _AUTO_POLICY_SELECTOR_TIMINGS.get()
    if totals is None:
        return
    totals[f"{phase}_calls"] += 1
    totals[f"{phase}_seconds"] += elapsed


class _AutoPolicyFeatureSelector(TrainingFeatureSelector):
    """Tag engine failures without changing manual Feature Selection behavior."""

    def fit(self, X, y=None):
        started = time.perf_counter()
        try:
            return super().fit(X, y)
        except FeatureSelectionError as exc:
            raise AutoPolicySelectorFailure(self.method, "fit", exc) from exc
        finally:
            _record_auto_policy_selector_time("fit", time.perf_counter() - started)

    def transform(self, X):
        started = time.perf_counter()
        try:
            return super().transform(X)
        except FeatureSelectionError as exc:
            raise AutoPolicySelectorFailure(self.method, "transform", exc) from exc
        finally:
            _record_auto_policy_selector_time("transform", time.perf_counter() - started)


def _pipeline(
    preprocessor: Any,
    model: Any,
    projected_rows: int | None = None,
    feature_selection_config: dict[str, Any] | None = None,
    task_type: str | None = None,
    cv_folds: int | None = None,
    cv_scoring: str | None = None,
    sfs_cache: dict[str, Any] | None = None,
    cancel_check=None,
    auto_policy_feature_selection: bool = False,
    random_state: int | None = None,
) -> Pipeline:
    fitted_preprocessor = _clone_or_copy(preprocessor)
    if hasattr(fitted_preprocessor, "scale_numeric"):
        if getattr(fitted_preprocessor, "scaling", "automatic") == "automatic":
            fitted_preprocessor.set_params(scale_numeric=model_requires_scaling(model))
    if hasattr(fitted_preprocessor, "requires_nonnegative_input"):
        # CR9: chi2 needs non-negative inputs; force MinMax(clip) numeric
        # scaling for that selector instead of failing mid-training when
        # automatic scaling produced negatives.
        chi2_selector = (
            feature_selection_config is not None
            and feature_selection_config.get("method") == "chi2"
        )
        fitted_preprocessor.set_params(
            requires_nonnegative_input=(
                model_requires_nonnegative_input(model) or chi2_selector
            )
        )
    model_input = (
        "passthrough"
        if model_supports_sparse_input(model)
        else SparseToDenseGuard(
            projected_rows=projected_rows,
            max_features=model_max_dense_features(model),
        )
    )
    is_sfs = feature_selection_config is not None and feature_selection_config.get("method") == "sfs"
    steps = [] if is_sfs else [("prep", fitted_preprocessor)]
    if feature_selection_config is not None:
        selector_type = (
            _AutoPolicyFeatureSelector
            if auto_policy_feature_selection
            else TrainingFeatureSelector
        )
        steps.append((
            "feature_selection",
            selector_type(
                **feature_selection_config,
                task_type=task_type,
                random_state=random_state,
                memory_limit_mb=float(settings.MAX_DENSE_CONVERSION_MB),
                **({
                    "sfs_preprocessor": fitted_preprocessor,
                    "sfs_cv_folds": int(cv_folds or 3),
                    "sfs_scoring": cv_scoring,
                    "sfs_cache": sfs_cache,
                    "cancel_check": lambda: _raise_if_cancelled(cancel_check),
                } if is_sfs else {}),
            ),
        ))
    if is_sfs:
        # SFS owns the leak-safe nested preprocessing stage and returns the
        # selected, encoded matrix. Preserve the conventional named step for
        # pipeline consumers without fitting preprocessing before inner CV.
        steps.append(("prep", "passthrough"))
    steps.extend([
        ("model_input", model_input),
        ("model", _clone_or_copy(model)),
    ])
    return Pipeline(steps)


def build_training_pipeline(
    preprocessor: Any,
    model: Any,
    *,
    feature_selection_config: dict[str, Any] | None = None,
    task_type: str | None = None,
    cv_folds: int | None = None,
    cv_scoring: str | None = None,
    projected_rows: int | None = None,
    random_state: int | None = None,
) -> Pipeline:
    """Public pipeline builder shared by training and notebook reproduction.

    The generated notebook calls this exact builder with the run's recorded
    preprocessing blueprint and selector configuration, so preprocessing and
    feature selection are refit through the production code path rather than
    a copied approximation.
    """
    return _pipeline(
        preprocessor,
        model,
        projected_rows=projected_rows,
        feature_selection_config=feature_selection_config,
        task_type=task_type,
        cv_folds=cv_folds,
        cv_scoring=cv_scoring,
        random_state=random_state,
    )


def split_training_data(
    X: Any,
    y: Any,
    task_type: str,
    *,
    test_size: float | None = None,
    random_state: int | None = None,
):
    """Public holdout split shared by training and notebook reproduction."""
    return _split_data(
        X, y, task_type, test_size=test_size, random_state=random_state
    )


def split_training_data_after_inference(
    X: Any,
    y: Any,
    *,
    target_is_categorical: bool | None = None,
    target_name: str | None = None,
    random_state: int | None = None,
):
    """Public auto-task split (inference probe + holdout) for notebooks.

    Uses the deployment split settings exactly as the original auto-task
    training did; the recorded evaluation test_size/random_state must match
    them, which the notebook verifies before fitting.
    """
    return _split_data_after_training_inference(
        X,
        y,
        target_is_categorical=target_is_categorical,
        target_name=target_name,
        random_state=random_state,
    )


def _feature_group_ids(X, *, always: bool = False) -> np.ndarray | None:
    """Group id per row keyed by the full feature tuple (ML-M1).

    Returns None when every row's features are unique (the common
    case, where ordinary row splits cannot leak identical features)
    or when rows cannot be hashed.  Hash collisions only merge
    groups, which is the safe direction.
    """
    try:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        ids = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    except (TypeError, ValueError):
        return None
    if not always and len(np.unique(ids)) == len(ids):
        return None
    return ids


def _grouped_holdout_indices(
    X, y, *, test_count: int, random_state: int, stratify: bool,
    forced_train_groups: set | None = None, min_train_per_class: int = 2,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Holdout indices keeping identical-feature rows on one side.

    Returns None when no feature tuple repeats.  Otherwise picks,
    deterministically, the candidate group split closest to
    ``test_count`` rows (and, for classification, to the overall
    class proportions) among StratifiedGroupKFold folds and seeded
    GroupShuffleSplit draws.  Raises when no grouped split can keep
    every class represented in training (and, for classification,
    in the holdout) — silently crossing identical features across
    the split would inflate the reported metrics instead.
    """
    groups = _feature_group_ids(X, always=bool(forced_train_groups))
    if groups is None:
        return None
    if forced_train_groups and not np.isin(
        groups, list(forced_train_groups)
    ).any() and len(np.unique(groups)) == len(groups):
        return None
    n = len(X)
    labels = pd.Series(y).reset_index(drop=True)
    forced = (
        np.isin(groups, list(forced_train_groups))
        if forced_train_groups else np.zeros(n, dtype=bool)
    )
    eligible = np.flatnonzero(~forced)
    if len(eligible) < 2 or len(np.unique(groups[eligible])) < 2:
        raise ValueError(
            "Identical-feature rows cannot be separated into training "
            "and holdout partitions without placing the same features "
            "on both sides. Deduplicate the dataset or add rows with "
            "distinct feature values."
        )
    classes = labels.unique().tolist() if stratify else []
    overall = (
        labels.value_counts(normalize=True) if stratify else None
    )

    def valid(test_idx: np.ndarray) -> bool:
        if len(test_idx) < 1 or len(test_idx) >= n:
            return False
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        if stratify:
            train_counts = labels.iloc[train_idx].value_counts()
            test_counts = labels.iloc[test_idx].value_counts()
            if min_train_per_class and set(train_counts.index) != set(classes):
                return False
            if min_train_per_class and int(train_counts.min()) < min_train_per_class:
                return False
            if set(test_counts.index) != set(classes):
                return False
        return len(train_idx) >= 4

    def score(test_idx: np.ndarray) -> float:
        value = abs(len(test_idx) - test_count) / max(1, test_count)
        if stratify and overall is not None:
            proportions = labels.iloc[test_idx].value_counts(normalize=True)
            value += float(sum(
                abs(float(proportions.get(cls, 0.0)) - float(share))
                for cls, share in overall.items()
            ))
        return value

    candidates: list[np.ndarray] = []
    eligible_groups = groups[eligible]
    n_groups = len(np.unique(eligible_groups))
    if stratify:
        min_class = int(labels.iloc[eligible].value_counts().min())
        folds = int(min(
            n_groups, min_class,
            max(2, round(len(eligible) / max(1, test_count))),
        ))
        if folds >= 2:
            splitter = StratifiedGroupKFold(
                n_splits=folds, shuffle=True, random_state=random_state
            )
            try:
                candidates.extend(
                    eligible[test]
                    for _train, test in splitter.split(
                        eligible, labels.iloc[eligible], eligible_groups
                    )
                )
            except ValueError:
                pass
    fraction = min(0.9, max(0.01, test_count / max(1, len(eligible))))
    shuffle = GroupShuffleSplit(
        n_splits=50, test_size=fraction, random_state=random_state
    )
    candidates.extend(
        eligible[test]
        for _train, test in shuffle.split(
            eligible, labels.iloc[eligible], eligible_groups
        )
    )
    usable = [c for c in candidates if valid(c)]
    if not usable:
        raise ValueError(
            "Identical-feature groups prevent a leakage-safe holdout: "
            "no grouping of repeated feature rows keeps every class "
            "represented in both training and holdout. Deduplicate "
            "conflicting identical-feature rows or add more examples "
            "of the rare class with distinct features."
        )
    test_idx = np.sort(min(usable, key=score))
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    return train_idx, test_idx


def _split_data(X, y, task_type, *, test_size=None, random_state=None):
    # Recorded split settings (report/notebook reproduction) override the
    # deployment defaults; production training passes neither.
    effective_test_size = settings.TEST_SIZE if test_size is None else test_size
    effective_random_state = (
        settings.RANDOM_STATE if random_state is None else random_state
    )
    if not 0 < effective_test_size < 1:
        raise ValueError("TEST_SIZE must be between 0 and 1 (exclusive).")
    if len(X) != len(y):
        raise ValueError("Features and target must contain the same number of rows.")

    test_count = max(2, math.ceil(len(X) * effective_test_size))
    train_count = len(X) - test_count
    if test_count >= len(X):
        raise ValueError("Too few rows to create an independent holdout set.")

    stratify = None
    if task_type == "classification":
        class_counts = y.value_counts(dropna=False)
        class_count = len(class_counts)
        if class_count < 2:
            raise ValueError("Classification holdout requires at least two target classes.")
        if int(class_counts.min()) < 3:
            raise ValueError(
                "A reliable classification holdout and training-only cross-validation "
                "require at least 3 examples in every class. Collect more examples "
                "for the rare class or use a different evaluation design."
            )
        if test_count < class_count or train_count < class_count:
            raise ValueError(
                "The configured test size cannot place every class in both the "
                "training and holdout partitions. Increase the dataset size or "
                "adjust TEST_SIZE."
            )
        stratify = y
    elif task_type == "regression":
        if train_count < 4:
            raise ValueError(
                "Regression evaluation requires at least 4 training rows after "
                "the independent holdout split for defensible cross-validation."
            )
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    grouped = _grouped_holdout_indices(
        X, y, test_count=test_count,
        random_state=effective_random_state,
        stratify=task_type == "classification",
    )
    if grouped is not None:
        train_idx, test_idx = grouped
        X_train = X.iloc[train_idx] if hasattr(X, "iloc") else np.asarray(X)[train_idx]
        X_test = X.iloc[test_idx] if hasattr(X, "iloc") else np.asarray(X)[test_idx]
        y_train = y.iloc[train_idx] if hasattr(y, "iloc") else np.asarray(y)[train_idx]
        y_test = y.iloc[test_idx] if hasattr(y, "iloc") else np.asarray(y)[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_count, random_state=effective_random_state,
            stratify=stratify,
        )
    if task_type == "classification" and int(y_train.value_counts().min()) < 2:
        raise ValueError(
            "The holdout split leaves too few examples of a rare class for "
            "training-only cross-validation. Collect more examples or adjust TEST_SIZE."
        )
    return X_train, X_test, y_train, y_test


def _infer_task_type_from_training_data(
    y_train,
    target_is_categorical=None,
    target_name=None,
):
    """Infer automatic task type from training labels only."""
    result = infer_task_type(
        y_train,
        target_name=target_name,
        target_is_categorical=target_is_categorical,
    )
    if result["status"] == "ambiguous":
        raise ValueError(result["message"])
    return result["task_type"]


def _task_inference_training_partition(X, y, random_state=None):
    """Reserve a training-only inference probe before the final holdout split."""
    if not 0 < settings.TEST_SIZE < 1:
        raise ValueError("TEST_SIZE must be between 0 and 1 (exclusive).")
    if len(X) != len(y):
        raise ValueError("Features and target must contain the same number of rows.")
    final_test_count = max(2, math.ceil(len(X) * settings.TEST_SIZE))
    probe_count = len(X) - (2 * final_test_count)
    if probe_count < 4:
        raise ValueError("Too few rows to infer task type from a training partition.")
    seed = settings.RANDOM_STATE if random_state is None else random_state
    # ML-M1: probe rows are retained in training, so identical
    # features must not straddle probe/remainder either.
    grouped = _grouped_holdout_indices(
        X, y, test_count=2 * final_test_count,
        random_state=seed, stratify=False,
    )
    if grouped is not None:
        probe_idx, remainder_idx = grouped
        X_probe, X_remainder = X.iloc[probe_idx], X.iloc[remainder_idx]
        y_probe, y_remainder = y.iloc[probe_idx], y.iloc[remainder_idx]
    else:
        X_probe, X_remainder, y_probe, y_remainder = train_test_split(
            X, y, train_size=probe_count, random_state=seed,
        )
    return X_probe, X_remainder, y_probe, y_remainder, final_test_count


def _split_data_after_training_inference(
    X,
    y,
    target_is_categorical=None,
    target_name=None,
    random_state=None,
):
    """Infer from probe rows retained in training, then draw the final holdout."""
    X_probe, X_remainder, y_probe, y_remainder, test_count = (
        _task_inference_training_partition(X, y, random_state=random_state)
    )
    task_type = _infer_task_type_from_training_data(
        y_probe,
        target_is_categorical=target_is_categorical,
        target_name=target_name,
    )

    stratify = None
    if task_type == "classification":
        counts = y_remainder.value_counts(dropna=False)
        if len(counts) < 2 or int(counts.min()) < 2:
            raise ValueError(
                "The held-out rows cannot be stratified across every inferred class. "
                "Add examples for rare classes or choose an explicit evaluation design."
            )
        if test_count < len(counts) or len(y_remainder) - test_count < len(counts):
            raise ValueError(
                "The configured holdout is too small to represent every class. "
                "Increase the dataset size or adjust TEST_SIZE."
            )
        stratify = y_remainder

    seed = settings.RANDOM_STATE if random_state is None else random_state
    probe_groups = _feature_group_ids(X_probe, always=True)
    grouped = _grouped_holdout_indices(
        X_remainder, y_remainder, test_count=test_count,
        random_state=seed,
        stratify=task_type == "classification",
        # Probe rows join training; any remainder row sharing their
        # features must train too, never enter the holdout.
        forced_train_groups=(
            set(probe_groups.tolist()) if probe_groups is not None else None
        ),
        min_train_per_class=0,
    )
    if grouped is not None:
        train_idx, test_idx = grouped
        X_train_rest, X_test = X_remainder.iloc[train_idx], X_remainder.iloc[test_idx]
        y_train_rest, y_test = y_remainder.iloc[train_idx], y_remainder.iloc[test_idx]
    else:
        X_train_rest, X_test, y_train_rest, y_test = train_test_split(
            X_remainder, y_remainder, test_size=test_count,
            random_state=seed, stratify=stratify,
        )
    X_train = pd.concat([X_probe, X_train_rest], axis=0)
    y_train = pd.concat([y_probe, y_train_rest], axis=0)
    if task_type == "classification" and int(y_train.value_counts().min()) < 2:
        raise ValueError(
            "The training rows contain too few examples of an inferred class for "
            "cross-validation. Add examples for the rare class."
        )
    return X_train, X_test, y_train, y_test, task_type


def _calibration_metrics(y_true, probs, labels):
    """Brier / log loss / ECE / macro PR AUC for aligned probabilities.

    Definitions mirror the image evaluation summary so modalities report
    the same quantities: Brier is the mean squared error against the
    one-hot target (binary: the positive-class Brier score, matching
    sklearn), ECE uses 10 equal-width confidence bins on the argmax
    prediction, and macro PR AUC averages per-class average precision
    over classes present with both outcomes in ``y_true``.  Returns {}
    when the rows are not valid probability distributions.
    """
    if not np.all(np.isfinite(probs)):
        return {}
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        return {}
    if not np.allclose(probs.sum(axis=1), 1.0, atol=0.01):
        return {}
    true = pd.Series(y_true).to_numpy()
    label_index = {label: index for index, label in enumerate(labels)}
    if any(value not in label_index for value in true.tolist()):
        return {}
    true_index = np.asarray([label_index[value] for value in true.tolist()])
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(true_index)), true_index] = 1.0
    if len(labels) == 2:
        brier = float(np.mean((probs[:, 1] - one_hot[:, 1]) ** 2))
    else:
        brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    metrics = {
        "Brier_Score": brier,
        "Log_Loss": float(log_loss(true, probs, labels=labels)),
    }
    predicted_index = np.argmax(probs, axis=1)
    confidence = probs[np.arange(len(true_index)), predicted_index]
    correct = (predicted_index == true_index).astype(float)
    bin_index = np.minimum(9, (confidence * 10).astype(int))
    ece = 0.0
    for bucket in range(10):
        mask = bin_index == bucket
        if mask.any():
            ece += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    metrics["Expected_Calibration_Error"] = float(ece)
    per_class_ap = []
    for index in range(len(labels)):
        binary = (true_index == index).astype(int)
        if 0 < binary.sum() < len(binary):
            per_class_ap.append(
                float(average_precision_score(binary, probs[:, index]))
            )
        elif binary.sum() == 0:
            # M4: absent class stays in the macro average as 0.
            per_class_ap.append(0.0)
    if per_class_ap:
        metrics["PR_AUC_Macro"] = float(np.mean(per_class_ap))
    return metrics


def _label_universe(y) -> list:
    """Sorted unique labels of a training partition (macro universe)."""
    return sorted(pd.Series(y).unique().tolist(), key=lambda v: str(v))


def _calculate_metrics(y_true, predictions, task_type, probabilities=None, classes=None, labels=None):
    if task_type == "classification":
        # M4: macro metrics average over the full training label
        # universe, not only classes present in this fold/holdout;
        # an absent class scores 0 instead of being silently omitted
        # (which inflated macro F1 / balanced accuracy on group folds).
        universe = list(labels) if labels is not None else None
        if universe:
            from sklearn.metrics import recall_score as _recall_score

            balanced = float(_recall_score(
                y_true, predictions, average="macro",
                labels=universe, zero_division=0,
            ))
        else:
            balanced = float(balanced_accuracy_score(y_true, predictions))
        metrics = {
            "Accuracy": float(accuracy_score(y_true, predictions)),
            "F1_Weighted": float(f1_score(y_true, predictions, average="weighted", labels=universe, zero_division=0)),
            "F1_Macro": float(f1_score(y_true, predictions, average="macro", labels=universe, zero_division=0)),
            "Balanced_Accuracy": balanced,
        }
        # Probability metrics are reported only when the fitted pipeline
        # exposes aligned class probabilities; they never affect selection.
        # Holdout-only: cross-validation folds pass no probabilities.
        if probabilities is not None and classes is not None:
            try:
                probs = np.asarray(probabilities, dtype=float)
                labels = list(classes)
                present = set(pd.Series(y_true).unique().tolist())
                if probs.ndim == 2 and probs.shape == (len(y_true), len(labels)) and len(labels) >= 2:
                    metrics.update(_calibration_metrics(y_true, probs, labels))
                    if len(labels) == 2 and present == set(labels):
                        positive = (pd.Series(y_true).to_numpy() == labels[1]).astype(int)
                        metrics["ROC_AUC"] = float(roc_auc_score(positive, probs[:, 1]))
                        metrics["PR_AUC"] = float(average_precision_score(positive, probs[:, 1]))
                    elif present == set(labels):
                        metrics["ROC_AUC"] = float(
                            roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)
                        )
                        if "PR_AUC_Macro" in metrics:
                            # Multiclass PR AUC is the macro one-vs-rest
                            # value, matching image evaluation.
                            metrics["PR_AUC"] = metrics["PR_AUC_Macro"]
            except (TypeError, ValueError):
                pass
        return metrics
    rmse = float(np.sqrt(mean_squared_error(y_true, predictions)))
    mae = float(mean_absolute_error(y_true, predictions))
    r2_value = float(r2_score(y_true, predictions)) if len(y_true) > 1 else 0.0
    return {"R2": r2_value if np.isfinite(r2_value) else 0.0, "RMSE": rmse, "MAE": mae}


_PROBABILITY_METRIC_NAMES = (
    "ROC_AUC", "PR_AUC", "PR_AUC_Macro", "Brier_Score", "Log_Loss",
    "Expected_Calibration_Error",
)


def _probability_metric_notes(y_true, probabilities, classes, target_encoder=None):
    """Explain probability-metric availability and the positive label (CR29)."""
    notes: dict[str, Any] = {
        "positive_label": None,
        "unavailable": {},
        # ML-7: threshold tuning is not performed; predictions use the
        # estimator default (argmax / 0.5).  Tuning a threshold on the
        # holdout would leak, and a validation-based threshold needs a
        # separate split the tabular flow does not currently reserve.
        "threshold_tuning": {
            "performed": False,
            "note": (
                "No decision-threshold tuning was performed; predictions "
                "use the estimator default threshold. Calibration "
                "metrics describe the reported probabilities only."
            ),
        },
        "definitions": {
            "Brier_Score": (
                "Mean squared probability error (binary: positive "
                "class; multiclass: summed over classes). Lower is better."
            ),
            "Log_Loss": "Mean negative log probability of the true class. Lower is better.",
            "Expected_Calibration_Error": (
                "10-bin confidence calibration error of the argmax "
                "prediction. Lower is better."
            ),
            "PR_AUC_Macro": "Macro one-vs-rest average precision over the full training label universe; a class absent from the holdout scores 0.",
        },
    }
    if probabilities is None or classes is None:
        notes["unavailable"] = {
            name: "The fitted model does not expose class probabilities."
            for name in _PROBABILITY_METRIC_NAMES
        }
        return notes
    labels = list(classes)
    present = set(pd.Series(y_true).unique().tolist())
    if len(labels) == 2:
        positive = labels[1]
        if target_encoder is not None:
            try:
                positive = target_encoder.inverse_transform([positive])[0]
            except Exception:
                pass
        notes["positive_label"] = (
            positive.item() if hasattr(positive, "item") else positive
        )
        if present != set(labels):
            reason = (
                "The holdout does not contain both classes, so ROC/PR AUC "
                "are undefined for this split."
            )
            notes["unavailable"] = {
                "ROC_AUC": reason, "PR_AUC": reason, "PR_AUC_Macro": reason,
            }
    elif present != set(labels):
        notes["unavailable"] = {
            "ROC_AUC": "The holdout is missing at least one training class.",
        }
    return notes


MAX_PER_CLASS_LABELS = 100


def _per_class_evaluation(y_true, predictions, labels=None) -> dict[str, Any] | None:
    """Per-class precision/recall/F1/support + confusion matrix (holdout).

    Reporting only: never feeds model selection. Labels are the sorted
    union of true/predicted classes so a class the model never predicts
    still appears with recall 0. Returns None when there are too many
    classes to keep the stored payload bounded.
    """
    true_series = pd.Series(y_true)
    pred_series = pd.Series(predictions)
    labels = sorted(
        set(true_series.unique().tolist())
        | set(pred_series.unique().tolist())
        | set(labels or []),
        key=lambda value: str(value),
    )
    if not labels or len(labels) > MAX_PER_CLASS_LABELS:
        return None
    precision, recall, f1, support = precision_recall_fscore_support(
        true_series, pred_series, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(true_series, pred_series, labels=labels)
    def json_label(label):
        if isinstance(label, np.integer):
            return int(label)
        if isinstance(label, np.floating):
            return float(label)
        return label if isinstance(label, (str, int, float, bool)) else str(label)

    return {
        "per_class": [
            {
                "label": json_label(label),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        ],
        "confusion_matrix": {
            "labels": [json_label(label) for label in labels],
            "matrix": [[int(cell) for cell in row] for row in matrix.tolist()],
        },
    }


def _cv_configuration(y, task_type, requested_folds: int | None = None, random_state: int | None = None):
    effective_seed = settings.RANDOM_STATE if random_state is None else random_state
    if requested_folds is not None and not 2 <= int(requested_folds) <= 5:
        raise ValueError("cv_folds must be between 2 and 5.")
    if task_type == "classification":
        smallest_class = int(y.value_counts(dropna=False).min())
        if requested_folds is not None:
            folds = int(requested_folds)
            if smallest_class - math.ceil(smallest_class / folds) < 2:
                raise ValueError(
                    f"cv_folds={folds} is too high for the rarest class ({smallest_class} training rows); "
                    "choose fewer folds or add more training data."
                )
            return StratifiedKFold(
                n_splits=folds,
                shuffle=True,
                random_state=effective_seed,
            )
        # Keep at least two examples of every class in each fold's training
        # partition; otherwise even two-fold CV can reduce a class to a single
        # training example and produce an unstable comparison.
        folds = next(
            (
                candidate
                for candidate in range(min(5, smallest_class), 1, -1)
                if smallest_class - math.ceil(smallest_class / candidate) >= 2
            ),
            0,
        )
        if folds < 2:
            return None
        return StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=effective_seed,
        )
    folds = int(requested_folds) if requested_folds is not None else min(5, len(y) // 2)
    if requested_folds is not None and folds > len(y) // 2:
        raise ValueError(
            f"cv_folds={folds} requires at least {folds * 2} training rows for regression."
        )
    if folds < 2:
        return None
    return KFold(n_splits=folds, shuffle=True, random_state=effective_seed)


_CLASSIFICATION_SCORING = {"Accuracy", "F1_Weighted", "F1_Macro", "Balanced_Accuracy"}
_REGRESSION_SCORING = {"R2", "RMSE", "MAE"}


def _selection_score(metrics: dict[str, float], metric: str) -> float:
    value = float(metrics.get(metric, -np.inf))
    return -value if metric in {"RMSE", "MAE"} else value


def _suggest_catalog_tuning_parameters(trial, spec, min_fold_train_rows: int) -> dict[str, Any]:
    """Suggest only bounded parameters declared by the selected catalog entry."""
    params: dict[str, Any] = {}
    for name in spec.tuning_parameters:
        if name == "n_estimators":
            params[name] = trial.suggest_int(name, 50, 200)
        elif name == "max_depth":
            upper_bound = 15 if spec.estimator_class.startswith("HistGradientBoosting") else 20
            params[name] = trial.suggest_int(name, 3, upper_bound)
        elif name == "min_samples_split":
            params[name] = trial.suggest_int(name, 2, 10)
        elif name == "max_iter":
            params[name] = trial.suggest_int(name, 50, 200)
        elif name == "learning_rate":
            upper_bound = 0.3 if "GradientBoosting" in spec.estimator_class else 0.5
            params[name] = trial.suggest_float(name, 0.01, upper_bound, log=True)
        elif name == "alpha":
            params[name] = trial.suggest_float(name, 1e-5, 10.0, log=True)
        elif name == "C":
            params[name] = trial.suggest_float(name, 0.01, 100.0, log=True)
        elif name == "l1_ratio":
            params[name] = trial.suggest_float(name, 0.0, 1.0)
        elif name == "n_neighbors":
            params[name] = trial.suggest_int(name, 1, min(15, min_fold_train_rows))
        elif name == "weights":
            params[name] = trial.suggest_categorical(name, ["uniform", "distance"])
        elif name == "var_smoothing":
            params[name] = trial.suggest_float(name, 1e-12, 1e-7, log=True)
        elif name == "reg_param":
            params[name] = trial.suggest_float(name, 0.0, 0.5)
        else:
            raise ValueError(f"No safe tuning space is registered for '{name}'.")
    return params


def _imbalance_stats(y) -> dict[str, float] | None:
    """Class-imbalance statistics, or None when classes are balanced.

    One criterion shared by class weighting and the default selection
    metric: imbalance ratio >= 3, or a minority share below 80% of the
    uniform share (so a balanced 10-class target is not "imbalanced").
    """
    counts = pd.Series(y).value_counts(dropna=False)
    if len(counts) < 2 or not counts.iloc[-1]:
        return None
    imbalance_ratio = float(counts.iloc[0] / counts.iloc[-1])
    minority_percentage = float(counts.iloc[-1] / counts.sum() * 100)
    uniform_share = 100.0 / len(counts)
    if imbalance_ratio < 3 and minority_percentage >= 0.8 * uniform_share:
        return None
    return {
        "imbalance_ratio": imbalance_ratio,
        "minority_class_percentage": minority_percentage,
        "class_count": int(len(counts)),
    }


def _validated_cv_scoring(
    task_type: str, requested_scoring: str | None, y_train=None
) -> str:
    # ML-6: weighted F1 rewards majority-class performance, so on an
    # imbalanced target with no user-chosen metric the default selection
    # metric is macro F1, which weights every class equally.  An explicit
    # user choice always wins.
    if requested_scoring:
        scoring = requested_scoring
    elif task_type == "classification":
        scoring = (
            "F1_Macro"
            if y_train is not None and _imbalance_stats(y_train) is not None
            else "F1_Weighted"
        )
    else:
        scoring = "R2"
    supported = _CLASSIFICATION_SCORING if task_type == "classification" else _REGRESSION_SCORING
    if scoring not in supported:
        choices = ", ".join(sorted(supported))
        raise ValueError(
            f"cv_scoring '{scoring}' is not compatible with {task_type}. Choose one of: {choices}."
        )
    return scoring


def _selection_metric_disclosure(
    task_type: str,
    requested_scoring: str | None,
    primary_metric: str,
    y_train,
) -> dict[str, Any]:
    """Record why the selection metric is what it is (ML-6)."""
    stats = _imbalance_stats(y_train) if task_type == "classification" else None
    if requested_scoring:
        source = "user_selected"
        note = f"Selection metric {primary_metric} was chosen explicitly."
    elif task_type == "classification" and stats is not None:
        source = "default_imbalanced_macro_f1"
        note = (
            "No selection metric was chosen and the training classes are "
            f"imbalanced ({stats['imbalance_ratio']:.1f}:1), so models were "
            "selected by macro F1, which weights every class equally, "
            "instead of weighted F1, which favours the majority class."
        )
    else:
        source = "default"
        note = f"Default selection metric {primary_metric} was used."
    disclosure: dict[str, Any] = {
        "metric": primary_metric,
        "source": source,
        "note": note,
    }
    if stats is not None:
        disclosure["imbalance_ratio"] = round(stats["imbalance_ratio"], 3)
        disclosure["minority_class_percentage"] = round(
            stats["minority_class_percentage"], 2
        )
    return disclosure


def apply_training_class_weights(candidates, y_train, task_type):
    """Public class-weight adjustment shared by training and notebooks."""
    return _apply_training_class_weights(candidates, y_train, task_type)


def _apply_training_class_weights(candidates, y_train, task_type):
    """Enable built-in balancing only when the training labels are imbalanced."""
    if task_type != "classification":
        return candidates, None
    # CR27: compare the minority share with the uniform share 100/n_classes;
    # a perfectly balanced 10-class target (10% minority) is not imbalanced.
    stats = _imbalance_stats(y_train)
    if stats is None:
        return candidates, None
    imbalance_ratio = stats["imbalance_ratio"]
    minority_percentage = stats["minority_class_percentage"]

    balanced = []
    adjusted_models = []
    for name, model in candidates:
        try:
            params = model.get_params(deep=False)
        except (AttributeError, TypeError):
            params = {}
        if "class_weight" in params:
            model.set_params(class_weight="balanced")
            adjusted_models.append(str(name))
        balanced.append((name, model))
    decision = {
        "type": "class_imbalance_handling",
        "imbalance_ratio": round(imbalance_ratio, 3),
        "minority_class_percentage": round(minority_percentage, 2),
        "strategy": "class_weight='balanced' for estimators that support it; no resampling",
        "models_adjusted": adjusted_models,
    }
    return balanced, decision


def _original_feature_mapping(preprocessor: Any) -> dict[str, Any]:
    """Full original->transformed map from fitted metadata, never name parsing.

    Returns the ``build_original_feature_map`` record verbatim; when the fitted
    layout is unsupported it carries ``available=False`` with a reason instead
    of a guessed attribution.
    """
    try:
        return build_original_feature_map(preprocessor)
    except Exception as exc:  # mapping telemetry must never break training
        logger.warning(
            "Original feature mapping unavailable (error_type=%s)",
            type(exc).__name__,
        )
        return {
            "available": False,
            "mapping_method": "fitted_transformer_spans_and_metadata",
            "original_to_transformed": [],
            "transformed_to_original": [],
            "dropped_features": [],
            "uncertainties": [f"mapping_error:{type(exc).__name__}"],
        }


def _l1_convergence_record(
    selector: TrainingFeatureSelector,
    *,
    scope: str,
    fold: int | None = None,
) -> dict[str, Any] | None:
    """Bounded convergence telemetry for one fitted selector instance (None for non-L1).

    Each CV fold and the final fit owns a distinct fitted selector, so the record
    is read from that instance only; no cross-process or global state is involved.
    """
    if selector.method != "l1_model":
        return None
    attempt_iterations = [int(value) for value in selector.l1_attempt_max_iters_]
    record: dict[str, Any] = {
        "fit_scope": scope,
        "attempts": int(selector.l1_convergence_attempts_),
        "attempt_max_iters": attempt_iterations,
        "convergence_warning": bool(selector.l1_convergence_warning_),
        "succeeded_on_first_attempt": bool(selector.l1_convergence_attempts_ == 1),
        "retry_max_iter": (
            int(selector.l1_retry_max_iter_)
            if selector.l1_retry_max_iter_ is not None
            else None
        ),
        "max_iteration_budget": max(attempt_iterations),
        "retry_policy_cap": L1_MAX_CONVERGENCE_ITERATIONS,
    }
    if fold is not None:
        record["fold"] = int(fold)
    return record


def _rfe_telemetry_record(
    selector: TrainingFeatureSelector,
    *,
    scope: str,
    fold: int | None = None,
) -> dict[str, Any] | None:
    """Bounded RFE execution telemetry for one fitted selector instance (None for non-RFE).

    Read from the fitted selector only, so CV folds and the final fit never mix.
    """
    if selector.method != "rfe":
        return None
    observed = [
        int(value)
        for value in selector.rfe_observed_n_iters_
        if value is not None
    ]
    record: dict[str, Any] = {
        "fit_scope": scope,
        "internal_estimator": str(selector.rfe_estimator_label_),
        "library_version": str(selector.rfe_library_version_),
        "elimination_cycles": int(selector.rfe_elimination_cycles_),
        "expected_cycles": int(selector.rfe_expected_cycles_),
        "step_features": int(selector.rfe_step_features_),
        "max_iter_budget_used": int(selector.rfe_max_iter_budget_used_),
        "observed_n_iter": max(observed) if observed else None,
        "observed_n_iter_by_fit": list(selector.rfe_observed_n_iters_),
        "fit_count": int(selector.rfe_estimator_fits_),
        "retry_count": int(selector.rfe_convergence_retries_),
        "convergence_warning": bool(selector.rfe_convergence_warnings_),
        "estimator_fits": int(selector.rfe_estimator_fits_),
        "convergence_warnings": int(selector.rfe_convergence_warnings_),
        "convergence_retries": int(selector.rfe_convergence_retries_),
        # Backward-compatible alias. This has always been the maximum max_iter
        # budget passed to a fit, not an observed iteration count.
        "max_iterations_used": int(selector.rfe_max_iterations_used_),
        "converged": True,
    }
    if fold is not None:
        record["fold"] = int(fold)
    return record


def feature_selection_summary(
    pipeline: Pipeline,
    *,
    fit_rows: int,
    fit_partition: str = "training_partition_excluding_holdout",
) -> dict[str, Any]:
    """Public fitted-selector summary shared by training and notebooks."""
    if "feature_selection" not in getattr(pipeline, "named_steps", {}):
        return {"enabled": False}
    return _feature_selection_summary(
        pipeline, fit_rows=fit_rows, include_scores=True,
        fit_partition=fit_partition,
    )


def _feature_selection_summary(
    pipeline: Pipeline,
    *,
    fit_rows: int,
    include_scores: bool,
    fold: int | None = None,
    fit_partition: str = "training_partition_excluding_holdout",
) -> dict[str, Any]:
    selector: TrainingFeatureSelector = pipeline.named_steps["feature_selection"]
    if selector.method == "sfs":
        return _sfs_feature_selection_summary(
            selector,
            fit_rows=fit_rows,
            fold=fold,
            fit_partition=fit_partition,
        )
    preprocessor = pipeline.named_steps["prep"]
    names = [str(value) for value in preprocessor.get_feature_names_out()]
    if len(names) != selector.n_features_in_:
        raise FeatureSelectionError(
            "The fitted preprocessor feature names do not match the selector input dimensions."
        )
    selector.feature_names_in_ = np.asarray(names, dtype=object)
    # Source attribution comes from fitted transformer metadata only. Fold
    # summaries do not carry source features, so the full map is built once
    # for the final fit; unavailable mapping yields source_feature=None
    # rather than a name-parsing guess.
    original_feature_mapping = (
        _original_feature_mapping(preprocessor) if fold is None else None
    )
    source_by_transformed: dict[str, str] = {}
    if original_feature_mapping is not None and original_feature_mapping.get("available"):
        source_by_transformed = {
            str(item["transformed_feature"]): str(item["original_feature"])
            for item in original_feature_mapping.get("transformed_to_original", [])
        }
    order = sorted(
        range(len(names)),
        key=lambda index: (-float(selector.scores_[index]), index),
    )
    ranks = {index: rank for rank, index in enumerate(order, start=1)}
    selected = []
    excluded = []
    for index in order:
        name = names[index]
        source = source_by_transformed.get(name)
        score = float(selector.scores_[index])
        if selector.support_[index]:
            record = {"name": name, "source_feature": source}
            if include_scores:
                record.update({"score": score, "rank": ranks[index]})
            selected.append(record)
        else:
            record = {
                "name": name,
                "source_feature": source,
                "reason": selector.excluded_reasons_.get(index, "Not selected by the fitted method."),
            }
            if include_scores:
                record.update({"score": score, "rank": ranks[index]})
            excluded.append(record)

    if fold is not None:
        signature = hashlib.sha256(
            "\0".join(sorted(item["name"] for item in selected)).encode("utf-8")
        ).hexdigest()
        return {
            "fold": fold,
            "fit_rows": int(fit_rows),
            "input_features": int(selector.n_features_in_),
            "retained_features": int(selector.n_features_selected_),
            "selected_feature_names": [
                item["name"] for item in selected[:MAX_FEATURE_SELECTION_METADATA_FEATURES]
            ],
            "selected_feature_names_truncated": max(
                0, len(selected) - MAX_FEATURE_SELECTION_METADATA_FEATURES
            ),
            "selected_feature_signature": signature,
            "convergence": _l1_convergence_record(
                selector, scope="cross_validation_fold", fold=fold
            ),
            "rfe_telemetry": _rfe_telemetry_record(
                selector, scope="cross_validation_fold", fold=fold
            ),
        }

    preprocessor_removed = [
        {"name": str(value), "source_feature": str(value), "reason": "Constant or entirely missing in the fitted preprocessing partition."}
        for value in getattr(preprocessor, "removed_constant_columns_", [])
    ]
    preprocessor_removed.extend(
        {
            "name": str(item.get("column")),
            "source_feature": str(item.get("column")),
            "reason": f"Exact duplicate of '{item.get('duplicate_of')}' in the fitted preprocessing partition.",
        }
        for item in getattr(preprocessor, "removed_duplicate_columns_", [])
    )
    selected_details = selected[:MAX_FEATURE_SELECTION_METADATA_FEATURES]
    excluded_details = excluded[:MAX_FEATURE_SELECTION_METADATA_FEATURES]
    is_l1 = selector.method == "l1_model"
    is_rfe = selector.method == "rfe"
    return {
        "enabled": True,
        "method": selector.method,
        "configuration": {
            "threshold": selector.threshold,
            "top_k": selector.requested_top_k_,
            "effective_top_k": selector.effective_top_k_,
            "min_features": int(selector.min_features),
            "n_estimators": int(selector.n_estimators) if selector.method == "extra_trees" else None,
            "alpha": float(selector.resolved_alpha_) if is_l1 and selector.resolved_alpha_ is not None else None,
            "C": float(selector.resolved_c_) if is_l1 and selector.resolved_c_ is not None else None,
            "max_iter": int(selector.resolved_max_iter_) if is_l1 else None,
            "convergence_retry_cap": L1_MAX_CONVERGENCE_ITERATIONS if is_l1 else None,
            "convergence_attempts": int(selector.l1_convergence_attempts_) if is_l1 else None,
            "convergence_scope": "final_fit" if is_l1 else None,
            "step": float(selector.step) if is_rfe and selector.step is not None else None,
            "rfe_max_cycles": RFE_MAX_ELIMINATION_CYCLES if is_rfe else None,
        },
        "convergence": _l1_convergence_record(selector, scope="final_fit"),
        "rfe_telemetry": _rfe_telemetry_record(selector, scope="final_fit"),
        "fit_partition": fit_partition,
        "fit_rows": int(fit_rows),
        "original_source_features": int(len(getattr(preprocessor, "feature_columns", []))),
        "input_features": int(selector.n_features_in_),
        "retained_features": int(selector.n_features_selected_),
        "selected_feature_names": [item["name"] for item in selected_details],
        "selected_feature_names_truncated": max(0, len(selected) - len(selected_details)),
        "selected_features": selected_details,
        "original_feature_mapping": original_feature_mapping,
        "excluded_features": [*excluded_details, *preprocessor_removed[:MAX_FEATURE_SELECTION_METADATA_FEATURES]],
        "excluded_features_truncated": max(
            0,
            len(excluded) + len(preprocessor_removed)
            - len(excluded_details)
            - min(len(preprocessor_removed), MAX_FEATURE_SELECTION_METADATA_FEATURES),
        ),
    }


def _sfs_feature_selection_summary(
    selector: TrainingFeatureSelector,
    *,
    fit_rows: int,
    fold: int | None,
    fit_partition: str = "training_partition_excluding_holdout",
) -> dict[str, Any]:
    """Report SFS order and candidate-CV telemetry without inventing importances."""
    telemetry = dict(selector.sfs_telemetry_)
    telemetry["fit_scope"] = "cross_validation_fold" if fold is not None else "final_fit"
    if fold is not None:
        telemetry["fold"] = int(fold)
    selected_names = [str(name) for name in selector.selected_source_features_]
    selected = [
        {"name": name, "source_feature": name}
        for name in selected_names
    ]
    excluded = [
        {
            "name": str(selector.feature_names_in_[index]),
            "source_feature": str(selector.feature_names_in_[index]),
            "reason": str(reason),
        }
        for index, reason in sorted(selector.excluded_reasons_.items())
    ]
    selection_order = [dict(step) for step in selector.selection_steps_]
    if fold is not None:
        signature = hashlib.sha256(
            "\0".join(sorted(selected_names)).encode("utf-8")
        ).hexdigest()
        return {
            "fold": int(fold),
            "fit_rows": int(fit_rows),
            "input_features": int(selector.n_features_in_),
            "retained_features": int(selector.n_features_selected_),
            "selected_feature_names": selected_names[:MAX_FEATURE_SELECTION_METADATA_FEATURES],
            "selected_feature_names_truncated": max(
                0, len(selected_names) - MAX_FEATURE_SELECTION_METADATA_FEATURES
            ),
            "selected_feature_signature": signature,
            "selection_order": selection_order,
            "sfs_telemetry": telemetry,
        }

    transformed_names = [str(value) for value in selector.sfs_transformed_feature_names_]
    selected_details = selected[:MAX_FEATURE_SELECTION_METADATA_FEATURES]
    excluded_details = excluded[:MAX_FEATURE_SELECTION_METADATA_FEATURES]
    # SFS selects among original source columns directly, so the exact map at
    # source level is the identity over its fitted input columns.
    sfs_input_features = [str(value) for value in selector.feature_names_in_]
    original_feature_mapping = {
        "available": True,
        "mapping_method": "sfs_original_source_identity",
        "original_to_transformed": [
            {
                "original_feature": name,
                "transformed_features": [name],
                "status": "transformed",
            }
            for name in sfs_input_features
        ],
        "transformed_to_original": [
            {"transformed_feature": name, "original_feature": name}
            for name in sfs_input_features
        ],
        "dropped_features": [],
        "uncertainties": [],
    }
    return {
        "enabled": True,
        "method": "sfs",
        "configuration": {
            "top_k": int(selector.requested_top_k_),
            "effective_top_k": int(selector.effective_top_k_),
            "direction": selector.direction_,
            "internal_estimator": selector.sfs_estimator_label_,
            "scoring": selector.sfs_scoring_,
            "inner_cv_folds": int(selector.sfs_cv_folds_),
            "inner_cv_splitter": selector.sfs_splitter_,
            "random_state": int(selector.sfs_random_state_),
            "candidate_feature_sets_estimated": int(
                selector.sfs_telemetry_["estimated_candidate_feature_sets"]
            ),
            "estimator_fits_estimated": int(
                selector.sfs_telemetry_["estimated_estimator_fits"]
            ),
            "estimator_fits_max_with_retries": int(
                selector.sfs_telemetry_["max_estimator_fits_with_retries"]
            ),
            "estimator_fit_budget": SFS_MAX_ESTIMATOR_FITS,
        },
        "fit_partition": fit_partition,
        "fit_rows": int(fit_rows),
        "original_source_features": int(selector.n_features_in_),
        "input_features": int(selector.n_features_in_),
        "retained_features": int(selector.n_features_selected_),
        "selected_feature_names": [item["name"] for item in selected_details],
        "selected_feature_names_truncated": max(
            0, len(selected) - len(selected_details)
        ),
        "selected_features": selected_details,
        "original_feature_mapping": original_feature_mapping,
        "selected_transformed_feature_names": transformed_names[
            :MAX_FEATURE_SELECTION_METADATA_FEATURES
        ],
        "selected_transformed_feature_names_truncated": max(
            0, len(transformed_names) - MAX_FEATURE_SELECTION_METADATA_FEATURES
        ),
        "excluded_features": excluded_details,
        "excluded_features_truncated": max(0, len(excluded) - len(excluded_details)),
        "selection_order": selection_order,
        "importance_scores_available": False,
        "sfs_telemetry": telemetry,
    }


def _sfs_run_telemetry(
    cache: dict[str, Any],
    estimate: dict[str, int | str],
) -> dict[str, Any]:
    """Aggregate unique fold/final SFS work from one training run's local cache."""
    records = [
        item["telemetry"]
        for item in cache.values()
        if isinstance(item, dict) and isinstance(item.get("telemetry"), dict)
    ]
    return {
        "unique_selection_partitions": len(records),
        "estimated_run_estimator_fits": int(estimate["estimated_run_estimator_fits"]),
        "max_run_estimator_fits_with_retries": int(
            estimate["max_run_estimator_fits_with_retries"]
        ),
        "candidate_feature_sets_evaluated": sum(
            int(record["candidate_feature_sets_evaluated"]) for record in records
        ),
        "actual_estimator_fits": sum(int(record["estimator_fits"]) for record in records),
        "convergence_retries": sum(int(record["convergence_retries"]) for record in records),
        "convergence_warnings": sum(int(record["convergence_warnings"]) for record in records),
        "max_iter_budget_used": max(
            (int(record["max_iter_budget_used"]) for record in records),
            default=0,
        ),
        "converged": all(bool(record["converged"]) for record in records),
        "fit_budget": SFS_MAX_ESTIMATOR_FITS,
    }


def _cross_validation_metrics(
    preprocessor,
    model,
    X,
    y,
    task_type,
    splitter,
    projected_rows=None,
    cancel_check=None,
    feature_selection_config=None,
    return_feature_selection=False,
    cv_folds=None,
    cv_scoring=None,
    sfs_cache=None,
    auto_policy_feature_selection=False,
    groups=None,
    return_details=False,
    random_state=None,
):
    if splitter is None:
        raise ValueError("No defensible training-only cross-validation split is available.")

    fold_metrics = []
    fold_sizes = []
    fold_selection = []
    for fold_index, (train_indices, validation_indices) in enumerate(
        splitter.split(X, y, groups=groups), start=1
    ):
        _raise_if_cancelled(cancel_check)
        fold_pipeline = _pipeline(
            preprocessor,
            model,
            projected_rows=projected_rows,
            feature_selection_config=feature_selection_config,
            task_type=task_type,
            cv_folds=cv_folds or getattr(splitter, "n_splits", None),
            cv_scoring=cv_scoring,
            sfs_cache=sfs_cache,
            cancel_check=cancel_check,
            auto_policy_feature_selection=auto_policy_feature_selection,
            random_state=random_state,
        )
        X_fold_train = X.iloc[train_indices]
        y_fold_train = y.iloc[train_indices]
        X_fold_validation = X.iloc[validation_indices]
        y_fold_validation = y.iloc[validation_indices]
        try:
            fold_pipeline.fit(X_fold_train, y_fold_train)
        except FeatureSelectionError:
            raise
        if feature_selection_config is not None and return_feature_selection:
            fold_selection.append(_feature_selection_summary(
                fold_pipeline,
                fit_rows=len(X_fold_train),
                include_scores=False,
                fold=fold_index,
            ))
        validation_predictions = fold_pipeline.predict(X_fold_validation)
        fold_metrics.append(
            _calculate_metrics(
                y_fold_validation, validation_predictions, task_type,
                labels=_label_universe(y) if task_type == "classification" else None,
            )
        )
        fold_sizes.append(len(y_fold_validation))

    # CR8: weight folds by validation size (group/time folds differ a lot);
    # RMSE pools as sqrt(size-weighted mean of squared fold RMSEs).
    # ML-17: fold rows + spread travel with the mean when requested.
    metrics, details = _cv_fold_summary(fold_metrics, fold_sizes)
    if return_feature_selection and return_details:
        return metrics, fold_selection, details
    if return_feature_selection:
        return metrics, fold_selection
    if return_details:
        return metrics, details
    return metrics


def _fit_full_pipeline(
    preprocessor, model, X, y, projected_rows=None,
    feature_selection_config=None, task_type=None,
    cv_folds=None, cv_scoring=None, sfs_cache=None, cancel_check=None,
    auto_policy_feature_selection=False, random_state=None,
):
    pipe = _pipeline(
        preprocessor,
        model,
        projected_rows=projected_rows,
        feature_selection_config=feature_selection_config,
        task_type=task_type,
        cv_folds=cv_folds,
        cv_scoring=cv_scoring,
        sfs_cache=sfs_cache,
        cancel_check=cancel_check,
        auto_policy_feature_selection=auto_policy_feature_selection,
        random_state=random_state,
    )
    pipe.fit(X, y)
    return pipe


# ==========================================
# PHASE 2.1: OPTUNA TUNING
# ==========================================
def _tune_with_optuna(
    preprocessor, model, X_train, y_train, task_type, primary_metric,
    projected_rows=None, cancel_check=None, feature_selection_config=None,
    requested_folds=None, n_trials=10, sfs_cache=None,
    auto_policy_feature_selection=False, splitter=None, groups=None,
    random_state=None,
):
    """Tune selected models according to their catalog-supported parameters."""
    spec = get_estimator_spec_for_instance(model)
    if spec is None or not spec.tuning_parameters:
        return _clone_or_copy(model), {}

    if splitter is None:
        splitter = _cv_configuration(y_train, task_type, requested_folds=requested_folds, random_state=random_state)
    if splitter is None:
        raise ValueError(
            "Optuna tuning requires a defensible cross-validation split inside "
            "the training partition."
        )
    min_fold_train_rows = min(
        len(train_indices)
        for train_indices, _ in splitter.split(X_train, y_train, groups=groups)
    )

    def evaluate(candidate) -> float:
        cv_options = {"projected_rows": projected_rows}
        if feature_selection_config is not None:
            cv_options.update({
                "feature_selection_config": feature_selection_config,
                "return_feature_selection": False,
            })
            if feature_selection_config.get("method") == "sfs":
                cv_options.update({
                    "cv_folds": int(splitter.n_splits),
                    "cv_scoring": primary_metric,
                    "sfs_cache": sfs_cache,
                })
        if cancel_check is not None:
            cv_options["cancel_check"] = cancel_check
        if auto_policy_feature_selection:
            cv_options["auto_policy_feature_selection"] = True
        if groups is not None:
            cv_options["groups"] = groups
        cv_options["random_state"] = random_state
        metrics = _cross_validation_metrics(
            preprocessor,
            candidate,
            X_train,
            y_train,
            task_type,
            splitter,
            **cv_options,
        )
        return _selection_score(metrics, primary_metric)

    def objective(trial):
        _raise_if_cancelled(cancel_check)
        params = _suggest_catalog_tuning_parameters(
            trial,
            spec,
            min_fold_train_rows,
        )
        trial_model = _clone_or_copy(model)
        trial_model.set_params(**params)
        return evaluate(trial_model)

    try:
        # ML-14 / CR7: always evaluate the true untuned defaults on the
        # same CV folds as the baseline value.  Enqueueing the defaults
        # as trial 0 only worked when every default was a scalar inside
        # the search space (RandomForest max_depth=None never enqueued),
        # which made the first tuned trial masquerade as the default and
        # discarded genuine first-trial improvements.
        default_value = evaluate(_clone_or_copy(model))
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings.RANDOM_STATE if random_state is None else random_state))
        # Timeout scales with training size instead of a fixed 60s that a
        # single large trial could ignore entirely.
        timeout = int(min(600, max(60, 60 + len(X_train) // 500)))
        study.optimize(objective, n_trials=int(n_trials), timeout=timeout)
        trials = list(getattr(study, "trials", []) or [])
        completed = [
            trial for trial in trials
            if getattr(trial, "value", None) is not None
            and np.isfinite(trial.value)
        ]
        if not completed:
            return _clone_or_copy(model), {}
        if study.best_value <= default_value:
            return _clone_or_copy(model), {}
        best_params = dict(study.best_params)
        tuned_model = _clone_or_copy(model)
        tuned_model.set_params(**best_params)
        return tuned_model, best_params
    except TrainingCancelled:
        raise
    except FeatureSelectionError:
        raise
    except Exception as e:
        logger.warning("Optuna tuning failed; keeping CV-selected defaults (error_type=%s)", type(e).__name__)
        return _clone_or_copy(model), {}


# ==========================================
# PHASE 2.3: ADVANCED CHARTS
# ==========================================
def _plot_confusion_matrix(y_true, y_pred) -> str:
    # CR34: label axes with the actual class labels.
    labels = sorted(
        set(pd.Series(y_true).unique().tolist())
        | set(pd.Series(y_pred).unique().tolist()),
        key=lambda value: str(value),
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=[str(label) for label in labels]
    )
    confusion_palette = LinearSegmentedColormap.from_list(
        "melyron_confusion",
        ["#F8F6EF", CHART_PALETTE[0]],
    )
    disp.plot(ax=ax, cmap=confusion_palette, colorbar=False)
    ax.set_title("Confusion Matrix (Independent Holdout)")
    return _to_b64(fig)


MAX_CHART_POINTS = 2_000


def _plot_regression_eval(y_true, y_pred, random_state=None) -> tuple[str, str]:
    # CR34: deterministic bounded sample for scatter charts.
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) > MAX_CHART_POINTS:
        rng = np.random.default_rng(int(settings.RANDOM_STATE if random_state is None else random_state))
        sample_idx = np.sort(rng.choice(len(y_true), MAX_CHART_POINTS, replace=False))
        plot_true, plot_pred = y_true[sample_idx], y_pred[sample_idx]
    else:
        plot_true, plot_pred = y_true, y_pred
    # 1. Predicted vs Actual
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.scatter(plot_true, plot_pred, alpha=0.5, color=CHART_PALETTE[0])
    ax1.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "--", lw=2, color=CHART_PALETTE[4])
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.set_title("Predicted vs Actual (Independent Holdout)")
    chart1 = _to_b64(fig1)

    # 2. Residuals
    residuals = plot_true - plot_pred
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.scatter(plot_pred, residuals, alpha=0.5, color=CHART_PALETTE[1])
    ax2.axhline(0, color=BRAND["muted"], linestyle="--")
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Residuals")
    ax2.set_title("Residual Plot (Independent Holdout)")
    chart2 = _to_b64(fig2)
    
    return chart1, chart2


# ==========================================
# MAIN FUNCTION
# ==========================================
def train_and_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor: Any,
    task_type: str,
    target_is_categorical: bool | None = None,
    target_name: str | None = None,
    cancel_check=None,
    progress_callback=None,
    feature_selection_config: dict[str, Any] | None = None,
    model_selection: list[str] | None = None,
    preprocessing_config: dict[str, Any] | None = None,
    cv_folds: int | None = None,
    cv_scoring: str | None = None,
    tuning_enabled: bool | None = None,
    tuning_trials: int | None = None,
    feature_selection_shadow_request: dict[str, Any] | None = None,
    auto_policy_feature_selection: bool = False,
    split_strategy: str | None = None,
    group_column: str | None = None,
    time_column: str | None = None,
    split_values: Any = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    _raise_if_cancelled(cancel_check)
    # ML-21: optional per-run seed; settings.RANDOM_STATE is the
    # default.  It drives the holdout/CV splits, candidate estimator
    # seeds, tuning sampler, and permutation importance, and is
    # recorded in training_controls/evaluation provenance below.
    # (Feature-selection internals keep their own recorded seed.)
    effective_seed, seed_source = _resolve_random_state(random_state)
    feature_selection_config = selector_config_dict(feature_selection_config)
    preprocessing_config = normalize_preprocessing_config(preprocessing_config)
    if not (
        isinstance(X.index, pd.RangeIndex)
        and X.index.start == 0
        and X.index.step == 1
        and X.index.stop == len(X)
    ):
        X = X.reset_index(drop=True)
    if not (
        isinstance(y.index, pd.RangeIndex)
        and y.index.start == 0
        and y.index.step == 1
        and y.index.stop == len(y)
    ):
        y = y.reset_index(drop=True)
    feature_memory = estimate_dataframe_memory(X)
    memory_summary = {
        "feature_frame": feature_memory,
        "dataset_warning_threshold_mb": int(settings.DATASET_MEMORY_WARNING_MB),
        "feature_frame_warning": (
            feature_memory["bytes"]
            > settings.DATASET_MEMORY_WARNING_MB * 1024 * 1024
        ),
        "dense_conversion_limit_mb": int(settings.MAX_DENSE_CONVERSION_MB),
        "prediction_batch_size": int(settings.PREDICTION_BATCH_SIZE),
    }
    if task_type is None:
        task_type = "auto"
    strategy, split_column = normalize_split_options(
        split_strategy, group_column, time_column
    )
    split_metadata: dict[str, Any] | None = None
    split_series = None
    if strategy != "random":
        if task_type == "auto":
            raise ValueError(
                "split_strategy 'group'/'time' requires an explicit task_type "
                "so the task-inference probe cannot leak across the split."
            )
        if split_values is None:
            raise ValueError(
                f"split_strategy '{strategy}' requires split_values for "
                f"column '{split_column}'."
            )
        if (
            feature_selection_config is not None
            and feature_selection_config.get("method") == "sfs"
        ):
            raise ValueError(
                "SFS inner cross-validation does not support group/time "
                "splitting; choose another selector or split_strategy 'random' "
                "instead of leaking across the split."
            )
        split_series = pd.Series(list(split_values), name=split_column)
        if len(split_series) != len(X):
            raise ValueError("split_values must align with the training rows.")
        validate_split_column(
            pd.DataFrame({split_column: split_series}),
            strategy=strategy,
            split_column=split_column,
            target_column=target_name,
        )
    split_method = (
        "training_inference_probe_holdout" if task_type == "auto" else "holdout"
    )
    if strategy != "random":
        infer_task_type(y, explicit_task_type=task_type)
        train_idx, test_idx, split_metadata = _strategy_holdout_indices(
            pd.DataFrame({split_column: split_series}),
            y,
            strategy=strategy,
            split_column=split_column,
            task_type=task_type,
            test_size=float(settings.TEST_SIZE),
            random_state=effective_seed,
        )
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        split_method = split_metadata["method"]
    elif task_type == "auto":
        X_train, X_test, y_train, y_test, task_type = (
            _split_data_after_training_inference(
                X,
                y,
                target_is_categorical=target_is_categorical,
                target_name=target_name,
                random_state=effective_seed,
            )
        )
    else:
        # Reuse the central validator so invalid explicit values produce the
        # same actionable error as all other inference entry points.
        infer_task_type(y, explicit_task_type=task_type)
        # Freeze the independent holdout before candidate selection or tuning.
        X_train, X_test, y_train, y_test = _split_data(X, y, task_type, random_state=effective_seed)

    if task_type == "regression" and not pd.api.types.is_numeric_dtype(y.dtype):
        raise ValueError(
            "Regression requires a numeric target. Convert the selected target "
            "to numeric measurements or choose classification."
        )

    # P0 policy resolution is read-only and receives only the outer training
    # partition. Its output is a separate shadow record and never enters the
    # training Pipeline or feature-selection configuration. The caller may
    # attach a precomputed dataset fingerprint record under
    # ``dataset_fingerprint``; it is carried into the shadow record verbatim
    # and is not a resolver input.
    feature_selection_shadow = None
    if feature_selection_shadow_request is not None:
        shadow_started = time.perf_counter()
        shadow_request = dict(feature_selection_shadow_request)
        supplied_fingerprint = shadow_request.pop("dataset_fingerprint", None)
        dataset_fingerprint = (
            dict(supplied_fingerprint)
            if isinstance(supplied_fingerprint, dict)
            else {
                "status": "unavailable",
                "algorithm": "sha256:melyron-dataframe-v1",
                "sha256": None,
                "reason": "not_supplied_by_caller",
            }
        )
        try:
            resolved_shadow = resolve_feature_selection(
                shadow_request,
                X_train_raw=X_train,
                y_train=y_train,
                task_type=task_type,
                settings=settings,
                preprocessing_config=preprocessing_config,
            )
            feature_selection_shadow = {
                **resolved_shadow.to_dict(),
                "status": "resolved",
                "dataset_fingerprint": dataset_fingerprint,
                "resolver_execution_seconds": round(
                    time.perf_counter() - shadow_started, 6
                ),
            }
        except Exception as exc:
            # Shadow telemetry is strictly non-blocking for existing training.
            logger.warning(
                "Feature Selection shadow resolution unavailable (error_type=%s)",
                type(exc).__name__,
            )
            feature_selection_shadow = {
                "config": None,
                "source": SHADOW_POLICY_SOURCE,
                "policy_rule_id": None,
                "policy_inputs": {},
                "policy_version": POLICY_VERSION,
                "applied": False,
                "fallback_plan": [],
                "decision_reason": "Policy resolution failed without affecting training.",
                "status": "unavailable",
                "unavailable_reason": f"resolver_error:{type(exc).__name__}",
                "dataset_fingerprint": dataset_fingerprint,
                "resolver_execution_seconds": round(
                    time.perf_counter() - shadow_started, 6
                ),
            }

    target_encoder = None
    if task_type == "classification" and is_categorical_target_schema(y):
        # Learn the output-label mapping from training rows only. The final
        # stratified split ensures every class is represented in training.
        target_encoder = LabelEncoder()
        try:
            target_encoder.fit(y_train)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Categorical target labels must use one consistent scalar type. "
                "Clean the target values or select another target column."
            ) from exc
        y_train = pd.Series(
            target_encoder.transform(y_train), index=y_train.index, name=y.name
        )
        y_test = pd.Series(
            target_encoder.transform(y_test), index=y_test.index, name=y.name
        )
        y = pd.Series(target_encoder.transform(y), index=y.index, name=y.name)
    primary_metric = _validated_cv_scoring(task_type, cv_scoring, y_train)
    selection_metric_disclosure = _selection_metric_disclosure(
        task_type, cv_scoring, primary_metric, y_train
    )
    if tuning_enabled is False and tuning_trials is not None:
        raise ValueError("tuning_trials cannot be set when tuning_enabled is false.")
    effective_trials = int(tuning_trials or 10)
    if not 1 <= effective_trials <= 10:
        raise ValueError("tuning_trials must be between 1 and 10.")
    cv_groups = None
    if strategy == "group":
        cv_groups = split_series.iloc[train_idx].reset_index(drop=True)
        splitter = _strategy_cv_splitter(
            strategy=strategy,
            n_train=len(X_train),
            n_groups=int(cv_groups.nunique()),
            requested_folds=cv_folds,
            task_type=task_type,
            random_state=effective_seed,
        )
        if task_type == "classification":
            from app.core.split_strategy import validate_group_cv_folds

            validate_group_cv_folds(y_train, cv_groups, splitter)
    elif strategy == "time":
        # TimeSeriesSplit assumes chronological row order.
        time_order = np.argsort(
            pd.to_datetime(split_series.iloc[train_idx], errors="coerce", utc=True)
            .astype("int64").to_numpy()
            if not pd.api.types.is_numeric_dtype(split_series)
            else split_series.iloc[train_idx].to_numpy(dtype=float),
            kind="stable",
        )
        X_train = X_train.iloc[time_order].reset_index(drop=True)
        y_train = y_train.iloc[time_order].reset_index(drop=True)
        splitter = _strategy_cv_splitter(
            strategy=strategy,
            n_train=len(X_train),
            n_groups=None,
            requested_folds=cv_folds,
        )
    else:
        # ML-M1: identical-feature rows retained in training must not
        # straddle CV folds either; group CV by feature tuple when
        # duplicates exist, ordinary CV otherwise.
        duplicate_groups = _feature_group_ids(X_train)
        if duplicate_groups is not None:
            cv_groups = pd.Series(duplicate_groups)
            n_groups = int(cv_groups.nunique())
            if task_type == "classification":
                smallest_class = int(y_train.value_counts(dropna=False).min())
                folds = int(min(
                    cv_folds or 5, n_groups, smallest_class,
                ))
                splitter = (
                    StratifiedGroupKFold(
                        n_splits=folds, shuffle=True,
                        random_state=effective_seed,
                    )
                    if folds >= 2 else None
                )
            else:
                folds = int(min(cv_folds or 5, n_groups, len(y_train) // 2))
                splitter = GroupKFold(n_splits=folds) if folds >= 2 else None
        else:
            splitter = _cv_configuration(y_train, task_type, requested_folds=cv_folds, random_state=effective_seed)
    if splitter is None:
        raise ValueError(
            "The independent holdout was created, but the remaining training "
            "partition is too small for reliable cross-validation. Add more "
            "training data or adjust TEST_SIZE."
        )

    n_classes = int(y_train.nunique()) if task_type == "classification" else 2
    candidate_kwargs = {
        "n_samples": len(X_train),
        "n_classes": n_classes,
        "n_cv_folds": int(splitter.n_splits),
        "n_features": int(X_train.shape[1]),
    }
    if model_selection is not None:
        candidate_kwargs["requested_models"] = model_selection
    candidates = get_candidate_models(task_type, **candidate_kwargs)
    # ML-21: candidate factories resolve the deployment seed; a
    # per-run seed overrides it on every estimator that accepts one.
    for _name, _model in candidates:
        try:
            if "random_state" in _model.get_params():
                _model.set_params(random_state=effective_seed)
        except Exception:
            logger.warning(
                "Candidate %s does not accept a random_state seed", _name
            )
    preprocessing_config = validate_preprocessing_compatibility(
        preprocessing_config,
        candidates,
    )
    candidates, imbalance_operation = _apply_training_class_weights(
        candidates, y_train, task_type
    )
    sfs_cache: dict[str, Any] = {}
    sfs_run_cost: dict[str, int | str] | None = None
    if feature_selection_config is not None and feature_selection_config.get("method") == "sfs":
        if int(feature_selection_config["top_k"]) > int(X_train.shape[1]):
            raise FeatureSelectionError(
                f"SFS top_k={feature_selection_config['top_k']} exceeds the "
                f"{X_train.shape[1]} available source features."
            )
        sfs_run_cost = sfs_cost_estimate(
            n_features=int(X_train.shape[1]),
            top_k=int(feature_selection_config["top_k"]),
            direction=str(feature_selection_config.get("direction", "forward")),
            inner_folds=int(splitter.n_splits),
            outer_folds=int(splitter.n_splits),
        )
        worst_case_fits = int(sfs_run_cost["max_run_estimator_fits_with_retries"])
        if worst_case_fits > SFS_MAX_ESTIMATOR_FITS:
            raise FeatureSelectionError(
                "SFS request exceeds the training-run estimator-fit budget before "
                f"model comparison starts: estimated {sfs_run_cost['estimated_run_estimator_fits']} "
                f"fits across {splitter.n_splits} outer folds and the final training fit, "
                f"with up to {worst_case_fits} including one retry per fit; the limit is "
                f"{SFS_MAX_ESTIMATOR_FITS}. Reduce top_k or source features, or use "
                "backward direction with a top_k closer to the available count."
            )
    results, failures = [], []
    best_score, best_comparison_score = -np.inf, -np.inf
    selected_model, best_name = None, ""
    best_fold_selection: list[dict[str, Any]] = []
    baseline_fallback = False

    # ML-16: dummy baseline (majority class / mean) as the first,
    # non-selectable reference row on the same CV folds.  A baseline
    # failure is recorded but never blocks real candidates.
    baseline_row: dict[str, Any] | None = None
    baseline_metrics: dict[str, float] | None = None
    try:
        baseline_row, baseline_metrics = _dummy_baseline_row(
            X_train, y_train, task_type, splitter,
            groups=cv_groups, cancel_check=cancel_check,
        )
        results.append(baseline_row)
        _report_progress(
            progress_callback,
            "model_evaluated",
            {"model": baseline_row["model"], "metrics": baseline_metrics},
        )
    except TrainingCancelled:
        raise
    except Exception as exc:
        failures.append({
            "model": BASELINE_MODEL_NAMES[task_type],
            "error": _safe_candidate_error(exc),
        })

    # Candidate comparison uses only CV folds within the training partition.
    for name, model in candidates:
        _raise_if_cancelled(cancel_check)
        try:
            cv_options = {"projected_rows": len(X), "return_details": True, "random_state": effective_seed}
            if cancel_check is not None:
                cv_options["cancel_check"] = cancel_check
            if feature_selection_config is not None:
                cv_options.update({
                    "feature_selection_config": feature_selection_config,
                    "return_feature_selection": True,
                })
                if feature_selection_config.get("method") == "sfs":
                    cv_options.update({
                        "cv_folds": int(splitter.n_splits),
                        "cv_scoring": primary_metric,
                        "sfs_cache": sfs_cache,
                    })
                if auto_policy_feature_selection:
                    cv_options["auto_policy_feature_selection"] = True
            if cv_groups is not None:
                cv_options["groups"] = cv_groups
            cv_result = _cross_validation_metrics(
                preprocessor,
                model,
                X_train,
                y_train,
                task_type,
                splitter,
                **cv_options,
            )
            if feature_selection_config is not None:
                metrics, fold_selection, cv_details = cv_result
            else:
                metrics, cv_details = cv_result
                fold_selection = []
            results.append({
                "model": name, **metrics,
                "is_baseline": False, "selectable": True,
                **cv_details,
            })
            _report_progress(
                progress_callback,
                "model_evaluated",
                {"model": str(name), "metrics": metrics},
            )
            score = metrics.get(primary_metric, -np.inf)
            comparison_score = _selection_score(metrics, primary_metric)
            if np.isfinite(score) and comparison_score > best_comparison_score:
                best_score, best_comparison_score = float(score), comparison_score
                selected_model, best_name = model, name
                best_fold_selection = fold_selection
        except TrainingCancelled:
            raise
        except FeatureSelectionError:
            raise
        except Exception as exc:
            failures.append({"model": name, "error": _safe_candidate_error(exc)})

    if selected_model is None:
        memory_errors = [
            item for item in failures
            if "dense matrix" in item.get("error", "").lower()
            or "dense input" in item.get("error", "").lower()
        ]
        if memory_errors:
            details = "; ".join(
                f"{item['model']}: {item['error']}" for item in memory_errors[:3]
            )
            raise RuntimeError(
                "No candidate could be trained safely within the configured dense-conversion "
                f"memory limit. {details}"
            )
        if baseline_row is None or baseline_metrics is None:
            raise RuntimeError(
                "All candidate models failed training-only cross-validation; no model was selected. "
                + "; ".join(f"{item['model']}: {item['error']}" for item in failures[:3])
            )
        # ML-16: every real candidate failed, so the dummy baseline
        # becomes the delivered model — explicitly, never silently.
        # Dense/memory failures above still raise: a dummy would mask
        # the actionable limit instead of surfacing it.
        baseline_fallback = True
        selected_model = (
            DummyClassifier(strategy="most_frequent")
            if task_type == "classification"
            else DummyRegressor(strategy="mean")
        )
        best_name = baseline_row["model"]
        best_score = float(baseline_metrics.get(primary_metric, 0.0))
        best_comparison_score = _selection_score(baseline_metrics, primary_metric)
        selection_metric_disclosure = {
            **selection_metric_disclosure,
            "baseline_fallback": True,
            "note": (
                selection_metric_disclosure.get("note", "")
                + " Every candidate model failed cross-validation, so the "
                "dummy baseline was delivered instead of a trained model; "
                "see the recorded candidate failures."
            ).strip(),
        }
        # The selector may be what failed; the dummy needs no features.
        feature_selection_config = None
        logger.warning(
            "All candidates failed CV; delivering dummy baseline fallback"
        )

    # Tune only on the training partition; the holdout remains inaccessible.
    tuning_params = {}
    should_tune = not baseline_fallback and tuning_enabled is not False and (
        tuning_enabled is True or tuning_trials is not None or len(X_train) > 50
    )
    if should_tune:
        _raise_if_cancelled(cancel_check)
        logger.info("Tuning %s with training-only cross-validation", best_name)
        selected_model_before_tuning = selected_model
        selected_model, tuning_params = _tune_with_optuna(
            preprocessor,
            selected_model,
            X_train,
            y_train,
            task_type,
            primary_metric,
            projected_rows=len(X),
            cancel_check=cancel_check,
            feature_selection_config=feature_selection_config,
            requested_folds=cv_folds,
            n_trials=effective_trials,
            sfs_cache=sfs_cache if feature_selection_config is not None and feature_selection_config.get("method") == "sfs" else None,
            auto_policy_feature_selection=auto_policy_feature_selection,
            splitter=splitter,  # M2: duplicate-group splitter must reach Optuna too
            groups=cv_groups,
            random_state=effective_seed,
        )
        if tuning_params:
            try:
                cv_options = {"projected_rows": len(X), "return_details": True, "random_state": effective_seed}
                if cancel_check is not None:
                    cv_options["cancel_check"] = cancel_check
                if feature_selection_config is not None:
                    cv_options.update({
                        "feature_selection_config": feature_selection_config,
                        "return_feature_selection": True,
                    })
                    if feature_selection_config.get("method") == "sfs":
                        cv_options.update({
                            "cv_folds": int(splitter.n_splits),
                            "cv_scoring": primary_metric,
                            "sfs_cache": sfs_cache,
                        })
                    if auto_policy_feature_selection:
                        cv_options["auto_policy_feature_selection"] = True
                if cv_groups is not None:
                    cv_options["groups"] = cv_groups
                tuned_cv_result = _cross_validation_metrics(
                    preprocessor,
                    selected_model,
                    X_train,
                    y_train,
                    task_type,
                    splitter,
                    **cv_options,
                )
            except TrainingCancelled:
                raise
            except FeatureSelectionError:
                raise
            except Exception:
                logger.exception(
                    "Tuned model failed its final training-only CV comparison; "
                    "keeping the previously selected model"
                )
                selected_model = selected_model_before_tuning
                tuning_params = {}
            else:
                if feature_selection_config is not None:
                    tuned_cv_metrics, tuned_fold_selection, tuned_cv_details = tuned_cv_result
                else:
                    tuned_cv_metrics, tuned_cv_details = tuned_cv_result
                    tuned_fold_selection = best_fold_selection
                # CR7: keep the tuned model only if it actually beats the
                # untuned CV score it replaced.
                if _selection_score(tuned_cv_metrics, primary_metric) <= best_comparison_score:
                    selected_model = selected_model_before_tuning
                    tuning_params = {}
                else:
                    best_fold_selection = tuned_fold_selection
                    best_score = float(tuned_cv_metrics[primary_metric])
                    best_comparison_score = _selection_score(tuned_cv_metrics, primary_metric)
                    for result in results:
                        if result["model"] == best_name and not result.get("is_baseline"):
                            result.update(tuned_cv_metrics)
                            result.update(tuned_cv_details)
                            break

    # Evaluate exactly one training-fitted pipeline on the untouched holdout.
    _raise_if_cancelled(cancel_check)
    evaluation_pipeline = _pipeline(
        preprocessor,
        selected_model,
        projected_rows=len(X),
        feature_selection_config=feature_selection_config,
        task_type=task_type,
        cv_folds=int(splitter.n_splits),
        cv_scoring=primary_metric,
        sfs_cache=sfs_cache if sfs_run_cost is not None else None,
        cancel_check=cancel_check,
        auto_policy_feature_selection=auto_policy_feature_selection,
        random_state=effective_seed,
    )
    evaluation_pipeline.fit(X_train, y_train)
    try:
        holdout_predictions = evaluation_pipeline.predict(X_test)
    except AutoPolicySelectorFailure as exc:
        # Holdout values may be evaluated but cannot influence which method is
        # selected or whether the policy advances to a fallback.
        exc.fallback_eligible = False
        raise
    holdout_probabilities = None
    holdout_classes = None
    if task_type == "classification" and hasattr(evaluation_pipeline, "predict_proba"):
        try:
            holdout_probabilities = evaluation_pipeline.predict_proba(X_test)
            holdout_classes = getattr(evaluation_pipeline, "classes_", None)
        except Exception:
            holdout_probabilities = None
            holdout_classes = None
    final_test_metrics = _calculate_metrics(
        y_test, holdout_predictions, task_type,
        probabilities=holdout_probabilities, classes=holdout_classes,
        labels=_label_universe(y_train) if task_type == "classification" else None,
    )
    # ML-9: this summary describes the evaluation pipeline (training
    # partition only).  The delivered production pipeline is refit on
    # all rows below and can select different features, so the headline
    # summary is recomputed from it after the refit; this one is kept,
    # separately labelled, as evaluation_summary.
    evaluation_feature_selection = (
        _feature_selection_summary(
            evaluation_pipeline,
            fit_rows=len(X_train),
            include_scores=True,
        )
        if feature_selection_config is not None
        else {"enabled": False}
    )
    feature_selection = evaluation_feature_selection
    if feature_selection_config is not None:
        feature_selection["cross_validation_folds"] = best_fold_selection
        feature_selection["cross_validation_fit_rows"] = int(len(X_train))
        fold_records = [
            fold["convergence"] for fold in best_fold_selection
            if fold.get("convergence") is not None
        ]
        feature_selection["cross_validation_convergence"] = None if not fold_records else {
            "scope": "recorded_cross_validation_folds_of_the_selected_model",
            "recorded_folds": len(fold_records),
            "total_attempts": sum(record["attempts"] for record in fold_records),
            "total_retries": sum(record["attempts"] - 1 for record in fold_records),
            "folds_with_convergence_warning": sum(
                1 for record in fold_records if record["convergence_warning"]
            ),
            "max_iteration_budget": max(
                record["max_iteration_budget"] for record in fold_records
            ),
            "retry_policy_cap": L1_MAX_CONVERGENCE_ITERATIONS,
        }
        if sfs_run_cost is not None:
            feature_selection["sfs_run_telemetry"] = _sfs_run_telemetry(
                sfs_cache, sfs_run_cost
            )
            fold_sfs = [
                fold["sfs_telemetry"]
                for fold in best_fold_selection
                if fold.get("sfs_telemetry") is not None
            ]
            feature_selection["cross_validation_sfs"] = {
                "fit_scope": "recorded_cross_validation_folds_of_the_selected_model",
                "recorded_folds": len(fold_sfs),
                "cache_reused_folds": sum(
                    1 for record in fold_sfs if record.get("cache_reused")
                ),
                "actual_estimator_fits_in_selected_model_records": sum(
                    int(record["estimator_fits"]) for record in fold_sfs
                ),
            }

    # Charts and permutation importance describe the same independent holdout.
    extra_charts = {}
    if task_type == "classification":
        extra_charts["confusion_matrix"] = _plot_confusion_matrix(
            y_test,
            holdout_predictions,
        )
    else:
        pva_chart, residual_chart = _plot_regression_eval(
            y_test,
            holdout_predictions,
            random_state=effective_seed,
        )
        extra_charts["predicted_vs_actual"] = pva_chart
        extra_charts["residuals"] = residual_chart

    # The evaluation pipeline is still fitted on training rows here.
    feature_importances, feature_importance_std, importance_chart = {}, {}, ""
    importance_budget_note = None
    try:
        importance_X = X_test
        importance_y = y_test
        # M7: bound rows x columns x repeats scored predictions.
        _importance_columns = max(1, int(importance_X.shape[1]))
        _importance_repeats = 5
        _max_importance_rows = min(
            MAX_PERMUTATION_IMPORTANCE_ROWS,
            MAX_PERMUTATION_IMPORTANCE_CELLS
            // (_importance_columns * _importance_repeats),
        )
        if _max_importance_rows < 20:
            _importance_repeats = 1
            _max_importance_rows = (
                MAX_PERMUTATION_IMPORTANCE_CELLS // _importance_columns
            )
        if _max_importance_rows < 20:
            importance_budget_note = (
                f"skipped: {_importance_columns} columns exceed the "
                "permutation-importance cell budget"
            )
            raise ValueError(importance_budget_note)
        if len(importance_X) > _max_importance_rows:
            sampled_index = importance_X.sample(
                n=int(_max_importance_rows),
                random_state=effective_seed,
            ).index
            importance_X = importance_X.loc[sampled_index]
            importance_y = importance_y.loc[sampled_index]
        importance_result = permutation_importance(
            evaluation_pipeline,
            importance_X,
            importance_y,
            n_repeats=_importance_repeats,
            random_state=effective_seed,
            n_jobs=1,
        )
        # ML-17: persist the repeat-to-repeat std beside the mean;
        # a mean without spread overstates ranking stability.
        importance_pairs = {
            str(name): (float(mean), float(std))
            for name, mean, std in zip(
                X_test.columns,
                importance_result.importances_mean,
                getattr(
                    importance_result,
                    "importances_std",
                    [0.0] * len(importance_result.importances_mean),
                ),
                strict=False,
            )
        }
        top_importances = sorted(
            importance_pairs.items(), key=lambda item: item[1][0], reverse=True
        )[:15]
        feature_importances = {name: pair[0] for name, pair in top_importances}
        feature_importance_std = {name: pair[1] for name, pair in top_importances}
        importance_chart = _importance_chart(
            feature_importances, feature_importance_std
        )
    except Exception:
        logger.exception("Holdout permutation importance could not be calculated")

    # ML-16/ML-17: rows also carry baseline flags and fold details;
    # metric_names stays the numeric metric columns only.
    _known_metrics = (
        ["Accuracy", "F1_Weighted", "F1_Macro", "Balanced_Accuracy"]
        if task_type == "classification"
        else ["R2", "RMSE", "MAE"]
    )
    metric_names = [
        name for name in _known_metrics
        if any(name in row for row in results)
    ]
    comparison_chart = _comparison_chart(results, primary_metric)

    # CR10: one documented production policy for every run. Only after all
    # independent evaluation work is complete, refit a fresh production
    # pipeline (preprocessing + selector + model) on every available row.
    # The holdout metrics estimate the *procedure*; the delivered model is
    # refit on all rows, with or without feature selection. If the refit
    # unexpectedly fails, the evaluated training-only pipeline is delivered
    # and the fallback is recorded.
    _raise_if_cancelled(cancel_check)
    production_fit: dict[str, Any] = {
        "policy": "refit_on_all_rows_after_evaluation",
        "fit_rows": int(len(X)),
        "evaluation_estimates_procedure": True,
        "fallback_to_evaluation_pipeline": False,
    }
    try:
        production_pipeline = _fit_full_pipeline(
            preprocessor, selected_model, X, y, projected_rows=len(X),
            feature_selection_config=feature_selection_config,
            task_type=task_type,
            cv_folds=int(splitter.n_splits),
            cv_scoring=primary_metric,
            sfs_cache=sfs_cache if sfs_run_cost is not None else None,
            cancel_check=cancel_check,
            auto_policy_feature_selection=auto_policy_feature_selection,
            random_state=effective_seed,
        )
    except TrainingCancelled:
        raise
    except Exception as exc:
        logger.warning(
            "Production refit on all rows failed; delivering the evaluated "
            "training-only pipeline (error_type=%s)", type(exc).__name__,
        )
        production_pipeline = evaluation_pipeline
        production_fit.update({
            "fit_rows": int(len(X_train)),
            "fallback_to_evaluation_pipeline": True,
            "fallback_error_type": type(exc).__name__,
        })
    if feature_selection_config is not None:
        production_summary = _feature_selection_summary(
            production_pipeline,
            fit_rows=int(production_fit["fit_rows"]),
            include_scores=True,
            fit_partition=(
                "training_partition_excluding_holdout"
                if production_fit["fallback_to_evaluation_pipeline"]
                else "all_rows_after_evaluation"
            ),
        )
        cv_records = {
            key: evaluation_feature_selection.pop(key)
            for key in list(evaluation_feature_selection)
            if key.startswith("cross_validation_")
            or key == "sfs_run_telemetry"
        }
        evaluation_feature_selection["summary_scope"] = "evaluation_pipeline"
        feature_selection = {
            **production_summary,
            "summary_scope": "production_refit",
            "evaluation_summary": evaluation_feature_selection,
            **cv_records,
        }
    fitted_selector = production_pipeline.named_steps.get("feature_selection")
    if fitted_selector is not None and fitted_selector.method == "sfs":
        fitted_preprocessing = list(
            getattr(fitted_selector.final_preprocessor_, "operations_", [])
        )
        fitted_preprocessing.append({
            "type": "sfs_internal_scaling",
            "method": "MaxAbsScaler",
            "fit_partition": (
                "training_partition_excluding_holdout"
                if production_fit["fallback_to_evaluation_pipeline"]
                else "all_rows_after_evaluation"
            ),
            "sparse_output_preserved": True,
        })
    else:
        fitted_preprocessing = list(
            getattr(production_pipeline.named_steps["prep"], "operations_", [])
        )
    memory_summary["encoded_matrix_format"] = next(
        (
            operation.get("format")
            for operation in fitted_preprocessing
            if operation.get("type") == "encoded_matrix_format"
        ),
        "unknown",
    )
    memory_summary["dense_only_estimator"] = not model_supports_sparse_input(
        selected_model
    )
    memory_summary["permutation_importance_rows"] = int(len(importance_X))
    if importance_budget_note:
        memory_summary["permutation_importance"] = importance_budget_note
    if feature_selection_config is not None:
        fitted_preprocessing.append({
            "type": "feature_selection",
            "method": feature_selection["method"],
            "configuration": feature_selection["configuration"],
            "input_features": feature_selection["input_features"],
            "retained_features": feature_selection["retained_features"],
            "fit_rows": feature_selection["fit_rows"],
            "fit_partition": feature_selection["fit_partition"],
            **({
                "selection_order": feature_selection["selection_order"],
                "sfs_telemetry": feature_selection["sfs_telemetry"],
            } if feature_selection.get("method") == "sfs" else {}),
        })
    if imbalance_operation is not None:
        fitted_preprocessing.append(imbalance_operation)
    evaluation = {
        "available": True,
        "method": (
            split_metadata["method"]
            if split_metadata is not None
            else "stratified_holdout" if task_type == "classification" else "random_holdout"
        ),
        "split_method": split_method,
        "test_size": float(settings.TEST_SIZE),
        "test_rows": int(len(X_test)),
        "test_fraction": float(len(X_test) / len(X)),
        "random_state": int(effective_seed),
        "random_state_source": seed_source,
        "baseline_fallback": bool(baseline_fallback),
        "metrics": final_test_metrics,
    }
    if split_metadata is not None:
        evaluation.update(
            {k: v for k, v in split_metadata.items() if k != "method"}
        )
    evaluation["production_fit"] = production_fit
    evaluation["selection_metric_disclosure"] = selection_metric_disclosure
    if task_type == "classification":
        evaluation["probability_metrics"] = _probability_metric_notes(
            y_test, holdout_probabilities, holdout_classes,
            target_encoder=target_encoder,
        )
    if task_type == "classification":
        per_class = _per_class_evaluation(y_test, holdout_predictions, labels=_label_universe(y_train))
        if per_class is not None:
            evaluation.update(per_class)

    # The run-local memo only contains fitted selection metadata and is not
    # needed by inference. Keep it out of the persisted model artifact.
    if sfs_run_cost is not None and fitted_selector is not None:
        fitted_selector.sfs_cache = None

    result = {
        "task_type": task_type,
        "training_controls": {
            "model_selection": list(model_selection) if model_selection is not None else None,
            "cv_folds": int(getattr(splitter, "n_splits", cv_folds or 0)),
            "cv_scoring": primary_metric,
            "tuning_enabled": bool(should_tune),
            "tuning_trials": effective_trials if should_tune else None,
            "split_strategy": strategy,
            "group_column": group_column if strategy == "group" else None,
            "time_column": time_column if strategy == "time" else None,
            # ML-21 provenance: effective seed + where it came from.
            "random_state": int(effective_seed),
            "random_state_source": seed_source,
        },
        "preprocessing_config": preprocessing_config,
        "target_encoder": target_encoder,
        "preprocessing_operations": fitted_preprocessing,
        "feature_selection": feature_selection,
        "results": results,
        "best_model": production_pipeline,
        "best_model_name": best_name,
        "best_score": float(best_score),
        "metric": primary_metric,
        "selection_metric": primary_metric,
        "selection_metric_disclosure": selection_metric_disclosure,
        "cv_selection_score": float(best_score),
        "metric_names": metric_names,
        "evaluation": evaluation,
        "final_test_metrics": final_test_metrics,
        "comparison_chart": comparison_chart,
        "importance_chart": importance_chart,
        "feature_importances": feature_importances,
        "feature_importance_std": feature_importance_std,
        "baseline_fallback": bool(baseline_fallback),
        "random_state": int(effective_seed),
        "random_state_source": seed_source,
        "extra_charts": extra_charts,
        "tuning_params": tuning_params,
        "production_fit": production_fit,
        "failures": failures,
        "memory_summary": memory_summary,
    }
    if feature_selection_shadow is not None:
        # Attach the full original-feature map from the fitted production
        # preprocessor's metadata. This is post-hoc telemetry only: it cannot
        # influence the shadow decision, the pipeline, or any metric.
        fitted_preprocessor = getattr(production_pipeline, "named_steps", {}).get("prep")
        feature_selection_shadow["original_feature_mapping"] = (
            _original_feature_mapping(fitted_preprocessor)
            if fitted_preprocessor is not None
            else {
                "available": False,
                "mapping_method": "fitted_transformer_spans_and_metadata",
                "original_to_transformed": [],
                "transformed_to_original": [],
                "dropped_features": [],
                "uncertainties": ["fitted_preprocessor_unavailable"],
            }
        )
        result["feature_selection_shadow"] = feature_selection_shadow
    return result


def _importance_chart(
    importances: dict[str, float],
    importance_std: dict[str, float] | None = None,
) -> str:
    top_items = list(importances.items())[:10]
    names = [str(i[0]) for i in top_items][::-1]
    values = [float(i[1]) for i in top_items][::-1]
    # ML-17: repeat-to-repeat spread as error bars, not just the mean.
    errors = (
        [float((importance_std or {}).get(name, 0.0)) for name in names]
        if importance_std
        else None
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(names, values, color=CHART_PALETTE[1], xerr=errors)
    ax.set_xlabel("Mean decrease in model score (± std across repeats)")
    ax.set_title("Permutation Importance (Independent Holdout)")
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.3f}", va="center")
    return _to_b64(fig)


def _comparison_chart(results: list[dict[str, Any]], metric: str) -> str:
    names = [str(r["model"]) for r in results]
    values = [float(r.get(metric, 0.0)) for r in results]
    fig, ax = plt.subplots(figsize=(9, 4))
    # ML-16: the dummy baseline renders muted so it reads as a
    # reference line, not as another candidate.
    colors = [
        BRAND["muted"] if result.get("is_baseline")
        else CHART_PALETTE[index % len(CHART_PALETTE)]
        for index, result in enumerate(results)
    ]
    ax.barh(names, values, color=colors)
    ax.set_xlabel(metric)
    ax.set_title(f"Cross-validation model comparison by {metric}")
    for index, value in enumerate(values):
        ax.text(value, index, f" {value:.3f}", va="center")
    return _to_b64(fig)


# CR35: apply the local chart style without touching global rcParams.
_plot_confusion_matrix = _styled_chart(_plot_confusion_matrix)
_plot_regression_eval = _styled_chart(_plot_regression_eval)
_importance_chart = _styled_chart(_importance_chart)
_comparison_chart = _styled_chart(_comparison_chart)
