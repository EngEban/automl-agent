"""Training-fold feature selectors shared with exploratory feature analysis."""
from __future__ import annotations

import hashlib
import warnings
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import chi2, f_classif, f_regression, mutual_info_classif, mutual_info_regression
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import f1_score, get_scorer, make_scorer, recall_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler


METHODS = {
    "variance_filter",
    "correlation_filter",
    "mutual_information",
    "univariate_test",
    "chi2",
    "extra_trees",
    "l1_model",
    "rfe",
    "sfs",
}
MAX_SCORED_FEATURES = 300
# Bound one SFS training run, including one convergence retry for every fit.
# At the existing 300-source-feature ceiling, a 5-fold forward pass selecting
# one feature uses 300 * 5 * 6 * 2 = 18,000 fits, so the 20,000 cap still permits
# a full high-dimensional first step while stopping larger unbounded searches.
# SFS remains serial; this cap bounds estimator work independently of CPU count.
SFS_MAX_ESTIMATOR_FITS = 20_000
SFS_CLASSIFICATION_C = 1.0
SFS_REGRESSION_ALPHA = 1.0
SFS_DEFAULT_MAX_ITER = 1000
SFS_CONVERGENCE_RETRY_MULTIPLIER = 4
SFS_RETRY_MAX_ITER = SFS_DEFAULT_MAX_ITER * SFS_CONVERGENCE_RETRY_MULTIPLIER
SFS_MAX_CONVERGENCE_ITERATIONS = 20_000
L1_ZERO_COEFFICIENT_TOLERANCE = 1e-8
L1_CONVERGENCE_RETRY_MULTIPLIER = 4
# The internal convergence-retry budget never exceeds the largest max_iter a
# user can configure through FeatureSelectionConfig (le=20000), so a retry can
# only enlarge the initial budget, never outgrow the public contract.
L1_MAX_CONVERGENCE_ITERATIONS = 20000
DEFAULT_L1_CLASSIFICATION_MAX_ITER = 1000
DEFAULT_L1_REGRESSION_MAX_ITER = 5000
DEFAULT_L1_C = 1.0
# Default tuned for the standardized-target / MaxAbs-scaled space this selector
# builds. An empirical sweep across few-feature/strong-signal, high-dimensional/
# sparse-signal, correlated, heavy-noise, and sparse-matrix regimes (n=60..1000)
# showed sklearn's alpha=1.0 drives every coefficient to zero in 30/30 cases and
# alpha=0.1 still fails 1/30, while 0.01 produced a usable selection with full
# target-scale invariance in 30/30 cases. It is not a universal optimum: a fold
# whose strongest feature covariance falls below alpha can still return the
# explicit all-zero error, and the user may lower alpha in that case.
DEFAULT_L1_ALPHA = 0.01

# RFE defaults. step mirrors scikit-learn semantics: a fraction in (0, 1)
# removes int(max(1, step * n_active)) features per cycle, a value >= 1 removes
# that whole number. The 0.1 default keeps the cycle count near 10 for any
# active-feature count, so the default never approaches the cycle cap.
RFE_DEFAULT_STEP = 0.1
# Explicit engineering cap on elimination cycles. With MAX_SCORED_FEATURES=300,
# step=1 and top_k=1 would demand 299 sequential internal fits per selector fit
# (multiplied by CV folds and candidates); 50 cycles bounds each fit() to at most
# 50 internal fits (plus at most 50 convergence retries). Configurations needing
# more cycles must remove more features per cycle or reduce transformed features.
RFE_MAX_ELIMINATION_CYCLES = 50
RFE_CONVERGENCE_RETRY_MULTIPLIER = 4
# Same engineering ceiling as the L1 retry policy: an internal retry budget never
# exceeds the largest max_iter a user can configure through
# FeatureSelectionConfig (le=20000).
RFE_MAX_CONVERGENCE_ITERATIONS = 20000
# Internal estimator settings are fixed on purpose: one reproducible estimator
# per task instead of user-tunable regularization knobs. max_iter=1000 matches
# the LogisticRegression precedent in model_catalog.
DEFAULT_RFE_CLASSIFICATION_MAX_ITER = 1000
DEFAULT_RFE_REGRESSION_MAX_ITER = 1000
RFE_CLASSIFICATION_C = 1.0
RFE_REGRESSION_ALPHA = 1.0
RFE_ZERO_IMPORTANCE_TOLERANCE = 1e-8


def sfs_cost_estimate(
    *,
    n_features: int,
    top_k: int,
    direction: str,
    inner_folds: int,
    outer_folds: int = 0,
) -> dict[str, int | str]:
    """Return the exact one-feature-step SFS fit estimate before convergence retries.

    A single selector fit evaluates all one-feature candidates at each step. The
    trainer reuses each outer-fold selection across model candidates, so a full
    run performs one selector per outer fold plus one selector on the complete
    holdout-excluded training partition.
    """
    feature_count = int(n_features)
    selected_count = int(top_k)
    fold_count = int(inner_folds)
    outer_count = int(outer_folds)
    if feature_count < 1 or not 1 <= selected_count <= feature_count:
        raise ValueError("SFS cost requires top_k between 1 and the available feature count.")
    if direction not in {"forward", "backward"}:
        raise ValueError("SFS direction must be 'forward' or 'backward'.")
    if not 2 <= fold_count <= 5 or outer_count < 0:
        raise ValueError("SFS inner folds must be between 2 and 5 and outer folds cannot be negative.")

    if direction == "forward":
        candidate_sets = selected_count * (2 * feature_count - selected_count + 1) // 2
    else:
        candidate_sets = (
            feature_count * (feature_count + 1) - selected_count * (selected_count + 1)
        ) // 2
    one_selector_fits = candidate_sets * fold_count
    selector_count = outer_count + 1
    run_fits = one_selector_fits * selector_count
    return {
        "direction": direction,
        "input_features": feature_count,
        "top_k": selected_count,
        "selection_steps": selected_count if direction == "forward" else feature_count - selected_count,
        "candidate_feature_sets": candidate_sets,
        "inner_folds": fold_count,
        "outer_folds": outer_count,
        "selector_fits_in_run": selector_count,
        "estimated_estimator_fits": one_selector_fits,
        "max_estimator_fits_with_retries": one_selector_fits * 2,
        "estimated_run_estimator_fits": run_fits,
        "max_run_estimator_fits_with_retries": run_fits * 2,
    }


class FeatureSelectionError(ValueError):
    """A requested selector could not be applied safely to training data."""


def _as_score_array(values: Any) -> np.ndarray:
    scores = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(scores).all():
        finite = scores[np.isfinite(scores)]
        replacement = float(finite.max()) if finite.size else 0.0
        scores = np.nan_to_num(scores, nan=0.0, posinf=replacement, neginf=0.0)
    return scores


def _moments(X: Any) -> tuple[np.ndarray, np.ndarray]:
    """Column means/variances without catastrophic cancellation (CR20).

    ``E[x^2] - mean^2`` returns 0 for x = 1e9 + [0..4] (true variance 2).
    Dense input is centered first; sparse input sums squared deviations
    of stored entries plus the implicit-zero contribution.
    """
    if sparse.issparse(X):
        csc = X.tocsc()
        n_rows = max(1, csc.shape[0])
        means = np.asarray(csc.mean(axis=0)).ravel().astype(float)
        variances = np.zeros(csc.shape[1], dtype=float)
        for column in range(csc.shape[1]):
            start, end = csc.indptr[column], csc.indptr[column + 1]
            stored = np.asarray(csc.data[start:end], dtype=float)
            deviations = stored - means[column]
            implicit_zeros = csc.shape[0] - len(stored)
            variances[column] = (
                float(deviations @ deviations)
                + implicit_zeros * means[column] ** 2
            ) / n_rows
        return means, np.maximum(0.0, variances)
    values = np.asarray(X, dtype=float)
    means = np.mean(values, axis=0)
    centered = values - means
    return means, np.maximum(0.0, np.mean(centered * centered, axis=0))


def _normalized_variance(means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Scale-free dispersion in [0, 1): invariant to feature units (CR19)."""
    denominator = variances + np.square(means)
    return np.divide(
        variances, denominator,
        out=np.zeros_like(variances, dtype=float), where=denominator > 0,
    )


def _correlation_matrix(X, indices, means, variances, n_rows):
    """Absolute Pearson correlation via chunked centered Gram (CR19/CR20)."""
    width = len(indices)
    gram = np.zeros((width, width), dtype=float)
    block = 1000
    for start in range(0, n_rows, block):
        stop = min(n_rows, start + block)
        chunk = X[start:stop][:, indices]
        dense = chunk.toarray() if sparse.issparse(chunk) else np.asarray(chunk, dtype=float)
        centered = dense - means
        gram += centered.T @ centered
    covariance = gram / max(1, n_rows)
    denominator = np.sqrt(np.outer(variances, variances))
    return np.divide(
        np.abs(covariance), denominator,
        out=np.zeros_like(covariance), where=denominator > 0,
    )


def _make_sfs_scorer(scoring: str, scorer_name: str, y: Any):
    """SFS inner-CV scorer with the full training label universe.

    sklearn's f1_macro / balanced_accuracy average only over labels
    present in a validation fold, so a class absent from a grouped
    inner fold was silently omitted -- inflating the score versus
    the trainer's macro metrics, which average over the full label
    universe with absent classes scoring 0 (M4, and image macro
    metrics likewise).  Pin macro F1 / balanced accuracy to that
    universe; other scorers keep their sklearn definition.
    """
    if scoring in {"F1_Macro", "Balanced_Accuracy"}:
        labels = sorted(pd.Series(y).unique().tolist(), key=lambda v: str(v))
        metric = f1_score if scoring == "F1_Macro" else recall_score

        def _macro_over_universe(y_true, y_pred, _metric=metric,
                                 _labels=labels):
            # A wrapper, not make_scorer(metric, labels=...): sklearn's
            # scorer validates the default pos_label=1 against the
            # label list for binary estimators, which rejects string
            # labels even though average="macro" ignores pos_label.
            return _metric(y_true, y_pred, average="macro",
                           labels=_labels, zero_division=0)

        return make_scorer(_macro_over_universe)
    return get_scorer(scorer_name)


class TrainingFeatureSelector(BaseEstimator, TransformerMixin):
    """Select preprocessed numeric dimensions using only the rows passed to fit."""

    def __init__(
        self,
        method: str,
        task_type: str,
        threshold: float | None = None,
        top_k: int | None = None,
        min_features: int = 1,
        n_estimators: int = 50,
        alpha: float | None = None,
        C: float | None = None,
        max_iter: int | None = None,
        step: float | None = None,
        memory_limit_mb: float | None = None,
        direction: str | None = None,
        sfs_preprocessor: Any = None,
        sfs_cv_folds: int = 3,
        sfs_scoring: str | None = None,
        sfs_cache: dict[str, Any] | None = None,
        cancel_check: Any = None,
        random_state: int | None = None,
    ) -> None:
        self.method = method
        self.task_type = task_type
        self.threshold = threshold
        self.top_k = top_k
        self.min_features = min_features
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.C = C
        self.max_iter = max_iter
        self.step = step
        self.memory_limit_mb = memory_limit_mb
        self.direction = direction
        self.sfs_preprocessor = sfs_preprocessor
        self.sfs_cv_folds = sfs_cv_folds
        self.sfs_scoring = sfs_scoring
        self.sfs_cache = sfs_cache
        self.cancel_check = cancel_check
        # Low: per-run seed threaded from the trainer; None keeps the
        # deployment default for standalone/exploratory use.
        self.random_state = random_state

    def _seed(self) -> int:
        if self.random_state is not None:
            return int(self.random_state)
        from app.config.settings import settings

        return int(settings.RANDOM_STATE)

    def fit(self, X, y=None):
        if self.method not in METHODS:
            raise FeatureSelectionError(f"Unsupported feature-selection method '{self.method}'.")
        if self.task_type not in {"classification", "regression"}:
            raise FeatureSelectionError("Feature selection requires a resolved classification or regression task.")
        if X is None or len(getattr(X, "shape", ())) != 2 or X.shape[1] == 0:
            raise FeatureSelectionError("Feature selection received no usable transformed features.")
        if y is None or len(y) != X.shape[0]:
            raise FeatureSelectionError("Feature selection requires one training target per training row.")

        self.n_features_in_ = int(X.shape[1])
        self.n_samples_fit_ = int(X.shape[0])
        if self.min_features < 1:
            raise FeatureSelectionError("min_features must be at least 1.")
        if self.method == "sfs":
            return self._fit_sfs(X, np.asarray(y))
        if self.method in {"mutual_information", "univariate_test", "chi2", "extra_trees", "l1_model", "rfe"} and self.n_features_in_ > MAX_SCORED_FEATURES:
            raise FeatureSelectionError(
                f"This method is limited to {MAX_SCORED_FEATURES} transformed features; "
                f"preprocessing produced {self.n_features_in_}. Reduce source features or category cardinality."
            )
        if self.method == "correlation_filter" and self.n_features_in_ > MAX_SCORED_FEATURES:
            raise FeatureSelectionError(
                f"Correlation filtering is limited to {MAX_SCORED_FEATURES} transformed features; "
                f"preprocessing produced {self.n_features_in_}. Reduce source features or category cardinality."
            )

        if self.method == "chi2":
            self._validate_finite_input(X)
        elif self.method == "l1_model":
            self._validate_finite_l1_input(X)
        elif self.method == "rfe":
            self._validate_finite_rfe_input(X)
        means, variances = _moments(X)
        active = variances > 1e-12
        if not np.any(active):
            raise FeatureSelectionError("All transformed features are constant in this training fold.")
        self.scores_ = np.zeros(self.n_features_in_, dtype=float)
        # CR19: ranking score is scale-free; raw variance would let a
        # large-unit column always beat one-hot/small-unit features. The
        # variance_filter threshold still applies to raw variance.
        self.scores_[active] = _normalized_variance(means, variances)[active]
        self.score_kind_ = "normalized_variance"
        self.excluded_reasons_ = {
            int(index): "Constant or zero-variance in this training partition."
            for index in np.flatnonzero(~active)
        }

        try:
            if self.method == "variance_filter":
                threshold = 0.0 if self.threshold is None else float(self.threshold)
                selected = active & (variances > threshold)
                for index in np.flatnonzero(active & ~selected):
                    self.excluded_reasons_[int(index)] = (
                        f"Training-partition variance did not exceed threshold {threshold:g}."
                    )
            elif self.method == "correlation_filter":
                selected = self._correlation_mask(X, variances, active, y=np.asarray(y))
            elif self.method == "rfe":
                rfe_active_indices = np.flatnonzero(active)
                selected = self._rfe_elimination_mask(
                    X[:, rfe_active_indices], np.asarray(y), rfe_active_indices
                )
            else:
                active_indices = np.flatnonzero(active)
                X_active = X[:, active_indices]
                y_values = np.asarray(y)
                score_indices = active_indices
                if self.method == "mutual_information":
                    selected_scores = self._mutual_information_scores(X_active, y_values)
                elif self.method == "univariate_test":
                    if self.task_type == "classification":
                        selected_scores = f_classif(X_active, y_values)[0]
                    else:
                        selected_scores = f_regression(X_active, y_values.astype(float))[0]
                    selected_scores = _as_score_array(selected_scores)
                elif self.method == "chi2":
                    if self.task_type != "classification":
                        raise FeatureSelectionError(
                            "Chi-square selection supports classification targets only; "
                            f"this training fold resolved to '{self.task_type}'."
                        )
                    raw_scores = self._chi2_scores(X_active, y_values)
                    finite = np.isfinite(raw_scores)
                    if not finite.any():
                        raise FeatureSelectionError(
                            "Chi-square scoring produced no finite feature scores in this training "
                            "fold; every candidate feature received a NaN or infinite score."
                        )
                    if int(finite.sum()) < self.min_features:
                        raise FeatureSelectionError(
                            f"Chi-square produced only {int(finite.sum())} finite feature score(s) in "
                            f"this training fold, below min_features={self.min_features}; features with "
                            "NaN or infinite scores cannot be ranked."
                        )
                    invalid_indices = active_indices[~finite]
                    self.scores_[invalid_indices] = 0.0
                    for index in invalid_indices:
                        self.excluded_reasons_[int(index)] = (
                            "Chi-square score was NaN or infinite in this training fold; "
                            "the feature cannot be ranked and was excluded."
                        )
                    score_indices = active_indices[finite]
                    selected_scores = raw_scores[finite]
                elif self.method == "l1_model":
                    raw_scores = self._l1_coefficient_scores(X_active, y_values)
                    finite = np.isfinite(raw_scores)
                    nonzero = finite & (raw_scores > L1_ZERO_COEFFICIENT_TOLERANCE)
                    if not nonzero.any():
                        if not finite.any():
                            raise FeatureSelectionError(
                                "L1 model selection produced no finite feature coefficients in "
                                "this training fold; every candidate coefficient was NaN or infinite."
                            )
                        raise FeatureSelectionError(
                            "L1 model selection drove every feature coefficient to zero in this "
                            "training fold; no feature can be ranked. Reduce the regularization "
                            "strength (lower alpha or higher C) or choose another method."
                        )
                    if int(nonzero.sum()) < self.min_features:
                        raise FeatureSelectionError(
                            f"L1 model selection retained only {int(nonzero.sum())} feature(s) with a "
                            f"non-zero coefficient in this training fold, below "
                            f"min_features={self.min_features}; reduce the regularization strength "
                            "or relax min_features."
                        )
                    for index in active_indices[finite & ~nonzero]:
                        self.scores_[int(index)] = 0.0
                        self.excluded_reasons_[int(index)] = (
                            f"L1 coefficient was zero within tolerance "
                            f"{L1_ZERO_COEFFICIENT_TOLERANCE:g} in this training fold; the feature "
                            "carries no model weight and cannot be ranked."
                        )
                    for index in active_indices[~finite]:
                        self.scores_[int(index)] = 0.0
                        self.excluded_reasons_[int(index)] = (
                            "L1 coefficient was NaN or infinite in this training fold; the feature "
                            "cannot be ranked and was excluded."
                        )
                    score_indices = active_indices[nonzero]
                    selected_scores = raw_scores[nonzero]
                else:
                    selected_scores = self._extra_trees_scores(X_active, y_values)
                self.scores_[score_indices] = selected_scores
                selected = self._top_k_mask(score_indices, selected_scores)
        except FeatureSelectionError:
            raise
        except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
            raise FeatureSelectionError(
                f"The {self.method} selector could not safely process this training fold: {exc}"
            ) from exc

        selected_indices = np.flatnonzero(selected)
        if self.top_k is not None and self.method in {"variance_filter", "correlation_filter"}:
            order = self._ranked_indices(selected_indices)
            selected_indices = order[: int(self.top_k)]
        if len(selected_indices) < self.min_features:
            raise FeatureSelectionError(
                f"The {self.method} selector retained {len(selected_indices)} features, below "
                f"min_features={self.min_features}. Relax the threshold or increase the available features."
            )
        if not len(selected_indices):
            raise FeatureSelectionError("The selected configuration removed every transformed feature.")

        self.support_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_[selected_indices] = True
        self.selected_indices_ = np.sort(selected_indices)
        self.n_features_selected_ = int(len(selected_indices))
        self.requested_top_k_ = self.top_k
        self.effective_top_k_ = self.n_features_selected_ if self.top_k is not None else None
        for index in np.flatnonzero(~self.support_):
            self.excluded_reasons_.setdefault(
                int(index), f"Ranked below the requested configuration for {self.method}."
            )
        return self

    def _fit_sfs(self, X, y: np.ndarray):
        """Run leak-safe sequential selection on the source columns passed to fit."""
        if self.top_k is None or isinstance(self.top_k, bool):
            raise FeatureSelectionError("sfs requires an integer top_k.")
        try:
            top_k = int(self.top_k)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FeatureSelectionError("sfs requires an integer top_k.") from exc
        if top_k != self.top_k or not 1 <= top_k <= self.n_features_in_:
            raise FeatureSelectionError(
                f"sfs top_k must be between 1 and the {self.n_features_in_} available source features."
            )
        if self.n_features_in_ > MAX_SCORED_FEATURES:
            raise FeatureSelectionError(
                f"SFS is limited to {MAX_SCORED_FEATURES} raw source features; "
                f"received {self.n_features_in_}. Reduce the source feature count."
            )
        if self.min_features != 1:
            raise FeatureSelectionError("sfs accepts top_k and direction only.")
        direction = self.direction or "forward"
        if direction not in {"forward", "backward"}:
            raise FeatureSelectionError("sfs direction must be 'forward' or 'backward'.")
        try:
            inner_folds = int(self.sfs_cv_folds)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FeatureSelectionError("sfs inner CV folds must be between 2 and 5.") from exc
        if inner_folds != self.sfs_cv_folds or not 2 <= inner_folds <= 5:
            raise FeatureSelectionError("sfs inner CV folds must be between 2 and 5.")
        if y.ndim != 1:
            raise FeatureSelectionError(
                "SFS selection supports single-output targets only; "
                "this training fold passed a multi-output target."
            )
        if self.task_type == "classification":
            labels = pd.Series(y)
            if labels.isna().any() or labels.nunique(dropna=False) < 2:
                raise FeatureSelectionError(
                    "SFS classification requires at least two non-missing target classes."
                )
            class_counts = labels.value_counts(dropna=False)
            if int(class_counts.min()) - int(np.ceil(class_counts.min() / inner_folds)) < 2:
                raise FeatureSelectionError(
                    f"SFS inner_cv_folds={inner_folds} leaves fewer than two examples of "
                    "a class in an inner training partition; choose fewer folds or add data."
                )
        else:
            try:
                y = np.asarray(y, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise FeatureSelectionError("SFS regression requires numeric target values.") from exc
            if not np.isfinite(y).all():
                raise FeatureSelectionError("SFS regression received non-finite target values.")
            if float(np.std(y)) <= 0.0:
                raise FeatureSelectionError("SFS requires a non-constant regression target.")
            if self.n_samples_fit_ < inner_folds * 2:
                raise FeatureSelectionError(
                    f"SFS inner_cv_folds={inner_folds} requires at least "
                    f"{inner_folds * 2} training rows."
                )

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        else:
            self.feature_names_in_ = np.asarray(
                [f"x{index}" for index in range(self.n_features_in_)], dtype=object
            )

        random_state = self._seed()
        scoring = self.sfs_scoring or (
            "F1_Weighted" if self.task_type == "classification" else "R2"
        )
        scorer_names = {
            "Accuracy": "accuracy",
            "Balanced_Accuracy": "balanced_accuracy",
            "F1_Weighted": "f1_weighted",
            "F1_Macro": "f1_macro",
            "R2": "r2",
            "RMSE": "neg_root_mean_squared_error",
            "MAE": "neg_mean_absolute_error",
        }
        compatible_scorings = (
            {"Accuracy", "Balanced_Accuracy", "F1_Weighted", "F1_Macro"}
            if self.task_type == "classification"
            else {"R2", "RMSE", "MAE"}
        )
        if scoring not in compatible_scorings:
            raise FeatureSelectionError(
                f"SFS scoring metric '{scoring}' is incompatible with {self.task_type}."
            )
        scorer_name = scorer_names.get(scoring)
        if scorer_name is None:
            raise FeatureSelectionError(f"SFS does not support cv_scoring '{scoring}'.")
        try:
            scorer = _make_sfs_scorer(scoring, scorer_name, y)
        except (KeyError, ValueError) as exc:
            raise FeatureSelectionError(
                f"SFS scoring metric '{scoring}' is unavailable in scikit-learn {sklearn.__version__}."
            ) from exc

        # Budget gate first (upper-bound folds) so an over-budget
        # request is rejected before any split construction.
        _pre_cost = sfs_cost_estimate(
            n_features=self.n_features_in_, top_k=top_k,
            direction=direction, inner_folds=inner_folds,
        )
        if int(_pre_cost["max_estimator_fits_with_retries"]) > SFS_MAX_ESTIMATOR_FITS:
            raise FeatureSelectionError(
                "SFS request exceeds the internal estimator-fit budget before selection starts: "
                f"estimated {_pre_cost['estimated_estimator_fits']} fits and at most "
                f"{_pre_cost['max_estimator_fits_with_retries']} including one retry per fit; "
                f"the limit is {SFS_MAX_ESTIMATOR_FITS}. Reduce top_k or source features, "
                "or choose backward direction with a top_k closer to the available count."
            )

        # M2: identical-feature rows must not straddle inner folds.
        # Groups are derived from the exact rows passed to fit, so
        # every caller (outer CV fold, evaluation, production refit,
        # benchmark) is grouped without extra plumbing.
        duplicate_groups = None
        try:
            _frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
            _ids = pd.util.hash_pandas_object(_frame, index=False).to_numpy()
            if len(np.unique(_ids)) != len(_ids):
                duplicate_groups = _ids
        except (TypeError, ValueError):
            duplicate_groups = None
        if duplicate_groups is not None:
            n_groups = int(len(np.unique(duplicate_groups)))
            if self.task_type == "classification":
                smallest = int(pd.Series(y).value_counts(dropna=False).min())
                folds = int(min(inner_folds, n_groups, smallest))
                if folds < 2:
                    raise FeatureSelectionError(
                        "SFS duplicate-feature groups prevent a "
                        "leakage-safe inner split; deduplicate the "
                        "dataset or add distinct rows per class."
                    )
                splitter = StratifiedGroupKFold(
                    n_splits=folds, shuffle=True, random_state=random_state)
            else:
                folds = int(min(inner_folds, n_groups, len(y) // 2))
                if folds < 2:
                    raise FeatureSelectionError(
                        "SFS duplicate-feature groups prevent a "
                        "leakage-safe inner split; deduplicate the dataset."
                    )
                splitter = GroupKFold(n_splits=folds)
            inner_folds = folds
        else:
            splitter = (
                StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=random_state)
                if self.task_type == "classification"
                else KFold(n_splits=inner_folds, shuffle=True, random_state=random_state)
            )
        try:
            splits = list(splitter.split(X, y, groups=duplicate_groups))
        except (TypeError, ValueError) as exc:
            raise FeatureSelectionError(f"SFS could not build its inner CV splits: {exc}") from exc
        if not splits:
            raise FeatureSelectionError("SFS requires at least one inner CV split.")
        split_digest = hashlib.sha256()
        for train_indices, validation_indices in splits:
            split_digest.update(np.asarray(train_indices, dtype=np.int64).tobytes())
            split_digest.update(b"|")
            split_digest.update(np.asarray(validation_indices, dtype=np.int64).tobytes())
            split_digest.update(b";")
        split_signature = split_digest.hexdigest()

        cost = sfs_cost_estimate(
            n_features=self.n_features_in_,
            top_k=top_k,
            direction=direction,
            inner_folds=inner_folds,
        )
        if int(cost["max_estimator_fits_with_retries"]) > SFS_MAX_ESTIMATOR_FITS:
            raise FeatureSelectionError(
                "SFS request exceeds the internal estimator-fit budget before selection starts: "
                f"estimated {cost['estimated_estimator_fits']} fits and at most "
                f"{cost['max_estimator_fits_with_retries']} including one retry per fit; "
                f"the limit is {SFS_MAX_ESTIMATOR_FITS}. Reduce top_k or source features, "
                "or choose backward direction with a top_k closer to the available count."
            )

        self.requested_top_k_ = top_k
        self.effective_top_k_ = top_k
        self.direction_ = direction
        self.sfs_cv_folds_ = inner_folds
        self.sfs_scoring_ = scoring
        self.sfs_sklearn_scoring_ = scorer_name
        self.sfs_random_state_ = random_state
        self.sfs_splitter_ = type(splitter).__name__
        self.sfs_inner_split_signature_ = split_signature
        self.sfs_estimator_label_ = self._sfs_estimator_label()
        self.sfs_library_version_ = sklearn.__version__
        self.sfs_candidate_feature_sets_evaluated_ = 0
        self.sfs_estimator_fits_ = 0
        self.sfs_convergence_warnings_ = 0
        self.sfs_convergence_retries_ = 0
        self.sfs_max_iter_budget_used_ = 0
        self.sfs_observed_n_iters_: list[int | None] = []
        self.sfs_invalid_feature_reasons_: dict[int, str] = {}

        cache_key = self._sfs_cache_key(X, y, direction, top_k, scorer_name, inner_folds, random_state)
        cached = self.sfs_cache.get(cache_key) if cache_key and self.sfs_cache is not None else None
        if cached is not None:
            self._restore_sfs_cache_result(cached)
            source_telemetry = cached["telemetry"]
            telemetry = dict(source_telemetry)
            telemetry.update({
                "cache_reused": True,
                "cache_source_estimator_fits": int(source_telemetry["estimator_fits"]),
                "cache_source_candidate_feature_sets": int(
                    source_telemetry["candidate_feature_sets_evaluated"]
                ),
                "candidate_feature_sets_evaluated": 0,
                "estimated_estimator_fits": 0,
                "max_estimator_fits_with_retries": 0,
                "estimator_fits": 0,
                "convergence_warnings": 0,
                "convergence_retries": 0,
                "max_iter_budget_used": 0,
                "observed_n_iter": None,
                "observed_n_iter_by_fit": [],
            })
            self.sfs_telemetry_ = telemetry
        else:
            selected_indices: list[int] = []
            removed_indices: list[int] = []
            selection_steps: list[dict[str, Any]] = []
            if direction == "forward":
                for step_number in range(1, top_k + 1):
                    self._sfs_check_cancelled()
                    candidates = [
                        index for index in range(self.n_features_in_)
                        if index not in selected_indices
                    ]
                    best_index = self._sfs_choose_candidate(
                        X, y, candidates, selected_indices, add=True,
                        splits=splits, scorer=scorer,
                    )
                    selected_indices.append(best_index)
                    selection_steps.append({
                        "step": step_number,
                        "action": "added",
                        "feature_index": best_index,
                        "feature": str(self.feature_names_in_[best_index]),
                    })
            else:
                selected_indices = list(range(self.n_features_in_))
                step_number = 0
                while len(selected_indices) > top_k:
                    self._sfs_check_cancelled()
                    candidates = list(selected_indices)
                    best_index = self._sfs_choose_candidate(
                        X, y, candidates, selected_indices, add=False,
                        splits=splits, scorer=scorer,
                    )
                    selected_indices.remove(best_index)
                    removed_indices.append(best_index)
                    step_number += 1
                    selection_steps.append({
                        "step": step_number,
                        "action": "removed",
                        "feature_index": best_index,
                        "feature": str(self.feature_names_in_[best_index]),
                    })

            self._finish_sfs_selection(selected_indices, removed_indices, selection_steps)
            self.sfs_telemetry_ = self._sfs_telemetry_record(
                cost=cost,
                candidate_sets=self.sfs_candidate_feature_sets_evaluated_,
                cache_reused=False,
            )
            if cache_key and self.sfs_cache is not None:
                self.sfs_cache[cache_key] = {
                    "support": self.support_.copy(),
                    "selection_order_indices": list(self.selection_order_indices_),
                    "selection_steps": [dict(step) for step in self.selection_steps_],
                    "excluded_reasons": dict(self.excluded_reasons_),
                    "telemetry": dict(self.sfs_telemetry_),
                }

        self._sfs_fit_final_preprocessor(X, y)
        self.sfs_telemetry_["final_preprocessor_fit_rows"] = int(self.n_samples_fit_)
        # The fitted selector is persisted for inference; cancellation callbacks
        # belong to the run that created it and are not serializable model state.
        self.cancel_check = None
        return self

    def _sfs_choose_candidate(
        self,
        X,
        y: np.ndarray,
        candidates: list[int],
        current_indices: list[int],
        *,
        add: bool,
        splits,
        scorer,
    ) -> int:
        best_index: int | None = None
        best_score = -np.inf
        for candidate_index in candidates:
            self._sfs_check_cancelled()
            candidate_set = (
                sorted([*current_indices, candidate_index])
                if add
                else [index for index in current_indices if index != candidate_index]
            )
            self.sfs_candidate_feature_sets_evaluated_ += 1
            candidate_score = self._sfs_score_candidate(
                X, y, candidate_set, splits=splits, scorer=scorer
            )
            if candidate_score is None:
                continue
            if not np.isfinite(candidate_score):
                raise FeatureSelectionError(
                    "SFS received a non-finite inner CV score for a candidate feature set."
                )
            if candidate_score > best_score or (
                candidate_score == best_score
                and (best_index is None or candidate_index < best_index)
            ):
                best_index = candidate_index
                best_score = candidate_score
        if best_index is None:
            raise FeatureSelectionError("SFS found no valid candidate feature set.")
        return best_index

    def _sfs_score_candidate(self, X, y, feature_indices, *, splits, scorer) -> float | None:
        fold_scores: list[float] = []
        for train_indices, validation_indices in splits:
            self._sfs_check_cancelled()
            X_train = self._sfs_take_columns(X, train_indices, feature_indices)
            X_validation = self._sfs_take_columns(X, validation_indices, feature_indices)
            y_train = y[train_indices]
            y_validation = y[validation_indices]
            fitted_pipeline = self._sfs_fit_candidate(
                X_train, y_train, feature_indices, max_iter=SFS_DEFAULT_MAX_ITER
            )
            if fitted_pipeline is None:
                return None
            try:
                score = float(scorer(fitted_pipeline, X_validation, y_validation))
            except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
                raise FeatureSelectionError(
                    f"SFS could not score an inner validation partition: {exc}"
                ) from exc
            if not np.isfinite(score):
                raise FeatureSelectionError("SFS scoring produced a non-finite value.")
            fold_scores.append(score)
        if not fold_scores:
            raise FeatureSelectionError("SFS candidate evaluation had no inner CV folds.")
        return float(np.mean(fold_scores))

    def _sfs_fit_candidate(
        self, X, y, feature_indices, *, max_iter: int, retry_allowed: bool = True
    ):
        """Fit one fold-local preprocessor, scaler, and gated linear estimator."""
        self._sfs_check_cancelled()
        candidate_names = [self.feature_names_in_[index] for index in feature_indices]
        steps = []
        preprocessor = self._sfs_clone_preprocessor(candidate_names, inner=True)
        if preprocessor is not None and not self._sfs_has_variable_source_feature(X):
            for index in feature_indices:
                self.sfs_invalid_feature_reasons_.setdefault(
                    int(index),
                    "Removed because it is constant or entirely missing in an inner training partition.",
                )
            return None
        if preprocessor is not None:
            steps.append(("preprocessor", preprocessor))
        steps.extend([
            ("scaler", MaxAbsScaler()),
            ("estimator", self._sfs_estimator(max_iter)),
        ])
        pipeline = Pipeline(steps)
        self.sfs_estimator_fits_ += 1
        self.sfs_max_iter_budget_used_ = max(self.sfs_max_iter_budget_used_, int(max_iter))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                pipeline.fit(X, y)
            except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
                raise FeatureSelectionError(f"SFS internal estimator fit failed: {exc}") from exc
        estimator = pipeline.named_steps["estimator"]
        self.sfs_observed_n_iters_.append(self._sfs_observed_n_iter(estimator))
        if preprocessor is not None and hasattr(preprocessor, "kept_columns_"):
            kept_columns = set(preprocessor.kept_columns_)
            if any(name not in kept_columns for name in candidate_names):
                for index, name in zip(feature_indices, candidate_names, strict=False):
                    if name not in kept_columns:
                        self.sfs_invalid_feature_reasons_.setdefault(
                            int(index),
                            "Removed because it was constant or duplicate in an inner training partition.",
                        )
                # In forward mode this candidate may be the feature just added,
                # so reject it when fold-local preprocessing removes it. In
                # backward mode the candidate is the set remaining after one
                # proposed removal; other constant or duplicate columns may be
                # removed by preprocessing without making the remaining model
                # unevaluable. Let that candidate compete using its actual
                # transformed training partition.
                if self.direction_ == "forward":
                    return None
        warned = any(issubclass(item.category, ConvergenceWarning) for item in caught)
        if warned:
            self.sfs_convergence_warnings_ += 1
            if not retry_allowed:
                raise FeatureSelectionError(
                    f"The SFS estimator did not converge after the bounded retry with "
                    f"max_iter={max_iter}; the warned candidate score was not used."
                )
            retry_max_iter = min(
                int(max_iter) * SFS_CONVERGENCE_RETRY_MULTIPLIER,
                SFS_MAX_CONVERGENCE_ITERATIONS,
            )
            if retry_max_iter <= int(max_iter):
                raise FeatureSelectionError(
                    "The SFS estimator reached its convergence retry ceiling; "
                    "the warned candidate score was not used."
                )
            self.sfs_convergence_retries_ += 1
            return self._sfs_fit_candidate(
                X,
                y,
                feature_indices,
                max_iter=retry_max_iter,
                retry_allowed=False,
            )
        return pipeline

    @staticmethod
    def _sfs_has_variable_source_feature(X) -> bool:
        if sparse.issparse(X):
            try:
                values = X.astype(float, copy=False)
                means = np.asarray(values.mean(axis=0), dtype=float).reshape(-1)
                means_squared = np.asarray(
                    values.multiply(values).mean(axis=0), dtype=float
                ).reshape(-1)
                variances = means_squared - np.square(means)
                return bool(np.any(np.isfinite(variances) & (variances > 1e-12)))
            except (TypeError, ValueError, FloatingPointError, OverflowError):
                return False
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        for column in frame.columns:
            values = frame[column]
            if pd.api.types.is_numeric_dtype(values.dtype):
                values = values.replace([np.inf, -np.inf], np.nan)
            if int(values.nunique(dropna=True)) > 1:
                return True
        return False

    def _sfs_estimator(self, max_iter: int):

        if self.task_type == "classification":
            return LogisticRegression(
                penalty="l2",
                solver="lbfgs",
                C=SFS_CLASSIFICATION_C,
                max_iter=int(max_iter),
                random_state=self._seed(),
            )
        return Ridge(
            alpha=SFS_REGRESSION_ALPHA,
            solver="lsqr",
            max_iter=int(max_iter),
            tol=1e-4,
        )

    def _sfs_estimator_label(self) -> str:
        if self.task_type == "classification":
            return (
                "LogisticRegression(penalty=l2, solver=lbfgs, "
                f"C={SFS_CLASSIFICATION_C}, max_iter={SFS_DEFAULT_MAX_ITER})"
            )
        return (
            f"Ridge(alpha={SFS_REGRESSION_ALPHA}, solver=lsqr, "
            f"max_iter={SFS_DEFAULT_MAX_ITER}, tol=0.0001)"
        )

    @staticmethod
    def _sfs_observed_n_iter(estimator) -> int | None:
        value = getattr(estimator, "n_iter_", None)
        if value is None:
            return None
        try:
            values = np.asarray(value, dtype=float).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            return None
        return int(values.max()) if values.size and np.isfinite(values).all() else None

    def _sfs_clone_preprocessor(self, feature_names, *, inner: bool):
        if self.sfs_preprocessor is None:
            return None
        try:
            preprocessor = clone(self.sfs_preprocessor)
        except Exception as exc:
            raise FeatureSelectionError(
                f"SFS could not clone the fold-local preprocessor: {exc}"
            ) from exc
        parameters = preprocessor.get_params(deep=False)
        if "feature_columns" in parameters:
            preprocessor.set_params(feature_columns=list(feature_names))
        if inner and "scale_numeric" in parameters and parameters.get("scaling", "automatic") == "automatic":
            preprocessor.set_params(scale_numeric=True)
        if inner and "requires_nonnegative_input" in parameters:
            preprocessor.set_params(requires_nonnegative_input=False)
        return preprocessor

    def _sfs_fit_final_preprocessor(self, X, y):
        selected_names = [self.feature_names_in_[index] for index in self.selected_indices_]
        selected_input = self._sfs_take_columns(
            X, np.arange(self.n_samples_fit_, dtype=int), self.selected_indices_
        )
        self.final_preprocessor_ = self._sfs_clone_preprocessor(selected_names, inner=False)
        if self.final_preprocessor_ is None:
            transformed = selected_input
        else:
            try:
                transformed = self.final_preprocessor_.fit_transform(selected_input, y)
            except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
                raise FeatureSelectionError(
                    f"SFS final training-partition preprocessing failed: {exc}"
                ) from exc
            self.final_preprocessor_.fit_rows_ = int(self.n_samples_fit_)
        try:
            self.final_scaler_ = MaxAbsScaler().fit(transformed)
            self.sfs_transformed_feature_names_ = (
                np.asarray(self.final_preprocessor_.get_feature_names_out(), dtype=object)
                if self.final_preprocessor_ is not None
                else np.asarray(selected_names, dtype=object)
            )
        except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
            raise FeatureSelectionError(
                f"SFS final scaling failed on the selected training features: {exc}"
            ) from exc
        self.sfs_final_matrix_format_ = (
            f"{transformed.format.upper()} sparse"
            if sparse.issparse(transformed)
            else "dense"
        )

    def _finish_sfs_selection(self, selected_indices, removed_indices, selection_steps):
        selected_order = [int(index) for index in selected_indices]
        selected_sorted = sorted(selected_order)
        self.support_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_[selected_sorted] = True
        self.selected_indices_ = np.asarray(selected_sorted, dtype=int)
        self.selected_source_features_ = [
            self.feature_names_in_[index] for index in selected_sorted
        ]
        self.selection_order_indices_ = (
            selected_order if self.direction_ == "forward" else [int(index) for index in removed_indices]
        )
        self.selection_order_ = [
            str(self.feature_names_in_[index]) for index in self.selection_order_indices_
        ]
        self.selection_steps_ = [dict(step) for step in selection_steps]
        self.n_features_selected_ = int(len(selected_sorted))
        self.excluded_reasons_ = {}
        if self.direction_ == "forward":
            for index in range(self.n_features_in_):
                if not self.support_[index]:
                    self.excluded_reasons_[index] = (
                        "Not selected by forward SFS before reaching the requested top_k."
                    )
        else:
            removal_step = {
                int(item["feature_index"]): int(item["step"])
                for item in selection_steps
            }
            for index in removed_indices:
                self.excluded_reasons_[int(index)] = (
                    f"Removed by backward SFS at step {removal_step[int(index)]}."
                )
        for index, reason in self.sfs_invalid_feature_reasons_.items():
            if not self.support_[index]:
                self.excluded_reasons_[int(index)] = reason

    def _restore_sfs_cache_result(self, cached):
        self.support_ = np.asarray(cached["support"], dtype=bool).copy()
        self.selected_indices_ = np.flatnonzero(self.support_)
        self.selected_source_features_ = [
            self.feature_names_in_[index] for index in self.selected_indices_
        ]
        self.selection_order_indices_ = list(cached["selection_order_indices"])
        self.selection_order_ = [
            str(self.feature_names_in_[index]) for index in self.selection_order_indices_
        ]
        self.selection_steps_ = [dict(step) for step in cached["selection_steps"]]
        self.excluded_reasons_ = dict(cached["excluded_reasons"])
        self.n_features_selected_ = int(self.support_.sum())

    def _sfs_cache_key(self, X, y, direction, top_k, scorer_name, inner_folds, random_state):
        if self.sfs_cache is None or not isinstance(X, pd.DataFrame):
            return None
        digest = hashlib.sha256()
        digest.update(pd.util.hash_pandas_object(X, index=True).values.tobytes())
        digest.update(pd.util.hash_pandas_object(pd.Series(y, index=X.index), index=True).values.tobytes())
        digest.update(repr((
            list(X.columns), direction, int(top_k), self.task_type, scorer_name,
            int(inner_folds), int(random_state),
            self._sfs_clone_preprocessor(list(self.feature_names_in_), inner=True).get_params(deep=True)
            if self.sfs_preprocessor is not None else None,
        )).encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _sfs_take_columns(X, row_indices, feature_indices):
        if hasattr(X, "iloc"):
            return X.iloc[row_indices, feature_indices]
        if sparse.issparse(X):
            return X[row_indices][:, feature_indices]
        values = np.asarray(X)
        return values[np.ix_(np.asarray(row_indices, dtype=int), np.asarray(feature_indices, dtype=int))]

    def _sfs_check_cancelled(self):
        if callable(self.cancel_check):
            self.cancel_check()

    def _sfs_telemetry_record(self, *, cost, candidate_sets, cache_reused):
        observed = [value for value in self.sfs_observed_n_iters_ if value is not None]
        return {
            "direction": self.direction_,
            "selection_steps": len(self.selection_steps_),
            "candidate_feature_sets_evaluated": int(candidate_sets),
            "estimated_candidate_feature_sets": int(cost["candidate_feature_sets"]),
            "estimated_estimator_fits": int(cost["estimated_estimator_fits"]),
            "max_estimator_fits_with_retries": int(cost["max_estimator_fits_with_retries"]),
            "estimator_fits": int(self.sfs_estimator_fits_),
            "convergence_retries": int(self.sfs_convergence_retries_),
            "convergence_warnings": int(self.sfs_convergence_warnings_),
            "max_iter_budget_used": int(self.sfs_max_iter_budget_used_),
            "observed_n_iter": max(observed) if observed else None,
            "observed_n_iter_by_fit": list(self.sfs_observed_n_iters_),
            "inner_folds": int(self.sfs_cv_folds_),
            "scoring": self.sfs_scoring_,
            "sklearn_scoring": self.sfs_sklearn_scoring_,
            "random_state": int(self.sfs_random_state_),
            "splitter": self.sfs_splitter_,
            "inner_split_signature": self.sfs_inner_split_signature_,
            "internal_estimator": self.sfs_estimator_label_,
            "library_version": self.sfs_library_version_,
            "converged": True,
            "status": "completed",
            "cache_reused": bool(cache_reused),
        }

    def _ranked_indices(self, indices: np.ndarray) -> np.ndarray:
        return np.asarray(sorted(indices.tolist(), key=lambda index: (-self.scores_[index], index)), dtype=int)

    def _top_k_mask(self, active_indices: np.ndarray, scores: np.ndarray) -> np.ndarray:
        order = np.asarray(
            sorted(range(len(active_indices)), key=lambda pos: (-scores[pos], int(active_indices[pos]))),
            dtype=int,
        )
        count = min(int(self.top_k), len(order)) if self.top_k is not None else len(order)
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[active_indices[order[:count]]] = True
        return mask

    def _correlation_mask(self, X, variances: np.ndarray, active: np.ndarray, y=None) -> np.ndarray:
        threshold = 0.95 if self.threshold is None else float(self.threshold)
        indices = np.flatnonzero(active)
        if len(indices) > MAX_SCORED_FEATURES:
            raise FeatureSelectionError(
                f"Correlation filtering is limited to {MAX_SCORED_FEATURES} nonconstant features; "
                f"found {len(indices)}."
            )
        means, _ = _moments(X[:, indices])
        active_variances = variances[indices]
        correlation = _correlation_matrix(
            X, indices, means, active_variances, self.n_samples_fit_
        )
        # CR19: rank by |correlation with the target| when labels are
        # numeric/encoded, else scale-free normalized variance — never by
        # raw variance, which is a units contest.
        ranking = _normalized_variance(means, active_variances)
        if y is not None and len(np.asarray(y).reshape(-1)) == self.n_samples_fit_:
            # ML-3: Pearson correlation against factorized label codes is
            # meaningless for multiclass targets (the ranking changes when
            # class labels are permuted).  Rank multiclass features by the
            # strongest one-vs-rest correlation instead, which is label-
            # permutation invariant; binary classification and regression
            # keep plain |Pearson correlation with the target|.
            codes = None
            n_classes = 0
            if self.task_type == "classification":
                factorized, uniques = pd.factorize(np.asarray(y).reshape(-1))
                if (factorized >= 0).all():
                    codes, n_classes = factorized, len(uniques)
            if codes is not None and n_classes > 2:
                ranking = np.zeros(len(indices), dtype=float)
                block = 1000
                for class_code in range(n_classes):
                    indicator = (codes == class_code).astype(float)
                    centered = indicator - indicator.mean()
                    norm = float(np.sqrt(centered @ centered))
                    if norm == 0:
                        continue
                    target_corr = np.zeros(len(indices), dtype=float)
                    for start in range(0, self.n_samples_fit_, block):
                        stop = min(self.n_samples_fit_, start + block)
                        chunk = X[start:stop][:, indices]
                        dense = chunk.toarray() if sparse.issparse(chunk) else np.asarray(chunk, dtype=float)
                        target_corr += (dense - means).T @ centered[start:stop]
                    denom = np.sqrt(active_variances * self.n_samples_fit_) * norm
                    class_ranking = np.abs(np.divide(
                        target_corr, denom,
                        out=np.zeros_like(target_corr), where=denom > 0,
                    ))
                    ranking = np.maximum(ranking, class_ranking)
                self.scores_[indices] = ranking
                self.score_kind_ = "max_one_vs_rest_abs_correlation"
            else:
                try:
                    y_values = np.asarray(y, dtype=float).reshape(-1)
                except (TypeError, ValueError):
                    # Binary categorical labels: correlation with the
                    # two class codes, magnitude invariant to coding.
                    y_values = (
                        codes.astype(float)
                        if codes is not None and n_classes == 2
                        else None
                    )
                if y_values is not None and np.isfinite(y_values).all():
                    y_centered = y_values - y_values.mean()
                    y_norm = float(np.sqrt(y_centered @ y_centered))
                    if y_norm > 0:
                        target_corr = np.zeros(len(indices), dtype=float)
                        block = 1000
                        for start in range(0, self.n_samples_fit_, block):
                            stop = min(self.n_samples_fit_, start + block)
                            chunk = X[start:stop][:, indices]
                            dense = chunk.toarray() if sparse.issparse(chunk) else np.asarray(chunk, dtype=float)
                            target_corr += (dense - means).T @ y_centered[start:stop]
                        denom = np.sqrt(active_variances * self.n_samples_fit_) * y_norm
                        ranking = np.abs(np.divide(
                            target_corr, denom,
                            out=np.zeros_like(target_corr), where=denom > 0,
                        ))
                        self.scores_[indices] = ranking
                        self.score_kind_ = "abs_target_correlation"
        ranked_local = sorted(range(len(indices)), key=lambda local: (-ranking[local], int(indices[local])))
        kept_local: list[int] = []
        for local in ranked_local:
            if any(correlation[local, prior] >= threshold for prior in kept_local):
                self.excluded_reasons_[int(indices[local])] = (
                    f"Absolute training-partition correlation is at least {threshold:.3f} "
                    "with a higher-ranked feature."
                )
            else:
                kept_local.append(local)
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[indices[kept_local]] = True
        return mask

    def _mutual_information_scores(self, X, y: np.ndarray) -> np.ndarray:
        from app.config.settings import settings

        itemsize = np.dtype(np.float64).itemsize
        required_bytes = int(X.shape[0]) * int(X.shape[1]) * itemsize
        limit_mb = (
            float(self.memory_limit_mb)
            if self.memory_limit_mb is not None
            else float(settings.MAX_DENSE_CONVERSION_MB)
        )
        if required_bytes > limit_mb * 1024 * 1024:
            raise FeatureSelectionError(
                "Mutual-information selection needs a dense training-fold matrix of "
                f"{required_bytes / (1024 ** 2):.1f} MiB, above the configured {limit_mb:g} MiB "
                "dense-conversion limit. Choose another selector or reduce rows/features."
            )
        values = X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)
        discrete = self._discrete_columns(X)
        from app.config.settings import settings

        if self.task_type == "classification":
            scores = mutual_info_classif(values, y, discrete_features=discrete, random_state=self._seed())
        else:
            scores = mutual_info_regression(values, y.astype(float), discrete_features=discrete, random_state=self._seed())
        return _as_score_array(scores)

    @staticmethod
    def _discrete_columns(X) -> np.ndarray:
        """Infer low-cardinality dimensions from this training fold only."""
        discrete = np.zeros(X.shape[1], dtype=bool)
        for index in range(X.shape[1]):
            if sparse.issparse(X):
                column = X.getcol(index).tocoo()
                values = column.data[column.data != 0]
                includes_zero = column.nnz < X.shape[0]
            else:
                values = np.asarray(X)[:, index]
                includes_zero = bool(np.any(values == 0))
            discrete[index] = len(np.unique(values)) + int(includes_zero) <= 20
        return discrete

    def _chi2_scores(self, X, y: np.ndarray) -> np.ndarray:
        """Return raw chi-square scores; fit() handles non-finite scores explicitly."""
        self._validate_nonnegative_input(X)
        scores, _ = chi2(X, y)
        return np.asarray(scores, dtype=float).reshape(-1)

    @staticmethod
    def _stored_values(X) -> np.ndarray:
        return X.data if sparse.issparse(X) else np.asarray(X, dtype=float)

    def _validate_finite_input(self, X) -> None:
        stored = self._stored_values(X)
        if stored.size and not np.isfinite(stored).all():
            raise FeatureSelectionError(
                "Chi-square selection received non-finite values in this training fold; "
                "the preprocessed matrix must contain only finite numbers."
            )

    def _validate_nonnegative_input(self, X) -> None:
        """Validate the actual scored matrix; sparse stored values only, never densified."""
        stored = self._stored_values(X)
        negative_count = int(np.count_nonzero(stored < 0)) if stored.size else 0
        if negative_count:
            raise FeatureSelectionError(
                "Chi-square selection requires non-negative feature values, but "
                f"{negative_count} negative value(s) reached the selector in this "
                "training fold. Use automatic scaling with a non-negative-input model "
                "or choose a different selection method."
            )

    def _extra_trees_scores(self, X, y: np.ndarray) -> np.ndarray:

        if self.task_type == "classification":
            estimator = ExtraTreesClassifier(
                n_estimators=int(self.n_estimators), max_depth=12,
                random_state=self._seed(), n_jobs=1,
                class_weight="balanced",
            )
        else:
            estimator = ExtraTreesRegressor(
                n_estimators=int(self.n_estimators), max_depth=12,
                random_state=self._seed(), n_jobs=1,
            )
        estimator.fit(X, y)
        return _as_score_array(estimator.feature_importances_)

    def _validate_finite_l1_input(self, X) -> None:
        stored = self._stored_values(X)
        if stored.size and not np.isfinite(stored).all():
            raise FeatureSelectionError(
                "L1 model selection received non-finite values in this training fold; "
                "the preprocessed matrix must contain only finite numbers."
            )

    def _resolve_l1_parameters(self) -> None:
        """Materialize task-specific L1 defaults; reject the other task path's parameter."""
        if self.task_type == "classification":
            if self.alpha is not None:
                raise FeatureSelectionError(
                    "l1_model classification uses C (inverse regularization strength); "
                    "alpha applies to the regression path only."
                )
            self.resolved_alpha_ = None
            self.resolved_c_ = (
                DEFAULT_L1_C if self.C is None else float(self.C)
            )
            default_iterations = DEFAULT_L1_CLASSIFICATION_MAX_ITER
        else:
            if self.C is not None:
                raise FeatureSelectionError(
                    "l1_model regression uses alpha (regularization strength); "
                    "C applies to the classification path only."
                )
            self.resolved_c_ = None
            self.resolved_alpha_ = (
                DEFAULT_L1_ALPHA if self.alpha is None else float(self.alpha)
            )
            default_iterations = DEFAULT_L1_REGRESSION_MAX_ITER
        self.resolved_max_iter_ = (
            default_iterations if self.max_iter is None else int(self.max_iter)
        )

    def _l1_coefficient_scores(self, X, y: np.ndarray) -> np.ndarray:
        """Fit an internal L1 model on fold-scaled data; return |coef| per candidate column."""

        self._resolve_l1_parameters()
        if y.ndim != 1:
            raise FeatureSelectionError(
                "L1 model selection supports single-output targets only; "
                "this training fold passed a multi-output target."
            )
        scaled = MaxAbsScaler().fit_transform(X)
        if self.task_type == "classification":
            return self._l1_classification_coefficients(scaled, y, self._seed())
        return self._l1_regression_coefficients(scaled, y)

    def _l1_classification_coefficients(self, scaled, y: np.ndarray, random_state) -> np.ndarray:
        classes = np.unique(y)
        if len(classes) < 2:
            raise FeatureSelectionError(
                "L1 model selection requires at least two target classes in this training fold."
            )

        def build(max_iter: int) -> LogisticRegression:
            return LogisticRegression(
                penalty="l1", solver="liblinear", C=float(self.resolved_c_),
                max_iter=int(max_iter), random_state=random_state,
            )

        estimator = self._fit_with_convergence_retry(build, scaled, y)
        coefficients = np.abs(np.asarray(estimator.coef_, dtype=float))
        if coefficients.ndim == 2 and coefficients.shape[0] > 1:
            coefficients = coefficients.max(axis=0)
        return coefficients.reshape(-1)

    def _l1_regression_coefficients(self, scaled, y: np.ndarray) -> np.ndarray:
        target = np.asarray(y, dtype=float)
        if not np.isfinite(target).all():
            raise FeatureSelectionError(
                "L1 model selection received non-finite regression target values "
                "in this training fold."
            )
        spread = float(target.std())
        if spread <= 0.0:
            raise FeatureSelectionError(
                "L1 model selection requires a regression target with variation in this "
                "training fold; the fold target is constant."
            )
        standardized = (target - float(target.mean())) / spread

        def build(max_iter: int) -> Lasso:
            return Lasso(alpha=float(self.resolved_alpha_), max_iter=int(max_iter))

        estimator = self._fit_with_convergence_retry(build, scaled, standardized)
        return np.asarray(estimator.coef_, dtype=float).reshape(-1)

    def _fit_with_convergence_retry(self, build_estimator, scaled, y):
        """Fit once; on ConvergenceWarning retry once within the internal iteration cap.

        The user-facing max_iter is the initial budget. The retry budget is
        min(max_iter * L1_CONVERGENCE_RETRY_MULTIPLIER, L1_MAX_CONVERGENCE_ITERATIONS)
        and the retry only runs when it strictly enlarges the initial budget, so an
        already-maxed fit fails fast instead of repeating the same iteration count.
        """
        max_iter = int(self.resolved_max_iter_)
        self.l1_convergence_attempts_ = 1
        self.l1_retry_max_iter_ = None
        self.l1_convergence_warning_ = False
        self.l1_attempt_max_iters_ = [max_iter]
        estimator = build_estimator(max_iter)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(scaled, y)
        if not any(warning.category is ConvergenceWarning for warning in caught):
            return estimator
        self.l1_convergence_warning_ = True
        retry_iterations = min(
            max_iter * L1_CONVERGENCE_RETRY_MULTIPLIER,
            L1_MAX_CONVERGENCE_ITERATIONS,
        )
        if retry_iterations <= max_iter:
            raise FeatureSelectionError(
                f"The {self.method} estimator did not converge in this training fold within "
                f"max_iter={max_iter}, which already reaches the internal convergence cap of "
                f"{L1_MAX_CONVERGENCE_ITERATIONS} iterations, so no retry can enlarge the "
                "budget; its coefficients were never used. Adjust the regularization strength "
                "(alpha or C) or choose another selection method."
            )
        self.l1_convergence_attempts_ = 2
        self.l1_retry_max_iter_ = retry_iterations
        self.l1_attempt_max_iters_ = [max_iter, retry_iterations]
        retry_estimator = build_estimator(retry_iterations)
        with warnings.catch_warnings(record=True) as retry_caught:
            warnings.simplefilter("always")
            retry_estimator.fit(scaled, y)
        if any(warning.category is ConvergenceWarning for warning in retry_caught):
            raise FeatureSelectionError(
                f"The {self.method} estimator did not converge in this training fold even after "
                f"retrying with max_iter={retry_iterations} (internal cap "
                f"{L1_MAX_CONVERGENCE_ITERATIONS}); its coefficients were never used. "
                "Adjust the regularization strength or choose another selection method."
            )
        return retry_estimator

    def _validate_finite_rfe_input(self, X) -> None:
        stored = self._stored_values(X)
        if stored.size and not np.isfinite(stored).all():
            raise FeatureSelectionError(
                "RFE selection received non-finite values in this training fold; "
                "the preprocessed matrix must contain only finite numbers."
            )

    def _resolve_rfe_step(self, n_active: int) -> int:
        """Resolve step with scikit-learn RFE semantics: fraction floors, >=1 counts."""
        step = RFE_DEFAULT_STEP if self.step is None else float(self.step)
        if 0 < step < 1:
            return int(max(1, step * n_active))
        return max(1, int(step))

    @staticmethod
    def _rfe_expected_cycles(n_active: int, n_to_select: int, step_features: int) -> int:
        """Predictable elimination-cycle count: every non-final cycle removes exactly step."""
        to_eliminate = max(0, n_active - n_to_select)
        return (to_eliminate + step_features - 1) // step_features

    def _rfe_elimination_mask(self, X_active, y: np.ndarray, active_indices: np.ndarray) -> np.ndarray:
        """Recursive elimination on fold-scaled features; returns the full-width support mask.

        Mirrors scikit-learn RFE semantics (support_, ranking_ += 1 per elimination
        event, fraction step flooring) but adds what native RFE lacks: a per-fit
        convergence gate with a bounded retry, an explicit cycle cap, deterministic
        (importance, index) tie-breaking, and |coef| importances aggregated with
        max(abs) across classes for multiclass targets.
        """

        if self.top_k is None:
            raise FeatureSelectionError(
                "rfe requires top_k to define how many features must survive elimination."
            )
        if y.ndim != 1:
            raise FeatureSelectionError(
                "RFE selection supports single-output targets only; "
                "this training fold passed a multi-output target."
            )
        n_active = int(X_active.shape[1])
        n_to_select = min(int(self.top_k), n_active)
        step_features = self._resolve_rfe_step(n_active)
        expected_cycles = self._rfe_expected_cycles(n_active, n_to_select, step_features)
        if expected_cycles > RFE_MAX_ELIMINATION_CYCLES:
            raise FeatureSelectionError(
                f"RFE would need {expected_cycles} elimination cycles for "
                f"{n_active} active features with step="
                f"{self.step if self.step is not None else RFE_DEFAULT_STEP} "
                f"and top_k={n_to_select}, above the internal cap of "
                f"{RFE_MAX_ELIMINATION_CYCLES} cycles. Remove more features per cycle "
                "(a larger step), keep more features (a larger top_k), or reduce the "
                "transformed feature count."
            )

        if self.task_type == "classification":
            def build(max_iter: int) -> LogisticRegression:
                return LogisticRegression(
                    penalty="l2", solver="liblinear", C=RFE_CLASSIFICATION_C,
                    max_iter=int(max_iter), random_state=self._seed(),
                )

            initial_max_iter = DEFAULT_RFE_CLASSIFICATION_MAX_ITER
            target = y
            estimator_label = (
                "LogisticRegression(penalty=l2, solver=liblinear, "
                f"C={RFE_CLASSIFICATION_C}, max_iter={initial_max_iter})"
            )
        else:
            values = np.asarray(y, dtype=float)
            if not np.isfinite(values).all():
                raise FeatureSelectionError(
                    "RFE selection received non-finite regression target values "
                    "in this training fold."
                )
            spread = float(values.std())
            if spread <= 0.0:
                raise FeatureSelectionError(
                    "RFE selection requires a regression target with variation in this "
                    "training fold; the fold target is constant."
                )
            # Fold-only standardization keeps the fixed Ridge alpha meaningful and
            # the selection invariant to the target scale (same principle as L1).
            target = (values - float(values.mean())) / spread

            def build(max_iter: int) -> Ridge:
                return Ridge(
                    alpha=RFE_REGRESSION_ALPHA, solver="auto", max_iter=int(max_iter),
                )

            initial_max_iter = DEFAULT_RFE_REGRESSION_MAX_ITER
            estimator_label = (
                f"Ridge(alpha={RFE_REGRESSION_ALPHA}, solver=auto, max_iter={initial_max_iter})"
            )

        self.rfe_step_features_ = step_features
        self.rfe_expected_cycles_ = expected_cycles
        self.rfe_elimination_cycles_ = 0
        self.rfe_estimator_fits_ = 0
        self.rfe_convergence_warnings_ = 0
        self.rfe_convergence_retries_ = 0
        self.rfe_max_iter_budget_used_ = 0
        # Compatibility alias retained for callers that read the original
        # attribute. It records the max_iter budget supplied, not observed work.
        self.rfe_max_iterations_used_ = 0
        self.rfe_observed_n_iters_: list[int | None] = []
        self.rfe_estimator_label_ = estimator_label
        self.rfe_library_version_ = sklearn.__version__

        scaled = MaxAbsScaler().fit_transform(X_active)
        support = np.ones(n_active, dtype=bool)
        ranking = np.ones(n_active, dtype=int)
        elimination_cycle = np.zeros(n_active, dtype=int)
        cycles = 0
        while int(support.sum()) > n_to_select:
            cycles += 1
            positions = np.flatnonzero(support)
            importances = self._rfe_cycle_importances(
                build, scaled[:, positions], target, initial_max_iter
            )
            order = sorted(
                range(len(positions)),
                key=lambda local: (importances[local], int(positions[local])),
            )
            threshold = min(step_features, int(support.sum()) - n_to_select)
            doomed = positions[np.asarray(order[:threshold], dtype=int)]
            support[doomed] = False
            elimination_cycle[doomed] = cycles
            ranking[~support] += 1
        self.rfe_elimination_cycles_ = cycles

        self.rfe_ranking_ = np.zeros(self.n_features_in_, dtype=int)
        self.rfe_ranking_[active_indices] = ranking
        self.scores_[active_indices] = 1.0 / ranking
        for local in np.flatnonzero(elimination_cycle > 0):
            index = int(active_indices[local])
            self.excluded_reasons_[index] = (
                f"Eliminated by recursive feature elimination in cycle "
                f"{int(elimination_cycle[local])} of {expected_cycles}; internal ranking "
                f"{int(ranking[local])} of {n_active} (1 is best)."
            )
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[active_indices[support]] = True
        return mask

    def _rfe_cycle_importances(self, build_estimator, scaled_columns, target, initial_max_iter: int) -> np.ndarray:
        """One gated internal fit: never return importances from an unconverged estimator."""
        self.rfe_estimator_fits_ += 1
        self.rfe_max_iter_budget_used_ = max(
            self.rfe_max_iter_budget_used_, int(initial_max_iter)
        )
        self.rfe_max_iterations_used_ = self.rfe_max_iter_budget_used_
        estimator = build_estimator(initial_max_iter)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(scaled_columns, target)
        self.rfe_observed_n_iters_.append(self._rfe_observed_n_iter(estimator))
        if any(warning.category is ConvergenceWarning for warning in caught):
            self.rfe_convergence_warnings_ += 1
            retry_iterations = min(
                initial_max_iter * RFE_CONVERGENCE_RETRY_MULTIPLIER,
                RFE_MAX_CONVERGENCE_ITERATIONS,
            )
            if retry_iterations <= initial_max_iter:
                raise FeatureSelectionError(
                    f"The rfe internal estimator did not converge in this training fold within "
                    f"max_iter={initial_max_iter}, which already reaches the internal convergence "
                    f"cap of {RFE_MAX_CONVERGENCE_ITERATIONS} iterations, so no retry can enlarge "
                    "the budget; its coefficients were never used. Adjust the configuration or "
                    "choose another selection method."
                )
            self.rfe_convergence_retries_ += 1
            self.rfe_estimator_fits_ += 1
            self.rfe_max_iter_budget_used_ = max(
                self.rfe_max_iter_budget_used_, retry_iterations
            )
            self.rfe_max_iterations_used_ = self.rfe_max_iter_budget_used_
            retry_estimator = build_estimator(retry_iterations)
            with warnings.catch_warnings(record=True) as retry_caught:
                warnings.simplefilter("always")
                retry_estimator.fit(scaled_columns, target)
            self.rfe_observed_n_iters_.append(
                self._rfe_observed_n_iter(retry_estimator)
            )
            if any(warning.category is ConvergenceWarning for warning in retry_caught):
                raise FeatureSelectionError(
                    f"The rfe internal estimator did not converge in this training fold even "
                    f"after retrying with max_iter={retry_iterations} (internal cap "
                    f"{RFE_MAX_CONVERGENCE_ITERATIONS}); its coefficients were never used. "
                    "Adjust the configuration or choose another selection method."
                )
            estimator = retry_estimator
        return self._rfe_aggregate_importances(estimator)

    @staticmethod
    def _rfe_observed_n_iter(estimator) -> int | None:
        """Return the estimator-reported iteration count, or None when unavailable."""
        value = getattr(estimator, "n_iter_", None)
        if value is None:
            return None
        try:
            iterations = np.asarray(value, dtype=float).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            return None
        if not iterations.size or not np.isfinite(iterations).all():
            return None
        return int(iterations.max())

    @staticmethod
    def _rfe_aggregate_importances(estimator) -> np.ndarray:
        """|coef| importance; multiclass aggregated by max(abs) across classes."""
        if not hasattr(estimator, "coef_"):
            raise FeatureSelectionError(
                "The rfe internal estimator exposed no coef_ after fitting; "
                "feature importance cannot be derived."
            )
        coefficients = np.asarray(estimator.coef_, dtype=float)
        if coefficients.ndim == 2 and coefficients.shape[0] > 1:
            importances = np.abs(coefficients).max(axis=0)
        else:
            importances = np.abs(coefficients).reshape(-1)
        if not np.isfinite(importances).all():
            raise FeatureSelectionError(
                "The rfe internal estimator produced non-finite feature importances in "
                "this training fold; elimination cannot be ranked safely."
            )
        if not np.any(importances > RFE_ZERO_IMPORTANCE_TOLERANCE):
            raise FeatureSelectionError(
                "The rfe internal estimator produced zero importance for every remaining "
                "feature in this training fold; elimination would be arbitrary. Adjust the "
                "configuration or choose another selection method."
            )
        return importances

    def transform(self, X):
        if not hasattr(self, "support_"):
            raise FeatureSelectionError("The feature selector must be fitted before transformation.")
        if X.shape[1] != self.n_features_in_:
            raise FeatureSelectionError(
                "The feature count changed after selector fitting; use the fitted preprocessing pipeline."
            )
        if self.method == "sfs":
            if hasattr(X, "columns"):
                missing = [name for name in self.selected_source_features_ if name not in X.columns]
                if missing:
                    raise FeatureSelectionError(
                        "The SFS transform input is missing selected source feature(s): "
                        + ", ".join(str(name) for name in missing[:5])
                    )
                selected_input = X.loc[:, self.selected_source_features_]
            else:
                selected_input = self._sfs_take_columns(
                    X,
                    np.arange(X.shape[0], dtype=int),
                    self.selected_indices_,
                )
            if self.final_preprocessor_ is not None:
                try:
                    selected_input = self.final_preprocessor_.transform(selected_input)
                except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
                    raise FeatureSelectionError(
                        f"SFS could not preprocess the selected input features: {exc}"
                    ) from exc
            try:
                return self.final_scaler_.transform(selected_input)
            except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
                raise FeatureSelectionError(
                    f"SFS could not scale the selected input features: {exc}"
                ) from exc
        return X[:, self.support_]

    def get_support(self, indices: bool = False):
        if not hasattr(self, "support_"):
            raise FeatureSelectionError("The feature selector has not been fitted.")
        return self.selected_indices_.copy() if indices else self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        names = input_features
        if names is None:
            names = getattr(self, "feature_names_in_", None)
        if names is None:
            raise FeatureSelectionError("Fitted transformed feature names are not available.")
        names = np.asarray(names, dtype=object)
        if len(names) != self.n_features_in_:
            raise FeatureSelectionError("The transformed feature names do not match the fitted selector.")
        if self.method == "sfs":
            return np.asarray(self.sfs_transformed_feature_names_, dtype=object)
        return names[self.support_]


class TargetlessFeatureSelector(BaseEstimator, TransformerMixin):
    """Optional variance/correlation filtering that never consumes a label."""

    def __init__(
        self,
        method: str,
        threshold: float,
        top_k: int | None = None,
        min_features: int = 1,
    ) -> None:
        self.method = method
        self.threshold = threshold
        self.top_k = top_k
        self.min_features = min_features

    def fit(self, X, y=None):
        if y is not None:
            raise FeatureSelectionError(
                "Targetless feature selection does not accept target values."
            )
        if self.method not in {"variance_filter", "correlation_filter"}:
            raise FeatureSelectionError(
                f"Unsupported targetless feature-selection method '{self.method}'."
            )
        if X is None or len(getattr(X, "shape", ())) != 2 or X.shape[1] == 0:
            raise FeatureSelectionError(
                "Targetless feature selection received no transformed features."
            )
        if self.min_features < 1:
            raise FeatureSelectionError("min_features must be at least 1.")
        n_features = int(X.shape[1])
        if self.top_k is not None and self.top_k < 1:
            raise FeatureSelectionError("top_k must be at least 1.")
        if self.method == "correlation_filter":
            if not 0 <= float(self.threshold) <= 1:
                raise FeatureSelectionError(
                    "correlation_filter threshold must be between 0 and 1."
                )
            if n_features > MAX_SCORED_FEATURES:
                raise FeatureSelectionError(
                    "Targetless correlation filtering is limited to "
                    f"{MAX_SCORED_FEATURES} transformed features; found {n_features}."
                )

        means, variances = _moments(X)
        normalized = _normalized_variance(means, variances)
        active = np.isfinite(variances) & (variances > 1e-12)
        selected = active.copy()
        self.excluded_reasons_ = {
            int(index): "Constant or zero-variance after preprocessing."
            for index in np.flatnonzero(~active)
        }
        if self.method == "variance_filter":
            selected = active & (variances > float(self.threshold))
            for index in np.flatnonzero(active & ~selected):
                self.excluded_reasons_[int(index)] = (
                    f"Variance did not exceed threshold {float(self.threshold):g}."
                )
        else:
            selected = self._correlation_mask(X, variances, active, normalized)

        selected_indices = np.flatnonzero(selected)
        if self.top_k is not None and len(selected_indices) > self.top_k:
            # CR19: scale-free ranking, not raw variance.
            ranked = sorted(
                selected_indices.tolist(),
                key=lambda index: (-normalized[index], index),
            )
            retained = set(ranked[: self.top_k])
            for index in selected_indices:
                if int(index) not in retained:
                    self.excluded_reasons_[int(index)] = (
                        f"Ranked below top_k={self.top_k} by scale-free normalized variance."
                    )
            selected_indices = np.asarray(
                sorted(retained), dtype=int
            )

        if len(selected_indices) < self.min_features:
            raise FeatureSelectionError(
                f"Targetless {self.method} retained {len(selected_indices)} features, "
                f"below min_features={self.min_features}."
            )
        self.n_features_in_ = n_features
        self.n_samples_fit_ = int(X.shape[0])
        self.feature_names_in_ = np.asarray(
            [f"feature_{index}" for index in range(n_features)], dtype=object
        )
        self.support_ = np.zeros(n_features, dtype=bool)
        self.support_[selected_indices] = True
        self.selected_indices_ = selected_indices
        self.n_features_selected_ = int(len(selected_indices))
        # P6 tracking: per-feature variance of the prepared (post-scaling)
        # matrix. Variance is the score for variance_filter and the ranking
        # score for correlation_filter; both are label-free and deterministic.
        self.scores_ = np.asarray(variances, dtype=float)
        self.score_kind_ = "variance"
        return self

    def _correlation_mask(
        self,
        X,
        variances: np.ndarray,
        active: np.ndarray,
        normalized: np.ndarray | None = None,
    ) -> np.ndarray:
        indices = np.flatnonzero(active)
        if not len(indices):
            return np.zeros(len(active), dtype=bool)
        means, _ = _moments(X[:, indices])
        correlation = _correlation_matrix(
            X, indices, means, variances[indices], int(X.shape[0])
        )
        if normalized is None:
            normalized = _normalized_variance(means, variances[indices])
            ranking = normalized
        else:
            ranking = normalized[indices]
        ranked = sorted(
            range(len(indices)),
            key=lambda local: (-ranking[local], int(indices[local])),
        )
        retained: list[int] = []
        for local in ranked:
            original_index = int(indices[local])
            if any(
                correlation[local, prior] >= float(self.threshold)
                for prior in retained
            ):
                self.excluded_reasons_[original_index] = (
                    "Absolute correlation exceeds the configured threshold with "
                    "a higher-ranked feature."
                )
            else:
                retained.append(local)
        selected_mask = np.zeros(len(active), dtype=bool)
        selected_mask[indices[retained]] = True
        return selected_mask

    def transform(self, X):
        if not hasattr(self, "support_"):
            raise FeatureSelectionError(
                "The targetless feature selector must be fitted before transform."
            )
        if X.shape[1] != self.n_features_in_:
            raise FeatureSelectionError(
                "The transformed feature count changed after targetless selector fitting."
            )
        return X[:, self.support_]

    def get_support(self, indices: bool = False):
        if not hasattr(self, "support_"):
            raise FeatureSelectionError(
                "The targetless feature selector has not been fitted."
            )
        return self.selected_indices_.copy() if indices else self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        names = self.feature_names_in_ if input_features is None else np.asarray(
            input_features, dtype=object
        )
        if len(names) != self.n_features_in_:
            raise FeatureSelectionError(
                "The transformed feature names do not match targetless selector input."
            )
        return names[self.support_]


def selector_config_dict(config: Any) -> dict[str, Any] | None:
    """Return validated, serialization-safe selector settings or None."""
    if config is None:
        return None
    from app.schemas.feature_selection import FeatureSelectionConfig

    try:
        parsed = FeatureSelectionConfig.model_validate(config)
    except Exception as exc:
        raise FeatureSelectionError(f"Invalid feature-selection configuration: {exc}") from exc
    return parsed.model_dump(exclude_none=True)
