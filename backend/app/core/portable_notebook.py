"""Portable (Colab/Kaggle/local) reproduction notebooks.

The existing generators in :mod:`app.core.code_generator` produce notebooks
that import the Melyron backend checkout. Those cannot run in Google Colab
or Kaggle. This module extends that system — it does not replace it — by
rendering the *same recorded run configuration* into a self-contained
notebook that only needs pandas/numpy/scikit-learn/scipy.

Rules enforced here:
- Only the immutable configuration recorded with the run is embedded.
- No dataset rows, credentials, tokens, or internal URLs are embedded.
- Unknown/unsupported recorded configuration is an explicit error; no
  fallback model or invented preprocessing is substituted.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from app.core.code_generator import _portable_filename, _source_lines

Environment = Literal["download", "colab", "kaggle"]
ENVIRONMENTS: tuple[str, ...] = ("download", "colab", "kaggle")

TASK_TYPES = {
    "classification",
    "regression",
    "clustering",
    "anomaly_detection",
    "dimensionality_reduction",
    "dr_clustering_composite",
}

_SECRET_KEY = re.compile(
    r"(secret|token|password|passwd|credential|api[_-]?key|database[_-]?url|"
    r"redis|dsn|private[_-]?key|authorization|cookie)",
    re.IGNORECASE,
)
_MAX_STRING = 2000
_MAX_ITEMS = 500


class PortableNotebookError(ValueError):
    """Raised when a recorded run cannot be exported faithfully."""

    def __init__(self, message: str, *, code: str = "unsupported_run_configuration"):
        super().__init__(message)
        self.code = code


def sanitize_recorded(value: Any, *, depth: int = 0) -> Any:
    """Drop secret-looking keys, scrub secret values, refuse truncation.

    Silently truncating recorded configuration would train a
    different config in the notebook (CR3-27), so oversized values
    fail the export explicitly.  Signed URLs/secrets inside strings
    are scrubbed even under innocent keys.
    """
    if depth > 8:
        raise PortableNotebookError(
            "Recorded configuration is nested too deeply to export faithfully.")
    if isinstance(value, dict):
        if len(value) > _MAX_ITEMS:
            raise PortableNotebookError(
                "Recorded configuration has too many entries to export faithfully.")
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _SECRET_KEY.search(key_text):
                continue
            cleaned[key_text] = sanitize_recorded(item, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        if len(value) > _MAX_ITEMS:
            raise PortableNotebookError(
                "Recorded configuration list is too long to export faithfully.")
        return [sanitize_recorded(item, depth=depth + 1) for item in value]
    if isinstance(value, str):
        if len(value) > _MAX_STRING:
            raise PortableNotebookError(
                "Recorded configuration string is too long to export faithfully.")
        from app.core.source_url import scrub_sensitive

        return scrub_sensitive(value)
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    text = str(value)
    if len(text) > _MAX_STRING:
        raise PortableNotebookError(
            "Recorded configuration value is too long to export faithfully.")
    from app.core.source_url import scrub_sensitive

    return scrub_sensitive(text)


def _validate_recorded(recorded: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(recorded, dict) or not recorded:
        raise PortableNotebookError(
            "This run has no saved reproducibility configuration, so a "
            "portable notebook cannot be generated without inventing settings.",
            code="missing_reproducibility_metadata",
        )
    task_type = recorded.get("task_type")
    if task_type not in TASK_TYPES:
        raise PortableNotebookError(
            f"Unsupported recorded task type for notebook export: {task_type!r}."
        )
    if task_type in {"classification", "regression"}:
        if not str(recorded.get("target_column") or "").strip():
            raise PortableNotebookError(
                "The recorded target column was not saved with this run.",
                code="missing_reproducibility_metadata",
            )
        if not recorded.get("feature_columns"):
            raise PortableNotebookError(
                "The recorded feature columns were not saved with this "
                "run; using every non-target column could leak.",
                code="missing_reproducibility_metadata",
            )
        split = recorded.get("split") or {}
        if not isinstance(split.get("test_size"), (int, float)) or not isinstance(
            split.get("random_state"), int
        ):
            raise PortableNotebookError(
                "The recorded holdout split was not saved with this run.",
                code="missing_reproducibility_metadata",
            )
    # H1 defense-in-depth: never embed production-refit (all-rows)
    # selection names or a truncated selected-feature list.
    _fs = recorded.get("feature_selection")
    if isinstance(_fs, dict):
        if _fs.get("summary_scope") == "production_refit":
            raise PortableNotebookError(
                "Recorded feature selection is the production refit "
                "on all rows; exporting it would leak holdout "
                "information into the notebook.",
                code="missing_reproducibility_metadata",
            )
        _truncated = _fs.get("selected_feature_names_truncated")
        if isinstance(_truncated, int) and _truncated > 0:
            raise PortableNotebookError(
                "Recorded selected-feature list was truncated; a "
                "partial list cannot reproduce the recorded selection.",
                code="missing_reproducibility_metadata",
            )
    if task_type == "dr_clustering_composite":
        stages = recorded.get("stages")
        if not isinstance(stages, list) or len(stages) != 2:
            raise PortableNotebookError(
                "The recorded composite stages were not saved with this run.",
                code="missing_reproducibility_metadata",
            )
        for stage in stages:
            _validate_model(stage.get("model") if isinstance(stage, dict) else None)
    else:
        _validate_model(recorded.get("model"))
    return sanitize_recorded(recorded)


def _validate_model(model: Any) -> None:
    if not isinstance(model, dict):
        raise PortableNotebookError(
            "The recorded model was not saved with this run; no fallback "
            "model is substituted.",
            code="missing_reproducibility_metadata",
        )
    module = str(model.get("module") or "")
    class_name = str(model.get("class") or "")
    allowed = {
        "sklearn.ensemble", "sklearn.linear_model", "sklearn.svm",
        "sklearn.neighbors", "sklearn.tree", "sklearn.naive_bayes",
        "sklearn.cluster", "sklearn.decomposition", "sklearn.manifold",
        "sklearn.neural_network", "sklearn.discriminant_analysis",
        "sklearn.gaussian_process", "sklearn.mixture",
        "sklearn.covariance", "sklearn.isotonic", "sklearn.kernel_ridge",
        "sklearn.cross_decomposition", "sklearn.random_projection",
    }
    if module not in allowed or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", class_name):
        raise PortableNotebookError(
            f"Recorded estimator {module}.{class_name} is not a supported "
            "scikit-learn estimator for portable notebooks."
        )


def _md_escape(value: Any) -> str:
    text = str(value).replace("\\", "\\\\")
    for char in "`*_[]<>()#|":
        text = text.replace(char, f"\\{char}")
    return text.replace("\r", " ").replace("\n", " ")


def _md(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": _source_lines(source)}


def _code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _source_lines(source),
    }


_ENV_TITLES = {
    "download": "local Jupyter",
    "colab": "Google Colab",
    "kaggle": "Kaggle Notebooks",
}

_SETUP_CELL = '''# Environment setup. Colab and Kaggle preinstall these packages; the
# install line below is only a fallback and needs internet access.
import importlib
import sys

print("Python:", sys.version)
_missing = []
for _pkg in ("numpy", "pandas", "scipy", "sklearn"):
    try:
        _mod = importlib.import_module(_pkg)
        print(_pkg, getattr(_mod, "__version__", "installed"))
    except ImportError:
        _missing.append(_pkg)
if _missing:
    print("Missing packages:", _missing)
    print("If internet is available, run: %pip install -q numpy pandas scipy scikit-learn")
    print("On Kaggle, enable Internet in Settings first; otherwise use the preinstalled versions.")
'''

_RUNTIME_CODE = r'''
import importlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, MaxAbsScaler, MinMaxScaler, OneHotEncoder, StandardScaler

RECORDED = json.loads(__RECORDED_JSON__)
EXPECTED_DATASET_FILENAME = __DATASET_FILENAME__
ENVIRONMENT = __ENVIRONMENT__


def _read_dataset(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported dataset file type: {suffix}. Use the original CSV/TSV/JSON/Excel file.")


def load_dataset():
    override = os.environ.get("MELYRON_DATASET_PATH")
    if override:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(f"MELYRON_DATASET_PATH does not exist: {path}")
        return _read_dataset(path), path
    if ENVIRONMENT == "colab":
        local = Path(EXPECTED_DATASET_FILENAME)
        if local.is_file():
            return _read_dataset(local), local
        try:
            from google.colab import files
        except ImportError:
            raise FileNotFoundError(
                f"Dataset {EXPECTED_DATASET_FILENAME!r} was not found. Upload it with the "
                "Colab Files panel, or set MELYRON_DATASET_PATH to its path. "
                "Optional: mount Google Drive yourself and point MELYRON_DATASET_PATH at the file."
            ) from None
        print(f"Choose the original dataset file ({EXPECTED_DATASET_FILENAME}) in the upload dialog.")
        uploaded = files.upload()
        if not uploaded:
            raise FileNotFoundError("No dataset file was uploaded.")
        name = EXPECTED_DATASET_FILENAME if EXPECTED_DATASET_FILENAME in uploaded else next(iter(uploaded))
        return _read_dataset(name), Path(name)
    if ENVIRONMENT == "kaggle":
        # Edit this path after attaching your dataset in the Kaggle Data panel.
        dataset_path = Path("/kaggle/input") / "your-dataset" / EXPECTED_DATASET_FILENAME
        if dataset_path.is_file():
            return _read_dataset(dataset_path), dataset_path
        available = []
        root = Path("/kaggle/input")
        if root.is_dir():
            available = [str(p) for p in sorted(root.rglob("*")) if p.is_file()][:50]
        raise FileNotFoundError(
            "Dataset not attached yet. In Kaggle: Add Input -> upload/attach your dataset, "
            f"then set DATASET_PATH to its file (expected name: {EXPECTED_DATASET_FILENAME}). "
            f"Files currently under /kaggle/input: {available or 'none'}"
        )
    local = Path(EXPECTED_DATASET_FILENAME)
    if not local.is_file():
        raise FileNotFoundError(
            f"Dataset file {EXPECTED_DATASET_FILENAME!r} was not found beside this notebook. "
            "Place the original file there or set MELYRON_DATASET_PATH."
        )
    return _read_dataset(local), local


_TREE_MODELS = {
    "RandomForestClassifier", "RandomForestRegressor",
    "ExtraTreesClassifier", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
    "DecisionTreeClassifier", "DecisionTreeRegressor",
}
_NONNEGATIVE_MODELS = {"ComplementNB"}


def build_preprocessor(frame, config, model_class=None):
    config = config or {}
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])]
    categorical = [c for c in frame.columns if c not in numeric]
    scaling = config.get("scaling", "automatic")
    # CR5: "automatic" mirrors production: MinMax for non-negative-input
    # models (ComplementNB), no scaling for trees, Standard otherwise.
    # Chi2 selection also forces non-negative numeric output.
    fs_method = (RECORDED.get("feature_selection_config") or {}).get("method")
    if config.get("nonnegative_transform") == "minmax" or model_class in _NONNEGATIVE_MODELS or fs_method == "chi2":
        scaler = MinMaxScaler(clip=True)
    elif scaling == "none" or (scaling == "automatic" and model_class in _TREE_MODELS):
        scaler = "passthrough"
    else:
        scaler = StandardScaler()
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("replace_infinity", FunctionTransformer(
                lambda values: np.where(np.isfinite(np.asarray(values, dtype=float)), np.asarray(values, dtype=float), np.nan),
                feature_names_out="one-to-one", validate=False,
            )),
            ("imputer", SimpleImputer(
                strategy=config.get("numeric_imputation", "median"),
                fill_value=config.get("numeric_fill_value") if config.get("numeric_imputation") == "constant" else None,
                add_indicator=bool(config.get("numeric_missing_indicator", False)),
                keep_empty_features=True,
            )),
            ("scaler", scaler),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(
                strategy=config.get("categorical_imputation", "most_frequent"),
                fill_value=config.get("categorical_fill_value") if config.get("categorical_imputation") == "constant" else None,
                add_indicator=bool(config.get("categorical_missing_indicator", False)),
                keep_empty_features=True,
            )),
            ("encoder", OneHotEncoder(
                handle_unknown=config.get("categorical_unknown_handling", "infrequent_if_exist"),
                sparse_output=True,
                min_frequency=config.get("rare_threshold", 0.05),
                max_categories=config.get("max_categories", 50),
            )),
        ]), categorical))
    if not transformers:
        raise ValueError("No usable feature columns remain.")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)


def drop_constant_and_duplicate(frame):
    import re as _re

    kept, seen = [], []
    for column in frame.columns:
        values = frame[column]
        if values.nunique(dropna=False) <= 1:
            continue
        # CR5/CR6: mirror production identifier dropping.
        tokens = set(_re.findall(r"[a-z0-9]+", str(column).casefold()))
        unique_count = int(values.nunique(dropna=True))
        if tokens & {"id", "uuid", "guid", "key", "index", "identifier"} and (
            unique_count > 50
            or (len(values) >= 20 and unique_count / max(1, len(values)) >= 0.9)
        ):
            print(f"Dropping identifier-like column: {column}")
            continue
        if any(values.equals(prior) for prior in seen):
            continue
        seen.append(values)
        kept.append(column)
    if not kept:
        raise ValueError("No usable feature columns remain after constant/duplicate removal.")
    return frame[kept]


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def select_features(matrix, names, y, config, expected_names, task_type):
    """Refit the recorded selector, or apply the recorded selected names."""
    names = list(names)
    if expected_names:
        missing = [n for n in expected_names if n not in names]
        if missing:
            raise RuntimeError(
                f"Recorded selected features are missing after preprocessing: {missing}. "
                "Use the exact original dataset and compatible library versions."
            )
        idx = [names.index(n) for n in expected_names]
        print(f"Feature selection: applied {len(idx)} recorded selected features.")
        return matrix[:, idx], list(expected_names)
    if not config:
        print("Feature selection: none recorded; baseline features used.")
        return matrix, names
    method = config.get("method")
    top_k = config.get("top_k")
    min_features = int(config.get("min_features") or 1)
    dense = _dense(matrix).astype(float)
    scores = None
    if method == "variance_filter":
        # Backend semantics (ML-5): the threshold applies to raw
        # (preprocessed-matrix) variance; only the ranking score is the
        # scale-free normalized variance.
        _means = np.nanmean(dense, axis=0)
        _vars = np.nanvar(dense, axis=0)
        scores = np.divide(_vars, _vars + _means ** 2, out=np.zeros_like(_vars), where=(_vars + _means ** 2) > 0)
        threshold = float(config.get("threshold") or 0.0)
        keep = [i for i, v in enumerate(_vars) if v > threshold]
    elif method == "correlation_filter":
        threshold = float(config.get("threshold") or 0.95)
        corr = np.nan_to_num(np.atleast_2d(np.corrcoef(dense, rowvar=False)))
        # Rank like production: max one-vs-rest |correlation| for
        # multiclass (label-permutation invariant, ML-3), plain
        # |correlation with target| for binary/regression.
        _centered = dense - dense.mean(axis=0)
        _feature_norm = np.sqrt(np.sum(_centered ** 2, axis=0))
        if y is not None and task_type == "classification" and len(np.unique(np.asarray(y))) > 2:
            scores = np.zeros(dense.shape[1])
            for _label in np.unique(np.asarray(y)):
                _indicator = (np.asarray(y) == _label).astype(float)
                _ic = _indicator - _indicator.mean()
                _denom = _feature_norm * np.sqrt(np.sum(_ic ** 2))
                scores = np.maximum(scores, np.abs(np.divide(
                    _centered.T @ _ic, _denom,
                    out=np.zeros(dense.shape[1]), where=_denom > 0)))
        elif y is not None and np.asarray(y).dtype.kind in "biuf":
            yv = np.asarray(y, dtype=float)
            yc = yv - yv.mean()
            denom = _feature_norm * np.sqrt(np.sum(yc ** 2))
            scores = np.abs(np.divide(_centered.T @ yc, denom, out=np.zeros(dense.shape[1]), where=denom > 0))
        else:
            _means = dense.mean(axis=0)
            _vars = dense.var(axis=0)
            scores = np.divide(_vars, _vars + _means ** 2, out=np.zeros_like(_vars), where=(_vars + _means ** 2) > 0)
        keep = []
        for i in sorted(range(dense.shape[1]), key=lambda j: (-scores[j], j)):
            if all(abs(corr[i, j]) < threshold for j in keep):
                keep.append(i)
        keep.sort()
    elif method in {"mutual_information", "univariate_test", "chi2", "extra_trees", "l1_model", "rfe", "sfs"}:
        if y is None:
            raise ValueError(f"Selector {method} needs a target and cannot run targetless.")
        from sklearn.feature_selection import (
            RFE, SelectKBest, SequentialFeatureSelector, chi2, f_classif, f_regression,
            mutual_info_classif, mutual_info_regression,
        )
        k = int(top_k or min_features)
        if method == "mutual_information":
            fn = mutual_info_classif if task_type == "classification" else mutual_info_regression
            discrete = np.array([
                len(np.unique(dense[:, j])) <= 20 for j in range(dense.shape[1])
            ])
            selector = SelectKBest(lambda X, yy: fn(X, yy, discrete_features=discrete, random_state=RECORDED.get("seed", 42)), k=k)
        elif method == "univariate_test":
            selector = SelectKBest(f_classif if task_type == "classification" else f_regression, k=k)
        elif method == "chi2":
            selector = SelectKBest(chi2, k=k)
        elif method == "extra_trees":
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
            est_cls = ExtraTreesClassifier if task_type == "classification" else ExtraTreesRegressor
            est = est_cls(
                n_estimators=int(config.get("n_estimators") or 50), max_depth=12,
                random_state=RECORDED.get("seed", 42), n_jobs=1,
                **({"class_weight": "balanced"} if task_type == "classification" else {}),
            )
            est.fit(dense, y)
            scores = np.asarray(est.feature_importances_, dtype=float)
            keep = list(np.argsort(scores)[::-1][:k])
            keep.sort()
            print(f"Feature selection ({method}): kept {[names[i] for i in keep]}")
            return matrix[:, keep], [names[i] for i in keep]
        elif method == "l1_model":
            # Mirror production L1: MaxAbs scaling, liblinear, defaults
            # C=1.0 / alpha=0.01, standardized regression target.
            scaled = MaxAbsScaler().fit_transform(dense)
            if task_type == "classification":
                from sklearn.linear_model import LogisticRegression
                est = LogisticRegression(penalty="l1", solver="liblinear", C=float(config.get("C") or 1.0), max_iter=int(config.get("max_iter") or 1000), random_state=RECORDED.get("seed", 42))
                est.fit(scaled, y)
            else:
                from sklearn.linear_model import Lasso
                yv = np.asarray(y, dtype=float)
                standardized = (yv - yv.mean()) / (yv.std() or 1.0)
                est = Lasso(alpha=float(config.get("alpha") or 0.01), max_iter=int(config.get("max_iter") or 5000))
                est.fit(scaled, standardized)
            coef = np.asarray(est.coef_, dtype=float)
            scores = np.max(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
            keep = list(np.argsort(scores)[::-1][:k])
            keep.sort()
            print(f"Feature selection ({method}): kept {[names[i] for i in keep]}")
            return matrix[:, keep], [names[i] for i in keep]
        elif method in {"rfe", "sfs"}:
            # Mirror production linear internal estimators (not forests).
            from sklearn.linear_model import LogisticRegression, Ridge
            if task_type == "classification":
                est = LogisticRegression(
                    penalty="l2",
                    solver="liblinear" if method == "rfe" else "lbfgs",
                    C=1.0, max_iter=1000,
                    random_state=RECORDED.get("seed", 42),
                )
            else:
                est = Ridge(alpha=1.0, solver="auto" if method == "rfe" else "lsqr", max_iter=1000)
            dense = MaxAbsScaler().fit_transform(dense)
            if method == "rfe":
                step = config.get("step") or 1
                selector = RFE(est, n_features_to_select=k, step=int(step) if float(step) >= 1 else float(step))
            else:
                selector = SequentialFeatureSelector(est, n_features_to_select=k, direction=config.get("direction") or "forward")
        selector.fit(dense, y)
        keep = list(np.where(selector.get_support())[0])
        print(f"Feature selection ({method}): kept {[names[i] for i in keep]}")
        return matrix[:, keep], [names[i] for i in keep]
    else:
        raise ValueError(f"Unsupported recorded feature-selection method: {method!r}")
    if top_k:
        ranked = sorted(keep, key=lambda i: scores[i], reverse=True)[: int(top_k)]
        keep = sorted(ranked)
    if len(keep) < min_features:
        ranked = list(np.argsort(scores)[::-1][:min_features])
        keep = sorted(ranked)
    print(f"Feature selection ({method}): kept {[names[i] for i in keep]}")
    return matrix[:, keep], [names[i] for i in keep]


def make_estimator(model_record):
    allowed_modules = {
        "sklearn.ensemble", "sklearn.linear_model", "sklearn.svm",
        "sklearn.neighbors", "sklearn.tree", "sklearn.naive_bayes",
        "sklearn.cluster", "sklearn.decomposition", "sklearn.manifold",
        "sklearn.neural_network", "sklearn.discriminant_analysis",
        "sklearn.gaussian_process", "sklearn.mixture",
        "sklearn.covariance", "sklearn.isotonic", "sklearn.kernel_ridge",
        "sklearn.cross_decomposition", "sklearn.random_projection",
    }
    if model_record["module"] not in allowed_modules:
        raise ValueError(
            f"Recorded estimator module is not allowlisted: {model_record['module']}")
    module = importlib.import_module(model_record["module"])
    cls = getattr(module, model_record["class"])
    params = dict(model_record.get("params") or {})
    accepted = set(inspect.signature(cls.__init__).parameters)
    dropped = [k for k in params if k not in accepted]
    if dropped:
        raise ValueError(
            f"Parameters not accepted by this library version: {dropped}; "
            "refusing to train a different configuration.")
    return cls(**{k: v for k, v in params.items() if k in accepted})


def prepare_features(frame, fit_frame=None):
    """Fit preprocessing on fit_frame (training rows) and transform frame."""
    config = RECORDED.get("preprocessing_config") or {}
    base = drop_constant_and_duplicate(fit_frame if fit_frame is not None else frame)
    model_class = (RECORDED.get("model") or {}).get("class")
    preprocessor = build_preprocessor(base, config, model_class=model_class)
    preprocessor.fit(base)
    names = [str(n) for n in preprocessor.get_feature_names_out()]
    # ColumnTransformer prefixes names with num__/cat__; strip for readability
    # only when the recorded selected names use the unprefixed form.
    expected = (RECORDED.get("feature_selection") or {}).get("selected_feature_names")
    if expected and not set(expected) <= set(names):
        stripped = [n.split("__", 1)[1] if "__" in n else n for n in names]
        if set(expected) <= set(stripped):
            names = stripped
    return preprocessor, names, list(base.columns)
'''


def _training_cell(task_type: str) -> str:
    if task_type in {"classification", "regression"}:
        return '''# Training: recreate the recorded holdout split, fit preprocessing and
# feature selection on training rows only, then train the recorded model.
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

target = RECORDED["target_column"]
work = df.dropna(subset=[target]).reset_index(drop=True)
feature_columns = RECORDED.get("feature_columns")
if not feature_columns:
    raise KeyError("Recorded feature columns are missing; refusing to use every non-target column.")
missing = [c for c in feature_columns if c not in work.columns]
if missing:
    raise KeyError(f"Recorded feature columns are missing from the dataset: {missing}")
# Mirror backend exact-duplicate removal before splitting (ML-5), over
# the recorded feature columns + target (backend dedupes its full
# cleaned frame; see known differences).
_before_dedupe = len(work)
work = work.drop_duplicates(
    subset=[*feature_columns, target]).reset_index(drop=True)
if len(work) < _before_dedupe:
    print(f"Removed {_before_dedupe - len(work)} exact duplicate rows "
          "before splitting, as in the backend.")
X = work[feature_columns]
y = work[target]
split = RECORDED["split"]
stratify = y if RECORDED["task_type"] == "classification" and y.value_counts().min() >= 2 else None
import math as _math

_test_rows = split.get("test_rows")
_test_count = int(_test_rows) if _test_rows else max(2, _math.ceil(len(X) * float(split["test_size"])))
# Parity: identical-feature rows stay on one side of the holdout,
# as in the backend grouped holdout (duplicate groups never straddle).
_group_ids = pd.util.hash_pandas_object(X, index=False).to_numpy()
if len(set(_group_ids.tolist())) != len(_group_ids):
    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
    _candidates = []
    if stratify is not None:
        _folds = int(min(len(set(_group_ids.tolist())),
                         int(y.value_counts().min()),
                         max(2, round(len(X) / max(1, _test_count)))))
        if _folds >= 2:
            _candidates.extend(
                _test for _tr, _test in StratifiedGroupKFold(
                    n_splits=_folds, shuffle=True,
                    random_state=int(split["random_state"]),
                ).split(X, y, _group_ids))
    _candidates.extend(
        _test for _tr, _test in GroupShuffleSplit(
            n_splits=50, test_size=_test_count / len(X),
            random_state=int(split["random_state"]),
        ).split(X, y, _group_ids))
    _usable = [c for c in _candidates if 0 < len(c) < len(X)]
    if not _usable:
        raise ValueError("Duplicate-feature groups prevent a leakage-safe holdout.")
    _test_idx = sorted(min(_usable, key=lambda c: abs(len(c) - _test_count)).tolist())
    _train_idx = [i for i in range(len(X)) if i not in set(_test_idx)]
    X_train, X_test = X.iloc[_train_idx], X.iloc[_test_idx]
    y_train, y_test = y.iloc[_train_idx], y.iloc[_test_idx]
    print("Duplicate-feature groups kept together in the holdout split.")
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=_test_count,
        random_state=int(split["random_state"]), stratify=stratify,
    )
if RECORDED["task_type"] == "classification" and not pd.api.types.is_numeric_dtype(y):
    # Label universe from training rows only, as in the backend (ML-5);
    # a holdout-only class is an explicit error, not silently encoded
    # from the full label set.
    encoder = LabelEncoder().fit(y_train)
    _unseen = sorted(set(y_test.unique()) - set(encoder.classes_))
    if _unseen:
        raise ValueError(
            f"Holdout contains label(s) absent from training rows: "
            f"{_unseen}; the backend label encoder is fitted on training "
            "rows only, so this split cannot be evaluated faithfully.")
    y_train = pd.Series(encoder.transform(y_train), index=y_train.index)
    y_test = pd.Series(encoder.transform(y_test), index=y_test.index)

preprocessor, transformed_names, kept_columns = prepare_features(X_train, fit_frame=X_train)
X_train_t = preprocessor.transform(X_train[kept_columns])
X_test_t = preprocessor.transform(X_test[kept_columns])
expected_selected = (RECORDED.get("feature_selection") or {}).get("selected_feature_names")
X_train_s, selected_names = select_features(
    X_train_t, transformed_names, np.asarray(y_train),
    RECORDED.get("feature_selection_config"), expected_selected, RECORDED["task_type"],
)
# Apply the same column choice to the holdout by name.
_idx = [transformed_names.index(n) for n in selected_names]
X_test_s = X_test_t[:, _idx]

model = make_estimator(RECORDED["model"])
if RECORDED["task_type"] == "classification":
    # Mirror backend imbalance handling (ML-5): class_weight="balanced"
    # for estimators that support it when training labels are imbalanced
    # (ratio >= 3 or minority share below 80% of the uniform share);
    # no resampling.
    _counts = pd.Series(np.asarray(y_train)).value_counts()
    if len(_counts) >= 2 and _counts.iloc[-1] > 0:
        _ratio = float(_counts.iloc[0] / _counts.iloc[-1])
        _minority_pct = float(_counts.iloc[-1] / _counts.sum() * 100)
        _uniform_pct = 100.0 / len(_counts)
        if (_ratio >= 3 or _minority_pct < 0.8 * _uniform_pct) and \
                "class_weight" in model.get_params(deep=False):
            model.set_params(class_weight="balanced")
            print("Imbalanced training labels: class_weight='balanced' "
                  "applied, as in the backend.")
model.fit(X_train_s, y_train)
predictions = model.predict(X_test_s)
print("Selected features:", selected_names)
if RECORDED["task_type"] == "classification":
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"F1 (weighted): {f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    _labels = sorted(pd.Series(y_train).unique().tolist(), key=str)
    print(f"F1 (macro, full label universe): {f1_score(y_test, predictions, average='macro', labels=_labels, zero_division=0):.4f}")
    if hasattr(model, "predict_proba"):
        try:
            from sklearn.metrics import average_precision_score as _aps
            _probs = model.predict_proba(X_test_s)
            _classes = list(model.classes_)
            _aps_values = []
            for _label in _labels:
                if _label not in _classes:
                    _aps_values.append(0.0)
                    continue
                _binary = (pd.Series(y_test).to_numpy() == _label).astype(int)
                _aps_values.append(
                    float(_aps(_binary, _probs[:, _classes.index(_label)]))
                    if 0 < _binary.sum() < len(_binary) else 0.0)
            print(f"PR-AUC (macro, absent class = 0): {sum(_aps_values) / len(_aps_values):.4f}")
        except Exception as _exc:
            print(f"PR-AUC unavailable: {_exc}")
else:
    print(f"R2: {r2_score(y_test, predictions):.4f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.4f}")
'''
    if task_type == "dr_clustering_composite":
        return '''# Training: shared preparation once, then dimensionality reduction,
# then clustering on the reduced representation (recorded stage order).
from sklearn.metrics import silhouette_score

feature_columns = RECORDED.get("feature_columns") or list(df.columns)
excluded = {RECORDED.get("evaluation_target_column"), RECORDED.get("excluded_session_target_column")}
feature_columns = [c for c in feature_columns if c not in excluded]
missing = [c for c in feature_columns if c not in df.columns]
if missing:
    raise KeyError(f"Recorded feature columns are missing from the dataset: {missing}")
X = df[feature_columns]
preprocessor, transformed_names, kept_columns = prepare_features(X, fit_frame=X)
X_t = preprocessor.transform(X[kept_columns])
expected_selected = (RECORDED.get("feature_selection") or {}).get("selected_feature_names")
X_s, selected_names = select_features(
    X_t, transformed_names, None,
    RECORDED.get("feature_selection_config"), expected_selected, RECORDED["task_type"],
)
reducer = make_estimator(RECORDED["stages"][0]["model"])
reduced = reducer.fit_transform(_dense(X_s))
print(f"Reduced shape: {reduced.shape}")
clusterer = make_estimator(RECORDED["stages"][1]["model"])
labels = clusterer.fit_predict(reduced)
unique = sorted(set(labels.tolist()))
print(f"Clusters: {len(unique)} -> {unique}")
if 1 < len(unique) < len(reduced):
    print(f"Silhouette: {silhouette_score(reduced, labels):.4f}")
'''
    return '''# Training: targetless preparation, recorded feature selection, then the
# recorded estimator. Evaluation/excluded target columns never enter fitting.
from sklearn.metrics import silhouette_score

feature_columns = RECORDED.get("feature_columns") or list(df.columns)
excluded = {RECORDED.get("evaluation_target_column"), RECORDED.get("excluded_session_target_column")}
feature_columns = [c for c in feature_columns if c not in excluded]
missing = [c for c in feature_columns if c not in df.columns]
if missing:
    raise KeyError(f"Recorded feature columns are missing from the dataset: {missing}")
X = df[feature_columns]
preprocessor, transformed_names, kept_columns = prepare_features(X, fit_frame=X)
X_t = preprocessor.transform(X[kept_columns])
expected_selected = (RECORDED.get("feature_selection") or {}).get("selected_feature_names")
X_s, selected_names = select_features(
    X_t, transformed_names, None,
    RECORDED.get("feature_selection_config"), expected_selected, RECORDED["task_type"],
)
model = make_estimator(RECORDED["model"])
task = RECORDED["task_type"]
if task == "clustering":
    labels = model.fit_predict(_dense(X_s))
    unique = sorted(set(labels.tolist()))
    print(f"Clusters: {len(unique)} -> {unique}")
    if 1 < len(unique) < X_s.shape[0]:
        print(f"Silhouette: {silhouette_score(_dense(X_s), labels):.4f}")
elif task == "anomaly_detection":
    labels = model.fit_predict(_dense(X_s))
    anomalies = int((labels == -1).sum())
    print(f"Anomalies: {anomalies} of {len(labels)} ({anomalies / max(1, len(labels)):.2%})")
    if hasattr(model, "decision_function"):
        scores = model.decision_function(_dense(X_s))
        print(f"Decision score range: {float(np.min(scores)):.4f} .. {float(np.max(scores)):.4f}")
elif task == "dimensionality_reduction":
    reduced = model.fit_transform(_dense(X_s))
    print(f"Reduced shape: {reduced.shape}")
    ratio = getattr(model, "explained_variance_ratio_", None)
    if ratio is not None:
        print(f"Explained variance ratio: {np.round(ratio, 4).tolist()} (total {float(np.sum(ratio)):.4f})")
else:
    raise ValueError(f"Unsupported task type: {task}")
'''


def build_portable_notebook(
    *,
    environment: Environment,
    run_id: str,
    dataset_filename: str,
    recorded: dict[str, Any],
) -> dict[str, Any]:
    """Render a self-contained notebook for one recorded run."""
    if environment not in ENVIRONMENTS:
        raise PortableNotebookError(f"Unsupported notebook environment: {environment!r}.")
    clean = _validate_recorded(recorded)
    # CR5: group/time holdouts cannot be recreated by this approximate
    # notebook; refuse explicitly instead of silently splitting randomly
    # and leaking the split column as a predictor.
    _split = clean.get("split") or {}
    _controls = clean.get("training_controls") or {}
    _strategy = _controls.get("split_strategy") or _split.get("strategy")
    _method = str(_split.get("method") or "")
    if _strategy in {"group", "time"} or _method in {"group_holdout", "time_holdout"}:
        raise PortableNotebookError(
            "This run used a group/time holdout split, which the portable "
            "notebook cannot recreate faithfully; use the backend "
            "reproduction notebook instead of an approximate random split.",
            code="unsupported_split_strategy",
        )
    clean.setdefault("run_id", str(run_id))
    expected_filename = _portable_filename(dataset_filename)
    task_type = clean["task_type"]
    env_title = _ENV_TITLES[environment]

    handoff = {
        "download": "Run it in any Jupyter environment with the original dataset beside it.",
        "colab": (
            "This file was downloaded to your device; it was **not** sent to "
            "Google automatically. In Colab choose File → Upload notebook, "
            "select this file, then run the dataset-loading cell and upload "
            "the original dataset when asked."
        ),
        "kaggle": (
            "This file was downloaded to your device; it was **not** sent to "
            "Kaggle automatically. In Kaggle Notebooks import this file, "
            "attach your dataset with Add Input, then set the dataset path "
            "in the loading cell."
        ),
    }[environment]

    fs = clean.get("feature_selection") or {}
    fs_config = clean.get("feature_selection_config")
    fs_lines = ["## Feature selection (recorded with the run)", ""]
    if fs_config:
        fs_lines.append(
            f"- Applied selector: `{fs_config.get('method')}` with recorded "
            f"parameters `{json.dumps(fs_config, sort_keys=True)}`."
        )
    elif fs.get("enabled"):
        fs_lines.append(f"- Applied selector: `{fs.get('method')}` (recorded summary).")
    else:
        fs_lines.append("- No selector was applied; the baseline pipeline is reproduced.")
    for label, key in (
        ("Source", "source"),
        ("Decision reason", "decision_reason"),
        ("Policy version", "policy_version"),
        ("Benchmark ID", "benchmark_id"),
        ("Benchmark fingerprint", "benchmark_fingerprint"),
    ):
        if fs.get(key) is not None:
            fs_lines.append(f"- {label}: `{fs[key]}`")
    if fs.get("selected_feature_names"):
        fs_lines.append(f"- Selected features: `{fs['selected_feature_names']}`")
    if fs.get("excluded_feature_names"):
        fs_lines.append(f"- Excluded features: `{fs['excluded_feature_names']}`")
    if fs.get("fallback"):
        fs_lines.append(f"- Recorded fallback: `{json.dumps(fs['fallback'], sort_keys=True)}`")

    runtime = (
        _RUNTIME_CODE.replace(
            "__RECORDED_JSON__",
            json.dumps(json.dumps(clean, ensure_ascii=False, sort_keys=True), ensure_ascii=False),
        )
        .replace("__DATASET_FILENAME__", json.dumps(expected_filename, ensure_ascii=False))
        .replace("__ENVIRONMENT__", json.dumps(environment))
    )

    # CR5: known differences for this run, stated up front.
    _fs_method = (clean.get("feature_selection_config") or {}).get("method")
    _model_class = (clean.get("model") or {}).get("class")
    differences = [
        "Preprocessing is simplified: date expansion, numeric-string "
        "detection, column-name cleaning, and load-time row sampling from "
        "the backend are not recreated; identifier dropping, infinity "
        "handling, imputation, one-hot encoding, and model-aware scaling "
        "are mirrored.",
        "The holdout is recreated from the recorded seed and test size "
        "(recorded test row count when available); the backend's "
        "task-inference probe partition is not recreated, so exact "
        "holdout rows can differ.",
    ]
    if task_type in {"classification", "regression"}:
        # ML-5: disclose every remaining tabular divergence up front.
        differences.extend([
            "Exact duplicate rows are removed before splitting, as in "
            "the backend, but over the recorded feature columns + "
            "target only; the backend dedupes its full cleaned frame, "
            "so duplicate counts can differ when non-feature columns "
            "distinguish otherwise identical rows.",
            "The backend refits its delivered production pipeline "
            "(preprocessing + selector + model) on all rows after "
            "holdout evaluation; this notebook trains on the training "
            "partition only and reports holdout metrics, so its fitted "
            "model is not the delivered all-rows refit.",
            "Feature selection is refit once on this notebook's "
            "training partition (recorded selected names are applied "
            "when saved); the backend also refits the selector inside "
            "each CV fold and again in the all-rows production refit.",
            "Selector semantics mirror the backend: variance "
            "filtering thresholds raw variance of the preprocessed "
            "matrix while ranking by scale-free normalized variance, "
            "and correlation filtering ranks multiclass features by "
            "max one-vs-rest |correlation| (binary/regression by "
            "|correlation with the target|); both operate on this "
            "notebook's simplified preprocessing and training rows.",
        ])
    if task_type == "classification":
        differences.extend([
            "Imbalanced training labels get class_weight='balanced' "
            "for estimators that support it (backend rule: ratio >= 3 "
            "or minority share below 80% of uniform; no resampling), "
            "computed on this notebook's training partition, which "
            "can differ from the backend partition.",
            "The label encoder is fitted on training rows only, as in "
            "the backend; a holdout-only label fails explicitly "
            "instead of being encoded from the full label universe.",
        ])
    if _fs_method in {"rfe", "sfs", "l1_model", "extra_trees", "mutual_information", "correlation_filter"}:
        differences.append(
            f"The {_fs_method} selector mirrors the production estimator "
            "family and defaults, but convergence retries, budgets, and "
            "fold-internal refits are not recreated; selected features "
            "can differ (recorded selected names are applied when saved)."
        )
    if _model_class == "ComplementNB":
        differences.append(
            "ComplementNB uses MinMax(clip) numeric scaling here, as in "
            "production automatic scaling."
        )
    differences_md = (
        "## Approximate retraining — known differences\n\n"
        "This portable notebook is an **approximate retraining** from the "
        "recorded configuration, not an exact reproduction. Metrics and "
        "selections can differ from the recorded run for these known "
        "reasons:\n\n"
        + "\n".join(f"- {item}" for item in differences)
    )

    cells = [
        _md(
            f"# Melyron approximate retraining — {env_title}\n\n"
            f"- Run ID: `{_md_escape(run_id)}`\n"
            f"- Task: `{_md_escape(task_type)}`\n"
            f"- Original dataset file: `{_md_escape(expected_filename)}`\n\n"
            "This notebook approximately retrains the recorded run from "
            "its saved configuration only (see known differences below). "
            "It does not contain your dataset, "
            "credentials, or any Melyron server access, and it does not "
            "need the Melyron backend.\n\n"
            f"{handoff}"
        ),
        _md(differences_md),
        _md(
            "## Run information\n\n"
            "The next cells load the recorded configuration, validate the "
            "dataset you provide, refit preprocessing and feature selection "
            "on training rows only (supervised) and train the recorded "
            "model. Floating-point results can differ slightly across "
            "library versions; versions and seeds are printed for comparison."
        ),
        _code(_SETUP_CELL),
        _code(runtime),
        _md(
            "## Dataset loading\n\n"
            "Provide the **original** dataset file yourself. Nothing was "
            "uploaded automatically; a different file will not reproduce "
            "the recorded run."
        ),
        _code(
            "df, dataset_path = load_dataset()\n"
            "print(f'Loaded {dataset_path}: shape={df.shape}')\n"
            "print(df.dtypes.to_string())\n"
            "df.head()\n"
        ),
        _md(
            "## Data validation\n\n"
            "Recorded columns are checked before training; missing columns "
            "fail with a clear error instead of silently changing the run."
        ),
        _code(
            "required = RECORDED.get('feature_columns') or []\n"
            "if RECORDED.get('target_column'):\n"
            "    required = [*required, RECORDED['target_column']]\n"
            "missing_columns = [c for c in required if c not in df.columns]\n"
            "if missing_columns:\n"
            "    raise KeyError(f'Recorded columns missing from dataset: {missing_columns}')\n"
            "print(f'Rows: {len(df)}, columns: {len(df.columns)}, missing cells: {int(df.isna().sum().sum())}')\n"
        ),
        _md("\n".join(fs_lines)),
        _md(
            "## Preprocessing, model configuration, training and evaluation\n\n"
            "Preprocessing approximates the recorded configuration "
            "(imputation, encoding, model-aware scaling; see known "
            "differences). The estimator class and parameters are the "
            "recorded ones; parameters unknown to your library version are "
            "reported and dropped, never silently replaced with another model."
        ),
        _code(_training_cell(task_type)),
        _md(
            "## Results and reproducibility metadata\n\n"
            "Compare the metrics above with the Melyron run. Differences "
            "can come from the known approximations listed at the top and "
            "from library versions; a very large difference usually means "
            "a different dataset file was provided."
        ),
        _code(
            "import platform\n"
            "import sklearn\n"
            "print(json.dumps({\n"
            "    'run_id': RECORDED.get('run_id'),\n"
            "    'task_type': RECORDED.get('task_type'),\n"
            "    'environment': ENVIRONMENT,\n"
            "    'python': platform.python_version(),\n"
            "    'pandas': pd.__version__,\n"
            "    'numpy': np.__version__,\n"
            "    'scikit_learn': sklearn.__version__,\n"
            "    'seed': RECORDED.get('seed'),\n"
            "    'feature_selection_config': RECORDED.get('feature_selection_config'),\n"
            "}, indent=2, sort_keys=True))\n"
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "melyron": {
                "run_id": str(run_id),
                "task_type": task_type,
                "environment": environment,
                "portable": True,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ---------------------------------------------------------------------------
# Image classification reproduction notebooks (Phase 9)
#
# Same rules as the tabular builder: only the configuration recorded with
# the run is embedded; no dataset images, credentials, tokens, or server
# paths.  The user supplies the original folder-per-class dataset (or its
# ZIP) explicitly in Colab/Kaggle/local Jupyter; nothing is uploaded by
# Melyron.  The split/preprocessing/training code below mirrors the
# backend contracts (deterministic stratified duplicate-grouped splits,
# eval transform == inference transform, state_dict checkpoint).
# ---------------------------------------------------------------------------

_IMAGE_SETUP_CELL = '''# Environment setup. Colab and Kaggle preinstall torch/torchvision;
# the install line below is only a fallback and needs internet access.
import importlib
import sys

print("Python:", sys.version)
_missing = []
for _pkg in ("torch", "torchvision", "PIL", "numpy"):
    try:
        _mod = importlib.import_module(_pkg)
        print(_pkg, getattr(_mod, "__version__", "installed"))
    except ImportError:
        _missing.append(_pkg)
if _missing:
    print("Missing packages:", _missing)
    print("If internet is available, run:")
    print("%pip install -q torch torchvision pillow numpy --index-url https://download.pytorch.org/whl/cpu")
    print("On Kaggle, enable Internet in Settings first; otherwise use the preinstalled versions.")
'''

_IMAGE_RUNTIME_CODE = r'''
import hashlib
import json
import math
import os
import random
import zipfile
from pathlib import Path

RECORDED = json.loads(__RECORDED_JSON__)
CONFIG = RECORDED["config"]
CLASS_NAMES = list(CONFIG["class_names"])
EXPECTED_FINGERPRINT = CONFIG.get("dataset_fingerprint")
ENVIRONMENT = __ENVIRONMENT__
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Set this to your dataset folder (one subfolder per class) or to the
# original ZIP file.  Nothing was uploaded automatically.
DATASET_PATH = os.environ.get("MELYRON_IMAGE_DATASET_ROOT", "")


def seed_everything(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def select_device(requested):
    import torch

    if requested == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        print("Recorded device was CUDA but it is unavailable here; falling back to CPU.")
        return "cpu"
    if requested == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _class_dirs(root):
    return sorted(
        [p for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith(".")],
        key=lambda p: p.name,
    )


def _extract_zip_safely(candidate):
    import tempfile

    extracted = Path(tempfile.mkdtemp(prefix="melyron-dataset-"))
    max_entries, max_total, max_ratio = 50000, 2 * 1024**3, 200
    with zipfile.ZipFile(candidate) as bundle:
        infos = bundle.infolist()
        if len(infos) > max_entries:
            raise ValueError("Dataset ZIP has too many entries.")
        total = sum(info.file_size for info in infos)
        compressed = sum(info.compress_size for info in infos) or 1
        if total > max_total or total / compressed > max_ratio:
            raise ValueError("Dataset ZIP exceeds extraction limits.")
        written = 0
        for info in infos:
            target = (extracted / info.filename).resolve()
            if extracted.resolve() not in target.parents and target != extracted.resolve():
                raise ValueError(f"Unsafe ZIP entry: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Stream with a running total so a lying header cannot
            # exceed the cap during extraction (L-06).
            with bundle.open(info) as source, target.open("wb") as sink:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_total:
                        raise ValueError(
                            "Dataset ZIP exceeds extraction limits."
                        )
                    sink.write(chunk)
    return extracted


def _find_dataset_root():
    candidates = []
    if DATASET_PATH:
        candidates.append(Path(DATASET_PATH))
    candidates += [Path("dataset"), Path("data")]
    if ENVIRONMENT == "kaggle":
        kaggle_input = Path("/kaggle/input")
        if kaggle_input.is_dir():
            candidates += sorted(p for p in kaggle_input.iterdir() if p.is_dir())
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.casefold() == ".zip":
            candidate = _extract_zip_safely(candidate)
        if not candidate.is_dir():
            continue
        # Accept class folders, split/class folders, a wrapper, or a
        # labels manifest anywhere at the top two levels (CR3-08).
        roots = [candidate] + _class_dirs(candidate)
        for root in roots:
            names = {p.name for p in _class_dirs(root)}
            if names & set(CLASS_NAMES) or names & {"train", "val", "test", "valid", "validation"}:
                return root
            if (root / "labels.csv").is_file() or (root / "labels.tsv").is_file():
                return root
    raise FileNotFoundError(
        "Dataset not found. Set DATASET_PATH (or the "
        "MELYRON_IMAGE_DATASET_ROOT environment variable) to the folder "
        f"containing one subfolder per class: {CLASS_NAMES}, split "
        "folders, or a labels.csv manifest. In Colab upload the "
        "original ZIP/folder first; on Kaggle use Add Input and point "
        "DATASET_PATH at /kaggle/input/<dataset>."
    )


def _average_hash(path):
    """64-bit average hash mirroring backend ingestion (near-duplicates)."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            gray = convert_to_rgb(image).convert("L").resize((8, 8))
            pixels = list(gray.tobytes())
        avg = sum(pixels) / len(pixels)
        bits = "".join("1" if p >= avg else "0" for p in pixels)
        return f"{int(bits, 2):016x}"
    except Exception:
        return None


def discover_dataset():
    root = _find_dataset_root()
    items = []
    split_tokens = {"train": "train", "training": "train", "val": "val",
                    "valid": "val", "validation": "val", "test": "test"}
    manifest = next((root / n for n in ("labels.csv", "labels.tsv")
                     if (root / n).is_file()), None)
    entries = []  # (path, class_name, source_split)
    if manifest is not None:
        import csv as _csv

        delimiter = "\t" if manifest.suffix == ".tsv" else ","
        with manifest.open(newline="", encoding="utf-8-sig") as handle:
            for row in _csv.DictReader(handle, delimiter=delimiter):
                lowered = {str(k).casefold(): v for k, v in row.items() if k}
                rel = lowered.get("path") or lowered.get("filename") or lowered.get("file")
                label = lowered.get("label") or lowered.get("class") or lowered.get("class_name")
                if not rel or label not in CLASS_NAMES:
                    continue
                entries.append((root / rel, label,
                                split_tokens.get(str(lowered.get("split", "")).casefold())))
    else:
        for path in sorted(root.rglob("*"), key=lambda p: str(p)):
            if not path.is_file() or path.suffix.casefold() not in IMAGE_EXTENSIONS:
                continue
            parts = path.relative_to(root).parts[:-1]
            class_name = next((p for p in reversed(parts) if p in CLASS_NAMES), None)
            if class_name is None:
                continue
            source_split = next(
                (split_tokens[p.casefold()] for p in parts
                 if p.casefold() in split_tokens), None)
            entries.append((path, class_name, source_split))
    seen = {}
    for path, class_name, source_split in entries:
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = (class_name, digest)
        if key in seen:
            continue  # within-class duplicates stored once, as recorded
        seen[key] = True
        items.append({
            "relative_path": str(path.relative_to(root)),
            "class_name": class_name,
            "sha256": digest,
            "path": str(path),
            "source_split": source_split,
            "phash": _average_hash(path),
        })
    if not items:
        raise ValueError(f"No images found under {root} for classes {CLASS_NAMES}.")
    fingerprint = hashlib.sha256(
        "".join(
            f"{item['class_name']}\0{item['sha256']}\n"
            for item in sorted(items, key=lambda i: (i["class_name"], i["sha256"]))
        ).encode("utf-8")
    ).hexdigest()
    counts = {name: sum(1 for i in items if i["class_name"] == name) for name in CLASS_NAMES}
    print(f"Dataset root: {root}")
    print(f"Images: {len(items)}  per class: {counts}")
    print(f"Dataset fingerprint: {fingerprint}")
    # Only the content fingerprint (class + content SHA-256) is comparable
    # here; the backend dataset fingerprint also covers source_split and
    # original_path, so comparing against it would always mismatch (ML-1).
    expected = (RECORDED.get("dataset") or {}).get("content_fingerprint")
    if not expected:
        print(
            "WARNING: no recorded content fingerprint was embedded, so "
            "the supplied dataset cannot be verified as the exact "
            "recorded dataset."
        )
    if expected and fingerprint != expected:
        import os as _os

        if _os.environ.get("MELYRON_ALLOW_FINGERPRINT_MISMATCH") != "1":
            raise ValueError(
                "Dataset fingerprint differs from the recorded run "
                f"({expected}); this is not the exact recorded dataset. "
                "Set MELYRON_ALLOW_FINGERPRINT_MISMATCH=1 to train anyway.")
        print("WARNING: fingerprint mismatch explicitly allowed.")
    return items, fingerprint


SPLIT_NAMES = ("train", "val", "test")


def _class_targets(count, ratios):
    positive = [name for name in SPLIT_NAMES if ratios[name] > 0]
    targets = {name: 0 for name in SPLIT_NAMES}
    if count <= 0:
        return targets
    remaining = count
    if count >= len(positive):
        for name in positive:
            targets[name] = 1
        remaining -= len(positive)
    raw = {name: remaining * ratios[name] for name in positive}
    for name in positive:
        targets[name] += int(raw[name])
    leftover = count - sum(targets.values())
    by_remainder = sorted(
        positive,
        key=lambda name: (-(raw[name] - int(raw[name])), SPLIT_NAMES.index(name)),
    )
    index = 0
    while leftover > 0:
        targets[by_remainder[index % len(by_remainder)]] += 1
        leftover -= 1
        index += 1
    return targets


def _finish_split(splits, ratios, strategy):
    """Mirror backend _finish_split validation (ML-4)."""
    for split in SPLIT_NAMES:
        splits[split].sort(key=lambda i: i["relative_path"])
    counts = {
        split: {name: sum(1 for i in splits[split] if i["class_name"] == name)
                for name in CLASS_NAMES}
        for split in SPLIT_NAMES
    }
    if not splits["train"]:
        raise ValueError("Split strategy produced an empty training split.")
    positive = [name for name in SPLIT_NAMES if ratios[name] > 0]
    if strategy != "source_split":
        empty = [name for name in positive if not splits[name]]
        if empty:
            raise ValueError(
                "Split strategy produced empty split(s) "
                f"{empty}; use smaller groups, different ratios, or "
                "the stratified strategy."
            )
        totals = {name: sum(counts[split][name] for split in SPLIT_NAMES)
                  for name in CLASS_NAMES}
        missing = [
            f"{name} missing from {split}"
            for split in positive for name in CLASS_NAMES
            if counts[split][name] == 0 and totals[name] >= len(positive)
        ]
        if missing and strategy in {"group", "time"}:
            raise ValueError(
                "Split strategy cannot represent every class in every "
                "split (" + "; ".join(missing[:6]) + "); adjust groups/"
                "ratios or use the stratified strategy."
            )
    print("Split counts:", json.dumps(counts, sort_keys=True))
    return splits


def _union_components(keys, links):
    """Components of keys linked by shared link values (backend mirror)."""
    parent = {key: key for key in keys}

    def find(key):
        root = key
        while parent[root] != root:
            root = parent[root]
        while parent[key] != root:
            parent[key], key = root, parent[key]
        return root

    first_by_link = {}
    for key, link in links:
        if link in first_by_link:
            root_a, root_b = find(first_by_link[link]), find(key)
            if root_a != root_b:
                parent[root_b] = root_a
        else:
            first_by_link[link] = key
    components = {}
    for key in keys:
        components.setdefault(find(key), []).append(key)
    return components


def duplicate_components(items):
    """Exact + near-duplicate (phash Hamming <= 4) components (ML-11).

    Mirrors the backend bounded exact search: pairwise at or below
    4000 hashed images, otherwise identical phashes collapse to
    representatives and a five-band pigeonhole search enumerates
    every pair that could be within Hamming distance 4.  Only when
    the candidate-pair upper bound exceeds the budget does grouping
    degrade to identical phashes, with a printed warning (the
    backend records the same degradation in split provenance).
    """
    links = [(index, f"sha:{item['sha256']}")
             for index, item in enumerate(items)]
    # Degenerate all-0/all-1 average hashes (solid images) carry no
    # spatial information and do not link near-duplicates.
    hashed = [(index, item["phash"]) for index, item in enumerate(items)
              if item.get("phash")
              and item["phash"] not in {"0000000000000000",
                                        "ffffffffffffffff"}]
    values = [(index, int(phash, 16)) for index, phash in hashed]
    if len(hashed) <= 4000:
        for a in range(len(values)):
            for b in range(a + 1, len(values)):
                if bin(values[a][1] ^ values[b][1]).count("1") <= 4:
                    links.append((values[a][0], f"near:{values[b][0]}"))
                    links.append((values[b][0], f"near:{values[b][0]}"))
    else:
        links.extend((index, f"phash:{phash}") for index, phash in hashed)
        representatives = {}
        for (index, phash), (_i, value) in zip(hashed, values):
            representatives.setdefault(phash, (index, value))
        reps = list(representatives.values())
        buckets = {}
        for position, (_index, value) in enumerate(reps):
            for band, (shift, width) in enumerate(
                    ((51, 13), (38, 13), (25, 13), (12, 13), (0, 12))):
                key = (band, (value >> shift) & ((1 << width) - 1))
                buckets.setdefault(key, []).append(position)
        upper_bound = sum(
            len(bucket) * (len(bucket) - 1) // 2
            for bucket in buckets.values())
        if upper_bound > 8_000_000:
            print(
                "WARNING: near-duplicate grouping degraded: "
                f"{len(hashed)} hashed images produced a candidate-pair "
                f"upper bound of {upper_bound}, above the budget of "
                "8000000; only exact duplicates and identical perceptual "
                "hashes were grouped, so near-duplicates with different "
                "hashes may straddle splits (the backend records this "
                "degradation in split provenance).")
        else:
            candidates = set()
            for bucket in buckets.values():
                for a in range(len(bucket)):
                    for b in range(a + 1, len(bucket)):
                        candidates.add((bucket[a], bucket[b]))
            for a, b in candidates:
                if bin(reps[a][1] ^ reps[b][1]).count("1") <= 4:
                    links.append((reps[a][0], f"near:{reps[b][0]}"))
                    links.append((reps[b][0], f"near:{reps[b][0]}"))
    return list(_union_components(list(range(len(items))), links).values())


def split_images(items):
    """Split mirroring the backend rules per strategy (ML-4).

    Remaining divergences (relative-path basis, explicit group
    manifests) are disclosed in the notebook markdown; explicit-manifest
    group runs are refused at export and here.
    """
    split_config = CONFIG["splits"]
    ratios = {
        "train": split_config["train_ratio"],
        "val": split_config["val_ratio"],
        "test": split_config["test_ratio"],
    }
    strategy = split_config.get("strategy", "stratified")
    group_duplicates = split_config.get("group_duplicates", True)
    if strategy == "group" and split_config.get("group_by") == "explicit":
        raise ValueError(
            "Explicit group-manifest splits cannot be recreated in the "
            "portable notebook; use the backend reproduction instead."
        )
    if strategy == "source_split":
        splits = {name: [] for name in SPLIT_NAMES}
        # A duplicate component (exact or near) spanning recorded
        # splits moves together to train, exactly as the backend does.
        for item in items:
            if item.get("source_split") not in SPLIT_NAMES:
                raise ValueError(
                    "source_split requires train/val/test folders or a "
                    "labels manifest with a split column.")
        forced_train = set()
        if group_duplicates:
            for component in duplicate_components(items):
                recorded = {items[i].get("source_split") for i in component}
                if len(recorded) > 1:
                    forced_train.update(component)
        for index, item in enumerate(items):
            target = "train" if index in forced_train else item["source_split"]
            splits[target].append(item)
        if not splits["test"] and not splits["val"]:
            raise ValueError(
                "Recorded source splits contain no validation/test images.")
        return _finish_split(splits, ratios, strategy)
    if strategy == "time":
        import re
        from datetime import datetime, timezone

        def filename_time(item):
            # Backend patterns/epoch handling, on the supplied filename
            # (backend uses original_path; disclosed in markdown).
            name = Path(item["relative_path"]).name
            for pattern in (
                r"(20\d{2})[-_]?(0[1-9]|1[0-2])[-_]?([0-3]\d)",
                r"(20\d{2})-(0[1-9]|1[0-2])-([0-3]\d)",
            ):
                match = re.search(pattern, name)
                if match:
                    try:
                        return datetime(
                            int(match.group(1)), int(match.group(2)),
                            int(match.group(3)), tzinfo=timezone.utc,
                        ).timestamp()
                    except ValueError:
                        continue
            epoch = re.search(r"(1[5-9]\d{8}|20\d{8})", name)
            if epoch:
                value = int(epoch.group(1))
                return float(value if value < 2_000_000_000 else value / 1000)
            return None

        times = {id(item): filename_time(item) for item in items}
        known = [item for item in items if times[id(item)] is not None]
        if len(known) < max(6, int(len(items) * 0.8)):
            raise ValueError(
                "Time split needs dates (YYYYMMDD) or epoch timestamps in "
                "filenames for at least 80% of images."
            )
        if group_duplicates:
            groups = [[items[index] for index in indices]
                      for indices in duplicate_components(items)]
        else:
            groups = [[item] for item in items]
        dated_groups = []
        splits = {name: [] for name in SPLIT_NAMES}
        for group in groups:
            dated = [times[id(i)] for i in group if times[id(i)] is not None]
            if not dated:
                splits["train"].extend(group)
            else:
                dated_groups.append((min(dated), group))
        dated_groups.sort(
            key=lambda pair: (pair[0], min(i["relative_path"] for i in pair[1])))
        dated_items = [i for _when, group in dated_groups for i in group]
        targets = {
            name: _class_targets(
                sum(1 for i in dated_items if i["class_name"] == name), ratios)
            for name in CLASS_NAMES
        }
        remaining = {name: dict(targets[name]) for name in CLASS_NAMES}
        candidates = [name for name in SPLIT_NAMES if ratios[name] > 0]
        for _when, group in dated_groups:
            group_classes = {i["class_name"] for i in group}
            chosen = next(
                (split for split in candidates
                 if any(remaining[name][split] > 0 for name in group_classes)),
                candidates[-1],
            )
            splits[chosen].extend(group)
            for item in group:
                remaining[item["class_name"]][chosen] -= 1
        return _finish_split(splits, ratios, strategy)
    class_counts = {name: 0 for name in CLASS_NAMES}
    for item in items:
        class_counts[item["class_name"]] += 1
    if strategy == "group":
        import re

        def group_key_of(item):
            group_by = split_config.get("group_by", "filename_prefix")
            if group_by == "duplicate":
                return item["sha256"]
            if group_by == "source_split":
                return item.get("source_split") or "unsplit"
            stem = Path(item["relative_path"]).stem
            prefix = re.split(r"[-_]", stem, maxsplit=1)[0]
            return f"{item['class_name']}:{prefix}" if prefix else item["relative_path"]

        grouped = {}
        for item in items:
            grouped.setdefault(group_key_of(item), []).append(item)
        if len(grouped) < 3:
            raise ValueError("Group split needs at least 3 distinct groups.")
        if group_duplicates:
            index_by_id = {id(item): i for i, item in enumerate(items)}
            key_by_index = {}
            for key, group in grouped.items():
                for item in group:
                    key_by_index[index_by_id[id(item)]] = key
            links = [(key, f"sha:{item['sha256']}")
                     for key, group in grouped.items() for item in group]
            for component in duplicate_components(items):
                if len(component) > 1:
                    marker = f"component:{min(component)}"
                    links.extend((key_by_index[i], marker)
                                 for i in component)
            components = _union_components(list(grouped), links)
        else:
            components = {key: [key] for key in grouped}
        merged = {}
        for component_keys in components.values():
            canonical = min(component_keys)
            for key in component_keys:
                merged.setdefault(canonical, []).extend(grouped[key])
        targets = {name: _class_targets(class_counts[name], ratios)
                   for name in CLASS_NAMES}
        remaining = {name: dict(targets[name]) for name in CLASS_NAMES}
        splits = {name: [] for name in SPLIT_NAMES}
        ordered = [
            group for _canonical, group in sorted(
                merged.items(),
                key=lambda pair: hashlib.sha256(
                    f"{split_config['seed']}\0{pair[0]}".encode("utf-8")
                ).hexdigest(),
            )
        ]
        for group in ordered:
            def deficit(split, group=group):
                # Mean, not sum, as in the backend.
                score = 0.0
                for item in group:
                    target = targets[item["class_name"]][split]
                    if target > 0:
                        score += remaining[item["class_name"]][split] / target
                return score / max(1, len(group))

            candidates = [name for name in SPLIT_NAMES if ratios[name] > 0]
            chosen = max(candidates,
                         key=lambda s: (deficit(s), -SPLIT_NAMES.index(s)))
            splits[chosen].extend(group)
            for item in group:
                remaining[item["class_name"]][chosen] -= 1
        return _finish_split(splits, ratios, strategy)
    # Stratified (default), mirroring backend grouping incl. perceptual
    # near-duplicate components when phash values are available.
    stratify = split_config.get("stratify", True)
    if stratify:
        targets = {name: _class_targets(class_counts[name], ratios)
                   for name in CLASS_NAMES}
    else:
        global_targets = _class_targets(len(items), ratios)
        targets = {name: dict(global_targets) for name in CLASS_NAMES}
    remaining = {name: dict(targets[name]) for name in CLASS_NAMES}
    global_remaining = None if stratify else _class_targets(len(items), ratios)
    component_size_by_path = {}
    if group_duplicates:
        groups = {}
        for indices in duplicate_components(items):
            group = [items[index] for index in indices]
            groups[f"component:{indices[0]}"] = group
            for item in group:
                component_size_by_path[item["relative_path"]] = len(group)
    else:
        groups = {}
        for item in items:
            groups.setdefault(item["relative_path"], []).append(item)
            component_size_by_path[item["relative_path"]] = 1

    def seeded_order(key):
        return hashlib.sha256(
            f"{split_config['seed']}\0{key}".encode("utf-8")).hexdigest()

    def group_key(group):
        first = group[0]
        return seeded_order(
            first["sha256"] if group_duplicates else first["relative_path"]
        )

    ordered = sorted(groups.values(), key=group_key)
    ordered.sort(key=lambda g: 0 if len({i["class_name"] for i in g}) > 1 else 1)
    splits = {name: [] for name in SPLIT_NAMES}
    for group in ordered:
        group_classes = [item["class_name"] for item in group]

        def deficit(split, group_classes=group_classes):
            if global_remaining is not None:
                target = _class_targets(len(items), ratios)[split]
                return global_remaining[split] / target if target else -1.0
            score = 0.0
            for class_name in group_classes:
                target = targets[class_name][split]
                if target > 0:
                    score += remaining[class_name][split] / target
                elif ratios[split] > 0:
                    score -= 1.0
            return score

        candidates = [name for name in SPLIT_NAMES if ratios[name] > 0]
        chosen = max(candidates,
                     key=lambda s: (deficit(s), -SPLIT_NAMES.index(s)))
        splits[chosen].extend(group)
        if global_remaining is not None:
            global_remaining[chosen] -= len(group)
        for item in group:
            remaining[item["class_name"]][chosen] -= 1
    # Repair pass, as in the backend: no positive-ratio split empty, and
    # every class with enough images present in every positive split.
    def movable(split, class_name):
        for item in splits[split]:
            if class_name is not None and item["class_name"] != class_name:
                continue
            if group_duplicates and component_size_by_path.get(
                    item["relative_path"], 1) > 1:
                continue
            donor_class_count = sum(
                1 for other in splits[split]
                if other["class_name"] == item["class_name"])
            if donor_class_count > 1 or len(splits[split]) > len(CLASS_NAMES):
                return item
        return None

    positive = [name for name in SPLIT_NAMES if ratios[name] > 0]
    for split in positive:
        if splits[split]:
            continue
        for donor in sorted(positive, key=lambda n: -len(splits[n])):
            if donor == split:
                continue
            item = movable(donor, None)
            if item is not None:
                splits[donor].remove(item)
                splits[split].append(item)
                break
    if stratify:
        for split in positive:
            for class_name in CLASS_NAMES:
                if class_counts[class_name] < len(positive):
                    continue
                if any(i["class_name"] == class_name for i in splits[split]):
                    continue
                for donor in sorted(positive, key=lambda n: -len(splits[n])):
                    if donor == split:
                        continue
                    item = movable(donor, class_name)
                    if item is not None:
                        splits[donor].remove(item)
                        splits[split].append(item)
                        break
    return _finish_split(splits, ratios, strategy)


def convert_to_rgb(image):
    from PIL import Image, ImageOps

    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in {"RGBA", "LA"} or (oriented.mode == "P" and "transparency" in oriented.info):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return oriented.convert("RGB")


def _interpolation(name):
    from torchvision.transforms import InterpolationMode

    return {
        "bilinear": InterpolationMode.BILINEAR,
        "bicubic": InterpolationMode.BICUBIC,
        "nearest": InterpolationMode.NEAREST,
    }[name]


def build_train_transform():
    from torchvision import transforms

    pre = CONFIG["preprocessing"]
    aug = pre["augmentation"]
    if aug.get("random_resized_crop_enabled", True):
        geometry = [transforms.RandomResizedCrop(
            pre["image_size"],
            scale=(aug["random_resized_crop_scale_min"], 1.0),
            ratio=(0.9, 1.1),
            interpolation=_interpolation(pre["interpolation"]),
        )]
    else:
        geometry = [
            transforms.Resize(
                int(round(pre["image_size"] * 1.14)),
                interpolation=_interpolation(pre["interpolation"]),
            ),
            transforms.CenterCrop(pre["image_size"]),
        ]
    return transforms.Compose(
        [
            transforms.Lambda(convert_to_rgb),
            *geometry,
            transforms.RandomHorizontalFlip(p=aug["horizontal_flip_p"]),
            transforms.RandomRotation(aug["rotation_degrees"]),
            transforms.ColorJitter(
                brightness=aug["color_jitter_brightness"],
                contrast=aug["color_jitter_contrast"],
                saturation=aug["color_jitter_saturation"],
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(pre["normalize_mean"]), std=list(pre["normalize_std"])),
        ]
    )


def build_eval_transform():
    from torchvision import transforms

    pre = CONFIG["preprocessing"]
    resize_size = int(round(pre["image_size"] * 1.14))
    return transforms.Compose(
        [
            transforms.Lambda(convert_to_rgb),
            transforms.Resize(resize_size, interpolation=_interpolation(pre["interpolation"])),
            transforms.CenterCrop(pre["image_size"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(pre["normalize_mean"]), std=list(pre["normalize_std"])),
        ]
    )


class ImageDataset:
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform
        self.class_to_index = {name: i for i, name in enumerate(CLASS_NAMES)}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from PIL import Image

        item = self.items[index]
        with Image.open(item["path"]) as image:
            loaded = image.copy()
        return self.transform(loaded), self.class_to_index[item["class_name"]]


KNOWN_PRETRAINED = {
    "resnet18": {"ResNet18_Weights.IMAGENET1K_V1": "ResNet18_Weights"},
    "mobilenet_v3_small": {"MobileNet_V3_Small_Weights.IMAGENET1K_V1": "MobileNet_V3_Small_Weights"},
    "efficientnet_b0": {"EfficientNet_B0_Weights.IMAGENET1K_V1": "EfficientNet_B0_Weights"},
}


def build_model():
    from torch import nn
    from torchvision import models

    architecture = CONFIG["architecture"]
    num_classes = len(CLASS_NAMES)
    weights = None
    if CONFIG.get("pretrained"):
        enum_name = KNOWN_PRETRAINED[architecture][CONFIG["pretrained_weights"]]
        weights = getattr(models, enum_name).IMAGENET1K_V1
        print(f"Loading recorded pretrained weights: {CONFIG['pretrained_weights']}")
    builder = {
        "resnet18": models.resnet18,
        "mobilenet_v3_small": models.mobilenet_v3_small,
        "efficientnet_b0": models.efficientnet_b0,
    }[architecture]
    model = builder(weights=weights)
    if architecture == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
    return model


def set_backbone_frozen(model, frozen):
    architecture = CONFIG["architecture"]
    head = [model.fc] if architecture == "resnet18" else [model.classifier]
    head_params = {id(p) for module in head for p in module.parameters()}
    for param in model.parameters():
        param.requires_grad = True if id(param) in head_params else not frozen


def backbone_frozen_for_epoch(epoch):
    mode = CONFIG["training_mode"]
    if mode == "feature_extraction":
        return True
    if mode == "fine_tuning":
        return False
    return epoch < CONFIG.get("freeze_backbone_epochs", 0)


def build_optimizer(model):
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    if CONFIG["optimizer"] == "sgd":
        return torch.optim.SGD(
            params, lr=CONFIG["learning_rate"], momentum=0.9,
            nesterov=True, weight_decay=CONFIG["weight_decay"],
        )
    return torch.optim.AdamW(
        params, lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"]
    )


def build_loss(class_weights):
    import torch
    from torch import nn

    weight = (
        torch.tensor(list(class_weights), dtype=torch.float32)
        if class_weights else None
    )
    if CONFIG["loss"] == "focal":
        gamma = 2.0
        label_smoothing = CONFIG.get("label_smoothing", 0.0)

        class FocalLoss(nn.Module):
            def forward(self, logits, targets):
                log_probs = torch.log_softmax(logits, dim=1)
                probs = log_probs.exp()
                one_hot = torch.zeros_like(probs).scatter_(1, targets.unsqueeze(1), 1.0)
                if label_smoothing:
                    one_hot = one_hot * (1 - label_smoothing) + (
                        label_smoothing / logits.shape[1]
                    )
                focal = (1 - probs) ** gamma
                per_sample = -(focal * one_hot * log_probs).sum(dim=1)
                if weight is not None:
                    per_sample = per_sample * weight.to(logits.device)[targets]
                return per_sample.mean()

        return FocalLoss()
    return nn.CrossEntropyLoss(
        weight=weight, label_smoothing=CONFIG.get("label_smoothing", 0.0)
    )


def balanced_class_weights(counts):
    total = sum(counts)
    weights = [total / (len(counts) * count) for count in counts]
    mean = sum(weights) / len(weights)
    return [w / mean for w in weights]
'''

_IMAGE_TRAINING_CELL = r'''
import torch
from torch.utils.data import DataLoader

seed_everything(CONFIG["seed"])
device = select_device(CONFIG.get("device", "auto"))
print("Device:", device)
items, dataset_fingerprint = discover_dataset()
splits = split_images(items)
has_val = bool(splits["val"])
monitor_name = "val_macro_f1" if has_val else "train_macro_f1"

train_dataset = ImageDataset(splits["train"], build_train_transform())
val_dataset = ImageDataset(splits["val"], build_eval_transform()) if has_val else None
model = build_model().to(device)

class_weights = None
if CONFIG.get("class_weighting") == "balanced":
    counts = [
        sum(1 for i in splits["train"] if i["class_name"] == name)
        for name in CLASS_NAMES
    ]
    class_weights = balanced_class_weights(counts)
criterion = build_loss(class_weights)
if hasattr(criterion, "to"):
    criterion = criterion.to(device)


def macro_f1(y_true, y_pred):
    f1s = []
    for index in range(len(CLASS_NAMES)):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == index and p == index)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != index and p == index)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == index and p != index)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall)
                   if precision + recall else 0.0)
    return sum(f1s) / len(f1s)


def run_epoch(loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = seen = 0
    epoch_true, epoch_pred = [], []
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(inputs)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach().cpu()) * len(targets)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == targets).sum().cpu())
        epoch_true.extend(int(v) for v in targets.detach().cpu())
        epoch_pred.extend(int(v) for v in predictions.detach().cpu())
        seen += len(targets)
    return total_loss / seen, correct / seen, macro_f1(epoch_true, epoch_pred)


history = []
best_value = None
best_epoch = None
epochs_without_improvement = 0
checkpoint_path = Path("best.pt")
current_frozen = None
optimizer = None
for epoch in range(CONFIG["epochs"]):
    frozen = backbone_frozen_for_epoch(epoch)
    if frozen != current_frozen:
        set_backbone_frozen(model, frozen)
        optimizer = build_optimizer(model)
        current_frozen = frozen
    generator = torch.Generator()
    generator.manual_seed(CONFIG["seed"] + epoch)
    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,
        generator=generator,
    )
    train_loss, train_accuracy, train_macro_f1 = run_epoch(train_loader, optimizer)
    val_loss = val_accuracy = val_macro_f1 = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset, batch_size=CONFIG["batch_size"], shuffle=False
        )
        val_loss, val_accuracy, val_macro_f1 = run_epoch(val_loader)
    # Checkpoint selection / early stopping monitor macro-F1; the
    # validation split is reused for selection (test stays untouched).
    monitor_value = val_macro_f1 if has_val else train_macro_f1
    improved = best_value is None or monitor_value > best_value + CONFIG.get(
        "early_stopping_min_delta", 0.0
    )
    if improved:
        best_value, best_epoch = monitor_value, epoch
        epochs_without_improvement = 0
        torch.save(
            {k: v.detach().cpu() for k, v in model.state_dict().items()},
            checkpoint_path,
        )
    else:
        epochs_without_improvement += 1
    history.append(
        {
            "epoch": epoch, "train_loss": train_loss,
            "train_accuracy": train_accuracy, "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "train_macro_f1": train_macro_f1,
            "val_macro_f1": val_macro_f1, "is_best": improved,
        }
    )
    print(
        f"Epoch {epoch + 1}/{CONFIG['epochs']}: train_loss={train_loss:.4f} "
        f"train_acc={train_accuracy:.4f}"
        + (f" val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}" if has_val else "")
        + (" (best)" if improved else "")
    )
    patience = CONFIG.get("early_stopping_patience")
    if patience is not None and epochs_without_improvement >= patience:
        print(f"Early stopping at epoch {epoch + 1}.")
        break

checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
print(f"Best epoch: {best_epoch} ({monitor_name}={best_value:.4f})")
print(f"Checkpoint: {checkpoint_path} sha256={checkpoint_sha256}")
'''

_IMAGE_EVALUATION_CELL = r'''
# Evaluate the best checkpoint on the recorded held-out split.
eval_split = "test" if splits["test"] else "val" if splits["val"] else None
if eval_split is None:
    raise ValueError("No held-out split is available for evaluation.")
eval_model = build_model()
eval_model.load_state_dict(
    torch.load(checkpoint_path, map_location=device, weights_only=True)
)
eval_model.to(device)
eval_model.eval()
eval_dataset = ImageDataset(splits[eval_split], build_eval_transform())
eval_loader = DataLoader(
    eval_dataset, batch_size=CONFIG["batch_size"], shuffle=False
)
y_true, y_prob = [], []
with torch.no_grad():
    for inputs, targets in eval_loader:
        logits = eval_model(inputs.to(device))
        y_prob.extend(torch.softmax(logits, dim=1).cpu().tolist())
        y_true.extend(int(v) for v in targets)
y_pred = [max(range(len(row)), key=row.__getitem__) for row in y_prob]
num_classes = len(CLASS_NAMES)
confusion = [[0] * num_classes for _ in range(num_classes)]
for truth, predicted in zip(y_true, y_pred):
    confusion[truth][predicted] += 1
accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
per_class = {}
for index, name in enumerate(CLASS_NAMES):
    tp = confusion[index][index]
    fp = sum(confusion[row][index] for row in range(num_classes)) - tp
    fn = sum(confusion[index]) - tp
    support = sum(confusion[index])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_class[name] = {
        "precision": precision, "recall": recall, "f1": f1, "support": support,
    }
macro_f1 = sum(v["f1"] for v in per_class.values()) / num_classes
log_loss = -sum(
    math.log(max(y_prob[i][y_true[i]], 1e-15)) for i in range(len(y_true))
) / len(y_true)


def roc_auc_binary(labels, scores):
    positives = [s for label, s in zip(labels, scores) if label == 1]
    negatives = [s for label, s in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return None
    wins = sum(
        1.0 if p > n else 0.5 if p == n else 0.0
        for p in positives for n in negatives
    )
    return wins / (len(positives) * len(negatives))


def average_precision_binary(labels, scores):
    positives = sum(labels)
    if not positives:
        return None
    order = sorted(range(len(labels)), key=lambda i: -scores[i])
    hits = 0
    total = 0.0
    for rank, index in enumerate(order, start=1):
        if labels[index] == 1:
            hits += 1
            total += hits / rank
    return total / positives


roc_values, pr_values = [], []
for index in range(num_classes):
    labels = [1 if truth == index else 0 for truth in y_true]
    scores = [row[index] for row in y_prob]
    roc = roc_auc_binary(labels, scores)
    pr = average_precision_binary(labels, scores)
    if roc is not None:
        roc_values.append(roc)
    if pr is not None:
        pr_values.append(pr)
evaluation = {
    "evaluated_on": eval_split,
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "log_loss": log_loss,
    "roc_auc": sum(roc_values) / len(roc_values) if roc_values else None,
    "pr_auc": sum(pr_values) / len(pr_values) if pr_values else None,
    "sample_count": len(y_true),
    "per_class": per_class,
    "confusion_matrix": confusion,
    "class_names": CLASS_NAMES,
}
print(json.dumps(evaluation, indent=2, sort_keys=True))
'''

_IMAGE_PROVENANCE_CELL = r'''
import platform

import PIL
import torch
import torchvision

print(json.dumps({
    "run_id": RECORDED.get("run_id"),
    "task_type": RECORDED.get("task_type"),
    "environment": ENVIRONMENT,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "pillow": PIL.__version__,
    "device": device,
    "seed": CONFIG["seed"],
    "architecture": CONFIG["architecture"],
    "class_names": CLASS_NAMES,
    "dataset_fingerprint_recorded": EXPECTED_FINGERPRINT,
    "dataset_fingerprint_supplied": dataset_fingerprint,
    "checkpoint_sha256": checkpoint_sha256,
    "best_epoch": best_epoch,
    "history": history,
}, indent=2, sort_keys=True))
'''


def build_image_portable_notebook(
    *,
    environment: Environment,
    run_id: str,
    recorded: dict[str, Any],
) -> dict[str, Any]:
    """Render a self-contained image-classification reproduction notebook.

    ``recorded`` must carry the run's recorded image training config
    (validated by the caller against the image contract); anything else
    is an explicit error, never a substituted default.
    """
    if environment not in ENVIRONMENTS:
        raise PortableNotebookError(f"Unsupported notebook environment: {environment!r}.")
    if not isinstance(recorded, dict) or recorded.get("task_type") != "image_classification":
        raise PortableNotebookError(
            "This run has no recorded image classification configuration, "
            "so a portable notebook cannot be generated without inventing settings.",
            code="missing_reproducibility_metadata",
        )
    config = recorded.get("config")
    if not isinstance(config, dict) or not config.get("class_names"):
        raise PortableNotebookError(
            "The recorded image class names were not saved with this run.",
            code="missing_reproducibility_metadata",
        )
    # ML-4: an explicit group manifest maps server-side relative paths /
    # filenames to group IDs; the portable notebook cannot recreate that
    # assignment from a supplied folder, so refuse instead of silently
    # falling back to filename-prefix grouping.
    splits_config = config.get("splits") if isinstance(config, dict) else None
    if isinstance(splits_config, dict) and (
        splits_config.get("group_by") == "explicit"
        or splits_config.get("group_manifest")
        or splits_config.get("group_manifest_csv")
    ):
        raise PortableNotebookError(
            "This run used an explicit group-manifest split, which the "
            "portable notebook cannot recreate faithfully; use the "
            "backend reproduction notebook instead.",
            code="unsupported_split_strategy",
        )
    clean = sanitize_recorded(recorded)
    clean_splits = (clean.get("config") or {}).get("splits")
    if isinstance(clean_splits, dict):
        clean_splits.pop("group_manifest", None)
        clean_splits.pop("group_manifest_csv", None)
    clean.setdefault("run_id", str(run_id))
    env_title = _ENV_TITLES[environment]
    class_names = list(clean["config"]["class_names"])
    handoff = {
        "download": (
            "Run it in any Jupyter environment. Set `DATASET_PATH` in the "
            "runtime cell to the original dataset folder (one subfolder "
            "per class) or its ZIP file."
        ),
        "colab": (
            "This notebook contains no dataset. In Colab, upload the "
            "original dataset ZIP (Files panel or `files.upload()`), then "
            "set `DATASET_PATH` in the runtime cell to the uploaded ZIP "
            "or extracted folder. Melyron did not send your images to "
            "Google; uploading them is your explicit decision."
        ),
        "kaggle": (
            "This notebook contains no dataset. In Kaggle, attach your "
            "dataset with Add Input, then set `DATASET_PATH` in the "
            "runtime cell to `/kaggle/input/<your-dataset>` (the loader "
            "also scans `/kaggle/input` for the recorded class folders). "
            "Melyron did not send your images to Kaggle."
        ),
    }[environment]
    runtime = _IMAGE_RUNTIME_CODE.replace(
        "__RECORDED_JSON__",
        json.dumps(json.dumps(clean, ensure_ascii=False, sort_keys=True), ensure_ascii=False),
    ).replace("__ENVIRONMENT__", json.dumps(environment))
    cells = [
        _md(
            f"# Melyron image classification reproduction — {env_title}\n\n"
            f"- Run ID: `{_md_escape(run_id)}`\n"
            f"- Task: `image_classification`\n"
            f"- Architecture: `{_md_escape(clean['config'].get('architecture'))}`\n"
            f"- Classes (recorded order): `{_md_escape(class_names)}`\n\n"
            "This notebook reproduces the recorded training run from its "
            "saved configuration only: architecture, preprocessing, "
            "augmentation, splits, seed, optimizer, and checkpointing. "
            "It does not contain your dataset images, credentials, or any "
            "Melyron server access, and it does not need the Melyron "
            f"backend.\n\n{handoff}"
        ),
        _md(
            "## Dataset expectations\n\n"
            "Provide the **original** dataset: one folder per class "
            f"({', '.join(f'`{_md_escape(name)}`' for name in class_names)}), images "
            "directly inside each class folder (jpg/jpeg/png/webp/bmp), "
            "optionally wrapped in a single parent folder or supplied as "
            "the original ZIP. The loader verifies the class set, hashes "
            "every image, and compares the dataset fingerprint with the "
            "recorded one — a different dataset warns loudly instead of "
            "silently producing different metrics."
        ),
        _md(
            "## Approximate retraining — known differences\n\n"
            "Split assignment mirrors the backend rules for the recorded "
            "strategy (stratified with exact/near-duplicate grouping, "
            "source_split with cross-split duplicates moved to train, "
            "group by filename prefix/duplicate/source_split, and "
            "chronological time splits), but these divergences remain:\n\n"
            "- Explicit group-manifest splits are refused at export; "
            "they are never approximated by filename-prefix grouping.\n"
            "- Paths are the supplied folder's relative paths. The "
            "backend splits on ingestion paths, which may have been "
            "renamed on filename collisions, so filename-prefix groups "
            "and seeded ordering can differ for renamed files.\n"
            "- Time splits read dates from the supplied filename; the "
            "backend reads the recorded original_path filename.\n"
            "- Within-class exact duplicates are kept once (first in "
            "sorted path order here; ingestion order in the backend), "
            "which can change which source_split copy survives.\n"
            "- Near-duplicate grouping uses the same average-hash "
            "threshold as ingestion, recomputed from the supplied "
            "images; undecodable images get no near-duplicate grouping. "
            "Above 4000 hashed images an exact banded search replaces "
            "pairwise comparison within a candidate-pair budget; if "
            "that budget is exceeded, grouping degrades to identical "
            "hashes only, the notebook prints a warning, and the "
            "backend records the degradation in split provenance.\n"
            "- The verified fingerprint covers class + content hash "
            "only, not source_split/original_path, so the same content "
            "arranged in different source folders passes verification "
            "while source_split assignment follows the supplied layout.\n"
            "- Library versions, device (CPU/CUDA), and augmentation "
            "randomness can shift metrics even with identical splits."
        ),
        _code(_IMAGE_SETUP_CELL),
        _code(runtime),
        _md(
            "## Training\n\n"
            "Deterministic splits under the recorded strategy (exact "
            "duplicates grouped into one split, so they cannot leak; "
            "see known differences above), train-only "
            "augmentation, the recorded architecture/training mode/loss/"
            "optimizer, early stopping, and a best-epoch `state_dict` "
            "checkpoint (`best.pt`) with its SHA-256."
        ),
        _code(_IMAGE_TRAINING_CELL),
        _md(
            "## Evaluation\n\n"
            "The best checkpoint is reloaded with `weights_only=True` "
            "and evaluated on the recorded held-out split with the same "
            "eval preprocessing used at inference: accuracy, per-class "
            "precision/recall/F1, confusion matrix, log loss, and ROC/PR "
            "AUC (binary directly, multiclass macro one-vs-rest)."
        ),
        _code(_IMAGE_EVALUATION_CELL),
        _md(
            "## Provenance\n\n"
            "Compare these facts with the Melyron run. Small metric "
            "differences can come from library versions or device; a "
            "fingerprint mismatch means a different dataset was supplied."
        ),
        _code(_IMAGE_PROVENANCE_CELL),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "melyron": {
                "run_id": str(run_id),
                "task_type": "image_classification",
                "environment": environment,
                "portable": True,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
