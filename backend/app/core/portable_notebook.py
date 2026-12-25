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
    """Drop secret-looking keys and bound sizes before embedding in a notebook."""
    if depth > 8:
        return None
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in list(value.items())[:_MAX_ITEMS]:
            key_text = str(key)
            if _SECRET_KEY.search(key_text):
                continue
            cleaned[key_text] = sanitize_recorded(item, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [sanitize_recorded(item, depth=depth + 1) for item in list(value)[:_MAX_ITEMS]]
    if isinstance(value, str):
        return value[:_MAX_STRING]
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    return str(value)[:_MAX_STRING]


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
        split = recorded.get("split") or {}
        if not isinstance(split.get("test_size"), (int, float)) or not isinstance(
            split.get("random_state"), int
        ):
            raise PortableNotebookError(
                "The recorded holdout split was not saved with this run.",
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
    if not module.startswith("sklearn.") or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", class_name):
        raise PortableNotebookError(
            f"Recorded estimator {module}.{class_name} is not a supported "
            "scikit-learn estimator for portable notebooks."
        )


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
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler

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


def build_preprocessor(frame, config):
    config = config or {}
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])]
    categorical = [c for c in frame.columns if c not in numeric]
    scaling = config.get("scaling", "automatic")
    if config.get("nonnegative_transform") == "minmax":
        scaler = MinMaxScaler(clip=True)
    elif scaling == "none":
        scaler = "passthrough"
    else:
        scaler = StandardScaler()
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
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
    kept, seen = [], []
    for column in frame.columns:
        values = frame[column]
        if values.nunique(dropna=False) <= 1:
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
        scores = np.nanvar(dense, axis=0)
        threshold = float(config.get("threshold") or 0.0)
        keep = [i for i, s in enumerate(scores) if s > threshold]
    elif method == "correlation_filter":
        threshold = float(config.get("threshold") or 0.95)
        corr = np.nan_to_num(np.corrcoef(dense, rowvar=False))
        keep = []
        for i in range(dense.shape[1]):
            if all(abs(corr[i, j]) < threshold for j in keep):
                keep.append(i)
        scores = np.ones(dense.shape[1])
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
            selector = SelectKBest(lambda X, yy: fn(X, yy, random_state=RECORDED.get("seed", 42)), k=k)
        elif method == "univariate_test":
            selector = SelectKBest(f_classif if task_type == "classification" else f_regression, k=k)
        elif method == "chi2":
            selector = SelectKBest(chi2, k=k)
        elif method == "extra_trees":
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
            est_cls = ExtraTreesClassifier if task_type == "classification" else ExtraTreesRegressor
            est = est_cls(n_estimators=int(config.get("n_estimators") or 50), random_state=RECORDED.get("seed", 42), n_jobs=-1)
            est.fit(dense, y)
            scores = np.asarray(est.feature_importances_, dtype=float)
            keep = list(np.argsort(scores)[::-1][:k])
            keep.sort()
            print(f"Feature selection ({method}): kept {[names[i] for i in keep]}")
            return matrix[:, keep], [names[i] for i in keep]
        elif method == "l1_model":
            if task_type == "classification":
                from sklearn.linear_model import LogisticRegression
                est = LogisticRegression(penalty="l1", solver="saga", C=float(config.get("C") or 1.0), max_iter=int(config.get("max_iter") or 1000), random_state=RECORDED.get("seed", 42))
            else:
                from sklearn.linear_model import Lasso
                est = Lasso(alpha=float(config.get("alpha") or 0.1), max_iter=int(config.get("max_iter") or 1000), random_state=RECORDED.get("seed", 42))
            est.fit(dense, y)
            coef = np.asarray(est.coef_, dtype=float)
            scores = np.max(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
            keep = list(np.argsort(scores)[::-1][:k])
            keep.sort()
            print(f"Feature selection ({method}): kept {[names[i] for i in keep]}")
            return matrix[:, keep], [names[i] for i in keep]
        elif method in {"rfe", "sfs"}:
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            est_cls = RandomForestClassifier if task_type == "classification" else RandomForestRegressor
            est = est_cls(n_estimators=100, random_state=RECORDED.get("seed", 42), n_jobs=-1)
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
    module = importlib.import_module(model_record["module"])
    cls = getattr(module, model_record["class"])
    params = dict(model_record.get("params") or {})
    accepted = set(inspect.signature(cls.__init__).parameters)
    dropped = [k for k in params if k not in accepted]
    if dropped:
        print(f"Warning: parameters not accepted by this library version were dropped: {dropped}")
    return cls(**{k: v for k, v in params.items() if k in accepted})


def prepare_features(frame, fit_frame=None):
    """Fit preprocessing on fit_frame (training rows) and transform frame."""
    config = RECORDED.get("preprocessing_config") or {}
    base = drop_constant_and_duplicate(fit_frame if fit_frame is not None else frame)
    preprocessor = build_preprocessor(base, config)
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
work = df.dropna(subset=[target]).drop_duplicates().reset_index(drop=True)
feature_columns = RECORDED.get("feature_columns") or [c for c in work.columns if c != target]
missing = [c for c in feature_columns if c not in work.columns]
if missing:
    raise KeyError(f"Recorded feature columns are missing from the dataset: {missing}")
X = work[feature_columns]
y = work[target]
split = RECORDED["split"]
stratify = y if RECORDED["task_type"] == "classification" and y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=float(split["test_size"]),
    random_state=int(split["random_state"]), stratify=stratify,
)
if RECORDED["task_type"] == "classification" and not pd.api.types.is_numeric_dtype(y):
    encoder = LabelEncoder().fit(y_train)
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
model.fit(X_train_s, y_train)
predictions = model.predict(X_test_s)
print("Selected features:", selected_names)
if RECORDED["task_type"] == "classification":
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"F1 (weighted): {f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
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

    cells = [
        _md(
            f"# Melyron run reproduction — {env_title}\n\n"
            f"- Run ID: `{run_id}`\n"
            f"- Task: `{task_type}`\n"
            f"- Original dataset file: `{expected_filename}`\n\n"
            "This notebook reproduces the recorded training run from its "
            "saved configuration only. It does not contain your dataset, "
            "credentials, or any Melyron server access, and it does not "
            "need the Melyron backend.\n\n"
            f"{handoff}"
        ),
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
            "Preprocessing follows the recorded configuration (imputation, "
            "encoding, scaling). The estimator class and parameters are the "
            "recorded ones; parameters unknown to your library version are "
            "reported and dropped, never silently replaced with another model."
        ),
        _code(_training_cell(task_type)),
        _md(
            "## Results and reproducibility metadata\n\n"
            "Compare the metrics above with the Melyron run. Small "
            "differences can come from library versions; a large difference "
            "usually means a different dataset file was provided."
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
