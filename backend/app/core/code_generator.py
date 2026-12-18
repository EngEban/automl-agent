"""Generate portable, reproducible Jupyter notebooks for trained models."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path, PurePosixPath

from app.config.settings import settings
from app.core.model_catalog import EstimatorSpec, get_estimator_spec
from app.utils.filenames import dataset_artifact_filename

logger = logging.getLogger(__name__)


def _source_lines(source: str) -> list[str]:
    """Return notebook source in Jupyter's preferred line-oriented format."""
    return source.splitlines(keepends=True)


def _quoted(value: str) -> str:
    """Serialize a value as a safe Python string literal."""
    return json.dumps(str(value), ensure_ascii=False)


def _portable_filename(dataset_filename: str) -> str:
    """Return a safe basename that preserves the uploaded filename where possible."""
    raw_filename = str(dataset_filename or "").replace("\x00", "")
    filename = PurePosixPath(raw_filename.replace("\\", "/")).name
    filename = re.sub(r'[\x00-\x1f\x7f<>:"|?*]', "_", filename)
    filename = filename.rstrip(" .")
    return filename if filename not in {"", ".", ".."} else "data.csv"


def _notebook_estimator_spec(task_type: str, model_name: str) -> EstimatorSpec:
    """Resolve the catalog entry, preserving notebook defaults for old artifacts."""
    if task_type not in {"classification", "regression"}:
        raise ValueError("Notebook generation supports supervised tasks only.")
    task = task_type
    fallback_id = (
        "classification.logistic_regression"
        if task == "classification"
        else "regression.linear_regression"
    )
    try:
        return get_estimator_spec(model_name, task_type=task)
    except ValueError:
        return get_estimator_spec(fallback_id, task_type=task)


def _model_code(task_type: str, best_model_name: str, tuning_params: dict | None = None) -> str:
    """Generate the Python code for the winning catalog model with tuned params."""
    spec = _notebook_estimator_spec(task_type, best_model_name)
    base_model = spec.estimator_class
    params = dict(spec.notebook_parameters)

    if tuning_params:
        params.update(tuning_params)

    param_str = ", ".join(f"{k}={v!r}" for k, v in params.items())
    return f"{base_model}({param_str})"


def _evaluation_code(task_type: str) -> str:
    if task_type == "classification":
        return """# Classification metrics
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
print(f"Accuracy: {accuracy:.4f}")
print(f"F1 score: {f1:.4f}")
"""
    return """# Regression metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"R2 score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
"""


def _load_dataset_code(expected_filename: str) -> str:
    """Build the Colab-aware data-loading cell."""
    expected_literal = _quoted(expected_filename)
    return f"""# 1. Load the dataset
expected_filename = {expected_literal}

try:
    from google.colab import files
    print(f"Please upload {{expected_filename!r}}:")
    uploaded = files.upload()
    if not uploaded:
        raise FileNotFoundError("No file was uploaded.")
    if expected_filename not in uploaded:
        uploaded_names = ", ".join(repr(name) for name in uploaded)
        raise FileNotFoundError(
            f"The uploaded filename does not match {{expected_filename!r}}. "
            f"Uploaded file(s): {{uploaded_names}}."
        )
    file_path = expected_filename
except ImportError:
    file_path = expected_filename

if not os.path.isfile(file_path):
    raise FileNotFoundError(
        f"Dataset file {{expected_filename!r}} was not found in the notebook's "
        f"current directory ({{os.getcwd()!r}}). "
        "If you are running this locally, make sure to download the dataset "
        "from the web app and place it in the EXACT SAME folder as this notebook."
    )

try:
    df = pd.read_csv(file_path)
except pd.errors.EmptyDataError as exc:
    raise ValueError("The dataset file is empty.") from exc

df.columns = [str(column).strip().replace(" ", "_") for column in df.columns]
df = df.dropna(axis=1, how="all")

if df.empty:
    raise ValueError("The dataset contains no rows.")
if df.shape[1] == 0:
    raise ValueError("The dataset has no usable columns.")

print(f"Dataset shape: {{df.shape}}")
display(df.head())
"""


def generate_notebook(
    session_id: str,
    dataset_filename: str,
    target_column: str,
    task_type: str,
    best_model_name: str,
    tuning_params: dict | None = None,
    feature_selection: dict | None = None,
    dataset_name: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Generate a portable .ipynb file and return its path."""
    expected_filename = _portable_filename(dataset_filename)
    if task_type not in {"classification", "regression"}:
        raise ValueError("Notebook generation supports supervised tasks only.")
    
    model_spec = _notebook_estimator_spec(task_type, best_model_name)
    model_code = _model_code(task_type, best_model_name, tuning_params)

    imports = f"""import os
import numpy as np
import pandas as pd
from scipy import sparse
from IPython.display import display
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler
from {model_spec.sklearn_module} import {model_spec.estimator_class}

print("Libraries imported successfully.")
"""

    dataset_instructions = f"""## Dataset file

If you are running this notebook in Google Colab, run the loading cell below and upload `{expected_filename}` when prompted.

If you are running this locally, make sure to download the dataset from the web app and place it in the EXACT SAME folder as this notebook.
The filename must be exactly `{expected_filename}`.
"""

    load_dataset = _load_dataset_code(expected_filename)

    split_code = (
        """class_count = int(y.nunique())
class_sizes = y.value_counts()
if class_count < 2:
    raise ValueError("Classification requires at least two target classes.")
if int(class_sizes.min()) < 3:
    raise ValueError("Each target class needs at least three rows for a stratified train/test split.")

test_count = max(2, int(np.ceil(len(X) * 0.2)), class_count)
if len(X) - test_count < class_count:
    raise ValueError("Too few rows to place every class in both train and test sets.")
stratify = y
"""
        if task_type == "classification"
        else """test_count = max(2, int(np.ceil(len(X) * 0.2)))
stratify = None
"""
    )

    prepare_data = f"""# 2. Prepare features and target
target_col = {_quoted(target_column)}
if target_col not in df.columns:
    raise KeyError(f"Target column {{target_col!r}} not found.")

df = df.dropna(subset=[target_col]).drop_duplicates().reset_index(drop=True)
if len(df) < 2:
    raise ValueError("At least two rows with non-missing target values are required.")

X = df.drop(columns=[target_col])
numeric_columns = X.select_dtypes(include="number").columns
if len(numeric_columns):
    X.loc[:, numeric_columns] = X.loc[:, numeric_columns].replace([np.inf, -np.inf], np.nan)
if X.shape[1] == 0:
    raise ValueError("No usable feature columns remain.")

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

y = df[target_col]

{split_code}
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=test_count, random_state=42, stratify=stratify,
)

# Fit target-label mapping on the training labels after the split.
target_encoder = None
if y_train_raw.dtype == "object" or y_train_raw.dtype.name in {{"category", "string"}}:
    target_encoder = LabelEncoder()
    y_train = pd.Series(
        target_encoder.fit_transform(y_train_raw), name=target_col, index=y_train_raw.index
    )
    y_test = pd.Series(
        target_encoder.transform(y_test_raw), name=target_col, index=y_test_raw.index
    )
else:
    y_train, y_test = y_train_raw, y_test_raw

print(f"Train set: {{X_train.shape}}, Test set: {{X_test.shape}}")
"""

    if model_spec.requires_nonnegative_input:
        numeric_scaler = "MinMaxScaler(clip=True)"
    elif model_spec.requires_scaling:
        numeric_scaler = "StandardScaler()"
    else:
        numeric_scaler = '"passthrough"'

    preprocessing = f"""# 3. Build the preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ("scaler", {numeric_scaler}),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True, min_frequency=0.05, max_categories=50)),
])

transformers = []
if numeric_features: transformers.append(("num", numeric_transformer, numeric_features))
if categorical_features: transformers.append(("cat", categorical_transformer, categorical_features))
if not transformers: raise ValueError("No supported feature columns remain.")

preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=1.0)
print("Preprocessor built successfully.")
"""

    input_adapter = "safe_dense_input" if not model_spec.supports_sparse_input else "passthrough"
    max_dense_conversion_mb = int(settings.MAX_DENSE_CONVERSION_MB)
    max_dense_features = model_spec.max_dense_features
    training = f"""# 4. Define and train the winning model
model = {model_code}
MAX_DENSE_CONVERSION_MB = {max_dense_conversion_mb}
MAX_DENSE_FEATURES = {max_dense_features!r}
def safe_dense_input(values):
    if MAX_DENSE_FEATURES is not None and values.shape[1] > MAX_DENSE_FEATURES:
        raise MemoryError(
            f"Dense input has {{values.shape[1]}} features; the model limit is "
            f"{{MAX_DENSE_FEATURES}}. Reduce features or use a compatible model."
        )
    if not sparse.issparse(values):
        return values
    required_bytes = int(values.shape[0]) * int(values.shape[1]) * np.dtype(values.dtype).itemsize
    if required_bytes > MAX_DENSE_CONVERSION_MB * 1024 * 1024:
        raise MemoryError(
            f"Dense conversion needs {{required_bytes / (1024 ** 2):.1f}} MiB; "
            f"the limit is {{MAX_DENSE_CONVERSION_MB}} MiB. Use a sparse-compatible "
            "model or reduce rows/features before training."
        )
    return values.toarray()

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model_input", FunctionTransformer(safe_dense_input, accept_sparse=True) if {input_adapter!r} == "safe_dense_input" else "passthrough"),
    ("model", model),
])
pipeline.fit(X_train, y_train)
print("Model trained successfully.")
"""

    evaluation = """# 5. Evaluate the model
y_pred = pipeline.predict(X_test)
""" + _evaluation_code(task_type)

    notebook_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _source_lines(
                f"# AutoML Agent: Reproducible Pipeline\n\nTarget: `{target_column}`\n\nTask: `{task_type}`\n\nModel: `{best_model_name}`"
            ),
        },
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(imports)},
        {"cell_type": "markdown", "metadata": {}, "source": _source_lines(dataset_instructions)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(load_dataset)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(prepare_data)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(preprocessing)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(training)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(evaluation)},
    ]
    recorded_selection = feature_selection if isinstance(feature_selection, dict) else {}
    if recorded_selection.get("enabled") is True:
        selection_markdown = (
            "## Recorded feature-selection result\n\n"
            f"The original AutoML training run applied `{recorded_selection.get('method', 'unknown')}` "
            f"to {recorded_selection.get('input_features', 'unknown')} transformed training features and retained "
            f"{recorded_selection.get('retained_features', 'unknown')}. The selector was fitted on the final "
            "training partition only; holdout rows were excluded. The folds may select different feature sets.\n\n"
            "The notebook below is a portable estimator retraining example and does not refit this recorded "
            "selector. Its outputs must not be interpreted as a reproduction of the selected-feature model. "
            "Use the registered model artifact for inference with the fitted selector. The registered model "
            "metrics contain the recorded transformed feature names and scores."
        )
        notebook_cells.insert(1, {
            "cell_type": "markdown",
            "metadata": {},
            "source": _source_lines(selection_markdown),
        })

    notebook = {
        "cells": notebook_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"codemirror_mode": {"name": "ipython", "version": 3}, "file_extension": ".py", "mimetype": "text/x-python", "name": "python", "nbconvert_exporter": "python", "pygments_lexer": "ipython3", "version": "3.11.9"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    session_dir = (settings.STORAGE_DIR / "sessions" / session_id).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    try:
        destination_dir.relative_to(session_dir)
    except ValueError as exc:
        raise ValueError("Notebook output directory must remain inside its session storage.") from exc
    notebook_name = dataset_name or Path(dataset_filename).stem
    output_path = destination_dir / dataset_artifact_filename(notebook_name, "notebook")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with output_path.open("w", encoding="utf-8") as notebook_file:
        json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
        notebook_file.write("\n")

    logger.info("Generated Jupyter Notebook: %s", output_path)
    return output_path


def generate_clustering_notebook(
    *,
    session_id: str,
    dataset_name: str,
    configuration,
    model_manifest: dict,
    source_row_scope: str,
    source_row_count: int | None,
    processed_row_count: int,
    source_row_mapping_sha256: str,
    metric_sample_rows: int,
    output_dir: Path | None = None,
) -> Path:
    """Generate a Melyron-backed reproducibility notebook for clustering.

    The notebook calls the same loader, canonical validator, feature-only
    preparation and metric service as the worker. It intentionally requires a
    compatible Melyron backend environment instead of copying preprocessing
    logic into generated code.
    """
    from app.schemas.execution_configuration import TargetlessExecutionConfiguration
    from app.core import model_catalog

    canonical = (
        configuration
        if isinstance(configuration, TargetlessExecutionConfiguration)
        else TargetlessExecutionConfiguration.model_validate(configuration)
    )
    if canonical.task_type != "clustering":
        raise ValueError("Clustering notebook generation requires a clustering configuration.")
    spec = model_catalog.get_estimator_spec(canonical.estimator_id, task_type="clustering")
    if spec.id != canonical.estimator_id or spec.requires_target:
        raise ValueError("Notebook generation requires a targetless catalog estimator ID.")
    if not isinstance(model_manifest, dict):
        raise ValueError("A persisted model manifest is required for clustering notebooks.")
    if model_manifest.get("estimator_id") != spec.id or model_manifest.get("task_type") != "clustering":
        raise ValueError("The model manifest does not match the clustering configuration.")
    if not isinstance(model_manifest.get("dependency_versions"), dict):
        raise ValueError("The model manifest does not contain dependency compatibility metadata.")
    dependency_versions = model_manifest["dependency_versions"]
    expected_dependency_keys = {"python", "scikit_learn", "numpy", "scipy", "joblib"}
    if set(dependency_versions) != expected_dependency_keys or any(
        not isinstance(value, str) or not value.strip()
        for value in dependency_versions.values()
    ):
        raise ValueError("The model manifest has incomplete dependency compatibility metadata.")
    if (
        not isinstance(source_row_mapping_sha256, str)
        or len(source_row_mapping_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_row_mapping_sha256.casefold())
    ):
        raise ValueError("A valid source-row mapping SHA-256 is required for clustering notebooks.")

    options = canonical.model_dump(
        mode="json",
        exclude={"session_id", "resource_limits"},
    )
    config_json = json.dumps(options, ensure_ascii=False, sort_keys=True)
    dependency_json = json.dumps(
        model_manifest["dependency_versions"], ensure_ascii=False, sort_keys=True
    )
    supports_predict = "predict" in model_manifest.get("new_row_operations", [])
    safe_name = str(dataset_name or "dataset").replace("\\", "/").rsplit("/", 1)[-1]
    safe_name = Path(safe_name).stem[:120] or "dataset"
    original_source_rows = source_row_count if source_row_count is not None else processed_row_count
    loaded_rows = original_source_rows
    row_scope = source_row_scope if source_row_scope in {"full_source", "loaded_sample", "provided_frame"} else "provided_frame"
    prediction_section = """
if NEW_ROWS_PATH:
    new_rows_path = Path(NEW_ROWS_PATH).expanduser()
    if not new_rows_path.is_file():
        raise FileNotFoundError(f"New-rows CSV was not found: {new_rows_path}")
    new_rows = load_from_bytes(new_rows_path.read_bytes(), new_rows_path.name)
    missing = [name for name in EXPECTED_FEATURE_COLUMNS if name not in new_rows.columns]
    if missing:
        raise KeyError(f"New rows are missing selected feature columns: {missing}")
    transformed_new_rows = prepared.fitted_pipeline.transform(
        new_rows.loc[:, EXPECTED_FEATURE_COLUMNS]
    )
    new_predictions = estimator.predict(transformed_new_rows)
    pd.DataFrame({"input_row_position": range(len(new_predictions)), "cluster_label": new_predictions}).to_csv(
        "new_row_cluster_predictions.csv", index=False
    )
    print("Saved new_row_cluster_predictions.csv")
else:
    print("Set NEW_ROWS_PATH to request new-row cluster predictions.")
""" if supports_predict else ""
    prediction_markdown = (
        "This catalog manifest declares `predict` for new rows. The optional cell transforms new rows with the "
        "same fitted Melyron pipeline before calling the estimator."
        if supports_predict
        else "This catalog manifest does not declare new-row prediction. This notebook only reports fitted-row labels."
    )
    scope_note = (
        f"The original run used a loaded sample of {processed_row_count} rows from {original_source_rows} source rows. "
        "Use the same source file, Melyron loader settings, and random "
        "state so the loaded rows and their source mapping match. The notebook verifies the mapping hash and "
        "stops if the selected rows differ."
        if row_scope == "loaded_sample"
        else "The original run covered the full source rows available to Melyron's loader. The notebook verifies "
        "that the reconstructed source-row mapping matches the run."
    )

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _source_lines(
                f"# Clustering reproduction: {safe_name}\n\n"
                f"Estimator: `{spec.display_name}` (`{spec.id}`)\n\n"
                f"Task: `clustering`\n\n"
                "This notebook requires the Melyron backend checkout and a Python environment whose "
                "recorded dependency versions match the saved artifact manifest. It re-fits the estimator "
                "from the supplied dataset using the recorded configuration; it does not load the fitted model.\n\n"
                f"Data scope: `{row_scope}` ({processed_row_count} loaded/fitted rows; {original_source_rows} source rows). {scope_note}\n\n"
                "The optional evaluation column is used only as an exclusion name. Its values are never read, "
                "preprocessed, or passed to fitting. Duplicate observations and row order are retained."
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Check the exact dependency versions saved in the artifact before importing Melyron or scikit-learn.\nimport importlib.metadata as package_metadata\nimport json\nimport platform\nfrom pathlib import Path\n\nEXPECTED_DEPENDENCIES = {dependency_json}\nDISTRIBUTIONS = {{"scikit_learn": "scikit-learn", "numpy": "numpy", "scipy": "scipy", "joblib": "joblib"}}\ncurrent_dependencies = {{"python": platform.python_version()}}\nfor key, distribution in DISTRIBUTIONS.items():\n    current_dependencies[key] = package_metadata.version(distribution)\nversion_mismatches = {{\n    key: {{"saved": expected, "current": current_dependencies.get(key)}}\n    for key, expected in EXPECTED_DEPENDENCIES.items()\n    if current_dependencies.get(key) != expected\n}}\nif version_mismatches:\n    raise RuntimeError(\n        "This notebook requires the artifact's exact Python, scikit-learn, NumPy, SciPy, and joblib "\n        f"versions. Mismatches: {{json.dumps(version_mismatches, sort_keys=True)}}"\n    )\nprint("Dependency versions match the saved Melyron artifact manifest.")\n'''),
        },
        {
            "cell_type": "markdown", "metadata": {},
            "source": _source_lines(
                "## Dataset and Melyron environment\n\n"
                "Open the notebook from the Melyron backend environment (with `backend/` as the working "
                "directory, or an installed checkout on `PYTHONPATH`). Set `DATASET_PATH` below to the "
                "original file used by the run. No developer-specific path is embedded.\n\n"
                f"{prediction_markdown}"
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Configure local paths; keep the input file unchanged.\nDATASET_PATH = Path("replace/with/dataset.csv")\nOUTPUT_PATH = Path("clustering_fitted_rows.csv")\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Load through Melyron's production data loader to preserve its parsing, column normalization, duplicate rows, and sampling policy.\nimport hashlib\nimport json\nimport numpy as np\nimport pandas as pd\nfrom scipy import sparse\nfrom IPython.display import display\n\nfrom app.core.data_loader import load_from_bytes\nfrom app.core.model_catalog import get_estimator_spec\nfrom app.schemas.execution_configuration import TargetlessExecutionOptions\nfrom app.services.clustering_evaluation import evaluate_clustering\nfrom app.services.execution_configuration import validate_targetless_execution_configuration\nfrom app.services.targetless_preparation import prepare_targetless_features\n\nif not DATASET_PATH.is_file():\n    raise FileNotFoundError(f"Set DATASET_PATH to the input dataset; not found: {{DATASET_PATH}}")\ndf = load_from_bytes(DATASET_PATH.read_bytes(), DATASET_PATH.name)\nEXPECTED_FEATURE_COLUMNS = {json.dumps(canonical.feature_columns, ensure_ascii=False)}\nEXPECTED_SOURCE_ROW_SCOPE = {row_scope!r}\nEXPECTED_SOURCE_ROW_COUNT = {loaded_rows}\nEXPECTED_PROCESSED_ROWS = {processed_row_count}\nEXPECTED_SOURCE_MAPPING_SHA256 = {source_row_mapping_sha256!r}\nif len(df) != EXPECTED_PROCESSED_ROWS:\n    raise ValueError(\n        f"Loaded {{len(df)}} rows but this run fitted {{EXPECTED_PROCESSED_ROWS}}. "\n        "Use the same Melyron-loaded dataset or sample settings as the original run."\n    )\nmissing_features = [name for name in EXPECTED_FEATURE_COLUMNS if name not in df.columns]\nif missing_features:\n    raise KeyError(f"Selected features are missing: {{missing_features}}")\nprint(f"Loaded {{len(df)}} rows; selected features in saved order: {{EXPECTED_FEATURE_COLUMNS}}")\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Validate the canonical configuration and use Melyron's feature-only preprocessing implementation.\nSAVED_OPTIONS = json.loads({json.dumps(config_json, ensure_ascii=False)})\noptions = TargetlessExecutionOptions.model_validate(SAVED_OPTIONS)\nconfiguration = validate_targetless_execution_configuration("notebook-reproduction", options, df)\nif configuration.feature_columns != EXPECTED_FEATURE_COLUMNS:\n    raise ValueError("Resolved feature order differs from the saved run configuration.")\nprepared = prepare_targetless_features(df, configuration)\nif prepared.output_row_count != EXPECTED_PROCESSED_ROWS:\n    raise ValueError("Prepared row count differs from the saved run.")\nif prepared.source_row_scope != EXPECTED_SOURCE_ROW_SCOPE:\n    raise ValueError(\n        f"Source row scope differs: saved={{EXPECTED_SOURCE_ROW_SCOPE}}, "\n        f"current={{prepared.source_row_scope}}. Use the same data and loader settings."\n    )\nsource_mapping_json = json.dumps(\n    list(prepared.source_row_mapping), ensure_ascii=False, separators=(",", ":"), default=str\n)\nsource_mapping_hash = hashlib.sha256(source_mapping_json.encode("utf-8")).hexdigest()\nif source_mapping_hash != EXPECTED_SOURCE_MAPPING_SHA256:\n    raise ValueError(\n        "Source-row mapping differs from the original run. Use the exact Melyron-loaded dataset "\n        "and sampling settings before exporting fitted-row outputs."\n    )\nprint(f"Prepared matrix: {{prepared.matrix.shape}} ({{prepared.representation}})")\nprint(f"Source-row scope: {{prepared.source_row_scope}}; original rows: {{prepared.original_source_row_count}}")\n'''),
        },
        {
            "cell_type": "markdown", "metadata": {},
            "source": _source_lines(
                "## Fit the saved estimator and inspect clustering quality\n\n"
                "The saved stable catalog ID and effective parameters are used directly. Metrics are internal "
                "clustering diagnostics; no target-based or supervised scores are computed."
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''ESTIMATOR_ID = {canonical.estimator_id!r}\nESTIMATOR_PARAMETERS = {json.dumps(canonical.estimator_parameters, ensure_ascii=False, sort_keys=True)}\nMETRIC_SAMPLE_ROWS = {int(metric_sample_rows)}\nspec = get_estimator_spec(ESTIMATOR_ID, task_type="clustering")\nif spec.id != ESTIMATOR_ID:\n    raise ValueError("The saved estimator ID is no longer present in the Melyron catalog.")\nestimator = spec.factory()\nestimator.set_params(**ESTIMATOR_PARAMETERS)\nif "fit_predict" not in spec.supported_methods or not callable(getattr(estimator, "fit_predict", None)):\n    raise RuntimeError(f"{{ESTIMATOR_ID}} no longer supports fit_predict.")\nlabels = estimator.fit_predict(prepared.matrix)\nevaluation = evaluate_clustering(\n    ESTIMATOR_ID, prepared.matrix, labels, estimator=estimator,\n    max_metric_rows=max(2, METRIC_SAMPLE_ROWS),\n)\nprint(f"Clusters: {{evaluation['cluster_count']}}")\nprint(f"Cluster sizes (including any algorithm-specific noise label): {{evaluation['cluster_size_distribution']}}")\nprint(f"Noise rows: {{evaluation['noise_count']}} ({{evaluation['noise_ratio']:.1%}})")\nprint(f"Quality metrics: {{evaluation['metrics']}}")\nprint(f"Metric warnings: {{evaluation['warnings']}}")\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Export labels beside their exact source-row identifiers; raw source columns are not copied.\nlabels = np.asarray(labels).reshape(-1)\nif len(labels) != len(prepared.source_row_mapping):\n    raise ValueError("Fitted labels and source-row mapping are misaligned.")\noutput = pd.DataFrame({{\n    "source_row_id": list(prepared.source_row_mapping),\n    "cluster_label": labels,\n}})\noutput.to_csv(OUTPUT_PATH, index=False)\nprint(f"Saved {{OUTPUT_PATH}} ({{len(output)}} fitted rows; source scope={{prepared.source_row_scope}})")\ndisplay(output.head())\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Plot a deterministic bounded sample from the first two transformed features.\nimport matplotlib.pyplot as plt\nplot_rows = np.linspace(0, prepared.output_row_count - 1, min(5000, prepared.output_row_count), dtype=int)\nplot_width = min(2, prepared.output_feature_count)\nplot_values = prepared.matrix[plot_rows, :plot_width]\nif sparse.issparse(plot_values):\n    plot_values = plot_values.toarray()\nelse:\n    plot_values = np.asarray(plot_values)\nplot_labels = labels[plot_rows]\nplt.figure(figsize=(8, 6))\nif plot_width >= 2:\n    plt.scatter(plot_values[:, 0], plot_values[:, 1], c=plot_labels, s=18, alpha=0.75, cmap="tab20")\n    plt.xlabel(prepared.output_feature_names[0])\n    plt.ylabel(prepared.output_feature_names[1])\nelse:\n    plt.scatter(plot_rows, plot_values[:, 0], c=plot_labels, s=18, alpha=0.75, cmap="tab20")\n    plt.xlabel("Fitted-row position")\n    plt.ylabel(prepared.output_feature_names[0])\nplt.title("Fitted-row cluster assignments (bounded display sample)")\nplt.colorbar(label="Cluster label")\nplt.tight_layout()\nplt.show()\n'''),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(f'''# Cluster centers are aggregate outputs when the estimator supplies them.\ncenters = getattr(estimator, "cluster_centers_", None)\nif centers is not None:\n    centers = np.asarray(centers)\n    print(f"Cluster centers shape: {{centers.shape}}")\n    display(pd.DataFrame(centers[:100], columns=prepared.output_feature_names[:centers.shape[1]]))\nif hasattr(estimator, "inertia_"):\n    print(f"Inertia: {{float(estimator.inertia_)}}")\n'''),
        },
    ]
    if supports_predict:
        cells.extend([
            {
                "cell_type": "markdown", "metadata": {},
                "source": _source_lines("## Optional new-row predictions\n\n" + prediction_markdown),
            },
            {
                "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": _source_lines(f'''NEW_ROWS_PATH = ""  # Optional CSV path; leave empty to skip.\n{prediction_section}'''),
            },
        ])

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    session_dir = (settings.STORAGE_DIR / "sessions" / str(session_id)).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    try:
        destination_dir.relative_to(session_dir)
    except ValueError as exc:
        raise ValueError("Notebook output directory must remain inside its session storage.") from exc
    output_path = destination_dir / "clustering_reproduction.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{os.urandom(8).hex()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as notebook_file:
            json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
            notebook_file.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    logger.info("Generated clustering reproduction notebook: %s", output_path)
    return output_path


def generate_anomaly_notebook(
    *,
    session_id: str,
    dataset_name: str,
    configuration,
    model_manifest: dict,
    source_row_scope: str,
    source_row_count: int | None,
    processed_row_count: int,
    source_row_mapping_sha256: str,
    output_dir: Path | None = None,
) -> Path:
    """Generate a Melyron-backed anomaly reproduction notebook."""
    from app.schemas.execution_configuration import TargetlessExecutionConfiguration
    from app.core import model_catalog

    canonical = (
        configuration
        if isinstance(configuration, TargetlessExecutionConfiguration)
        else TargetlessExecutionConfiguration.model_validate(configuration)
    )
    if canonical.task_type != "anomaly_detection":
        raise ValueError("Anomaly notebook generation requires an anomaly detection configuration.")
    spec = model_catalog.get_estimator_spec(canonical.estimator_id, task_type="anomaly_detection")
    if spec.id != canonical.estimator_id or spec.requires_target:
        raise ValueError("Notebook generation requires a targetless anomaly catalog estimator ID.")
    if not isinstance(model_manifest, dict) or model_manifest.get("estimator_id") != spec.id or model_manifest.get("task_type") != "anomaly_detection":
        raise ValueError("The anomaly manifest does not match the saved configuration.")
    dependency_versions = model_manifest.get("dependency_versions")
    expected_dependency_keys = {"python", "scikit_learn", "numpy", "scipy", "joblib"}
    if not isinstance(dependency_versions, dict) or set(dependency_versions) != expected_dependency_keys or any(
        not isinstance(value, str) or not value.strip() for value in dependency_versions.values()
    ):
        raise ValueError("The anomaly manifest has incomplete dependency compatibility metadata.")
    if (
        not isinstance(source_row_mapping_sha256, str)
        or len(source_row_mapping_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_row_mapping_sha256.casefold())
    ):
        raise ValueError("A valid source-row mapping SHA-256 is required for anomaly notebooks.")
    contract = model_manifest.get("anomaly_output_contract")
    expected_contract = model_catalog.anomaly_output_contract(spec, canonical.estimator_parameters)
    if contract != expected_contract:
        raise ValueError("The anomaly manifest output contract does not match the saved configuration.")

    options = canonical.model_dump(mode="json", exclude={"session_id", "resource_limits"})
    config_json = json.dumps(options, ensure_ascii=False, sort_keys=True)
    safe_name = str(dataset_name or "dataset").replace("\\", "/").rsplit("/", 1)[-1]
    safe_name = Path(safe_name).stem[:120] or "dataset"
    original_source_rows = source_row_count if source_row_count is not None else processed_row_count
    row_scope = source_row_scope if source_row_scope in {"full_source", "loaded_sample", "provided_frame"} else "provided_frame"
    novelty = contract.get("novelty")
    fitted_output_note = (
        "LOF novelty mode fits the reference data only. It does not call predict, decision_function, or score_samples on the fitted rows."
        if spec.id == "anomaly_detection.local_outlier_factor" and novelty is True
        else "Fitted-row labels and scores are reproduced with the catalog-declared training operations."
    )
    score_methods = [
        operation for operation in model_manifest.get("new_row_operations", [])
        if operation in {"score_samples", "decision_function"}
        and operation in contract.get("raw_score_directions", {})
    ]
    output_operations = list(model_manifest.get("new_row_operations", []))
    scope_note = (
        f"The run processed {processed_row_count} loaded sample rows out of {original_source_rows} source rows. Use the same loader and sampling settings."
        if row_scope == "loaded_sample"
        else f"The run processed {processed_row_count} source rows with scope {row_scope}."
    )

    def replace_tokens(template: str) -> str:
        replacements = {
            "__CONFIG_JSON__": json.dumps(config_json, ensure_ascii=False),
            "__DEPENDENCIES__": json.dumps(dependency_versions, ensure_ascii=False, sort_keys=True),
            "__ESTIMATOR_ID__": json.dumps(spec.id),
            "__PARAMETERS__": json.dumps(canonical.estimator_parameters, ensure_ascii=False, sort_keys=True),
            "__FEATURES__": json.dumps(canonical.feature_columns, ensure_ascii=False),
            "__SOURCE_SCOPE__": json.dumps(row_scope),
            "__SOURCE_COUNT__": str(int(original_source_rows)),
            "__PROCESSED_ROWS__": str(int(processed_row_count)),
            "__MAPPING_SHA256__": json.dumps(source_row_mapping_sha256),
            "__NEW_OPERATIONS__": json.dumps(output_operations),
            "__SCORE_METHODS__": json.dumps(score_methods),
        }
        for token, value in replacements.items():
            template = template.replace(token, value)
        return template

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _source_lines(
                f"# Anomaly detection reproduction: {safe_name}\n\n"
                f"Estimator: `{spec.display_name}` (`{spec.id}`)\n\n"
                f"Data scope: `{row_scope}` ({processed_row_count} processed rows; {original_source_rows} source rows). {scope_note}\n\n"
                f"{fitted_output_note} The notebook uses the exact Melyron feature order, saved preprocessing, estimator parameters, source-row mapping, and score orientation.\n\n"
                "Higher normalized anomaly scores mean more anomalous. Scores are not probabilities and are not directly comparable across model families."
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''# Verify the versions recorded in the artifact manifest before fitting.
import importlib.metadata as package_metadata
import json
import platform
from pathlib import Path

EXPECTED_DEPENDENCIES = __DEPENDENCIES__
DISTRIBUTIONS = {"scikit_learn": "scikit-learn", "numpy": "numpy", "scipy": "scipy", "joblib": "joblib"}
current_dependencies = {"python": platform.python_version()}
for key, distribution in DISTRIBUTIONS.items():
    current_dependencies[key] = package_metadata.version(distribution)
version_mismatches = {
    key: {"saved": expected, "current": current_dependencies.get(key)}
    for key, expected in EXPECTED_DEPENDENCIES.items()
    if current_dependencies.get(key) != expected
}
if version_mismatches:
    raise RuntimeError(f"Install the artifact's recorded dependencies before reproducing this run: {json.dumps(version_mismatches, sort_keys=True)}")
print("Recorded dependency versions match.")
''')),
        },
        {
            "cell_type": "markdown", "metadata": {},
            "source": _source_lines(
                "## Dataset and feature-only preparation\n\n"
                "Set `DATASET_PATH` to the input file. Open this notebook in the Melyron backend environment; no developer-specific path or credentials are embedded. The optional evaluation label is excluded from preparation and fitting."
            ),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''DATASET_PATH = Path("replace/with/dataset.csv")
OUTPUT_PATH = Path("anomaly_fitted_rows.csv")

import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse
from IPython.display import display

from app.core.data_loader import load_from_bytes
from app.schemas.execution_configuration import TargetlessExecutionOptions
from app.services.execution_configuration import validate_targetless_execution_configuration
from app.services.targetless_preparation import prepare_targetless_features

if not DATASET_PATH.is_file():
    raise FileNotFoundError(f"Set DATASET_PATH to the original input file: {DATASET_PATH}")
df = load_from_bytes(DATASET_PATH.read_bytes(), DATASET_PATH.name)
EXPECTED_FEATURE_COLUMNS = __FEATURES__
EXPECTED_SOURCE_ROW_SCOPE = __SOURCE_SCOPE__
EXPECTED_SOURCE_ROW_COUNT = __SOURCE_COUNT__
EXPECTED_PROCESSED_ROWS = __PROCESSED_ROWS__
EXPECTED_SOURCE_MAPPING_SHA256 = __MAPPING_SHA256__
if len(df) != EXPECTED_PROCESSED_ROWS:
    raise ValueError(f"Loaded {len(df)} rows, but the saved run processed {EXPECTED_PROCESSED_ROWS}. Use the same source and sampling settings.")
missing = [name for name in EXPECTED_FEATURE_COLUMNS if name not in df.columns]
if missing:
    raise KeyError(f"Saved feature columns are missing: {missing}")

SAVED_OPTIONS = json.loads(__CONFIG_JSON__)
configuration = validate_targetless_execution_configuration(
    "notebook-reproduction", TargetlessExecutionOptions.model_validate(SAVED_OPTIONS), df
)
if configuration.feature_columns != EXPECTED_FEATURE_COLUMNS:
    raise ValueError("Resolved feature order differs from the saved run.")
prepared = prepare_targetless_features(df, configuration)
if prepared.output_row_count != EXPECTED_PROCESSED_ROWS or prepared.source_row_scope != EXPECTED_SOURCE_ROW_SCOPE:
    raise ValueError("Prepared rows or source scope differ from the saved run.")
mapping_json = json.dumps(list(prepared.source_row_mapping), ensure_ascii=False, separators=(",", ":"), default=str)
if hashlib.sha256(mapping_json.encode("utf-8")).hexdigest() != EXPECTED_SOURCE_MAPPING_SHA256:
    raise ValueError("Source-row mapping differs from the original run; verify the exact dataset and loader settings.")
print(f"Prepared {prepared.output_row_count} rows and {prepared.output_feature_count} transformed features.")
''')),
        },
        {
            "cell_type": "markdown", "metadata": {},
            "source": _source_lines("## Fit, label, score, and interpret the threshold\n\n" + fitted_output_note),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''from app.core.artifact_manifest import validate_model_manifest
from app.core.model_catalog import anomaly_output_contract, get_estimator_spec
from app.services.anomaly_evaluation import build_threshold_metadata, evaluate_external_anomaly_labels, orient_anomaly_scores

ESTIMATOR_ID = __ESTIMATOR_ID__
ESTIMATOR_PARAMETERS = __PARAMETERS__
NEW_ROW_OPERATIONS = __NEW_OPERATIONS__
NEW_ROW_SCORE_METHODS = __SCORE_METHODS__
SAVED_MANIFEST = json.loads(__MANIFEST_JSON__)
validated_manifest = validate_model_manifest(SAVED_MANIFEST)
spec = get_estimator_spec(ESTIMATOR_ID, task_type="anomaly_detection")
contract = anomaly_output_contract(spec, ESTIMATOR_PARAMETERS)
if contract != validated_manifest["anomaly_output_contract"]:
    raise ValueError("The current catalog contract differs from the saved manifest.")
estimator = spec.factory()
estimator.set_params(**ESTIMATOR_PARAMETERS)

if ESTIMATOR_ID == "anomaly_detection.local_outlier_factor" and contract["novelty"] is True:
    estimator.fit(prepared.matrix)
    model_labels = raw_scores = anomaly_scores = None
    print("LOF novelty mode fitted the reference data only; fitted-row scoring methods were not called.")
else:
    model_labels = np.asarray(estimator.fit_predict(prepared.matrix)).reshape(-1)
    if len(model_labels) != prepared.output_row_count or not set(np.unique(model_labels)).issubset({-1, 1}):
        raise ValueError("Estimator labels are malformed or misaligned.")
    score_method = contract["primary_raw_score_method"]
    raw_values = getattr(estimator, score_method) if score_method == "negative_outlier_factor_" else getattr(estimator, score_method)(prepared.matrix)
    raw_scores = np.asarray(raw_values, dtype=np.float64).reshape(-1)
    if len(raw_scores) != len(model_labels) or not np.isfinite(raw_scores).all():
        raise ValueError("Estimator scores are malformed or misaligned.")
    anomaly_scores = orient_anomaly_scores(raw_scores, contract["raw_score_direction"])
    if not np.array_equal(np.asarray(model_labels), np.where(np.asarray(model_labels) == -1, -1, 1)):
        raise ValueError("Estimator labels must be +1 for inliers and -1 for anomalies.")
    print(f"Fitted rows: {len(model_labels)}; anomalies: {int(np.count_nonzero(model_labels == -1))}; inliers: {int(np.count_nonzero(model_labels == 1))}.")

threshold = build_threshold_metadata(
    estimator, spec, ESTIMATOR_PARAMETERS,
    raw_score_method=contract["primary_raw_score_method"],
)
print(f"Raw score method: {contract['primary_raw_score_method']}; direction: {contract['raw_score_direction']}")
print(f"Threshold metadata: {threshold}")
print("Normalized anomaly scores are not probabilities.")
''').replace("__MANIFEST_JSON__", json.dumps(json.dumps(model_manifest, ensure_ascii=False, sort_keys=True), ensure_ascii=False))),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''external_evaluation = None
if configuration.evaluation_target_column is not None and configuration.evaluation_anomaly_label_value is not None:
    if model_labels is None or anomaly_scores is None:
        external_evaluation = {
            "status": "skipped",
            "warning": "No fitted-row outputs are available for this estimator mode.",
        }
    else:
        # The evaluation column is read only after fitting and never enters prepared.matrix.
        external_evaluation = evaluate_external_anomaly_labels(
            df[configuration.evaluation_target_column].to_numpy(),
            model_labels,
            anomaly_scores,
            anomaly_label_value=configuration.evaluation_anomaly_label_value,
            evaluation_scope="in_sample_fitted_rows",
        )
    print("Optional evaluation is post-fit and in-sample:", external_evaluation)
else:
    print("No explicit anomaly-label mapping was supplied; external evaluation is omitted.")

if model_labels is not None:
    output = pd.DataFrame({
        "source_row_id": list(prepared.source_row_mapping),
        "model_label": np.asarray(model_labels, dtype=int),
        "normalized_label": np.where(np.asarray(model_labels) == -1, "anomaly", "inlier"),
        "raw_score": raw_scores,
        "raw_score_method": contract["primary_raw_score_method"],
        "raw_score_direction": contract["raw_score_direction"],
        "anomaly_score": anomaly_scores,
    })
    output.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH} with {len(output)} aligned fitted rows.")
    display(output.head())
else:
    output = None
    print("No fitted-row output file was created for this LOF novelty mode.")
''')),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''import matplotlib.pyplot as plt

if anomaly_scores is not None and len(anomaly_scores):
    plt.figure(figsize=(8, 4.5))
    plt.hist(anomaly_scores, bins=min(40, max(8, int(np.sqrt(len(anomaly_scores))))), color="#567a69", edgecolor="white")
    threshold_value = threshold.get("anomaly_score_threshold") if threshold.get("available") else None
    if isinstance(threshold_value, (int, float)) and np.isfinite(threshold_value):
        plt.axvline(float(threshold_value), color="#a84f3f", linestyle="--", label="Oriented estimator threshold")
        plt.legend()
    plt.xlabel("Normalized anomaly score (higher = more anomalous)")
    plt.ylabel("Rows")
    plt.title("Anomaly score distribution; scores are not probabilities")
    plt.tight_layout()
    plt.show()

    numeric_features = [name for name in EXPECTED_FEATURE_COLUMNS if pd.api.types.is_numeric_dtype(df[name])]
    if numeric_features:
        first_feature = numeric_features[0]
        plot_positions = np.linspace(0, len(anomaly_scores) - 1, num=min(3000, len(anomaly_scores)), dtype=int)
        # Reproduction data uses the same loaded row order when it is not sampled; for sampled runs use the saved mapping lookup.
        source_ids = df.attrs.get("_source_row_ids", list(range(len(df))))
        def source_key(value):
            return (type(value.item() if hasattr(value, "item") else value).__name__, repr(value.item() if hasattr(value, "item") else value))
        positions_by_id = {source_key(value): index for index, value in enumerate(source_ids)}
        aligned = [positions_by_id.get(source_key(value), -1) for value in prepared.source_row_mapping]
        valid_positions = [pos for pos in plot_positions if aligned[pos] >= 0]
        if valid_positions:
            x_values = [float(df.iloc[aligned[pos]][first_feature]) for pos in valid_positions]
            plt.figure(figsize=(8, 4.5))
            plt.scatter(x_values, anomaly_scores[valid_positions], c=np.asarray(model_labels)[valid_positions] == -1, s=15, alpha=0.7, cmap="coolwarm")
            plt.xlabel(first_feature)
            plt.ylabel("Normalized anomaly score (higher = more anomalous)")
            plt.title("Feature versus anomaly score (bounded sample)")
            plt.tight_layout()
            plt.show()
        if len(numeric_features) >= 2 and model_labels is not None:
            left, right = numeric_features[:2]
            x_values = [float(df.iloc[aligned[pos]][left]) for pos in valid_positions]
            y_values = [float(df.iloc[aligned[pos]][right]) for pos in valid_positions]
            colors = np.asarray(model_labels)[valid_positions] == -1
            plt.figure(figsize=(7, 5.5))
            plt.scatter(x_values, y_values, c=colors, s=16, alpha=0.7, cmap="coolwarm")
            plt.xlabel(left)
            plt.ylabel(right)
            plt.title("Selected features colored by anomaly label")
            plt.tight_layout()
            plt.show()
else:
    print("Fitted-row score visualizations are unavailable in LOF novelty mode.")
''')),
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _source_lines(replace_tokens(r'''if "predict" not in NEW_ROW_OPERATIONS:
    print("The saved manifest does not support new-row anomaly scoring for this estimator mode.")
else:
    NEW_ROWS_PATH = ""  # Optional CSV containing exactly the saved input feature columns.
    if NEW_ROWS_PATH:
        new_path = Path(NEW_ROWS_PATH).expanduser()
        if not new_path.is_file():
            raise FileNotFoundError(f"New-row file was not found: {new_path}")
        new_rows = load_from_bytes(new_path.read_bytes(), new_path.name)
        missing = [name for name in EXPECTED_FEATURE_COLUMNS if name not in new_rows.columns]
        if missing:
            raise KeyError(f"New rows are missing features: {missing}")
        transformed = prepared.fitted_pipeline.transform(new_rows.loc[:, EXPECTED_FEATURE_COLUMNS])
        new_labels = np.asarray(estimator.predict(transformed), dtype=int).reshape(-1)
        new_results = pd.DataFrame({
            "input_row_position": np.arange(len(new_labels)),
            "model_label": new_labels,
            "normalized_label": np.where(new_labels == -1, "anomaly", "inlier"),
        })
        for method in NEW_ROW_SCORE_METHODS:
            raw_new = np.asarray(getattr(estimator, method)(transformed), dtype=float).reshape(-1)
            direction = contract["raw_score_directions"][method]
            new_results[f"{method}_raw_score"] = raw_new
            new_results[f"{method}_anomaly_score"] = orient_anomaly_scores(raw_new, direction)
        new_results.to_csv("anomaly_new_rows.csv", index=False)
        print("Saved anomaly_new_rows.csv. Scores are not probabilities.")
        display(new_results.head())
    else:
        print("Set NEW_ROWS_PATH to score unseen records; the fitted pipeline will be reused.")
''')),
        },
    ]

    manifest_json = json.dumps(json.dumps(model_manifest, ensure_ascii=False, sort_keys=True), ensure_ascii=False)
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["source"] = [line.replace("__MANIFEST_JSON__", manifest_json) for line in cell["source"]]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    session_dir = (settings.STORAGE_DIR / "sessions" / str(session_id)).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    try:
        destination_dir.relative_to(session_dir)
    except ValueError as exc:
        raise ValueError("Notebook output directory must remain inside its session storage.") from exc
    output_path = destination_dir / "anomaly_reproduction.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{os.urandom(8).hex()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as notebook_file:
            json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
            notebook_file.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    logger.info("Generated anomaly reproduction notebook: %s", output_path)
    return output_path


def generate_dimensionality_reduction_notebook(
    *, session_id: str, dataset_name: str, configuration, model_manifest: dict,
    source_row_scope: str, source_row_count: int | None, processed_row_count: int,
    source_row_mapping_sha256: str, output_dir: Path | None = None,
) -> Path:
    """Generate a notebook that reuses the targetless preparation and DR execution services."""
    import hashlib

    from app.core.artifact_manifest import validate_model_manifest
    from app.schemas.execution_configuration import TargetlessExecutionConfiguration

    canonical = configuration if isinstance(configuration, TargetlessExecutionConfiguration) else TargetlessExecutionConfiguration.model_validate(configuration)
    manifest = validate_model_manifest(model_manifest)
    if canonical.task_type != "dimensionality_reduction" or manifest["estimator_id"] != canonical.estimator_id:
        raise ValueError("The DR notebook configuration and manifest must identify the same estimator.")
    contract = manifest["dimensionality_reduction"]
    if contract["input_columns"] != canonical.feature_columns:
        raise ValueError("The DR notebook feature order differs from the manifest.")
    if any(contract["estimator_parameters"].get(key) != value for key, value in canonical.estimator_parameters.items()):
        raise ValueError("The DR notebook estimator parameters differ from the manifest.")
    if not isinstance(source_row_mapping_sha256, str) or len(source_row_mapping_sha256) != 64:
        raise ValueError("A source-row mapping digest is required.")

    def schema_digest(names):
        encoded = json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    saved = {
        "options": canonical.model_dump(mode="json", exclude={"session_id", "resource_limits"}),
        "limits": canonical.resource_limits.model_dump(mode="json"),
        "dependencies": manifest["dependency_versions"],
        "parameters": contract["estimator_parameters"],
        "features": contract["input_columns"],
        "input_schema_digest": schema_digest([
            [name, contract["input_feature_schema"][name]] for name in contract["input_columns"]
        ]),
        "prepared_schema_digest": schema_digest(contract["prepared_feature_names"]),
        "prepared_count": len(contract["prepared_feature_names"]),
        "component_count": len(contract["output_feature_names"]),
        "output_schema_digest": schema_digest(contract["output_feature_names"]),
        "output_shape": contract["output_shape"],
        "source_scope": source_row_scope,
        "source_row_count": source_row_count,
        "source_mapping_digest": source_row_mapping_sha256,
        "inverse_available": contract["capabilities"]["inverse_transform"],
    }
    saved_json = json.dumps(json.dumps(saved, ensure_ascii=False, sort_keys=True), ensure_ascii=False)
    title = _portable_filename(dataset_name)
    cells = []

    def markdown(source):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": _source_lines(source)})

    def code(source):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _source_lines(source.replace("__SAVED_JSON__", saved_json))})

    markdown(f"# Dimensionality reduction reproduction · {title}\n\n"
             f"Estimator `{canonical.estimator_id}`. Open this notebook in the Melyron backend environment. "
             "Supply the original dataset and use the same loader settings. Fitting may vary numerically across environments.")
    markdown("## 1. Environment and dependencies")
    code('''import hashlib
import importlib.metadata as package_metadata
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from app.core.model_catalog import get_estimator_spec
from app.core.data_loader import load_from_bytes
from app.schemas.execution_configuration import TargetlessExecutionOptions, TargetlessResourceLimits
from app.services.execution_configuration import validate_targetless_execution_configuration
from app.services.targetless_preparation import prepare_targetless_features
from app.services.dimensionality_reduction_execution import execute_dimensionality_reduction
from app.services.targetless_report_service import source_row_mapping_sha256

def schema_digest(names):
    return hashlib.sha256(json.dumps(list(names), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()

saved = json.loads(__SAVED_JSON__)
versions = {"python": platform.python_version()}
for key, package in {"scikit_learn": "scikit-learn", "numpy": "numpy", "scipy": "scipy", "joblib": "joblib"}.items():
    versions[key] = package_metadata.version(package)
if versions != saved["dependencies"]:
    raise RuntimeError(f"Use the recorded dependencies. Saved: {saved['dependencies']}; current: {versions}")
''')
    markdown("## 2. Load the original dataset\n\nSet the path to the original file. No dataset rows are embedded here.")
    code('''DATASET_PATH = Path("replace/with/dataset.csv")
if not DATASET_PATH.is_file():
    raise FileNotFoundError("Set DATASET_PATH to the original dataset.")
df = load_from_bytes(DATASET_PATH.read_bytes(), DATASET_PATH.name)
''')
    markdown("## 3. Validate input schema and feature order")
    code('''features = saved["features"]
missing = [name for name in features if name not in df.columns]
if missing:
    raise ValueError(f"Missing selected features: {missing}")
if schema_digest([[name, str(df[name].dtype)] for name in features]) != saved["input_schema_digest"]:
    raise ValueError("Input feature types differ from the saved run.")
options = TargetlessExecutionOptions.model_validate(saved["options"])
configuration = validate_targetless_execution_configuration("notebook-reproduction", options, df)
if configuration.feature_columns != features or configuration.estimator_parameters != saved["parameters"]:
    raise ValueError("The resolved feature order or estimator parameters differ from the saved run.")
configuration = configuration.model_copy(update={"resource_limits": TargetlessResourceLimits.model_validate(saved["limits"])})
selected = df.loc[:, features]
''')
    markdown("## 4. Reproduce preprocessing\n\nMelyron applies the saved feature selection and preprocessing, including explicit NMF non-negative scaling when configured.")
    code('''prepared = prepare_targetless_features(df, configuration, defer_dense_conversion=True)
if prepared.output_feature_count != saved["prepared_count"] or schema_digest(prepared.output_feature_names) != saved["prepared_schema_digest"]:
    raise ValueError("Prepared feature schema differs from the saved run.")
if prepared.output_row_count != saved["output_shape"][0] or prepared.source_row_scope != saved["source_scope"]:
    raise ValueError("Fitted row count or source scope differs from the saved run.")
if saved["source_row_count"] is not None and prepared.original_source_row_count != saved["source_row_count"]:
    raise ValueError("Original source row count differs from the saved run.")
if source_row_mapping_sha256(prepared.source_row_mapping) != saved["source_mapping_digest"]:
    raise ValueError("Source-row identity or ordering differs from the saved run.")
''')
    markdown("## 5. Create and fit the catalogued estimator\n\nThe shared execution service handles Incremental PCA batches and bounded dense conversion for FastICA.")
    code('''spec = get_estimator_spec(configuration.estimator_id, task_type="dimensionality_reduction")
def make_estimator():
    estimator = spec.factory()
    estimator.set_params(**saved["parameters"])
    return estimator

if spec.id == "dimensionality_reduction.nmf":
    values = prepared.matrix.data if sparse.issparse(prepared.matrix) else np.asarray(prepared.matrix)
    if np.any(values < 0):
        raise ValueError("NMF requires non-negative prepared input.")
outcome = execute_dimensionality_reduction(spec, prepared, configuration, prepare_estimator=make_estimator, checkpoint=lambda stage: None)
projection = outcome.transformed_values
''')
    markdown("## 6. Verify the projection\n\nShape, finite values and schema are checked. Floating-point coordinates can vary with numerical libraries and need not be byte-identical.")
    code('''if list(projection.shape) != saved["output_shape"] or projection.shape[1] != saved["component_count"]:
    raise ValueError("Unexpected output shape.")
if not np.isfinite(projection).all() or schema_digest(outcome.output_feature_names) != saved["output_schema_digest"]:
    raise ValueError("Non-finite values or unexpected component schema.")
print("Verified shape:", projection.shape)
''')
    markdown("## 7. Estimator diagnostics\n\nVariance ratios apply to PCA, Incremental PCA and Truncated SVD. SVD does not center its input. Kernel eigenvalues, NMF reconstruction error and ICA convergence have distinct meanings. ICA signs and ordering can vary.")
    code('''from app.services.dimensionality_reduction_visualization import diagnostic_view, sample_positions
diagnostics = diagnostic_view(spec.id, outcome.estimator_statistics)
print(diagnostics)
''')
    markdown("## 8. Visualize fitted components\n\nThe plot uses an evenly spaced bounded sample. A single component is displayed as a strip.")
    code('''import matplotlib.pyplot as plt
positions = sample_positions(len(projection), 1500)
plt.figure(figsize=(7, 5))
if projection.shape[1] >= 2:
    plt.scatter(projection[positions, 0], projection[positions, 1], s=12, alpha=0.7)
    plt.ylabel(outcome.output_feature_names[1])
else:
    plt.scatter(projection[positions, 0], np.zeros(len(positions)), s=12, alpha=0.7)
    plt.yticks([])
plt.xlabel(outcome.output_feature_names[0])
plt.title(f"{spec.display_name} · {len(positions)} fitted rows")
plt.tight_layout()
plt.show()
''')
    markdown("## 9. Export fitted coordinates\n\nSource-row identifiers follow the verified fitted mapping.")
    code('''output = pd.DataFrame(projection, columns=outcome.output_feature_names)
output.insert(0, "source_row_id", list(prepared.source_row_mapping))
output.to_csv("dimensionality_reduction_fitted_rows.csv", index=False)
''')
    markdown("## 10. Optional inverse transformation\n\nWhen supported, inverse output is in prepared-feature space and may lose information. It does not necessarily recover raw records.")
    code('''if saved["inverse_available"]:
    reconstructed = outcome.estimator.inverse_transform(projection[positions[:10]])
    print("Prepared-space reconstruction shape:", reconstructed.shape)
else:
    print("The saved estimator configuration does not support inverse transformation.")
''')
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3"}}, "nbformat": 4, "nbformat_minor": 5}
    session_dir = (settings.STORAGE_DIR / "sessions" / str(session_id)).resolve()
    destination_dir = Path(output_dir).resolve() if output_dir is not None else session_dir
    destination_dir.relative_to(session_dir)
    output_path = destination_dir / "dimensionality_reduction_reproduction.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{os.urandom(8).hex()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as notebook_file:
            json.dump(notebook, notebook_file, ensure_ascii=False, indent=2)
            notebook_file.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path
