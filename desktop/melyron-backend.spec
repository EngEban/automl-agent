# PyInstaller spec for the Melyron backend sidecar (onedir).
#
# Size guidance (user): 1-1.5 GB installed is fine; prefer full ML
# deps and fast startup over aggressive trimming. Hence onedir (no
# temp extraction), UPX off (slower start, antivirus friction), and no
# dependency exclusions beyond web-only database drivers. Measure the
# result; only trim if installed size exceeds ~1.5 GB.
#
# Completeness contract (Batch 08): anything the sidecar can load by
# name at runtime -- Celery transports/task modules, SQLAlchemy
# dialects, sklearn estimators from the catalog, pandas Excel
# engines, matplotlib backends, PIL plugins, tiktoken encodings,
# LiteLLM providers, Alembic/Optuna/Kaggle/UCI/ONNX subpackages --
# is collected explicitly below, and every collect is asserted
# non-trivial so a silently empty collection fails the build instead
# of shipping a bundle that breaks on first use. The frozen result
# is then proven by `melyron-backend self-check` (build-sidecar.py
# runs it against the built exe with a scrubbed environment, and
# the Windows runtime smoke runs it again on the installed app).
#
# Build: python desktop/scripts/build-sidecar.py
# (run from the repo root, with backend deps + PyInstaller installed)
import os
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

repo_root = os.path.abspath(os.path.join(SPECPATH, ".."))
backend_dir = os.path.join(repo_root, "backend")

# collect_submodules("app") silently returns [] unless backend/ is on
# sys.path in the spec process -- that shipped a bundle without the
# ML stack once (188 MB). Fail loudly instead, for every package.
sys.path.insert(0, backend_dir)


def _not_a_test_module(name):
    # Test subpackages (sklearn.tests, onnx.backend.test, ...) are
    # dead weight that import pytest and slow analysis enormously;
    # runtime helpers like sklearn.utils._testing do not match.
    parts = name.split(".")
    return (
        "tests" not in parts
        and "test" not in parts
        and "testing" not in parts
        and not parts[-1].startswith("test_")
    )


def _collect(package, minimum=1):
    modules = collect_submodules(package, filter=_not_a_test_module)
    assert len(modules) >= minimum, (
        f"collect_submodules({package!r}) found only {len(modules)} "
        f"modules (expected >= {minimum}); the sidecar bundle would "
        "miss runtime-loaded code"
    )
    return modules


_app_submodules = _collect("app", 100)

# importlib.metadata version() lookups with a *variable* argument
# (artifact_manifest.dependency_version_snapshot iterates a dict;
# image_model_registry iterates torch/torchvision) do not trigger
# PyInstaller's literal-call metadata collection. Without these
# dist-info trees the frozen training worker silently omits the
# versions, validate_model_manifest then rejects the manifest, and
# every Standard run fails after training. Entry-point based loading
# (SQLAlchemy dialects, Celery/Kombu transports, matplotlib
# backends, pandas plotting) needs the same trees. Ship metadata
# for every direct dependency; copy_metadata raises if a name is
# wrong, which is the loud failure we want at build time.
_METADATA_DISTRIBUTIONS = (
    "scikit-learn", "numpy", "scipy", "joblib", "torch", "torchvision",
    "fastapi", "starlette", "uvicorn", "pydantic", "pydantic-settings",
    "python-multipart", "sse-starlette", "celery", "kombu", "redis",
    "sqlalchemy", "alembic", "litellm", "pandas", "optuna", "kaggle",
    "ucimlrepo", "onnx", "onnxruntime", "pillow", "matplotlib",
    "seaborn", "playwright", "jinja2", "requests", "dnspython",
    "openpyxl", "xlrd", "httpx", "pyjwt", "cryptography", "resend",
    "email-validator", "bcrypt", "tiktoken", "certifi", "tzdata", "six",
)
_datas = []
for _distribution in _METADATA_DISTRIBUTIONS:
    _datas += copy_metadata(_distribution)

# Package data loaded from disk at runtime, invisible to import
# analysis: litellm tokenizer/cost-map JSON, the Playwright driver
# (node + package) for PDF rendering via installed Edge, matplotlib
# fonts/styles, certifi CA bundle, tzdata (Windows has no system tz
# database), botocore service models (LiteLLM Bedrock provider),
# sklearn dataset descriptions.
for _package in (
    "litellm", "playwright", "matplotlib", "certifi", "tzdata",
    "botocore", "sklearn",
):
    _package_datas = collect_data_files(_package)
    assert _package_datas, f"collect_data_files({_package!r}) is empty"
    _datas += _package_datas

_datas += [
    # Alembic migrations run on sidecar startup.
    (os.path.join(backend_dir, "alembic"), "alembic"),
    (os.path.join(backend_dir, "alembic.ini"), "."),
]

_hiddenimports = (
    _app_submodules
    # Celery/Kombu/Uvicorn load fixups, transports, backends and
    # protocols by name at runtime (celery.fixups was missing in the
    # first packaged smoke; then litellm.rust_bridge.host).
    + _collect("celery", 50)
    + _collect("kombu", 20)
    + _collect("uvicorn", 10)
    + _collect("litellm", 50)
    # Estimators are loaded by string from the model catalog
    # (import_module("sklearn.tree") etc.) and several sklearn
    # subpackages are never statically imported by app code; do not
    # rely solely on hooks-contrib to collect them.
    + _collect("sklearn", 50)
    # Lazily imported inside task/service functions or loaded by
    # name: migrations, hyperparameter search, image plugins,
    # Excel engines, tokenizer encodings (tiktoken_ext namespace),
    # dataset connectors, ONNX export, SQLAlchemy dialects,
    # matplotlib backends (Agg selected by string), Jinja2,
    # email/DNS validation, JWT/crypto backends.
    + _collect("alembic", 10)
    + _collect("optuna", 20)
    + _collect("PIL", 10)
    + _collect("pandas.io.excel", 3)
    + _collect("openpyxl", 10)
    + _collect("tiktoken")
    + _collect("tiktoken_ext")
    + _collect("kaggle", 5)
    + _collect("ucimlrepo")
    + _collect("onnx", 10)
    + _collect("sqlalchemy.dialects", 5)
    + _collect("matplotlib.backends", 5)
    + _collect("seaborn", 5)
    + _collect("jinja2", 5)
    + _collect("email_validator")
    + _collect("dns", 5)
    + [
        # Celery transports/backends selected by URL at runtime.
        "kombu.transport.sqlalchemy",
        "celery.backends.database",
        "celery.backends.redis",
        "sqlalchemy.dialects.sqlite",
        # Uvicorn workers/protocols selected by string.
        "uvicorn.logging",
        "uvicorn.loops.auto",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan.on",
        # Single-module / namespace pieces static analysis misses.
        "xlrd",
        "multipart",
        "sse_starlette",
        "bcrypt",
        "jwt",
        "resend",
        "redis",
        "matplotlib.backends.backend_agg",
        "mpl_toolkits.mplot3d",
    ]
)

a = Analysis(
    [os.path.join(backend_dir, "desktop_entry.py")],
    pathex=[backend_dir],
    # Native libraries whose loading is dynamic (ONNX Runtime
    # providers, tokenizers Rust extension). Torch/torchvision DLLs
    # are collected by the hooks-contrib torch hook; the self-check
    # exercises a real forward pass so a missing DLL fails CI.
    binaries=collect_dynamic_libs("onnxruntime")
    + collect_dynamic_libs("tokenizers"),
    datas=_datas,
    hiddenimports=_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Web-only: desktop uses SQLite; Postgres driver is dead weight
        # and a native-binary risk on Windows.
        "psycopg2",
        "psycopg2_binary",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="melyron-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # sidecar logs go to the shell log file
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="melyron-backend",
)
