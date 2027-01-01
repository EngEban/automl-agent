# PyInstaller spec for the Melyron backend sidecar (onedir).
#
# Size guidance (user): 1-1.5 GB installed is fine; prefer full ML
# deps and fast startup over aggressive trimming. Hence onedir (no
# temp extraction), UPX off (slower start, antivirus friction), and no
# dependency exclusions beyond web-only database drivers. Measure the
# result; only trim if installed size exceeds ~1.5 GB.
#
# Build: python desktop/scripts/build-sidecar.py
# (run from the repo root, with backend deps + PyInstaller installed)
import os

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

repo_root = os.path.abspath(os.path.join(SPECPATH, ".."))
backend_dir = os.path.join(repo_root, "backend")

# collect_submodules("app") silently returns [] unless backend/ is on
# sys.path in the spec process -- that shipped a bundle without the
# ML stack once (188 MB). Fail loudly instead.
import sys

sys.path.insert(0, backend_dir)
_app_submodules = collect_submodules("app")
assert len(_app_submodules) > 100, (
    f"collect_submodules('app') found only {len(_app_submodules)} modules; "
    "the sidecar bundle would miss task/ML code"
)

a = Analysis(
    [os.path.join(backend_dir, "desktop_entry.py")],
    pathex=[backend_dir],
    binaries=[],
    datas=collect_data_files("litellm") + collect_data_files("playwright")
    # importlib.metadata version() lookups with a *variable* argument
    # (artifact_manifest.dependency_version_snapshot iterates a dict;
    # image_model_registry iterates torch/torchvision) do not trigger
    # PyInstaller's literal-call metadata collection. Without these
    # dist-info trees the frozen training worker silently omits the
    # versions, validate_model_manifest then rejects the manifest,
    # and every Standard run fails after training. Ship them all.
    + copy_metadata("scikit-learn")
    + copy_metadata("numpy")
    + copy_metadata("scipy")
    + copy_metadata("joblib")
    + copy_metadata("torch")
    + copy_metadata("torchvision")
    + [
        # litellm loads tokenizer/cost-map JSON from its package dir at
        # import (packaged smoke: anthropic_tokenizer.json missing).
        # Playwright driver (node + package) for local PDF report
        # rendering via installed Edge on Windows desktop; without
        # the driver data the frozen worker cannot launch any
        # browser and reports degrade to html_only.
        # Alembic migrations run on sidecar startup.
        (os.path.join(backend_dir, "alembic"), "alembic"),
        (os.path.join(backend_dir, "alembic.ini"), "."),
    ],
    hiddenimports=_app_submodules
    + collect_submodules("celery")
    + collect_submodules("kombu")
    + collect_submodules("uvicorn")
    + collect_submodules("litellm")
    # Estimators are loaded by string from the model catalog
    # (import_module("sklearn.tree") etc.) and several sklearn
    # subpackages are never statically imported by app code; do not
    # rely solely on hooks-contrib to collect them.
    + collect_submodules("sklearn")
    + [
        # Celery task modules are loaded by name (worker include list),
        # and ML libraries are imported lazily inside task/service
        # functions; without collect_submodules("app") the bundle
        # silently ships without torch/sklearn and training fails at
        # runtime. Verified by size: 188 MB without, ~1 GB with.
        # Celery/Kombu/Uvicorn load fixups, transports and protocols
        # by name at runtime (celery.fixups was missing in the first
        # packaged smoke: ModuleNotFoundError at app import; then
        # litellm.rust_bridge.host in the next packaged smoke).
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
    ],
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
