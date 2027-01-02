"""Batch 08 packaging contracts: PyInstaller completeness, frozen
self-check, WebView2 installer messaging, Tauri least privilege,
desktop lock reproducibility.

These are source/config contracts plus unit tests of the pure
transforms. The executed proof is `melyron-backend self-check`
against the frozen bundle (build-sidecar.py locally/CI, installed
app in windows-runtime-smoke.ps1); a contract test here never
claims that proof by itself.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import desktop_entry

REPO = Path(__file__).resolve().parents[2]
DESKTOP = REPO / "desktop"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# --- PyInstaller spec completeness ---------------------------------


def test_spec_collects_runtime_loaded_subsystems():
    spec = _read(DESKTOP / "melyron-backend.spec")
    # Every subsystem that loads code by name at runtime must be
    # collected explicitly and asserted non-trivial (_collect), so
    # an empty collection fails the build instead of the user.
    for package in (
        "app", "celery", "kombu", "uvicorn", "litellm", "sklearn",
        "alembic", "optuna", "PIL", "pandas.io.excel", "openpyxl",
        "tiktoken", "tiktoken_ext", "kaggle", "ucimlrepo", "onnx",
        "sqlalchemy.dialects", "matplotlib.backends", "seaborn",
        "jinja2", "email_validator", "dns",
    ):
        assert f'_collect("{package}"' in spec, package
    assert "assert len(modules) >= minimum" in spec
    assert "filter=_not_a_test_module" in spec
    for module in (
        "kombu.transport.sqlalchemy", "celery.backends.database",
        "sqlalchemy.dialects.sqlite", "uvicorn.protocols.http.auto",
        "xlrd", "multipart", "matplotlib.backends.backend_agg",
    ):
        assert f'"{module}"' in spec, module
    # Web-only Postgres driver stays excluded.
    assert '"psycopg2"' in spec


def test_spec_ships_package_data_and_native_libs():
    spec = _read(DESKTOP / "melyron-backend.spec")
    for package in (
        "litellm", "playwright", "matplotlib", "certifi", "tzdata",
        "botocore", "sklearn",
    ):
        assert f'"{package}"' in spec, package
    assert "collect_data_files(_package)" in spec
    assert 'collect_dynamic_libs("onnxruntime")' in spec
    # Alembic migrations ship as data beside the frozen exe.
    assert '"alembic"' in spec and "alembic.ini" in spec
    # Onedir, no UPX: _internal beside the sidecar is the layout
    # contract the installer guard and self-check both assert.
    assert "exclude_binaries=True" in spec
    assert "upx=False" in spec


def test_spec_metadata_covers_direct_dependencies():
    spec = _read(DESKTOP / "melyron-backend.spec")
    requirements = _read(REPO / "backend" / "requirements.txt")
    direct = {
        line.split("==")[0].split("[")[0].strip().lower()
        for line in requirements.splitlines()
        if "==" in line and not line.startswith(("#", "-"))
    }
    # psycopg2-binary is excluded from the desktop bundle on purpose.
    direct.discard("psycopg2-binary")
    for distribution in sorted(direct):
        assert f'"{distribution}"' in spec, distribution


def test_build_sidecar_proves_frozen_bundle_standalone():
    script = _read(DESKTOP / "scripts" / "build-sidecar.py")
    assert '"self-check"' in script
    # Scrubbed environment: no fallback to the build Python.
    assert 'key.startswith("PYTHON")' in script
    assert '"VIRTUAL_ENV"' in script
    assert 'report.get("frozen")' in script
    assert '"_internal"' in script


# --- Frozen self-check ----------------------------------------------


_PROBE_NAMES = (
    "_probe_frozen_layout", "_probe_metadata", "_probe_api_stack",
    "_probe_task_stack", "_probe_database_stack", "_probe_ml_stack",
    "_probe_torch_stack", "_probe_data_stack", "_probe_viz_stack",
    "_probe_llm_stack", "_probe_pdf_stack", "_probe_onnx_optuna",
    "_probe_connectors_auth",
)


def test_self_check_reports_every_failure(monkeypatch):
    for name in _PROBE_NAMES:
        monkeypatch.setattr(desktop_entry, name, lambda: "ok")
    monkeypatch.setattr(
        desktop_entry, "_probe_ml_stack",
        lambda: (_ for _ in ()).throw(ModuleNotFoundError("sklearn.tree")),
    )
    monkeypatch.setattr(
        desktop_entry, "_probe_app_modules", lambda data_dir, port: "ok"
    )
    report = desktop_entry.self_check()
    assert report["ok"] is False
    assert report["frozen"] is False
    failed = [c for c in report["checks"] if not c["ok"]]
    assert [c["name"] for c in failed] == ["ml-stack"]
    assert "sklearn.tree" in failed[0]["detail"]
    # All other probes still ran and reported.
    assert len(report["checks"]) == len(_PROBE_NAMES) + 1


def test_self_check_cli_exit_codes(monkeypatch, capsys):
    monkeypatch.setattr(
        desktop_entry, "self_check",
        lambda data_dir, port: {"ok": True, "frozen": True, "checks": []},
    )
    assert desktop_entry.main(["self-check"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    monkeypatch.setattr(
        desktop_entry, "self_check",
        lambda data_dir, port: {
            "ok": False, "frozen": True,
            "checks": [{"name": "ml-stack", "ok": False, "detail": "x"}],
        },
    )
    assert desktop_entry.main(["self-check"]) == 1
    assert "ml-stack" in capsys.readouterr().err


def test_desktop_env_keeps_library_caches_in_data_dir(tmp_path):
    env = desktop_entry.desktop_env(tmp_path, 8100)
    assert env["MPLCONFIGDIR"] == str(tmp_path / "matplotlib")
    assert env["HF_HOME"] == str(tmp_path / "huggingface")
    assert env["TORCH_HOME"] == str(tmp_path / "torch")


# --- Desktop lock reproducibility -----------------------------------


def _load_prepare_lock():
    path = DESKTOP / "scripts" / "prepare-desktop-lock.py"
    spec = importlib.util.spec_from_file_location("prepare_desktop_lock", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_lock_strip_removes_orphan_via_comment():
    module = _load_prepare_lock()
    lines = [
        "uvicorn==0.40.0 \\\n",
        "    --hash=sha256:aaa\n",
        "    # via -r requirements.txt\n",
        "uvloop==0.24.0 \\\n",
        "    --hash=sha256:bbb \\\n",
        "    --hash=sha256:ccc\n",
        "    # via uvicorn\n",
        "uvicorn-extra==1.0 \\\n",
        "    --hash=sha256:ddd\n",
    ]
    stripped = module.strip_stanza(lines, "uvloop")
    assert not any("uvloop" in line for line in stripped)
    assert stripped.count("    # via uvicorn\n") == 0
    assert any(line.startswith("uvicorn==") for line in stripped)
    assert any(line.startswith("uvicorn-extra==") for line in stripped)


def test_prepare_lock_validation_fails_loudly():
    module = _load_prepare_lock()
    with pytest.raises(SystemExit, match="without hashes"):
        module.validate_lock(["foo==1.0\n"], windows=False)
    with pytest.raises(SystemExit, match="duplicate"):
        module.validate_lock(
            ["foo==1.0 \\\n", "    --hash=sha256:a\n",
             "foo==2.0 \\\n", "    --hash=sha256:b\n"],
            windows=False,
        )
    with pytest.raises(SystemExit, match="uvloop"):
        module.validate_lock(
            ["uvloop==0.24.0 \\\n", "    --hash=sha256:a\n",
             "pyreadline3==3.5.4 \\\n", "    --hash=sha256:b\n"],
            windows=True,
        )
    with pytest.raises(SystemExit, match="pyreadline3"):
        module.validate_lock(
            ["foo==1.0 \\\n", "    --hash=sha256:a\n"], windows=True
        )


def test_prepare_lock_windows_transform_keeps_hash_pinning(tmp_path):
    dst = tmp_path / "requirements-desktop.lock.txt"
    env = {**os.environ, "RUNNER_OS": "Windows"}
    subprocess.run(
        [sys.executable, str(DESKTOP / "scripts" / "prepare-desktop-lock.py"),
         str(REPO / "backend" / "requirements.lock.txt"), str(dst)],
        check=True, env=env, capture_output=True, text=True,
    )
    text = dst.read_text(encoding="utf-8")
    assert "\nuvloop==" not in text
    assert text.count("\npyreadline3==3.5.4") == 1
    # Every stanza hashed: --require-hashes must accept the file.
    module = _load_prepare_lock()
    module.validate_lock(text.splitlines(True), windows=True)
    # Linux transform is byte-identical to the web lock.
    linux_dst = tmp_path / "linux.lock.txt"
    env = {k: v for k, v in os.environ.items() if k != "RUNNER_OS"}
    subprocess.run(
        [sys.executable, str(DESKTOP / "scripts" / "prepare-desktop-lock.py"),
         str(REPO / "backend" / "requirements.lock.txt"), str(linux_dst)],
        check=True, env=env, capture_output=True, text=True,
    )
    if os.name != "nt":
        assert linux_dst.read_bytes() == (
            REPO / "backend" / "requirements.lock.txt"
        ).read_bytes()


# --- Tauri least privilege + WebView2 --------------------------------


def test_tauri_capabilities_least_privilege():
    caps = json.loads(_read(DESKTOP / "src-tauri" / "capabilities" / "default.json"))
    assert caps["windows"] == ["main"]
    permissions = caps["permissions"]
    # Exactly one permission: scoped opener. No shell/dialog/fs.
    assert [p["identifier"] for p in permissions] == ["opener:allow-open-url"]
    urls = {entry["url"] for entry in permissions[0]["allow"]}
    assert urls == {
        "https://kaggle.com", "https://kaggle.com/**",
        "https://www.kaggle.com", "https://www.kaggle.com/**",
        "https://colab.research.google.com",
        "https://colab.research.google.com/**",
        "mailto:*@*.*",
    }


def test_tauri_csp_and_webview_mode():
    cfg = json.loads(_read(DESKTOP / "src-tauri" / "tauri.conf.json"))
    csp = cfg["app"]["security"]["csp"]
    for directive in (
        "default-src 'self'", "object-src 'none'", "base-uri 'self'",
        "frame-ancestors 'none'", "form-action 'self'",
        "worker-src 'self' blob:", "manifest-src 'self'",
        "connect-src 'self' ipc: http://ipc.localhost http://127.0.0.1:*",
    ):
        assert directive in csp, directive
    # No remote script/style/img origins in the shipped policy;
    # unsafe-eval exists only in the dev policy.
    assert "unsafe-eval" not in csp
    assert "https://" not in csp
    assert "unsafe-eval" in cfg["app"]["security"]["devCsp"]
    # WebView2 mode is a deliberate, documented choice (Batch 08):
    # small bootstrapper, silent; offline bundling is a product
    # decision (+127-180 MB), never a silent switch.
    mode = cfg["bundle"]["windows"]["webviewInstallMode"]
    assert mode == {"type": "downloadBootstrapper", "silent": True}
    # _internal ships as a resource beside the sidecar.
    assert cfg["bundle"]["resources"] == {
        "../dist/melyron-backend/_internal/": "_internal"
    }
    assert cfg["bundle"]["externalBin"] == ["binaries/melyron-backend"]


def test_installer_webview2_messaging_and_labels():
    hooks = _read(DESKTOP / "src-tauri" / "windows" / "hooks.nsh")
    assert "MelyronWebView2Present" in hooks
    assert "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" in hooks
    # pv=0.0.0.0 is absence, not a version.
    assert 'StrCmp $R9 "0.0.0.0"' in hooks
    # Macro labels are parameterized: the macro is inserted in both
    # PREINSTALL and POSTINSTALL, duplicate labels break NSIS.
    assert "${labelPrefix}_webview2_done:" in hooks
    assert "internet connection is required" in hooks
    assert "cannot start yet" in hooks


def test_shell_build_failure_is_not_silent():
    lib = _read(DESKTOP / "src-tauri" / "src" / "lib.rs")
    assert '.expect("error while building Melyron desktop")' not in lib
    assert "startup_error_message" in lib
    assert "rfd::MessageDialog::new()" in lib
    assert "std::process::exit(1)" in lib
    cargo = _read(DESKTOP / "src-tauri" / "Cargo.toml")
    assert 'rfd = { version = "0.18", default-features = false }' in cargo


def test_runtime_smoke_asserts_self_check_and_webview2():
    smoke = _read(DESKTOP / "scripts" / "windows-runtime-smoke.ps1")
    assert "function Invoke-SidecarSelfCheck" in smoke
    assert "'self-check'" in smoke
    assert "function Assert-WebView2Runtime" in smoke
    assert "webview2_runtime" in smoke
    # Probe data dir (with generated secrets) stays out of the
    # diagnostics artifact.
    assert "melyron-selfcheck-$PID" in smoke
