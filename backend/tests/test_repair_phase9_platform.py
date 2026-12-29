"""Phase 9 platform tests: tests/CI config, dependencies, docs.

Covers T-01..T-08, D-01..D-06, DOC-01..DOC-05 at the level the
repo can enforce without editing .github/workflows (the workflow
halves are specified in docs/operations/CI_MANUAL_CHANGES.md).
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"


def _read(relative: str) -> str:
    return (REPO / relative).read_text(encoding="utf-8")


# --- T-01/T-06/T-07: coverage, warnings, lint/type config -------------------

def test_pyproject_quality_gates():
    pyproject = _read("backend/pyproject.toml")
    assert 'requires-python = ">=3.12"' in pyproject
    assert 'target-version = "py312"' in pyproject
    assert '"B",' in pyproject  # bugbear enforced
    assert "[tool.coverage.run]" in pyproject
    assert "branch = true" in pyproject
    assert "error::DeprecationWarning" in pyproject
    assert '"perf:' in pyproject and '"postgres:' in pyproject
    assert "[tool.pyright]" in pyproject
    assert 'typeCheckingMode = "basic"' in pyproject


def test_dev_requirements_pin_quality_tools():
    dev = _read("backend/requirements-dev.txt")
    for pin in ("pytest-cov==", "pyright==", "pip-audit==", "ruff=="):
        assert pin in dev
    dev_lock = _read("backend/requirements-dev.lock.txt")
    for package in ("pytest-cov==", "pyright==", "pip-audit==", "coverage"):
        assert package in dev_lock
    assert "--hash=sha256:" in dev_lock


# --- T-02/T-03: e2e exists; workflow changes specified exactly ---------------

def test_e2e_specs_and_manual_ci_doc():
    assert (REPO / "frontend/e2e/infrastructure.spec.ts").exists()
    assert (REPO / "frontend/e2e/accessibility.spec.ts").exists()
    ci_doc = _read("docs/operations/CI_MANUAL_CHANGES.md")
    for needle in (
        "requirements-dev.lock.txt",
        "pip-audit -r backend/requirements.lock.txt",
        "--cov=app",
        "timeout-minutes",
        "cancel-in-progress",
        "docker-compose.e2e.yml",
        "target runtime",
        "check_flaky.py",
        "test_performance_budgets.py",
    ):
        assert needle in ci_doc, needle
    # The e2e worker must consume every queue after P-02 isolation.
    e2e_compose = _read("docker/docker-compose.e2e.yml")
    assert "--queues=training,imports,agent,light" in e2e_compose


# --- T-04/T-05/T-08: component, perf, flaky harnesses -------------------------

def test_frontend_component_and_perf_and_flaky_harnesses():
    component = _read("frontend/tests/component-render.test.mjs")
    assert "renderToString" in component
    assert "EmptyState" in component and "Tabs" in component
    perf = _read("backend/tests/test_performance_budgets.py")
    assert "pytest.mark.perf" in perf
    flaky = _read("backend/scripts/check_flaky.py")
    assert "flaky" in flaky and "--runs" in flaky


# --- D-01/D-05: lockfiles used by Docker, hashes everywhere -------------------

def test_docker_installs_from_hashed_lock():
    dockerfile = _read("docker/backend.Dockerfile")
    assert "pip install --require-hashes -r requirements.lock.txt" in dockerfile
    lock = _read("backend/requirements.lock.txt")
    assert lock.count("--hash=sha256:") > 1000
    # Normalize extras (httpx[http2]==...) for pin comparison.
    lock = re.sub(r"\[[^\]]+\](?===)", "", lock)
    # Direct pins in requirements.txt match the lock exactly.
    requirements = _read("backend/requirements.txt")
    for line in requirements.splitlines():
        line = line.strip()
        if "==" in line and not line.startswith("#"):
            name_version = line.split("[")[0]
            assert name_version in lock, line


def test_migrate_image_pins_match_requirements():
    # INF-11: pins live in the hashed subset lock (single source:
    # backend/requirements.lock.txt), not as unhashed pip arguments.
    migrate = _read("docker/migrate.Dockerfile")
    assert "pip install --require-hashes -r migrate-requirements.lock.txt" in migrate
    assert "USER melyron" in migrate
    # app/__init__.py installs the Pillow guard; alembic/env.py loads
    # app.config.settings (cryptography) — both must ship.
    assert "app/pillow_guard.py" in migrate
    subset = _read("docker/migrate-requirements.lock.txt")
    assert "cryptography==" in subset
    requirements = _read("backend/requirements.txt")
    for package in ("alembic", "sqlalchemy", "psycopg2-binary", "pydantic-settings"):
        match = re.search(rf"^{re.escape(package)}==([\d.]+)", requirements, re.M)
        assert match, package
        assert f"{package}=={match.group(1)}" in subset, package


# --- D-03: Dependabot covers every ecosystem ----------------------------------

def test_dependabot_ecosystems():
    dependabot = _read(".github/dependabot.yml")
    for ecosystem in ("pip", "npm", "docker", "github-actions"):
        assert f"package-ecosystem: {ecosystem}" in dependabot


# --- D-04/D-06: upgrade policy + slim API image --------------------------------

def test_dependency_policy_and_slim_api_image():
    policy = _read("docs/operations/DEPENDENCIES.md")
    assert "scikit-learn" in policy and "409" in policy
    assert "CVE-2026-137940" in policy
    dockerfile = _read("docker/backend.Dockerfile")
    assert "AS runtime\n" in dockerfile
    assert "AS runtime-worker" in dockerfile
    # Chromium is copied only into the worker target.
    runtime_section = dockerfile.split("AS runtime\n")[1].split("AS runtime-worker")[0]
    assert "ms-playwright" not in runtime_section
    compose = _read("docker/docker-compose.yml")
    assert "REPORT_RENDER_MODE: worker" in compose


def test_upgraded_pins_present():
    requirements = _read("backend/requirements.txt")
    for pin in (
        "uvicorn[standard]==0.40.0",
        "sqlalchemy==2.0.59",
        "alembic==1.16.5",
        "celery==5.6.3",
        "bcrypt==4.3.0",
        "psycopg2-binary==2.9.13",
    ):
        assert pin in requirements


# --- DOC-01..DOC-05 ------------------------------------------------------------

def test_docs_know_image_modality():
    for relative in ("README.md", "docs/ARCHITECTURE.md", "docs/SETUP.md"):
        text = _read(relative).lower()
        assert "image classification" in text, relative
    architecture = _read("docs/ARCHITECTURE.md")
    assert "30 tables" in architecture
    # Derived, not hard-coded: the doc must state the real number of
    # on-disk revisions (it went stale at 27 when later batches added
    # migrations without updating this assertion).
    revision_count = len(list((BACKEND / "alembic" / "versions").glob("*.py")))
    assert f"{revision_count} linear revisions" in architecture
    assert "f9a2c7d41b03" in architecture
    assert "alembic.ini heads" in architecture


def test_docs_no_stale_claims():
    setup = _read("docs/SETUP.md")
    assert "Python 3.11" not in setup
    assert "does not define an npm `test` script" not in setup
    assert "e3f6a8c1d204`; the full chain" not in setup
    assert "frontend remains a separate local" not in setup


def test_docs_index_distinguishes_current_and_historical():
    index = _read("docs/README.md")
    assert "## Current" in index
    assert "## Historical" in index
    for name in ("ARCHITECTURE.md", "API.md", "SETUP.md", "superpowers"):
        assert name in index


def test_api_docs_cover_all_routes():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "check_api_docs", BACKEND / "scripts/check_api_docs.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_api_docs"] = module
    spec.loader.exec_module(module)
    registered = module.registered_routes()
    documented = module.documented_routes()
    assert len(registered) >= 180
    assert registered <= documented, sorted(registered - documented)
