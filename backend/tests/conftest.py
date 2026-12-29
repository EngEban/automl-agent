"""Explicit test-process settings, applied before backend modules are imported."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


# Capture the CI-provided PostgreSQL URL before forcing the unit-suite
# settings below. When it is present (GitHub Actions provides a disposable
# PostgreSQL service), the PostgreSQL-specific concurrency/migration tests
# are provisioned with dedicated disposable databases derived from it.
# When it is absent, local development keeps using SQLite and those tests
# skip exactly as before.
_TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()

os.environ["MELYRON_TEST_CONFIG"] = "1"
os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = "sqlite+pysqlite:///:memory:"
os.environ["CELERY_BROKER_URL"] = "memory://"
os.environ["CELERY_RESULT_BACKEND"] = "cache+memory://"
os.environ["SECRET_KEY"] = "melyron-test-only-secret-key-not-for-deployment"
os.environ["GOOGLE_CLIENT_ID"] = ""
os.environ["GOOGLE_CLIENT_SECRET"] = ""
os.environ["RESEND_API_KEY"] = ""
# Phase 8: local rate limiting now enforces via an in-process fallback
# when Redis is absent; the suite makes far more auth calls per minute
# from one test-client IP than a real user, so raise the ceilings here
# (rate-limit tests monkeypatch their own small limits).
# Secure production default is closed; the suite exercises open
# registration explicitly (gate tests monkeypatch their own modes).
os.environ["REGISTRATION_MODE"] = "open"
os.environ["RATE_LIMIT_AUTH_PER_MINUTE"] = "10000"
os.environ["RATE_LIMIT_EXPENSIVE_PER_MINUTE"] = "10000"
os.environ["RATE_LIMIT_MUTATION_PER_MINUTE"] = "10000"
os.environ["RATE_LIMIT_LOGIN_FAILURE_LIMIT"] = "10000"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
# BE-17: the production default rejects unsigned legacy artifacts;
# see the autouse fixture at the end of this file for the explicit
# test-process acknowledgement (kept out of the environment so
# Settings constructions in security tests see secure defaults).

_TEST_STORAGE_ROOT = Path(tempfile.gettempdir()) / f"melyron-backend-pytest-{os.getpid()}"
for _setting_name, _directory_name in (
    ("STORAGE_DIR", "storage"),
    ("UPLOAD_DIR", "uploads"),
    ("REPORT_DIR", "reports"),
    ("FIGURE_DIR", "figures"),
    ("MODEL_DIR", "models"),
):
    os.environ[_setting_name] = str(_TEST_STORAGE_ROOT / _directory_name)

# Dedicated disposable databases for the PostgreSQL-specific tests. Each
# test family gets its own database so destructive setup (drop/create) in
# one family can never interfere with another.
_POSTGRES_TEST_DATABASES = {
    "AUTH_TEST_DATABASE_URL": "melyron_auth_test",
    "MODEL_REGISTRY_TEST_DATABASE_URL": "melyron_registry_test",
    "FEATURE_SELECTION_TEST_DATABASE_URL": "melyron_feature_selection_test",
    "RUN_TEST_DATABASE_URL": "melyron_run_test",
}


def _provision_postgres_test_databases(test_database_url: str) -> None:
    """Create dedicated disposable databases and export their URLs.

    Fails loudly when TEST_DATABASE_URL is set but unusable: in CI a silent
    fallback to skipped tests would hide exactly the coverage this enables.
    """
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    url = make_url(test_database_url)
    if not url.drivername.startswith("postgresql"):
        raise RuntimeError(
            "TEST_DATABASE_URL must be a PostgreSQL URL when set; "
            f"got driver {url.drivername!r}."
        )
    if not url.database or "test" not in url.database:
        raise RuntimeError(
            "Refusing to provision disposable test databases from "
            f"TEST_DATABASE_URL database {url.database!r}: the database "
            "name must contain 'test'."
        )

    engine = create_engine(test_database_url, isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as connection:
            for database_name in _POSTGRES_TEST_DATABASES.values():
                exists = connection.scalar(
                    text("SELECT 1 FROM pg_database WHERE datname = :name"),
                    {"name": database_name},
                )
                if not exists:
                    # Fixed identifiers from the mapping above, never input.
                    connection.execute(text(f'CREATE DATABASE "{database_name}"'))
    finally:
        engine.dispose()

    for env_name, database_name in _POSTGRES_TEST_DATABASES.items():
        os.environ[env_name] = url.set(database=database_name).render_as_string(
            hide_password=False
        )
    os.environ["MODEL_REGISTRY_TEST_DATABASE_DISPOSABLE"] = "1"
    os.environ["FEATURE_SELECTION_TEST_DATABASE_DISPOSABLE"] = "1"

    # Migrate the registry database to head so the lifecycle/registry
    # concurrency tests run against the real migrated schema, and so the
    # Alembic chain itself is exercised on PostgreSQL in CI.
    backend_dir = Path(__file__).resolve().parents[1]
    migration_env = {
        **os.environ,
        "DATABASE_URL": os.environ["MODEL_REGISTRY_TEST_DATABASE_URL"],
        "MELYRON_TEST_CONFIG": "1",
        "ENVIRONMENT": "test",
        "SECRET_KEY": "melyron-test-only-secret-key-not-for-deployment",
    }
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=backend_dir,
        env=migration_env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Alembic upgrade head failed on the disposable PostgreSQL "
            f"registry database:\n{result.stdout}\n{result.stderr}"
        )


if _TEST_DATABASE_URL:
    _provision_postgres_test_databases(_TEST_DATABASE_URL)
else:
    # Opt-in destructive/integration database gates stay disabled unless
    # TEST_DATABASE_URL provisioned them above, even when the developer
    # shell has values configured for another purpose.
    for _name in (
        *_POSTGRES_TEST_DATABASES,
        "MODEL_REGISTRY_TEST_DATABASE_DISPOSABLE",
        "FEATURE_SELECTION_TEST_DATABASE_DISPOSABLE",
    ):
        os.environ.pop(_name, None)

def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Surface failing nodeids as CI annotations (log access is limited)."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    for report in terminalreporter.stats.get("failed", []):
        nodeid = report.nodeid.replace("%", "%25")
        print(f"::error title=pytest failure::{nodeid}")
    for report in terminalreporter.stats.get("error", []):
        nodeid = report.nodeid.replace("%", "%25")
        print(f"::error title=pytest error::{nodeid}")


for _name in (
    "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
    "REFRESH_RESPONSE_ENCRYPTION_KEY",
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GROQ_API_KEY",
    "GOOGLE_API_KEY",
    "MISTRAL_API_KEY",
    "GEMINI_API_KEY",
    "COHERE_API_KEY",
    "MELYRON_REPORT_FONT_DIR",
):
    os.environ.pop(_name, None)


@pytest.fixture(autouse=True)
def _allow_unsigned_legacy_artifacts_in_tests(monkeypatch):
    """BE-17: parts of the suite fabricate unsigned legacy artifacts.

    The test process explicitly acknowledges loading them on the
    shared settings object; M2 tests monkeypatch it off to pin the
    secure default, and fresh Settings() constructions (remote
    validation tests) still see the secure env default.
    """
    from app.config.settings import settings

    monkeypatch.setattr(
        settings, "ALLOW_UNSIGNED_LEGACY_ARTIFACTS", True, raising=False
    )
