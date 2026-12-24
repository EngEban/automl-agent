"""Fail-closed guard for commands run in the isolated E2E containers."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"E2E safety check failed: {message}")


def _url_database(url: str) -> str:
    return urlsplit(url).path.removeprefix("/")


def validate_e2e_environment() -> None:
    """Reject application, worker, and migration startup outside E2E resources."""
    _require(os.getenv("MELYRON_E2E_MODE") == "1", "MELYRON_E2E_MODE must equal 1.")
    _require(os.getenv("ENVIRONMENT", "").casefold() == "e2e", "ENVIRONMENT must equal e2e.")

    database_url = os.getenv("DATABASE_URL", "")
    database = urlsplit(database_url)
    _require(
        database.scheme in {"postgres", "postgresql", "postgresql+psycopg2"}
        and database.hostname == "e2e-postgres"
        and database.port == 5432
        and database.username == "melyron_e2e"
        and _url_database(database_url) == "melyron_e2e",
        "DATABASE_URL must target the dedicated e2e-postgres/melyron_e2e database.",
    )

    for variable in ("CELERY_BROKER_URL", "CELERY_RESULT_BACKEND"):
        url = urlsplit(os.getenv(variable, ""))
        _require(
            url.scheme == "redis"
            and url.hostname == "e2e-redis"
            and url.port == 6379
            and url.path == "/4"
            and bool(url.password),
            f"{variable} must target the dedicated authenticated e2e-redis database 4.",
        )

    artifact_root = Path(os.getenv("MELYRON_E2E_ARTIFACT_ROOT", "")).resolve()
    storage_root = Path(os.getenv("STORAGE_DIR", "")).resolve()
    _require(
        artifact_root == Path("/e2e-artifacts").resolve() and storage_root == artifact_root,
        "storage must use the mounted /e2e-artifacts directory.",
    )
    for variable, child in (
        ("UPLOAD_DIR", "uploads"),
        ("REPORT_DIR", "reports"),
        ("FIGURE_DIR", "figures"),
        ("MODEL_DIR", "models"),
    ):
        configured = Path(os.getenv(variable, "")).resolve()
        _require(
            configured == (artifact_root / child).resolve(),
            f"{variable} must use its dedicated E2E artifact subdirectory.",
        )


def main() -> int:
    validate_e2e_environment()
    if len(sys.argv) < 2:
        print("E2E isolation checks passed.")
        return 0
    return subprocess.run(sys.argv[1:], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
