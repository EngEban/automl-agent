"""Explicit test-process settings, applied before backend modules are imported."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


os.environ["MELYRON_TEST_CONFIG"] = "1"
os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = "sqlite+pysqlite:///:memory:"
os.environ["CELERY_BROKER_URL"] = "memory://"
os.environ["CELERY_RESULT_BACKEND"] = "cache+memory://"
os.environ["SECRET_KEY"] = "melyron-test-only-secret-key-not-for-deployment"
os.environ["GOOGLE_CLIENT_ID"] = ""
os.environ["GOOGLE_CLIENT_SECRET"] = ""
os.environ["RESEND_API_KEY"] = ""
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

_TEST_STORAGE_ROOT = Path(tempfile.gettempdir()) / f"melyron-backend-pytest-{os.getpid()}"
for _setting_name, _directory_name in (
    ("STORAGE_DIR", "storage"),
    ("UPLOAD_DIR", "uploads"),
    ("REPORT_DIR", "reports"),
    ("FIGURE_DIR", "figures"),
    ("MODEL_DIR", "models"),
):
    os.environ[_setting_name] = str(_TEST_STORAGE_ROOT / _directory_name)

# These are opt-in destructive/integration database gates. Keep them disabled
# even when the developer shell has values configured for another purpose.
for _name in (
    "AUTH_TEST_DATABASE_URL",
    "MODEL_REGISTRY_TEST_DATABASE_URL",
    "MODEL_REGISTRY_TEST_DATABASE_DISPOSABLE",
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
