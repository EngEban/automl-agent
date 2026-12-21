from __future__ import annotations

import os
import tempfile
from pathlib import Path


def test_pytest_uses_isolated_settings_before_application_imports() -> None:
    from app.config.settings import Settings, settings

    assert os.environ["MELYRON_TEST_CONFIG"] == "1"
    assert Settings.model_config["env_file"] is None
    assert settings.DATABASE_URL == "sqlite+pysqlite:///:memory:"
    assert settings.CELERY_BROKER_URL == "memory://"
    assert settings.CELERY_RESULT_BACKEND == "cache+memory://"

    temp_root = Path(tempfile.gettempdir())
    for directory in (
        settings.STORAGE_DIR,
        settings.UPLOAD_DIR,
        settings.REPORT_DIR,
        settings.FIGURE_DIR,
        settings.MODEL_DIR,
    ):
        assert directory.is_relative_to(temp_root)
