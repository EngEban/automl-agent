from __future__ import annotations

import pandas as pd
import pytest
from fastapi import HTTPException
from types import SimpleNamespace

from app.api.routes import sessions as session_routes
from app.core.data_loader import DataSourceChanged
from app.schemas.session import SessionCreateURL, SessionURLPreviewRequest
from app.services import session_service, uci_import_service


def test_url_preview_returns_bounded_sample_without_creating_a_session(monkeypatch):
    frame = pd.DataFrame({
        "first": list(range(10)),
        "second": list("abcdefghij"),
    })
    frame.attrs["loading_metadata"] = {"original_row_count": 30}
    observed = {}

    def preview(**kwargs):
        observed.update(kwargs)
        return frame, [], "a" * 64, "d" * 32

    monkeypatch.setattr(session_routes.session_service, "preview_session_from_url", preview)
    result = session_routes.preview_from_url(
        SessionURLPreviewRequest(
            url="https://example.test/data.csv",
            delimiter=";",
            has_header=False,
        ),
        current_user=type("User", (), {"id": "owner-1"})(),
    )

    assert observed == {
        "user_id": "owner-1",
        "url": "https://example.test/data.csv",
        "delimiter": ";",
        "has_header": False,
        "archive_member": None,
    }
    assert result.row_count == 30
    assert result.columns == ["first", "second"]
    assert len(result.sample_rows) == 5
    assert result.requires_archive_member is False
    assert result.source_sha256 == "a" * 64
    assert result.preview_id == "d" * 32


def test_url_preview_requests_selection_when_zip_has_multiple_data_files(monkeypatch):
    monkeypatch.setattr(
        session_routes.session_service,
        "preview_session_from_url",
        lambda **_kwargs: (None, ["one.csv", "two.json"], "b" * 64, None),
    )

    result = session_routes.preview_from_url(
        SessionURLPreviewRequest(url="https://example.test/data.zip"),
        current_user=type("User", (), {"id": "owner-1"})(),
    )

    assert result.archive_members == ["one.csv", "two.json"]
    assert result.requires_archive_member is True
    assert result.row_count is None
    assert result.sample_rows == []
    assert result.source_sha256 == "b" * 64
    assert result.preview_id is None


def test_changed_url_import_returns_conflict_and_checks_preview_checksum(monkeypatch):
    observed = {}

    def create(_db, **kwargs):
        observed.update(kwargs)
        raise DataSourceChanged("private source detail")

    monkeypatch.setattr(session_routes.session_service, "create_session_from_url", create)
    payload = SessionCreateURL(
        name="Dataset",
        url="https://example.test/data.csv",
        expected_sha256="c" * 64,
    )

    with pytest.raises(HTTPException) as captured:
        session_routes.create_from_url(
            payload,
            db=object(),
            current_user=type("User", (), {"id": "user-1"})(),
        )

    assert captured.value.status_code == 409
    assert "changed after preview" in captured.value.detail
    assert observed["expected_sha256"] == "c" * 64


def test_url_import_passes_backend_preview_reference(monkeypatch):
    observed = {}
    created = type("Session", (), {
        "id": "session-1",
        "name": "Dataset",
        "source_type": "url",
        "target_column": None,
        "task_type": None,
        "status": "created",
        "dataset_meta": {},
        "notes": None,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
    })()

    def create(_db, **kwargs):
        observed.update(kwargs)
        return created

    monkeypatch.setattr(session_routes.session_service, "create_session_from_url", create)
    session_routes.create_from_url(
        SessionCreateURL(
            name="Dataset",
            url="https://example.test/data.csv",
            preview_id="e" * 32,
        ),
        db=object(),
        current_user=type("User", (), {"id": "user-1"})(),
    )
    assert observed["preview_id"] == "e" * 32
    assert observed["user_id"] == "user-1"


def test_url_preview_cache_is_owner_and_source_bound_and_import_reuses_frame(
    monkeypatch, tmp_path
):
    from app.config.settings import settings
    from app.services.uci_import_service import URLPreviewNotFound
    from app.core.uci_import import UCIPreviewNotFound

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    frame = pd.DataFrame({"first": [1, 2], "target": ["a", "b"]})
    monkeypatch.setattr(
        session_service,
        "preview_from_url",
        lambda *_args, **_kwargs: (frame, [], "f" * 64),
    )
    preview_frame, archive_members, source_sha256, preview_id = (
        session_service.preview_session_from_url(
            user_id="owner-1",
            url="https://example.test/data.csv",
            delimiter=";",
            has_header=False,
        )
    )
    assert preview_frame.equals(frame)
    assert archive_members == []
    assert source_sha256 == "f" * 64

    with pytest.raises(UCIPreviewNotFound):
        uci_import_service.consume_url_preview(
            user_id="another-user",
            preview_id=preview_id,
            url="https://example.test/data.csv",
            delimiter=";",
            has_header=False,
            archive_member=None,
        )
    with pytest.raises(URLPreviewNotFound):
        uci_import_service.consume_url_preview(
            user_id="owner-1",
            preview_id=preview_id,
            url="https://example.test/other.csv",
            delimiter=";",
            has_header=False,
            archive_member=None,
        )

    observed = {}
    monkeypatch.setattr(
        session_service,
        "load_from_url",
        lambda *_args, **_kwargs: pytest.fail("previewed URL must not be downloaded again"),
    )

    def finish(_db, **kwargs):
        observed.update(kwargs)
        return "created-session"

    monkeypatch.setattr(session_service, "_finish_create", finish)
    # Quota headroom (CR2-12) needs a real DB; this test uses a stub.
    monkeypatch.setattr(
        session_service, "assert_storage_headroom", lambda *_a: 0
    )
    created = session_service.create_session_from_url(
        object(),
        user_id="owner-1",
        name="Display name",
        url="https://example.test/data.csv",
        delimiter=";",
        has_header=False,
        preview_id=preview_id,
    )
    assert created == "created-session"
    assert observed["df"].equals(frame)
    assert observed["name"] == "Display name"
    assert observed["source_type"] == "url"
    with pytest.raises(uci_import_service.UCIPreviewNotFound):
        uci_import_service.consume_url_preview(
            user_id="owner-1",
            preview_id=preview_id,
            url="https://example.test/data.csv",
            delimiter=";",
            has_header=False,
            archive_member=None,
        )


def test_expired_url_preview_is_a_clear_conflict(monkeypatch, tmp_path):
    import time

    from app.config.settings import settings
    from app.services import uci_import_service

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    frame = pd.DataFrame({"value": [1]})
    preview_id = uci_import_service.store_url_preview(
        user_id="owner-1",
        url="https://example.test/data.csv",
        delimiter="auto",
        has_header=True,
        archive_member=None,
        source_sha256="a" * 64,
        frame=frame,
    )
    future = time.time() + 601
    monkeypatch.setattr(uci_import_service, "time", SimpleNamespace(time=lambda: future))
    with pytest.raises(uci_import_service.UCIPreviewNotFound) as captured:
        uci_import_service.consume_url_preview(
            user_id="owner-1",
            preview_id=preview_id,
            url="https://example.test/data.csv",
            delimiter="auto",
            has_header=True,
            archive_member=None,
        )

    response = session_routes._session_creation_error(captured.value)
    assert response.status_code == 409
    assert "preview expired" in response.detail


def test_preview_store_caps_are_per_user(tmp_path, monkeypatch):
    # Regression: a global 10-entry cap let one user block all imports.
    import pandas as pd
    from app.config.settings import settings
    from app.core.uci_import import UCIImportTooLarge
    from app.services import uci_import_service

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    frame = pd.DataFrame({"a": [1, 2, 3]})
    kwargs = dict(
        url="https://example.com/data.csv",
        delimiter=",",
        has_header=True,
        archive_member=None,
        source_sha256="0" * 64,
        frame=frame,
    )
    for _ in range(uci_import_service.UCI_PREVIEW_MAX_ENTRIES_PER_USER):
        uci_import_service.store_url_preview(user_id="user-a", **kwargs)
    with pytest.raises(UCIImportTooLarge):
        uci_import_service.store_url_preview(user_id="user-a", **kwargs)
    # Another user is unaffected by user-a exhausting their own quota.
    preview_id = uci_import_service.store_url_preview(user_id="user-b", **kwargs)
    consumed = uci_import_service.consume_url_preview(
        user_id="user-b",
        preview_id=preview_id,
        url=kwargs["url"],
        delimiter=",",
        has_header=True,
        archive_member=None,
    )
    assert consumed.frame.equals(frame)
