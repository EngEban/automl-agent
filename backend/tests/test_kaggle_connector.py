"""Unit tests for deferred Kaggle connector configuration."""
from __future__ import annotations

import builtins
import inspect
import io
import types
import zipfile
from pathlib import Path

import pytest
import requests

from app.core.connectors.kaggle import (
    KaggleAuthenticationError,
    KaggleConfigurationError,
    KaggleConnector,
    KaggleDownloadError,
    _safe_extract_zip,
    normalize_kaggle_reference,
)


def _patch_kaggle_import(monkeypatch, kaggle_api_class):
    real_import = builtins.__import__
    fake_module = types.SimpleNamespace(KaggleApi=kaggle_api_class)

    def import_with_fake_kaggle(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "kaggle.api.kaggle_api_extended":
            return fake_module
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_with_fake_kaggle)


def test_connector_reports_missing_credentials(monkeypatch) -> None:
    real_import = builtins.__import__

    def import_without_credentials(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "kaggle.api.kaggle_api_extended":
            raise OSError("Could not find kaggle.json")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_credentials)

    with pytest.raises(KaggleConfigurationError, match="Kaggle credentials"):
        KaggleConnector()


def test_kaggle_references_normalize_ids_and_canonical_urls_without_credentials():
    assert normalize_kaggle_reference("Owner/Dataset") == "owner/dataset"
    assert normalize_kaggle_reference(
        "https://www.kaggle.com/datasets/Owner/Dataset/versions/02"
    ) == "owner/dataset/2"
    for invalid in (
        "https://attacker.example/datasets/owner/dataset",
        "https://user:secret@www.kaggle.com/datasets/owner/dataset",
        "https://www.kaggle.com/datasets/owner/dataset?token=secret",
        "../dataset",
        "owner/../dataset",
    ):
        with pytest.raises(ValueError):
            normalize_kaggle_reference(invalid)


def test_connector_contains_sdk_system_exit_and_sanitizes_invalid_authentication(monkeypatch):
    class ExitingKaggleApi:
        def authenticate(self):
            raise SystemExit(1)

    _patch_kaggle_import(monkeypatch, ExitingKaggleApi)
    with pytest.raises(KaggleConfigurationError, match="credentials"):
        KaggleConnector()

    response = requests.Response()
    response.status_code = 403

    class RejectingKaggleApi:
        def authenticate(self):
            raise requests.HTTPError("token=private-secret", response=response)

    _patch_kaggle_import(monkeypatch, RejectingKaggleApi)
    with pytest.raises(KaggleAuthenticationError) as exc_info:
        KaggleConnector()
    assert "private-secret" not in str(exc_info.value)


def test_connector_contains_sdk_attribute_error_without_credentials(monkeypatch):
    """kaggle>=2.2 authenticate() without credentials raises AttributeError."""

    class UnauthenticatedKaggleApi:
        def authenticate(self):
            raise AttributeError("'NoneType' object has no attribute 'send'")

    _patch_kaggle_import(monkeypatch, UnauthenticatedKaggleApi)
    with pytest.raises(KaggleConfigurationError, match="credentials"):
        KaggleConnector()


def test_kaggle_archive_path_traversal_is_rejected(tmp_path):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../outside.csv", "private,data")

    with pytest.raises(KaggleDownloadError, match="unsafe file path"):
        _safe_extract_zip(archive_path, tmp_path / "extract")

    assert not (tmp_path / "outside.csv").exists()


def test_connector_downloads_with_mocked_authenticated_api(monkeypatch, tmp_path: Path) -> None:
    class FakeKaggleApi:
        authenticated = False

        def authenticate(self) -> None:
            self.authenticated = True

        def dataset_download_files(self, reference, path, unzip) -> None:
            assert reference == "uciml/iris"
            assert path == str(tmp_path)
            assert unzip is False
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as zip_file:
                zip_file.writestr("iris.csv", "sepal_length,sepal_width\n5.1,3.5\n")
            (tmp_path / "iris.zip").write_bytes(archive.getvalue())

    _patch_kaggle_import(monkeypatch, FakeKaggleApi)

    connector = KaggleConnector()
    result = connector.download_to_staging("uciml/iris", tmp_path)

    assert connector.api.authenticated is True
    assert result["provider"] == "kaggle"
    assert result["source_id"] == "uciml/iris"
    assert Path(result["file_path"]).read_text() == (
        "sepal_length,sepal_width\n5.1,3.5\n"
    )


def test_connector_applies_bounded_timeouts_to_kaggle_http_calls(monkeypatch) -> None:
    observed_send_timeouts = []
    observed_download_timeouts = []

    class FakeSession:
        def send(self, request, **kwargs):
            observed_send_timeouts.append(kwargs.get("timeout"))

    class FakeHttpClient:
        def __init__(self):
            self._session = None

        def _init_session(self):
            if self._session is None:
                self._session = FakeSession()
            return self._session

    class FakeKaggleClient:
        def __init__(self):
            self._http = FakeHttpClient()

        def http_client(self):
            return self._http

        def __enter__(self):
            self._http._init_session()
            return self

        def __exit__(self, *_args):
            return None

    class FakeKaggleApi:
        def authenticate(self):
            return None

        def build_kaggle_client(self):
            return FakeKaggleClient()

        def download_file(
            self,
            response,
            outfile,
            http_client,
            quiet=True,
            resume=False,
            chunk_size=1048576,
            max_retries=5,
            timeout=300,
        ):
            observed_download_timeouts.append(timeout)

    _patch_kaggle_import(monkeypatch, FakeKaggleApi)
    connector = KaggleConnector()

    with connector.api.build_kaggle_client() as client:
        client.http_client()._session.send(object())
    connector.api.download_file(object(), "archive.zip", object())

    assert observed_send_timeouts == [(5.0, 30.0)]
    assert observed_download_timeouts == [(5.0, 120.0)]


def test_installed_kaggle_download_file_accepts_timeout_keyword():
    from kaggle.api.kaggle_api_extended import KaggleApi

    parameters = inspect.signature(KaggleApi.download_file).parameters

    assert "timeout" in parameters
    assert parameters["timeout"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
