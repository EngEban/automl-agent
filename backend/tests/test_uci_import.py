from __future__ import annotations

import multiprocessing
import pickle
import sys
import types
import urllib.error
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import sessions as session_routes
from app.config.settings import settings
from app.core.uci_import import (
    UCIDatasetNotFound,
    UCIDatasetUnsupported,
    UCIImportConnectionError,
    UCIImportTimeout,
    UCIInvalidReference,
    UCIPreviewNotFound,
    _raise_worker_error,
    _uci_fetch_worker,
    _validate_library_url,
    normalize_uci_dataset,
    parse_uci_reference,
)
from app.schemas.session import UCIImportPreviewRequest
from app.db.base import Base
from app.db.models import User
from app.services import session_service, uci_import_service


@pytest.fixture(autouse=True)
def _restore_address_space_limit():
    """Direct _uci_fetch_worker calls set RLIMIT_AS in-process.

    The worker is designed for a subprocess; calling it here leaked
    a 1 GiB address-space cap into every later test in the process.
    """
    try:
        import resource
    except ImportError:
        yield
        return
    original = resource.getrlimit(resource.RLIMIT_AS)
    yield
    try:
        resource.setrlimit(resource.RLIMIT_AS, original)
    except (OSError, ValueError):
        pass


def _dataset(
    *,
    features=None,
    targets=None,
    ids=None,
    variables=None,
    dataset_id=17,
):
    features = pd.DataFrame(
        {"radius": [17.99, np.nan], "texture": [10.38, 17.77]}
    ) if features is None else features
    targets = pd.DataFrame({"diagnosis": ["M", "B"]}) if targets is None else targets
    ids = pd.DataFrame({"patient_id": [842302, 842517]}) if ids is None else ids
    variables = pd.DataFrame([
        {"name": "patient_id", "role": "ID", "type": "Integer", "description": "Patient ID", "units": None},
        {"name": "radius", "role": "Feature", "type": "Continuous", "description": "Mean radius", "units": "mm"},
        {"name": "texture", "role": "Feature", "type": "Continuous", "description": "Mean texture", "units": None},
        {"name": "diagnosis", "role": "Target", "type": "Categorical", "description": "Diagnosis", "units": None},
    ]) if variables is None else variables
    original = pd.concat([ids, features, targets], axis=1)
    return SimpleNamespace(
        data=SimpleNamespace(
            features=features,
            targets=targets,
            ids=ids,
            original=original,
            headers=list(original.columns),
        ),
        metadata={
            "uci_id": dataset_id,
            "name": "Breast Cancer Wisconsin (Diagnostic)",
            "abstract": "Diagnostic breast cancer dataset.",
            "repository_url": f"https://archive.ics.uci.edu/dataset/{dataset_id}",
            "data_url": f"https://archive.ics.uci.edu/static/public/{dataset_id}/data.csv",
            "additional_info": {"summary": "UCI summary"},
        },
        variables=variables,
    )


def _result(dataset=None):
    dataset = dataset or _dataset()
    return normalize_uci_dataset(dataset, parse_uci_reference("17"))


@pytest.fixture
def uci_database(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        user = User(email="uci-owner@example.test", hashed_password="test-only")
        db.add(user)
        db.commit()
        user_id = user.id

    storage = tmp_path / "storage"
    sessions = storage / "sessions"
    sessions.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(session_service, "SESSIONS_DIR", sessions)
    try:
        yield factory, user_id, sessions
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    ("reference", "kind", "value"),
    [
        ("17", "id", 17),
        (
            "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
            "id",
            17,
        ),
        ("Breast Cancer Wisconsin Diagnostic", "name", "Breast Cancer Wisconsin Diagnostic"),
    ],
)
def test_uci_reference_accepts_id_official_url_and_dataset_name(reference, kind, value):
    parsed = parse_uci_reference(reference)
    assert parsed.kind == kind
    assert parsed.value == value


@pytest.mark.parametrize(
    "reference",
    [
        "0",
        "-17",
        "https://archive.ics.uci.edu.evil.test/dataset/17",
        "https://user@archive.ics.uci.edu/dataset/17",
        "http://archive.ics.uci.edu/dataset/17",
        "https://archive.ics.uci.edu/datasets/17",
        "https://archive.ics.uci.edu/dataset/17?redirect=https://evil.test",
        "https://example.test/dataset/17",
    ],
)
def test_uci_reference_rejects_invalid_ids_and_untrusted_urls(reference):
    with pytest.raises(UCIInvalidReference):
        parse_uci_reference(reference)


def test_uci_official_url_is_resolved_to_id_before_fetch(monkeypatch, tmp_path):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    observed = []
    result = _result()
    monkeypatch.setattr(
        uci_import_service,
        "fetch_uci_dataset",
        lambda reference: observed.append(reference) or result,
    )
    preview_id, _ = uci_import_service.preview_uci_dataset(
        user_id="owner-1",
        reference="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
    )
    assert preview_id
    assert [(reference.kind, reference.value) for reference in observed] == [("id", 17)]


@pytest.mark.parametrize(
    "url",
    [
        "https://archive.ics.uci.edu/api/dataset?id=17",
        "https://archive.ics.uci.edu/static/public/17/data.csv",
    ],
)
def test_library_download_transport_allows_only_official_api_and_file_paths(url):
    _validate_library_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test/api/dataset?id=17",
        "https://archive.ics.uci.edu/static/public/../private.csv",
        "https://archive.ics.uci.edu/static/public/%5c..%5cprivate.csv",
        "http://archive.ics.uci.edu/static/public/17/data.csv",
    ],
)
def test_library_download_transport_rejects_untrusted_or_traversal_urls(url):
    with pytest.raises(UCIInvalidReference):
        _validate_library_url(url)


def test_uci_normalization_excludes_id_columns_and_preserves_metadata_and_missing_values():
    result = _result()

    assert result.uci_id == 17
    assert result.name == "Breast Cancer Wisconsin (Diagnostic)"
    assert result.frame.columns.tolist() == ["radius", "texture", "diagnosis"]
    assert result.id_columns == ["patient_id"]
    assert result.target_columns == ["diagnosis"]
    assert result.columns[0]["description"] == "Mean radius"
    assert result.columns[0]["missing_count"] == 1
    assert result.metadata["additional_info"]["summary"] == "UCI summary"
    assert result.metadata["repository_url"] == "https://archive.ics.uci.edu/dataset/17"
    assert any(item["name"] == "diagnosis" and item["role"] == "Target" for item in result.variables)


def test_uci_normalization_supports_multiple_targets_and_no_target():
    multiple_targets = _dataset(
        features=pd.DataFrame({"radius": [17.99, np.nan]}),
        targets=pd.DataFrame({"class_a": ["x", "y"], "class_b": [1, 0]}),
        variables=pd.DataFrame([
            {"name": "radius", "role": "Feature", "type": "Continuous"},
            {"name": "class_a", "role": "Target", "type": "Categorical"},
            {"name": "class_b", "role": "Target", "type": "Integer"},
        ]),
    )
    result = _result(multiple_targets)
    assert result.target_columns == ["class_a", "class_b"]
    assert result.frame.columns.tolist() == ["radius", "class_a", "class_b"]

    no_target = _dataset(
        targets=pd.DataFrame(),
        variables=pd.DataFrame([
            {"name": "radius", "role": "Feature", "type": "Continuous"},
            {"name": "texture", "role": "Feature", "type": "Continuous"},
        ]),
    )
    result = _result(no_target)
    assert result.target_columns == []
    assert result.frame.columns.tolist() == ["radius", "texture"]


def test_uci_normalization_falls_back_when_official_data_url_is_missing():
    dataset = _dataset()
    dataset.metadata["data_url"] = None
    with pytest.raises(UCIDatasetUnsupported):
        normalize_uci_dataset(dataset, parse_uci_reference("17"))


@pytest.mark.parametrize(
    ("reference_kind", "reference_value", "expected_call"),
    [
        ("id", 17, {"id": 17}),
        ("name", "Breast Cancer Wisconsin Diagnostic", {"name": "Breast Cancer Wisconsin Diagnostic"}),
    ],
)
def test_uci_fetch_passes_id_or_name_to_official_client(
    monkeypatch, tmp_path, reference_kind, reference_value, expected_call
):
    calls = []

    class DatasetNotFoundError(Exception):
        pass

    def fetch_ucirepo(**kwargs):
        calls.append(kwargs)
        return _dataset()

    fake_package = types.ModuleType("ucimlrepo")
    fake_package.DatasetNotFoundError = DatasetNotFoundError
    fake_package.fetch_ucirepo = fetch_ucirepo
    monkeypatch.setitem(sys.modules, "ucimlrepo", fake_package)
    monkeypatch.setattr("app.core.uci_import._install_bounded_uci_transport", lambda _limit: None)

    context = multiprocessing.get_context()
    receiver, sender = context.Pipe(duplex=False)
    output = tmp_path / "uci-result.pkl"
    _uci_fetch_worker(
        reference_kind,
        reference_value,
        str(output),
        20_000_000,
        sender,
    )
    outcome = receiver.recv()
    receiver.close()

    assert outcome == {"status": "ok"}
    assert calls == [expected_call]
    with output.open("rb") as source:
        result = pickle.load(source)
    assert result.uci_id == 17
    assert result.frame.columns.tolist() == ["radius", "texture", "diagnosis"]


@pytest.mark.parametrize(
    ("exception", "expected_status"),
    [
        (urllib.error.URLError(TimeoutError("timeout")), "timeout"),
        (urllib.error.URLError(OSError("offline")), "connection"),
    ],
)
def test_uci_fetch_maps_connection_and_timeout_failures_to_safe_errors(
    monkeypatch, tmp_path, exception, expected_status
):
    class DatasetNotFoundError(Exception):
        pass

    def fail(**_kwargs):
        raise exception

    fake_package = types.ModuleType("ucimlrepo")
    fake_package.DatasetNotFoundError = DatasetNotFoundError
    fake_package.fetch_ucirepo = fail
    monkeypatch.setitem(sys.modules, "ucimlrepo", fake_package)
    monkeypatch.setattr("app.core.uci_import._install_bounded_uci_transport", lambda _limit: None)

    receiver, sender = multiprocessing.get_context().Pipe(duplex=False)
    _uci_fetch_worker("id", 17, str(tmp_path / "result.pkl"), 100_000, sender)
    outcome = receiver.recv()
    receiver.close()
    assert outcome == {"status": expected_status}

    with pytest.raises(
        UCIImportConnectionError if expected_status == "connection" else UCIImportTimeout
    ):
        _raise_worker_error(outcome)


def test_uci_dataset_not_found_and_unsupported_records_are_distinguished(monkeypatch, tmp_path):
    class DatasetNotFoundError(Exception):
        pass

    fake_package = types.ModuleType("ucimlrepo")
    fake_package.DatasetNotFoundError = DatasetNotFoundError
    fake_package.fetch_ucirepo = lambda **_kwargs: None
    monkeypatch.setitem(sys.modules, "ucimlrepo", fake_package)
    monkeypatch.setattr(
        "app.core.uci_import._install_bounded_uci_transport",
        lambda _limit: {
            "data_requested": False,
            "file_status": None,
            "file_error": None,
        },
    )

    for message, expected in (
        ("Dataset not found in repository", {"status": "not_found"}),
        ("exists but is not available for import", {"status": "unsupported"}),
        ("Error reading data csv file", {"status": "unsupported"}),
    ):
        fake_package.fetch_ucirepo = lambda _message=message, **_kwargs: (
            (_ for _ in ()).throw(DatasetNotFoundError(_message))
        )
        receiver, sender = multiprocessing.get_context().Pipe(duplex=False)
        _uci_fetch_worker("id", 17, str(tmp_path / "result.pkl"), 100_000, sender)
        assert receiver.recv() == expected
        receiver.close()

    with pytest.raises(UCIDatasetNotFound):
        _raise_worker_error({"status": "not_found"})
    with pytest.raises(UCIDatasetUnsupported):
        _raise_worker_error({"status": "unsupported"})


def test_uci_csv_download_connection_failure_is_not_misclassified_as_missing_dataset(
    monkeypatch, tmp_path
):
    class DatasetNotFoundError(Exception):
        pass

    state = {"data_requested": False, "file_status": None, "file_error": None}

    def fail(**_kwargs):
        state["data_requested"] = True
        state["file_error"] = "connection"
        raise DatasetNotFoundError("Error reading data csv file")

    fake_package = types.ModuleType("ucimlrepo")
    fake_package.DatasetNotFoundError = DatasetNotFoundError
    fake_package.fetch_ucirepo = fail
    monkeypatch.setitem(sys.modules, "ucimlrepo", fake_package)
    monkeypatch.setattr(
        "app.core.uci_import._install_bounded_uci_transport",
        lambda _limit: state,
    )

    receiver, sender = multiprocessing.get_context().Pipe(duplex=False)
    _uci_fetch_worker("id", 17, str(tmp_path / "result.pkl"), 100_000, sender)
    assert receiver.recv() == {"status": "connection"}
    receiver.close()


def test_uci_preview_is_owner_scoped_and_create_reuses_preview_without_refetch(
    monkeypatch, tmp_path
):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    result = _result()
    fetches = []
    monkeypatch.setattr(
        uci_import_service,
        "fetch_uci_dataset",
        lambda reference: fetches.append(reference) or result,
    )
    preview_id, preview_result = uci_import_service.preview_uci_dataset(
        user_id="owner-1",
        reference="17",
    )
    assert preview_result is result
    assert len(fetches) == 1
    with pytest.raises(UCIPreviewNotFound):
        uci_import_service.consume_uci_preview(
            user_id="other-user",
            preview_id=preview_id,
            target_column="diagnosis",
        )
    from app.core.uci_import import UCIPreviewInvalidTarget

    with pytest.raises(UCIPreviewInvalidTarget):
        uci_import_service.consume_uci_preview(
            user_id="owner-1",
            preview_id=preview_id,
            target_column="missing",
        )
    consumed = uci_import_service.consume_uci_preview(
        user_id="owner-1",
        preview_id=preview_id,
        target_column="diagnosis",
    )
    assert consumed is not result
    assert consumed.frame.equals(result.frame)
    assert len(fetches) == 1


def test_uci_preview_api_returns_metadata_missing_values_and_real_sample(monkeypatch):
    result = _result()
    monkeypatch.setattr(
        session_routes,
        "preview_uci_dataset",
        lambda **_kwargs: ("d" * 32, result),
    )
    response = session_routes.preview_uci(
        UCIImportPreviewRequest(reference="17"),
        current_user=SimpleNamespace(id="owner-1"),
    )

    assert response.uci_id == 17
    assert response.row_count == 2
    assert response.column_count == 3
    assert response.suggested_target == "diagnosis"
    assert response.id_columns == ["patient_id"]
    assert response.missing_total == 1
    assert response.sample_rows[0]["radius"] == 17.99
    assert response.metadata["additional_info"]["summary"] == "UCI summary"


def test_uci_preview_api_offers_existing_url_zip_fallback(monkeypatch):
    monkeypatch.setattr(
        session_routes,
        "preview_uci_dataset",
        lambda **_kwargs: (_ for _ in ()).throw(UCIDatasetUnsupported()),
    )
    response = session_routes.preview_uci(
        UCIImportPreviewRequest(reference="17"),
        current_user=SimpleNamespace(id="owner-1"),
    )
    assert response.import_supported is False
    assert response.fallback_required is True
    assert "URL / ZIP" in response.message


def test_uci_import_persists_frame_target_and_metadata_without_refetch(
    monkeypatch, uci_database
):
    factory, user_id, sessions = uci_database
    result = _result()
    monkeypatch.setattr(
        session_service,
        "consume_uci_preview",
        lambda **_kwargs: result,
    )
    with factory() as db:
        created = session_service.create_session_from_uci(
            db,
            user_id=user_id,
            name="Breast Cancer Diagnostic",
            preview_id="e" * 32,
            target_column="diagnosis",
        )

        assert created.source_type == "uci"
        assert created.target_column == "diagnosis"
        assert created.source_path == "https://archive.ics.uci.edu/dataset/17"
        assert created.dataset_meta["uci"]["uci_id"] == 17
        assert created.dataset_meta["uci"]["variables"][1]["description"] == "Mean radius"
        stored = pd.read_pickle(sessions / created.id / "raw.pkl")

    assert stored.equals(result.frame)
    assert "patient_id" not in stored.columns


def test_uci_preview_rejects_unsafe_reference_before_fetch(monkeypatch):
    fetched = []
    monkeypatch.setattr(
        uci_import_service,
        "fetch_uci_dataset",
        lambda reference: fetched.append(reference),
    )
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as captured:
        session_routes.preview_uci(
            UCIImportPreviewRequest(reference="https://evil.example/dataset/17"),
            current_user=SimpleNamespace(id="owner-1"),
        )
    assert not fetched
    assert getattr(captured.value, "status_code", None) == 422
