"""Regression tests for ownership and file access in legacy analysis routes."""
from __future__ import annotations

import io
import hashlib
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException, Response
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.api.routes import analysis as analysis_routes
from app.api.routes import artifacts as artifact_routes
from app.config.settings import settings
from app.db.base import Base
from app.db.models import AnalysisRun, Artifact, Session as UserSession, User
from app.api.deps import get_current_user
from app.schemas.reports import ReportGenerationRequest
from app.schemas.session import SessionRead


@pytest.fixture
def security_store():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()
    owner = User(email="analysis-owner@example.test", hashed_password="test-only")
    other = User(email="analysis-other@example.test", hashed_password="test-only")
    db.add_all([owner, other])
    db.flush()
    owner_session = UserSession(
        user_id=owner.id,
        name="owner data",
        source_type="upload",
        source_path="owner.csv",
        dataset_meta={},
    )
    other_session = UserSession(
        user_id=other.id,
        name="other data",
        source_type="upload",
        source_path="other.csv",
        dataset_meta={},
    )
    db.add_all([owner_session, other_session])
    db.commit()
    result = SimpleNamespace(
        engine=engine,
        factory=factory,
        owner_id=owner.id,
        other_id=other.id,
        owner_session_id=owner_session.id,
        other_session_id=other_session.id,
    )
    db.close()
    try:
        yield result
    finally:
        engine.dispose()


def _add_run(
    store,
    *,
    task_id: str | None = None,
    owner_id: str | None = None,
    session_id: str | None = None,
) -> str:
    task_id = task_id or str(uuid.uuid4())
    with store.factory() as db:
        db.add(
            AnalysisRun(
                task_id=task_id,
                requested_by=owner_id or store.owner_id,
                session_id=session_id or store.owner_session_id,
                status="queued",
                config_json={"legacy_analysis": True},
            )
        )
        db.commit()
    return task_id


def _user(user_id: str):
    return SimpleNamespace(id=user_id)


def test_standard_report_generation_is_owner_scoped(monkeypatch, security_store):
    from app.agents.pipeline_agent import executor

    with security_store.factory() as db:
        run = AnalysisRun(
            session_id=security_store.owner_session_id,
            requested_by=security_store.owner_id,
            task_id=str(uuid.uuid4()),
            status="succeeded",
            config_json={"report_mode": "standard"},
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        run_id = str(run.id)

        calls = []
        fail_standard = False

        def generate_report(session_id, args, _db, *, run_id, user_id, allow_eda_only):
            calls.append((session_id, args["report_mode"], run_id, user_id, allow_eda_only))
            if args["report_mode"] == "standard" and fail_standard:
                return {
                    "status": "failed",
                    "error_code": "standard_report_failed",
                    "message": "The standard report could not be generated.",
                }
            return {
                "status": "success",
                "artifact_registered": True,
                "artifact_id": "standard-artifact",
                "pdf_path": "/reports/standard.pdf",
                "html_path": None,
                "generated_at": "2025-01-01T00:00:00+00:00",
            }

        monkeypatch.setattr(executor, "_tool_generate_report", generate_report)
        standard_http_response = Response()
        standard_result = artifact_routes.create_report(
            security_store.owner_session_id,
            ReportGenerationRequest(report_mode="standard", run_id=run_id),
            db,
            _user(security_store.owner_id),
            standard_http_response,
        )
        assert standard_result.status == "success"
        assert standard_result.report_mode == "standard"
        assert standard_result.run_id == run_id
        assert standard_result.download_filenames["pdf"] == "owner_data_report.pdf"
        assert run_id not in standard_result.download_filenames["pdf"]
        assert standard_http_response.status_code == 200
        assert calls == [
            (security_store.owner_session_id, "standard", run_id, security_store.owner_id, False),
        ]

        with pytest.raises(HTTPException) as other_owner:
            artifact_routes.create_report(
                security_store.owner_session_id,
                ReportGenerationRequest(report_mode="standard", run_id=run_id),
                db,
                _user(security_store.other_id),
                Response(),
            )
        assert other_owner.value.status_code == 404
        assert len(calls) == 1

        active_run = AnalysisRun(
            session_id=security_store.owner_session_id,
            requested_by=security_store.owner_id,
            task_id=str(uuid.uuid4()),
            status="running",
            config_json={},
        )
        db.add(active_run)
        db.commit()
        db.refresh(active_run)
        with pytest.raises(HTTPException) as incomplete_run:
            artifact_routes.create_report(
                security_store.owner_session_id,
                ReportGenerationRequest(report_mode="standard", run_id=str(active_run.id)),
                db,
                _user(security_store.owner_id),
                Response(),
            )
        assert incomplete_run.value.status_code == 409
        assert len(calls) == 1

        monkeypatch.setattr(
            executor,
            "_tool_generate_report",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                executor.ReportPrerequisiteError("Saved training results are unavailable.")
            ),
        )
        with pytest.raises(HTTPException) as missing_results:
            artifact_routes.create_report(
                security_store.owner_session_id,
                ReportGenerationRequest(report_mode="standard", run_id=run_id),
                db,
                _user(security_store.owner_id),
                Response(),
            )
        assert missing_results.value.status_code == 409
        assert missing_results.value.detail == "Saved training results are unavailable."

        fail_standard = True
        monkeypatch.setattr(executor, "_tool_generate_report", generate_report)
        failed_standard_http_response = Response()
        failed_standard = artifact_routes.create_report(
            security_store.owner_session_id,
            ReportGenerationRequest(report_mode="standard", run_id=run_id),
            db,
            _user(security_store.owner_id),
            failed_standard_http_response,
        )
        assert failed_standard.status == "failed"
        assert failed_standard.error_code == "standard_report_failed"
        assert failed_standard_http_response.status_code == 502

    with pytest.raises(ValueError):
        ReportGenerationRequest(report_mode="unsupported")


def _run_immediate(coroutine):
    """Drive test coroutines that only await immediate in-memory operations."""
    if not hasattr(coroutine, "send"):
        return coroutine
    while True:
        try:
            yielded = coroutine.send(None)
        except StopIteration as completed:
            return completed.value
        if yielded is not None:
            raise AssertionError("The test coroutine unexpectedly scheduled async I/O")


class _MemoryUpload:
    def __init__(self, filename: str, content: bytes) -> None:
        self.filename = filename
        self._content = io.BytesIO(content)
        self.file = self._content

    async def read(self, size: int) -> bytes:
        return self._content.read(size)

    async def close(self) -> None:
        self._content.close()


@pytest.fixture
def storage_roots(monkeypatch, tmp_path):
    storage = tmp_path / "storage"
    uploads = storage / "uploads"
    reports = storage / "reports"
    models = storage / "models"
    for path in (uploads, reports, models):
        path.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(settings, "REPORT_DIR", reports)
    monkeypatch.setattr(settings, "MODEL_DIR", models)
    return SimpleNamespace(storage=storage, uploads=uploads, reports=reports, models=models)


def test_all_legacy_routes_declare_authenticated_user_dependency() -> None:
    protected_paths = {
        "/analyze/upload",
        "/analyze/url",
        "/status/{task_id}",
        "/download/report/{task_id}",
        "/download/model/{task_id}",
    }
    registered = {route.path: route for route in analysis_routes.router.routes}
    assert protected_paths <= registered.keys()

    def dependency_calls(dependant):
        for child in dependant.dependencies:
            yield child.call
            yield from dependency_calls(child)

    for path in protected_paths:
        route = registered[path]
        assert get_current_user in set(dependency_calls(route.dependant)), path


def test_missing_bearer_credentials_are_rejected() -> None:
    from starlette.requests import Request
    from app.api.deps import get_current_user

    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    with pytest.raises(HTTPException) as error:
        get_current_user(request, None, None)
    assert error.value.status_code in {401, 403}


def test_owned_task_requires_matching_run_and_parent_session(security_store) -> None:
    owned_task = _add_run(security_store)
    mismatched_parent_task = _add_run(
        security_store,
        owner_id=security_store.owner_id,
        session_id=security_store.other_session_id,
    )
    db = security_store.factory()
    try:
        assert analysis_routes._owned_task(
            owned_task, db, _user(security_store.owner_id)
        ).task_id == owned_task
        for task_id in (owned_task, mismatched_parent_task, str(uuid.uuid4())):
            with pytest.raises(HTTPException) as error:
                analysis_routes._owned_task(
                    task_id, db, _user(security_store.other_id)
                )
            assert error.value.status_code == 404
        with pytest.raises(HTTPException) as malformed:
            analysis_routes._owned_task("not-a-uuid", db, _user(security_store.owner_id))
        assert malformed.value.status_code == 404
    finally:
        db.close()


def test_duplicate_task_ids_are_rejected(security_store) -> None:
    task_id = str(uuid.uuid4())
    _add_run(security_store, task_id=task_id)
    _add_run(security_store, task_id=task_id)
    db = security_store.factory()
    try:
        with pytest.raises(HTTPException) as error:
            analysis_routes._owned_task(task_id, db, _user(security_store.owner_id))
        assert error.value.status_code == 404
    finally:
        db.close()


def test_status_is_only_queried_after_database_ownership(security_store, monkeypatch) -> None:
    task_id = _add_run(security_store)
    async_result = Mock(return_value=SimpleNamespace(state="PENDING", info=None))
    monkeypatch.setattr(analysis_routes, "AsyncResult", async_result)
    db = security_store.factory()
    try:
        own_status = _run_immediate(
            analysis_routes.get_status(task_id, db, _user(security_store.owner_id))
        )
        assert own_status.status == "queued"
        async_result.assert_called_once()

        async_result.reset_mock()
        with pytest.raises(HTTPException) as error:
            _run_immediate(
                analysis_routes.get_status(task_id, db, _user(security_store.other_id))
            )
        assert error.value.status_code == 404
        async_result.assert_not_called()
    finally:
        db.close()


def test_status_response_does_not_include_artifact_filesystem_paths(
    security_store, monkeypatch
) -> None:
    task_id = _add_run(security_store)
    monkeypatch.setattr(
        analysis_routes,
        "AsyncResult",
        Mock(
            return_value=SimpleNamespace(
                state="SUCCESS",
                info={
                    "best_model": "SyntheticClassifier",
                    "report_path": "C:/private/reports/report.pdf",
                    "model_path": "C:/private/models/model.pkl",
                },
            )
        ),
    )
    db = security_store.factory()
    try:
        response = _run_immediate(
            analysis_routes.get_status(
                task_id,
                db,
                _user(security_store.owner_id),
            )
        )
        assert response.result == {"best_model": "SyntheticClassifier"}
        assert "private" not in str(response.model_dump())
    finally:
        db.close()


@pytest.mark.parametrize(
    ("artifact_type", "route_name", "root_name", "expected_mime", "expected_suffix"),
    [
        ("report", "download_report", "reports", "application/pdf", ".pdf"),
        (
            "model",
            "download_model",
            "models",
            "application/octet-stream",
            ".pkl",
        ),
    ],
)
def test_legacy_report_and_model_downloads_are_owner_scoped(
    security_store, storage_roots, artifact_type, route_name, root_name, expected_mime, expected_suffix
) -> None:
    owned_task = _add_run(security_store)
    foreign_task = _add_run(
        security_store,
        owner_id=security_store.other_id,
        session_id=security_store.other_session_id,
    )
    root = getattr(storage_roots, root_name)
    artifact_path = root / f"owned{expected_suffix}"
    artifact_path.write_bytes(b"synthetic artifact")
    with security_store.factory() as db:
        db.add(
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type=artifact_type,
                file_path=str(artifact_path),
                meta={},
            )
        )
        db.commit()
        handler = getattr(analysis_routes, route_name)
        response = _run_immediate(
            handler(owned_task, db, _user(security_store.owner_id))
        )
        assert Path(response.path) == artifact_path.resolve()
        assert response.media_type == expected_mime
        expected_filename = (
            f"owner_data_report{expected_suffix}"
            if artifact_type == "report"
            else f"{artifact_type}_{owned_task}{expected_suffix}"
        )
        assert response.filename == expected_filename
        with pytest.raises(HTTPException) as error:
            _run_immediate(handler(foreign_task, db, _user(security_store.owner_id)))
        assert error.value.status_code == 404


@pytest.mark.parametrize("api", ["legacy", "session"])
@pytest.mark.parametrize("bad_path_kind", ["outside", "traversal", "symlink", "missing"])
def test_artifact_download_rejects_unsafe_or_missing_paths(
    security_store, storage_roots, tmp_path, monkeypatch, api, bad_path_kind
) -> None:
    task_id = _add_run(security_store)
    session_id = security_store.owner_session_id
    if bad_path_kind == "outside":
        bad_path = tmp_path / "private.pdf"
        bad_path.write_bytes(b"outside")
    elif bad_path_kind == "traversal":
        outside = tmp_path / "private.pdf"
        outside.write_bytes(b"outside")
        bad_path = storage_roots.reports / ".." / ".." / "private.pdf"
    elif bad_path_kind == "symlink":
        outside = tmp_path / "private.pdf"
        outside.write_bytes(b"outside")
        bad_path = storage_roots.reports / "linked.pdf"
        try:
            bad_path.symlink_to(outside)
        except (OSError, NotImplementedError):
            # The sandbox may prohibit creating a real symlink. Simulate the
            # resolved target so the exact same route containment check runs.
            original_resolve = Path.resolve

            def resolve_with_link(path, *args, **kwargs):
                if Path(path) == bad_path:
                    return original_resolve(outside, *args, **kwargs)
                return original_resolve(path, *args, **kwargs)

            monkeypatch.setattr(Path, "resolve", resolve_with_link)
    else:
        bad_path = storage_roots.reports / "missing.pdf"

    with security_store.factory() as db:
        db.add(
            Artifact(
                session_id=session_id,
                artifact_type="report",
                file_path=str(bad_path),
                meta={},
            )
        )
        db.commit()
        if api == "legacy":
            def call():
                return analysis_routes.download_report(
                    task_id, db, _user(security_store.owner_id)
                )
        else:
            def call():
                return artifact_routes.download_report(
                    session_id, db, _user(security_store.owner_id)
                )
        with pytest.raises(HTTPException) as error:
            response = call()
            if hasattr(response, "send"):
                _run_immediate(response)
        assert error.value.status_code == 404
        assert str(bad_path) not in str(error.value.detail)


def test_modern_artifacts_are_owner_scoped_and_hide_storage_paths(
    security_store, storage_roots
) -> None:
    report = storage_roots.reports / "private-report.pdf"
    html_report = storage_roots.reports / "private-report.html"
    report.write_bytes(b"synthetic report")
    html_report.write_text("<!doctype html><html><body>synthetic</body></html>", encoding="utf-8")
    with security_store.factory() as db:
        run = AnalysisRun(
            session_id=security_store.owner_session_id,
            requested_by=security_store.owner_id,
            task_id=str(uuid.uuid4()),
            status="succeeded",
            config_json={},
        )
        db.add(run)
        db.flush()
        db.add(
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type="report",
                file_path=str(report),
                meta={
                    "pdf_available": True,
                    "html_path": str(html_report),
                    "report_mode": "ai",
                    "report_type": "model_comparison",
                    "generator": "report_agent",
                    "generation_status": "success",
                    "run_id": str(run.id),
                },
            )
        )
        db.commit()
        listing = artifact_routes.list_artifacts(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        assert len(listing) == 1
        assert "file_path" not in listing[0].model_dump()
        assert listing[0].formats == ["pdf", "html"]
        assert listing[0].report_mode == "ai"
        assert listing[0].report_type == "model_comparison"
        assert listing[0].generator == "report_agent"
        assert listing[0].generation_status == "success"
        assert listing[0].run_id == str(run.id)
        assert listing[0].created_at is not None
        assert listing[0].download_filenames == {
            "pdf": "owner_data_report.pdf",
            "html": "owner_data_report.html",
        }
        response = artifact_routes.download_report(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        assert Path(response.path) == report.resolve()
        assert response.filename == "owner_data_report.pdf"
        assert response.headers["content-disposition"] == 'attachment; filename="owner_data_report.pdf"'
        assert security_store.owner_session_id not in response.filename
        legacy_response = _run_immediate(
            analysis_routes.download_report(
                run.task_id,
                db,
                _user(security_store.owner_id),
            )
        )
        assert legacy_response.filename == "owner_data_report.pdf"
        assert run.task_id not in legacy_response.filename
        html_response = artifact_routes.download_report_html(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        assert Path(html_response.path) == html_report.resolve()
        assert html_response.media_type == "text/html; charset=utf-8"
        assert html_response.filename == "owner_data_report.html"


def test_unassociated_artifacts_are_separate_and_retrievable_by_exact_id(
    security_store, storage_roots
) -> None:
    pdf = storage_roots.reports / "historical.pdf"
    html = storage_roots.reports / "historical.html"
    notebook = storage_roots.storage / "sessions" / security_store.owner_session_id / "legacy.ipynb"
    cleaned = storage_roots.storage / "sessions" / security_store.owner_session_id / "cleaned_data.csv"
    model = storage_roots.models / "legacy-model.pkl"
    for path in (notebook, cleaned):
        path.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.7 historical")
    html.write_text("<!doctype html><html>historical</html>", encoding="utf-8")
    notebook.write_text('{"cells":[],"nbformat":4}', encoding="utf-8")
    cleaned.write_text("feature,target\n1,0\n", encoding="utf-8")
    model.write_bytes(b"model fixture")

    with security_store.factory() as db:
        run = AnalysisRun(
            session_id=security_store.owner_session_id,
            requested_by=security_store.owner_id,
            task_id=str(uuid.uuid4()),
            status="succeeded",
            config_json={},
        )
        db.add(run)
        db.flush()
        session_report = Artifact(
            session_id=security_store.owner_session_id,
            artifact_type="report",
            file_path=str(pdf),
            meta={"html_path": str(html), "pdf_available": True},
        )
        stale_run_report = Artifact(
            session_id=security_store.owner_session_id,
            artifact_type="report",
            file_path=str(pdf),
            meta={"run_id": str(uuid.uuid4()), "pdf_available": True},
        )
        run_report = Artifact(
            session_id=security_store.owner_session_id,
            artifact_type="report",
            file_path=str(pdf),
            meta={"run_id": str(run.id), "pdf_available": True},
        )
        notebook_artifact = Artifact(
            session_id=security_store.owner_session_id,
            artifact_type="notebook",
            file_path=str(notebook),
            meta={},
        )
        cleaned_artifact = Artifact(
            session_id=security_store.owner_session_id,
            artifact_type="cleaned_data",
            file_path=str(cleaned),
            meta={},
        )
        model_artifact = Artifact(
            session_id=security_store.owner_session_id,
            artifact_type="model",
            file_path=str(model),
            meta={"legacy_analysis": True},
        )
        db.add_all([
            session_report, stale_run_report, run_report,
            notebook_artifact, cleaned_artifact, model_artifact,
        ])
        db.commit()

        listing = artifact_routes.list_artifacts(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        by_id = {item.id: item for item in listing}
        assert by_id[str(session_report.id)].run_id is None
        assert by_id[str(stale_run_report.id)].run_id is None
        assert by_id[str(run_report.id)].run_id == str(run.id)
        assert by_id[str(session_report.id)].formats == ["pdf", "html"]
        assert by_id[str(cleaned_artifact.id)].download_filenames == {"cleaned_data": "cleaned_data.csv"}
        assert by_id[str(model_artifact.id)].download_filenames == {"model": "model.pkl"}

        exact_files = (
            (session_report, "pdf", pdf),
            (session_report, "html", html),
            (notebook_artifact, None, notebook),
            (cleaned_artifact, None, cleaned),
            (model_artifact, None, model),
        )
        for artifact, report_format, expected_path in exact_files:
            response = artifact_routes.download_artifact_by_id(
                security_store.owner_session_id,
                str(artifact.id),
                db,
                _user(security_store.owner_id),
                format=report_format,
            )
            assert Path(response.path) == expected_path.resolve()
            assert str(storage_roots.storage) not in str(response.headers)

        original_meta = dict(session_report.meta)
        assert session_report.meta == original_meta
        assert pdf.is_file() and html.is_file()
        with pytest.raises(HTTPException) as foreign:
            artifact_routes.download_artifact_by_id(
                security_store.owner_session_id,
                str(session_report.id),
                db,
                _user(security_store.other_id),
            )
        assert foreign.value.status_code == 404
        assert session_report.meta == {"html_path": str(html), "pdf_available": True}
        assert stale_run_report.meta["run_id"] != str(run.id)
        assert stale_run_report.meta["run_id"] is not None


@pytest.mark.parametrize("unsafe_kind", ["outside", "missing"])
def test_exact_artifact_download_rejects_unsafe_or_missing_paths(
    security_store, storage_roots, tmp_path, unsafe_kind
) -> None:
    bad_path = (
        tmp_path / "private.pdf"
        if unsafe_kind == "outside"
        else storage_roots.reports / "missing.pdf"
    )
    with security_store.factory() as db:
        artifact = Artifact(
            session_id=security_store.owner_session_id,
            artifact_type="report",
            file_path=str(bad_path),
            meta={"pdf_available": True},
        )
        db.add(artifact)
        db.commit()

        with pytest.raises(HTTPException) as error:
            artifact_routes.download_artifact_by_id(
                security_store.owner_session_id,
                str(artifact.id),
                db,
                _user(security_store.owner_id),
            )
        assert error.value.status_code == 404
        assert str(bad_path) not in str(error.value.detail)
        assert db.get(Artifact, artifact.id) is not None
        with pytest.raises(HTTPException) as error:
            artifact_routes.download_report(
                security_store.owner_session_id,
                db,
                _user(security_store.other_id),
            )
        assert error.value.status_code == 404
        with pytest.raises(HTTPException) as html_error:
            artifact_routes.download_report_html(
                security_store.owner_session_id,
                db,
                _user(security_store.other_id),
            )
        assert html_error.value.status_code == 404


def test_notebook_download_is_run_scoped_owner_checked_and_file_backed(
    security_store, storage_roots
) -> None:
    with security_store.factory() as db:
        runs = []
        for _ in range(3):
            run = AnalysisRun(
                session_id=security_store.owner_session_id,
                requested_by=security_store.owner_id,
                task_id=str(uuid.uuid4()),
                status="succeeded",
                config_json={},
            )
            db.add(run)
            db.flush()
            runs.append(run)
        foreign_run = AnalysisRun(
            session_id=security_store.other_session_id,
            requested_by=security_store.other_id,
            task_id=str(uuid.uuid4()),
            status="succeeded",
            config_json={},
        )
        db.add(foreign_run)
        db.flush()

        paths = []
        for index, run in enumerate(runs[:2]):
            run_key = hashlib.sha256(str(run.id).encode("utf-8")).hexdigest()
            notebook_path = (
                storage_roots.storage
                / "sessions"
                / security_store.owner_session_id
                / "training_runs"
                / run_key
                / "analysis_pipeline.ipynb"
            )
            notebook_path.parent.mkdir(parents=True, exist_ok=True)
            notebook_path.write_text(f'{{"run":{index}}}', encoding="utf-8")
            paths.append(notebook_path)
            db.add(
                Artifact(
                    session_id=security_store.owner_session_id,
                    artifact_type="notebook",
                    file_path=str(notebook_path),
                    meta={"run_id": str(run.id)},
                )
            )

        missing_path = storage_roots.storage / "sessions" / security_store.owner_session_id / "missing.ipynb"
        db.add(
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type="notebook",
                file_path=str(missing_path),
                meta={"run_id": str(runs[2].id)},
            )
        )
        db.commit()

        listing = artifact_routes.list_artifacts(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        assert {artifact.run_id for artifact in listing} == {
            str(runs[0].id),
            str(runs[1].id),
        }

        for run, expected_path in zip(runs[:2], paths, strict=False):
            response = artifact_routes.download_notebook(
                security_store.owner_session_id,
                db,
                _user(security_store.owner_id),
                run_id=str(run.id),
            )
            assert Path(response.path) == expected_path.resolve()
            assert response.media_type == "application/x-ipynb+json"
            assert response.filename == "owner_data_notebook.ipynb"
            assert response.headers["content-disposition"] == 'attachment; filename="owner_data_notebook.ipynb"'
            assert security_store.owner_session_id not in response.filename

        with pytest.raises(HTTPException) as missing:
            artifact_routes.download_notebook(
                security_store.owner_session_id,
                db,
                _user(security_store.owner_id),
                run_id=str(runs[2].id),
            )
        assert missing.value.status_code == 404

        for user, session_id, run_id in (
            (_user(security_store.other_id), security_store.owner_session_id, str(runs[0].id)),
            (_user(security_store.owner_id), security_store.owner_session_id, str(foreign_run.id)),
        ):
            with pytest.raises(HTTPException) as denied:
                artifact_routes.download_notebook(session_id, db, user, run_id=run_id)
            assert denied.value.status_code == 404


def test_report_and_cleaned_dataset_downloads_are_run_scoped_and_owner_checked(
    security_store, storage_roots
) -> None:
    with security_store.factory() as db:
        runs = []
        for _ in range(2):
            run = AnalysisRun(
                session_id=security_store.owner_session_id,
                requested_by=security_store.owner_id,
                task_id=str(uuid.uuid4()),
                status="succeeded",
                config_json={},
            )
            db.add(run)
            db.flush()
            runs.append(run)
        foreign_run = AnalysisRun(
            session_id=security_store.other_session_id,
            requested_by=security_store.other_id,
            task_id=str(uuid.uuid4()),
            status="succeeded",
            config_json={},
        )
        db.add(foreign_run)
        db.flush()

        expected = []
        for index, run in enumerate(runs):
            run_id = str(run.id)
            pdf = storage_roots.reports / f"run-{index}.pdf"
            html = storage_roots.reports / f"run-{index}.html"
            cleaned = (
                storage_roots.storage
                / "sessions"
                / security_store.owner_session_id
                / "training_runs"
                / hashlib.sha256(run_id.encode("utf-8")).hexdigest()
                / "cleaned_data.csv"
            )
            for path in (pdf, html, cleaned):
                path.parent.mkdir(parents=True, exist_ok=True)
            pdf.write_bytes(f"pdf-{index}".encode())
            html.write_text(f"<html>{index}</html>", encoding="utf-8")
            cleaned.write_text(f"run,{index}\n", encoding="utf-8")
            db.add_all([
                Artifact(
                    session_id=security_store.owner_session_id,
                    artifact_type="report",
                    file_path=str(pdf),
                    meta={"run_id": run_id, "html_path": str(html), "pdf_available": True},
                ),
                Artifact(
                    session_id=security_store.owner_session_id,
                    artifact_type="cleaned_data",
                    file_path=str(cleaned),
                    meta={"run_id": run_id},
                ),
            ])
            expected.append((pdf, html, cleaned, run_id))
        db.commit()

        for pdf, html, cleaned, run_id in expected:
            pdf_response = artifact_routes.download_report(
                security_store.owner_session_id,
                db,
                _user(security_store.owner_id),
                run_id=run_id,
            )
            html_response = artifact_routes.download_report_html(
                security_store.owner_session_id,
                db,
                _user(security_store.owner_id),
                run_id=run_id,
            )
            cleaned_response = artifact_routes.download_cleaned_dataset(
                security_store.owner_session_id,
                db,
                _user(security_store.owner_id),
                run_id=run_id,
            )
            assert Path(pdf_response.path) == pdf.resolve()
            assert Path(html_response.path) == html.resolve()
            assert Path(cleaned_response.path) == cleaned.resolve()

        for handler in (
            artifact_routes.download_report,
            artifact_routes.download_report_html,
            artifact_routes.download_cleaned_dataset,
        ):
            with pytest.raises(HTTPException) as denied:
                handler(
                    security_store.owner_session_id,
                    db,
                    _user(security_store.owner_id),
                    run_id=str(foreign_run.id),
                )
            assert denied.value.status_code == 404


def test_html_only_report_is_available_without_being_mislabeled_as_pdf(
    security_store, storage_roots
) -> None:
    html_report = storage_roots.reports / "html-only.html"
    html_report.write_text("<!doctype html><html><body>report</body></html>", encoding="utf-8")
    with security_store.factory() as db:
        db.add(
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type="report",
                file_path=str(html_report),
                meta={"format": "html", "pdf_available": False},
            )
        )
        db.commit()

        listing = artifact_routes.list_artifacts(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        assert listing[0].formats == ["html"]
        with pytest.raises(HTTPException) as unavailable_pdf:
            artifact_routes.download_report(
                security_store.owner_session_id,
                db,
                _user(security_store.owner_id),
            )
        assert unavailable_pdf.value.status_code == 404
        response = artifact_routes.download_report_html(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        assert Path(response.path) == html_report.resolve()


def test_report_html_path_outside_storage_is_not_listed_or_downloaded(
    security_store, storage_roots
) -> None:
    pdf_report = storage_roots.reports / "valid.pdf"
    outside_html = storage_roots.storage.parent / "outside-report.html"
    pdf_report.write_bytes(b"%PDF-1.7")
    outside_html.write_text("<!doctype html><html></html>", encoding="utf-8")
    with security_store.factory() as db:
        db.add(
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type="report",
                file_path=str(pdf_report),
                meta={"pdf_available": True, "html_path": str(outside_html)},
            )
        )
        db.commit()

        listing = artifact_routes.list_artifacts(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        assert listing[0].formats == ["pdf"]
        assert str(outside_html) not in repr(listing)
        with pytest.raises(HTTPException) as error:
            artifact_routes.download_report_html(
                security_store.owner_session_id,
                db,
                _user(security_store.owner_id),
            )
        assert error.value.status_code == 404
        assert str(outside_html) not in str(error.value.detail)


def test_session_artifact_listing_marks_only_verified_same_session_runs(
    security_store, storage_roots
) -> None:
    report = storage_roots.reports / "association.pdf"
    report.write_bytes(b"%PDF-1.7 fixture")
    with security_store.factory() as db:
        owner_run = AnalysisRun(
            session_id=security_store.owner_session_id,
            requested_by=security_store.owner_id,
            task_id=str(uuid.uuid4()),
            status="succeeded",
            config_json={},
        )
        other_session_run = AnalysisRun(
            session_id=security_store.other_session_id,
            requested_by=security_store.other_id,
            task_id=str(uuid.uuid4()),
            status="succeeded",
            config_json={},
        )
        db.add_all([owner_run, other_session_run])
        db.flush()
        artifacts = [
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type="report",
                file_path=str(report),
                meta={"run_id": str(owner_run.id)},
            ),
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type="report",
                file_path=str(report),
                meta={"run_id": str(other_session_run.id)},
            ),
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type="report",
                file_path=str(report),
                meta={"run_id": "not-a-run-id"},
            ),
            Artifact(
                session_id=security_store.owner_session_id,
                artifact_type="report",
                file_path=str(report),
                meta={},
            ),
        ]
        db.add_all(artifacts)
        db.commit()

        listing = artifact_routes.list_artifacts(
            security_store.owner_session_id,
            db,
            _user(security_store.owner_id),
        )
        associations = {item.id: item.run_id for item in listing}
        assert associations[str(artifacts[0].id)] == str(owner_run.id)
        assert associations[str(artifacts[1].id)] is None
        assert associations[str(artifacts[2].id)] is None
        assert associations[str(artifacts[3].id)] is None
        assert artifacts[1].meta == {"run_id": str(other_session_run.id)}
        assert artifacts[2].meta == {"run_id": "not-a-run-id"}
        assert artifacts[3].meta == {}


def test_session_response_does_not_expose_source_path(security_store, tmp_path) -> None:
    private_path = tmp_path / "internal" / "private-dataset.csv"
    with security_store.factory() as db:
        session = db.get(UserSession, security_store.owner_session_id)
        session.source_path = str(private_path)
        db.commit()
        response = SessionRead.model_validate(session).model_dump()

    assert "source_path" not in response
    assert str(private_path) not in str(response)


def test_upload_streams_to_generated_path_and_registers_owner(
    security_store, storage_roots, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 1)
    enqueue = Mock()
    monkeypatch.setattr(analysis_routes.analyze_dataset, "apply_async", enqueue)
    db = security_store.factory()
    try:
        result = _run_immediate(
            analysis_routes.analyze_upload(
                db,
                _user(security_store.owner_id),
                _MemoryUpload(r"..\..\synthetic.csv", b"feature,target\n1,yes\n2,no\n"),
                "target",
                "standard",
            )
        )
        assert uuid.UUID(result.task_id)
        enqueue.assert_called_once()
        queued_args = enqueue.call_args.kwargs["args"]
        stored_path = Path(queued_args[1])
        assert stored_path.parent == storage_roots.uploads.resolve()
        assert stored_path.name == f"{result.task_id}.csv"
        assert stored_path.read_bytes().startswith(b"feature,target")
        assert queued_args == ["upload", str(stored_path), "target", "standard"]

        run = db.scalar(select(AnalysisRun).where(AnalysisRun.task_id == result.task_id))
        assert run is not None
        assert run.requested_by == security_store.owner_id
        assert run.config_json["report_mode"] == "standard"
        session = db.get(UserSession, run.session_id)
        assert session.user_id == security_store.owner_id
        assert session.dataset_meta["original_filename"] == "synthetic.csv"
    finally:
        db.close()


def test_url_submission_creates_owner_record_before_queueing(
    security_store, monkeypatch
) -> None:
    enqueue = Mock()
    monkeypatch.setattr(analysis_routes.analyze_dataset, "apply_async", enqueue)
    db = security_store.factory()
    try:
        result = _run_immediate(
            analysis_routes.analyze_url(
                SimpleNamespace(
                    url="https://example.test/synthetic.csv",
                    target_column="target",
                    report_mode="standard",
                ),
                db,
                _user(security_store.owner_id),
            )
        )
        enqueue.assert_called_once_with(
            args=["url", "https://example.test/synthetic.csv", "target", "standard"],
            task_id=result.task_id,
        )
        run = db.scalar(select(AnalysisRun).where(AnalysisRun.task_id == result.task_id))
        assert run is not None
        assert run.requested_by == security_store.owner_id
        assert run.config_json["report_mode"] == "standard"
        session = db.get(UserSession, run.session_id)
        assert session.user_id == security_store.owner_id
        assert session.source_type == "url"
        assert session.name == "synthetic.csv"
    finally:
        db.close()


def test_dataset_download_uses_safe_filename_and_mime_type(
    security_store, storage_roots
) -> None:
    dataset = storage_roots.uploads / "generated.csv"
    dataset.write_bytes(b"x,y\n1,2\n")
    with security_store.factory() as db:
        session = db.get(UserSession, security_store.owner_session_id)
        session.source_type = "upload"
        session.source_path = str(dataset)
        session.dataset_meta = {"original_filename": r"..\..\private.csv"}
        db.commit()

        response = artifact_routes.download_dataset(
            session.id,
            db,
            _user(security_store.owner_id),
        )
        assert Path(response.path) == dataset.resolve()
        assert response.filename == "private.csv"
        assert response.media_type == "text/csv"


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("dataset.exe", b"anything", 400),
        ("dataset.csv", b"text\x00binary", 400),
        ("dataset.xlsx", b"not-a-zip", 400),
    ],
)
def test_upload_rejects_unsupported_or_mismatched_content(
    security_store, storage_roots, monkeypatch, filename, content, expected_status
) -> None:
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 1)
    enqueue = Mock()
    monkeypatch.setattr(analysis_routes.analyze_dataset, "apply_async", enqueue)
    db = security_store.factory()
    try:
        with pytest.raises(HTTPException) as error:
            _run_immediate(
                analysis_routes.analyze_upload(
                    db,
                    _user(security_store.owner_id),
                    _MemoryUpload(filename, content),
                )
            )
        assert error.value.status_code == expected_status
        enqueue.assert_not_called()
        assert list(storage_roots.uploads.iterdir()) == []
        assert db.scalar(select(func.count()).select_from(AnalysisRun)) == 0
    finally:
        db.close()


def test_upload_size_limit_removes_partial_file_and_never_queues(
    security_store, storage_roots, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 1)
    enqueue = Mock()
    monkeypatch.setattr(analysis_routes.analyze_dataset, "apply_async", enqueue)
    payload = b"a" * (1024 * 1024 + 1)
    db = security_store.factory()
    try:
        with pytest.raises(HTTPException) as error:
            _run_immediate(
                analysis_routes.analyze_upload(
                    db,
                    _user(security_store.owner_id),
                    _MemoryUpload("large.csv", payload),
                )
            )
        assert error.value.status_code == 413
        enqueue.assert_not_called()
        assert list(storage_roots.uploads.iterdir()) == []
        assert db.scalar(select(func.count()).select_from(AnalysisRun)) == 0
    finally:
        db.close()


def test_queue_failure_cleans_upload_and_ownership_records(
    security_store, storage_roots, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 1)
    enqueue = Mock(side_effect=RuntimeError("synthetic broker failure"))
    monkeypatch.setattr(analysis_routes.analyze_dataset, "apply_async", enqueue)
    db = security_store.factory()
    try:
        with pytest.raises(HTTPException) as error:
            _run_immediate(
                analysis_routes.analyze_upload(
                    db,
                    _user(security_store.owner_id),
                    _MemoryUpload("dataset.csv", b"x,y\n1,2\n"),
                    None,
                    "standard",
                )
            )
        assert error.value.status_code == 503
        assert list(storage_roots.uploads.iterdir()) == []
        assert db.scalar(select(func.count()).select_from(AnalysisRun)) == 0
    finally:
        db.close()


def test_worker_refuses_task_without_persisted_ownership(security_store, monkeypatch) -> None:
    from app.tasks import analyze as analyze_task

    monkeypatch.setattr(analyze_task, "SessionLocal", security_store.factory)
    with pytest.raises(RuntimeError, match="ownership record"):
        analyze_task._claim_legacy_analysis(str(uuid.uuid4()))


def test_legacy_url_enforces_active_run_quota(security_store, monkeypatch) -> None:
    """CR2-01: legacy path obeys MAX_ACTIVE_RUNS_PER_USER like chat."""
    monkeypatch.setattr(settings, "MAX_ACTIVE_RUNS_PER_USER", 1)
    _add_run(security_store)  # one queued (active) run already
    enqueue = Mock()
    monkeypatch.setattr(analysis_routes.analyze_dataset, "apply_async", enqueue)
    db = security_store.factory()
    try:
        with pytest.raises(HTTPException) as error:
            _run_immediate(
                analysis_routes.analyze_url(
                    SimpleNamespace(
                        url="https://example.test/synthetic.csv",
                        target_column="target",
                        report_mode="standard",
                    ),
                    db,
                    _user(security_store.owner_id),
                )
            )
        assert error.value.status_code == 429
        enqueue.assert_not_called()
    finally:
        db.close()


def test_legacy_upload_enforces_dataset_quota_before_writing(
    security_store, storage_roots, monkeypatch
) -> None:
    """CR2-01: dataset cap rejects before any file is written."""
    monkeypatch.setattr(settings, "MAX_DATASETS_PER_USER", 1)
    enqueue = Mock()
    monkeypatch.setattr(analysis_routes.analyze_dataset, "apply_async", enqueue)
    db = security_store.factory()
    try:
        with pytest.raises(HTTPException) as error:
            _run_immediate(
                analysis_routes.analyze_upload(
                    db,
                    _user(security_store.owner_id),
                    _MemoryUpload("dataset.csv", b"x,y\n1,2\n"),
                    None,
                    "standard",
                )
            )
        assert error.value.status_code == 429
        enqueue.assert_not_called()
        assert list(storage_roots.uploads.iterdir()) == []
    finally:
        db.close()


def test_legacy_url_idempotency_key_replays_original_task(
    security_store, monkeypatch
) -> None:
    """CR2-01: same Idempotency-Key returns the original task, queued once."""
    enqueue = Mock()
    monkeypatch.setattr(analysis_routes.analyze_dataset, "apply_async", enqueue)
    db = security_store.factory()
    try:
        request = SimpleNamespace(
            url="https://example.test/synthetic.csv",
            target_column="target",
            report_mode="standard",
        )
        first = _run_immediate(
            analysis_routes.analyze_url(
                request, db, _user(security_store.owner_id), "legacy-key-1"
            )
        )
        second = _run_immediate(
            analysis_routes.analyze_url(
                request, db, _user(security_store.owner_id), "legacy-key-1"
            )
        )
        assert second.task_id == first.task_id
        enqueue.assert_called_once()
    finally:
        db.close()
