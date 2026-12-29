import os
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Response
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.api.deps import get_current_user
from app.api.errors import _validation_detail, install_error_handlers
from app.api.routes import artifacts as artifact_routes
from app.config.settings import settings
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    Artifact,
    Session as UserSession,
    User,
)
from app.db.session import get_db
from app.schemas.analysis import AnalyzeURLRequest
from app.schemas.chat import ChatRequest
from app.schemas.reports import ReportGenerationRequest, ReportGenerationResponse


@pytest.mark.parametrize("report_mode", ["ai", "experimental"])
def test_report_request_rejects_unsupported_modes(report_mode):
    with pytest.raises(ValidationError):
        ReportGenerationRequest(report_mode=report_mode)

    with pytest.raises(ValidationError):
        ChatRequest(message="Generate a report", report_mode=report_mode)

    with pytest.raises(ValidationError):
        AnalyzeURLRequest(url="https://example.test/data.csv", report_mode=report_mode)


def test_openapi_and_response_schema_advertise_standard_mode_only():
    request_schema = ReportGenerationRequest.model_json_schema()
    response_schema = ReportGenerationResponse.model_json_schema()
    assert request_schema["properties"]["report_mode"]["const"] == "standard"
    assert response_schema["properties"]["report_mode"]["const"] == "standard"

    chat_schema = ChatRequest.model_json_schema()
    url_schema = AnalyzeURLRequest.model_json_schema()
    chat_report_mode = chat_schema["properties"]["report_mode"]["anyOf"][0]
    assert chat_report_mode["const"] == "standard"
    assert url_schema["properties"]["report_mode"]["const"] == "standard"


def test_unsupported_report_mode_error_is_clear_and_safe():
    detail = _validation_detail([{
        "loc": ("body", "report_mode"),
        "type": "literal_error",
    }])
    assert detail == [{
        "loc": ["body", "report_mode"],
        "msg": "Only standard report generation is supported.",
        "type": "literal_error",
    }]


# --- Gate 5: Report API contract consistency -------------------------------
# Backend/frontend agreement on schema, response shape, validation and
# error handling across create / list / latest / download, including
# success, validation failure, not-found, cross-user and generation
# failure outcomes.



@pytest.fixture
def report_store(tmp_path, monkeypatch):
    storage = tmp_path / "storage"
    reports = storage / "reports"
    reports.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", reports)
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="report-owner@example.test", hashed_password="x")
        other = User(email="report-other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.flush()
        session = UserSession(
            user_id=owner.id, name="owner data", source_type="upload",
            source_path="owner.csv", dataset_meta={}, status="reported",
        )
        db.add(session)
        db.flush()
        run = AnalysisRun(
            session_id=session.id, requested_by=owner.id,
            task_id=str(uuid.uuid4()), status="succeeded", config_json={},
        )
        db.add(run)
        db.commit()
        ids = SimpleNamespace(
            factory=factory, reports=reports,
            owner_id=owner.id, other_id=other.id,
            session_id=session.id, run_id=str(run.id),
        )
    try:
        yield ids
    finally:
        engine.dispose()


def _user(user_id):
    return SimpleNamespace(id=user_id)


def _add_report_artifact(store, *, meta=None, file_name="report.pdf",
                         content=b"%PDF-1.4 synthetic", created_at=None):
    path = store.reports / file_name
    if content is not None:
        path.write_bytes(content)
    with store.factory() as db:
        artifact = Artifact(
            session_id=store.session_id, artifact_type="report",
            file_path=str(path), meta=meta or {},
        )
        if created_at is not None:
            artifact.created_at = created_at
        db.add(artifact)
        db.commit()
        db.refresh(artifact)
        return str(artifact.id)


def _mock_generator(monkeypatch, result):
    from app.agents.pipeline_agent import executor

    monkeypatch.setattr(
        executor, "_tool_generate_report",
        lambda *_args, **_kwargs: dict(result),
    )


def test_report_request_run_id_blank_is_validation_error():
    with pytest.raises(ValidationError):
        ReportGenerationRequest(run_id="   ")
    with pytest.raises(ValidationError):
        ReportGenerationRequest(run_id="")
    with pytest.raises(ValidationError):
        ReportGenerationRequest(unexpected_field=True)
    run_id = str(uuid.uuid4())
    assert ReportGenerationRequest(run_id=f"  {run_id}  ").run_id == run_id


@pytest.mark.parametrize(
    "status,formats,error_code",
    [
        ("success", [], None),
        ("success", ["html"], None),
        ("html_only", ["pdf", "html"], None),
        ("html_only", [], None),
        ("failed", ["pdf"], "report_generation_failed"),
        ("failed", [], None),
        ("success", ["pdf", "pdf"], None),
    ],
)
def test_report_response_status_and_formats_must_agree(
    status, formats, error_code
):
    with pytest.raises(ValidationError):
        ReportGenerationResponse(
            report_id="session-1", report_mode="standard", status=status,
            formats=formats,
            download_filenames={fmt: f"report.{fmt}" for fmt in set(formats)},
            error_code=error_code,
        )


def test_report_response_filename_keys_are_bounded():
    with pytest.raises(ValidationError):
        ReportGenerationResponse(
            report_id="session-1", report_mode="standard", status="success",
            formats=["pdf"],
            download_filenames={"pdf": "report.pdf", "csv": "report.csv"},
        )
    ok = ReportGenerationResponse(
        report_id="session-1", report_mode="standard", status="success",
        formats=["pdf", "html"],
        download_filenames={
            "pdf": "report.pdf", "html": "report.html",
            "notebook": "report.ipynb",
        },
    )
    assert ok.status == "success"


def test_create_report_success_html_only_and_failure_contracts(
    report_store, monkeypatch
):
    cases = [
        (
            {"status": "success", "artifact_registered": True,
             "artifact_id": 123, "pdf_path": "/r/report.pdf",
             "html_path": "/r/report.html",
             "generated_at": "2026-01-01T00:00:00Z"},
            200, "success", ["pdf", "html"], None,
        ),
        (
            # html_only claim with a PDF registered normalizes to success.
            {"status": "html_only", "artifact_registered": True,
             "artifact_id": "a1", "pdf_path": "/r/report.pdf",
             "html_path": "/r/report.html", "generated_at": "not-a-date"},
            200, "success", ["pdf", "html"], None,
        ),
        (
            {"status": "html_only", "artifact_registered": True,
             "artifact_id": "a2", "pdf_path": None,
             "html_path": "/r/report.html"},
            200, "html_only", ["html"], None,
        ),
        (
            # Success claim without a registered artifact is a failure.
            {"status": "success", "artifact_registered": False,
             "artifact_id": None, "pdf_path": "/r/report.pdf"},
            502, "failed", [], "report_generation_failed",
        ),
        (
            {"status": "failed", "artifact_registered": True,
             "artifact_id": "a3", "pdf_path": "/r/report.pdf",
             "error_code": "standard_report_failed",
             "message": "The standard report could not be generated."},
            502, "failed", [], "standard_report_failed",
        ),
    ]
    for result, http_status, status, formats, error_code in cases:
        _mock_generator(monkeypatch, result)
        response = Response()
        with report_store.factory() as db:
            body = artifact_routes.create_report(
                report_store.session_id,
                ReportGenerationRequest(run_id=report_store.run_id),
                db, _user(report_store.owner_id), response,
            )
        assert response.status_code == http_status
        assert body.status == status
        assert body.formats == formats
        assert body.error_code == error_code
        assert body.run_id == report_store.run_id
        for fmt in formats:
            assert body.download_filenames[fmt].endswith(f".{fmt}")


def test_create_report_cross_user_and_unknown_run_are_404(
    report_store, monkeypatch
):
    _mock_generator(monkeypatch, {"status": "failed"})
    with report_store.factory() as db:
        with pytest.raises(HTTPException) as cross_user:
            artifact_routes.create_report(
                report_store.session_id,
                ReportGenerationRequest(run_id=report_store.run_id),
                db, _user(report_store.other_id), Response(),
            )
        assert cross_user.value.status_code == 404
        with pytest.raises(HTTPException) as unknown_run:
            artifact_routes.create_report(
                report_store.session_id,
                ReportGenerationRequest(run_id=str(uuid.uuid4())),
                db, _user(report_store.owner_id), Response(),
            )
        assert unknown_run.value.status_code == 404


def test_create_report_idempotent_replay_contract(report_store):
    html = report_store.reports / "replay.html"
    html.write_text("<!doctype html><html></html>", encoding="utf-8")
    artifact_id = _add_report_artifact(
        report_store, file_name="replay.html", content=None,
        meta={
            "report_idempotency_key": "key-1",
            "run_id": report_store.run_id,
            "pdf_available": False,
            "html_path": str(html),
            "generation_status": "html_only",
        },
    )
    with report_store.factory() as db:
        response = Response()
        body = artifact_routes.create_report(
            report_store.session_id,
            ReportGenerationRequest(run_id=report_store.run_id),
            db, _user(report_store.owner_id), response,
            idempotency_key="key-1",
        )
        # Replay derives html_only from the files that still exist.
        assert response.status_code == 200
        assert body.status == "html_only"
        assert body.formats == ["html"]
        assert body.artifact_id == artifact_id

        with pytest.raises(HTTPException) as reused:
            artifact_routes.create_report(
                report_store.session_id,
                ReportGenerationRequest(run_id=str(uuid.uuid4())),
                db, _user(report_store.owner_id), Response(),
                idempotency_key="key-1",
            )
        # Unknown run is rejected before replay is considered.
        assert reused.value.status_code == 404

        with pytest.raises(HTTPException) as blank:
            artifact_routes.create_report(
                report_store.session_id,
                ReportGenerationRequest(run_id=report_store.run_id),
                db, _user(report_store.owner_id), Response(),
                idempotency_key="   ",
            )
        assert blank.value.status_code == 400

    # A second completed run reusing the key is a 409 conflict.
    with report_store.factory() as db:
        run2 = AnalysisRun(
            session_id=report_store.session_id,
            requested_by=report_store.owner_id,
            task_id=str(uuid.uuid4()), status="succeeded", config_json={},
        )
        db.add(run2)
        db.commit()
        run2_id = str(run2.id)
    with report_store.factory() as db:
        with pytest.raises(HTTPException) as conflict:
            artifact_routes.create_report(
                report_store.session_id,
                ReportGenerationRequest(run_id=run2_id),
                db, _user(report_store.owner_id), Response(),
                idempotency_key="key-1",
            )
        assert conflict.value.status_code == 409
        assert conflict.value.detail["code"] == "idempotency_key_reused"

    # When the registered file disappears, replay is a 502 failure,
    # not a success advertising a format that would 404 on download.
    html.unlink()
    with report_store.factory() as db:
        response = Response()
        body = artifact_routes.create_report(
            report_store.session_id,
            ReportGenerationRequest(run_id=report_store.run_id),
            db, _user(report_store.owner_id), response,
            idempotency_key="key-1",
        )
        assert response.status_code == 502
        assert body.status == "failed"
        assert body.formats == []
        assert body.error_code == "report_artifact_missing"


def test_latest_reports_returns_true_newest_beyond_one_page(report_store):
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    path = report_store.reports / "many.pdf"
    path.write_bytes(b"%PDF-1.4 synthetic")
    with report_store.factory() as db:
        for index in range(505):
            db.add(Artifact(
                session_id=report_store.session_id,
                artifact_type="report", file_path=str(path),
                meta={
                    "report_type": f"report-{index}",
                    "generation_status": (
                        "bogus" if index == 504 else "success"
                    ),
                    "run_id": report_store.run_id,
                },
                created_at=base + timedelta(minutes=index),
            ))
        db.commit()
    with report_store.factory() as db:
        result = artifact_routes.latest_reports(
            db, _user(report_store.owner_id),
            session_ids=[report_store.session_id, str(uuid.uuid4())],
        )
        foreign = artifact_routes.latest_reports(
            db, _user(report_store.other_id),
            session_ids=[report_store.session_id],
        )
    assert result.items[0].report is not None
    assert result.items[0].report.report_type == "report-504"
    # Unknown stored generation_status projects as null, never verbatim.
    assert result.items[0].report.generation_status is None
    assert result.items[0].report.formats == ["pdf"]
    assert result.items[1].report is None
    assert foreign.items[0].report is None


def test_report_download_contracts(report_store):
    html = report_store.reports / "dl.html"
    html.write_text("<!doctype html><html></html>", encoding="utf-8")
    _add_report_artifact(
        report_store, file_name="dl.pdf",
        meta={
            "run_id": report_store.run_id, "pdf_available": True,
            "html_path": str(html), "generation_status": "success",
        },
    )
    with report_store.factory() as db:
        pdf = artifact_routes.download_report(
            report_store.session_id, db, _user(report_store.owner_id),
            run_id=report_store.run_id,
        )
        assert pdf.media_type == "application/pdf"
        assert pdf.filename.endswith(".pdf")
        html_response = artifact_routes.download_report_html(
            report_store.session_id, db, _user(report_store.owner_id),
            run_id=report_store.run_id,
        )
        assert html_response.media_type == "text/html; charset=utf-8"
        with pytest.raises(HTTPException) as cross_user:
            artifact_routes.download_report(
                report_store.session_id, db, _user(report_store.other_id),
            )
        assert cross_user.value.status_code == 404
        with pytest.raises(HTTPException) as wrong_run:
            artifact_routes.download_report(
                report_store.session_id, db, _user(report_store.owner_id),
                run_id=str(uuid.uuid4()),
            )
        assert wrong_run.value.status_code == 404


def _report_client(store, user_id):
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(artifact_routes.router, prefix="/api/artifacts")

    def override_db():
        with store.factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: _user(user_id)
    return TestClient(app, raise_server_exceptions=False)


def test_report_api_http_contract(report_store, monkeypatch):
    client = _report_client(report_store, report_store.owner_id)
    url = f"/api/artifacts/{report_store.session_id}/report"

    _mock_generator(monkeypatch, {
        "status": "success", "artifact_registered": True,
        "artifact_id": "artifact-1", "pdf_path": "/r/report.pdf",
        "html_path": None, "generated_at": "2026-01-01T00:00:00Z",
    })
    ok = client.post(url, json={"run_id": report_store.run_id})
    assert ok.status_code == 200
    assert ok.json()["status"] == "success"
    assert ok.json()["formats"] == ["pdf"]

    _mock_generator(monkeypatch, {
        "status": "failed", "error_code": "report_generation_failed",
        "message": "The standard PDF report could not be generated.",
    })
    failed = client.post(url, json={"run_id": report_store.run_id})
    # Generation failure keeps the ReportGenerationResponse body.
    assert failed.status_code == 502
    assert failed.json()["status"] == "failed"
    assert failed.json()["formats"] == []
    assert failed.json()["error_code"] == "report_generation_failed"

    for payload in (
        {"report_mode": "ai"},
        {"run_id": "   "},
        {"run_id": report_store.run_id, "unexpected": True},
    ):
        invalid = client.post(url, json=payload)
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "validation_error"

    blank_key = client.post(
        url, json={"run_id": report_store.run_id},
        headers={"Idempotency-Key": "   "},
    )
    assert blank_key.status_code == 400

    too_many = client.get(
        "/api/artifacts/reports/latest",
        params=[("session_ids", str(uuid.uuid4())) for _ in range(21)],
    )
    assert too_many.status_code == 422
    empty_id = client.get(
        "/api/artifacts/reports/latest", params={"session_ids": ""},
    )
    assert empty_id.status_code == 422
    empty_run = client.get(url, params={"run_id": ""})
    assert empty_run.status_code == 422

    foreign = _report_client(report_store, report_store.other_id)
    assert foreign.post(
        url, json={"run_id": report_store.run_id}
    ).status_code == 404
    assert foreign.get(url).status_code == 404
