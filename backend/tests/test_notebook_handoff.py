"""Direct Colab/Kaggle notebook handoff with mocked provider APIs."""
from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_current_user
from app.api.errors import install_error_handlers
from app.api.routes import notebook_handoff as handoff_routes
from app.config.settings import settings
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    NotebookHandoffRecord,
    NotebookOAuthState,
    NotebookProviderConnection,
    Session as DatasetSession,
    User,
)
from app.db.session import get_db
from app.services import notebook_export
from app.services import notebook_handoff as handoff

GOOGLE_REFRESH = "1//fake-google-refresh-token"
GOOGLE_ACCESS = "ya29.fake-google-access-token"
KAGGLE_TOKEN = "kaggle-secret-token-value"
DRIVE_FILE_ID = "drive-file-123"


class FakeProviders:
    """MockTransport handler standing in for Google and Kaggle APIs."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.token_forms: list[dict] = []
        self.drive_creates = 0
        self.drive_patches = 0
        self.drive_patch_status = 200
        self.drive_create_status = 200
        self.kaggle_pushes: list[dict] = []
        self.kaggle_push_status = 200
        self.rotate_refresh = False
        self.revoked = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url.startswith("https://oauth2.googleapis.com/token"):
            form = {
                key: values[0]
                for key, values in parse_qs(request.content.decode()).items()
            }
            self.token_forms.append(form)
            if form.get("grant_type") == "authorization_code":
                if form.get("code") != "good-code":
                    return httpx.Response(400, json={"error": "invalid_grant"})
                return httpx.Response(200, json={
                    "access_token": GOOGLE_ACCESS,
                    "refresh_token": GOOGLE_REFRESH,
                    "scope": handoff.DRIVE_FILE_SCOPE,
                    "token_type": "Bearer",
                })
            if form.get("grant_type") == "refresh_token":
                if form.get("refresh_token") not in (
                    GOOGLE_REFRESH, "1//rotated-refresh-token",
                ):
                    return httpx.Response(400, json={"error": "invalid_grant"})
                payload = {"access_token": GOOGLE_ACCESS, "token_type": "Bearer"}
                if self.rotate_refresh:
                    payload["refresh_token"] = "1//rotated-refresh-token"
                return httpx.Response(200, json=payload)
            return httpx.Response(400, json={"error": "unsupported_grant_type"})
        if url.startswith("https://oauth2.googleapis.com/revoke"):
            self.revoked = True
            return httpx.Response(200, json={})
        if url.startswith("https://www.googleapis.com/drive/v3/about"):
            assert request.headers["authorization"] == f"Bearer {GOOGLE_ACCESS}"
            return httpx.Response(200, json={
                "user": {"displayName": "Hint User",
                         "emailAddress": "hint@example.com"},
            })
        if url.startswith("https://www.googleapis.com/drive/v3/files/"):
            if self.drive_patch_status == 404:
                return httpx.Response(404, json={})
            return httpx.Response(200, json={
                "modifiedTime": "2020-01-01T00:00:00.000Z"})
        if url.startswith("https://www.googleapis.com/upload/drive/v3/files"):
            assert request.headers["authorization"] == f"Bearer {GOOGLE_ACCESS}"
            if request.method == "POST":
                self.drive_creates += 1
                if self.drive_create_status != 200:
                    return httpx.Response(self.drive_create_status, json={})
                return httpx.Response(200, json={"id": DRIVE_FILE_ID})
            self.drive_patches += 1
            if self.drive_patch_status != 200:
                return httpx.Response(self.drive_patch_status, json={})
            return httpx.Response(200, json={"id": DRIVE_FILE_ID})
        if url.startswith("https://www.kaggle.com/api/v1/competitions/list"):
            expected = "Basic " + base64.b64encode(
                f"kaggleuser:{KAGGLE_TOKEN}".encode()
            ).decode()
            if request.headers.get("authorization") != expected:
                return httpx.Response(401, json={"message": "Unauthorized"})
            return httpx.Response(200, json=[])
        if url.startswith("https://www.kaggle.com/api/v1/kernels/push"):
            if self.kaggle_push_status != 200:
                return httpx.Response(self.kaggle_push_status, json={})
            payload = json.loads(request.content)
            self.kaggle_pushes.append(payload)
            return httpx.Response(200, json={
                "ref": payload["slug"],
                "url": f"https://www.kaggle.com/code/{payload['slug']}",
            })
        raise AssertionError(f"unexpected provider request: {request.method} {url}")


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    db = factory()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


@pytest.fixture
def fake(monkeypatch):
    providers = FakeProviders()
    monkeypatch.setattr(
        handoff,
        "_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(providers.handler)),
    )
    return providers


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setattr(
        settings, "NOTEBOOK_HANDOFF_ENCRYPTION_KEY",
        Fernet.generate_key().decode(),
    )
    monkeypatch.setattr(settings, "PROVIDER_CREDENTIAL_ENCRYPTION_KEY", None)
    monkeypatch.setattr(settings, "GOOGLE_DRIVE_CLIENT_ID", "drive-client-id")
    monkeypatch.setattr(settings, "GOOGLE_DRIVE_CLIENT_SECRET", "drive-secret")
    monkeypatch.setattr(settings, "GOOGLE_DRIVE_REDIRECT_URI", "")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", "")
    monkeypatch.setattr(settings, "APP_BASE_URL", "http://localhost:8100")
    monkeypatch.setattr(settings, "FRONTEND_URL", "http://localhost:3000")


@pytest.fixture
def unconfigured(monkeypatch):
    monkeypatch.setattr(settings, "NOTEBOOK_HANDOFF_ENCRYPTION_KEY", None)
    monkeypatch.setattr(settings, "PROVIDER_CREDENTIAL_ENCRYPTION_KEY", None)
    monkeypatch.setattr(settings, "GOOGLE_DRIVE_CLIENT_ID", "")
    monkeypatch.setattr(settings, "GOOGLE_DRIVE_CLIENT_SECRET", "")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", "")


def _make_user(db, email):
    user = User(email=email)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _make_run(db, user, *, status="succeeded", config=None):
    session = DatasetSession(
        user_id=user.id,
        name="Data",
        source_type="upload",
        source_path="/x/data.csv",
        dataset_meta={"original_filename": "data.csv"},
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    run = AnalysisRun(
        session_id=session.id,
        requested_by=user.id,
        status=status,
        config_json=config if config is not None else {
            "execution_configuration": {
                "operation_kind": "targetless",
                "task_type": "clustering",
                "estimator_id": "clustering.kmeans",
                "estimator_parameters": {"n_clusters": 3},
                "feature_columns": ["a", "b"],
                "preprocessing": {"scaling": "standard"},
            }
        },
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return session, run


@pytest.fixture
def client(db_session):
    user = _make_user(db_session, "owner@example.com")
    holder = {"user": user}
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(handoff_routes.router, prefix="/api/notebook-handoff")

    def override_db():
        yield db_session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: holder["user"]
    test_client = TestClient(app, raise_server_exceptions=False,
                             follow_redirects=False)
    test_client.holder = holder
    test_client.user = user
    return test_client


def _connect_google(client):
    response = client.post("/api/notebook-handoff/google/connect")
    assert response.status_code == 200
    query = parse_qs(urlsplit(response.json()["authorization_url"]).query)
    callback = client.get(
        "/api/notebook-handoff/google/callback",
        params={"code": "good-code", "state": query["state"][0]},
    )
    assert callback.status_code == 302
    assert "notebook_handoff=google_connected" in callback.headers["location"]
    return query


def _connect_kaggle(client):
    response = client.post(
        "/api/notebook-handoff/kaggle",
        json={"username": "kaggleuser", "token": KAGGLE_TOKEN},
    )
    assert response.status_code == 200
    return response


def _open_url(session, run, provider):
    return (
        f"/api/notebook-handoff/sessions/{session.id}"
        f"/runs/{run.id}/open/{provider}"
    )


# ---------------------------------------------------------------------------
# Status / configuration
# ---------------------------------------------------------------------------

def test_status_unconfigured_disables_safely(client, unconfigured):
    response = client.get("/api/notebook-handoff/status")
    assert response.status_code == 200
    assert response.json() == {
        "google_drive": {
            "configured": False, "connected": False, "account_hint": None,
        },
        "kaggle": {"configured": False, "connected": False, "username": None},
    }
    connect = client.post("/api/notebook-handoff/google/connect")
    assert connect.status_code == 503
    assert connect.json()["detail"]["code"] == "not_configured"


def test_status_configured_not_connected(client, configured):
    body = client.get("/api/notebook-handoff/status").json()
    assert body["google_drive"] == {
        "configured": True, "connected": False, "account_hint": None,
    }
    assert body["kaggle"] == {
        "configured": True, "connected": False, "username": None,
    }


def test_encryption_and_google_client_fallbacks(client, monkeypatch):
    monkeypatch.setattr(settings, "NOTEBOOK_HANDOFF_ENCRYPTION_KEY", None)
    monkeypatch.setattr(
        settings, "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
        Fernet.generate_key().decode(),
    )
    monkeypatch.setattr(settings, "GOOGLE_DRIVE_CLIENT_ID", "")
    monkeypatch.setattr(settings, "GOOGLE_DRIVE_CLIENT_SECRET", "")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "fallback-client-id")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", "fallback-secret")
    monkeypatch.setattr(settings, "GOOGLE_DRIVE_REDIRECT_URI", "")
    monkeypatch.setattr(settings, "APP_BASE_URL", "https://api.example.com/")
    body = client.get("/api/notebook-handoff/status").json()
    assert body["google_drive"]["configured"] is True
    assert body["kaggle"]["configured"] is True
    url = client.post("/api/notebook-handoff/google/connect").json()[
        "authorization_url"
    ]
    query = parse_qs(urlsplit(url).query)
    assert query["client_id"] == ["fallback-client-id"]
    assert query["redirect_uri"] == [
        "https://api.example.com/api/notebook-handoff/google/callback"
    ]


# ---------------------------------------------------------------------------
# Google connect / callback / disconnect
# ---------------------------------------------------------------------------

def test_google_connect_url_scope_and_pkce(client, configured, fake):
    response = client.post("/api/notebook-handoff/google/connect")
    assert response.status_code == 200
    url = response.json()["authorization_url"]
    assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    query = parse_qs(urlsplit(url).query)
    assert query["scope"] == [handoff.DRIVE_FILE_SCOPE]
    assert query["access_type"] == ["offline"]
    assert query["prompt"] == ["consent"]
    assert query["response_type"] == ["code"]
    assert query["code_challenge_method"] == ["S256"]
    assert query["redirect_uri"] == [
        "http://localhost:8100/api/notebook-handoff/google/callback"
    ]
    assert "drive-secret" not in url


def test_google_callback_success_replay_and_encryption(
    client, db_session, configured, fake
):
    query = _connect_google(client)
    status = client.get("/api/notebook-handoff/status").json()
    assert status["google_drive"] == {
        "configured": True,
        "connected": True,
        "account_hint": "h***@example.com",
    }
    assert GOOGLE_REFRESH not in json.dumps(status)

    row = db_session.scalars(select(NotebookProviderConnection)).one()
    assert GOOGLE_REFRESH not in row.secret_ciphertext
    assert row.secret_ciphertext.startswith("enc:v1:")
    assert row.scopes == handoff.DRIVE_FILE_SCOPE

    # The exchanged PKCE verifier matches the S256 challenge we sent.
    verifier = fake.token_forms[0]["code_verifier"]
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .rstrip(b"=")
        .decode()
    )
    assert challenge == query["code_challenge"][0]

    # State replay is rejected and does not create a second connection.
    replay = client.get(
        "/api/notebook-handoff/google/callback",
        params={"code": "good-code", "state": query["state"][0]},
    )
    assert replay.status_code == 302
    assert "notebook_handoff=google_error" in replay.headers["location"]
    rows = db_session.scalars(select(NotebookProviderConnection)).all()
    assert len(rows) == 1


def test_google_callback_bad_state_error_and_expiry(
    client, db_session, configured, fake
):
    bad = client.get(
        "/api/notebook-handoff/google/callback",
        params={"code": "good-code", "state": "not-a-real-state"},
    )
    assert "notebook_handoff=google_error" in bad.headers["location"]

    denied = client.get(
        "/api/notebook-handoff/google/callback",
        params={"error": "access_denied", "state": "whatever"},
    )
    assert "notebook_handoff=google_error" in denied.headers["location"]

    response = client.post("/api/notebook-handoff/google/connect")
    state = parse_qs(urlsplit(response.json()["authorization_url"]).query)[
        "state"
    ][0]
    row = db_session.scalars(select(NotebookOAuthState)).one()
    row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    db_session.commit()
    expired = client.get(
        "/api/notebook-handoff/google/callback",
        params={"code": "good-code", "state": state},
    )
    assert "notebook_handoff=google_error" in expired.headers["location"]
    assert client.get("/api/notebook-handoff/status").json()[
        "google_drive"
    ]["connected"] is False


def test_google_disconnect_revokes_and_deletes(
    client, db_session, configured, fake
):
    _connect_google(client)
    response = client.delete("/api/notebook-handoff/google")
    # BE-44: revocation outcome is surfaced, not hidden behind 204.
    assert response.status_code == 200
    assert response.json()["revoked"] is True
    assert response.json()["revocation_unconfirmed"] is False
    assert fake.revoked is True
    assert client.get("/api/notebook-handoff/status").json()[
        "google_drive"
    ]["connected"] is False
    assert db_session.scalars(select(NotebookProviderConnection)).all() == []
    # Idempotent: disconnecting again still succeeds.
    assert client.delete("/api/notebook-handoff/google").status_code == 200


# ---------------------------------------------------------------------------
# Kaggle connect / disconnect
# ---------------------------------------------------------------------------

def test_kaggle_connect_valid_encrypted_and_no_token_echo(
    client, db_session, configured, fake
):
    response = _connect_kaggle(client)
    assert response.json() == {
        "configured": True, "connected": True, "username": "kaggleuser",
    }
    assert KAGGLE_TOKEN not in response.text
    row = db_session.scalars(select(NotebookProviderConnection)).one()
    assert KAGGLE_TOKEN not in row.secret_ciphertext
    assert row.account_hint == "kaggleuser"

    kaggle_disconnect = client.delete("/api/notebook-handoff/kaggle")
    assert kaggle_disconnect.status_code == 200
    # Kaggle tokens cannot be revoked via API (BE-44).
    assert kaggle_disconnect.json()["revocation_unconfirmed"] is True
    assert client.get("/api/notebook-handoff/status").json()["kaggle"] == {
        "configured": True, "connected": False, "username": None,
    }
    assert client.delete("/api/notebook-handoff/kaggle").status_code == 200


def test_kaggle_connect_invalid_token(client, db_session, configured, fake):
    response = client.post(
        "/api/notebook-handoff/kaggle",
        json={"username": "kaggleuser", "token": "wrong-token"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_kaggle_token"
    assert "wrong-token" not in response.text
    assert db_session.scalars(select(NotebookProviderConnection)).all() == []


# ---------------------------------------------------------------------------
# Opening notebooks
# ---------------------------------------------------------------------------

def test_open_colab_success_and_idempotent_reuse(
    client, db_session, configured, fake
):
    session, run = _make_run(db_session, client.user)
    _connect_google(client)

    first = client.post(_open_url(session, run, "colab"))
    assert first.status_code == 200
    body = first.json()
    assert body["url"] == f"https://colab.research.google.com/drive/{DRIVE_FILE_ID}"
    assert body["provider"] == "colab" and body["reused"] is False
    assert body["copied_due_to_user_edits"] is False
    assert GOOGLE_REFRESH not in first.text
    assert GOOGLE_ACCESS not in first.text
    assert fake.drive_creates == 1
    create_request = [
        r for r in fake.requests if r.method == "POST" and "upload" in str(r.url)
    ][0]
    assert b"application/vnd.google.colaboratory" in create_request.content
    assert b'"nbformat"' in create_request.content

    second = client.post(_open_url(session, run, "colab"))
    assert second.status_code == 200
    assert second.json()["reused"] is True
    assert second.json()["url"] == first.json()["url"]
    # Updated in place: no duplicate Drive file, one handoff record.
    assert fake.drive_creates == 1
    assert fake.drive_patches == 1
    records = db_session.scalars(select(NotebookHandoffRecord)).all()
    assert len(records) == 1
    assert records[0].external_id == DRIVE_FILE_ID


def test_open_colab_recreates_when_drive_file_deleted(
    client, db_session, configured, fake
):
    session, run = _make_run(db_session, client.user)
    _connect_google(client)
    assert client.post(_open_url(session, run, "colab")).status_code == 200
    fake.drive_patch_status = 404
    again = client.post(_open_url(session, run, "colab"))
    assert again.status_code == 200
    assert again.json()["reused"] is False
    assert fake.drive_creates == 2


def test_open_kaggle_success_and_copy_slug_on_reopen(
    client, db_session, configured, fake
):
    session, run = _make_run(db_session, client.user)
    _connect_kaggle(client)

    first = client.post(_open_url(session, run, "kaggle"))
    assert first.status_code == 200
    import hashlib as _hl
    slug = f"kaggleuser/melyron-{_hl.sha256(str(run.id).encode()).hexdigest()[:16]}"
    body = first.json()
    assert body["url"] == f"https://www.kaggle.com/code/{slug}"
    assert body["provider"] == "kaggle" and body["reused"] is False
    assert body["internet_enabled"] is True
    assert KAGGLE_TOKEN not in first.text

    # M11: re-open pushes a fresh copy slug instead of overwriting
    # possible user edits in the previous kernel.
    second = client.post(_open_url(session, run, "kaggle"))
    assert second.json()["reused"] is False
    assert second.json()["copied_due_to_user_edits"] is True
    assert "warning" in second.json()
    assert second.json()["url"] != first.json()["url"]

    assert len(fake.kaggle_pushes) == 2
    assert fake.kaggle_pushes[0]["slug"] == slug
    assert fake.kaggle_pushes[1]["slug"].startswith(slug + "-")
    for payload in fake.kaggle_pushes:
        assert payload["isPrivate"] is True
        assert payload["enableInternet"] is True
        assert payload["enableGpu"] is False
        assert payload["kernelType"] == "notebook"
        assert payload["datasetDataSources"] == []
        assert json.loads(payload["text"])["nbformat"] == 4
        assert KAGGLE_TOKEN not in payload["text"]
    records = db_session.scalars(select(NotebookHandoffRecord)).all()
    assert len(records) == 1
    assert records[0].external_id == fake.kaggle_pushes[1]["slug"]


def test_open_not_connected(client, db_session, configured, fake):
    session, run = _make_run(db_session, client.user)
    for provider in ("colab", "kaggle"):
        response = client.post(_open_url(session, run, provider))
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "not_connected"


def test_open_not_configured(client, db_session, unconfigured, fake):
    session, run = _make_run(db_session, client.user)
    for provider in ("colab", "kaggle"):
        response = client.post(_open_url(session, run, provider))
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "not_configured"


def test_open_expired_provider_tokens(client, db_session, configured, fake):
    session, run = _make_run(db_session, client.user)
    handoff._upsert_connection(
        db_session, str(client.user.id), handoff.GOOGLE_PROVIDER,
        secret="revoked-refresh-token", account_hint=None, scopes=None,
    )
    response = client.post(_open_url(session, run, "colab"))
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "provider_auth_expired"

    _connect_kaggle(client)
    fake.kaggle_push_status = 401
    response = client.post(_open_url(session, run, "kaggle"))
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "provider_auth_expired"


def test_open_provider_unavailable(client, db_session, configured, fake):
    session, run = _make_run(db_session, client.user)
    _connect_kaggle(client)
    fake.kaggle_push_status = 500
    response = client.post(_open_url(session, run, "kaggle"))
    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "provider_unavailable"


def test_open_ownership_and_unfinished_run(
    client, db_session, configured, fake
):
    session, run = _make_run(db_session, client.user)
    _connect_kaggle(client)
    intruder = _make_user(db_session, "intruder@example.com")
    client.holder["user"] = intruder
    response = client.post(_open_url(session, run, "kaggle"))
    assert response.status_code == 404
    assert fake.kaggle_pushes == []

    client.holder["user"] = client.user
    running_session, running_run = _make_run(
        db_session, client.user, status="running"
    )
    response = client.post(_open_url(running_session, running_run, "kaggle"))
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "run_not_completed"


def test_open_missing_reproducibility_metadata(
    client, db_session, configured, fake, monkeypatch
):
    session, run = _make_run(db_session, client.user, config={})
    monkeypatch.setattr(
        notebook_export, "load_report_training_state", lambda _s, _r: None
    )
    _connect_kaggle(client)
    response = client.post(_open_url(session, run, "kaggle"))
    assert response.status_code == 422
    assert (
        response.json()["detail"]["code"] == "missing_reproducibility_metadata"
    )
    assert fake.kaggle_pushes == []


def test_google_refresh_token_rotation_is_stored(
    client, db_session, configured, fake
):
    session, run = _make_run(db_session, client.user)
    _connect_google(client)
    fake.rotate_refresh = True
    assert client.post(_open_url(session, run, "colab")).status_code == 200
    row = db_session.scalars(select(NotebookProviderConnection)).one()
    assert "1//rotated-refresh-token" not in row.secret_ciphertext
    assert (
        handoff._decrypt_secret(row.secret_ciphertext, row.secret_key_version, context=f"{row.user_id}:{handoff.GOOGLE_PROVIDER}")
        == "1//rotated-refresh-token"
    )


def test_google_callback_returns_to_results_and_rejects_open_redirect(
    client, configured, fake
):
    response = client.post(
        "/api/notebook-handoff/google/connect",
        json={"return_to": "/results?session_id=s1&run_id=r1"},
    )
    state = parse_qs(urlsplit(response.json()["authorization_url"]).query)["state"][0]
    callback = client.get(
        "/api/notebook-handoff/google/callback",
        params={"code": "good-code", "state": state},
        follow_redirects=False,
    )
    assert callback.headers["location"] == (
        "http://localhost:3000/results?session_id=s1&run_id=r1"
        "&notebook_handoff=google_connected"
    )

    evil = client.post(
        "/api/notebook-handoff/google/connect",
        json={"return_to": "//evil.example/phish"},
    )
    evil_state = parse_qs(urlsplit(evil.json()["authorization_url"]).query)["state"][0]
    callback = client.get(
        "/api/notebook-handoff/google/callback",
        params={"code": "good-code", "state": evil_state},
        follow_redirects=False,
    )
    assert "evil.example" not in callback.headers["location"]
    assert callback.headers["location"].startswith("http://localhost:3000")


def test_google_callback_requires_connecting_browser_cookie(
    client, configured, fake
):
    """CR3-02: a callback in a different browser must not link accounts."""
    connect = client.post("/api/notebook-handoff/google/connect")
    assert connect.status_code == 200
    assert "automl_notebook_oauth=" in connect.headers["set-cookie"]
    state = parse_qs(urlsplit(connect.json()["authorization_url"]).query)[
        "state"
    ][0]
    binding = client.cookies.get("automl_notebook_oauth")
    assert binding

    # Victim browser: no binding cookie -> rejected, state not consumed.
    client.cookies.clear()
    foreign = client.get(
        "/api/notebook-handoff/google/callback",
        params={"code": "good-code", "state": state},
    )
    assert "notebook_handoff=google_error" in foreign.headers["location"]
    assert client.get("/api/notebook-handoff/status").json()[
        "google_drive"
    ]["connected"] is False

    # The connecting browser can still complete exactly once.
    client.cookies.set(
        "automl_notebook_oauth", binding,
        path="/api/notebook-handoff/google/callback",
    )
    own = client.get(
        "/api/notebook-handoff/google/callback",
        params={"code": "good-code", "state": state},
    )
    assert "notebook_handoff=google_connected" in own.headers["location"]
