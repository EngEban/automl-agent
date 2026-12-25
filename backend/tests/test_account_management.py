"""Focused account service tests using isolated in-memory database state."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException, Request
from fastapi.encoders import jsonable_encoder
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import (
    AIProviderProfile,
    AnalysisRun,
    Artifact,
    RefreshSession,
    Session as DatasetSession,
    User,
    UserAgentProviderAssignment,
)
from app.services import account_service, auth_service
from app.api.deps import get_current_user
from app.api.routes.account import get_profile
from app.schemas.account import AccountProfileRead
from app.services import session_service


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
    owner = User(email="owner@example.com", hashed_password=auth_service.get_password_hash("old-password"), is_active=True)
    other = User(email="other@example.com", hashed_password=auth_service.get_password_hash("other-password"), is_active=True)
    db.add_all([owner, other])
    db.commit()
    db.refresh(owner)
    db.refresh(other)
    try:
        yield db, owner, other
    finally:
        db.close()
        engine.dispose()


def add_refresh_session(db, user_id: str, suffix: str) -> RefreshSession:
    row = RefreshSession(
        user_id=user_id,
        current_jti_hash=(suffix * 64)[:64],
        expires_at=datetime.now(timezone.utc) + timedelta(days=1),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def test_profile_update_requires_password_and_changes_only_email(db_session):
    db, owner, _other = db_session
    response = get_profile(owner)
    assert isinstance(response, AccountProfileRead)
    assert response.email == owner.email

    updated = account_service.update_profile(
        db, owner.id, "New.Owner@Example.com", "old-password"
    )

    # The change is staged until the new address confirms; the current
    # email remains the login/recovery address meanwhile.
    assert updated.email == "owner@example.com"
    assert updated.pending_email == "new.owner@example.com"
    confirmed = account_service.confirm_email_change(
        db, owner.id, "new.owner@example.com"
    )
    assert confirmed.email == "new.owner@example.com"
    assert confirmed.pending_email is None
    assert auth_service.verify_password("old-password", updated.hashed_password)
    with pytest.raises(account_service.AccountServiceError) as error:
        account_service.update_profile(db, owner.id, "next@example.com", "incorrect")
    assert error.value.status_code == 401
    assert db.get(User, owner.id).email == "new.owner@example.com"

    with pytest.raises(account_service.AccountServiceError) as duplicate_error:
        account_service.update_profile(db, owner.id, "other@example.com", "old-password")
    assert duplicate_error.value.status_code == 409


def test_linked_google_email_cannot_be_changed_out_from_under_existing_login(db_session):
    db, owner, _other = db_session
    owner.google_id = "linked-google-id"
    db.commit()

    with pytest.raises(account_service.AccountServiceError) as error:
        account_service.update_profile(db, owner.id, "new-email@example.com", "old-password")
    assert error.value.status_code == 409
    assert db.get(User, owner.id).email == "owner@example.com"


def test_password_change_hashes_new_password_and_preserves_only_current_session(db_session):
    db, owner, _other = db_session
    current = add_refresh_session(db, owner.id, "a")
    other = add_refresh_session(db, owner.id, "b")
    other.refresh_request_hash = "request-hash"
    other.refresh_response_ciphertext = "encrypted-response"
    db.commit()

    with pytest.raises(account_service.AccountServiceError) as wrong_password:
        account_service.change_password(db, owner.id, current.id, "incorrect", "new-password")
    assert wrong_password.value.status_code == 401
    assert db.get(RefreshSession, other.id).revoked_at is None

    account_service.change_password(db, owner.id, current.id, "old-password", "replacement-password")

    refreshed_owner = db.get(User, owner.id)
    assert auth_service.verify_password("replacement-password", refreshed_owner.hashed_password)
    assert not auth_service.verify_password("old-password", refreshed_owner.hashed_password)
    assert db.get(RefreshSession, current.id).revoked_at is None
    revoked = db.get(RefreshSession, other.id)
    assert revoked.revoked_at is not None
    assert revoked.refresh_request_hash is None
    assert revoked.refresh_response_ciphertext is None


def test_session_revocation_is_owner_scoped_and_protects_current_session(db_session):
    db, owner, other_user = db_session
    current = add_refresh_session(db, owner.id, "c")
    owned = add_refresh_session(db, owner.id, "d")
    foreign = add_refresh_session(db, other_user.id, "e")

    assert account_service.list_active_sessions(db, owner.id, current.id)
    assert account_service.revoke_session(db, owner.id, owned.id, current.id) is True
    assert db.get(RefreshSession, owned.id).revoked_at is not None
    assert account_service.revoke_session(db, owner.id, foreign.id, current.id) is False
    with pytest.raises(account_service.AccountServiceError) as error:
        account_service.revoke_session(db, owner.id, current.id, current.id)
    assert error.value.status_code == 409
    assert db.get(RefreshSession, foreign.id).revoked_at is None


def test_revoked_session_is_rejected_by_protected_route_dependency(db_session):
    db, owner, _other = db_session
    session = add_refresh_session(db, owner.id, "g")
    token = auth_service.create_access_token({"sub": owner.id, "type": "access", "sid": session.id})
    headers = [(b"cookie", f"automl_access={token}".encode("ascii"))]
    request = Request({"type": "http", "method": "GET", "headers": headers})
    assert get_current_user(request, db, None).id == owner.id

    account_service.revoke_other_sessions(db, owner.id, "different-current-session")
    with pytest.raises(HTTPException) as error:
        get_current_user(request, db, None)
    assert error.value.status_code == 401


def test_export_is_owner_scoped_and_excludes_paths_and_credentials(db_session):
    db, owner, other_user = db_session
    secret = "sk-test-sensitive-provider-value"
    own_dataset = DatasetSession(
        user_id=owner.id,
        name="My dataset",
        source_type="upload",
        source_path="C:\\private\\secret.csv",
        dataset_meta={"api_key": secret},
    )
    foreign_dataset = DatasetSession(
        user_id=other_user.id,
        name="Foreign dataset",
        source_type="upload",
        source_path="/other/private.csv",
    )
    profile = AIProviderProfile(
        user_id=owner.id,
        display_name="Primary provider",
        provider_id="openai",
        model_identifier="gpt-example",
        credential_ciphertext=secret,
        credential_key_version="v1",
    )
    db.add_all([own_dataset, foreign_dataset, profile])
    db.flush()
    artifact = Artifact(
        session_id=own_dataset.id,
        artifact_type="report",
        file_path="C:\\private\\report.pdf",
        meta={"token": secret},
    )
    db.add(artifact)
    db.flush()
    db.add(UserAgentProviderAssignment(user_id=owner.id, profile_id=profile.id, agent_role="pipeline_agent"))
    db.commit()

    export = account_service.export_user_metadata(db, owner.id)
    encoded = json.dumps(jsonable_encoder(export))

    assert len(export["datasets"]) == 1
    assert export["datasets"][0]["id"] == own_dataset.id
    assert export["ai_provider_profiles"][0]["credential_configured"] is True
    assert export["ai_provider_profiles"][0]["assigned_roles"] == ["pipeline_agent"]
    assert secret not in encoded
    assert "private" not in encoded
    assert "source_path" not in encoded
    assert "dataset_meta" not in encoded
    assert "credential_ciphertext" not in encoded
    assert export["artifacts"][0]["file_available"] is False
    assert "report.pdf" not in encoded


def test_deactivation_requires_confirmation_and_blocks_active_runs(db_session):
    db, owner, _other = db_session
    dataset = DatasetSession(
        user_id=owner.id,
        name="Active dataset",
        source_type="upload",
        source_path="/private/data.csv",
    )
    db.add(dataset)
    db.flush()
    db.add(AnalysisRun(
        session_id=dataset.id,
        requested_by=owner.id,
        status="running",
        config_json={},
    ))
    db.commit()

    with pytest.raises(account_service.AccountServiceError) as confirmation_error:
        account_service.deactivate_account(db, owner.id, "old-password", "wrong")
    assert confirmation_error.value.status_code == 422
    with pytest.raises(account_service.AccountServiceError) as active_error:
        account_service.deactivate_account(db, owner.id, "old-password", "DEACTIVATE")
    assert active_error.value.status_code == 409
    assert db.get(User, owner.id).deactivated_at is None


def test_deactivation_revokes_sessions_and_provider_credentials_without_deleting_data(db_session):
    db, owner, _other = db_session
    refresh = add_refresh_session(db, owner.id, "f")
    dataset = DatasetSession(
        user_id=owner.id,
        name="Retained dataset",
        source_type="upload",
        source_path="/private/retained.csv",
    )
    profile = AIProviderProfile(
        user_id=owner.id,
        display_name="Primary provider",
        provider_id="openai",
        model_identifier="gpt-example",
        credential_ciphertext="encrypted-secret",
        credential_key_version="v1",
    )
    db.add_all([dataset, profile])
    db.flush()
    assignment = UserAgentProviderAssignment(user_id=owner.id, profile_id=profile.id, agent_role="report_agent")
    db.add(assignment)
    db.commit()

    account_service.deactivate_account(db, owner.id, "old-password", "DEACTIVATE")

    db.refresh(owner)
    db.refresh(profile)
    assert owner.is_active is False
    assert owner.deactivated_at is not None
    assert owner.push_subscription is None
    assert db.get(RefreshSession, refresh.id).revoked_at is not None
    assert profile.credential_ciphertext is None
    assert profile.credential_key_version is None
    assert db.get(UserAgentProviderAssignment, assignment.id) is None
    assert db.get(DatasetSession, dataset.id) is not None
    with pytest.raises(account_service.AccountServiceError):
        account_service.lock_active_user(db, owner.id)


def test_google_login_cannot_relink_or_reactivate_deactivated_account(db_session):
    db, owner, _other = db_session
    owner.is_active = False
    owner.deactivated_at = datetime.now(timezone.utc)
    db.commit()

    with pytest.raises(ValueError, match="deactivated"):
        auth_service.get_or_create_google_user(db, {
            "email": owner.email,
            "id": "google-user-id",
            "verified_email": True,
        })
    db.refresh(owner)
    assert owner.google_id is None
    assert owner.is_active is False


def test_dataset_import_cannot_persist_after_account_deactivation(db_session, tmp_path, monkeypatch):
    db, owner, _other = db_session
    owner.is_active = False
    owner.deactivated_at = datetime.now(timezone.utc)
    db.commit()

    class MustNotWriteDataset:
        def to_pickle(self, _path):
            raise AssertionError("dataset persistence must not start")

    monkeypatch.setattr(session_service, "SESSIONS_DIR", tmp_path / "sessions")
    with pytest.raises(account_service.AccountServiceError) as error:
        session_service._finish_create(
            db,
            user_id=owner.id,
            name="late import",
            source_type="upload",
            source_path="/private/upload.csv",
            df=MustNotWriteDataset(),
            target_column=None,
            notes=None,
            original_filename="upload.csv",
            forced_id="12345678-1234-5678-1234-567812345678",
        )
    assert error.value.status_code == 403
    assert not (tmp_path / "sessions").exists()


def test_google_only_account_can_deactivate_without_password(db_session):
    db, owner, _other = db_session
    owner.google_id = "linked-google-id"
    owner.hashed_password = None
    db.commit()

    account_service.deactivate_account(db, owner.id, "", "DEACTIVATE")

    refreshed = db.get(User, owner.id)
    assert refreshed.is_active is False
    assert refreshed.deactivated_at is not None
