"""Fresh-review backend findings M1-M4, L1, L3, L4.

L2 (email-verify GET mutation) and L5 (artifact quota race) are
documented as skipped in the parent report: both need coordinated
changes outside this backend-only pass.
"""
from __future__ import annotations

import io
import ipaddress
import threading
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker

from app.config.settings import settings
from app.core import data_loader
from app.core.ip_safety import is_public_ip
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    AuditLog,
    EmailOutbox,
    RefreshSession,
    Session as UserSession,
    User,
)


@pytest.fixture
def store(tmp_path):
    engine = create_engine(
        f"sqlite+pysqlite:///{tmp_path / 'fresh.db'}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="owner@example.test", hashed_password="x")
        other = User(email="other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.flush()
        session = UserSession(
            user_id=owner.id,
            name="dataset",
            source_type="upload",
            source_path="local.csv",
            target_column="label",
        )
        db.add(session)
        db.commit()
        ids = SimpleNamespace(
            factory=factory, owner_id=owner.id, other_id=other.id,
            session_id=session.id,
        )
    yield ids
    engine.dispose()


# --- M1: shared SSRF predicate -------------------------------------------

@pytest.mark.parametrize("address", [
    "100.64.0.1", "100.127.255.254",          # CGNAT
    "fec0::1", "feff::1",                      # site-local
    "64:ff9b::a9fe:a9fe", "64:ff9b:1::1",      # NAT64 (embedded metadata)
    "::ffff:100.64.0.1", "::ffff:10.0.0.1",    # v4-mapped private/CGNAT
    "169.254.169.254", "168.63.129.16", "fd00:ec2::254",  # metadata
    "10.0.0.1", "172.16.0.1", "192.168.1.1", "127.0.0.1", "::1",
    "fe80::1", "ff02::1", "0.0.0.0", "::", "198.18.0.1",
    "2001:db8::1", "192.0.2.1",
])
def test_m1_blocked_addresses(address):
    parsed = ipaddress.ip_address(address)
    assert is_public_ip(parsed) is False
    assert data_loader._is_blocked_ip(parsed) is True


@pytest.mark.parametrize("address", ["8.8.8.8", "1.1.1.1", "::ffff:8.8.8.8",
                                     "2606:4700:4700::1111"])
def test_m1_public_addresses_allowed(address):
    parsed = ipaddress.ip_address(address)
    assert is_public_ip(parsed) is True
    assert data_loader._is_blocked_ip(parsed) is False


def test_m1_provider_literal_and_dns_destinations():
    from app.services.provider_endpoint_security import (
        _destination_is_allowed,
        validate_endpoint_syntax,
    )
    from app.services.provider_errors import ProviderManagementError

    for url in (
        "https://100.64.0.1/v1",
        "https://[fec0::1]/v1",
        "https://[64:ff9b::a9fe:a9fe]/v1",
        "https://[::ffff:100.64.0.1]/v1",
    ):
        with pytest.raises(ProviderManagementError):
            validate_endpoint_syntax("custom_openai_compatible", url)
    assert validate_endpoint_syntax(
        "custom_openai_compatible", "https://8.8.8.8/v1"
    )
    # DNS answers take the same predicate.
    for address in ("100.64.0.1", "fec0::1", "64:ff9b::808:808"):
        assert _destination_is_allowed(
            ipaddress.ip_address(address), False, "custom_openai_compatible"
        ) is False


# --- M2: CSV column / retained-cells caps during parse --------------------

def test_m2_csv_column_cap_enforced_on_first_chunk(monkeypatch):
    monkeypatch.setattr(settings, "MAX_DATASET_COLUMNS", 3)
    with pytest.raises(data_loader.DataLoadError, match="too many columns"):
        data_loader._read_csv_chunked(io.BytesIO(b"a,b,c,d\n1,2,3,4\n"))


def test_m2_csv_reservoir_bounded_by_retained_cells(monkeypatch):
    monkeypatch.setattr(settings, "MAX_ROWS_SAMPLE", 100)
    monkeypatch.setattr(settings, "MAX_DATASET_CELLS", 20)
    monkeypatch.setattr(settings, "CSV_CHUNK_SIZE", 10)
    rows = "\n".join(f"{i},{i},{i},{i}" for i in range(50))
    frame = data_loader._read_csv_chunked(
        io.BytesIO(f"a,b,c,d\n{rows}\n".encode())
    )
    # 20 cells / 4 columns = 5 retained rows, not 50 (or 100).
    assert len(frame) == 5
    assert frame.shape[0] * frame.shape[1] <= 20
    metadata = frame.attrs["loading_metadata"]
    assert metadata["sampling_limit"] == 5
    assert metadata["sampling_applied"] is True
    assert metadata["original_row_count"] == 50


def test_m2_csv_under_cell_budget_unchanged(monkeypatch):
    monkeypatch.setattr(settings, "MAX_ROWS_SAMPLE", 3)
    frame = data_loader._read_csv_chunked(
        io.BytesIO(b"a,b\n1,2\n3,4\n5,6\n7,8\n")
    )
    assert len(frame) == 3
    assert frame.attrs["loading_metadata"]["sampling_limit"] == 3


# --- M3: Kaggle attempt ledger -------------------------------------------

def test_m3_failed_attempts_count(store, monkeypatch):
    from app.services.session_service import (
        DatasetQuotaExceeded,
        assert_kaggle_shared_quota,
    )

    monkeypatch.setattr(settings, "KAGGLE_SHARED_MAX_PER_USER_PER_DAY", 2)
    with store.factory() as db:
        # No session is ever created: both attempts "fail", yet count.
        assert_kaggle_shared_quota(db, store.owner_id)
        assert_kaggle_shared_quota(db, store.owner_id)
        with pytest.raises(DatasetQuotaExceeded):
            assert_kaggle_shared_quota(db, store.owner_id)
        attempts = db.scalar(select(func.count(AuditLog.id)).where(
            AuditLog.event == "kaggle.shared_attempt"
        ))
        assert attempts == 2


def test_m3_parallel_attempts_cannot_exceed_cap(store, monkeypatch):
    from app.services.session_service import (
        DatasetQuotaExceeded,
        assert_kaggle_shared_quota,
    )

    monkeypatch.setattr(settings, "KAGGLE_SHARED_MAX_PER_USER_PER_DAY", 3)
    outcomes: list[bool] = []

    def attempt():
        with store.factory() as db:
            try:
                assert_kaggle_shared_quota(db, store.owner_id)
                outcomes.append(True)
            except DatasetQuotaExceeded:
                outcomes.append(False)

    threads = [threading.Thread(target=attempt) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count(True) == 3
    assert outcomes.count(False) == 7


def test_m3_legacy_successes_count_without_double_counting(store, monkeypatch):
    from app.services.session_service import (
        DatasetQuotaExceeded,
        assert_kaggle_shared_quota,
    )

    monkeypatch.setattr(settings, "KAGGLE_SHARED_MAX_PER_USER_PER_DAY", 2)
    with store.factory() as db:
        # Pre-ledger successful import still consumes one slot.
        db.add(UserSession(
            user_id=store.owner_id, name="legacy", source_type="kaggle",
            source_path="legacy.csv",
            created_at=datetime.now(timezone.utc) - timedelta(hours=1),
        ))
        db.commit()
        assert_kaggle_shared_quota(db, store.owner_id)
        with pytest.raises(DatasetQuotaExceeded):
            assert_kaggle_shared_quota(db, store.owner_id)

    # A success after its attempt row is not double-counted.
    monkeypatch.setattr(settings, "KAGGLE_SHARED_MAX_PER_USER_PER_DAY", 2)
    with store.factory() as db:
        assert_kaggle_shared_quota(db, store.other_id)
        db.add(UserSession(
            user_id=store.other_id, name="new", source_type="image_kaggle",
            source_path="new.csv",
        ))
        db.commit()
        assert_kaggle_shared_quota(db, store.other_id)
        with pytest.raises(DatasetQuotaExceeded):
            assert_kaggle_shared_quota(db, store.other_id)


# --- M4: run creation locks ----------------------------------------------

def _standard_payload(runs, session_id):
    from app.schemas.execution_configuration import ExecutionOptions

    return runs.StandardRunRequest(
        session_id=session_id,
        options=ExecutionOptions(
            target_column="label",
            task_type="classification",
            model_selection=["DecisionTree"],
            cv_folds=2,
            tuning_enabled=False,
        ),
    )


def _frame():
    return pd.DataFrame({"label": ["yes", "no"] * 30, "value": range(60)})


def test_m4_standard_load_unlocked_and_final_recheck(store, monkeypatch):
    from app.api.routes import runs

    lock_calls: list[str] = []
    load_lock_count: list[int] = []

    def counting_lock(_db, _user_id):
        lock_calls.append("lock")

    def load(_db, _session_id):
        load_lock_count.append(len(lock_calls))
        return _frame()

    monkeypatch.setattr(runs, "lock_active_user", counting_lock)
    monkeypatch.setattr(runs, "load_dataset", load)
    monkeypatch.setattr(
        runs.run_standard_automl_task, "apply_async", lambda **_kw: None
    )
    with store.factory() as db:
        accepted = runs.start_standard_run(
            _standard_payload(runs, store.session_id), db,
            SimpleNamespace(id=store.owner_id), idempotency_key="m4-key",
        )
    assert accepted.run_id
    # Only the short orphan-reconcile phase locked before the load;
    # the final insert phase locked again after it.
    assert load_lock_count == [1]
    assert len(lock_calls) >= 2


def test_m4_dataset_change_during_load_is_409(store, monkeypatch):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_a: None)

    def load_and_mutate(_db, _session_id):
        with store.factory() as other_db:
            row = other_db.get(UserSession, store.session_id)
            row.target_column = "value"
            other_db.commit()
        return _frame()

    monkeypatch.setattr(runs, "load_dataset", load_and_mutate)
    monkeypatch.setattr(
        runs.run_standard_automl_task, "apply_async", lambda **_kw: None
    )
    with store.factory() as db:
        with pytest.raises(HTTPException) as error:
            runs.start_standard_run(
                _standard_payload(runs, store.session_id), db,
                SimpleNamespace(id=store.owner_id), idempotency_key="m4-changed",
            )
    assert error.value.status_code == 409
    assert error.value.detail["code"] == "dataset_changed"
    with store.factory() as db:
        assert db.scalar(select(func.count(AnalysisRun.id))) == 0


def test_m4_active_run_created_during_load_is_caught(store, monkeypatch):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_a: None)

    def load_and_create_active(_db, _session_id):
        with store.factory() as other_db:
            run_id = str(uuid.uuid4())
            other_db.add(AnalysisRun(
                id=run_id, session_id=store.session_id,
                requested_by=store.owner_id, status="running",
                task_id=run_id, config_json={"execution_kind": "standard_automl"},
            ))
            other_db.commit()
        return _frame()

    monkeypatch.setattr(runs, "load_dataset", load_and_create_active)
    with store.factory() as db:
        with pytest.raises(HTTPException) as error:
            runs.start_standard_run(
                _standard_payload(runs, store.session_id), db,
                SimpleNamespace(id=store.owner_id), idempotency_key="m4-active",
            )
    assert error.value.status_code == 409
    with store.factory() as db:
        # Only the concurrently created run exists.
        assert db.scalar(select(func.count(AnalysisRun.id))) == 1


# --- L1: SSE revalidation -------------------------------------------------

def test_l1_bearer_precedence_and_owner_check(store, monkeypatch):
    from app.api.routes import runs
    from app.services.auth_service import create_access_token

    bearer = create_access_token(
        {"sub": store.owner_id, "type": "access", "sid": "sid-bearer"}
    )
    cookie = create_access_token(
        {"sub": store.owner_id, "type": "access", "sid": "sid-cookie"}
    )
    request = SimpleNamespace(
        headers={"authorization": f"Bearer {bearer}"},
        cookies={"automl_access": cookie},
    )
    assert runs._sse_revalidation_session_id(request, store.owner_id) == "sid-bearer"
    # Cookie-only still works; a bearer for another user does not
    # fall back to the cookie session.
    cookie_only = SimpleNamespace(headers={}, cookies={"automl_access": cookie})
    assert runs._sse_revalidation_session_id(cookie_only, store.owner_id) == "sid-cookie"
    assert runs._sse_revalidation_session_id(request, store.other_id) is None

    # sid owner check + fail-closed on missing sid.
    sid = str(uuid.uuid4())
    with store.factory() as db:
        db.add(RefreshSession(
            id=sid, user_id=store.other_id, current_jti_hash="a" * 64,
            expires_at=datetime.now(timezone.utc) + timedelta(days=1),
        ))
        db.commit()
    monkeypatch.setattr(runs, "SessionLocal", store.factory)
    assert runs._session_still_valid(store.owner_id, sid) is False
    assert runs._session_still_valid(store.other_id, sid) is True
    assert runs._session_still_valid(store.owner_id, None) is False


# --- L3: per-recipient email bucket ---------------------------------------

class _FakeRedis:
    def __init__(self):
        self.buckets: dict[str, list[float]] = {}

    def eval(self, _script, _numkeys, key, now, window, limit, _member):
        bucket = [t for t in self.buckets.get(key, []) if t > now - window]
        if len(bucket) >= limit:
            self.buckets[key] = bucket
            return [0, 60]
        bucket.append(now)
        self.buckets[key] = bucket
        return [1, 0]

    def delete(self, *names):
        for name in names:
            self.buckets.pop(name, None)
        return len(names)


def test_l3_recipient_bucket_per_kind_and_normalized(monkeypatch):
    from app.services import rate_limit

    monkeypatch.setattr(rate_limit, "EMAIL_RECIPIENT_LIMIT", 2)
    client = _FakeRedis()
    assert rate_limit.reserve_email_send("verification", "Victim@Example.test", client=client)
    assert rate_limit.reserve_email_send("verification", " victim@example.test ", client=client)
    assert not rate_limit.reserve_email_send("verification", "victim@example.test", client=client)
    # Other kind and other recipient have their own buckets.
    assert rate_limit.reserve_email_send("password_reset", "victim@example.test", client=client)
    assert rate_limit.reserve_email_send("verification", "other@example.test", client=client)
    # Raw email never appears in bucket keys.
    assert all("victim" not in key for key in client.buckets)


def test_l3_resend_and_register_suppression_is_neutral(store, monkeypatch):
    from app.api.routes import auth
    from app.schemas.user import EmailRequest, UserCreate

    monkeypatch.setattr(auth, "_email_send_allowed", lambda *_a: False)
    with store.factory() as db:
        unverified = User(
            email="unverified@example.com", hashed_password="x", is_active=False
        )
        db.add(unverified)
        db.commit()
        response = auth.resend_verification(
            EmailRequest(email="unverified@example.com"), db
        )
        assert "verification email has been sent" in response["message"]
        assert db.scalar(select(func.count(EmailOutbox.id))) == 0

        monkeypatch.setattr(settings, "REGISTRATION_MODE", "open")
        response = auth.register(
            UserCreate(
                email="new@example.com", password="password-123",
                terms_accepted=True,
            ),
            db,
        )
        assert response["email_sent"] is True
        created = db.scalar(select(User).where(User.email == "new@example.com"))
        assert created is not None
        assert db.scalar(select(func.count(EmailOutbox.id))) == 0


# --- L4: inference concurrency ---------------------------------------------

def test_l4_per_user_and_global_slots(monkeypatch):
    from app.services import inference_service as inference

    monkeypatch.setattr(inference, "INFERENCE_PER_USER_LIMIT", 1)
    monkeypatch.setattr(
        inference, "_global_inference_semaphore", threading.BoundedSemaphore(10)
    )
    with inference._inference_slot("user-1", timeout=1):
        with pytest.raises(inference.InferenceBusyError):
            with inference._inference_slot("user-1", timeout=0.05):
                pass
        # A different user is unaffected by user-1's slot.
        with inference._inference_slot("user-2", timeout=1):
            pass
    assert inference._per_user_inference_semaphores == {}

    monkeypatch.setattr(
        inference, "_global_inference_semaphore", threading.BoundedSemaphore(1)
    )
    with inference._inference_slot("user-1", timeout=1):
        with pytest.raises(inference.InferenceBusyError):
            with inference._inference_slot("user-2", timeout=0.05):
                pass
    assert inference._per_user_inference_semaphores == {}


def test_l4_run_inference_busy_before_impl(monkeypatch):
    from app.services import inference_service as inference

    monkeypatch.setattr(
        inference, "_global_inference_semaphore", threading.BoundedSemaphore(1)
    )
    monkeypatch.setattr(inference, "INFERENCE_SLOT_WAIT_SECONDS", 0.05)
    with inference._inference_slot("holder", timeout=1):
        with pytest.raises(inference.InferenceBusyError):
            inference.run_inference(object(), "model-1", [{"a": 1}],
                                    user_id="waiter")
