"""Professionalization wave 1: storage byte quota and later items."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.models import Artifact, Base, Session, User
from app.services import session_service


def _factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


def _user(db, email="wave1@example.test"):
    user = User(email=email, hashed_password="x", is_active=True)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@pytest.fixture()
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(session_service, "SESSIONS_DIR", tmp_path / "sessions")
    return tmp_path


def test_storage_usage_counts_session_tree_upload_and_artifacts_once(storage):
    factory = _factory()
    with factory() as db:
        user = _user(db)
        other = _user(db, "other@example.test")
        session = Session(
            user_id=user.id, name="d", source_type="upload",
            source_path=str(storage / "uploads" / "orig.csv"),
        )
        db.add(session)
        db.commit()
        db.refresh(session)
        sdir = storage / "sessions" / session.id
        sdir.mkdir(parents=True)
        (sdir / "raw.pkl").write_bytes(b"x" * 100)
        (storage / "uploads").mkdir(parents=True)
        (storage / "uploads" / "orig.csv").write_bytes(b"y" * 50)
        # Artifact inside the session tree must not double-count; one
        # elsewhere under storage counts; one outside storage does not.
        (storage / "models").mkdir()
        (storage / "models" / "m.bin").write_bytes(b"z" * 30)
        outside = storage.parent / "outside.bin"
        outside.write_bytes(b"o" * 999)
        db.add_all([
            Artifact(session_id=session.id, artifact_type="model",
                     file_path=str(sdir / "raw.pkl")),
            Artifact(session_id=session.id, artifact_type="model",
                     file_path=str(storage / "models" / "m.bin")),
            Artifact(session_id=session.id, artifact_type="model",
                     file_path=str(outside)),
        ])
        db.commit()
        assert session_service.user_storage_usage_bytes(db, user.id) == 180
        assert session_service.user_storage_usage_bytes(db, other.id) == 0


def test_storage_byte_quota_blocks_import_and_cleans_up(storage, monkeypatch):
    monkeypatch.setattr(settings, "MAX_STORAGE_BYTES_PER_USER", 10)
    factory = _factory()
    csv = b"a,b\n1,2\n3,4\n"
    with factory() as db:
        user = _user(db)
        with pytest.raises(session_service.DatasetQuotaExceeded) as exc:
            session_service.create_session_from_upload(
                db, user_id=user.id, name="too-big", content=csv,
                original_filename="data.csv",
            )
        assert "Storage quota reached" in str(exc.value)
        # No session row, no leftover upload or session directory.
        assert db.query(Session).count() == 0
        assert not list((storage / "uploads").glob("*.csv"))
        assert not list((storage / "sessions").glob("*"))


def test_storage_byte_quota_allows_import_under_limit(storage, monkeypatch):
    monkeypatch.setattr(settings, "MAX_STORAGE_BYTES_PER_USER", 10 * 1024 * 1024)
    factory = _factory()
    with factory() as db:
        user = _user(db)
        obj = session_service.create_session_from_upload(
            db, user_id=user.id, name="ok", content=b"a,b\n1,2\n",
            original_filename="data.csv",
        )
        assert obj.id
        assert session_service.user_storage_usage_bytes(db, user.id) > 0


# --- Item 2: observability -------------------------------------------------

def test_metrics_render_counts_and_latency_without_raw_paths():
    from app.services import metrics

    metrics.reset_metrics()
    metrics.record_request("GET", "/api/sessions/{session_id}", 200, 0.02)
    metrics.record_request("GET", "/api/sessions/{session_id}", 500, 1.5)
    text = metrics.render_prometheus()
    assert 'http_requests_total{method="GET",route="/api/sessions/{session_id}",status="200"} 1' in text
    assert 'status="500"} 1' in text
    assert 'http_request_duration_seconds_count{route="/api/sessions/{session_id}"} 2' in text
    assert "melyron_uptime_seconds" in text
    metrics.reset_metrics()


def test_metrics_endpoint_local_ok_remote_hidden(monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module
    from app.services import metrics

    metrics.reset_metrics()
    client = TestClient(main_module.app)
    assert client.get("/health").status_code == 200
    local = client.get("/metrics")
    assert local.status_code == 200
    assert "http_requests_total" in local.text
    assert 'route="/health"' in local.text

    monkeypatch.setattr(main_module, "is_remote_deployment", lambda config: True)
    monkeypatch.setattr(settings, "ENABLE_METRICS", False)
    assert client.get("/metrics").status_code == 404
    monkeypatch.setattr(settings, "ENABLE_METRICS", True)
    assert client.get("/metrics").status_code == 200
    metrics.reset_metrics()


# --- Item 3: backup/restore drill -------------------------------------------

def _load_drill():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "backup_restore_drill.py"
    spec = importlib.util.spec_from_file_location("backup_restore_drill", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_backup_restore_drill_roundtrip_and_tamper_detection(tmp_path):
    drill = _load_drill()
    result = drill.drill()
    assert result == {
        "status": "ok",
        "table_counts": {"sessions": 1, "users": 2},
        "files_verified": 3,
    }
    # Tampering with a backed-up file must fail verification, and
    # restoring over an existing database must be refused.
    import sqlite3

    db = tmp_path / "app.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (id INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "a.bin").write_bytes(b"abc")
    backup_dir = tmp_path / "backup"
    drill.backup(db, storage, backup_dir)
    (backup_dir / "storage" / "a.bin").write_bytes(b"tampered")
    with pytest.raises(SystemExit):
        drill.verify(backup_dir)
    with pytest.raises(SystemExit):
        drill.restore(backup_dir, db, tmp_path / "restored-storage")


# --- Item 4: local load/failure simulation ----------------------------------

def test_load_simulation_bounds_and_failure_route():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "load_simulation.py"
    spec = importlib.util.spec_from_file_location("load_simulation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_load(requests=30, concurrency=5)
    assert result["requests"] == 30
    assert result["status_by_path"]["/health"] == {"200": 10}
    assert result["status_by_path"]["/definitely-not-a-route"] == {"404": 10}
    assert result["latency_ms"]["p95"] >= result["latency_ms"]["p50"]
    with pytest.raises(SystemExit):
        module.run_load(requests=module.MAX_REQUESTS + 1)


# --- Item 5: per-class metrics + confusion drill-down ------------------------

def test_per_class_evaluation_values_and_never_predicted_class():
    from app.core.trainer import _per_class_evaluation

    result = _per_class_evaluation(
        ["a", "a", "b", "b", "c", "c"],
        ["a", "b", "b", "b", "a", "a"],
    )
    assert result["confusion_matrix"] == {
        "labels": ["a", "b", "c"],
        "matrix": [[1, 1, 0], [0, 2, 0], [2, 0, 0]],
    }
    by_label = {row["label"]: row for row in result["per_class"]}
    assert by_label["b"]["precision"] == pytest.approx(2 / 3)
    assert by_label["b"]["recall"] == pytest.approx(1.0)
    assert by_label["c"]["recall"] == 0.0  # never predicted, still reported
    assert by_label["c"]["support"] == 2
    assert _per_class_evaluation(list(range(101)), list(range(101))) is None
