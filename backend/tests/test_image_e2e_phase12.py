"""Phase 12: full synthetic image-classification E2E over the real HTTP APIs.

ZIP upload -> summary/preview -> CPU training (Celery eager, real task) ->
evaluation -> registry -> playground single/batch -> report -> notebook
export, all through the mounted FastAPI application with only the database
session and the authenticated user substituted.
"""
from __future__ import annotations

import io
import json
import zipfile
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_current_user
from app.config.settings import settings
from app.db.base import Base
from app.db.models import User
from app.db.session import get_db
from app.main import app
from app.tasks import image_tasks
from app.worker.worker import celery_app

pytest.importorskip("torch", reason="torch CPU wheel not installed")

CLASSES = {"cats": (215, 60, 50), "dogs": (50, 90, 215)}
PER_CLASS = 12


def _png(color, seed: int, size: int = 48) -> bytes:
    image = Image.new("RGB", (size, size), color)
    pixels = image.load()
    for offset in range(6):
        pixels[(seed * 7 + offset) % size, (seed * 11 + offset) % size] = (
            (color[0] + seed * 13) % 256,
            (color[1] + seed * 7) % 256,
            (color[2] + seed * 3) % 256,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _dataset_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for class_name, color in CLASSES.items():
            for index in range(PER_CLASS):
                archive.writestr(
                    f"{class_name}/img_{index:02d}.png",
                    _png(color, index + (0 if class_name == "cats" else 100)),
                )
    return buffer.getvalue()


class _FakeLease:
    """Redis lease store is unavailable locally (same approach as Phase 4)."""

    def __init__(self, *_args, **_kwargs):
        self.closed = False

    def acquire(self):
        return True

    def start_heartbeat(self):
        return None

    def renew_once(self):
        return True

    def close(self):
        self.closed = True


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    storage = tmp_path / "storage"
    # Mirror production layout: every artifact root lives under STORAGE_DIR.
    for name, sub in (
        ("STORAGE_DIR", ""),
        ("UPLOAD_DIR", "uploads"),
        ("MODEL_DIR", "models"),
        ("REPORT_DIR", "reports"),
        ("FIGURE_DIR", "figures"),
    ):
        monkeypatch.setattr(settings, name, storage / sub)
    monkeypatch.setattr(image_tasks, "SessionLocal", factory)
    monkeypatch.setattr(image_tasks, "RunExecutionLease", _FakeLease)
    monkeypatch.setattr(
        image_tasks, "is_cancellation_requested", lambda _run_id: False
    )
    monkeypatch.setitem(celery_app.conf, "task_always_eager", True)
    monkeypatch.setitem(celery_app.conf, "task_eager_propagates", False)
    with factory() as db:
        owner = User(email="e2e@example.test", hashed_password="x")
        db.add(owner)
        db.commit()
        owner_id = owner.id

    def override_db():
        with factory() as db:
            yield db

    def override_user():
        with factory() as db:
            return db.get(User, owner_id)

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user
    try:
        yield SimpleNamespace(
            http=TestClient(app, raise_server_exceptions=False),
            factory=factory,
            owner_id=owner_id,
            storage=storage,
        )
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_current_user, None)


def test_image_classification_full_lifecycle_e2e(client):
    http = client.http

    # 1. ZIP upload -> image session.
    upload = http.post(
        "/api/sessions/image-upload",
        data={"name": "tiny-pets"},
        files={"file": ("pets.zip", _dataset_zip(), "application/zip")},
    )
    assert upload.status_code == 201, upload.text
    session = upload.json()
    assert session["modality"] == "image"
    session_id = session["id"]

    # 2. Summary + preview through the API.
    summary = http.get(f"/api/sessions/{session_id}/image-summary")
    assert summary.status_code == 200, summary.text
    meta = summary.json()
    assert [c["name"] for c in meta["classes"]] == ["cats", "dogs"]
    assert meta["total_images"] == 2 * PER_CLASS
    assert all(c["count"] == PER_CLASS for c in meta["classes"])
    assert len(meta["dataset_fingerprint"]) == 64
    assert meta["preview"], "preview items expected"
    preview = http.get(
        f"/api/sessions/{session_id}/image-preview",
        params={"relative_path": meta["preview"][0]["relative_path"]},
    )
    assert preview.status_code == 200, preview.text
    assert preview.headers["x-content-type-options"] == "nosniff"
    # Preview is re-encoded JPEG (EXIF stripped), never the original (CR3-13).
    assert preview.content[:3] == b"\xff\xd8\xff"
    escape = http.get(
        f"/api/sessions/{session_id}/image-preview",
        params={"relative_path": "../image_manifest.json"},
    )
    assert escape.status_code == 404

    # 3. Training on CPU via the real Celery task (eager).
    started = http.post(
        "/api/runs/image",
        json={
            "session_id": session_id,
            "config": {
                "architecture": "mobilenet_v3_small",
                "epochs": 2,
                "batch_size": 8,
                "device": "cpu",
                "preprocessing": {"image_size": 32},
            },
        },
    )
    assert started.status_code == 202, started.text
    run_id = started.json()["run_id"]

    run = http.get(f"/api/runs/{run_id}")
    assert run.status_code == 200, run.text
    assert run.json()["status"] in {"succeeded", "partially_completed"}, run.text

    events = http.get(f"/api/runs/{run_id}/events/history")
    assert events.status_code == 200, events.text
    event_types = [e["event_type"] for e in events.json()["items"]]
    assert "image.training_started" in event_types, event_types
    assert "image.evaluation" in event_types, event_types
    epoch_events = [
        e for e in events.json()["items"] if e["event_type"] == "image.epoch"
    ]
    assert len(epoch_events) == 2
    for epoch_event in epoch_events:
        history = epoch_event["payload"]["history"]
        assert isinstance(history["train_loss"], (int, float))
        assert "resources" not in epoch_event["payload"]

    # 4. Registry: list (modality/task filters), detail with evaluation, download.
    listing = http.get(
        "/api/models",
        params={"modality": "image", "task_type": "image_classification"},
    )
    assert listing.status_code == 200, listing.text
    items = listing.json()["items"]
    assert len(items) == 1, listing.text
    item = items[0]
    assert item["modality"] == "image"
    assert item["artifact_available"] is True
    model_id = item["id"]

    detail = http.get(f"/api/models/{model_id}")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    evaluation = body["image_evaluation"]
    assert evaluation is not None
    assert 0.0 <= evaluation["accuracy"] <= 1.0
    assert evaluation["confusion_matrix"]
    assert set(evaluation["per_class"]) == {"cats", "dogs"}
    assert body["image_config"]["architecture"] == "mobilenet_v3_small"
    assert body["image_model"]["class_names"] == ["cats", "dogs"]

    download = http.get(f"/api/models/{model_id}/download")
    assert download.status_code == 200, download.text
    assert download.content[:2] == b"PK"  # state_dict zip container

    # 5. Playground: model options, single, batch with one corrupt image.
    options = http.get("/api/predict/image/models")
    assert options.status_code == 200, options.text
    assert [o["model_version_id"] for o in options.json()] == [model_id] or \
        model_id in [o.get("id") for o in options.json()]

    single = http.post(
        f"/api/predict/image/{model_id}/single",
        files={"file": ("cat.png", _png(CLASSES["cats"], 999), "image/png")},
    )
    assert single.status_code == 200, single.text
    prediction = single.json()["predictions"][0]
    assert prediction["status"] == "success"
    assert prediction["predicted_class"] in CLASSES
    probabilities = prediction["probabilities"]
    assert [p["class_name"] for p in probabilities] == ["cats", "dogs"]
    assert abs(sum(p["probability"] for p in probabilities) - 1.0) < 1e-4

    batch = http.post(
        f"/api/predict/image/{model_id}/batch",
        files=[
            ("files", ("a.png", _png(CLASSES["cats"], 501), "image/png")),
            ("files", ("b.png", _png(CLASSES["dogs"], 502), "image/png")),
            ("files", ("bad.png", b"not an image", "image/png")),
        ],
    )
    assert batch.status_code == 200, batch.text
    results = batch.json()["predictions"]
    assert [r["status"] for r in results] == ["success", "success", "error"]

    # Tabular predict endpoint must refuse the image model clearly.
    tabular = http.post(
        f"/api/predict/{model_id}/single", json={"features": {"x": 1}}
    )
    assert tabular.status_code in {409, 422}, tabular.text

    # 6. Report generation + HTML download (PDF only if Chromium exists).
    report = http.post(
        f"/api/artifacts/{session_id}/report", json={"run_id": run_id}
    )
    assert report.status_code == 200, report.text
    assert report.json()["status"] in {"success", "html_only"}
    assert "html" in report.json()["formats"]
    html = http.get(
        f"/api/artifacts/{session_id}/report-html", params={"run_id": run_id}
    )
    assert html.status_code == 200, html.text
    assert "tiny-pets" in html.text
    assert "cats" in html.text and "dogs" in html.text

    # 7. Notebook export for all environments, from recorded config only.
    for environment in ("download", "colab", "kaggle"):
        exported = http.get(
            f"/api/artifacts/{session_id}/runs/{run_id}/notebook/export",
            params={"environment": environment},
        )
        assert exported.status_code == 200, (environment, exported.text)
        notebook = json.loads(exported.text)
        assert notebook["nbformat"] == 4
        source = "\n".join(
            "".join(cell.get("source", []))
            if isinstance(cell.get("source"), list)
            else str(cell.get("source", ""))
            for cell in notebook["cells"]
        )
        assert "mobilenet_v3_small" in source
        assert "cats" in source and "dogs" in source
        assert meta["dataset_fingerprint"] in source
        assert "e2e@example.test" not in source
