"""Phase 9: image reports and portable notebook export.

Reports render inside the existing report artifact/download structure
from recorded run facts only.  Notebooks (Download/Colab/Kaggle through
the one existing export+handoff path) embed only the recorded config;
synthetic cells are executed end-to-end where practical.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import artifacts as artifact_routes
from app.config.settings import settings
from app.core.portable_notebook import PortableNotebookError
from app.db import crud
from app.db.base import Base
from app.db.models import Artifact, User
from app.schemas.image_classification import (
    ImageClassStats,
    ImageDatasetMeta,
    ImageDimensionStats,
    ImagePreprocessingConfig,
    ImageTrainingConfig,
)
from app.schemas.reports import ReportGenerationRequest
from app.services import image_dataset_service, image_run_service
from app.services.image_contracts import dataset_meta_payload
from app.services.image_evaluation import evaluate_predictions
from app.services.image_report_service import (
    ImageReportError,
    build_image_report_payload,
    generate_image_report,
)
from app.services.image_training import TrainingResult, build_model, save_checkpoint
from app.services.notebook_export import export_notebook, recorded_configuration

torch = pytest.importorskip("torch", reason="torch CPU wheel not installed")

CLASSES = ["cats", "dogs"]


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "MODEL_DIR", storage / "models")
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(
        image_dataset_service, "SESSIONS_DIR", storage / "sessions"
    )
    with factory() as db:
        owner = User(email="owner@example.test", hashed_password="x")
        other = User(email="other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.commit()
        owner_id, other_id = owner.id, other.id
    return SimpleNamespace(
        factory=factory, owner_id=owner_id, other_id=other_id, tmp=tmp_path
    )


def _dataset_meta(fingerprint: str) -> dict:
    return dataset_meta_payload(
        ImageDatasetMeta(
            classes=[
                ImageClassStats(name="cats", count=12),
                ImageClassStats(name="dogs", count=12),
            ],
            total_images=24,
            total_bytes=12345,
            format_counts={"png": 24},
            dimensions=ImageDimensionStats(
                min_width=40, max_width=40, mean_width=40.0,
                min_height=40, max_height=40, mean_height=40.0,
            ),
            imbalance_ratio=1.0,
            dataset_fingerprint=fingerprint,
        )
    )


def _config(fingerprint: str) -> ImageTrainingConfig:
    return ImageTrainingConfig(
        architecture="mobilenet_v3_small",
        epochs=2,
        batch_size=8,
        preprocessing=ImagePreprocessingConfig(image_size=32),
        class_names=list(CLASSES),
        dataset_fingerprint=fingerprint,
    )


def _write_manifest(session_id, fingerprint, images):
    """Write the ingestion manifest a real image session always has."""
    session_dir = image_dataset_service.SESSIONS_DIR / str(session_id)
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / image_dataset_service.MANIFEST_FILENAME).write_text(
        json.dumps({
            "schema_version": 1,
            "dataset_fingerprint": fingerprint,
            "classes": list(CLASSES),
            "images": images,
        }),
        encoding="utf-8",
    )


def _setup_run(store, *, with_model=True, evaluation=True):
    fingerprint = hashlib.sha256(b"pets").hexdigest()
    config = _config(fingerprint)
    with store.factory() as db:
        session = crud.create_session(
            db,
            user_id=store.owner_id,
            name="pets <script>alert(1)</script>",
            modality="image",
            source_type="image_zip",
            source_path="pets.zip",
            status="completed",
            dataset_meta=_dataset_meta(fingerprint),
        )
        _write_manifest(session.id, fingerprint, [
            {
                "relative_path": f"{cls}/{i:03d}.png",
                "source_split": None,
                "original_path": f"{cls}/{i:03d}.png",
                "class_name": cls,
                "sha256": hashlib.sha256(f"{cls}-{i}".encode()).hexdigest(),
            }
            for cls in CLASSES for i in range(12)
        ])
        run = crud.create_run(
            db,
            session_id=session.id,
            requested_by=store.owner_id,
            status="succeeded",
            config_json={
                "execution_kind": "image_classification",
                "image": config.model_dump(mode="json"),
            },
        )
        version_id = None
        if with_model:
            model, _info = build_model(config.architecture, len(CLASSES))
            checkpoint_path = image_run_service.checkpoint_path_for(run.id)
            checkpoint = save_checkpoint(
                model,
                checkpoint_path,
                architecture=config.architecture,
                class_names=CLASSES,
                epoch=1,
                best_metric_name="val_loss",
                best_metric_value=0.42,
            )
            summary = (
                evaluate_predictions(
                    [0, 0, 1, 1],
                    [[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]],
                    class_names=CLASSES,
                    evaluated_on="test",
                )
                if evaluation
                else None
            )
            version = image_run_service.register_image_model(
                db,
                run=run,
                session=session,
                config=config,
                result=TrainingResult(
                    history=[],
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    best_epoch=1,
                    best_metric_name="val_loss",
                    best_metric_value=0.42,
                    stopped_early=False,
                    class_names=list(CLASSES),
                    split_provenance={},
                    provenance={},
                ),
                evaluation=summary,
            )
            # Record a history like the training task does.
            parameters = dict(version.parameters_json)
            training = dict(parameters.get("image_training") or {})
            training["history"] = [
                {"epoch": 0, "train_loss": 0.9, "train_accuracy": 0.6,
                 "val_loss": 0.8, "val_accuracy": 0.65, "is_best": False},
                {"epoch": 1, "train_loss": 0.5, "train_accuracy": 0.8,
                 "val_loss": 0.42, "val_accuracy": 0.75, "is_best": True},
            ]
            parameters["image_training"] = training
            version.parameters_json = parameters
            db.commit()
            version_id = version.id
        return SimpleNamespace(
            session_id=session.id, run_id=run.id, version_id=version_id,
            fingerprint=fingerprint, config=config,
        )


# ------------------------------------------------------------------- reports


def test_report_payload_comes_from_recorded_facts(store):
    setup = _setup_run(store)
    with store.factory() as db:
        session = crud.get_session(db, setup.session_id)
        run = crud.get_run(db, setup.run_id)
        payload = build_image_report_payload(db, session=session, run=run)
        assert payload["dataset"]["total_images"] == 24
        assert payload["dataset"]["dataset_fingerprint"] == setup.fingerprint
        assert payload["config"]["architecture"] == "mobilenet_v3_small"
        assert payload["config"]["preprocessing"]["image_size"] == 32
        assert payload["evaluation"]["accuracy"] == pytest.approx(0.75)
        assert payload["evaluation"]["confusion_matrix"] == [[2, 0], [1, 1]]
        assert len(payload["history"]) == 2
        assert payload["provenance"]["checkpoint_sha256"]
        assert payload["model"]["version"] == 1
        # No filesystem paths in the payload.
        assert str(store.tmp) not in json.dumps(payload)


def test_generate_report_registers_existing_report_artifact(store):
    setup = _setup_run(store)
    with store.factory() as db:
        session = crud.get_session(db, setup.session_id)
        run = crud.get_run(db, setup.run_id)
        result = generate_image_report(
            db, session=session, run=run, user_id=store.owner_id
        )
        assert result["status"] in {"success", "html_only"}
        assert result["artifact_registered"] is True
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "mobilenet_v3_small" in html
        assert "cats" in html and "dogs" in html
        assert setup.fingerprint in html
        # Dataset name is escaped, never raw HTML.
        assert "<script>alert(1)</script>" not in html
        artifact = db.scalars(select(Artifact)).one()
        assert artifact.artifact_type == "report"
        assert artifact.meta["run_id"] == setup.run_id
        assert artifact.meta["modality"] == "image"
        # Existing download path resolution finds the HTML report.
        path = artifact_routes._latest_report_path(
            setup.session_id, db, "html", setup.run_id
        )
        assert path == Path(result["html_path"]).resolve()


def test_report_route_and_ownership(store):
    setup = _setup_run(store)
    user = SimpleNamespace(id=store.owner_id)
    from fastapi import Response

    with store.factory() as db:
        response = artifact_routes.create_report(
            setup.session_id,
            ReportGenerationRequest(run_id=setup.run_id),
            db,
            user,
            Response(),
        )
        assert response.status in {"success", "html_only"}
        assert "html" in response.formats
        assert response.run_id == setup.run_id
        session = crud.get_session(db, setup.session_id)
        run = crud.get_run(db, setup.run_id)
        with pytest.raises(ImageReportError) as excinfo:
            generate_image_report(
                db, session=session, run=run, user_id=store.other_id
            )
        assert excinfo.value.status_code == 404


def test_report_without_evaluation_is_honest(store):
    setup = _setup_run(store, evaluation=False)
    with store.factory() as db:
        session = crud.get_session(db, setup.session_id)
        run = crud.get_run(db, setup.run_id)
        payload = build_image_report_payload(db, session=session, run=run)
        assert payload["evaluation"] == {}
        assert any("No held-out evaluation" in w for w in payload["warnings"])
        result = generate_image_report(
            db, session=session, run=run, user_id=store.owner_id
        )
        html = Path(result["html_path"]).read_text(encoding="utf-8")
        assert "No held-out evaluation was recorded" in html


# ------------------------------------------------------------------ notebook


def _notebook_text(notebook: dict) -> str:
    return "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"]
    )


def test_notebook_export_all_environments_config_match(store):
    setup = _setup_run(store)
    with store.factory() as db:
        session = crud.get_session(db, setup.session_id)
        run = crud.get_run(db, setup.run_id)
        recorded = recorded_configuration(session, run)
        assert recorded["task_type"] == "image_classification"
        assert recorded["config"] == setup.config.model_dump(mode="json")
        for environment in ("download", "colab", "kaggle"):
            notebook, filename = export_notebook(session, run, environment)
            assert filename.endswith(".ipynb")
            assert notebook["nbformat"] == 4
            assert notebook["metadata"]["melyron"]["task_type"] == (
                "image_classification"
            )
            assert notebook["metadata"]["melyron"]["environment"] == environment
            for cell in notebook["cells"]:
                assert cell["cell_type"] in {"markdown", "code"}
                assert isinstance(cell["source"], list)
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), "<cell>", "exec")
            text = _notebook_text(notebook)
            # Recorded config embedded verbatim (config match).
            assert "mobilenet_v3_small" in text
            assert setup.fingerprint in text
            assert '"image_size": 32' in text or '\\"image_size\\": 32' in text
            # No secrets, no server paths, no dataset bytes.
            assert str(store.tmp) not in text
            assert "hashed_password" not in text
            assert "SECRET" not in text
            # Explicit user-upload instructions per environment.
            if environment == "colab":
                assert "upload the original dataset ZIP" in text
                assert "did not send your images to Google" in text
            if environment == "kaggle":
                assert "Add Input" in text
                assert "/kaggle/input" in text
            # Training/evaluation/checkpoint/seed/provenance present.
            for needle in (
                "weights_only=True",
                "state_dict",
                "seed_everything",
                "confusion",
                "checkpoint_sha256",
                "torchvision",
            ):
                assert needle in text


def test_notebook_rejects_missing_recorded_config(store):
    with store.factory() as db:
        session = crud.create_session(
            db,
            user_id=store.owner_id,
            name="pets",
            modality="image",
            source_type="image_zip",
            source_path="pets.zip",
            status="completed",
            dataset_meta={},
        )
        run = crud.create_run(
            db,
            session_id=session.id,
            requested_by=store.owner_id,
            status="succeeded",
            config_json={
                "execution_kind": "image_classification",
                "image": ImageTrainingConfig().model_dump(mode="json"),
            },
        )
        # No class_names/fingerprint recorded: explicit error, no invention
        # from the current session.
        with pytest.raises(PortableNotebookError, match="not.*saved|invented"):
            export_notebook(session, run, "download")


def _synthetic_dataset(root: Path, per_class=12) -> str:
    """Create folder-per-class images; return the Melyron fingerprint."""
    entries = []
    for class_name, base in (("cats", (220, 40, 40)), ("dogs", (40, 40, 220))):
        class_dir = root / class_name
        class_dir.mkdir(parents=True)
        for index in range(per_class):
            color = tuple(min(255, channel + index * 2) for channel in base)
            path = class_dir / f"{index:03d}.png"
            Image.new("RGB", (40, 40), color).save(path)
            entries.append(
                (class_name, hashlib.sha256(path.read_bytes()).hexdigest())
            )
    return hashlib.sha256(
        "".join(
            f"{name}\0{digest}\n" for name, digest in sorted(entries)
        ).encode("utf-8")
    ).hexdigest()


def test_notebook_synthetic_cells_execute_end_to_end(store, tmp_path, monkeypatch):
    dataset_root = tmp_path / "dataset"
    fingerprint = _synthetic_dataset(dataset_root)
    config = ImageTrainingConfig(
        architecture="mobilenet_v3_small",
        epochs=1,
        batch_size=8,
        preprocessing=ImagePreprocessingConfig(image_size=32),
        class_names=list(CLASSES),
        dataset_fingerprint=fingerprint,
    )
    with store.factory() as db:
        session = crud.create_session(
            db,
            user_id=store.owner_id,
            name="pets",
            modality="image",
            source_type="image_zip",
            source_path="pets.zip",
            status="completed",
            dataset_meta=_dataset_meta(fingerprint),
        )
        _write_manifest(session.id, fingerprint, [
            {
                "relative_path": f"{cls}/{path.name}",
                "source_split": None,
                "original_path": f"{cls}/{path.name}",
                "class_name": cls,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for cls in CLASSES
            for path in sorted((dataset_root / cls).glob("*.png"))
        ])
        run = crud.create_run(
            db,
            session_id=session.id,
            requested_by=store.owner_id,
            status="succeeded",
            config_json={
                "execution_kind": "image_classification",
                "image": config.model_dump(mode="json"),
            },
        )
        notebook, _filename = export_notebook(session, run, "download")
    # Valid ipynb JSON round-trip.
    notebook = json.loads(json.dumps(notebook))
    monkeypatch.setenv("MELYRON_IMAGE_DATASET_ROOT", str(dataset_root))
    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": "__main__"}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        exec(compile(source, "<notebook-cell>", "exec"), namespace)
    assert namespace["dataset_fingerprint"] == fingerprint
    assert namespace["best_epoch"] == 0
    assert (tmp_path / "best.pt").is_file()
    evaluation = namespace["evaluation"]
    assert evaluation["sample_count"] > 0
    assert 0.0 <= evaluation["accuracy"] <= 1.0
    assert sum(sum(row) for row in evaluation["confusion_matrix"]) == (
        evaluation["sample_count"]
    )
    # Checkpoint is a plain state_dict loadable with weights_only=True.
    state = torch.load(tmp_path / "best.pt", weights_only=True)
    assert isinstance(state, dict) and state
    assert os.environ["MELYRON_IMAGE_DATASET_ROOT"] == str(dataset_root)
