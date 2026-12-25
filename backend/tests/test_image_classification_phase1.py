"""Phase 1: image modality columns + versioned JSON contracts."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from app.schemas.image_classification import (
    ImageCheckpointMetadata,
    ImageClassStats,
    ImageDatasetMeta,
    ImageEvaluationSummary,
    ImageModelMetadata,
    ImageProvenance,
    ImageSplitConfig,
    ImageTrainingConfig,
)
from app.services.image_contracts import (
    ImageContractError,
    dataset_meta_payload,
    model_version_payloads,
    parse_dataset_meta,
    parse_model_metadata,
    parse_run_config,
    run_config_payload,
)

FINGERPRINT = "a" * 64


def _dataset_meta() -> ImageDatasetMeta:
    return ImageDatasetMeta(
        classes=[
            ImageClassStats(name="cat", count=10),
            ImageClassStats(name="dog", count=5),
        ],
        total_images=15,
        total_bytes=1234,
        format_counts={"jpeg": 15},
        imbalance_ratio=2.0,
        dataset_fingerprint=FINGERPRINT,
    )


def _load_migration():
    path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "a7c3e91f2b04_image_modality.py"
    )
    spec = importlib.util.spec_from_file_location("image_modality_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_migration_adds_modality_with_tabular_default_and_downgrades(tmp_path):
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    migration = _load_migration()
    assert migration.down_revision == "f2a9c4d81b07"
    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'migration.db'}")
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE sessions (id CHAR(36) PRIMARY KEY, "
                "user_id CHAR(36) NOT NULL, name VARCHAR(255) NOT NULL)"
            )
        )
        connection.execute(
            text(
                "CREATE TABLE model_versions (id CHAR(36) PRIMARY KEY, "
                "experiment_id CHAR(36) NOT NULL, version INTEGER NOT NULL)"
            )
        )
        connection.execute(
            text("INSERT INTO sessions (id, user_id, name) VALUES ('s1', 'u1', 'old')")
        )
        connection.execute(
            text(
                "INSERT INTO model_versions (id, experiment_id, version) "
                "VALUES ('m1', 'e1', 1)"
            )
        )

    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()

    with engine.connect() as connection:
        assert connection.scalar(
            text("SELECT modality FROM sessions WHERE id = 's1'")
        ) == "tabular"
        assert connection.scalar(
            text("SELECT modality FROM model_versions WHERE id = 'm1'")
        ) == "tabular"
        columns = {c["name"] for c in inspect(connection).get_columns("sessions")}
        assert "modality" in columns

    # Check constraint rejects unknown modalities.
    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO sessions (id, user_id, name, modality) "
                    "VALUES ('s2', 'u1', 'bad', 'audio')"
                )
            )
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO sessions (id, user_id, name, modality) "
                "VALUES ('s3', 'u1', 'imgs', 'image')"
            )
        )

    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
    with engine.connect() as connection:
        columns = {c["name"] for c in inspect(connection).get_columns("sessions")}
        assert "modality" not in columns
        assert connection.scalar(text("SELECT COUNT(*) FROM sessions")) == 2


def test_orm_defaults_are_tabular():
    from app.db.models import ModelVersion, Session

    assert Session.__table__.c.modality.default.arg == "tabular"
    assert ModelVersion.__table__.c.modality.default.arg == "tabular"


def test_dataset_meta_contract_roundtrip_and_validation():
    meta = _dataset_meta()
    assert meta.class_names == ["cat", "dog"]
    assert parse_dataset_meta(dataset_meta_payload(meta)) == meta
    with pytest.raises(ImageContractError):
        parse_dataset_meta({})
    with pytest.raises(ImageContractError):
        parse_dataset_meta({"image": {"classes": []}})
    # Counts must sum to total_images; class names must be unique.
    with pytest.raises(ValidationError):
        ImageDatasetMeta(
            classes=[
                ImageClassStats(name="cat", count=3),
                ImageClassStats(name="dog", count=3),
            ],
            total_images=99,
            total_bytes=0,
            imbalance_ratio=1.0,
            dataset_fingerprint=FINGERPRINT,
        )
    with pytest.raises(ValidationError):
        ImageDatasetMeta(
            classes=[
                ImageClassStats(name="cat", count=3),
                ImageClassStats(name="cat", count=3),
            ],
            total_images=6,
            total_bytes=0,
            imbalance_ratio=1.0,
            dataset_fingerprint=FINGERPRINT,
        )


def test_training_config_rejects_vit_and_ambiguous_pretrained():
    config = ImageTrainingConfig(class_names=["cat", "dog"], dataset_fingerprint=FINGERPRINT)
    assert config.pretrained is False
    assert parse_run_config(run_config_payload(config)) == config
    # ViT is out of V1 scope.
    with pytest.raises(ValidationError):
        ImageTrainingConfig(architecture="vit_b_16")  # type: ignore[arg-type]
    # Pretrained requires naming the exact weights; never silent.
    with pytest.raises(ValidationError):
        ImageTrainingConfig(pretrained=True)
    with pytest.raises(ValidationError):
        ImageTrainingConfig(pretrained=False, pretrained_weights="IMAGENET1K_V1")
    ok = ImageTrainingConfig(pretrained=True, pretrained_weights="IMAGENET1K_V1")
    assert ok.pretrained_weights == "IMAGENET1K_V1"
    with pytest.raises(ValidationError):
        ImageSplitConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)


def test_model_version_payloads_preserve_class_order_and_state_dict():
    config = ImageTrainingConfig(class_names=["dog", "cat"], dataset_fingerprint=FINGERPRINT)
    metadata = ImageModelMetadata(
        architecture="mobilenet_v3_small",
        class_names=["dog", "cat"],
        checkpoint=ImageCheckpointMetadata(
            filename="best.pt",
            sha256="b" * 64,
            size_bytes=10,
            architecture="mobilenet_v3_small",
            class_names=["dog", "cat"],
            epoch=3,
        ),
        provenance=ImageProvenance(
            dataset_fingerprint=FINGERPRINT, seed=42, library_versions={"torch": "2.x"}
        ),
    )
    evaluation = ImageEvaluationSummary(
        accuracy=0.9,
        macro_f1=0.88,
        weighted_f1=0.89,
        class_names=["dog", "cat"],
        confusion_matrix=[[8, 1], [2, 9]],
    )
    schema_json, parameters_json, metrics_json = model_version_payloads(
        metadata, evaluation, config
    )
    assert parse_model_metadata(schema_json) == metadata
    assert schema_json["image"]["checkpoint"]["format"] == "pytorch_state_dict"
    assert schema_json["image"]["class_names"] == ["dog", "cat"]
    assert parameters_json["image"]["architecture"] == "resnet18"
    assert metrics_json["accuracy"] == 0.9
    # Mismatched checkpoint classes are rejected.
    with pytest.raises(ValidationError):
        ImageModelMetadata(
            architecture="resnet18",
            class_names=["dog", "cat"],
            checkpoint=ImageCheckpointMetadata(
                filename="best.pt",
                sha256="b" * 64,
                size_bytes=10,
                architecture="resnet18",
                class_names=["cat", "dog"],
                epoch=1,
            ),
            provenance=ImageProvenance(dataset_fingerprint=FINGERPRINT, seed=1),
        )
