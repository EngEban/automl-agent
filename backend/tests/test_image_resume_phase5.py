import hashlib

import pytest
from PIL import Image

from app.schemas.image_classification import ImagePreprocessingConfig, ImageSplitConfig, ImageTrainingConfig
from app.services.image_preprocessing import ManifestImage
from app.services.image_training import (
    ImageTrainingError,
    TrainingCancelled,
    load_resume_checkpoint,
    resume_checkpoint_path,
    train_image_classifier,
)

pytest.importorskip("torch")


def _dataset(root):
    items = []
    for class_name, color in (("cats", (220, 40, 40)), ("dogs", (40, 40, 220))):
        directory = root / class_name
        directory.mkdir(parents=True)
        for index in range(10):
            path = directory / f"{index}.png"
            Image.new("RGB", (40, 40), tuple(min(255, c + index) for c in color)).save(path)
            items.append(ManifestImage(
                f"{class_name}/{index}.png", class_name,
                hashlib.sha256(path.read_bytes()).hexdigest()))
    return items


def _config(epochs):
    return ImageTrainingConfig(
        architecture="mobilenet_v3_small", epochs=epochs, batch_size=8,
        preprocessing=ImagePreprocessingConfig(image_size=32),
        splits=ImageSplitConfig(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15),
        class_names=["cats", "dogs"], dataset_fingerprint="b" * 64,
    )


def test_cancelled_training_resumes_from_full_state(tmp_path):
    items = _dataset(tmp_path / "images")
    checkpoint = tmp_path / "run1" / "best.pt"
    cancelled = {"value": False}
    with pytest.raises(TrainingCancelled):
        train_image_classifier(
            items=items, images_root=tmp_path / "images",
            class_names=["cats", "dogs"], config=_config(3),
            checkpoint_path=checkpoint,
            on_epoch=lambda record: cancelled.update(value=True),
            should_cancel=lambda: cancelled["value"],
        )
    resume = resume_checkpoint_path(checkpoint)
    assert resume.is_file() and resume.with_suffix(".json").is_file()
    payload = load_resume_checkpoint(resume, config=_config(3), class_names=["cats", "dogs"])
    assert payload["next_epoch"] == 1 and payload["optimizer_state_dict"]
    assert payload["rng_state"]["torch"] is not None

    result = train_image_classifier(
        items=items, images_root=tmp_path / "images",
        class_names=["cats", "dogs"], config=_config(3),
        checkpoint_path=tmp_path / "run2" / "best.pt", resume_from=resume,
    )
    assert [record.epoch for record in result.history] == [0, 1, 2]
    assert result.provenance["resumed_from_epoch"] == 1

    bad = _config(3).model_copy(update={"dataset_fingerprint": "c" * 64})
    with pytest.raises(ImageTrainingError, match="fingerprint"):
        load_resume_checkpoint(resume, config=bad, class_names=["cats", "dogs"])
