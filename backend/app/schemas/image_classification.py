"""Versioned JSON contracts for image classification (V1).

Image datasets, runs, and models deliberately reuse the existing
Session / AnalysisRun / RunEvent / Experiment / ModelVersion /
PredictionHistory tables.  These schemas define the shape of the JSON
payloads stored in their existing columns:

- ``Session.dataset_meta["image"]``        -> :class:`ImageDatasetMeta`
- ``AnalysisRun.config_json["image"]``     -> :class:`ImageTrainingConfig`
- ``Experiment.config_json["image"]``      -> :class:`ImageTrainingConfig`
- ``ModelVersion.schema_json["image"]``    -> :class:`ImageModelMetadata`
- ``ModelVersion.metrics_json["image"]``   -> :class:`ImageEvaluationSummary`
- ``RunEvent.payload`` (epoch events)      -> plain metric dicts

The explicit ``modality`` columns on ``sessions`` and ``model_versions``
exist so filtering never has to scan JSON.  ViT is intentionally not a
V1 architecture (CPU cost/size); see the Phase 0 report.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.group_manifest import parse_group_manifest_csv

Modality = Literal["tabular", "image"]

# V1 architectures only.  Vision Transformer is out of scope for V1.
ImageArchitecture = Literal["resnet18", "mobilenet_v3_small", "efficientnet_b0"]

IMAGE_SCHEMA_VERSION = 1


class ImageClassStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=255)
    count: int = Field(ge=0)


class ImageDimensionStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_width: Optional[int] = Field(default=None, ge=1)
    max_width: Optional[int] = Field(default=None, ge=1)
    mean_width: Optional[float] = Field(default=None, gt=0)
    min_height: Optional[int] = Field(default=None, ge=1)
    max_height: Optional[int] = Field(default=None, ge=1)
    mean_height: Optional[float] = Field(default=None, gt=0)


class ImagePreviewItem(BaseModel):
    """One preview image, addressed by a dataset-relative path only."""

    model_config = ConfigDict(extra="forbid")

    class_name: str = Field(min_length=1, max_length=255)
    relative_path: str = Field(min_length=1, max_length=1024)


class ImageDatasetMeta(BaseModel):
    """Stored at ``Session.dataset_meta["image"]`` for image datasets."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = IMAGE_SCHEMA_VERSION
    kind: Literal["image_classification_dataset"] = "image_classification_dataset"
    classes: list[ImageClassStats] = Field(min_length=2)
    total_images: int = Field(ge=1)
    total_bytes: int = Field(ge=0)
    format_counts: dict[str, int] = Field(default_factory=dict)
    dimensions: ImageDimensionStats = Field(default_factory=ImageDimensionStats)
    # max class count / min class count; 1.0 is perfectly balanced.
    imbalance_ratio: float = Field(ge=1.0)
    duplicate_group_count: int = Field(default=0, ge=0)
    duplicate_image_count: int = Field(default=0, ge=0)
    cross_class_duplicate_count: int = Field(default=0, ge=0)
    # SHA-256 over the sorted per-image content hashes + class names.
    dataset_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    manifest_filename: str = Field(default="image_manifest.json", max_length=255)
    preview: list[ImagePreviewItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_classes(self) -> "ImageDatasetMeta":
        names = [item.name for item in self.classes]
        if len(set(names)) != len(names):
            raise ValueError("Image class names must be unique.")
        if any(item.count < 1 for item in self.classes):
            raise ValueError("Every image class must contain at least one image.")
        if sum(item.count for item in self.classes) != self.total_images:
            raise ValueError("Class counts must sum to total_images.")
        return self

    @property
    def class_names(self) -> list[str]:
        return [item.name for item in self.classes]


class ImageAugmentationConfig(BaseModel):
    """Train-only augmentation; never applied at inference time."""

    model_config = ConfigDict(extra="forbid")

    horizontal_flip_p: float = Field(default=0.0, ge=0.0, le=1.0)  # M5: label-risky, off until confirmed
    rotation_degrees: float = Field(default=0.0, ge=0.0, le=180.0)  # M5
    color_jitter_brightness: float = Field(default=0.2, ge=0.0, le=1.0)
    color_jitter_contrast: float = Field(default=0.2, ge=0.0, le=1.0)
    color_jitter_saturation: float = Field(default=0.2, ge=0.0, le=1.0)
    random_resized_crop_scale_min: float = Field(default=0.8, gt=0.0, le=1.0)
    # ML-10: flip/rotation/crop can change the label (text, laterality,
    # defect position, small objects).  The crop can be disabled, and
    # label_safety_confirmed records that the user confirmed these
    # transforms preserve the label for this dataset; unconfirmed
    # configurations carry an explicit warning in provenance/agent
    # recommendations instead of silently assuming safety.
    random_resized_crop_enabled: bool = False  # M5: label-risky, off until confirmed
    label_safety_confirmed: bool = False


class ImagePreprocessingConfig(BaseModel):
    """Deterministic preprocessing shared by training and inference.

    The exact same resize/normalize parameters must be used for the
    validation/test transforms and for later inference; augmentation is
    layered on top for the training split only.
    """

    model_config = ConfigDict(extra="forbid")

    image_size: int = Field(default=224, ge=32, le=512)
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    interpolation: Literal["bilinear", "bicubic", "nearest"] = "bilinear"
    augmentation: ImageAugmentationConfig = Field(
        default_factory=ImageAugmentationConfig
    )

    @model_validator(mode="after")
    def _validate_normalize(self) -> "ImagePreprocessingConfig":
        import math

        if any(not math.isfinite(v) or not -10.0 <= v <= 10.0
               for v in self.normalize_mean):
            raise ValueError("normalize_mean values must be finite in [-10, 10].")
        if any(not math.isfinite(v) or not 0.0 < v <= 10.0
               for v in self.normalize_std):
            raise ValueError("normalize_std values must be finite in (0, 10].")
        return self


class ImageSplitConfig(BaseModel):
    """Stratified train/val/test split definition (seeded, reproducible)."""

    model_config = ConfigDict(extra="forbid")

    train_ratio: float = Field(default=0.7, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    stratify: bool = True
    # stratified: seeded per-class; group: whole filename-prefix/source
    # groups stay together; time: chronological by filename date;
    # source_split: honour recorded train/val/test folders.
    strategy: Literal["stratified", "group", "time", "source_split"] = "stratified"
    group_by: Literal["filename_prefix", "source_split", "duplicate", "explicit"] = "filename_prefix"
    # Explicit group manifest: relative_path (or filename) -> group_id.
    # Required when group_by="explicit"; raw IDs are never logged/reported.
    group_manifest: dict[str, str] = Field(default_factory=dict, max_length=100000)
    # Alternative input: the manifest as CSV text ('filename,group_id'
    # or 'filename;group_id'), as uploaded/pasted in the UI. Parsed by
    # the shared parser at validation time into group_manifest and
    # then cleared, so stored configs hold one canonical mapping.
    group_manifest_csv: Optional[str] = Field(default=None, max_length=5_000_000)
    # Exact-duplicate images (same content hash) are kept in one split so
    # they can never leak across train/val/test.
    group_duplicates: bool = True

    @model_validator(mode="after")
    def _validate_ratios(self) -> "ImageSplitConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0.")
        if self.group_manifest_csv is not None:
            if self.group_by != "explicit":
                raise ValueError(
                    "group_manifest_csv is only valid with group_by='explicit'."
                )
            parsed = parse_group_manifest_csv(self.group_manifest_csv)
            for name, gid in parsed.items():
                existing = self.group_manifest.get(name)
                if existing is not None and existing != gid:
                    raise ValueError(
                        f"Group manifest assigns conflicting groups to {name!r}."
                    )
                self.group_manifest[name] = gid
            self.group_manifest_csv = None
        if self.group_by == "explicit" and not self.group_manifest:
            raise ValueError("Explicit group split requires a group_manifest mapping filename to group_id.")
        if self.group_manifest and self.group_by != "explicit":
            raise ValueError("group_manifest is only valid with group_by='explicit'.")
        for name, gid in self.group_manifest.items():
            if not name.strip() or not gid.strip() or len(gid) > 200:
                raise ValueError("Group manifest entries need a filename and a non-empty group_id (max 200 chars).")
        if self.val_ratio == 0 and self.test_ratio == 0 and self.strategy != "source_split":
            raise ValueError(
                "At least one of val_ratio/test_ratio must be positive; "
                "a run with no held-out split cannot be evaluated.")
        return self


class ImageTrainingConfig(BaseModel):
    """Run config snapshot stored at ``AnalysisRun.config_json["image"]``.

    This is the complete reproducibility record for an image training
    run: architecture, preprocessing, splits, seed, and the dataset
    fingerprint it was trained against.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = IMAGE_SCHEMA_VERSION
    kind: Literal["image_classification_training"] = "image_classification_training"
    architecture: ImageArchitecture = "resnet18"
    # Pretrained weights are opt-in and explicit: enabling them requires
    # naming the exact weights identifier, so nothing is ever downloaded
    # silently or ambiguously.
    pretrained: bool = False
    pretrained_weights: Optional[str] = Field(default=None, max_length=100)
    epochs: int = Field(default=10, ge=1, le=200)
    batch_size: int = Field(default=32, ge=1, le=512)
    learning_rate: float = Field(default=1e-3, gt=0.0, le=1.0)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=1.0)
    optimizer: Literal["adamw", "sgd"] = "adamw"
    # transfer: backbone frozen for freeze_backbone_epochs, then unfrozen.
    # feature_extraction: backbone frozen for the whole run (head only).
    # fine_tuning: every parameter trainable from epoch 0.
    training_mode: Literal["transfer", "feature_extraction", "fine_tuning"] = (
        "transfer"
    )
    loss: Literal["cross_entropy", "focal"] = "cross_entropy"
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=1.0)
    class_weighting: Literal["none", "balanced"] = "none"
    # ML-20: bounded semantics — the field name/default stay for API
    # compatibility, but transfer + 0 frozen epochs is fine-tuning in
    # effect and carries an explicit warning in run provenance/UI.
    freeze_backbone_epochs: int = Field(default=0, ge=0, le=200)
    # ML-12: sane default patience (was None = never stop); explicit
    # null still disables early stopping.
    early_stopping_patience: Optional[int] = Field(default=5, ge=1, le=100)
    early_stopping_min_delta: float = Field(default=0.0, ge=0.0, le=1000.0)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    # ML-19: opt-in deterministic algorithms (seeded workers plus
    # torch deterministic mode).  Off by default because deterministic
    # kernels can be slower or unavailable for some ops; the choice
    # and the effective batch size / learning rate are recorded in
    # run provenance either way.
    deterministic_algorithms: bool = False
    preprocessing: ImagePreprocessingConfig = Field(
        default_factory=ImagePreprocessingConfig
    )
    splits: ImageSplitConfig = Field(default_factory=ImageSplitConfig)
    # Snapshot of the ordered class names and dataset identity at queue
    # time; training must refuse to run if the dataset changed under it.
    class_names: list[str] = Field(default_factory=list, max_length=200)
    dataset_fingerprint: Optional[str] = Field(
        default=None, pattern=r"^[a-f0-9]{64}$"
    )

    @model_validator(mode="after")
    def _validate_pretrained_and_freeze(self) -> "ImageTrainingConfig":
        if self.pretrained and not (self.pretrained_weights or "").strip():
            raise ValueError(
                "pretrained_weights must name the exact weights identifier "
                "when pretrained is enabled."
            )
        if not self.pretrained and self.pretrained_weights is not None:
            raise ValueError(
                "pretrained_weights must be omitted when pretrained is disabled."
            )
        if self.freeze_backbone_epochs > self.epochs:
            raise ValueError("freeze_backbone_epochs cannot exceed epochs.")
        if self.class_names and len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must be unique.")
        if any(not name or len(name) > 100 for name in self.class_names):
            raise ValueError("class_names entries must be 1-100 characters.")
        return self


class ImageCheckpointMetadata(BaseModel):
    """Checkpoint provenance.  Only ``state_dict`` checkpoints are allowed."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["pytorch_state_dict"] = "pytorch_state_dict"
    filename: str = Field(min_length=1, max_length=255)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(ge=0)
    architecture: ImageArchitecture
    class_names: list[str] = Field(min_length=2)
    epoch: int = Field(ge=0)
    best_metric_name: Optional[str] = Field(default=None, max_length=100)
    best_metric_value: Optional[float] = None


class ImagePerClassMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    support: int = Field(ge=0)


class ImageCurvePoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class ImageEvaluationSummary(BaseModel):
    """Stored at ``ModelVersion.metrics_json["image"]``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = IMAGE_SCHEMA_VERSION
    evaluated_on: Literal["val", "test"] = "test"
    accuracy: float = Field(ge=0.0, le=1.0)
    macro_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    macro_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    weighted_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    weighted_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    weighted_f1: float = Field(ge=0.0, le=1.0)
    # Mean cross-entropy (log loss) on the evaluated split.
    loss: Optional[float] = Field(default=None, ge=0.0)
    sample_count: int = Field(default=0, ge=0)
    # ROC AUC / average precision: binary directly, multiclass as
    # macro one-vs-rest over classes present with both outcomes.
    # None when mathematically undefined (e.g. a single class present).
    balanced_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    matthews_correlation: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    cohen_kappa: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    top_3_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    brier_score: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    expected_calibration_error: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    selection_split: Optional[Literal["train", "val", "test"]] = None
    evaluation_is_selection_split: bool = False
    roc_auc: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    pr_auc: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    # Curve points are recorded for binary problems; multiclass keeps
    # the macro AUCs above (per-class curves would bloat the payload).
    # Honest-metric annotations (CR3-25): actual k for top_3_accuracy
    # (2 in binary), classes excluded from macro AUC/balanced accuracy
    # because undefined, and ECE bin counts.
    top_k: Optional[int] = Field(default=None, ge=1, le=3)
    undefined_metric_classes: list[str] = Field(default_factory=list)
    calibration_bin_counts: list[int] = Field(default_factory=list)
    roc_curve: list[ImageCurvePoint] = Field(default_factory=list)
    pr_curve: list[ImageCurvePoint] = Field(default_factory=list)
    per_class: dict[str, ImagePerClassMetrics] = Field(default_factory=dict)
    confusion_matrix: list[list[int]] = Field(default_factory=list)
    class_names: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_confusion(self) -> "ImageEvaluationSummary":
        size = len(self.class_names)
        if self.confusion_matrix:
            if len(self.confusion_matrix) != size or any(
                len(row) != size for row in self.confusion_matrix
            ):
                raise ValueError(
                    "confusion_matrix must be square with one row/column per class."
                )
            if any(value < 0 for row in self.confusion_matrix for value in row):
                raise ValueError("confusion_matrix values must be non-negative.")
        return self


class ImageProvenance(BaseModel):
    """Where an image model came from, for reproducibility and audit."""

    model_config = ConfigDict(extra="forbid")

    dataset_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    session_id: Optional[str] = Field(default=None, max_length=36)
    run_id: Optional[str] = Field(default=None, max_length=36)
    seed: int = Field(ge=0, le=2**31 - 1)
    pretrained: bool = False
    pretrained_weights: Optional[str] = Field(default=None, max_length=100)
    library_versions: dict[str, str] = Field(default_factory=dict)


class ImageModelMetadata(BaseModel):
    """Stored at ``ModelVersion.schema_json["image"]``.

    Carries everything inference needs to rebuild the exact model and
    preprocessing: architecture, ordered class names, preprocessing
    snapshot, and the state_dict checkpoint identity.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = IMAGE_SCHEMA_VERSION
    kind: Literal["image_classification_model"] = "image_classification_model"
    architecture: ImageArchitecture
    class_names: list[str] = Field(min_length=2)
    preprocessing: ImagePreprocessingConfig = Field(
        default_factory=ImagePreprocessingConfig
    )
    checkpoint: ImageCheckpointMetadata
    provenance: ImageProvenance

    @model_validator(mode="after")
    def _validate_consistency(self) -> "ImageModelMetadata":
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must be unique.")
        if self.checkpoint.architecture != self.architecture:
            raise ValueError("Checkpoint architecture must match model architecture.")
        if self.checkpoint.class_names != self.class_names:
            raise ValueError("Checkpoint class_names must match model class_names.")
        return self
