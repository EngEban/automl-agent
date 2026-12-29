"""Phase-5 repair regressions (CR3-04..CR3-28 + CR3-17 deep items)."""
from __future__ import annotations

import io
import zipfile

import pytest
from PIL import Image

from app.schemas.image_classification import ImagePreprocessingConfig, ImageSplitConfig
from app.services.image_dataset_service import (
    _safe_filename,
    preview_image_archive,
)
from app.services.image_error_analysis import (
    analyze_errors,
    build_error_analysis,
)
from app.services.image_evaluation import (
    ImageEvaluationError,
    _binary_average_precision,
    evaluate_predictions,
)
from app.services.image_playground import UploadedImage, decode_uploaded_image
from app.services.image_preprocessing import (
    ManifestImage,
    convert_to_rgb,
    eval_geometry_image,
    manifest_images,
    split_images,
)


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _jpeg_exif_bytes() -> bytes:
    image = Image.new("RGB", (4, 2), (10, 20, 30))
    exif = Image.Exif()
    exif[274] = 6  # orientation: rotate 90 CW
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


# CR3-05: playground preprocessing == training preprocessing.
def test_playground_alpha_and_exif_match_training():
    transparent_red = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    decoded = decode_uploaded_image(
        UploadedImage("a.png", _png_bytes(transparent_red)))
    assert decoded.getpixel((0, 0)) == (255, 255, 255)
    assert decoded.getpixel((0, 0)) == convert_to_rgb(transparent_red).getpixel((0, 0))

    decoded = decode_uploaded_image(UploadedImage("b.jpg", _jpeg_exif_bytes()))
    assert decoded.size == (2, 4)  # EXIF orientation applied, like training


# CR3-13: decode does not mutate the process-global pixel limit.
def test_decode_does_not_mutate_global_pixel_limit():
    before = Image.MAX_IMAGE_PIXELS
    decode_uploaded_image(UploadedImage("a.png", _png_bytes(Image.new("RGB", (3, 3)))))
    assert Image.MAX_IMAGE_PIXELS == before


# CR3-06: Grad-CAM base geometry == eval transform geometry.
def test_eval_geometry_applies_exif_alpha_and_center_crop():
    config = ImagePreprocessingConfig(image_size=32)
    wide = Image.new("RGBA", (200, 50), (255, 0, 0, 0))
    base = eval_geometry_image(wide, config)
    assert base.size == (32, 32)
    assert base.getpixel((16, 16)) == (255, 255, 255)


# CR3-07: statistics cover the full split; display is error-first.
def test_error_analysis_full_stats_error_first_display():
    items = [
        ManifestImage(f"a/{i:04d}.png", "a", "0" * 64) for i in range(600)
    ]
    y_true = [0] * 600
    y_prob = [[0.9, 0.1]] * 599 + [[0.2, 0.8]]  # only error is last
    analysis = build_error_analysis(
        items, y_true, y_prob, class_names=["a", "b"], split="test",
        run_id="r1")
    assert analysis["total_examples"] == 600
    assert analysis["truncated"] is True
    assert analysis["summary"]["total_errors"] == 1
    assert analysis["summary"]["per_class"]["a"]["support"] == 600
    assert analysis["examples"][0]["correct"] is False  # error first
    result = analyze_errors(
        analysis["examples"], summary=analysis["summary"], truncated=True)
    assert result["total_examples"] == 600
    assert result["total_errors"] == 1
    assert result["truncated"] is True


# CR3-25: honest evaluation metrics.
def test_evaluation_rejects_unnormalized_and_duplicate_classes():
    with pytest.raises(ImageEvaluationError):
        evaluate_predictions([0, 1], [[2.0, 0.0], [0.0, 1.0]],
                             class_names=["a", "b"])
    with pytest.raises(ImageEvaluationError):
        evaluate_predictions([0, 1], [[0.9, 0.1], [0.1, 0.9]],
                             class_names=["a", "a"])


def test_average_precision_groups_ties():
    # Tied scores: sklearn AP for labels [1,0] both score .5 is 0.5,
    # regardless of order.
    assert _binary_average_precision([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert _binary_average_precision([0, 1], [0.5, 0.5]) == pytest.approx(0.5)


def test_evaluation_declares_undefined_classes_and_top_k():
    summary = evaluate_predictions(
        [0, 0, 1, 1],
        [[0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1]],
        class_names=["a", "b", "c"])
    assert "c" in summary.undefined_metric_classes
    assert summary.top_k == 3
    assert sum(summary.calibration_bin_counts) == 4
    binary = evaluate_predictions(
        [0, 1], [[0.9, 0.1], [0.1, 0.9]], class_names=["a", "b"])
    assert binary.top_k == 2


# CR3-14: manifest validation + split guarantees + near-duplicates.
def test_manifest_rejects_duplicates_and_bad_hash():
    entry = {"relative_path": "a/1.png", "class_name": "a", "sha256": "0" * 64}
    with pytest.raises(ValueError):
        manifest_images({"images": [entry, dict(entry)]})
    with pytest.raises(ValueError):
        manifest_images({"images": [{**entry, "sha256": "zz" * 32}]})
    with pytest.raises(ValueError):
        manifest_images({"images": [{**entry, "relative_path": "a\\1.png"}]})


def test_split_positive_splits_nonempty_for_tiny_classes():
    items = [
        ManifestImage(f"{cls}/{i}.png", cls, f"{n:064x}")
        for n, (cls, i) in enumerate(
            [("a", 0), ("a", 1), ("b", 0), ("b", 1)])
    ]
    result = split_images(items, ImageSplitConfig())
    assert result.splits["val"] and result.splits["test"] and result.splits["train"]


def test_near_duplicates_do_not_leak_across_splits():
    items = []
    for index in range(30):
        cls = "a" if index % 2 == 0 else "b"
        items.append(ManifestImage(
            f"{cls}/{index}.png", cls, f"{index + 1:064x}",
            phash="0123456789abcdef" if index < 2 else f"{index * 7919:016x}"))
    result = split_images(items, ImageSplitConfig())
    homes = {
        split for split, group in result.splits.items()
        for item in group if item.relative_path in {"a/0.png", "b/1.png"}
    }
    assert len(homes) == 1


# CR3-12: safe filenames + honest preview.
def test_safe_filename_reserved_and_truncated():
    assert _safe_filename("CON.jpg").startswith("_")
    long_name = "é" * 300 + ".jpg"
    assert len(_safe_filename(long_name).encode("utf-8")) <= 200
    assert _safe_filename(long_name).endswith(".jpg")


def test_preview_counts_after_dedupe_and_labels_estimate(tmp_path):
    archive = tmp_path / "data.zip"
    png = _png_bytes(Image.new("RGB", (4, 4), (1, 2, 3)))
    with zipfile.ZipFile(archive, "w") as zf:
        for cls in ("cats", "dogs"):
            for i in range(3):
                zf.writestr(f"{cls}/{i}.png", png)  # duplicates in class
    preview = preview_image_archive(archive)
    assert preview["total_images"] == 2  # deduped, like import
    assert preview["duplicate_images"] == 4
    assert preview["importable_is_estimate"] is True
    assert preview["importable"] is False  # below minimum after dedupe


# CR3-15/16/18/19
def test_pretrained_failure_is_explicit_not_random_fallback(monkeypatch):
    from torchvision import models as tv_models

    from app.services.image_training import ImageTrainingError, build_model

    def boom(*args, **kwargs):
        raise OSError("download failed https://secret.example/x?token=abc")

    monkeypatch.setattr(tv_models, "resnet18", boom)
    with pytest.raises(ImageTrainingError) as excinfo:
        build_model("resnet18", 2, pretrained=True,
                    pretrained_weights="ResNet18_Weights.IMAGENET1K_V1")
    assert "secret.example" not in str(excinfo.value)


def test_resume_requires_metadata_and_matching_split(tmp_path):
    from app.schemas.image_classification import ImageTrainingConfig
    from app.services.image_training import (
        ImageTrainingError,
        load_resume_checkpoint,
    )

    path = tmp_path / "resume.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ImageTrainingError, match="metadata is missing"):
        load_resume_checkpoint(path, config=ImageTrainingConfig(),
                               class_names=["a", "b"])


def test_benchmark_candidates_honest_without_pretrained():
    from types import SimpleNamespace

    from app.services import image_automl_service as automl

    session = SimpleNamespace(dataset_meta={})
    meta = SimpleNamespace(
        total_images=100, classes=[SimpleNamespace(name="a"),
                                   SimpleNamespace(name="b")],
        class_names=["a", "b"], imbalance_ratio=1.0,
        dataset_fingerprint="0" * 64)
    import unittest.mock as mock

    with mock.patch.object(automl, "parse_dataset_meta", return_value=meta):
        plain = automl.recommend_candidates(session, epochs=999)
        pre = automl.recommend_candidates(session, pretrained=True)
    assert all(c["config"]["training_mode"] == "fine_tuning"
               for c in plain["candidates"])
    assert all(not c["config"]["pretrained"] for c in plain["candidates"])
    assert plain["budget"]["clamped"] is True
    assert all(c["config"]["pretrained"] for c in pre["candidates"])
    assert any(c["config"]["training_mode"] == "transfer"
               for c in pre["candidates"])


def test_onnx_export_verified_against_version_and_checkpoint(tmp_path):
    import hashlib
    import json as json_module

    from app.services.image_onnx_service import read_verified_export

    path = tmp_path / "model-v1.onnx"
    path.write_bytes(b"onnx-bytes")
    sidecar = {
        "model_version_id": "v1", "checkpoint_sha256": "a" * 64,
        "sha256": hashlib.sha256(b"onnx-bytes").hexdigest(),
        "size_bytes": len(b"onnx-bytes"),
    }
    path.with_suffix(".json").write_text(json_module.dumps(sidecar))
    assert read_verified_export(
        path, model_version_id="v1", checkpoint_sha256="a" * 64)
    # Checkpoint replaced -> stale export is not downloadable.
    assert read_verified_export(
        path, model_version_id="v1", checkpoint_sha256="b" * 64) is None
    assert read_verified_export(
        path, model_version_id="v2", checkpoint_sha256="a" * 64) is None


# CR3-20/21/22/28
def test_build_plan_config_accepts_preference():
    from types import SimpleNamespace
    import unittest.mock as mock

    from app.services import image_agent_service as svc

    session = SimpleNamespace(modality="image", dataset_meta={}, id="s1")
    meta = SimpleNamespace(
        total_images=100, classes=[SimpleNamespace(name="a", count=50),
                                   SimpleNamespace(name="b", count=50)],
        class_names=["a", "b"], imbalance_ratio=1.0,
        dimensions=SimpleNamespace(mean_width=200),
        dataset_fingerprint="0" * 64)
    with mock.patch.object(svc, "parse_dataset_meta", return_value=meta), \
            mock.patch.object(svc, "snapshot_config", side_effect=lambda s, c: c):
        config = svc.build_plan_config(session, {"preference": "speed"})
    assert config.architecture == "mobilenet_v3_small"
    assert config.training_mode == "fine_tuning"  # no frozen random backbone


def test_planning_explanation_and_multi_intent():
    from app.agents.pipeline_agent.planning import prepare_request_plan

    plan = prepare_request_plan(
        session_id="s", user_message="explain what a notebook is")
    assert "generate_report" not in plan.allowed_tools
    plan = prepare_request_plan(
        session_id="s", user_message="what is gradcam?", modality="image")
    assert plan.allowed_tools == frozenset({"explain_image_results"})
    plan = prepare_request_plan(
        session_id="s",
        user_message="train an image model and generate a report",
        modality="image")
    assert "generate_report" in plan.allowed_tools
    assert "propose_image_training_plan" in plan.allowed_tools


def test_tool_argument_bounds_enforced():
    from app.agents.pipeline_agent.tools import (
        ToolValidationError,
        validate_tool_arguments,
    )

    with pytest.raises(ToolValidationError):
        validate_tool_arguments(
            "propose_image_training_plan",
            {"preference": "speed", "epochs": 99999})
    with pytest.raises(ToolValidationError):
        validate_tool_arguments("load_from_kaggle", {"kaggle_ref": "x" * 5000})


def test_agent_response_image_queued_and_provider_links():
    from app.services.agent_response import (
        build_agent_user_response,
        sanitize_agent_text,
    )

    response = build_agent_user_response(
        run_status="completed",
        tool_results=[{
            "name": "start_image_training", "success": True,
            "result": {"status": "queued", "training_run_id": "11111111-1111-1111-1111-111111111111"},
        }],
        session_id="22222222-2222-2222-2222-222222222222", run_id="33333333-3333-3333-3333-333333333333")
    assert response.outcome == "completed"
    assert any("queued" in a for a in response.achievements)
    assert response.results
    text = sanitize_agent_text(
        "Open https://colab.research.google.com/drive/abc and "
        "https://evil.example/x?token=secret")
    assert "colab.research.google.com" in text
    assert "evil.example" not in text


def test_executor_session_dir_containment():
    from app.agents.pipeline_agent.executor import _session_dir
    with pytest.raises(ValueError):
        _session_dir("../../etc")
    with pytest.raises(ValueError):
        _session_dir("a/b")


def test_handoff_encryption_context_and_mask():
    from cryptography.fernet import Fernet
    from app.config.settings import settings
    from app.services import notebook_handoff as nh
    old = settings.NOTEBOOK_HANDOFF_ENCRYPTION_KEY
    settings.NOTEBOOK_HANDOFF_ENCRYPTION_KEY = Fernet.generate_key().decode()
    try:
        enc = nh._encrypt_secret("tok", context="u1:kaggle_api_token")
        assert nh._decrypt_secret(enc[0], enc[1], context="u1:kaggle_api_token") == "tok"
        assert nh._decrypt_secret(enc[0], enc[1], context="u2:kaggle_api_token") is None
    finally:
        settings.NOTEBOOK_HANDOFF_ENCRYPTION_KEY = old
    assert nh._masked_hint("eban@example.com") == "e***@example.com"


def test_sanitize_refuses_truncation_and_scrubs_signed_url():
    from app.core.portable_notebook import PortableNotebookError, sanitize_recorded
    with pytest.raises(PortableNotebookError):
        sanitize_recorded({"x": "a" * 2001})
    out = sanitize_recorded({"note": "https://x.test/f?X-Amz-Signature=abc123"})
    assert "abc123" not in out["note"]


def test_image_notebook_generated_guards():
    from app.core.portable_notebook import build_image_portable_notebook
    recorded = {"task_type": "image_classification", "config": {
        "class_names": ["a", "b"], "architecture": "resnet18"},
        "dataset": {"dataset_fingerprint": "f" * 64}, "seed": 1}
    nb = build_image_portable_notebook(environment="download", run_id="r<1>`x",
                                       recorded=recorded)
    text = "\n".join("".join(c.get("source", [])) if isinstance(c.get("source"), list)
                     else str(c.get("source", "")) for c in nb["cells"])
    assert "MELYRON_ALLOW_FINGERPRINT_MISMATCH" in text
    assert "_extract_zip_safely" in text and "labels.csv" in text
    assert "r<1>" not in text.split("Run ID:")[1].split("\n")[0]


def test_kaggle_extract_collisions(tmp_path):
    import zipfile as _zip
    from app.core.connectors.kaggle import KaggleDownloadError, _safe_extract_zip
    archive = tmp_path / "a.zip"
    with _zip.ZipFile(archive, "w") as zf:
        zf.writestr("Data.csv", "a")
        zf.writestr("data.csv", "b")
    with pytest.raises(KaggleDownloadError):
        _safe_extract_zip(archive, tmp_path / "out")
    archive2 = tmp_path / "b.zip"
    with _zip.ZipFile(archive2, "w") as zf:
        zf.writestr("x", "a")
        zf.writestr("x/y.csv", "b")
    with pytest.raises(KaggleDownloadError):
        _safe_extract_zip(archive2, tmp_path / "out2")


def test_uci_image_import_metadata_only(monkeypatch):
    from app.services import image_import_service as svc
    called = {}
    def fake_metadata(parsed):
        called["metadata"] = True
        return {"uci_id": 1, "name": "Imgs",
                "data_url": "https://archive.ics.uci.edu/static/public/1/imgs.zip?token=x"}
    monkeypatch.setattr("app.core.uci_import.fetch_uci_metadata", fake_metadata)
    with pytest.raises(Exception) as exc:
        svc.create_image_session_from_uci(None, user_id="u", name="n", reference="1")
    assert called.get("metadata") is True
    assert "ZIP" in str(exc.value)  # query string rejected
