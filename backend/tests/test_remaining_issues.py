import pytest
from app.config.settings import Settings, validate_security_settings
from app.services.image_training import ImageTrainingError, build_model, KNOWN_PRETRAINED_WEIGHTS

def test_remote_open_registration_requires_opt_in():
    cfg = Settings(ENVIRONMENT="production", REGISTRATION_MODE="open", ALLOW_PUBLIC_REGISTRATION=False)
    with pytest.raises(RuntimeError, match="ALLOW_PUBLIC_REGISTRATION"):
        validate_security_settings(cfg)

def test_default_registration_closed():
    # Field default (test env explicitly opens registration in conftest).
    assert Settings.model_fields["REGISTRATION_MODE"].default == "closed"

def test_pretrained_missing_cache_no_silent_download(monkeypatch, tmp_path):
    monkeypatch.delenv("MELYRON_PRETRAINED_DOWNLOAD", raising=False)
    import torch
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    arch = next(iter(KNOWN_PRETRAINED_WEIGHTS))
    weights = next(iter(KNOWN_PRETRAINED_WEIGHTS[arch]))
    with pytest.raises(ImageTrainingError, match="not in the local cache"):
        build_model(arch, 2, pretrained=True, pretrained_weights=weights)

def test_train_from_scratch_explicit():
    arch = next(iter(KNOWN_PRETRAINED_WEIGHTS))
    model, info = build_model(arch, 2, pretrained=False)
    assert model is not None and info["requested"] is False
