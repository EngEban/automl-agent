from app.core.model_selector import get_candidate_models
from app.config.settings import settings

def test_automatic_shortlist_is_bounded():
    for task in ("classification", "regression"):
        c = get_candidate_models(task, n_samples=1000)
        assert 0 < len(c) <= settings.MAX_CANDIDATE_MODELS
