from app.services.rate_limit import check_rate_limit, limit_for_path


class FakeRedis:
    def __init__(self):
        self.counts = {}

    def incr(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def expire(self, key, seconds):
        return True


def test_auth_and_expensive_paths_are_limited():
    assert limit_for_path("/api/auth/login", "POST") is not None
    assert limit_for_path("/api/auth/password-reset/request", "POST") is not None
    assert limit_for_path("/api/health", "GET") is None


def test_remote_import_and_provider_test_paths_are_limited():
    # Regression: markers named non-existent routes, leaving the most
    # expensive import/provider endpoints without any rate limit.
    for path in (
        "/api/sessions",
        "/api/sessions/url-preview",
        "/api/sessions/uci-preview",
        "/api/sessions/uci-import",
        "/api/sessions/kaggle",
        "/api/sessions/abc/feature-analysis",
        "/api/analysis/analyze/upload",
        "/api/analysis/analyze/url",
        "/api/settings/ai-providers/profiles/abc/test-connection",
    ):
        assert limit_for_path(path, "POST") is not None, path
    # Ordinary session mutations stay unlimited.
    assert limit_for_path("/api/sessions/abc/archive", "POST") is None


def test_fixed_window_blocks_after_limit(monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MINUTE", 2)
    redis = FakeRedis()
    assert check_rate_limit(path="/api/auth/login", method="POST", client_id="1.2.3.4", client=redis)
    assert check_rate_limit(path="/api/auth/login", method="POST", client_id="1.2.3.4", client=redis)
    assert not check_rate_limit(path="/api/auth/login", method="POST", client_id="1.2.3.4", client=redis)
