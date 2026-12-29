from app.services.rate_limit import check_rate_limit, limit_for_path


class FakeRedis:
    """Sorted-set fake for the sliding-window Lua contract (L-02)."""

    def __init__(self):
        self.buckets = {}

    def eval(self, _script, _numkeys, key, now, window, limit, _member):
        bucket = [t for t in self.buckets.get(key, []) if t > now - window]
        if len(bucket) >= limit:
            self.buckets[key] = bucket
            return [0, max(1, int(bucket[0] + window - now) + 1)]
        bucket.append(now)
        self.buckets[key] = bucket
        return [1, 0]

    def delete(self, *names):
        for name in names:
            self.buckets.pop(name, None)
        return len(names)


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
    # Ordinary session mutations get the default mutation ceiling
    # (BE-10), not the expensive limit and not unlimited.
    from app.config.settings import settings

    assert (
        limit_for_path("/api/sessions/abc/archive", "POST")
        == settings.RATE_LIMIT_MUTATION_PER_MINUTE
    )


def test_sliding_window_blocks_after_limit(monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MINUTE", 2)
    redis = FakeRedis()
    assert check_rate_limit(path="/api/auth/login", method="POST", client_id="1.2.3.4", client=redis)
    assert check_rate_limit(path="/api/auth/login", method="POST", client_id="1.2.3.4", client=redis)
    assert not check_rate_limit(path="/api/auth/login", method="POST", client_id="1.2.3.4", client=redis)
