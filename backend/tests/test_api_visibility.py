from fastapi.testclient import TestClient

from app.main import app


def test_security_headers_are_present():
    response = TestClient(app).get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


def test_agent_tools_require_authentication():
    response = TestClient(app).get("/api/health/agent/tools")
    assert response.status_code in {401, 403}
