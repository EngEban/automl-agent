from fastapi.testclient import TestClient

from app.main import app


def test_liveness_and_request_id():
    response = TestClient(app).get("/health", headers={"x-request-id": "test-123"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "test-123"
