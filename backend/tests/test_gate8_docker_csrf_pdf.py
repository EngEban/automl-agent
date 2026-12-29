"""Gate 8: Docker integration, CSRF & PDF E2E.

Docker is unavailable in this environment, so compose/Dockerfile
contracts are asserted statically here and live-verified by the CI
docker/e2e jobs. CSRF behavior itself is covered by test_csrf_http.py.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _compose() -> str:
    return (REPO / "docker/docker-compose.yml").read_text(encoding="utf-8")


def _service_block(compose: str, name: str) -> str:
    marker = f"\n  {name}:\n"
    start = compose.index(marker) + len(marker)
    rest = compose[start:]
    lines = []
    for line in rest.splitlines():
        if line.startswith("  ") and not line.startswith("    ") and line.strip():
            break
        lines.append(line)
    return "\n".join(lines)


def test_worker_image_does_not_inherit_http_healthcheck() -> None:
    dockerfile = (REPO / "docker/backend.Dockerfile").read_text(encoding="utf-8")
    base, _, stages = dockerfile.partition("FROM runtime-base AS runtime\n")
    # The shared base must not carry an HTTP healthcheck: workers and
    # beat serve no HTTP and would report unhealthy forever.
    assert "HEALTHCHECK" not in base
    runtime_stage, _, worker_stage = stages.partition(
        "FROM runtime-base AS runtime-worker"
    )
    assert "HEALTHCHECK" in runtime_stage
    assert "/health" in runtime_stage
    assert "HEALTHCHECK" not in worker_stage


def test_backend_compose_healthcheck_uses_readiness() -> None:
    backend = _service_block(_compose(), "backend")
    assert "healthcheck:" in backend
    assert "127.0.0.1:8000/ready" in backend


def test_workers_and_beat_have_real_healthchecks() -> None:
    compose = _compose()
    for worker in ("autodata-worker", "autodata-worker-light"):
        block = _service_block(compose, worker)
        assert "healthcheck:" in block
        assert "inspect ping" in block
        # Target this container's own worker, not any worker that
        # happens to answer the broadcast.
        assert "celery@$$HOSTNAME" in block  # $$ escapes compose interpolation
    beat = _service_block(compose, "autodata-beat")
    assert "healthcheck:" in beat
    assert "celerybeat" in beat


def test_frontend_waits_for_healthy_backend() -> None:
    frontend = _service_block(_compose(), "frontend")
    assert "backend:" in frontend
    assert "condition: service_healthy" in frontend


def test_pdf_worker_task_removes_staged_html(tmp_path, monkeypatch) -> None:
    """If the API process dies after dispatch, the worker still
    cleans up the staged report HTML (it contains user report data).
    """
    from app.config.settings import settings
    from app.tasks import report_tasks

    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "UPLOAD_DIR", storage / "uploads")
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(settings, "FIGURE_DIR", storage / "figures")
    monkeypatch.setattr(settings, "MODEL_DIR", storage / "models")

    html_path = storage / "report.render.html"
    html_path.write_text("<html>fixture</html>", encoding="utf-8")
    output_path = storage / "report.pdf"

    def fake_render(html, destination, report_label, reference):
        destination.write_bytes(b"%PDF-fixture")

    monkeypatch.setattr(
        "app.core.report_generator.render_pdf_local", fake_render
    )
    result = report_tasks.render_pdf_task.run(
        str(html_path), str(output_path), "label", "ref"
    )
    assert result["status"] == "ok"
    assert output_path.read_bytes() == b"%PDF-fixture"
    assert not html_path.exists()
