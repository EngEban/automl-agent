"""Gate 8: Docker integration, CSRF & PDF E2E.

Docker is unavailable in this environment, so compose/Dockerfile
contracts are asserted statically here and live-verified by the CI
docker/e2e jobs. CSRF behavior itself is covered by test_csrf_http.py.

PR #45 resolution note: the audit line (INF-H5/H6, INF-M7/M12)
already carries real healthchecks, so these assertions follow that
version: /ready (not /health) on the API stage only, pool-proving worker_healthcheck.py destination-pinned to
celery@$HOSTNAME (INF-LOW, supersedes shell ping/grep), a beat heartbeat-file check, and a frontend that starts
without waiting for a healthy backend. The staged-HTML cleanup on
success is likewise already present, kept on failure so acks_late
redelivery stays possible.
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
    stages = {}
    for chunk in dockerfile.split("\nFROM ")[1:]:
        header = chunk.splitlines()[0]
        stages[header.rsplit(" AS ", 1)[-1].strip()] = "\n".join(
            line for line in chunk.splitlines()
            if not line.lstrip().startswith("#")
        )
    # The shared base must not carry an HTTP healthcheck: workers and
    # beat serve no HTTP and would report unhealthy forever.
    for name in ("runtime-base", "runtime-worker", "runtime-worker-light",
                 "runtime-beat"):
        assert "HEALTHCHECK" not in stages[name], name
    assert "HEALTHCHECK" in stages["runtime"]
    assert "127.0.0.1:8000/ready" in stages["runtime"]


def test_backend_compose_healthcheck_uses_readiness() -> None:
    backend = _service_block(_compose(), "backend")
    assert backend.count("healthcheck:") == 1
    assert "127.0.0.1:8000/ready" in backend


def test_workers_and_beat_have_real_healthchecks() -> None:
    compose = _compose()
    for worker in ("autodata-worker", "autodata-worker-light"):
        block = _service_block(compose, worker)
        assert block.count("healthcheck:") == 1
        # INF-LOW: pool-proving script, destination-pinned to this
        # container's own worker (celery@$HOSTNAME) inside the
        # script; no shell ping/grep pipe to break under pipefail.
        assert "scripts/worker_healthcheck.py" in block
        code = "\n".join(
            line for line in block.splitlines()
            if not line.lstrip().startswith("#")
        )
        assert "inspect ping" not in code
        assert "grep" not in code
    beat = _service_block(compose, "autodata-beat")
    assert beat.count("healthcheck:") == 1
    # Heartbeat-file liveness, not a /proc cmdline grep.
    assert "celerybeat-heartbeat" in beat
    assert "/proc" not in beat


def test_frontend_starts_without_waiting_for_healthy_backend() -> None:
    # INF-M7: the UI must serve (and show its own error state) even
    # while the backend is unhealthy.
    frontend = _service_block(_compose(), "frontend")
    assert "backend:" in frontend
    assert "condition: service_started" in frontend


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
