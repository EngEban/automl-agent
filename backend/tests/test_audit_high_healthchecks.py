"""INF-H5/H6: unified healthchecks, real beat liveness."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def _compose():
    return yaml.safe_load((REPO / "docker/docker-compose.yml").read_text())


def test_backend_healthcheck_is_ready_not_health():
    backend = _compose()["services"]["backend"]
    test = " ".join(backend["healthcheck"]["test"])
    assert "/ready" in test
    frontend = _compose()["services"]["frontend"]
    # INF-M7 supersedes the H5 choice: service_started so the UI
    # serves (with its own error state) while the backend is
    # unhealthy instead of the whole stack looking down.
    assert frontend["depends_on"]["backend"]["condition"] == "service_started"


def test_beat_healthcheck_is_heartbeat_not_grep():
    beat = _compose()["services"]["autodata-beat"]
    test = " ".join(beat["healthcheck"]["test"])
    assert "grep" not in test and "/proc" not in test
    assert "heartbeat" in test
    assert "beat_with_heartbeat" in " ".join(
        beat["command"] if isinstance(beat["command"], list) else [beat["command"]]
    )


def test_worker_healthcheck_pings_own_worker():
    # INF-LOW supersedes the H5 shell ping: worker_healthcheck.py
    # destination-pins celery@$HOSTNAME itself and additionally
    # proves the prefork pool children are alive (inspect ping
    # alone is answered by the parent even with a dead pool).
    services = _compose()["services"]
    for name in ("autodata-worker", "autodata-worker-light"):
        test = services[name]["healthcheck"]["test"]
        assert test == ["CMD", "python", "scripts/worker_healthcheck.py"], name
    script = (REPO / "backend/scripts/worker_healthcheck.py").read_text()
    assert "os.environ.get" in script and "HOSTNAME" in script
    assert "inspect.ping()" in script and "inspect.stats()" in script
    assert "pid_alive" in script


def test_dockerfile_healthcheck_only_on_api_stage():
    dockerfile = (REPO / "docker/backend.Dockerfile").read_text()
    stages = {}
    for chunk in dockerfile.split("\nFROM ")[1:]:
        header = chunk.splitlines()[0]
        name = header.rsplit(" AS ", 1)[-1].strip()
        stages[name] = chunk
    for name in ("runtime-base", "runtime-worker", "runtime-beat"):
        body = "\n".join(
            line for line in stages[name].splitlines()
            if not line.lstrip().startswith("#")
        )
        assert "HEALTHCHECK" not in body, name
    assert "HEALTHCHECK" in stages["runtime"]
    assert "/ready" in stages["runtime"]


def test_beat_scheduler_tick_touches_heartbeat(tmp_path, monkeypatch):
    monkeypatch.setenv("BEAT_HEARTBEAT_FILE", str(tmp_path / "hb"))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "beat_with_heartbeat", REPO / "backend/scripts/beat_with_heartbeat.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.touch_heartbeat()
    assert (tmp_path / "hb").is_file()
    assert module.heartbeat_fresh(max_age_seconds=60)
