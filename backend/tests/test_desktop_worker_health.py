"""Worker health visibility: supervisor state -> /health -> UI.

A worker in the give-up cooldown must be visible outside
supervisor.log, without leaking pids/return codes on the
unauthenticated loopback health endpoint and without flipping the
API liveness status (the shell would restart-loop a live sidecar).
"""
from __future__ import annotations

import pytest

import desktop_entry
from app.config.settings import Settings
from app.services import worker_health
from app.services.desktop_launch import health_payload


@pytest.fixture(autouse=True)
def _clear_provider():
    worker_health.register_worker_health_provider(None)
    yield
    worker_health.register_worker_health_provider(None)


class _FakeProcess:
    _next_pid = 20_000

    def __init__(self):
        _FakeProcess._next_pid += 1
        self.pid = _FakeProcess._next_pid
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def _supervisor(spawned, **kwargs):
    def spawn(spec):
        process = _FakeProcess()
        spawned.append(process)
        return process

    return desktop_entry.ChildSupervisor(
        [desktop_entry.ChildSpec("training-worker", ("worker",))],
        spawn_fn=spawn,
        clock=lambda: 0.0,
        **kwargs,
    )


def test_supervisor_health_states_starting_running_restarting():
    spawned: list[_FakeProcess] = []
    supervisor = _supervisor(spawned)

    before = supervisor.health(now=0.0)["training-worker"]
    assert before["state"] == "starting"
    assert before["running"] is False
    assert before["retry_in_seconds"] is None

    supervisor.start_all()
    running = supervisor.health(now=1.0)["training-worker"]
    assert running["state"] == "running"
    assert running["running"] is True
    assert running["retry_in_seconds"] is None

    spawned[-1].returncode = 1
    supervisor.poll_once(now=2.0)
    restarting = supervisor.health(now=2.5)["training-worker"]
    assert restarting["state"] == "restarting"
    assert restarting["gave_up"] is False
    assert restarting["restarts"] == 1
    assert restarting["retry_in_seconds"] == pytest.approx(0.5)


def test_supervisor_health_gave_up_and_stopped_states():
    spawned: list[_FakeProcess] = []
    supervisor = _supervisor(
        spawned, max_restarts=1, give_up_cooldown_seconds=300.0
    )
    supervisor.start_all()
    now = 0.0
    for _ in range(3):
        if spawned and spawned[-1].returncode is None:
            spawned[-1].returncode = 1
        supervisor.poll_once(now=now)
        health = supervisor.health(now=now)["training-worker"]
        if health["gave_up"]:
            break
        now = health["next_restart_at"]
        supervisor.poll_once(now=now)

    gave_up = supervisor.health(now=now + 60.0)["training-worker"]
    assert gave_up["state"] == "gave_up"
    assert gave_up["gave_up"] is True
    assert gave_up["retry_in_seconds"] == pytest.approx(240.0)

    supervisor.stop()
    stopped = supervisor.health(now=now)["training-worker"]
    assert stopped["state"] == "stopped"


def test_public_snapshot_sanitizes_internal_fields():
    worker_health.register_worker_health_provider(
        lambda: {
            "training-worker": {
                "state": "gave_up",
                "running": False,
                "pid": 4242,
                "restarts": 9,
                "gave_up": True,
                "last_returncode": 1,
                "next_restart_at": 123456.0,
                "retry_in_seconds": 240.04,
            }
        }
    )
    public = worker_health.public_worker_health()
    assert public == {
        "training-worker": {
            "state": "gave_up",
            "running": False,
            "gave_up": True,
            "restarts": 9,
            "retry_in_seconds": 240.0,
        }
    }
    assert worker_health.workers_degraded(public) is True


def test_public_snapshot_none_without_provider_or_on_error():
    assert worker_health.public_worker_health() is None

    def broken():
        raise RuntimeError("boom")

    worker_health.register_worker_health_provider(broken)
    assert worker_health.public_worker_health() is None


def _desktop_settings() -> Settings:
    return Settings(
        ENVIRONMENT="desktop",
        MELYRON_DESKTOP_LAUNCH_SECRET="a" * 64,
        MELYRON_DESKTOP_INSTANCE_ID="b" * 32,
    )


def test_health_payload_carries_workers_but_stays_healthy():
    worker_health.register_worker_health_provider(
        lambda: {
            "light-worker": {
                "state": "gave_up",
                "running": False,
                "pid": 4242,
                "restarts": 9,
                "gave_up": True,
                "retry_in_seconds": 120.0,
            },
            "beat": {
                "state": "running",
                "running": True,
                "pid": 4243,
                "restarts": 0,
                "gave_up": False,
                "retry_in_seconds": None,
            },
        }
    )
    payload = health_payload(_desktop_settings(), "0.1.0", None)
    # Liveness must not flip: the shell would treat a live sidecar
    # as hung and restart-loop it over a down worker.
    assert payload["status"] == "healthy"
    assert payload["workers_degraded"] is True
    assert payload["workers"]["light-worker"]["state"] == "gave_up"
    assert "pid" not in payload["workers"]["light-worker"]
    assert payload["workers"]["beat"]["state"] == "running"


def test_health_payload_without_provider_has_no_workers_field():
    payload = health_payload(_desktop_settings(), "0.1.0", None)
    assert payload["status"] == "healthy"
    assert "workers" not in payload
    assert "workers_degraded" not in payload
