"""Worker supervisor crash cap / health log + startup reconciliation.

The supervisor must not crash-loop a worker/beat child forever on a
machine with no visible console, its lifecycle must be answerable
from <data-dir>/logs/supervisor.log, and orphaned broker work from
the previous session must be reconciled at startup instead of
waiting for beat's first scheduled maintenance pass.
"""
from __future__ import annotations

import json
import os

import pytest

import desktop_entry
from app.config.settings import desktop_profile_defaults, settings


@pytest.fixture(autouse=True)
def _restore_environ():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


class _FakeProcess:
    _next_pid = 10_000

    def __init__(self, returncode=None):
        _FakeProcess._next_pid += 1
        self.pid = _FakeProcess._next_pid
        self.returncode = returncode
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def _crashing_supervisor(spawned, **kwargs):
    def spawn(spec):
        process = _FakeProcess()
        spawned.append(process)
        return process

    return desktop_entry.ChildSupervisor(
        [
            desktop_entry.ChildSpec(
                "light-worker",
                ("worker",),
                role="light-worker",
                queues=("light", "imports", "agent"),
                profile="light",
                pool="threads",
                concurrency=2,
            )
        ],
        spawn_fn=spawn,
        clock=lambda: 0.0,
        **kwargs,
    )


def _drive_crashes(supervisor, spawned, *, start=0.0, count=20):
    """Kill every spawned child immediately; advance past backoffs."""
    now = start
    for _ in range(count):
        if spawned and spawned[-1].returncode is None:
            spawned[-1].returncode = 1
        supervisor.poll_once(now=now)
        now += 31.0  # past the capped backoff, inside any cooldown
        supervisor.poll_once(now=now)
    return now


def test_supervisor_crash_cap_gives_up_then_retries_after_cooldown():
    spawned = []
    supervisor = _crashing_supervisor(
        spawned, max_restarts=3, give_up_cooldown_seconds=300.0
    )
    supervisor.start_all()
    # 4 crashes: initial + 3 restarts all die unstably; the 4th
    # failure exceeds max_restarts=3 and engages the cap. (Driving
    # further would cross the 300s cooldown and half-open retry.)
    now = _drive_crashes(supervisor, spawned, count=4)

    health = supervisor.health()["light-worker"]
    assert health["gave_up"] is True
    assert health["running"] is False
    assert health["last_returncode"] == 1
    # Initial spawn + max_restarts restarts, then the cap stops the
    # loop no matter how often the monitor polls inside the cooldown.
    assert len(spawned) == 1 + 3
    for step in range(5):
        supervisor.poll_once(now=now + step)
    assert len(spawned) == 4

    # Half-open retry once the cooldown expires, with a fresh budget.
    supervisor.poll_once(now=health["next_restart_at"])
    assert len(spawned) == 5
    health = supervisor.health()["light-worker"]
    assert health["gave_up"] is False
    assert health["running"] is True
    assert health["restarts"] == 0
    supervisor.stop()
    assert spawned[-1].terminated


def test_supervisor_spawn_failures_also_hit_the_cap():
    attempts = []

    def spawn(spec):
        attempts.append(spec.name)
        raise OSError("frozen binary blocked")

    supervisor = desktop_entry.ChildSupervisor(
        [desktop_entry.ChildSpec("beat", ("beat",))],
        spawn_fn=spawn,
        clock=lambda: 0.0,
        max_restarts=2,
        give_up_cooldown_seconds=300.0,
    )
    supervisor.start_all()  # failure 1, retry in 1s
    supervisor.poll_once(now=1.0)  # failure 2, retry in 2s
    supervisor.poll_once(now=3.0)  # failure 3 > cap: gave up
    assert supervisor.health()["beat"]["gave_up"] is True
    supervisor.poll_once(now=100.0)  # inside cooldown: no new attempt
    assert len(attempts) == 3
    supervisor.poll_once(now=303.0)  # cooldown over: half-open retry
    assert len(attempts) == 4


def test_supervisor_spawn_failure_is_logged_as_its_own_event(tmp_path):
    log_path = tmp_path / "supervisor.log"

    def spawn(spec):
        raise OSError("frozen binary blocked")

    supervisor = desktop_entry.ChildSupervisor(
        [
            desktop_entry.ChildSpec(
                "beat",
                ("beat",),
                role="beat",
                queues=("light",),
                profile="beat",
                schedule="maintenance.run",
            )
        ],
        spawn_fn=spawn,
        clock=lambda: 0.0,
        health_log_path=log_path,
    )
    supervisor.start_all()
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [event["event"] for event in events] == [
        "spawn_failed",
        "restart_scheduled",
    ]
    assert events[0]["schedule"] == "maintenance.run"
    assert "frozen binary blocked" in events[0]["failure_reason"]


def test_supervisor_stable_run_resets_crash_budget():
    spawned = []
    supervisor = _crashing_supervisor(
        spawned, max_restarts=2, stable_seconds=60.0,
        give_up_cooldown_seconds=300.0,
    )
    supervisor.start_all()
    spawned[-1].returncode = 1
    supervisor.poll_once(now=1.0)  # unstable failure 1
    supervisor.poll_once(now=2.0)  # restart
    spawned[-1].returncode = 1
    supervisor.poll_once(now=3.0)  # unstable failure 2
    supervisor.poll_once(now=5.0)  # restart
    # This run stays up past stable_seconds before dying: the budget
    # resets, so the death is failure 1 again, not a give-up.
    spawned[-1].returncode = 1
    supervisor.poll_once(now=200.0)
    health = supervisor.health()["light-worker"]
    assert health["gave_up"] is False
    assert health["restarts"] == 1
    supervisor.stop()


def test_supervisor_health_log_events_and_rotation(tmp_path, monkeypatch):
    log_path = tmp_path / "logs" / "supervisor.log"
    spawned = []
    supervisor = _crashing_supervisor(
        spawned, max_restarts=1, give_up_cooldown_seconds=300.0,
        health_log_path=log_path,
    )
    supervisor.start_all()
    _drive_crashes(supervisor, spawned, count=4)
    supervisor.stop()

    events = [
        json.loads(line) for line in log_path.read_text().splitlines()
    ]
    kinds = [event["event"] for event in events]
    assert kinds[0] == "started"
    assert "exited" in kinds
    assert "restart_scheduled" in kinds
    assert "gave_up" in kinds
    assert kinds[-1] == "stopped"
    started = [event for event in events if event["event"] == "started"]
    assert started[0]["pid"] > 0
    assert started[0]["role"] == "light-worker"
    assert started[0]["queues"] == ["light", "imports", "agent"]
    assert started[0]["profile"] == "light"
    assert started[0]["pool"] == "threads"
    assert started[0]["concurrency"] == 2
    assert started[0]["recovered"] is False
    assert any(event["recovered"] is True for event in started[1:])
    exited = next(event for event in events if event["event"] == "exited")
    assert exited["pid"] == started[0]["pid"]
    assert exited["failure_reason"] == "exited"
    assert exited["restart_count"] == exited["restarts"]
    gave_up = next(e for e in events if e["event"] == "gave_up")
    assert gave_up["child"] == "light-worker"
    assert gave_up["gave_up"] is True
    assert gave_up["returncode"] == 1
    assert gave_up["retry_in_seconds"] == 300.0
    assert all("ts" in event for event in events)

    # Rotation: an oversized log is moved to .1, never grown unbounded.
    monkeypatch.setattr(desktop_entry, "_HEALTH_LOG_MAX_BYTES", 10)
    supervisor2 = _crashing_supervisor([], health_log_path=log_path)
    supervisor2.start_all()
    supervisor2.stop()
    assert (tmp_path / "logs" / "supervisor.log.1").exists()
    assert log_path.stat().st_size < 10_000


def test_supervisor_health_log_failure_never_breaks_supervision(tmp_path):
    # A directory where the log file should be: every write fails.
    log_path = tmp_path / "supervisor.log"
    log_path.mkdir()
    spawned = []
    supervisor = _crashing_supervisor(spawned, health_log_path=log_path)
    supervisor.start_all()
    spawned[-1].returncode = 1
    supervisor.poll_once(now=1.0)
    supervisor.poll_once(now=2.0)
    assert len(spawned) == 2  # restarted despite the broken log
    supervisor.stop()


# --- startup reconciliation -----------------------------------------------


def test_startup_reconciliation_noop_off_desktop(monkeypatch):
    from app.services.desktop_reconciliation import run_startup_reconciliation

    monkeypatch.setattr(settings, "ENVIRONMENT", "test")
    assert run_startup_reconciliation() == {"skipped": "not_desktop"}


def _set_desktop_settings(monkeypatch, tmp_path):
    for key, value in desktop_profile_defaults(tmp_path, port=54321).items():
        monkeypatch.setattr(settings, key, value)
    monkeypatch.setattr(settings, "DEPLOYMENT_MODE", "auto")


def test_startup_reconciliation_runs_pass_on_desktop(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db.base import Base
    from app.services.desktop_reconciliation import run_startup_reconciliation

    _set_desktop_settings(monkeypatch, tmp_path)
    engine = create_engine(f"sqlite:///{tmp_path}/main.db")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    try:
        summary = run_startup_reconciliation(db)
    finally:
        db.close()
        engine.dispose()
    # No broker/results/state files yet: a clean, empty pass.
    assert summary["broker"] == {
        "pruned": 0, "restored": 0, "duplicates_pruned": 0,
    }
    assert summary["runs"] == {"reconciled": 0, "lost_failed": 0}


def test_startup_reconciliation_failure_is_deferred_not_raised(
    tmp_path, monkeypatch
):
    from app.services import desktop_reconciliation

    _set_desktop_settings(monkeypatch, tmp_path)

    def boom(db, *, now=None):
        raise RuntimeError("broker locked")

    monkeypatch.setattr(
        desktop_reconciliation, "reconcile_desktop_broker", boom
    )
    assert desktop_reconciliation.run_startup_reconciliation(db=object()) == {
        "error": "RuntimeError"
    }


def test_smoke_light_task_uses_real_broker_contract(tmp_path):
    calls = []

    class _Result:
        status = "SUCCESS"

        def get(self, *, timeout, propagate):
            calls.append(("get", timeout, propagate))
            return {"status": "disabled_desktop"}

    class _Celery:
        def send_task(self, name, *, task_id, queue):
            calls.append(("send", name, task_id, queue))
            return _Result()

    result = desktop_entry.smoke_light_task(
        tmp_path,
        54321,
        timeout_seconds=17,
        celery_app=_Celery(),
    )
    assert result["queue"] == "light"
    assert result["status"] == "SUCCESS"
    assert result["result"] == {"status": "disabled_desktop"}
    assert calls[0][0:2] == ("send", "maintenance.dispatch_email_outbox")
    assert calls[0][2] == result["task_id"]
    assert calls[0][3] == "light"
    assert calls[1] == ("get", 17, True)


def test_smoke_light_task_rejects_unexpected_result(tmp_path):
    class _Result:
        status = "SUCCESS"

        def get(self, *, timeout, propagate):
            return {"status": "sent"}

    class _Celery:
        def send_task(self, name, *, task_id, queue):
            return _Result()

    with pytest.raises(RuntimeError, match="unexpected result"):
        desktop_entry.smoke_light_task(
            tmp_path, 54321, celery_app=_Celery()
        )
