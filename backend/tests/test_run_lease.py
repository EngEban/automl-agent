from __future__ import annotations

import threading

import pytest

from app.services.run_lease import (
    RunExecutionLease,
    finish_execution_lease,
    inspect_execution_lease,
    register_execution_lease,
    renew_execution_lease,
)


class FakeRedis:
    """Small deterministic Redis script double for lease lifecycle tests."""

    def __init__(self):
        self.records = {}
        self.now_ms = 1_000_000
        self.renewals = 0
        self.fail_renewals = 0
        self.renewed = threading.Event()
        self.lock = threading.Lock()

    def _valid_heartbeat(self, value):
        try:
            heartbeat = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if str(heartbeat) != str(value) or heartbeat <= 0 or heartbeat > self.now_ms:
            return None
        return heartbeat

    def eval(self, script, _key_count, key, *args):
        with self.lock:
            self.now_ms += 1
            record = self.records.get(key)
            if "run-lease-register-v1" in script:
                attempt_id, task_id, lease_ms, _retention = args
                if record:
                    if not record.get("attempt_id"):
                        return 0
                    if record["attempt_id"] == attempt_id:
                        return 0
                    if record["state"] == "active":
                        heartbeat = self._valid_heartbeat(record.get("heartbeat_ms"))
                        if heartbeat is None or self.now_ms - heartbeat < int(lease_ms):
                            return 0
                    elif record["state"] not in {"abandoned", "finished"}:
                        return 0
                self.records[key] = {
                    "attempt_id": attempt_id,
                    "task_id": task_id,
                    "state": "active",
                    "heartbeat_ms": self.now_ms,
                }
                return 1

            if "run-lease-renew-v1" in script:
                if self.fail_renewals:
                    self.fail_renewals -= 1
                    raise ConnectionError("temporary fake Redis failure")
                attempt_id, task_id, lease_ms, _retention = args
                if not record or (
                    record["attempt_id"], record["task_id"], record["state"]
                ) != (attempt_id, task_id, "active"):
                    return 0
                heartbeat = self._valid_heartbeat(record.get("heartbeat_ms"))
                if heartbeat is None:
                    return 0
                if self.now_ms - heartbeat >= int(lease_ms):
                    record["state"] = "abandoned"
                    return 0
                record["heartbeat_ms"] = self.now_ms
                self.renewals += 1
                self.renewed.set()
                return 1

            if "run-lease-finish-v1" in script:
                attempt_id, task_id, _retention = args
                if not record or (
                    record["attempt_id"], record["task_id"], record["state"]
                ) != (attempt_id, task_id, "active"):
                    return 0
                record["state"] = "finished"
                return 1

            if "run-lease-inspect-v1" in script:
                task_id, expected_attempt, lease_ms, _retention = args
                if not record:
                    return [b"missing", b""]
                if not record.get("attempt_id"):
                    return [b"unknown", b""]
                if (
                    record["task_id"] != task_id
                    or (expected_attempt and record["attempt_id"] != expected_attempt)
                ):
                    return [b"unknown", b""]
                if record["state"] == "active":
                    heartbeat = self._valid_heartbeat(record.get("heartbeat_ms"))
                    if heartbeat is None:
                        return [b"unknown", b""]
                    if self.now_ms - heartbeat < int(lease_ms):
                        return [b"active", record["attempt_id"].encode()]
                    record["state"] = "abandoned"
                    return [b"expired", record["attempt_id"].encode()]
                if record["state"] == "abandoned":
                    return [b"expired", record["attempt_id"].encode()]
                if record["state"] == "finished":
                    return [b"finished", record["attempt_id"].encode()]
                return [b"unknown", b""]

            raise AssertionError("Unknown Redis script")


def test_active_worker_renews_lease_on_its_own_thread():
    redis = FakeRedis()
    lease = RunExecutionLease(
        "run-1", "task-1", "attempt-1", client=redis,
        heartbeat_seconds=0.01, lease_seconds=0.1,
    )

    assert lease.acquire() is True
    lease.start_heartbeat()
    try:
        assert redis.renewed.wait(1)
        assert redis.renewals >= 1
        assert inspect_execution_lease(
            "run-1", "task-1", "attempt-1", client=redis, lease_seconds=0.1
        ).state == "active"
    finally:
        lease.close()

    assert inspect_execution_lease(
        "run-1", "task-1", "attempt-1", client=redis, lease_seconds=0.1
    ).state == "finished"


def test_expired_worker_lease_is_fenced_after_heartbeat_stops():
    redis = FakeRedis()
    assert register_execution_lease(
        "run-2", "task-2", "attempt-old", client=redis, lease_seconds=0.1
    ) is True
    redis.now_ms += 101

    status = inspect_execution_lease(
        "run-2", "task-2", "attempt-old", client=redis, lease_seconds=0.1
    )

    assert status.state == "expired"
    assert renew_execution_lease(
        "run-2", "task-2", "attempt-old", client=redis, lease_seconds=0.1
    ) is False


def test_old_attempt_cannot_renew_or_clear_a_newer_lease():
    redis = FakeRedis()
    assert register_execution_lease(
        "run-3", "task-3", "attempt-old", client=redis, lease_seconds=0.1
    ) is True
    redis.now_ms += 101
    assert register_execution_lease(
        "run-3", "task-3", "attempt-new", client=redis, lease_seconds=0.1
    ) is True

    assert renew_execution_lease(
        "run-3", "task-3", "attempt-old", client=redis, lease_seconds=0.1
    ) is False
    assert finish_execution_lease(
        "run-3", "task-3", "attempt-old", client=redis, lease_seconds=0.1
    ) is False
    current = inspect_execution_lease(
        "run-3", "task-3", "attempt-new", client=redis, lease_seconds=0.1
    )
    assert current.state == "active"
    assert current.attempt_id == "attempt-new"


@pytest.mark.parametrize("heartbeat", [None, "not-a-timestamp", 0, -1, 1_000_100, "1000000.5"])
def test_invalid_active_heartbeat_is_unknown_and_cannot_be_replaced(heartbeat):
    redis = FakeRedis()
    assert register_execution_lease(
        "run-invalid-heartbeat", "task-1", "attempt-1", client=redis, lease_seconds=0.1
    ) is True
    record = redis.records["automl:run-execution-lease:run-invalid-heartbeat"]
    if heartbeat is None:
        record.pop("heartbeat_ms")
    else:
        record["heartbeat_ms"] = heartbeat

    status = inspect_execution_lease(
        "run-invalid-heartbeat", "task-1", "attempt-1", client=redis, lease_seconds=0.1
    )
    assert status.state == "unknown"
    assert renew_execution_lease(
        "run-invalid-heartbeat", "task-1", "attempt-1", client=redis, lease_seconds=0.1
    ) is False
    assert register_execution_lease(
        "run-invalid-heartbeat", "task-2", "attempt-2", client=redis, lease_seconds=0.1
    ) is False
    assert record["state"] == "active"


def test_unknown_lease_state_cannot_authorize_replacement():
    redis = FakeRedis()
    assert register_execution_lease(
        "run-unknown-state", "task-1", "attempt-1", client=redis, lease_seconds=0.1
    ) is True
    record = redis.records["automl:run-execution-lease:run-unknown-state"]
    record["state"] = "unexpected"

    status = inspect_execution_lease(
        "run-unknown-state", "task-1", "attempt-1", client=redis, lease_seconds=0.1
    )
    assert status.state == "unknown"
    assert register_execution_lease(
        "run-unknown-state", "task-2", "attempt-2", client=redis, lease_seconds=0.1
    ) is False


def test_partial_lease_record_is_unknown_not_missing():
    redis = FakeRedis()
    key = "automl:run-execution-lease:run-partial"
    redis.records[key] = {
        "task_id": "task-1",
        "state": "active",
        "heartbeat_ms": redis.now_ms,
    }

    status = inspect_execution_lease(
        "run-partial", "task-1", None, client=redis, lease_seconds=0.1
    )
    assert status.state == "unknown"
    assert register_execution_lease(
        "run-partial", "task-2", "attempt-2", client=redis, lease_seconds=0.1
    ) is False


def test_transient_redis_outage_does_not_permanently_stop_heartbeat():
    redis = FakeRedis()
    lease = RunExecutionLease(
        "run-4", "task-4", "attempt-4", client=redis,
        heartbeat_seconds=0.01, lease_seconds=0.2,
    )
    assert lease.acquire() is True
    redis.fail_renewals = 1
    lease.start_heartbeat()
    try:
        assert redis.renewed.wait(1)
        assert lease.lost is False
        assert redis.renewals >= 1
    finally:
        lease.close()
