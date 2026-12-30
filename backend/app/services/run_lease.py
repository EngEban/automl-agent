"""Execution leases for Celery run workers (Redis web, SQLite desktop).

The Lua scripts below are the web/cloud implementation. When the
active profile points REDIS_STATE_URL at SQLite (desktop), the same
operations run against app.services.state_store.SqliteLeaseStore
with identical token-fencing semantics. An explicitly passed
client always selects the Redis path (existing tests rely on it).
"""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass

from app.config.settings import settings
from app.services.state_store import sqlite_lease_store

logger = logging.getLogger(__name__)

_LEASE_KEY_PREFIX = "automl:run-execution-lease:"
_LEASE_RETENTION_SECONDS = 30 * 24 * 60 * 60

_REGISTER_SCRIPT = """
-- run-lease-register-v1
local now_parts = redis.call('TIME')
local now_ms = tonumber(now_parts[1]) * 1000 + math.floor(tonumber(now_parts[2]) / 1000)
local key_exists = redis.call('EXISTS', KEYS[1])
local current_attempt = redis.call('HGET', KEYS[1], 'attempt_id')
local current_state = redis.call('HGET', KEYS[1], 'state')
if key_exists == 1 then
  if not current_attempt then return 0 end
  if current_attempt == ARGV[1] then return 0 end
  if current_state == 'active' then
    local heartbeat_raw = redis.call('HGET', KEYS[1], 'heartbeat_ms')
    local last_heartbeat = heartbeat_raw and tonumber(heartbeat_raw) or nil
    if not last_heartbeat or last_heartbeat <= 0
      or last_heartbeat % 1 ~= 0 or last_heartbeat > now_ms then
      return 0
    end
    if now_ms - last_heartbeat < tonumber(ARGV[3]) then return 0 end
  elseif current_state ~= 'abandoned' and current_state ~= 'finished' then
    return 0
  end
end
redis.call('HSET', KEYS[1],
  'attempt_id', ARGV[1],
  'task_id', ARGV[2],
  'state', 'active',
  'heartbeat_ms', now_ms)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
return 1
"""

_RENEW_SCRIPT = """
-- run-lease-renew-v1
local now_parts = redis.call('TIME')
local now_ms = tonumber(now_parts[1]) * 1000 + math.floor(tonumber(now_parts[2]) / 1000)
if redis.call('HGET', KEYS[1], 'attempt_id') ~= ARGV[1]
  or redis.call('HGET', KEYS[1], 'task_id') ~= ARGV[2]
  or redis.call('HGET', KEYS[1], 'state') ~= 'active' then
  return 0
end
local heartbeat_raw = redis.call('HGET', KEYS[1], 'heartbeat_ms')
local last_heartbeat = heartbeat_raw and tonumber(heartbeat_raw) or nil
if not last_heartbeat or last_heartbeat <= 0
  or last_heartbeat % 1 ~= 0 or last_heartbeat > now_ms then
  return 0
end
if now_ms - last_heartbeat >= tonumber(ARGV[3]) then
  redis.call('HSET', KEYS[1], 'state', 'abandoned', 'abandoned_ms', now_ms)
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
  return 0
end
redis.call('HSET', KEYS[1], 'heartbeat_ms', now_ms)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
return 1
"""

_FINISH_SCRIPT = """
-- run-lease-finish-v1
local now_parts = redis.call('TIME')
local now_ms = tonumber(now_parts[1]) * 1000 + math.floor(tonumber(now_parts[2]) / 1000)
if redis.call('HGET', KEYS[1], 'attempt_id') ~= ARGV[1]
  or redis.call('HGET', KEYS[1], 'task_id') ~= ARGV[2]
  or redis.call('HGET', KEYS[1], 'state') ~= 'active' then
  return 0
end
redis.call('HSET', KEYS[1], 'state', 'finished', 'finished_ms', now_ms)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
return 1
"""

_INSPECT_SCRIPT = """
-- run-lease-inspect-v1
local attempt_id = redis.call('HGET', KEYS[1], 'attempt_id')
local task_id = redis.call('HGET', KEYS[1], 'task_id')
local state = redis.call('HGET', KEYS[1], 'state')
if not attempt_id then
  if redis.call('EXISTS', KEYS[1]) == 0 then return {'missing', ''} end
  return {'unknown', ''}
end
if task_id ~= ARGV[1]
  or (ARGV[2] ~= '' and attempt_id ~= ARGV[2]) then
  return {'unknown', ''}
end
if state == 'active' then
  local now_parts = redis.call('TIME')
  local now_ms = tonumber(now_parts[1]) * 1000 + math.floor(tonumber(now_parts[2]) / 1000)
  local heartbeat_raw = redis.call('HGET', KEYS[1], 'heartbeat_ms')
  local last_heartbeat = heartbeat_raw and tonumber(heartbeat_raw) or nil
  if not last_heartbeat or last_heartbeat <= 0
    or last_heartbeat % 1 ~= 0 or last_heartbeat > now_ms then
    return {'unknown', ''}
  end
  if now_ms - last_heartbeat < tonumber(ARGV[3]) then
    return {'active', attempt_id}
  end
  redis.call('HSET', KEYS[1], 'state', 'abandoned', 'abandoned_ms', now_ms)
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
  return {'expired', attempt_id}
end
if state == 'abandoned' then return {'expired', attempt_id} end
if state == 'finished' then return {'finished', attempt_id} end
return {'unknown', ''}
"""


class LeaseStoreUnavailable(RuntimeError):
    """The shared Redis lease store could not be queried or updated."""


@dataclass(frozen=True)
class ExecutionLeaseStatus:
    state: str
    attempt_id: str | None = None


def _redis_client(client=None):
    if client is not None:
        return client
    try:
        from app.worker.worker import celery_app

        return celery_app.backend.client
    except Exception as exc:
        raise LeaseStoreUnavailable("The execution lease store is unavailable") from exc


def _key(run_id: str) -> str:
    return f"{_LEASE_KEY_PREFIX}{run_id}"


def _lease_milliseconds(lease_seconds: float | None = None) -> int:
    configured = settings.RUN_WORKER_LEASE_SECONDS if lease_seconds is None else lease_seconds
    return max(1, int(float(configured) * 1000))


def _retention_seconds(lease_seconds: float | None = None) -> int:
    return max(_LEASE_RETENTION_SECONDS, int((lease_seconds or settings.RUN_WORKER_LEASE_SECONDS) * 20))


def _eval(client, script: str, run_id: str, *args):
    try:
        return client.eval(script, 1, _key(run_id), *args)
    except Exception as exc:
        raise LeaseStoreUnavailable("The execution lease store is unavailable") from exc


def register_execution_lease(
    run_id: str,
    task_id: str,
    attempt_id: str,
    *,
    client=None,
    lease_seconds: float | None = None,
) -> bool:
    store = sqlite_lease_store() if client is None else None
    if store is not None:
        try:
            return store.register(
                run_id, task_id, attempt_id,
                lease_ms=_lease_milliseconds(lease_seconds),
                retention_seconds=_retention_seconds(lease_seconds),
            )
        except Exception as exc:
            raise LeaseStoreUnavailable(
                "The execution lease store is unavailable"
            ) from exc
    redis = _redis_client(client)
    return bool(_eval(
        redis,
        _REGISTER_SCRIPT,
        run_id,
        attempt_id,
        task_id,
        _lease_milliseconds(lease_seconds),
        _retention_seconds(lease_seconds),
    ))


def renew_execution_lease(
    run_id: str,
    task_id: str,
    attempt_id: str,
    *,
    client=None,
    lease_seconds: float | None = None,
) -> bool:
    store = sqlite_lease_store() if client is None else None
    if store is not None:
        try:
            return store.renew(
                run_id, task_id, attempt_id,
                lease_ms=_lease_milliseconds(lease_seconds),
                retention_seconds=_retention_seconds(lease_seconds),
            )
        except Exception as exc:
            raise LeaseStoreUnavailable(
                "The execution lease store is unavailable"
            ) from exc
    redis = _redis_client(client)
    return bool(_eval(
        redis,
        _RENEW_SCRIPT,
        run_id,
        attempt_id,
        task_id,
        _lease_milliseconds(lease_seconds),
        _retention_seconds(lease_seconds),
    ))


def finish_execution_lease(
    run_id: str,
    task_id: str,
    attempt_id: str,
    *,
    client=None,
    lease_seconds: float | None = None,
) -> bool:
    store = sqlite_lease_store() if client is None else None
    if store is not None:
        try:
            return store.finish(
                run_id, task_id, attempt_id,
                retention_seconds=_retention_seconds(lease_seconds),
            )
        except Exception as exc:
            raise LeaseStoreUnavailable(
                "The execution lease store is unavailable"
            ) from exc
    redis = _redis_client(client)
    return bool(_eval(
        redis,
        _FINISH_SCRIPT,
        run_id,
        attempt_id,
        task_id,
        _retention_seconds(lease_seconds),
    ))


def inspect_execution_lease(
    run_id: str,
    task_id: str,
    expected_attempt_id: str | None = None,
    *,
    client=None,
    lease_seconds: float | None = None,
) -> ExecutionLeaseStatus:
    store = sqlite_lease_store() if client is None else None
    if store is not None:
        try:
            status = store.inspect(
                run_id, task_id, expected_attempt_id,
                lease_ms=_lease_milliseconds(lease_seconds),
                retention_seconds=_retention_seconds(lease_seconds),
            )
        except Exception as exc:
            raise LeaseStoreUnavailable(
                "The execution lease store is unavailable"
            ) from exc
        return ExecutionLeaseStatus(status.state, status.attempt_id)
    redis = _redis_client(client)
    result = _eval(
        redis,
        _INSPECT_SCRIPT,
        run_id,
        task_id,
        expected_attempt_id or "",
        _lease_milliseconds(lease_seconds),
        _retention_seconds(lease_seconds),
    )
    if not isinstance(result, (list, tuple)) or len(result) != 2:
        return ExecutionLeaseStatus("unknown")
    state, attempt_id = result
    if isinstance(state, bytes):
        state = state.decode("ascii", errors="ignore")
    if isinstance(attempt_id, bytes):
        attempt_id = attempt_id.decode("ascii", errors="ignore")
    return ExecutionLeaseStatus(str(state), str(attempt_id) or None)


class RunExecutionLease:
    """Renew a token-fenced Redis lease on a dedicated heartbeat thread."""

    def __init__(
        self,
        run_id: str,
        task_id: str,
        attempt_id: str | None = None,
        *,
        client=None,
        heartbeat_seconds: float | None = None,
        lease_seconds: float | None = None,
    ):
        self.run_id = str(run_id)
        self.task_id = str(task_id)
        self.attempt_id = attempt_id or uuid.uuid4().hex
        self.client = client
        self.heartbeat_seconds = float(
            settings.RUN_WORKER_HEARTBEAT_SECONDS
            if heartbeat_seconds is None
            else heartbeat_seconds
        )
        self.lease_seconds = float(
            settings.RUN_WORKER_LEASE_SECONDS if lease_seconds is None else lease_seconds
        )
        if self.heartbeat_seconds <= 0 or self.lease_seconds < self.heartbeat_seconds * 3:
            raise ValueError("The execution lease must be at least three heartbeat intervals")
        self._stop = threading.Event()
        self._lost = threading.Event()
        self._store_unavailable = threading.Event()
        self._thread: threading.Thread | None = None
        self._acquired = False

    @property
    def lost(self) -> bool:
        return self._lost.is_set()

    def acquire(self) -> bool:
        self._acquired = register_execution_lease(
            self.run_id,
            self.task_id,
            self.attempt_id,
            client=self.client,
            lease_seconds=self.lease_seconds,
        )
        return self._acquired

    def start_heartbeat(self) -> None:
        if not self._acquired:
            raise RuntimeError("Execution lease must be acquired before heartbeat starts")
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"run-lease-{self.run_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def renew_once(self) -> bool:
        if not self._acquired or self._lost.is_set():
            return False
        try:
            renewed = renew_execution_lease(
                self.run_id,
                self.task_id,
                self.attempt_id,
                client=self.client,
                lease_seconds=self.lease_seconds,
            )
        except LeaseStoreUnavailable:
            if not self._store_unavailable.is_set():
                logger.warning(
                    "Run execution lease renewal is temporarily unavailable (run_id=%s)",
                    self.run_id,
                )
            self._store_unavailable.set()
            # An unavailable lease store cannot prove this attempt was fenced.
            # Keep trying in the heartbeat thread and let terminal DB writes
            # race safely with recovery's locked, lease-checked transition.
            return True
        if not renewed:
            self._lost.set()
        else:
            self._store_unavailable.clear()
        return renewed

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_seconds):
            if not self.renew_once():
                return

    def close(self) -> bool:
        if not self._acquired:
            return False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.heartbeat_seconds + 3.0)
            if self._thread.is_alive():
                logger.warning("Run execution heartbeat did not stop promptly (run_id=%s)", self.run_id)
                return False
        try:
            return finish_execution_lease(
                self.run_id,
                self.task_id,
                self.attempt_id,
                client=self.client,
                lease_seconds=self.lease_seconds,
            )
        except LeaseStoreUnavailable:
            logger.warning("Could not finish run execution lease (run_id=%s)", self.run_id)
            return False

