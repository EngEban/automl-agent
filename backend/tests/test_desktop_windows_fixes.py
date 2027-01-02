"""Windows desktop backend fixes: supervisor, watchdog, lock, forced
profile/secrets, resumable migrations, broker reconciliation, PDF
Edge fallback, dataloader clamp."""
from __future__ import annotations

import base64
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import desktop_entry
from app.config.settings import Settings, desktop_profile_defaults, settings


@pytest.fixture(autouse=True)
def _restore_environ():
    # apply_desktop_env writes ~47 profile/secret keys straight into
    # os.environ; monkeypatch only restores keys the test itself set,
    # so the rest leak into later tests (e.g. AUTH_COOKIE_SECURE=true
    # breaks test_full_review_m1's SameSite=None refusal check, and
    # ENVIRONMENT=desktop / DATABASE_URL would poison Settings()).
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def _desktop_config(tmp_path, **overrides):
    values = desktop_profile_defaults(tmp_path, port=54321)
    values.update(
        {
            "SECRET_KEY": "s" * 48,
            "PROVIDER_CREDENTIAL_ENCRYPTION_KEY": base64.urlsafe_b64encode(
                b"P" * 32
            ).decode(),
            "NOTEBOOK_HANDOFF_ENCRYPTION_KEY": base64.urlsafe_b64encode(
                b"N" * 32
            ).decode(),
            "ARTIFACT_SIGNING_KEY": "a" * 48,
            "REFRESH_RESPONSE_ENCRYPTION_KEY": "r" * 48,
            "MELYRON_DESKTOP_LAUNCH_SECRET": "l" * 64,
            "MELYRON_DESKTOP_INSTANCE_ID": "i" * 32,
        }
    )
    values.update(overrides)
    return Settings(**values)


def _set_desktop_settings(monkeypatch, tmp_path):
    config = _desktop_config(tmp_path)
    for key, value in desktop_profile_defaults(tmp_path, port=54321).items():
        monkeypatch.setattr(settings, key, value)
    monkeypatch.setattr(settings, "DEPLOYMENT_MODE", "auto")
    return config


# --- watchdog / child spawning -------------------------------------------


def test_watchdog_never_uses_os_kill_signal_zero():
    source = Path(desktop_entry.__file__).read_text(encoding="utf-8")
    assert "os.kill(" not in source
    # Windows liveness is ctypes OpenProcess + WaitForSingleObject.
    assert "OpenProcess" in source
    assert "WaitForSingleObject" in source
    assert "GetProcessTimes" in source  # pid-reuse fencing


def test_windows_process_access_includes_synchronize():
    # Regression: OpenProcess with only PROCESS_QUERY_LIMITED_INFORMATION
    # makes WaitForSingleObject fail (it requires SYNCHRONIZE), and the
    # parent watchdog read that failure as "parent dead", exiting with
    # code 0 ~2s after every Windows launch (shell.log restart loop,
    # no sidecar output).
    assert desktop_entry._WINDOWS_PROCESS_ACCESS & desktop_entry._WINDOWS_SYNCHRONIZE
    assert (
        desktop_entry._WINDOWS_PROCESS_ACCESS
        & desktop_entry._WINDOWS_PROCESS_QUERY_LIMITED_INFORMATION
    )


def test_windows_wait_result_classification():
    assert not desktop_entry._windows_wait_means_alive(
        desktop_entry._WAIT_OBJECT_0
    )
    assert desktop_entry._windows_wait_means_alive(desktop_entry._WAIT_TIMEOUT)
    # A probe error must never read as parent death.
    assert desktop_entry._windows_wait_means_alive(desktop_entry._WAIT_FAILED)


def test_child_creation_flags_no_window_on_windows():
    assert desktop_entry._child_creation_flags("nt") == getattr(
        subprocess, "CREATE_NO_WINDOW", 0x08000000
    )
    assert desktop_entry._child_creation_flags("posix") == 0


def test_pid_exists_self_and_dead_child():
    assert desktop_entry._pid_exists(os.getpid())
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=30)
    assert not desktop_entry._pid_exists(child.pid)


def test_parent_watchdog_exits_when_parent_gone():
    exits = []
    desktop_entry._parent_watchdog(
        424242,
        poll_seconds=0,
        exists_fn=lambda pid, creation=None: False,
        ppid_fn=lambda: 424242,
        exit_fn=lambda: exits.append(True),
    )
    assert exits == [True]


class _BrokenStderr:
    """stderr pipe whose reader (the Tauri shell) has died."""

    def write(self, _text):
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self):
        raise BrokenPipeError(32, "Broken pipe")


def test_parent_watchdog_exits_despite_broken_stderr_pipe(monkeypatch):
    # Regression: force-killing the shell breaks the sidecar's stderr
    # pipe. The watchdog's "parent is gone" print then raised
    # BrokenPipeError before os._exit(0), killing the watchdog thread
    # and leaving serve/worker/beat as orphans (Desktop smoke orphan
    # check). Logging must never veto teardown.
    monkeypatch.setattr(sys, "stderr", _BrokenStderr())
    exits = []
    desktop_entry._parent_watchdog(
        424242,
        poll_seconds=0,
        exists_fn=lambda pid, creation=None: False,
        ppid_fn=lambda: 424242,
        exit_fn=lambda: exits.append(True),
    )
    assert exits == [True]


def test_parent_watchdog_waiter_exits_despite_broken_stderr_pipe(monkeypatch):
    monkeypatch.setattr(sys, "stderr", _BrokenStderr())

    class _Waiter:
        def wait(self, timeout_ms):
            return True  # parent handle signalled: death proven

        def close(self):
            pass

    exits = []
    desktop_entry._parent_watchdog(
        424242,
        exists_fn=lambda pid, creation=None: True,
        ppid_fn=lambda: 424242,
        exit_fn=lambda: exits.append(True),
        waiter_fn=lambda pid: _Waiter(),
    )
    assert exits == [True]


def test_log_stderr_swallows_broken_pipe(monkeypatch):
    monkeypatch.setattr(sys, "stderr", _BrokenStderr())
    desktop_entry._log_stderr("must not raise")


def test_watchdog_poll_interval_is_short():
    # Regression: the 2s poll chained shell -> serve -> worker/beat
    # (up to ~4s plus teardown) and overran the installer smoke's 8s
    # orphan window after the shell was force-killed. The fallback
    # poll must stay well under that budget; on Windows the handle
    # wait below wakes immediately and the interval only slices it.
    assert desktop_entry._WATCHDOG_POLL_SECONDS <= 0.5


def test_parent_watchdog_uses_handle_waiter():
    # The waiter blocks on the parent handle: False = slice expired,
    # parent alive; True = handle signalled, parent dead. The polling
    # probe must not be consulted while the waiter works.
    results = iter([False, False, True])
    closed = []

    class _Waiter:
        def wait(self, timeout_ms):
            assert timeout_ms == 500
            return next(results)

        def close(self):
            closed.append(True)

    def _exists_must_not_run(pid, creation=None):
        raise AssertionError("polling probe used despite working waiter")

    exits = []
    desktop_entry._parent_watchdog(
        424242,
        exists_fn=_exists_must_not_run,
        ppid_fn=lambda: 424242,
        exit_fn=lambda: exits.append(True),
        waiter_fn=lambda pid: _Waiter(),
    )
    assert exits == [True]
    assert closed == [True]


def test_parent_watchdog_waiter_probe_error_falls_back_to_polling():
    class _Waiter:
        def wait(self, timeout_ms):
            return None  # WAIT_FAILED: probe error, not death proof

        def close(self):
            pass

    exits = []
    desktop_entry._parent_watchdog(
        424242,
        poll_seconds=0,
        exists_fn=lambda pid, creation=None: False,
        ppid_fn=lambda: 424242,
        exit_fn=lambda: exits.append(True),
        waiter_fn=lambda pid: _Waiter(),
    )
    assert exits == [True]


def test_windows_parent_waiter_classification(monkeypatch):
    wait_results = iter(
        [
            desktop_entry._WAIT_TIMEOUT,
            desktop_entry._WAIT_FAILED,
            desktop_entry._WAIT_OBJECT_0,
        ]
    )
    closed = []

    class _Wait:
        # ctypes functions accept argtypes/restype assignment; plain
        # methods do not, so the fake is a callable instance.
        def __call__(self, handle, timeout_ms):
            assert handle == 1234
            return next(wait_results)

    class _Kernel32:
        WaitForSingleObject = _Wait()

        def CloseHandle(self, handle):
            closed.append(handle)

    monkeypatch.setattr(
        desktop_entry,
        "_windows_process_handle",
        lambda pid: (1234, _Kernel32(), 0),
    )
    creation_handles = []
    monkeypatch.setattr(
        desktop_entry,
        "_windows_creation_time_from_handle",
        lambda handle, kernel32: creation_handles.append(handle) or 999,
    )
    waiter = desktop_entry._windows_parent_waiter(424242)
    # Creation time and waiting are tied to the same process object.
    assert creation_handles == [1234]
    assert waiter.creation_time == 999
    assert waiter.wait(500) is False  # alive
    waiter._get_last_error = lambda: 87
    assert waiter.wait(500) is None  # probe error, never death
    assert waiter.last_error == 87
    assert waiter.wait(500) is True  # death proven
    waiter.close()
    assert closed == [1234]


def test_windows_parent_waiter_open_failure(monkeypatch):
    class _Kernel32:
        pass

    # ERROR_INVALID_PARAMETER: no such process, parent already gone.
    monkeypatch.setattr(
        desktop_entry,
        "_windows_process_handle",
        lambda pid: (None, _Kernel32(), 87),
    )
    waiter = desktop_entry._windows_parent_waiter(424242)
    assert waiter.wait(500) is True

    # ERROR_ACCESS_DENIED: exists but unopenable; polling must watch it.
    monkeypatch.setattr(
        desktop_entry,
        "_windows_process_handle",
        lambda pid: (None, _Kernel32(), 5),
    )
    assert desktop_entry._windows_parent_waiter(424242) is None

    # Unknown errors are indeterminate: never already-dead, polling
    # fallback only.
    for error in (6, 299):
        monkeypatch.setattr(
            desktop_entry,
            "_windows_process_handle",
            lambda pid, error=error: (None, _Kernel32(), error),
        )
        assert desktop_entry._windows_parent_waiter(424242) is None


def test_windows_open_process_error_classification():
    # Only ERROR_INVALID_PARAMETER (87) proves the pid is gone.
    assert not desktop_entry._windows_open_process_means_alive(87)
    # Access denied: exists but unopenable.
    assert desktop_entry._windows_open_process_means_alive(5)
    # Unknown/transient probe failures must never read as death.
    for error in (0, 6, 87 + 1, 299, 1450):
        assert desktop_entry._windows_open_process_means_alive(error)


class _FakeKernel32:
    """Callable-instance fakes: ctypes functions accept argtypes."""

    def __init__(self, wait_result):
        self.wait_result = wait_result
        self.closed = []

        outer = self

        class _Wait:
            def __call__(self, handle, timeout_ms):
                assert timeout_ms == 0
                return outer.wait_result

        self.WaitForSingleObject = _Wait()

    def CloseHandle(self, handle):
        self.closed.append(handle)


@pytest.mark.parametrize(
    ("wait_result", "alive"),
    [
        (desktop_entry._WAIT_TIMEOUT, True),
        (desktop_entry._WAIT_OBJECT_0, False),
        # Probe error: never proof of death.
        (desktop_entry._WAIT_FAILED, True),
    ],
)
def test_windows_pid_exists_wait_classification_and_handle_close(
    monkeypatch, wait_result, alive
):
    kernel32 = _FakeKernel32(wait_result)
    monkeypatch.setattr(
        desktop_entry,
        "_windows_process_handle",
        lambda pid: (1234, kernel32, 0),
    )
    assert desktop_entry._windows_pid_exists(424242) is alive
    assert kernel32.closed == [1234]


def test_windows_pid_exists_creation_mismatch_closes_handle(monkeypatch):
    kernel32 = _FakeKernel32(desktop_entry._WAIT_TIMEOUT)
    monkeypatch.setattr(
        desktop_entry,
        "_windows_process_handle",
        lambda pid: (1234, kernel32, 0),
    )
    monkeypatch.setattr(
        desktop_entry,
        "_windows_creation_time_from_handle",
        lambda handle, _kernel32: 111,
    )
    # Same pid, different creation time: pid was recycled.
    assert not desktop_entry._windows_pid_exists(
        424242, expected_creation=222
    )
    assert kernel32.closed == [1234]


@pytest.mark.parametrize(
    ("error", "alive"),
    [(87, False), (5, True), (6, True), (299, True)],
)
def test_windows_pid_exists_open_process_errors(monkeypatch, error, alive):
    desktop_entry._open_process_last_logged.clear()
    logged = []
    monkeypatch.setattr(
        desktop_entry, "_log_stderr", lambda message: logged.append(message)
    )
    monkeypatch.setattr(
        desktop_entry,
        "_windows_process_handle",
        lambda pid: (None, _FakeKernel32(0), error),
    )
    assert desktop_entry._windows_pid_exists(424242) is alive
    if error in (5, 87):
        assert logged == []  # expected classifications stay quiet
    else:
        assert len(logged) == 1
        assert str(error) in logged[0]
        # Rate-limited: an immediate repeat does not log again.
        assert desktop_entry._windows_pid_exists(424242) is alive
        assert len(logged) == 1


def test_unknown_open_process_error_never_exits_watchdog(monkeypatch):
    # End to end: an indeterminate probe failure keeps the sidecar
    # alive; only a later proven death (87) exits it.
    desktop_entry._open_process_last_logged.clear()
    monkeypatch.setattr(desktop_entry, "_log_stderr", lambda message: None)
    errors = iter([299, 6, 87])
    monkeypatch.setattr(
        desktop_entry,
        "_windows_process_handle",
        lambda pid: (None, _FakeKernel32(0), next(errors)),
    )
    exits = []
    desktop_entry._parent_watchdog(
        424242,
        poll_seconds=0,
        exists_fn=lambda pid, creation=None: (
            desktop_entry._windows_pid_exists(pid, creation)
        ),
        ppid_fn=lambda: 424242,
        exit_fn=lambda: exits.append(True),
    )
    assert exits == [True]


class _FakeProcess:
    def __init__(self, returncode=None):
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


def test_supervisor_restarts_dead_child_with_backoff():
    spawned = []

    def spawn(spec):
        process = _FakeProcess()
        spawned.append(process)
        return process

    supervisor = desktop_entry.ChildSupervisor(
        [desktop_entry.ChildSpec("beat", ("beat",))], spawn_fn=spawn
    )
    supervisor.start_all()
    assert len(spawned) == 1
    spawned[0].returncode = 1
    supervisor.poll_once(now=100.0)  # death noticed, restart scheduled
    assert len(spawned) == 1
    supervisor.poll_once(now=100.5)  # still backing off (1s)
    assert len(spawned) == 1
    supervisor.poll_once(now=101.0)  # restarted
    assert len(spawned) == 2
    supervisor.stop()
    assert spawned[1].terminated


def test_data_dir_lock_is_exclusive(tmp_path):
    with desktop_entry.DataDirLock(tmp_path):
        with pytest.raises(RuntimeError, match="already using"):
            desktop_entry.DataDirLock(tmp_path).acquire()
    # Released: a fresh acquire succeeds (crash recovery needs no
    # stale-lock cleanup because the OS drops the lock on death).
    with desktop_entry.DataDirLock(tmp_path):
        pass


# --- forced profile / secrets --------------------------------------------


def test_apply_desktop_env_forces_profile_and_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://evil.invalid/db")
    monkeypatch.setenv("REGISTRATION_MODE", "open")
    monkeypatch.setenv("ENABLE_API_DOCS", "true")
    monkeypatch.setenv("SECRET_KEY", "weak")
    monkeypatch.setenv("MELYRON_PRETRAINED_DOWNLOAD", "deny")
    data_dir = desktop_entry.apply_desktop_env(tmp_path, 54321)
    assert data_dir == tmp_path.resolve()
    assert os.environ["DATABASE_URL"].startswith("sqlite:///")
    assert "evil" not in os.environ["DATABASE_URL"]
    assert os.environ["REGISTRATION_MODE"] == "closed"
    assert os.environ["ENABLE_API_DOCS"] == "false"
    assert os.environ["ENABLE_METRICS"] == "false"
    assert len(os.environ["SECRET_KEY"]) >= 32
    assert os.environ["MELYRON_PRETRAINED_DOWNLOAD"] == "allow"
    assert os.environ["TORCH_HOME"] == str(tmp_path.resolve() / "torch")
    assert os.environ["IMAGE_TRAIN_MAX_DATALOADER_WORKERS"] == "0"
    first_secret = os.environ["SECRET_KEY"]
    desktop_entry.apply_desktop_env(tmp_path, 54321)
    assert os.environ["SECRET_KEY"] == first_secret  # never regenerated


def test_launch_credentials_preserve_shell_values(tmp_path, monkeypatch):
    shell_secret = "a" * 64
    shell_instance = "b" * 32
    monkeypatch.setenv("MELYRON_DESKTOP_LAUNCH_SECRET", shell_secret)
    monkeypatch.setenv("MELYRON_DESKTOP_INSTANCE_ID", shell_instance)
    desktop_entry.apply_desktop_env(tmp_path, 54321)
    # Shell-generated per-launch values pass through untouched: the
    # webview was injected with exactly this secret.
    assert os.environ["MELYRON_DESKTOP_LAUNCH_SECRET"] == shell_secret
    assert os.environ["MELYRON_DESKTOP_INSTANCE_ID"] == shell_instance


def test_launch_credentials_generated_without_shell(tmp_path, monkeypatch):
    monkeypatch.delenv("MELYRON_DESKTOP_LAUNCH_SECRET", raising=False)
    monkeypatch.delenv("MELYRON_DESKTOP_INSTANCE_ID", raising=False)
    desktop_entry.apply_desktop_env(tmp_path, 54321)
    secret = os.environ["MELYRON_DESKTOP_LAUNCH_SECRET"]
    instance = os.environ["MELYRON_DESKTOP_INSTANCE_ID"]
    assert len(secret) == 64 and len(instance) == 32
    # Second call in the same process tree keeps the same pair
    # (worker/beat children inherit serve's launch).
    desktop_entry.apply_desktop_env(tmp_path, 54321)
    assert os.environ["MELYRON_DESKTOP_LAUNCH_SECRET"] == secret
    assert os.environ["MELYRON_DESKTOP_INSTANCE_ID"] == instance
    # Malformed inherited values are replaced, never trusted.
    monkeypatch.setenv("MELYRON_DESKTOP_LAUNCH_SECRET", "short")
    monkeypatch.setenv("MELYRON_DESKTOP_INSTANCE_ID", "bad value!")
    desktop_entry.ensure_launch_credentials()
    assert os.environ["MELYRON_DESKTOP_LAUNCH_SECRET"] != "short"
    assert len(os.environ["MELYRON_DESKTOP_LAUNCH_SECRET"]) == 64
    assert len(os.environ["MELYRON_DESKTOP_INSTANCE_ID"]) == 32


def test_ensure_secrets_completes_partial_and_rejects_malformed(tmp_path):
    first = desktop_entry.ensure_secrets(tmp_path)
    path = tmp_path / "secrets.env"
    lines = [
        line for line in path.read_text().splitlines()
        if not line.startswith("ARTIFACT_SIGNING_KEY=")
    ]
    path.write_text("\n".join(lines) + "\n")
    completed = desktop_entry.ensure_secrets(tmp_path)
    assert completed["SECRET_KEY"] == first["SECRET_KEY"]
    assert completed["ARTIFACT_SIGNING_KEY"] != first["ARTIFACT_SIGNING_KEY"]

    path.write_text("SECRET_KEY=short\n")
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        desktop_entry.ensure_secrets(tmp_path)


def test_desktop_validation_requires_generated_secrets(tmp_path):
    from app.config.settings import validate_security_settings

    validate_security_settings(_desktop_config(tmp_path))
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        validate_security_settings(
            _desktop_config(tmp_path, SECRET_KEY="CHANGE_ME")
        )
    with pytest.raises(RuntimeError, match="ENABLE_API_DOCS"):
        validate_security_settings(
            _desktop_config(tmp_path, ENABLE_API_DOCS=True)
        )
    with pytest.raises(RuntimeError, match="SQLite"):
        validate_security_settings(
            _desktop_config(
                tmp_path, CELERY_BROKER_URL="redis://localhost:6379/0"
            )
        )
    # Per-launch credentials are mandatory in the desktop profile.
    with pytest.raises(RuntimeError, match="LAUNCH_SECRET"):
        validate_security_settings(
            _desktop_config(tmp_path, MELYRON_DESKTOP_LAUNCH_SECRET="")
        )
    with pytest.raises(RuntimeError, match="LAUNCH_SECRET"):
        validate_security_settings(
            _desktop_config(
                tmp_path,
                MELYRON_DESKTOP_LAUNCH_SECRET="s" * 48,
            )
        )
    with pytest.raises(RuntimeError, match="INSTANCE_ID"):
        validate_security_settings(
            _desktop_config(tmp_path, MELYRON_DESKTOP_INSTANCE_ID="")
        )


def test_sqlite_url_quoting_roundtrip(tmp_path):
    from sqlalchemy import create_engine, text

    from app.services.state_store import sqlite_path_from_url

    weird = tmp_path / "a b#c?d%e"
    weird.mkdir()
    env = desktop_entry.desktop_env(weird, 54321)
    assert "file:" in env["DATABASE_URL"] and "uri=true" in env["DATABASE_URL"]
    assert "%20" in env["DATABASE_URL"] and "%23" in env["DATABASE_URL"]
    assert sqlite_path_from_url(env["DATABASE_URL"]) == weird / "melyron.db"
    engine = create_engine(env["DATABASE_URL"])
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE probe (id INTEGER)"))
    finally:
        engine.dispose()
    assert (weird / "melyron.db").exists()


# --- migrations ------------------------------------------------------------


def _head_revision() -> str:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config()
    cfg.set_main_option(
        "script_location",
        str(Path(desktop_entry.__file__).parent / "alembic"),
    )
    return ScriptDirectory.from_config(cfg).get_current_head()


def _make_db(path: Path, revision: str | None, rows=()):
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE probe (value TEXT)")
        conn.executemany("INSERT INTO probe VALUES (?)", [(r,) for r in rows])
        if revision is not None:
            conn.execute(
                "CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"
            )
            conn.execute(
                "INSERT INTO alembic_version VALUES (?)", (revision,)
            )
        conn.commit()
    finally:
        conn.close()


def test_migration_at_head_skips_backup(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "DATABASE_URL", desktop_entry._sqlite_url("sqlite", tmp_path / "melyron.db")
    )
    _make_db(tmp_path / "melyron.db", _head_revision(), rows=["keep"])
    (tmp_path / "backups").mkdir()
    desktop_entry.run_migrations(tmp_path)
    assert list((tmp_path / "backups").glob("*.db")) == []
    assert not (tmp_path / ".migration-state.json").exists()


def test_migration_failure_restores_backup_and_clears_wal(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "DATABASE_URL", desktop_entry._sqlite_url("sqlite", tmp_path / "melyron.db")
    )
    # A known non-head revision: use the head's down revision chain's
    # first entry that is not head.
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config()
    cfg.set_main_option(
        "script_location",
        str(Path(desktop_entry.__file__).parent / "alembic"),
    )
    revisions = [rev.revision for rev in ScriptDirectory.from_config(cfg).walk_revisions()]
    old_revision = revisions[-1]
    _make_db(tmp_path / "melyron.db", old_revision, rows=["original"])

    def boom(*_args, **_kwargs):
        # Simulate a half-migrated DB with a live WAL sidecar.
        conn = sqlite3.connect(tmp_path / "melyron.db")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("UPDATE probe SET value='half-migrated'")
        conn.commit()
        conn.close()
        raise RuntimeError("migration exploded")

    monkeypatch.setattr("alembic.command.upgrade", boom)
    with pytest.raises(SystemExit):
        desktop_entry.run_migrations(tmp_path)
    conn = sqlite3.connect(tmp_path / "melyron.db")
    try:
        assert conn.execute("SELECT value FROM probe").fetchone()[0] == "original"
    finally:
        conn.close()
    assert not Path(str(tmp_path / "melyron.db") + "-wal").exists()
    assert not (tmp_path / ".migration-state.json").exists()
    assert list((tmp_path / "backups").glob("melyron-*.db"))


def test_interrupted_fresh_init_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "DATABASE_URL", desktop_entry._sqlite_url("sqlite", tmp_path / "melyron.db")
    )
    # Partial create_all from a killed first run + the state marker.
    _make_db(tmp_path / "melyron.db", None, rows=["partial"])
    desktop_entry._write_migration_state(
        tmp_path, {"phase": "fresh", "target": [_head_revision()]}
    )
    desktop_entry.run_migrations(tmp_path)
    conn = sqlite3.connect(tmp_path / "melyron.db")
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        revision = conn.execute(
            "SELECT version_num FROM alembic_version"
        ).fetchone()[0]
    finally:
        conn.close()
    assert "users" in tables and "analysis_runs" in tables
    assert revision == _head_revision()
    assert not (tmp_path / ".migration-state.json").exists()


# --- broker reconciliation -------------------------------------------------


def _payload(task_id: str, task_name: str) -> str:
    return json.dumps(
        {
            "body": "W1tdLCB7fSwge30sXQ==",
            "headers": {"id": task_id, "task": task_name, "expires": None},
            "properties": {"delivery_info": {"routing_key": "light"}},
        }
    )


def _broker_db(path: Path, messages):
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE kombu_queue (id INTEGER PRIMARY KEY, name VARCHAR(200))"
        )
        conn.execute("INSERT INTO kombu_queue VALUES (1, 'light')")
        conn.execute(
            "CREATE TABLE kombu_message (id INTEGER PRIMARY KEY, "
            "visible BOOLEAN, timestamp DATETIME, payload TEXT, "
            "version SMALLINT, queue_id INTEGER)"
        )
        old = (datetime.now() - timedelta(hours=5)).isoformat(sep=" ")
        for index, (visible, task_id, task_name) in enumerate(messages, 1):
            conn.execute(
                "INSERT INTO kombu_message VALUES (?, ?, ?, ?, 1, 1)",
                (index, int(visible), old, _payload(task_id, task_name)),
            )
        conn.commit()
    finally:
        conn.close()


def _results_db(path: Path, rows):
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE celery_taskmeta (id INTEGER PRIMARY KEY, "
            "task_id VARCHAR(155), status VARCHAR(50), result BLOB, "
            "date_done DATETIME, traceback TEXT)"
        )
        conn.execute(
            "CREATE TABLE celery_tasksetmeta (id INTEGER PRIMARY KEY, "
            "taskset_id VARCHAR(155), result BLOB, date_done DATETIME)"
        )
        for index, (task_id, status, age_days) in enumerate(rows, 1):
            done = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(
                days=age_days
            )
            conn.execute(
                "INSERT INTO celery_taskmeta VALUES (?, ?, ?, NULL, ?, NULL)",
                (index, task_id, status, done.isoformat(sep=" ")),
            )
        conn.commit()
    finally:
        conn.close()


def test_desktop_broker_reconciliation(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db.base import Base
    from app.db.models import AnalysisRun, Session as SessionModel, User
    from app.services.desktop_reconciliation import reconcile_desktop_broker

    _set_desktop_settings(monkeypatch, tmp_path)
    engine = create_engine(f"sqlite:///{tmp_path}/main.db")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    user = User(email="local@melyron.desktop", hashed_password="x", is_active=True)
    db.add(user)
    db.flush()
    session = SessionModel(user_id=user.id, name="t", source_type="upload", source_path="x.csv")
    db.add(session)
    db.flush()
    old = datetime.now(timezone.utc) - timedelta(hours=3)
    active = AnalysisRun(
        session_id=session.id, requested_by=user.id, status="queued",
        task_id="task-active", config_json={}, created_at=old, updated_at=old,
    )
    terminal = AnalysisRun(
        session_id=session.id, requested_by=user.id, status="succeeded",
        task_id="task-terminal", config_json={}, created_at=old, updated_at=old,
    )
    db.add_all([active, terminal])
    db.commit()

    _broker_db(
        tmp_path / "broker.db",
        [
            (False, "task-active", "run_standard_automl_task"),   # restore
            (False, "task-terminal", "run_standard_automl_task"),  # prune
            (True, "task-queued", "maintenance.run"),              # keep
            (True, "task-queued", "maintenance.run"),              # dup prune
            (False, "task-maint", "maintenance.run"),              # restore
            (False, "task-unknown", "some.task"),                  # prune old
        ],
    )
    _results_db(
        tmp_path / "results.db",
        [
            ("task-terminal", "SUCCESS", 0),
            ("task-old-result", "SUCCESS", 3),   # past desktop expiry
            ("task-fresh-result", "SUCCESS", 0),
        ],
    )
    state = sqlite3.connect(tmp_path / "state.db")
    state.execute(
        "CREATE TABLE run_execution_leases (run_id TEXT PRIMARY KEY, "
        "attempt_id TEXT, task_id TEXT, state TEXT, heartbeat_ms INTEGER, "
        "expires_ms INTEGER)"
    )
    state.execute(
        "INSERT INTO run_execution_leases VALUES ('r', 'a', 't', 'finished', 0, 1)"
    )
    state.commit()
    state.close()

    summary = reconcile_desktop_broker(db)
    assert summary["broker"] == {
        "pruned": 2, "restored": 2, "duplicates_pruned": 1,
    }
    assert summary["results_pruned"] == 1
    assert summary["leases_pruned"] == 1

    conn = sqlite3.connect(tmp_path / "broker.db")
    try:
        remaining = conn.execute(
            "SELECT visible, payload FROM kombu_message ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    remaining_ids = [
        (bool(visible), json.loads(payload)["headers"]["id"])
        for visible, payload in remaining
    ]
    assert remaining_ids == [
        (True, "task-active"),
        (True, "task-queued"),
        (True, "task-maint"),
    ]
    # The active run was restored, not failed as lost.
    db.refresh(active)
    assert active.status == "queued"
    db.close()
    engine.dispose()


def test_desktop_lost_run_is_failed(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db.base import Base
    from app.db.models import AnalysisRun, Session as SessionModel, User
    from app.services.desktop_reconciliation import reconcile_desktop_broker

    _set_desktop_settings(monkeypatch, tmp_path)
    engine = create_engine(f"sqlite:///{tmp_path}/main.db")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    user = User(email="local@melyron.desktop", hashed_password="x", is_active=True)
    db.add(user)
    db.flush()
    session = SessionModel(user_id=user.id, name="t", source_type="upload", source_path="x.csv")
    db.add(session)
    db.flush()
    old = datetime.now(timezone.utc) - timedelta(hours=5)
    run = AnalysisRun(
        session_id=session.id, requested_by=user.id, status="queued",
        task_id="task-lost", config_json={}, created_at=old, updated_at=old,
    )
    db.add(run)
    db.commit()
    _broker_db(tmp_path / "broker.db", [])
    _results_db(tmp_path / "results.db", [])

    summary = reconcile_desktop_broker(db)
    assert summary["runs"]["lost_failed"] == 1
    db.refresh(run)
    assert run.status == "failed"
    assert run.error_code == "task_dispatch_lost"
    db.close()
    engine.dispose()


def test_reconciliation_noop_off_desktop(tmp_path, monkeypatch):
    from app.services.desktop_reconciliation import reconcile_desktop_broker

    monkeypatch.setattr(settings, "ENVIRONMENT", "test")
    assert reconcile_desktop_broker(db=None) == {"skipped": "not_desktop"}


# --- PDF Edge fallback / dataloader ---------------------------------------


def test_pdf_launch_attempts_edge_only_on_windows_desktop():
    from app.core.report_generator import _pdf_launch_attempts

    # Edge only on Windows desktop: no bundled Chromium ships in
    # the installer, and a doomed bundled fallback would cap the
    # Edge launch at the 15s non-final-attempt slice.
    assert _pdf_launch_attempts("win32", desktop=True) == [
        {"channel": "msedge"},
    ]
    assert _pdf_launch_attempts("win32", desktop=False) == [{}]
    assert _pdf_launch_attempts("linux", desktop=True) == [{}]


def test_sidecar_spec_ships_dependency_metadata():
    # artifact_manifest.dependency_version_snapshot() and
    # image_model_registry look versions up through a variable, so
    # PyInstaller's literal-call metadata collection never fires;
    # without explicit copy_metadata the frozen worker omits the
    # versions and validate_model_manifest fails every Standard
    # run after training. Guard the spec against regressing.
    from app.core.artifact_manifest import _DEPENDENCY_DISTRIBUTIONS

    spec = (
        Path(__file__).resolve().parents[2]
        / "desktop" / "melyron-backend.spec"
    ).read_text(encoding="utf-8")
    # Batch 08: metadata ships via the _METADATA_DISTRIBUTIONS loop
    # (copy_metadata raises on a wrong name at build time).
    assert "copy_metadata(_distribution)" in spec
    for distribution in (
        *_DEPENDENCY_DISTRIBUTIONS.values(), "torch", "torchvision",
    ):
        assert f'"{distribution}"' in spec, distribution
    assert '_collect("sklearn", 50)' in spec


def test_dataloader_workers_zero_on_desktop(tmp_path, monkeypatch):
    from app.services.image_training import effective_dataloader_workers

    _set_desktop_settings(monkeypatch, tmp_path)
    assert effective_dataloader_workers(2) == 0
    monkeypatch.setattr(settings, "ENVIRONMENT", "test")
    assert effective_dataloader_workers(0) == 0


def test_windows_smoke_dbcheck_matches_sqlite_uuid_storage(tmp_path):
    # The API returns hyphenated UUIDs, but UUID(as_uuid=False)
    # stores the 32-char dehyphenated hex form on SQLite, so the
    # smoke script's raw sqlite lookup by the API form returned
    # None for a fully succeeded run (Desktop run 53164936130).
    # Extract the embedded dbcheck and run it against a database
    # holding the stored form, exactly as on Windows.
    import uuid

    smoke = (
        Path(__file__).resolve().parents[2]
        / "desktop" / "scripts" / "windows-runtime-smoke.ps1"
    ).read_text(encoding="utf-8")
    marker = smoke.index("run row missing/not succeeded")
    start = smoke.rindex("$python = @'\n", 0, marker) + len("$python = @'\n")
    end = smoke.index("\n'@", marker)
    script = smoke[start:end]

    run_id = uuid.uuid4()
    session_id = uuid.uuid4()
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    report_file = tmp_path / "report.pdf"
    report_file.write_bytes(b"%PDF-smoke")
    db_path = tmp_path / "melyron.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE analysis_runs (
            id TEXT, session_id TEXT, status TEXT,
            task_id TEXT, config_json TEXT
        );
        CREATE TABLE experiments (
            id TEXT, run_id TEXT, session_id TEXT
        );
        CREATE TABLE model_versions (
            experiment_id TEXT, model_name TEXT, artifact_uri TEXT,
            metrics_json TEXT, created_at TEXT
        );
        CREATE TABLE artifacts (
            session_id TEXT, artifact_type TEXT, file_path TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO analysis_runs VALUES (?, ?, 'succeeded', 'task-1', ?)",
        (
            run_id.hex,
            session_id.hex,
            json.dumps({"execution_kind": "standard_automl"}),
        ),
    )
    experiment_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO experiments VALUES (?, ?, ?)",
        (experiment_id, run_id.hex, session_id.hex),
    )
    conn.execute(
        "INSERT INTO model_versions VALUES (?, 'DecisionTree', ?, ?, "
        "'2027-01-01')",
        (
            experiment_id,
            str(model_file),
            json.dumps({"best_score": 0.9}),
        ),
    )
    conn.execute(
        "INSERT INTO artifacts VALUES (?, 'report', ?)",
        (session_id.hex, str(report_file)),
    )
    conn.commit()
    conn.close()

    env = {
        **os.environ,
        "MELYRON_SMOKE_DB": str(db_path),
        "MELYRON_SMOKE_RUN_ID": str(run_id),
        "MELYRON_SMOKE_SESSION_ID": str(session_id),
    }
    result = subprocess.run(
        [sys.executable, "-"],
        input=script,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    evidence = json.loads(result.stdout)
    assert evidence["run_status"] == "succeeded"
    assert evidence["model_artifact_exists"] is True
    assert evidence["report_artifact_exists"] is True


def _run_smoke_dbcheck(tmp_path, report_name, report_bytes, *, same_session=True):
    """Run the smoke's embedded dbcheck against a synthetic desktop DB."""
    import uuid

    smoke = (
        Path(__file__).resolve().parents[2]
        / "desktop" / "scripts" / "windows-runtime-smoke.ps1"
    ).read_text(encoding="utf-8")
    marker = smoke.index("run row missing/not succeeded")
    start = smoke.rindex("$python = @'\n", 0, marker) + len("$python = @'\n")
    end = smoke.index("\n'@", marker)
    script = smoke[start:end]

    run_id = uuid.uuid4()
    session_id = uuid.uuid4()
    report_session_id = session_id if same_session else uuid.uuid4()
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    report_file = tmp_path / report_name
    report_file.write_bytes(report_bytes)
    db_path = tmp_path / "melyron.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE analysis_runs (
            id TEXT, session_id TEXT, status TEXT,
            task_id TEXT, config_json TEXT
        );
        CREATE TABLE experiments (
            id TEXT, run_id TEXT, session_id TEXT
        );
        CREATE TABLE model_versions (
            experiment_id TEXT, model_name TEXT, artifact_uri TEXT,
            metrics_json TEXT, created_at TEXT
        );
        CREATE TABLE artifacts (
            session_id TEXT, artifact_type TEXT, file_path TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO analysis_runs VALUES (?, ?, 'succeeded', 'task-1', ?)",
        (
            run_id.hex,
            session_id.hex,
            json.dumps({"execution_kind": "standard_automl"}),
        ),
    )
    experiment_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO experiments VALUES (?, ?, ?)",
        (experiment_id, run_id.hex, session_id.hex),
    )
    conn.execute(
        "INSERT INTO model_versions VALUES (?, 'DecisionTree', ?, ?, "
        "'2027-01-01')",
        (
            experiment_id,
            str(model_file),
            json.dumps({"best_score": 0.9}),
        ),
    )
    conn.execute(
        "INSERT INTO artifacts VALUES (?, 'report', ?)",
        (report_session_id.hex, str(report_file)),
    )
    conn.commit()
    conn.close()
    env = {
        **os.environ,
        "MELYRON_SMOKE_DB": str(db_path),
        "MELYRON_SMOKE_RUN_ID": str(run_id),
        "MELYRON_SMOKE_SESSION_ID": str(session_id),
    }
    return subprocess.run(
        [sys.executable, "-"],
        input=script,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    ), report_file


@pytest.mark.parametrize("report_name", ["report.pdf", "report.PDF"])
def test_windows_smoke_dbcheck_accepts_real_pdf(tmp_path, report_name):
    result, report_file = _run_smoke_dbcheck(
        tmp_path, report_name, b"%PDF-1.7\nbody"
    )
    assert result.returncode == 0, result.stderr
    evidence = json.loads(result.stdout)
    assert evidence["report_pdf"]["path"] == str(report_file)
    assert evidence["report_pdf"]["name"] == report_name
    assert evidence["report_pdf"]["size_bytes"] == report_file.stat().st_size
    assert evidence["report_pdf"]["signature_ok"] is True


@pytest.mark.parametrize(
    ("report_name", "report_bytes"),
    [
        # html_only fallback: existing, non-empty, wrong format.
        ("report.html", b"<html>report</html>"),
        # HTML renamed to .pdf: signature check must reject it.
        ("report.pdf", b"<html>report</html>"),
        # Empty file with the right extension.
        ("report.pdf", b""),
        # Real PDF bytes under a non-PDF extension.
        ("report.bin", b"%PDF-1.7\nbody"),
        # Truncated signature.
        ("report.pdf", b"%PDF"),
    ],
)
def test_windows_smoke_dbcheck_rejects_non_pdf_report(
    tmp_path, report_name, report_bytes
):
    result, _report_file = _run_smoke_dbcheck(
        tmp_path, report_name, report_bytes
    )
    assert result.returncode != 0
    assert "no real PDF report artifact" in result.stderr


def test_windows_smoke_dbcheck_rejects_other_session_report(tmp_path):
    result, _report_file = _run_smoke_dbcheck(
        tmp_path, "report.pdf", b"%PDF-1.7\nbody", same_session=False
    )
    assert result.returncode != 0
    assert "no real PDF report artifact" in result.stderr
    assert "registered=0" in result.stderr


def test_cors_preflight_allows_idempotency_key_header():
    # Regression: dataset upload (and every idempotent POST) sends
    # Idempotency-Key, but CORSMiddleware allow_headers omitted it.
    # The desktop webview is cross-origin to the loopback sidecar,
    # so its preflight was rejected and the upload surfaced as
    # "We could not confirm whether the upload completed" without
    # ever reaching the backend. Same-origin web never preflights.
    from fastapi.testclient import TestClient

    from app.main import app

    response = TestClient(app).options(
        "/api/sessions/upload",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": (
                "authorization,content-type,idempotency-key,x-csrf-token,"
                "x-melyron-desktop-session,x-melyron-desktop-launch-secret"
            ),
        },
    )
    assert response.status_code == 200, response.text
    allowed = response.headers.get("access-control-allow-headers", "")
    assert "idempotency-key" in allowed.lower()
    # Batch 01: the per-launch secret header must preflight too, or
    # desktop-session minting dies as a network error in the webview.
    assert "x-melyron-desktop-session" in allowed.lower()
    assert "x-melyron-desktop-launch-secret" in allowed.lower()
