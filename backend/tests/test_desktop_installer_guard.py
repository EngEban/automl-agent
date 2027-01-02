"""Batch 04 installer/upgrade/uninstall reliability.

Two kinds of proof, labeled as such:

* Static contract tests over hooks.nsh, installer-guard.ps1,
  tauri.conf.json and the Windows smoke script. NSIS/PowerShell
  cannot execute in this environment; these pin the invariants
  (path-scoped targeting, abort-on-failure, downgrade refusal,
  lock proof, post-install/post-uninstall verification) so a
  regression to the old fail-open kill-by-name hooks fails here.
  Runtime proof is the Windows CI smoke only.
* Behavioural backend tests for the schema-too-new startup guard
  in desktop_entry.run_migrations (the second downgrade barrier).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import desktop_entry

REPO = Path(__file__).resolve().parents[2]
HOOKS = REPO / "desktop" / "src-tauri" / "windows" / "hooks.nsh"
GUARD = REPO / "desktop" / "src-tauri" / "windows" / "installer-guard.ps1"
TAURI_CONF = REPO / "desktop" / "src-tauri" / "tauri.conf.json"
SMOKE = REPO / "desktop" / "scripts" / "windows-runtime-smoke.ps1"


@pytest.fixture(scope="module")
def hooks() -> str:
    return HOOKS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def guard() -> str:
    return GUARD.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def smoke() -> str:
    return SMOKE.read_text(encoding="utf-8")


# --- static: hooks never fail open ------------------------------------


def test_hooks_never_kill_by_image_name(hooks):
    # The Batch 04 root defect: taskkill /IM killed every
    # melyron-backend.exe on the machine, its result was ignored,
    # and deletion proceeded after a fixed wait.
    assert "taskkill" not in hooks
    assert "/IM" not in hooks
    assert "tasklist" not in hooks


def test_hooks_run_guard_in_all_modes_and_abort_on_failure(hooks):
    assert "MelyronGuard" in hooks
    for mode in ("precheck", "preinstall", "preuninstall"):
        assert mode in hooks
    # Guard is embedded, extracted to the plugin dir, never installed.
    assert 'File "/oname=$PLUGINSDIR\\melyron-installer-guard.ps1"' in hooks
    assert "installer-guard.ps1" in hooks
    # nsExec failure strings must not read as exit code 0.
    assert 'StrCmp $0 "error"' in hooks
    assert 'StrCmp $0 "timeout"' in hooks
    # Failure aborts with a non-zero error level and a user message.
    assert "SetErrorLevel $0" in hooks
    assert "Abort" in hooks
    assert "Nothing was changed" in hooks


def test_hooks_check_shell_by_full_path_before_guard(hooks):
    assert 'CheckIfAppIsRunning "$INSTDIR\\${MAINBINARYNAME}.exe"' in hooks
    # Downgrade precheck runs before the close prompt so a refused
    # downgrade never kills a running app.
    assert hooks.index("preinstall_precheck") < hooks.index(
        'CheckIfAppIsRunning "$INSTDIR'
    )


def test_hooks_internal_wipe_aborts_on_failure(hooks):
    assert "ClearErrors" in hooks
    assert 'RMDir /r "$INSTDIR\\_internal"' in hooks
    assert "IfErrors melyron_preinstall_rmdir_failed" in hooks
    # Sentinel guard: never delete a foreign _internal folder.
    assert 'IfFileExists "$INSTDIR\\uninstall.exe"' in hooks


def test_hooks_postinstall_and_postuninstall_verify_payload(hooks):
    assert "NSIS_HOOK_POSTINSTALL" in hooks
    assert "NSIS_HOOK_POSTUNINSTALL" in hooks
    for payload in ("melyron-backend.exe", "_internal", "uninstall.exe"):
        assert payload in hooks
    # Registered version must match the installer before success.
    assert '"DisplayVersion"' in hooks
    # Explicit data policy shown to the user after uninstall.
    assert "com.melyron.desktop" in hooks
    assert "DeleteAppDataCheckboxState" in hooks


def test_tauri_conf_disallows_downgrades_in_gui():
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    nsis = conf["bundle"]["windows"]["nsis"]
    assert nsis["allowDowngrades"] is False
    assert nsis["installMode"] == "currentUser"
    assert nsis["installerHooks"] == "./windows/hooks.nsh"


# --- static: guard script decision logic -------------------------------


def test_guard_targets_processes_by_install_path_only(guard):
    assert "Test-UnderDir" in guard
    assert "ExecutablePath" in guard
    # Descendants of path-verified roots only.
    assert "ParentProcessId" in guard
    # The shell is a blocker, never a kill target of the guard.
    assert "ShellBlockers" in guard
    assert "still running from this install" in guard
    # No image-name kill anywhere.
    assert "taskkill" not in guard
    assert "Stop-Process -Id" in guard


def test_guard_waits_bounded_and_fails_closed(guard):
    assert "AddSeconds(30)" in guard
    # Process-list failure refuses instead of proceeding blind.
    assert "Could not list running processes" in guard
    for code in ("exit 10", "Exit-Guard 11", "Exit-Guard 12",
                 "Exit-Guard 13", "Exit-Guard 14"):
        assert code in guard or code.replace("exit", "Exit-Guard") in guard


def test_guard_downgrade_and_lock_checks(guard):
    assert "Refusing to downgrade" in guard
    assert "DisplayVersion" in guard
    assert "Compare-VersionParts" in guard
    # Lock proof opens payload files with no sharing, before any
    # deletion, and retries only the still-locked subset.
    assert "FileShare]::None" in guard
    assert "Assert-PayloadUnlocked" in guard
    # Uninstaller itself is excluded from the preuninstall lock
    # check (it is the running process) but included on install.
    assert "$Mode -eq 'preinstall'" in guard


def test_guard_never_touches_user_data(guard):
    # No deletion, no data-dir references: the guard only stops
    # processes and proves files unlocked.
    assert "Remove-Item" not in guard
    assert "com.melyron.desktop" not in guard
    assert "secrets.env" not in guard


# --- static: smoke proves the installer invariants ---------------------


def test_smoke_covers_installer_refusals_and_survival(smoke):
    # Same-named process from another directory survives.
    assert "Start-OtherNameProcess" in smoke
    assert "Assert-OtherNameProcessAlive" in smoke
    # Upgrade while running: success-with-old-process-alive and
    # refusal-with-payload-removed are both failures.
    assert "upgrade-while-running" in smoke
    assert "Get-InstallDirProcesses" in smoke
    # Downgrade and locked-payload refusals leave payload intact.
    assert "downgrade-refusal" in smoke
    assert "99.0.0" in smoke
    assert "locked-payload-refusal" in smoke
    assert "FileShare]::None" in smoke
    # Honest upgrade-proof labeling.
    assert "PreviousInstallerPath" in smoke
    assert "simulated-payload-change" in smoke
    assert "two-version" in smoke


def test_smoke_uninstall_assertions(smoke):
    for marker in (
        "Shortcut survived uninstall",
        "Uninstall registry entry survived uninstall",
        "scheduled task remained after uninstall",
        "smoke-user-data-marker.txt",
        "User database was deleted by uninstall",
    ):
        assert marker in smoke


# --- behavioural: schema-too-new startup guard --------------------------


def _make_db(data_dir: Path, revision: str) -> Path:
    db_path = data_dir / "melyron.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE alembic_version (version_num VARCHAR(32))")
        conn.execute(
            "INSERT INTO alembic_version (version_num) VALUES (?)", (revision,)
        )
        conn.execute("CREATE TABLE user_data (id INTEGER PRIMARY KEY, note TEXT)")
        conn.execute("INSERT INTO user_data (note) VALUES ('keep me')")
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_run_migrations_refuses_newer_schema(tmp_path, monkeypatch):
    """Downgrade barrier 2: an older backend must not start against
    a database stamped by a newer version, and must not modify it."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    db_path = _make_db(tmp_path, "zzzz_future_revision")
    with pytest.raises(SystemExit) as excinfo:
        desktop_entry.run_migrations(tmp_path)
    assert "newer Melyron version" in str(excinfo.value)
    conn = sqlite3.connect(db_path)
    try:
        revision = conn.execute(
            "SELECT version_num FROM alembic_version"
        ).fetchone()[0]
        note = conn.execute("SELECT note FROM user_data").fetchone()[0]
    finally:
        conn.close()
    assert revision == "zzzz_future_revision"
    assert note == "keep me"
    # No backup/migration state was created on the refusal path.
    assert not (tmp_path / "backups").exists()


def test_run_migrations_accepts_current_head(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    cfg = desktop_entry._alembic_config(tmp_path / "melyron.db")
    from alembic.script import ScriptDirectory

    heads = ScriptDirectory.from_config(cfg).get_heads()
    assert len(heads) == 1
    _make_db(tmp_path, heads[0])
    # Already at head: no-op, no backup, no error.
    desktop_entry.run_migrations(tmp_path)
    assert not (tmp_path / "backups").exists()
