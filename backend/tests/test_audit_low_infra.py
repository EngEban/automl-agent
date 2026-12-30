"""INF Low guards (adversarial audit, infra batch).

1. .dockerignore patterns actually match under Docker semantics
   (root-relative, `**` = zero+ directories, parent match excludes
   contents, last matching line wins) -- verified with a matcher
   implementing those rules, not gitignore rules.
2. The RUNBOOKS chown command carries --env-file like every other
   compose command (without it ${...:?} interpolation aborts).
3. docker-compose.e2e.yml services carry the root stack's
   hardening shape.
4. Worker healthchecks prove pool children, not just the parent
   answering `inspect ping` (scripts/worker_healthcheck.py).
5. CI concurrency groups by head SHA, so a new head cannot cancel
   (and hide the failure of) the previous head's run.
"""
from __future__ import annotations

import fnmatch
import importlib.util
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


# --- 1. dockerignore -------------------------------------------------

def _segments_match(pattern: list[str], path: list[str]) -> bool:
    if not pattern:
        return not path
    if pattern[0] == "**":
        return any(
            _segments_match(pattern[1:], path[i:])
            for i in range(len(path) + 1)
        )
    if not path:
        return False
    return fnmatch.fnmatchcase(path[0], pattern[0]) and _segments_match(
        pattern[1:], path[1:]
    )


def _dockerignored(rel_path: str) -> bool:
    """Docker .dockerignore decision for a context-relative path."""
    ignored = False
    parts = rel_path.split("/")
    for line in _read(".dockerignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line[1:] if negated else line
        pattern = pattern.strip("/")  # Clean strips leading/trailing /
        pat_parts = pattern.split("/")
        # A pattern matching the path or any parent directory counts.
        if any(
            _segments_match(pat_parts, parts[:i])
            for i in range(1, len(parts) + 1)
        ):
            ignored = not negated
    return ignored


def test_dockerignore_excludes_secrets_caches_and_generated_output():
    for path in (
        ".env",                      # root env: ** matches zero dirs
        "backend/.env.local",
        "frontend/.env.production",
        "certs/server.pem",
        ".git/config",
        "backend/.venv/bin/python",
        "backend/app/__pycache__/main.cpython-312.pyc",
        "backend/.pytest_cache/v/cache/lastfailed",
        "backend/app.egg-info/PKG-INFO",
        "frontend/node_modules/next/package.json",
        "frontend/.next/BUILD_ID",
        "frontend/coverage/index.html",
        "frontend/tsconfig.tsbuildinfo",
        "frontend/test-results/e2e/trace.zip",
        "backend/storage/uploads/user-file.csv",
        "backend/tests/test_auth.py",
        "frontend/e2e/product-workflow.spec.ts",
        "app.log",
    ):
        assert _dockerignored(path), f"should be excluded: {path}"


def test_dockerignore_keeps_build_inputs():
    for path in (
        ".env.example",              # negation re-includes the example
        "backend/app/main.py",
        "backend/alembic/env.py",
        "backend/scripts/worker_healthcheck.py",
        "backend/requirements.lock.txt",
        "docker/backend.Dockerfile",
        "scripts/security/verify_pillow_imagemath_absent.py",
        "frontend/package.json",
        "frontend/src/app/page.tsx",
        "frontend/public/assets/brand/brand-mark.svg",
    ):
        assert not _dockerignored(path), f"should be in context: {path}"


# --- 2. runbook chown ------------------------------------------------

def test_runbook_compose_commands_carry_env_file():
    runbook = _read("docs/operations/RUNBOOKS.md")
    commands = re.findall(r"docker compose[^\n`]*docker-compose\.yml", runbook)
    assert commands, "no compose commands found in runbook"
    for command in commands:
        assert "--env-file .env" in command, command


# --- 3. e2e hardening ------------------------------------------------

def test_e2e_compose_services_are_hardened():
    compose = yaml.safe_load(_read("docker/docker-compose.e2e.yml"))
    for name, svc in compose["services"].items():
        assert svc.get("cap_drop") == ["ALL"], name
        assert "no-new-privileges:true" in svc.get("security_opt", []), name
        assert svc.get("mem_limit"), name
        assert svc.get("pids_limit"), name
        assert svc.get("stop_grace_period"), name
        assert svc.get("logging", {}).get("options", {}).get("max-size"), name
    # App services (non-root image user) also run read-only.
    for name in ("e2e-mock-provider", "e2e-migrate", "e2e-seed",
                 "e2e-api", "e2e-worker"):
        svc = compose["services"][name]
        assert svc.get("read_only") is True, name
        assert svc.get("init") is True, name
        assert any(t.startswith("/tmp:") for t in svc.get("tmpfs", [])), name
    # Root-entrypoint services keep only the caps prod grants them.
    assert set(compose["services"]["e2e-postgres"]["cap_add"]) == {
        "CHOWN", "DAC_OVERRIDE", "FOWNER", "SETGID", "SETUID"}
    assert set(compose["services"]["e2e-redis"]["cap_add"]) == {
        "CHOWN", "SETGID", "SETUID"}


# --- 4. worker pool healthcheck --------------------------------------

def _load_healthcheck():
    spec = importlib.util.spec_from_file_location(
        "worker_healthcheck", REPO / "backend/scripts/worker_healthcheck.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeInspect:
    def __init__(self, ping, stats):
        self._ping, self._stats = ping, stats

    def ping(self):
        return self._ping

    def stats(self):
        return self._stats


def _fake_proc(tmp_path: Path, states: dict[int, str]) -> Path:
    for pid, state in states.items():
        proc_dir = tmp_path / str(pid)
        proc_dir.mkdir()
        (proc_dir / "stat").write_text(
            f"{pid} (celeryd: pool) {state} 1 1 1", encoding="utf-8")
    return tmp_path


def test_worker_healthcheck_requires_live_pool(tmp_path):
    hc = _load_healthcheck()
    dest = "celery@host1"
    proc = _fake_proc(tmp_path, {101: "S", 102: "R", 103: "Z"})
    pong = {dest: {"ok": "pong"}}

    ok, _ = hc.check(_FakeInspect(pong, {dest: {"pool": {"processes": [101, 102]}}}),
                     dest, proc)
    assert ok
    # Parent pongs but pool is empty/dead/zombie: the old ping-only
    # check passed all three of these.
    for stats in ({dest: {"pool": {"processes": []}}},
                  {dest: {"pool": {"processes": [999]}}},
                  {dest: {"pool": {"processes": [101, 103]}}},
                  None):
        ok, message = hc.check(_FakeInspect(pong, stats), dest, proc)
        assert not ok, message
    # No pong at all (wrong destination / worker down).
    ok, _ = hc.check(_FakeInspect({}, None), dest, proc)
    assert not ok


def test_worker_healthchecks_wired_in_compose_and_image():
    prod = yaml.safe_load(_read("docker/docker-compose.yml"))
    for name in ("autodata-worker", "autodata-worker-light"):
        test = prod["services"][name]["healthcheck"]["test"]
        assert test == ["CMD", "python", "scripts/worker_healthcheck.py"], name
    e2e = yaml.safe_load(_read("docker/docker-compose.e2e.yml"))
    assert e2e["services"]["e2e-worker"]["healthcheck"]["test"] == [
        "CMD", "python", "scripts/worker_healthcheck.py", "e2e-worker"]
    # The script ships in the runtime image (runtime-base COPY).
    assert "backend/scripts/worker_healthcheck.py" in _read(
        "docker/backend.Dockerfile")
    # CI proves workers with the same check, not a bare ping.
    ci = _read(".github/workflows/ci.yml")
    assert ci.count("worker_healthcheck.py") >= 4
    assert "inspect ping --timeout" not in ci


# --- 5. CI concurrency -----------------------------------------------

def test_ci_concurrency_groups_by_head_sha_not_ref():
    ci = yaml.safe_load(_read(".github/workflows/ci.yml"))
    group = ci["concurrency"]["group"]
    # Grouping by github.ref let a new head cancel the previous
    # head's in-flight run, hiding its failure; by head SHA only
    # duplicate events for the same commit cancel each other.
    assert "head.sha" in group and "github.sha" in group
    assert "github.ref" not in group
