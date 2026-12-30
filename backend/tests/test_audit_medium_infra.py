"""INF-M1..M10 config guards (audit Mediums, infra batch).

Text/YAML-level guards in the style of
test_audit_high_healthchecks.py: they pin the security-relevant
shape of CI/compose/Dockerfiles so a future edit cannot silently
unpin an action, re-ship Chromium in the training image, or
regress the queue-depth gauge to the unused `celery` queue.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def test_ci_actions_are_sha_pinned():
    ci = _read(".github/workflows/ci.yml")
    uses = re.findall(r"uses:\s*(\S+)", ci)
    assert uses, "no actions found"
    for ref in uses:
        assert re.search(r"@[0-9a-f]{40}$", ref), f"unpinned action: {ref}"


def test_ci_proves_light_worker_and_beat_and_pillow_expiry():
    ci = _read(".github/workflows/ci.yml")
    assert "autodata-worker-light" in ci and "worker_healthcheck.py" in ci
    assert "celerybeat-heartbeat" in ci
    assert "Pillow CVE ignore expiry" in ci
    assert "perf-flaky" in ci and "check_flaky.py" in ci
    assert "--test-coverage-lines=85" in ci
    assert "trivy@sha256:" in ci


def test_base_images_digest_pinned():
    for rel in ("docker/backend.Dockerfile", "docker/frontend.Dockerfile",
                "docker/migrate.Dockerfile"):
        for line in _read(rel).splitlines():
            if line.startswith("FROM ") and " AS " in line or line.startswith("FROM python") or line.startswith("FROM node"):
                if "builder" in line or "runtime" in line or "browser" in line:
                    continue
                assert "@sha256:" in line, f"{rel}: floating base: {line}"


def test_training_image_has_no_chromium_or_e2e_scripts():
    dockerfile = _read("docker/backend.Dockerfile")
    stages = {}
    for chunk in dockerfile.split("\nFROM ")[1:]:
        header = chunk.splitlines()[0]
        stages[header.rsplit(" AS ", 1)[-1].strip()] = chunk
    assert "ms-playwright" not in stages["runtime-worker"]
    assert "ms-playwright" in stages["runtime-worker-light"]
    # e2e scripts only in the e2e target, never in runtime-base.
    assert "e2e_seed_user" not in stages["runtime-base"]
    assert "e2e_seed_user" in stages["runtime-e2e"]
    compose = yaml.safe_load(_read("docker/docker-compose.yml"))
    assert compose["services"]["autodata-worker"]["build"]["target"] == "runtime-worker"
    assert compose["services"]["autodata-worker-light"]["build"]["target"] == "runtime-worker-light"


def test_compose_network_segmentation_and_hardening():
    compose = yaml.safe_load(_read("docker/docker-compose.yml"))
    services = compose["services"]
    assert compose["networks"]["data"]["internal"] is True
    assert services["postgres"]["networks"] == ["data"]
    assert services["redis"]["networks"] == ["data"]
    assert services["frontend"]["networks"] == ["edge"]
    for name, svc in services.items():
        assert svc.get("stop_grace_period"), name
    for name in ("backend", "autodata-worker", "autodata-worker-light",
                 "autodata-beat", "frontend"):
        assert services[name].get("init") is True, name
    # Redis password not in argv/healthcheck.
    redis = services["redis"]
    assert "requirepass" not in str(redis.get("command", ""))
    assert "-a" not in str(redis["healthcheck"]["test"])
    # Beat state on a volume, not tmpfs.
    beat = services["autodata-beat"]
    assert beat["environment"]["BEAT_SCHEDULE_FILE"].startswith("/beat-state/")
    assert "beat_state" in compose["volumes"]


def test_dependabot_ignores_scoped_and_compose_ecosystem():
    dep = yaml.safe_load(_read(".github/dependabot.yml"))
    ecosystems = [u["package-ecosystem"] for u in dep["updates"]]
    assert "docker-compose" in ecosystems
    pip = next(u for u in dep["updates"] if u["package-ecosystem"] == "pip")
    scoped = {i["dependency-name"]: i.get("update-types") for i in pip["ignore"]}
    assert scoped["scikit-learn"] is not None  # patch PRs still flow
    assert scoped["torch"] is None  # pair stays fully manual


def test_env_example_has_no_passing_placeholders():
    env = _read(".env.example")
    assert "your_google_client_id_here" not in env
    assert "re_your_resend_api_key_here" not in env
    assert "POSTGRES_PASSWORD=postgres" not in env
    assert "DEPLOYMENT_MODE=remote" in env  # proxied-deploy warning


def test_metrics_queue_depth_per_real_queue(monkeypatch, tmp_path):
    from app.services import metrics

    monkeypatch.setenv("BEAT_HEARTBEAT_FILE", str(tmp_path / "hb"))
    (tmp_path / "hb").write_text("x")
    text = metrics.render_prometheus()
    for queue in ("training", "imports", "agent", "light"):
        assert f'melyron_celery_queue_depth{{queue="{queue}"}}' in text
    assert "client.llen('celery')" not in _read("backend/app/services/metrics.py")
    assert "melyron_backup_age_seconds" in text
    import re
    assert re.search(r"melyron_beat_heartbeat_age_seconds [01](\.0+)?\b", text)
    assert "melyron_process_info{" in text


def test_lock_sync_reverse_direction(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "check_requirements_lock_sync",
        REPO / "backend/scripts/check_requirements_lock_sync.py",
    )
    assert spec is not None and spec.loader is not None
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("fastapi==1.0\n", encoding="utf-8")
    lock = tmp_path / "requirements.lock.txt"
    lock.write_text(
        "fastapi==1.0 \\\n    --hash=sha256:abc\n    # via -r requirements.txt\n"
        "removed-direct==2.0 \\\n    --hash=sha256:def\n    # via -r requirements.txt\n"
        "stale-transitive==3.0 \\\n    --hash=sha256:ghi\n    # via removed-direct\n"
        "orphan==4.0 \\\n    --hash=sha256:jkl\n    # via ghost-parent\n",
        encoding="utf-8",
    )
    problems = checker.check_pair(requirements, lock)
    assert any("removed-direct" in p and "not" in p for p in problems)
    assert any("orphan" in p and "ghost-parent" in p for p in problems)
    # Subset mode (migrate pair) skips the reverse direction.
    assert checker.check_pair(requirements, lock, reverse=False) == []


def test_inf_m12_pdf_staging_survives_failure_and_publishes_atomically():
    report_tasks = (REPO / "backend/app/tasks/report_tasks.py").read_text(encoding="utf-8")
    generator = (REPO / "backend/app/core/report_generator.py").read_text(encoding="utf-8")
    # Worker renders to a unique staging file and os.replace-publishes;
    # staged HTML removed only after success (redelivery stays possible).
    assert "os.replace(staging, destination)" in report_tasks
    assert "staging.unlink(missing_ok=True)" in report_tasks
    assert "uuid.uuid4().hex" in generator
    assert "staged HTML kept for redelivery" in generator
    # No unconditional finally-unlink of the staged HTML remains.
    assert "finally:\n        html_path.unlink" not in generator


def test_fe_m2_reset_link_uses_fragment_not_query():
    notification = (
        REPO / "backend/app/services/notification_service.py"
    ).read_text(encoding="utf-8")
    assert "/login#reset_token=" in notification
    assert "/login?reset_token=" not in notification


def test_fresh_h1_internal_redis_host_allowed_remote():
    settings_src = _read("backend/app/config/settings.py")
    assert "REDIS_INTERNAL_HOSTS" in settings_src
    assert "internal_hosts" in settings_src


def test_fresh_h2_pg_client_16_and_backup_age_glob():
    dockerfile = _read("docker/backend.Dockerfile")
    assert "postgresql-client-16" in dockerfile
    metrics = _read("backend/app/services/metrics.py")
    assert 'glob("melyron-backup-*.tar.enc")' in metrics
    assert "melyron_email_outbox_rows" in metrics
    assert "email_delivery_status" not in metrics
