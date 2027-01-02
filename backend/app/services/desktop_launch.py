"""Per-launch desktop credentials: session secret + health identity.

The Tauri shell generates a fresh launch secret and instance id for
every app launch and passes them to the sidecar through its
environment (never the command line, never a file). The launch
secret is injected into the webview in memory only and must be
presented to ``POST /auth/desktop-session``; loopback reachability
plus forgeable Origin/header values are no longer enough, so another
local user who can reach the loopback port cannot mint a session as
the desktop owner.

Health identity is challenge-response, not a static banner: the
shell probes ``GET /health`` with a fresh random nonce and the
sidecar answers with its instance id plus
``HMAC-SHA256(launch_secret, "melyron-health-v1:<instance>:<nonce>")``.
A foreign process that won the port race (or an orphan from a
previous launch, which has different credentials) cannot produce
that proof, and a captured proof cannot be replayed against a new
nonce. The instance id and proof reveal nothing about the secret.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets

from app.config.settings import Settings, is_desktop_local

LAUNCH_SECRET_HEADER = "x-melyron-desktop-launch-secret"
HEALTH_NONCE_HEADER = "x-melyron-health-nonce"

# Shell-generated values are hex (32-byte secret, 16-byte instance).
# The backend also accepts the URL-safe alphabet so a manually
# provisioned secret of the same strength is not rejected for
# formatting alone; length is the security property.
_SECRET_RE = re.compile(r"^[A-Za-z0-9_-]{32,256}$")
_INSTANCE_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_NONCE_RE = re.compile(r"^[0-9a-f]{32,128}$")


def valid_launch_secret(value: str | None) -> bool:
    return bool(value) and bool(_SECRET_RE.match(value.strip()))


def valid_instance_id(value: str | None) -> bool:
    return bool(value) and bool(_INSTANCE_RE.match(value.strip()))


def launch_secret_matches(config: Settings, presented: str | None) -> bool:
    """Constant-time check; fails closed when unconfigured."""
    configured = (config.MELYRON_DESKTOP_LAUNCH_SECRET or "").strip()
    if not valid_launch_secret(configured) or not presented:
        return False
    return secrets.compare_digest(configured, presented.strip())


def health_proof(config: Settings, nonce: str | None) -> str | None:
    secret = (config.MELYRON_DESKTOP_LAUNCH_SECRET or "").strip()
    instance = (config.MELYRON_DESKTOP_INSTANCE_ID or "").strip()
    if (
        not valid_launch_secret(secret)
        or not valid_instance_id(instance)
        or not nonce
        or not _NONCE_RE.match(nonce.strip().lower())
    ):
        return None
    message = f"melyron-health-v1:{instance}:{nonce.strip().lower()}"
    return hmac.new(
        secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def health_payload(config: Settings, version: str, nonce: str | None) -> dict:
    """Liveness body; identity fields only in the desktop profile.

    Web/hosted health stays exactly ``{status, version}`` so no
    deployment fingerprint is added there. On desktop the instance
    id is always reported (it is not a credential) and the signed
    proof is added only for a well-formed shell nonce.

    Desktop also carries the sanitized worker summary (see
    app.services.worker_health) so a worker in the supervisor's
    give-up cooldown is visible in the UI instead of only in
    supervisor.log. ``status`` deliberately stays ``healthy`` while
    a worker is down: the API process is alive, and flipping the
    status would make the shell treat a live sidecar as hung and
    restart-loop it. Degradation rides in ``workers_degraded``.
    """
    payload: dict = {"status": "healthy", "version": version}
    if is_desktop_local(config):
        instance = (config.MELYRON_DESKTOP_INSTANCE_ID or "").strip()
        if valid_instance_id(instance):
            payload["instance_id"] = instance
            proof = health_proof(config, nonce)
            if proof is not None:
                payload["proof"] = proof
        from app.services.worker_health import (
            public_worker_health,
            workers_degraded,
        )

        workers = public_worker_health()
        if workers is not None:
            payload["workers"] = workers
            payload["workers_degraded"] = workers_degraded(workers)
        # Sanitized active-work counts so the shell can warn before
        # closing the window stops a training run / import /
        # benchmark (Batch 03). Omitted when the count is unknown
        # (database failure): the shell then closes without warning
        # rather than trapping the user, and liveness is unaffected.
        from app.services.desktop_active_work import active_work_counts

        active_work = active_work_counts()
        if active_work is not None:
            payload["active_work"] = active_work
    return payload
