# Backend images, multi-stage: build tools never reach runtime
# (M-08), Python deps install from the hashed lockfile only
# (M-07/D-01). Two runtime targets (D-06):
#   runtime         slim API image, NO Playwright/Chromium; PDF
#                   rendering is dispatched to the light queue
#                   (REPORT_RENDER_MODE=worker in compose).
#   runtime-worker  training-queue worker, NO Chromium (INF-M8:
#                   training never renders PDFs).
#   runtime-worker-light  light-queue worker with Chromium for PDF
#                   rendering (imports/agent/light queues).
#   runtime-e2e     light worker + e2e guard/mock/seed scripts.
#                   A plain `docker build` builds this last target,
#                   which is what docker/docker-compose.e2e.yml
#                   relies on; production compose always names its
#                   target explicitly and never ships e2e scripts.
# The Debian release is pinned explicitly (-bookworm) so base-image
# moves are deliberate, reviewed changes. Playwright 1.66 supports
# Debian 12/13; its driver Node also needs libatomic.so.1, which the
# slim images do not ship, so libatomic1 is installed wherever the
# Playwright CLI/driver runs (builder browser stage, light worker).
# INF-M4: base images are digest-pinned below (resolved
# 2026-12-29); Dependabot's docker ecosystem proposes digest
# updates for FROM lines (see .github/dependabot.yml).
# INF-17: apt packages are deliberately NOT version-pinned. Debian
# point releases remove superseded package versions from the pool,
# so an exact apt pin breaks rebuilds of an unchanged Dockerfile;
# the controls are the pinned base image, HTTPS-only sources and
# --no-install-recommends. Reproducible apt would need a
# snapshot.debian.org source pin (see docs/operations/DEPENDENCIES.md).
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS builder

RUN sed -i 's|^URIs: http://deb.debian.org|URIs: https://deb.debian.org|' /etc/apt/sources.list.d/debian.sources
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libffi-dev libatomic1 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY backend/requirements.lock.txt ./requirements.lock.txt
# --require-hashes pins every package (including torch from the
# PyTorch CPU extra index, D-05) to an exact reviewed artifact.
# INF-17: pip itself is hash-pinned too. The version+hashes are
# copied verbatim from the pip entry in
# backend/requirements-dev.lock.txt (via pip-api); when that entry
# moves, update this line in the same change. Hashes only work in
# a requirements file, hence the printf to a temp file.
RUN printf '%s\n' 'pip==26.3.1 --hash=sha256:5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb --hash=sha256:ee241985dd691cdaad474d27452e5014a546fb24b174c8b6419f8b77792c6a79' > /tmp/pip-requirement.txt \
    && pip install --require-hashes -r /tmp/pip-requirement.txt \
    && rm /tmp/pip-requirement.txt \
    && pip install --require-hashes -r requirements.lock.txt

# INF-17/INF-M8: Chromium downloads only in this stage, which only
# the runtime-worker-light target copies from; building the API or
# training-worker targets no longer downloads a browser they never
# ship.
FROM builder AS browser
# Headless shell only: report rendering never opens a headed browser
# or a branded channel in Docker, so the full Chromium download is
# dead weight in the light-worker image.
RUN playwright install --only-shell chromium

FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS runtime-base

RUN sed -i 's|^URIs: http://deb.debian.org|URIs: https://deb.debian.org|' /etc/apt/sources.list.d/debian.sources
# Runtime libraries only — no compiler, no headers.
# postgresql-client-16 from PGDG: bookworm's stock client is PG15 and
# pg_dump refuses to dump the PG16 compose server, so scheduled
# backups could never succeed in the compose deployment.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpango-1.0-0 libpangoft2-1.0-0 libcairo2 \
        libgdk-pixbuf-2.0-0 shared-mime-info \
        fonts-dejavu curl gnupg \
    && install -d /usr/share/postgresql-common/pgdg \
    && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
        | gpg --dearmor -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.gpg \
    && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.gpg] https://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        postgresql-client-16 \
    && apt-get purge -y gnupg && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH="/opt/venv/bin:$PATH"
# INF-16: MPLCONFIGDIR points at the writable tmpfs /tmp; the
# default ~/.config/matplotlib is on the read-only root filesystem
# in compose, so matplotlib font-cache writes would fail/warn.

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
# CVE-2026-137940 boundary: strip vulnerable ImageMath from runtime
# (app also blocks its import); Melyron decodes JPEG/PNG/WEBP/BMP only.
RUN rm -f /opt/venv/lib/python3.12/site-packages/PIL/ImageMath.py \
        /opt/venv/lib/python3.12/site-packages/PIL/ImageMath.pyi \
        /opt/venv/lib/python3.12/site-packages/PIL/_imagingmath*.so \
        /opt/venv/lib/python3.12/site-packages/PIL/_imagingmath.pyi \
        /opt/venv/lib/python3.12/site-packages/PIL/__pycache__/ImageMath.*
# Build-time proof: fail the image build if ImageMath is importable
# again or if Pillow/Image/ImageOps broke. Runs in runtime-base, so
# both final targets (runtime, runtime-worker) inherit the proof.
COPY scripts/security/verify_pillow_imagemath_absent.py /tmp/verify_pillow_imagemath_absent.py
RUN python /tmp/verify_pillow_imagemath_absent.py && rm /tmp/verify_pillow_imagemath_absent.py
# INF-17: narrow runtime copy. The old `COPY backend/ ./` shipped
# the test suite (11 MB), dev scripts, lockfiles and pyproject into
# every runtime image. Entrypoints verified: uvicorn app.main:app
# (CMD below), celery -A app.worker.worker:celery_app (compose
# worker/beat), alembic -c /app/alembic.ini (e2e migrate uses this
# image), and the scripts compose/operations actually invoke in a
# container: backup_restore_drill (RUNBOOKS) and
# scrub_legacy_source_paths (one-time stored-secret scrub against
# the production DB). INF-M8: e2e guard/mock/seed scripts live only
# in the runtime-e2e target; dev-only scripts (check_*,
# load_simulation, smoke_*) stay out entirely.
COPY backend/app/ ./app/
COPY backend/alembic/ ./alembic/
COPY backend/alembic.ini ./alembic.ini
COPY backend/scripts/backup_restore_drill.py backend/scripts/backup_restore.py \
     backend/scripts/beat_with_heartbeat.py \
     backend/scripts/worker_healthcheck.py \
     backend/scripts/scrub_legacy_source_paths.py ./scripts/

# INF-4: /backups exists in the image owned by uid 10001 so a fresh
# named volume mounted there inherits that ownership instead of
# root:root (the services run read-only as melyron and cannot chown
# it at runtime). Pre-existing root-owned volumes need the one-time
# chown in docs/operations/RUNBOOKS.md.
RUN mkdir -p /app/storage/uploads /app/storage/reports /app/storage/figures /app/storage/models /backups /beat-state \
    && useradd --create-home --uid 10001 melyron \
    && chown -R melyron:melyron /app /backups /beat-state
USER melyron
# INF-H5: no HEALTHCHECK on runtime-base. Only the API stage below
# declares one; worker/beat stages must never inherit an HTTP check
# they cannot pass (the old inherited /health check plus per-service
# compose overrides were the review/Gate-8 conflict).
EXPOSE 8000
# API_WORKERS (P-02): multiple uvicorn processes per container;
# scale containers behind a proxy for more. In-process caches and
# the SSE registry are per-worker (documented in SCALING.md);
# rate limiting/leases stay in Redis.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${API_WORKERS:-2}"]

FROM runtime-base AS runtime
# INF-H5 unified semantics (Gate 7/8 intent): backend health is
# readiness (/ready: DB/Redis/storage), not liveness (/health).
# Frontend depends_on service_healthy therefore waits for a backend
# that can actually serve. Compose repeats this check explicitly so
# the merge resolution is visible in one place.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)" || exit 1

FROM runtime-base AS runtime-beat
# INF-H6: beat has no image healthcheck; compose checks the
# heartbeat file written by scripts/beat_with_heartbeat.py.

FROM runtime-base AS runtime-worker
# INF-M8: training queue only — no Chromium, no e2e scripts. PDF
# rendering is routed to the light queue (reports.render_pdf).

FROM runtime-base AS runtime-worker-light
USER root
COPY --from=browser /ms-playwright /ms-playwright
# INF-3: Chromium's system libraries (libnss3, libatk, libdrm, libgbm,
# libxkbcommon, libasound, ...) are not in the slim runtime base, so
# the downloaded browser could not launch at all. Install the exact
# apt dependency set for the pinned Playwright version instead of a
# hand-maintained package list that drifts across Debian releases.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 \
    && playwright install-deps chromium \
    && rm -rf /var/lib/apt/lists/* \
    && chown -R melyron:melyron /ms-playwright
USER melyron

FROM runtime-worker-light AS runtime-e2e
# INF-M8: e2e-only scripts (guard/mock/seed) exist solely in this
# target, built by docker/docker-compose.e2e.yml via the default
# (last) target. Production targets above must never copy them.
COPY backend/scripts/e2e_guard.py backend/scripts/e2e_mock_provider.py \
     backend/scripts/e2e_seed_user.py ./scripts/
