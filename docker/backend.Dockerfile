# Backend images, multi-stage: build tools never reach runtime
# (M-08), Python deps install from the hashed lockfile only
# (M-07/D-01). Two runtime targets (D-06):
#   runtime         slim API image, NO Playwright/Chromium; PDF
#                   rendering is dispatched to the light queue
#                   (REPORT_RENDER_MODE=worker in compose).
#   runtime-worker  worker image with Chromium for PDF rendering.
# A plain `docker build` builds the last target (runtime-worker),
# preserving the previous single-image behaviour.
# Base images are tag-pinned; pin by digest in your deployment
# overlay (Dependabot proposes digest updates, see
# .github/dependabot.yml and docs/operations/SCALING.md).
FROM python:3.12-slim AS builder

RUN sed -i 's|^URIs: http://deb.debian.org|URIs: https://deb.debian.org|' /etc/apt/sources.list.d/debian.sources
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libffi-dev \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY backend/requirements.lock.txt ./requirements.lock.txt
# --require-hashes pins every package (including torch from the
# PyTorch CPU extra index, D-05) to an exact reviewed artifact.
RUN pip install --upgrade "pip==24.3.1" \
    && pip install --require-hashes -r requirements.lock.txt \
    && playwright install chromium

FROM python:3.12-slim AS runtime-base

RUN sed -i 's|^URIs: http://deb.debian.org|URIs: https://deb.debian.org|' /etc/apt/sources.list.d/debian.sources
# Runtime libraries only — no compiler, no headers.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpango-1.0-0 libpangoft2-1.0-0 libcairo2 \
        libgdk-pixbuf-2.0-0 shared-mime-info \
        fonts-dejavu curl postgresql-client \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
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
COPY backend/ ./

# INF-4: /backups exists in the image owned by uid 10001 so a fresh
# named volume mounted there inherits that ownership instead of
# root:root (the services run read-only as melyron and cannot chown
# it at runtime). Pre-existing root-owned volumes need the one-time
# chown in docs/operations/RUNBOOKS.md.
RUN mkdir -p /app/storage/uploads /app/storage/reports /app/storage/figures /app/storage/models /backups \
    && useradd --create-home --uid 10001 melyron \
    && chown -R melyron:melyron /app /backups
USER melyron
# API liveness only. Worker/beat services inherit this image but do
# not serve HTTP: compose overrides it per service (celery inspect
# ping for workers, disabled for beat — INF-7).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

EXPOSE 8000
# API_WORKERS (P-02): multiple uvicorn processes per container;
# scale containers behind a proxy for more. In-process caches and
# the SSE registry are per-worker (documented in SCALING.md);
# rate limiting/leases stay in Redis.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${API_WORKERS:-2}"]

FROM runtime-base AS runtime

FROM runtime-base AS runtime-worker
USER root
COPY --from=builder /ms-playwright /ms-playwright
# INF-3: Chromium's system libraries (libnss3, libatk, libdrm, libgbm,
# libxkbcommon, libasound, ...) are not in the slim runtime base, so
# the downloaded browser could not launch at all. Install the exact
# apt dependency set for the pinned Playwright version instead of a
# hand-maintained package list that drifts across Debian releases.
RUN playwright install-deps chromium \
    && rm -rf /var/lib/apt/lists/* \
    && chown -R melyron:melyron /ms-playwright
USER melyron
