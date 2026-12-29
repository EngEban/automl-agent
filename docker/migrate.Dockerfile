# Minimal image for explicit Alembic migrations (M-11 gate).
#
# INF-11: dependencies install with --require-hashes from
# docker/migrate-requirements.lock.txt, a verbatim subset of
# backend/requirements.lock.txt (the single source of truth; drift is
# gated by backend/scripts/check_requirements_lock_sync.py in CI).
# The subset includes cryptography because alembic/env.py imports
# app.config.settings, and app/pillow_guard.py because
# app/__init__.py installs it — both were missing before, so this
# image could not import the app at all (root stack was never
# boot-tested; see the compose smoke in CI, INF-8).
# INF-M4: base image digest-pinned (same digest as
# docker/backend.Dockerfile, resolved 2026-12-29); Dependabot's
# docker ecosystem proposes digest updates for FROM lines.
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY docker/migrate-requirements.lock.txt ./migrate-requirements.lock.txt
# INF-17: pip itself is hash-pinned (version+hashes copied verbatim
# from the pip entry in backend/requirements-dev.lock.txt; keep in
# sync with docker/backend.Dockerfile). Hashes only work in a
# requirements file, hence the printf to a temp file.
RUN printf '%s\n' 'pip==26.3.1 --hash=sha256:5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb --hash=sha256:ee241985dd691cdaad474d27452e5014a546fb24b174c8b6419f8b77792c6a79' > /tmp/pip-requirement.txt \
    && pip install --require-hashes -r /tmp/pip-requirement.txt \
    && rm /tmp/pip-requirement.txt \
    && pip install --require-hashes -r migrate-requirements.lock.txt \
    && rm migrate-requirements.lock.txt

COPY backend/alembic.ini ./alembic.ini
COPY backend/alembic/ ./alembic/
COPY backend/app/__init__.py ./app/__init__.py
COPY backend/app/pillow_guard.py ./app/pillow_guard.py
COPY backend/app/config/ ./app/config/
COPY backend/app/db/ ./app/db/

# Non-root, same uid as the backend image; migrations need no write
# access to /app (bytecode writing is disabled above).
RUN useradd --create-home --uid 10001 melyron \
    && chown -R melyron:melyron /app
USER melyron
