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
# Base image is tag-pinned; digest pinning is tracked in
# docs/operations/CI_MANUAL_CHANGES.md (Dependabot docker ecosystem
# watches this directory for the FROM line).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY docker/migrate-requirements.lock.txt ./migrate-requirements.lock.txt
RUN pip install --upgrade "pip==24.3.1" \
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
