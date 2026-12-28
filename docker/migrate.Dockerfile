# Minimal image for explicit Alembic migrations (M-11 gate).
# Pinned versions; update via Dependabot (docker ecosystem).
FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --upgrade "pip==24.3.1" \
    && pip install alembic==1.16.5 sqlalchemy==2.0.59 \
        psycopg2-binary==2.9.13 pydantic-settings==2.14.2

COPY backend/alembic.ini ./alembic.ini
COPY backend/alembic/ ./alembic/
COPY backend/app/__init__.py ./app/__init__.py
COPY backend/app/config/ ./app/config/
COPY backend/app/db/ ./app/db/
