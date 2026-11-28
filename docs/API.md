# API reference

The FastAPI schema is available at /openapi.json; Swagger UI is at /docs when the backend is running. The application mounts its main router under /api.

Protected endpoints use Authorization: Bearer <access_token>. Registration, verification, login, Google OAuth initiation/callback, and health endpoints are public. Session, chat, run, artifact, prediction, and legacy analysis endpoints are scoped to the authenticated user.

## Root and health

| Method | Path | Purpose |
| --- | --- | --- |
| GET | / | Application name, version, health, and docs path. |
| GET | /health | Basic process health. |
| GET | /api/health/ | API health and version. |
| GET | /api/health/agent/config | Safe Pipeline Agent configuration and supported modes; no API keys. |
| GET | /api/health/agent/tools | Registered Pipeline Agent tools and argument schemas. |

## Authentication

| Method | Path | Request and result |
| --- | --- | --- |
| POST | /api/auth/register | Email and password; creates an inactive account and attempts to send a verification email. |
| GET | /api/auth/verify-email?token=... | Verifies the account and redirects to the frontend login URL. |
| POST | /api/auth/login | Email and password; returns a bearer token and user. The account must be active. |
| GET | /api/auth/google/start?next=/workspace | Starts server-side Google OpenID Connect. The return path must be relative to the frontend origin. |
| GET or POST | /api/auth/google/callback | Google callback. Consumes one-time state, validates PKCE, nonce, and signed ID-token claims; establishes the regular application cookies and redirects to the frontend. |
| GET | /api/auth/me | Current authenticated user. |
| POST | /api/auth/push-subscription | Stores the current user's browser push subscription. |

## Sessions and datasets

| Method | Path | Request and result |
| --- | --- | --- |
| POST | /api/sessions | JSON with name, url, and optional target_column and notes; creates a URL-backed session. |
| POST | /api/sessions/upload | Multipart name, file, and optional target_column and notes; creates an uploaded-data session. |
| POST | /api/sessions/kaggle | JSON with name, kaggle_ref, and optional target and notes; invokes Kaggle only for this operation. |
| GET | /api/sessions?limit=50&offset=0 | Lists the current user's sessions. |
| GET | /api/sessions/{session_id} | Reads one owned session, including dataset metadata, without returning its internal source path. |
| DELETE | /api/sessions/{session_id} | Deletes an owned session. |

The loader accepts CSV, TSV, JSON, JSON Lines, XLSX, and XLS files. Upload size and row-sampling limits are configured in Settings. Uploads are streamed to generated storage names and checked against the configured size limit and declared file format. Kaggle authentication occurs only when a Kaggle operation is invoked.

## Agent chat and modes

| Method | Path | Request and result |
| --- | --- | --- |
| POST | /api/chat/{session_id} | JSON with message, mode (simple or advanced), and optional analysis_options; returns HTTP 202 with run_id, status, and status_url. |
| GET | /api/chat/{session_id}/messages | Lists persisted messages for an owned session. |

Advanced mode accepts analysis_options.target_column and analysis_options.task_type (classification or regression). Options are rejected in Simple mode. Idempotency-Key is an optional request header for safe retry of a chat submission.

## Run lifecycle and events

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /api/runs/{run_id} | Reads run status and progress fields. |
| POST | /api/runs/{run_id}/approve | Approves a pending plan; JSON body contains plan_id. |
| POST | /api/runs/{run_id}/cancel | Requests cancellation at a safe execution checkpoint; returns HTTP 202. |
| GET | /api/runs/{run_id}/events | Server-Sent Events stream. Send the last seen event UUID in Last-Event-ID to resume. |
| GET | /api/runs/{run_id}/events/history?limit=50&cursor=... | Reads a durable event page and returns items, next_cursor, and has_more. |

Events are persisted before delivery. The history limit is 1-200; cursors must identify an event belonging to that run. The stream sends event IDs, event types, and JSON event data.

## Artifacts and prediction

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /api/artifacts/{session_id} | Lists safe artifact metadata for an owned session; filesystem paths are not returned. |
| GET | /api/artifacts/{session_id}/report | Downloads the latest PDF report. |
| GET | /api/artifacts/{session_id}/notebook | Downloads the generated Jupyter notebook. |
| GET | /api/artifacts/{session_id}/dataset | Downloads the original uploaded dataset when available. |
| GET | /api/artifacts/{session_id}/cleaned-dataset | Downloads the latest cleaned-data CSV. |
| GET | /api/predict/models/{session_id} | Lists registered model versions for an owned session. |
| POST | /api/predict/{model_version_id} | JSON body { "records": [{ ... }] }; returns original-label predictions and optional probabilities. |

Reports are generated by the Pipeline Agent's report tool as part of an analysis workflow; there is no separate report-creation endpoint.

## Legacy Celery analysis routes

The older task-ID flow remains registered for compatibility and requires a bearer token. Each newly submitted task is associated with a database session and its requesting user before it is queued. Status and downloads verify ownership through both the run and parent session; task IDs alone do not grant access. Tasks submitted before this ownership record was introduced are unavailable through these protected routes.

- POST /api/analysis/analyze/upload accepts multipart file and optional target_column.
- POST /api/analysis/analyze/url accepts a URL and optional target.
- GET /api/analysis/status/{task_id} polls the Celery task.
- GET /api/analysis/download/report/{task_id} and /api/analysis/download/model/{task_id} download task artifacts.

These routes are separate from the session/run API. New frontend work should use the authenticated session and run lifecycle instead of relying on this legacy flow.

## Contract source

The live OpenAPI schema is authoritative for field constraints and response models. This document summarizes the backend contracts; it does not add routes or change authentication behavior.
