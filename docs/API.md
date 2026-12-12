# Melyron API Reference

FastAPI mounts the application router under `/api`. The live schema at `/openapi.json` (Swagger UI: `/docs`) is authoritative for field constraints, response models, and generated OpenAPI details. Root process routes `/` and `/health` are outside the `/api` prefix.

## Authentication

Protected routes use the current-user dependency. It accepts an access token as `Authorization: Bearer <access_token>` or the backend access cookie. The frontend keeps the access token in memory and sends it as a bearer token; refresh and logout also use cookies and CSRF validation.

Public routes are registration, email verification, login, Google sign-in start/callback, the legacy Google code-exchange rejection route, and basic health/tool discovery. Other endpoint groups below state their protection at the group level.

Unauthenticated or invalid access normally returns `401`; inactive/deactivated accounts can return `403`. Owner-scoped resources return `404` when they are not available to the caller.

## Process health and agent configuration

`GET /` returns `name`, `version`, `status`, and `docs`. Current source returns version `0.2.0` and `status: "ok"`. `GET /health` returns `status: "healthy"`.

| Method and path | Access | Input | Response and errors |
| --- | --- | --- | --- |
| `GET /` | Public | None | Application name, version, health status, and docs path. |
| `GET /health` | Public | None | Process health status. |
| `GET /api/health/` | Public | None | `status` and `version`. |
| `GET /api/health/agent/config` | Access | None | Safe current-user Pipeline Agent settings: provider/model labels, configured-key flag, iteration/tool limits, and supported modes. Provider assignment lookup failure falls back to “not configured”; credentials are not returned. |
| `GET /api/health/agent/tools` | Public | None | Registered tool names, descriptions, and JSON argument schemas; returns an empty list if schemas cannot be loaded. |
| `GET /api/health/report-agent/status` | Access | None | Retained status route returning `enabled`, `available`, provider-assignment/connection flags, and a reason code. It is a status surface only; reports use the standard report service. |

## Authentication and account

### Sign-in

| Method and path | Access | Main request | Response and important errors |
| --- | --- | --- | --- |
| `POST /api/auth/register` | Public | JSON `{email, password}`; password minimum is eight characters. | Message confirming registration and verification email attempt. `400` if the email already exists; `422` for invalid input. New accounts start inactive. |
| `GET /api/auth/verify-email` | Public | Query `token`. | Redirects to the frontend login page after verification. `400` for invalid/expired token, `403` for deactivated account, `404` if the account is missing. |
| `POST /api/auth/login` | Public | JSON `{email, password}`. | `access_token`, `token_type`, and `user`; also sets the server-tracked browser session cookies. `401` for bad credentials, `403` for unverified or deactivated accounts. |
| `GET /api/auth/google/start` | Public | Optional `next` relative frontend destination. | Redirect to Google; validates and stores state/PKCE/nonce context server-side. Configuration or provider errors redirect to the frontend with an error result. |
| `GET or POST /api/auth/google/callback` | Public callback | Google callback fields; uses the configured redirect flow and one-time state cookie. | Redirect to the frontend and establishes the normal application session on success. Invalid state, OAuth, or token verification redirects with a safe error code. |
| `POST /api/auth/google` | Public | Legacy code-exchange body is not accepted. | `410` directing callers to the secure redirect flow. |
| `GET /api/auth/me` | Access | None | Current `UserRead` fields: ID, email, active flag, push subscription, and creation time. |
| `GET /api/auth/session` | Refresh/access cookies | None | Restores a valid cookie-backed session as `access_token`, `token_type`, and `user`. `401` if no valid tracked session exists. |
| `POST /api/auth/refresh` | Refresh cookie plus CSRF | Header `X-Refresh-Idempotency-Key` (UUID) and CSRF cookie/header pair; no JSON body. | Rotates the refresh session and returns a new access token and user. `400` for missing/invalid refresh idempotency key; `401` for expired, revoked, or reused refresh credentials. |
| `POST /api/auth/logout` | Session cookies plus CSRF | No JSON body. | Revokes the server-tracked session, clears auth cookies, and returns `message`/`revoked`. `401` if the session cannot be verified. |
| `POST /api/auth/push-subscription` | Access | JSON browser subscription object. | Message confirming the subscription was saved. |

### Account management

All routes below require an access session. State-changing routes also validate the CSRF cookie/header.

| Method and path | Main request | Response and important errors |
| --- | --- | --- |
| `GET /api/auth/account/profile` | None | `id`, `email`, `is_active`, `created_at`. |
| `PATCH /api/auth/account/profile` | JSON `{email, current_password}`. | Updated profile. Validation/password conflicts are returned as HTTP errors. |
| `POST /api/auth/account/password` | JSON `{current_password, new_password}`; new password is at least eight characters and at most 72 UTF-8 bytes. | Message; other active sessions are signed out. |
| `GET /api/auth/account/sessions` | None | Active session IDs, created/last-activity/expiry timestamps, and current-session flag. |
| `DELETE /api/auth/account/sessions/{session_id}` | Path ID. | `revoked` boolean; `404` if not owned/found. |
| `POST /api/auth/account/sessions/revoke-others` | No body. | `revoked_count`. |
| `GET /api/auth/account/export` | None | JSON metadata export as a downloadable file. |
| `POST /api/auth/account/deactivate` | JSON `{current_password, confirmation}`. | `deactivated` and message; clears auth cookies. Existing data is retained. |

## Dashboard

`GET /api/dashboard/summary` requires access. Optional query `activity_limit` defaults to 10 and is bounded to 1–20.

| Method and path | Input | Response and important errors |
| --- | --- | --- |
| `GET /api/dashboard/summary` | Query `activity_limit` (1–20, default 10). | Aggregate dashboard counts and bounded activity feed (`DashboardSummaryRead`). |

## Dataset sessions and lifecycle

All `/api/sessions` routes require access and operate only on the caller's owned datasets.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `POST /api/sessions` | JSON `name`, `url`, optional `target_column`, `notes`, `delimiter`, `has_header`, `archive_member`, `expected_sha256`, `preview_id`. | `201` `SessionRead`: dataset ID/name/source/status/metadata/target and timestamps. Remote source/preview errors may return `409`, `422`, `502`, `503`, or `504`. |
| `POST /api/sessions/url-preview` | JSON `url` and optional delimiter/header/archive member. | Bounded preview with columns, up to five sample rows, checksum, and preview ID; ZIP input may instead return archive members and request a member selection. |
| `POST /api/sessions/uci-preview` | JSON `{reference}` (UCI ID, name, or official URL). | Dataset metadata, variables, targets, missing counts, and sample rows. Unsupported repository records can return `import_supported: false` with a fallback message. |
| `POST /api/sessions/uci-import` | JSON `{name, preview_id, target_column?, notes?}`. | `201` `SessionRead` using the owner-scoped preview. Expired/invalid previews return `409`; size/source errors include `413`, `422`, `502`–`504`. |
| `POST /api/sessions/upload` | Multipart `name`, `file`, optional `target_column` and `notes`; required `Idempotency-Key` UUID header. | `201` `SessionRead`. Errors include `400` invalid key/empty file, `409` conflicting replay, `413` size limit, `422` unsupported content, and source/storage errors. |
| `POST /api/sessions/kaggle` | JSON `{name, kaggle_ref, target_column?, notes?}`. | `201` `SessionRead`. Kaggle credential/configuration errors return `503`; timeout/unreachable/invalid dataset errors are mapped to `504`/`502`/`422`. |
| `GET /api/sessions` | Query `limit` (1–100, default 50), `offset`, `search` (up to 100 chars), `archived_only`. | List of `SessionListItem` values for active or archived datasets. |
| `GET /api/sessions/recommendations` | None. | Up to five owner-scoped recent suggestions. |
| `POST /api/sessions/{session_id}/use` | Path ID. | Records explicit dataset use and returns a `SessionListItem`. `409` if archived; `404` if not owned/found. |
| `DELETE /api/sessions/{session_id}/recent` | Path ID. | `{dismissed}`; removes only the recent suggestion, not dataset data. `404` if not owned/found. |
| `GET /api/sessions/{session_id}` | Path ID. | `SessionRead` without exposing the internal source path; `404` if not owned/found. |
| `POST /api/sessions/{session_id}/archive` | Path ID. | Archived `SessionRead`; `404` not found, `503` if the change cannot be completed safely. |
| `POST /api/sessions/{session_id}/restore` | Path ID. | Restored `SessionRead`; `404` not found, `503` if the change cannot be completed safely. |
| `GET /api/sessions/{session_id}/delete-preview` | Path ID. | Dependency preview: runs, registry items, artifacts/files, counts, unsafe paths, a dependency fingerprint, and confirmation phrase. `409` if storage safety cannot be verified. |
| `DELETE /api/sessions/{session_id}` | JSON `{confirmation_phrase, dependency_fingerprint}` from the preview. | `deleted`, `cleanup_pending`, and preserved prediction-history count. `409` if a run/session is active, preview is stale, or confirmation differs; `503` if safe cleanup cannot complete. |
| `POST /api/sessions/{session_id}/feature-analysis` | JSON optional `target_column`, `task_type`; `max_features` is 1–50 (default 10). | Profile, dimensions, sampling state, relationships, and optional selector comparison. `409` for archived/unavailable data, `422` invalid dataset settings. |
| `PATCH /api/sessions/{session_id}` | JSON `{name}`. | Renamed `SessionRead`; `422` invalid name, `404` not owned/found, `503` safe update unavailable. |

URL and file support is implemented in the loader and upload validator; file size is bounded by `MAX_FILE_SIZE_MB`. The dataset picker uses session listing, recommendations, explicit use, recent dismissal, archive/restore, and preview-confirm-delete endpoints above.

## Pipeline Agent chat

All routes below require access.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `POST /api/chat/{session_id}` | JSON `message`, `mode` (`simple` or `advanced`), optional `analysis_options`, optional `report_mode`; optional `Idempotency-Key` header. Analysis options require Advanced mode. | `202` with `run_id`, `status`, and `status_url`. `404` if session not owned, `409` if archived or another run is active, `422` invalid request, `503` queue unavailable. |
| `GET /api/chat/{session_id}/messages` | Query `limit` (default 200). | Owned session's persisted messages: ID, role, content, and timestamp. |

## Standard AutoML planning and execution provenance

All routes below require access to an owned, active dataset.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `POST /api/runs/standard/plan` | JSON `{session_id, request}`; request text is 1–2,000 characters. | Suggested options, validated canonical configuration, setting explanations, `plan_id`, signed `approval_token`, and credential-free planning-provider attribution. Does not create a run. `409` unavailable/archived data, `422` unsupported settings or target clarification, `502` malformed provider response, `503` provider unavailable. |
| `POST /api/runs/standard` | JSON `session_id` plus either `options` or `execution_configuration` and its `planning_approval_token`. Optional `Idempotency-Key` header. Options can set target/task, feature selection, preprocessing, candidate models, CV folds/scoring, and bounded tuning. | `202` with run ID/status/status URL. The canonical configuration is revalidated against the saved dataset. `422` invalid/incompatible settings or missing target; `409` unavailable/archived dataset, active run, or mismatched idempotency key; `503` queue unavailable. No provider is needed for execution. |
| `GET /api/runs/{run_id}` | Path ID. | `AnalysisRunRead`: status/progress/timestamps, safe error and Agent response, event sequence, provider attributions, and `execution_provenance`. Provenance origin is `standard_manual`, `standard_ai_assisted`, or `agent`; standard execution does not require an execution provider. `404` if not owned/found. |

`Execution Provenance` is retrieved as a field on the owned run detail response; there is no separate provenance route. The record includes the validated configuration snapshots and, where applicable, planning/provider attribution and related experiment IDs.

## Run history, reruns, retries, approval, cancellation, and events

All routes require access to the owned run.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `GET /api/runs` | Query `page` (default 1), `page_size` (1–100, default 25), optional `status`, `date_from`, `date_to`, `search`, `sort_by` (`created_at`/`updated_at`), and `sort_order`. | Paged run items with dataset name, status/progress, target/task, timestamps, error summary, rerun eligibility, Agent response, and provider attribution. `422` invalid filters. |
| `POST /api/runs/{run_id}/rerun` | Required `Idempotency-Key` header (1–255 chars); no JSON body. | `202` and a new run ID/status URL for a replayable prior Agent request. `409` if not rerunnable, archived, active, non-replayable, or key reused for a different request; `503` dispatch unavailable. |
| `POST /api/runs/{run_id}/retry` | No body. | Re-dispatches the same still-queued run only before a worker claims it and only when the Redis lease is absent. Returns run ID/status/dispatch retry number. The dispatch retry limit is three. `409` if ineligible; `503` if execution state or dispatch is unavailable. |
| `POST /api/runs/{run_id}/approve` | JSON `{plan_id}`. | Queues the approved Agent plan and returns run ID/status. `404` plan/run unavailable; `409` run not awaiting approval or plan not pending; `503` dispatch failed. |
| `POST /api/runs/{run_id}/cancel` | No body. | `202` with run ID/status/event sequence/cancellation flag/message. Cancellation is cooperative at worker checkpoints; terminal runs are reported as already terminal. |
| `GET /api/runs/{run_id}/events/history` | Query `limit` (1–200, default 50), optional UUID `cursor`. | `items`, `next_cursor`, and `has_more`; events are persisted and ordered. `400` invalid cursor. |
| `GET /api/runs/{run_id}/events` | Optional `Last-Event-ID` header. | Server-Sent Events with event IDs, event types, and JSON payloads; reconnect from a valid event ID. `400` invalid cursor. |

## Artifacts and reports

All routes below require access to the owned session. File responses use safe download filenames; internal paths are not returned.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `GET /api/artifacts/{session_id}` | Session ID. | Artifact metadata: IDs/types, report formats/mode/generator/status, run ID, and download filenames. |
| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/download` | Optional `format` (`pdf` or `html`) for report artifacts. | Selected registered report, notebook, cleaned dataset, or model file. `404` missing/unavailable artifact or format. |
| `POST /api/artifacts/{session_id}/report` | JSON `report_mode` (`standard` or `ai` per current schema), optional `run_id`. | `ReportGenerationResponse`: report/artifact/run IDs, mode, generation status/formats, filenames, timestamp, and safe error fields. `409` if analysis is active or required saved training output is missing; standard generation failure can return `502`. The implementation uses the standard report service; it has no active separate Report Agent. |
| `GET /api/artifacts/{session_id}/report` | Optional `run_id`. | Latest PDF report for the session/run; `404` when unavailable. |
| `GET /api/artifacts/{session_id}/report-html` | Optional `run_id`. | Registered HTML report when present; `404` when unavailable. |
| `GET /api/artifacts/{session_id}/notebook` | Optional `run_id`. | Generated notebook file; `404` when unavailable. |
| `GET /api/artifacts/{session_id}/dataset` | Session ID. | Original uploaded data file when that session has one; `404` for other source types or unavailable data. |
| `GET /api/artifacts/{session_id}/cleaned-dataset` | Optional `run_id`. | Latest cleaned, unscaled CSV; `404` when unavailable. |

## Model Registry and prediction

All routes below require access. Registry and prediction routes verify the model version belongs to the current user; archived versions are excluded from active prediction.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `GET /api/models` | Query page/page_size, optional run/session IDs, search, classification/regression task, active_only, and sort field/order. | Paged registry items with lifecycle state, experiment/run/session references, metrics, artifact availability, and version count. |
| `GET /api/models/{model_version_id}` | Model ID. | Model detail adds feature schema/metadata, training configuration, hyperparameters, and sibling versions. `404` if not owned/found. |
| `GET /api/models/{model_version_id}/download` | Model ID. | Registered model bundle as a file. `404` model or artifact unavailable. |
| `POST /api/models/{model_version_id}/promote` | No body. | Updated registry item; `409` invalid lifecycle transition, `404` not owned/found. |
| `POST /api/models/{model_version_id}/archive` | No body. | Updated registry item; `409` invalid lifecycle transition, `404` not owned/found. |
| `POST /api/models/{model_version_id}/restore` | No body. | Updated registry item; `409` invalid lifecycle transition, `404` not owned/found. |
| `GET /api/predict/models/{session_id}` | Session ID. | Non-archived model summaries for the owned session: ID/name/version/metrics/status. |
| `POST /api/predict/{model_version_id}` | JSON `{records: [{...}]}`. | Compatibility multi-record prediction: predictions, optional probabilities/class labels/confidences, model ID/name. `422` invalid values, `404` model unavailable, `500` prediction failure. |
| `POST /api/predict/{model_version_id}/single` | JSON `{record: {...}}` with the model's exact feature schema. | Single prediction using the same prediction response fields. `422` invalid/mismatched input; `404` unavailable model. |
| `POST /api/predict/{model_version_id}/explain` | JSON `{record, prediction}`. | Local explanation support/reason, prediction/score/baseline, and feature contributions when supported. Input errors return `422`; unavailable model returns `404`. |
| `POST /api/predict/{model_version_id}/batch-csv` | Multipart `file` with a UTF-8 CSV header and required model feature columns. | Per-row success/error results, row counts, input/ignored columns, and optional class labels. Malformed CSV/header/schema errors return `400`/`413`/`415`/`422`; model unavailable is `404`. |
| `POST /api/prediction-history` | JSON operation type/status/duration, one or more owner model-version results, and optional batch summary. Inputs are bounded by the history schemas. | `201` detail with saved output summaries and model results. `404` if a model is not owned/found; invalid operation shape is `422`. |
| `GET /api/prediction-history` | Query page/page_size, optional operation type and model-version ID. | Owner-scoped paged history with operation and model summaries. `422` invalid model filter. |
| `GET /api/prediction-history/model-versions` | Query page/page_size (1–100). | Paged unique model-version filters already present in the owner's history. |
| `GET /api/prediction-history/{history_id}` | History ID. | Detail including model results/duration/error codes; `404` if not owned/found. |
| `DELETE /api/prediction-history/{history_id}` | History ID. | `204` on deletion; `404` if not owned/found. |

The frontend's model comparison evaluates a shared input independently against compatible selected models using the single-prediction API; there is no aggregate comparison endpoint.

## Advanced Visualization Lab

`GET /api/visualizations/{session_id}` requires access to the owned dataset. Query fields select chart type and bounded chart options: `chart` (`histogram`, `density`, `category_frequency`, `box`, `scatter`, `correlation`, `missingness`, or `evaluation`), axes/group/size, bins/bin width, histogram mode, numeric ranges, group values, fit, correlation features, row limit, and optional owned `run_id`.

| Method and path | Input/query | Response and important errors |
| --- | --- | --- |
| `GET /api/visualizations/{session_id}` | Chart selection and options listed above. | Session/run IDs, dimensions and sampling state, target/task, column summaries, available charts, bounded chart data, metadata, and limitations. `422` invalid chart options; `404` if the run is not owned/found; `409` if saved dataset data is unavailable. |

The route is read-only.

## User-managed AI provider profiles

All routes below require access and operate on the current user's profiles and assignments.

| Method and path | Main request | Response and important errors |
| --- | --- | --- |
| `GET /api/settings/ai-providers/catalog` | None. | Supported provider families and their endpoint, credential, configuration, and capability metadata. |
| `GET /api/settings/ai-providers/profiles` | None. | Current user's profile summaries; secret values are never returned. |
| `POST /api/settings/ai-providers/profiles` | JSON display name, provider ID, model identifier, optional endpoint/configuration/credential. | `201` safe profile response including configured flag and capability/connection status. Invalid provider/config returns structured management errors; missing encryption key returns `503`. |
| `GET /api/settings/ai-providers/profiles/{profile_id}` | Profile ID. | Owned profile; `404` if unavailable. |
| `PATCH /api/settings/ai-providers/profiles/{profile_id}` | JSON subset of display name, model identifier, endpoint URL, and configuration. | Updated safe profile. Validation/ownership errors return structured management errors. |
| `DELETE /api/settings/ai-providers/profiles/{profile_id}` | Profile ID. | `204`; structured error if not deletable/owned. |
| `PUT /api/settings/ai-providers/profiles/{profile_id}/credential` | JSON `{credential}`. | Updated safe profile; `503` when credential encryption is unavailable. |
| `DELETE /api/settings/ai-providers/profiles/{profile_id}/credential` | Profile ID. | Updated safe profile with credential removed. |
| `POST /api/settings/ai-providers/profiles/{profile_id}/test-connection` | Profile ID; explicit request, no body. | Connection status/category/message/capabilities/check time. Network tests are bounded; result-save errors return `500`. |
| `GET /api/settings/ai-providers/assignments` | None. | Current user's role-to-profile assignments and capability warnings. |
| `GET /api/settings/ai-providers/assignments/{agent_role}` | Role path. | Assignment or `null` if unset; supported roles are validated by the service. |
| `PUT /api/settings/ai-providers/assignments/{agent_role}` | JSON `{profile_id}`. | Saved assignment; structured errors for unsupported role/profile or ownership. |
| `DELETE /api/settings/ai-providers/assignments/{agent_role}` | Role path. | `204` after clearing; structured errors for unsupported role. |

The current provider schemas still recognize a `report_agent` assignment role. This does not make a separate report Agent an active execution component: report generation uses the standard report service.

## Retained legacy analysis task routes

These authenticated routes use a task-ID submission/status flow. New UI workflows use dataset sessions and AnalysisRuns.

| Method and path | Main request | Response and important errors |
| --- | --- | --- |
| `POST /api/analysis/analyze/upload` | Multipart `file`, optional `target_column` and `report_mode`. | Queued `task_id`/status. `400` invalid file, `413` oversized file, `503` dispatch unavailable. |
| `POST /api/analysis/analyze/url` | JSON `url` plus optional target/report mode. | Queued task ID/status; `503` if task record or dispatch cannot be created. |
| `GET /api/analysis/status/{task_id}` | Task ID. | Owner-checked status, event sequence, step/progress, safe result summary or error; `503` if task state is unavailable. |
| `GET /api/analysis/download/report/{task_id}` | Task ID. | Owned task's PDF report; `404` unavailable artifact/task. |
| `GET /api/analysis/download/model/{task_id}` | Task ID. | Owned task's model artifact; `404` unavailable artifact/task. |

## Contract source

Route registration is in `backend/app/api/router.py` and route handlers are in `backend/app/api/routes`. Request and response schemas are in `backend/app/schemas`. The live OpenAPI document remains authoritative if this summary and the generated schema differ.
