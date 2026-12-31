# Melyron API Reference

FastAPI mounts the application router under `/api`. The live schema at `/openapi.json` (Swagger UI: `/docs`) is authoritative for field constraints, response models, and generated OpenAPI details. Root process routes `/` and `/health` are outside the `/api` prefix.

## Authentication

Protected routes use the current-user dependency. It accepts an access token as `Authorization: Bearer <access_token>` or the backend access cookie. The frontend keeps the access token in memory and sends it as a bearer token; refresh and logout also use cookies and CSRF validation.

Public routes are registration, email verification, login, Google sign-in start/callback, the legacy Google code-exchange rejection route, and basic health/tool discovery. Other endpoint groups below state their protection at the group level.

Unauthenticated or invalid access normally returns `401`; inactive/deactivated accounts can return `403`. Owner-scoped resources return `404` when they are not available to the caller.

## Cross-cutting limits and errors

These apply across route groups and are not repeated per row below;
defaults/ceilings are the settings in
`backend/app/config/settings.py` (see [SETUP.md](SETUP.md)).

- **Rate limiting (`429`)**: auth, expensive and general mutation
  routes have per-minute ceilings keyed on the authenticated
  identity where available; repeated login failures are limited
  per account, so rotating IPs does not reset the budget.
  `X-Forwarded-For` is honoured only behind configured trusted
  proxies.
- **Request-body limits (`413`/`429`)**: JSON and upload bodies
  have per-request ceilings enforced before parsing, backed by a
  global per-process spool budget; requests without credentials
  are held to the small JSON ceiling even on upload routes.
- **Registration invites (`403`)**: in invite mode each code has a
  use quota (`REGISTRATION_INVITE_MAX_USES`, default 1); an
  exhausted code is indistinguishable from an invalid one. See the
  register row below.
- **Inference bounds**: Playground/Registry prediction loads are
  capped by artifact size and concurrent loads
  (`INFERENCE_MAX_ARTIFACT_MB`, `INFERENCE_MAX_CONCURRENT_LOADS`);
  oversized or dependency-incompatible artifacts return the
  structured compatibility error instead of loading.
- **Agent turns**: a Pipeline Agent turn stops with a budget
  message once `AGENT_TURN_TOKEN_BUDGET` is crossed, rather than
  continuing to call the provider.
- **Model comparison payloads** include a dummy baseline row
  (majority class / mean) and, for probabilistic classifiers,
  calibration metrics (Brier, log loss, expected calibration
  error, macro PR AUC) alongside the accuracy-style metrics.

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
| `GET /api/auth/registration` | Public | — | `{mode, terms_required}` for the Beta gate (`open`/`invite`/`closed`, from `REGISTRATION_MODE`). |
| `POST /api/auth/desktop-session` | Desktop-local only | Header `x-melyron-desktop-session: 1`; no JSON body. | Auto local session for the desktop app (no login/register): `access_token`, `token_type`, and `user`, plus session cookies. `404` outside the desktop-local profile; `403` for non-loopback peer/Host or a missing header. |
| `POST /api/auth/register` | Public | JSON `{email, password, terms_accepted, invite_code?}`; password minimum is eight characters; `terms_accepted` must be `true`; `invite_code` is required in invite mode. | Identical neutral message (`message`, `email_sent`, `email_queued`) whether the email is new or already registered. `400` if terms were not accepted; `403` when registration is closed or the invite code is invalid/exhausted (per-code quota `REGISTRATION_INVITE_MAX_USES`, default 1); `422` for invalid input. New accounts start inactive. Google sign-in cannot create accounts while the gate is not open (invite codes cannot be presented through Google). |
| `GET /api/auth/verify-email` | Public | Query `token`. | Redirects to the frontend login page after verification. `400` for invalid/expired token, `403` for deactivated account, `404` if the account is missing. |
| `POST /api/auth/resend-verification` | Public | JSON `{email}`. | Generic message whether or not an unverified account exists; sends a fresh verification email when one does. |
| `POST /api/auth/password-reset/request` | Public | JSON `{email}`. | Generic message whether or not an account exists; sends a reset email linking to the frontend login page with `reset_token` when one does. |
| `POST /api/auth/password-reset/complete` | Public | JSON `{token, password}`; password at least eight characters, at most 72 UTF-8 bytes. | `message`; revokes all refresh sessions. `400` for an invalid/expired token. |
| `GET /api/auth/verify-email-change` | Public | Query `token`. | Redirects to the frontend login page with `email_changed=true`. `400` for an invalid/expired token. |
| `POST /api/auth/login` | Public | JSON `{email, password}`. | `access_token`, `token_type`, and `user`; also sets the server-tracked browser session cookies. `401` for bad credentials, `403` for unverified or deactivated accounts. |
| `GET /api/auth/google/start` | Public | Optional `next` relative frontend destination. | Redirect to Google; validates and stores state/PKCE/nonce context server-side. Configuration or provider errors redirect to the frontend with an error result. |
| `GET or POST /api/auth/google/callback` | Public callback | Google callback fields; uses the configured redirect flow and one-time state cookie. | Redirect to the frontend and establishes the normal application session on success. Invalid state, OAuth, or token verification redirects with a safe error code. |
| `POST /api/auth/google` | Public | Legacy code-exchange body is not accepted. | `410` directing callers to the secure redirect flow. |
| `GET /api/auth/me` | Access | None | Current `UserRead` fields: ID, email, active flag, display name, push subscription, and creation time. |
| `PATCH /api/auth/me/display-name` | Access, desktop-local only | JSON `{display_name}` (1–120 characters after whitespace normalization). | Updated `UserRead`; sets the name-only local profile without an email account. `404` outside the desktop-local profile. |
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
| `GET /api/auth/account/sessions` | Optional bounded pagination query (`limit` default 50, max 100; `offset`). | Active session IDs, created/last-activity/expiry timestamps, and current-session flag. Active refresh sessions per user are capped (`MAX_ACTIVE_REFRESH_SESSIONS_PER_USER`, oldest revoked first). |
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
| `POST /api/sessions/image-upload` | Multipart `name`, `file` (ZIP, one folder per class), optional `notes`; optional `Idempotency-Key` UUID header. | `201` `SessionRead` with `modality: "image"`. Unsafe archives (traversal/symlink/zip-bomb/magic-byte mismatch) return `422`, oversize `413`, quota `429`; any failure rolls back fully. |
| `GET /api/sessions/{session_id}/image-summary` | Path ID. | `ImageDatasetMeta`: classes/counts, imbalance, dimensions, formats, duplicates, fingerprint, preview items. `404` if not an owned image session. |
| `GET /api/sessions/{session_id}/image-preview` | Query `relative_path` from the summary preview list. | The allowlisted dataset image (`nosniff`, private cache). `404` otherwise. |
| `POST /api/sessions/image-url` / `image-kaggle` / `image-uci` / `image-sample` | Source-specific JSON (`url`, `kaggle_ref`, UCI reference, or sample name) plus name/notes. | `201` image `SessionRead` with provenance. URL import is SSRF-hardened; Kaggle uses server-configured credentials only; UCI image import requires an official ZIP archive and otherwise returns an explicit fallback error. |
| `POST /api/sessions/image-preview` | Multipart image ZIP. | Dry-run layout/class/count preview; creates no session or permanent files. |
| `GET /api/sessions/quota` | None. | Owner dataset/storage quota usage and limits. |
| `GET /api/sessions/{session_id}/image-samples` | Optional `class_name`, `limit`, `offset`. | Paginated manifest samples for an owned image dataset. |
| `GET /api/sessions/{session_id}/image-profile` | Path ID. | Bounded quality/representation profile: near-duplicates, blur/brightness, histograms, PCA/clustering/anomaly summary. |
| `GET /api/sessions/{session_id}/image-integrity` | Path ID. | Manifest/file hash integrity result. |
| `POST /api/sessions/{session_id}/clone` | Path ID. | Independent image dataset clone with lineage metadata. |
| `GET /api/sessions/{session_id}/image-export` | Path ID. | ZIP export rebuilt from the owned image manifest. |
| `GET /api/sessions/{session_id}/image-automl/recommendation` | Optional candidate/epoch/image-size bounds. | Deterministic bounded image AutoML candidates; proposal only. |
| `POST /api/image-automl/benchmark` | JSON session/candidate budget with `confirm: true`. | `202` sequential benchmark runs on identical splits; confirmation is mandatory. Selection ranks validation macro-F1 only (`selection_split: "val"`); requires `val_ratio > 0`. |
| `GET /api/image-automl/compare` | `benchmark_id`, `session_id`, or comma-separated `run_ids`. | Owner-scoped recorded run metrics/config comparison. `best_run_id` ranks `selection_macro_f1` (validation); headline metrics are the final evaluation (`evaluated_on`, usually test) and never drive selection. Runs without selection metrics are not ranked. |
| `POST /api/image-automl/benchmark/{benchmark_id}/adopt` | JSON `{run_id}`. | Adopts a completed candidate and cancels remaining queued benchmark candidates. |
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
| `POST /api/chat/{session_id}` | JSON `message`, `mode` (`simple` or `advanced`), optional `analysis_options`, optional `report_mode` (`standard` only); optional `Idempotency-Key` header. Analysis options require Advanced mode. | `202` with `run_id`, `status`, and `status_url`. `404` if session not owned, `409` if archived or another run is active, `422` invalid request or unsupported report mode, `503` queue unavailable. |
| `GET /api/chat/{session_id}/messages` | Query `limit` 1–200 (default 200), optional `before` message UUID. | The **newest** `limit` owned-session messages in chronological order (ID, role, content, timestamp); `before` pages to older messages. |

## Advanced Feature Selection recommendation lifecycle

All routes require the authenticated owner. Modifying routes also use the application's existing CSRF check for cookie-backed requests. Creation returns a durable pending proposal and never fits a selector or creates a training run. Recommendations expire two hours after creation. Content-identical requests create separate records unless the caller repeats an explicit `Idempotency-Key`; a key reused with different request content returns `409`.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `POST /api/feature-selection/recommendation` | JSON `{session_id, selection_request, options}`; optional `Idempotency-Key` header. | Durable proposal with UUID recommendation ID, `lifecycle_status: "pending"`, `proposal_status: "proposal_only"`, `execution_status: "not_executed"`, expiration, fingerprint, context digest, policy explanation, and proposed configuration. `404` if session is not owned; `409` archived/unavailable data or idempotency conflict; `422` invalid settings or unresolved target. |
| `GET /api/feature-selection/recommendations/{recommendation_id}` | Recommendation UUID. | Owner-scoped stored proposal and lifecycle metadata. Pending or approved records past expiry are marked `expired` as they are read. `404` for invalid, missing, or unowned IDs. |
| `POST /api/feature-selection/recommendations/{recommendation_id}/approve` | No body. The server uses the stored proposal. | Changes `pending` to `approved` and records actor/time after checking expiration, session ownership, current dataset fingerprint, task/configuration context, policy version, and selector compatibility. `404` unavailable; `409` stale, expired, or invalid transition. |
| `POST /api/feature-selection/recommendations/{recommendation_id}/reject` | No body. | Changes `pending` to `rejected` and records actor/time. Rejected records cannot be approved or consumed. `404` unavailable; `409` expired or invalid transition. |

The Agent's `train_models` tool may include `feature_selection_recommendation_id` after approval. The backend checks the owner, session, Advanced run, status, expiration, freshness, policy and exact training context, then uses the stored configuration. Consumption is an atomic `approved` to `consumed` transition associated with the already claimed `AnalysisRun`; a recommendation can authorize at most one run. The recommendation API itself does not create or enqueue a run.

Allowed transitions are `pending → approved`, `pending → rejected`, `pending → expired`, `pending → stale`, and `approved → consumed`, `approved → expired`, or `approved → stale`. Rejected, expired, stale, and consumed records are terminal.

## Feature Selection benchmarks

Owner-scoped fair comparison of selector configurations against a server-added baseline, executed by Celery on the training partition only; the holdout is reserved and never used for selection. See [feature-selection-benchmarks.md](feature-selection-benchmarks.md) for the fairness contract, lifecycle, and resource budgets.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `POST /api/feature-selection/benchmarks` | JSON `{session_id, candidates, options}`; optional `Idempotency-Key`. `candidates` are explicit `FeatureSelectionConfig` entries from the nine methods; `options` holds target/task/preprocessing, at most one model, `cv_folds`, `cv_scoring`. | `202` queued benchmark with fingerprints, resolved config, and baseline candidate. `404` unowned session; `409` archived/unavailable data or idempotency conflict; `422` invalid context or resource budget exceeded; `429` active/daily quota; `503` dispatch failed (stays queued, replay re-dispatches). |
| `GET /api/feature-selection/benchmarks` | Query `session_id`, `status`, `limit`, `offset`. | Caller's benchmarks, newest first, without per-fold rows. `404` for an unowned `session_id` filter. |
| `GET /api/feature-selection/benchmarks/{benchmark_id}` | Benchmark UUID. | Status/progress/heartbeat, candidates with CV mean/std, stability, selected counts, runtime, rank/best, and per-fold results with fold signatures. `404` for invalid, missing, or unowned IDs. |
| `POST /api/feature-selection/benchmarks/{benchmark_id}/cancel` | No body. | Queued benchmarks cancel immediately; running benchmarks move to `cancelling` and stop cooperatively. `409` for terminal benchmarks. |
| `POST /api/feature-selection/benchmarks/{benchmark_id}/candidates/{candidate_id}/adopt` | No body. | Creates (or returns) a pending P2 recommendation for a completed candidate, with benchmark id/fingerprints in its provenance; never approves or executes. `409` stale/not adoptable; `422` baseline candidate. |

## Run configuration and execution provenance

All routes below require access to an owned, active dataset.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `POST /api/runs/standard/plan` | JSON `{session_id, request}`; request text is 1–2,000 characters. | Suggested options, validated canonical configuration, setting explanations, `plan_id`, signed `approval_token`, and credential-free planning-provider attribution. Does not create a run. `409` unavailable/archived data, `422` unsupported settings or target clarification, `502` malformed provider response, `503` provider unavailable. |
| `POST /api/runs/standard` | JSON `session_id` plus either `options` or `execution_configuration` and its `planning_approval_token`. Optional `Idempotency-Key` header. Options can set target/task, feature selection, preprocessing, candidate models, CV folds/scoring, and bounded tuning. | `202` with run ID/status/status URL. This route remains supervised; targetless configurations are not accepted or dispatched. The canonical configuration is revalidated against the saved dataset. `422` invalid/incompatible settings or missing target; `409` unavailable/archived dataset, active run, or mismatched idempotency key; `503` queue unavailable. No provider is needed for execution. |
| `POST /api/runs/targetless` | JSON `{session_id, execution_configuration}`. The configuration must explicitly include `operation_kind: "targetless"`, targetless `task_type`, stable `estimator_id`, and optional selected features, evaluation label, preprocessing, feature selection, and allowlisted estimator parameters. Anomaly evaluation uses `evaluation_target_column` plus an explicit `evaluation_anomaly_label_value`; without the mapping, fitting succeeds and evaluation is skipped with a warning. Optional `Idempotency-Key`. | Dedicated targetless run and Celery dispatch. Clustering uses the five catalog clusterers; anomaly detection uses the four catalog detectors; dimensionality reduction uses PCA, Incremental PCA, Truncated SVD, Kernel PCA, NMF, and FastICA. DR persists a V3 manifest and source-aligned NPY result matrix alongside the fitted preprocessing pipeline and estimator. All use feature-only preprocessing. `422` invalid settings or an estimator/task not implemented in the catalog; `404` session not owned; `409` archived dataset, active run, or mismatched idempotency key; `503` queue unavailable. |
| `GET /api/runs/{run_id}` | Path ID. | `AnalysisRunRead`: status/progress/timestamps, safe error and Agent response, event sequence, provider attributions, and `execution_provenance`. Targetless runs return a bounded `targetless_result`; clustering and anomaly summaries retain their task-specific contracts. DR summaries include input/output dimensions, component names preview, estimator statistics, resource estimates, and linked model/result artifact IDs. Projection values and source row IDs stay in the owned result files. Provenance origin can be `standard_manual`, `standard_ai_assisted`, `targetless_manual`, or `agent`. `404` if not owned/found. |

`Execution Provenance` is retrieved as a field on the owned run detail response; there is no separate provenance route. The record includes the validated configuration snapshots and, where applicable, planning/provider attribution and related experiment IDs.

Targetless fitted artifacts remain separate from supervised ModelVersions, prediction history, and model comparison. The Playground has distinct Cluster Assignment, Anomaly Scoring, and Dimensionality Reduction modes for verified artifacts; DBSCAN and Agglomerative Clustering expose fitted-row results only.

| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/anomaly-results` | Optional `offset` and `limit` (1–200). | Owner-scoped fitted-row anomaly labels, raw scores, normalized labels/scores, method/direction, threshold metadata, and source-row IDs. LOF novelty=True has no fitted-row anomaly outputs and returns structured `409`; its scoring methods apply to unseen rows. |
| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/anomaly-results/download` | No query parameters. | Streams the owner-scoped fitted-row result as CSV with source IDs, original and normalized labels, raw and normalized scores, score semantics, and threshold fields. LOF novelty=True has no fitted-row CSV output and returns a structured `409`. |
| `POST /api/artifacts/{session_id}/artifact/{artifact_id}/anomaly-score` | JSON `{records: [{...}], score_method?: "score_samples" | "decision_function"}`; 1–1,000 records with the exact fitted input feature names and at most 64 MiB. | Manifest-verified new-row prediction and scoring with original +1/-1 label, normalized inlier/anomaly label, raw score/method/direction, oriented anomaly score, and available threshold metadata. LOF novelty=False is rejected before model loading because it does not declare new-row operations. `422` schema/input errors; structured `409` unsupported mode/operation or dependency incompatibility; `413` size limit. Higher normalized scores indicate more anomalous; scores are not probabilities or comparable across estimator families.

## Run history, reruns, retries, approval, cancellation, and events

All routes require access to the owned run.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `GET /api/runs` | Query `page` (default 1), `page_size` (1–100, default 25), optional `status`, `date_from`, `date_to`, `search`, `sort_by` (`created_at`/`updated_at`), and `sort_order`. | Paged run items with dataset name, status/progress, operation kind, task/estimator identity, target, timestamps, error summary, rerun eligibility, Agent response, and provider attribution. `422` invalid filters. |
| `POST /api/runs/{run_id}/rerun` | Required `Idempotency-Key` header (1–255 chars); no JSON body. | `202` and a new run ID/status URL for a replayable prior Agent request. `409` if not rerunnable, archived, active, non-replayable, or key reused for a different request; `503` dispatch unavailable. |
| `POST /api/runs/{run_id}/retry` | No body. | Re-dispatches the same still-queued Agent, Standard AutoML, or targetless run only before a worker claims it and only when the Redis lease is absent. Returns run ID/status/dispatch retry number. The dispatch retry limit is three. `409` if ineligible; `503` if execution state or dispatch is unavailable. |
| `POST /api/runs/{run_id}/approve` | JSON `{plan_id}`. | Atomically approves and queues the Agent plan (concurrent approvals: one succeeds, one `409`). On dispatch failure the plan returns to `pending` and the run to `awaiting_approval` (`503`), so approval can be retried. `404` plan/run unavailable. |
| `POST /api/runs/{run_id}/input` | JSON `{message}` (1–20000 chars). | Answers a run in `awaiting_input` and re-queues it (`202`); exactly one reply resumes it (`409` otherwise). Dispatch failure returns it to `awaiting_input` (`503`). Unanswered runs expire after `AWAITING_INPUT_TIMEOUT_SECONDS` (default 7 days) when read. |
| `POST /api/runs/{run_id}/cancel` | No body. | `202` with run ID/status/event sequence/cancellation flag/message. Cancellation is cooperative at worker checkpoints; terminal runs are reported as already terminal. |
| `GET /api/runs/{run_id}/events/history` | Query `limit` (1–200, default 50), optional UUID `cursor`. | `items`, `next_cursor`, and `has_more`; events are persisted and ordered. `400` invalid cursor. |
| `GET /api/runs/{run_id}/events` | Optional `Last-Event-ID` header. | Server-Sent Events with event IDs, event types, and JSON payloads; reconnect from a valid event ID. `400` invalid cursor. |

## Artifacts and reports

All routes below require access to the owned session. File responses use safe download filenames; internal paths are not returned.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `GET /api/artifacts/{session_id}` | Session ID. | Owner-scoped artifact metadata: IDs/types, report formats, run association, and safe filenames. Historical artifact metadata may retain `report_mode: "ai"`; this does not indicate a currently supported generation mode. Targetless fitted artifacts additionally expose artifact kind, task/operation, estimator ID when known, bounded feature schema, operation/output semantics, fitted-row scope and source-row summary/hash, format/manifest/dependency metadata, and compatibility status. Anomaly artifacts expose their bounded score contract and summary; DR artifacts expose their bounded dimensions/statistics and inverse-transform capability. Listing checks file presence but never deserializes joblib. Targetless artifacts without a verified owner run are omitted. |
| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/download` | Optional `format` (`pdf` or `html`) for report artifacts. | Selected registered report, notebook, cleaned dataset, supervised model, targetless fitted model, targetless fitted-dataset results, or recognized Phase 4.1-C combined targetless artifact. Clustering reports are available as PDF and HTML when PDF rendering succeeds, and as HTML if the renderer is unavailable. Targetless retrieval validates session/run ownership and storage path; manifested model/result artifacts also require compatible dependencies and a matching checksum. `404` missing/unavailable artifact or format; structured `409` for unsupported manifests, dependency mismatches (with recorded/current dependency diagnostics), malformed checksum metadata, or file corruption. Manifest-free legacy targetless files remain downloadable but are labeled unverified. |
| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/fitted-rows` | Query `offset` (default 0) and `limit` (1–200, default 100). | Owner/run-scoped page of fitted-row cluster IDs with saved source-row IDs and scope. The result artifact is compatibility/checksum validated before deserialization. `404` if not owned/found; structured `409` for unsupported or corrupted artifacts; `422` invalid page bounds. |
| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/dimensionality-reduction` | Result artifact ID. | Verified summary for the fitted DR matrix, including dimensions, ordered component names, statistics, resource estimates, and source-row scope. Reads numeric NPY data with `allow_pickle=False` and memory mapping; owner, run, manifest, model/result links, containment, and checksums are verified. |
| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/dimensionality-reduction/preview` | Query `offset` and `limit` (row limit 1–200), `component_offset`, and `component_limit` (1–50). | Owner/run-scoped page of transformed component values and source row IDs. Matrix reads are memory-mapped and component pages are bounded. |
| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/dimensionality-reduction/export.csv` | Result artifact ID. | Streams all transformed components and source row IDs as CSV; no full matrix is assembled in the response. |
| `GET /api/artifacts/{session_id}/artifact/{artifact_id}/dimensionality-reduction/manifest` | Fitted model artifact ID. | Returns the validated Manifest V3 input/prepared/output feature order, preprocessing contract, estimator parameters and capabilities, plus dependency versions. |
| `POST /api/artifacts/{session_id}/artifact/{artifact_id}/dimensionality-reduction/transform` | JSON `{records: [{...}]}` with 1–1,000 rows matching the exact raw input columns in the manifest. | Reuses the saved fitted preprocessing pipeline and reducer. The response contains transformed coordinates, never probabilities. Request, transformed matrix, and estimator workspace are bounded before transformation. |
| `POST /api/artifacts/{session_id}/artifact/{artifact_id}/dimensionality-reduction/inverse-transform` | JSON `{records: [{component_name: finite_number, ...}]}` with 1–1,000 rows. | Available only when Manifest V3 declares inverse transformation; Kernel PCA additionally requires `fit_inverse_transform=true`. The response is explicitly in prepared-feature space and is not claimed to be original raw columns. |
| `POST /api/artifacts/{session_id}/artifact/{artifact_id}/cluster-assignment` | JSON `{records: [{...}]}` with 1–1,000 records containing exactly the fitted feature names. | Cluster identifiers from the fitted estimator, returned as a separate `cluster_assignment` operation with no supervised history. Requires an owned artifact with an exact compatible manifest declaring `predict` and `cluster_assignment` semantics. K-Means, MiniBatch K-Means, and Birch may support it; DBSCAN and Agglomerative Clustering are rejected before deserialization. `409` incompatible or unsupported artifact/operation; `422` schema or transform errors; `413` excessive transformed input. |
| `POST /api/artifacts/{session_id}/report` | JSON `report_mode` (`standard` only; defaults to `standard`), optional `run_id` (blank is `422`), optional `Idempotency-Key` header (blank is `400`; replaying a key returns the registered report, reusing it for a different run is `409` `idempotency_key_reused`). AI and unknown report modes return `422` with a validation message that only standard reports are supported. | `ReportGenerationResponse`: report/artifact/run IDs, `report_mode: "standard"`, `status` (`success` always includes `pdf` in `formats`, `html_only` is exactly `["html"]`, `failed` has no formats and carries `error_code`), `download_filenames` keyed by format plus `notebook` when one was generated, timestamp, and safe error fields. Generation failure returns the same body with HTTP `502`. `404` for another user's session/run; `409` if analysis is active, required saved training output is missing, or generation is already in progress (`report_generation_in_progress`); `429` `storage_quota_reached` when the storage quota is full. |
| `GET /api/artifacts/{session_id}/report` | Optional `run_id` (1–128 characters). | Latest PDF report for the session/run; `404` when unavailable or not owned. |
| `GET /api/artifacts/{session_id}/report-html` | Optional `run_id` (1–128 characters). | Registered HTML report when present; `404` when unavailable or not owned. |
| `GET /api/artifacts/{session_id}/notebook` | Optional `run_id`. | Generated notebook file; `404` when unavailable. For supervised runs, the notebook is Melyron-backed: it refits the run's recorded preprocessing configuration and feature selector (with policy/fallback/benchmark provenance stated) through the production pipeline builder and recreates the recorded holdout split; an unknown recorded model or missing recorded configuration produces no notebook rather than a substituted fallback. For clustering, the notebook uses the saved stable estimator ID, effective parameters, canonical feature order, Melyron loader/preprocessor/evaluation services, dependency versions, and a source-row mapping hash. It requires the Melyron backend environment and a dataset matching the original loaded rows; new-row prediction code is included only when the artifact manifest declares `predict`. |
| `GET /api/artifacts/{session_id}/runs/{run_id}/notebook/export` | `environment` = `download`, `colab`, or `kaggle`. | Self-contained portable `.ipynb` generated only from the configuration recorded with the owned, completed run (supervised snapshot or canonical targetless/composition configuration), including feature-selection provenance. It needs only pandas/numpy/scipy/scikit-learn, contains no dataset rows or credentials, and never uploads anything to a provider: the user downloads the file, opens Colab/Kaggle, imports it, and provides the original dataset there (Colab upload/Drive, Kaggle Add Input under `/kaggle/input/`). `404` for another user's session/run, `409` for an unfinished run, `422` with a structured code when recorded reproducibility metadata is missing or unsupported; no settings are invented from current UI/session state. |
| `GET /api/artifacts/{session_id}/dataset` | Session ID. | Original uploaded data file when that session has one; `404` for other source types or unavailable data. |
| `GET /api/artifacts/{session_id}/cleaned-dataset` | Optional `run_id`. | Latest cleaned, unscaled CSV; `404` when unavailable. |

## Direct notebook handoff (Colab/Kaggle)

Optional one-time account linking lets **Open in Colab/Kaggle** transfer the generated portable notebook directly into the user's own provider account; Download stays on the artifacts export endpoint above, and no dataset is ever transferred. Colab uses Google Drive OAuth with the narrow `drive.file` scope only (upload to the user's Drive, then `colab.research.google.com/drive/{fileId}`); Kaggle uses the user's own API token to push a private kernel. Provider tokens are stored Fernet-encrypted server-side and never returned. When the server lacks the Google client or encryption key (`GOOGLE_DRIVE_CLIENT_ID/SECRET`, falling back to `GOOGLE_CLIENT_ID/SECRET`, and `NOTEBOOK_HANDOFF_ENCRYPTION_KEY`, falling back to `PROVIDER_CREDENTIAL_ENCRYPTION_KEY`), the feature reports `configured: false` and stays disabled. All routes require access except the Google callback, which is protected by a one-time, expiring, user-bound OAuth state with PKCE. Re-opening the same run updates/reuses the same Drive file or Kaggle kernel (`reused: true`) instead of creating duplicates.

| Method and path | Main request | Response and important errors |
| --- | --- | --- |
| `GET /api/notebook-handoff/status` | None. | `{google_drive: {configured, connected, account_hint}, kaggle: {configured, connected, username}}`; hints are display labels only, never credentials. |
| `POST /api/notebook-handoff/google/connect` | None. | `{authorization_url}` for the Google consent screen (`drive.file`, offline access, PKCE S256). `503` with code `not_configured` when Google/encryption settings are missing. |
| `GET /api/notebook-handoff/google/callback` | Google `code`/`state` (or `error`) query. | `302` redirect to `FRONTEND_URL` with `?notebook_handoff=google_connected` or `google_error`; replayed/expired state is rejected. |
| `DELETE /api/notebook-handoff/google` | None. | `{disconnected, revoked, revocation_unconfirmed, note}`; deletes the stored connection and best-effort revokes the token at Google, surfacing when revocation could not be confirmed. Idempotent. |
| `POST /api/notebook-handoff/kaggle` | JSON `{username, token}`. | Kaggle status object as in `status.kaggle`; the token is verified against the Kaggle API, stored encrypted, and never echoed. `422` code `invalid_kaggle_token` for a rejected token, `503` code `not_configured` without an encryption key. |
| `DELETE /api/notebook-handoff/kaggle` | None. | `{disconnected, revoked, revocation_unconfirmed, note}`; deletes the stored token. Kaggle tokens cannot be revoked via API, so `revocation_unconfirmed` is true when a connection existed. Idempotent. |
| `POST /api/notebook-handoff/sessions/{session_id}/runs/{run_id}/open/{provider}` | `provider` = `colab` or `kaggle`. | `{url, provider, reused}` with the provider notebook URL. Structured `detail {code, message}` errors: `404` for another user's session/run, `409` `run_not_completed`, `409` `not_connected`, `503` `not_configured`, `409` `provider_auth_expired` (revoked/expired provider credential), `502` `provider_unavailable`, `422` `missing_reproducibility_metadata` when the run lacks recorded configuration. |

## Model Registry and prediction

All routes below require access. Registry and prediction routes verify the model version belongs to the current user; archived versions are excluded from active prediction.

`GET /api/models/catalog` returns only estimators implemented in the current execution paths. Requests may use a stable task-specific ID or an existing `legacy_name`; supervised saved configurations continue to serialize the legacy values. Capability fields describe scaling, dense/sparse and missing-value support, target requirements, estimator methods, training/inference/new-row operation groups, fitted-row outputs, output semantics, probability support, resource class and units, row/iteration and dense-feature limits, safe defaults, and parameter validation schemas. The catalog lists 33 supervised estimators; automatic selection evaluates a bounded shortlist (default up to 5 compatible candidates), while explicit/manual selection may choose others within resource limits. Clustering, anomaly detection, and dimensionality reduction are available through explicit targetless runs; DBSCAN and Agglomerative Clustering declare no new-row prediction. An optional `task_type` filter accepts `classification`, `regression`, `clustering`, `anomaly_detection`, or `dimensionality_reduction`.

| Method and path | Main request/query | Response and important errors |
| --- | --- | --- |
| `GET /api/models/catalog` | Optional `task_type` capability filter. | Authenticated list of implemented estimator IDs, legacy names, operation capabilities, safe default parameters, and parameter validation schemas. It includes the four anomaly estimators with score directions, label and threshold semantics, parameter/resource bounds, and LOF mode-dependent capabilities; unsupported task filters return an empty list. |
| `GET /api/models` | Query page/page_size, optional run/session IDs, search, classification/regression/image_classification task, `modality` (`tabular`/`image`), active_only, and sort field/order. | Paged registry items with lifecycle state, experiment/run/session references, metrics, artifact availability, version count, task/estimator identity, artifact and manifest versions when known, supported operations/output semantics, probability/new-row support, dependency versions, and dependency compatibility (`verified`, `unverified`, or `incompatible`). Metadata is projected from compact JSON; artifact files are not deserialized. |
| `GET /api/models/{model_version_id}` | Model ID. | Model detail adds feature schema/metadata, training configuration, hyperparameters, and sibling versions. `404` if not owned/found. |
| `GET /api/models/{model_version_id}/download` | Model ID. | Registered model bundle as a file. `404` model or artifact unavailable. |
| `POST /api/models/{model_version_id}/promote` | No body. | Updated registry item; `409` invalid lifecycle transition, `404` not owned/found. |
| `POST /api/models/{model_version_id}/archive` | No body. | Updated registry item; `409` invalid lifecycle transition, `404` not owned/found. |
| `POST /api/models/{model_version_id}/restore` | No body. | Updated registry item; `409` invalid lifecycle transition, `404` not owned/found. |
| `POST /api/runs/image` | JSON `{session_id, config}` (`ImageTrainingConfig`; class order/fingerprint pinned server-side); optional `Idempotency-Key`. | `202` `{run_id, status, status_url}`. `409` non-image/archived/active-run conflicts, `422` config above server ceilings, `429` active-run limits. Progress via run events (`image.epoch`). |
| `GET /api/predict/image/models` | Optional `session_id`. | Selectable owned non-archived image model versions with architecture/classes/metrics/artifact availability. |
| `POST /api/predict/image/{model_version_id}/single` | Multipart `file` (one image). | `ImagePredictionResponse` with predicted class/confidence/probabilities; invalid image `422`. Uploads are processed in memory, never stored as a dataset. |
| `POST /api/predict/image/{model_version_id}/batch` | Multipart `files` (bounded count/size). | Per-image results; individual invalid images are inline errors, count/total-size ceilings reject the request with `413`. |
| `GET /api/predict/models/{session_id}` | Session ID. | Non-archived model summaries for the owned session: ID/name/version/metrics/status. |
| `POST /api/predict/{model_version_id}` | JSON `{records: [{...}]}`. | Compatibility multi-record prediction: predictions, optional probabilities/class labels/confidences, model ID/name. `422` invalid values; `409` unsupported task/operation or artifact compatibility. Dependency mismatch responses use `{code, message, diagnostics}` and require restoring the recorded exact Python, scikit-learn, NumPy, SciPy, and joblib versions or retraining. `404` model unavailable; `500` unexpected prediction failure. |
| `POST /api/predict/{model_version_id}/single` | JSON `{record: {...}}` with the model's exact feature schema. | Single prediction using the same prediction response fields. `422` invalid/mismatched input; `409` unsupported task/operation or artifact compatibility, with structured dependency diagnostics for version mismatches; `404` unavailable model. |
| `POST /api/predict/{model_version_id}/explain` | JSON `{record, prediction}`. | Local explanation support/reason, prediction/score/baseline, and feature contributions when supported. Input errors return `422`; dependency or artifact compatibility failures return structured `409`; unavailable model returns `404`. |
| `POST /api/predict/{model_version_id}/batch-csv` | Multipart `file` with a UTF-8 CSV header and required model feature columns. | Per-row success/error results, row counts, input/ignored columns, and optional class labels. Malformed CSV/header/schema errors return `400`/`413`/`415`/`422`; dependency/artifact compatibility failures return structured `409`; unavailable model is `404`. |
| `POST /api/prediction-history` | JSON operation type/status/duration, one or more owner model-version results, and optional batch summary. Inputs are bounded by the history schemas. | `201` detail with saved output summaries and model results. Records are client-reported (`_source: client_reported`), owner-scoped, and are not a server-verified audit log. `404` if a model is not owned/found; invalid operation shape is `422`. |
| `GET /api/prediction-history` | Query page/page_size, optional operation type and model-version ID. | Owner-scoped paged history with operation and model summaries. `422` invalid model filter. |
| `GET /api/prediction-history/model-versions` | Query page/page_size (1–100). | Paged unique model-version filters already present in the owner's history. |
| `GET /api/prediction-history/{history_id}` | History ID. | Detail including model results/duration/error codes; `404` if not owned/found. |
| `DELETE /api/prediction-history/{history_id}` | History ID. | `204` on deletion; `404` if not owned/found. |

The frontend's model comparison evaluates a shared input independently against supervised artifacts that declare new-row prediction support using the single-prediction API; unsupported task types, artifacts without `predict`, and artifacts whose dependency manifests mismatch the current environment are excluded. Probability comparison is shown only when each selected version supports `predict_proba`; there is no aggregate comparison endpoint. Targetless fitted models and fitted-row result files are generic artifacts, not supervised ModelVersions, and are excluded from supervised prediction and comparison. Playground has separate Cluster Assignment, Anomaly Scoring, and Dimensionality Reduction modes, each restricted to verified manifests and declared operations. DR Results page transformed component values and source-row IDs, and Playground reuses the saved preprocessing pipeline for transform/inverse-transform calls. Targetless row-level outputs remain in artifact files rather than relational JSON. New artifacts remain format version 1 and may include separately versioned manifests: V1 supervised/clustering readers, V2 anomaly readers, and V3 dimensionality-reduction readers retain distinct contracts. Manifest-free legacy targetless files can be downloaded as archival artifacts but cannot be claimed as verified or loaded by the targetless loader; retraining is needed before loading them.

## Advanced Visualization Lab

`GET /api/visualizations/{session_id}` requires access to the owned dataset. Query fields select chart type and bounded chart options: `chart` (`histogram`, `density`, `category_frequency`, `box`, `scatter`, `correlation`, `missingness`, or `evaluation`), axes/group/size, bins/bin width, histogram mode, numeric ranges, group values, fit, correlation features, row limit, and optional owned `run_id`.

| Method and path | Input/query | Response and important errors |
| --- | --- | --- |
| `GET /api/visualizations/{session_id}` | Chart selection and options listed above. | Session/run IDs, dimensions and sampling state, target/task, column summaries, available charts, bounded chart data, metadata, and limitations. `422` invalid chart options; `404` if the run is not owned/found; `409` if saved dataset data is unavailable. |
| `GET /api/visualizations/{session_id}/clustering` | Required `run_id`, numeric feature axes `x` and `y`; optional `limit` (100–2,000, default 1,500). | Dedicated clustering summary and bounded deterministic scatter sample. Each point carries the cluster ID and source-row ID aligned to the fitted result; response identifies loaded-sample scope and states that the two-feature plot is not a projection. Cluster centers are returned only when present in the fitted artifact and are capped. `404` if the run is not owned/found; `409` if artifacts, source mapping, or dataset are incompatible; `422` invalid or nonnumeric axes. |
| `GET /api/visualizations/{session_id}/anomaly` | Required `run_id`; optional numeric feature axes `x` and `y` (choose `x` before `y`); optional `limit` (100–2,000, default 1,500). | Bounded anomaly distribution, score quantiles and histogram, threshold metadata, top anomalies, and source-aligned points when fitted-row outputs exist. LOF novelty=True returns the summary with fitted-row visualization marked unavailable. `404` if the run is not owned/found; `409` if artifacts, source mapping, or dataset are incompatible; `422` invalid or nonnumeric axes. |
| `GET /api/visualizations/{session_id}/dimensionality-reduction` | Required `run_id`; zero-based component indexes `x` and optional `y`; `limit` 1–2,000, default 1,500. | Returns selected fitted coordinates, source-row IDs, component labels and estimator diagnostics. The default uses the first two components when available. A single component has a null Y coordinate. Invalid indexes return `422` and unavailable results return `404` or `409`. |

DR reports and reproduction notebooks are listed with their run artifacts. Reports provide HTML when PDF rendering is unavailable. The notebook requires the recorded dependency versions, the Melyron backend environment and the original dataset.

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

These authenticated routes use a task-ID submission/status flow. New UI workflows use dataset sessions and AnalysisRuns. They are retained deliberately for API clients (CR4-17): the web UI has no consumer for them, and removing them is a breaking API decision, not a cleanup. The `/api/health/*` routes are likewise operational/status surfaces with no UI consumer.

`POST /api/auth/push-subscription` stores a bounded Web Push subscription, but there is currently no VAPID key configuration or push sender in the backend, so the web UI does not register a service worker or request notification permission yet. Wiring it needs a product/deployment decision (VAPID keys, sender, notification policy) before any UI is added.

| Method and path | Main request | Response and important errors |
| --- | --- | --- |
| `POST /api/analysis/analyze/upload` | Multipart `file`, optional `target_column` and `report_mode` (`standard` only). | Queued `task_id`/status. `400` invalid file, `413` oversized file, `422` unsupported report mode, `503` dispatch unavailable. |
| `POST /api/analysis/analyze/url` | JSON `url` plus optional target and `report_mode` (`standard` only). | Queued task ID/status; `422` unsupported report mode; `503` if task record or dispatch cannot be created. |
| `GET /api/analysis/status/{task_id}` | Task ID. | Owner-checked status, event sequence, step/progress, safe result summary or error; `503` if task state is unavailable. |
| `GET /api/analysis/download/report/{task_id}` | Task ID. | Owned task's PDF report; `404` unavailable artifact/task. |
| `GET /api/analysis/download/model/{task_id}` | Task ID. | Owned task's model artifact; `404` unavailable artifact/task. |

## Aggregated latest reports

`GET /api/artifacts/reports/latest?session_ids=<id>&session_ids=<id>` (at most 20, each 1–128 characters) returns `{items: [{session_id, report}]}` with the latest report artifact per owned session (or `null`), replacing per-session artifact fan-out in list views. Sessions the caller does not own report `null`. Report artifacts project `generation_status` in the same `success`/`html_only`/`failed` vocabulary as `ReportGenerationResponse.status` (unknown stored values project as `null`).

## Dimensionality reduction history and registry

`GET /api/runs` accepts optional `task_type`, `has_targetless_model`, `run_id`, and `session_id` filters alongside the existing pagination and sorting options. A completed DR entry includes a bounded `dimensionality_reduction_summary` with dimensions, diagnostics, warnings, resource usage, and run-specific artifact IDs. Older entries may omit the summary.

`GET /api/runs/{run_id}` includes `pending_dimensionality_reduction_plan`, `pending_composition_plan`, or `pending_image_plan` while the corresponding Agent proposal awaits approval. Submit its `plan_id` to the existing `POST /api/runs/{run_id}/approve` endpoint. Image training starts only from the approved saved configuration; tabular Standard/Plan/Targetless endpoints reject image sessions with `422 modality_mismatch`.

Run History also accepts `task_type=targetless_composition` and returns a bounded `composition_summary` for recorded composite runs. The summary includes stage identities and artifact references, dimensions, warnings, associated deliverables and manifest-based prediction availability. The Registry uses this same history and its recorded stage associations.

An Agent proposal for reduction followed by clustering exposes `pending_composition_plan` on the run. Its `plan_id` uses the existing approval endpoint. Execution uses the saved configuration, including stage order and resource limits.

The existing session artifact listing includes bounded DR schema previews, manifest capabilities, owner ID, and dependency compatibility for fitted models. Registry navigation uses the recorded run and model IDs. Transform and inverse actions follow the persisted manifest capabilities and compatibility state.

## Contract source

Route registration is in `backend/app/api/router.py` and route handlers are in `backend/app/api/routes`. Request and response schemas are in `backend/app/schemas`. The live OpenAPI document remains authoritative if this summary and the generated schema differ.

## Dataset versions, async imports and advanced image tools

- `GET|POST /api/sessions/{session_id}/versions` and `GET /api/sessions/{session_id}/versions/{version_id}` expose immutable shared tabular/image dataset versions.
- `POST /api/sessions/import-jobs`, `POST /api/sessions/import-jobs/upload`, `GET /api/sessions/import-jobs[/{job_id}]`, and cancel/retry endpoints provide the asynchronous import lifecycle. Supported async sources: image URL/Kaggle/UCI/sample/upload and tabular URL/Kaggle/upload (tabular UCI/sample stay synchronous). The frontend creates these jobs from the existing import/upload dialogs with status, progress, cancel, and retry; synchronous import APIs remain available. Dataset versions and import jobs are shown in dataset details for both tabular and image datasets.
- `POST /api/image-automl/adaptive-search` requires `confirm=true`; cancel is available per search. Deterministic benchmark remains available. The Optuna objective is validation macro-F1 only; the test split is a final report and never steers trials.
- `GET /api/image-automl/runs/{run_id}/errors`, `POST /api/image-automl/models/{model_version_id}/gradcam`, `POST /api/image-automl/runs/{run_id}/resume`, ONNX export/download, and deployment readiness are owner-scoped.

## Route index (completeness-checked)

Every registered `/api` route is listed in this document;
`backend/scripts/check_api_docs.py` verifies coverage against the
live OpenAPI schema and fails CI when a route is added without
documentation (DOC-03). The following routes are summarized here
explicitly (all require access and are owner-scoped unless noted):

| Method and path | Purpose |
| --- | --- |
| `GET /api/artifacts/reports/latest` | Latest report per owned session (max 20 `session_ids`). |
| `GET /api/artifacts/{session_id}/composite/{run_id}` | Composite (DR + clustering) model description for a run. |
| `POST /api/artifacts/{session_id}/composite/{run_id}/predict` | Predict through a composite model. |
| `GET /api/auth/account/export/archive` | Full data export archive: metadata plus dataset/artifact files. |
| `POST /api/auth/account/delete` | Schedule full account deletion after the retention window. |
| `GET /api/image-automl/models/{model_version_id}/deployment` | Image model deployment readiness. |
| `POST /api/image-automl/models/{model_version_id}/onnx` | Export an image model to ONNX. |
| `GET /api/image-automl/models/{model_version_id}/onnx/download` | Download the exported ONNX model. |
| `POST /api/image-automl/adaptive-search/{search_id}/cancel` | Cancel an adaptive image search. |
| `POST /api/models/{model_version_id}/activate` | Promote a registered model version to production. |
| `POST /api/models/{model_version_id}/deactivate` | Demote a registered model version from production. |
| `POST /api/sessions/image-kaggle` | Import an image dataset from Kaggle. |
| `POST /api/sessions/image-uci` | Import a UCI image dataset with an official ZIP archive. |
| `POST /api/sessions/image-sample` | Create the built-in synthetic image sample dataset. |
| `GET /api/sessions/import-jobs` | List asynchronous dataset import jobs. |
| `GET /api/sessions/import-jobs/{job_id}` | One import job's status/progress. |
| `POST /api/sessions/import-jobs/{job_id}/cancel` | Cancel a queued/running import job. |
| `POST /api/sessions/import-jobs/{job_id}/retry` | Retry a failed/cancelled import job. |
| `GET /api/sessions/{session_id}/versions` | List immutable dataset versions (`limit`/`offset`). |
| `POST /api/sessions/{session_id}/versions` | Snapshot the current dataset as a new version. |
| `GET /api/visualizations/{session_id}/composite` | Composite projection visualization points. |
