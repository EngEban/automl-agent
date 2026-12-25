# Feature Selection benchmarks (P3)

A benchmark is a durable, owner-scoped, fair comparison of Feature
Selection configurations on one dataset. The server always adds a
**baseline** candidate (no selector) and compares it against the
requested configurations from the nine existing methods
(`variance_filter`, `correlation_filter`, `mutual_information`,
`univariate_test`, `chi2`, `extra_trees`, `l1_model`, `rfe`, `sfs`).
Creating or running a benchmark never trains a production model and
never applies a selector to a training run.

## Fairness contract

- The trainer's outer split runs first. The **holdout is reserved and
  never read by the benchmark engine** (`holdout_policy:
  "reserved_not_used_for_selection"`, `holdout_rows_used_for_selection:
  0` on every response), so the best candidate is never chosen using
  holdout rows.
- Every candidate uses the **same model** (one explicit model, or the
  first default candidate), the **same preprocessing blueprint**, the
  **same CV folds** (materialized once from the recorded seed;
  stratified for classification), and the **same scoring metric**.
- Each fold builds a fresh pipeline through the trainer's own pipeline
  factory and fits preprocessing and selection on that fold's training
  rows only. Per-fold results store a `fold_signature` hash of the
  fold's train/validation row positions, so identical signatures across
  candidates prove identical folds.
- Reported per candidate: CV mean/std (sample std) and fold values for
  every task metric (classification: Accuracy, F1_Weighted, F1_Macro,
  Balanced_Accuracy; regression: R2, RMSE, MAE), selected-feature count
  (mean/min/max), stability (mean pairwise Jaccard of selected sets and
  per-feature selection frequency), runtime per candidate and fold, and
  a deterministic rank (primary metric, then fewer features, then lower
  runtime, then declared position). A candidate failure is isolated and
  recorded; the benchmark finishes `partial_success` when some
  candidates complete and others fail.

## Endpoints

All routes require the authenticated owner; other owners get `404`.
Mutating routes are covered by the existing expensive-endpoint rate
limit. Errors use `{code, message}` detail.

- `POST /api/feature-selection/benchmarks` — body `{session_id,
  candidates: [FeatureSelectionConfig...], options}` where `options`
  carries the shared context (target, task, preprocessing, at most one
  model, `cv_folds`, `cv_scoring`). A selector in
  `options.feature_selection`, tuning, or multiple models are refused
  (`422`): the comparison must stay explicit and fixed. Optional
  `Idempotency-Key` deduplicates retries; the same key with different
  content returns `409`, and replaying a queued or lease-stale benchmark
  re-dispatches it. Returns `202` with the queued benchmark. `429` when
  the per-user active/daily quota is reached, `503` when dispatch fails
  (the benchmark stays queued and can be re-dispatched by replay).
- `GET /api/feature-selection/benchmarks?session_id=&status=&limit=&offset=`
  — newest first, without per-fold rows.
- `GET /api/feature-selection/benchmarks/{id}` — status, progress
  (`progress_percent`, `completed_units`/`total_units`, `current_step`,
  `heartbeat_at`, `attempt_count`), fingerprints, resolved `config`
  (including resource estimates, limits snapshot, and warnings),
  candidates with metrics/stability/rank, and per-fold results.
- `POST /api/feature-selection/benchmarks/{id}/cancel` — queued work
  stops immediately; running work stops cooperatively between
  candidates/folds (and inside SFS). Partial fold evidence is retained.
- `POST /api/feature-selection/benchmarks/{id}/candidates/{candidate_id}/adopt`
  — converts a completed candidate into a **pending P2 recommendation**
  carrying the benchmark id and fingerprints in its decision-input
  provenance. Nothing is approved or executed; approval still goes
  through the recommendation lifecycle. Adopting again returns the same
  recommendation while it is pending/approved/reserved/consumed; after
  rejection/expiry a new adoption creates a new recommendation. The
  baseline candidate cannot be adopted (it means no selection; there is
  nothing to approve).

## Lifecycle, freshness, and recovery

States: `queued → running → completed / partial_success / failed`,
`running → cancelling → cancelled`, and any state can become `stale`
when the dataset fingerprint or resolved config/policy no longer
matches. Freshness is re-checked in the worker before execution and
again before adoption; a changed dataset marks the benchmark `stale`
(results stay readable, `adoption_eligible` becomes false) instead of
letting stale results be adopted.

Execution runs as the Celery task `run_feature_selection_benchmark_task`
(`acks_late`, `reject_on_worker_lost`). A DB lease
(`lease_attempt_id` + `heartbeat_at`, renewed by a heartbeat thread and
at every progress write) fences worker writes: a worker that lost its
lease cannot write results. A redelivered task reclaims a run whose
heartbeat went stale, skips completed/failed candidates, and re-runs an
interrupted candidate from scratch after clearing its partial fold
rows, so retries never duplicate results.

## Resource budgets

Server-only settings (no request overrides); exceeding a budget is an
explicit `422` before queueing, never a silent truncation:

| Setting | Default | Meaning |
| --- | --- | --- |
| `FS_BENCHMARK_MAX_CANDIDATES` | 6 | Selector configurations per benchmark (baseline extra) |
| `FS_BENCHMARK_MAX_FOLDS` | 5 | CV folds |
| `FS_BENCHMARK_MAX_ROWS` | 50,000 | Dataset rows |
| `FS_BENCHMARK_MAX_FEATURE_COLUMNS` | 300 | Source feature columns |
| `FS_BENCHMARK_MAX_RUNTIME_SECONDS` | 1,800 | Cooperative deadline per attempt |
| `FS_BENCHMARK_MAX_MEMORY_MB` | 512 | Estimated dense memory ceiling |
| `FS_BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS` | 20,000 | Estimated SFS fits across all folds |
| `FS_BENCHMARK_RFE_MAX_TOTAL_CYCLES` | 250 | Estimated RFE elimination cycles across all folds |
| `FS_BENCHMARK_MAX_ACTIVE_PER_USER` | 1 | Queued/running benchmarks per user |
| `FS_BENCHMARK_MAX_PER_USER_PER_DAY` | 20 | Benchmarks created per user per UTC day |

SFS/RFE estimates use the existing cost models
(`sfs_cost_estimate`, estimated transformed width) and are stored in
`config.resource_estimates`; near-budget or width-limited candidates
produce explicit `config.warnings`.

## Compare Methods UI (P4)

The Advanced Feature selection section contains a **Compare methods
(benchmark)** panel wired to the endpoints above — no separate page, no
third mode, and no mock results. It is distinct from the Datasets
exploration preview, which only shows selector agreement without CV model
performance, persistence, or adoption.

- Users pick up to 6 selector configurations from the nine methods, each
  with its own settings (the same fields and validation as manual Advanced
  selection). Chi-Square is unavailable for regression; SFS candidates are
  checked against the per-fold and total fit budgets above, and RFE cycle
  estimates warn before queueing (the server estimates from the transformed
  width and re-checks every budget with a `422`). The baseline candidate is
  added by the server and announced in the panel. A benchmark holds one
  model fixed: selecting more than one candidate model blocks the run with
  an explanation, tuning is excluded, and automatic model/folds/scoring
  choices are resolved and recorded by the server.
- Running a benchmark queues it (`202`), then the panel polls live status
  with progress, current step, fold units, heartbeat, and cooperative
  cancellation. Reloading restores the latest benchmark for the dataset
  through the list endpoint. Quota (`429`), budget/applicability (`422`),
  dispatch (`503`, benchmark stays queued), and stale responses are shown
  as explicit messages.
- Results show the real candidate table: rank, primary CV metric
  mean ± std, stability (mean pairwise Jaccard), selected-feature count
  mean/min/max, runtime, per-candidate errors, and `partial_success`
  state, with expandable per-metric fold values, selection frequencies,
  and fold rows. The context line records the model (and whether it was
  explicit or the server default), folds, scoring, training/holdout rows
  with the reserved-holdout policy, shortened dataset/config/benchmark
  fingerprints, resource estimates, budget limits, and server warnings.
  Rank 1 is explicitly conditional on that recorded model/folds/scoring,
  never an absolute best method.
- Adopting a completed candidate converts it into a **pending** P2
  recommendation shown in the Advanced recommendation panel below; nothing
  is approved or executed by adoption. The adopted recommendation is bound
  to the benchmark's resolved training context (target, task,
  preprocessing, the benchmarked model, folds, and scoring), which the
  panel discloses before approval; after explicit approval the next
  Advanced training run reserves it under exactly that context, so the P2
  freshness check stays aligned with the stored recommendation. The
  baseline cannot be adopted.


## Retention

Terminal benchmarks that were never adopted are pruned opportunistically
when a new benchmark is created: rows older than
`FS_BENCHMARK_RETENTION_DAYS` (default 90) or beyond the newest
`FS_BENCHMARK_RETENTION_MAX_PER_USER` (default 50) terminal rows per user
are deleted in batches of `FS_BENCHMARK_RETENTION_BATCH` (default 100).
Active benchmarks and benchmarks with an adopted candidate are never
deleted by retention.
