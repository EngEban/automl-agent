# Advanced Feature Selection recommendations

Advanced Mode can request a durable Feature Selection recommendation, review
it, and explicitly approve or reject it before any selector runs. The
recommendation is resolved from the same outer training partition the Simple
Auto policy uses; creating one never fits preprocessing, a selector, or a
model, and never creates a training run.

## Endpoints

- `POST /api/feature-selection/recommendation` — persist a `pending`
  proposal. `selection_request.mode` is `auto` (the P0 resolver proposes) or
  `manual` (the supplied `FeatureSelectionConfig` is represented as a
  proposal). `options` carries the Advanced training context (target, task,
  preprocessing, training controls) the proposal binds to; a manual selector
  belongs in `selection_request.config`, not `options.feature_selection`.
  An optional `Idempotency-Key` header deduplicates retries. A proposal that
  is not applicable to the resolved task (for example Chi-Square for
  regression) is refused with the reason instead of being stored.
- `GET /api/feature-selection/recommendations/{id}` — read the current
  lifecycle state (owner-scoped; other owners get 404).
- `POST /api/feature-selection/recommendations/{id}/approve` — explicit
  approval by the owner, after a freshness re-check.
- `POST /api/feature-selection/recommendations/{id}/reject` — reject a
  pending proposal.

The response carries the proposed method and settings, decision reason,
policy rule and version, estimated transformed width, dataset fingerprint,
applicability, expiry, the planned fallback chain, and
`planned_fallback_attempts`: the exact materialized attempts (approved
configuration first, deterministically derived fallback configurations, and
a final baseline) that training may execute after approval. Nothing beyond
that list can run.

## Lifecycle and reserved/release

States: `pending → approved / rejected / expired / stale`, then
`approved → reserved → consumed`, with release `reserved → approved`.

- Approval is explicit and recorded (`approved_by`/`approved_at`); the
  Agent tool `recommend_feature_selection` can only create a pending
  proposal, never approve one. Proposals expire after two hours (lazy
  expiry on read/approve/reserve).
- When an Advanced training run starts with
  `analysis_options.feature_selection_recommendation_id`, the backend
  **reserves** the approval for that run (`reserved`, `training_run_id`
  set) after re-checking freshness: dataset fingerprint (algorithm and
  SHA-256), policy version, request context digest, and the proposed
  configuration must all still match, fail-closed. Client-supplied
  configurations cannot replace the stored one.
- The approval is **consumed only after training succeeds**. If training
  fails or is cancelled before completion, the reservation is **released**
  back to `approved` (`released_at`, `release_reason`) and can be reused
  for a new run under the same conditions, with freshness re-checked at the
  next reservation. If the TTL passed meanwhile, release expires it
  instead. A crash between training end and the lifecycle transition is
  reconciled lazily from the run's terminal status.
- Concurrent double use is prevented by row locks, conditional updates,
  and a unique index on `training_run_id` (a real foreign key to
  `analysis_runs`); re-reserving for the same run is idempotent, any other
  run is refused. One run can hold at most one recommendation.
- Direct manual Feature Selection in Advanced remains available without
  this lifecycle and is recorded as before (selector summary, shadow
  record, execution provenance). A manual proposal made through the
  lifecycle authorizes only itself: if it fails, training fails and the
  approval is released rather than silently substituting another selector.

## Fallback execution

For an `auto` recommendation the approved fallback chain actually executes:
if the approved selector fails at the selector boundary, training advances
to the next planned attempt and finally to the baseline pipeline. Every
attempt (method, configuration, status, failure phase/category, timing) is
recorded in the run's `feature_selection_recommendation_execution` record
(planned before training, completed/failed/cancelled afterwards) and in the
`feature_selection_execution` record (`source: "advanced_recommendation"`,
`fallback_used`, outcome such as `selector_applied_after_fallback` or
`baseline_after_selection_failures`) that flows to Results, the model
Registry projection, Experiment/ModelVersion records, and reports. Fallback
is always explicit, never silent, and never exceeds the approved plan.

## Freshness and stale checks

Before approval and again before reservation, the backend revalidates the
authenticated session owner and active dataset, recomputes the dataset
fingerprint, and recomputes the proposal from current server policy. It
compares policy version, request mode, target, resolved task and task
source, normalized preprocessing, CV controls, and the remaining normalized
execution context with the recommendation identity, and verifies that the
proposed configuration and applicability still match. An unavailable
fingerprint cannot establish freshness and fails closed. A mismatch marks
the recommendation `stale` with a recorded reason; request a new one.

Recommendation creation and approval are rate-limited with the existing
expensive-endpoint limiter because they recompute fingerprints and
proposals.
