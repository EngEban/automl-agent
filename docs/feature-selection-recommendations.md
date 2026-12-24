# Advanced Feature Selection recommendations

P2.1 exposes POST /api/feature-selection/recommendation and an Advanced Agent
tool backed by the same request and response models. The endpoint resolves a
proposal from the training partition used by the P1 policy. It does not fit
preprocessing, run a selector, train a model, create an AnalysisRun, or persist
a proposal in execution metadata or an approval record.

Legacy training requests keep using ExecutionOptions.feature_selection with
the existing FeatureSelectionConfig. The new discriminated selection_request
is separate: mode="manual" carries a config as a proposal; mode="auto" asks the
P0 resolver for a proposal. An automatic request cannot be passed to the
training configuration contract.

The response contains a deterministic reference, proposal, policy information,
fallback plan, width estimate, fingerprint status, task compatibility, and
proposal_status="proposal_only" with execution_status="not_executed". These
fields describe generation only. There is no approval field or separate
recommendation store in P2.1. The existing Agent chat transcript may retain its
generic tool-call response; that record is not an approval or execution receipt.

## P2.2 stale recommendation checks

Before accepting any later approval, the backend must revalidate the current
authenticated session owner and active dataset, recompute the dataset
fingerprint, and recompute the proposal from current server policy. It must
compare policy version, request mode, target, resolved task and task source,
normalized preprocessing, CV controls, and the remaining normalized execution
context with the recommendation identity. It must also verify that the
proposed configuration and applicability still match the recomputed result;
client-supplied status or configuration is not an approval receipt.

An unavailable fingerprint is allowed to accompany a P2.1 proposal, but cannot
establish dataset freshness. P2.2 must require a successful recomputation or
reject the stale approval attempt. Since P2.1 does not persist recommendations,
a later phase must define its own expiry and lifecycle if it needs server-side
proposal storage.
