# Documentation index

Which documents are current sources of truth, and which are
historical records (DOC-05). When documents disagree, code and the
live OpenAPI schema win; then the "current" set below.

## Current (maintained with the code)

| Document | Covers |
| --- | --- |
| [../README.md](../README.md) | Product overview: tabular + image classification, capabilities, scope limits |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Runtime, modalities, queues, data model, migration chain |
| [API.md](API.md) | Every `/api` route (completeness-checked by `backend/scripts/check_api_docs.py`) |
| [AGENT.md](AGENT.md) | Pipeline Agent tools, boundaries, provider requirements |
| [SETUP.md](SETUP.md) | Local setup, environment variables, compose workflow, checks |
| [ACCOUNT_DATA_MANAGEMENT.md](ACCOUNT_DATA_MANAGEMENT.md) | Account export/deletion/retention behaviour |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution and review expectations |
| [operations/SCALING.md](operations/SCALING.md) | Queues, workers, pool sizing, caches, storage limits |
| [operations/DEPENDENCIES.md](operations/DEPENDENCIES.md) | Lockfiles, audit, upgrade policy, artifact-coupled pins |
| [operations/CI_MANUAL_CHANGES.md](operations/CI_MANUAL_CHANGES.md) | Applied CI state: six jobs incl. E2E and weekly perf/flaky, verified green run, remaining optional gates |
| [operations/RUNBOOKS.md](operations/RUNBOOKS.md) | Backup/restore and operational procedures |
| [operations/OBSERVABILITY.md](operations/OBSERVABILITY.md) | Metrics, audit log, health/readiness |
| [../frontend/README.md](../frontend/README.md) | Frontend development, tests (incl. component render tests), e2e |
| [adr/0001-refit-and-evaluation-policy.md](adr/0001-refit-and-evaluation-policy.md) | Accepted decision record |

## Historical (records of past work; do not treat as current state)

| Path | What it is |
| --- | --- |
| `PHASE_4_4_E_VERIFICATION.md`, `PHASE_4_5_C_EXECUTION.md`, `PHASE_4_5_D_INFERENCE.md`, `PHASE_4_5_E_FRONTEND.md` | Phase 4.4/4.5 verification and execution reports |
| `feature-selection/`, `feature-selection-benchmarks.md`, `feature-selection-recommendations.md` | Feature-selection design/execution records |
| `hardening/` | Hardening, readiness, desktop-study, and execution-status reports (Arabic); the desktop study remains the reference for the post-Beta desktop direction |
| `superpowers/` | Historical plans/specs from an earlier workflow |
| `design/` | Visual blueprint and asset previews (Carbon & Citrus identity source material) |

Historical documents are kept for provenance. Their status claims,
counts, and heads are snapshots; verify against code before acting.
