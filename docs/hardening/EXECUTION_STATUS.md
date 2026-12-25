# Melyron Production Hardening — Execution Status

Target: controlled private Beta for a small trusted group. Feature development is frozen except fixes preventing data loss, security violations, or broken existing functionality.

## Verified starting point

- `origin/main`: `69b80af82ea0de40363f0fe65d8f3b42597287f5`
- P2.2 base: `origin/feature/p2-2-recommendation-lifecycle` at `e7889f01b70a888e41c4f53f6876d6e26d44f977` (one commit above main; migration, lifecycle tests, and docs present).
- No open PRs were present at startup verification.
- Root `AGENTS.md` exists. `frontend/AGENTS.md` is absent from both main and the P2.2 branch; nothing was invented or deleted for it.
- Work is performed in an isolated clone; no active Codex workspace is modified.

## Phase 0 baseline (2026-12-24, base e7889f0)

Environment: Python 3.12.3 (project Docker also uses 3.12; mission text mentioned 3.11 where specified), Node v24.22.1, npm 10.9.4. Docker CLI is unavailable in the execution VM, so Docker/E2E runtime could not be executed locally; Dockerfiles/Compose are inspected statically and CI must build them.

| Check | Command | Result |
|---|---|---|
| Backend install | `pip install -r backend/requirements-dev.txt` in isolated venv | Passed, 2m16s |
| Ruff | `python -m ruff check app tests` | Passed, 0.3s |
| Backend collection, clean dev deps | `python -m pytest -q -p no:cacheprovider --collect-only` | Failed: `pytest_asyncio` missing; 1516 collected, 1 collection error, 34.9s |
| Backend full suite | Same pytest after installing `pytest-asyncio==1.5.0` in audit venv only | 1513 passed, 2 failed, 7 skipped, 88 warnings, 207.53s |
| Frontend install | `npm ci --ignore-scripts` | Passed, 366 packages, 25.5s |
| Frontend tests | `node --test` | 257/257 passed, 16.1s |
| Frontend lint | `npm run lint` | Passed, 36.0s |
| Frontend typecheck | `npm run typecheck` | Passed, 16.7s |
| Frontend build | `NEXT_PUBLIC_API_BASE_URL=https://api.example.com npm run build` | Passed, 16 routes, 45.6s |

Known baseline failures:
1. `test_provider_failure_errors_and_logs_do_not_echo_credentials` — provider 401 classification.
2. `test_standard_route_rejects_nonstandard_report_mode_on_approved_config` — error detail does not name `report_mode`.
3. Clean backend dev install cannot collect tests because `pytest-asyncio` is undeclared.

## Audit reconciliation

The prior audit at `69b80af` remains applicable to the P2.2 base except P2.2 itself adds secure recommendation approval lifecycle, migration, tests, and docs. Findings are revalidated task-by-task before implementation; obsolete findings will be closed with evidence rather than patched blindly.

## Task ledger

| Phase | Task | Finding | Status | Commit | PR | Tests / evidence | Remaining risk |
|---|---|---|---|---|---|---|---|
| 0 | Baseline and tracking | Startup gate | Complete | 87c9026 local / 93982d6 remote | #1 stacked on P2.2 | Table above | Docker runtime unavailable locally |
| 1.1 | Secret configuration | Placeholder SECRET_KEY / exact production check | Complete | ba7488b | Phase 1 PR pending | security+auth sessions 77 passed | Operators must set distinct remote secrets |
| 1.2 | Agent negation | Denial ignored | Complete | 321151c | Phase 1 PR pending | agent regression 70 passed | Broader language coverage remains |
| 1.3 | Raw sample privacy | Model could request raw rows | Complete | 04e26a3 | Phase 1 PR pending | focused 8 passed | Legacy history stripped on replay |
| 1.4 | Artifact trust | Unsigned pickle/joblib loads | Complete | c11db29 | Phase 1 PR pending | signing/security/UCI 63 passed; registry/playground/targetless regression 218 passed, 1 skipped | Unsigned legacy rejected remotely; local retrain/re-export required |
| 1.5 | Local provider SSRF | Loopback providers in hosted deployments | Complete | 63c955f | Phase 1 PR pending | endpoint tests 20 passed | Explicit flag only for isolated single-tenant |
| 1.6 | API visibility/headers | Public docs/tools, missing headers | Complete | bd8700f | Phase 1 PR pending | API visibility 5 passed; frontend typecheck passed | CSP allows Next inline scripts |
| 1.7 | Celery limits | Unbounded long tasks | Complete | 7669521 | Phase 1 PR pending | time-limit test 1 passed | Hard kill relies on lease/sweeper recovery (Phase 4) |
| 2 | Testing, CI, reproducible builds | Audit P0/P1 | Complete locally; push blocked by expired GitHub approval | 4447611 + CI/Docker commit | Pending approval | Baseline failures fixed (2 passed); YAML validated; Docker runtime unavailable locally, CI builds images | CI not yet run on GitHub |
| 3 | Auth/accounts/session reliability | Audit P1 | Complete locally | Phase 3 commit | Pending GitHub approval | Backend auth/security 76 passed before allowlist fix; frontend 257/257, typecheck passed | Rate limiting for recovery endpoints is Phase 4; reset UI link handling needs E2E |
| 4 | Resource limits and abuse protection | Audit P1 | Partially complete locally | Phase 4 commit | Pending GitHub approval | Rate-limit tests 4 passed; dataset column/cell caps added | Per-user storage/concurrent-run atomic quotas and stale-run sweeper remain; existing per-session active-run and lease fencing retained |
| 5 | Production operations and DR | Audit P1/P3 | Partially complete locally | Phase 5 commit | Pending GitHub approval | Readiness/liveness/request-id, MultiFernet rotation, non-root backend, runbooks; tests 2 passed | Backup/restore and staging deployment not executed (no Docker/production authorization); metrics/alerts remain |
| 6 | API contracts and data reliability | Audit P2 | Partially complete locally | Phase 6 commit | Pending GitHub approval | Chat idempotency fingerprint 409 on mismatch; prediction records bounded 1..1000, extra forbidden; tests 4 passed | Pagination/DB constraint audit and strict per-record prediction issues remain |
| 7 | ML and Agent reliability | Audit P2 | Partially complete locally | Phase 7 commit | Pending GitHub approval | Optuna seeded; Balanced_Accuracy added; refit ADR; Ruff passed, focused selection had 34 deselected | Group/time splits, ROC/PR-AUC/calibration, nested-CV decision remain |
| 8 | Frontend performance and UX | Audit P2/P3 | Partially complete locally | Phase 8 commit | Pending GitHub approval | Skip link, visible focus, reduced-motion; typecheck+lint passed; earlier frontend 257/257 | Bundle/Web Vitals measurement, query cache, virtualization, full E2E journeys remain |
| 9 | Maintainability/dependencies/docs | Audit P3 | Partially complete locally | Phase 9 commit | Pending GitHub approval | Removed unused langgraph/passlib after import search; declared dnspython==2.9.2; setup hardening docs; app import ok | Lockfile hashes, module splits, full docs reconciliation remain |
| 10 | Controlled Beta readiness | Launch gate | Assessment complete; not ready | Phase 10 commit | Pending GitHub approval | `docs/hardening/PRIVATE_BETA_READINESS.md` | Push/CI/Docker/staging/restore/load/quota blockers listed |

## Rules applied

- No direct push to `main`, no force push, no reset/clean/stash, no automatic merge.
- One logical task at a time; focused tests, relevant regression tests, full diff review, then commit.
- No production/user database, secrets, public deployment, public registration, or spending.
- High-risk changes require design, compatibility/rollback analysis, and disposable-data tests first.

## Final local verification (Phase 10 branch)
- Backend Ruff: passed.
- Backend full suite before final contract/sidecar fixes: 1546 passed, 5 failed, 7 skipped, 88 warnings, 162.92s.
- The 5 failures were fixed and rerun individually: all 5 passed. Full suite was not rerun after those fixes.
- Frontend: 257/257 Node tests passed; lint passed; typecheck passed; production build passed.
- Docker/E2E/PostgreSQL migration/load/backup: not executed locally (Docker unavailable; no staging/production authorization). CI workflow is defined to build Docker images and run backend/frontend/security jobs once pushed.
- GitHub: PR #1 is open for Phase 0. Creating the Phase 1 remote branch hit an expired system approval; Phases 1-10 remain local stacked commits/branches until the user approves the GitHub write again.

- Final review: per-user active-run quota added. Backend full suite 1551 passed, 1 failed, 7 skipped; failure fixed and rerun with quota tests successfully. Morning report: `docs/hardening/MORNING_REPORT_AR.md`.

## Final review (2026-12-24/25, branch feature/hardening-final-review)
- Dataset-count quota per user (MAX_DATASETS_PER_USER=100), enforced under the user-row lock in `_finish_create`, mapped to HTTP 429. Byte-level storage quota remains future work.
- Stale queued-run sweeper: owner-scoped, only queued runs with no Celery task ID older than STALE_QUEUED_RUN_SECONDS are failed; dispatched/running runs are never touched. Runs on run-history listing.
- Classification probability metrics: ROC_AUC/PR_AUC (binary) and macro OvR ROC_AUC (multiclass) reported on the holdout when aligned predict_proba exists; selection unchanged.
- Frontend: added App Router error.tsx (retry), loading.tsx (aria-busy skeleton), not-found.tsx.
- Focused tests: tests/test_final_review_hardening.py (3) + quota/trainer boundary tests passed.
- Planning reports added: PROFESSIONALIZATION_ROADMAP_AR.md, DESKTOP_APP_STUDY_AR.md (no features implemented).
- Final verification after final-review fixes: Ruff passed; backend full suite **1555 passed, 7 skipped, 88 warnings** (160.31s); frontend 257/257 Node tests, lint, typecheck, production build passed (routes include /_not-found).
- GitHub push retry 2026-12-24: direct git push has no credentials in VM; connector `create_branch` for Phase 1 hit `approval_expired` again and was not performed. Phases 1-10 + final-review remain local stacked branches; PR #1 (Phase 0) is the only published PR. Next step requires the user to approve the GitHub write card, then push branches/PRs in order and run CI.

## Professionalization wave 1 (2026-12-25, branch feature/professionalization-wave-1)
- User authorized implementing PROFESSIONALIZATION_ROADMAP_AR.md items in order, P0 first.
  Full record: PROFESSIONALIZATION_EXECUTION_AR.md. No GitHub push in this wave
  (approval card needs the user present); PR #1 remains the only published PR.
- Implemented: per-user storage byte quota (MAX_STORAGE_BYTES_PER_USER, default 5 GiB,
  HTTP 429 at import under the user-row lock); local-only Prometheus /metrics +
  observability/alerts doc; disposable backup/restore drill with checksums;
  bounded in-process load/failure simulation; per-class holdout metrics +
  confusion drill-down (backend + frontend); hash-locked requirements
  (requirements.lock.txt / requirements-dev.lock.txt) and pytest pin fix 8.3.2->8.4.2.
- Group/time splits: design written (GROUP_TIME_SPLITS_DESIGN_AR.md), implementation
  deferred to the next wave to avoid a half-finished cross-cutting change.
- Final verification: Ruff passed; backend full suite **1563 passed, 7 skipped,
  88 warnings** (339.31s); frontend **258/258** Node tests, lint, typecheck,
  production build passed. Docker/E2E/PostgreSQL staging still not run locally.
