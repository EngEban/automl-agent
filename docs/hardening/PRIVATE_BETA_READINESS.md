# Controlled private Beta readiness

## Current update — 2026-12-27

- GitHub Actions CI is **100% green (5/5)** on
  `feature/p2-2-recommendation-lifecycle` @ `7233537`, including the E2E job:
  https://github.com/EngEban/automl-agent/actions/runs/52160924399
  (backend, frontend, Docker, security, and E2E all passed).
- Brand-name audit: user-visible defaults now say **Melyron** (app name, API
  title, email sender/subjects, Pipeline Agent prompt, account-data download).
  Remaining `automl` strings are the generic AutoML term (e.g. Standard
  AutoML), the repository name `automl-agent`, or legacy internal identifiers
  (cookie/storage keys, `image-automl` API routes, `standard_automl`
  execution kind, database name) kept for session/data/API compatibility.
- This does not by itself clear the remaining Beta gates below (real
  Colab/Kaggle account testing, staging smoke tests, merge/launch decision).

Recommendation: **close to private-Beta ready, but do not invite Beta users yet**
until the PostgreSQL CI tests and Colab/Kaggle branches are pushed/reviewed,
a disposable staging deployment passes smoke tests, and the merge into `main`
is explicitly approved. The full stacked series (Hardening Phases 0–10, Final
Review, Professionalization Wave 1, Feature Selection P0–P6, E2E
stabilization) is merged into `feature/p2-2-recommendation-lifecycle`
(PRs #1–#15) with GitHub Actions CI green on the final code (backend,
frontend, Docker, security). `main` is untouched pending an explicit decision.

## Completed evidence
- Stacked PRs #1–#15 pushed, reviewed, CI-green, and merged bottom-up into
  P2.2; the merged tree matches the final PR head exactly, including
  `.github/workflows/ci.yml`.
- Backend 1711 passed/7 skipped locally after Colab/Kaggle; frontend 289/289
  + lint/typecheck/build.
- Security: pip-audit clean except Pillow CVE-2026-137940 (no fixed release
  yet, documented ignore in CI); npm audit and gitleaks green in CI.
- Per-user storage-byte quota (5 GiB, HTTP 429), active-run quota, and
  stale queued-run sweeper implemented.
- Local observability metrics/alerts, bounded load/failure simulation, and a
  disposable SQLite backup/restore drill with checksums (re-run 2026-12-25:
  status ok).
- PostgreSQL 16 disposable exercise (2026-12-25, local): Alembic chain
  upgrades to head (`a1b2c3d4e5f6`), the PostgreSQL-specific concurrency
  tests pass, and a `pg_dump`/`pg_restore` round-trip reproduces the
  migrated schema (23 tables, same revision).
- Feature Selection P0–P6 with shadow mode, auto policies, benchmark/compare,
  report/notebook reproducibility; Colab/Kaggle notebook export implemented
  locally (branch `feature/colab-kaggle-notebooks`, not yet pushed).

## Remaining blockers / known risks
1. Push/review the Colab/Kaggle and PostgreSQL-CI branches (user approval
   cards required); confirm CI stays green with PostgreSQL tests enabled.
2. Disposable staging deployment smoke tests (`/ready`, worker, SSE,
   upload/train/predict) — needs a staging environment and credentials
   decision from the owner; no production data or secrets.
3. Merge into `main` and private-Beta launch are explicit owner decisions.
4. Pillow CVE-2026-137940 ignore must be removed once a fixed release exists.
5. Deferred improvements: group/time splits implementation, benchmark
   retention policy, PDF/Chromium report verification, real LLM/email
   provider verification.
6. Unsigned legacy artifacts are rejected in remote deployments; operators
   must retrain/re-export and set distinct signing keys.

## Beta gate checklist
- [x] Push/review/merge stacked PRs in dependency order (P2.2 first).
- [x] CI green: backend, frontend, Docker, secret/dependency scans.
- [x] Disposable PostgreSQL migration upgrade and restore exercise recorded.
- [ ] PostgreSQL tests enabled in CI and green after push.
- [ ] Staging `/ready`, worker, SSE, upload/train/predict smoke tests.
- [x] Quota/load/failure-simulation evidence.
- [ ] Private registration only; no public launch.
