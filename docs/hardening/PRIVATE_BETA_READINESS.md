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
until real Colab/Kaggle account testing and a disposable staging
deployment pass smoke tests, backup activation is in place, and the
merge into `main` is explicitly approved. The stacked series
(Hardening Phases 0–10, Professionalization Wave 1, Feature Selection
P0–P6, E2E stabilization, Colab/Kaggle direct transfer, PostgreSQL CI,
deferred improvements, Image Classification with parity/gaps, and the
206-finding repair program) is merged into
`feature/p2-2-recommendation-lifecycle` (PRs #1–#25) with GitHub
Actions CI 100% green (5/5, including E2E) on `7233537`. `main` is
untouched pending an explicit decision.

## Completed evidence
- Stacked PRs #1–#25 pushed, reviewed, CI-green, and merged bottom-up into
  P2.2, including `.github/workflows/ci.yml` with backend, frontend,
  Docker, security, and E2E jobs.
- Repair-program verification: backend 2140 passed/7 skipped, frontend
  361 passed, Ruff/lint/typecheck/build clean; live verification on real
  PostgreSQL/Redis-Celery/Chromium-PDF and local staging backup-restore.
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
  report/notebook reproducibility; Colab/Kaggle direct notebook transfer
  merged (one-time Drive link for Colab, guided token for Kaggle);
  real-account Colab/Kaggle testing is still outstanding.

## Remaining blockers / known risks
1. Real-account Colab/Kaggle testing (Google OAuth/Drive setup and
   disconnect/repeat-press behaviour) and retesting live URL/UCI/Kaggle
   imports from direct egress.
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
- [x] CI green 5/5: backend, frontend, Docker, security, E2E (run 52160924399 @ `7233537`).
- [x] Disposable PostgreSQL migration upgrade and restore exercise recorded.
- [x] PostgreSQL tests enabled in CI (backend job service) and green in the 5/5 run.
- [ ] Staging `/ready`, worker, SSE, upload/train/predict smoke tests.
- [x] Quota/load/failure-simulation evidence.
- [ ] Private registration only; no public launch.
