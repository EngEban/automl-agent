# Controlled private Beta readiness

Recommendation: **not yet ready to invite Beta users** until stacked branches are pushed (GitHub write approval expired twice), CI/Docker pass on GitHub, and a disposable staging restore exercise passes. Final local verification: backend 1555 passed/7 skipped, frontend 257/257 + lint/typecheck/build. Dataset-count quota and stale queued-run sweeper are now implemented; byte-level storage quota remains.

## Completed evidence
- Phase 0 baseline and P2.2 stacking documented; PR #1 open.
- Phase 1: remote secret validation, Agent denial, raw-row privacy, signed artifacts, loopback provider disablement, API docs/headers, Celery limits.
- Phase 2: clean backend baseline fixes, CI workflow, production frontend Docker image/compose service.
- Phase 3: 403 no longer destroys sessions, account recovery endpoints, modal/protected-route fixes.
- Phase 4: Redis rate limits for auth/expensive paths, dataset column/cell caps.
- Phase 5: readiness/liveness/request IDs, MultiFernet rotation, non-root backend image, runbooks.
- Phase 6: chat idempotency fingerprint, bounded prediction records.
- Phase 7: seeded Optuna, balanced accuracy, refit ADR.
- Phase 8: skip link/focus/reduced motion.
- Phase 9: dependency cleanup and dnspython declaration.

## Blockers / known risks
1. GitHub write approval expired while creating the Phase 1 remote branch; Phases 1-10 are local commits only until approval is granted again. Do not retry that write without user approval.
2. CI has not run on GitHub; Docker runtime unavailable in execution VM.
3. Backup/restore, staging deployment, load tests, and failure simulation not executed.
4. Per-user atomic storage/concurrent-run quotas and stale-run sweeper remain.
5. Group/time splits, ROC/PR-AUC/calibration, pagination/DB constraint audit, bundle/Web Vitals, and full E2E journeys remain.
6. Unsigned legacy artifacts are rejected in remote deployments; operators must retrain/re-export and set distinct signing keys.

## Beta gate checklist
- [ ] Push/review/merge stacked PRs in dependency order (P2.2 first).
- [ ] CI green: backend, frontend, Docker, secret/dependency scans.
- [ ] Disposable PostgreSQL migration upgrade/downgrade and restore exercise recorded.
- [ ] Staging `/ready`, worker, SSE, upload/train/predict smoke tests.
- [ ] Quota/load/failure-simulation evidence.
- [ ] Private registration only; no public launch.
