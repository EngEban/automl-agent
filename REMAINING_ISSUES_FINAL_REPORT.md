# Remaining Issues — Final Report (2026-12-28)

Branch: feature/p2-2-recommendation-lifecycle. Initial HEAD cf8bcc1. No push/merge.
Pre-existing docs/operations/CI_MANUAL_CHANGES.md preserved uncommitted.

## A. Completed and verified
- Upload limits/chunked replay/maintenance scheduler: targeted tests passed (part of 18 passed, 1 skipped).
- Registration closed default + remote ALLOW_PUBLIC_REGISTRATION opt-in + OpenAPI unique IDs: new tests in test_remaining_issues.py, 4 passed.
- Explicit group manifest split, no group overlap, cached-only pretrained (missing cache raises, no silent download; train-from-scratch explicit): tests passed, torch 2.7.1+cpu present.
- Prediction history ownership: 12 passed.
- Frontend typecheck passed; unit tests 361/361 passed.
- AutoML/Optuna transparency, results helpers, product E2E spec added.

## B. Implemented but not runtime-verified
- Product E2E spec not run on complete stack (no Docker/PostgreSQL/Redis here).
- Multi-worker maintenance runtime not run; config/ownership tested only.
- Full backend suite not run here; targeted suites above ran. CI is reference after approved push.

## C. Blocked
- Docker unavailable in this environment; complete-stack E2E and load stress blocked.
- Real pretrained download not attempted (requires explicit approval); cached-only path verified.

## D. Remaining defects / risks
- Pillow CVE exception remains until fixed release.
- Semicolon CSV delimiter detection not implemented.
- Rotate secrets previously sent in chat before any deployment.

## E. Git commits (local only)
- dcc842e fix(backend): precise upload limits, chunked replay, single prod scheduler
- 9a1b786 fix(security): closed registration default, remote opt-in, unique OpenAPI ids
- 6616d0a feat(image): explicit group manifest split and cached-only pretrained weights
- 15f03d1 fix(frontend): AutoML/Optuna transparency, results helpers, product E2E spec
- cded447 docs(deps): manual paired PyTorch maintenance procedure
- d1eaec4 docs(repair): repair progress and post-repair final report
Uncommitted: only pre-existing docs/operations/CI_MANUAL_CHANGES.md.

## F. Release assessment
Local development: ready (set REGISTRATION_MODE=open locally). Internal testing: ready. Controlled private beta: after CI green on push, secret rotation, backup activation, OAuth/real-account checks. Public production: not yet.
