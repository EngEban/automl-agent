# Melyron Post-Repair Final Report — 2026-12-28

## Verified
- Frontend: `npm ci`, typecheck PASS, unit tests 361/361 PASS, lint clean,
  production build PASS (with NEXT_PUBLIC_API_BASE_URL set; without it the
  build correctly refuses).
- Explicit image group split: `group_by="explicit"` with
  `group_manifest` (filename/relative_path → group_id) and CSV parser
  (`filename,group_id`); missing/unknown/duplicate/conflicting entries
  error clearly; no group overlaps splits; deterministic; raw group IDs
  excluded from provenance. 3 new backend tests pass.
- Upload lifecycle: disconnect and downstream-exception cleanup, chunked
  replay above spool threshold, concurrent stress (opt-in
  `MELYRON_UPLOAD_STRESS=1`). 3 tests pass.
- Registration: closed by default; remote open mode additionally requires
  `ALLOW_PUBLIC_REGISTRATION=true`.
- Results-helper extraction verified by typecheck/lint/build/tests.

## Implemented but not runtime-verified
- Pretrained weights: cached-only unless
  `MELYRON_PRETRAINED_DOWNLOAD=allow`; explicit error otherwise, no silent
  random-init fallback. Real weight download/load not tested (no torch).
- Maintenance: remote deployments use Celery Beat only; local keeps
  lifespan loop. Multi-worker runtime not executed here.

## Blocked by environment
- Full backend suite (full dependency set incl. torch/Postgres services).
- Product E2E on a complete isolated stack (spec exists for
  register/upload/session; training/registry/playground/report steps and
  actual execution remain).

## Manual actions
- Rotate all secrets previously sent in chat before any run/deploy.
- For local run: `REGISTRATION_MODE=open`.
- Review uncommitted changes; commit/push only on explicit authorization.
  `.github/dependabot.yml` change needs publishing approval.

## Release readiness
Controlled private beta: closer, with frontend fully verified and the
critical explicit-group gap closed. Not public-production ready until
full backend suite + product E2E run green in CI/on a stack and secrets
are rotated.
