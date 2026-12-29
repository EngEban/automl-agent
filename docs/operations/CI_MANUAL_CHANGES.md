# CI status (`.github/workflows/ci.yml`)

> Status update — 2026-12-29 (full-review batch M5). The last
> GitHub-verified green run remains the 2026-12-27 one below.
> Full-review batches since then (H1–H4, M1–M5) are local commits on
> `feature/full-review-2-medium`; the workflow edits in H4 and M5
> have **not** been pushed or verified on GitHub yet. Pushing
> workflow files needs the repository owner's manual paste/approval;
> the first CI run after that push is the live verification.

## Last verified state (2026-12-27)

GitHub Actions CI was **100% green (5/5)** on
`feature/p2-2-recommendation-lifecycle` @ `7233537`, including E2E:
https://github.com/EngEban/automl-agent/actions/runs/52160924399

| Job | What it runs |
| --- | --- |
| `backend` | `pip install --require-hashes -r backend/requirements-dev.lock.txt`, Ruff, Pyright, API-docs completeness check, full pytest suite (`--cov=app`) against PostgreSQL 16 and Redis services; coverage XML uploaded as the `backend-coverage` artifact |
| `frontend` | `npm ci`, Node tests, ESLint, TypeScript typecheck, production build |
| `docker` | Builds the backend images (`--target runtime` and `--target runtime-worker`), frontend, and migrate images |
| `security` | gitleaks, `pip-audit -r backend/requirements.lock.txt` (documented Pillow CVE-2026-137940 ignore until a fixed release exists), `npm audit --audit-level=moderate` |
| `e2e` | Boots the isolated stack from `docker/docker-compose.e2e.yml`, waits for API `/ready` and Celery worker ping, then runs the Playwright suite (desktop + mobile); test results are uploaded on failure |

Every job sets `timeout-minutes`, and the workflow concurrency group
uses `cancel-in-progress: true` so a newer push supersedes a stale run
on the same ref.

Notes from bringing E2E green (historical):

- The e2e Compose stack originally used a single `internal: true`
  network, on which Docker does not publish ports; H4 split it into
  internal + edge networks inside `docker/docker-compose.e2e.yml`
  itself, so CI no longer generates an override file.
- The one-shot `e2e-migrate` container exiting with code 0 is success;
  only a non-zero exit is a migration failure.
- Brand/accessibility: the logo link's accessible name is its visible
  text ("Melyron — From Data to Intelligence"); `/health` returns
  `status` and `version`.

## Pending: full-review workflow changes (H4 + M5, not yet pushed)

H4 (local commit `f952fdb`): requirements lock-sync gate, worker
PDF-render and frontend public-asset docker smokes, seeded
product-journey e2e, removal of the generated e2e CI override.

M5 (this batch):

- **INF-8 root compose boot smoke** in the `docker` job: generates a
  CI-only `.env`, validates `docker/docker-compose.yml`
  (`config -q`), runs the explicit `autodata-migrate` profile step,
  boots the full root stack, probes backend `/ready`
  (127.0.0.1:8100), the frontend (127.0.0.1:3000) and a Celery
  worker ping, then `down -v`. The root stack was never boot-tested
  before, which hid a migrate image that could not import the app
  (missing `app/pillow_guard.py` and `cryptography`); both are fixed
  in `docker/migrate.Dockerfile` / `docker/migrate-requirements.lock.txt`.
- **INF-10 digest pins**: `postgres:16-alpine` and `redis:7-alpine`
  are digest-pinned in `docker/docker-compose.yml`, the e2e compose
  file and the CI `backend` job services (same digests everywhere).
- **INF-13 coverage gate**: backend pytest now runs with
  `--cov-fail-under` (see below).
- The lock-sync gate also verifies
  `docker/migrate-requirements.lock.txt` pins against
  `backend/requirements.lock.txt` (INF-11 single source of truth).

## Coverage gate (INF-13)

Coverage was measured and uploaded but never gated. The backend job
now passes `--cov-fail-under=75` to pytest: a
whole-repo floor set below the measured level (79.21% branch
locally on 2026-12-29, without the PostgreSQL tests CI runs, so CI
should measure the same or higher; ~4 points of margin) so a
coverage regression fails CI
without inviting gaming. A diff-coverage gate on changed lines
remains the preferred long-term shape, but `diff-cover` is not in
the hashed dev lock; adopting it needs a lock regeneration with
network access. Raise the floor as coverage improves; never lower
it to make a red run pass without recording why here.

## Pyright scope remainder (INF-13)

Pyright runs in basic mode over four enforced-clean modules only
(`app/services/storage_backend.py`, `app/services/rate_limit.py`,
`app/core/model_catalog.py`, `app/db/crud.py`; see
`backend/pyproject.toml`). Whole-`app/services` basic-mode baseline
was 286 errors measured 2026-12-26, mostly `Any`-typed JSON
payloads. Remainder: expand the `include` list module by module as
each is cleaned, never by lowering the mode. The rest of `app/`
(routes, core ML, agents, tasks) is not type-checked yet.

## Supply-chain pinning remainder (INF-10)

Digest-pinned now: `postgres:16-alpine@sha256:721873c3…` and
`redis:7-alpine@sha256:858f009f…` (full digests in the compose/CI
files). Still tag-pinned because their digests/SHAs cannot be
resolved offline — do not invent values; resolve them with network
access (registry/`git ls-remote`) or let Dependabot propose them,
then pin with a trailing version comment so Dependabot keeps
updating the pin:

- Base images: `python:3.12-slim-bookworm` (`docker/backend.Dockerfile`
  builder + runtime-base, `docker/migrate.Dockerfile`),
  `node:24-alpine` (`docker/frontend.Dockerfile` deps/builder/runner).
- GitHub Actions: `actions/checkout@v4`, `actions/setup-python@v5`,
  `actions/setup-node@v4`, `actions/upload-artifact@v4`,
  `gitleaks/gitleaks-action@v2`.

Dependabot already proposes weekly pip/npm/docker/github-actions
updates (`.github/dependabot.yml`); the migrate dependency subset is
intentionally not a separate Dependabot target — it is extracted
from `backend/requirements.lock.txt` and drift-gated by the
lock-sync check.

## Still optional / not yet adopted

- Nightly flaky-test and performance-budget runs
  (`backend/scripts/check_flaky.py` and
  `backend/tests/test_performance_budgets.py` via `-m perf`); both
  remain opt-in locally.
- `pytest-xdist` is not adopted: the suite shares storage/DB fixtures
  and parallel isolation is unverified.

Python 3.12 / Node 24 single-version matrix is deliberate; the
lockfiles and Docker images pin them.


## Audit Mediums INF batch (2026-12-29, local, not yet pushed)

- INF-M1: all actions SHA-pinned (resolved from upstream tags
  2026-12-29, version in trailing comment; Dependabot
  github-actions proposes bumps).
- INF-M2: frontend coverage floor (`--test-coverage-lines=85`,
  measured 90.45% over loaded files); backend floor stays 75
  (measured 79.21% — raising it needs a CI-measured number first);
  perf budgets + flaky harness run in the weekly scheduled
  `perf-flaky` job, not per-PR.
- INF-M3: root-compose smoke now also pings the light worker and
  asserts a fresh beat heartbeat.
- INF-M4: base images digest-pinned (python/node, resolved
  2026-12-29); Dependabot ignores scoped to major/minor where
  patch/digest updates are safe, docker-compose ecosystem added
  for postgres/redis digests (ci.yml service digests still manual,
  keep in sync); Trivy OS-package CVE scan of built images in the
  docker job (digest-pinned scanner, fixable HIGH/CRITICAL fail).
- INF-M6: Pillow CVE ignore expires 2027-01-31; the security job
  fails after that date until consciously extended/upgraded.
- INF-M8: training image (`runtime-worker`) no longer ships
  Chromium or e2e scripts; `runtime-worker-light` has Chromium,
  `runtime-e2e` (default target) adds the e2e scripts.
