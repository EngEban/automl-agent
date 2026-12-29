# CI status (`.github/workflows/ci.yml`)

> Status update — 2026-12-27. The manual workflow changes that this
> document previously specified as pending have been applied by the
> repository owner and verified on GitHub. This file now records the
> applied state; it is no longer a list of pending edits.

## Verified state

GitHub Actions CI is **100% green (5/5)** on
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

Notes from bringing E2E green:

- The e2e Compose stack uses an `internal: true` network. On Linux,
  Docker does not publish ports for containers whose only network is
  internal, so CI generates a CI-only override
  (`docker/docker-compose.e2e.ci.yml`, created in the workflow, not
  committed) that makes the default network non-internal (superseded
  by the H4 split-network change in the pending section below). The API was
  healthy inside its container while `127.0.0.1:18100` refused
  connections from the runner.
- The one-shot `e2e-migrate` container exiting with code 0 is success;
  only a non-zero exit is a migration failure.
- Brand/accessibility: the logo link's accessible name is its visible
  text ("Melyron — From Data to Intelligence"); `/health` returns
  `status` and `version`.

The brand-name commit `e05b34a` (user-visible defaults renamed from the
old AutoML Agent name to **Melyron**) landed after the verified run
above; confirm CI on that head before treating it as the green
baseline. Remaining `automl` strings are the generic AutoML term, the
repository name `automl-agent`, or legacy internal identifiers kept
for session/data/API compatibility.

## Pending: full-review batch H4 workflow changes (not yet pushed)

The local H4 commit edits `.github/workflows/ci.yml` (requirements
lock-sync gate, worker PDF-render and frontend public-asset docker
smokes, seeded product-journey e2e, removal of the generated e2e CI
override now that `docker/docker-compose.e2e.yml` splits its networks
itself). Pushing workflow files needs the repository owner's manual
paste/approval, so none of this is verified on GitHub yet; the first
CI run after the push is the live verification for INF-1/INF-3/INF-9.

## Still optional / not yet adopted

- Pinning GitHub Actions and base images by digest/SHA (Dependabot
  already proposes weekly pip/npm/docker/github-actions updates).
- A diff-coverage gate on changed lines; coverage is currently
  measured and uploaded, with no whole-repo threshold.
- Nightly flaky-test and performance-budget runs
  (`backend/scripts/check_flaky.py` and
  `backend/tests/test_performance_budgets.py` via `-m perf`); both
  remain opt-in locally.
- `pytest-xdist` is not adopted: the suite shares storage/DB fixtures
  and parallel isolation is unverified.

Python 3.12 / Node 24 single-version matrix is deliberate; the
lockfiles and Docker images pin them.
