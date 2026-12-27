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
| `backend` | Hash-locked install, Ruff, Pyright, API-docs completeness check, full pytest suite with coverage against PostgreSQL 16 and Redis services; coverage XML uploaded as the `backend-coverage` artifact |
| `frontend` | `npm ci`, Node tests, ESLint, TypeScript typecheck, production build |
| `docker` | Builds the backend runtime, backend worker, frontend, and migrate images |
| `security` | gitleaks, `pip-audit` on the full backend lockfile (documented Pillow CVE-2026-137940 ignore until a fixed release exists), `npm audit --audit-level=moderate` |
| `e2e` | Boots the isolated e2e Compose stack, waits for API `/ready` and Celery worker ping, then runs the Playwright suite (desktop + mobile); test results are uploaded on failure |

Notes from bringing E2E green:

- The e2e Compose stack uses an `internal: true` network. On Linux,
  Docker does not publish ports for containers whose only network is
  internal, so CI generates a CI-only override
  (`docker/docker-compose.e2e.ci.yml`, created in the workflow, not
  committed) that makes the default network non-internal. The API was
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

## Still optional / not yet adopted

- Pinning GitHub Actions and base images by digest/SHA (Dependabot
  already proposes weekly pip/npm/docker/github-actions updates).
- A diff-coverage gate on changed lines; coverage is currently
  measured and uploaded, with no whole-repo threshold.
- Nightly flaky-test and performance-budget runs
  (`scripts/check_flaky.py`, `-m perf`); both remain opt-in locally.
- `pytest-xdist` is not adopted: the suite shares storage/DB fixtures
  and parallel isolation is unverified.

Python 3.12 / Node 24 single-version matrix is deliberate; the
lockfiles and Docker images pin them.
