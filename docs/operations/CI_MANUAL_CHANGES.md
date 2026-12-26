# Required manual CI changes (`.github/workflows/ci.yml`)

The repair program was forbidden from editing `.github/workflows`,
so the workflow-side halves of T-01/T-02/T-03/D-01/D-02/D-03 are
specified here exactly. Apply them in one reviewed workflow PR;
everything they invoke already exists in the repo and is verified
locally. Until then, CI still installs floating dependencies, does
not measure coverage, and never runs e2e.

## 1. Install from hash lockfiles (D-01) and audit the full lock (D-02)

```yaml
      # backend job, replaces: pip install -r backend/requirements-dev.txt
      - run: pip install --require-hashes -r backend/requirements-dev.lock.txt
```

```yaml
      # security job, replaces the unpinned pip-audit install + direct-only audit
      - run: pip install --require-hashes -r backend/requirements-dev.lock.txt
      # CVE-2026-137940 (Pillow) has no fixed release yet; the app does
      # not use PIL.ImageMath. Remove the ignore when Pillow ships a fix.
      - run: pip-audit -r backend/requirements.lock.txt --ignore-vuln CVE-2026-137940
      - run: npm audit --audit-level=moderate
        working-directory: frontend
```

Verified locally 2026-12-26: full-lock audit reports no known
vulnerabilities (1 ignored); torch/torchvision `+cpu` builds are
not on PyPI and are skipped by pip-audit (see DEPENDENCIES.md).
`npm audit --audit-level=moderate` may surface pre-existing
moderate findings on first run; triage them in that PR rather than
lowering the level back silently.

## 2. Coverage measurement + diff gate (T-01)

```yaml
      # backend job: replace the pytest step
      - run: python -m pytest -q -p no:cacheprovider --cov=app --cov-report=xml --cov-report=term
        working-directory: backend
        env:
          TEST_DATABASE_URL: postgresql+psycopg2://melyron:melyron_test_password@localhost:5432/melyron_test
      - uses: actions/upload-artifact@v4
        with:
          name: backend-coverage
          path: backend/coverage.xml
```

Report-only first (no whole-repo threshold). After one green run
records the baseline, add a diff-coverage gate on changed lines
(e.g. `diff-cover coverage.xml --compare-branch=origin/main
--fail-under=80`, pinned in requirements-dev) so new code is
covered without gaming a global number.

## 3. e2e smoke + image boot check (T-02)

```yaml
  e2e:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v4
      # The e2e compose file requires generated secrets/paths (see
      # scripts/e2e/start.ps1 for the local equivalent).
      - run: |
          {
            echo "MELYRON_E2E_REDIS_PASSWORD=$(openssl rand -hex 16)"
            echo "MELYRON_E2E_SECRET_KEY=$(openssl rand -hex 32)"
            echo "MELYRON_E2E_PROVIDER_CREDENTIAL_ENCRYPTION_KEY=$(python3 -c 'import base64,os;print(base64.urlsafe_b64encode(os.urandom(32)).decode())')"
            echo "MELYRON_E2E_ARTIFACT_DIR=$RUNNER_TEMP/melyron-e2e-artifacts"
          } >> "$GITHUB_ENV"
          mkdir -p "$RUNNER_TEMP/melyron-e2e-artifacts"
      - run: docker compose -f docker/docker-compose.e2e.yml up -d --build
      - uses: actions/setup-node@v4
        with:
          node-version: "24"
          cache: npm
          cache-dependency-path: frontend/package-lock.json
      - run: npm ci
        working-directory: frontend
      - run: npx playwright install --with-deps chromium
        working-directory: frontend
      - run: npm run e2e
        working-directory: frontend
      - if: failure()
        run: docker compose -f docker/docker-compose.e2e.yml logs
```

Also extend the existing `docker` job to build both backend
targets and boot the slim API image to `/health` (today it builds
images but never runs them):

```yaml
      - run: docker build -f docker/backend.Dockerfile --target runtime -t melyron-backend:ci .
      - run: docker build -f docker/backend.Dockerfile --target runtime-worker -t melyron-worker:ci .
```

## 4. Operational guards (T-03)

```yaml
# top level
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: true
```

Add `timeout-minutes` per job (backend 30, frontend 20, docker 30,
security 15, e2e 30). Python 3.12 / Node 24 single-version matrix
is deliberate (lockfiles and Docker pin them); add a second Python
only when `requires-python` widens. `pytest-xdist` is not adopted:
the suite shares storage/DB fixtures and parallel isolation is
unverified; revisit with per-worker databases.

## 5. Pin Actions by SHA (D-03)

Dependabot (`.github/dependabot.yml`, already in repo) proposes
weekly pip/npm/docker/github-actions updates. Pin each `uses:` to
a full commit SHA with the version as a trailing comment, e.g.
`actions/checkout@<sha> # v4`, and let Dependabot bump the SHAs.
Base images (`python:3.12-slim`, `node:24-alpine`,
`postgres:16-alpine`, `redis:7-alpine`) should likewise be
digest-pinned in the deployment overlay; Dependabot's docker
ecosystem proposes digest updates.

## 6. Extra gates already runnable in CI

```yaml
      - run: python -m pyright
        working-directory: backend
      - run: python scripts/check_api_docs.py
        working-directory: backend
```

Nightly (not per-PR): `python scripts/check_flaky.py --runs 3
tests/` for flaky detection (T-08) and
`python -m pytest -m perf tests/test_performance_budgets.py` for
performance budgets (T-05).
