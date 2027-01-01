# Dependency policy

## Install paths (D-01/D-02)

- Runtime and CI install **only** from the hash lockfiles with
  `--require-hashes`: `backend/requirements.lock.txt` (Docker
  images) and `backend/requirements-dev.lock.txt` (dev/CI).
  `requirements*.txt` are the pin sources for lock generation.
- Regenerate both locks in the same change as any pin change:
  `pip-compile --allow-unsafe --generate-hashes` on Python 3.12.
- Audit the **full** lock, with the pinned tool from
  requirements-dev: `pip-audit -r backend/requirements.lock.txt
  --ignore-vuln CVE-2026-137940`. The Pillow ignore exists because
  no fixed Pillow release is available and the app does not use
  `PIL.ImageMath`; remove it as soon as a fixed release exists and
  re-audit.
- Pillow advisory detail (verified 2026-12-28): CVE-2026-137940 /
  GHSA-rr9w-vmjp-9cg9, integer overflow in ImageMath divide/modulo
  (`INT32_MIN / -1` crashes with SIGFPE). Affected: Pillow
  <= 13.0.0 (the current pin, direct dependency). Fixed in 13.1.0
  per the advisory, but 13.1.0 was not yet published on PyPI on
  2026-12-28 (expected around 2027-01-02 on Pillow's quarterly
  schedule), so no safe upgrade exists yet. Exposure: only code
  calling `PIL.ImageMath` divide/modulo on a crafted image can
  trigger it; Melyron's image upload/decode/preprocessing paths use
  `PIL.Image`/`ImageOps` only. Mitigation until 13.1.0 ships (Gate 1, 2026-12-28): a runtime
  import guard (`backend/app/pillow_guard.py`, installed from
  `app/__init__`) makes PIL.ImageMath/PIL._imagingmath unimportable
  in every entry point, the Docker runtime deletes those modules
  from the venv, uploads accept JPEG/PNG/WEBP/BMP only (TIFF/GIF
  rejected by magic bytes before decode), and
  `backend/tests/test_pillow_security_guard.py` proves the boundary
  in subprocesses. A source pin to upstream fix f1d7ae17 was
  evaluated and rejected: building Pillow from source needs native
  jpeg headers (absent here, breaks Windows installs) and cannot
  join the hashed lockfiles; pip-audit would still flag the version.
  Gate 1 isolation proof: `scripts/security/verify_pillow_imagemath_absent.py`
  runs inside each final backend runtime image in CI (docker job,
  targets runtime and runtime-worker; migrate image has no Pillow)
  and fails if ImageMath is physically present/importable or if
  Pillow/Image/ImageOps are broken; negative controls in
  `backend/tests/test_pillow_checker_negative_controls.py`. This is
  application-level mitigation only; the CVE remains an outstanding
  dependency-level risk until a fixed Pillow release is adopted, at
  which point remove the runtime deletion/guard only after verifying
  the fixed release and re-running image/security tests.
  The advisory itself remains an unresolved dependency risk, time-
  bounded to the 13.1.0 release; exposure in the app is eliminated,
  the dependency is not claimed fixed. Upgrade procedure when 13.1.0 is
  published: bump the pin in `backend/requirements.txt`, regenerate
  both hash lockfiles, remove every `--ignore-vuln CVE-2026-137940`,
  run image tests and a clean pip-audit. Python >= 3.12 here, so
  Pillow 13.x dropping Python 3.10 is not a blocker. torch/torchvision `+cpu` builds are not published on
  PyPI, so pip-audit skips them; their hashes in the lock are the
  supply-chain control.
- Dependabot (`.github/dependabot.yml`) proposes weekly pip, npm,
  docker, and github-actions updates. Nothing auto-merges; CI
  (tests, pip-audit, npm audit, gitleaks) gates every proposal.
  Pin Actions by SHA and base images by digest in the deployment
  overlay (see CI_MANUAL_CHANGES.md).

## PyTorch extra index (D-05)

`requirements.txt` adds `download.pytorch.org/whl/cpu` as an extra
index so CPU-only torch wheels resolve and CUDA builds can never be
pulled silently. The residual risk (a same-named package on the
extra index competing with PyPI) is neutralized by
`--require-hashes`: every artifact, torch included, must match a
reviewed hash in the lock. Never install from the txt files
without hashes.

## Freshness and the artifact-compatibility constraint (D-04)

Two dependency classes move at different speeds:

1. **Free to upgrade** (no persisted-format coupling): web/worker/
   DB/security plumbing. Phase 9 upgraded uvicorn 0.30.6→0.40.0,
   SQLAlchemy 2.0.35→2.0.59, Alembic 1.13.2→1.16.5, Celery
   5.4.0→5.6.3, bcrypt 4.0.1→4.3.0, psycopg2-binary 2.9.9→2.9.13,
   with tests and a live uvicorn boot check. Dependabot keeps
   these current weekly.
2. **Artifact-coupled**: Python, scikit-learn, NumPy, SciPy, and
   joblib versions are recorded in every model manifest and must
   match exactly before `joblib.load` (mismatch = HTTP 409, by
   design: pickle compatibility across versions is not guaranteed
   and silent loading is a correctness/security risk). pandas is
   similarly coupled to cached dataset pickles, and Playwright to
   its bundled Chromium. Upgrading any of these is a **planned
   migration**, not a routine bump:
   - announce the window, export/retrain affected models (Registry
     shows dependency compatibility per version; ONNX export is the
     portable escape hatch for image models),
   - upgrade pins + regenerate locks + run the full suite,
   - accept that pre-upgrade artifacts return 409 with
     recorded/current versions until retrained.
   A compatibility *window* (instead of exact match) was considered
   and rejected for pickle loading: neither sklearn nor joblib
   guarantees cross-version unpickling, and a wrong-but-loadable
   model is worse than an explicit 409.

Current coupled pins: scikit-learn 1.5.1, NumPy 1.26.4, SciPy
1.14.0, joblib 1.4.2, pandas 2.2.2, Optuna 3.6.1, Playwright
1.66.1 (light-worker image ships the headless shell only; the API
image ships no Chromium; the Windows desktop renders through the
installed Edge via `channel="msedge"` and bundles no browser).
Playwright must never drop below 1.49: earlier releases pass
`--headless=old` to branded Chrome/Edge channels, and Edge 132+
removed old headless, so desktop PDF rendering cannot launch.
Schedule their joint upgrade as its own program with retraining
support, not as a Dependabot merge.

## Watch items (INF-20, reviewed 2026-12-29)

Direct dependencies kept deliberately, with the condition that would
remove each. None is removed today: grep proves each is still used.

- **`ucimlrepo==0.0.7`** — the UCI import path
  (`backend/app/core/uci_import.py` calls `fetch_ucirepo`). Old,
  small upstream; exact-pinned and hashed like everything else.
  Watch: if it stops working against the UCI API or gains an
  unpatched advisory, replace it with a direct bounded download of
  the UCI archive (the image-UCI path already fetches official ZIPs
  without it) rather than forking it.
- **`xlrd==2.0.1`** — legacy `.xls` (OLE) reading only, via
  `pandas.read_excel` in `backend/app/core/data_loader.py` and
  `portable_notebook.py`; `openpyxl` cannot read `.xls`. Removal is
  a product decision to drop `.xls` support (upload validation,
  format sniffing and docs change together), not a cleanup.
- **`six==1.17.0`** — `kaggle` imports `six` at runtime without
  declaring it (see the comment in `requirements.txt`). Remove the
  direct pin only after a kaggle release declares or drops it, and
  prove `import kaggle` in a venv built without six first.
- **Duplicate HTTP stacks** — `httpx` is the primary client (async
  and sync, with the bounded transports in
  `app/services/provider_runtime.py`). `requests` remains direct
  for the Kaggle connector (`app/core/connectors/kaggle.py`, whose
  SDK is requests-based) and `app/services/notification_service.py`;
  migrating the notification call to httpx is the bounded future
  step, after which requests is Kaggle-only. `urllib3` (via
  requests) and `aiohttp` (via litellm) are transitive only — never
  import them directly; new HTTP code uses httpx.
- **`pip-compile --allow-unsafe`** — both locks are generated with
  it, so `pip`/`setuptools` appear in the lockfiles instead of
  being silently excluded: `setuptools` is a real transitive
  dependency of torch in the runtime lock, and `pip` enters the dev
  lock via pip-api. The flag is what makes those pins hashed and
  auditable; do not drop it without proving torch imports and the
  dev tooling still resolve. The Dockerfiles hash-pin pip itself
  from the dev lock's pip entry (INF-17) — update
  `docker/backend.Dockerfile` and `docker/migrate.Dockerfile` in
  the same change that moves that entry.
- **apt packages in the Dockerfiles are unpinned** (INF-17):
  Debian removes superseded versions from the pool, so exact apt
  pins break rebuilds. Controls are the pinned base image,
  HTTPS-only sources and `--no-install-recommends`. If byte-level
  reproducibility is ever required, pin the apt sources to a
  `snapshot.debian.org` timestamp instead of pinning packages.
- **Compose/CI service image digests** (postgres/redis) are not
  covered by Dependabot's docker ecosystem, which watches
  Dockerfile `FROM` lines only (INF-21). Update the digests in
  `docker/docker-compose.yml`, `docker/docker-compose.e2e.yml` and
  `.github/workflows/ci.yml` together, manually, on the same
  weekly cadence as the Dependabot PRs.

### Pillow CVE-2026-137940 removal calendar (~2027-01-02)

Expected fix: Pillow 13.1.0 on its quarterly schedule around
2027-01-02 (see the advisory detail above). On/after that date, in
one change:

1. Confirm 13.1.0 (or later) is actually published on PyPI and
   contains the ImageMath fix; do not bump on the calendar alone.
2. Bump `pillow` in `backend/requirements.txt`; regenerate both
   locks (`pip-compile --allow-unsafe --generate-hashes` on
   Python 3.12) and run
   `python backend/scripts/check_requirements_lock_sync.py`.
3. Remove every `--ignore-vuln CVE-2026-137940`:
   `grep -RIn CVE-2026-137940 .github docker docs backend` and clear
   each hit (CI has two pip-audit lines since INF-18).
4. Only after the fixed version is in the locks, remove the
   runtime mitigation: `backend/app/pillow_guard.py` wiring, the
   ImageMath deletion + build-time proof in
   `docker/backend.Dockerfile`, and update
   `backend/tests/test_pillow_security_guard.py` /
   `test_pillow_checker_negative_controls.py` and
   `scripts/security/verify_pillow_imagemath_absent.py` (delete or
   repurpose; do not leave a checker asserting absence of a fixed
   module).
5. Run the image/upload test subset and a clean
   `pip-audit -r backend/requirements.lock.txt` +
   `pip-audit -r backend/requirements-dev.lock.txt` with no
   ignores; update this section to record the adopted version.
