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
1.47.0 (worker image only; the API image ships no Chromium).
Schedule their joint upgrade as its own program with retraining
support, not as a Dependabot merge.
