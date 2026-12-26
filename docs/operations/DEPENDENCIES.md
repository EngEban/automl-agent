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
  re-audit. torch/torchvision `+cpu` builds are not published on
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
