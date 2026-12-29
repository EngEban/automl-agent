# Melyron

> **From Data to Intelligence**

Melyron is an **AutoML platform for tabular data and image classification.** Import a table or an image ZIP, train with Standard AutoML — no AI key needed — or use the optional Pipeline Agent with your own provider, then compare models, read reports, and predict. The interface supports English and Arabic (RTL) on core screens.

## Capabilities

Dimensionality reduction is available through Analysis Studio and the Pipeline Agent. Its fitted artifacts appear in Registry and Run History with links to Results, Visualization Lab, and supported Playground operations.

- Import tabular datasets from uploads, URLs, Kaggle, and the UCI repository; preview and manage saved datasets. One-click sample table and sample image set for a first model in minutes.
- Image classification as a first-class modality: ZIP/URL/Kaggle/UCI/sample import, profiling and integrity checks, training (ResNet18, MobileNetV3, EfficientNet-B0), comparison, Grad-CAM/error analysis, ONNX export, and prediction — the same lifecycle as tabular.
- Run provider-free Standard AutoML for classification and regression, plus explicit targetless clustering and anomaly detection through the backend and Pipeline Agent.
- Optionally ask an AI planning assistant to suggest Standard AutoML settings. Review and approve the suggestion before execution.
- Use the Pipeline Agent in Simple or Advanced mode to orchestrate bounded analysis and training tools.
- Track runs, progress events, cancellation, and run history.
- Browse the Model Registry, compare compatible model versions, make single-record or batch CSV predictions, and review prediction history.
- Explore results in the Advanced Visualization Lab, including distributions, relationships, missingness, and holdout evaluation charts.
- Manage accounts, sign-in sessions, and per-user AI provider profiles.

## Architecture

The web client is a Next.js App Router application. FastAPI serves authenticated APIs; PostgreSQL stores account, dataset-session, run, model, and history records; Redis backs Celery task dispatch, task results, and worker leases. Celery workers run Agent, Standard AutoML, explicit targetless clustering and anomaly detection, and retained legacy analysis tasks. The Pipeline Agent and Standard AutoML share the deterministic Core Execution Service for supervised training and model persistence; targetless tasks reuse the feature-only execution service.

See [Architecture](docs/ARCHITECTURE.md) for the execution flows, data model, and migration history. The endpoint contracts are in the [API reference](docs/API.md).

## Technology

- Frontend: Next.js, React, TypeScript, Tailwind CSS.
- Backend: FastAPI, Pydantic, SQLAlchemy, and Alembic.
- Runtime: PostgreSQL, Redis, and Celery.
- AI orchestration: LiteLLM with user-managed provider profiles for Pipeline Agent turns and optional planning.
- Tabular ML: pandas, NumPy, SciPy, scikit-learn, and Optuna.
- Reports and artifacts: standard report generation, Jinja2, local storage, and generated model/notebook artifacts.

## Screenshots

The landing page ships with product illustrations. Real screenshots of the
current Carbon & Citrus interface still need to be captured from a running
deployment before public publication; do not substitute the illustrations
for screenshots in launch material.

## Get started

Read [Local setup](docs/SETUP.md) for requirements, environment configuration, database migrations, API and worker startup, frontend development, tests, and Docker Compose workflows.

The frontend has its own [development guide](frontend/README.md). For Pipeline Agent behavior, see [Agent documentation](docs/AGENT.md).

## API and contributor documentation

- [API reference](docs/API.md) — routes, authentication, inputs, outputs, and errors.
- [Architecture](docs/ARCHITECTURE.md) — runtime components, execution flows, persistence, and migrations.
- [Pipeline Agent](docs/AGENT.md) — modes, tools, provider boundary, and safety checks.
- [Setup](docs/SETUP.md) — environment, commands, migrations, and local checks.
- [Contributing](docs/CONTRIBUTING.md) — development and review expectations.
- [Documentation index](docs/README.md) — current vs historical documents.
- [Scaling](docs/operations/SCALING.md) and [Dependencies](docs/operations/DEPENDENCIES.md) — queues/workers/pool sizing and lockfile/upgrade policy.
- [Security policy](SECURITY.md) — private vulnerability reporting and responsible disclosure.

## Testing

Backend tests use pytest. Frontend tests use Node.js's built-in test runner via `npm test`.

~~~powershell
# From backend/
python -m pytest -q

# From frontend/
npm test
npm run lint
npm run typecheck
~~~

See [Setup](docs/SETUP.md) for the complete commands and working directories.

## Quality and security posture

- Dependencies install only from hash-pinned lockfiles
  (`--require-hashes`, pip itself included); CI runs the backend
  suite with a coverage floor, frontend tests/lint/typecheck/build,
  Docker image builds with a compose boot smoke, Playwright E2E,
  gitleaks, `pip-audit` on both lockfiles, and `npm audit`.
  Dependabot proposes weekly updates; nothing auto-merges.
- Compose services run non-root with read-only filesystems,
  dropped capabilities, and loopback-only published ports; public
  exposure goes through a TLS reverse proxy you operate.
  Registration is gated (`open`/`invite`/`closed`, per-code invite
  quota) and scheduled backups are encrypted (format v2) with the
  passphrase held only in the environment.
- Model comparisons include a dummy baseline (majority class /
  mean) and probability calibration metrics, so a candidate has to
  beat the trivial reference visibly, not just rank first.
- Known outstanding item: Pillow CVE-2026-137940 has no fixed
  release yet; the vulnerable `ImageMath` module is removed from
  runtime images and blocked at import until the fixed release is
  adopted (procedure and calendar in
  [Dependencies](docs/operations/DEPENDENCIES.md)).

## Project scope and status

This repository implements supervised tabular classification and regression, five targetless clustering estimators, and four targetless anomaly detectors: Isolation Forest, Local Outlier Factor, One-Class SVM, and Elliptic Envelope. Anomaly detection uses the targetless worker, versioned manifest schema 2 inside format-1 artifacts, bounded fitted-row results, and manifest-verified new-row scoring where the selected mode allows it. LOF novelty mode scores unseen rows only. The Pipeline Agent exposes explicit anomaly detection through the same targetless execution service. Analysis Studio, dedicated Results and Visualization views, generated reports and reproduction notebooks, Registry metadata, and Playground scoring are integrated. Targetless artifacts remain separate from supervised ModelVersions. Standard AutoML, image training, and direct targetless runs do not require an AI provider; Agent orchestration remains provider-backed. Image classification is fully integrated (import, training, evaluation, explainability, export, prediction); image regression and Vision Transformers are explicitly outside V1. Registration is gated for the private Beta (`REGISTRATION_MODE=open|invite|closed`) with Beta terms/privacy consent, and a Desktop edition is studied but deliberately sequenced after the web Beta (see `docs/hardening/DESKTOP_APP_STUDY_AR.md`).
