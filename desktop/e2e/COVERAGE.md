# Windows desktop UI E2E — coverage matrix

`windows-ui-e2e.ps1` installs the packaged NSIS build on the
Windows CI runner and `windows-ui-e2e.mjs` drives the real
installed window through tauri-driver (WebDriver → msedgedriver →
WebView2). Nothing here calls the backend API directly: every
action is a click, keystroke, or file selection in the webview,
so origin/CORS/preflight, cookie, routing, and rendering
regressions fail this gate. It runs before the API-level
`windows-runtime-smoke.ps1` lifecycle proof and leaves the runner
clean for it.

## Journey (in order)

| # | Feature | UI action | Assertion |
|---|---------|-----------|-----------|
| 1 | Cold launch of installed app | Start `Melyron.exe` via WebDriver session | Shell renders (name prompt or dashboard) within 300s |
| 2 | First-run name-only entry | Type display name, click **Start** | Dashboard reachable; no email/password asked |
| 3 | Dataset import dialog | **Import dataset** → **Continue to file upload** | Upload dialog renders |
| 4 | Tabular CSV upload | Real file input (`penguins.csv`, 120 rows), target `species`, **Create dataset session** | "Dataset session created"; the unconfirmed-upload/CORS error fails the gate |
| 5 | Agent Workspace / Analysis Studio | Nav link, session + target selection | **Train without an AI key** enabled |
| 6 | Standard AutoML training | Click **Train without an AI key** | Terminal success with metrics within 15 min; partial/failed fails |
| 7 | Reports list + PDF download | Nav **Reports**, click **Download** | New `.pdf` in Downloads, non-empty, `%PDF-` signature |
| 8 | Datasets page | Nav | Uploaded `penguins` session listed |
| 9 | Runs page | Nav | Standard AutoML run listed with success state |
| 10 | Results & reports page | Nav | Metrics/results render, no error state |
| 11 | Models page | Nav | Trained model listed |
| 12 | Playground | Nav, **Predict** when offered | Prediction result renders |
| 13 | AI Providers settings | Nav | Provider form renders (no real key in CI) |
| 14 | Desktop rule: account hidden | DOM check | No Account & Security link on desktop |
| 15 | Overview with real content | Nav | Dataset/run visible after the journey |
| 16 | Privacy / Terms / Support | Navigate | Each page renders, no error state |
| 17 | Clustering mode | Switch task, **Start Clustering** | Terminal success within 15 min |
| 18 | Anomaly detection mode | Switch task, **Start Anomaly Detection** | Terminal success within 15 min |
| 19 | Dimensionality reduction mode | Switch task, **Start Dimensionality Reduction** | Terminal success within 15 min |

Screenshots of every stage (and the failure state) plus
`windows-ui-e2e-evidence.json` are uploaded with the existing
Windows diagnostics artifact.

## Design & performance audit (every screen)

Each visited screen also runs `designAudit`, recorded per screen
in the evidence JSON:

- **Horizontal overflow** — hard failure when
  `scrollWidth > innerWidth` (the sideways-scroll bug class).
- **Landing no-scroll** — hard failure when the landing page
  scrolls at the default window size (one-screen rule).
- **Robot** — when rendered: visible, square (not squashed),
  video actually playing (not frozen); blend mode, border,
  background, and dropped-frame count recorded to catch the
  "robot in a transparent box" and stutter regressions.
- **Frame rate** — sampled over 1.5s per screen; hard failure
  below 8 fps, otherwise recorded for lag diagnosis.
- **Long tasks** — `PerformanceObserver` main-thread stalls
  (>50ms) collected across the whole journey; this is the lag a
  user feels regardless of RAM size.
- **Heap / DOM size** — recorded per screen when available.

## Explicit exclusions (not silently skipped)

| Feature | Why not in this gate | Covered elsewhere |
|---------|----------------------|-------------------|
| Import from URL / UCI / Kaggle | Needs external network and third-party availability; would make the desktop gate flaky for reasons unrelated to the app | Backend import tests in CI |
| Agent run with AI provider | Needs a real provider API key; secrets never enter CI | Provider settings page render (step 13); agent backend tests |
| Image classification training | CPU training of the image pipeline is long and timing-sensitive on shared runners; upload dialog path is shared with tabular | Image parity/backend tests; API runtime smoke proves workers |
| Login / register / account & security | Intentionally absent on desktop (name-only local entry) | Step 14 asserts the account link stays hidden; web auth covered by frontend/backend tests |
| Google sign-in | Web-only by product decision | Web auth tests |
| Batch CSV prediction, notebook export, model bundle download | Secondary downloads on top of the proven report download path | Backend/results tests; report PDF download proven in step 7 |
| Upgrade reinstall, uninstall, restart persistence, orphan cleanup | Lifecycle, not UI journey | `windows-runtime-smoke.ps1` (runs right after this gate) |
| Linux desktop | Postponed until Windows is proven (existing decision) | — |
| Close-during-training warning dialog | Native OS dialog: WebDriver drives the webview only and cannot click it; a scripted window close mid-run would hang the session on the prompt | Rust unit tests for the close decision/message; backend active-work tests; graceful no-work close in `windows-runtime-smoke.ps1`. The dialog interaction itself is **unverified** on Windows |

## Failure evidence

On failure the script throws with the visible page text, emits a
`::error::` annotation, and saves `failure.png`; the wrapper
copies `shell.log`/`supervisor.log` into diagnostics before
cleaning the disposable CI data directory.

## Batch 05 product coverage matrix (A–J)

Levels: **UI** = proven in the installed-window journey above;
**API/unit** = proven by backend/frontend tests (file named);
**unverified** = no honest proof yet — not a pass. Standard
AutoML success alone does not close this batch.

| Area | UI | API/unit | Unverified |
|------|----|----------|------------|
| A First launch | Cold launch, name-only entry, dashboard (steps 1–2); desktop + Start Menu shortcuts exist and target the installed exe (ps1, Batch 05) | Desktop-session tests (`test_desktop_session.py`) | Launching *via* the shortcut (tauri-driver needs the exe path) |
| B Dataset import | Small CSV upload via dialog, target set, session created (step 4); reopen listed (step 8) | Empty/header-only, encodings, duplicates/missing (`test_data_loader.py`, `test_session_uploads.py`, `test_dataset_versioning_phase1.py`, `test_dataset_lifecycle.py`); URL-import failure (`test_url_import_preview.py`, `test_import_hardening_regression.py`) | Large CSV, corrupt file, cancel-upload, delete-protection in installed UI |
| C Tabular | Classification Standard AutoML bound to new run id (Batch 05), models/results/runs pages, PDF report | Regression/Optuna/leakage/feature-selection/evaluation/registry/export (`test_standard_automl.py`, `test_tabular_workflow.py`, feature-selection suites, `test_model_registry.py`) | Regression, comparison, batch prediction, model export in installed UI |
| D Image classification | — | ZIP ingestion, corrupt/duplicate, distribution, CPU training, cancel, prediction, persistence (image phase suites: `test_image_dataset_phase2.py`, `test_image_training_phase4.py`, `test_image_e2e_phase12.py`, parity suites); preview object-URL lifecycle (`image-preview-urls.test.mjs`, Batch 05 fix) | Entire image journey in installed UI (upload→train→predict); no auto pretrained download is unit-level only |
| E Clustering/Anomaly/DimRed | All three modes, each bound to a new run id + terminal success + finished time (Batch 05; old-run text cannot pass, `windows-e2e-run-outcome.test.mjs`) | Failure/cancel/timeout paths (`test_clustering_core.py`, `test_anomaly_detection.py`, dimred suites) | Artifact content asserted in UI (only run binding + terminal state) |
| F Playground | Single prediction hard-required: model select → Predict one record → Predicted species; missing button/model/result = FAIL (Batch 05) | Comparison/batch/invalid/incompatible/history (`test_model_playground.py`, `test_batch_csv_prediction.py`, `test_prediction_history.py`, playground state tests) | Comparison, batch, invalid-file, history, download in installed UI |
| G Reports | PDF download: new file, `%PDF-`, stable size, no partial sibling, bound to Standard run id in evidence (Batch 05) | HTML+PDF generation, contract (`test_report_generator.py`, `test_report_api_contract.py`, `test_standard_report_service.py`) | HTML download, cancel export, Edge-failure path in installed UI |
| H Notebook export | — | Colab/Kaggle/download content, no secrets/local paths (`test_portable_notebook_export.py`, `test_notebook_handoff.py`, `notebook-export.test.mjs`) | Desktop notebook behaviour in installed UI |
| I Pipeline Agent | Provider settings render, no key (step 13); Standard/manual proven provider-independent (step 6) | Mock-provider create/execute/failure/timeout/retry/invalid/cancel (`test_pipeline_agent_task12.py`, `test_provider_runtime.py`, `test_e2e_agent.py`) | Agent execution in installed UI (needs mock provider wired into packaged profile) |
| J Model bundle | — | Export/manifest/integrity/corrupt-incompatible rejection (`test_artifact_manifest.py`, `test_model_registry.py`, `test_dependency_compatibility.py`) | Bundle download/reload in installed UI |

Batch 05 defects fixed: (1) E2E false-pass oracles — Standard
AutoML and extra modes accepted generic/old-run completed text;
now bound to a new run id (`run-outcome.mjs`). (2) Playground
missing predict action logged and passed; now hard FAIL with a
real single prediction. (3) PDF proof accepted any non-empty
`.pdf`; now signature + stable size + no partial file.
(4) Image preview object-URL leak on unmount/session switch
(in-flight downloads created URLs after cleanup, never revoked,
fetch never aborted); fixed via `preview-urls.ts` with lifecycle
tests. (5) Shortcut existence/target was only asserted at
uninstall in the smoke; now asserted at install in the UI E2E.
