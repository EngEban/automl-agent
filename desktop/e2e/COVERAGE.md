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
| 20 | Image ZIP: corrupt rejected (Batch 05b) | **Add image dataset**, runtime-generated ZIP with a non-PNG `.png` entry, submit | "Import failed … corrupted or not a valid" in dialog; nothing created |
| 21 | Image ZIP: preview + import | Generated fixture ZIP (2 classes × 12 unique 32×32 PNGs + 1 exact duplicate), **Preview layout**, submit | Preview "24 images · circles 12, squares 12" (after dedupe); created notice |
| 22 | Image details | Row **Details** | 24 images / 2 classes / class distribution / preview thumbnails / "Duplicates: 1" |
| 23 | Image training | MobileNetV3 Small, 1 epoch, 32px, batch 8, CPU, pretrained asserted OFF, **Start training** | Terminal completed bound to a **new run id** + ≥1 epoch recorded (`imageRunOutcome`) within 15 min |
| 24 | Image prediction | Playground **Image** mode, model version, fixture PNG, **Predict** | "1/1 succeeded", predicted circles/squares class + confidence |
| 25 | Image cancel | Second run (100 epochs), **Cancel run** | Terminal cancelled bound to its own new run id within 5 min |
| 26 | Provider profile vs local stub | **Add provider** → Ollama, model `qwen3:e2e-stub`, Base URL = in-process loopback stub, **Test connection**, activate | "Connection test passed" (chat/tool/JSON probes); profile Active for Pipeline |
| 27 | Pipeline Agent execution | **Start with Agent** on penguins | Terminal success bound to new run id; stub saw inspect → rerun_pipeline → final |
| 28 | Pipeline Agent failure | Stub switched to HTTP 500, **Start with Agent** again | New run terminally Failed with understandable provider error |
| 29 | Restart persistence | Delete WebDriver session (closes app), fresh session, same install/data | No name prompt; image dataset, image model (Playground), provider profile all still present |

Batch 05b added-CI-time estimate: image import/preview/details
~1 min, 1-epoch 32px training ~1–3 min, prediction <1 min,
cancel <2 min, provider setup/probes <1 min, Agent rerun
pipeline ~2–6 min (same penguins workload class as Standard),
failure run <1 min, restart ~1–2 min. Total ≈ **+8–15 min**
on the Windows job; evidence JSON records the measured image
training and Agent seconds per run.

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
| Agent run with a real cloud provider | Needs a real provider API key; secrets never enter CI | Local Ollama-profile stub execution (steps 26–28); agent backend tests |
| Image training at production scale | Large datasets/epochs/pretrained downloads are long and network-dependent on shared runners | Tiny-fixture journey (steps 20–25); image parity/backend tests |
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
| D Image classification | Full journey (Batch 05b, steps 20–25, 29): corrupt ZIP rejected, preview counts, duplicate counted, details/distribution/previews, 1-epoch CPU training (pretrained OFF asserted) bound to new run id + recorded epochs, prediction with class+confidence, cancel bound to new run id, restart persistence. Fixture generated at runtime (`image-fixture.mjs`, no committed binaries), oracle unit-tested (`windows-e2e-image-agent.test.mjs`) | ZIP ingestion, corrupt/duplicate, distribution, CPU training, cancel, prediction, persistence (image phase suites: `test_image_dataset_phase2.py`, `test_image_training_phase4.py`, `test_image_e2e_phase12.py`, parity suites); preview object-URL lifecycle (`image-preview-urls.test.mjs`, Batch 05 fix) | Production-scale training, pretrained-weight download path, batch prediction, Grad-CAM/ONNX/adaptive search in installed UI |
| E Clustering/Anomaly/DimRed | All three modes, each bound to a new run id + terminal success + finished time (Batch 05; old-run text cannot pass, `windows-e2e-run-outcome.test.mjs`) | Failure/cancel/timeout paths (`test_clustering_core.py`, `test_anomaly_detection.py`, dimred suites) | Artifact content asserted in UI (only run binding + terminal state) |
| F Playground | Single prediction hard-required: model select → Predict one record → Predicted species; missing button/model/result = FAIL (Batch 05) | Comparison/batch/invalid/incompatible/history (`test_model_playground.py`, `test_batch_csv_prediction.py`, `test_prediction_history.py`, playground state tests) | Comparison, batch, invalid-file, history, download in installed UI |
| G Reports | PDF download: new file, `%PDF-`, stable size, no partial sibling, bound to Standard run id in evidence (Batch 05) | HTML+PDF generation, contract (`test_report_generator.py`, `test_report_api_contract.py`, `test_standard_report_service.py`) | HTML download, cancel export, Edge-failure path in installed UI |
| H Notebook export | — | Colab/Kaggle/download content, no secrets/local paths (`test_portable_notebook_export.py`, `test_notebook_handoff.py`, `notebook-export.test.mjs`) | Desktop notebook behaviour in installed UI |
| I Pipeline Agent | Execution in installed UI (Batch 05b, steps 26–29): real Ollama local-provider profile created/tested/activated in UI against an in-process loopback OpenAI-compatible stub (`provider-stub.mjs`; shipped loopback path, no app change/backdoor/key), Agent run inspect→rerun_pipeline→final bound to new run id, forced-500 failure run terminally Failed with provider error, profile persists across restart; Standard/manual proven provider-independent (step 6) | Mock-provider create/execute/failure/timeout/retry/invalid/cancel (`test_pipeline_agent_task12.py`, `test_provider_runtime.py`, `test_e2e_agent.py`); stub decision logic unit-tested (`windows-e2e-image-agent.test.mjs`) | Real cloud provider, chat/planning surfaces, agent cancel/timeout in installed UI |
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

Batch 05b: the two biggest Batch 05 gaps closed in the installed
UI (pending the next Windows CI run for on-runner proof; fixture
and stub were verified locally against the real backend preview/
validation/runtime code, and their pure logic is unit-tested).
Image journey uses a runtime-generated fixture — no committed
binaries. Agent execution uses the shipped Ollama loopback
provider path pointed at an in-process stub — no app code change,
no test backdoor, no key; loopback providers remain refused in
remote/hosted posture by the existing endpoint security.

## Batch 06 (UI/UX & Windows desktop behaviour)

Navigation honesty: `gotoRoute` clicks a real visible element or
fails — direct navigation (`location.assign`) is never a
substitute for a missing nav item, and a source-contract test
(`frontend/tests/desktop-ui-ux.test.mjs`) guards that. Sidebar
routes are clicked in the sidebar by exact href (the old
contains-match could click Datasets when asked for Overview) with
pathname + `aria-current="page"` asserted; the sidebar inventory
is asserted to be exactly the eight desktop items. Reports is
clicked from the run monitor, legal/support/landing through the
user menu, legal nav, brand/Home link, and landing CTA — the
paths a user actually has. Back/forward walk the SPA history,
and a real WebDriver refresh of a deep route
(`/workspace/runs`) must restore the screen with the desktop
session intact (initialization script re-injects sidecar port +
launch secret; no name prompt, no blank page).

Defects fixed: (1) sidebar nav could not shrink/scroll in a short
window (missing flex/min-height: 0), clipping the last items
behind `overflow: hidden`; (2) at the 900x600 minimum window the
web mobile breakpoint (max-width: 900px) hid the sidebar in an
off-canvas drawer — desktop now keeps it in flow down to 700px
CSS width; (3) agent conversation card's 620px floor exceeded a
600px window; (4) page-heading actions could clip instead of
wrap. Playground predict strictness (tabular + image) verified
still hard-fail.

Display tour (after the feature tour, real content present):
every main screen at 900x600 (screenshot `min-*.png`, scroll +
clipping audit, image-dialog modal scroll), 1280x720
(overview/agent), attempted 1920x1080 (recorded clamped/
unverified if the runner display is smaller), maximize/restore,
minimize/restore (recorded unverified if the driver cannot),
and CSS-zoom 125%/150% at 1280x720 as DPI *equivalence* only.
Scroll audit per screen: page bottom reachable, sidebar last
item reachable, nested scroll regions actually scroll, no
visible interactive element clipped outside the viewport
(horizontal-scroll-container contents exempt). Screenshots per
main screen at minimum and default sizes are in the diagnostics
artifact for design review; backdrop blur remains fully off on
desktop (including CSS-module surfaces), robot square/video
checks remain in `designAudit`.

Windows integration decisions: desktop + Start Menu shortcuts
(Batch 05), external links allowlisted to Kaggle/Colab/mailto
and handed to the OS browser (Rust unit tests; not clicked in
E2E, which would open a real browser on the runner), WebView2
runtime version recorded by the wrapper, single-instance proven
in `windows-runtime-smoke.ps1` (second launch exits, backend
process set unchanged). File associations: **not supported by
decision** — the app has no document type of its own (datasets
are imported, not opened), so no association is registered.
Notifications: **not supported** — no notification plugin is
bundled; run completion is surfaced in-app. Real Windows DPI
scaling (100/125/150%) is **unverified** on CI; only the zoom
equivalence above is proven. On-runner proof of this batch is
pending the next Windows CI run.

## Batch 07 (Frontend Runtime & API Lifecycle)

Audit of `lib/runtime.ts`, `lib/api/client.ts`, `app-shell.tsx`,
the auth provider, and every feature API client. Confirmed clean:
no hardcoded API origins in feature code (all requests resolve
through `getApiBaseUrl()`/`desktopApiBaseUrl()` per request,
desktop fails closed without a loopback injection), refresh is
single-flight with same-subject/same-session retry guards, desktop
session expiry re-mints transparently via ProtectedRoute (web goes
to login), run-event cursor/gap recovery and identity-keyed state
are intact, and 401/403/404/422/429/5xx/invalid-JSON/empty-body all
surface as safe user-understandable errors (no silent success).

Defects fixed (unit + source-contract tests in
`frontend/tests/desktop-api-lifecycle.test.mjs`): (1) CSRF
stale-token shadowing — the in-memory token was preferred over the
readable cookie, so a cross-tab session rotation permanently
403'd renewal/mutations in the other tab until reload; cookie now
wins, in-memory is the desktop-only fallback, and invalidation
clears the copy. (2) Session restore was not single-flight —
overlapping triggers minted duplicate desktop sessions and could
park the UI on a spurious unverified screen; concurrent callers
now share one attempt. (3) Long-running polls (image training,
import jobs, report progress, benchmark) gave up after ~3 minutes
of errors, freezing live work through a slow sidecar restart;
budgets raised (≈7–15 min at capped backoff) with honest give-up
messages, and the versions/imports poll now aborts on
unmount/token switch. (4) Worker-health banner kept a stale
notice through a backend outage/restart and could overlap probes;
failed probes now clear it and probes are single-flight. (5) Run
event stream reset its reconnect budget on the first frame, so a
flapping backend reconnected forever at minimum delay; only a
sustained (≥30s) connection resets the budget. (6) Desktop
network/timeout errors blamed the user's internet connection;
they now name the local backend/restart honestly (web copy
unchanged).

Backend-restart-mid-session recovery itself (busy-port reinjection
+ reload, same-port supervisor restart) is shell/smoke territory:
proven by `windows-runtime-smoke.ps1` and the Rust supervisor
tests, not by a new UI E2E step — killing the sidecar mid-journey
from WebDriver would hang the session on the shell banner. The
frontend half (poll survival, banner accuracy, honest errors,
session re-mint) is unit-proven above. On-runner proof pending
the next Windows CI run.
