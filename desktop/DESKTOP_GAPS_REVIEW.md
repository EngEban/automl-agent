# Desktop comprehensive review — gaps (2027-01-02, PR #67)

Fixed in this batch: static neural background on desktop (WebView2
recompositing lag), robot video pauses offscreen/hidden, health probe
1Hz -> 5s when stable, uvicorn access-log off + proxy headers off,
BLAS thread budget leaving cores for UI, env denylist (WEBVIEW2_*,
JWT_*, LD_PRELOAD/DYLD, TLS bundle overrides), E2E targetless-mode
false-pass (must observe active phase of the new run), ETA timer
stops for terminal runs.

Fixed in Batch 01 (feature/windows-full-hardening): per-launch
secret for desktop-session (other local users can no longer forge
loopback headers into a session) + signed /health identity
(instance id + HMAC nonce proof verified by the shell).

Fixed in Batch 02 (feature/windows-full-hardening): worker
gave_up / repeated-restart state surfaced in the UI (sanitized
workers summary in desktop /health + app-shell banner; liveness
status unchanged) and hung sidecar replaced (healthy-then-60s-
unhealthy generation fenced, tree killed, capped restart path;
startup/migrations never killed).

Fixed in Batch 03 (feature/windows-full-hardening): shutdown
policy (close warns over active runs/imports/benchmarks via
signed-health active-work counts + native dialog, immediate close
otherwise, graceful signed shutdown request with bounded wait
then force-kill; hung recovery stays force-only), benchmark
recovery sweeper (lost broker message no longer waits forever for
an idempotent replay), import execution heartbeat + reclaim
(dead-worker running import restarts within minutes, attempt
capped, instead of sitting non-terminal until the Celery hard
limit). Close-during-training dialog interaction unverified on
Windows (native dialog, WebDriver cannot click it); graceful
no-work close added to the runtime smoke.

Fixed in Batch 04 (feature/windows-full-hardening): NSIS
fail-open installer (kill-by-name with ignored failures, fixed
wait, deletion under a possibly-live backend) replaced by a
fail-closed embedded guard: downgrade refusal before anything is
closed (plus allowDowngrades=false and the backend schema-too-new
startup refusal), path-scoped backend stop with verified exit,
payload lock proof before any deletion, abort with clear error
and non-zero exit on any failure, post-install payload/version
verification, post-uninstall payload-gone verification, explicit
data policy (silent uninstall keeps data; only the GUI
delete-app-data checkbox removes it). Smoke extended: upgrade
while running, same-name other-directory process survival,
downgrade + locked-payload refusals, repeated install, full
uninstall assertions (payload/shortcuts/registry, no
service/task, data preserved). Still unproven: true two-version
N→N+1 upgrade with schema migration (smoke accepts
-PreviousInstallerPath; CI builds one version, default proof is
simulated payload change), GUI delete-app-data checkbox path,
version still pinned 0.1.0 (release decision, Batch 09 area).

Remaining, prioritized:
2. E2E workflow not yet in CI (pending desktop.yml upload); image
   classification + agent/provider stub + export families unproven
   in installed UI. HIGH.
3. AppShell remount per navigation; no nav pending feedback. MEDIUM.
4. Bundle pruning (auth/account/design-preview/Arabic on English-only
   desktop), globals.css split, font weights. MEDIUM.
6. Permanent vs transient sidecar exit codes. MEDIUM.
   (Worker gave_up UI + hung sidecar replacement: Batch 02.)
7. No backup/restore/export-all UI on desktop; no updater/signing
   (release blocker, accepted while unannounced). MEDIUM.
8. Window/sidebar state not persisted; min-window layout cliff;
   agent page short-window fit; splash progress. LOW.

Fixed in Batch 05 (feature/windows-full-hardening): E2E
false-pass oracles (Standard AutoML + clustering/anomaly/dimred
accepted generic or previous-run "Completed" text) replaced by
new-run-id binding from the run-monitor DOM (`run-outcome.mjs`,
unit-tested incl. old-run, in-progress, partial/failed/cancelled
cases); Playground missing predict action no longer passes —
single prediction is hard-required; PDF download proof now
requires signature + stable size + no partial sibling; desktop
+ Start Menu shortcut existence/target asserted at install;
image preview object-URL leak fixed (abort on unmount, no URL
created after dispose, revoke exactly once, lifecycle tests).
Still unproven in the installed UI (see e2e/COVERAGE.md A–J
matrix): image classification journey, agent execution with a
mock provider, notebook/bundle downloads, regression/comparison/
batch prediction, HTML report, large/corrupt/cancel dataset
paths, launch via shortcut. Standard AutoML success alone does
not close product E2E coverage.

Fixed in Batch 05b (feature/windows-full-hardening): the two
biggest Batch 05 installed-UI gaps. (D) Image classification
journey in the installed window: runtime-generated tiny fixture
(2 classes x 12 unique 32x32 PNGs + 1 duplicate, no committed
binaries), corrupt ZIP rejected with explicit error, preview
counts after dedupe, details/distribution/previews/duplicate
count, smallest CPU training (MobileNetV3 Small, 1 epoch, 32px,
pretrained OFF asserted) bound to a new run id with recorded
epochs, prediction with class + confidence, second run cancelled
through the UI bound to its own run id. (I) Pipeline Agent
execution: real Ollama local-provider profile created, tested
(chat/tool/JSON probes) and activated in the UI against an
in-process loopback OpenAI-compatible stub — the shipped
local-provider path, no app change, no backdoor, no key — then
inspect -> rerun_pipeline -> final bound to a new run id, plus a
forced-HTTP-500 failure run that must terminally fail with a
provider error. Restart persistence (dataset, image model,
provider profile, no name prompt) proven by recreating the
WebDriver session against the same install/data. Estimated added
Windows CI time +8-15 min; evidence JSON records measured image
training and Agent seconds. On-runner proof pending the next
Windows CI run (workflow upload still outstanding, item 2);
fixture/stub verified locally against real backend preview,
provider validation, and provider runtime code, with unit tests
for fixture, stub decisions, and the image run oracle. Still
unproven in installed UI: production-scale/pretrained image
training, batch image prediction, Grad-CAM/ONNX/adaptive search,
real cloud provider, agent chat/planning/cancel, notebook/bundle
downloads, launch via shortcut.

Fixed in Batch 06 (feature/windows-full-hardening): navigation
honesty in the installed E2E (gotoRoute clicks real sidebar/nav
elements by exact href with pathname + aria-current asserted;
missing nav element = FAIL; no location.assign fallback anywhere,
guarded by a source-contract test; Reports via run-monitor link,
legal/landing via user menu/legal nav/brand/CTA; back/forward +
deep-route refresh with desktop session intact). Scroll/layout
traps root-fixed: sidebar nav flex/min-height:0 (could not
shrink or scroll in short windows, last items clipped), desktop
sidebar kept in flow at the 900x600 minimum window (web mobile
breakpoint hid it in a drawer at exactly min_inner_size), agent
conversation 620px floor vs 600px window, page-heading actions
wrap instead of clip. Display tour in E2E: all main screens at
900x600 + 1280x720 + attempted 1920x1080 (clamped recorded
unverified), maximize/restore/minimize, modal scroll at minimum
size, per-screen scroll/clipping audits and min+default
screenshots, CSS-zoom 125/150% DPI equivalence (real DPI
unverified on CI). Single-instance second-launch proof added to
the runtime smoke. Decisions documented in e2e/COVERAGE.md: no
file associations (no own document type), no notifications
plugin, external links allowlist unchanged (OS browser, Rust
unit tests). On-runner proof pending next Windows CI run.

Fixed in Batch 07 (feature/windows-full-hardening): frontend
runtime/API lifecycle audit. CSRF cookie-first resolution (stale
in-memory token no longer shadows a cross-tab-rotated cookie and
permanently 403s renewal; in-memory remains the desktop fallback,
cleared on invalidation), single-flight session restore (no
duplicate desktop-session mints or spurious unverified screen
from overlapping triggers), long-running poll budgets raised to
outlast a sidecar restart with honest give-up messages (image
training, import jobs, report progress, benchmark; versions poll
now aborts on unmount/token switch), worker-health banner clears
on failed probe and never overlaps, run-stream reconnect budget
resets only after a sustained connection (no flapping-backend
retry storm), desktop network/timeout copy names the local
backend instead of the user's connection. No hardcoded API
origins in feature code; desktop expiry re-mints, web goes to
login. Tests: frontend/tests/desktop-api-lifecycle.test.mjs.
Backend-restart recovery remains shell/smoke-proven; on-runner
proof pending next Windows CI run.
