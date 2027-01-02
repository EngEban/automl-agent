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
