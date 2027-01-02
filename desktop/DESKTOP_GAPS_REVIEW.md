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

Remaining, prioritized:
2. E2E workflow not yet in CI (pending desktop.yml upload); image
   classification + agent/provider stub + export families unproven
   in installed UI. HIGH.
3. AppShell remount per navigation; no nav pending feedback. MEDIUM.
4. Bundle pruning (auth/account/design-preview/Arabic on English-only
   desktop), globals.css split, font weights. MEDIUM.
5. NSIS kill-by-name + ignored failures; no data-deletion option on
   uninstall; no downgrade guard; version pinned 0.1.0. MEDIUM.
6. Permanent vs transient sidecar exit codes. MEDIUM.
   (Worker gave_up UI + hung sidecar replacement: Batch 02.)
7. No backup/restore/export-all UI on desktop; no updater/signing
   (release blocker, accepted while unannounced). MEDIUM.
8. Window/sidebar state not persisted; min-window layout cliff;
   agent page short-window fit; splash progress. LOW.
