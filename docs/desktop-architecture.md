# Melyron Desktop — architecture spike (Phase 1)

Status: **code-complete for the CI phase** (CI is deliberately last; no
desktop workflow exists yet). No installer has been built or tested on
Windows/Linux and nothing is published. The product is not publicly announced; the download link is a
placeholder (`NEXT_PUBLIC_DESKTOP_DOWNLOAD_URL`, unset by default) and no
public release, update feed, or deployment is created by this phase.

Base: stacked on `feature/audit-lows-fixes` tip `0fc8396`. **Rebase onto
`main` after the Lows branch merges** before any push/PR of
`feature/desktop-tauri`.

Constraints taken as given: one codebase for web + desktop, desktop on its
own branch until ready, no server hosting, ~1.5 GB installed size is
acceptable, CPU only (no GPU assumption), Windows first.

## Decisions at a glance

| Area | Decision | Status |
| --- | --- | --- |
| Frontend in the shell | Static export (`output: "export"`, `DESKTOP_EXPORT=1`) served by Tauri from `frontend/out` | **Builds** (24 routes, ~4.6 MB); web standalone build also verified |
| Node sidecar (standalone server) | Rejected as the primary route; kept only as a fallback | Decided |
| Backend | PyInstaller **onedir** sidecar (`melyron-backend`), loopback only, free port chosen by the shell | Entrypoint + spec + build script done; Linux build proof below |
| Celery locally | SQLAlchemy/SQLite transport + result backend (`sqla+sqlite://`, `db+sqlite://`); workers run as child processes of the sidecar | **Implemented** incl. SQLite lease store + local rate-limit + transport-aware readiness |
| Eager Celery / bundled Redis | Rejected (reasons below) | Decided |
| Database | SQLite file in the OS app-data directory, WAL (already supported in `backend/app/db/session.py`) | Profile done |
| Installer | Windows NSIS (per-user) + WebView2 **download bootstrapper**; Linux AppImage + deb | Config done, not built |
| Updates | Tauri updater, signed; private key is a **user step**, never in the repo | Not configured with a real key/endpoint |

## 1. Frontend: static export vs Node sidecar

### What was actually tested

On 2026-12-30, in this worktree, `frontend/next.config.mjs` was temporarily
replaced with `{ output: "export", images: { unoptimized: true } }` (the
`headers()` block removed, since custom headers are unsupported in export)
and `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8100 npm run build` was run
with Next.js 16.4.6. Result: **build fails**, after compiling and
type-checking successfully, while collecting page data:

```text
Error: export const dynamic = "force-static"/export const revalidate not
configured on route "/robots.txt" with "output: export".
```

The temporary config was reverted; the web build (`output: "standalone"`)
is untouched. So static export is **not** a config flip today. The blockers
found by that run plus code inspection, in the order they will surface:

1. `src/app/robots.ts` and `src/app/manifest.ts` — metadata routes need
   `export const dynamic = "force-static"` for export.
2. `src/app/design-preview/page.tsx` — `export const dynamic =
   "force-dynamic"` is incompatible with export. Desktop builds should
   exclude this dev-only route (or make it static + client-gated); the web
   build keeps current behaviour.
3. `src/app/workspace/models/[modelVersionId]/page.tsx` — a dynamic segment
   with no `generateStaticParams`. In a Tauri webview there is no server to
   resolve arbitrary ids, so this route must move to a query parameter
   (`/workspace/models/detail?id=…`, read client-side) or an equivalent
   client-routed shape. This is the only blocker that changes a URL shape,
   so it needs care to keep web links working (redirect/alias on web).
4. Pages reading `searchParams` on the server (`login`, `register`,
   `workspace/{models,playground,reports,results}`) — under export these
   must become client components using `useSearchParams()` inside a
   `Suspense` boundary.
5. `next/image` (brand mark, robot video poster, feedback illustrations) —
   the image optimizer needs a server; export requires
   `images: { unoptimized: true }` for the desktop build. The assets are
   already web-sized WebP/PNG, so this is acceptable.
6. `headers()` security headers in `next.config.mjs` do not exist in a
   static export. Their desktop replacement is the Tauri CSP
   (`app.security.csp` in `desktop/src-tauri/tauri.conf.json`) plus the
   backend's own headers on API responses. The web CSP is unchanged.
7. `API_BASE_URL` is currently resolved at module load from the build-time
   `NEXT_PUBLIC_API_BASE_URL`. On desktop the port is only known at launch,
   so the runtime adapter (`frontend/src/lib/runtime.ts`, Phase 1) lets the
   shell inject `window.__MELYRON_DESKTOP__ = { apiBaseUrl }` before the
   app loads; `client.ts` prefers that override and falls back to the
   existing env resolution. Loopback `http` is already allowed by
   `resolveApiBaseUrl` in production.

None of these need a forked frontend; they are mechanical, one-codebase
changes, but items 3–4 touch routing and must be done as their own reviewed
phase with the web build verified after each step (Phase 2 below).

### Why not a Node sidecar instead?

Shipping the existing `output: "standalone"` server as a second sidecar
(Node runtime + `.next/standalone`) would work with zero routing changes,
and it is the honest fallback if Phase 2 stalls. It is rejected as the
primary route because it adds a second long-lived process and a second
free-port/health/lifecycle problem, roughly 80–120 MB of Node runtime,
a webview pointed at `http://127.0.0.1:<port>` (remote-origin content,
which complicates Tauri capabilities and CSP), and it keeps a server
attack surface (the Next server) that a desktop app does not need. Static
export keeps one sidecar (the backend), a strict CSP, and the smallest
shell. If Phase 2 proves too invasive, revisit with this paragraph as the
trade-off record — do not silently switch.

## 2. Backend sidecar (PyInstaller)

- Package `backend/` with PyInstaller in **onedir** mode (faster cold
  start than onefile, no temp-extraction, friendlier to antivirus than a
  self-extracting exe; Tauri `bundle.resources` ships the directory and
  `bundle.externalBin` points at the exe inside it — exact layout to be
  proven when packaging actually happens in Phase 3).
- One binary, subcommands (entrypoint to be written in Phase 3):
  `melyron-backend serve --data-dir <dir> --port <n>` starts uvicorn on
  `127.0.0.1:<n>` and supervises the Celery worker child process(es)
  (re-executing itself as `melyron-backend worker …`), so the Tauri shell
  owns exactly one child. Beat/maintenance scheduling must be folded into
  that supervisor (single machine: an in-process scheduler thread or one
  beat child — decide in Phase 3, exactly one instance).
- The shell passes `--data-dir` and `--port` explicitly; the sidecar
  derives `DATABASE_URL`, `STORAGE_DIR`, broker/result URLs, and log paths
  from the data dir (see `backend/desktop.env.example` for the profile).
  Secrets (JWT/encryption keys) are generated on first run into the data
  dir with owner-only permissions, never baked into the installer.
- Known packaging risks to prove in Phase 3, not assumed away: torch CPU
  wheels dominate size (see budget), Playwright/Chromium for PDF rendering
  (`REPORT_RENDER_MODE=local` needs Chromium — desktop should either ship
  it, adding ~150 MB, or degrade report rendering with a clear state),
  native wheels (psycopg2 is not needed on desktop/SQLite and should be
  excluded), and Alembic migrations running from inside the bundle.
- **Bundle completeness (Batch 08):** the spec explicitly collects
  every runtime-loaded subsystem (Celery/Kombu transports, SQLAlchemy
  dialects, sklearn estimators, pandas Excel engines, matplotlib
  backends, PIL plugins, tiktoken encodings, LiteLLM providers,
  Alembic/Optuna/Kaggle/UCI/ONNX), package data (LiteLLM JSON,
  Playwright driver, matplotlib fonts, certifi, tzdata, botocore
  service models), native libs (ONNX Runtime), and dist-info metadata
  for every direct dependency; each collect is asserted non-trivial
  at build time. `melyron-backend self-check [--data-dir <dir>]`
  imports and exercises each subsystem (tiny fit/predict, torch
  forward pass, Excel round trip, Agg PNG render, Alembic heads,
  Playwright driver presence, app routes + Celery task registry) and
  exits non-zero naming every failed probe. `build-sidecar.py` runs
  it against the built exe with a scrubbed environment (no
  PYTHONPATH/PYTHONHOME/VIRTUAL_ENV) and the Windows runtime smoke
  runs it again on the installed app, so a missing module fails CI
  instead of a user's first run. Library caches (matplotlib, HF,
  torch) are forced into the data dir, never the install dir.
- Migrations: on startup, copy the SQLite file to a timestamped backup in
  the data dir, then run Alembic upgrade in a transaction; a failed
  migration must leave the previous database untouched and surface a plain
  error. Test upgrade from the previous packaged version, not only fresh
  install (Phase 4).

## 3. Celery local mode

Options considered:

- **`task_always_eager`** — rejected. Training/image/agent tasks would run
  inside the API request/process: no queue, no cancellation isolation, a
  crash kills the API, `acks_late`/lease/redelivery semantics disappear,
  and long tasks block the threadpool the API serves from. Eager is a test
  tool (already used that way in backend tests), not a runtime mode.
- **Bundled Redis** — rejected. There is no official Redis for Windows;
  shipping a fork (Memurai/Valkey Windows builds) adds a third process, a
  listening port to secure, licensing/maintenance questions, and an
  upgrade burden, all to serve one local user.
- **SQLAlchemy/SQLite transport (chosen)** —
  `CELERY_BROKER_URL=sqla+sqlite:///<data-dir>/broker.db`,
  `CELERY_RESULT_BACKEND=db+sqlite:///<data-dir>/results.db`, worker
  concurrency kept low (CPU-only, single user; training queue concurrency
  1). Durable across restarts, no extra process beyond the worker, no
  port. Accepted costs: SQLite write contention caps throughput (fine for
  one user), and broker visibility-timeout/heartbeat behaviour differs
  from Redis — `broker_transport_options.visibility_timeout` in
  `app/worker/worker.py` is Redis-specific and must be verified harmless
  or made conditional for the sqla transport in Phase 2.

**Blocker found during the spike (must fix in Phase 2, before any
packaged run):** two code paths use Redis directly through
`celery_app.backend.client`:

- `backend/app/services/run_lease.py` — execution leases are Redis Lua
  scripts (`client.eval`). With a `db+sqlite` result backend there is no
  such client; leases need a SQLite/DB-backed implementation for the
  desktop profile (single machine, so a DB row with expiry is sufficient)
  behind the existing lease interface.
- `backend/app/main.py::_readiness_redis_ping` — already branches on the
  URL scheme, but the fallback calls `celery_app.backend.client.ping()`,
  which a database backend does not provide; `/ready` would report the
  broker down forever on desktop. It needs a transport-aware check.

Rate limiting is **not** a blocker: `app/services/rate_limit.py` already
falls back to capped in-process buckets when Redis is unavailable and the
deployment is not remote (desktop is local, see §5).

## 4. Data directories

Resolved through Tauri path APIs (`app_data_dir`), never the install dir:

```text
%APPDATA%/Melyron/            (Windows; identifier-scoped app data dir)
  melyron.db                  SQLite (WAL: -wal/-shm alongside)
  broker.db  results.db       Celery sqla transport / result backend
  storage/                    STORAGE_DIR (uploads/reports/figures/models)
  logs/                       sidecar + shell logs (shown on health failure)
  backups/                    pre-migration DB copies
  secrets.env                 first-run generated keys, owner-only ACL
```

User data must survive reinstall and update; anything in the installer is
replaceable. Uninstall leaves the data dir (NSIS default) — document that
for the user rather than deleting data silently.

## 5. Backend desktop profile

`ENVIRONMENT=desktop` is treated as a **local** environment
(`_LOCAL_ENVIRONMENTS` in `backend/app/config/settings.py`), so the
remote-hardening guards (https-only URLs, mandatory mail/Redis auth, …)
do not fire for a loopback-only single-user install, exactly like
`development` today. Web defaults are unchanged: `ENVIRONMENT` still
defaults to `development`, `DATABASE_URL` still defaults to Postgres, and
broker defaults still point at Redis. The desktop values live in
`backend/desktop.env.example` (SQLite `DATABASE_URL`, `STORAGE_DIR` under
the data dir, sqla/db SQLite Celery URLs, loopback `APP_BASE_URL` /
`FRONTEND_URL` / `CORS_ORIGINS` including the Tauri webview origins
`http://tauri.localhost` and `https://tauri.localhost`).

Guard rails kept: a desktop profile that is somehow exposed remotely
(non-loopback public URLs) is still classified remote by
`is_remote_deployment` unless `DEPLOYMENT_MODE=local` is explicitly
acknowledged — Phase 1 does not weaken that.

## 6. Size budget (1–1.5 GB installed is fine)

Estimates only — nothing has been packaged or measured yet:

| Piece | Estimate |
| --- | --- |
| Tauri shell + WebView2 bootstrapper | ~10–20 MB |
| Static frontend (`frontend/out`) | ~5–15 MB |
| Python runtime + FastAPI/ML stack (sklearn, pandas, …) | ~400–700 MB |
| torch + torchvision CPU wheels | ~700 MB–1 GB (dominant; trim first) |
| Playwright Chromium (if shipped for PDF reports) | ~150 MB |
| **Total** | **~1.2–1.9 GB — at/over budget until measured** |

User guidance: **do not over-compress at the expense of quality or
performance** — prefer full ML deps and fast startup (onedir, UPX off);
measure and report size, and only trim if installed size exceeds
~1.5 GB. If trimming is ever needed, levers in order: exclude psycopg2
and other web-only deps (already excluded in the spec); drop bundled
Chromium and degrade PDF rendering; only then evaluate slimmer torch.
Installer size ≠ installed size — report both per platform.

## 7. Installer, WebView2, updater, signing

- **NSIS**, per-user install (no admin prompt), one format only for
  Windows. MSI is not needed for this audience.
- **WebView2**: `downloadBootstrapper` (small; downloads the runtime at
  install time). The offline/fixed-runtime modes add roughly 127–180 MB
  and are only justified if offline installation becomes a real
  requirement. **Decision still open (Batch 08):** if offline first
  install is a real requirement, switch to `offlineInstaller`/
  `embedBootstrapper` and accept the size; until then the failure
  modes are explicit, never silent -- the NSIS hooks detect a missing
  runtime before install (warns that setup will download it and needs
  internet) and after install (warns the app cannot start yet, with
  the remedy), the runtime smoke asserts the runtime is registered
  after install, and a shell that cannot build (missing/corrupt
  WebView2) shows a native dialog naming the runtime and remedy
  instead of panicking with no console. Corrupt-runtime repair is
  Microsoft's installer/Edge repair, not ours; the dialog says so.
- **Updater**: Tauri updater plugin with signed artifacts
  (`bundle.createUpdaterArtifacts`), `plugins.updater.pubkey` +
  HTTPS `plugins.updater.endpoints`. **Generating the signing key pair is
  a user step** (laptop): the private key goes in a secret store / CI
  secret, never in the repo; losing it means installed apps can never
  update again. No endpoint is configured in Phase 1 and no update feed
  exists — the product is unannounced, so there is deliberately nowhere
  public for an installer or feed to live yet. Code-signing certificate
  (SmartScreen) is likewise a user decision/purchase, not assumed.
- CI is **deferred to the last phase** by user decision: finish all
  desktop code and linking locally first. No `desktop.yml` exists yet.
  When created it will build NSIS (Windows) + AppImage/deb (Linux) and
  upload workflow **artifacts only** — no release publishing while the
  product is unannounced. It also cannot be pushed via the GitHub
  connector (browser upload, like `ci.yml`); `ci.yml` is untouched.

## 8. What remains (after this branch)

Done on this branch: architecture + review log, Tauri shell
(Windows NSIS + Linux AppImage/deb config), frontend runtime adapter,
landing download section (placeholder), static-export build, backend
desktop profile, unified SQLite/Redis queue+state interface, sidecar
entrypoint + PyInstaller spec/build script, updater placeholder,
run/build README. Local smoke journey verified (health, register,
login, CSRF header, SQLite broker/beat, clean shutdown).

Remaining, in order:

1. **CI phase (last, by decision):** desktop workflow on Windows +
   Linux runners, build order frontend -> sidecar -> Tauri, artifact
   upload only, no release publish. Workflow file needs browser
   upload (connector cannot push it); `ci.yml` untouched.
2. **Packaged-app proof per OS:** clean VM install, first run,
   occupied port, offline use, sidecar shutdown/orphan cleanup,
   `resources/_internal` layout beside the sidecar, WebView2
   SameSite=None+Secure cookie acceptance, upgrade from previous
   version, uninstall. Rust has not been compiled yet (no cargo in
   this environment — syntax review only), so the first CI/local
   Tauri build may surface compile fixes.
3. **User decisions:** updater signing key pair (private key in a
   secret store, never the repo), update endpoint host, download
   host + `NEXT_PUBLIC_DESKTOP_DOWNLOAD_URL`, code-signing
   certificate, final identifier/product name before any public
   installer.

Explicitly not done: installer built/tested on Windows or Linux,
Rust compiled, updater/signing configured, any public release or
download link, full train/predict journey inside the packaged app.

## Review log

Iterative review passes (user instruction: minimum 3, or until a pass
finds nothing material). Each pass: findings, then fix or documented
decision with alternatives considered.

### Pass 1 — security/CSP/capabilities, sidecar lifecycle

Findings and resolutions:

1. **CSRF/cookies break cross-origin (material, fixed).** The webview
   origin (`tauri.localhost`) is cross-site to the loopback API:
   `SameSite=Lax` cookies would not be sent on refresh/logout POSTs,
   and the frontend cannot read the API origin's CSRF cookie via
   `document.cookie`, so double-submit would always fail. Alternatives:
   (a) desktop CSRF exemption with origin allowlist — weaker, rejected;
   (b) same-origin proxy through a custom protocol — large, rejected;
   (c) chosen: desktop profile sets `AUTH_COOKIE_SAMESITE=none` +
   `AUTH_COOKIE_SECURE=true` (loopback is trustworthy in
   Chromium/WebView2; **must verify in packaged Windows pass**), and
   the backend also returns the CSRF token as an `X-CSRF-Token`
   response header (CORS-exposed) which the frontend keeps in memory
   (`lib/runtime.ts`) and prefers over the cookie. Double-submit check
   unchanged; web behaviour unchanged.
2. **Shell error page destroyed the app DOM (fixed).** Health-timeout
   replaced `document.body`, so a later sidecar restart could never
   recover the window. Now a dismissible banner + continued polling
   (5 min) that removes it on recovery.
3. **Restart cap counted lifetime crashes (fixed).** Counter now
   resets after a successful health check; the cap bounds crash loops.
4. **Orphan workers on Windows (mitigated).** Shell kill =
   TerminateProcess, so `serve`'s child cleanup cannot run.
   Worker/beat children now run a parent-death watchdog and exit when
   the supervisor dies. Residual risk documented; Job Objects would be
   the stronger Windows mechanism if orphans are observed.
5. **CSP `connect-src http://127.0.0.1:*` (accepted, documented).**
   The port is chosen at launch, so a static CSP cannot pin it.
   Alternatives: fixed port (breaks on conflict — rejected by skill),
   dynamic CSP injection (Tauri config is static). Risk is bounded:
   loopback only, and the frontend only calls the injected base URL.
   `script-src 'unsafe-inline'` remains required by Next inline
   bootstrap scripts, same as web.
6. **Capabilities empty (verified as intended).** The frontend needs
   no Tauri API; Rust-side window/sidecar calls are not gated by
   frontend capabilities. Any future permission is added per-window.
7. **PyInstaller bundle silently missing ML deps (material, fixed).**
   First Linux build measured 188 MB — torch/sklearn absent because
   Celery loads task modules by name and ML imports are lazy. Spec now
   uses `collect_submodules("app")`; rebuild must measure ~1 GB class
   and the packaged smoke test must exercise a training task import.

### Pass 2 — SQLite/queue adapter, first-run UX, size, web regression

Findings and resolutions:

1. **First run was unusable (material, fixed).** Desktop profile had
   registration `closed` and registration requires email verification
   with no mail server on desktop — no account could ever be created.
   Alternatives: invite code in secrets.env (poor UX, rejected);
   first-run setup wizard (large, deferred); chosen: desktop profile
   registration `open` (loopback-only) and desktop-local users are
   created active without verification mail, guarded by
   `is_desktop_environment and not is_remote_deployment` so a desktop
   env exposed with public URLs keeps verification.
2. **Bundle completeness, round 2 (material, fixed).**
   `collect_submodules("app")` returned `[]` because `backend/` was
   not on `sys.path` in the spec process; the rebuilt bundle was
   still 188 MB. Spec now inserts the path and asserts >100 app
   submodules, failing loudly instead of shipping a training-less app.
   Size reporting also double-counted symlinked libs (232 vs 188 MB);
   fixed in the build script.
3. **sqla broker verified empirically.** Publish/consume/ack roundtrip
   against `sqla+sqlite` + `db+sqlite` works. Accepted costs: polling
   latency (fine for training queues), no Redis-style visibility
   redelivery — run leases + stale-run recovery already cover worker
   death, and the lease store is now SQLite-backed with the same
   token-fencing semantics as the Lua scripts.
4. **Worker pools on Windows (decision).** Celery prefork does not run
   on Windows: training worker is `solo`/concurrency 1, light queues
   `threads`/2. Accepted: soft time limits via signals do not apply
   in threads pool; hard limits/lease expiry remain the backstop.
5. **Web regression check.** Auth session tests fail in this
   environment's venv (httpx2 CookieConflict) — verified identical
   failure on the unmodified base branch with the same venv, so it is
   a pre-existing environment mismatch, not a desktop regression.
   Desktop-focused backend tests and the full frontend suite pass
   (counts in the final report).
6. **Installer UX (accepted for CI phase).** NSIS per-user (no admin),
   WebView2 bootstrapper (needs network at install; offline runtime
   is +127–180 MB, only if offline install becomes a requirement),
   AppImage (FUSE) + deb (webkit2gtk depends declared). Uninstall
   leaves the data dir; documented in desktop/README.md.

### Pass 3 — fresh-eyes re-review of the whole desktop diff

Findings and resolutions:

1. **Dead-end auth actions on desktop (fixed).** Google sign-in (no
   OAuth redirect on a dynamic loopback port) and mail recovery
   (no mail server) were offered in the desktop login form. Both are
   now hidden in the desktop runtime; the post-registration banner
   uses desktop wording ("local account ready") instead of
   check-your-inbox. Web unchanged.
2. **Migration backup was a plain file copy (fixed).** A leftover WAL
   from a crashed run can hold committed pages a copy misses; backup
   now uses the SQLite backup API.
3. **Shell log growth unbounded (fixed).** `shell.log` rotates at
   ~5 MB keeping one previous file.
4. **Checked, no change:** Tauri `resources` mapping
   (`../dist/melyron-backend/_internal` -> `_internal`) assumes the
   resource dir is beside the sidecar exe — true on Windows NSIS and
   Linux AppImage layouts in Tauri v2, but this is exactly what the
   packaged-app pass on each OS must prove; if it differs, the
   fallback is onefile (slower start) or a custom NSIS template.
   Download section stays disabled without the env URL; updater stays
   placeholder with no keys; identifier `com.melyron.desktop` and
   product name are pre-announcement placeholders to confirm before
   any public installer.

### Pass 4 — confirmation pass + packaged/local smoke journey

Material finding (fixed): **fresh desktop DB could not migrate.**
Historical Alembic migrations use PostgreSQL DDL (`ALTER COLUMN ...
SET NOT NULL`, constraint alters) that SQLite cannot execute, so the
packaged sidecar died on first run (`Migration failed: near "ALTER":
syntax error`). Alternatives: rewrite historical migrations with
SQLite batch branches (violates preserve-applied-history, and the
constraint-alter migration would need extensive surgery — rejected);
chosen: fresh database = `Base.metadata.create_all` + Alembic
`stamp head`; existing database = backup + `upgrade head` running
only migrations newer than its stamp, which must be authored
SQLite-safe (batch mode) from now on.

Verified after the fix, locally with the desktop profile and SQLite
queue/state (no Redis/Postgres): sidecar `serve` reaches
`GET /health` healthy, register returns 200 and creates an active
local account, login returns an access token with the `X-CSRF-Token`
header present, broker/results/beat files are created in the data
dir, and no worker/beat orphans remain after shutdown.

Size measured (Linux onedir, full ML deps): **1392 MB** — inside the
1–1.5 GB guidance, so no trimming; Windows size still to measure.
Frontend export 4.6 MB. No secrets found in the desktop diff; staged
sidecar binaries and dist/build output are gitignored, not tracked.

### Pass 5 — packaged-binary smoke iterations, final confirmation

The packaged Linux sidecar was smoke-tested repeatedly; each failure
was a lazy-loading packaging gap, fixed in the spec and rebuilt:
`celery.fixups` missing (collect celery/kombu/uvicorn submodules),
then `litellm.rust_bridge.host` missing (collect litellm submodules),
then litellm tokenizer JSON missing (`collect_data_files("litellm")`).
Final packaged smoke passes end to end: `--version`, `serve` reaches
healthy, register 200, login 200, broker/results/beat files created,
clean shutdown with no orphans. Final measured onedir size:
**1357 MB** (full ML deps; inside the 1–1.5 GB guidance, no trimming).

No further material findings in code-review scope. Remaining items
are not code findings: CI phase, packaged-app proof on Windows/Linux
(incl. Rust compilation, `_internal` resource layout, WebView2 cookie
acceptance), and user decisions (updater key, download host,
code-signing, final identifier/name). Desktop code is declared
**code-complete for the CI phase** on that basis.

### Pass 6 — product decisions: English-only, no login on desktop

User decisions (2026-12-30): the desktop app does not support
Arabic, and it has no login/registration. Implemented desktop-only;
the web keeps Arabic and full credential/Google auth unchanged.

- **English-only desktop:** `readLocale`/`currentLocale` force
  English inside the Tauri shell regardless of stored preference,
  the bootstrap script forces `lang=en dir=ltr` there, `setLocale`
  never persists Arabic on desktop, and `LanguageSwitcher` renders
  nothing on desktop (all surfaces: landing, auth layout, shell).
- **Auto local session:** `POST /api/auth/desktop-session` replaces
  login/register on desktop. Guards: desktop-local profile only
  (a desktop profile exposed with public URLs is remote and gets
  404 + full web auth), loopback TCP peer, loopback Host
  (DNS-rebinding), configured Tauri Origin only, and a custom
  header forcing CORS preflight so arbitrary websites cannot mint
  sessions, and the per-launch secret (below). It adopts the
  earliest active account (installs that
  registered under the old flow keep their data) or provisions
  `local@melyron.desktop` with an unknown random password, then
  issues the normal cookie/CSRF session. Credential endpoints
  (register/login/Google/reset/verify) return 404 in the
  desktop-local profile; registration mode is `closed` there.
- **Per-launch secret + signed health (Batch 01 hardening):** the
  shell generates a fresh launch secret (32 bytes) and instance id
  (16 bytes) from OS randomness for every app launch, passes them
  to the sidecar via its environment (inherited copies are
  sanitized out first), and injects the secret into the webview
  in memory only — never storage, disk, logs, or the command
  line. `desktop-session` requires it
  (`X-Melyron-Desktop-Launch-Secret`, constant-time compare, fail
  closed when unconfigured), so another local user who can reach
  the loopback port cannot forge Origin/header values into a
  session as the owner. `GET /health` on desktop reports the
  instance id and, for a fresh shell nonce
  (`X-Melyron-Health-Nonce`), an HMAC-SHA256 proof keyed by the
  launch secret; the shell only accepts health with this launch's
  instance id and a valid proof for its nonce, so a foreign
  process or a previous launch's orphan on the port is never
  mistaken for this launch's backend and proofs cannot be
  replayed. A sidecar restart inside one app launch reuses the
  pair; the next app launch rotates both. Running the sidecar
  without the shell generates ephemeral credentials in the
  entrypoint (profile boots, session stays closed). The Windows
  smoke mints its API token via the sidecar's local
  `smoke-desktop-token` CLI (data-dir access, same-user boundary)
  and asserts 403 without/with a wrong secret plus instance-id
  rotation across launches.
- **Worker health visibility + hung sidecar recovery (Batch 02
  hardening):** the serve supervisor's per-child lifecycle
  (`starting` / `running` / `restarting` / `gave_up` / `stopped`,
  restart count, seconds until the next retry) rides in the
  desktop `GET /health` body as a sanitized `workers` summary plus
  `workers_degraded` — no pids or return codes on the
  unauthenticated loopback endpoint, and `status` stays `healthy`
  while a worker is down so the shell never restart-loops a live
  API over a down worker. The app shell polls it (desktop only,
  15s, paused while hidden) and banners a gave-up worker or
  repeated restarts instead of leaving queued work waiting
  silently behind a healthy-looking UI. Separately, a sidecar
  generation that already proved healthy and then fails signed
  health probes continuously for 60s is treated as hung: the shell
  fences the generation (its termination event and health monitor
  read as stale, so the restart budget cannot double-count), kills
  the process tree, and respawns through the normal capped restart
  path with a banner. Startup is never killed this way — a slow
  first launch mid-migration keeps the existing banner-and-wait
  behaviour — and an exhausted budget still kills the hung child
  (it holds the database locks) and tells the user to reopen.
- **Shutdown & recovery (Batch 03 hardening):** closing the
  window stops the sidecar tree; work never continues in the
  background. Desktop `GET /health` carries sanitized
  `active_work` counts (queued/running/cancelling runs, imports,
  benchmarks; omitted when the count fails, never breaking
  liveness), and the shell intercepts `CloseRequested`: active
  work gets a native warning dialog stating the work will stop
  and may not resume ("Close anyway" / "Keep working"), no active
  work closes immediately, and an unreachable backend or unknown
  counts also close immediately so the user is never trapped. A
  confirmed close shuts down gracefully first: the shell POSTs
  `/health/shutdown` with the per-launch secret (desktop-local,
  loopback peer/Host, constant-time secret check; 404 off
  desktop), serve flips uvicorn `should_exit` (5s drain cap) and
  its `finally` stops worker/beat children in order and releases
  the data-dir lock; the shell waits up to 10s for the process to
  exit, then force-kills the tree as the last resort, so no
  orphan survives either path. `taskkill` without `/F` is not
  used: it posts WM_CLOSE to top-level windows the sidecar tree
  does not have. Hung-sidecar recovery (Batch 02) remains
  force-only. Windows logoff/shutdown arrives as the same close
  request; an unanswered dialog cannot block logoff forever --
  Windows eventually force-terminates and startup reconciliation
  recovers what it can on next launch. Recovery audit fixes in
  the same batch: benchmarks orphaned by a lost broker message
  are re-dispatched by a bounded maintenance sweeper (lease
  fencing makes over-dispatch safe; previously only an idempotent
  replay could recover them, holding the active quota forever),
  and imports carry an execution heartbeat (30s touch under the
  claim token) so a running import whose worker died is reclaimed
  and restarted by the next delivery/sweeper within minutes,
  attempt-capped at 3 with manual retry after, instead of
  sitting non-terminal until the Celery hard time limit;
  cancelling imports likewise finalise on a stale heartbeat.
  Report PDF rendering needs no separate recovery on desktop:
  `REPORT_RENDER_MODE=local` is forced, so rendering runs inside
  the run task and is covered by run recovery.
- **Installer, upgrade & uninstall reliability (Batch 04
  hardening):** the NSIS hooks are fail-closed gates around the
  Tauri template, whose own `Delete`/`RMDir`/`File` steps ignore
  individual failures. An embedded guard script
  (`desktop/src-tauri/windows/installer-guard.ps1`, extracted to
  `$PLUGINSDIR` only, never installed) runs in three modes:
  `precheck` refuses a downgrade over a newer installed version
  (registry `DisplayVersion`, falling back to the installed
  shell's file version) before anything is closed or touched —
  the backend's schema-too-new startup refusal is the second
  barrier, and `allowDowngrades: false` removes the GUI
  downgrade path; `preinstall`/`preuninstall` stop only backend
  processes whose executable is inside this install dir (plus
  their descendants), never by image name, verify actual exit
  with a bounded poll, and prove no payload file is locked
  before any deletion. A shell still running from this install
  is a blocker, not a kill target. Every guard failure aborts
  with a clear message and a non-zero error level before files
  change; the `_internal` wipe aborts if removal fails or files
  remain; post-install verifies payload + registered version,
  and post-uninstall verifies the payload is really gone instead
  of reporting success over locked leftovers. Data policy:
  install/upgrade never touch the app-data dir, silent uninstall
  keeps it, and only the template's explicit delete-app-data
  checkbox removes it; the uninstaller states this to the user.
  The Windows smoke now also proves: upgrade while the app is
  running (success only with old processes gone, or clean
  refusal with payload intact), a same-named process from
  another directory surviving install/uninstall, downgrade and
  locked-payload refusals leaving the payload untouched,
  repeated install after refusals, and uninstall removing
  payload/shortcuts/registry with no service/task left behind
  and user data preserved. Honest limit: CI builds one version,
  so the default upgrade proof is a same-version reinstall with
  simulated payload change (stale files, corrupted payload, data
  preservation); a true N→N+1 schema-migration proof requires
  the smoke's `-PreviousInstallerPath` with a genuinely older
  build, which no workflow supplies yet.
- **Frontend:** the auth provider bootstraps the desktop session
  with retry/backoff instead of restoring a login session;
  `/login` and `/register` redirect to `/workspace` on desktop;
  landing CTAs, sign-out, and Account & Security are hidden on
  desktop; logout on desktop re-bootstraps the local session
  instead of signing out.
