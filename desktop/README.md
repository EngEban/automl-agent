# Melyron Desktop (Tauri v2)

One codebase, two surfaces: the web app and this desktop shell share
the same Next.js frontend and FastAPI backend. Desktop runs everything
locally — static-export frontend in a Tauri webview, FastAPI + Celery
workers as a PyInstaller sidecar on loopback, SQLite instead of
Postgres/Redis. Architecture and decisions:
[`docs/desktop-architecture.md`](../docs/desktop-architecture.md).

**Status:** code-complete for the CI phase; no installer has been
built/tested on Windows or Linux yet, nothing is published, and the
download link is a placeholder (`NEXT_PUBLIC_DESKTOP_DOWNLOAD_URL`
unset = disabled "coming soon" state on the landing page).

## Layout

```text
desktop/
  src-tauri/            Rust shell (sidecar lifecycle, CSP, capabilities)
    binaries/           staged sidecar, named with the target triple
    icons/              brand icons (from frontend/public/assets/brand)
  melyron-backend.spec  PyInstaller spec (onedir, UPX off)
  scripts/build-sidecar.py
  updater.example.json  updater placeholder (no keys in the repo)
backend/desktop_entry.py  sidecar entrypoint (serve/worker/beat)
backend/desktop.env.example
frontend/scripts/build-desktop.mjs  static-export build -> frontend/out
```

## Build order (local)

Prerequisites: Node 24, Rust stable + Tauri v2 system deps
(WebView2 on Windows; webkit2gtk-4.1 on Linux), Python 3.12 with
`backend/requirements.txt` + PyInstaller.

```bash
# 1. Frontend static export -> frontend/out
cd frontend && npm ci && npm run build:desktop && cd ..

# 2. Backend sidecar -> desktop/dist/melyron-backend (+ staged binary)
python desktop/scripts/build-sidecar.py

# 3. Tauri bundle (NSIS on Windows; AppImage + deb on Linux)
cd desktop && npm install && npm run build
```

For development without packaging: run the backend with the desktop
profile (`backend/desktop.env.example`), `npm run dev` in `frontend/`,
then `npm run dev` in `desktop/` (devUrl `http://localhost:3000`).
The shell still tries to spawn the sidecar binary; stage a locally
built one first (step 2) or expect the backend-start error state.

## Data and secrets

All user data lives in the OS app-data directory (never the install
dir): `melyron.db`, `broker.db`, `results.db`, `state.db`,
`storage/`, `logs/`, `backups/`, and `secrets.env` (generated on first
run — losing its encryption keys makes stored provider credentials
unreadable; back it up with the data dir).

Install/upgrade/uninstall policy (Windows NSIS): installing or
upgrading never touches the data dir, and downgrading over a newer
version is refused (uninstall first if you really want the older
version; data is kept either way). Uninstall removes the program,
shortcuts and registry entry but leaves the data dir in place, so
reinstalling restores your workspace; the uninstaller's
delete-app-data checkbox is the only path that deletes it, and only
when you check it. To remove everything manually, delete
`%LOCALAPPDATA%\com.melyron.desktop` after uninstalling. Setup is
fail-closed: if Melyron is still running, files are locked, or a
step cannot be verified, it stops with an explanation instead of
reporting success over a half-installed app.

## Size

Budget: ~1–1.5 GB installed is acceptable; full ML deps and fast
startup beat aggressive trimming. Measure installer and installed
size per platform; only trim if above ~1.5 GB. The frontend export is
~5 MB; torch CPU dominates the sidecar.

## User laptop checklist (batched)

1. Install Rust + Tauri prerequisites; run the three build steps on
   Windows and confirm the NSIS installer installs per-user, first
   run creates the data dir, and the app reaches the landing/workspace.
2. Repeat on Linux (AppImage + deb) if a Linux machine/VM is available.
3. Generate the updater signing key pair (`tauri signer generate`),
   store the private key in a secret store (never the repo), and hand
   over only the public key + chosen update endpoint host.
4. Decide the download host; only then set
   `NEXT_PUBLIC_DESKTOP_DOWNLOAD_URL` for the web build.
5. Code-signing certificate decision (SmartScreen) — purchase is a
   user decision, not assumed.

## CI phase (deferred, last)

No desktop CI workflow exists yet, by decision: code first, CI last.
When that phase starts it needs: Windows + Linux runners, Node/Rust/
Python setup, the three build steps above in order, artifact upload
only (no release publish while unannounced), updater signing secrets
from the secret store, and a note that `.github/workflows/desktop.yml`
cannot be pushed via the GitHub connector (browser upload by the
parent/user, like `ci.yml`). `ci.yml` is untouched by this branch.
