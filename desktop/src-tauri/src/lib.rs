//! Melyron desktop shell.
//!
//! Owns exactly one child process: the `melyron-backend` sidecar
//! (FastAPI + Celery worker supervisor, packaged with PyInstaller; see
//! docs/desktop-architecture.md). The shell picks a free loopback port,
//! spawns the sidecar with explicit --data-dir and --port arguments and
//! a sanitized environment, injects the API base URL into the webview
//! before any app code runs, shows a visible splash over
//! workspace.html until GET /health returns the expected body, and
//! kills the sidecar on exit. Automatic restarts are capped so a
//! crashing backend cannot loop forever; the budget resets only after
//! a sustained healthy period, and a banner explains restart /
//! exhausted-budget states instead of leaving a silently dead app.
//!
//! Single instance: a second launch focuses the running window
//! instead of spawning a second sidecar against the same data dir.
//!
//! External links never navigate the webview away from the app: only
//! allowlisted Kaggle / Colab https URLs and mailto: links are handed
//! to the OS via the opener plugin (from Rust); everything else is
//! denied. The only Tauri API granted to the webview is opener
//! open_url scoped to that same allowlist (capabilities/default.json;
//! the frontend runtime adapter invokes it for handoff/support
//! links); dialog and single-instance are driven from Rust only.

use std::ffi::OsString;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tauri::webview::NewWindowResponse;
use tauri::{AppHandle, Manager, RunEvent, Url, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_dialog::{DialogExt, MessageDialogKind};
use tauri_plugin_opener::OpenerExt;
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

/// Health wait budget before the startup banner replaces the splash.
/// PyInstaller onedir cold start plus Alembic migrations on an
/// existing database can take a while on a slow CPU-only laptop; 90s
/// is generous without hanging forever. Polling continues after the
/// banner, so a slow-but-eventual start still recovers in place.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(90);
/// Cap on automatic sidecar restarts after unexpected termination.
const MAX_RESTARTS: u32 = 3;
/// Sustained healthy time required before the restart budget resets.
/// Resetting on the first healthy response would let a backend that
/// crashes seconds after every start loop forever.
const STABLE_HEALTH_RESET: Duration = Duration::from_secs(30);
const SIDECAR_NAME: &str = "melyron-backend";

struct SidecarState {
    child: Option<CommandChild>,
    restarts: u32,
    shutting_down: bool,
    port: u16,
    data_dir: PathBuf,
    /// Incremented on every spawn so a health monitor belonging to a
    /// previous sidecar generation can tell it is stale and exit.
    generation: u64,
}

struct AppState(Arc<Mutex<SidecarState>>);

/// Clone the Arc out of Tauri managed state so MutexGuards never
/// borrow the temporary State wrapper (E0597).
fn state_mutex(app: &AppHandle) -> Arc<Mutex<SidecarState>> {
    app.state::<AppState>().0.clone()
}

fn state_data_dir(app: &AppHandle) -> Option<PathBuf> {
    let state = app.try_state::<AppState>()?;
    let mutex = state.0.clone();
    let guard = mutex.lock().ok()?;
    Some(guard.data_dir.clone())
}

/// Ask the OS for a free loopback port. There is an inherent race
/// between dropping this listener and the sidecar binding the port; if
/// the sidecar loses it, it exits and the restart path retries on the
/// same port (the frontend was already injected with it), and the
/// health banner surfaces a plain error instead of a blank window.
/// Health validation checks the response body, so a foreign process
/// that grabbed the port is not mistaken for our backend.
fn free_loopback_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

fn log_line(data_dir: &Path, message: &str) {
    let logs_dir = data_dir.join("logs");
    let _ = fs::create_dir_all(&logs_dir);
    // Bound shell.log growth (sidecar stdout/stderr land here): rotate
    // to shell.log.1 past ~5 MB, keeping one previous file.
    let log_path = logs_dir.join("shell.log");
    if let Ok(meta) = fs::metadata(&log_path) {
        if meta.len() > 5 * 1024 * 1024 {
            // Windows rename fails when the destination exists, so
            // drop the previous rotation first or rotation silently
            // never happens and shell.log grows unbounded.
            let _ = fs::remove_file(logs_dir.join("shell.log.1"));
            let _ = fs::rename(&log_path, logs_dir.join("shell.log.1"));
        }
    }
    if let Ok(mut file) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs_dir.join("shell.log"))
    {
        let _ = writeln!(file, "{message}");
    }
    eprintln!("[melyron-desktop] {message}");
}

/// Decode an HTTP chunked body; returns None on malformed input.
/// Uvicorn normally sends Content-Length for the tiny health JSON,
/// but a chunked response must not read as unhealthy.
fn decode_chunked(body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = body;
    loop {
        let line_end = rest.windows(2).position(|w| w == b"\r\n")?;
        let size_str = std::str::from_utf8(&rest[..line_end]).ok()?;
        let size = usize::from_str_radix(size_str.trim().split(';').next()?.trim(), 16).ok()?;
        rest = &rest[line_end + 2..];
        if size == 0 {
            return Some(out);
        }
        if rest.len() < size {
            return None;
        }
        out.extend_from_slice(&rest[..size]);
        rest = &rest[size..];
        if rest.starts_with(b"\r\n") {
            rest = &rest[2..];
        }
    }
}

/// Validate a raw /health response: HTTP 200 *and* the expected JSON
/// body (`{"status":"healthy","version":...}`). Status alone would
/// accept any foreign process that won the port race.
fn health_response_ok(response: &[u8]) -> bool {
    let text = String::from_utf8_lossy(response);
    let (head, body) = match text.split_once("\r\n\r\n") {
        Some(parts) => parts,
        None => match text.split_once("\n\n") {
            Some(parts) => parts,
            None => return false,
        },
    };
    let status_line = head.lines().next().unwrap_or_default();
    let status_ok =
        status_line.starts_with("HTTP/1.1 200") || status_line.starts_with("HTTP/1.0 200");
    if !status_ok {
        return false;
    }
    let body_bytes: Vec<u8> = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        match decode_chunked(body.as_bytes()) {
            Some(decoded) => decoded,
            None => return false,
        }
    } else {
        body.as_bytes().to_vec()
    };
    let compact: String = String::from_utf8_lossy(&body_bytes)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    compact.contains("\"status\":\"healthy\"") && compact.contains("\"version\":")
}

/// One plain-HTTP health probe against the sidecar. No HTTP client
/// dependency for a single loopback GET.
fn health_ok(port: u16) -> bool {
    let addr: std::net::SocketAddr = match format!("127.0.0.1:{port}").parse() {
        Ok(addr) => addr,
        Err(_) => return false,
    };
    let mut stream = match TcpStream::connect_timeout(&addr, Duration::from_secs(2)) {
        Ok(stream) => stream,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let request = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = Vec::with_capacity(512);
    let mut buf = [0u8; 1024];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                response.extend_from_slice(&buf[..n]);
                if response.len() > 16 * 1024 {
                    break;
                }
            }
            // A read timeout after a complete-enough response still
            // gets validated below instead of failing outright.
            Err(_) => break,
        }
    }
    health_response_ok(&response)
}

/// Environment keys that must never leak from the user's shell into
/// the sidecar. The desktop profile derives its configuration from
/// the data dir with `setdefault`, so an inherited DATABASE_URL /
/// SECRET_KEY / CORS_ORIGINS / ... would silently override the
/// desktop profile (wrong database, wrong secrets, web posture).
/// PYTHON* variables (PYTHONPATH, PYTHONHOME, PYTHONSTARTUP, ...)
/// can break or hijack the frozen interpreter and its imports.
fn is_sanitized_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    if upper.starts_with("PYTHON") || upper.ends_with("_ENCRYPTION_KEY") {
        return true;
    }
    matches!(
        upper.as_str(),
        "ENVIRONMENT"
            | "API_HOST"
            | "API_PORT"
            | "DATABASE_URL"
            | "STORAGE_DIR"
            | "STORAGE_BACKEND"
            | "UPLOAD_DIR"
            | "REPORT_DIR"
            | "FIGURE_DIR"
            | "MODEL_DIR"
            | "CELERY_BROKER_URL"
            | "CELERY_RESULT_BACKEND"
            | "CELERY_WORKER_PROFILE"
            | "REDIS_STATE_URL"
            | "APP_BASE_URL"
            | "FRONTEND_URL"
            | "CORS_ORIGINS"
            | "REGISTRATION_MODE"
            | "ALLOW_PUBLIC_REGISTRATION"
            | "REGISTRATION_INVITE_CODES"
            | "REPORT_RENDER_MODE"
            | "AUTH_COOKIE_SAMESITE"
            | "AUTH_COOKIE_SECURE"
            | "SECRET_KEY"
            | "PROVIDER_CREDENTIAL_PREVIOUS_KEYS"
            | "ARTIFACT_SIGNING_KEY"
            | "MELYRON_TEST_CONFIG"
            | "VIRTUAL_ENV"
            | "CONDA_PREFIX"
            | "CONDA_DEFAULT_ENV"
            | "__PYVENV_LAUNCHER__"
            | "TCL_LIBRARY"
            | "TK_LIBRARY"
    )
}

/// Inherited environment minus the sanitized keys. System variables
/// (PATH, SystemRoot, TEMP, USERPROFILE, proxies, locale) are kept:
/// the sidecar and its worker children need them on Windows.
fn sanitized_sidecar_env() -> Vec<(OsString, OsString)> {
    std::env::vars_os()
        .filter(|(key, _)| match key.to_str() {
            Some(key) => !is_sanitized_env_key(key),
            None => true,
        })
        .collect()
}

/// Escape a string as a single-quoted JavaScript string literal.
fn js_string_literal(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '<' => out.push_str("\\u003c"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
}

fn eval_on_main(app: &AppHandle, script: &str) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.eval(script);
    }
}

/// Show/update the backend banner (and drop the splash). Idempotent;
/// safe to re-eval after a page reload.
fn show_banner(app: &AppHandle, message: &str) {
    eval_on_main(
        app,
        &format!(
            "window.__melyronShowBanner && window.__melyronShowBanner({})",
            js_string_literal(message)
        ),
    );
}

/// Remove splash + banner once the backend is healthy.
fn hide_startup(app: &AppHandle) {
    eval_on_main(
        app,
        "window.__melyronHideStartup && window.__melyronHideStartup()",
    );
}

/// Hosts the webview may hand to the OS browser. Kaggle and Colab are
/// the notebook handoff targets; nothing else leaves the app.
const EXTERNAL_HOSTS: [&str; 3] = ["kaggle.com", "www.kaggle.com", "colab.research.google.com"];

fn is_allowlisted_external_url(url: &Url) -> bool {
    match url.scheme() {
        "https" => {
            url.username().is_empty()
                && url.password().is_none()
                && matches!(url.port(), None | Some(443))
                && url
                    .host_str()
                    .map(|host| EXTERNAL_HOSTS.contains(&host.to_ascii_lowercase().as_str()))
                    .unwrap_or(false)
        }
        "mailto" => {
            // Plain address only: one @, dotted domain, no encoded
            // control characters smuggled into the address part.
            let path = url.path();
            let lower = path.to_ascii_lowercase();
            if lower.contains("%0a")
                || lower.contains("%0d")
                || path.contains(char::is_whitespace)
            {
                return false;
            }
            match path.split_once('@') {
                Some((local, domain)) => {
                    !local.is_empty()
                        && !domain.contains('@')
                        && domain.contains('.')
                        && !domain.starts_with('.')
                        && !domain.ends_with('.')
                }
                None => false,
            }
        }
        _ => false,
    }
}

/// URLs the webview itself may navigate to: the bundled frontend
/// (tauri.localhost / tauri://localhost), the dev server in debug
/// builds, blob: report previews, and about:blank.
fn is_internal_url(url: &Url) -> bool {
    match url.scheme() {
        "tauri" | "asset" => true,
        "blob" => true,
        "about" => url.path() == "blank",
        "http" | "https" => match url.host_str() {
            Some("tauri.localhost") => true,
            Some("localhost") if cfg!(debug_assertions) => url.port() == Some(3000),
            _ => false,
        },
        _ => false,
    }
}

/// Hand an allowlisted URL to the OS default application. Only the
/// scheme/host are logged on failure -- handoff URLs and mailto
/// bodies must not land in shell.log.
fn open_external(app: &AppHandle, url: &Url) {
    if let Err(error) = app.opener().open_url(url.as_str(), None::<&str>) {
        if let Some(data_dir) = state_data_dir(app) {
            log_line(
                &data_dir,
                &format!(
                    "failed to open external {}://{}: {error}",
                    url.scheme(),
                    url.host_str().unwrap_or_default()
                ),
            );
        }
    }
}

fn log_denied_navigation(app: &AppHandle, url: &Url) {
    if let Some(data_dir) = state_data_dir(app) {
        log_line(
            &data_dir,
            &format!(
                "blocked navigation to {}://{}",
                url.scheme(),
                url.host_str().unwrap_or_default()
            ),
        );
    }
}

/// Per-spawn health monitor: hides the splash/banner on first healthy
/// response, shows the banner if health does not arrive within
/// HEALTH_TIMEOUT (re-evaled periodically so a page reload does not
/// lose it), and resets the restart budget after STABLE_HEALTH_RESET
/// of sustained health. Exits when its sidecar generation ends.
fn spawn_health_monitor(
    app: AppHandle,
    generation: u64,
    port: u16,
    data_dir: PathBuf,
    banner_already_shown: bool,
) {
    std::thread::spawn(move || {
        let mut healthy_since: Option<Instant> = None;
        let mut unhealthy_since: Option<Instant> = None;
        let mut banner_shown = banner_already_shown;
        let mut tick: u64 = 0;
        loop {
            // Bind the Arc outside the match: a lock temporary in the
            // scrutinee of a block-tail match outlives the Arc binding
            // declared in the same block (E0597, edition 2021).
            let mutex = state_mutex(&app);
            let (alive, restarts) = match mutex.lock() {
                Ok(guard) => (
                    guard.generation == generation
                        && guard.child.is_some()
                        && !guard.shutting_down,
                    guard.restarts,
                ),
                Err(_) => (false, 0),
            };
            if !alive {
                return;
            }
            if health_ok(port) {
                if healthy_since.is_none() {
                    healthy_since = Some(Instant::now());
                    unhealthy_since = None;
                    banner_shown = false;
                    log_line(&data_dir, "sidecar healthy");
                }
                // Re-eval for a few seconds: the first eval can land
                // before the page (and its splash) has loaded.
                if healthy_since
                    .map(|since| since.elapsed() < Duration::from_secs(10))
                    .unwrap_or(false)
                {
                    hide_startup(&app);
                }
                let stable = healthy_since
                    .map(|since| since.elapsed() >= STABLE_HEALTH_RESET)
                    .unwrap_or(false);
                if stable && restarts > 0 {
                    let mutex = state_mutex(&app);
                    // Bind the lock result first: an if-let scrutinee
                    // temporary in block-tail position outlives the
                    // Arc binding declared above it (E0597).
                    let locked = mutex.lock();
                    if let Ok(mut guard) = locked {
                        if guard.generation == generation && guard.restarts > 0 {
                            guard.restarts = 0;
                            log_line(&data_dir, "restart budget reset after stable health");
                        }
                    }
                }
            } else {
                healthy_since = None;
                let since = *unhealthy_since.get_or_insert_with(Instant::now);
                if banner_shown {
                    if tick % 5 == 0 {
                        show_banner(
                            &app,
                            &format!(
                                "The Melyron backend is not responding yet. Logs: {}",
                                data_dir.join("logs").display()
                            ),
                        );
                    }
                } else if since.elapsed() >= HEALTH_TIMEOUT {
                    banner_shown = true;
                    show_banner(
                        &app,
                        &format!(
                            "The Melyron backend did not start yet. Logs: {}",
                            data_dir.join("logs").display()
                        ),
                    );
                }
            }
            tick = tick.wrapping_add(1);
            std::thread::sleep(Duration::from_secs(1));
        }
    });
}

/// Spawn the sidecar and wire its termination into the restart policy.
/// The sidecar receives only the data dir and port as arguments; it
/// derives DATABASE_URL / STORAGE_DIR / broker URLs from the data dir
/// (backend/desktop.env.example documents the profile). No secrets are
/// passed on the command line, and the inherited environment is
/// sanitized so shell variables cannot override the desktop profile.
fn spawn_sidecar(app: &AppHandle, is_restart: bool) -> Result<(), String> {
    let (port, data_dir) = {
        let mutex = state_mutex(app);
        let guard = mutex.lock().map_err(|_| "state lock poisoned")?;
        // Refuse up front: a restart thread racing app exit must not
        // spawn a sidecar nobody will kill, and a duplicate spawn
        // must not orphan the already-running child by overwriting
        // its handle. Rechecked after spawn below, since shutdown
        // can begin while the process is being created.
        if guard.shutting_down {
            return Err("sidecar spawn refused: app is shutting down".to_string());
        }
        if guard.child.is_some() {
            return Err("sidecar spawn refused: already running".to_string());
        }
        (guard.port, guard.data_dir.clone())
    };

    // Packaged-layout diagnostic: PyInstaller onedir needs _internal
    // beside melyron-backend(.exe). Log the resolved install layout
    // before spawn so a missing resource tree is distinguishable from
    // a slow/crashing backend in shell.log and CI smoke failures.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let sidecar = exe_dir.join(if cfg!(windows) {
                "melyron-backend.exe"
            } else {
                "melyron-backend"
            });
            let internal = exe_dir.join("_internal");
            log_line(
                &data_dir,
                &format!(
                    "packaged layout exe={} sidecar_exists={} internal_exists={}",
                    exe.display(),
                    sidecar.is_file(),
                    internal.is_dir()
                ),
            );
        }
    }

    let command = app
        .shell()
        .sidecar(SIDECAR_NAME)
        .map_err(|e| format!("sidecar {SIDECAR_NAME} not found: {e}"))?
        .env_clear()
        .envs(sanitized_sidecar_env())
        .env("ENVIRONMENT", "desktop")
        // Unbuffered so sidecar logs reach shell.log promptly instead
        // of sitting in a pipe buffer when the process dies; UTF-8 so
        // Windows code pages cannot mangle log lines / paths.
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONUTF8", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        // Run from the data dir: a stray .env in the inherited cwd
        // must not be picked up by settings, and relative paths land
        // in per-user data, never the install dir.
        .current_dir(data_dir.clone())
        .args([
            "serve".to_string(),
            "--data-dir".to_string(),
            data_dir.to_string_lossy().into_owned(),
            "--port".to_string(),
            port.to_string(),
        ]);

    let (mut rx, child) = command
        .spawn()
        .map_err(|e| format!("failed to spawn sidecar: {e}"))?;
    let child_pid = child.pid();

    // Recheck under the lock: shutdown (or a competing spawn) may
    // have won while the process was being created. A spawned child
    // that loses this race is killed immediately -- registering it
    // would either leak it past exit or orphan the running child.
    let generation = {
        let mutex = state_mutex(app);
        let mut guard = match mutex.lock() {
            Ok(guard) => guard,
            Err(_) => {
                let _ = child.kill();
                return Err("state lock poisoned".to_string());
            }
        };
        if guard.shutting_down || guard.child.is_some() {
            let reason = if guard.shutting_down {
                "app is shutting down"
            } else {
                "already running"
            };
            drop(guard);
            let _ = child.kill();
            return Err(format!("sidecar spawn refused: {reason}"));
        }
        guard.child = Some(child);
        guard.generation = guard.generation.wrapping_add(1);
        guard.generation
    };

    // Record the pid for orphan diagnosis. The shell deliberately
    // does NOT kill a recorded pid on next launch: a pid alone does
    // not prove the process is our sidecar (pid reuse), and killing
    // an unrelated process is worse than a leftover one. The NSIS
    // installer hooks kill the backend image tree before install /
    // uninstall instead.
    let _ = fs::write(data_dir.join("sidecar.pid"), child_pid.to_string());
    log_line(
        &data_dir,
        &format!("sidecar started pid={child_pid} port={port}"),
    );

    spawn_health_monitor(app.clone(), generation, port, data_dir.clone(), is_restart);

    let app_handle = app.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(line) | CommandEvent::Stderr(line) => {
                    let text = String::from_utf8_lossy(&line);
                    // Bind the guard in its own block and clone the
                    // data dir out; never borrow through a temporary
                    // guard in an if-let scrutinee (E0597).
                    let data_dir = {
                        let mutex = state_mutex(&app_handle);
                        let guard = mutex.lock().ok();
                        guard.map(|guard| guard.data_dir.clone())
                    };
                    if let Some(data_dir) = data_dir {
                        log_line(&data_dir, &format!("sidecar: {}", text.trim_end()));
                    }
                }
                CommandEvent::Terminated(payload) => {
                    let (should_restart, shutting_down, restarts_used, data_dir) = {
                        let mutex = state_mutex(&app_handle);
                        let guard = mutex.lock();
                        match guard {
                            Ok(mut guard) => {
                                // Only the current generation may clear
                                // the child handle / consume restart
                                // budget: a stale termination event
                                // must not orphan a newer sidecar.
                                let current = guard.generation == generation;
                                if current {
                                    guard.child = None;
                                }
                                let restart = current
                                    && !guard.shutting_down
                                    && guard.restarts < MAX_RESTARTS;
                                if restart {
                                    guard.restarts += 1;
                                }
                                (
                                    restart,
                                    guard.shutting_down,
                                    guard.restarts,
                                    guard.data_dir.clone(),
                                )
                            }
                            Err(_) => (false, true, 0, PathBuf::new()),
                        }
                    };
                    log_line(
                        &data_dir,
                        &format!(
                            "sidecar terminated code={:?}; restart={should_restart}",
                            payload.code
                        ),
                    );
                    if should_restart {
                        show_banner(
                            &app_handle,
                            &format!(
                                "The Melyron backend stopped and is restarting (attempt {restarts_used} of {MAX_RESTARTS})…"
                            ),
                        );
                        // Small backoff so a crash-on-start backend does
                        // not spin; the restart cap bounds the total.
                        // On its own thread so the async runtime is not
                        // blocked while waiting.
                        let restart_handle = app_handle.clone();
                        std::thread::spawn(move || {
                            std::thread::sleep(Duration::from_secs(2));
                            if let Err(error) = spawn_sidecar(&restart_handle, true) {
                                log_line(
                                    &data_dir,
                                    &format!("sidecar restart failed: {error}"),
                                );
                                show_banner(
                                    &restart_handle,
                                    &format!(
                                        "The Melyron backend could not restart. Logs: {}",
                                        data_dir.join("logs").display()
                                    ),
                                );
                            }
                        });
                    } else if !shutting_down {
                        // Budget exhausted: say so in the window, not
                        // just the log -- the app must not look alive
                        // with a permanently dead backend.
                        show_banner(
                            &app_handle,
                            &format!(
                                "The Melyron backend stopped and could not be restarted. Please reopen Melyron. Logs: {}",
                                data_dir.join("logs").display()
                            ),
                        );
                    }
                    break;
                }
                _ => {}
            }
        }
    });
    Ok(())
}

fn kill_sidecar(app: &AppHandle) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let mutex = state.0.clone();
    let child = match mutex.lock() {
        Ok(mut guard) => {
            guard.shutting_down = true;
            guard.child.take()
        }
        Err(_) => None,
    };
    if let Some(child) = child {
        // On Windows, terminate the whole tree (serve + worker/beat
        // children share the sidecar image) so no orphan keeps the
        // database or install files locked. The workers also have a
        // parent watchdog, but an installer / immediate relaunch
        // cannot wait for it to notice.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let _ = std::process::Command::new("taskkill")
                .args(["/F", "/T", "/PID", &child.pid().to_string()])
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
        let _ = child.kill();
    }
}

/// Initialization script: injected before any app code runs, on every
/// navigation. Sets the desktop API base, paints the startup splash
/// (once per session, until the shell hides it on health), defines
/// the banner helpers the shell evals, and neutralizes the shell
/// plugin's injected _blank click handler for external links so the
/// native new-window handler -- with its allowlist -- decides.
fn initialization_script(port: u16, spawn_error: Option<&str>) -> String {
    let spawn_error_js = match spawn_error {
        Some(message) => js_string_literal(message),
        None => "null".to_string(),
    };
    format!(
        r#"
window.__MELYRON_DESKTOP__ = {{ apiBaseUrl: "http://127.0.0.1:{port}" }};
(function () {{
  var SPLASH_ID = "melyron-splash";
  var BANNER_ID = "melyron-backend-banner";
  function splashDone() {{
    try {{ return sessionStorage.getItem("melyron-splash-done") === "1"; }}
    catch (e) {{ return false; }}
  }}
  function markSplashDone() {{
    try {{ sessionStorage.setItem("melyron-splash-done", "1"); }} catch (e) {{}}
  }}
  window.__melyronHideStartup = function () {{
    markSplashDone();
    var splash = document.getElementById(SPLASH_ID);
    if (splash) splash.remove();
    var banner = document.getElementById(BANNER_ID);
    if (banner) banner.remove();
  }};
  window.__melyronShowBanner = function (message) {{
    markSplashDone();
    var splash = document.getElementById(SPLASH_ID);
    if (splash) splash.remove();
    var banner = document.getElementById(BANNER_ID);
    if (!banner) {{
      banner = document.createElement("div");
      banner.id = BANNER_ID;
      banner.style.cssText =
        "position:fixed;inset:auto 12px 12px auto;max-width:min(520px,calc(100vw - 24px));padding:10px 36px 10px 14px;border:1px solid #F5E24A;border-radius:10px;" +
        "background:#0A0A09;color:#F5E24A;font-family:sans-serif;" +
        "font-size:14px;z-index:2147483647";
      (document.body || document.documentElement).appendChild(banner);
    }}
    banner.textContent = message;
    var close = document.createElement("button");
    close.textContent = "×";
    close.setAttribute("aria-label", "Dismiss");
    close.style.cssText = "position:absolute;top:2px;right:8px;background:none;border:0;color:inherit;font-size:18px;cursor:pointer";
    close.onclick = function () {{ banner.remove(); }};
    banner.appendChild(close);
  }};
  function showSplash() {{
    if (splashDone() || document.getElementById(SPLASH_ID)) return;
    var splash = document.createElement("div");
    splash.id = SPLASH_ID;
    splash.style.cssText =
      "position:fixed;inset:0;display:flex;flex-direction:column;" +
      "align-items:center;justify-content:center;gap:12px;" +
      "background:#0A0A09;color:#F5F2E8;font-family:sans-serif;" +
      "z-index:2147483647";
    var title = document.createElement("div");
    title.textContent = "Melyron";
    title.style.cssText = "font-size:32px;font-weight:700;letter-spacing:0.02em";
    var status = document.createElement("div");
    status.textContent = "Starting local backend…";
    status.style.cssText = "font-size:14px;color:#F5E24A";
    splash.appendChild(title);
    splash.appendChild(status);
    document.body.appendChild(splash);
  }}
  var spawnError = {spawn_error_js};
  function onReady() {{
    if (spawnError) window.__melyronShowBanner(spawnError);
    else showSplash();
  }}
  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", onReady, {{ once: true }});
  }} else {{
    onReady();
  }}
  document.addEventListener("click", function (event) {{
    var target = event.target;
    var anchor = target && target.closest ? target.closest("a[href]") : null;
    if (!anchor) return;
    if ((anchor.getAttribute("target") || "").toLowerCase() !== "_blank") return;
    var url;
    try {{ url = new URL(anchor.href); }} catch (e) {{ return; }}
    if (url.protocol === "http:" || url.protocol === "https:" ||
        url.protocol === "mailto:") {{
      if (url.hostname === "tauri.localhost" || url.hostname === "localhost") return;
      // Stop the shell plugin's bubble-phase click handler (which
      // would invoke a permission-denied shell open) without
      // preventDefault, so WebView2 raises the new-window request
      // that the Rust allowlist handles.
      event.stopPropagation();
    }}
  }}, true);
}})();
"#
    )
}

fn setup_app(app: &mut tauri::App) -> Result<(), String> {
    // Local (not roaming) app data: the database, storage and logs
    // are large and machine-bound; on Windows app_data_dir() is
    // %APPDATA% (roaming) while app_local_data_dir() is
    // %LOCALAPPDATA%. Secrets stay on this machine either way.
    let data_dir = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("cannot resolve app local data dir: {e}"))?;
    for sub in ["logs", "storage", "backups"] {
        fs::create_dir_all(data_dir.join(sub))
            .map_err(|e| format!("cannot create {}: {e}", data_dir.join(sub).display()))?;
    }

    let port = free_loopback_port().map_err(|e| format!("cannot pick a loopback port: {e}"))?;
    app.manage(AppState(Arc::new(Mutex::new(SidecarState {
        child: None,
        restarts: 0,
        shutting_down: false,
        port,
        data_dir: data_dir.clone(),
        generation: 0,
    }))));

    // Spawn before creating the window so the injected API base URL
    // (with the chosen port) is present via initialization_script
    // before any frontend module loads. A spawn failure is not fatal
    // here: the window still opens and the banner names the log
    // location instead of a silent blank app.
    let spawn_error = spawn_sidecar(app.handle(), false).err();
    if let Some(error) = &spawn_error {
        log_line(&data_dir, error);
    }
    let spawn_error_banner = spawn_error.as_ref().map(|error| {
        format!(
            "The Melyron backend could not start ({error}). Logs: {}",
            data_dir.join("logs").display()
        )
    });

    let init_script = initialization_script(port, spawn_error_banner.as_deref());
    let nav_app = app.handle().clone();
    let new_window_app = app.handle().clone();
    let window = WebviewWindowBuilder::new(
        &*app,
        "main",
        // Desktop starts in the workspace, not the marketing landing
        // page; the splash covers it until the backend is healthy.
        WebviewUrl::App("workspace.html".into()),
    )
    .title("Melyron")
    .inner_size(1280.0, 860.0)
    .min_inner_size(900.0, 600.0)
    // Visible immediately: the splash is the startup feedback, a
    // hidden window for up to HEALTH_TIMEOUT reads as a failed launch.
    .visible(true)
    // Equivalent of dragDropEnabled: false -- Tauri's native file
    // drop handler would swallow the HTML5 drag/drop the upload UI
    // relies on (notably on Windows).
    .disable_drag_drop_handler()
    .initialization_script(&init_script)
    .on_navigation(move |url| {
        if is_internal_url(url) {
            return true;
        }
        if is_allowlisted_external_url(url) {
            open_external(&nav_app, url);
        } else {
            log_denied_navigation(&nav_app, url);
        }
        false
    })
    .on_new_window(move |url, _features| {
        // window.open / target=_blank: allowlisted external URLs go
        // to the OS browser; no second webview window is ever created.
        if is_allowlisted_external_url(&url) {
            open_external(&new_window_app, &url);
        } else if !is_internal_url(&url) {
            log_denied_navigation(&new_window_app, &url);
        }
        NewWindowResponse::Deny
    })
    .build()
    .map_err(|e| format!("cannot create main window: {e}"))?;

    let _ = window.show();
    let _ = window.set_focus();
    Ok(())
}

pub fn run() {
    tauri::Builder::default()
        // Single instance must be registered first: a second launch
        // focuses the running window and exits before it can spawn a
        // competing sidecar against the same data dir.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.show();
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_shell::init())
        // Opener with its injected link handler off: external links
        // leave only through the navigation/new-window allowlist
        // above or the capability-scoped open_url permission.
        .plugin(
            tauri_plugin_opener::Builder::new()
                .open_js_links_on_click(false)
                .build(),
        )
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            if let Err(error) = setup_app(app) {
                // Never leave a sidecar running behind a failed
                // setup, and never fail silently: log it and show a
                // native dialog; dismissing it exits the app. The
                // dialog is non-blocking (blocking_show must not run
                // on the main thread), so setup returns Ok and the
                // event loop stays alive until the user dismisses it.
                let handle = app.handle().clone();
                kill_sidecar(&handle);
                let logs_hint = match state_data_dir(&handle) {
                    Some(data_dir) => {
                        log_line(&data_dir, &format!("setup failed: {error}"));
                        format!("\n\nLogs: {}", data_dir.join("logs").display())
                    }
                    None => {
                        eprintln!("[melyron-desktop] setup failed: {error}");
                        String::new()
                    }
                };
                let exit_handle = handle.clone();
                handle
                    .dialog()
                    .message(format!("Melyron could not start.\n\n{error}{logs_hint}"))
                    .title("Melyron")
                    .kind(MessageDialogKind::Error)
                    .show(move |_| exit_handle.exit(1));
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Melyron desktop")
        .run(|app_handle, event| {
            if let RunEvent::Exit = event {
                kill_sidecar(app_handle);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(value: &str) -> Url {
        Url::parse(value).expect("test url parses")
    }

    #[test]
    fn external_allowlist_accepts_kaggle_colab_mailto() {
        assert!(is_allowlisted_external_url(&url(
            "https://www.kaggle.com/code/user/notebook"
        )));
        assert!(is_allowlisted_external_url(&url(
            "https://kaggle.com/settings/account"
        )));
        assert!(is_allowlisted_external_url(&url(
            "https://colab.research.google.com/drive/abc"
        )));
        assert!(is_allowlisted_external_url(&url(
            "mailto:support@example.com?subject=Hi"
        )));
    }

    #[test]
    fn external_allowlist_rejects_everything_else() {
        for value in [
            "https://example.com/",
            "http://www.kaggle.com/code",
            "https://www.kaggle.com.evil.example/code",
            "https://user:pass@www.kaggle.com/code",
            "https://www.kaggle.com:8443/code",
            "https://drive.google.com/file/d/abc",
            "https://accounts.google.com/o/oauth2/auth",
            "file:///etc/passwd",
            "mailto:not-an-address",
            "mailto:a@b",
            "mailto:a%0ab@example.com",
            "tel:+123456",
        ] {
            assert!(
                !is_allowlisted_external_url(&url(value)),
                "must reject {value}"
            );
        }
    }

    #[test]
    fn internal_navigation_stays_in_app() {
        assert!(is_internal_url(&url(
            "https://tauri.localhost/workspace.html"
        )));
        assert!(is_internal_url(&url("http://tauri.localhost/login.html")));
        assert!(is_internal_url(&url("tauri://localhost/workspace.html")));
        assert!(is_internal_url(&url("about:blank")));
        assert!(!is_internal_url(&url("https://www.kaggle.com/code")));
        assert!(!is_internal_url(&url("http://127.0.0.1:8100/health")));
    }

    #[test]
    fn health_body_is_validated() {
        let ok = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 38\r\n\r\n{\"status\":\"healthy\",\"version\":\"0.1.0\"}";
        assert!(health_response_ok(ok));
        // Foreign process on the port: 200 but wrong body.
        let foreign = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}";
        assert!(!health_response_ok(foreign));
        let unhealthy = b"HTTP/1.1 503 Service Unavailable\r\n\r\n{\"status\":\"healthy\",\"version\":\"0.1.0\"}";
        assert!(!health_response_ok(unhealthy));
        let chunked = b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n25\r\n{\"status\": \"healthy\", \"version\": \"1\"}\r\n0\r\n\r\n";
        assert!(health_response_ok(chunked));
    }

    #[test]
    fn env_sanitization_drops_python_and_profile_overrides() {
        for key in [
            "PYTHONPATH",
            "PYTHONHOME",
            "PythonStartup",
            "DATABASE_URL",
            "database_url",
            "SECRET_KEY",
            "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
            "CORS_ORIGINS",
            "ENVIRONMENT",
            "CELERY_BROKER_URL",
            "VIRTUAL_ENV",
        ] {
            assert!(is_sanitized_env_key(key), "must drop {key}");
        }
        for key in [
            "PATH",
            "SystemRoot",
            "TEMP",
            "USERPROFILE",
            "HTTPS_PROXY",
            "LANG",
        ] {
            assert!(!is_sanitized_env_key(key), "must keep {key}");
        }
    }

    #[test]
    fn js_string_literal_escapes_quotes_and_markup() {
        assert_eq!(
            js_string_literal("a'b\\c</script>"),
            "'a\\'b\\\\c\\u003c/script>'"
        );
    }
}
