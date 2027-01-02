//! Melyron desktop shell.
//!
//! Owns exactly one child process: the `melyron-backend` sidecar
//! (FastAPI + Celery worker supervisor, packaged with PyInstaller; see
//! docs/desktop-architecture.md). The shell picks a free loopback port,
//! spawns the sidecar with explicit --data-dir and --port arguments and
//! a sanitized environment, injects the API base URL into the webview
//! before any app code runs, shows a visible splash over
//! workspace.html until GET /health returns a signed proof for this
//! launch (per-launch secret + instance id, see below), and
//! kills the sidecar on exit. A sidecar that proved healthy and
//! then stops answering signed health probes is treated as hung
//! and replaced through the same capped restart path. Automatic
//! restarts are capped so a crashing backend cannot loop forever;
//! the budget resets only after
//! a sustained healthy period, and a banner explains restart /
//! exhausted-budget states instead of leaving a silently dead app. If
//! the old port is busy at restart time (a foreign process or an
//! orphaned worker grabbed it), the restart picks a fresh port and
//! reinjects the API base into the frontend, reloading it in place so
//! the baked-in initialization script cannot resurrect the dead port.
//!
//! Per-launch credentials: the shell generates a fresh launch
//! secret and instance id for every app launch, passes them to the
//! sidecar via its environment, and injects the secret into the
//! webview in memory only. The sidecar requires the secret for
//! desktop-session (forgeable loopback headers alone no longer
//! mint a session for another local user) and signs health
//! responses with it (HMAC over a fresh shell nonce), so a foreign
//! process or a previous launch's orphan on the port is never
//! mistaken for this launch's backend. Neither value is logged or
//! written to disk; a sidecar restart within the same app launch
//! reuses the pair, the next app launch rotates both.
//!
//! Single instance: a second launch focuses the running window
//! instead of spawning a second sidecar against the same data dir.
//!
//! Shutdown policy (Batch 03): closing the window stops the
//! sidecar tree -- work does not continue in the background. When
//! the signed health body reports active work (training runs,
//! dataset imports, benchmarks), the close is intercepted and a
//! native dialog warns that closing stops it and it may not
//! resume; no active work (or an unreachable/dead backend, which
//! must never trap the user) closes immediately. A confirmed
//! close first asks the sidecar to shut down gracefully
//! (POST /health/shutdown with the per-launch secret: API drains,
//! supervisor stops worker/beat children in order), waits a
//! bounded grace for the process to exit, and only then
//! force-kills the tree, so no orphan survives either path. Hung
//! recovery stays force-only. Windows logoff/shutdown arrives as
//! the same window close request; if the user does not answer the
//! dialog, Windows eventually force-terminates the app and crash
//! recovery reconciles the interrupted work on next launch --
//! the shell cannot (and must not) block logoff indefinitely.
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
use tauri::{
    AppHandle, Manager, RunEvent, Url, WebviewUrl, WebviewWindowBuilder, WindowEvent,
};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
use tauri_plugin_opener::OpenerExt;
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

use hmac::{Hmac, Mac};
use sha2::Sha256;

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
/// Continuous unhealthy time, after the sidecar has already proven
/// healthy in this generation, before it is treated as hung and
/// replaced. A live-but-unresponsive sidecar never fires the
/// termination handler, so without this the app sat behind a banner
/// forever with a dead backend holding the database. Sixty seconds
/// of failed signed probes (each probe itself time-boxed) is far
/// beyond a training-saturated laptop delaying a trivial health
/// response, and recovery spends the same capped restart budget as
/// a crash, so a repeatedly hanging backend cannot loop forever.
/// Startup is excluded (ever-healthy required): killing a sidecar
/// mid-migration on a slow first launch would be worse than waiting.
const HUNG_HEALTH_TIMEOUT: Duration = Duration::from_secs(60);

/// Consecutive failed probes also required for hung recovery, so
/// a wall-clock jump the monotonic clock absorbed (laptop suspend
/// between probes) cannot condemn a sidecar on one post-wake probe:
/// it must keep failing, awake, probe after probe.
const HUNG_MIN_FAILED_PROBES: u32 = 6;

/// Whether a sidecar generation is due hung recovery: it proved
/// healthy at least once, then stayed unhealthy continuously for
/// the full hung timeout across repeated failed probes.
fn hung_recovery_due(
    ever_healthy: bool,
    unhealthy_for: Duration,
    failed_probes: u32,
) -> bool {
    ever_healthy
        && unhealthy_for >= HUNG_HEALTH_TIMEOUT
        && failed_probes >= HUNG_MIN_FAILED_PROBES
}
/// Sanitized active-work counts from the signed desktop health
/// body (backend app.services.desktop_active_work). Counts only:
/// the shell needs "is anything running, and roughly what", never
/// ids or names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveWork {
    runs: u32,
    imports: u32,
    benchmarks: u32,
    total: u32,
}

/// What a window close request should do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CloseDecision {
    /// Close now: already confirmed, nothing active, or the
    /// backend could not be probed (dead/hung/unknown counts must
    /// never trap the user in the app).
    Allow,
    /// A close probe/dialog is already in flight; prevent this
    /// request silently instead of stacking dialogs.
    Wait,
    /// Active work would be stopped: warn before closing.
    Prompt(ActiveWork),
}

fn close_decision(
    confirmed: bool,
    prompt_open: bool,
    probe: Option<ActiveWork>,
) -> CloseDecision {
    if confirmed {
        return CloseDecision::Allow;
    }
    if prompt_open {
        return CloseDecision::Wait;
    }
    match probe {
        Some(work) if work.total > 0 => CloseDecision::Prompt(work),
        _ => CloseDecision::Allow,
    }
}

/// Native-dialog text for closing over active work. Says plainly
/// that the work stops and may not resume; never claims it keeps
/// running in the background.
fn close_warning_message(work: ActiveWork) -> String {
    fn part(count: u32, singular: &str, plural: &str) -> Option<String> {
        match count {
            0 => None,
            1 => Some(format!("1 {singular}")),
            n => Some(format!("{n} {plural}")),
        }
    }
    let parts: Vec<String> = [
        part(work.runs, "training run", "training runs"),
        part(work.imports, "dataset import", "dataset imports"),
        part(
            work.benchmarks,
            "feature-selection benchmark",
            "feature-selection benchmarks",
        ),
    ]
    .into_iter()
    .flatten()
    .collect();
    format!(
        "Work is still in progress: {}.\n\nClosing Melyron now will stop it. \
         It will not keep running in the background, and it may not resume \
         when you reopen Melyron.",
        parts.join(", ")
    )
}

const SIDECAR_NAME: &str = "melyron-backend";

struct SidecarState {
    child: Option<CommandChild>,
    restarts: u32,
    shutting_down: bool,
    /// User confirmed closing despite active work (or no warning
    /// was needed): the next CloseRequested is allowed through.
    close_confirmed: bool,
    /// A close probe/dialog is already in flight: further close
    /// requests are prevented silently instead of stacking dialogs.
    close_prompt_open: bool,
    port: u16,
    /// Port the frontend was last injected with. Differs from `port`
    /// after a busy-port restart until the health monitor reinjects
    /// the new API base and reloads the page.
    frontend_port: u16,
    data_dir: PathBuf,
    /// Incremented on every spawn so a health monitor belonging to a
    /// previous sidecar generation can tell it is stale and exit.
    generation: u64,
    /// Per-launch credentials generated once per app launch (see
    /// module docs). Never logged or persisted.
    launch_secret: String,
    instance_id: String,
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
/// the sidecar loses it, it exits and the restart path probes the old
/// port: still bindable means retry it (no frontend reload), busy
/// means pick a fresh port here and reinject/reload the frontend (see
/// spawn_sidecar / maybe_reinject_frontend). Health validation checks
/// the response body, so a foreign process that grabbed the port is
/// not mistaken for our backend in the meantime.
fn free_loopback_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Fresh OS-random hex token. Failure is fatal to setup: falling
/// back to a predictable secret would silently reopen the
/// forgeable-header hole this exists to close.
fn random_hex(bytes: usize) -> Result<String, String> {
    let mut buffer = vec![0u8; bytes];
    getrandom::fill(&mut buffer)
        .map_err(|error| format!("cannot generate launch credentials: {error}"))?;
    Ok(hex_encode(&buffer))
}

/// (launch secret, instance id) for one app launch: 32-byte secret
/// (64 hex chars), 16-byte instance id (32 hex chars).
fn generate_launch_credentials() -> Result<(String, String), String> {
    Ok((random_hex(32)?, random_hex(16)?))
}

/// Expected health proof for one probe nonce. Mirrors
/// backend/app/services/desktop_launch.py exactly.
fn health_proof(launch_secret: &str, instance_id: &str, nonce: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(launch_secret.as_bytes())
        .expect("HMAC accepts any key length");
    mac.update(format!("melyron-health-v1:{instance_id}:{nonce}").as_bytes());
    hex_encode(&mac.finalize().into_bytes())
}

/// Whether nothing currently holds `port` on loopback. A false
/// positive is possible while the previous sidecar's sockets drain
/// (TIME_WAIT without SO_REUSEADDR on the probe); the restart path
/// retries the probe briefly, and switching ports unnecessarily only
/// costs one in-place frontend reload, whereas retrying a truly busy
/// port would crash-loop the sidecar until the restart budget ends.
fn port_is_bindable(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// Bound shell.log growth (sidecar stdout/stderr land here): rotate
/// to shell.log.1 past ~5 MB, keeping one previous file.
const LOG_ROTATE_BYTES: u64 = 5 * 1024 * 1024;

struct CachedLog {
    path: PathBuf,
    file: fs::File,
    /// Tracked in memory so rotation needs no metadata syscall per
    /// line; seeded from the file length on (re)open.
    len: u64,
}

/// The open shell.log handle, cached across lines. Sidecar output
/// arrives line by line, so creating the logs dir, stat-ing for
/// rotation, and opening/closing the file on every line was several
/// syscalls of pure overhead per line (worst on Windows). The cache
/// is dropped and the file reopened only on rotation, a path change,
/// or a write error, which is also when the directory is (re)created.
/// Writes stay unbuffered so a crash does not lose the last lines.
static LOG_CACHE: Mutex<Option<CachedLog>> = Mutex::new(None);

fn open_log_file(logs_dir: &Path, log_path: &Path) -> Option<CachedLog> {
    fs::create_dir_all(logs_dir).ok()?;
    if let Ok(meta) = fs::metadata(log_path) {
        if meta.len() > LOG_ROTATE_BYTES {
            // Windows rename fails when the destination exists, so
            // drop the previous rotation first or rotation silently
            // never happens and shell.log grows unbounded.
            let _ = fs::remove_file(logs_dir.join("shell.log.1"));
            let _ = fs::rename(log_path, logs_dir.join("shell.log.1"));
        }
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .ok()?;
    let len = file.metadata().map(|meta| meta.len()).unwrap_or(0);
    Some(CachedLog {
        path: log_path.to_path_buf(),
        file,
        len,
    })
}

fn log_line(data_dir: &Path, message: &str) {
    let logs_dir = data_dir.join("logs");
    let log_path = logs_dir.join("shell.log");
    // Keep logging through a poisoned lock: the cached handle is
    // still usable, and losing shell.log helps nobody.
    let mut cache = LOG_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let needs_open = match cache.as_ref() {
        Some(cached) => cached.path != log_path || cached.len > LOG_ROTATE_BYTES,
        None => true,
    };
    if needs_open {
        // Drop first so rotation can rename the old file (Windows
        // will not rename a file this process still holds open
        // without delete sharing on every path).
        *cache = None;
        *cache = open_log_file(&logs_dir, &log_path);
    }
    let write_failed = match cache.as_mut() {
        Some(cached) => match writeln!(cached.file, "{message}") {
            Ok(()) => {
                cached.len += message.len() as u64 + 1;
                false
            }
            Err(_) => true,
        },
        None => false,
    };
    if write_failed {
        // Force a reopen (and directory recreate) on the next line
        // instead of writing into a broken handle forever.
        *cache = None;
    }
    drop(cache);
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

/// Validate a raw /health response: HTTP 200, the expected JSON
/// body, this launch's instance id, and the HMAC proof for the
/// nonce this probe sent. Status/body alone would accept any
/// foreign process (or a previous launch's orphan) that won the
/// port race; the proof cannot be forged without the launch
/// secret and cannot be replayed against a fresh nonce.
fn health_response_ok(response: &[u8], expected_instance_id: &str, expected_proof: &str) -> bool {
    health_response_body(response, expected_instance_id, expected_proof).is_some()
}

/// Validated, whitespace-compacted health body, or None. The body
/// is only trusted after the instance id + HMAC proof check, so
/// active-work counts parsed from it cannot be forged by a foreign
/// process on the port.
fn health_response_body(
    response: &[u8],
    expected_instance_id: &str,
    expected_proof: &str,
) -> Option<String> {
    let text = String::from_utf8_lossy(response);
    let (head, body) = match text.split_once("\r\n\r\n") {
        Some(parts) => parts,
        None => match text.split_once("\n\n") {
            Some(parts) => parts,
            None => return None,
        },
    };
    let status_line = head.lines().next().unwrap_or_default();
    let status_ok =
        status_line.starts_with("HTTP/1.1 200") || status_line.starts_with("HTTP/1.0 200");
    if !status_ok {
        return None;
    }
    let body_bytes: Vec<u8> = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        match decode_chunked(body.as_bytes()) {
            Some(decoded) => decoded,
            None => return None,
        }
    } else {
        body.as_bytes().to_vec()
    };
    let compact: String = String::from_utf8_lossy(&body_bytes)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let valid = compact.contains("\"status\":\"healthy\"")
        && compact.contains("\"version\":")
        && compact.contains(&format!("\"instance_id\":\"{expected_instance_id}\""))
        && compact.contains(&format!("\"proof\":\"{expected_proof}\""));
    if valid {
        Some(compact)
    } else {
        None
    }
}

/// Parse the sanitized active-work counts out of a validated,
/// compacted health body. Missing/malformed/inconsistent counts
/// read as unknown (None): the close path then closes without
/// warning rather than trapping the user on a parse failure.
fn parse_active_work(compact_body: &str) -> Option<ActiveWork> {
    let start = compact_body.find("\"active_work\":{")?;
    let section = &compact_body[start..];
    let end = section.find('}')?;
    let section = &section[..end];
    let field = |name: &str| -> Option<u32> {
        let needle = format!("\"{name}\":");
        let at = section.find(&needle)? + needle.len();
        let digits: String = section[at..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if digits.is_empty() {
            return None;
        }
        digits.parse().ok()
    };
    let work = ActiveWork {
        runs: field("runs")?,
        imports: field("imports")?,
        benchmarks: field("benchmarks")?,
        total: field("total")?,
    };
    if work.total != work.runs + work.imports + work.benchmarks {
        return None;
    }
    Some(work)
}

/// One plain-HTTP health probe against the sidecar. No HTTP client
/// dependency for a single loopback GET. Each probe carries a
/// fresh random nonce; the response must prove possession of this
/// launch's secret for exactly that nonce.
fn health_ok(port: u16, launch_secret: &str, instance_id: &str) -> bool {
    health_body(port, launch_secret, instance_id).is_some()
}

/// One signed health probe returning the validated compact body.
/// None on any transport/identity failure: callers treat that as
/// "backend unreachable or not ours", never as proof of no work
/// beyond the close path's documented close-anyway policy.
fn health_body(port: u16, launch_secret: &str, instance_id: &str) -> Option<String> {
    let nonce = random_hex(16).ok()?;
    let expected_proof = health_proof(launch_secret, instance_id, &nonce);
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let request = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Melyron-Health-Nonce: {nonce}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).ok()?;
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
    health_response_body(&response, instance_id, &expected_proof)
}

/// Active-work counts for the close warning, from one signed
/// health probe. None = unknown (backend dead/hung, counts
/// omitted): the close decision closes without warning.
fn probe_active_work(
    port: u16,
    launch_secret: &str,
    instance_id: &str,
) -> Option<ActiveWork> {
    let body = health_body(port, launch_secret, instance_id)?;
    parse_active_work(&body)
}

/// Ask the sidecar to shut down gracefully (Batch 03): POST
/// /health/shutdown with the per-launch secret. True only on the
/// backend's 202; any failure means the caller force-kills after
/// its bounded grace instead of waiting in vain. This replaces
/// taskkill-without-/F, which posts WM_CLOSE to top-level windows
/// the sidecar tree does not have (CREATE_NO_WINDOW children), so
/// it would never reach the backend.
fn request_graceful_shutdown(port: u16, launch_secret: &str) -> bool {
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
        "POST /health/shutdown HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
         X-Melyron-Desktop-Launch-Secret: {launch_secret}\r\n\
         Content-Length: 0\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = Vec::with_capacity(256);
    let mut buf = [0u8; 512];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                response.extend_from_slice(&buf[..n]);
                if response.len() > 4096 {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let text = String::from_utf8_lossy(&response);
    let status_line = text.lines().next().unwrap_or_default();
    status_line.starts_with("HTTP/1.1 202") || status_line.starts_with("HTTP/1.0 202")
}

/// Whether a pid still exists. Used only to bound the graceful
/// shutdown wait; a wrong answer degrades to the force-kill path,
/// never to an orphan (the tree kill runs regardless).
fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        match std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            Ok(output) => {
                String::from_utf8_lossy(&output.stdout)
                    .contains(&format!("\",\"{pid}\",\""))
            }
            Err(_) => false,
        }
    }
    #[cfg(not(windows))]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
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
    if upper.starts_with("PYTHON")
        || upper.starts_with("MELYRON_DESKTOP_")
        || upper.starts_with("WEBVIEW2_")
        || upper.starts_with("JWT_")
        || upper.ends_with("_ENCRYPTION_KEY")
    {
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
            | "LD_PRELOAD"
            | "DYLD_INSERT_LIBRARIES"
            | "SSL_CERT_FILE"
            | "REQUESTS_CA_BUNDLE"
            | "OPENSSL_CONF"
            | "REQUIRE_SIGNED_ARTIFACTS"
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

/// Eval on the main window; false when the window does not exist yet
/// or the eval was rejected, so callers that must not lose the script
/// (frontend reinjection) can retry instead of assuming it landed.
fn eval_on_main(app: &AppHandle, script: &str) -> bool {
    match app.get_webview_window("main") {
        Some(window) => window.eval(script).is_ok(),
        None => false,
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

/// Script that points the frontend at a replacement backend port.
/// The override is stored in sessionStorage *before* reloading
/// because the initialization script (baked with the original port at
/// window creation) reruns on every navigation and would otherwise
/// resurrect the dead port; it reads this override first. The reload
/// is in place, so the current route survives, and it only happens
/// when the override verifiably stuck -- otherwise the live
/// `__MELYRON_DESKTOP__` update is kept and a reload that would
/// revert the port is skipped.
fn api_reinject_script(port: u16) -> String {
    // The launch secret survives the port swap in memory only; it
    // is deliberately never written to sessionStorage (the baked
    // initialization script re-injects it after the reload).
    format!(
        r#"(function(){{var url='http://127.0.0.1:{port}';var stored=false;try{{sessionStorage.setItem('melyron-api-base-url',url);stored=sessionStorage.getItem('melyron-api-base-url')===url;}}catch(e){{}}var prev=window.__MELYRON_DESKTOP__||{{}};window.__MELYRON_DESKTOP__={{apiBaseUrl:url,launchSecret:prev.launchSecret}};if(stored)window.location.reload();}})();"#
    )
}

/// After a busy-port restart, reinject the new API base into the
/// frontend and reload it. No-op while the frontend already has this
/// generation's port; retries on later health ticks if the window is
/// not there yet, and marks the frontend updated only once the eval
/// was accepted so a reload loop cannot start.
fn maybe_reinject_frontend(app: &AppHandle, generation: u64, port: u16, data_dir: &Path) {
    let needs_reinject = {
        let mutex = state_mutex(app);
        let locked = mutex.lock();
        match locked {
            Ok(guard) => {
                guard.generation == generation
                    && guard.child.is_some()
                    && !guard.shutting_down
                    && guard.frontend_port != port
            }
            Err(_) => false,
        }
    };
    if !needs_reinject || !eval_on_main(app, &api_reinject_script(port)) {
        return;
    }
    let mutex = state_mutex(app);
    let locked = mutex.lock();
    if let Ok(mut guard) = locked {
        if guard.generation == generation && guard.port == port {
            guard.frontend_port = port;
        }
    }
    log_line(
        data_dir,
        &format!("frontend reinjected with backend port {port} and reloading"),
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
///
/// `initial_banner` is the restart message already shown by the
/// termination handler. It is re-evaled verbatim while the new
/// sidecar starts -- never overwritten by the generic
/// not-responding text -- and only escalates to a distinct
/// did-not-restart message once HEALTH_TIMEOUT passes, so a user who
/// dismissed the restart message is not nagged with it again but
/// still sees the escalation.
fn spawn_health_monitor(
    app: AppHandle,
    generation: u64,
    port: u16,
    data_dir: PathBuf,
    initial_banner: Option<String>,
    launch_secret: String,
    instance_id: String,
) {
    std::thread::spawn(move || {
        let mut healthy_since: Option<Instant> = None;
        let mut unhealthy_since: Option<Instant> = None;
        // Hung recovery only for a generation that already proved
        // healthy; a slow first start (migrations) is never killed.
        let mut ever_healthy = false;
        let mut failed_probes: u32 = 0;
        let mut banner_message = initial_banner;
        let mut banner_escalated = false;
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
            // Busy-port restart: get the frontend onto this
            // generation's port before anything else, even while the
            // sidecar is still starting.
            maybe_reinject_frontend(&app, generation, port, &data_dir);
            if health_ok(port, &launch_secret, &instance_id) {
                ever_healthy = true;
                failed_probes = 0;
                if healthy_since.is_none() {
                    healthy_since = Some(Instant::now());
                    unhealthy_since = None;
                    banner_message = None;
                    banner_escalated = false;
                    log_line(&data_dir, "sidecar healthy");
                }
                // Re-eval for a few seconds (the first eval can land
                // before the page and its splash have loaded), then
                // periodically: a later reload must not resurrect a
                // stale banner, and recovery must clear any banner
                // dismissal so the next incident shows again.
                if tick % 5 == 0
                    || healthy_since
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
                failed_probes = failed_probes.saturating_add(1);
                let since = *unhealthy_since.get_or_insert_with(Instant::now);
                if hung_recovery_due(ever_healthy, since.elapsed(), failed_probes)
                    && recover_hung_sidecar(&app, generation, &data_dir)
                {
                    // This generation is fenced and being replaced;
                    // its monitor must not keep probing or banner.
                    return;
                }
                if since.elapsed() >= HEALTH_TIMEOUT && !banner_escalated {
                    banner_escalated = true;
                    let message = if banner_message.is_some() {
                        format!(
                            "The Melyron backend did not restart yet. Logs: {}",
                            data_dir.join("logs").display()
                        )
                    } else {
                        format!(
                            "The Melyron backend did not start yet. Logs: {}",
                            data_dir.join("logs").display()
                        )
                    };
                    show_banner(&app, &message);
                    banner_message = Some(message);
                } else if let Some(message) = &banner_message {
                    // Re-eval the *same* message so a reload recovers
                    // it; the page suppresses it if the user already
                    // dismissed exactly this text.
                    if tick % 5 == 0 {
                        show_banner(&app, message);
                    }
                }
            }
            tick = tick.wrapping_add(1);
            // Stable health: probe every 5s, not 1Hz forever (CPU +
            // access-log flood while training saturates the laptop).
            let stable = healthy_since
                .map(|since| since.elapsed() >= STABLE_HEALTH_RESET)
                .unwrap_or(false);
            std::thread::sleep(Duration::from_secs(if stable { 5 } else { 1 }));
        }
    });
}

/// Spawn the sidecar and wire its termination into the restart policy.
/// The sidecar receives only the data dir and port as arguments; it
/// derives DATABASE_URL / STORAGE_DIR / broker URLs from the data dir
/// (backend/desktop.env.example documents the profile). No secrets are
/// passed on the command line: the per-launch secret/instance id go
/// through the environment (inherited copies are sanitized out
/// first, so a preset value can never substitute a known secret),
/// and the inherited environment is sanitized so shell variables
/// cannot override the desktop profile.
/// `restart_banner` is Some(message) on the restart path: the message
/// already shown to the user, handed to the health monitor so it is
/// preserved (not overwritten) while the new sidecar starts. A
/// restart also re-probes the old port and switches to a fresh one
/// when it is busy; the initial spawn trusts the just-picked port.
fn spawn_sidecar(app: &AppHandle, restart_banner: Option<String>) -> Result<(), String> {
    let is_restart = restart_banner.is_some();
    let (mut port, data_dir, launch_secret, instance_id) = {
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
        (
            guard.port,
            guard.data_dir.clone(),
            guard.launch_secret.clone(),
            guard.instance_id.clone(),
        )
    };

    if is_restart {
        // The previous sidecar may have lost its port to a foreign
        // process, or an orphaned worker may still hold it; retrying
        // that port would just crash-loop. Probe briefly first so a
        // still-draining socket gets a chance to release and the
        // common restart keeps its port (and needs no reload).
        let mut busy = true;
        for attempt in 0..4 {
            if port_is_bindable(port) {
                busy = false;
                break;
            }
            if attempt < 3 {
                std::thread::sleep(Duration::from_millis(250));
            }
        }
        if busy {
            let new_port = free_loopback_port()
                .map_err(|e| format!("cannot pick a replacement loopback port: {e}"))?;
            if new_port != port {
                // Recheck under the lock: shutdown or a competing
                // spawn may have won during the probe. Only
                // `port` changes here; `frontend_port` stays on the
                // old value until the health monitor reinjects and
                // reloads the frontend onto the new port.
                let mutex = state_mutex(app);
                let mut guard = mutex.lock().map_err(|_| "state lock poisoned")?;
                if guard.shutting_down || guard.child.is_some() || guard.port != port {
                    return Err(
                        "sidecar spawn refused: state changed during port probe".to_string()
                    );
                }
                guard.port = new_port;
                drop(guard);
                log_line(
                    &data_dir,
                    &format!(
                        "backend port {port} is busy on restart; switching to {new_port}"
                    ),
                );
                port = new_port;
            }
        }
    }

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
        .env("MELYRON_DESKTOP_LAUNCH_SECRET", launch_secret.clone())
        .env("MELYRON_DESKTOP_INSTANCE_ID", instance_id.clone())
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

    spawn_health_monitor(
        app.clone(),
        generation,
        port,
        data_dir.clone(),
        restart_banner,
        launch_secret,
        instance_id,
    );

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
                    let (should_restart, shutting_down, current_generation, restarts_used, data_dir) = {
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
                                    current,
                                    guard.restarts,
                                    guard.data_dir.clone(),
                                )
                            }
                            Err(_) => (false, true, false, 0, PathBuf::new()),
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
                        let restart_message = format!(
                            "The Melyron backend stopped and is restarting (attempt {restarts_used} of {MAX_RESTARTS})…"
                        );
                        show_banner(&app_handle, &restart_message);
                        // Small backoff so a crash-on-start backend does
                        // not spin; the restart cap bounds the total.
                        // On its own thread so the async runtime is not
                        // blocked while waiting.
                        let restart_handle = app_handle.clone();
                        std::thread::spawn(move || {
                            std::thread::sleep(Duration::from_secs(2));
                            if let Err(error) =
                                spawn_sidecar(&restart_handle, Some(restart_message))
                            {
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
                    } else if current_generation && !shutting_down {
                        // Budget exhausted: say so in the window, not
                        // A stale termination (hung-recovery kill of a
                        // fenced generation) must not flash this banner
                        // over the restarting message.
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

/// Bounded wait for the sidecar to exit after a graceful
/// shutdown request: API drain (5s backend cap) plus supervisor
/// child teardown. Past this the tree is force-killed.
const GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(10);

fn kill_sidecar(app: &AppHandle) {
    let Some(state) = app.try_state::<AppState>() else {
        return;
    };
    let mutex = state.0.clone();
    let (child, port, launch_secret, data_dir) = match mutex.lock() {
        Ok(mut guard) => {
            guard.shutting_down = true;
            (
                guard.child.take(),
                guard.port,
                guard.launch_secret.clone(),
                guard.data_dir.clone(),
            )
        }
        Err(_) => (None, 0, String::new(), PathBuf::new()),
    };
    let Some(child) = child else {
        return;
    };
    // Graceful first (Batch 03): signed shutdown request, bounded
    // wait for the process to exit on its own (API drain +
    // supervisor stops worker/beat in order + lock released),
    // force-kill only as the last resort. A sidecar that is dead,
    // hung, or too old to answer falls straight through to the
    // force path, so close never waits on a shutdown that will
    // not happen. Hung recovery does not use this path: it
    // force-kills immediately via kill_child_tree.
    let pid = child.pid();
    if request_graceful_shutdown(port, &launch_secret) {
        log_line(
            &data_dir,
            "graceful sidecar shutdown requested; waiting for exit",
        );
        let deadline = Instant::now() + GRACEFUL_SHUTDOWN_TIMEOUT;
        while Instant::now() < deadline && pid_alive(pid) {
            std::thread::sleep(Duration::from_millis(200));
        }
        if !pid_alive(pid) {
            log_line(&data_dir, "sidecar exited gracefully");
            // Reap any straggler children the supervisor could not
            // stop; the tree kill is a no-op for a dead pid.
            kill_child_tree(child);
            return;
        }
        log_line(
            &data_dir,
            "sidecar did not exit within graceful timeout; force-killing tree",
        );
    }
    kill_child_tree(child);
}

/// Kill one sidecar child and, on Windows, its whole tree (serve +
/// worker/beat children share the sidecar image) so no orphan keeps
/// the database or install files locked. The workers also have a
/// parent watchdog, but an installer / immediate relaunch / hung
/// replacement cannot wait for it to notice.
fn kill_child_tree(child: CommandChild) {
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

/// Replace a hung-but-alive sidecar generation. Claims the restart
/// under the state lock (only the current generation, not shutting
/// down, child still registered), fences the old generation by
/// incrementing it so the killed child's termination event and its
/// health monitor both read as stale and cannot double-count the
/// restart budget or double-spawn, then kills the tree outside the
/// lock and respawns through the normal restart path (busy-port
/// probe + frontend reinjection included). Spends the same capped
/// budget as a crash; with the budget exhausted the hung child is
/// still killed (it holds the database locks) and the banner says
/// to reopen. Returns true when this call claimed the generation.
fn recover_hung_sidecar(app: &AppHandle, generation: u64, data_dir: &Path) -> bool {
    let (child, restarts_used, budget_left) = {
        let mutex = state_mutex(app);
        let locked = mutex.lock();
        match locked {
            Ok(mut guard) => {
                if guard.generation != generation
                    || guard.shutting_down
                    || guard.child.is_none()
                {
                    return false;
                }
                let budget_left = guard.restarts < MAX_RESTARTS;
                if budget_left {
                    guard.restarts += 1;
                }
                guard.generation = guard.generation.wrapping_add(1);
                (guard.child.take(), guard.restarts, budget_left)
            }
            Err(_) => return false,
        }
    };
    log_line(
        data_dir,
        &format!(
            "sidecar hung (no signed health for {}s after being healthy); \
             replacing it, restart={budget_left}",
            HUNG_HEALTH_TIMEOUT.as_secs()
        ),
    );
    if let Some(child) = child {
        kill_child_tree(child);
    }
    if budget_left {
        let restart_message = format!(
            "The Melyron backend stopped responding and is restarting (attempt {restarts_used} of {MAX_RESTARTS})…"
        );
        show_banner(app, &restart_message);
        let restart_handle = app.clone();
        let restart_data_dir = data_dir.to_path_buf();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(2));
            if let Err(error) = spawn_sidecar(&restart_handle, Some(restart_message)) {
                log_line(
                    &restart_data_dir,
                    &format!("hung sidecar restart failed: {error}"),
                );
                show_banner(
                    &restart_handle,
                    &format!(
                        "The Melyron backend could not restart. Logs: {}",
                        restart_data_dir.join("logs").display()
                    ),
                );
            }
        });
    } else {
        show_banner(
            app,
            &format!(
                "The Melyron backend stopped responding and could not be restarted. Please reopen Melyron. Logs: {}",
                data_dir.join("logs").display()
            ),
        );
    }
    true
}

/// Initialization script: injected before any app code runs, on every
/// navigation. Sets the desktop API base and the per-launch secret
/// (memory only, never storage; a sessionStorage override
/// left by a busy-port restart wins over the port baked in here, so
/// reloading after reinjection cannot resurrect the dead port),
/// paints the startup splash (once per session, until the shell
/// hides it on health), defines
/// the banner helpers the shell evals (dismissing a banner sticks for
/// that exact message across the shell's periodic re-evals and page
/// reloads, until the backend recovers), and neutralizes the shell
/// plugin's injected _blank click handler for external links so the
/// native new-window handler -- with its allowlist -- decides.
fn initialization_script(port: u16, launch_secret: &str, spawn_error: Option<&str>) -> String {
    let launch_secret_js = js_string_literal(launch_secret);
    let spawn_error_js = match spawn_error {
        Some(message) => js_string_literal(message),
        None => "null".to_string(),
    };
    format!(
        r#"
(function () {{
  var apiBaseUrl = "http://127.0.0.1:{port}";
  try {{
    var override = sessionStorage.getItem("melyron-api-base-url");
    var match = override && override.match(/^http:\/\/127\.0\.0\.1:([0-9]+)$/);
    if (match && +match[1] >= 1 && +match[1] <= 65535) apiBaseUrl = override;
  }} catch (e) {{}}
  window.__MELYRON_DESKTOP__ = {{ apiBaseUrl: apiBaseUrl, launchSecret: {launch_secret_js} }};
}})();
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
    // Recovery clears the dismissal so a later incident with the
    // same wording is shown again.
    try {{ sessionStorage.removeItem("melyron-banner-dismissed"); }} catch (e) {{}}
    var splash = document.getElementById(SPLASH_ID);
    if (splash) splash.remove();
    var banner = document.getElementById(BANNER_ID);
    if (banner) banner.remove();
  }};
  window.__melyronShowBanner = function (message) {{
    markSplashDone();
    var splash = document.getElementById(SPLASH_ID);
    if (splash) splash.remove();
    // Dismissal sticks for this exact message: the shell re-evals
    // the banner periodically and after reloads, and neither may
    // resurrect a banner the user already closed. A different
    // message (next restart attempt, escalation, exhausted budget)
    // still shows.
    try {{
      if (sessionStorage.getItem("melyron-banner-dismissed") === message) {{
        var dismissed = document.getElementById(BANNER_ID);
        if (dismissed) dismissed.remove();
        return;
      }}
    }} catch (e) {{}}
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
    close.onclick = function () {{
      try {{ sessionStorage.setItem("melyron-banner-dismissed", message); }} catch (e) {{}}
      banner.remove();
    }};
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
    // Fresh per app launch; failure aborts setup rather than
    // running with a predictable or missing secret.
    let (launch_secret, instance_id) = generate_launch_credentials()?;
    app.manage(AppState(Arc::new(Mutex::new(SidecarState {
        child: None,
        restarts: 0,
        shutting_down: false,
        close_confirmed: false,
        close_prompt_open: false,
        port,
        frontend_port: port,
        data_dir: data_dir.clone(),
        generation: 0,
        launch_secret: launch_secret.clone(),
        instance_id,
    }))));

    // Spawn before creating the window so the injected API base URL
    // (with the chosen port) is present via initialization_script
    // before any frontend module loads. A spawn failure is not fatal
    // here: the window still opens and the banner names the log
    // location instead of a silent blank app.
    let spawn_error = spawn_sidecar(app.handle(), None).err();
    if let Some(error) = &spawn_error {
        log_line(&data_dir, error);
    }
    let spawn_error_banner = spawn_error.as_ref().map(|error| {
        format!(
            "The Melyron backend could not start ({error}). Logs: {}",
            data_dir.join("logs").display()
        )
    });

    let init_script = initialization_script(port, &launch_secret, spawn_error_banner.as_deref());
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

    // Close policy (Batch 03): intercept the window close so
    // active work is warned about before the sidecar tree stops.
    // The handler itself only prevents the close and hands off to
    // a probe thread (a signed health probe must not block the
    // main thread); a confirmed close re-requests the close and
    // is allowed straight through.
    let close_app = app.handle().clone();
    window.on_window_event(move |event| {
        if let WindowEvent::CloseRequested { api } = event {
            if close_already_confirmed(&close_app) {
                return;
            }
            api.prevent_close();
            begin_close_probe(close_app.clone());
        }
    });

    let _ = window.show();
    let _ = window.set_focus();
    Ok(())
}

fn close_already_confirmed(app: &AppHandle) -> bool {
    let mutex = state_mutex(app);
    let locked = mutex.lock();
    match locked {
        Ok(guard) => guard.close_confirmed || guard.shutting_down,
        // Poisoned state must never trap the user in the app.
        Err(_) => true,
    }
}

fn set_close_state(app: &AppHandle, confirmed: bool, prompt_open: bool) {
    let mutex = state_mutex(app);
    let locked = mutex.lock();
    if let Ok(mut guard) = locked {
        guard.close_confirmed = confirmed;
        guard.close_prompt_open = prompt_open;
    }
}

fn close_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.close();
    }
}

/// Probe active work off the main thread and resolve a prevented
/// close request: allow it (nothing active / backend unreachable),
/// or warn with a native dialog and let the user decide. Repeated
/// close requests while a probe/dialog is in flight are ignored
/// (the handler already prevented them).
fn begin_close_probe(app: AppHandle) {
    let (port, launch_secret, instance_id, data_dir) = {
        let mutex = state_mutex(&app);
        let locked = mutex.lock();
        match locked {
            Ok(mut guard) => {
                if guard.close_prompt_open {
                    return;
                }
                guard.close_prompt_open = true;
                (
                    guard.port,
                    guard.launch_secret.clone(),
                    guard.instance_id.clone(),
                    guard.data_dir.clone(),
                )
            }
            Err(_) => {
                // Cannot track the prompt; close rather than trap.
                close_main_window(&app);
                return;
            }
        }
    };
    std::thread::spawn(move || {
        let probe = probe_active_work(port, &launch_secret, &instance_id);
        match close_decision(false, false, probe) {
            CloseDecision::Allow => {
                set_close_state(&app, true, false);
                close_main_window(&app);
            }
            CloseDecision::Wait => {
                set_close_state(&app, false, false);
            }
            CloseDecision::Prompt(work) => {
                log_line(
                    &data_dir,
                    &format!(
                        "close requested with active work (runs={} imports={} benchmarks={}); warning user",
                        work.runs, work.imports, work.benchmarks
                    ),
                );
                let dialog_app = app.clone();
                app.dialog()
                    .message(close_warning_message(work))
                    .title("Melyron")
                    .kind(MessageDialogKind::Warning)
                    .buttons(MessageDialogButtons::OkCancelCustom(
                        "Close anyway".to_string(),
                        "Keep working".to_string(),
                    ))
                    .show(move |confirmed| {
                        if confirmed {
                            set_close_state(&dialog_app, true, false);
                            close_main_window(&dialog_app);
                        } else {
                            set_close_state(&dialog_app, false, false);
                        }
                    });
            }
        }
    });
}

pub fn run() {
    let app = tauri::Builder::default()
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
        .build(tauri::generate_context!());
    let app = match app {
        Ok(app) => app,
        Err(error) => {
            // The common cause on Windows is a missing or corrupt
            // WebView2 runtime (offline install where the download
            // bootstrapper could not fetch it, or a damaged Edge
            // WebView install). A panic here is a silent crash:
            // release builds have no console. Show a native dialog
            // (rfd needs no webview) naming the likely cause and the
            // remedy, then exit non-zero.
            eprintln!("[melyron-desktop] failed to build shell: {error}");
            let _ = rfd::MessageDialog::new()
                .set_title("Melyron could not start")
                .set_description(startup_error_message(&error.to_string()))
                .set_level(rfd::MessageLevel::Error)
                .show();
            std::process::exit(1);
        }
    };
    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            kill_sidecar(app_handle);
        }
    });
}

/// User-facing text for a shell build failure. Pure so the wording
/// (WebView2 remedy first, raw error last) is unit-tested.
fn startup_error_message(error: &str) -> String {
    format!(
        "Melyron could not start.\n\n         On Windows this usually means the Microsoft Edge WebView2          Runtime is missing or damaged. Connect to the internet and          run the Melyron installer again (it downloads WebView2), or          install the WebView2 Runtime from Microsoft, then start          Melyron again.\n\nDetails: {error}"
    )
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
    fn startup_error_names_webview2_remedy() {
        // Missing/corrupt WebView2 must never be a silent crash:
        // the dialog names the runtime, the remedy, and keeps the
        // raw error for support.
        let message = startup_error_message("webview creation failed");
        assert!(message.contains("WebView2 Runtime is missing or damaged"));
        assert!(message.contains("run the Melyron installer again"));
        assert!(message.contains("Details: webview creation failed"));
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
        let secret = "a".repeat(64);
        let instance = "b".repeat(32);
        let nonce = "0123456789abcdef0123456789abcdef";
        let proof = health_proof(&secret, &instance, nonce);
        let body = format!(
            "{{\"status\":\"healthy\",\"version\":\"0.1.0\",\"instance_id\":\"{instance}\",\"proof\":\"{proof}\"}}"
        );
        let ok = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        );
        assert!(health_response_ok(ok.as_bytes(), &instance, &proof));
        // Foreign process on the port: 200 but wrong body.
        let foreign = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}";
        assert!(!health_response_ok(foreign, &instance, &proof));
        // Healthy body without this launch's identity/proof (the
        // old contract, e.g. a previous launch's orphan) is refused.
        let unsigned = b"HTTP/1.1 200 OK\r\ncontent-length: 38\r\n\r\n{\"status\":\"healthy\",\"version\":\"0.1.0\"}";
        assert!(!health_response_ok(unsigned, &instance, &proof));
        // Right shape, wrong instance or wrong proof: refused.
        assert!(!health_response_ok(
            ok.as_bytes(),
            &"c".repeat(32),
            &proof
        ));
        assert!(!health_response_ok(
            ok.as_bytes(),
            &instance,
            &"0".repeat(64)
        ));
        let unhealthy = format!(
            "HTTP/1.1 503 Service Unavailable\r\n\r\n{body}"
        );
        assert!(!health_response_ok(
            unhealthy.as_bytes(),
            &instance,
            &proof
        ));
        // Chunked encoding of the same signed body still validates.
        let chunked = format!(
            "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n",
            body.len()
        );
        assert!(health_response_ok(chunked.as_bytes(), &instance, &proof));
        // Proof binds the nonce: a captured proof does not verify
        // against a fresh probe.
        let other_proof = health_proof(&secret, &instance, &"f".repeat(32));
        assert_ne!(proof, other_proof);
        assert!(!health_response_ok(
            ok.as_bytes(),
            &instance,
            &other_proof
        ));
    }

    #[test]
    fn hung_recovery_requires_prior_health_and_full_timeout() {
        // Never healthy (slow first start / migrations): never kill.
        assert!(!hung_recovery_due(false, Duration::from_secs(3600), 99));
        // Healthy before, brief outage: not hung yet.
        assert!(!hung_recovery_due(
            true,
            HUNG_HEALTH_TIMEOUT - Duration::from_secs(1),
            99
        ));
        // Long elapsed but few probes (suspend absorbed the gap):
        // one post-wake failure must not condemn the sidecar.
        assert!(!hung_recovery_due(true, Duration::from_secs(3600), 1));
        // Healthy before, full continuous outage: replace it.
        assert!(hung_recovery_due(
            true,
            HUNG_HEALTH_TIMEOUT,
            HUNG_MIN_FAILED_PROBES
        ));
        assert!(hung_recovery_due(true, Duration::from_secs(3600), 99));
    }

    #[test]
    fn close_decision_warns_only_for_active_work() {
        let active = ActiveWork {
            runs: 1,
            imports: 0,
            benchmarks: 2,
            total: 3,
        };
        let idle = ActiveWork {
            runs: 0,
            imports: 0,
            benchmarks: 0,
            total: 0,
        };
        // Active work: warn before stopping it.
        assert_eq!(
            close_decision(false, false, Some(active)),
            CloseDecision::Prompt(active)
        );
        // Nothing active: close immediately, as before.
        assert_eq!(
            close_decision(false, false, Some(idle)),
            CloseDecision::Allow
        );
        // Backend dead/hung or counts unknown: never trap the user.
        assert_eq!(close_decision(false, false, None), CloseDecision::Allow);
        // Already confirmed: allow even if work is still active.
        assert_eq!(
            close_decision(true, false, Some(active)),
            CloseDecision::Allow
        );
        // A probe/dialog is already in flight: no stacked dialogs.
        assert_eq!(
            close_decision(false, true, Some(active)),
            CloseDecision::Wait
        );
    }

    #[test]
    fn active_work_counts_parse_from_signed_health_body() {
        let body = "{\"status\":\"healthy\",\"version\":\"0.1.0\",\
                    \"active_work\":{\"runs\":1,\"imports\":2,\"benchmarks\":0,\"total\":3}}";
        assert_eq!(
            parse_active_work(body),
            Some(ActiveWork {
                runs: 1,
                imports: 2,
                benchmarks: 0,
                total: 3,
            })
        );
        // Omitted (database failure backend-side): unknown.
        assert_eq!(parse_active_work("{\"status\":\"healthy\"}"), None);
        // Inconsistent counts are not trusted.
        let inconsistent =
            "{\"active_work\":{\"runs\":1,\"imports\":0,\"benchmarks\":0,\"total\":9}}";
        assert_eq!(parse_active_work(inconsistent), None);
        // Malformed numbers: unknown, never a panic.
        let malformed =
            "{\"active_work\":{\"runs\":\"x\",\"imports\":0,\"benchmarks\":0,\"total\":0}}";
        assert_eq!(parse_active_work(malformed), None);
    }

    #[test]
    fn close_warning_says_work_stops_and_may_not_resume() {
        let message = close_warning_message(ActiveWork {
            runs: 1,
            imports: 2,
            benchmarks: 0,
            total: 3,
        });
        assert!(message.contains("1 training run"));
        assert!(message.contains("2 dataset imports"));
        assert!(!message.contains("benchmark"));
        assert!(message.contains("will stop it"));
        assert!(message.contains("will not keep running in the background"));
        assert!(message.contains("may not resume"));
    }

    #[test]
    fn launch_credentials_are_random_hex() {
        let (secret, instance) =
            generate_launch_credentials().expect("OS randomness available");
        assert_eq!(secret.len(), 64);
        assert_eq!(instance.len(), 32);
        assert!(secret.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(instance.chars().all(|c| c.is_ascii_hexdigit()));
        let (secret2, instance2) =
            generate_launch_credentials().expect("OS randomness available");
        assert_ne!(secret, secret2);
        assert_ne!(instance, instance2);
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
            "MELYRON_DESKTOP_LAUNCH_SECRET",
            "melyron_desktop_instance_id",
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

    #[test]
    fn port_probe_detects_a_busy_port() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind probe port");
        let port = listener.local_addr().expect("probe addr").port();
        assert!(!port_is_bindable(port), "held port must read busy");
        drop(listener);
        assert!(port_is_bindable(port), "released port must read free");
    }

    #[test]
    fn reinject_script_stores_override_before_reloading() {
        let script = api_reinject_script(45678);
        assert!(script.contains("sessionStorage.setItem('melyron-api-base-url'"));
        assert!(script.contains("http://127.0.0.1:45678"));
        assert!(script.contains("launchSecret:prev.launchSecret"));
        // The secret must never be persisted to web storage.
        assert!(!script.contains("setItem('melyron-launch-secret'"));
        assert!(script.contains("if(stored)window.location.reload()"));
        // No format! brace escapes may leak into the evaluated JS.
        assert!(!script.contains("{{") && !script.contains("}}"));
    }

    #[test]
    fn initialization_script_honours_override_and_sticky_dismissal() {
        let script = initialization_script(45678, &"a".repeat(64), None);
        assert!(script.contains("launchSecret: '"));
        assert!(script.contains(&"a".repeat(64)));
        assert!(script.contains("http://127.0.0.1:45678"));
        assert!(script.contains("sessionStorage.getItem(\"melyron-api-base-url\")"));
        assert!(script.contains("sessionStorage.getItem(\"melyron-banner-dismissed\")"));
        assert!(script.contains("sessionStorage.setItem(\"melyron-banner-dismissed\", message)"));
        assert!(script.contains("sessionStorage.removeItem(\"melyron-banner-dismissed\")"));
        assert!(!script.contains("{{") && !script.contains("}}"));
    }

    #[test]
    fn log_lines_append_through_the_cached_handle() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or(0);
        let data_dir = std::env::temp_dir().join(format!(
            "melyron-log-cache-test-{}-{unique}",
            std::process::id()
        ));
        log_line(&data_dir, "first line");
        log_line(&data_dir, "second line");
        let contents = fs::read_to_string(data_dir.join("logs").join("shell.log"))
            .expect("shell.log written");
        assert_eq!(contents, "first line\nsecond line\n");
        let _ = fs::remove_dir_all(&data_dir);
    }
}
