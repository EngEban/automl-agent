//! Melyron desktop shell (Phase 1 scaffolding).
//!
//! Owns exactly one child process: the `melyron-backend` sidecar
//! (FastAPI + Celery worker supervisor, packaged with PyInstaller in a
//! later phase; see docs/desktop-architecture.md). The shell picks a
//! free loopback port, spawns the sidecar with explicit --data-dir and
//! --port arguments, injects the API base URL into the webview before
//! any app code runs, waits for GET /health, and kills the sidecar on
//! exit. Automatic restarts are capped so a crashing backend cannot
//! loop forever.
//!
//! The frontend gets no Tauri API permissions (capabilities/default.json
//! is empty); it only reads `window.__MELYRON_DESKTOP__`.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tauri::{AppHandle, RunEvent, WebviewUrl, WebviewWindowBuilder};
use tauri::Manager;
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

/// Health wait budget on first start. PyInstaller onedir cold start plus
/// Alembic migrations on an existing database can take a while on a slow
/// CPU-only laptop; 90s is generous without hanging forever.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(90);
/// Cap on automatic sidecar restarts after unexpected termination.
const MAX_RESTARTS: u32 = 3;
const SIDECAR_NAME: &str = "melyron-backend";

struct SidecarState {
    child: Option<CommandChild>,
    restarts: u32,
    shutting_down: bool,
    port: u16,
    data_dir: PathBuf,
}

struct AppState(Arc<Mutex<SidecarState>>);

/// Clone the Arc out of Tauri managed state so MutexGuards never
/// borrow the temporary State wrapper (E0597).
fn state_mutex(app: &AppHandle) -> Arc<Mutex<SidecarState>> {
    app.state::<AppState>().0.clone()
}

/// Ask the OS for a free loopback port. There is an inherent race
/// between dropping this listener and the sidecar binding the port; if
/// the sidecar loses it, it exits and the restart path retries on the
/// same port (the frontend was already injected with it), and the
/// health timeout surfaces a plain error instead of a blank window.
fn free_loopback_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

fn log_line(data_dir: &PathBuf, message: &str) {
    let logs_dir = data_dir.join("logs");
    let _ = fs::create_dir_all(&logs_dir);
    // Bound shell.log growth (sidecar stdout/stderr land here): rotate
    // to shell.log.1 past ~5 MB, keeping one previous file.
    let log_path = logs_dir.join("shell.log");
    if let Ok(meta) = fs::metadata(&log_path) {
        if meta.len() > 5 * 1024 * 1024 {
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

/// One plain-HTTP health probe against the sidecar. No HTTP client
/// dependency for a single loopback GET; the response only needs its
/// status line checked.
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
    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let head = String::from_utf8_lossy(&buf[..n]);
            head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
        }
        _ => false,
    }
}

fn wait_for_health(port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    let mut delay = Duration::from_millis(250);
    loop {
        if health_ok(port) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(delay);
        delay = (delay * 2).min(Duration::from_secs(2));
    }
}

/// Spawn the sidecar and wire its termination into the restart policy.
/// The sidecar receives only the data dir and port as arguments; it
/// derives DATABASE_URL / STORAGE_DIR / broker URLs from the data dir
/// (backend/desktop.env.example documents the profile). No secrets are
/// passed on the command line.
fn spawn_sidecar(app: &AppHandle) -> Result<(), String> {
    let (port, data_dir) = {
        let mutex = state_mutex(app);
        let guard = mutex.lock().map_err(|_| "state lock poisoned")?;
        (guard.port, guard.data_dir.clone())
    };

    let command = app
        .shell()
        .sidecar(SIDECAR_NAME)
        .map_err(|e| format!("sidecar {SIDECAR_NAME} not found: {e}"))?
        .env("ENVIRONMENT", "desktop")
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

    // Record the pid for orphan diagnosis. Phase 1 deliberately does
    // NOT kill a recorded pid on next launch: a pid alone does not
    // prove the process is our sidecar (pid reuse), and killing an
    // unrelated process is worse than a leftover one. Verified orphan
    // cleanup (process name + data-dir check) is Phase 4 work.
    let _ = fs::write(data_dir.join("sidecar.pid"), child.pid().to_string());
    log_line(
        &data_dir,
        &format!("sidecar started pid={} port={port}", child.pid()),
    );

    {
        let mutex = state_mutex(app);
        let mut guard = mutex.lock().map_err(|_| "state lock poisoned")?;
        guard.child = Some(child);
    }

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
                    let (should_restart, data_dir) = {
                        let mutex = state_mutex(&app_handle);
                        let guard = mutex.lock();
                        match guard {
                            Ok(mut guard) => {
                                guard.child = None;
                                let restart =
                                    !guard.shutting_down && guard.restarts < MAX_RESTARTS;
                                if restart {
                                    guard.restarts += 1;
                                }
                                (restart, guard.data_dir.clone())
                            }
                            Err(_) => (false, PathBuf::new()),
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
                        // Small backoff so a crash-on-start backend does
                        // not spin; the restart cap bounds the total.
                        // On its own thread so the async runtime is not
                        // blocked while waiting.
                        let restart_handle = app_handle.clone();
                        std::thread::spawn(move || {
                            std::thread::sleep(Duration::from_secs(2));
                            if let Err(error) = spawn_sidecar(&restart_handle) {
                                log_line(
                                    &data_dir,
                                    &format!("sidecar restart failed: {error}"),
                                );
                            }
                        });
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
    let mutex = state_mutex(app);
    let guard = mutex.lock();
    let child = match guard {
        Ok(mut guard) => {
            guard.shutting_down = true;
            guard.child.take()
        }
        Err(_) => None,
    };
    if let Some(child) = child {
        let _ = child.kill();
    }
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .map_err(|e| format!("cannot resolve app data dir: {e}"))?;
            fs::create_dir_all(data_dir.join("logs"))?;
            fs::create_dir_all(data_dir.join("storage"))?;
            fs::create_dir_all(data_dir.join("backups"))?;

            let port = free_loopback_port()?;
            app.manage(AppState(Arc::new(Mutex::new(SidecarState {
                child: None,
                restarts: 0,
                shutting_down: false,
                port,
                data_dir: data_dir.clone(),
            }))));

            // Spawn before creating the window so the injected API base
            // URL (with the chosen port) is present via
            // initialization_script before any frontend module loads.
            // A spawn failure is not fatal here: the window still opens
            // and shows the error state instead of a silent blank app.
            let spawn_error = spawn_sidecar(app.handle()).err();
            if let Some(error) = &spawn_error {
                log_line(&data_dir, error);
            }

            let init_script = format!(
                "window.__MELYRON_DESKTOP__ = {{ apiBaseUrl: \"http://127.0.0.1:{port}\" }};"
            );
            let window = WebviewWindowBuilder::new(
                app,
                "main",
                WebviewUrl::App("index.html".into()),
            )
            .title("Melyron")
            .inner_size(1280.0, 860.0)
            .min_inner_size(900.0, 600.0)
            .visible(false)
            .initialization_script(&init_script)
            .build()?;

            // Wait for health off the UI thread, then reveal the
            // window. On timeout, reveal it anyway with a banner
            // naming the log location -- never replace the app DOM,
            // because a later sidecar restart must be able to recover
            // the same window. Keep polling after the banner: when
            // health arrives, remove it and reset the restart budget
            // (the cap bounds crash loops, not lifetime crashes).
            let window_handle = window.clone();
            let app_handle = app.handle().clone();
            let log_dir = data_dir.join("logs");
            std::thread::spawn(move || {
                let healthy = spawn_error.is_none() && wait_for_health(port, HEALTH_TIMEOUT);
                if healthy {
                    let mutex = state_mutex(&app_handle);
                    let lock_result = mutex.lock();
                    if let Ok(mut guard) = lock_result {
                        guard.restarts = 0;
                    }
                } else {
                    let message = format!(
                        "The Melyron backend did not start yet. Logs: {}",
                        log_dir.display()
                    );
                    let script = format!(
                        "(() => {{ const b = document.createElement('div'); b.id = 'melyron-backend-banner'; b.textContent = '{}'; b.style.cssText = 'position:fixed;inset:auto 0 0 0;padding:12px 16px;background:#0A0A09;color:#F5E24A;font-family:sans-serif;z-index:9999'; document.body.appendChild(b); }})()",
                        message.replace('\\', "\\\\").replace('\'', "\\'")
                    );
                    let _ = window_handle.eval(&script);
                    let _ = window_handle.show();
                    let _ = window_handle.set_focus();
                    let recovered = wait_for_health(port, Duration::from_secs(300));
                    if recovered {
                        let mutex = state_mutex(&app_handle);
                        let lock_result = mutex.lock();
                        if let Ok(mut guard) = lock_result {
                            guard.restarts = 0;
                        }
                        let _ = window_handle.eval(
                            "document.getElementById('melyron-backend-banner')?.remove()",
                        );
                    }
                }
                let _ = window_handle.show();
                let _ = window_handle.set_focus();
            });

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
