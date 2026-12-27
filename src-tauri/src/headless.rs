//! Offline-testable daemon entry for Pass 7A.
//!
//! This module deliberately does not build a Tauri app. The GUI remains in `main.rs`; headless mode
//! owns only a Tokio runtime, the loopback HTTP listener, and the RAII guards below.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DAEMON_MUTEX_NAME: &str = "Local\\unstrata-daemon";
pub const DEFAULT_LOG_RELATIVE: &str = "logs/unstratad.log";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadlessConfig {
    pub host: String,
    pub port: Option<u16>,
    pub data_dir: Option<PathBuf>,
    pub log_file: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientConfigRequest {
    pub client: String,
    pub host: String,
    pub port: u16,
}

#[derive(Debug)]
pub enum CliAction {
    Help,
    Gui,
    Headless(HeadlessConfig),
    PrintClientConfig(ClientConfigRequest),
}

fn normalize_loopback_host(value: &str) -> Option<String> {
    match value {
        "127.0.0.1" | "localhost" | "::1" => Some(value.to_string()),
        "[::1]" => Some(String::from("::1")),
        _ => None,
    }
}

/// Parse only the daemon vocabulary. GUI mode returns before looking at unknown OS/Tauri switches.
/// A client-config request is parsed even without --headless and never enters the daemon runtime.
pub fn parse_cli_args(args: &[String]) -> Result<CliAction, String> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        return Ok(CliAction::Help);
    }
    let print_requested = args.iter().any(|arg| {
        arg == "--print-client-config" || arg.starts_with("--print-client-config=")
    });
    if !print_requested && !args.iter().any(|arg| arg == "--headless") {
        return Ok(CliAction::Gui);
    }

    let mut config = HeadlessConfig {
        host: String::from("127.0.0.1"),
        port: None,
        data_dir: None,
        log_file: None,
    };
    let mut client = None;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == "--headless" {
            index += 1;
            continue;
        }
        let (name, inline_value) = match arg.split_once('=') {
            Some((name, value)) => (name, Some(value)),
            None => (arg.as_str(), None),
        };
        let takes_value = matches!(
            name,
            "--host" | "--port" | "--data-dir" | "--log-file" | "--print-client-config"
        );
        if !takes_value {
            return Err(format!("unknown headless argument: {arg}"));
        }
        let value = match inline_value {
            Some(value) => value,
            None => {
                index += 1;
                args.get(index).map(String::as_str).ok_or_else(|| {
                    format!("headless argument {name} needs a value")
                })?
            }
        };
        if value.is_empty() {
            return Err(format!("headless argument {name} needs a non-empty value"));
        }
        match name {
            "--host" => {
                let Some(host) = normalize_loopback_host(value) else {
                    return Err(format!("refusing non-loopback headless host: {value}"));
                };
                config.host = host;
            }
            "--port" => {
                let port = value
                    .parse::<u16>()
                    .map_err(|_| format!("headless port is not numeric: {value}"))?;
                if port == 0 {
                    return Err(String::from("headless port 0 is not allowed"));
                }
                config.port = Some(port);
            }
            "--data-dir" => config.data_dir = Some(PathBuf::from(value)),
            "--log-file" => config.log_file = Some(PathBuf::from(value)),
            "--print-client-config" => {
                if !matches!(value, "cline" | "opencode" | "claude-code") {
                    return Err(format!("unknown client config: {value}"));
                }
                client = Some(value.to_string());
            }
            _ => unreachable!(),
        }
        index += 1;
    }
    if let Some(client) = client {
        return Ok(CliAction::PrintClientConfig(ClientConfigRequest {
            client,
            host: config.host,
            port: config.port.unwrap_or_else(crate::api_port),
        }));
    }
    if print_requested {
        return Err(String::from("--print-client-config needs a client"));
    }
    Ok(CliAction::Headless(config))
}

/// Pure deterministic snippets. The placeholder is intentionally not a boot token or a real key.
pub fn client_config_snippet(client: &str, host: &str, port: u16) -> Result<String, String> {
    let Some(host) = normalize_loopback_host(host) else {
        return Err(String::from("client config host must be loopback"));
    };
    if port == 0 {
        return Err(String::from("client config port must be non-zero"));
    }
    let authority = if host == "::1" { String::from("[::1]") } else { host };
    let root = format!("http://{authority}:{port}");
    match client {
        "cline" => Ok(format!(
            "{{\n  \"provider\": \"openai\",\n  \"baseUrl\": \"{root}/v1\",\n  \"apiKey\": \"unstrata-local\"\n}}\n"
        )),
        "opencode" => Ok(format!(
            "{{\n  \"provider\": \"openai\",\n  \"baseUrl\": \"{root}/v1\",\n  \"apiKey\": \"unstrata-local\"\n}}\n"
        )),
        "claude-code" => Ok(format!(
            "ANTHROPIC_BASE_URL={root}\nANTHROPIC_API_KEY=unstrata-local\n"
        )),
        _ => Err(format!("unknown client config: {client}")),
    }
}

pub fn print_client_config(request: &ClientConfigRequest) -> ExitCode {
    match client_config_snippet(&request.client, &request.host, request.port) {
        Ok(snippet) => {
            let _ = writeln!(std::io::stdout(), "{}", snippet.trim_end());
            ExitCode::SUCCESS
        }
        Err(message) => {
            report_error(&message);
            ExitCode::FAILURE
        }
    }
}

pub fn print_usage() {
    let _ = writeln!(
        std::io::stdout(),
        "UnStrata daemon:\n  --headless [--host 127.0.0.1|::1|localhost] [--port <u16>]\n  [--data-dir <path>] [--log-file <path>]\n  --print-client-config <cline|opencode|claude-code> [--host <loopback>] [--port <u16>]\n  --help, -h"
    );
}

pub fn report_error(message: &str) {
    let _ = writeln!(std::io::stderr(), "[unstrata_v2] {message}");
}

/// A small append-only logger. Sensitive lines are dropped rather than risk writing a token or key.
pub struct HeadlessLogger {
    file: std::sync::Mutex<std::fs::File>,
    secrets: Vec<String>,
}

impl HeadlessLogger {
    pub fn new(path: &Path, secrets: Vec<String>) -> std::io::Result<HeadlessLogger> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        Ok(HeadlessLogger {
            file: std::sync::Mutex::new(file),
            secrets,
        })
    }

    pub fn append(&self, message: &str) -> std::io::Result<()> {
        let redacted = redact_log_line(message, &self.secrets);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_millis())
            .unwrap_or(0);
        let line = format!("[unix_ms={timestamp}] {}", redacted.trim_end());
        {
            let mut file = self.file.lock().unwrap_or_else(|p| p.into_inner());
            writeln!(file, "{line}")?;
            file.flush()?;
        }
        let _ = writeln!(std::io::stderr(), "[unstrata_v2] {line}");
        Ok(())
    }
}

/// Redaction is fail-closed for lines which name credentials. Request bodies and headers are never
/// passed to this logger; the additional secret replacement covers values supplied by the caller.
pub fn redact_log_line(line: &str, secrets: &[String]) -> String {
    let lower = line.to_ascii_lowercase();
    const SENSITIVE: &[&str] = &[
        "authorization",
        "x-unstrata-token",
        "boot_token",
        "boot-token",
        "api_key",
        "api-key",
        "api key",
        "vault_secret",
        "vault-secret",
        "password",
        "bearer ",
        "secret",
    ];
    if SENSITIVE.iter().any(|needle| lower.contains(needle)) {
        return String::from("[REDACTED SENSITIVE LINE]");
    }
    let mut redacted = line.to_string();
    for secret in secrets {
        if !secret.is_empty() {
            redacted = redacted.replace(secret, "[REDACTED]");
        }
    }
    redacted
}

pub fn run(config: HeadlessConfig) -> ExitCode {
    let exe = crate::exe_dir();
    let data_dir = config
        .data_dir
        .clone()
        .unwrap_or_else(|| crate::resolve_data_dir(&exe));
    if let Some(port) = config.port {
        crate::set_api_port_override(port);
    }

    let _mutex = match crate::win::NamedMutexGuard::acquire_named(DAEMON_MUTEX_NAME) {
        Ok(guard) => guard,
        Err(error) => {
            report_error(&error.to_string());
            return ExitCode::FAILURE;
        }
    };
    let _data_lock = match crate::win::DataDirLockGuard::acquire(&data_dir, "headless") {
        Ok(guard) => guard,
        Err(error) => {
            report_error(&error.to_string());
            return ExitCode::FAILURE;
        }
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(runtime) => runtime,
        Err(error) => {
            report_error(&format!("could not build the daemon runtime: {error}"));
            return ExitCode::FAILURE;
        }
    };
    let result = runtime.block_on(run_server(config, exe, data_dir));
    drop(runtime);
    result
}

async fn run_server(config: HeadlessConfig, exe: PathBuf, data_dir: PathBuf) -> ExitCode {
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let mut state = crate::AppState::new(exe.clone(), data_dir.clone());
    state.headless_shutdown = Some(shutdown_tx.clone());
    // Cancel any launch already inside a recovery restart as soon as shutdown is published. The
    // engine's launch epoch then stops a fresh child even if the blocking restart could not be
    // cancelled at the Tokio task level.
    let mut shutdown_cancel_rx = shutdown_tx.subscribe();
    let shutdown_wait_rx = shutdown_tx.subscribe();
    tokio::spawn(async move {
        if *shutdown_cancel_rx.borrow() {
            crate::engine::cancel_pending_launches();
            return;
        }
        if shutdown_cancel_rx.changed().await.is_ok() && *shutdown_cancel_rx.borrow() {
            crate::engine::cancel_pending_launches();
        }
    });
    let state = Arc::new(state);
    let log_path = config
        .log_file
        .clone()
        .unwrap_or_else(|| data_dir.join(DEFAULT_LOG_RELATIVE));
    let logger = match HeadlessLogger::new(&log_path, vec![state.boot_token.clone()]) {
        Ok(logger) => logger,
        Err(error) => {
            report_error(&format!("could not open daemon log {}: {error}", log_path.display()));
            return ExitCode::FAILURE;
        }
    };
    let _console_guard = match crate::win::ConsoleCtrlGuard::install(shutdown_tx) {
        Ok(guard) => guard,
        Err(error) => {
            let _ = logger.append(&format!("console shutdown bridge unavailable: {error}"));
            return ExitCode::FAILURE;
        }
    };
    let port = config.port.unwrap_or_else(crate::api_port);
    let ui = crate::ui_root(&exe);
    let server = match crate::api::serve_headless(&config.host, port, ui, state.clone(), shutdown_rx).await {
        Ok(server) => server,
        Err(error) => {
            let _ = logger.append(&format!("daemon listener failed: {error}"));
            return ExitCode::FAILURE;
        }
    };
    let bound = server.local_addr();
    let _ = logger.append(&format!(
        "daemon listening on {}:{}; Tauri and engine autostart are disabled",
        bound.ip(), bound.port()
    ));

    // Wait until shutdown is signalled (or the listener exits early), then apply the bounded drain
    // timeout so a keep-alive or SSE client cannot block exit forever.
    if await_server_shutdown(server.wait(), shutdown_wait_rx, Duration::from_secs(10)).await {
        let _ = logger.append("daemon listener drain exceeded 10 seconds; cancelling remaining tasks");
    }
    crate::engine::cancel_pending_launches();
    let _ = crate::stop_engine(&state);
    state.shutdown_streams();
    let _ = logger.append("daemon shutdown complete; guards are being released");
    ExitCode::SUCCESS
}

async fn await_server_shutdown<F, T>(
    wait_fut: F,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
    drain_timeout: Duration,
) -> bool
where
    F: std::future::Future<Output = T>,
{
    tokio::pin!(wait_fut);
    let exited_early = tokio::select! {
        _ = &mut wait_fut => true,
        _ = async {
            loop {
                if *shutdown_rx.borrow() {
                    break;
                }
                if shutdown_rx.changed().await.is_err() {
                    break;
                }
            }
        } => false,
    };
    if exited_early {
        return false;
    }
    tokio::time::timeout(drain_timeout, &mut wait_fut).await.is_err()
}

#[cfg(test)]
mod shutdown_drain_tests {
    use super::*;

    #[test]
    fn drain_timeout_waits_for_shutdown_signal() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("current-thread runtime");
        rt.block_on(async {
            let (tx, rx) = tokio::sync::watch::channel(false);
            let (done_tx, mut done_rx) = tokio::sync::watch::channel(false);
            let handle = tokio::spawn(await_server_shutdown(
                async move {
                    while !*done_rx.borrow() {
                        if done_rx.changed().await.is_err() {
                            break;
                        }
                    }
                },
                rx,
                Duration::from_millis(40),
            ));
            tokio::time::sleep(Duration::from_millis(120)).await;
            assert!(!handle.is_finished(), "drain timeout must not start before shutdown");
            let _ = tx.send(true);
            let _ = done_tx.send(true);
            let timed_out = handle.await.expect("task join");
            assert!(!timed_out, "listener drained cleanly after shutdown");
        });
    }

    #[test]
    fn drain_timeout_triggers_after_shutdown_signal() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("current-thread runtime");
        rt.block_on(async {
            let (tx, rx) = tokio::sync::watch::channel(false);
            let _ = tx.send(true);
            let timed_out = await_server_shutdown(
                std::future::pending::<()>(),
                rx,
                Duration::from_millis(30),
            )
            .await;
            assert!(timed_out, "stuck listener must hit drain timeout after shutdown");
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn args(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| word.to_string()).collect()
    }

    fn temp_dir(label: &str) -> PathBuf {
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "unstrata-pass7a-{label}-{}-{serial}",
            std::process::id()
        ))
    }

    #[test]
    fn cli_accepts_both_value_spellings_and_loopback_hosts() {
        let parsed = parse_cli_args(&args(&[
            "--headless",
            "--host=::1",
            "--port",
            "49000",
            "--data-dir=C:\\Temp\\unstrata-data",
            "--log-file",
            "C:\\Temp\\daemon.log",
        ]))
        .expect("valid daemon arguments");
        let CliAction::Headless(config) = parsed else {
            panic!("expected headless action");
        };
        assert_eq!(config.host, "::1");
        assert_eq!(config.port, Some(49000));
        assert_eq!(config.data_dir, Some(PathBuf::from("C:\\Temp\\unstrata-data")));
        assert_eq!(config.log_file, Some(PathBuf::from("C:\\Temp\\daemon.log")));
        for host in ["127.0.0.1", "::1", "localhost"] {
            let parsed = parse_cli_args(&args(&["--headless", "--host", host])).expect("loopback");
            assert!(matches!(parsed, CliAction::Headless(_)));
        }
    }

    #[test]
    fn cli_every_value_flag_accepts_equals_and_separate_forms() {
        for (flag, value) in [
            ("--host", "localhost"),
            ("--port", "49001"),
            ("--data-dir", "C:\\Temp\\data"),
            ("--log-file", "C:\\Temp\\daemon.log"),
        ] {
            for equals in [false, true] {
                let mut words = vec![String::from("--headless")];
                if equals {
                    words.push(format!("{flag}={value}"));
                } else {
                    words.push(flag.to_string());
                    words.push(value.to_string());
                }
                assert!(matches!(parse_cli_args(&words), Ok(CliAction::Headless(_))), "{flag}");
            }
        }
    }

    #[test]
    fn cli_help_gui_passthrough_and_strict_headless_errors() {
        assert!(matches!(parse_cli_args(&args(&["--help"])), Ok(CliAction::Help)));
        assert!(matches!(parse_cli_args(&args(&["-h"])), Ok(CliAction::Help)));
        assert!(matches!(parse_cli_args(&args(&["--prot", "x"])), Ok(CliAction::Gui)));
        assert!(parse_cli_args(&args(&["--headless", "--prot", "x"])).is_err());
        assert!(parse_cli_args(&args(&["--headless", "--port", "0"])).is_err());
        assert!(parse_cli_args(&args(&["--headless", "--port=abc"])).is_err());
        assert!(parse_cli_args(&args(&["--headless", "--port"])).is_err());
    }

    #[test]
    fn cli_rejects_every_non_loopback_host() {
        for host in ["0.0.0.0", "192.168.1.5", "::", "example.com"] {
            let error = parse_cli_args(&args(&["--headless", "--host", host]))
                .expect_err("non-loopback host must be refused");
            assert!(error.contains("non-loopback"));
        }
    }

    #[test]
    fn log_redaction_drops_sensitive_lines_and_replaces_supplied_values() {
        let secrets = vec![String::from("fake-boot-token")];
        let line = redact_log_line("Authorization: Bearer fake-boot-token", &secrets);
        assert!(!line.contains("fake-boot-token"));
        assert!(!line.contains("Bearer"));
        let line = redact_log_line("boot_token=fake-boot-token", &secrets);
        assert!(!line.contains("fake-boot-token"));
        let safe = redact_log_line("daemon listening on 127.0.0.1", &secrets);
        assert!(safe.contains("daemon listening"));
    }

    #[test]
    fn log_append_creates_parent_directories() {
        let dir = temp_dir("log");
        let path = dir.join("nested").join("daemon.log");
        let logger = HeadlessLogger::new(&path, Vec::new()).expect("logger creates parents");
        logger.append("daemon started").expect("append");
        let text = std::fs::read_to_string(path).expect("read log");
        assert!(text.contains("daemon started"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn data_dir_lock_conflict_reads_metadata_without_truncating() {
        let dir = temp_dir("lock");
        let _ = std::fs::remove_dir_all(&dir);
        let first = crate::win::DataDirLockGuard::acquire(&dir, "headless").expect("first lock");
        let lock_path = dir.join(".unstrata.lock");
        let before = std::fs::read_to_string(&lock_path).expect("metadata");
        let value: serde_json::Value = serde_json::from_str(&before).expect("valid metadata");
        assert_eq!(value["pid"].as_u64(), Some(u64::from(std::process::id())));
        assert_eq!(value["mode"].as_str(), Some("headless"));
        match crate::win::DataDirLockGuard::acquire(&dir, "gui") {
            Err(crate::win::DataDirLockError::Conflict(conflict)) => {
                assert_eq!(conflict.holder_pid, Some(std::process::id()));
                assert_eq!(conflict.holder_mode.as_deref(), Some("headless"));
            }
            _ => panic!("expected conflict"),
        }
        assert_eq!(std::fs::read_to_string(&lock_path).expect("contents intact"), before);
        drop(first);
        let third = crate::win::DataDirLockGuard::acquire(&dir, "gui").expect("lock released");
        drop(third);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn corrupt_lock_metadata_still_returns_a_conflict_without_panicking() {
        let dir = temp_dir("corrupt");
        let _ = std::fs::remove_dir_all(&dir);
        let first = crate::win::DataDirLockGuard::acquire(&dir, "headless").expect("first lock");
        std::fs::write(dir.join(".unstrata.lock"), b"not json").expect("corrupt fixture");
        match crate::win::DataDirLockGuard::acquire(&dir, "gui") {
            Err(crate::win::DataDirLockError::Conflict(conflict)) => {
                assert_eq!(conflict.holder_pid, None);
                assert_eq!(conflict.holder_mode, None);
            }
            _ => panic!("expected conflict"),
        }
        assert_eq!(
            std::fs::read_to_string(dir.join(".unstrata.lock")).expect("corrupt metadata intact"),
            "not json"
        );
        drop(first);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn empty_lock_metadata_still_returns_a_conflict_and_reacquires_after_drop() {
        let dir = temp_dir("empty-lock");
        let _ = std::fs::remove_dir_all(&dir);
        let first = crate::win::DataDirLockGuard::acquire(&dir, "headless").expect("first lock");
        let lock_path = dir.join(".unstrata.lock");
        std::fs::write(&lock_path, b"").expect("empty fixture");
        match crate::win::DataDirLockGuard::acquire(&dir, "gui") {
            Err(crate::win::DataDirLockError::Conflict(conflict)) => {
                assert_eq!(conflict.holder_pid, None);
                assert_eq!(conflict.holder_mode, None);
            }
            _ => panic!("expected conflict for empty metadata"),
        }
        assert!(std::fs::read(&lock_path).expect("empty metadata intact").is_empty());
        drop(first);
        let second = crate::win::DataDirLockGuard::acquire(&dir, "gui").expect("lock released");
        drop(second);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn client_config_is_standalone_deterministic_and_secret_free() {
        for client in ["cline", "opencode", "claude-code"] {
            for equals in [false, true] {
                let words = if equals {
                    args(&[
                        &format!("--print-client-config={client}"),
                        "--host=::1",
                        "--port=8090",
                    ])
                } else {
                    args(&[
                        "--print-client-config",
                        client,
                        "--host",
                        "::1",
                        "--port",
                        "8090",
                    ])
                };
                let parsed = parse_cli_args(&words).expect("standalone client config");
                let CliAction::PrintClientConfig(request) = parsed else {
                    panic!("expected client config action");
                };
                assert_eq!(request.client, client);
                assert_eq!(request.host, "::1");
                assert_eq!(request.port, 8090);
                let snippet = client_config_snippet(&request.client, &request.host, request.port)
                    .expect("valid snippet");
                assert!(snippet.contains("http://[::1]:8090"));
                assert!(snippet.contains("unstrata-local"));
                assert!(!snippet.contains("boot_token"));
                if client == "claude-code" {
                    assert!(snippet.contains("ANTHROPIC_BASE_URL=http://[::1]:8090"));
                } else {
                    assert!(snippet.contains("http://[::1]:8090/v1"));
                }
            }
        }
        let custom = client_config_snippet("cline", "127.0.0.1", 8091).expect("custom loopback");
        assert!(custom.contains("http://127.0.0.1:8091/v1"));
    }

    #[test]
    fn client_config_rejects_unknown_clients_and_invalid_endpoints() {
        assert!(parse_cli_args(&args(&["--print-client-config", "unknown"])).is_err());
        assert!(parse_cli_args(&args(&["--print-client-config", "cline", "--host", "example.com"])).is_err());
        assert!(parse_cli_args(&args(&["--print-client-config", "cline", "--port", "0"])).is_err());
        assert!(parse_cli_args(&args(&["--print-client-config", "cline", "--port", "abc"])).is_err());
        assert!(client_config_snippet("unknown", "127.0.0.1", 8090).is_err());
        assert!(client_config_snippet("cline", "example.com", 8090).is_err());
        assert!(client_config_snippet("cline", "127.0.0.1", 0).is_err());
    }

    #[test]
    fn headless_engine_start_auth_needs_no_webview_or_origin() {
        let state = crate::AppState::new(
            PathBuf::from("C:\\unstrata-test"),
            PathBuf::from("C:\\unstrata-test-data"),
        );
        assert!(state.webview.lock().unwrap_or_else(|p| p.into_inner()).is_none());
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            "x-unstrata-token",
            hyper::header::HeaderValue::from_str(&state.boot_token).expect("test token header"),
        );
        for (method, path) in [
            ("POST", "/api/engine/start"),
            ("POST", "/api/engine/stop"),
            ("GET", "/api/engine"),
        ] {
            assert!(crate::api::request_auth_decision(
                method,
                path,
                &headers,
                &state.boot_token,
                crate::api_port(),
            )
            .is_none(), "valid CLI token must pass {method} {path}");
            let mut foreign = headers.clone();
            foreign.insert(
                "origin",
                hyper::header::HeaderValue::from_static("https://foreign.invalid"),
            );
            let decision = crate::api::request_auth_decision(
                method,
                path,
                &foreign,
                &state.boot_token,
                crate::api_port(),
            )
            .expect("a present foreign Origin is refused");
            assert!(decision.origin_blocked);
            assert_eq!(crate::api::auth_refusal_response(&decision).status(), hyper::StatusCode::FORBIDDEN);
        }
        let missing = hyper::HeaderMap::new();
        let decision = crate::api::request_auth_decision(
            "POST",
            "/api/engine/start",
            &missing,
            &state.boot_token,
            crate::api_port(),
        )
        .expect("missing token is refused");
        assert!(decision.token_blocked);
    }
}
