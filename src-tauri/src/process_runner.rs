//! One bounded, explicit-argv process runner for one-shot host subprocesses.
//!
//! The Windows implementation reuses the job object and CREATE_NO_WINDOW path in `win.rs`.
//! It never builds a shell command line: `args` are passed to CreateProcessW verbatim.
//! The blocking core is shared by both operating systems; async callers use spawn_blocking.

use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
#[cfg(not(target_os = "windows"))]
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The modular-tool manifest permits ten minutes. No caller may ask for a longer wait.
pub(crate) const MAX_PROCESS_TIMEOUT: Duration = Duration::from_secs(600);
pub(crate) const MAX_ACTIVE_PROCESSES: usize = 4;
pub(crate) const DEFAULT_MAX_STDIN_BYTES: usize = 512 * 1024;
pub(crate) const DEFAULT_MAX_OUTPUT_BYTES: usize = 200_000;

const POLL_STEP: Duration = Duration::from_millis(20);

#[derive(Clone, Debug)]
pub(crate) enum EnvPolicy {
    /// Start with a safe OS base, then add only the named caller keys.
    Filtered(Vec<String>),
    /// Copy only the named caller keys, with no implicit OS baseline.
    StrictFiltered(Vec<String>),
}

#[derive(Clone, Debug)]
pub(crate) struct ProcessSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub cwd: PathBuf,
    pub timeout: Duration,
    pub env: EnvPolicy,
    pub env_overrides: Vec<(String, String)>,
    pub stdin: Option<Vec<u8>>,
    pub max_stdin_bytes: usize,
    pub max_stdout_bytes: usize,
    pub max_stderr_bytes: usize,
}

impl ProcessSpec {
    pub fn new(program: impl AsRef<Path>, cwd: impl AsRef<Path>, timeout: Duration) -> Self {
        Self {
            program: program.as_ref().to_path_buf(),
            args: Vec::new(),
            cwd: cwd.as_ref().to_path_buf(),
            timeout,
            env: EnvPolicy::Filtered(Vec::new()),
            env_overrides: Vec::new(),
            stdin: None,
            max_stdin_bytes: DEFAULT_MAX_STDIN_BYTES,
            max_stdout_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_stderr_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }

    pub fn args(mut self, args: Vec<String>) -> Self {
        self.args = args;
        self
    }

    pub fn env_allowlist(mut self, keys: Vec<String>) -> Self {
        self.env = EnvPolicy::Filtered(keys);
        self
    }

    pub fn strict_env_allowlist(mut self, keys: Vec<String>) -> Self {
        self.env = EnvPolicy::StrictFiltered(keys);
        self
    }

    pub fn env_override(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env_overrides.push((key.into(), value.into()));
        self
    }

    pub fn stdin(mut self, bytes: Vec<u8>) -> Self {
        self.stdin = Some(bytes);
        self
    }

    pub fn max_stdin_bytes(mut self, cap: usize) -> Self {
        self.max_stdin_bytes = cap;
        self
    }

    pub fn output_caps(mut self, stdout: usize, stderr: usize) -> Self {
        self.max_stdout_bytes = stdout;
        self.max_stderr_bytes = stderr;
        self
    }
}

#[derive(Debug)]
pub(crate) struct ProcessResult {
    pub exit_code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub timed_out: bool,
    pub cancelled: bool,
    pub stdin_written: bool,
    pub cleanup_error: Option<String>,
    pub duration: Duration,
    pub job: String,
}

impl ProcessResult {
    fn new(job: String) -> Self {
        Self {
            exit_code: -1,
            stdout: Vec::new(),
            stderr: Vec::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            timed_out: false,
            cancelled: false,
            stdin_written: false,
            cleanup_error: None,
            duration: Duration::ZERO,
            job,
        }
    }

    fn cancelled() -> Self {
        let mut result = Self::new(String::from("cancelled before spawn"));
        result.cancelled = true;
        result
    }

    pub fn stdout_text(&self) -> String {
        String::from_utf8_lossy(&self.stdout).to_string()
    }

    pub fn stderr_text(&self) -> String {
        String::from_utf8_lossy(&self.stderr).to_string()
    }
}

#[derive(Debug)]
pub(crate) enum ProcessError {
    InvalidSpec(String),
    ConcurrencyLimitReached,
    Spawn(String),
    Io(String),
    Join(String),
}

impl fmt::Display for ProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(reason) => write!(f, "invalid process spec: {reason}"),
            Self::ConcurrencyLimitReached => write!(f, "the process concurrency limit is reached"),
            Self::Spawn(reason) => write!(f, "the process could not start: {reason}"),
            Self::Io(reason) => write!(f, "the process pipe failed: {reason}"),
            Self::Join(reason) => write!(f, "the process task failed: {reason}"),
        }
    }
}

impl std::error::Error for ProcessError {}

struct PermitCounter {
    active: AtomicUsize,
    ceiling: usize,
}

impl PermitCounter {
    const fn new(ceiling: usize) -> Self {
        Self { active: AtomicUsize::new(0), ceiling }
    }

    fn acquire(&self) -> Result<Permit<'_>, ProcessError> {
        let mut current = self.active.load(Ordering::Acquire);
        loop {
            if current >= self.ceiling {
                return Err(ProcessError::ConcurrencyLimitReached);
            }
            match self.active.compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(Permit { counter: self }),
                Err(actual) => current = actual,
            }
        }
    }

    #[cfg(test)]
    fn active(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }
}

struct Permit<'a> {
    counter: &'a PermitCounter,
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.counter.active.fetch_sub(1, Ordering::AcqRel);
    }
}

static ACTIVE_PROCESSES: PermitCounter = PermitCounter::new(MAX_ACTIVE_PROCESSES);

struct CancelGuard {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl CancelGuard {
    fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
        }
    }
}

#[derive(Debug, Default)]
struct Capture {
    bytes: Vec<u8>,
    truncated: bool,
}

struct BoundedCapture {
    cap: usize,
    capture: Capture,
}

impl BoundedCapture {
    fn new(cap: usize) -> Self {
        Self { cap, capture: Capture { bytes: Vec::with_capacity(cap.min(8192)), truncated: false } }
    }

    fn push(&mut self, input: &[u8]) {
        let remaining = self.cap.saturating_sub(self.capture.bytes.len());
        let take = input.len().min(remaining);
        if take > 0 {
            self.capture.bytes.extend_from_slice(&input[..take]);
        }
        if take < input.len() {
            self.capture.truncated = true;
        }
    }

    fn finish(self) -> Capture {
        self.capture
    }
}

fn drain_stream<R>(mut reader: R, cap: usize, failed: Arc<AtomicBool>) -> std::thread::JoinHandle<Result<Capture, String>>
where
    R: Read + Send + 'static,
{
    std::thread::spawn(move || {
        let mut capture = BoundedCapture::new(cap);
        let mut buffer = [0u8; 8192];
        loop {
            match reader.read(&mut buffer) {
                Ok(0) => break,
                Ok(got) => capture.push(&buffer[..got]),
                Err(err) => {
                    failed.store(true, Ordering::Release);
                    return Err(err.to_string());
                }
            }
        }
        Ok(capture.finish())
    })
}

fn write_stdin(mut pipe: Box<dyn Write + Send>, bytes: Vec<u8>) -> std::thread::JoinHandle<Result<bool, String>> {
    std::thread::spawn(move || {
        match pipe.write_all(&bytes).and_then(|_| pipe.flush()) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(false),
            Err(err) => Err(err.to_string()),
        }
    })
}

fn valid_key(key: &str) -> bool {
    !key.is_empty() && !key.contains('=') && !key.contains('\0') && !key.chars().any(|c| c.is_control())
}

fn sensitive_key(upper: &str) -> bool {
    const EXACT: &[&str] = &[
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "HF_TOKEN",
    ];
    EXACT.contains(&upper)
        || upper.ends_with("_API_KEY")
        || upper.ends_with("_SECRET")
        || upper.ends_with("_TOKEN")
        || upper.ends_with("_PASSWORD")
        || matches!(upper, "SECRET" | "TOKEN" | "PASSWORD")
}

fn safe_base_key(upper: &str) -> bool {
    const BASE: &[&str] = &[
        "PATH",
        "PATHEXT",
        "COMSPEC",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "PROGRAMDATA",
        "NUMBER_OF_PROCESSORS",
        "OS",
        "LANG",
        "HOME",
    ];
    BASE.contains(&upper) || upper.starts_with("LC_")
}

fn filter_env(
    parent: &[(String, String)],
    allowed: &[String],
    overrides: &[(String, String)],
) -> Result<Vec<(String, String)>, ProcessError> {
    for key in allowed.iter().map(|key| key).chain(overrides.iter().map(|(key, _)| key)) {
        if !valid_key(key) {
            return Err(ProcessError::InvalidSpec(String::from("an environment key is empty or invalid")));
        }
    }
    let mut filtered: Vec<(String, String)> = Vec::new();
    for (key, value) in parent {
        let upper = key.to_ascii_uppercase();
        let explicit = allowed.iter().any(|candidate| candidate.eq_ignore_ascii_case(key));
        if upper.starts_with("UNSTRATA_V2_") {
            continue;
        }
        if sensitive_key(&upper) && !explicit {
            continue;
        }
        if !safe_base_key(&upper) && !explicit {
            continue;
        }
        if !filtered.iter().any(|(existing, _)| existing.eq_ignore_ascii_case(key)) {
            filtered.push((key.clone(), value.clone()));
        }
    }
    for (key, value) in overrides {
        let upper = key.to_ascii_uppercase();
        let explicit = allowed.iter().any(|candidate| candidate.eq_ignore_ascii_case(key));
        if upper.starts_with("UNSTRATA_V2_") || (sensitive_key(&upper) && !explicit) {
            return Err(ProcessError::InvalidSpec(String::from("a secret environment override is not allowlisted")));
        }
        if let Some(existing) = filtered.iter_mut().find(|(candidate, _)| candidate.eq_ignore_ascii_case(key)) {
            existing.1 = value.clone();
        } else {
            filtered.push((key.clone(), value.clone()));
        }
    }
    Ok(filtered)
}

fn filter_env_strict(
    parent: &[(String, String)],
    allowed: &[String],
    overrides: &[(String, String)],
) -> Result<Vec<(String, String)>, ProcessError> {
    for key in allowed.iter().chain(overrides.iter().map(|(key, _)| key)) {
        if !valid_key(key) {
            return Err(ProcessError::InvalidSpec(String::from("an environment key is empty or invalid")));
        }
    }
    let mut filtered: Vec<(String, String)> = Vec::new();
    for (key, value) in parent {
        let upper = key.to_ascii_uppercase();
        if !allowed.iter().any(|candidate| candidate.eq_ignore_ascii_case(key))
            || !valid_key(key)
            || sensitive_key(&upper)
            || upper.starts_with("UNSTRATA_V2_")
            || upper.starts_with("LLAMA_ARG_")
        {
            continue;
        }
        if !filtered.iter().any(|(existing, _)| existing.eq_ignore_ascii_case(key)) {
            filtered.push((key.clone(), value.clone()));
        }
    }
    for (key, value) in overrides {
        let upper = key.to_ascii_uppercase();
        if sensitive_key(&upper)
            || upper.starts_with("UNSTRATA_V2_")
            || upper.starts_with("LLAMA_ARG_")
            || !allowed.iter().any(|candidate| candidate.eq_ignore_ascii_case(key))
        {
            return Err(ProcessError::InvalidSpec(String::from("a strict environment override is not allowlisted")));
        }
        if let Some(existing) = filtered.iter_mut().find(|(candidate, _)| candidate.eq_ignore_ascii_case(key)) {
            existing.1 = value.clone();
        } else {
            filtered.push((key.clone(), value.clone()));
        }
    }
    Ok(filtered)
}

fn environment_for_spec(spec: &ProcessSpec) -> Result<Vec<(String, String)>, ProcessError> {
    let parent: Vec<(String, String)> = std::env::vars().collect();
    let filtered = match &spec.env {
        EnvPolicy::Filtered(keys) => filter_env(&parent, keys, &spec.env_overrides)?,
        EnvPolicy::StrictFiltered(keys) => filter_env_strict(&parent, keys, &spec.env_overrides)?,
    };
    #[cfg(target_os = "windows")]
    {
        if matches!(&spec.env, EnvPolicy::StrictFiltered(_)) {
            return Ok(filtered);
        }
        let keys: Vec<String> = filtered.iter().map(|(key, _)| key.clone()).collect();
        return crate::win::build_filtered_env_for_command(&filtered, &keys, &spec.program.to_string_lossy())
            .map_err(ProcessError::InvalidSpec);
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(filtered)
    }
}

/// Pure parent-map entry point for callers that already have an explicit environment slice.
pub(crate) fn environment_from_parent_for_command(
    parent: &[(String, String)],
    program: &Path,
    allowed: &[String],
) -> Result<Vec<(String, String)>, String> {
    filter_env(parent, allowed, &[])
        .and_then(|filtered| {
            #[cfg(target_os = "windows")]
            {
                let keys: Vec<String> = filtered.iter().map(|(key, _)| key.clone()).collect();
                crate::win::build_filtered_env_for_command(&filtered, &keys, &program.to_string_lossy())
                    .map_err(ProcessError::InvalidSpec)
            }
            #[cfg(not(target_os = "windows"))]
            {
                let _ = program;
                Ok(filtered)
            }
        })
        .map_err(|err| err.to_string())
}

/// Updater-only environment profile. The general command helper and MCP/tool policies stay unchanged;
/// this slice adds only the Windows/profile/proxy/GPU variables needed by the self-relaunch hops.
pub(crate) fn updater_environment_from_parent(
    parent: &[(String, String)],
    program: &Path,
) -> Result<Vec<(String, String)>, String> {
    const ESSENTIAL: &[&str] = &[
        "SYSTEMROOT",
        "WINDIR",
        "PATH",
        "PATHEXT",
        "COMSPEC",
        "LOCALAPPDATA",
        "APPDATA",
        "USERPROFILE",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "TEMP",
        "TMP",
        "SYSTEMDRIVE",
        "HOMEDRIVE",
        "HOMEPATH",
        "ALLUSERSPROFILE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
    ];
    let mut allowed: Vec<String> = ESSENTIAL.iter().map(|key| String::from(*key)).collect();
    for (key, _) in parent {
        let upper = key.to_ascii_uppercase();
        if !valid_key(key)
            || sensitive_key(&upper)
            || upper.starts_with("UNSTRATA_V2_")
            || upper.starts_with("LLAMA_ARG_")
        {
            continue;
        }
        if ["WEBVIEW2_", "CUDA_", "GGML_CUDA_", "GGML_VK_", "VULKAN_", "VK_"]
            .iter()
            .any(|prefix| upper.starts_with(prefix))
        {
            allowed.push(key.clone());
        }
    }
    environment_from_parent_for_command(parent, program, &allowed)
}

/// Environment entry point for the persistent stdio probe, which cannot use a one-shot spec.
pub(crate) fn environment_for_command(program: &Path, allowed: &[String]) -> Result<Vec<(String, String)>, String> {
    let parent: Vec<(String, String)> = std::env::vars().collect();
    environment_from_parent_for_command(&parent, program, allowed)
}

fn validate_spec(mut spec: ProcessSpec) -> Result<ProcessSpec, ProcessError> {
    if spec.program.as_os_str().is_empty() {
        return Err(ProcessError::InvalidSpec(String::from("program is empty")));
    }
    if spec.cwd.as_os_str().is_empty() || !spec.cwd.is_dir() {
        return Err(ProcessError::InvalidSpec(String::from("cwd must be an existing directory")));
    }
    if spec.timeout.is_zero() {
        return Err(ProcessError::InvalidSpec(String::from("timeout must be greater than zero")));
    }
    spec.timeout = spec.timeout.min(MAX_PROCESS_TIMEOUT);
    if spec.stdin.as_ref().map(|bytes| bytes.len()).unwrap_or(0) > spec.max_stdin_bytes {
        return Err(ProcessError::InvalidSpec(String::from("stdin exceeds its byte cap")));
    }
    Ok(spec)
}

type ReadPipe = Box<dyn Read + Send>;
type WritePipe = Box<dyn Write + Send>;

enum ChildHandle {
    #[cfg(target_os = "windows")]
    Windows(crate::win::JobBoundChild),
    #[cfg(not(target_os = "windows"))]
    Other(std::process::Child),
}

impl ChildHandle {
    fn try_wait(&mut self) -> Result<Option<i32>, String> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Windows(child) => child.try_wait().map(|code| code.map(|value| value as i32)),
            #[cfg(not(target_os = "windows"))]
            Self::Other(child) => match child.try_wait() {
                Ok(Some(status)) => Ok(Some(status.code().unwrap_or(-1))),
                Ok(None) => Ok(None),
                Err(err) => Err(err.to_string()),
            },
        }
    }

    fn terminate(&mut self) -> Result<(), String> {
        match self {
            #[cfg(target_os = "windows")]
            Self::Windows(child) => child.kill(),
            #[cfg(not(target_os = "windows"))]
            Self::Other(child) => {
                let killed = child.kill();
                let waited = child.wait();
                match (killed, waited) {
                    (_, Ok(_)) => Ok(()),
                    (Err(err), _) => Err(err.to_string()),
                    (_, Err(err)) => Err(err.to_string()),
                }
            }
        }
    }
}

struct SpawnedChild {
    handle: ChildHandle,
    stdin: Option<WritePipe>,
    stdout: ReadPipe,
    stderr: ReadPipe,
}

#[cfg(target_os = "windows")]
fn normalize_local_drive_path(path: &Path) -> Option<PathBuf> {
    use std::path::Component;
    let mut components = path.components();
    let drive = match components.next()? {
        Component::Prefix(prefix) => {
            let text = prefix.as_os_str().to_string_lossy();
            let bytes = text.as_bytes();
            if bytes.len() == 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
                bytes[0] as char
            } else if bytes.len() >= 6
                && bytes[..4] == *b"\\\\?\\"
                && bytes[4].is_ascii_alphabetic()
                && bytes[5] == b':'
            {
                bytes[4] as char
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let mut normalized = PathBuf::from(format!("{drive}:\\"));
    let mut root_seen = false;
    for component in components {
        match component {
            Component::RootDir if !root_seen => root_seen = true,
            Component::Normal(part) if root_seen => normalized.push(part),
            Component::CurDir if root_seen => {}
            Component::ParentDir | Component::Prefix(_) | Component::RootDir | Component::CurDir | Component::Normal(_) => {
                return None;
            }
        }
    }
    if !root_seen {
        return None;
    }
    Some(normalized)
}

#[cfg(target_os = "windows")]
fn windows_path_key(path: &Path) -> Option<String> {
    let normalized = normalize_local_drive_path(path)?;
    Some(normalized.to_string_lossy().to_ascii_lowercase().trim_end_matches('\\').to_string())
}

#[cfg(target_os = "windows")]
fn safe_windows_path_entries(path_var: &str, cwd: &Path) -> Vec<PathBuf> {
    let Some(cwd_key) = windows_path_key(cwd) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for raw in path_var.split(';') {
        let raw = raw.trim();
        let entry = if raw.starts_with('"') || raw.ends_with('"') {
            if raw.len() < 2 || !raw.starts_with('"') || !raw.ends_with('"') {
                continue;
            }
            &raw[1..raw.len() - 1]
        } else {
            raw
        };
        if entry.is_empty() || entry.contains('"') {
            continue;
        }
        let Some(path) = normalize_local_drive_path(Path::new(entry)) else {
            continue;
        };
        if windows_path_key(&path).as_deref() == Some(cwd_key.as_str()) {
            continue;
        }
        entries.push(path);
    }
    entries
}

#[cfg(target_os = "windows")]
pub(crate) fn sanitize_windows_path(path_var: &str, cwd: &Path) -> String {
    safe_windows_path_entries(path_var, cwd)
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(";")
}

#[cfg(target_os = "windows")]
fn windows_wrapper_program(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [".bat", ".cmd", ".com", ".ps1"].iter().any(|extension| lower.ends_with(extension))
        || lower.contains(".bat:")
        || lower.contains(".cmd:")
}

#[cfg(target_os = "windows")]
pub(crate) fn resolve_windows_program_in_cwd(program: &Path, env: &[(String, String)], cwd: &Path) -> PathBuf {
    let text = program.to_string_lossy();
    if windows_wrapper_program(&text) {
        return PathBuf::new();
    }
    if text.contains('/') || text.contains('\\') || text.contains(':') {
        let Some(path) = normalize_local_drive_path(program) else {
            return PathBuf::new();
        };
        return if path.is_file() { path } else { PathBuf::new() };
    }
    let path = env
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("PATH"))
        .map(|(_, value)| value.as_str())
        .unwrap_or("");
    for directory in safe_windows_path_entries(path, cwd) {
        let candidate = if program.extension().is_none() {
            directory.join(format!("{text}.exe"))
        } else {
            directory.join(program)
        };
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::new()
}

#[cfg(target_os = "windows")]
pub(crate) fn resolve_windows_program(program: &Path, env: &[(String, String)]) -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("C:\\"));
    resolve_windows_program_in_cwd(program, env, &cwd)
}

#[cfg(target_os = "windows")]
fn spawn_child(spec: &ProcessSpec, env: &[(String, String)]) -> Result<SpawnedChild, ProcessError> {
    let stdin_mode = if spec.stdin.is_some() { crate::win::JobStdio::Piped } else { crate::win::JobStdio::Null };
    let program = resolve_windows_program_in_cwd(&spec.program, env, &spec.cwd);
    if program.as_os_str().is_empty() {
        return Err(ProcessError::Spawn(String::from("program could not be resolved to a safe absolute executable")));
    }
    let mut child = crate::win::spawn_job_child(
        &program,
        &spec.args,
        Some(&spec.cwd),
        env,
        stdin_mode,
        crate::win::JobStdio::Piped,
        crate::win::JobStdio::Piped,
    )
    .map_err(ProcessError::Spawn)?;
    debug_assert!(child.id() != 0, "CreateProcessW must return a real child pid");
    let stdin = child.stdin.take().map(|pipe| Box::new(pipe) as WritePipe);
    let stdout = child.stdout.take().ok_or_else(|| ProcessError::Spawn(String::from("child stdout pipe is missing")))?;
    let stderr = child.stderr.take().ok_or_else(|| ProcessError::Spawn(String::from("child stderr pipe is missing")))?;
    Ok(SpawnedChild {
        handle: ChildHandle::Windows(child),
        stdin,
        stdout: Box::new(stdout),
        stderr: Box::new(stderr),
    })
}

#[cfg(not(target_os = "windows"))]
fn spawn_child(spec: &ProcessSpec, env: &[(String, String)]) -> Result<SpawnedChild, ProcessError> {
    let mut command = std::process::Command::new(&spec.program);
    command
        .args(&spec.args)
        .current_dir(&spec.cwd)
        .stdin(if spec.stdin.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    command.env_clear();
    for (key, value) in env {
        command.env(key, value);
    }
    let mut child = command.spawn().map_err(|err| ProcessError::Spawn(err.to_string()))?;
    let stdin = child.stdin.take().map(|pipe| Box::new(pipe) as WritePipe);
    let stdout = child.stdout.take().ok_or_else(|| ProcessError::Spawn(String::from("child stdout pipe is missing")))?;
    let stderr = child.stderr.take().ok_or_else(|| ProcessError::Spawn(String::from("child stderr pipe is missing")))?;
    Ok(SpawnedChild {
        handle: ChildHandle::Other(child),
        stdin,
        stdout: Box::new(stdout),
        stderr: Box::new(stderr),
    })
}

fn join_capture(handle: std::thread::JoinHandle<Result<Capture, String>>) -> Result<Capture, String> {
    match handle.join() {
        Ok(Ok(capture)) => Ok(capture),
        Ok(Err(reason)) => Err(reason),
        Err(_) => Err(String::from("a pipe reader thread panicked")),
    }
}

/// Join a worker only for a short grace period. Dropping an unfinished JoinHandle detaches it;
/// the process result must never wait forever on a descendant that inherited a pipe.
fn join_with_deadline<T>(handle: std::thread::JoinHandle<T>, grace: Duration) -> Option<T> {
    let deadline = Instant::now() + grace;
    while !handle.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    if handle.is_finished() {
        handle.join().ok()
    } else {
        None
    }
}

/// The single blocking core: permit lifetime is owned by the caller, while this function owns
/// spawn, concurrent drain, deadline/cancellation polling, and terminate-before-join teardown.
fn run_blocking(spec: ProcessSpec, cancel_flag: Arc<AtomicBool>) -> Result<ProcessResult, ProcessError> {
    if cancel_flag.load(Ordering::Acquire) {
        return Ok(ProcessResult::cancelled());
    }
    let mut spec = validate_spec(spec)?;
    let env = environment_for_spec(&spec)?;
    let started = Instant::now();
    let job = if cfg!(target_os = "windows") {
        String::from("one-shot job object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)")
    } else {
        String::from("direct child with kill_on_drop (no Win32 job object)")
    };
    let mut spawned = spawn_child(&spec, &env)?;
    let stdin_bytes = spec.stdin.take();
    let stdin_handle = spawned.stdin.take().map(|pipe| write_stdin(pipe, stdin_bytes.unwrap_or_default()));
    let pipe_failed = Arc::new(AtomicBool::new(false));
    let stdout_handle = drain_stream(spawned.stdout, spec.max_stdout_bytes, pipe_failed.clone());
    let stderr_handle = drain_stream(spawned.stderr, spec.max_stderr_bytes, pipe_failed.clone());
    let deadline = started + spec.timeout;
    let mut result = ProcessResult::new(job);
    let mut failure = None;
    loop {
        if cancel_flag.load(Ordering::Acquire) {
            result.cancelled = true;
            break;
        }
        if Instant::now() >= deadline {
            result.timed_out = true;
            break;
        }
        if pipe_failed.load(Ordering::Acquire) {
            failure = Some(String::from("a child pipe reader failed"));
            break;
        }
        match spawned.handle.try_wait() {
            Ok(Some(code)) => {
                result.exit_code = code;
                break;
            }
            Ok(None) => std::thread::sleep(POLL_STEP),
            Err(reason) => {
                failure = Some(reason);
                break;
            }
        }
    }

    // This must precede every pipe join. A grandchild can inherit stdout/stderr and otherwise
    // keep a reader thread blocked forever after the direct child has exited or been timed out.
    if let Err(reason) = spawned.handle.terminate() {
        result.cleanup_error = Some(reason);
    }
    let stdout = join_capture(stdout_handle);
    let stderr = join_capture(stderr_handle);
    match stdout {
        Ok(capture) => {
            result.stdout = capture.bytes;
            result.stdout_truncated = capture.truncated;
        }
        Err(reason) => failure = Some(reason),
    }
    match stderr {
        Ok(capture) => {
            result.stderr = capture.bytes;
            result.stderr_truncated = capture.truncated;
        }
        Err(reason) => failure = Some(reason),
    }
    if let Some(handle) = stdin_handle {
        match join_with_deadline(handle, Duration::from_millis(100)) {
            Some(Ok(written)) => result.stdin_written = written,
            Some(Err(reason)) => result.cleanup_error = Some(format!("stdin writer failed: {reason}")),
            None => result.cleanup_error = Some(String::from("the stdin writer did not finish after child termination")),
        }
    }
    result.duration = started.elapsed();
    if let Some(reason) = failure {
        return Err(ProcessError::Io(reason));
    }
    Ok(result)
}

/// Run one child on the calling thread. The permit is released on every return and on panic.
pub(crate) fn run_sync(spec: ProcessSpec) -> Result<ProcessResult, ProcessError> {
    let _permit = ACTIVE_PROCESSES.acquire()?;
    run_blocking(spec, Arc::new(AtomicBool::new(false)))
}

/// Run one child off the async executor. Dropping this future arms the cancel guard immediately.
pub(crate) async fn run_async(spec: ProcessSpec, cancel_flag: Arc<AtomicBool>) -> Result<ProcessResult, ProcessError> {
    let permit = ACTIVE_PROCESSES.acquire()?;
    let guard = CancelGuard::new(cancel_flag.clone());
    let task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        run_blocking(spec, cancel_flag)
    });
    match task.await {
        Ok(result) => {
            guard.disarm();
            result
        }
        Err(err) => {
            guard.disarm();
            Err(ProcessError::Join(err.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(env: &[(String, String)]) -> Vec<String> {
        env.iter().map(|(key, _)| key.to_ascii_uppercase()).collect()
    }

    #[test]
    fn filtered_env_strips_secrets_and_keeps_safe_os_values() {
        let parent = vec![
            (String::from("PATH"), String::from("C:\\Windows\\system32")),
            (String::from("SYSTEMROOT"), String::from("C:\\Windows")),
            (String::from("TEMP"), String::from("C:\\Temp")),
            (String::from("COMSPEC"), String::from("C:\\Windows\\system32\\cmd.exe")),
            (String::from("UNSTRATA_V2_BOOT_TOKEN"), String::from("boot")),
            (String::from("UNSTRATA_V2_V1_API_KEY"), String::from("key")),
            (String::from("UNSTRATA_V2_CUSTOM"), String::from("custom")),
            (String::from("ANTHROPIC_API_KEY"), String::from("key")),
            (String::from("OPENAI_API_KEY"), String::from("key")),
            (String::from("GEMINI_API_KEY"), String::from("key")),
            (String::from("GITHUB_TOKEN"), String::from("token")),
            (String::from("MY_CUSTOM_SECRET"), String::from("secret")),
            (String::from("SAFE_CUSTOM"), String::from("safe")),
        ];
        let allowed = vec![String::from("SAFE_CUSTOM")];
        let filtered = filter_env(&parent, &allowed, &[]).expect("filtered env");
        let names = keys(&filtered);
        for forbidden in ["UNSTRATA_V2_BOOT_TOKEN", "UNSTRATA_V2_V1_API_KEY", "UNSTRATA_V2_CUSTOM", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GITHUB_TOKEN", "MY_CUSTOM_SECRET"] {
            assert!(!names.iter().any(|key| key == forbidden), "{forbidden} leaked");
        }
        for safe in ["PATH", "SYSTEMROOT", "TEMP", "COMSPEC", "SAFE_CUSTOM"] {
            assert!(names.iter().any(|key| key == safe), "{safe} was stripped");
        }
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn extensionless_windows_program_uses_only_exe_from_path() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "unstrata-process-runner-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir(&directory).expect("create temp directory");
        let env = vec![(String::from("PATH"), directory.to_string_lossy().into_owned())];

        std::fs::write(directory.join("fakegit.bat"), b"").expect("create fake bat");
        std::fs::write(directory.join("fakegit.cmd"), b"").expect("create fake cmd");
        let test_cwd = Path::new("C:\\unstrata-process-runner-test-cwd");
        let scripts_only = resolve_windows_program_in_cwd(Path::new("fakegit"), &env, test_cwd);

        std::fs::write(directory.join("fakegit.exe"), b"").expect("create fake exe");
        let resolved = resolve_windows_program_in_cwd(Path::new("fakegit"), &env, test_cwd);
        let expected = directory.join("fakegit.exe");
        std::fs::remove_dir_all(&directory).expect("remove temp directory");

        assert_eq!(scripts_only, PathBuf::new(), ".bat/.cmd must not be resolved");
        assert_eq!(resolved, expected);
    }

    #[test]
    fn explicit_allowlist_and_override_are_preserved_without_unstrata_secrets() {
        let parent = vec![(String::from("MY_CUSTOM_SECRET"), String::from("old"))];
        let allowed = vec![String::from("MY_CUSTOM_SECRET")];
        let filtered = filter_env(&parent, &allowed, &[(String::from("MY_CUSTOM_SECRET"), String::from("new"))]).expect("allowlisted");
        assert_eq!(filtered[0].1, "new");
        assert!(filter_env(&parent, &[], &[(String::from("UNSTRATA_V2_CUSTOM"), String::from("bad"))]).is_err());
    }

    #[test]
    fn bounded_capture_is_exact_and_utf8_lossy_never_panics() {
        let mut capture = BoundedCapture::new(4);
        capture.push(b"1234");
        assert!(!capture.capture.truncated);
        capture.push(b"5");
        let finished = capture.finish();
        assert_eq!(finished.bytes, b"1234");
        assert!(finished.truncated);
        let mut unicode = BoundedCapture::new(4);
        unicode.push("A\u{1F600}B".as_bytes());
        let finished_unicode = unicode.finish();
        let text = String::from_utf8_lossy(&finished_unicode.bytes);
        assert!(!text.is_empty());
    }

    #[test]
    fn timeout_is_clamped_and_zero_is_rejected() {
        let cwd = std::env::current_dir().expect("test cwd");
        let spec = ProcessSpec::new("tool", &cwd, Duration::MAX);
        assert_eq!(validate_spec(spec).expect("clamped").timeout, MAX_PROCESS_TIMEOUT);
        let zero = ProcessSpec::new("tool", &cwd, Duration::ZERO);
        assert!(validate_spec(zero).is_err());
    }

    #[test]
    fn concurrency_permit_fails_fast_and_releases_on_drop() {
        let counter = PermitCounter::new(1);
        let first = counter.acquire().expect("first permit");
        assert!(matches!(counter.acquire(), Err(ProcessError::ConcurrencyLimitReached)));
        assert_eq!(counter.active(), 1);
        drop(first);
        assert_eq!(counter.active(), 0);
        assert!(counter.acquire().is_ok());
    }

    #[test]
    fn argv_metacharacters_are_not_interpreted() {
        let cwd = std::env::current_dir().expect("test cwd");
        let args = vec![String::from("a&b"), String::from("x|y"), String::from(">out"), String::from("%VAR%")];
        let spec = ProcessSpec::new("tool", &cwd, Duration::from_secs(1)).args(args.clone());
        assert_eq!(spec.args, args);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn safe_windows_path_entries_drop_cwd_relative_unc_and_device_paths() {
        let cwd = Path::new("C:\\work\\repo");
        let path = "\"C:\\Git\\bin\\\";C:\\work\\repo;C:bin;relative;\\\\server\\share;\\\\?\\UNC\\server\\share;\\\\.\\device;\\\\?\\C:\\work\\repo;C:\\Tools\\";
        let entries = safe_windows_path_entries(path, cwd);
        assert_eq!(entries, vec![PathBuf::from("C:\\Git\\bin"), PathBuf::from("C:\\Tools")]);
        assert_eq!(sanitize_windows_path(path, cwd), "C:\\Git\\bin;C:\\Tools");
    }

    #[test]
    fn strict_environment_filter_has_no_implicit_baseline_or_secrets() {
        let parent = vec![
            (String::from("PATH"), String::from("C:\\Git\\bin")),
            (String::from("HOME"), String::from("C:\\home")),
            (String::from("PATHEXT"), String::from(".EXE")),
            (String::from("API_TOKEN"), String::from("secret")),
        ];
        let allowed = vec![String::from("PATH"), String::from("HOME")];
        let filtered = filter_env_strict(
            &parent,
            &allowed,
            &[(String::from("PATH"), String::from("C:\\Safe\\bin"))],
        )
        .expect("strict filter");
        assert_eq!(filtered.len(), 2);
        assert!(filtered.iter().any(|(key, value)| key == "PATH" && value == "C:\\Safe\\bin"));
        assert!(filtered.iter().any(|(key, _)| key == "HOME"));
        assert!(!filtered.iter().any(|(key, _)| key == "PATHEXT" || key == "API_TOKEN"));
    }

    #[cfg(target_os = "windows")]
    static RUNTIME_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(target_os = "windows")]
    fn cmd_spec(command: &str, timeout: Duration) -> ProcessSpec {
        ProcessSpec::new("cmd.exe", std::env::temp_dir(), timeout)
            .args(vec![String::from("/C"), String::from(command)])
            .output_caps(4096, 4096)
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn noisy_child_is_drained_without_a_pipe_deadlock() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let out = run_sync(cmd_spec("for /L %I in (1,1,20000) do @echo 0123456789abcdef", Duration::from_secs(5)))
            .expect("noisy child");
        assert!(!out.timed_out);
        assert!(out.stdout_truncated);
        assert!(out.stdout.len() <= 4096);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn timeout_kills_grandchild_before_pipe_threads_join() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let started = Instant::now();
        let out = run_sync(cmd_spec(
            "start /B cmd.exe /C ping -n 20 127.0.0.1 & ping -n 20 127.0.0.1",
            Duration::from_millis(400),
        ))
        .expect("grandchild child");
        assert!(out.timed_out);
        assert!(started.elapsed() < Duration::from_secs(3), "teardown took {:?}", started.elapsed());
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn filtered_env_runtime_child_cannot_see_a_secret() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        std::env::set_var("RUNNER_TEST_SECRET", "synthetic");
        let out = run_sync(cmd_spec("if defined RUNNER_TEST_SECRET (echo present) else (echo absent)", Duration::from_secs(5)))
            .expect("environment child");
        std::env::remove_var("RUNNER_TEST_SECRET");
        assert!(out.stdout_text().contains("absent"), "secret reached the child: {}", out.stdout_text());
    }

    #[cfg(target_os = "windows")]
    #[tokio::test]
    async fn dropping_run_async_cancels_and_releases_the_child() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let cancel = Arc::new(AtomicBool::new(false));
        let spec = cmd_spec("ping -n 20 127.0.0.1", Duration::from_secs(5));
        let task = tokio::spawn(run_async(spec, cancel.clone()));
        tokio::time::sleep(Duration::from_millis(100)).await;
        task.abort();
        let _ = task.await;
        assert!(cancel.load(Ordering::Acquire));
        let started = Instant::now();
        while ACTIVE_PROCESSES.active() != 0 && started.elapsed() < Duration::from_secs(3) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(ACTIVE_PROCESSES.active(), 0, "the cancelled blocking core did not release its permit");
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn nul_in_argv_is_refused_before_spawn() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let result = run_sync(cmd_spec("echo before\0echo after", Duration::from_secs(1)));
        assert!(result.is_err(), "an embedded NUL must not truncate CreateProcessW argv: {result:?}");
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn nul_in_environment_is_refused_before_spawn() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let spec = cmd_spec("echo ok", Duration::from_secs(1))
            .env_override("RUNNER_TEST_VALUE", "bad\0value");
        let result = run_sync(spec);
        assert!(result.is_err(), "an embedded NUL must not truncate the environment block: {result:?}");
    }

    #[test]
    fn deadline_join_does_not_wait_for_a_blocked_worker() {
        let (sender, receiver) = std::sync::mpsc::channel();
        let blocked = std::thread::spawn(move || {
            receiver.recv().expect("release blocked worker");
            7
        });
        assert!(join_with_deadline(blocked, Duration::from_millis(2)).is_none());
        sender.send(()).expect("release worker");
        let finished = std::thread::spawn(|| 7);
        assert_eq!(join_with_deadline(finished, Duration::from_secs(1)), Some(7));
    }
}
