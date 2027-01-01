//! The embedded sequential deep-research engine (Phase 3.4C). A single thread walks a small DAG of
//! subtasks in order and never fans out: no parallel GPU dispatch, no brittle disk slots. Each node
//! reads its sources through the app's own Rust functions (never back over this process's HTTP port),
//! asks the one loaded worker for structured claims inside an isolated micro-context, and keeps only
//! the evidence that survives deterministic verification. Job state is persisted after every node so a
//! cancelled run resumes from the last persisted node. Text-only payloads are sent to the worker; an
//! image projector is never attached during text research.

use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

pub mod planner;
pub mod scratchpad;
pub mod evidence;
pub mod synth;

use crate::api::{AppState, Bytes, StatusCode};
use crate::engine;

/// The job's lifecycle. A job moves planning -> running -> evidence -> synthesizing -> done, or to
/// cancelled / failed at any point.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Planning,
    Running,
    Evidence,
    Synthesizing,
    Done,
    Cancelled,
    Failed,
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Planning => "planning",
            Status::Running => "running",
            Status::Evidence => "evidence",
            Status::Synthesizing => "synthesizing",
            Status::Done => "done",
            Status::Cancelled => "cancelled",
            Status::Failed => "failed",
        }
    }
}

/// A document the research pulled in. `text` is retained on disk for Stage-3 verification; it is
/// never re-sent to the worker, which only ever sees a bounded excerpt of it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Source {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub url: Option<String>,
    pub text: String,
}

/// One fact the worker extracted from a source. `quote` is the verbatim span it leaned on; Stage 3
/// checks that span against the retained source text before the claim may count. `verified` is set
/// by Stage 3: true only when the quote is a substring of the retained source text.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Claim {
    pub claim: String,
    pub quote: String,
    pub source_id: String,
    pub confidence: f64,
    pub contradictions: Vec<String>,
    pub verified: bool,
}

/// A task the planner put on the DAG.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Subtask {
    pub id: String,
    pub title: String,
    pub prompt: String,
    pub sources: Vec<SourceSpec>,
    pub verify: String,
    /// "pending" | "running" | "done" | "skipped".
    pub status: String,
    pub claims: Vec<Claim>,
}

/// A pointer to a source the planner asked for. The kind decides which internal Rust function reads it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SourceSpec {
    /// A web page, read by the native page reader.
    Web { url: String },
    /// A local file, converted by the document converter.
    Doc { path: String },
    /// Vault notes matching a query.
    Vault { query: String },
    /// Code references for a name.
    Ast { name: String },
    /// Transcript / code search over this workspace.
    Search { query: String },
    /// Re-examine a source already fetched by an earlier node (used by Reflexion follow-ups). No new
    /// fetch happens; the retained text is reused so the worker context stays bounded and stable.
    Refetch { source_id: String },
}

/// The whole job, persisted one node at a time under the session's research folder.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Job {
    pub id: String,
    pub session_id: String,
    pub query: String,
    pub status: Status,
    pub subtasks: Vec<Subtask>,
    pub sources: Vec<Source>,
    /// The last node that finished before a cancel or failure; resume continues after it.
    pub last_node: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub report: Option<String>,
    pub error: Option<String>,
}

/// The source provider: how the engine turns a planner's pointer into retained text. Every kind is
/// read by the app's own Rust functions, never over HTTP.
pub struct NativeSourceProvider {
    pub data_dir: PathBuf,
    pub exe_dir: PathBuf,
}

impl NativeSourceProvider {
    async fn fetch(&self, spec: &SourceSpec) -> Option<Source> {
        match spec {
            SourceSpec::Web { url } => {
                let body = serde_json::json!({ "url": url });
                let (value, status) = crate::api::web::web_read_page(&self.data_dir, &body.to_string().as_bytes()).await;
                if status != StatusCode::OK || value["ok"].as_bool() != Some(true) {
                    return None;
                }
                let text = value["text"].as_str().unwrap_or("").to_string();
                if text.is_empty() {
                    return None;
                }
                Some(Source {
                    id: String::new(),
                    kind: "web".to_string(),
                    title: value["url"].as_str().unwrap_or(url).to_string(),
                    url: Some(url.clone()),
                    text,
                })
            }
            SourceSpec::Doc { path } => {
                let (report, _reason) = crate::docs::read_file_report(&self.exe_dir, path);
                let Some(report) = report else { return None };
                let text = crate::docs::report_text(&report);
                if text.is_empty() {
                    return None;
                }
                Some(Source {
                    id: String::new(),
                    kind: crate::docs::report_kind(&report),
                    title: crate::docs::report_title(&report),
                    url: None,
                    text,
                })
            }
            SourceSpec::Vault { query } => {
                let value = crate::api::vault::search(&self.data_dir, query, 12, 8);
                let matches = value.get("matches").and_then(Value::as_array).cloned().unwrap_or_default();
                if matches.is_empty() {
                    return None;
                }
                let mut text = String::new();
                for m in &matches {
                    if let Some(t) = m.get("text").and_then(Value::as_str) {
                        text.push_str(&format!("{}: {}\n", m.get("file").and_then(Value::as_str).unwrap_or(""), t));
                    }
                    if let Some(lines) = m.get("context").and_then(Value::as_array) {
                        for line in lines {
                            if let (Some(l), Some(t)) = (line.get("line").and_then(Value::as_u64), line.get("text").and_then(Value::as_str)) {
                                text.push_str(&format!("  {l}: {t}\n"));
                            }
                        }
                    }
                }
                if text.is_empty() {
                    return None;
                }
                Some(Source {
                    id: String::new(),
                    kind: "vault".to_string(),
                    title: format!("vault search: {query}"),
                    url: None,
                    text,
                })
            }
            SourceSpec::Ast { name } => {
                // `skip` is the file being edited; research has none, so pass an empty path that matches nothing.
                let value = crate::api::ast_api::find_references_grouped(&self.exe_dir, name, std::path::Path::new(""), 20);
                if value.get("total").and_then(Value::as_u64).unwrap_or(0) == 0 {
                    return None;
                }
                let text = value.to_string();
                Some(Source {
                    id: String::new(),
                    kind: "ast".to_string(),
                    title: format!("references for {name}"),
                    url: None,
                    text,
                })
            }
            SourceSpec::Refetch { .. } => {
                // The source is already retained in the job; there is nothing to fetch.
                None
            }
            SourceSpec::Search { query } => {
                // Search the app's own source tree: collect code files (bounded by the walker), then
                // run the parallel scan over them. History is not available to this provider, so the
                // chat side stays empty and only code hits are returned.
                let mut files: Vec<PathBuf> = Vec::new();
                crate::search_engine::collect_code_files(&self.exe_dir, 4, &mut files);
                let (_chat, code) = crate::search_engine::search_parallel(&[], &files, query.clone());
                let mut text = String::new();
                for hit in &code {
                    text.push_str(&format!("code: {}\n", hit.text));
                }
                if text.is_empty() {
                    return None;
                }
                Some(Source {
                    id: String::new(),
                    kind: "search".to_string(),
                    title: format!("search: {query}"),
                    url: None,
                    text,
                })
            }
        }
    }
}

/// The research inference clients: one no-proxy client for a loopback engine base and one
/// proxy-aware client for anything off-box. Both carry a five-second connect timeout and a
/// ten-minute total timeout, so a wedged engine stalls one job instead of every shared client in
/// the app (the shared buffered client's short cap used to abort long generations).
fn research_clients() -> &'static (Result<reqwest::Client, String>, Result<reqwest::Client, String>) {
    static CLIENTS: OnceLock<(Result<reqwest::Client, String>, Result<reqwest::Client, String>)> = OnceLock::new();
    CLIENTS.get_or_init(|| {
        let build = |no_proxy: bool| {
            let mut builder = reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .timeout(Duration::from_secs(600));
            if no_proxy {
                builder = builder.no_proxy();
            }
            builder.build().map_err(|e| format!("could not construct research HTTP client: {e}"))
        };
        (build(true), build(false))
    })
}

/// Whether a base URL points at this machine. A loopback engine base must never route through a
/// proxy: an external proxy would send the request back out and break local research.
fn is_loopback_base(base_url: &str) -> bool {
    match reqwest::Url::parse(base_url) {
        Ok(url) => {
            let host = url
                .host_str()
                .map(|h| h.trim_start_matches('[').trim_end_matches(']'))
                .unwrap_or("");
            matches!(host, "127.0.0.1" | "localhost" | "::1")
        }
        Err(_) => false,
    }
}

/// Pick the client for one engine base: no proxy for loopback, proxy-aware otherwise.
fn research_client_for(base_url: &str) -> Result<&'static reqwest::Client, String> {
    let (loopback_client, proxied_client) = research_clients();
    let slot = if is_loopback_base(base_url) {
        loopback_client
    } else {
        proxied_client
    };
    slot.as_ref().map_err(Clone::clone)
}

/// Poll a cancellation flag every 100 ms; resolves the moment the flag is set. Dropped as soon as
/// the paired request future finishes, so it never outlives the call it watches.
async fn cancel_watch(flag: &AtomicBool) {
    loop {
        if flag.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The engine's inference client: a dedicated research client with the engine auth header attached
/// when a key is set. The base URL is injected so tests point at a mock server and production
/// passes the live engine base. When a cancellation flag is given, the in-flight request is
/// aborted the moment the flag is set instead of waiting out the engine.
async fn engine_call(
    base_url: &str,
    request: &Value,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<String, String> {
    let client = research_client_for(base_url)?;
    // Stage 2A: research plans run against whatever base this app was pointed at. A non-loopback
    // base is an external OpenAI-compatible server, so the request is sanitized through the
    // StrictOpenAi allow-list; the loopback worker keeps every llama.cpp key. Stage 3B: the
    // profile card's switch gates the pass. The model name is the job's own, never the profile's
    // override - a research job names its model, so no rewrite happens here.
    let mut request = request.clone();
    if !is_loopback_base(base_url) {
        crate::api::strict_openai::sanitize_external(&mut request);
    }
    let request_fut = engine::with_engine_auth(
        client
            .post(format!("{}/chat/completions", base_url))
            .header("content-type", "application/json"),
    )
    .body(Bytes::from(request.to_string()))
    .send();
    let sent = match cancel {
        Some(flag) => tokio::select! {
            sent = request_fut => sent,
            _ = cancel_watch(&flag) => return Err("cancelled".to_string()),
        },
        None => request_fut.await,
    };
    match sent {
        Ok(resp) if resp.status().is_success() => {
            let raw = crate::net_guards::bounded_io::read_response_capped(resp, 16 * 1024 * 1024)
                .await
                .map_err(|e| match e {
                    crate::net_guards::bounded_io::ReadCapError::TooLarge(limit) => {
                        format!("the engine answer exceeded the {limit}-byte limit")
                    }
                    crate::net_guards::bounded_io::ReadCapError::Transport(why) => {
                        format!("the engine answer could not be read: {why}")
                    }
                })?;
            let parsed: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
            Ok(parsed
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string())
        }
        Ok(resp) => Err(format!("the engine refused the request: status {}", resp.status())),
        Err(why) => Err(format!("could not reach the engine: {why}")),
    }
}

/// Strip thinking blocks from an engine answer before it is parsed as JSON. A reasoning model can
/// open a think block and answer inside it; the paired block (opening tag through closing tag) is
/// removed, an unclosed block swallows the rest of the answer because nothing after it is
/// trustworthy, and a stray closing tag with no opener removes everything up to it.
pub(crate) fn strip_think_blocks(text: &str) -> String {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let open_at = rest.find(OPEN);
        let close_at = rest.find(CLOSE);
        match (open_at, close_at) {
            (None, None) => {
                out.push_str(rest);
                break;
            }
            // A closer before any opener is stray text: drop everything up to and including it.
            (Some(o), Some(c)) if c < o => {
                rest = &rest[c + CLOSE.len()..];
            }
            (None, Some(c)) => {
                out.push_str(&rest[..c]);
                rest = &rest[c + CLOSE.len()..];
            }
            (Some(o), _) => {
                out.push_str(&rest[..o]);
                let after_open = &rest[o + OPEN.len()..];
                match after_open.find(CLOSE) {
                    // The block runs opener to closer; both are dropped, text after continues.
                    Some(c) => rest = &after_open[c + CLOSE.len()..],
                    // An opener with no closer swallows the rest of the answer.
                    None => break,
                }
            }
        }
    }
    out
}

/// Extract the first JSON object or array from an engine answer: thinking blocks are stripped
/// first, then the scan finds the first balanced brace or bracket (string- and escape-aware) and
/// parses it. The planner and the extraction worker both parse through this so a chatty or
/// reasoning answer never fails parsing.
pub(crate) fn extract_answer_json(text: &str) -> Option<Value> {
    let cleaned = strip_think_blocks(text);
    let start = cleaned.find(['{', '['])?;
    let rest = &cleaned[start..];
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, ch) in rest.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' | '[' => depth += 1,
            '}' | ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return serde_json::from_str(&rest[..=offset]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

/// The research engine: one base URL for inference plus one source provider. A single instance walks
/// its job to completion; it never runs two nodes at once.
pub struct ResearchEngine {
    base_url: String,
    provider: Arc<NativeSourceProvider>,
}

impl ResearchEngine {
    pub(crate) fn base_url(&self) -> &str {
        &self.base_url
    }

    pub(crate) fn provider(&self) -> &Arc<NativeSourceProvider> {
        &self.provider
    }

    /// Production wiring: the live engine base and the native source provider.
    pub fn native(state: &AppState, base_url: String) -> Self {
        Self {
            base_url,
            provider: Arc::new(NativeSourceProvider {
                data_dir: state.data_dir.clone(),
                exe_dir: state.exe_dir.clone(),
            }),
        }
    }

    /// Run (or resume) a job to completion. On a fresh job the planner builds the DAG; on a resumed
    /// job the persisted DAG is reused and only the unfinished nodes run.
    pub async fn run(&self, state: &AppState, session_id: &str, job_id: &str, query: &str) -> Result<Job, String> {
        let mut job = load_job(state, session_id, job_id)
            .unwrap_or_else(|| Job::new(session_id, job_id, query));

        // A finished job is idempotent: re-running it answers the stored report instead of redoing work.
        if job.status == Status::Done {
            return Ok(job);
        }

        // Stage 1: plan. Only when the DAG has not been persisted yet (a resume reuses it).
        if job.subtasks.is_empty() {
            job.status = Status::Planning;
            save_job(state, &job)?;
            let cancel = cancel_flag(state, session_id, job_id);
            let subtasks = planner::plan(query, &self.base_url, cancel).await?;
            job.subtasks = subtasks;
            job.last_node = None;
            save_job(state, &job)?;
        }

        // Stage 2: run each unfinished subtask sequentially, persisting after every node.
        job.status = Status::Running;
        save_job(state, &job)?;
        for i in 0..job.subtasks.len() {
            if cancelled(state, session_id, job_id) {
                job.status = Status::Cancelled;
                save_job(state, &job)?;
                return Ok(job);
            }
            if job.subtasks[i].status == "done" || job.subtasks[i].status == "skipped" {
                continue;
            }
            job.subtasks[i].status = "running".to_string();
            save_job(state, &job)?;
            let claims = scratchpad::run_subtask(state, self, job_id, &mut job, i).await;
            match claims {
                Ok(claims) => {
                    job.subtasks[i].claims = claims;
                    job.subtasks[i].status = "done".to_string();
                    let last_id = job.subtasks[i].id.clone();
                    job.last_node = Some(last_id);
                    save_job(state, &job)?;
                }
                Err(_why) => {
                    // A cancel that landed mid-node is not a failure: the interrupted node keeps its
                    // pending status (it is never marked skipped), the job settles as cancelled, and
                    // the loop exits so a subsequent resume re-runs exactly this node.
                    if cancelled(state, session_id, job_id) {
                        job.subtasks[i].status = "pending".to_string();
                        job.status = Status::Cancelled;
                        save_job(state, &job)?;
                        return Ok(job);
                    }
                    // A node that cannot be answered is skipped, not fatal: the rest of the DAG still
                    // runs and the report names what was missing.
                    job.subtasks[i].status = "skipped".to_string();
                    job.subtasks[i].claims = Vec::new();
                    save_job(state, &job)?;
                }
            }
        }

        // Stage 3: deterministic evidence verification plus a bounded Reflexion round.
        job.status = Status::Evidence;
        save_job(state, &job)?;
        evidence::verify_and_reflexion(state, self, job_id, &mut job).await;
        if cancelled(state, session_id, job_id) {
            job.status = Status::Cancelled;
            save_job(state, &job)?;
            return Ok(job);
        }

        // Stage 4: synthesize the cited report strictly from verified evidence.
        job.status = Status::Synthesizing;
        save_job(state, &job)?;
        let cancel = cancel_flag(state, session_id, job_id);
        match synth::synthesize(&self.base_url, &job, cancel).await {
            Ok(report) => {
                job.report = Some(report);
                job.status = Status::Done;
                save_job(state, &job)?;
                Ok(job)
            }
            Err(why) => {
                job.status = Status::Failed;
                job.error = Some(why);
                save_job(state, &job)?;
                Ok(job)
            }
        }
    }
}

/// The cancellation flag for one job, if one is registered. Keyed by both ids: a job id is only
/// unique inside its session, so keying by job id alone let one session cancel another session's
/// job that happened to share the id. `None` means the job is not running in this process.
pub fn cancel_flag(state: &AppState, session_id: &str, job_id: &str) -> Option<Arc<AtomicBool>> {
    state
        .research_cancel
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(session_id.to_string(), job_id.to_string()))
        .cloned()
}

/// Whether a job has been asked to stop.
pub fn cancelled(state: &AppState, session_id: &str, job_id: &str) -> bool {
    cancel_flag(state, session_id, job_id)
        .map(|f| f.load(std::sync::atomic::Ordering::Relaxed))
        .unwrap_or(false)
}

/// The persisted state or live-worker result that prevented a job claim.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ClaimError {
    Running,
    AlreadyDone,
    Settled(Option<String>),
    NotFound,
}

/// Claim one job while holding the registry lock. The persisted read and the live-flag insertion
/// are one transaction: two start/resume requests cannot both spawn a worker for the same ids.
/// The active flag remains present until the worker has saved its final state and its guard drops.
fn claim_job(
    state: &AppState,
    session_id: &str,
    job_id: &str,
    resume: bool,
) -> Result<(Option<Job>, Arc<AtomicBool>), ClaimError> {
    let mut flags = state
        .research_cancel
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let key = (session_id.to_string(), job_id.to_string());
    let existing = load_job(state, session_id, job_id);
    if let Some(job) = &existing {
        match job.status {
            Status::Done => return Err(ClaimError::AlreadyDone),
            Status::Cancelled | Status::Failed if !resume => {
                return Err(ClaimError::Settled(job.error.clone()));
            }
            _ => {}
        }
    } else if resume {
        return Err(ClaimError::NotFound);
    }
    if flags.contains_key(&key) {
        return Err(ClaimError::Running);
    }
    let flag = Arc::new(AtomicBool::new(false));
    flags.insert(key, flag.clone());
    Ok((existing, flag))
}

fn claim_error(error: ClaimError, job_id: &str) -> (Value, StatusCode) {
    match error {
        ClaimError::Running => (
            serde_json::json!({ "status": "running", "job_id": job_id }),
            StatusCode::CONFLICT,
        ),
        ClaimError::AlreadyDone => (
            serde_json::json!({ "status": "already_done", "job_id": job_id }),
            StatusCode::CONFLICT,
        ),
        ClaimError::Settled(error) => (
            serde_json::json!({ "status": "settled", "job_id": job_id, "error": error.unwrap_or_default() }),
            StatusCode::CONFLICT,
        ),
        ClaimError::NotFound => (
            serde_json::json!({ "status": "not_found", "job_id": job_id }),
            StatusCode::NOT_FOUND,
        ),
    }
}

/// RAII guard: clears only the flag owned by this worker. A stale guard can never remove a newer
/// claim, and a panicking run still releases its claim after its final state has been persisted.
pub(crate) struct CancelClearGuard {
    state: Arc<AppState>,
    session_id: String,
    job_id: String,
    flag: Arc<AtomicBool>,
}

impl CancelClearGuard {
    fn new(state: &Arc<AppState>, session_id: &str, job_id: &str, flag: Arc<AtomicBool>) -> Self {
        Self {
            state: state.clone(),
            session_id: session_id.to_string(),
            job_id: job_id.to_string(),
            flag,
        }
    }
}

impl Drop for CancelClearGuard {
    fn drop(&mut self) {
        clear_cancel(&self.state, &self.session_id, &self.job_id, &self.flag);
    }
}

/// Clear the cancellation flag only if it is still the flag owned by this worker.
fn clear_cancel(state: &AppState, session_id: &str, job_id: &str, flag: &Arc<AtomicBool>) {
    let mut flags = state
        .research_cancel
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let key = (session_id.to_string(), job_id.to_string());
    if flags.get(&key).map(|current| Arc::ptr_eq(current, flag)).unwrap_or(false) {
        flags.remove(&key);
    }
}

/// The research folder for one session: `data/sessions/{session_id}/research`.
pub fn research_dir(state: &AppState, session_id: &str) -> PathBuf {
    state.data_dir.join("sessions").join(session_id).join("research")
}

/// The job file: `data/sessions/{session_id}/research/{job_id}.json`.
pub fn job_path(state: &AppState, session_id: &str, job_id: &str) -> PathBuf {
    research_dir(state, session_id).join(format!("{job_id}.json"))
}

/// Load a persisted job, or `None` if it does not exist yet.
pub fn load_job(state: &AppState, session_id: &str, job_id: &str) -> Option<Job> {
    let path = job_path(state, session_id, job_id);
    let Ok(bytes) = std::fs::read(&path) else {
        return None;
    };
    serde_json::from_slice(&bytes).ok()
}

/// Persist a job through the shared atomic writer. Its unique same-folder temp file, sync and
/// retrying rename prevent concurrent writers or a stale predictable temp path from corrupting or
/// blocking a job update.
pub fn save_job(state: &AppState, job: &Job) -> Result<(), String> {
    let path = job_path(state, &job.session_id, &job.id);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create research dir: {e}"))?;
    }
    let bytes = serde_json::to_string(job).map_err(|e| format!("cannot serialize the job: {e}"))?;
    crate::compat::atomic_write_file(&path, &bytes).map_err(|e| format!("cannot save the job: {e}"))
}

/// Mark a job failed without discarding its persisted DAG, retained sources or prior report.
fn fail_job(state: &AppState, session_id: &str, job_id: &str, query: &str, why: String) {
    let mut job = load_job(state, session_id, job_id)
        .unwrap_or_else(|| Job::new(session_id, job_id, query));
    job.status = Status::Failed;
    job.error = Some(why);
    let _ = save_job(state, &job);
}

/// Bounded retention: keep at most `max_recent` settled jobs per session (done / cancelled / failed),
/// dropping the oldest first. Running jobs are never pruned.
pub fn prune_jobs(state: &AppState, session_id: &str, max_recent: usize) {
    let dir = research_dir(state, session_id);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    let mut settled: Vec<(String, String)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.ends_with(".json") {
            continue;
        }
        let job_id = name.trim_end_matches(".json").to_string();
        let job = match load_job(state, session_id, &job_id) {
            Some(job) => job,
            None => continue,
        };
        if matches!(job.status, Status::Done | Status::Cancelled | Status::Failed) {
            settled.push((job_id, job.updated_at.clone()));
        }
    }
    // ISO-8601 UTC strings sort lexicographically by time; drop the oldest beyond the cap.
    settled.sort_by(|a, b| a.1.cmp(&b.1));
    while settled.len() > max_recent {
        let job_id = settled.remove(0).0;
        let _ = std::fs::remove_file(job_path(state, session_id, &job_id));
    }
}

/// The same ISO-8601 UTC clock the transcript layer writes, kept local so this module needs no new
/// crate and no reach into `compat`'s private helpers. Std-only civil-date walk.
fn now_iso() -> String {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let secs = (ms / 1000) as i64;
    let millis = ms % 1000;
    let days = secs.div_euclid(86_400);
    let second_of_day = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    let h = second_of_day / 3600;
    let mi = (second_of_day % 3600) / 60;
    let s = second_of_day % 60;
    format!("{year:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{millis:03}Z")
}

/// The routes this module exposes. Each returns a JSON value and a status; the dispatcher wraps them.
/// `start` and `resume` take `&Arc<AppState>` so they can clone the Arc into a background task; the
/// other two only read state and take `&AppState` like the rest of the API layer.
pub(crate) async fn start(state: &Arc<AppState>, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return (json_error("body is not json"), StatusCode::BAD_REQUEST),
    };
    let session_id = parsed.get("session_id").and_then(Value::as_str).unwrap_or("").to_string();
    let job_id = parsed.get("job_id").and_then(Value::as_str).unwrap_or("").to_string();
    let query = parsed.get("query").and_then(Value::as_str).unwrap_or("").to_string();

    if let Err(why) = validate_id(&session_id) {
        return (json_error(&format!("session_id: {why}")), StatusCode::BAD_REQUEST);
    }
    if let Err(why) = validate_id(&job_id) {
        return (json_error(&format!("job_id: {why}")), StatusCode::BAD_REQUEST);
    }
    if query.trim().is_empty() {
        return (json_error("query is required"), StatusCode::BAD_REQUEST);
    }

    // Claim the persisted job and its live flag in one transaction. A stale in-flight status with
    // no active worker remains resumable after a crash or panic.
    let (_, flag) = match claim_job(state, &session_id, &job_id, false) {
        Ok(claimed) => claimed,
        Err(error) => return claim_error(error, &job_id),
    };

    // Hand the claimed job to a background task so the request returns immediately and the person
    // can poll or cancel.
    let engine = ResearchEngine::native(state, crate::api::engine_base());
    let state_clone = state.clone();
    let session_id_clone = session_id.clone();
    let job_id_clone = job_id.clone();
    let query_clone = query.clone();
    // Construct the guard before spawning so task cancellation before its first poll also releases
    // the claim through Drop.
    let clear = CancelClearGuard::new(&state_clone, &session_id_clone, &job_id_clone, flag);
    tokio::spawn(async move {
        let _clear = clear;
        match engine.run(&state_clone, &session_id_clone, &job_id_clone, &query_clone).await {
            Ok(job) => {
                prune_jobs(&state_clone, &job.session_id, 20);
            }
            Err(why) => {
                fail_job(&state_clone, &session_id_clone, &job_id_clone, &query_clone, why);
            }
        }
    });

    (
        serde_json::json!({ "status": "started", "job_id": job_id, "session_id": session_id }),
        StatusCode::CREATED,
    )
}

/// `GET /api/research/status` - the persisted state of one job.
pub(crate) async fn status(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return (json_error("body is not json"), StatusCode::BAD_REQUEST),
    };
    let session_id = parsed.get("session_id").and_then(Value::as_str).unwrap_or("").to_string();
    let job_id = parsed.get("job_id").and_then(Value::as_str).unwrap_or("").to_string();

    if let Err(why) = validate_id(&session_id) {
        return (json_error(&format!("session_id: {why}")), StatusCode::BAD_REQUEST);
    }
    if let Err(why) = validate_id(&job_id) {
        return (json_error(&format!("job_id: {why}")), StatusCode::BAD_REQUEST);
    }

    match load_job(state, &session_id, &job_id) {
        Some(job) => {
            // Drop the retained source text from the status answer: it is large and not needed by a
            // poller. The report stays when present.
            let mut view = job.clone();
            for s in &mut view.sources {
                s.text.clear();
            }
            (serde_json::to_value(&view).unwrap_or(Value::Null), StatusCode::OK)
        }
        None => (
            serde_json::json!({ "status": "not_found", "job_id": job_id }),
            StatusCode::NOT_FOUND,
        ),
    }
}

/// `POST /api/research/cancel` - ask a running job to stop at the next node boundary.
pub(crate) async fn cancel(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return (json_error("body is not json"), StatusCode::BAD_REQUEST),
    };
    let session_id = parsed.get("session_id").and_then(Value::as_str).unwrap_or("").to_string();
    let job_id = parsed.get("job_id").and_then(Value::as_str).unwrap_or("").to_string();

    if let Err(why) = validate_id(&session_id) {
        return (json_error(&format!("session_id: {why}")), StatusCode::BAD_REQUEST);
    }
    if let Err(why) = validate_id(&job_id) {
        return (json_error(&format!("job_id: {why}")), StatusCode::BAD_REQUEST);
    }

    match cancel_flag(state, &session_id, &job_id) {
        Some(flag) => {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
            (serde_json::json!({ "status": "cancelling", "job_id": job_id }), StatusCode::OK)
        }
        None => {
            // No live flag: the job either never started or already settled. Answer honestly.
            match load_job(state, &session_id, &job_id) {
                Some(job) => (
                    serde_json::json!({ "status": job.status.as_str(), "job_id": job_id }),
                    StatusCode::OK,
                ),
                None => (
                    serde_json::json!({ "status": "not_found", "job_id": job_id }),
                    StatusCode::NOT_FOUND,
                ),
            }
        }
    }
}

/// `POST /api/research/resume` - continue a cancelled or failed job from its last persisted node.
pub(crate) async fn resume(state: &Arc<AppState>, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return (json_error("body is not json"), StatusCode::BAD_REQUEST),
    };
    let session_id = parsed.get("session_id").and_then(Value::as_str).unwrap_or("").to_string();
    let job_id = parsed.get("job_id").and_then(Value::as_str).unwrap_or("").to_string();

    if let Err(why) = validate_id(&session_id) {
        return (json_error(&format!("session_id: {why}")), StatusCode::BAD_REQUEST);
    }
    if let Err(why) = validate_id(&job_id) {
        return (json_error(&format!("job_id: {why}")), StatusCode::BAD_REQUEST);
    }

    // A settled job can be resumed, but only through the same atomic claim as start. A persisted
    // in-flight status without an active worker remains recoverable after a crash.
    let (job, flag) = match claim_job(state, &session_id, &job_id, true) {
        Ok(claimed) => claimed,
        Err(error) => return claim_error(error, &job_id),
    };
    let Some(job) = job else {
        return (json_error("the job disappeared before resume"), StatusCode::NOT_FOUND);
    };
    let query_clone = job.query.clone();
    let engine = ResearchEngine::native(state, crate::api::engine_base());
    let state_clone = state.clone();
    let session_id_clone = session_id.clone();
    let job_id_clone = job_id.clone();
    let clear = CancelClearGuard::new(&state_clone, &session_id_clone, &job_id_clone, flag);
    tokio::spawn(async move {
        let _clear = clear;
        match engine.run(&state_clone, &session_id_clone, &job_id_clone, &query_clone).await {
            Ok(_) => {
                prune_jobs(&state_clone, &session_id_clone, 20);
            }
            Err(why) => {
                fail_job(&state_clone, &session_id_clone, &job_id_clone, &query_clone, why);
            }
        }
    });

    (
        serde_json::json!({ "status": "resumed", "job_id": job_id }),
        StatusCode::OK,
    )
}

fn json_error(message: &str) -> Value {
    serde_json::json!({ "status": "error", "error": message })
}

/// Validate a session or job id: non-empty, at most 64 bytes, no path separators, no embedded
/// dot-dot (traversal), and no whitespace or control characters. The id becomes a file name inside
/// the research folder, so anything that could escape it is refused.
pub fn validate_id(id: &str) -> Result<(), String> {
    if id.is_empty() {
        return Err("empty".to_string());
    }
    if id.len() > 64 {
        return Err("too long".to_string());
    }
    if id.contains('/') || id.contains('\\') {
        return Err("path separators are not allowed".to_string());
    }
    if id.contains("..") {
        return Err("dot-dot is traversal".to_string());
    }
    if id.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("whitespace and control characters are not allowed".to_string());
    }
    Ok(())
}

impl Job {
    pub fn new(session_id: &str, job_id: &str, query: &str) -> Self {
        let now = now_iso();
        Self {
            id: job_id.to_string(),
            session_id: session_id.to_string(),
            query: query.to_string(),
            status: Status::Planning,
            subtasks: Vec::new(),
            sources: Vec::new(),
            last_node: None,
            created_at: now.clone(),
            updated_at: now,
            report: None,
            error: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_id_rejects_traversal_and_bad_chars() {
        assert!(validate_id("good-id_1").is_ok());
        assert!(validate_id("..").is_err(), "dot-dot is traversal");
        assert!(validate_id("a/../../b").is_err(), "forward slash");
        assert!(validate_id("a\\..\\b").is_err(), "backslash");
        assert!(validate_id("a..b").is_err(), "embedded dot-dot");
        assert!(validate_id("").is_err(), "empty");
        assert!(validate_id("a b").is_err(), "space is unsafe");
        assert!(validate_id("a\nb").is_err(), "newline is unsafe");
        assert!(validate_id("a\0b").is_err(), "NUL is unsafe");
        assert!(validate_id("a\u{1}b").is_err(), "control characters are unsafe");
        assert!(validate_id(&"x".repeat(65)).is_err(), "too long");
    }

    #[test]
    fn job_path_stays_inside_the_research_folder() {
        let state = crate::AppState::new(std::path::PathBuf::from("/r"), std::path::PathBuf::from("/data"));
        let path = job_path(&state, "s1", "j1");
        assert_eq!(path, std::path::PathBuf::from("/data/sessions/s1/research/j1.json"));
    }

    #[test]
    fn save_and_load_roundtrip() {
        let state = crate::AppState::new(std::path::PathBuf::from("/r"), std::path::PathBuf::from("/tmp/unstrata-research-rt"));
        let job = Job::new("s1", "j1", "q");
        assert!(save_job(&state, &job).is_ok());
        let loaded = load_job(&state, "s1", "j1").expect("the job is on disk");
        assert_eq!(loaded.id, "j1");
        assert_eq!(loaded.query, "q");
        assert_eq!(loaded.status, Status::Planning);
        let _ = std::fs::remove_dir_all("/tmp/unstrata-research-rt");
    }

    #[test]
    fn save_job_ignores_a_stale_predictable_temp_path() {
        let dir = std::env::temp_dir().join(format!("unstrata-research-stale-temp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        let job = Job::new("s1", "j1", "q");
        let path = job_path(&state, "s1", "j1");
        std::fs::create_dir_all(path.parent().expect("job parent")).expect("research folder");
        std::fs::create_dir_all(path.with_extension("json.tmp")).expect("stale temp directory");
        save_job(&state, &job).expect("a stale old temp path must not block an atomic save");
        assert_eq!(load_job(&state, "s1", "j1").expect("job was saved").query, "q");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_live_job_claim_is_not_replaced() {
        let state = crate::AppState::new(std::path::PathBuf::from("/r"), std::path::PathBuf::from("/data"));
        let (_, first) = claim_job(&state, "s1", "j1", false).expect("first claim");
        assert!(matches!(claim_job(&state, "s1", "j1", false), Err(ClaimError::Running)));
        assert!(std::sync::Arc::ptr_eq(&first, &cancel_flag(&state, "s1", "j1").expect("live flag")));
        clear_cancel(&state, "s1", "j1", &first);
        let (_, second) = claim_job(&state, "s1", "j1", false).expect("claim after settlement");
        assert!(!std::sync::Arc::ptr_eq(&first, &second));
        clear_cancel(&state, "s1", "j1", &second);
    }

    #[test]
    fn concurrent_job_claims_have_exactly_one_winner() {
        let state = std::sync::Arc::new(crate::AppState::new(
            std::path::PathBuf::from("/r"),
            std::path::PathBuf::from("/data"),
        ));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..2 {
                let state = state.clone();
                let barrier = barrier.clone();
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    claim_job(&state, "s1", "j1", false)
                }));
            }
            let mut winners = 0;
            let mut running = 0;
            for handle in handles {
                match handle.join().expect("claim thread") {
                    Ok(_) => winners += 1,
                    Err(ClaimError::Running) => running += 1,
                    other => panic!("unexpected claim result: {other:?}"),
                }
            }
            assert_eq!(winners, 1, "exactly one worker may be claimed");
            assert_eq!(running, 1, "the other request must observe the live claim");
        });
    }

    #[test]
    fn fail_job_preserves_the_persisted_research_state() {
        let dir = std::env::temp_dir().join(format!("unstrata-research-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        let mut job = Job::new("s1", "j1", "q");
        job.status = Status::Running;
        job.subtasks.push(Subtask {
            id: "s1".to_string(),
            title: "retained".to_string(),
            prompt: "p".to_string(),
            sources: Vec::new(),
            verify: "v".to_string(),
            status: "done".to_string(),
            claims: Vec::new(),
        });
        job.sources.push(Source {
            id: "src-1".to_string(),
            kind: "vault".to_string(),
            title: "retained source".to_string(),
            url: None,
            text: "retained text".to_string(),
        });
        job.report = Some("prior report".to_string());
        save_job(&state, &job).expect("fixture saved");
        fail_job(&state, "s1", "j1", "q", "engine failed".to_string());
        let failed = load_job(&state, "s1", "j1").expect("failed job saved");
        assert_eq!(failed.status, Status::Failed);
        assert_eq!(failed.error.as_deref(), Some("engine failed"));
        assert_eq!(failed.subtasks.len(), 1, "the DAG survives failure");
        assert_eq!(failed.sources.len(), 1, "retained sources survive failure");
        assert_eq!(failed.report.as_deref(), Some("prior report"), "the prior report survives failure");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn aborted_research_task_releases_its_claim() {
        let state = std::sync::Arc::new(crate::AppState::new(
            std::path::PathBuf::from("/r"),
            std::path::PathBuf::from("/data"),
        ));
        let (_, flag) = claim_job(&state, "s1", "j1", false).expect("claim");
        let clear = CancelClearGuard::new(&state, "s1", "j1", flag);
        let task = tokio::spawn(async move {
            let _clear = clear;
            std::future::pending::<()>().await;
        });
        task.abort();
        let _ = task.await;
        assert!(cancel_flag(&state, "s1", "j1").is_none(), "an unpolled task must not leave a live claim");
    }
}
