#[allow(dead_code)]
pub mod editor;
#[allow(dead_code)]
pub mod term;

use futures::StreamExt;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::future::Future;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use term::{ColorDepth, Role, Theme};

const CONTROL_TIMEOUT_SECS: u64 = 15;
const TOOL_TIMEOUT_SECS: u64 = 45;
const DEFAULT_MAX_STEPS: usize = 12;
const MAX_TOOL_RESULT_CHARS: usize = 48_000;
const REPEAT_FAIL_LIMIT: usize = 3;

static TURN_ACTIVE: AtomicBool = AtomicBool::new(false);
static CANCEL_GEN: AtomicU64 = AtomicU64::new(0);
static CTRL_INSTALLED: AtomicBool = AtomicBool::new(false);

struct TurnActiveGuard;

impl TurnActiveGuard {
    fn enter() -> Self {
        TURN_ACTIVE.store(true, Ordering::SeqCst);
        Self
    }
}

impl Drop for TurnActiveGuard {
    fn drop(&mut self) {
        TURN_ACTIVE.store(false, Ordering::SeqCst);
    }
}

fn is_cancelled(start_gen: u64) -> bool {
    CANCEL_GEN.load(Ordering::SeqCst) != start_gen
}

#[cfg(windows)]
fn install_ctrl_handler() {
    if CTRL_INSTALLED.swap(true, Ordering::SeqCst) {
        return;
    }
    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;
    unsafe extern "system" fn handler(ctrl_type: u32) -> i32 {
        if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT)
            && TURN_ACTIVE.load(Ordering::SeqCst)
        {
            CANCEL_GEN.fetch_add(1, Ordering::SeqCst);
            return 1;
        }
        0
    }
    extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }
    unsafe {
        let _ = SetConsoleCtrlHandler(Some(handler), 1);
    }
}

#[cfg(not(windows))]
fn install_ctrl_handler() {
    let _ = CTRL_INSTALLED.swap(true, Ordering::SeqCst);
}

async fn await_or_cancel<F, T>(fut: F, start_gen: u64) -> Option<T>
where
    F: Future<Output = T>,
{
    tokio::pin!(fut);
    loop {
        if is_cancelled(start_gen) {
            return None;
        }
        tokio::select! {
            out = &mut fut => return Some(out),
            _ = tokio::time::sleep(Duration::from_millis(40)) => {}
        }
    }
}

mod ext;
mod ext2;

#[derive(Clone, Debug)]
struct CliPrefs {
    thinking_local: String,
    thinking_cloud: String,
    think_view: String,
    models_dirs: Vec<String>,
    last_model: Option<String>,
}

impl Default for CliPrefs {
    fn default() -> Self {
        Self {
            thinking_local: String::from("auto"),
            thinking_cloud: String::from("auto"),
            think_view: String::from("full"),
            models_dirs: Vec::new(),
            last_model: None,
        }
    }
}

#[derive(Clone, Debug)]
struct ScannedModel {
    display_name: String,
    launch_path: String,
    folder: String,
    total_bytes: u64,
    shards_found: usize,
    shards_total: usize,
    has_mmproj: bool,
}

struct CliOptions {
    attach_url: Option<String>,
    token: Option<String>,
    data_dir: Option<PathBuf>,
    model: Option<String>,
    models_dirs: Vec<PathBuf>,
    scan_models: bool,
    no_pick: bool,
    auto_start: bool,
    cloud_url: Option<String>,
    cloud_model: Option<String>,
    cloud_key: Option<String>,
    strict_openai: Option<bool>,
    thinking: Option<String>,
    mode_flag: Option<String>,
    no_clear: bool,
    prompt: Option<String>,
    unlimited: bool,
    no_color: bool,
    help: bool,
    token_from_argv: bool,
    api_key_from_argv: bool,
}

fn normalize_thinking_arg(val: &str) -> Result<String, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "0" => Ok(String::from("off")),
        "low" => Ok(String::from("low")),
        "medium" | "med" => Ok(String::from("medium")),
        "high" => Ok(String::from("high")),
        "max" | "xhigh" => Ok(String::from("max")),
        "auto" => Ok(String::from("auto")),
        "default" | "provider" => Ok(String::from("default")),
        other => Err(format!(
            "invalid thinking value '{other}': expected off, low, medium, high, max, auto, or default"
        )),
    }
}

fn parse_mode_flag(val: &str) -> Result<String, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "plan" | "manual" | "auto" => Ok(val.trim().to_ascii_lowercase()),
        other => Err(format!("invalid mode '{other}': expected plan, manual, or auto")),
    }
}

fn is_plan_mode_str(mode: &str) -> bool {
    mode.trim().eq_ignore_ascii_case("plan")
}

/// The authenticated GET /api/run/settings response is a JSON object with a string `mode`.
/// Unknown and missing modes are deliberately not converted into Build mode.
fn extract_run_settings_mode(value: &Value) -> Option<String> {
    let mode = value.get("mode")?.as_str()?.trim().to_ascii_lowercase();
    if matches!(mode.as_str(), "plan" | "manual" | "auto") {
        Some(mode)
    } else {
        None
    }
}

fn refuse_if_plan_mode(ctx: &SessionCtx, action_name: &str) -> bool {
    if !is_plan_mode_str(&ctx.mode) {
        return false;
    }
    let action = term::sanitize_terminal_text(action_name);
    println!(
        "{}",
        ctx.theme.paint(
            Role::Plan,
            &format!("refused {action}: Plan mode is read-only; use /manual or /auto to allow it")
        )
    );
    true
}

/// Refresh the mode through the authenticated helper before a local OS/disk side effect. Any
/// transport error, non-2xx answer, or unparseable mode refuses the action fail-closed.
async fn refuse_if_live_plan_mode(ctx: &mut SessionCtx, action_name: &str) -> bool {
    if is_plan_mode_str(&ctx.mode) {
        return refuse_if_plan_mode(ctx, action_name);
    }
    match ctx.http_get("/api/run/settings").await {
        Ok((status, value)) if status.is_success() => {
            let Some(mode) = extract_run_settings_mode(&value) else {
                let action = term::sanitize_terminal_text(action_name);
                println!(
                    "{}",
                    ctx.theme.paint(
                        Role::Err,
                        &format!("refused {action}: could not determine a valid server mode")
                    )
                );
                return true;
            };
            ctx.mode = mode;
            if is_plan_mode_str(&ctx.mode) {
                return refuse_if_plan_mode(ctx, action_name);
            }
            false
        }
        Ok((status, value)) => {
            let action = term::sanitize_terminal_text(action_name);
            println!(
                "{}",
                ctx.theme.paint(
                    Role::Err,
                    &format!("refused {action}: mode check HTTP {status}: {}", err_text(&value))
                )
            );
            true
        }
        Err(err) => {
            let action = term::sanitize_terminal_text(action_name);
            println!(
                "{}",
                ctx.theme.paint(
                    Role::Err,
                    &format!("refused {action}: mode check failed: {}", term::sanitize_terminal_text(&err))
                )
            );
            true
        }
    }
}

fn cli_parts(input: &str) -> (String, String, String) {
    let (command, rest) = split_first_word(input.trim());
    let (sub, tail) = split_first_word(rest.trim());
    (
        command.to_ascii_lowercase(),
        sub.to_ascii_lowercase(),
        tail.trim().to_string(),
    )
}

/// Return the action name for a mutating or backend-denied slash command. Read-only forms return
/// None. This is pure so command-policy tests need no HTTP client or process.
fn plan_mode_command_action(input: &str) -> Option<&'static str> {
    if input.trim_start().starts_with('!') {
        return Some("shell");
    }
    let (command, sub, tail) = cli_parts(input);
    let first_tail = tail.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
    let action = match command.as_str() {
        "/keys" if matches!(sub.as_str(), "set" | "clear") => Some("keys set/clear"),
        "/web" if matches!(
            sub.as_str(),
            "open" | "read" | "provider" | "searxng" | "proxy" | "reader" | "readermode" | "allow" | "deny" | "results" | "resultcount" | "crawl"
        ) => Some("web mutation"),
        "/research" if matches!(sub.as_str(), "start" | "resume") => Some("research start/resume"),
        "/updates" if sub == "apply" => Some("updates apply"),
        "/serving"
            if !matches!(
                sub.as_str(),
                "" | "status" | "providers" | "agent-tools" | "tools" | "pending" | "runtime" | "control"
            ) =>
        {
            Some("serving mutation")
        }
        "/engine" => match sub.as_str() {
            "updater" if !matches!(first_tail.as_str(), "" | "latest" | "show" | "progress" | "status") => {
                Some("engine updater")
            }
            "packs" | "pack"
                if !matches!(first_tail.as_str(), "" | "list" | "show")
                    && !(first_tail == "bench" && tail.split_whitespace().nth(1) != Some("run")) =>
            {
                Some("engine packs")
            }
            "reset" | "restart" | "self-test" | "selftest" | "route" | "model-preset" | "load" => {
                Some("engine mutation")
            }
            "config" if !matches!(first_tail.as_str(), "" | "show") => Some("engine config"),
            "kind" if !matches!(first_tail.as_str(), "" | "show") => Some("engine kind"),
            "presets" | "preset" if !matches!(first_tail.as_str(), "" | "list" | "show") => {
                Some("engine presets")
            }
            "ladder" if first_tail == "rollback" => Some("engine ladder rollback"),
            "updates" if first_tail == "apply" => Some("engine updates apply"),
            "reap-strays" => Some("engine reap-strays"),
            "ctx-refusals" if first_tail == "clear" => Some("engine ctx-refusals clear"),
            _ => None,
        },
        "/models"
            if matches!(sub.as_str(), "add" | "remove" | "rm" | "pull" | "download" | "preset" | "remote" | "inspect")
                || (sub == "dir" && first_tail == "set") =>
        {
            Some("models mutation")
        }
        "/checkpoint" | "/checkpoints" if matches!(sub.as_str(), "restore" | "prune") => {
            Some("checkpoint mutation")
        }
        "/role" | "/roles" if sub == "run" => Some("role run"),
        "/note" if matches!(sub.as_str(), "verify" | "delta") => Some("vault mutation"),
        "/mcp" if matches!(sub.as_str(), "add" | "update" | "toggle" | "remove" | "rm" | "probe") => {
            Some("mcp mutation")
        }
        "/modules" | "/module"
            if matches!(sub.as_str(), "state" | "install" | "verify" | "remove" | "rm") =>
        {
            Some("modules mutation")
        }
        "/modular"
            if matches!(sub.as_str(), "reload" | "run" | "run-json" | "toggle" | "grant") =>
        {
            Some("modular mutation")
        }
        "/desktop" if matches!(sub.as_str(), "act" | "action") => Some("desktop action"),
        "/vision"
            if sub == "ask"
                || (sub == "config" && matches!(first_tail.as_str(), "set" | "json")) =>
        {
            Some("vision mutation")
        }
        "/voice" if sub == "transcribe" => Some("voice transcribe"),
        "/sys"
            if sub == "bench-disk"
                || (sub == "bug-report" && !tail.trim().trim_matches('"').trim().is_empty()) =>
        {
            Some("sys mutation")
        }
        "/static-check" => Some("static check"),
        "/directive" if matches!(sub.as_str(), "set" | "clear") => Some("directive mutation"),
        "/workspace" | "/cd" if !matches!(sub.as_str(), "" | "show" | "list") => {
            Some("workspace mutation")
        }
        "/project" | "/projects" if matches!(sub.as_str(), "save" | "json") => Some("project save"),
        "/memory" | "/memories" if matches!(sub.as_str(), "save" | "json") => Some("memory save"),
        "/instructions" | "/instruction"
            if matches!(sub.as_str(), "save" | "save-json" | "delete" | "rm") =>
        {
            Some("instructions mutation")
        }
        "/schema" | "/schemas"
            if matches!(sub.as_str(), "save" | "save-json" | "delete" | "rm") =>
        {
            Some("schema mutation")
        }
        "/tasks" | "/task" if matches!(sub.as_str(), "save" | "json") => Some("tasks save"),
        "/skill" if matches!(sub.as_str(), "install" | "new" | "toggle" | "delete" | "rm") => {
            Some("skill mutation")
        }
        "/think"
            if (matches!(sub.as_str(), "local" | "embedded" | "cloud" | "external") && !tail.is_empty())
                || (sub == "view" && matches!(first_tail.as_str(), "full" | "line" | "off")) =>
        {
            Some("thinking settings")
        }
        "/config" if !matches!(sub.as_str(), "" | "show" | "help" | "mode") => Some("config mutation"),
        "/local" => Some("local backend"),
        "/cloud" if !sub.is_empty() => Some("cloud backend"),
        "/model" => Some("model selection"),
        "/copy" => Some("clipboard"),
        "/undo" => Some("undo edit"),
        "/native" if sub == "local-add" => Some("native local add"),
        "/extract" if !tail.is_empty() || !sub.is_empty() => Some("extract"),
        _ => None,
    };
    action
}

/// Local side effects need a live check even when the CLI's cached mode says Build. HTTP-only
/// mutations use plan_mode_command_action and the backend's own default-deny gate.
fn plan_mode_live_command_action(input: &str) -> Option<&'static str> {
    if input.trim_start().starts_with('!') {
        return Some("shell");
    }
    let (command, sub, tail) = cli_parts(input);
    let first_tail = tail.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
    match command.as_str() {
        "/sys" if sub == "bug-report" && !tail.trim().trim_matches('"').trim().is_empty() => {
            Some("sys bug-report")
        }
        "/keys" if matches!(sub.as_str(), "set" | "clear") => Some("keys set/clear"),
        "/web" if sub == "open" => Some("web open"),
        "/engine" if sub == "reap-strays" => Some("engine reap-strays"),
        "/copy" => Some("clipboard"),
        "/model" => Some("model selection"),
        "/models"
            if matches!(sub.as_str(), "add" | "remove" | "rm" | "pull" | "download")
                || (sub == "dir" && first_tail == "set") =>
        {
            Some("models mutation")
        }
        "/think"
            if (matches!(sub.as_str(), "local" | "embedded" | "cloud" | "external") && !tail.is_empty())
                || (sub == "view" && matches!(first_tail.as_str(), "full" | "line" | "off")) =>
        {
            Some("thinking settings")
        }
        "/config" if !matches!(sub.as_str(), "" | "show" | "help" | "mode") => Some("config mutation"),
        _ => None,
    }
}

fn parse_on_off_flag(flag: &str, val: &str) -> Result<bool, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => Ok(true),
        "off" | "false" | "0" | "no" => Ok(false),
        other => Err(format!("invalid {flag} value '{other}': expected on or off")),
    }
}

fn parse_args(args: &[String]) -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        attach_url: None,
        token: std::env::var("UNSTRATA_TOKEN").ok().filter(|s| !s.is_empty()),
        data_dir: None,
        model: None,
        models_dirs: Vec::new(),
        scan_models: false,
        no_pick: false,
        auto_start: false,
        cloud_url: None,
        cloud_model: None,
        cloud_key: None,
        strict_openai: None,
        thinking: None,
        mode_flag: None,
        no_clear: false,
        prompt: None,
        unlimited: false,
        no_color: false,
        help: false,
        token_from_argv: false,
        api_key_from_argv: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" || a == "-h" {
            opts.help = true;
        } else if a == "--no-color" {
            opts.no_color = true;
        } else if a == "--no-clear" {
            opts.no_clear = true;
        } else if a == "--scan-models" || a == "--pick-model" || a == "--pick" {
            opts.scan_models = true;
        } else if a == "--no-pick" {
            opts.no_pick = true;
        } else if a == "--start" {
            opts.auto_start = true;
        } else if a == "--attach" || a == "--url" {
            i += 1;
            let val = args.get(i).ok_or_else(|| format!("{a} requires a URL value"))?;
            opts.attach_url = Some(val.to_string());
        } else if let Some(val) = a.strip_prefix("--attach=").or_else(|| a.strip_prefix("--url=")) {
            opts.attach_url = Some(val.to_string());
        } else if a == "--token" {
            opts.token_from_argv = true;
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--token requires a value"))?;
            opts.token = Some(val.clone());
        } else if let Some(val) = a.strip_prefix("--token=") {
            opts.token_from_argv = true;
            opts.token = Some(val.to_string());
        } else if a == "--data-dir" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--data-dir requires a path"))?;
            opts.data_dir = Some(PathBuf::from(val));
        } else if let Some(val) = a.strip_prefix("--data-dir=") {
            opts.data_dir = Some(PathBuf::from(val));
        } else if a == "--model" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--model requires a name, index, or path"))?;
            opts.model = Some(val.clone());
        } else if let Some(val) = a.strip_prefix("--model=") {
            opts.model = Some(val.to_string());
        } else if a == "--models-dir" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--models-dir requires a folder path"))?;
            opts.models_dirs.push(PathBuf::from(val));
        } else if let Some(val) = a.strip_prefix("--models-dir=") {
            opts.models_dirs.push(PathBuf::from(val));
        } else if a == "--cloud" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--cloud requires an endpoint URL"))?;
            opts.cloud_url = Some(val.trim_end_matches('/').to_string());
        } else if let Some(val) = a.strip_prefix("--cloud=") {
            opts.cloud_url = Some(val.trim_end_matches('/').to_string());
        } else if a == "--cloud-model" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--cloud-model requires a model ID"))?;
            opts.cloud_model = Some(val.clone());
        } else if let Some(val) = a.strip_prefix("--cloud-model=") {
            opts.cloud_model = Some(val.to_string());
        } else if a == "--api-key" {
            opts.api_key_from_argv = true;
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--api-key requires a key value"))?;
            opts.cloud_key = Some(val.clone());
        } else if let Some(val) = a.strip_prefix("--api-key=") {
            opts.api_key_from_argv = true;
            opts.cloud_key = Some(val.to_string());
        } else if a == "--strict-openai" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--strict-openai requires on or off"))?;
            opts.strict_openai = Some(parse_on_off_flag("--strict-openai", val)?);
        } else if let Some(val) = a.strip_prefix("--strict-openai=") {
            opts.strict_openai = Some(parse_on_off_flag("--strict-openai", val)?);
        } else if a == "--thinking" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--thinking requires a level"))?;
            opts.thinking = Some(normalize_thinking_arg(val)?);
        } else if let Some(val) = a.strip_prefix("--thinking=") {
            opts.thinking = Some(normalize_thinking_arg(val)?);
        } else if a == "--mode" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--mode requires plan, manual, or auto"))?;
            opts.mode_flag = Some(parse_mode_flag(val)?);
        } else if let Some(val) = a.strip_prefix("--mode=") {
            opts.mode_flag = Some(parse_mode_flag(val)?);
        } else if a == "--prompt" || a == "-p" {
            i += 1;
            let val = args.get(i).ok_or_else(|| format!("{a} requires prompt text"))?;
            opts.prompt = Some(val.clone());
        } else if let Some(val) = a.strip_prefix("--prompt=") {
            opts.prompt = Some(val.to_string());
        } else if a == "--loop" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--loop requires bounded or unlimited"))?;
            opts.unlimited = parse_loop_flag(val)?;
        } else if let Some(val) = a.strip_prefix("--loop=") {
            opts.unlimited = parse_loop_flag(val)?;
        } else {
            return Err(format!("unknown argument: {a} (use --help)"));
        }
        i += 1;
    }
    Ok(opts)
}

fn parse_loop_flag(val: &str) -> Result<bool, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "unlimited" | "infinite" => Ok(true),
        "bounded" | "normal" => Ok(false),
        other => Err(format!("invalid --loop value '{other}': expected bounded or unlimited")),
    }
}

fn print_usage() {
    println!("unstrata-cli - UnStrata terminal interface");
    println!();
    println!("Usage:");
    println!("  unstrata-cli [options]");
    println!();
    println!("Options:");
    println!("  --attach <url>              Connect to a running UnStrata host (alias: --url)");
    println!("  UNSTRATA_TOKEN env          X-UnStrata-Token header for --attach");
    println!("  --data-dir <path>           Override data directory in embedded mode");
    println!("  --model <name|idx|path>     Select GGUF by path, index, substring, or remote ID");
    println!("  --models-dir <dir>          Extra folder to scan for .gguf files (repeatable)");
    println!("  --scan-models, --pick       Scan folders and open interactive model picker");
    println!("  --no-pick                   Skip interactive model picker on startup");
    println!("  --start                     Start local engine with selected model on boot");
    println!("  --cloud <url>               Switch to external OpenAI-compatible endpoint on boot");
    println!("  --cloud-model <id>          Model ID override for --cloud");
    println!("  UNSTRATA_EXTERNAL_API_KEY env  API key for --cloud (or use /keys set)");
    println!("  --strict-openai <on|off>    Toggle strict OpenAI payload filter for --cloud");
    println!("  --thinking <level>          off|low|medium|high|max|auto|default (active backend)");
    println!("  --mode <plan|manual|auto>   Starting execution mode");
    println!("  -p, --prompt <text>         Run a single prompt and exit");
    println!("  --loop <bounded|unlimited>  CLI loop mode (unlimited removes step cap)");
    println!("  --no-clear                  Do not clear terminal screen on startup");
    println!("  --no-color                  Disable ANSI colors, spinner, OSC, and box glyphs");
    println!("  -h, --help                  Show this help");
}

struct SessionCtx {
    client: reqwest::Client,
    base_url: String,
    token: String,
    model: Option<String>,
    mode: String,
    backend: String,
    thinking: String,
    prefs: CliPrefs,
    prefs_path: PathBuf,
    models_dirs: Vec<PathBuf>,
    scanned_models: Vec<ScannedModel>,
    unlimited: bool,
    max_steps: usize,
    messages: Vec<Value>,
    embedded_state: Option<Arc<crate::AppState>>,
    session_id: String,
    turn_id: String,
    session_title: Option<String>,
    prev_tool_perms: Option<Value>,
    theme: Theme,
}

impl SessionCtx {
    fn auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if self.token.is_empty() {
            req
        } else {
            req.header("X-UnStrata-Token", &self.token)
        }
    }

    async fn http_get(&self, path: &str) -> Result<(reqwest::StatusCode, Value), String> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .auth(self.client.get(&url))
            .timeout(Duration::from_secs(CONTROL_TIMEOUT_SECS))
            .send()
            .await
            .map_err(|e| format!("GET {path} failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.map_err(|e| format!("read {path} failed: {e}"))?;
        let val = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
        Ok((status, val))
    }

    async fn http_post_timeout(
        &self,
        path: &str,
        body: &Value,
        timeout_secs: u64,
    ) -> Result<(reqwest::StatusCode, Value), String> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .auth(self.client.post(&url).json(body))
            .timeout(Duration::from_secs(timeout_secs))
            .send()
            .await
            .map_err(|e| format!("POST {path} failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.map_err(|e| format!("read {path} failed: {e}"))?;
        let val = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
        Ok((status, val))
    }

    async fn http_post(&self, path: &str, body: &Value) -> Result<(reqwest::StatusCode, Value), String> {
        self.http_post_timeout(path, body, CONTROL_TIMEOUT_SECS).await
    }

    async fn http_patch(&self, path: &str, body: &Value) -> Result<(reqwest::StatusCode, Value), String> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .auth(self.client.patch(&url).json(body))
            .timeout(Duration::from_secs(CONTROL_TIMEOUT_SECS))
            .send()
            .await
            .map_err(|e| format!("PATCH {path} failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.map_err(|e| format!("read {path} failed: {e}"))?;
        let val = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
        Ok((status, val))
    }

    async fn http_delete(&self, path: &str) -> Result<(reqwest::StatusCode, Value), String> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .auth(self.client.delete(&url))
            .timeout(Duration::from_secs(CONTROL_TIMEOUT_SECS))
            .send()
            .await
            .map_err(|e| format!("DELETE {path} failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.map_err(|e| format!("read {path} failed: {e}"))?;
        let val = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
        Ok((status, val))
    }

    async fn sync_state(&mut self) {
        if let Ok((st, val)) = self.http_get("/api/run/settings").await {
            if st.is_success() {
                if let Some(m) = extract_run_settings_mode(&val) {
                    self.mode = m;
                }
            }
        }
        if let Some(state) = &self.embedded_state {
            self.backend = crate::engine::backend_of(&state.exe_dir, &state.data_dir).0.to_string();
        } else if let Ok((st, val)) = self.http_get("/api/engine/backend").await {
            if st.is_success() {
                let detected = val
                    .get("backend")
                    .or_else(|| val.get("engineBackend"))
                    .or_else(|| val.get("mode"))
                    .and_then(Value::as_str);
                if let Some(b) = detected {
                    self.backend = b.to_string();
                }
            }
        }
    }

    fn install_skill_embedded(
        &self,
        name: &str,
        description: &str,
        triggers: &[String],
        body: &str,
    ) -> Result<String, String> {
        if let Some(state) = &self.embedded_state {
            let path = crate::compat::install_skill_checked(state, name, description, triggers, body)?;
            return Ok(format!("installed {}", strip_verbatim(&path)));
        }
        Err(String::from("remote install uses async HTTP path"))
    }
}

pub fn run() -> ExitCode {
    let mut theme = Theme::detect();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(err) => {
            if args.iter().any(|arg| {
                matches!(arg.as_str(), "--token" | "--api-key")
                    || arg.starts_with("--token=")
                    || arg.starts_with("--api-key=")
            }) {
                eprintln!("warning: command-line secret flags are deprecated; use UNSTRATA_TOKEN, UNSTRATA_EXTERNAL_API_KEY, or /keys set");
            }
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    if opts.no_color {
        theme.depth = ColorDepth::None;
    }
    let deprecated_secret_argv = opts.token_from_argv || opts.api_key_from_argv;
    if opts.help {
        print_usage();
        if deprecated_secret_argv {
            eprintln!("warning: command-line secret flags are deprecated; use UNSTRATA_TOKEN, UNSTRATA_EXTERNAL_API_KEY, or /keys set");
        }
        return ExitCode::SUCCESS;
    }
    if deprecated_secret_argv {
        eprintln!("warning: command-line secret flags are deprecated; use UNSTRATA_TOKEN, UNSTRATA_EXTERNAL_API_KEY, or /keys set");
    }

    install_ctrl_handler();

    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to build Tokio runtime: {err}");
            return ExitCode::FAILURE;
        }
    };
    let code = runtime.block_on(async_main(opts, theme));
    drop(runtime);
    code
}

fn fresh_session_id() -> String {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    format!("cli-{now_ms}")
}

fn fresh_turn_id() -> String {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    format!("turn-{now_ms}")
}

fn validate_attach_url(raw: &str) -> Result<String, String> {
    let invalid = || String::from("attach URL must be an HTTP(S) loopback origin without a path");
    if raw.is_empty()
        || !raw.is_ascii()
        || raw.chars().any(|c| {
            c.is_whitespace() || c.is_control() || matches!(c, '\\' | '?' | '#' | '%' | ';')
        })
    {
        return Err(invalid());
    }
    let Some(separator) = raw.find("://") else {
        return Err(invalid());
    };
    let scheme = raw[..separator].to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(invalid());
    }
    let default_port = if scheme == "http" { 80 } else { 443 };
    let remainder = &raw[separator + 3..];
    if remainder.is_empty() || remainder.starts_with('/') {
        return Err(invalid());
    }
    let authority_end = remainder.find('/').unwrap_or(remainder.len());
    let authority = &remainder[..authority_end];
    let path = &remainder[authority_end..];
    if path != "" && path != "/" || authority.is_empty() || authority.contains('@') {
        return Err(invalid());
    }

    let (raw_host, bracketed, raw_port) = if authority.starts_with('[') {
        let Some(close) = authority.find(']') else {
            return Err(invalid());
        };
        let after = &authority[close + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(port) = after.strip_prefix(':') {
            Some(port)
        } else {
            return Err(invalid());
        };
        (&authority[1..close], true, port)
    } else if authority.matches(':').count() > 1 {
        return Err(invalid());
    } else if let Some((host, port)) = authority.split_once(':') {
        (host, false, Some(port))
    } else {
        (authority, false, None)
    };
    if raw_host.is_empty() {
        return Err(invalid());
    }
    let port = match raw_port {
        Some(raw) => {
            if raw.is_empty()
                || !raw.bytes().all(|b| b.is_ascii_digit())
                || raw.starts_with('0')
            {
                return Err(invalid());
            }
            let value = raw.parse::<u32>().map_err(|_| invalid())?;
            if value == 0 || value > 65_535 {
                return Err(invalid());
            }
            Some(value as u16)
        }
        None => None,
    };

    let normalized_host = if bracketed {
        let ip = raw_host.parse::<std::net::Ipv6Addr>().map_err(|_| invalid())?;
        if !ip.is_loopback() {
            return Err(invalid());
        }
        format!("[{ip}]")
    } else if raw_host.eq_ignore_ascii_case("localhost") {
        String::from("localhost")
    } else {
        let ip = raw_host.parse::<std::net::Ipv4Addr>().map_err(|_| invalid())?;
        if !ip.is_loopback() || raw_host != ip.to_string() {
            return Err(invalid());
        }
        ip.to_string()
    };
    let port_suffix = port.map(|value| format!(":{value}")).unwrap_or_default();
    let normalized = format!("{scheme}://{normalized_host}{port_suffix}");

    let parsed = reqwest::Url::parse(&normalized).map_err(|_| invalid())?;
    let parsed_host = parsed.host_str().unwrap_or("").trim_start_matches('[').trim_end_matches(']');
    let host_matches = if bracketed {
        let manual = raw_host.parse::<std::net::Ipv6Addr>().map_err(|_| invalid())?;
        parsed_host.parse::<std::net::Ipv6Addr>().ok() == Some(manual)
    } else if raw_host.eq_ignore_ascii_case("localhost") {
        parsed_host.eq_ignore_ascii_case("localhost")
    } else {
        let manual = raw_host.parse::<std::net::Ipv4Addr>().map_err(|_| invalid())?;
        parsed_host.parse::<std::net::Ipv4Addr>().ok() == Some(manual)
    };
    if parsed.scheme() != scheme
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || parsed.path() != "/"
        || !host_matches
        || parsed.port_or_known_default() != Some(port.unwrap_or(default_port))
    {
        return Err(invalid());
    }
    Ok(normalized)
}

async fn async_main(opts: CliOptions, theme: Theme) -> ExitCode {
    let attach_url = match opts.attach_url.as_deref() {
        Some(raw) => match validate_attach_url(raw) {
            Ok(url) => Some(url),
            Err(err) => {
                eprintln!("error: invalid --attach URL: {}", term::sanitize_terminal_text(&err));
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let client = match reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: failed to build HTTP client: {err}");
            return ExitCode::FAILURE;
        }
    };

    let session_id = fresh_session_id();

    let mut _data_lock: Option<crate::win::DataDirLockGuard> = None;
    let mut embedded_shutdown: Option<(
        tokio::sync::watch::Sender<bool>,
        crate::api::HeadlessServer,
        Arc<crate::AppState>,
    )> = None;

    let (base_url, token, embedded_state) = if let Some(url) = attach_url {
        (url, opts.token.clone().unwrap_or_default(), None)
    } else {
        let exe = crate::exe_dir();
        let data_dir = opts.data_dir.clone().unwrap_or_else(|| crate::resolve_data_dir(&exe));
        let lock = match crate::win::DataDirLockGuard::acquire(&data_dir, "headless") {
            Ok(g) => g,
            Err(err) => {
                eprintln!("{}", theme.paint(Role::Err, &format!("data directory unavailable: {err}")));
                eprintln!("hint: close the running UnStrata instance or pass --attach http://127.0.0.1:<port> with UNSTRATA_TOKEN set");
                return ExitCode::FAILURE;
            }
        };
        _data_lock = Some(lock);

        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let mut cancel_rx = shutdown_tx.subscribe();
        tokio::spawn(async move {
            if *cancel_rx.borrow() {
                crate::engine::cancel_pending_launches();
                return;
            }
            if cancel_rx.changed().await.is_ok() && *cancel_rx.borrow() {
                crate::engine::cancel_pending_launches();
            }
        });

        let mut state = crate::AppState::new(exe.clone(), data_dir);
        state.headless_shutdown = Some(shutdown_tx.clone());
        let state = Arc::new(state);
        let ui = crate::ui_root(&exe);
        let server = match crate::api::serve_headless("127.0.0.1", 0, ui, state.clone(), shutdown_rx).await {
            Ok(s) => s,
            Err(err) => {
                eprintln!("{}", theme.paint(Role::Err, &format!("failed to start headless API: {err}")));
                return ExitCode::FAILURE;
            }
        };
        let addr = server.local_addr();
        let base = format!("http://{}:{}", addr.ip(), addr.port());
        let tok = state.boot_token.clone();
        embedded_shutdown = Some((shutdown_tx, server, state.clone()));
        (base, tok, Some(state))
    };

    let prefs_path = embedded_state
        .as_ref()
        .map(|s| s.data_dir.join("cli_prefs.json"))
        .unwrap_or_else(default_remote_prefs_path);
    let prefs = load_cli_prefs(&prefs_path);

    let mut ctx = SessionCtx {
        client,
        base_url,
        token,
        model: None,
        mode: String::from("manual"),
        backend: String::from("embedded"),
        thinking: String::from("auto"),
        prefs,
        prefs_path,
        models_dirs: opts.models_dirs.clone(),
        scanned_models: Vec::new(),
        unlimited: opts.unlimited,
        max_steps: DEFAULT_MAX_STEPS,
        messages: Vec::new(),
        embedded_state,
        session_id,
        turn_id: String::new(),
        session_title: None,
        prev_tool_perms: None,
        theme,
    };
    crate::cli::term::set_engine_watch_quiet(true);
    if opts.mode_flag.is_none() {
        // Startup sync is best-effort only when the host is unreachable. A reachable but invalid
        // response is fail-closed rather than silently leaving a stale Build-mode assumption.
        match ctx.http_get("/api/run/settings").await {
            Ok((status, value)) if status.is_success() => {
                let Some(mode) = extract_run_settings_mode(&value) else {
                    eprintln!("error: GET /api/run/settings returned no valid mode; aborting");
                    return ExitCode::FAILURE;
                };
                ctx.mode = mode;
            }
            Ok((status, value)) => {
                eprintln!(
                    "error: GET /api/run/settings failed with HTTP {status}: {}",
                    term::sanitize_terminal_text(&err_text(&value))
                );
                return ExitCode::FAILURE;
            }
            Err(_) => {}
        }
    }
    ctx.sync_state().await;

    // Apply an explicit mode before any model, backend, or preference mutation. A failed Plan Mode
    // save therefore aborts before startup can write anything else.
    if let Some(m) = opts.mode_flag.as_deref() {
        if !set_mode(&mut ctx, m, false).await {
            eprintln!("error: could not apply --mode {m}; aborting fail-closed");
            return ExitCode::FAILURE;
        }
    }

    if !opts.models_dirs.is_empty() && refuse_if_live_plan_mode(&mut ctx, "startup models directories").await {
        return ExitCode::FAILURE;
    }
    for dir in &opts.models_dirs {
        let dir_str = strip_verbatim(dir);
        if dir.is_dir() {
            let _ = ctx
                .http_post("/api/models/paths", &json!({ "action": "add", "path": dir_str }))
                .await;
            if !ctx
                .prefs
                .models_dirs
                .iter()
                .any(|d| d.eq_ignore_ascii_case(&dir_str))
            {
                ctx.prefs.models_dirs.push(dir_str);
            }
        }
    }
    if !opts.models_dirs.is_empty() {
        save_cli_prefs(&ctx.prefs_path, &ctx.prefs);
    }

    if let Some(cloud_url) = opts.cloud_url.as_deref() {
        switch_backend_external(
            &mut ctx,
            cloud_url,
            opts.cloud_model.as_deref(),
            opts.cloud_key.as_deref(),
            opts.strict_openai,
        )
        .await;
    } else if let Some(strict) = opts.strict_openai {
        let _ = ctx
            .http_post("/api/engine/backend", &json!({ "strictOpenAi": strict }))
            .await;
    }

    sync_thinking_for_active_backend(&mut ctx, false).await;
    if opts.thinking.is_some() && refuse_if_live_plan_mode(&mut ctx, "startup thinking settings").await {
        return ExitCode::FAILURE;
    }
    if let Some(th) = opts.thinking.as_deref() {
        set_thinking_level(&mut ctx, None, th, false).await;
    }

    refresh_scanned_models(&mut ctx).await;
    refresh_ctx_window_limit(&ctx).await;

    let is_interactive = opts.prompt.is_none() && io::stdin().is_terminal() && io::stdout().is_terminal();

    if is_interactive && !opts.no_clear && theme.depth != ColorDepth::None {
        theme.clear_screen();
    }

    let mut force_pick = opts.scan_models || (!opts.models_dirs.is_empty() && opts.model.is_none());
    if opts.model.is_some() && refuse_if_live_plan_mode(&mut ctx, "startup model selection").await {
        return ExitCode::FAILURE;
    }
    if let Some(want) = opts.model.as_deref() {
        let p = Path::new(want);
        if p.is_dir() {
            let dir_str = strip_verbatim(p);
            let _ = ctx
                .http_post("/api/models/paths", &json!({ "action": "add", "path": dir_str }))
                .await;
            if !ctx.models_dirs.iter().any(|d| strip_verbatim(d).eq_ignore_ascii_case(&dir_str)) {
                ctx.models_dirs.push(p.to_path_buf());
            }
            if !ctx.prefs.models_dirs.iter().any(|d| d.eq_ignore_ascii_case(&dir_str)) {
                ctx.prefs.models_dirs.push(dir_str);
                save_cli_prefs(&ctx.prefs_path, &ctx.prefs);
            }
            refresh_scanned_models(&mut ctx).await;
            force_pick = true;
        } else if let Some(resolved) = resolve_model_selector(&ctx, want) {
            ctx.model = Some(resolved);
        } else if ctx.backend == "external" {
            ctx.model = Some(want.to_string());
        } else {
            eprintln!(
                "{}",
                theme.paint(
                    Role::Err,
                    &format!("model '{want}' not found among {} scanned GGUF(s); use --scan-models or /models", ctx.scanned_models.len())
                )
            );
            ctx.model = Some(want.to_string());
        }
    }

    if is_interactive && !opts.no_pick && ctx.backend != "external" && force_pick {
        pick_model_interactive(&mut ctx).await;
    }

    let exit_code = if let Some(prompt) = opts.prompt {
        IN_REPL.store(false, Ordering::Relaxed);
        if opts.auto_start && ctx.backend != "external" {
            let m = ctx.model.clone();
            start_engine_with_progress(&mut ctx, m).await;
        }
        let ok = send_user_turn(&mut ctx, &prompt).await;
        if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
    } else {
        IN_REPL.store(true, Ordering::Relaxed);
        print_banner(&ctx);
        if is_plan_mode_str(&ctx.mode) {
            print_plan_banner(ctx.theme);
        }
        update_idle_title(ctx.theme, &ctx.mode);
        if opts.auto_start && ctx.backend != "external" {
            let m = ctx.model.clone();
            start_engine_with_progress(&mut ctx, m).await;
        }
        run_repl(&mut ctx).await;
        spinner_stop(ctx.theme);
        ctx.theme.set_progress(0, 0);
        ExitCode::SUCCESS
    };

    if let Some((shutdown_tx, server, state)) = embedded_shutdown {
        let _ = shutdown_tx.send(true);
        crate::engine::cancel_pending_launches();
        let _ = crate::stop_engine(&state);
        state.shutdown_streams();
        let _ = tokio::time::timeout(Duration::from_secs(5), server.wait()).await;
    }
    drop(_data_lock);
    exit_code
}

static IN_REPL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn print_banner(ctx: &SessionCtx) {
    let attach_kind = if ctx.embedded_state.is_some() { "embedded headless" } else { "attached" };
    let loop_label = if ctx.unlimited { "unlimited" } else { "bounded" };
    let model_name = ctx
        .model
        .as_deref()
        .map(short_model_label)
        .unwrap_or_else(|| String::from("default (auto)"));
    let cwd = std::env::current_dir()
        .map(|p| strip_verbatim(&p))
        .unwrap_or_else(|_| String::from("."));
    let b_tag = if ctx.backend == "external" { "cloud" } else { "local" };
    let think_label = format!("{} ({b_tag}, view: {})", ctx.thinking, ctx.prefs.think_view);
    print!(
        "\n{}\n",
        ctx.theme.codex_header_ext(
            &ctx.base_url,
            attach_kind,
            &model_name,
            &cwd,
            &ctx.backend,
            &ctx.mode,
            loop_label,
            &think_label,
            &ctx.session_id,
        )
    );
}

async fn run_repl(ctx: &mut SessionCtx) {
    let hist_path = editor::default_history_path(ctx.embedded_state.as_ref().map(|s| s.data_dir.as_path()));
    let mut ed = editor::LineEditor::new(hist_path);
    loop {
        let prompt = ctx.theme.prompt(&ctx.backend, &ctx.mode);
        let line = match ed.read_line(&prompt) {
            editor::ReadResult::Line(s) => s,
            editor::ReadResult::Interrupted => continue,
            editor::ReadResult::Eof => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('/') {
            if !try_handle_ext_command(ctx, trimmed).await {
                if handle_command(ctx, trimmed).await {
                    break;
                }
            }
        } else {
            let _ = send_user_turn(ctx, trimmed).await;
        }
    }
}

async fn handle_command(ctx: &mut SessionCtx, input: &str) -> bool {
    if let Some(action) = plan_mode_live_command_action(input) {
        if refuse_if_live_plan_mode(ctx, action).await {
            return false;
        }
    } else if let Some(action) = plan_mode_command_action(input) {
        if refuse_if_plan_mode(ctx, action) {
            return false;
        }
    }
    let t = ctx.theme;
    let (cmd, rest) = split_first_word(input);
    let rest = rest.trim();
    match cmd {
        "/quit" | "/exit" | "/q" => return true,
        "/clear" => {
            ctx.messages.clear();
            ctx.session_title = None;
            println!("{}", t.paint(Role::Ok, "conversation buffer cleared"));
        }
        "/new" => {
            ctx.messages.clear();
            ctx.session_title = None;
            ctx.session_id = fresh_session_id();
            println!("{}", t.paint(Role::Ok, &format!("new session: {}", ctx.session_id)));
        }
        "/help" => {
            let sec = |s: &str| t.bold(Role::Accent, s);
            let rows = vec![
                sec("Mode & Thinking"),
                String::from("  /plan | /manual | /auto       Switch execution mode"),
                String::from("  /think [level|view|show|help] Reasoning level & display"),
                String::from("  /config [key value|help]      View/edit sampling, run & loop"),
                String::new(),
                sec("Models, Cloud & Keys"),
                String::from("  /models [add|remove <dir>]    Scan GGUF models & folders"),
                String::from("  /model [num|name|path]        Pick or switch active model"),
                String::from("  /engine [status|start|stop|logs [n]|channels|route|help]"),
                String::from("  /local | /cloud [url] [model] Local engine or cloud profile"),
                String::from("  /keys [set|clear <target>]    Masked API keys (cloud/web)"),
                String::from("  /web [provider|searxng|proxy|reader|allow|deny|help]"),
                String::new(),
                sec("Session & Clipboard"),
                String::from("  /copy [code]                  Copy last reply or code block"),
                String::from("  /undo | /rewind [n]           CoW file undo / drop turns"),
                String::from("  /sessions | /resume <id>      List or load saved chat"),
                String::from("  /save [title] | /new | /clear Manage current chat buffer"),
                String::from("  /delete-session <id> | /search <q>"),
                String::new(),
                sec("Tools, Vault & Telemetry"),
                String::from("  /notes [filter|search <q>]    List or search vault notes"),
                String::from("  /note <read|write|delete> ... Manage individual vault note"),
                String::from("  /skills | /skill <read|install|new|toggle|delete>"),
                String::from("  /mentions [q] | /research <start|status|cancel>"),
                String::from("  /sys | /usage [period] | /quit"),
                String::new(),
                t.paint(Role::Steel, "Inline: @<file> · @clip · @git · @notes · @note:<q> · @skill:<n>"),
                t.paint(Role::Steel, "Editor: Tab autocomplete · Up/Down history · Shift+Enter newline"),
            ];
            print!("{}", t.box_card("Commands", &rows));
        }
        "/config" => handle_config(ctx, rest).await,
        "/keys" => handle_keys(ctx, rest).await,
        "/web" => {
            if !ext2::handle_web_ext(ctx, rest).await {
                handle_web(ctx, rest).await;
            }
        }
        "/copy" => handle_copy(ctx, rest),
        "/local" => handle_backend_switch(ctx, "embedded", "").await,
        "/cloud" => handle_backend_switch(ctx, "external", rest).await,
        "/notes" => handle_notes(ctx, rest).await,
        "/note" => {
            if !ext2::handle_note_ext(ctx, rest).await {
                handle_note(ctx, rest).await;
            }
        }
        "/skills" => list_skills(ctx).await,
        "/skill" => handle_skill(ctx, rest).await,
        "/engine" => {
            if !ext::handle_engine_ext(ctx, rest).await {
                handle_engine(ctx, rest).await;
            }
        }
        "/updates" => ext::handle_updates(ctx, rest).await,
        "/directive" => ext::handle_directive(ctx, rest).await,
        "/bridge" => ext::handle_bridge(ctx, rest),
        "/workspace" | "/cd" => ext2::handle_workspace(ctx, rest).await,
        "/project" | "/projects" => ext2::handle_projects(ctx, rest).await,
        "/checkpoint" | "/checkpoints" => ext2::handle_checkpoints(ctx, rest).await,
        "/memory" | "/memories" => ext2::handle_memories(ctx, rest).await,
        "/instructions" | "/instruction" => ext2::handle_instructions(ctx, rest).await,
        "/schema" | "/schemas" => ext2::handle_schemas(ctx, rest).await,
        "/tasks" | "/task" => ext2::handle_tasks(ctx, rest).await,
        "/turn-versions" => ext2::handle_turn_versions(ctx, rest).await,
        "/mcp" => ext2::handle_mcp(ctx, rest).await,
        "/modules" | "/module" => ext2::handle_modules(ctx, rest).await,
        "/modular" => ext2::handle_modular(ctx, rest).await,
        "/role" | "/roles" => ext2::handle_roles(ctx, rest).await,
        "/extract" => ext2::handle_extract(ctx, rest).await,
        "/voice" => ext2::handle_voice(ctx, rest).await,
        "/vision" => ext2::handle_vision(ctx, rest).await,
        "/desktop" => ext2::handle_desktop(ctx, rest).await,
        "/serving" => ext2::handle_serving(ctx, rest).await,
        "/jobs" | "/job" => ext2::handle_jobs(ctx, rest).await,
        "/static-check" => ext2::handle_static_check(ctx, rest).await,
        "/native" => ext2::handle_native(ctx, rest).await,
        "/ext-help" | "/help-all" => ext2::print_all_ext_help(ctx),
        "/mentions" => {
            let body = json!({ "query": rest });
            match ctx.http_post("/api/mentions/search", &body).await {
                Ok((st, val)) if st.is_success() => {
                    if let Some(files) = val.get("files").and_then(Value::as_array) {
                        if files.is_empty() {
                            let note = val.get("note").and_then(Value::as_str).unwrap_or("no matches");
                            println!("{}", t.paint(Role::Steel, note));
                        } else {
                            for f in files {
                                let p = f.get("path").and_then(Value::as_str).unwrap_or("");
                                println!("  @{p}");
                            }
                        }
                    } else {
                        println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
                    }
                }
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "/research" => {
            if !ext2::handle_research_ext(ctx, rest).await {
                handle_research(ctx, rest).await;
            }
        }
        "/sessions" => handle_sessions_list(ctx).await,
        "/resume" => handle_session_resume(ctx, rest).await,
        "/save" => {
            let title = if rest.is_empty() { None } else { Some(rest) };
            save_current_session(ctx, title, true).await;
        }
        "/delete-session" => {
            if rest.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /delete-session <id>"));
            } else {
                let path = format!("/api/sessions/{}", url_encode(rest));
                match ctx.http_delete(&path).await {
                    Ok((st, _)) if st.is_success() => {
                        println!("{}", t.paint(Role::Ok, &format!("deleted session {rest}")));
                    }
                    Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                    Err(err) => println!("{}", t.paint(Role::Err, &err)),
                }
            }
        }
        "/search" => {
            if rest.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /search <query>"));
            } else {
                let body = json!({ "q": rest, "max": 12 });
                match ctx.http_post("/api/chat/search", &body).await {
                    Ok((st, val)) if st.is_success() => print_search_results(t, &val),
                    Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                    Err(err) => println!("{}", t.paint(Role::Err, &err)),
                }
            }
        }
        other => println!("{}", t.paint(Role::Err, &format!("unknown command: {other} (try /help)"))),
    }
    false
}

async fn handle_sessions_list(ctx: &SessionCtx) {
    let t = ctx.theme;
    match ctx.http_get("/api/sessions").await {
        Ok((st, val)) if st.is_success() => {
            if let Some(arr) = val.get("sessions").and_then(Value::as_array) {
                if arr.is_empty() {
                    println!("{}", t.paint(Role::Steel, "no stored sessions"));
                } else {
                    for item in arr.iter().take(25) {
                        let id = item.get("id").and_then(Value::as_str).unwrap_or("?");
                        let title = item
                            .get("title")
                            .or_else(|| item.get("customTitle"))
                            .and_then(Value::as_str)
                            .unwrap_or("(untitled)");
                        let count = item.get("messages").and_then(Value::as_u64).unwrap_or(0);
                        let pin = if item.get("pinned").and_then(Value::as_bool).unwrap_or(false) {
                            "* "
                        } else {
                            "  "
                        };
                        println!("{pin}{}  {:>3} msgs  {}", t.paint(Role::Accent, id), count, title);
                    }
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
            }
        }
        Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
        Err(err) => println!("{}", t.paint(Role::Err, &err)),
    }
}

async fn handle_session_resume(ctx: &mut SessionCtx, id: &str) {
    let t = ctx.theme;
    if id.is_empty() {
        println!("{}", t.paint(Role::Err, "usage: /resume <id>"));
        return;
    }
    let path = format!("/api/sessions/{}", url_encode(id));
    match ctx.http_get(&path).await {
        Ok((st, val)) if st.is_success() => {
            let msgs = val.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
            if msgs.is_empty() {
                if let Some(note) = val.get("note").and_then(Value::as_str) {
                    println!("{}", t.paint(Role::Steel, note));
                    return;
                }
            }
            ctx.session_id = id.to_string();
            ctx.session_title = val["header"]["title"].as_str().map(String::from);
            ctx.messages = msgs;
            println!(
                "{}",
                t.paint(
                    Role::Ok,
                    &format!(
                        "resumed {} ({} msgs){}",
                        ctx.session_id,
                        ctx.messages.len(),
                        ctx.session_title
                            .as_deref()
                            .map(|s| format!(" - {s}"))
                            .unwrap_or_default()
                    )
                )
            );
        }
        Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
        Err(err) => println!("{}", t.paint(Role::Err, &err)),
    }
}

async fn save_current_session(ctx: &mut SessionCtx, explicit_title: Option<&str>, announce: bool) {
    let t = ctx.theme;
    if ctx.messages.is_empty() {
        if announce {
            println!("{}", t.paint(Role::Steel, "nothing to save: session has no messages"));
        }
        return;
    }
    if let Some(title) = explicit_title {
        ctx.session_title = Some(title.to_string());
    }
    let title = ctx
        .session_title
        .clone()
        .unwrap_or_else(|| derive_title(&ctx.messages));
    ctx.session_title = Some(title.clone());
    let body = json!({
        "id": ctx.session_id,
        "title": title,
        "messages": ctx.messages
    });
    match ctx.http_post("/api/sessions/save", &body).await {
        Ok((st, val)) if st.is_success() => {
            if announce {
                let written = val.get("written").and_then(Value::as_bool).unwrap_or(true);
                if written {
                    println!("{}", t.paint(Role::Ok, &format!("saved session {} ({title})", ctx.session_id)));
                } else {
                    let note = val.get("note").and_then(Value::as_str).unwrap_or("not written");
                    println!("{}", t.paint(Role::Steel, note));
                }
            }
        }
        Ok((st, val)) => {
            eprintln!("{}", t.paint(Role::Err, &format!("session save HTTP {st}: {}", err_text(&val))));
        }
        Err(err) => {
            eprintln!("{}", t.paint(Role::Err, &format!("session save failed: {err}")));
        }
    }
}

fn derive_title(messages: &[Value]) -> String {
    for msg in messages {
        if msg["role"].as_str() == Some("user") {
            if let Some(text) = msg["content"].as_str() {
                let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
                if !first.is_empty() {
                    let clipped: String = first.chars().take(60).collect();
                    return clipped;
                }
            }
        }
    }
    String::from("CLI chat")
}

fn print_search_results(theme: Theme, val: &Value) {
    if let Some(arr) = val.get("matches").and_then(Value::as_array) {
        if arr.is_empty() {
            println!("{}", theme.paint(Role::Steel, "no matches"));
            return;
        }
        for hit in arr {
            let sid = hit
                .get("session")
                .or_else(|| hit.get("sessionId"))
                .or_else(|| hit.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("?");
            let title = hit.get("title").and_then(Value::as_str).unwrap_or("");
            let line_no = hit
                .get("line")
                .and_then(Value::as_u64)
                .map(|n| format!(":{n}"))
                .unwrap_or_default();
            if title.is_empty() {
                println!("  {}{}", theme.paint(Role::Accent, sid), theme.paint(Role::Steel, &line_no));
            } else {
                println!("  {}{}  {}", theme.paint(Role::Accent, sid), theme.paint(Role::Steel, &line_no), title);
            }
            if let Some(snippet) = hit
                .get("text")
                .or_else(|| hit.get("snippet"))
                .and_then(Value::as_str)
            {
                println!("    {}", theme.paint(Role::Steel, snippet.trim()));
            }
        }
    } else {
        println!("{}", serde_json::to_string_pretty(val).unwrap_or_default());
    }
}

async fn handle_backend_switch(ctx: &mut SessionCtx, backend: &str, rest: &str) {
    let t = ctx.theme;
    let body = if backend == "embedded" {
        json!({ "backend": "embedded" })
    } else {
        let parts: Vec<&str> = rest.split_whitespace().collect();
        let Some(endpoint) = parts.first().copied() else {
            match ctx.http_get("/api/engine/backend").await {
                Ok((st, val)) if st.is_success() => {
                    let ep = val["externalEndpoint"].as_str().unwrap_or("(not set)");
                    let mid = val["modelId"].as_str().filter(|s| !s.is_empty()).unwrap_or("(auto)");
                    let key_set = val["apiKeySet"].as_bool().unwrap_or(false);
                    let key_src = val["apiKeySource"].as_str().unwrap_or("none");
                    let strict = val["strictOpenAi"].as_bool().unwrap_or(true);
                    let rows = vec![
                        format!("Active backend: {}", t.bold(Role::Accent, &ctx.backend)),
                        format!("Endpoint:       {ep}"),
                        format!("Model ID:       {mid}"),
                        format!("API key:        {}", if key_set { format!("set ({key_src})") } else { String::from("not set") }),
                        format!("Strict OpenAI:  {strict}"),
                        String::from("Set endpoint:   /cloud <http(s)-url> [modelId]"),
                        String::from("Set API key:    /keys set cloud   (masked, not saved in history)"),
                    ];
                    print!("{}", t.box_card("Cloud Backend", &rows));
                }
                _ => println!("{}", t.paint(Role::Err, "usage: /cloud <http(s)-endpoint> [modelId] [apiKey]")),
            }
            return;
        };
        let mut obj = json!({
            "backend": "external",
            "externalEndpoint": endpoint
        });
        if let Some(model_id) = parts.get(1) {
            obj["modelId"] = json!(model_id);
        }
        if let Some(api_key) = parts.get(2) {
            obj["apiKey"] = json!(api_key);
        }
        obj
    };
    match ctx.http_post("/api/engine/backend", &body).await {
        Ok((st, val)) if st.is_success() => {
            ctx.sync_state().await;
            sync_thinking_for_active_backend(ctx, true).await;
            refresh_ctx_window_limit(ctx).await;
            let active = val.get("activeBase").and_then(Value::as_str).unwrap_or("");
            println!(
                "{}",
                t.paint(
                    Role::Ok,
                    &format!("backend switched to {} ({active}) · thinking = {}", ctx.backend, ctx.thinking)
                )
            );
        }
        Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
        Err(err) => println!("{}", t.paint(Role::Err, &err)),
    }
}

async fn write_pref_patch(ctx: &SessionCtx, patch: &Value) -> Result<(), String> {
    match ctx.http_post("/api/ui/settings", patch).await {
        Ok((st, val)) if st.is_success() && val.get("ok").and_then(Value::as_bool) != Some(false) => Ok(()),
        Ok((st, val)) => Err(format!("HTTP {st}: {}", err_text(&val))),
        Err(err) => Err(err),
    }
}

fn parse_timeout_flag(flag: &str, val: &str) -> Result<u64, String> {
    if val.eq_ignore_ascii_case("off") {
        return Ok(0);
    }
    match val.parse::<u64>() {
        Ok(0) => Ok(0),
        Ok(seconds) if (5..=3600).contains(&seconds) => Ok(seconds),
        _ => Err(format!("{flag} must be off, 0, or an integer in [5..=3600]")),
    }
}

fn cli_timeout_duration(seconds: u64) -> Option<Duration> {
    if seconds == 0 { None } else { Some(Duration::from_secs(seconds)) }
}

async fn current_cli_timeouts(ctx: &SessionCtx) -> (Option<Duration>, Option<Duration>) {
    let prefs = if let Some(state) = &ctx.embedded_state {
        Some(crate::compat::prefs_snapshot(state))
    } else {
        ctx.http_get("/api/ui/settings")
            .await
            .ok()
            .and_then(|(status, value)| if status.is_success() { Some(value) } else { None })
    };
    let Some(prefs) = prefs else {
        return (
            Some(Duration::from_secs(crate::compat::DEFAULT_RESPONSE_TIMEOUT_SEC)),
            Some(Duration::from_secs(crate::compat::DEFAULT_STREAM_IDLE_TIMEOUT_SEC)),
        );
    };
    (
        cli_timeout_duration(crate::compat::pref_timeout_seconds(
            &prefs,
            "responseTimeoutSec",
            crate::compat::DEFAULT_RESPONSE_TIMEOUT_SEC,
        )),
        cli_timeout_duration(crate::compat::pref_timeout_seconds(
            &prefs,
            "streamIdleTimeoutSec",
            crate::compat::DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
        )),
    )
}

#[cfg(test)]
mod timeout_tests {
    use super::parse_timeout_flag;

    #[test]
    fn config_timeout_values_accept_off_zero_and_bounds() {
        assert_eq!(parse_timeout_flag("timeout", "off"), Ok(0));
        assert_eq!(parse_timeout_flag("idle-timeout", "0"), Ok(0));
        assert_eq!(parse_timeout_flag("timeout", "5"), Ok(5));
        assert_eq!(parse_timeout_flag("idle-timeout", "3600"), Ok(3600));
    }

    #[test]
    fn config_timeout_values_reject_invalid_numbers() {
        for value in ["-1", "1", "3601", "5.5", "NaN", "abc"] {
            assert!(parse_timeout_flag("timeout", value).is_err(), "accepted {value}");
            assert!(parse_timeout_flag("idle-timeout", value).is_err(), "accepted {value}");
        }
    }
}

async fn handle_config(ctx: &mut SessionCtx, rest: &str) {
    let t = ctx.theme;
    if rest.is_empty() || rest == "show" {
        let mut rows = Vec::new();
        rows.push(format!("Backend:  {}", t.bold(Role::Accent, &ctx.backend)));
        rows.push(format!(
            "Loop:     {} (max_steps={}, ThinkWatch active)",
            if ctx.unlimited { "unlimited" } else { "bounded" },
            ctx.max_steps
        ));
        match ctx.http_get("/api/run/settings").await {
            Ok((st, val)) if st.is_success() => {
                for key in [
                    "mode",
                    "thinking",
                    "loadProfile",
                    "temperature",
                    "topP",
                    "topK",
                    "minP",
                    "repeatPenalty",
                    "presencePenalty",
                    "output",
                    "system",
                ] {
                    let display = val
                        .get(key)
                        .map(|v| match v {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        })
                        .unwrap_or_else(|| String::from("(default)"));
                    rows.push(format!("{key:<18} {display}"));
                }
            }
            Ok((st, val)) => rows.push(format!("run_settings error: HTTP {st} {}", err_text(&val))),
            Err(err) => rows.push(format!("run_settings error: {err}")),
        }
        let prefs_opt = if let Some(state) = &ctx.embedded_state {
            Some(crate::compat::prefs_snapshot(state))
        } else {
            ctx.http_get("/api/ui/settings")
                .await
                .ok()
                .and_then(|(st, val)| if st.is_success() { Some(val) } else { None })
        };
        if let Some(prefs) = prefs_opt {
            let desktop_on = prefs["desktopControlEnabled"].as_bool().unwrap_or(false);
            let desktop_apps = prefs
                .get("desktopAllowedApps")
                .filter(|v| !v.is_null())
                .map(Value::to_string)
                .unwrap_or_else(|| String::from("(none)"));
            let tool_perms = prefs
                .get("toolPermissions")
                .filter(|v| !v.is_null())
                .map(Value::to_string)
                .unwrap_or_else(|| String::from("(all enabled)"));
            let reply_lang = resolve_reply_language_from_prefs(&prefs);
            let vision_fb = prefs.get("visionFallbackMode").and_then(Value::as_str).unwrap_or("(default)");
            let mtp_mode = prefs.get("mtpMode").and_then(Value::as_str).unwrap_or("(default)");
            let subagents = prefs.get("allowSubagents").and_then(Value::as_bool).unwrap_or(false);
            rows.push(format!("replyLanguage      {reply_lang}"));
            rows.push(format!("visionFallbackMode {vision_fb}"));
            rows.push(format!("mtpMode            {mtp_mode}"));
            rows.push(format!("allowSubagents     {subagents}"));
            let response_seconds = crate::compat::pref_timeout_seconds(
                &prefs,
                "responseTimeoutSec",
                crate::compat::DEFAULT_RESPONSE_TIMEOUT_SEC,
            );
            let idle_seconds = crate::compat::pref_timeout_seconds(
                &prefs,
                "streamIdleTimeoutSec",
                crate::compat::DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
            );
            rows.push(format!(
                "responseTimeoutSec  {}",
                if response_seconds == 0 { String::from("off") } else { response_seconds.to_string() }
            ));
            rows.push(format!(
                "streamIdleTimeoutSec {}",
                if idle_seconds == 0 { String::from("off") } else { idle_seconds.to_string() }
            ));
            rows.push(format!("desktopControl     {desktop_on}"));
            rows.push(format!("desktopAllowedApps {desktop_apps}"));
            rows.push(format!("toolPermissions    {tool_perms}"));
        }
        print!("{}", t.box_card("Config", &rows));
        return;
    }

    let (key, val) = split_first_word(rest);
    let val = val.trim();
    if matches!(key, "help" | "-h" | "--help") {
        println!("  /config                         Show active run, prefs, and loop settings");
        println!("  /config timeout <secs|off>      Upstream response timeout; 0 or off disables it");
        println!("  /config idle-timeout <secs|off> Stream idle timeout; 0 or off disables it");
        println!("  /config mode <auto|manual|plan> Execution mode");
        println!("  /config thinking <level>        off|low|medium|high|max|auto|default");
        println!("  /config temp <float|auto>       Temperature override");
        println!("  /config top-p <float|auto>      Top-P nucleus sampling");
        println!("  /config top-k <int|auto>        Top-K token limit");
        println!("  /config min-p <float|auto>      Min-P threshold");
        println!("  /config repeat-penalty <f|auto> Repeat penalty");
        println!("  /config presence-penalty <f|auto> Presence penalty");
        println!("  /config output <int|auto>       Max output tokens");
        println!("  /config system <text|clear>     System prompt override");
        println!("  /config lang <block_cjk|strict_english|off> Anti-CJK / reply language mask");
        println!("  /config vision-fallback <auto|xray|mmproj>  Vision fallback mode");
        println!("  /config mtp <auto|on|off>       MTP speculation mode");
        println!("  /config subagents <on|off>      Allow subagents");
        println!("  /config directive <show|set <text>|clear>  Pinned system directive");
        println!("  /config app-settings <show|<k> <v>|json <obj>>  Host app settings");
        println!("  /config profile <max|background>|strict-openai|chat|desktop|loop|max-steps");
        return;
    }
    if val.is_empty() {
        println!("{}", t.paint(Role::Err, &format!("usage: /config {key} <value> (try /config help)")));
        return;
    }

    match key {
        "timeout" | "idle-timeout" => {
            let (flag, pref_key) = if key == "timeout" {
                ("timeout", "responseTimeoutSec")
            } else {
                ("idle-timeout", "streamIdleTimeoutSec")
            };
            let seconds = match parse_timeout_flag(flag, val) {
                Ok(seconds) => seconds,
                Err(err) => {
                    println!("{}", t.paint(Role::Err, &err));
                    return;
                }
            };
            let mut patch = serde_json::Map::new();
            patch.insert(String::from(pref_key), json!(seconds));
            match write_pref_patch(ctx, &Value::Object(patch)).await {
                Ok(()) => println!(
                    "{}",
                    t.paint(
                        Role::Ok,
                        &format!(
                            "{pref_key} = {}",
                            if seconds == 0 { String::from("off") } else { seconds.to_string() }
                        )
                    )
                ),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
            return;
        }
        "lang" | "reply-language" | "cjk" => {
            let norm = match val.to_ascii_lowercase().as_str() {
                "block_cjk" | "block-cjk" | "cjk" | "no_cjk" | "on" | "default" => "block_cjk",
                "strict_english" | "strict-english" | "strict" | "ascii" => "strict_english",
                "off" | "none" | "false" | "0" => "off",
                _ => {
                    println!("{}", t.paint(Role::Err, "usage: /config lang <block_cjk|strict_english|off>"));
                    return;
                }
            };
            match write_pref_patch(ctx, &json!({ "replyLanguage": norm })).await {
                Ok(()) => println!("{}", t.paint(Role::Ok, &format!("replyLanguage = {norm}"))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
            return;
        }
        "vision-fallback" | "mtp" | "subagents" => {
            ext::handle_pref_key(ctx, key, val).await;
            return;
        }
        "directive" => {
            ext::handle_directive(ctx, val).await;
            return;
        }
        "app-settings" => {
            ext::handle_app_settings(ctx, val).await;
            return;
        }
        "desktop" => {
            let enabled = match val.to_ascii_lowercase().as_str() {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => {
                    println!("{}", t.paint(Role::Err, "usage: /config desktop <on|off>"));
                    return;
                }
            };
            match write_pref_patch(ctx, &json!({ "desktopControlEnabled": enabled })).await {
                Ok(()) => println!("{}", t.paint(Role::Ok, &format!("desktopControlEnabled = {enabled}"))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
            return;
        }
        "desktop-apps" => {
            let apps: Vec<String> = if val.eq_ignore_ascii_case("clear") {
                Vec::new()
            } else {
                val.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            };
            match write_pref_patch(ctx, &json!({ "desktopAllowedApps": apps })).await {
                Ok(()) => println!("{}", t.paint(Role::Ok, &format!("desktopAllowedApps = {apps:?}"))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
            return;
        }
        "chat" => {
            match val.to_ascii_lowercase().as_str() {
                "on" | "true" | "1" => {
                    if ctx.prev_tool_perms.is_none() {
                        let current = if let Some(state) = &ctx.embedded_state {
                            crate::compat::prefs_snapshot(state).get("toolPermissions").cloned()
                        } else {
                            ctx.http_get("/api/ui/settings")
                                .await
                                .ok()
                                .and_then(|(st, v)| if st.is_success() { v.get("toolPermissions").cloned() } else { None })
                        };
                        ctx.prev_tool_perms = current.filter(Value::is_array);
                    }
                    match write_pref_patch(ctx, &json!({ "toolPermissions": [] })).await {
                        Ok(()) => println!("{}", t.paint(Role::Ok, "chat-only mode enabled (toolPermissions = [])")),
                        Err(err) => println!("{}", t.paint(Role::Err, &err)),
                    }
                }
                "off" | "false" | "0" => {
                    let restored_prior = ctx.prev_tool_perms.is_some();
                    let next = ctx
                        .prev_tool_perms
                        .take()
                        .unwrap_or_else(|| json!(["shell", "web", "docs"]));
                    match write_pref_patch(ctx, &json!({ "toolPermissions": next })).await {
                        Ok(()) => {
                            let msg = if restored_prior {
                                format!("restored prior toolPermissions = {next}")
                            } else {
                                format!("chat-only mode disabled (toolPermissions = {next})")
                            };
                            println!("{}", t.paint(Role::Ok, &msg));
                        }
                        Err(err) => println!("{}", t.paint(Role::Err, &err)),
                    }
                }
                _ => println!("{}", t.paint(Role::Err, "usage: /config chat <on|off>")),
            }
            return;
        }
        "loop" => {
            match parse_loop_flag(val) {
                Ok(unlim) => {
                    ctx.unlimited = unlim;
                    println!(
                        "{}",
                        t.paint(
                            Role::Ok,
                            &format!(
                                "CLI loop set to {} (ThinkWatch, Plan mode, and desktop gates remain active)",
                                if unlim { "unlimited" } else { "bounded" }
                            )
                        )
                    );
                }
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
            return;
        }
        "max-steps" => {
            match val.parse::<usize>() {
                Ok(n) if n >= 1 => {
                    ctx.max_steps = n;
                    println!("{}", t.paint(Role::Ok, &format!("max_steps set to {n}")));
                }
                _ => println!("{}", t.paint(Role::Err, "max-steps must be an integer >= 1")),
            }
            return;
        }
        _ => {}
    }

    if key == "thinking" {
        set_thinking_level(ctx, None, val, true).await;
        return;
    }
    if key == "strict-openai" {
        match parse_on_off_flag("strict-openai", val) {
            Ok(on) => {
                let mut body = json!({ "backend": ctx.backend, "strictOpenAi": on });
                if let Ok((st, cur)) = ctx.http_get("/api/engine/backend").await {
                    if st.is_success() {
                        let b = cur.get("backend").and_then(Value::as_str).unwrap_or(&ctx.backend);
                        body["backend"] = json!(b);
                        if b == "external" {
                            if let Some(ep) = cur.get("externalEndpoint").and_then(Value::as_str) {
                                body["externalEndpoint"] = json!(ep);
                            }
                        }
                    }
                }
                match ctx.http_post("/api/engine/backend", &body).await {
                    Ok((st, _)) if st.is_success() => {
                        println!("{}", t.paint(Role::Ok, &format!("strictOpenAi = {on}")));
                    }
                    Ok((st, out)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&out)))),
                    Err(err) => println!("{}", t.paint(Role::Err, &err)),
                }
            }
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        }
        return;
    }
    if key == "mode" {
        set_mode(ctx, val, true).await;
        return;
    }

    let parse_opt_f64 = |label: &str, min: f64, max: f64| -> Option<Value> {
        if val.eq_ignore_ascii_case("auto") {
            return Some(Value::Null);
        }
        match val.parse::<f64>() {
            Ok(n) if n.is_finite() && n >= min && n <= max => Some(json!(n)),
            _ => {
                println!("{}", t.paint(Role::Err, &format!("{label} must be in [{min}..{max}] or 'auto'")));
                None
            }
        }
    };
    let patch = match key {
        "profile" | "loadProfile" => json!({ "loadProfile": val }),
        "system" => {
            if val == "clear" { json!({ "system": "" }) } else { json!({ "system": val }) }
        }
        "temp" | "temperature" => {
            let Some(v) = parse_opt_f64("temperature", 0.0, 1.0) else { return; };
            json!({ "temperature": v })
        }
        "top-p" | "top_p" | "topP" => {
            let Some(v) = parse_opt_f64("topP", 0.01, 1.0) else { return; };
            json!({ "topP": v })
        }
        "min-p" | "min_p" | "minP" => {
            let Some(v) = parse_opt_f64("minP", 0.0, 0.2) else { return; };
            json!({ "minP": v })
        }
        "repeat-penalty" | "repeat_penalty" | "repeatPenalty" => {
            let Some(v) = parse_opt_f64("repeatPenalty", 0.5, 2.0) else { return; };
            json!({ "repeatPenalty": v })
        }
        "presence-penalty" | "presence_penalty" | "presencePenalty" => {
            let Some(v) = parse_opt_f64("presencePenalty", -2.0, 2.0) else { return; };
            json!({ "presencePenalty": v })
        }
        "top-k" | "top_k" | "topK" => {
            if val.eq_ignore_ascii_case("auto") {
                json!({ "topK": Value::Null })
            } else {
                match val.parse::<u64>() {
                    Ok(n) if n <= 100 => json!({ "topK": n }),
                    _ => {
                        println!("{}", t.paint(Role::Err, "topK must be an integer in [0..100] or 'auto'"));
                        return;
                    }
                }
            }
        }
        "output" | "max-tokens" | "maxTokens" => {
            if val.eq_ignore_ascii_case("auto") {
                json!({ "output": Value::Null })
            } else {
                match val.parse::<u64>() {
                    Ok(n) if (1..=65536).contains(&n) => json!({ "output": n }),
                    _ => {
                        println!("{}", t.paint(Role::Err, "output must be an integer in [1..65536] or 'auto'"));
                        return;
                    }
                }
            }
        }
        other => {
            println!("{}", t.paint(Role::Err, &format!("unknown config key: {other} (try /config help)")));
            return;
        }
    };

    match ctx.http_post("/api/run/settings/save", &patch).await {
        Ok((st, out)) if st.is_success() => {
            if let Some(m) = extract_run_settings_mode(&out) {
                ctx.mode = m;
            } else {
                ctx.sync_state().await;
            }
            println!("{}", t.paint(Role::Ok, &format!("saved {key} = {val}")));
        }
        Ok((st, out)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&out)))),
        Err(err) => println!("{}", t.paint(Role::Err, &err)),
    }
}

async fn list_skills(ctx: &SessionCtx) {
    let t = ctx.theme;
    match ctx.http_get("/api/skills").await {
        Ok((st, val)) if st.is_success() => {
            let Some(arr) = val.as_array() else {
                println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
                return;
            };
            if arr.is_empty() {
                println!("{}", t.paint(Role::Steel, "no SKILL.md folders discovered"));
                return;
            }
            let mut rows = Vec::new();
            for s in arr {
                let name = s.get("name").and_then(Value::as_str).unwrap_or("?");
                let enabled = s.get("enabled").and_then(Value::as_bool).unwrap_or(true);
                let desc = s.get("description").and_then(Value::as_str).unwrap_or("");
                let size_kb = s.get("sizeKb").and_then(Value::as_u64).unwrap_or(0);
                let mark = if enabled { t.paint(Role::Ok, "on ") } else { t.paint(Role::Steel, "off") };
                rows.push(format!("[{mark}] {:<20} {:>2}KB  {}", t.bold(Role::Accent, name), size_kb, desc));
            }
            print!("{}", t.box_card("Skills", &rows));
        }
        Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
        Err(err) => println!("{}", t.paint(Role::Err, &err)),
    }
}

async fn handle_skill(ctx: &SessionCtx, rest: &str) {
    let t = ctx.theme;
    let (sub, arg) = split_first_word(rest);
    let arg = arg.trim();
    match sub {
        "" | "list" => list_skills(ctx).await,
        "read" => {
            if arg.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /skill read <name>"));
                return;
            }
            match ctx.http_post("/api/tools/read_skill", &json!({ "name": arg })).await {
                Ok((st, val)) if st.is_success() => {
                    let resolved = val.get("resolved").and_then(Value::as_str).unwrap_or("");
                    let bytes = val.get("bytes").and_then(Value::as_u64).unwrap_or(0);
                    println!("{}", t.paint(Role::Steel, &format!("[{arg}] {resolved} ({bytes} bytes)")));
                    println!("{}", val.get("content").and_then(Value::as_str).unwrap_or(""));
                }
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "install" => {
            let (name, file_arg) = split_first_word(arg);
            let file_arg = file_arg.trim().trim_matches('"');
            if name.is_empty() || file_arg.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /skill install <name> <path-to-SKILL.md>"));
                return;
            }
            let raw = match std::fs::read_to_string(file_arg) {
                Ok(text) => text,
                Err(err) => {
                    println!("{}", t.paint(Role::Err, &format!("cannot read {file_arg}: {err}")));
                    return;
                }
            };
            let (desc, triggers) = crate::compat::skill_meta_from_body(&raw);
            let body = maybe_strip_skill_header(&raw, &desc);
            match install_skill_checked_any(ctx, name, &desc, &triggers, &body).await {
                Ok(msg) => println!("{}", t.paint(Role::Ok, &msg)),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "new" => {
            let parts: Vec<&str> = arg.splitn(4, '|').map(str::trim).collect();
            if parts.len() < 4 || parts[0].is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /skill new <name> | <description> | <t1, t2> | <body>"));
                return;
            }
            let triggers: Vec<String> = parts[2]
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
            match install_skill_checked_any(ctx, parts[0], parts[1], &triggers, parts[3]).await {
                Ok(msg) => println!("{}", t.paint(Role::Ok, &msg)),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "toggle" => {
            let (name, flag) = split_first_word(arg);
            let enabled = match flag.trim().to_ascii_lowercase().as_str() {
                "on" | "true" | "1" | "enable" => true,
                "off" | "false" | "0" | "disable" => false,
                _ => {
                    println!("{}", t.paint(Role::Err, "usage: /skill toggle <name> <on|off>"));
                    return;
                }
            };
            let path = format!("/api/skills/{}", url_encode(name));
            match ctx.http_patch(&path, &json!({ "enabled": enabled })).await {
                Ok((st, _)) if st.is_success() => {
                    println!("{}", t.paint(Role::Ok, &format!("skill {name} -> {}", if enabled { "on" } else { "off" })));
                }
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "delete" | "rm" => {
            if arg.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /skill delete <name>"));
                return;
            }
            let path = format!("/api/skills/{}", url_encode(arg));
            match ctx.http_delete(&path).await {
                Ok((st, _)) if st.is_success() => {
                    println!("{}", t.paint(Role::Ok, &format!("removed skill {arg}")));
                }
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        other => println!("{}", t.paint(Role::Err, &format!("unknown /skill subcommand: {other}"))),
    }
}

async fn install_skill_checked_any(
    ctx: &SessionCtx,
    name: &str,
    desc: &str,
    triggers: &[String],
    body: &str,
) -> Result<String, String> {
    if ctx.embedded_state.is_some() {
        return ctx.install_skill_embedded(name, desc, triggers, body);
    }
    let payload = json!({
        "name": name,
        "description": desc,
        "triggers": triggers,
        "body": body
    });
    match ctx.http_post("/api/skills", &payload).await {
        Ok((st, val)) if st.is_success() && val.get("ok").and_then(Value::as_bool) != Some(false) => Ok(format!("installed skill {name}")),
        Ok((st, val)) => Err(format!("HTTP {st}: {}", err_text(&val))),
        Err(err) => Err(err),
    }
}

async fn handle_engine(ctx: &mut SessionCtx, rest: &str) {
    let t = ctx.theme;
    let (sub, arg) = split_first_word(rest);
    let arg = arg.trim();
    match sub {
        "help" | "-h" | "--help" => {
            println!("  /engine [status]          Show engine state & refresh ctx limit");
            println!("  /engine start [num|name]  Start local engine with progress");
            println!("  /engine stop              Stop local engine");
            println!("  /engine logs [n]          Show last n log lines (default 24)");
            println!("  /engine backend           Show active backend & endpoint info");
        }
        "" | "status" => {
            refresh_ctx_window_limit(ctx).await;
            match ctx.http_get("/api/engine").await {
                Ok((st, val)) if st.is_success() => format_kv_card(t, "Engine Status", &val),
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "backend" => match ctx.http_get("/api/engine/backend").await {
            Ok((st, val)) if st.is_success() => format_kv_card(t, "Engine Backend", &val),
            Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        },
        "logs" => {
            let n: usize = arg.parse::<usize>().unwrap_or(24).clamp(1, 200);
            match ctx.http_get(&format!("/api/engine/logs?lines={n}")).await {
                Ok((st, val)) if st.is_success() => {
                    update_ctx_window_from_logs(&val);
                    let phase = val.get("engineStatus").and_then(Value::as_str).unwrap_or("?");
                    let pct = val
                        .get("loadingPercent")
                        .or_else(|| val.get("percent"))
                        .and_then(|v| {
                            v.as_u64()
                                .or_else(|| v.as_f64().filter(|f| f.is_finite()).map(|f| f.max(0.0).round() as u64))
                        })
                        .unwrap_or(0);
                    println!("{}", t.bold(Role::Accent, &format!("Engine logs · phase={phase} · {pct}%")));
                    if let Some(lines) = val.get("lines").and_then(Value::as_array) {
                        for l in lines {
                            if let Some(s) = l.as_str() {
                                println!("  {}", t.paint(Role::Steel, s));
                            }
                        }
                    }
                }
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "start" => {
            let chosen = if arg.is_empty() {
                ctx.model.clone()
            } else {
                refresh_scanned_models(ctx).await;
                Some(resolve_model_selector(ctx, arg).unwrap_or_else(|| arg.to_string()))
            };
            start_engine_with_progress(ctx, chosen).await;
        }
        "stop" => match ctx.http_post("/api/engine/stop", &json!({})).await {
            Ok((st, _)) if st.is_success() => {
                CTX_WINDOW_LIMIT.store(0, Ordering::Relaxed);
                ctx.sync_state().await;
                println!("{}", t.paint(Role::Ok, "engine stopped"));
            }
            Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        },
        other => println!("{}", t.paint(Role::Err, &format!("unknown /engine subcommand: {other} (try /engine help)"))),
    }
}

async fn handle_research(ctx: &SessionCtx, rest: &str) {
    let t = ctx.theme;
    let (sub, arg) = split_first_word(rest);
    let arg = arg.trim();
    match sub {
        "start" => {
            let (job_id, query) = split_first_word(arg);
            let query = query.trim();
            if job_id.is_empty() || query.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /research start <job_id> <query>"));
                return;
            }
            let body = json!({ "session_id": ctx.session_id, "job_id": job_id, "query": query });
            match ctx.http_post("/api/research/start", &body).await {
                Ok((st, val)) if st.is_success() => println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default()),
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "status" => {
            let body = json!({ "session_id": ctx.session_id, "job_id": arg });
            match ctx.http_post("/api/research/status", &body).await {
                Ok((st, val)) if st.is_success() => println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default()),
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "cancel" => {
            let body = json!({ "session_id": ctx.session_id, "job_id": arg });
            match ctx.http_post("/api/research/cancel", &body).await {
                Ok((st, _val)) if st.is_success() => println!("{}", t.paint(Role::Ok, &format!("cancel requested: {arg}"))),
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        _ => println!("{}", t.paint(Role::Err, "usage: /research <start|status|cancel> ...")),
    }
}

async fn stop_generation(ctx: &SessionCtx) {
    let _ = ctx
        .http_post_timeout("/api/chat/stop", &json!({ "sessionId": ctx.session_id }), 3)
        .await;
}

enum StreamOutcome {
    Done {
        text: String,
        tool_calls: Vec<(String, String, String)>,
        finish_reason: Option<String>,
        had_error: bool,
    },
    Cancelled,
}

async fn send_user_turn(ctx: &mut SessionCtx, input: &str) -> bool {
    ctx.turn_id = fresh_turn_id();
    let _turn_guard = TurnActiveGuard::enter();
    let _ui_guard = TurnUiGuard::enter(ctx.theme, is_plan_mode_str(&ctx.mode));
    let start_gen = CANCEL_GEN.load(Ordering::SeqCst);
    PLAN_BLOCKS_TURN.store(0, Ordering::Relaxed);

    if IN_REPL.load(Ordering::Relaxed)
        && ctx.theme.depth != crate::cli::term::ColorDepth::None
        && io::stdin().is_terminal()
        && io::stdout().is_terminal()
        && !input.contains('\n')
        && crate::cli::term::visible_len_pub(input) + 3 < crate::cli::term::term_width_pub()
    {
        print!("\x1b[1A\r\x1b[2K{}\n", ctx.theme.user_bar(input));
        let _ = io::stdout().flush();
    }

    let expanded = expand_mentions(ctx, input).await;
    ctx.messages.push(json!({ "role": "user", "content": expanded }));

    let run_sampling = fetch_run_sampling_envelope(ctx).await;
    let reply_lang = fetch_reply_language(ctx).await;
    let mut step = 0usize;
    let mut last_fail_sig: Option<String> = None;
    let mut repeat_fails = 0usize;
    let mut ok = true;

    loop {
        if is_cancelled(start_gen) {
            spinner_stop(ctx.theme);
            stop_generation(ctx).await;
            println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
            break;
        }

        let step_start = Instant::now();
        let mut payload = json!({
            "sessionId": ctx.session_id,
            "turnId": ctx.turn_id,
            "messages": ctx.messages,
            "stream": true
        });
        if let Some(model) = &ctx.model {
            payload["model"] = json!(model);
        }
        apply_sampling_envelope(&mut payload, &run_sampling);
        apply_thinking_to_payload(&mut payload, &ctx.thinking);
        payload["reply_language"] = json!(reply_lang);

        let wait_lbl = if ctx.backend == "external" {
            "Waiting (cloud)…"
        } else {
            "Waiting (local)…"
        };
        set_phase_title(ctx.theme, wait_lbl, is_plan_mode_str(&ctx.mode));
        if io::stdout().is_terminal() {
            ctx.theme.set_progress(3, 0);
        }
        spinner_start(ctx.theme, wait_lbl, is_plan_mode_str(&ctx.mode));

        let url = format!("{}/api/chat/stream", ctx.base_url);
        let (response_timeout, idle_timeout) = current_cli_timeouts(ctx).await;
        let send_fut = ctx
            .auth(ctx.client.post(&url).header("Accept", "text/event-stream").json(&payload))
            .send();

        let mut resp = match await_or_cancel(send_fut, start_gen).await {
            None => {
                spinner_stop(ctx.theme);
                stop_generation(ctx).await;
                if step == 0 {
                    ctx.messages.pop();
                }
                println!("{}", ctx.theme.paint(Role::Plan, "cancelled"));
                break;
            }
            Some(Ok(r)) => r,
            Some(Err(err)) => {
                spinner_stop(ctx.theme);
                if step == 0 {
                    ctx.messages.pop();
                }
                eprintln!("{}", ctx.theme.paint(Role::Err, &format!("chat request failed: {err}")));
                diagnose_local_engine_failure(ctx, None).await;
                ok = false;
                break;
            }
        };

        if !resp.status().is_success() {
            spinner_stop(ctx.theme);
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if ctx.backend == "external"
                && payload.get("thinking").is_some()
                && is_reasoning_param_rejection(status.as_u16(), &body)
            {
                if let Some(obj) = payload.as_object_mut() {
                    obj.remove("thinking");
                    obj.remove("thinkingBudget");
                }
                ctx.thinking = String::from("default");
                println!(
                    "{}",
                    ctx.theme.paint(
                        Role::Plan,
                        &format!("  provider rejected thinking param (HTTP {status}); retrying without it (session cloud thinking = default)")
                    )
                );
                spinner_start(ctx.theme, wait_lbl, is_plan_mode_str(&ctx.mode));
                let retry_fut = ctx
                    .auth(ctx.client.post(&url).header("Accept", "text/event-stream").json(&payload))
                    .send();
                match await_or_cancel(retry_fut, start_gen).await {
                    None => {
                        spinner_stop(ctx.theme);
                        stop_generation(ctx).await;
                        if step == 0 {
                            ctx.messages.pop();
                        }
                        println!("{}", ctx.theme.paint(Role::Plan, "cancelled"));
                        break;
                    }
                    Some(Ok(r2)) => {
                        resp = r2;
                    }
                    Some(Err(err)) => {
                        spinner_stop(ctx.theme);
                        if step == 0 {
                            ctx.messages.pop();
                        }
                        eprintln!("{}", ctx.theme.paint(Role::Err, &format!("chat retry failed: {err}")));
                        ok = false;
                        break;
                    }
                }
            } else {
                let val = serde_json::from_str::<Value>(&body).unwrap_or_else(|_| json!({ "raw": body }));
                if step == 0 {
                    ctx.messages.pop();
                }
                eprintln!("{}", ctx.theme.paint(Role::Err, &format!("HTTP {status}: {}", err_text(&val))));
                diagnose_local_engine_failure(ctx, Some(status.as_u16())).await;
                ok = false;
                break;
            }
        }
        if !resp.status().is_success() {
            spinner_stop(ctx.theme);
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            let val = serde_json::from_str::<Value>(&body).unwrap_or_else(|_| json!({ "raw": body }));
            if step == 0 {
                ctx.messages.pop();
            }
            eprintln!("{}", ctx.theme.paint(Role::Err, &format!("HTTP {status}: {}", err_text(&val))));
            diagnose_local_engine_failure(ctx, Some(status.as_u16())).await;
            ok = false;
            break;
        }

        let (assistant_text, tool_calls, finish_reason, stream_had_error) = match stream_sse_response(
            ctx.theme,
            resp,
            start_gen,
            step_start,
            &ctx.prefs.think_view,
            is_plan_mode_str(&ctx.mode),
            response_timeout,
            idle_timeout,
        )
        .await
        {
            StreamOutcome::Cancelled => {
                stop_generation(ctx).await;
                if step == 0 {
                    ctx.messages.pop();
                }
                println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
                break;
            }
            StreamOutcome::Done { text, tool_calls, finish_reason, had_error } => {
                (text, tool_calls, finish_reason, had_error)
            }
        };

        if stream_had_error {
            ok = false;
            if assistant_text.is_empty() && tool_calls.is_empty() {
                diagnose_local_engine_failure(ctx, None).await;
            }
        }

        if finish_reason.as_deref() == Some("length") {
            println!("{}", ctx.theme.paint(Role::Steel, "  (output reached max token limit)"));
        }

        if tool_calls.is_empty() {
            if !assistant_text.is_empty() {
                ctx.messages.push(json!({ "role": "assistant", "content": assistant_text }));
            } else if step == 0 {
                ctx.messages.pop();
            }
            break;
        }

        let call_step = step;
        let tc_wire: Vec<Value> = tool_calls
            .iter()
            .enumerate()
            .map(|(idx, (id, name, args))| {
                let cid = if id.is_empty() { format!("call_{call_step}_{idx}") } else { id.clone() };
                json!({
                    "id": cid,
                    "type": "function",
                    "function": { "name": name, "arguments": args }
                })
            })
            .collect();

        let content_val = if assistant_text.is_empty() {
            Value::Null
        } else {
            json!(assistant_text)
        };
        if !ctx.unlimited && step >= ctx.max_steps {
            if !assistant_text.is_empty() {
                ctx.messages.push(json!({ "role": "assistant", "content": assistant_text }));
            }
            println!(
                "{}",
                ctx.theme.paint(
                    Role::Plan,
                    &format!("stopped at bounded limit ({} tool steps); use --loop unlimited or /config loop unlimited", ctx.max_steps)
                )
            );
            break;
        }

        ctx.messages.push(json!({
            "role": "assistant",
            "content": content_val,
            "tool_calls": tc_wire
        }));

        step += 1;

        let mut aborted = false;
        let mut hit_repeat_breaker = false;
        let mut completed_tools = 0usize;

        for (idx, (raw_id, name, args)) in tool_calls.iter().enumerate() {
            if is_cancelled(start_gen) {
                stop_generation(ctx).await;
                println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
                aborted = true;
                break;
            }
            let call_id = if raw_id.is_empty() {
                format!("call_{call_step}_{idx}")
            } else {
                raw_id.clone()
            };
            let target = summarize_tool_target(name, args);
            let phase_lbl = term::sanitize_terminal_text(&tool_phase_label(name, &target));
            set_phase_title(ctx.theme, &phase_lbl, is_plan_mode_str(&ctx.mode));
            spinner_start(ctx.theme, &phase_lbl, is_plan_mode_str(&ctx.mode));

            if let Ok(mut slot) = last_tool_args_slot().lock() {
                slot.clear();
                slot.push_str(args);
            }
            let t0 = Instant::now();
            let outcome = execute_tool_call(ctx, name, args, start_gen).await;
            let elapsed = t0.elapsed().as_millis();
            spinner_stop(ctx.theme);

            let (tool_ok, summary, result_val) = match outcome {
                None => {
                    stop_generation(ctx).await;
                    println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
                    aborted = true;
                    break;
                }
                Some(res) => res,
            };

            let clean_name = term::sanitize_terminal_text(name);
            let clean_target = term::sanitize_terminal_text(&target);
            let clean_summary = term::sanitize_terminal_text(&summary);
            println!("{}", ctx.theme.tool_line(&clean_name, &clean_target, tool_ok, &clean_summary, elapsed));
            print_diff_if_any(ctx.theme, &result_val);

            let serialized = truncate_chars(&result_val.to_string(), MAX_TOOL_RESULT_CHARS);
            ctx.messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": serialized
            }));
            completed_tools = idx + 1;

            if !tool_ok {
                let sig = format!("{name}:{args}");
                if last_fail_sig.as_deref() == Some(sig.as_str()) {
                    repeat_fails += 1;
                } else {
                    last_fail_sig = Some(sig);
                    repeat_fails = 1;
                }
                if repeat_fails >= REPEAT_FAIL_LIMIT {
                    println!(
                        "{}",
                        ctx.theme.paint(
                            Role::Err,
                            &format!("repeat guard stopped loop after {repeat_fails} identical failing calls to {name}")
                        )
                    );
                    hit_repeat_breaker = true;
                    break;
                }
            } else {
                last_fail_sig = None;
                repeat_fails = 0;
            }
        }

        if aborted || hit_repeat_breaker {
            if completed_tools < tool_calls.len() {
                let reason = if aborted {
                    json!({ "status": "cancelled", "reason": "aborted by user" }).to_string()
                } else {
                    json!({ "status": "blocked", "reason": "stopped by repeat guard" }).to_string()
                };
                for (rem_idx, (rem_id, rem_name, _)) in tool_calls.iter().enumerate().skip(completed_tools) {
                    let rem_cid = if rem_id.is_empty() {
                        format!("call_{call_step}_{rem_idx}")
                    } else {
                        rem_id.clone()
                    };
                    ctx.messages.push(json!({
                        "role": "tool",
                        "tool_call_id": rem_cid,
                        "name": rem_name,
                        "content": reason
                    }));
                }
            }
            break;
        }
    }

    let blocked = PLAN_BLOCKS_TURN.swap(0, Ordering::Relaxed);
    if blocked > 0 {
        println!(
            "{}",
            ctx.theme.paint(
                Role::Plan,
                &format!("  ! {blocked} mutating call(s) blocked in plan mode (use /manual or /auto to allow)")
            )
        );
    }
    save_current_session(ctx, None, false).await;
    ok
}

fn map_tool_route(name: &str) -> Option<(&'static str, bool)> {
    match name {
        "execute_command" | "execute" | "shell" | "cmd" | "bash" | "powershell" | "run_command" => Some(("/api/tools/execute", true)),
        "read_slice" | "read_file" => Some(("/api/tools/read_slice", false)),
        "multi_edit" | "edit_file" | "edit" => Some(("/api/tools/multi_edit", true)),
        "write_file" | "create_file" => Some(("/api/tools/write_file", true)),
        "undo_edit" | "undo" => Some(("/api/tools/undo_edit", true)),
        "static_check" => Some(("/api/tools/static_check", false)),
        "fast_search" | "search_files" | "grep" => Some(("/api/tools/fast_search", false)),
        "file_outline" | "outline" => Some(("/api/tools/file_outline", false)),
        "diff_audit" => Some(("/api/tools/diff_audit", false)),
        "local_probe" => Some(("/api/tools/local_probe", false)),
        "task_checkpoint" => Some(("/api/tools/task_checkpoint", false)),
        "read_skill" => Some(("/api/tools/read_skill", false)),
        "compute_verify" => Some(("/api/tools/compute_verify", false)),
        "data_probe" => Some(("/api/tools/data_probe", false)),
        "sys_probe" => Some(("/api/tools/sys_probe", false)),
        "job_poll" => Some(("/api/tools/job_poll", false)),
        "job_kill" => Some(("/api/tools/job_kill", true)),
        "modular_run" => Some(("/api/tools/modular/run", true)),
        "vault_manifest" | "list_notes" => Some(("/api/vault/manifest", false)),
        "vault_read" | "read_note" => Some(("/api/vault/read", false)),
        "vault_search" | "search_notes" => Some(("/api/vault/search", false)),
        "vault_write" | "write_note" => Some(("/api/vault/write", true)),
        "vault_rename" | "rename_note" => Some(("/api/vault/rename", true)),
        "vault_delete" | "delete_note" => Some(("/api/vault/delete", true)),
        "vault_toggle" => Some(("/api/vault/toggle", true)),
        "vault_verify" => Some(("/api/vault/verify", false)),
        "vault_delta" => Some(("/api/vault/delta", false)),
        "vault_touch" => Some(("/api/vault/touch", true)),
        "vault_links" => Some(("/api/vault/links", false)),
        "web_search" => Some(("/api/web/search", false)),
        "web_read_page" | "read_page" => Some(("/api/web/read_page", false)),
        "web_crawl" => Some(("/api/web/crawl", false)),
        "web_open_link" | "open_link" => Some(("/api/web/open_link", true)),
        _ => None,
    }
}

async fn execute_tool_call(
    ctx: &mut SessionCtx,
    name: &str,
    args_str: &str,
    start_gen: u64,
) -> Option<(bool, String, Value)> {
    let parsed: Value = if args_str.trim().is_empty() {
        json!({})
    } else {
        match serde_json::from_str::<Value>(args_str) {
            Ok(v) if v.is_object() => v,
            Ok(_) => {
                return Some((
                    false,
                    String::from("args must be object"),
                    json!({ "status": "error", "reason": "tool arguments must be a JSON object" }),
                ));
            }
            Err(err) => {
                return Some((
                    false,
                    String::from("bad json"),
                    json!({ "status": "error", "reason": format!("invalid tool arguments JSON: {err}") }),
                ));
            }
        }
    };

    let mapped_mutating = map_tool_route(name).map(|(_, mutating)| mutating).unwrap_or(false);
    if (name == "install_skill" || name == "create_skill" || (mapped_mutating && name != "job_kill"))
        && refuse_if_live_plan_mode(ctx, name).await
    {
        record_plan_block(ctx.theme, name, "plan mode is read-only; the call was not executed");
        return Some((
            false,
            String::from("blocked in plan"),
            json!({ "status": "blocked", "reason": "plan mode is read-only; switch to /manual or /auto to allow this call" }),
        ));
    }

    if name == "install_skill" || name == "create_skill" {
        if is_plan_mode_str(&ctx.mode) {
            record_plan_block(ctx.theme, name, "plan mode is read-only; skill installs are blocked");
            return Some((
                false,
                String::from("blocked in plan"),
                json!({ "status": "blocked", "reason": "plan mode is read-only; switch to auto or manual mode to install skills" }),
            ));
        }
        let sname = parsed["name"].as_str().unwrap_or("").trim();
        let sbody = parsed["body"].as_str().or_else(|| parsed["content"].as_str()).unwrap_or("");
        if sname.is_empty() || sbody.trim().is_empty() {
            return Some((
                false,
                String::from("missing fields"),
                json!({ "status": "error", "reason": "install_skill requires non-empty name and body" }),
            ));
        }
        let (parsed_desc, parsed_triggers) = crate::compat::skill_meta_from_body(sbody);
        let desc = parsed["description"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&parsed_desc);
        let triggers: Vec<String> = match parsed.get("triggers") {
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
            Some(Value::String(s)) => s
                .split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(String::from)
                .collect(),
            _ => parsed_triggers,
        };
        if ctx.mode == "manual" {
            let summary = format!("skill '{sname}' ({} bytes)", sbody.len());
            if !confirm_mutating(ctx.theme, name, &summary) {
                return Some((
                    false,
                    String::from("declined"),
                    json!({ "status": "blocked", "reason": "user declined skill installation" }),
                ));
            }
        }
        let clean_body = maybe_strip_skill_header(sbody, &parsed_desc);
        if clean_body.is_empty() {
            return Some((
                false,
                String::from("empty body"),
                json!({ "status": "error", "reason": "install_skill requires a non-empty body after header stripping" }),
            ));
        }
        return Some(match install_skill_checked_any(ctx, sname, desc, &triggers, &clean_body).await {
            Ok(msg) => (true, String::from("installed"), json!({ "status": "ok", "note": msg, "name": sname })),
            Err(err) => (false, String::from("refused"), json!({ "status": "error", "reason": err })),
        });
    }

    let Some((route, is_mutating)) = map_tool_route(name) else {
        return Some((
            false,
            String::from("unknown tool"),
            json!({ "status": "error", "reason": format!("unsupported tool name: {name}") }),
        ));
    };

    if is_mutating {
        if name != "job_kill" && is_plan_mode_str(&ctx.mode) {
            record_plan_block(ctx.theme, name, "plan mode is read-only; file edits and commands are blocked");
            return Some((
                false,
                String::from("blocked in plan"),
                json!({
                    "status": "blocked",
                    "reason": "plan mode is read-only; switch to /config mode auto or manual before mutating files or running commands"
                }),
            ));
        }
        if ctx.mode == "manual" {
            let target = summarize_tool_target(name, args_str);
            if !confirm_mutating(ctx.theme, name, &target) {
                return Some((
                    false,
                    String::from("declined"),
                    json!({ "status": "blocked", "reason": "user declined mutating tool execution in manual mode" }),
                ));
            }
        }
    }

    let mut req_body = parsed.clone();
    if route.starts_with("/api/vault/") {
        if let Some(obj) = req_body.as_object_mut() {
            obj.entry(String::from("tool")).or_insert_with(|| json!(name));
        }
    }
    let resp = await_or_cancel(ctx.http_post_timeout(route, &req_body, TOOL_TIMEOUT_SECS), start_gen).await?;
    Some(match resp {
        Ok((st, val)) => {
            let status_field = val.get("status").and_then(Value::as_str).unwrap_or("");
            let is_ok = st.is_success() && status_field != "error" && status_field != "blocked";
            let summary = if is_ok {
                if let Some(code) = val.get("exit_code").and_then(Value::as_i64) {
                    format!("exit {code}")
                } else {
                    format!("HTTP {}", st.as_u16())
                }
            } else {
                format!("HTTP {} {status_field}", st.as_u16()).trim().to_string()
            };
            (is_ok, summary, val)
        }
        Err(err) => (
            false,
            String::from("http error"),
            json!({ "status": "error", "reason": err }),
        ),
    })
}

fn confirm_mutating(theme: Theme, name: &str, target: &str) -> bool {
    if allowed_tools_session()
        .lock()
        .map(|s| s.contains(name))
        .unwrap_or(false)
    {
        return true;
    }
    let _pause = SpinnerPauseGuard::enter(theme, name);
    if !io::stdin().is_terminal() {
        eprintln!(
            "{}",
            theme.paint(
                Role::Plan,
                &format!("  refused {name} ({target}): manual mode needs an interactive terminal or /config mode auto")
            )
        );
        return false;
    }
    loop {
        print!(
            "  {} {} {}? [y]es/[n]o/[a]lways/[v]iew ",
            theme.paint(Role::Plan, "allow"),
            theme.bold(Role::Accent, name),
            target
        );
        let _ = io::stdout().flush();
        let mut ans = String::new();
        match io::stdin().lock().read_line(&mut ans) {
            Ok(0) | Err(_) => return false,
            Ok(_) => match ans.trim().to_ascii_lowercase().as_str() {
                "y" | "yes" => return true,
                "a" | "always" => {
                    if let Ok(mut set) = allowed_tools_session().lock() {
                        set.insert(name.to_string());
                    }
                    println!(
                        "  {}",
                        theme.paint(Role::Ok, &format!("allowed '{name}' for this session (plan mode still blocks)"))
                    );
                    return true;
                }
                "v" | "view" | "json" => {
                    let raw = last_tool_args_slot()
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_default();
                    let pretty = serde_json::from_str::<Value>(&raw)
                        .ok()
                        .and_then(|v| serde_json::to_string_pretty(&v).ok())
                        .unwrap_or_else(|| if raw.is_empty() { String::from("{}") } else { raw });
                    for line in pretty.lines().take(60) {
                        println!("    {}", theme.paint(Role::Steel, line));
                    }
                    if pretty.lines().count() > 60 {
                        println!("    {}", theme.paint(Role::Steel, "… (truncated)"));
                    }
                }
                _ => return false,
            },
        }
    }
}

fn summarize_tool_target(name: &str, args_str: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(args_str) {
        for key in ["path", "command", "cmd", "query", "name", "job_id"] {
            if let Some(s) = v.get(key).and_then(Value::as_str) {
                return truncate_chars(s, 42);
            }
        }
        if let Some(files) = v.get("files").and_then(Value::as_array) {
            return format!("{} files", files.len());
        }
    }
    truncate_chars(name, 32)
}

fn print_diff_if_any(theme: Theme, val: &Value) {
    if let Some(diff) = val
        .get("diff")
        .or_else(|| val.get("unified_diff"))
        .and_then(Value::as_str)
    {
        if !diff.is_empty() {
            for line in diff.lines().take(80) {
                let clean_line = term::sanitize_terminal_text(line);
                println!("    {}", theme.diff_line(&clean_line));
            }
        }
    }
    for key in ["results", "files"] {
        if let Some(arr) = val.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(diff) = item
                    .get("diff")
                    .or_else(|| item.get("unified_diff"))
                    .and_then(Value::as_str)
                {
                    if !diff.is_empty() {
                        for line in diff.lines().take(60) {
                            let clean_line = term::sanitize_terminal_text(line);
                            println!("    {}", theme.diff_line(&clean_line));
                        }
                    }
                }
            }
        }
    }
}

struct StreamWordWrapper {
    theme: Theme,
    first_prefix: String,
    cont_prefix: String,
    empty_prefix: String,
    is_think: bool,
    width: usize,
    col: usize,
    started: bool,
    line_prefixed: bool,
    at_line_start: bool,
    pending_space: String,
    word_buf: String,
    in_fence: bool,
    trim_leading_ws: bool,
}

impl StreamWordWrapper {
    fn new(theme: Theme, is_think: bool) -> Self {
        let prefix_w = 2usize;
        let width = crate::cli::term::term_width_pub().saturating_sub(prefix_w + 1).max(24);
        if is_think {
            Self {
                first_prefix: theme.think_prefix(),
                cont_prefix: theme.think_prefix(),
                empty_prefix: theme.think_rail(),
                theme,
                is_think: true,
                width,
                col: 0,
                started: false,
                line_prefixed: false,
                at_line_start: true,
                pending_space: String::new(),
                word_buf: String::new(),
                in_fence: false,
                trim_leading_ws: true,
            }
        } else {
            Self {
                first_prefix: theme.assistant_bullet(),
                cont_prefix: String::from("  "),
                empty_prefix: String::new(),
                theme,
                is_think: false,
                width,
                col: 0,
                started: false,
                line_prefixed: false,
                at_line_start: true,
                pending_space: String::new(),
                word_buf: String::new(),
                in_fence: false,
                trim_leading_ws: true,
            }
        }
    }

    fn style_seg(&self, s: &str) -> String {
        if self.is_think {
            self.theme.think(s)
        } else {
            s.to_string()
        }
    }

    fn ensure_started(&mut self) {
        if !self.started {
            if self.is_think {
                print!("{}", self.theme.think_header());
            }
            print!("{}", self.first_prefix);
            self.started = true;
            self.line_prefixed = true;
        } else if !self.line_prefixed {
            print!("{}", self.cont_prefix);
            self.line_prefixed = true;
        }
    }

    fn emit_word(&mut self) {
        if self.word_buf.is_empty() {
            return;
        }
        let word = std::mem::take(&mut self.word_buf);
        let word_len = word.chars().count();
        if self.at_line_start && word.starts_with("```") {
            self.in_fence = !self.in_fence;
        }
        self.ensure_started();
        let sp_len = self.pending_space.chars().count();
        if self.col > 0 && self.col + sp_len + word_len > self.width {
            self.pending_space.clear();
            print!("\n{}", self.cont_prefix);
            self.col = 0;
            self.line_prefixed = true;
        } else if !self.pending_space.is_empty() {
            let sp = std::mem::take(&mut self.pending_space);
            print!("{}", self.style_seg(&sp));
            self.col += sp_len;
        }
        print!("{}", self.style_seg(&word));
        self.col += word_len;
        self.at_line_start = false;
    }

    fn push(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        for ch in text.chars() {
            if ch == '\r' {
                continue;
            }
            if self.trim_leading_ws {
                if ch.is_whitespace() {
                    continue;
                }
                self.trim_leading_ws = false;
            }
            if ch == '\n' {
                self.emit_word();
                self.pending_space.clear();
                if self.started {
                    if !self.line_prefixed && !self.empty_prefix.is_empty() {
                        print!("{}", self.empty_prefix);
                    }
                    println!();
                }
                self.col = 0;
                self.line_prefixed = false;
                self.at_line_start = true;
                continue;
            }
            if ch == ' ' || ch == '\t' {
                self.emit_word();
                let sp = if ch == '\t' { "    " } else { " " };
                if self.at_line_start || self.in_fence {
                    self.ensure_started();
                    let sp_len = sp.chars().count();
                    if self.col > 0 && self.col + sp_len > self.width {
                        print!("\n{}", self.cont_prefix);
                        self.col = 0;
                    } else {
                        print!("{}", self.style_seg(sp));
                        self.col += sp_len;
                    }
                } else {
                    self.pending_space.push_str(sp);
                }
                continue;
            }
            self.word_buf.push(ch);
            if self.word_buf.chars().count() >= self.width {
                self.emit_word();
            }
        }
        let _ = io::stdout().flush();
    }

    fn is_active(&self) -> bool {
        self.started
    }

    fn finish(&mut self) {
        self.emit_word();
        self.pending_space.clear();
        if self.started {
            println!();
            let _ = io::stdout().flush();
        }
        self.started = false;
        self.line_prefixed = false;
        self.at_line_start = true;
        self.col = 0;
        self.trim_leading_ws = true;
        self.in_fence = false;
    }
}

async fn stream_sse_response(
    theme: Theme,
    resp: reqwest::Response,
    start_gen: u64,
    step_start: Instant,
    think_view: &str,
    plan_mode: bool,
    response_timeout: Option<Duration>,
    idle_timeout: Option<Duration>,
) -> StreamOutcome {
    let mut stream = resp.bytes_stream();
    let mut pending: Vec<u8> = Vec::new();
    let mut assistant = String::new();
    let mut tools: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    let mut finish_reason: Option<String> = None;
    let mut had_error = false;
    let mut splitter = StreamTagSplitter::new();

    let mut think_wrap = StreamWordWrapper::new(theme, true);
    let mut ans_wrap = StreamWordWrapper::new(theme, false);
    let mut stripper_think = term::AnsiStripper::new();
    let mut stripper_answer = term::AnsiStripper::new();
    let mut saw_any_output = false;
    let mut spinner_cleared = false;
    let mut cur_title_phase = String::new();

    let mut first_token_at: Option<Instant> = None;
    let mut last_chunk_at = Instant::now();
    let mut think_started_at: Option<Instant> = None;
    let mut think_last_at: Option<Instant> = None;
    let mut think_chars: usize = 0;
    let mut think_buf = String::new();
    let mut think_summary_printed = false;
    let mut total_chars: usize = 0;
    let mut pred_tps: Option<f64> = None;
    let mut pred_n: Option<u64> = None;
    let mut pred_ms: Option<f64> = None;
    let mut prompt_n: Option<u64> = None;
    let mut cache_n: Option<u64> = None;
    let mut usage_completion: Option<u64> = None;
    let mut usage_prompt: Option<u64> = None;

    let clear_spinner = |cleared: &mut bool| {
        if !*cleared {
            spinner_stop(theme);
            *cleared = true;
        }
    };

    let set_title_once = |cur: &mut String, label: &str| {
        if cur != label {
            cur.clear();
            cur.push_str(label);
            set_phase_title(theme, label, plan_mode);
        }
    };

    let mut handle_think = |seg: &str,
                        think_started_at: &mut Option<Instant>,
                        think_last_at: &mut Option<Instant>,
                        think_chars: &mut usize,
                        think_buf: &mut String,
                        think_wrap: &mut StreamWordWrapper,
                        spinner_cleared: &mut bool,
                        saw_any_output: &mut bool,
                        cur_title_phase: &mut String| {
        let display_seg = stripper_think.push(seg);
        if think_started_at.is_none() && !seg.trim().is_empty() {
            *think_started_at = Some(Instant::now());
        }
        if !seg.is_empty() {
            *think_last_at = Some(Instant::now());
            *think_chars += seg.chars().count();
            if think_buf.len() < 65_536 {
                think_buf.push_str(seg);
            }
        }
        set_title_once(cur_title_phase, "Thinking…");
        match think_view {
            "off" => {
                if !*spinner_cleared {
                    spinner_set_label("Thinking (hidden)…");
                }
            }
            "line" => {
                if !*spinner_cleared {
                    spinner_set_label(&format!("Thinking… ({} chars)", *think_chars));
                }
            }
            _ => {
                if !seg.trim().is_empty() {
                    if !*spinner_cleared {
                        spinner_stop(theme);
                        *spinner_cleared = true;
                    }
                }
                think_wrap.push(&display_seg);
                if think_wrap.is_active() {
                    *saw_any_output = true;
                }
            }
        }
    };

    let flush_think_summary = |think_summary_printed: &mut bool,
                               think_chars: usize,
                               think_started_at: Option<Instant>,
                               think_last_at: Option<Instant>,
                               spinner_cleared: &mut bool,
                               saw_any_output: &mut bool| {
        if think_view == "line" && !*think_summary_printed && think_chars > 0 {
            if !*spinner_cleared {
                spinner_stop(theme);
                *spinner_cleared = true;
            }
            let dt = match (think_started_at, think_last_at) {
                (Some(s), Some(e)) => e.duration_since(s).as_secs_f64(),
                _ => 0.0,
            };
            let rail = theme.think_rail();
            let note = theme.think(&format!("Thought for {dt:.1}s ({think_chars} chars) — /think show"));
            println!("{rail} {note}\n");
            let _ = io::stdout().flush();
            *think_summary_printed = true;
            *saw_any_output = true;
        }
    };

    loop {
        if is_cancelled(start_gen) {
            clear_spinner(&mut spinner_cleared);
            return StreamOutcome::Cancelled;
        }
        let next_item = tokio::select! {
            item = stream.next() => item,
            _ = tokio::time::sleep(Duration::from_millis(40)) => {
                let idle_limit = if first_token_at.is_none() {
                    response_timeout
                } else {
                    idle_timeout
                };
                if let Some(idle_limit) = idle_limit {
                    if last_chunk_at.elapsed() >= idle_limit {
                        had_error = true;
                        clear_spinner(&mut spinner_cleared);
                        eprintln!(
                            "\n{}",
                            theme.paint(
                                Role::Err,
                                &format!("stream idle timeout: no data for {}s", idle_limit.as_secs())
                            )
                        );
                        break;
                    }
                }
                continue;
            }
        };
        let mut eof = false;
        if let Some(item) = next_item {
            last_chunk_at = Instant::now();
            match item {
                Ok(bytes) => pending.extend_from_slice(&bytes),
                Err(err) => {
                    had_error = true;
                    clear_spinner(&mut spinner_cleared);
                    eprintln!("\n{}", theme.paint(Role::Err, &format!("stream error: {}", term::sanitize_terminal_text(&err.to_string()))));
                    break;
                }
            }
        } else {
            eof = true;
            if !pending.is_empty() {
                pending.push(b'\n');
            }
        }
        while let Some(pos) = pending.iter().position(|b| *b == b'\n') {
            let line_bytes: Vec<u8> = pending.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim_end_matches(['\r', '\n']);
            if let Some(data) = line.strip_prefix("data:") {
                let data = data.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(err_msg) = val.get("error").and_then(|e| {
                    e.as_str().or_else(|| e.get("message").and_then(Value::as_str))
                }) {
                    had_error = true;
                    clear_spinner(&mut spinner_cleared);
                    eprintln!("{}", theme.paint(Role::Err, &term::sanitize_terminal_text(err_msg)));
                    continue;
                }

                if let Some(t) = val.get("timings") {
                    if let Some(v) = t["predicted_per_second"].as_f64() {
                        pred_tps = Some(v);
                    }
                    if let Some(n) = t["predicted_n"].as_u64() {
                        pred_n = Some(n);
                    }
                    if let Some(ms) = t["predicted_ms"].as_f64() {
                        pred_ms = Some(ms);
                    }
                    if let Some(n) = t["prompt_n"].as_u64() {
                        prompt_n = Some(n);
                    }
                    if let Some(n) = t["cache_n"].as_u64() {
                        cache_n = Some(n);
                    }
                }
                if let Some(u) = val.get("usage") {
                    if let Some(n) = u["completion_tokens"].as_u64() {
                        usage_completion = Some(n);
                    }
                    if let Some(n) = u["prompt_tokens"].as_u64() {
                        usage_prompt = Some(n);
                    }
                    if cache_n.is_none() {
                        if let Some(n) = u["prompt_tokens_details"]["cached_tokens"].as_u64() {
                            cache_n = Some(n);
                        }
                    }
                }

                let Some(choice) = val.get("choices").and_then(Value::as_array).and_then(|a| a.first()) else {
                    continue;
                };
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    finish_reason = Some(fr.to_string());
                }
                let delta = &choice["delta"];
                let reasoning = delta["reasoning_content"]
                    .as_str()
                    .or_else(|| delta["reasoning"].as_str())
                    .or_else(|| delta["thinking"].as_str());
                if let Some(r_text) = reasoning {
                    if !r_text.is_empty() {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        total_chars += r_text.chars().count();
                        handle_think(
                            r_text,
                            &mut think_started_at,
                            &mut think_last_at,
                            &mut think_chars,
                            &mut think_buf,
                            &mut think_wrap,
                            &mut spinner_cleared,
                            &mut saw_any_output,
                            &mut cur_title_phase,
                        );
                    }
                }
                if let Some(c_text) = delta["content"].as_str() {
                    if !c_text.is_empty() {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        total_chars += c_text.chars().count();
                        for (is_think, seg) in splitter.push(c_text) {
                            if is_think {
                                handle_think(
                                    &seg,
                                    &mut think_started_at,
                                    &mut think_last_at,
                                    &mut think_chars,
                                    &mut think_buf,
                                    &mut think_wrap,
                                    &mut spinner_cleared,
                                    &mut saw_any_output,
                                    &mut cur_title_phase,
                                );
                            } else {
                                let display_seg = stripper_answer.push(&seg);
                                if !display_seg.trim().is_empty() {
                                    flush_think_summary(
                                        &mut think_summary_printed,
                                        think_chars,
                                        think_started_at,
                                        think_last_at,
                                        &mut spinner_cleared,
                                        &mut saw_any_output,
                                    );
                                    clear_spinner(&mut spinner_cleared);
                                    if think_wrap.is_active() {
                                        think_wrap.finish();
                                        println!();
                                    }
                                    set_title_once(&mut cur_title_phase, "Writing…");
                                }
                                ans_wrap.push(&display_seg);
                                assistant.push_str(&seg);
                                if ans_wrap.is_active() {
                                    saw_any_output = true;
                                }
                            }
                        }
                    }
                }
                if let Some(calls) = delta["tool_calls"].as_array() {
                    if first_token_at.is_none() && !calls.is_empty() {
                        first_token_at = Some(Instant::now());
                    }
                    for call in calls {
                        let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let entry = tools.entry(idx).or_insert_with(|| (String::new(), String::new(), String::new()));
                        if let Some(id) = call.get("id").and_then(Value::as_str) {
                            if !id.is_empty() && entry.0.is_empty() {
                                entry.0.push_str(id);
                            }
                        }
                        if let Some(name) = call["function"]["name"].as_str() {
                            if !name.is_empty() && entry.1 != name {
                                if entry.1.is_empty() || !name.starts_with(&entry.1) {
                                    entry.1.push_str(name);
                                } else {
                                    entry.1 = name.to_string();
                                }
                            }
                            if !ans_wrap.is_active() && !think_wrap.is_active() && !entry.1.is_empty() {
                                let lbl = format!("Preparing {}…", entry.1);
                                if spinner_cleared {
                                    spinner_cleared = false;
                                    spinner_start(theme, &lbl, plan_mode);
                                } else {
                                    spinner_set_label(&lbl);
                                }
                                set_title_once(&mut cur_title_phase, &lbl);
                            }
                        }
                        if let Some(args) = call["function"]["arguments"].as_str() {
                            entry.2.push_str(args);
                        }
                    }
                }
            }
        }
        if eof {
            break;
        }
    }

    for (is_think, seg) in splitter.finish() {
        if is_think {
            handle_think(
                &seg,
                &mut think_started_at,
                &mut think_last_at,
                &mut think_chars,
                &mut think_buf,
                &mut think_wrap,
                &mut spinner_cleared,
                &mut saw_any_output,
                &mut cur_title_phase,
            );
        } else {
            if !seg.trim().is_empty() {
                flush_think_summary(
                    &mut think_summary_printed,
                    think_chars,
                    think_started_at,
                    think_last_at,
                    &mut spinner_cleared,
                    &mut saw_any_output,
                );
                clear_spinner(&mut spinner_cleared);
                if think_wrap.is_active() {
                    think_wrap.finish();
                    println!();
                }
            }
            let display_seg = stripper_answer.push(&seg);
            ans_wrap.push(&display_seg);
            assistant.push_str(&seg);
            if ans_wrap.is_active() {
                saw_any_output = true;
            }
        }
    }
    flush_think_summary(
        &mut think_summary_printed,
        think_chars,
        think_started_at,
        think_last_at,
        &mut spinner_cleared,
        &mut saw_any_output,
    );
    clear_spinner(&mut spinner_cleared);
    if think_wrap.is_active() {
        think_wrap.finish();
    }
    if ans_wrap.is_active() {
        ans_wrap.finish();
    }

    if !think_buf.is_empty() {
        if let Ok(mut slot) = last_thinking_slot().lock() {
            *slot = think_buf;
        }
    }

    let total_s = step_start.elapsed().as_secs_f64();
    let ttft_s = first_token_at.map(|t| t.duration_since(step_start).as_secs_f64());
    let think_s = match (think_started_at, think_last_at) {
        (Some(s), Some(e)) => e.duration_since(s).as_secs_f64(),
        _ => 0.0,
    };
    let gen_s = first_token_at
        .map(|t| Instant::now().duration_since(t).as_secs_f64())
        .unwrap_or(total_s);
    let exact_out = pred_n.or(usage_completion).filter(|&n| n > 0);
    let out_tok = exact_out.or_else(|| {
        if total_chars > 0 {
            Some(((total_chars as f64) / 4.0).ceil().max(1.0) as u64)
        } else {
            None
        }
    });
    let est_tok = exact_out.is_none() && out_tok.is_some();
    if let Some(n) = out_tok {
        SESS_OUT_TOK.fetch_add(n, Ordering::Relaxed);
    }
    if let Some(p) = prompt_n.or(usage_prompt) {
        SESS_PROMPT_TOK.fetch_add(p, Ordering::Relaxed);
    }
    if let Some(c) = cache_n {
        SESS_CACHE_TOK.fetch_add(c, Ordering::Relaxed);
    }

    let exact_tps = pred_tps
        .filter(|&v| v.is_finite() && v > 0.0)
        .or_else(|| match (exact_out, pred_ms) {
            (Some(n), Some(ms)) if ms > 0.0 => Some((n as f64) / (ms / 1000.0)),
            _ => None,
        })
        .or_else(|| match exact_out {
            Some(n) if gen_s > 0.05 => Some((n as f64) / gen_s),
            _ => None,
        });
    let tps = exact_tps.map(|v| (v, false)).or_else(|| {
        if gen_s > 0.05 {
            out_tok.map(|n| ((n as f64) / gen_s, true))
        } else {
            None
        }
    });

    if saw_any_output || exact_out.is_some() || (!tools.is_empty() && exact_tps.is_some()) {
        let mut parts: Vec<String> = Vec::new();
        if let Some((v, est)) = tps {
            parts.push(format!("{}{v:.1} tok/s", if est { "~" } else { "" }));
        }
        if let Some(ttft) = ttft_s {
            parts.push(format!("TTFT {ttft:.2}s"));
        }
        if think_s >= 0.05 {
            parts.push(format!("think {think_s:.1}s"));
        }
        parts.push(format!("{total_s:.1}s"));
        if let Some(n) = out_tok {
            parts.push(format!("{}{n} tok", if est_tok { "~" } else { "" }));
        }
        if let Some(p) = prompt_n.or(usage_prompt) {
            let ctx_lim = CTX_WINDOW_LIMIT.load(Ordering::Relaxed);
            let used = p.saturating_add(out_tok.unwrap_or(0));
            if ctx_lim > 0 && used > 0 {
                let warn = if used.saturating_mul(100) >= ctx_lim.saturating_mul(85) { " (!)" } else { "" };
                parts.push(format!("ctx {}/{}{warn}", fmt_k(used), fmt_k(ctx_lim)));
            }
            if let Some(c) = cache_n {
                if c > 0 && p > 0 {
                    parts.push(format!("cache {c}/{p}"));
                }
            }
        }
        let sep = if theme.unicode() { " · " } else { " | " };
        println!("{}", theme.metrics_line(&parts.join(sep)));
        let _ = io::stdout().flush();
    }

    StreamOutcome::Done {
        text: assistant,
        tool_calls: tools.into_values().collect(),
        finish_reason,
        had_error,
    }
}

struct StreamTagSplitter {
    buf: String,
    in_think: bool,
}

impl StreamTagSplitter {
    fn new() -> Self {
        Self { buf: String::new(), in_think: false }
    }

    fn push(&mut self, chunk: &str) -> Vec<(bool, String)> {
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        loop {
            let tag = if self.in_think { "</think>" } else { "<think>" };
            if let Some(pos) = self.buf.find(tag) {
                if pos > 0 {
                    out.push((self.in_think, self.buf[..pos].to_string()));
                }
                self.buf.drain(..pos + tag.len());
                self.in_think = !self.in_think;
                continue;
            }
            let hold = partial_tag_tail(&self.buf, tag);
            let safe_len = self.buf.len() - hold;
            if safe_len > 0 {
                out.push((self.in_think, self.buf[..safe_len].to_string()));
                self.buf.drain(..safe_len);
            }
            break;
        }
        out
    }

    fn finish(mut self) -> Vec<(bool, String)> {
        if self.buf.is_empty() {
            Vec::new()
        } else {
            vec![(self.in_think, std::mem::take(&mut self.buf))]
        }
    }
}

fn partial_tag_tail(text: &str, tag: &str) -> usize {
    let max_k = (tag.len() - 1).min(text.len());
    for k in (1..=max_k).rev() {
        if text.is_char_boundary(text.len() - k) && text.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

#[derive(Clone, Debug)]
struct VaultEntry {
    category: String,
    name: String,
    bytes: u64,
    tokens: u64,
    open_tasks: u64,
    summary: String,
}

async fn fetch_vault_notes(ctx: &SessionCtx) -> Result<Vec<VaultEntry>, String> {
    let (st, val) = ctx.http_post("/api/vault/manifest", &json!({})).await?;
    if !st.is_success() {
        return Err(format!("HTTP {st}: {}", err_text(&val)));
    }
    let mut out = Vec::new();
    if let Some(cats) = val.get("categories").and_then(Value::as_array) {
        for cat in cats {
            let category = cat.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            if let Some(files) = cat.get("files").and_then(Value::as_array) {
                for f in files {
                    let name = f.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                    if category.is_empty() || name.is_empty() {
                        continue;
                    }
                    out.push(VaultEntry {
                        category: category.clone(),
                        name,
                        bytes: f.get("bytes").and_then(Value::as_u64).unwrap_or(0),
                        tokens: f.get("tokens").and_then(Value::as_u64).unwrap_or(0),
                        open_tasks: f.get("openTasks").and_then(Value::as_u64).unwrap_or(0),
                        summary: f.get("summary").and_then(Value::as_str).unwrap_or("").to_string(),
                    });
                }
            }
        }
    }
    Ok(out)
}

async fn read_vault_note(ctx: &SessionCtx, category: &str, name: &str) -> Result<(String, u64), String> {
    let (st, val) = ctx
        .http_post("/api/vault/read", &json!({ "category": category, "name": name }))
        .await?;
    if !st.is_success() {
        return Err(format!("HTTP {st}: {}", err_text(&val)));
    }
    let text = val.get("text").and_then(Value::as_str).unwrap_or("").to_string();
    let tokens = val.get("tokens").and_then(Value::as_u64).unwrap_or(0);
    Ok((text, tokens))
}

fn strip_md_ext(s: &str) -> &str {
    s.strip_suffix(".md")
        .or_else(|| s.strip_suffix(".MD"))
        .unwrap_or(s)
}

fn parse_note_selection(raw: &str, max: usize) -> Vec<usize> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "0" {
        return Vec::new();
    }
    if s == "all" || s == "*" {
        return (0..max).collect();
    }
    let mut out = Vec::new();
    for part in s.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(x), Ok(y)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                if x >= 1 && y >= 1 {
                    let lo = x.min(y);
                    let hi = x.max(y).min(max);
                    for k in lo..=hi {
                        let idx = k - 1;
                        if !out.contains(&idx) {
                            out.push(idx);
                        }
                    }
                }
            }
        } else if let Ok(k) = p.parse::<usize>() {
            if k >= 1 && k <= max {
                let idx = k - 1;
                if !out.contains(&idx) {
                    out.push(idx);
                }
            }
        }
    }
    out
}

fn print_note_list(theme: Theme, entries: &[VaultEntry]) {
    for (idx, e) in entries.iter().enumerate() {
        let label = format!("{}/{}", e.category, e.name);
        let mut meta = format!("{} tok, {}B", e.tokens, e.bytes);
        if e.open_tasks > 0 {
            meta.push_str(&format!(", {} tasks", e.open_tasks));
        }
        let sum = e.summary.trim().replace('\n', " ");
        if sum.is_empty() {
            println!(
                "  {:>2}) {} {}",
                idx + 1,
                theme.paint(Role::Accent, &label),
                theme.paint(Role::Steel, &format!("({meta})"))
            );
        } else {
            println!(
                "  {:>2}) {} {} {}",
                idx + 1,
                theme.paint(Role::Accent, &label),
                theme.paint(Role::Steel, &format!("({meta})")),
                theme.paint(Role::Steel, &format!("- {}", truncate_chars(&sum, 56)))
            );
        }
    }
}

async fn resolve_note_target(ctx: &SessionCtx, raw: &str) -> Result<(String, String), String> {
    let norm = raw.trim().replace('\\', "/");
    if norm.is_empty() {
        return Err(String::from("expected <category>/<name> or unique <name>"));
    }
    if let Some((cat, rest)) = norm.split_once('/') {
        let cat = cat.trim();
        let name = strip_md_ext(rest.trim());
        if cat.is_empty() || name.is_empty() {
            return Err(String::from("expected non-empty <category>/<name>"));
        }
        return Ok((cat.to_string(), name.to_string()));
    }
    let needle = strip_md_ext(&norm).to_lowercase();
    let entries = fetch_vault_notes(ctx).await?;
    let matches: Vec<&VaultEntry> = entries
        .iter()
        .filter(|e| e.name.to_lowercase() == needle)
        .collect();
    match matches.len() {
        1 => Ok((matches[0].category.clone(), matches[0].name.clone())),
        0 => Err(format!("note not found: {raw}")),
        _ => {
            let names: Vec<String> = matches.iter().map(|e| format!("{}/{}", e.category, e.name)).collect();
            Err(format!("ambiguous note name, specify category: {}", names.join(", ")))
        }
    }
}

async fn select_and_load_vault_notes(ctx: &SessionCtx, filter: &str, out: &mut Vec<String>) {
    let t = ctx.theme;
    let entries = match fetch_vault_notes(ctx).await {
        Ok(list) => list,
        Err(err) => {
            eprintln!("{}", t.paint(Role::Err, &format!("@notes failed: {err}")));
            return;
        }
    };
    if entries.is_empty() {
        eprintln!("{}", t.paint(Role::Steel, "  vault is empty (no notes in Release\\data\\vault)"));
        return;
    }

    let norm_filter = strip_md_ext(&filter.trim().replace('\\', "/")).to_string();
    let candidates: Vec<VaultEntry> = if norm_filter.is_empty() {
        entries
    } else {
        let low = norm_filter.to_lowercase();
        if let Some(exact) = entries
            .iter()
            .find(|e| format!("{}/{}", e.category, e.name).to_lowercase() == low)
        {
            attach_note_entry(ctx, exact, out).await;
            return;
        }
        let exact_names: Vec<&VaultEntry> = entries
            .iter()
            .filter(|e| e.name.to_lowercase() == low)
            .collect();
        if exact_names.len() == 1 {
            attach_note_entry(ctx, exact_names[0], out).await;
            return;
        }
        entries
            .into_iter()
            .filter(|e| {
                let full = format!("{}/{}", e.category, e.name).to_lowercase();
                full.contains(&low) || e.summary.to_lowercase().contains(&low)
            })
            .collect()
    };

    if candidates.is_empty() {
        eprintln!("{}", t.paint(Role::Steel, &format!("  no vault notes match '{norm_filter}'")));
        return;
    }

    println!("{}", t.bold(Role::Accent, "  Notes in vault:"));
    print_note_list(t, &candidates);
    if !io::stdin().is_terminal() {
        eprintln!(
            "{}",
            t.paint(Role::Steel, "  non-interactive stdin: pass @note:<category>/<name> or use /notes")
        );
        return;
    }
    print!(
        "  {} ",
        t.paint(Role::Steel, "select (e.g. 1, 1,3, 1-2, all, Enter to skip):")
    );
    let _ = io::stdout().flush();
    let mut choice = String::new();
    if io::stdin().lock().read_line(&mut choice).is_err() {
        return;
    }
    let indices = parse_note_selection(&choice, candidates.len());
    for idx in indices {
        attach_note_entry(ctx, &candidates[idx], out).await;
    }
}

async fn attach_note_entry(ctx: &SessionCtx, entry: &VaultEntry, out: &mut Vec<String>) {
    let t = ctx.theme;
    let marker = format!("[NOTE: {}/{}]\n", entry.category, entry.name);
    if out.iter().any(|b| b.starts_with(&marker)) {
        return;
    }
    match read_vault_note(ctx, &entry.category, &entry.name).await {
        Ok((text, tokens)) => {
            out.push(format!("{marker}{text}\n[/NOTE]"));
            println!(
                "  {} {}/{} {}",
                t.paint(Role::Steel, if t.unicode() { "▸" } else { ">" }),
                t.paint(Role::Accent, &entry.category),
                t.paint(Role::Accent, &entry.name),
                t.paint(Role::Steel, &format!("attached ({tokens} tok)"))
            );
        }
        Err(err) => {
            eprintln!(
                "{}",
                t.paint(Role::Err, &format!("@note:{}/{}: {err}", entry.category, entry.name))
            );
        }
    }
}

async fn handle_notes(ctx: &SessionCtx, rest: &str) {
    let t = ctx.theme;
    let (sub, arg) = split_first_word(rest);
    let arg = arg.trim();
    if sub.eq_ignore_ascii_case("search") {
        if arg.is_empty() {
            println!("{}", t.paint(Role::Err, "usage: /notes search <query>"));
            return;
        }
        match ctx
            .http_post("/api/vault/search", &json!({ "query": arg, "max_matches": 15 }))
            .await
        {
            Ok((st, val)) if st.is_success() => {
                if let Some(arr) = val
                    .get("matches")
                    .or_else(|| val.get("hits"))
                    .or_else(|| val.get("results"))
                    .and_then(Value::as_array)
                {
                    if arr.is_empty() {
                        println!("{}", t.paint(Role::Steel, "no matches in vault"));
                    } else {
                        for m in arr {
                            let cat = m.get("category").and_then(Value::as_str).unwrap_or("");
                            let name = m.get("name").and_then(Value::as_str).unwrap_or("");
                            let line = m.get("line").and_then(Value::as_u64).unwrap_or(0);
                            let snippet = m
                                .get("snippet")
                                .or_else(|| m.get("text"))
                                .or_else(|| m.get("context"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            println!(
                                "  {} {} {}",
                                t.paint(Role::Accent, &format!("{cat}/{name}:{line}")),
                                t.paint(Role::Steel, "-"),
                                truncate_chars(&snippet.replace('\n', " "), 90)
                            );
                        }
                    }
                } else {
                    println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
                }
            }
            Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        }
        return;
    }

    let entries = match fetch_vault_notes(ctx).await {
        Ok(list) => list,
        Err(err) => {
            println!("{}", t.paint(Role::Err, &err));
            return;
        }
    };
    let filtered: Vec<VaultEntry> = if rest.is_empty() {
        entries
    } else {
        let low = rest.to_lowercase();
        entries
            .into_iter()
            .filter(|e| {
                format!("{}/{}", e.category, e.name).to_lowercase().contains(&low)
                    || e.summary.to_lowercase().contains(&low)
            })
            .collect()
    };
    if filtered.is_empty() {
        println!("{}", t.paint(Role::Steel, "no vault notes found"));
        return;
    }
    println!("{}", t.bold(Role::Accent, "Notes:"));
    print_note_list(t, &filtered);
}

async fn handle_note(ctx: &SessionCtx, rest: &str) {
    let t = ctx.theme;
    let (sub, arg) = split_first_word(rest);
    let arg = arg.trim();
    match sub {
        "read" | "show" | "cat" => match resolve_note_target(ctx, arg).await {
            Ok((cat, name)) => match read_vault_note(ctx, &cat, &name).await {
                Ok((text, tokens)) => {
                    println!(
                        "{} {}",
                        t.bold(Role::Accent, &format!("[{cat}/{name}]")),
                        t.paint(Role::Steel, &format!("({tokens} tok)"))
                    );
                    println!("{text}");
                }
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            },
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        },
        "write" | "save" => {
            let parts: Vec<&str> = arg.splitn(3, '|').collect();
            if parts.len() != 3 {
                println!("{}", t.paint(Role::Err, "usage: /note write <category>|<name>|<body>"));
                return;
            }
            let cat = parts[0].trim();
            let name = strip_md_ext(parts[1].trim());
            let body = parts[2].trim();
            if cat.is_empty() || name.is_empty() || body.is_empty() {
                println!("{}", t.paint(Role::Err, "category, name and body must be non-empty"));
                return;
            }
            match ctx
                .http_post(
                    "/api/vault/write",
                    &json!({ "category": cat, "name": name, "body": body }),
                )
                .await
            {
                Ok((st, _)) if st.is_success() => {
                    println!("{}", t.paint(Role::Ok, &format!("saved note {cat}/{name}")));
                }
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "delete" | "rm" => match resolve_note_target(ctx, arg).await {
            Ok((cat, name)) => match ctx
                .http_post("/api/vault/delete", &json!({ "category": cat, "name": name }))
                .await
            {
                Ok((st, _)) if st.is_success() => {
                    println!("{}", t.paint(Role::Ok, &format!("deleted note {cat}/{name}")));
                }
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            },
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        },
        _ => println!(
            "{}",
            t.paint(
                Role::Err,
                "usage: /note <read <cat>/<name> | write <cat>|<name>|<body> | delete <cat>/<name>>"
            )
        ),
    }
}

async fn expand_mentions(ctx: &SessionCtx, input: &str) -> String {
    let mut attached_lines: Vec<String> = Vec::new();
    let mut skill_blocks: Vec<String> = Vec::new();
    let mut note_blocks: Vec<String> = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || bytes[i - 1].is_ascii_whitespace();
        if bytes[i] == b'@' && at_boundary {
            let after = i + 1;

            // Support "@ notes" and "@ note:[filter]" with whitespace after '@'
            let mut ws_end = after;
            while ws_end < bytes.len() && matches!(bytes[ws_end], b' ' | b'\t') {
                ws_end += 1;
            }
            if ws_end > after {
                let tail = &input[ws_end..];
                if let Some(rest_note) = tail.strip_prefix("note:") {
                    if let Some(after_q) = rest_note.strip_prefix('"') {
                        if let Some(end_rel) = after_q.find('"') {
                            let nq = after_q[..end_rel].trim();
                            select_and_load_vault_notes(ctx, nq, &mut note_blocks).await;
                            i = ws_end + 5 + 1 + end_rel + 1;
                            continue;
                        }
                    }
                    let tok_end = rest_note.find(char::is_whitespace).unwrap_or(rest_note.len());
                    let nq = rest_note[..tok_end].trim_end_matches([',', ';', ')']);
                    select_and_load_vault_notes(ctx, nq, &mut note_blocks).await;
                    i = ws_end + 5 + tok_end;
                    continue;
                }
                if let Some(after_notes) = tail.strip_prefix("notes") {
                    let word_end = match after_notes.chars().next() {
                        None => true,
                        Some(c) => c.is_whitespace() || matches!(c, ',' | ';' | '.' | '!' | '?' | ')'),
                    };
                    if word_end {
                        select_and_load_vault_notes(ctx, "", &mut note_blocks).await;
                        i = ws_end + 5;
                        continue;
                    }
                }
            }

            if after < bytes.len() && bytes[after] == b'"' {
                if let Some(end_rel) = input[after + 1..].find('"') {
                    let target = &input[after + 1..after + 1 + end_rel];
                    if let Some(nq) = target.strip_prefix("note:") {
                        select_and_load_vault_notes(ctx, nq.trim(), &mut note_blocks).await;
                    } else {
                        maybe_attach_file(target, &mut attached_lines);
                    }
                    i = after + 1 + end_rel + 1;
                    continue;
                }
            }
            if let Some(after_q) = input[after..].strip_prefix("note:\"") {
                if let Some(end_rel) = after_q.find('"') {
                    let nq = after_q[..end_rel].trim();
                    select_and_load_vault_notes(ctx, nq, &mut note_blocks).await;
                    i = after + 6 + end_rel + 1;
                    continue;
                }
            }

            let end = input[after..]
                .find(char::is_whitespace)
                .map(|p| after + p)
                .unwrap_or(input.len());
            let raw_tok = &input[after..end];
            let tok_clean = raw_tok.trim_end_matches([',', ';', '.', '!', '?', ')']);
            if tok_clean == "notes" {
                select_and_load_vault_notes(ctx, "", &mut note_blocks).await;
            } else if let Some(note_raw) = raw_tok.strip_prefix("note:") {
                let nq = note_raw.trim_end_matches([',', ';', ')']);
                select_and_load_vault_notes(ctx, nq, &mut note_blocks).await;
            } else if let Some(skill_raw) = raw_tok.strip_prefix("skill:") {
                let sname = skill_raw.trim_end_matches([',', ';', '.', ')']);
                if !sname.is_empty() {
                    match ctx.http_post("/api/tools/read_skill", &json!({ "name": sname })).await {
                        Ok((st, val)) if st.is_success() => {
                            if let Some(content) = val.get("content").and_then(Value::as_str) {
                                skill_blocks.push(format!("[SKILL: {sname}]\n{content}\n[/SKILL]"));
                            }
                        }
                        Ok((st, val)) => {
                            eprintln!(
                                "{}",
                                ctx.theme.paint(Role::Err, &format!("@skill:{sname} failed (HTTP {st}): {}", err_text(&val)))
                            );
                        }
                        Err(err) => {
                            eprintln!("{}", ctx.theme.paint(Role::Err, &format!("@skill:{sname}: {err}")));
                        }
                    }
                }
            } else if tok_clean == "clip" {
                if !note_blocks.iter().any(|b| b.starts_with("[CLIPBOARD]\n")) {
                    match editor::clipboard_get() {
                        Ok(raw) if !raw.trim().is_empty() => {
                            let clipped = truncate_chars(raw.trim(), 24_000);
                            let chars_n = clipped.chars().count();
                            note_blocks.push(format!("[CLIPBOARD]\n{clipped}\n[/CLIPBOARD]"));
                            println!(
                                "{}",
                                ctx.theme.paint(Role::Steel, &format!("  (attached @clip: {chars_n} chars)"))
                            );
                        }
                        Ok(_) => {
                            eprintln!("{}", ctx.theme.paint(Role::Err, "@clip: clipboard is empty"));
                        }
                        Err(err) => {
                            eprintln!("{}", ctx.theme.paint(Role::Err, &format!("@clip: {err}")));
                        }
                    }
                }
            } else if tok_clean == "git" {
                if !note_blocks.iter().any(|b| b.starts_with("[GIT DIFF]\n")) {
                    match collect_git_context() {
                        Ok(diff_text) => {
                            let chars_n = diff_text.chars().count();
                            note_blocks.push(format!("[GIT DIFF]\n{diff_text}\n[/GIT DIFF]"));
                            println!(
                                "{}",
                                ctx.theme.paint(Role::Steel, &format!("  (attached @git: {chars_n} chars)"))
                            );
                        }
                        Err(err) => {
                            eprintln!("{}", ctx.theme.paint(Role::Err, &format!("@git: {}", term::sanitize_terminal_text(&err.to_string()))));
                        }
                    }
                }
            } else {
                let candidate = raw_tok.trim_end_matches([',', ';', ')']);
                if !maybe_attach_file(raw_tok, &mut attached_lines) && candidate != raw_tok {
                    maybe_attach_file(candidate, &mut attached_lines);
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }

    let mut out = String::new();
    for block in skill_blocks {
        out.push_str(&block);
        out.push('\n');
    }
    for block in note_blocks {
        out.push_str(&block);
        out.push('\n');
    }
    out.push_str(input);
    for line in attached_lines {
        out.push('\n');
        out.push_str(&line);
    }
    out
}

fn maybe_attach_file(raw: &str, out: &mut Vec<String>) -> bool {
    if raw.is_empty() {
        return false;
    }
    let path = Path::new(raw);
    if !path.is_file() {
        return false;
    }
    let clean = std::fs::canonicalize(path)
        .map(|p| strip_verbatim(&p))
        .unwrap_or_else(|_| raw.to_string());
    let line = format!("Attached {clean}");
    if !out.iter().any(|h| h == &line) {
        out.push(line);
    }
    true
}

fn strip_verbatim(path: &Path) -> String {
    let s = path.display().to_string();
    s.strip_prefix("\\\\?\\").unwrap_or(&s).to_string()
}

fn maybe_strip_skill_header(raw: &str, parsed_desc: &str) -> String {
    let head: Vec<&str> = raw.lines().map(str::trim).filter(|l| !l.is_empty()).take(5).collect();
    let has_h1 = head.first().is_some_and(|l| l.starts_with("# ") && !l.starts_with("## "));
    let has_meta = head.iter().any(|l| l.starts_with("owner:") || l.starts_with("triggers:"));
    if has_h1 && has_meta {
        strip_skill_header(raw, parsed_desc)
    } else {
        raw.trim().to_string()
    }
}

fn strip_skill_header(raw: &str, parsed_desc: &str) -> String {
    let mut skipped_title = false;
    let mut skipped_desc = false;
    let mut out = Vec::new();
    let mut in_body = false;
    for line in raw.lines() {
        let t = line.trim();
        if !in_body {
            if t.is_empty() {
                continue;
            }
            if !skipped_title && t.starts_with("# ") && !t.starts_with("## ") {
                skipped_title = true;
                continue;
            }
            if t.starts_with("owner:") || t.starts_with("triggers:") {
                continue;
            }
            if !skipped_desc && !parsed_desc.is_empty() && t == parsed_desc.trim() {
                skipped_desc = true;
                continue;
            }
            in_body = true;
        }
        out.push(line);
    }
    out.join("\n").trim().to_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut it = s.chars();
    let out: String = it.by_ref().take(max_chars).collect();
    if it.next().is_some() {
        format!("{out}... [truncated]")
    } else {
        out
    }
}

fn url_encode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn split_first_word(s: &str) -> (&str, &str) {
    let s = s.trim_start();
    match s.find(char::is_whitespace) {
        Some(pos) => (&s[..pos], &s[pos..]),
        None => (s, ""),
    }
}

fn err_text(val: &Value) -> String {
    for k in ["reason", "error", "message", "raw"] {
        if let Some(s) = val.get(k).and_then(Value::as_str) {
            if !s.is_empty() {
                return term::sanitize_terminal_text(s);
            }
        }
    }
    term::sanitize_terminal_text(&val.to_string())
}

// ===========================================================================
// Step 62: Phase spinner, OSC title/progress, separate local/cloud thinking,
// GGUF shard scanner + picker, plan warnings, and extended core commands.
// ===========================================================================

static PLAN_BLOCKS_TURN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SESS_OUT_TOK: AtomicU64 = AtomicU64::new(0);
static SESS_PROMPT_TOK: AtomicU64 = AtomicU64::new(0);
static SESS_CACHE_TOK: AtomicU64 = AtomicU64::new(0);

static SPINNER_ACTIVE: AtomicBool = AtomicBool::new(false);
static SPINNER_PAUSED: AtomicBool = AtomicBool::new(false);
static SPINNER_PLAN: AtomicBool = AtomicBool::new(false);
static SPINNER_COLOR: AtomicBool = AtomicBool::new(false);
static SPINNER_UNICODE: AtomicBool = AtomicBool::new(false);
static SPINNER_START_MS: AtomicU64 = AtomicU64::new(0);
static SPINNER_FRAME: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SPINNER_TASK_SPAWNED: AtomicBool = AtomicBool::new(false);

fn spinner_label_slot() -> &'static std::sync::Mutex<String> {
    static SLOT: std::sync::OnceLock<std::sync::Mutex<String>> = std::sync::OnceLock::new();
    SLOT.get_or_init(|| std::sync::Mutex::new(String::new()))
}

fn last_thinking_slot() -> &'static std::sync::Mutex<String> {
    static SLOT: std::sync::OnceLock<std::sync::Mutex<String>> = std::sync::OnceLock::new();
    SLOT.get_or_init(|| std::sync::Mutex::new(String::new()))
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn ensure_spinner_task() {
    if SPINNER_TASK_SPAWNED.swap(true, Ordering::SeqCst) {
        return;
    }
    tokio::spawn(async move {
        let normal_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let plan_frames = ["◇", "◈", "◆", "◈"];
        let ascii_frames = ["|", "/", "-", "\\"];
        loop {
            tokio::time::sleep(Duration::from_millis(90)).await;
            if !SPINNER_ACTIVE.load(Ordering::SeqCst) || SPINNER_PAUSED.load(Ordering::SeqCst) {
                continue;
            }
            if !SPINNER_COLOR.load(Ordering::Relaxed) || !io::stdout().is_terminal() {
                continue;
            }
            let Ok(label_guard) = spinner_label_slot().lock() else {
                continue;
            };
            if !SPINNER_ACTIVE.load(Ordering::SeqCst) || SPINNER_PAUSED.load(Ordering::SeqCst) {
                continue;
            }
            let idx = SPINNER_FRAME.fetch_add(1, Ordering::Relaxed);
            let frame = if !SPINNER_UNICODE.load(Ordering::Relaxed) {
                ascii_frames[idx % ascii_frames.len()]
            } else if SPINNER_PLAN.load(Ordering::Relaxed) {
                plan_frames[idx % plan_frames.len()]
            } else {
                normal_frames[idx % normal_frames.len()]
            };
            let elapsed_s = now_epoch_ms().saturating_sub(SPINNER_START_MS.load(Ordering::Relaxed)) as f64 / 1000.0;
            let theme = Theme::detect();
            let role = if SPINNER_PLAN.load(Ordering::Relaxed) { Role::Plan } else { Role::Steel };
            let text = format!("{frame} {} {elapsed_s:.1}s", label_guard.as_str());
            let clean_text = term::sanitize_terminal_text(&text);
            print!("\r\x1b[2K{}", theme.paint(role, &clean_text));
            let _ = io::stdout().flush();
        }
    });
}

fn spinner_start(theme: Theme, label: &str, plan_mode: bool) {
    let can_draw = theme.depth != ColorDepth::None && io::stdout().is_terminal();
    SPINNER_COLOR.store(can_draw, Ordering::Relaxed);
    SPINNER_UNICODE.store(theme.unicode(), Ordering::Relaxed);
    SPINNER_PLAN.store(plan_mode, Ordering::Relaxed);
    SPINNER_START_MS.store(now_epoch_ms(), Ordering::Relaxed);
    SPINNER_PAUSED.store(false, Ordering::SeqCst);
    if let Ok(mut slot) = spinner_label_slot().lock() {
        slot.clear();
        slot.push_str(label);
    }
    SPINNER_ACTIVE.store(true, Ordering::SeqCst);
    if can_draw {
        ensure_spinner_task();
    }
}

fn spinner_set_label(label: &str) {
    if let Ok(mut slot) = spinner_label_slot().lock() {
        slot.clear();
        slot.push_str(label);
    }
}

fn spinner_stop(theme: Theme) {
    let was_active = SPINNER_ACTIVE.swap(false, Ordering::SeqCst);
    if let Ok(_guard) = spinner_label_slot().lock() {
        if was_active && theme.depth != ColorDepth::None && io::stdout().is_terminal() {
            print!("\r\x1b[2K");
            let _ = io::stdout().flush();
        }
    }
}

struct SpinnerPauseGuard {
    theme: Theme,
    was_paused: bool,
}

impl SpinnerPauseGuard {
    fn enter(theme: Theme, tool_name: &str) -> Self {
        let was_paused = SPINNER_PAUSED.swap(true, Ordering::SeqCst);
        if let Ok(_guard) = spinner_label_slot().lock() {
            if theme.depth != ColorDepth::None && io::stdout().is_terminal() {
                print!("\r\x1b[2K");
                let _ = io::stdout().flush();
                theme.set_progress(4, 0);
                theme.set_title(&format!("[CONFIRM] {tool_name} · UnStrata"));
            }
        }
        Self { theme, was_paused }
    }
}

impl Drop for SpinnerPauseGuard {
    fn drop(&mut self) {
        SPINNER_PAUSED.store(self.was_paused, Ordering::SeqCst);
        if self.theme.depth != ColorDepth::None && io::stdout().is_terminal() {
            self.theme.set_progress(3, 0);
        }
    }
}

struct TurnUiGuard {
    theme: Theme,
    plan_mode: bool,
}

impl TurnUiGuard {
    fn enter(theme: Theme, plan_mode: bool) -> Self {
        Self { theme, plan_mode }
    }
}

impl Drop for TurnUiGuard {
    fn drop(&mut self) {
        spinner_stop(self.theme);
        if io::stdout().is_terminal() {
            self.theme.set_progress(0, 0);
            update_idle_title(self.theme, if self.plan_mode { "plan" } else { "manual" });
        }
    }
}

fn set_phase_title(theme: Theme, label: &str, plan_mode: bool) {
    if !io::stdout().is_terminal() {
        return;
    }
    let prefix = if plan_mode { "[PLAN] " } else { "" };
    theme.set_title(&format!("{prefix}{label} · UnStrata"));
}

fn update_idle_title(theme: Theme, mode: &str) {
    if !io::stdout().is_terminal() {
        return;
    }
    let prefix = if mode == "plan" { "[PLAN] " } else { "" };
    theme.set_title(&format!("{prefix}Ready · UnStrata"));
}

fn tool_phase_label(name: &str, target: &str) -> String {
    let short = truncate_chars(target, 32);
    let n = name.to_ascii_lowercase();
    if n.contains("read_note") || n.contains("list_notes") || n.contains("search_notes") || n == "vault_read" {
        format!("Reading note {short}…")
    } else if n.contains("write_note") || n.contains("delete_note") || n == "vault_write" {
        format!("Saving note {short}…")
    } else if n.contains("skill") {
        format!("Skill {short}…")
    } else if n.contains("read") || n.contains("open") || n.contains("list_dir") || n.contains("stat") {
        format!("Reading {short}…")
    } else if n.contains("edit") || n.contains("patch") || n.contains("replace") || n.contains("undo") {
        format!("Editing {short}…")
    } else if n.contains("write") || n.contains("create") {
        format!("Writing {short}…")
    } else if n.contains("search") || n.contains("grep") || n.contains("find") || n.contains("fetch") || n.contains("web") {
        format!("Searching {short}…")
    } else if n.contains("exec") || n.contains("shell") || n.contains("cmd") || n.contains("bash") || n.contains("powershell") || n.contains("command") {
        format!("Running {short}…")
    } else {
        format!("Tool {name}…")
    }
}

fn print_plan_banner(theme: Theme) {
    let lines = vec![
        String::from("Read-only mode active: file edits, writes, shell commands,"),
        String::from("note mutations, and skill installs are blocked."),
        String::from("Switch back anytime with /manual or /auto."),
    ];
    print!("{}", theme.warn_box("Plan Mode (Read-Only)", &lines));
}

fn record_plan_block(theme: Theme, tool_name: &str, reason: &str) {
    PLAN_BLOCKS_TURN.fetch_add(1, Ordering::Relaxed);
    spinner_stop(theme);
    let lines = vec![
        format!("Tool:   {tool_name}"),
        format!("Reason: {reason}"),
        String::from("Hint:   use /manual or /auto to allow changes"),
    ];
    print!("{}", theme.warn_box("Blocked in PLAN mode", &lines));
    let _ = io::stdout().flush();
}

fn default_remote_prefs_path() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local).join("UnStrata").join("cli_prefs.json");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".config").join("unstrata").join("cli_prefs.json");
    }
    std::env::temp_dir().join("unstrata_cli_prefs.json")
}

fn load_cli_prefs(path: &Path) -> CliPrefs {
    let mut p = CliPrefs::default();
    let Ok(raw) = std::fs::read_to_string(path) else {
        return p;
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return p;
    };
    if let Some(s) = v["thinking_local"].as_str() {
        if let Ok(n) = normalize_thinking_arg(s) {
            p.thinking_local = n;
        }
    }
    if let Some(s) = v["thinking_cloud"].as_str() {
        if let Ok(n) = normalize_thinking_arg(s) {
            p.thinking_cloud = n;
        }
    }
    if let Some(s) = v["think_view"].as_str() {
        if matches!(s, "full" | "line" | "off") {
            p.think_view = s.to_string();
        }
    }
    if let Some(arr) = v["models_dirs"].as_array() {
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.trim().is_empty() {
                    p.models_dirs.push(s.trim().to_string());
                }
            }
        }
    }
    if let Some(s) = v["last_model"].as_str() {
        if !s.trim().is_empty() {
            p.last_model = Some(s.to_string());
        }
    }
    p
}

fn save_cli_prefs(path: &Path, prefs: &CliPrefs) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let obj = json!({
        "thinking_local": prefs.thinking_local,
        "thinking_cloud": prefs.thinking_cloud,
        "think_view": prefs.think_view,
        "models_dirs": prefs.models_dirs,
        "last_model": prefs.last_model,
    });
    if let Ok(text) = serde_json::to_string_pretty(&obj) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, &text).is_ok() {
            if std::fs::rename(&tmp, path).is_err() {
                let _ = std::fs::remove_file(path);
                if std::fs::rename(&tmp, path).is_err() {
                    let _ = std::fs::remove_file(&tmp);
                    let _ = std::fs::write(path, text);
                }
            }
        }
    }
}

fn apply_thinking_to_payload(payload: &mut Value, level: &str) {
    match level {
        "off" => {
            payload["thinking"] = json!("off");
            payload["thinkingBudget"] = json!(0);
        }
        "low" | "medium" | "high" | "max" | "auto" => {
            payload["thinking"] = json!(level);
        }
        _ => {}
    }
}

async fn sync_thinking_for_active_backend(ctx: &mut SessionCtx, push_to_server: bool) {
    let chosen = if ctx.backend == "external" {
        ctx.prefs.thinking_cloud.clone()
    } else {
        ctx.prefs.thinking_local.clone()
    };
    ctx.thinking = chosen.clone();
    if push_to_server && chosen != "default" {
        let _ = ctx
            .http_post("/api/run/settings/save", &json!({ "thinking": chosen }))
            .await;
    }
}

async fn set_thinking_level(ctx: &mut SessionCtx, target_backend: Option<&str>, raw_val: &str, print_ack: bool) {
    if refuse_if_live_plan_mode(ctx, "thinking settings").await {
        return;
    }
    let t = ctx.theme;
    let norm = match normalize_thinking_arg(raw_val) {
        Ok(v) => v,
        Err(err) => {
            println!("{}", t.paint(Role::Err, &err));
            return;
        }
    };
    let target = target_backend.unwrap_or(ctx.backend.as_str());
    let is_cloud = target == "external" || target == "cloud";
    if is_cloud {
        ctx.prefs.thinking_cloud = norm.clone();
    } else {
        ctx.prefs.thinking_local = norm.clone();
    }
    save_cli_prefs(&ctx.prefs_path, &ctx.prefs);

    let active_is_cloud = ctx.backend == "external";
    if is_cloud == active_is_cloud {
        ctx.thinking = norm.clone();
        if norm != "default" {
            if let Err(err) = ctx
                .http_post("/api/run/settings/save", &json!({ "thinking": norm }))
                .await
                .map(|_| ())
            {
                if print_ack {
                    println!("{}", t.paint(Role::Steel, &format!("saved locally (host sync warning: {err})")));
                }
            }
        }
    }
    if print_ack {
        let scope = if is_cloud { "cloud" } else { "local" };
        let mut msg = format!("thinking[{scope}] = {norm}");
        if norm == "max" {
            msg.push_str(" (host maps max -> high, then clamps to model template)");
        } else if norm == "default" {
            msg.push_str(" (CLI omits thinking key; provider/model default applies)");
        } else if norm == "off" {
            msg.push_str(" (sends thinking=off, thinkingBudget=0 -> reasoning_effort=none)");
        }
        println!("{}", t.paint(Role::Ok, &msg));
    }
}

async fn set_mode(ctx: &mut SessionCtx, raw_mode: &str, print_ack: bool) -> bool {
    let t = ctx.theme;
    let mode = match parse_mode_flag(raw_mode) {
        Ok(m) => m,
        Err(err) => {
            println!("{}", t.paint(Role::Err, &err));
            return false;
        }
    };
    match ctx.http_post("/api/run/settings/save", &json!({ "mode": mode })).await {
        Ok((st, out)) if st.is_success() => {
            let saved = extract_run_settings_mode(&out).unwrap_or(mode);
            ctx.mode = saved;
            update_idle_title(t, &ctx.mode);
            if print_ack {
                if is_plan_mode_str(&ctx.mode) {
                    print_plan_banner(t);
                } else {
                    println!("{}", t.paint(Role::Ok, &format!("mode = {}", ctx.mode)));
                }
            }
            true
        }
        Ok((st, out)) => {
            println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&out))));
            false
        }
        Err(err) => {
            println!("{}", t.paint(Role::Err, &term::sanitize_terminal_text(&err)));
            false
        }
    }
}

async fn switch_backend_external(
    ctx: &mut SessionCtx,
    endpoint: &str,
    model_id: Option<&str>,
    api_key: Option<&str>,
    strict_openai: Option<bool>,
) {
    let t = ctx.theme;
    let mut obj = json!({
        "backend": "external",
        "externalEndpoint": endpoint,
    });
    if let Some(m) = model_id.filter(|s| !s.trim().is_empty()) {
        obj["modelId"] = json!(m.trim());
    }
    if let Some(k) = api_key.filter(|s| !s.trim().is_empty()) {
        obj["apiKey"] = json!(k.trim());
    }
    if let Some(s) = strict_openai {
        obj["strictOpenAi"] = json!(s);
    }
    match ctx.http_post("/api/engine/backend", &obj).await {
        Ok((st, val)) if st.is_success() => {
            ctx.sync_state().await;
            sync_thinking_for_active_backend(ctx, true).await;
            CTX_WINDOW_LIMIT.store(0, Ordering::Relaxed);
            if let Some(m) = model_id.filter(|s| !s.trim().is_empty()) {
                ctx.model = Some(m.trim().to_string());
            }
            let active = val.get("activeBase").and_then(Value::as_str).unwrap_or(endpoint);
            println!(
                "{}",
                t.paint(
                    Role::Ok,
                    &format!("cloud backend ready ({active}) · thinking = {}", ctx.thinking)
                )
            );
        }
        Ok((st, val)) => eprintln!("{}", t.paint(Role::Err, &format!("cloud switch HTTP {st}: {}", err_text(&val)))),
        Err(err) => eprintln!("{}", t.paint(Role::Err, &format!("cloud switch failed: {err}"))),
    }
}

fn percent_encode_path_seg(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

async fn handle_think_cmd(ctx: &mut SessionCtx, rest: &str) {
    let t = ctx.theme;
    let rest = rest.trim();
    if rest.is_empty() || rest == "status" {
        let mut rows = vec![
            format!("Active backend:   {}", t.bold(Role::Accent, &ctx.backend)),
            format!("Active thinking:  {}", t.bold(Role::Plan, &ctx.thinking)),
            format!("Local saved:      {}", ctx.prefs.thinking_local),
            format!("Cloud saved:      {}", ctx.prefs.thinking_cloud),
            format!("Display view:     {}  (full | line | off)", ctx.prefs.think_view),
        ];
        if ctx.backend != "external" {
            if let Some(m) = ctx.model.as_deref() {
                let path = format!("/api/models/thinking/{}", percent_encode_path_seg(m));
                if let Ok((st, val)) = ctx.http_get(&path).await {
                    if st.is_success() {
                        rows.extend(format_thinking_probe(&val));
                    }
                }
            }
        }
        print!("{}", t.box_card("Thinking Config", &rows));
        return;
    }
    let (sub, arg) = split_first_word(rest);
    let arg = arg.trim();
    match sub {
        "help" | "-h" | "--help" => {
            println!("  /think [status]                 Show active thinking settings");
            println!("  /think <off|low|med|high|max|auto|default>");
            println!("  /think local|cloud <level>      Save separately per backend");
            println!("  /think view <full|line|off>     Reasoning display mode");
            println!("  /think show                     Print last captured thought");
        }
        "local" | "embedded" => {
            if arg.is_empty() {
                println!("thinking[local] = {}", ctx.prefs.thinking_local);
            } else {
                set_thinking_level(ctx, Some("embedded"), arg, true).await;
            }
        }
        "cloud" | "external" => {
            if arg.is_empty() {
                println!("thinking[cloud] = {}", ctx.prefs.thinking_cloud);
            } else {
                set_thinking_level(ctx, Some("external"), arg, true).await;
            }
        }
        "view" => match arg.to_ascii_lowercase().as_str() {
            "full" | "line" | "off" => {
                ctx.prefs.think_view = arg.to_ascii_lowercase();
                save_cli_prefs(&ctx.prefs_path, &ctx.prefs);
                println!("{}", t.paint(Role::Ok, &format!("think view = {}", ctx.prefs.think_view)));
            }
            _ => println!("{}", t.paint(Role::Err, "usage: /think view <full|line|off>")),
        },
        "show" => {
            let text = last_thinking_slot()
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            if text.is_empty() {
                println!("{}", t.paint(Role::Steel, "no thinking captured from the latest turn"));
            } else {
                print!("{}", t.think_header());
                for line in text.lines() {
                    println!("{}{}", t.think_prefix(), t.think(line));
                }
            }
        }
        other => {
            set_thinking_level(ctx, None, other, true).await;
        }
    }
}

fn parse_shard_filename(file_name: &str) -> Option<(String, usize, usize)> {
    let lower = file_name.to_ascii_lowercase();
    let base = lower.strip_suffix(".gguf")?;
    let orig_base = &file_name[..file_name.len() - 5];
    let of_pos = base.rfind("-of-")?;
    let total_str = &base[of_pos + 4..];
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total: usize = total_str.parse().ok()?;
    let left = &base[..of_pos];
    let dash_pos = left.rfind('-')?;
    let idx_str = &left[dash_pos + 1..];
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = idx_str.parse().ok()?;
    if total < 2 || idx < 1 || idx > total || dash_pos == 0 {
        return None;
    }
    Some((orig_base[..dash_pos].to_string(), idx, total))
}

fn collect_existing_dir_strings(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() && Path::new(trimmed).is_dir() {
                out.push(trimmed.to_string());
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_existing_dir_strings(item, out);
            }
        }
        Value::Object(map) => {
            for k in ["path", "dir", "root", "folder", "roots", "paths", "dirs", "extra", "items"] {
                if let Some(sub) = map.get(k) {
                    collect_existing_dir_strings(sub, out);
                }
            }
        }
        _ => {}
    }
}

async fn collect_scan_roots(ctx: &SessionCtx) -> Vec<PathBuf> {
    let mut raw_dirs: Vec<String> = Vec::new();
    if let Some(state) = &ctx.embedded_state {
        raw_dirs.push(strip_verbatim(&state.exe_dir.join("models")));
        raw_dirs.push(strip_verbatim(&state.data_dir.join("models")));
    }
    if let Ok((st, val)) = ctx.http_get("/api/models/paths").await {
        if st.is_success() {
            collect_existing_dir_strings(&val, &mut raw_dirs);
        }
    }
    for d in &ctx.prefs.models_dirs {
        raw_dirs.push(d.clone());
    }
    for d in &ctx.models_dirs {
        raw_dirs.push(strip_verbatim(d));
    }

    let mut seen: Vec<String> = Vec::new();
    let mut roots: Vec<PathBuf> = Vec::new();
    for s in raw_dirs {
        let p = PathBuf::from(&s);
        if !p.is_dir() {
            continue;
        }
        let key = s.trim_end_matches(['\\', '/']).to_ascii_lowercase();
        if !seen.contains(&key) {
            seen.push(key);
            roots.push(p);
        }
    }
    roots
}

fn walk_gguf_dir(dir: &Path, depth: usize, files: &mut Vec<(PathBuf, u64)>, mmproj_dirs: &mut Vec<String>) {
    if depth > 3 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            let nl = name.to_ascii_lowercase();
            if nl == "target" || nl == "node_modules" || nl == ".git" {
                continue;
            }
            walk_gguf_dir(&path, depth + 1, files, mmproj_dirs);
        } else if meta.is_file() {
            let lower = name.to_ascii_lowercase();
            if !lower.ends_with(".gguf") {
                continue;
            }
            if lower.contains("mmproj") {
                if let Some(parent) = path.parent() {
                    let key = strip_verbatim(parent).to_ascii_lowercase();
                    if !mmproj_dirs.contains(&key) {
                        mmproj_dirs.push(key);
                    }
                }
                continue;
            }
            files.push((path, meta.len()));
        }
    }
}

async fn refresh_scanned_models(ctx: &mut SessionCtx) -> Vec<PathBuf> {
    let roots = collect_scan_roots(ctx).await;
    let mut files: Vec<(PathBuf, u64)> = Vec::new();
    let mut mmproj_dirs: Vec<String> = Vec::new();
    let mut seen_files: Vec<String> = Vec::new();

    for root in &roots {
        let mut local_files = Vec::new();
        walk_gguf_dir(root, 0, &mut local_files, &mut mmproj_dirs);
        for (p, sz) in local_files {
            let key = strip_verbatim(&p).to_ascii_lowercase();
            if !seen_files.contains(&key) {
                seen_files.push(key);
                files.push((p, sz));
            }
        }
    }

    let mut groups: BTreeMap<String, (String, PathBuf, usize, u64, usize, usize, String)> = BTreeMap::new();
    for (path, size) in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let parent = path.parent().map(strip_verbatim).unwrap_or_default();
        let parent_key = parent.to_ascii_lowercase();
        if let Some((stem, idx, total)) = parse_shard_filename(&fname) {
            let gkey = format!("{parent_key}|{}|{total}", stem.to_ascii_lowercase());
            let entry = groups.entry(gkey).or_insert_with(|| {
                (stem.clone(), path.clone(), idx, 0, 0, total, parent.clone())
            });
            entry.4 += 1;
            entry.3 += size;
            if idx < entry.2 {
                entry.2 = idx;
                entry.1 = path;
            }
        } else {
            let stem = fname.strip_suffix(".gguf").or_else(|| fname.strip_suffix(".GGUF")).unwrap_or(&fname).to_string();
            let gkey = format!("{parent_key}|solo|{}", fname.to_ascii_lowercase());
            groups.insert(gkey, (stem, path, 1, size, 1, 1, parent));
        }
    }

    let mut models: Vec<ScannedModel> = groups
        .into_values()
        .map(|(display_name, launch_path, _min_idx, total_bytes, shards_found, shards_total, folder)| {
            let has_mmproj = mmproj_dirs.contains(&folder.to_ascii_lowercase());
            ScannedModel {
                display_name,
                launch_path: strip_verbatim(&launch_path),
                folder,
                total_bytes,
                shards_found,
                shards_total,
                has_mmproj,
            }
        })
        .collect();
    models.sort_by(|a, b| a.display_name.to_ascii_lowercase().cmp(&b.display_name.to_ascii_lowercase()));
    ctx.scanned_models = models;
    roots
}

fn fmt_gib(bytes: u64) -> String {
    let gib = (bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    if gib >= 1.0 {
        format!("{gib:.2} GB")
    } else {
        let mib = (bytes as f64) / (1024.0 * 1024.0);
        format!("{mib:.0} MB")
    }
}

fn short_model_label(raw: &str) -> String {
    let p = Path::new(raw);
    p.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(raw)
        .to_string()
}

fn resolve_model_selector(ctx: &SessionCtx, selector: &str) -> Option<String> {
    let sel = selector.trim().trim_matches('"');
    if sel.is_empty() {
        return None;
    }
    let p = Path::new(sel);
    if p.is_file() {
        return Some(strip_verbatim(p));
    }
    if let Ok(idx) = sel.parse::<usize>() {
        if idx >= 1 && idx <= ctx.scanned_models.len() {
            return Some(ctx.scanned_models[idx - 1].launch_path.clone());
        }
    }
    let low = sel.to_ascii_lowercase();
    if let Some(exact) = ctx
        .scanned_models
        .iter()
        .find(|m| m.display_name.to_ascii_lowercase() == low || m.launch_path.to_ascii_lowercase() == low)
    {
        return Some(exact.launch_path.clone());
    }
    let matches: Vec<&ScannedModel> = ctx
        .scanned_models
        .iter()
        .filter(|m| m.display_name.to_ascii_lowercase().contains(&low) || m.launch_path.to_ascii_lowercase().contains(&low))
        .collect();
    if matches.len() == 1 {
        return Some(matches[0].launch_path.clone());
    }
    None
}

fn print_models_table(ctx: &SessionCtx, roots: &[PathBuf]) {
    let t = ctx.theme;
    let mut rows: Vec<String> = Vec::new();
    if ctx.scanned_models.is_empty() {
        rows.push(String::from("No .gguf models found in scanned roots."));
    } else {
        let cur_low = ctx.model.as_deref().map(|s| s.to_ascii_lowercase());
        for (i, m) in ctx.scanned_models.iter().enumerate() {
            let mark = if cur_low.as_deref() == Some(m.launch_path.to_ascii_lowercase().as_str()) {
                t.bold(Role::Accent, "*")
            } else {
                String::from(" ")
            };
            let shard_tag = if m.shards_total > 1 {
                if m.shards_found < m.shards_total {
                    format!(" [INCOMPLETE {}/{}]", m.shards_found, m.shards_total)
                } else {
                    format!(" ({} shards)", m.shards_total)
                }
            } else {
                String::new()
            };
            let vis_tag = if m.has_mmproj { " +mmproj" } else { "" };
            let dir_tag = if roots.len() > 1 {
                let leaf = Path::new(&m.folder)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&m.folder);
                format!(" [{}]", truncate_chars(leaf, 18))
            } else {
                String::new()
            };
            let name = truncate_chars(&m.display_name, 30);
            rows.push(format!(
                "{mark} {:>2}. {:<30} {:>8}{shard_tag}{vis_tag}{dir_tag}",
                i + 1,
                name,
                fmt_gib(m.total_bytes),
            ));
        }
    }
    if !roots.is_empty() {
        rows.push(String::new());
        rows.push(t.paint(Role::Steel, "Scanned folders:"));
        for r in roots {
            rows.push(t.paint(Role::Steel, &format!("  {}", strip_verbatim(r))));
        }
    }
    print!("{}", t.box_card("Local GGUF Models", &rows));
}

async fn pick_model_interactive(ctx: &mut SessionCtx) {
    if refuse_if_live_plan_mode(ctx, "model selection").await {
        return;
    }
    let t = ctx.theme;
    loop {
        let roots = refresh_scanned_models(ctx).await;
        print_models_table(ctx, &roots);
        print!(
            "{}",
            t.paint(
                Role::Steel,
                "Pick # / name / .gguf path / folder to add (r=rescan, Enter=keep): "
            )
        );
        let _ = io::stdout().flush();
        let mut line = String::new();
        if io::stdin().lock().read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let ans = line.trim().trim_matches('"');
        if ans.is_empty() || ans.eq_ignore_ascii_case("q") || ans.eq_ignore_ascii_case("skip") {
            return;
        }
        if ans.eq_ignore_ascii_case("r") {
            continue;
        }
        let p = Path::new(ans);
        if p.is_dir() {
            let dir_str = strip_verbatim(p);
            let _ = ctx
                .http_post("/api/models/paths", &json!({ "action": "add", "path": dir_str }))
                .await;
            if !ctx.models_dirs.iter().any(|d| strip_verbatim(d).eq_ignore_ascii_case(&dir_str)) {
                ctx.models_dirs.push(p.to_path_buf());
            }
            if !ctx.prefs.models_dirs.iter().any(|d| d.eq_ignore_ascii_case(&dir_str)) {
                ctx.prefs.models_dirs.push(dir_str.clone());
                save_cli_prefs(&ctx.prefs_path, &ctx.prefs);
            }
            println!("{}", t.paint(Role::Ok, &format!("added scan folder: {dir_str}")));
            continue;
        }
        if let Some(chosen) = resolve_model_selector(ctx, ans) {
            ctx.model = Some(chosen.clone());
            ctx.prefs.last_model = Some(chosen.clone());
            save_cli_prefs(&ctx.prefs_path, &ctx.prefs);
            println!(
                "{}",
                t.paint(Role::Ok, &format!("selected model: {}", short_model_label(&chosen)))
            );
            return;
        }
        println!("{}", t.paint(Role::Err, &format!("no unique model match for '{ans}'")));
    }
}

async fn start_engine_with_progress(ctx: &mut SessionCtx, model_opt: Option<String>) {
    let t = ctx.theme;
    let body = match model_opt.as_deref() {
        Some(m) if !m.trim().is_empty() => json!({ "model": m.trim() }),
        _ => json!({}),
    };
    let label = model_opt
        .as_deref()
        .map(|m| format!("Starting {}…", short_model_label(m)))
        .unwrap_or_else(|| String::from("Starting engine…"));
    let start_at = Instant::now();
    set_phase_title(t, &label, is_plan_mode_str(&ctx.mode));
    if io::stdout().is_terminal() {
        t.set_progress(3, 0);
    }
    spinner_start(t, &label, is_plan_mode_str(&ctx.mode));

    let start_res = ctx.http_post("/api/engine/start", &body).await;
    let (st, val) = match start_res {
        Ok(r) => r,
        Err(err) => {
            spinner_stop(t);
            t.set_progress(2, 100);
            println!("{}", t.paint(Role::Err, &format!("engine start failed: {err}")));
            t.set_progress(0, 0);
            update_idle_title(t, &ctx.mode);
            return;
        }
    };
    if !st.is_success() {
        spinner_stop(t);
        t.set_progress(2, 100);
        println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val))));
        t.set_progress(0, 0);
        update_idle_title(t, &ctx.mode);
        return;
    }

    loop {
        if start_at.elapsed() > Duration::from_secs(180) {
            spinner_stop(t);
            println!("{}", t.paint(Role::Plan, "engine still loading (check /engine logs)"));
            break;
        }
        let Ok((lst, lval)) = ctx.http_get("/api/engine/logs?lines=4").await else {
            tokio::time::sleep(Duration::from_millis(350)).await;
            continue;
        };
        if !lst.is_success() {
            break;
        }
        update_ctx_window_from_logs(&lval);
        let phase = lval.get("engineStatus").and_then(Value::as_str).unwrap_or("");
        let pct = lval
            .get("loadingPercent")
            .or_else(|| lval.get("percent"))
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().filter(|f| f.is_finite()).map(|f| f.max(0.0).round() as u64)))
            .unwrap_or(0)
            .min(100) as u8;
        if phase == "Running" {
            spinner_stop(t);
            ctx.sync_state().await;
            t.set_progress(0, 0);
            let secs = start_at.elapsed().as_secs_f64();
            println!("{}", t.paint(Role::Ok, &format!("engine Running ({secs:.1}s)")));
            update_idle_title(t, &ctx.mode);
            return;
        }
        if phase == "Stopped" || phase == "Error" || phase == "Failed" {
            spinner_stop(t);
            t.set_progress(0, 0);
            println!("{}", t.paint(Role::Err, &format!("engine ended in phase: {phase}")));
            if let Some(lines) = lval.get("lines").and_then(Value::as_array) {
                for l in lines {
                    if let Some(s) = l.as_str() {
                        println!("  {}", t.paint(Role::Steel, s));
                    }
                }
            }
            update_idle_title(t, &ctx.mode);
            return;
        }
        let tail = lval
            .get("lines")
            .and_then(Value::as_array)
            .and_then(|a| a.last())
            .and_then(Value::as_str)
            .map(|s| truncate_chars(s.trim(), 36))
            .unwrap_or_default();
        let lbl = if pct > 0 {
            format!("{phase} {pct}% · {tail}")
        } else if !tail.is_empty() {
            format!("{phase} · {tail}")
        } else {
            format!("{phase}…")
        };
        spinner_set_label(&lbl);
        if io::stdout().is_terminal() {
            if pct > 0 {
                t.set_progress(1, pct);
            } else {
                t.set_progress(3, 0);
            }
        }
        tokio::time::sleep(Duration::from_millis(280)).await;
    }
    t.set_progress(0, 0);
    update_idle_title(t, &ctx.mode);
}

fn compact_json(v: &Value, max_chars: usize) -> String {
    truncate_chars(&v.to_string(), max_chars)
}

fn format_kv_card(theme: Theme, title: &str, val: &Value) {
    let mut rows: Vec<String> = Vec::new();
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            if rows.len() >= 28 {
                rows.push(String::from("… (truncated)"));
                break;
            }
            let txt = match v {
                Value::String(s) => truncate_chars(s, 48),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                Value::Null => String::from("null"),
                other => compact_json(other, 48),
            };
            rows.push(format!("{:<20} {txt}", truncate_chars(k, 20)));
        }
    } else {
        rows.push(compact_json(val, 68));
    }
    print!("{}", theme.box_card(title, &rows));
}

async fn try_handle_ext_command(ctx: &mut SessionCtx, input: &str) -> bool {
    let (command, _, _) = cli_parts(input);
    if matches!(command.as_str(), "/models" | "/model" | "/sys" | "/engine" | "/undo" | "/think") {
        if let Some(action) = plan_mode_live_command_action(input) {
            if refuse_if_live_plan_mode(ctx, action).await {
                return true;
            }
        } else if let Some(action) = plan_mode_command_action(input) {
            if refuse_if_plan_mode(ctx, action) {
                return true;
            }
        }
    }
    let t = ctx.theme;
    let (cmd, rest) = split_first_word(input);
    let rest = rest.trim();
    match cmd {
        "/plan" => {
            set_mode(ctx, "plan", true).await;
            true
        }
        "/manual" => {
            set_mode(ctx, "manual", true).await;
            true
        }
        "/auto" => {
            set_mode(ctx, "auto", true).await;
            true
        }
        "/think" => {
            handle_think_cmd(ctx, rest).await;
            true
        }
        "/models" => {
            let (sub, arg) = split_first_word(rest);
            let arg = arg.trim().trim_matches('"');
            match sub {
                "" | "list" | "scan" | "dirs" => {
                    let roots = refresh_scanned_models(ctx).await;
                    print_models_table(ctx, &roots);
                }
                "add" => {
                    if arg.is_empty() {
                        println!("{}", t.paint(Role::Err, "usage: /models add <folder>"));
                        return true;
                    }
                    let p = Path::new(arg);
                    if !p.is_dir() {
                        println!("{}", t.paint(Role::Err, &format!("directory not found: {arg}")));
                        return true;
                    }
                    let dir_str = strip_verbatim(p);
                    match ctx
                        .http_post("/api/models/paths", &json!({ "action": "add", "path": dir_str }))
                        .await
                    {
                        Ok((st, _)) if st.is_success() => {
                            if !ctx.prefs.models_dirs.iter().any(|d| d.eq_ignore_ascii_case(&dir_str)) {
                                ctx.prefs.models_dirs.push(dir_str.clone());
                                save_cli_prefs(&ctx.prefs_path, &ctx.prefs);
                            }
                            let roots = refresh_scanned_models(ctx).await;
                            println!("{}", t.paint(Role::Ok, &format!("added folder: {dir_str}")));
                            print_models_table(ctx, &roots);
                        }
                        Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                        Err(err) => println!("{}", t.paint(Role::Err, &err)),
                    }
                }
                "remove" | "rm" => {
                    if arg.is_empty() {
                        println!("{}", t.paint(Role::Err, "usage: /models remove <folder>"));
                        return true;
                    }
                    let _ = ctx
                        .http_post("/api/models/paths", &json!({ "action": "remove", "path": arg }))
                        .await;
                    ctx.prefs.models_dirs.retain(|d| !d.eq_ignore_ascii_case(arg));
                    ctx.models_dirs.retain(|d| !strip_verbatim(d).eq_ignore_ascii_case(arg));
                    save_cli_prefs(&ctx.prefs_path, &ctx.prefs);
                    println!("{}", t.paint(Role::Ok, &format!("removed folder: {arg}")));
                }
                other => {
                    if !ext2::handle_models_ext(ctx, other, arg).await {
                        println!("{}", t.paint(Role::Err, &format!("unknown /models subcommand: {other}")));
                    }
                }
            }
            true
        }
        "/model" => {
            if rest.is_empty() {
                pick_model_interactive(ctx).await;
            } else {
                refresh_scanned_models(ctx).await;
                if let Some(chosen) = resolve_model_selector(ctx, rest) {
                    ctx.model = Some(chosen.clone());
                    ctx.prefs.last_model = Some(chosen.clone());
                    save_cli_prefs(&ctx.prefs_path, &ctx.prefs);
                    println!("{}", t.paint(Role::Ok, &format!("model = {}", short_model_label(&chosen))));
                } else if ctx.backend == "external" {
                    ctx.model = Some(rest.to_string());
                    println!("{}", t.paint(Role::Ok, &format!("remote model = {rest}")));
                } else {
                    println!("{}", t.paint(Role::Err, &format!("model not found: '{rest}' (try /models or /model)")));
                }
            }
            true
        }
        "/sys" => {
            if !rest.trim().is_empty() {
                ext2::handle_sys_ext(ctx, rest).await;
                return true;
            }
            match ctx.http_get("/api/hardware").await {
                Ok((st, val)) if st.is_success() => format_kv_card(t, "Hardware", &val),
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
            true
        }
        "/usage" => {
            let period = match rest.to_ascii_lowercase().as_str() {
                "" | "all" => "all",
                "day" => "day",
                "week" => "week",
                "month" => "month",
                "year" => "year",
                other => {
                    println!("{}", t.paint(Role::Err, &format!("invalid period '{other}': day|week|month|year|all")));
                    return true;
                }
            };
            let s_out = SESS_OUT_TOK.load(Ordering::Relaxed);
            let s_in = SESS_PROMPT_TOK.load(Ordering::Relaxed);
            let s_cache = SESS_CACHE_TOK.load(Ordering::Relaxed);
            let ctx_lim = CTX_WINDOW_LIMIT.load(Ordering::Relaxed);
            let ctx_tag = if ctx_lim > 0 {
                format!(" · ctx limit={}", fmt_k(ctx_lim))
            } else {
                String::new()
            };
            println!(
                "{}",
                t.paint(
                    Role::Plan,
                    &format!("CLI session: out={s_out} tok · prompt={s_in} tok · cache={s_cache} tok{ctx_tag}")
                )
            );
            match ctx.http_get(&format!("/api/usage?period={period}")).await {
                Ok((st, val)) if st.is_success() => format_kv_card(t, &format!("Usage ({period})"), &val),
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
            true
        }
        "/rewind" => {
            let n: usize = if rest.is_empty() {
                1
            } else {
                match rest.parse::<usize>() {
                    Ok(v) if v >= 1 => v,
                    _ => {
                        println!("{}", t.paint(Role::Err, "usage: /rewind [n]"));
                        return true;
                    }
                }
            };
            let mut dropped_turns = 0usize;
            while dropped_turns < n {
                if let Some(pos) = ctx.messages.iter().rposition(|m| m["role"].as_str() == Some("user")) {
                    ctx.messages.truncate(pos);
                    dropped_turns += 1;
                } else {
                    break;
                }
            }
            println!(
                "{}",
                t.paint(
                    Role::Ok,
                    &format!("rewound {dropped_turns} user turn(s); {} message(s) remain", ctx.messages.len())
                )
            );
            true
        }
        "/undo" => {
            if is_plan_mode_str(&ctx.mode) {
                record_plan_block(t, "undo_edit", "plan mode is read-only; restoring files is blocked");
                return true;
            }
            match ctx.http_post("/api/tools/undo_edit", &json!({})).await {
                Ok((st, val)) if st.is_success() => format_kv_card(t, "Undo Edit", &val),
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
            true
        }
        "/engine" => {
            let (sub, arg) = split_first_word(rest);
            let arg = arg.trim();
            match sub {
                "" | "status" => {
                    refresh_ctx_window_limit(ctx).await;
                    match ctx.http_get("/api/engine").await {
                        Ok((st, val)) if st.is_success() => format_kv_card(t, "Engine Status", &val),
                        Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                        Err(err) => println!("{}", t.paint(Role::Err, &err)),
                    }
                    true
                }
                "logs" => {
                    let n: usize = arg.parse::<usize>().unwrap_or(24).clamp(1, 200);
                    match ctx.http_get(&format!("/api/engine/logs?lines={n}")).await {
                        Ok((st, val)) if st.is_success() => {
                            update_ctx_window_from_logs(&val);
                            let phase = val.get("engineStatus").and_then(Value::as_str).unwrap_or("?");
                            let pct = val
                                .get("loadingPercent")
                                .or_else(|| val.get("percent"))
                                .and_then(|v| v.as_u64().or_else(|| v.as_f64().filter(|f| f.is_finite()).map(|f| f.max(0.0).round() as u64)))
                                .unwrap_or(0);
                            println!("{}", t.bold(Role::Accent, &format!("Engine logs · phase={phase} · {pct}%")));
                            if let Some(lines) = val.get("lines").and_then(Value::as_array) {
                                for l in lines {
                                    if let Some(s) = l.as_str() {
                                        println!("  {}", t.paint(Role::Steel, s));
                                    }
                                }
                            }
                        }
                        Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                        Err(err) => println!("{}", t.paint(Role::Err, &err)),
                    }
                    true
                }
                "start" => {
                    let chosen = if arg.is_empty() {
                        ctx.model.clone()
                    } else {
                        refresh_scanned_models(ctx).await;
                        Some(resolve_model_selector(ctx, arg).unwrap_or_else(|| arg.to_string()))
                    };
                    start_engine_with_progress(ctx, chosen).await;
                    true
                }
                _ => false,
            }
        }
        _ => false,
    }
}
// ===========================================================================
// Step 63: Session tool allowlist, tool arg preview slot, reasoning fallback
// ===========================================================================

fn allowed_tools_session() -> &'static std::sync::Mutex<std::collections::HashSet<String>> {
    static SET: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = std::sync::OnceLock::new();
    SET.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

fn last_tool_args_slot() -> &'static std::sync::Mutex<String> {
    static SLOT: std::sync::OnceLock<std::sync::Mutex<String>> = std::sync::OnceLock::new();
    SLOT.get_or_init(|| std::sync::Mutex::new(String::new()))
}

fn is_reasoning_param_rejection(status_code: u16, body_text: &str) -> bool {
    if !matches!(status_code, 400 | 422) {
        return false;
    }
    let low = body_text.to_ascii_lowercase();
    low.contains("reasoning_effort")
        || low.contains("thinking_budget")
        || low.contains("enable_thinking")
        || ((low.contains("reasoning") || low.contains("thinking"))
            && (low.contains("unsupported")
                || low.contains("unrecognized")
                || low.contains("unknown")
                || low.contains("not support")
                || low.contains("invalid")))
}
// ===========================================================================
// Step 64: Context window tracking (from /api/engine/logs)
// ===========================================================================

static CTX_WINDOW_LIMIT: AtomicU64 = AtomicU64::new(0);

fn fmt_k(n: u64) -> String {
    if n >= 1024 && n % 1024 == 0 {
        format!("{}k", n / 1024)
    } else if n >= 1000 && n % 1000 == 0 {
        format!("{}k", n / 1000)
    } else if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

fn update_ctx_window_from_logs(val: &Value) {
    let lim = val
        .get("contextAskedTokens")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .or_else(|| {
            val.get("trainedContextTokens")
                .and_then(Value::as_u64)
                .filter(|&n| n > 0)
        });
    if let Some(n) = lim {
        CTX_WINDOW_LIMIT.store(n, Ordering::Relaxed);
    }
}

async fn refresh_ctx_window_limit(ctx: &SessionCtx) {
    if ctx.backend == "external" {
        CTX_WINDOW_LIMIT.store(0, Ordering::Relaxed);
        return;
    }
    if let Ok((st, val)) = ctx.http_get("/api/engine/logs?lines=1").await {
        if st.is_success() {
            update_ctx_window_from_logs(&val);
        }
    }
}
// ===========================================================================
// Step 65: Human-readable thinking probe summary (no raw JSON stretching)
// ===========================================================================

fn format_thinking_probe(val: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut parts: Vec<String> = Vec::new();
    if val.get("supported").and_then(Value::as_bool) == Some(false) {
        parts.push(String::from("unsupported"));
    }
    if let Some(arr) = val.get("effort_levels").and_then(Value::as_array) {
        let items: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
        if !items.is_empty() {
            parts.push(format!("effort {}", items.join("/")));
        }
    }
    if let Some(arr) = val.get("levels").and_then(Value::as_array) {
        let items: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
        if !items.is_empty() {
            let kind = val.get("kind").and_then(Value::as_str).unwrap_or("levels");
            parts.push(format!("{kind} {}", items.join("/")));
        }
    }
    if !parts.is_empty() {
        out.push(format!("Template:         {}", truncate_chars(&parts.join(" · "), 52)));
    }
    let mut flags: Vec<&str> = Vec::new();
    if val.get("moe").and_then(Value::as_bool) == Some(true) { flags.push("MoE"); }
    if val.get("mtp").and_then(Value::as_bool) == Some(true) { flags.push("MTP"); }
    if val.get("ple").and_then(Value::as_bool) == Some(true) { flags.push("PLE"); }
    if !flags.is_empty() {
        out.push(format!("Flags:            {}", flags.join(" · ")));
    }
    if out.is_empty() {
        out.push(format!("Template:         {}", compact_json(val, 52)));
    }
    out
}
// ===========================================================================
// Step 68: Forward run_settings sampling envelope + local crash diagnostics
// ===========================================================================

async fn fetch_run_sampling_envelope(ctx: &SessionCtx) -> serde_json::Map<String, Value> {
    let mut out = serde_json::Map::new();
    let Ok((st, val)) = ctx.http_get("/api/run/settings").await else {
        return out;
    };
    if !st.is_success() {
        return out;
    }
    for key in ["temperature", "topP", "minP", "repeatPenalty", "presencePenalty"] {
        if let Some(n) = val.get(key).and_then(Value::as_f64).filter(|f| f.is_finite()) {
            out.insert(String::from(key), json!(n));
        }
    }
    if let Some(k) = val.get("topK").and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_f64().filter(|f| f.is_finite() && *f >= 0.0).map(|f| f.round() as u64))
    }) {
        out.insert(String::from("topK"), json!(k));
    }
    if let Some(max_tok) = val
        .get("output")
        .or_else(|| val.get("maxTokens"))
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_f64().filter(|f| f.is_finite() && *f > 0.0).map(|f| f.round() as u64))
        })
        .filter(|&n| n > 0)
    {
        out.insert(String::from("maxTokens"), json!(max_tok));
    }
    out
}

fn apply_sampling_envelope(payload: &mut Value, sampling: &serde_json::Map<String, Value>) {
    let Some(obj) = payload.as_object_mut() else {
        return;
    };
    for (k, v) in sampling {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
}

async fn diagnose_local_engine_failure(ctx: &SessionCtx, status: Option<u16>) {
    if ctx.backend == "external" {
        return;
    }
    if let Some(code) = status {
        if !matches!(code, 500 | 502 | 503 | 504) {
            return;
        }
    }
    let Ok((st, val)) = ctx.http_get("/api/engine/logs?lines=8").await else {
        return;
    };
    if !st.is_success() {
        return;
    }
    let phase = val.get("engineStatus").and_then(Value::as_str).unwrap_or("unknown");
    let mut rows = vec![format!("phase: {phase}")];
    if let Some(lines) = val.get("lines").and_then(Value::as_array) {
        let non_empty: Vec<&str> = lines
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        for l in non_empty.iter().rev().take(5).rev() {
            rows.push(truncate_chars(l, 68));
        }
    }
    rows.push(String::from("Hint: run /engine logs 40 or /engine start"));
    print!("{}", ctx.theme.warn_box("Local Engine Diagnostics", &rows));
}
// ===========================================================================
// Step 76: /keys (masked secret input) and /web (search provider config)
// ===========================================================================

async fn handle_keys(ctx: &mut SessionCtx, rest: &str) {
    let t = ctx.theme;
    let trimmed = rest.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("show") {
        let mut rows: Vec<String> = Vec::new();
        match ctx.http_get("/api/engine/backend").await {
            Ok((st, val)) if st.is_success() => {
                let set = val["apiKeySet"].as_bool().unwrap_or(false);
                let src = val["apiKeySource"].as_str().unwrap_or("none");
                let ep = val["externalEndpoint"].as_str().unwrap_or("");
                let status = if set { format!("set ({src})") } else { String::from("not set") };
                let ep_note = if ep.is_empty() { String::new() } else { format!(" · {ep}") };
                rows.push(format!("{:<16} {status}{ep_note}", "cloud (LLM):"));
            }
            _ => rows.push(String::from("cloud (LLM):     (unavailable)")),
        }
        match ctx.http_get("/api/web/settings").await {
            Ok((st, val)) if st.is_success() => {
                let brave = val["hasBraveKey"].as_bool().unwrap_or(false);
                let tavily = val["hasTavilyKey"].as_bool().unwrap_or(false);
                let exa = val["hasExaKey"].as_bool().unwrap_or(false);
                let exa_env = std::env::var_os("EXA_API_KEY").is_some_and(|v| !v.is_empty());
                let exa_lbl = if exa {
                    if exa_env { "set (env/file)" } else { "set (file)" }
                } else {
                    "not set"
                };
                rows.push(format!("{:<16} {}", "web: brave:", if brave { "set (file)" } else { "not set" }));
                rows.push(format!("{:<16} {}", "web: tavily:", if tavily { "set (file)" } else { "not set" }));
                rows.push(format!("{:<16} {exa_lbl}", "web: exa:"));
            }
            _ => rows.push(String::from("web keys:        (unavailable)")),
        }
        let v1_env = std::env::var_os("UNSTRATA_V2_V1_API_KEY").is_some_and(|v| !v.is_empty());
        rows.push(format!(
            "{:<16} {}",
            "local /v1 env:",
            if v1_env { "set (UNSTRATA_V2_V1_API_KEY)" } else { "not set" }
        ));
        rows.push(String::from("Set (masked):    /keys set <cloud|brave|tavily|exa>"));
        rows.push(String::from("Clear stored:    /keys clear <cloud|brave|tavily|exa>"));
        print!("{}", t.box_card("API Keys", &rows));
        return;
    }

    let (sub, arg_rest) = split_first_word(trimmed);
    if matches!(sub, "help" | "-h" | "--help") {
        println!("  /keys                           Show status of all configured keys");
        println!("  /keys set <cloud|brave|tavily|exa>  Enter key via masked prompt (not saved in history)");
        println!("  /keys clear <cloud|brave|tavily|exa> Remove stored key from data folder");
        println!("  Env fallbacks: UNSTRATA_EXTERNAL_API_KEY, EXA_API_KEY, UNSTRATA_V2_V1_API_KEY");
        return;
    }

    let (target_raw, inline_val) = split_first_word(arg_rest.trim());
    let target = target_raw.to_ascii_lowercase();
    if !matches!(target.as_str(), "cloud" | "llm" | "external" | "brave" | "tavily" | "exa") {
        println!("{}", t.paint(Role::Err, "usage: /keys <set|clear> <cloud|brave|tavily|exa>"));
        return;
    }

    match sub {
        "set" => {
            if matches!(target.as_str(), "cloud" | "llm" | "external") {
                let (cur_backend, cur_ep) = match ctx.http_get("/api/engine/backend").await {
                    Ok((st, val)) if st.is_success() => (
                        val["backend"].as_str().unwrap_or(&ctx.backend).to_string(),
                        val["externalEndpoint"].as_str().unwrap_or("").trim().to_string(),
                    ),
                    _ => (ctx.backend.clone(), String::new()),
                };
                if cur_ep.is_empty() {
                    println!(
                        "{}",
                        t.paint(
                            Role::Err,
                            "no cloud endpoint set yet — run '/cloud <http(s)-url> [modelId]' first, then '/keys set cloud' (changing origin clears stored key)"
                        )
                    );
                    return;
                }
                let secret = if !inline_val.trim().is_empty() {
                    inline_val.trim().to_string()
                } else {
                    match editor::read_secret(&format!("  Enter API key for {cur_ep}: ")) {
                        Some(s) if !s.is_empty() => s,
                        _ => {
                            println!("{}", t.paint(Role::Plan, "cancelled (key unchanged)"));
                            return;
                        }
                    }
                };
                let mut body = json!({
                    "backend": cur_backend,
                    "apiKey": secret,
                });
                if cur_backend == "external" {
                    body["externalEndpoint"] = json!(cur_ep);
                }
                match ctx.http_post("/api/engine/backend", &body).await {
                    Ok((st, _)) if st.is_success() => {
                        println!("{}", t.paint(Role::Ok, "saved cloud API key"));
                    }
                    Ok((st, out)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&out)))),
                    Err(err) => println!("{}", t.paint(Role::Err, &err)),
                }
            } else {
                let field = match target.as_str() {
                    "brave" => "braveApiKey",
                    "tavily" => "tavilyApiKey",
                    _ => "apiKey",
                };
                let secret = if !inline_val.trim().is_empty() {
                    inline_val.trim().to_string()
                } else {
                    match editor::read_secret(&format!("  Enter {target} API key: ")) {
                        Some(s) if !s.is_empty() => s,
                        _ => {
                            println!("{}", t.paint(Role::Plan, "cancelled (key unchanged)"));
                            return;
                        }
                    }
                };
                let body = json!({ field: secret });
                match ctx.http_post("/api/web/settings", &body).await {
                    Ok((st, _)) if st.is_success() => {
                        println!("{}", t.paint(Role::Ok, &format!("saved {target} web search key")));
                    }
                    Ok((st, out)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&out)))),
                    Err(err) => println!("{}", t.paint(Role::Err, &err)),
                }
            }
        }
        "clear" | "delete" | "rm" => {
            if matches!(target.as_str(), "cloud" | "llm" | "external") {
                let mut body = json!({ "backend": ctx.backend, "apiKey": Value::Null });
                if let Ok((st, cur)) = ctx.http_get("/api/engine/backend").await {
                    if st.is_success() {
                        let b = cur["backend"].as_str().unwrap_or(&ctx.backend);
                        body["backend"] = json!(b);
                        if b == "external" {
                            if let Some(ep) = cur["externalEndpoint"].as_str() {
                                body["externalEndpoint"] = json!(ep);
                            }
                        }
                    }
                }
                match ctx.http_post("/api/engine/backend", &body).await {
                    Ok((st, _)) if st.is_success() => {
                        println!("{}", t.paint(Role::Ok, "cleared stored cloud API key"));
                        if std::env::var_os("UNSTRATA_EXTERNAL_API_KEY").is_some_and(|v| !v.is_empty()) {
                            println!("{}", t.paint(Role::Plan, "  note: UNSTRATA_EXTERNAL_API_KEY is still set in your environment"));
                        }
                    }
                    Ok((st, out)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&out)))),
                    Err(err) => println!("{}", t.paint(Role::Err, &err)),
                }
            } else {
                let field = match target.as_str() {
                    "brave" => "braveApiKey",
                    "tavily" => "tavilyApiKey",
                    _ => "apiKey",
                };
                match ctx.http_post("/api/web/settings", &json!({ field: Value::Null })).await {
                    Ok((st, _)) if st.is_success() => {
                        println!("{}", t.paint(Role::Ok, &format!("cleared stored {target} API key")));
                        if target == "exa" && std::env::var_os("EXA_API_KEY").is_some_and(|v| !v.is_empty()) {
                            println!("{}", t.paint(Role::Plan, "  note: EXA_API_KEY is still set in your environment"));
                        }
                    }
                    Ok((st, out)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&out)))),
                    Err(err) => println!("{}", t.paint(Role::Err, &err)),
                }
            }
        }
        _ => println!("{}", t.paint(Role::Err, "usage: /keys [show|set|clear|help]")),
    }
}

async fn handle_web(ctx: &mut SessionCtx, rest: &str) {
    let t = ctx.theme;
    let trimmed = rest.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("show") {
        match ctx.http_get("/api/web/settings").await {
            Ok((st, val)) if st.is_success() => {
                let order = val["searchProtocols"]
                    .as_array()
                    .map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" -> "))
                    .unwrap_or_else(|| String::from("ddg"));
                let fmt_list = |v: &Value| -> String {
                    v.as_array()
                        .map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", "))
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| String::from("(none)"))
                };
                let searx_url = val["searxngUrl"].as_str().filter(|s| !s.is_empty()).unwrap_or("(not set)");
                let proxy = val["proxy"].as_str().filter(|s| !s.is_empty()).unwrap_or("(none)");
                let keys_summary = format!(
                    "brave={}  tavily={}  exa={}",
                    if val["hasBraveKey"].as_bool().unwrap_or(false) { "set" } else { "-" },
                    if val["hasTavilyKey"].as_bool().unwrap_or(false) { "set" } else { "-" },
                    if val["hasExaKey"].as_bool().unwrap_or(false) { "set" } else { "-" },
                );
                let rows = vec![
                    format!("Provider:       {}", val["provider"].as_str().unwrap_or("auto")),
                    format!("Cascade order:  {order}"),
                    format!("Keys:           {keys_summary}  (manage via /keys)"),
                    format!("Reader mode:    {}", val["readerMode"].as_str().unwrap_or("direct")),
                    format!("Result count:   {}", val["resultCount"].as_u64().unwrap_or(5)),
                    format!("SearXNG:        enabled={} · {searx_url}", val["searxngEnabled"].as_bool().unwrap_or(false)),
                    format!("Proxy:          {proxy}"),
                    format!("Domain allow:   {}", fmt_list(&val["domainAllow"])),
                    format!("Domain deny:    {}", fmt_list(&val["domainDeny"])),
                ];
                print!("{}", t.box_card("Web Search", &rows));
            }
            Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        }
        return;
    }

    let (sub, val) = split_first_word(trimmed);
    let val = val.trim();
    if matches!(sub, "help" | "-h" | "--help") {
        println!("  /web                            Show active web search settings & cascade");
        println!("  /web provider <auto|ddg|searxng|brave|exa|tavily>");
        println!("  /web searxng <http(s)-url|on|off|clear>");
        println!("  /web reader <direct|jina>");
        println!("  /web proxy <http(s)-url|clear>");
        println!("  /web results <1..20>");
        println!("  /web allow <host1 host2...|clear>");
        println!("  /web deny <host1 host2...|clear>");
        println!("  Search keys: /keys set <brave|tavily|exa>");
        return;
    }
    if val.is_empty() {
        println!("{}", t.paint(Role::Err, &format!("usage: /web {sub} <value> (try /web help)")));
        return;
    }

    let patch = match sub {
        "provider" => json!({ "provider": val }),
        "reader" | "readerMode" => json!({ "readerMode": val }),
        "proxy" => {
            if val.eq_ignore_ascii_case("clear") || val.eq_ignore_ascii_case("none") {
                json!({ "proxy": Value::Null })
            } else {
                json!({ "proxy": val })
            }
        }
        "searxng" => {
            if val.eq_ignore_ascii_case("clear") {
                json!({ "searxngUrl": Value::Null, "searxngEnabled": false })
            } else if let Ok(on) = parse_on_off_flag("searxng", val) {
                json!({ "searxngEnabled": on })
            } else {
                json!({ "searxngUrl": val, "searxngEnabled": true })
            }
        }
        "results" | "resultCount" => match val.parse::<u64>() {
            Ok(n) if n >= 1 => json!({ "resultCount": n }),
            _ => {
                println!("{}", t.paint(Role::Err, "results must be an integer >= 1"));
                return;
            }
        },
        "allow" | "domainAllow" => {
            let list: Vec<&str> = if val.eq_ignore_ascii_case("clear") {
                Vec::new()
            } else {
                val.split(|c: char| c.is_whitespace() || c == ',').filter(|s| !s.is_empty()).collect()
            };
            json!({ "domainAllow": list })
        }
        "deny" | "domainDeny" => {
            let list: Vec<&str> = if val.eq_ignore_ascii_case("clear") {
                Vec::new()
            } else {
                val.split(|c: char| c.is_whitespace() || c == ',').filter(|s| !s.is_empty()).collect()
            };
            json!({ "domainDeny": list })
        }
        other => {
            println!("{}", t.paint(Role::Err, &format!("unknown /web subcommand: {other} (try /web help)")));
            return;
        }
    };

    match ctx.http_post("/api/web/settings", &patch).await {
        Ok((st, out)) if st.is_success() => {
            let order = out["searchProtocols"]
                .as_array()
                .map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" -> "))
                .unwrap_or_default();
            println!("{}", t.paint(Role::Ok, &format!("saved web {sub} (cascade: {order})")));
        }
        Ok((st, out)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&out)))),
        Err(err) => println!("{}", t.paint(Role::Err, &err)),
    }
}
// ===========================================================================
// Step 77: /copy [code] and @git context collector
// ===========================================================================

fn handle_copy(ctx: &SessionCtx, rest: &str) {
    let t = ctx.theme;
    let last_reply = ctx
        .messages
        .iter()
        .rev()
        .find(|m| m["role"].as_str() == Some("assistant"))
        .and_then(|m| m["content"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let Some(reply) = last_reply else {
        println!("{}", t.paint(Role::Err, "no assistant reply in current session yet"));
        return;
    };

    let want_code = matches!(rest.trim().to_ascii_lowercase().as_str(), "code" | "block" | "snippet");
    let (payload, label) = if want_code {
        match extract_last_code_block(reply) {
            Some(code) => (code, "last code block"),
            None => {
                println!("{}", t.paint(Role::Err, "no fenced ``` code block found in last reply"));
                return;
            }
        }
    } else {
        (reply.to_string(), "last reply")
    };

    match editor::clipboard_set(&payload) {
        Ok(()) => {
            let lines = payload.lines().count().max(1);
            let chars = payload.chars().count();
            println!(
                "{}",
                t.paint(Role::Ok, &format!("copied {label} to clipboard ({lines} lines, {chars} chars)"))
            );
        }
        Err(err) => println!("{}", t.paint(Role::Err, &format!("clipboard error: {err}"))),
    }
}

fn extract_last_code_block(markdown: &str) -> Option<String> {
    let mut in_fence = false;
    let mut cur = String::new();
    let mut last: Option<String> = None;
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            if in_fence {
                in_fence = false;
                let trimmed_block = cur.trim_end_matches('\n').to_string();
                if !trimmed_block.is_empty() {
                    last = Some(trimmed_block);
                }
                cur.clear();
            } else {
                in_fence = true;
                cur.clear();
            }
        } else if in_fence {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    last
}

const GIT_STDOUT_CAP: usize = 256 * 1024;
const GIT_STDERR_CAP: usize = 64 * 1024;

struct GitRunOutput {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    success: bool,
    stdout_truncated: bool,
    stderr_truncated: bool,
    timed_out: bool,
}

fn git_argv(subcommand: &[&str]) -> Vec<String> {
    let mut args = vec![
        String::from("--no-pager"),
        String::from("--no-optional-locks"),
        String::from("--no-replace-objects"),
        String::from("-c"),
        String::from("core.fsmonitor=false"),
        String::from("-c"),
        String::from("core.hooksPath=NUL"),
        String::from("-c"),
        String::from("core.quotePath=true"),
        String::from("-c"),
        String::from("status.submoduleSummary=false"),
        String::from("-c"),
        String::from("submodule.recurse=false"),
        String::from("-c"),
        String::from("diff.external="),
        String::from("-c"),
        String::from("diff.autoRefreshIndex=false"),
        String::from("-c"),
        String::from("diff.submodule=short"),
        String::from("-c"),
        String::from("diff.noprefix=false"),
        String::from("-c"),
        String::from("diff.mnemonicPrefix=false"),
        String::from("-c"),
        String::from("diff.srcPrefix=a/"),
        String::from("-c"),
        String::from("diff.dstPrefix=b/"),
        String::from("-c"),
        String::from("color.ui=false"),
    ];
    if subcommand.first() == Some(&"diff") {
        args.push(String::from("diff"));
        args.extend([
            String::from("--no-ext-diff"),
            String::from("--no-textconv"),
            String::from("--no-color"),
            String::from("--src-prefix=a/"),
            String::from("--dst-prefix=b/"),
        ]);
        args.extend(subcommand[1..].iter().map(|arg| String::from(*arg)));
    } else {
        args.extend(subcommand.iter().map(|arg| String::from(*arg)));
    }
    args
}

fn git_env_allowlist() -> Vec<String> {
    [
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "PATH",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "HOME",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "GIT_TERMINAL_PROMPT",
        "TERM",
    ]
    .iter()
    .map(|key| String::from(*key))
    .collect()
}

fn git_run(cwd: &Path, subcommand: &[&str]) -> Result<GitRunOutput, String> {
    let path = std::env::var("PATH").unwrap_or_default();
    #[cfg(windows)]
    let program = {
        let resolver_env = vec![(String::from("PATH"), path.clone())];
        crate::process_runner::resolve_windows_program_in_cwd(Path::new("git.exe"), &resolver_env, cwd)
    };
    #[cfg(not(windows))]
    let program = PathBuf::from("git");
    if program.as_os_str().is_empty() {
        return Err(String::from("git.exe could not be resolved safely"));
    }
    #[cfg(windows)]
    let safe_path = crate::process_runner::sanitize_windows_path(&path, cwd);
    #[cfg(not(windows))]
    let safe_path = path;
    let spec = crate::process_runner::ProcessSpec::new(&program, cwd, Duration::from_secs(10))
        .args(git_argv(subcommand))
        .strict_env_allowlist(git_env_allowlist())
        .env_override("PATH", safe_path)
        .env_override("GIT_TERMINAL_PROMPT", "0")
        .env_override("TERM", "dumb")
        .output_caps(GIT_STDOUT_CAP, GIT_STDERR_CAP);
    let result = crate::process_runner::run_sync(spec).map_err(|err| format!("failed to run git: {err}"))?;
    Ok(GitRunOutput {
        stdout: result.stdout,
        stderr: result.stderr,
        success: !result.timed_out && result.exit_code == 0,
        stdout_truncated: result.stdout_truncated,
        stderr_truncated: result.stderr_truncated,
        timed_out: result.timed_out,
    })
}

fn git_complete_stdout(stdout: &[u8], truncated: bool) -> Vec<u8> {
    let mut bytes = stdout.to_vec();
    if truncated && !bytes.ends_with(b"\n") {
        if let Some(last_newline) = bytes.iter().rposition(|byte| *byte == b'\n') {
            bytes.truncate(last_newline + 1);
        } else {
            bytes.clear();
        }
    }
    bytes
}

fn git_status_text(output: &GitRunOutput) -> String {
    let bytes = git_complete_stdout(&output.stdout, output.stdout_truncated);
    let mut text = String::from_utf8_lossy(&bytes).into_owned();
    if output.stdout_truncated {
        text.push_str("\n(status truncated at 256 KiB)");
    }
    text
}

fn git_error_text(output: &GitRunOutput, fallback: &str) -> String {
    if output.timed_out {
        return String::from("git timed out");
    }
    let mut text = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if text.is_empty() {
        text = String::from(fallback);
    }
    if output.stderr_truncated {
        text.push_str(" (stderr truncated at 64 KiB)");
    }
    text
}

fn git_line_body(line: &str) -> &str {
    let line = line.strip_suffix('\n').unwrap_or(line);
    line.strip_suffix('\r').unwrap_or(line)
}

fn git_header_text(line: &str) -> &str {
    let mut text = git_line_body(line);
    while text.ends_with('\t') || text.ends_with('\r') {
        text = &text[..text.len() - 1];
    }
    text
}

fn is_git_section_start(line: &str) -> bool {
    let line = git_line_body(line);
    ["diff --git ", "diff --cc ", "diff --combined "]
        .iter()
        .any(|prefix| line.starts_with(prefix))
}

fn decode_git_quoted(input: &str) -> Option<(String, usize)> {
    if !input.starts_with('"') {
        return None;
    }
    let bytes = input.as_bytes();
    let mut index = 1usize;
    let mut decoded = Vec::new();
    while index < bytes.len() {
        match bytes[index] {
            b'"' => {
                let text = String::from_utf8(decoded).ok()?;
                if text.is_empty()
                    || text.chars().any(|c| c.is_control())
                {
                    return None;
                }
                return Some((text, index + 1));
            }
            b'\\' => {
                index += 1;
                if index >= bytes.len() {
                    return None;
                }
                match bytes[index] {
                    b'\\' => {
                        decoded.push(b'\\');
                        index += 1;
                    }
                    b'"' => {
                        decoded.push(b'"');
                        index += 1;
                    }
                    b'a' => {
                        decoded.push(0x07);
                        index += 1;
                    }
                    b'b' => {
                        decoded.push(0x08);
                        index += 1;
                    }
                    b'f' => {
                        decoded.push(0x0C);
                        index += 1;
                    }
                    b'n' => {
                        decoded.push(b'\n');
                        index += 1;
                    }
                    b'r' => {
                        decoded.push(b'\r');
                        index += 1;
                    }
                    b't' => {
                        decoded.push(b'\t');
                        index += 1;
                    }
                    b'v' => {
                        decoded.push(0x0B);
                        index += 1;
                    }
                    b'0'..=b'7' => {
                        if index + 2 >= bytes.len() {
                            return None;
                        }
                        let d1 = bytes[index];
                        let d2 = bytes[index + 1];
                        let d3 = bytes[index + 2];
                        if !(b'0'..=b'7').contains(&d2) || !(b'0'..=b'7').contains(&d3) {
                            return None;
                        }
                        let value = u16::from(d1 - b'0') * 64
                            + u16::from(d2 - b'0') * 8
                            + u16::from(d3 - b'0');
                        if value > 255 {
                            return None;
                        }
                        decoded.push(value as u8);
                        index += 3;
                    }
                    _ => return None,
                }
            }
            _ => {
                let ch = input[index..].chars().next()?;
                let mut buffer = [0u8; 4];
                decoded.extend_from_slice(ch.encode_utf8(&mut buffer).as_bytes());
                index += ch.len_utf8();
            }
        }
    }
    None
}

fn decode_git_path(token: &str) -> Option<String> {
    if token.starts_with('"') {
        let (path, used) = decode_git_quoted(token)?;
        if !token[used..].trim().is_empty() {
            return None;
        }
        Some(path)
    } else {
        if token.is_empty() || token.contains('"') || token.chars().any(|c| c.is_control()) {
            return None;
        }
        Some(token.to_string())
    }
}

fn git_sensitive_path(path: &str) -> bool {
    let basename = path.rsplit(|c| c == '/' || c == '\\').next().unwrap_or(path);
    let basename = basename.trim_end_matches(|c| c == ' ' || c == '.');
    let lower = basename.to_ascii_lowercase();
    if lower == ".env" || lower.starts_with(".env.") || lower == ".envrc" || lower == ".htpasswd" {
        return true;
    }
    if [".pem", ".key", ".pfx", ".p12", ".jks", ".keystore", ".kdbx", ".ppk"]
        .iter()
        .any(|extension| lower.ends_with(extension))
    {
        return true;
    }
    if [
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".git-credentials",
        ".pgpass",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
    ]
    .iter()
    .any(|name| lower == *name)
    {
        return true;
    }
    for name in ["id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"] {
        if lower == name {
            return true;
        }
        if let Some(rest) = lower.strip_prefix(name) {
            if (rest.starts_with('.') || rest.starts_with('_') || rest.starts_with('-')) && !lower.ends_with(".pub") {
                return true;
            }
        }
    }
    false
}

fn git_diff_git_pairs(rest: &str) -> Option<Vec<(String, String)>> {
    if rest.starts_with('"') {
        let (first, used) = decode_git_quoted(rest)?;
        let remainder = &rest[used..];
        let second_raw = remainder.strip_prefix(' ')?;
        if second_raw.is_empty() || second_raw.starts_with(' ') {
            return None;
        }
        let second = decode_git_path(second_raw)?;
        return Some(vec![(first, second)]);
    }

    let mut quoted_pairs = Vec::new();
    let mut search = 0usize;
    while let Some(relative) = rest[search..].find(" \"b/") {
        let index = search + relative;
        let first = decode_git_path(&rest[..index])?;
        let second = decode_git_path(&rest[index + 1..])?;
        quoted_pairs.push((first, second));
        search = index + 1;
    }
    if !quoted_pairs.is_empty() {
        return Some(quoted_pairs);
    }

    let mut pairs = Vec::new();
    let mut search = 0usize;
    while let Some(relative) = rest[search..].find(" b/") {
        let index = search + relative;
        let first = decode_git_path(&rest[..index])?;
        let second = decode_git_path(&rest[index + 1..])?;
        pairs.push((first, second));
        search = index + 1;
    }
    if pairs.is_empty() { None } else { Some(pairs) }
}

fn git_path_after_prefix<'a>(path: &'a str, strip_prefix: bool) -> &'a str {
    if !strip_prefix || path == "/dev/null" {
        return path;
    }
    path.strip_prefix("a/").or_else(|| path.strip_prefix("b/")).unwrap_or(path)
}

fn git_section_sensitive(section: &str, truncated: bool) -> bool {
    let mut reached_body = false;
    for line in section.split_inclusive('\n') {
        let header = git_header_text(line);
        if header.starts_with("@@") || header.starts_with("Binary files ") || header.starts_with("GIT binary patch") {
            reached_body = true;
            break;
        }
        if let Some(rest) = header.strip_prefix("diff --git ") {
            let Some(pairs) = git_diff_git_pairs(rest) else {
                return true;
            };
            for (first, second) in pairs {
                for path in [first, second] {
                    if path == "/dev/null" {
                        continue;
                    }
                    if git_sensitive_path(git_path_after_prefix(&path, true)) {
                        return true;
                    }
                }
            }
        } else if let Some(rest) = header
            .strip_prefix("diff --cc ")
            .or_else(|| header.strip_prefix("diff --combined "))
        {
            let Some(path) = decode_git_path(rest) else {
                return true;
            };
            if path != "/dev/null" && git_sensitive_path(&path) {
                return true;
            }
        } else if let Some(rest) = header
            .strip_prefix("rename from ")
            .or_else(|| header.strip_prefix("rename to "))
            .or_else(|| header.strip_prefix("copy from "))
            .or_else(|| header.strip_prefix("copy to "))
        {
            let Some(path) = decode_git_path(rest) else {
                return true;
            };
            if path != "/dev/null" && git_sensitive_path(&path) {
                return true;
            }
        } else if let Some(rest) = header.strip_prefix("--- ").or_else(|| header.strip_prefix("+++ ")) {
            let Some(path) = decode_git_path(rest) else {
                return true;
            };
            if path != "/dev/null" && git_sensitive_path(git_path_after_prefix(&path, true)) {
                return true;
            }
        }
    }
    truncated && !reached_body
}

fn redact_sensitive_git_diff(input: &str, truncated: bool) -> String {
    let mut preamble = String::new();
    let mut sections: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_section = false;
    for line in input.split_inclusive('\n') {
        if is_git_section_start(line) {
            if in_section {
                sections.push(std::mem::take(&mut current));
            } else {
                preamble = std::mem::take(&mut current);
            }
            in_section = true;
        }
        current.push_str(line);
    }
    if in_section {
        sections.push(current);
    } else {
        preamble = current;
    }

    let mut omitted = 0usize;
    let mut out = preamble;
    let section_count = sections.len();
    for (index, section) in sections.into_iter().enumerate() {
        let final_section = index + 1 == section_count;
        if git_section_sensitive(&section, truncated && final_section) {
            omitted += 1;
        } else {
            out.push_str(&section);
        }
    }
    if omitted > 0 {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!("({omitted} sensitive file(s) omitted from the diff)\n"));
    }
    out
}

fn git_diff_text(output: &GitRunOutput) -> String {
    let bytes = git_complete_stdout(&output.stdout, output.stdout_truncated);
    let text = String::from_utf8_lossy(&bytes);
    let mut filtered = redact_sensitive_git_diff(&text, output.stdout_truncated);
    if output.stdout_truncated {
        filtered.push_str("\n(diff truncated at 256 KiB)\n");
    }
    filtered
}

fn collect_git_context() -> Result<String, String> {
    let cwd = std::env::current_dir().map_err(|err| format!("cannot determine repository cwd: {err}"))?;
    let status_output = git_run(&cwd, &["status", "--short", "--branch"])?;
    if status_output.timed_out || (!status_output.success && !status_output.stdout_truncated) {
        return Err(git_error_text(&status_output, "not inside a git repository"));
    }
    let status = git_status_text(&status_output);
    let mut notes = Vec::new();
    let staged = match git_run(&cwd, &["diff", "--cached"]) {
        Ok(output) if output.timed_out => {
            notes.push(String::from("(git diff unavailable: git diff timed out)"));
            None
        }
        Ok(output) if !output.success && !output.stdout_truncated => {
            notes.push(format!("(git diff unavailable: {})", git_error_text(&output, "git diff failed")));
            None
        }
        Ok(output) => Some(git_diff_text(&output)),
        Err(err) => {
            notes.push(format!("(git diff unavailable: {err})"));
            None
        }
    };
    let unstaged = match git_run(&cwd, &["diff"]) {
        Ok(output) if output.timed_out => {
            notes.push(String::from("(git diff unavailable: git diff timed out)"));
            None
        }
        Ok(output) if !output.success && !output.stdout_truncated => {
            notes.push(format!("(git diff unavailable: {})", git_error_text(&output, "git diff failed")));
            None
        }
        Ok(output) => Some(git_diff_text(&output)),
        Err(err) => {
            notes.push(format!("(git diff unavailable: {err})"));
            None
        }
    };
    let has_diff = staged.as_deref().is_some_and(|text| !text.trim().is_empty())
        || unstaged.as_deref().is_some_and(|text| !text.trim().is_empty());

    let mut out = String::new();
    out.push_str("# git status\n");
    out.push_str(status.trim_end());
    out.push('\n');
    if let Some(staged) = staged {
        if !staged.trim().is_empty() {
            out.push_str("\n# git diff --cached\n");
            out.push_str(staged.trim_end());
            out.push('\n');
        }
    }
    if let Some(unstaged) = unstaged {
        if !unstaged.trim().is_empty() {
            out.push_str("\n# git diff\n");
            out.push_str(unstaged.trim_end());
            out.push('\n');
        }
    }
    for note in &notes {
        out.push('\n');
        out.push_str(note);
        out.push('\n');
    }
    if !has_diff && notes.is_empty() {
        out.push_str("\n(working tree diff is clean)\n");
    }
    Ok(truncate_chars(&out, 24_000))
}
#[cfg(test)]
mod batch2a_tests {
    use super::*;

    fn git_output(stdout: Vec<u8>, truncated: bool) -> GitRunOutput {
        GitRunOutput {
            stdout,
            stderr: Vec::new(),
            success: true,
            stdout_truncated: truncated,
            stderr_truncated: false,
            timed_out: false,
        }
    }

    #[test]
    fn attach_url_accepts_only_normalized_loopback_origins() {
        let accepted = [
            ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
            ("http://127.0.0.1:80", "http://127.0.0.1:80"),
            ("HTTP://127.0.0.1", "http://127.0.0.1"),
            ("https://LOCALHOST:443", "https://localhost:443"),
            ("https://localhost:9000", "https://localhost:9000"),
            ("http://[::1]:8080", "http://[::1]:8080"),
            ("http://[0:0:0:0:0:0:0:1]:8080", "http://[::1]:8080"),
            ("http://127.0.0.1:8080/", "http://127.0.0.1:8080"),
        ];
        for (raw, expected) in accepted {
            assert_eq!(validate_attach_url(raw), Ok(String::from(expected)), "{raw}");
        }
    }

    #[test]
    fn attach_url_rejects_authority_confusion_and_non_loopback_hosts() {
        let rejected = [
            "",
            "http://example.com:8080",
            "http://0.0.0.0:8080",
            "http://[::ffff:127.0.0.1]:8080",
            "file://127.0.0.1",
            "ftp://127.0.0.1",
            "javascript://127.0.0.1",
            "http:/127.0.0.1:8080",
            "http:///127.0.0.1:8080",
            "http://localhost@evil.com",
            "http://@127.0.0.1:8080",
            "http://127.0.0.1%40evil.com",
            "http://[::1%25lo]:8080",
            "http://127.0.0.1\\@evil.com",
            "http://localhost.:8080",
            "http://127.0.0.1.evil.com",
            "http://2130706433",
            "http://0177.0.0.1",
            "http://0x7f000001",
            "http://127.1",
            "http://127.00.0.1",
            "http://127.0.0.1:",
            "http://127.0.0.1:0",
            "http://127.0.0.1:08080",
            "http://127.0.0.1:65536",
            "http://127.0.0.1:8080/foo",
            "http://127.0.0.1:8080//evil.com",
            "http://127.0.0.1:8080//",
            "http://127.0.0.1:8080?query",
            "http://127.0.0.1:8080#fragment",
            "http://127.0.0.1:8080/é",
            "http://127.0.0.1:8080/a b",
        ];
        for raw in rejected {
            assert!(validate_attach_url(raw).is_err(), "accepted {raw}");
        }
    }

    #[test]
    fn git_argv_has_safe_global_and_diff_flags() {
        let args = git_argv(&["diff", "--cached"]);
        for expected in [
            "--no-pager",
            "--no-optional-locks",
            "--no-replace-objects",
            "core.fsmonitor=false",
            "core.hooksPath=NUL",
            "core.quotePath=true",
            "status.submoduleSummary=false",
            "submodule.recurse=false",
            "diff.autoRefreshIndex=false",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
        ] {
            assert!(args.iter().any(|arg| arg == expected), "missing {expected}");
        }
        let diff = args.iter().position(|arg| arg == "diff").expect("diff subcommand");
        assert!(args[diff + 1..].iter().any(|arg| arg == "--cached"));
    }

    #[test]
    fn diff_filter_preserves_safe_hunks_and_midline_literals() {
        let input = concat!(
            "diff --git a/safe.rs b/safe.rs\n",
            "--- a/safe.rs\n",
            "+++ b/safe.rs\n",
            "@@ -1 +1 @@\n",
            "+println!(\"diff --git a/.env b/.env\");\n",
            "+++ b/.env\n",
        );
        let out = redact_sensitive_git_diff(input, false);
        assert!(out.contains("safe.rs"));
        assert!(out.contains("diff --git a/.env b/.env"));
        assert!(!out.contains("sensitive file(s) omitted"));
    }

    #[test]
    fn diff_filter_handles_mixed_quoted_and_unquoted_spaces() {
        for input in [
            "diff --git \"a/safe file.rs\" \"b/.env\"\n--- a/safe file.rs\n+++ b/.env\n@@ -1 +1 @@\n-x\n+y\n",
            "diff --git a/my safe file.rs \"b/.env\"\n--- a/my safe file.rs\n+++ b/.env\n@@ -1 +1 @@\n-x\n+y\n",
            "diff --git a/my safe file.rs b/my secret.key\n--- a/my safe file.rs\n+++ b/my secret.key\n@@ -1 +1 @@\n-x\n+y\n",
        ] {
            let out = redact_sensitive_git_diff(input, false);
            assert!(!out.contains(".env"), "{out}");
            assert!(!out.contains("secret.key"), "{out}");
            assert!(out.contains("sensitive file(s) omitted"), "{out}");
        }
    }

    #[test]
    fn diff_filter_redacts_combined_binary_rename_copy_and_special_names() {
        let sensitive = [
            "diff --git a/safe.rs b/safe.rs\n--- a/safe.rs\n+++ b/safe.rs\n@@ -1 +1 @@\n-x\n+y\ndiff --cc .env\n@@ -1 +1 @@\n-x\n+y\n",
            "diff --git a/safe.rs b/safe.rs\n--- a/safe.rs\n+++ b/safe.rs\n@@ -1 +1 @@\n-x\n+y\ndiff --cc \".env\"\n@@ -1 +1 @@\n-x\n+y\n",
            "diff --git a/.env b/.env\nold mode 100644\nnew mode 100755\n",
            "diff --git a/notes.txt b/notes.txt\nrename from .env\nrename to notes.txt\n",
            "diff --git a/backup.txt b/backup.txt\ncopy from id_rsa\ncopy to backup.txt\n",
            "diff --git a/id_ed25519_prod b/id_ed25519_prod\n",
            "diff --git a/.env.local b/.env.local\n",
            "diff --git a/.envrc b/.envrc\n",
            "diff --git a/.htpasswd b/.htpasswd\n",
            "diff --git a/secrets.toml b/secrets.toml\n",
            "diff --git a/upper.PEM b/upper.PEM\n",
            "diff --git a/upper.KEY b/upper.KEY\n",
            "diff --git a/upper.PPK b/upper.PPK\n",
        ];
        for input in sensitive {
            let out = redact_sensitive_git_diff(input, false);
            assert!(out.contains("sensitive file(s) omitted"), "{input}\n=>\n{out}");
        }
        let preserved = redact_sensitive_git_diff("diff --git a/id_rsa.pub b/id_rsa.pub\n", false);
        assert!(!preserved.contains("sensitive file(s) omitted"));
        assert!(preserved.contains("id_rsa.pub"));
    }

    #[test]
    fn diff_filter_decodes_octal_and_fails_closed_on_bad_paths() {
        let octal = r#"diff --git "a/\056env" "b/notes.txt"
"#;
        assert!(redact_sensitive_git_diff(octal, false).contains("sensitive file(s) omitted"));
        for input in [
            r#"diff --git "a/\777" "b/notes.txt"
"#,
            "diff --git \"a/unterminated b/notes.txt\n",
            "diff --git \"a/\\n.env\" b/notes.txt\n",
            "diff --git a/my secret.key\t b/notes.txt\n--- a/my secret.key\t\n+++ b/notes.txt\n",
        ] {
            assert!(redact_sensitive_git_diff(input, false).contains("sensitive file(s) omitted"), "{input}");
        }
    }

    #[test]
    fn diff_filter_handles_crlf_windows_separators_and_trailing_tabs() {
        let input = "diff --git \"a\\my secret.key\" \"b\\notes.txt\"\r\n--- \"a\\my secret.key\"\r\n+++ \"b\\notes.txt\"\r\n@@ -1 +1 @@\r\n-x\r\n+y\r\n";
        assert!(redact_sensitive_git_diff(input, false).contains("sensitive file(s) omitted"));
        let tabbed = "diff --git a/safe.rs b/safe.rs\n--- a/my secret.key\t\n+++ b/safe.rs\n@@ -1 +1 @@\n-x\n+y\n";
        assert!(redact_sensitive_git_diff(tabbed, false).contains("sensitive file(s) omitted"));
    }

    #[test]
    fn diff_filter_drops_incomplete_truncated_lines_and_redacts_final_headers() {
        let mut bytes = b"diff --git a/safe.rs b/safe.rs\n--- a/safe.rs\n+++ b/safe.rs\n@@ -1 +1 @@\n+ok\n".to_vec();
        bytes.extend_from_slice(b"diff --git a/.en");
        bytes.extend_from_slice(&[0xF0, 0x9F]);
        let out = git_diff_text(&git_output(bytes, true));
        assert!(!out.contains(".en"));
        assert!(!out.contains('\u{FFFD}'));
        assert!(out.contains("(diff truncated at 256 KiB)"));

        let final_header = "diff --git a/safe.rs b/safe.rs\n--- a/safe.rs\n+++ b/safe.rs\n@@ -1 +1 @@\n+ok\ndiff --git a/.env\n";
        let out = redact_sensitive_git_diff(final_header, true);
        assert!(out.contains("sensitive file(s) omitted"));
        assert!(!out.contains("diff --git a/.env"));
    }

    #[test]
    fn diff_filter_reports_omitted_count_and_preserves_safe_section() {
        let input = concat!(
            "diff --git a/safe.rs b/safe.rs\n--- a/safe.rs\n+++ b/safe.rs\n@@ -1 +1 @@\n-x\n+y\n",
            "diff --git a/.env b/.env\n--- a/.env\n+++ b/.env\n@@ -1 +1 @@\n-a\n+b\n",
        );
        let out = redact_sensitive_git_diff(input, false);
        assert!(out.contains("safe.rs"));
        assert!(out.contains("(1 sensitive file(s) omitted from the diff)"));
        assert!(!out.contains(".env"));
    }

    #[test]
    fn argv_secret_flags_are_recorded_without_env_mutation() {
        let args = vec![String::from("--token=secret"), String::from("--api-key"), String::from("key")];
        let opts = parse_args(&args).expect("parse args");
        assert!(opts.token_from_argv);
        assert!(opts.api_key_from_argv);
        let help_args = vec![String::from("--help"), String::from("--token=secret")];
        let help_opts = parse_args(&help_args).expect("parse help args");
        assert!(help_opts.help && help_opts.token_from_argv);
        let attach_args = vec![String::from("--attach=http://127.0.0.1//")];
        let attach_opts = parse_args(&attach_args).expect("parse attach args");
        assert!(validate_attach_url(attach_opts.attach_url.as_deref().unwrap()).is_err());
    }
}

// ===========================================================================
// Step 80: Reply language / anti-CJK bridge to core vocab_mask
// ===========================================================================

fn resolve_reply_language_from_prefs(prefs: &Value) -> String {
    if let Some(word) = prefs.get("replyLanguage").and_then(Value::as_str) {
        match word.trim().to_ascii_lowercase().as_str() {
            "block_cjk" => return String::from("block_cjk"),
            "strict_english" => return String::from("strict_english"),
            "off" => return String::from("off"),
            _ => {}
        }
    }
    if prefs.get("strictEnglishOn").and_then(Value::as_bool) == Some(false) {
        return String::from("off");
    }
    String::from("block_cjk")
}

async fn fetch_reply_language(ctx: &SessionCtx) -> String {
    let prefs_opt = if let Some(state) = &ctx.embedded_state {
        Some(crate::compat::prefs_snapshot(state))
    } else {
        ctx.http_get("/api/ui/settings")
            .await
            .ok()
            .and_then(|(st, val)| if st.is_success() { Some(val) } else { None })
    };
    match prefs_opt {
        Some(prefs) => resolve_reply_language_from_prefs(&prefs),
        None => String::from("block_cjk"),
    }
}

#[cfg(test)]
mod batch2b1_pure_tests {
    use super::*;

    #[test]
    fn run_settings_mode_parser_accepts_only_the_backend_schema() {
        assert_eq!(extract_run_settings_mode(&json!({"mode": " PLAN "})), Some(String::from("plan")));
        assert_eq!(extract_run_settings_mode(&json!({"mode": "manual"})), Some(String::from("manual")));
        assert_eq!(extract_run_settings_mode(&json!({"mode": "auto"})), Some(String::from("auto")));
        assert_eq!(extract_run_settings_mode(&json!({})), None);
        assert_eq!(extract_run_settings_mode(&json!({"mode": 1})), None);
        assert_eq!(extract_run_settings_mode(&json!({"mode": "bogus"})), None);
        assert!(is_plan_mode_str(" PlAn "));
        assert!(!is_plan_mode_str("automatic"));
    }

    #[test]
    fn command_guards_cover_aliases_and_preserve_allowed_forms() {
        for input in [
            "/sys bug-report out.md",
            "/web open https://example.com",
            "/web read https://example.com",
            "/note verify cat name",
            "/note delta cat name",
            "/research start job query",
            "/role run js code",
            "/updates apply",
            "/serving tunnel",
            "/SYS BUG-REPORT out.md",
            "/ROLES run js code",
            "/CHECKPOINTS restore id",
            "/MODULE state id on",
            "/SCHEMAS delete id",
            "/keys set cloud",
            "/engine reap-strays",
            "/engine load",
            "/engine load model.gguf",
            "/ENGINE   LOAD",
            "/copy",
            "/model",
            "/think local high",
            "/think view full",
            "! echo test",
        ] {
            assert!(plan_mode_command_action(input).is_some(), "{input}");
        }
        for input in [
            "/sys bug-report",
            "/sys bug-report \"\"",
            "/manual",
            "/auto",
            "/engine start",
            "/engine stop",
            "/engine unload",
            "/models unload",
            "/jobs kill",
            "/keys",
            "/note write cat|name|body",
            "/save title",
            "/config mode auto",
            "/think local",
            "/think view",
        ] {
            assert_eq!(plan_mode_command_action(input), None, "{input}");
        }
        assert_eq!(plan_mode_live_command_action("/sys bug-report out.md"), Some("sys bug-report"));
        assert_eq!(plan_mode_live_command_action("/sys bug-report \"\""), None);
        assert_eq!(plan_mode_live_command_action("/keys clear cloud"), Some("keys set/clear"));
        assert_eq!(plan_mode_live_command_action("/engine reap-strays"), Some("engine reap-strays"));
        assert_eq!(plan_mode_live_command_action("/config mode plan"), None);
        assert_eq!(plan_mode_live_command_action("/think local high"), Some("thinking settings"));
    }

    #[test]
    fn engine_load_alias_parity_is_refused() {
        for input in [
            "/engine load",
            "/engine load model.gguf",
            "/ENGINE   LOAD",
            "/engine   load   model.gguf",
        ] {
            assert!(plan_mode_command_action(input).is_some(), "{input}");
        }
        for input in ["/engine unload", "/models unload"] {
            assert_eq!(plan_mode_command_action(input), None, "{input}");
        }
    }
}