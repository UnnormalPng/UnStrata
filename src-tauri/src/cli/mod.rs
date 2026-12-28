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

struct CliOptions {
    attach_url: Option<String>,
    token: Option<String>,
    data_dir: Option<PathBuf>,
    model: Option<String>,
    prompt: Option<String>,
    unlimited: bool,
    no_color: bool,
    help: bool,
}

fn parse_args(args: &[String]) -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        attach_url: None,
        token: std::env::var("UNSTRATA_TOKEN").ok().filter(|s| !s.is_empty()),
        data_dir: None,
        model: None,
        prompt: None,
        unlimited: false,
        no_color: false,
        help: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" || a == "-h" {
            opts.help = true;
            return Ok(opts);
        } else if a == "--no-color" {
            opts.no_color = true;
        } else if a == "--attach" || a == "--url" {
            i += 1;
            let val = args.get(i).ok_or_else(|| format!("{a} requires a URL value"))?;
            opts.attach_url = Some(val.trim_end_matches('/').to_string());
        } else if let Some(val) = a.strip_prefix("--attach=").or_else(|| a.strip_prefix("--url=")) {
            opts.attach_url = Some(val.trim_end_matches('/').to_string());
        } else if a == "--token" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--token requires a value"))?;
            opts.token = Some(val.clone());
        } else if let Some(val) = a.strip_prefix("--token=") {
            opts.token = Some(val.to_string());
        } else if a == "--data-dir" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--data-dir requires a path"))?;
            opts.data_dir = Some(PathBuf::from(val));
        } else if let Some(val) = a.strip_prefix("--data-dir=") {
            opts.data_dir = Some(PathBuf::from(val));
        } else if a == "--model" {
            i += 1;
            let val = args.get(i).ok_or_else(|| String::from("--model requires a model name"))?;
            opts.model = Some(val.clone());
        } else if let Some(val) = a.strip_prefix("--model=") {
            opts.model = Some(val.to_string());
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
    println!("  --token <token>             X-UnStrata-Token header (or env UNSTRATA_TOKEN)");
    println!("  --data-dir <path>           Override data directory in embedded mode");
    println!("  --model <name>              Model identifier sent on chat requests");
    println!("  -p, --prompt <text>         Run a single prompt and exit");
    println!("  --loop <bounded|unlimited>  CLI loop mode (unlimited removes step cap)");
    println!("  --no-color                  Disable ANSI colors and box glyphs");
    println!("  -h, --help                  Show this help");
}

struct SessionCtx {
    client: reqwest::Client,
    base_url: String,
    token: String,
    model: Option<String>,
    mode: String,
    backend: String,
    unlimited: bool,
    max_steps: usize,
    messages: Vec<Value>,
    embedded_state: Option<Arc<crate::AppState>>,
    session_id: String,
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
                if let Some(m) = val.get("mode").and_then(Value::as_str) {
                    self.mode = m.to_string();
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
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    if opts.no_color {
        theme.depth = ColorDepth::None;
    }
    if opts.help {
        print_usage();
        return ExitCode::SUCCESS;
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

async fn async_main(opts: CliOptions, theme: Theme) -> ExitCode {
    let client = match reqwest::Client::builder()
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

    let (base_url, token, embedded_state) = if let Some(url) = opts.attach_url.clone() {
        (url, opts.token.clone().unwrap_or_default(), None)
    } else {
        let exe = crate::exe_dir();
        let data_dir = opts.data_dir.clone().unwrap_or_else(|| crate::resolve_data_dir(&exe));
        let lock = match crate::win::DataDirLockGuard::acquire(&data_dir, "headless") {
            Ok(g) => g,
            Err(err) => {
                eprintln!("{}", theme.paint(Role::Err, &format!("data directory unavailable: {err}")));
                eprintln!("hint: close the running UnStrata instance or pass --attach http://127.0.0.1:<port> --token <token>");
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

    let mut ctx = SessionCtx {
        client,
        base_url,
        token,
        model: opts.model,
        mode: String::from("manual"),
        backend: String::from("embedded"),
        unlimited: opts.unlimited,
        max_steps: DEFAULT_MAX_STEPS,
        messages: Vec::new(),
        embedded_state,
        session_id,
        session_title: None,
        prev_tool_perms: None,
        theme,
    };
    ctx.sync_state().await;

    let exit_code = if let Some(prompt) = opts.prompt {
        let ok = send_user_turn(&mut ctx, &prompt).await;
        if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
    } else {
        print_banner(&ctx);
        run_repl(&mut ctx).await;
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

fn print_banner(ctx: &SessionCtx) {
    let t = ctx.theme;
    let attach_kind = if ctx.embedded_state.is_some() { "embedded headless" } else { "attached" };
    let loop_label = if ctx.unlimited { "unlimited" } else { "bounded" };
    let rows = vec![
        format!("Host:    {} ({})", t.paint(Role::Accent, &ctx.base_url), attach_kind),
        format!(
            "Backend: {}   Mode: {}   Loop: {}",
            t.bold(Role::Accent, &ctx.backend),
            t.bold(Theme::mode_role(&ctx.mode), &ctx.mode),
            t.paint(if ctx.unlimited { Role::Plan } else { Role::Ok }, loop_label),
        ),
        format!("Session: {}", t.paint(Role::Steel, &ctx.session_id)),
        String::from("Type /help | @file, @notes / @note:, @skill:<name> | Ctrl+C stops."),
    ];
    print!("\n{}\n{}", t.banner(), t.center_block(&t.box_card_centered("UnStrata CLI", &rows)));
}

async fn run_repl(ctx: &mut SessionCtx) {
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("{}", ctx.theme.prompt(&ctx.backend, &ctx.mode));
        let _ = io::stdout().flush();
        line.clear();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                eprintln!("{}", ctx.theme.paint(Role::Err, &format!("stdin error: {err}")));
                break;
            }
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('/') {
            if handle_command(ctx, trimmed).await {
                break;
            }
        } else {
            let _ = send_user_turn(ctx, trimmed).await;
        }
    }
}

async fn handle_command(ctx: &mut SessionCtx, input: &str) -> bool {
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
            let rows = vec![
                String::from("/config                              Show active run, prefs, and loop settings"),
                String::from("/config mode <auto|manual|plan>"),
                String::from("/config thinking <off|low|medium|high|max|auto>"),
                String::from("/config profile <max|background>"),
                String::from("/config temp <float|auto>            Set temperature override (null = auto)"),
                String::from("/config output <int|auto>            Set max output tokens (null = auto)"),
                String::from("/config system <text|clear>          Set or clear system prompt override"),
                String::from("/config desktop <on|off>             Toggle desktopControlEnabled"),
                String::from("/config desktop-apps <a,b|clear>     Set desktopAllowedApps"),
                String::from("/config chat <on|off>                on disables all tools (toolPermissions=[])"),
                String::from("/config loop <bounded|unlimited>"),
                String::from("/config max-steps <n>                Step limit used in bounded loop mode"),
                String::from("/local                               Switch backend to embedded local engine"),
                String::from("/cloud <url> [model] [apiKey]        Switch backend to external OpenAI endpoint"),
                String::from("/sessions                            List stored sessions"),
                String::from("/new                                 Start a fresh session ID"),
                String::from("/resume <id>                         Load a stored session into memory"),
                String::from("/save [title]                        Save current session immediately"),
                String::from("/delete-session <id>                 Delete a stored session"),
                String::from("/search <query>                      Search across session transcripts"),
                String::from("/notes [filter]                      List vault notes (or filter)"),
                String::from("/notes search <query>                Search inside vault notes"),
                String::from("/note read <cat>/<name>              Read a note from vault"),
                String::from("/note write <cat>|<name>|<body>      Create or update a note"),
                String::from("/note delete <cat>/<name>            Delete a note from vault"),
                String::from("/skills                              List discovered skills"),
                String::from("/skill read <name>                   Read a skill through read_skill"),
                String::from("/skill install <name> <file>         Install a SKILL.md (guard-checked)"),
                String::from("/skill new <n>|<d>|<t1,t2>|<b>       Create a skill inline (guard-checked)"),
                String::from("/skill toggle <name> <on|off>        Enable or disable a skill"),
                String::from("/skill delete <name>                 Remove a user-owned skill"),
                String::from("/engine [status|start [m]|stop|backend]"),
                String::from("/mentions [query]                    Search workspace files"),
                String::from("/research start <id> <query>         Start deep research job"),
                String::from("/research status|cancel <id>         Inspect or cancel research job"),
                String::from("/clear                               Reset current chat buffer"),
                String::from("/quit                                Exit cleanly"),
                String::from("Inline: @<file>, @notes / @ notes, @note:[filter|cat/name], @skill:<name>"),
            ];
            print!("{}", t.box_card("Commands", &rows));
        }
        "/config" => handle_config(ctx, rest).await,
        "/local" => handle_backend_switch(ctx, "embedded", "").await,
        "/cloud" => handle_backend_switch(ctx, "external", rest).await,
        "/notes" => handle_notes(ctx, rest).await,
        "/note" => handle_note(ctx, rest).await,
        "/skills" => list_skills(ctx).await,
        "/skill" => handle_skill(ctx, rest).await,
        "/engine" => handle_engine(ctx, rest).await,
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
        "/research" => handle_research(ctx, rest).await,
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
            println!("{}", t.paint(Role::Err, "usage: /cloud <http(s)-endpoint> [modelId] [apiKey]"));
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
            let active = val.get("activeBase").and_then(Value::as_str).unwrap_or("");
            println!(
                "{}",
                t.paint(Role::Ok, &format!("backend switched to {} ({active})", ctx.backend))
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
            rows.push(format!("desktopControl     {desktop_on}"));
            rows.push(format!("desktopAllowedApps {desktop_apps}"));
            rows.push(format!("toolPermissions    {tool_perms}"));
        }
        print!("{}", t.box_card("Config", &rows));
        return;
    }

    let (key, val) = split_first_word(rest);
    let val = val.trim();
    if val.is_empty() {
        println!("{}", t.paint(Role::Err, &format!("usage: /config {key} <value>")));
        return;
    }

    match key {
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

    let patch = match key {
        "mode" => json!({ "mode": val }),
        "thinking" => json!({ "thinking": val }),
        "profile" | "loadProfile" => json!({ "loadProfile": val }),
        "system" => {
            if val == "clear" { json!({ "system": "" }) } else { json!({ "system": val }) }
        }
        "temp" | "temperature" => {
            if val == "auto" {
                json!({ "temperature": Value::Null })
            } else {
                match val.parse::<f64>() {
                    Ok(n) => json!({ "temperature": n }),
                    Err(_) => {
                        println!("{}", t.paint(Role::Err, "temperature must be a number or 'auto'"));
                        return;
                    }
                }
            }
        }
        "output" => {
            if val == "auto" {
                json!({ "output": Value::Null })
            } else {
                match val.parse::<u64>() {
                    Ok(n) => json!({ "output": n }),
                    Err(_) => {
                        println!("{}", t.paint(Role::Err, "output must be a positive integer or 'auto'"));
                        return;
                    }
                }
            }
        }
        other => {
            println!("{}", t.paint(Role::Err, &format!("unknown config key: {other}")));
            return;
        }
    };

    match ctx.http_post("/api/run/settings/save", &patch).await {
        Ok((st, out)) if st.is_success() => {
            if let Some(m) = out.get("mode").and_then(Value::as_str) {
                ctx.mode = m.to_string();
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
        "" | "status" => match ctx.http_get("/api/engine").await {
            Ok((st, val)) if st.is_success() => println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default()),
            Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        },
        "backend" => match ctx.http_get("/api/engine/backend").await {
            Ok((st, val)) if st.is_success() => println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default()),
            Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        },
        "start" => {
            let body = if arg.is_empty() { json!({}) } else { json!({ "model": arg }) };
            match ctx.http_post("/api/engine/start", &body).await {
                Ok((st, val)) if st.is_success() => {
                    ctx.sync_state().await;
                    println!("{}", t.paint(Role::Ok, &format!("engine start: HTTP {st}")));
                    if let Some(note) = val.get("note").and_then(Value::as_str) {
                        println!("{}", t.paint(Role::Steel, note));
                    }
                }
                Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "stop" => match ctx.http_post("/api/engine/stop", &json!({})).await {
            Ok((st, _)) if st.is_success() => println!("{}", t.paint(Role::Ok, "engine stopped")),
            Ok((st, val)) => println!("{}", t.paint(Role::Err, &format!("HTTP {st}: {}", err_text(&val)))),
            Err(err) => println!("{}", t.paint(Role::Err, &err)),
        },
        other => println!("{}", t.paint(Role::Err, &format!("unknown /engine subcommand: {other}"))),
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
    },
    Cancelled,
}

async fn send_user_turn(ctx: &mut SessionCtx, input: &str) -> bool {
    let _turn_guard = TurnActiveGuard::enter();
    let start_gen = CANCEL_GEN.load(Ordering::SeqCst);

    let expanded = expand_mentions(ctx, input).await;
    ctx.messages.push(json!({ "role": "user", "content": expanded }));

    let mut step = 0usize;
    let mut last_fail_sig: Option<String> = None;
    let mut repeat_fails = 0usize;
    let mut ok = true;

    loop {
        if is_cancelled(start_gen) {
            stop_generation(ctx).await;
            println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
            break;
        }

        let mut payload = json!({
            "sessionId": ctx.session_id,
            "messages": ctx.messages,
            "stream": true
        });
        if let Some(model) = &ctx.model {
            payload["model"] = json!(model);
        }

        let url = format!("{}/api/chat/stream", ctx.base_url);
        let send_fut = ctx
            .auth(ctx.client.post(&url).header("Accept", "text/event-stream").json(&payload))
            .send();

        let resp = match await_or_cancel(send_fut, start_gen).await {
            None => {
                stop_generation(ctx).await;
                println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
                break;
            }
            Some(Ok(r)) => r,
            Some(Err(err)) => {
                if step == 0 {
                    ctx.messages.pop();
                }
                eprintln!("{}", ctx.theme.paint(Role::Err, &format!("chat request failed: {err}")));
                ok = false;
                break;
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            let val = serde_json::from_str::<Value>(&body).unwrap_or_else(|_| json!({ "raw": body }));
            if step == 0 {
                ctx.messages.pop();
            }
            eprintln!("{}", ctx.theme.paint(Role::Err, &format!("HTTP {status}: {}", err_text(&val))));
            ok = false;
            break;
        }

        let (assistant_text, tool_calls, finish_reason) = match stream_sse_response(ctx.theme, resp, start_gen).await {
            StreamOutcome::Cancelled => {
                stop_generation(ctx).await;
                println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
                break;
            }
            StreamOutcome::Done { text, tool_calls, finish_reason } => (text, tool_calls, finish_reason),
        };

        if finish_reason.as_deref() == Some("length") {
            println!("{}", ctx.theme.paint(Role::Steel, "  (output reached max token limit)"));
        }

        if tool_calls.is_empty() {
            if !assistant_text.is_empty() {
                ctx.messages.push(json!({ "role": "assistant", "content": assistant_text }));
            }
            break;
        }

        let tc_wire: Vec<Value> = tool_calls
            .iter()
            .enumerate()
            .map(|(idx, (id, name, args))| {
                let cid = if id.is_empty() { format!("call_{step}_{idx}") } else { id.clone() };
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
        ctx.messages.push(json!({
            "role": "assistant",
            "content": content_val,
            "tool_calls": tc_wire
        }));

        step += 1;
        if !ctx.unlimited && step > ctx.max_steps {
            println!(
                "{}",
                ctx.theme.paint(
                    Role::Plan,
                    &format!("stopped at bounded limit ({} tool steps); use --loop unlimited or /config loop unlimited", ctx.max_steps)
                )
            );
            break;
        }

        let mut aborted = false;
        let mut hit_repeat_breaker = false;

        for (idx, (raw_id, name, args)) in tool_calls.iter().enumerate() {
            if is_cancelled(start_gen) {
                stop_generation(ctx).await;
                println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
                aborted = true;
                break;
            }
            let call_id = if raw_id.is_empty() {
                format!("call_{step}_{idx}")
            } else {
                raw_id.clone()
            };
            let t0 = Instant::now();
            let outcome = execute_tool_call(ctx, name, args, start_gen).await;
            let elapsed = t0.elapsed().as_millis();

            let (tool_ok, summary, result_val) = match outcome {
                None => {
                    stop_generation(ctx).await;
                    println!("\n{}", ctx.theme.paint(Role::Plan, "cancelled"));
                    aborted = true;
                    break;
                }
                Some(res) => res,
            };

            let target = summarize_tool_target(name, args);
            println!("{}", ctx.theme.tool_line(name, &target, tool_ok, &summary, elapsed));
            print_diff_if_any(ctx.theme, &result_val);

            let serialized = truncate_chars(&result_val.to_string(), MAX_TOOL_RESULT_CHARS);
            ctx.messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": serialized
            }));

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
            break;
        }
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
        _ => None,
    }
}

async fn execute_tool_call(
    ctx: &SessionCtx,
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

    if name == "install_skill" || name == "create_skill" {
        if ctx.mode == "plan" {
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
        if ctx.mode == "plan" {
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
    print!(
        "  {} {} {}? [y/N] ",
        theme.paint(Role::Plan, "allow"),
        theme.bold(Role::Accent, name),
        target
    );
    let _ = io::stdout().flush();
    let mut ans = String::new();
    match io::stdin().lock().read_line(&mut ans) {
        Ok(_) => matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
        Err(_) => false,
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
                println!("    {}", theme.diff_line(line));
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
                            println!("    {}", theme.diff_line(line));
                        }
                    }
                }
            }
        }
    }
}

async fn stream_sse_response(
    theme: Theme,
    resp: reqwest::Response,
    start_gen: u64,
) -> StreamOutcome {
    let mut stream = resp.bytes_stream();
    let mut pending: Vec<u8> = Vec::new();
    let mut assistant = String::new();
    let mut tools: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    let mut finish_reason: Option<String> = None;
    let mut splitter = StreamTagSplitter::new();
    let mut in_reasoning_hdr = false;
    let mut saw_any_output = false;

    loop {
        if is_cancelled(start_gen) {
            return StreamOutcome::Cancelled;
        }
        let next_item = tokio::select! {
            item = stream.next() => item,
            _ = tokio::time::sleep(Duration::from_millis(40)) => continue,
        };
        let Some(item) = next_item else {
            break;
        };
        let chunk = match item {
            Ok(bytes) => bytes,
            Err(err) => {
                eprintln!("\n{}", theme.paint(Role::Err, &format!("stream error: {err}")));
                break;
            }
        };
        pending.extend_from_slice(&chunk);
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
                if let Some(err_msg) = val.get("error").and_then(Value::as_str) {
                    eprintln!("\n{}", theme.paint(Role::Err, err_msg));
                    continue;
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
                        if !in_reasoning_hdr {
                            print!("{}", theme.think("thinking: "));
                            in_reasoning_hdr = true;
                        }
                        print!("{}", theme.think(r_text));
                        let _ = io::stdout().flush();
                        saw_any_output = true;
                    }
                }
                if let Some(c_text) = delta["content"].as_str() {
                    if !c_text.is_empty() {
                        if in_reasoning_hdr {
                            println!();
                            in_reasoning_hdr = false;
                        }
                        for (is_think, seg) in splitter.push(c_text) {
                            if is_think {
                                print!("{}", theme.think(&seg));
                            } else {
                                print!("{seg}");
                                assistant.push_str(&seg);
                            }
                            saw_any_output = true;
                        }
                        let _ = io::stdout().flush();
                    }
                }
                if let Some(calls) = delta["tool_calls"].as_array() {
                    for call in calls {
                        let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let entry = tools.entry(idx).or_insert_with(|| (String::new(), String::new(), String::new()));
                        if let Some(id) = call.get("id").and_then(Value::as_str) {
                            entry.0.push_str(id);
                        }
                        if let Some(name) = call["function"]["name"].as_str() {
                            entry.1.push_str(name);
                        }
                        if let Some(args) = call["function"]["arguments"].as_str() {
                            entry.2.push_str(args);
                        }
                    }
                }
            }
        }
    }

    for (is_think, seg) in splitter.finish() {
        if is_think {
            print!("{}", theme.think(&seg));
        } else {
            print!("{seg}");
            assistant.push_str(&seg);
        }
        saw_any_output = true;
    }
    if saw_any_output {
        println!();
        let _ = io::stdout().flush();
    }

    StreamOutcome::Done {
        text: assistant,
        tool_calls: tools.into_values().collect(),
        finish_reason,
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
                return s.to_string();
            }
        }
    }
    val.to_string()
}
