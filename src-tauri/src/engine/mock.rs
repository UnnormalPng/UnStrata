//! Stage 2C-1: the standalone mock replay hook.
//!
//! Mock mode used to live inside the release's own worker stack: `engineMode: "mock"` handed
//! `--engine mock` plus the `--script` family to `serve\server.py`, whose `MockEngine` replayed a
//! scripted completion. That coupled the only weight-free lifecycle path to a python worker, a
//! `serve` folder and a `legacy.exe` that a mock start never reads.
//!
//! This module is the re-homed hook: a lightweight, in-process, OpenAI-compatible listener that
//! answers `/health`, `/v1/models` and `/v1/chat/completions` with the scripted completion. It is
//! the mock stand-in for `llama-server` - same surface, same SSE shape - so startup, health
//! polling and restart are verifiable on a machine that carries no python, no worker and no GGUF
//! weight on disk.
//!
//! Nothing here spawns a process and nothing here reads a weights file. The listener binds one
//! loopback port, serves one connection at a time on its own thread, and dies when [`MockServer`]
//! is dropped or [`MockServer::shutdown`] is called.

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Whether this run config names the mock mode. The one key that decides it: `engineMode: "mock"`.
pub fn is_mock_config(cfg: &Value) -> bool {
    cfg["engineMode"].as_str() == Some("mock")
}

/// The replay options a mock raise carries: the scripted completions, whether they cycle by
/// request position, and the per-token pacing in milliseconds (`scriptDelay` in the config is
/// seconds per token, the worker's own unit).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockPlan {
    /// The scripted completions, in order. A request takes the next one; the last one repeats
    /// unless `cycle` is set, in which case the scripts repeat by position. A script may also be
    /// a structured step (see [`parse_script`]): reasoning plus answer, a tool call, or a stream
    /// that fails mid-way - the deep-hardening Stage 4 scenarios.
    pub scripts: Vec<String>,
    /// Whether the scripts repeat by request position instead of advancing to the last and staying.
    pub cycle: bool,
    /// The pause between streamed chunks, in milliseconds. Zero replays at full speed.
    pub delay_ms: u64,
    /// Deep-hardening Stage 4: when set, the chat-completions door demands this exact Bearer token
    /// on the `Authorization` header and answers 401 to anything else, so an external-profile
    /// launch path is verified end to end instead of trusted.
    pub require_bearer: Option<String>,
}

impl Default for MockPlan {
    fn default() -> Self {
        MockPlan {
            scripts: vec![String::from("the mock engine is up; this completion is a scripted replay, not a real model")],
            cycle: false,
            delay_ms: 0,
            require_bearer: None,
        }
    }
}

/// Read the replay plan out of a run config. `None` for any config that is not a mock config, so a
/// real start can never be handed replay options. The scripts come from the config's own `script`
/// key (a string or a list) and, for configs written in the worker's day, from the `--script`
/// family inside `args`; the direct keys win when both are present.
pub fn plan_from_config(cfg: &Value) -> Option<MockPlan> {
    if !is_mock_config(cfg) {
        return None;
    }
    let mut scripts: Vec<String> = Vec::new();
    match &cfg["script"] {
        Value::String(s) => scripts.push(s.clone()),
        Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    scripts.push(s.to_string());
                }
            }
        }
        _ => {}
    }
    let mut cycle = cfg["scriptCycle"].as_bool().unwrap_or(false);
    let mut delay_ms = cfg["scriptDelay"].as_f64().map(|secs| (secs * 1000.0).max(0.0) as u64).unwrap_or(0);
    // The worker-era spelling: `--script`, `--script-cycle` and `--script-delay` inside `args`.
    // A value rides with its flag; a bare flag keeps only itself.
    let raw = cfg["args"].as_array().cloned().unwrap_or_default();
    let mut i = 0;
    while i < raw.len() {
        let flag = raw[i].as_str().unwrap_or("");
        match flag {
            "--script" => {
                if i + 1 < raw.len() {
                    if let Some(s) = raw[i + 1].as_str() {
                        scripts.push(s.to_string());
                    }
                    i += 1;
                }
            }
            "--script-cycle" => cycle = true,
            "--script-delay" => {
                if i + 1 < raw.len() {
                    if let Some(s) = raw[i + 1].as_str() {
                        if let Ok(secs) = s.parse::<f64>() {
                            delay_ms = (secs * 1000.0).max(0.0) as u64;
                        }
                    }
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if scripts.is_empty() {
        scripts = MockPlan::default().scripts;
    }
    let require_bearer = cfg["requireBearer"].as_str().map(str::to_string).filter(|s| !s.is_empty());
    Some(MockPlan { scripts, cycle, delay_ms, require_bearer })
}

/// Deep-hardening Stage 4: one structured replay step. A script that parses as a JSON object with
/// any of the keys below is a step, not prose: `reasoning` streams on the reasoning channel,
/// `content` streams on the answer channel, `tool_calls` emits OpenAI-shaped call deltas and
/// closes on `tool_calls`, and `failAfter` cuts the stream after that many content chunks - the
/// simulated mid-stream failure a recovery path has to survive.
pub struct ScriptStep {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<(String, String)>,
    pub fail_after_chunks: Option<usize>,
}

/// Parse one scripted completion as a structured step. Prose (anything that is not a JSON object
/// carrying one of the step keys) yields `None`, and the plain replay path answers it as before.
pub fn parse_script(script: &str) -> Option<ScriptStep> {
    let trimmed = script.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let value: Value = serde_json::from_str(trimmed).ok()?;
    let obj = value.as_object()?;
    let has_step_key = obj.contains_key("reasoning")
        || obj.contains_key("content")
        || obj.contains_key("tool_calls")
        || obj.contains_key("failAfter");
    if !has_step_key {
        return None;
    }
    let tool_calls = obj
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .map(|calls| {
            calls
                .iter()
                .map(|call| {
                    let name = call["function"]["name"].as_str()
                        .or_else(|| call["name"].as_str())
                        .unwrap_or("")
                        .to_string();
                    let args = call["function"]["arguments"].as_str()
                        .or_else(|| call["arguments"].as_str())
                        .unwrap_or("")
                        .to_string();
                    (name, args)
                })
                .collect()
        })
        .unwrap_or_default();
    Some(ScriptStep {
        reasoning: obj.get("reasoning").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        content: obj.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        tool_calls,
        fail_after_chunks: obj.get("failAfter").and_then(|v| v.as_u64()).map(|n| n as usize),
    })
}

/// Split one scripted completion into the content chunks a stream paints: the words, in order,
/// each after the first carrying its leading space. Re-joining the chunks reproduces the script
/// with single spaces, which is what the SSE deltas of a real server look like on the wire.
pub fn content_chunks(script: &str) -> Vec<String> {
    let words: Vec<&str> = script.split_whitespace().collect();
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    for (i, word) in words.iter().enumerate() {
        out.push(if i == 0 { word.to_string() } else { format!(" {word}") });
    }
    out
}

/// The replay state one mock server holds: which script the next request takes, the pacing, and the
/// generation flag the abort door flips. Shared across connection threads behind one mutex, exactly
/// like the worker's engine was: one request at a time reads the next script, and the turn counter
/// moves with every request.
pub struct MockReplay {
    scripts: Vec<String>,
    cycle: bool,
    delay_ms: u64,
    turns: u64,
    require_bearer: Option<String>,
    /// Block 2: true while a streamed completion is being replayed. The abort door flips it false,
    /// and every chunk loop checks it between frames, so a Stop during a mock turn really does cut
    /// the stream mid-flight - the same contract the real engine's /api/abort keeps.
    generating: bool,
}

impl MockReplay {
    pub fn new(plan: &MockPlan) -> Self {
        MockReplay {
            scripts: plan.scripts.clone(),
            cycle: plan.cycle,
            delay_ms: plan.delay_ms,
            turns: 0,
            require_bearer: plan.require_bearer.clone(),
            generating: false,
        }
    }

    /// The pause between streamed chunks, in milliseconds.
    pub fn delay_ms(&self) -> u64 {
        self.delay_ms
    }

    /// The Bearer token this mock demands on the chat-completions door, when it demands one.
    pub fn require_bearer(&self) -> Option<String> {
        self.require_bearer.clone()
    }

    /// Whether a streamed completion is being replayed right now.
    pub fn generating(&self) -> bool {
        self.generating
    }

    /// Set the generation flag. The abort door clears it; the chat door raises it when a stream opens.
    pub fn set_generating(&mut self, on: bool) {
        self.generating = on;
    }

    /// The abort answer: how many in-flight requests this mock cut. One replay at a time exists, so
    /// the count is 1 while generating and 0 at rest - the same shape the real engine's answer has.
    pub fn abort(&mut self) -> u64 {
        let was = self.generating;
        self.generating = false;
        if was { 1 } else { 0 }
    }

    /// The script the NEXT request takes, and the step the counter makes. With `cycle` the scripts
    /// repeat by position; without it the last one repeats, which is how a tool call followed by
    /// its answer keeps answering with the answer.
    pub fn next_script(&mut self) -> String {
        if self.scripts.is_empty() {
            return String::new();
        }
        let idx = if self.cycle {
            (self.turns as usize) % self.scripts.len()
        } else {
            (self.turns as usize).min(self.scripts.len() - 1)
        };
        let script = self.scripts[idx].clone();
        self.turns += 1;
        script
    }
}

/// The in-process mock server: one loopback listener, one accept thread, one thread per connection.
/// Dropping the server (or calling [`MockServer::shutdown`]) ends the listener and the port is
/// free again, which is what lets a restart rebind it.
pub struct MockServer {
    port: u16,
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
}

impl MockServer {
    /// Bind the mock listener and start serving. Port 0 lets the OS pick a free port; the bound
    /// figure is reported by [`MockServer::port`].
    pub fn spawn(port: u16, plan: MockPlan) -> Result<MockServer, String> {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .map_err(|e| format!("the mock engine could not bind 127.0.0.1:{port}: {e}"))?;
        let bound = listener
            .local_addr()
            .map_err(|e| format!("the mock engine could not read its bound address: {e}"))?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(MockReplay::new(&plan)));
        let flag = shutdown.clone();
        // The accept thread is detached: it lives as long as the listener, and dropping the
        // `MockServer` (or calling `shutdown`) ends it. No handle is kept, because nothing here
        // ever joins it - a connection thread already serving finishes on its own.
        let spawned = std::thread::Builder::new()
            .name(String::from("unstrata-mock"))
            .spawn(move || {
                for incoming in listener.incoming() {
                    // The flag is checked on every wake, including the wake a shutdown connect
                    // leaves behind: one accepted connection ends the loop without being served.
                    if flag.load(Ordering::Relaxed) {
                        break;
                    }
                    match incoming {
                        Ok(stream) => {
                            let st = state.clone();
                            let _ = std::thread::Builder::new()
                                .name(String::from("unstrata-mock-conn"))
                                .spawn(move || serve_connection(stream, st));
                        }
                        Err(_) => break,
                    }
                }
            });
        if spawned.is_err() {
            return Err(String::from("the mock engine thread could not start on this machine"));
        }
        Ok(MockServer {
            port: bound.port(),
            addr: bound,
            shutdown,
        })
    }

    /// The port this server actually bound: the asked-for port, or the OS-picked one for port 0.
    /// The raise logs it and the sidecar carries it, so this is the figure every door reads.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// End the listener: set the flag and land one loopback connect in the backlog, so the accept
    /// loop wakes, sees the flag and exits, and the port is free for the next raise. The connection
    /// threads already serving finish on their own; nothing is cut mid-response.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(250));
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Serve one connection: read the request, dispatch on the path, answer. The mock speaks just
/// enough HTTP/1.1 for the lifecycle - headers, a Content-Length body, and either a JSON answer
/// or a Server-Sent-Events stream.
fn serve_connection(mut stream: TcpStream, state: Arc<Mutex<MockReplay>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    // The header block ends at the first blank line; everything after it is the body.
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return,
        }
        // A header block past 64 KiB is not a request this mock serves.
        if buf.len() > 65_536 {
            return;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut content_length = 0usize;
    let mut authorization = String::new();
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            } else if k.trim().eq_ignore_ascii_case("authorization") {
                authorization = v.trim().to_string();
            }
        }
    }
    while buf.len().saturating_sub(header_end) < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
        if buf.len() > 16 * 1024 * 1024 {
            break;
        }
    }
    let body: Vec<u8> = if buf.len() >= header_end + content_length {
        buf[header_end..header_end + content_length].to_vec()
    } else {
        Vec::new()
    };
    let request_line = head.lines().next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    if method == "GET" && (path.starts_with("/health") || path == "/") {
        let body = json!({ "status": "ok", "mock": true });
        let _ = write_response(&mut stream, "200 OK", "application/json", body.to_string().as_bytes());
        return;
    }
    if method == "GET" && path.starts_with("/v1/models") {
        let body = json!({
            "object": "list",
            "data": [ { "id": "mock-script", "object": "model", "created": 0u64, "owned_by": "unstrata-mock" } ]
        });
        let _ = write_response(&mut stream, "200 OK", "application/json", body.to_string().as_bytes());
        return;
    }
    if method == "POST" && path.starts_with("/v1/chat/completions") {
        // Deep-hardening Stage 4: the Bearer gate. When the plan demands a token, anything that
        // does not carry exactly `Authorization: Bearer <token>` is refused with 401 before the
        // body is even parsed, so an external-profile launch path proves its header end to end.
        let demanded = state.lock().map(|g| g.require_bearer()).unwrap_or(None);
        if let Some(want) = demanded {
            if authorization != format!("Bearer {want}") {
                let body = json!({
                    "error": { "message": "the mock engine demands the profile's Bearer token", "type": "authentication_error" }
                });
                let _ = write_response(&mut stream, "401 Unauthorized", "application/json", body.to_string().as_bytes());
                return;
            }
        }
        let ask: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
        let want_stream = ask["stream"].as_bool().unwrap_or(false);
        let script = state.lock().map(|mut g| g.next_script()).unwrap_or_default();
        let delay_ms = state.lock().map(|g| g.delay_ms()).unwrap_or(0);
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        // Deep-hardening Stage 4: a structured step replays reasoning, tool calls and a simulated
        // mid-stream failure; prose replays exactly as before.
        let step = parse_script(&script);
        let answer_text: String = match &step {
            Some(s) => s.content.clone(),
            None => script.clone(),
        };
        if want_stream {
            // Block 2: the generation flag rides the stream. Every chunk loop below checks it between
            // frames, and the guard clears it on every exit, so the abort door really does cut a mock
            // turn mid-flight - the contract the real engine's /api/abort keeps.
            let _gen = GenGuard(state.clone());
            if let Ok(mut g) = state.lock() {
                g.set_generating(true);
            }
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            );
            /* Block 4: the clock the closing timings block reads. The rates the mock prints are its
               OWN measured pacing - chunks written over the wall time they actually took - never a
               figure invented beside the replay, so the footer and the head strip verify the same
               engine-counter path a real llama-server rides. */
            let stream_t0 = std::time::Instant::now();
            let mut content_frames = 0usize;
            let cut = match &step {
                Some(s) => {
                    for text in content_chunks(&s.reasoning) {
                        if !stream_still_generating(&state) {
                            let _ = stream.shutdown(std::net::Shutdown::Write);
                            return;
                        }
                        let frame = json!({
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "mock",
                            "choices": [ {
                                "index": 0u64,
                                "delta": { "role": "assistant", "reasoning_content": text },
                                "finish_reason": Value::Null
                            } ]
                        });
                        let _ = stream.write_all(format!("data: {frame}\r\n\r\n").as_bytes());
                        let _ = stream.flush();
                        if delay_ms > 0 {
                            std::thread::sleep(Duration::from_millis(delay_ms));
                        }
                    }
                    if !s.tool_calls.is_empty() {
                        for (i, (name, args)) in s.tool_calls.iter().enumerate() {
                            let frame = json!({
                                "id": "chatcmpl-mock",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": "mock",
                                "choices": [ {
                                    "index": 0u64,
                                    "delta": { "tool_calls": [ { "index": i as u64, "function": { "name": name, "arguments": args } } ] },
                                    "finish_reason": Value::Null
                                } ]
                            });
                            let _ = stream.write_all(format!("data: {frame}\r\n\r\n").as_bytes());
                            let _ = stream.flush();
                        }
                        let finish = json!({
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "mock",
                            "choices": [ { "index": 0u64, "delta": {}, "finish_reason": "tool_calls" } ]
                        });
                        let usage_chunk = json!({
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "mock",
                            "choices": [],
                            "usage": { "prompt_tokens": 0u64, "completion_tokens": 0u64, "total_tokens": 0u64 }
                        });
                        let _ = stream.write_all(format!("data: {finish}\r\n\r\ndata: {usage_chunk}\r\n\r\ndata: [DONE]\r\n\r\n").as_bytes());
                        let _ = stream.flush();
                        let _ = stream.shutdown(std::net::Shutdown::Write);
                        return;
                    }
                    s.fail_after_chunks
                }
                None => None,
            };
            for text in content_chunks(&answer_text) {
                // Block 2: the abort door cuts the stream between frames. The guard clears the flag
                // on this early return, exactly as it does on every other exit.
                if !stream_still_generating(&state) {
                    let _ = stream.shutdown(std::net::Shutdown::Write);
                    return;
                }
                // The simulated mid-stream failure: after the promised chunks the stream simply
                // ends - no finish frame, no DONE, exactly like a worker that died mid-answer.
                if let Some(limit) = cut {
                    if content_frames >= limit {
                        let _ = stream.shutdown(std::net::Shutdown::Write);
                        return;
                    }
                }
                let frame = json!({
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": "mock",
                    "choices": [ {
                        "index": 0u64,
                        "delta": { "role": "assistant", "content": text },
                        "finish_reason": Value::Null
                    } ]
                });
                let _ = stream.write_all(format!("data: {frame}\r\n\r\n").as_bytes());
                let _ = stream.flush();
                content_frames += 1;
                if delay_ms > 0 {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
            }
            let finish = json!({
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "created": created,
                "model": "mock",
                "choices": [ {
                    "index": 0u64,
                    "delta": {},
                    "finish_reason": "stop"
                } ]
            });
            // The usage rides the stream the way a real server sends it once the request asked for
            // it: a final chunk with an empty choices array. The host's ledger reads the stream's
            // usage chunk, so a scripted replay records the turn exactly like a real completion.
            // Block 4: the timings block beside it carries the mock's own measured pacing - the
            // chunks it wrote over the wall time they took - the shape llama.cpp prints, so the
            // footer's engine-rate path is exercised end to end. The prompt figures stay absent:
            // the mock counts no prompt tokens, and a ledger that reads none says so honestly.
            let predicted_n = content_frames as u64;
            let predicted_ms = stream_t0.elapsed().as_millis().max(1) as u64;
            let predicted_per_second = if predicted_n > 0 {
                (predicted_n as f64) / (predicted_ms as f64 / 1000.0)
            } else {
                0.0
            };
            let usage_chunk = json!({
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "created": created,
                "model": "mock",
                "choices": [],
                "usage": { "prompt_tokens": 0u64, "completion_tokens": predicted_n, "total_tokens": predicted_n },
                "timings": {
                    "cache_n": 0u64,
                    "predicted_n": predicted_n,
                    "predicted_ms": predicted_ms,
                    "predicted_per_second": (predicted_per_second * 100.0).round() / 100.0
                }
            });
            let _ = stream.write_all(format!("data: {finish}\r\n\r\ndata: {usage_chunk}\r\n\r\ndata: [DONE]\r\n\r\n").as_bytes());
            let _ = stream.flush();
            let _ = stream.shutdown(std::net::Shutdown::Write);
            return;
        }
        // The non-streaming answer: a tool-call step carries the calls on the message, and a
        // reasoning step keeps its trace beside the answer under the key the host reads.
        let message = match &step {
            Some(s) if !s.tool_calls.is_empty() => {
                let calls: Vec<Value> = s
                    .tool_calls
                    .iter()
                    .enumerate()
                    .map(|(i, (name, args))| {
                        json!({
                            "id": format!("call_mock_{i}"),
                            "type": "function",
                            "function": { "name": name, "arguments": args }
                        })
                    })
                    .collect();
                json!({ "role": "assistant", "content": Value::Null, "tool_calls": calls })
            }
            Some(s) => {
                let mut msg = json!({ "role": "assistant", "content": s.content.as_str() });
                if !s.reasoning.is_empty() {
                    msg["reasoning_content"] = json!(s.reasoning.as_str());
                }
                msg
            }
            None => json!({ "role": "assistant", "content": script.as_str() }),
        };
        let finish_reason = match &step {
            Some(s) if !s.tool_calls.is_empty() => "tool_calls",
            _ => "stop",
        };
        let body = json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": created,
            "model": "mock",
            "choices": [ {
                "index": 0u64,
                "message": message,
                "finish_reason": finish_reason
            } ],
            "usage": { "prompt_tokens": 0u64, "completion_tokens": content_chunks(&answer_text).len() as u64, "total_tokens": 0u64 }
        });
        let _ = write_response(&mut stream, "200 OK", "application/json", body.to_string().as_bytes());
        return;
    }
    if method == "POST" && path.starts_with("/api/abort") {
        // Block 2: the abort door the host's Stop calls. It clears the generation flag (the chunk
        // loops see it on their next frame and cut) and answers with the cancelled count, the same
        // shape the real engine's /api/abort keeps.
        let cancelled = state.lock().map(|mut g| g.abort()).unwrap_or(0);
        let body = json!({ "cancelled": cancelled });
        let _ = write_response(&mut stream, "200 OK", "application/json", body.to_string().as_bytes());
        return;
    }
    let body = json!({
        "error": {
            "message": "the mock engine serves /health, /v1/models, /v1/chat/completions and /api/abort",
            "type": "not_found"
        }
    });
    let _ = write_response(&mut stream, "404 Not Found", "application/json", body.to_string().as_bytes());
}

/// Block 2: the generation guard. It raises the flag is NOT its job (the chat door raises it); its
/// job is to clear the flag on EVERY exit from a streamed completion - the normal end, the abort
/// cut, the simulated failure - so a later abort never finds a stale true.
struct GenGuard(Arc<Mutex<MockReplay>>);

impl Drop for GenGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = self.0.lock() {
            g.set_generating(false);
        }
    }
}

/// Whether the mock is still replaying a generation. A mutex that cannot be locked reads as
/// "still generating" so a transient lock never silently cuts a healthy stream.
fn stream_still_generating(state: &Arc<Mutex<MockReplay>>) -> bool {
    state.lock().map(|g| g.generating()).unwrap_or(true)
}

/// One whole JSON response with a `Connection: close` tail.
fn write_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) -> std::io::Result<()> {
    stream.write_all(format!("HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

/// The index just past the blank line that ends the header block, on either line ending.
fn find_header_end(buf: &[u8]) -> Option<usize> {
    if let Some(pos) = find_slice(buf, b"\r\n\r\n") {
        return Some(pos + 4);
    }
    if let Some(pos) = find_slice(buf, b"\n\n") {
        return Some(pos + 2);
    }
    None
}

fn find_slice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One raw HTTP exchange against a bound mock server: send the request, read the whole answer.
    fn exchange(port: u16, request: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the mock server is listening");
        stream.write_all(request.as_bytes()).expect("the request is written");
        stream.flush().ok();
        let mut out = String::new();
        stream.read_to_string(&mut out).expect("the answer is read");
        out
    }

    #[test]
    fn the_plan_is_read_from_the_config_and_only_for_a_mock_mode() {
        // The worker-era spelling inside args, with the value riding its flag.
        let cfg = serde_json::json!({
            "engineMode": "mock",
            "args": ["--pack", "packs/x", "--native", "w.gguf", "--script", "first", "--script", "second", "--script-delay", "0.05", "--script-cycle"]
        });
        let plan = plan_from_config(&cfg).expect("a mock config yields a plan");
        assert_eq!(plan.scripts, vec!["first".to_string(), "second".to_string()], "every --script keeps its value");
        assert!(plan.cycle, "the bare --script-cycle is read");
        assert_eq!(plan.delay_ms, 50, "0.05 seconds per token is 50 milliseconds");
        // A real config never yields a plan, whatever its args carry.
        let real = serde_json::json!({ "engineMode": "embedded", "args": ["--script", "x"] });
        assert!(plan_from_config(&real).is_none(), "a real config is never handed a replay plan");
        // A mock config that names no script at all still replays the default sentence.
        let bare = serde_json::json!({ "engineMode": "mock", "args": [] });
        let plan = plan_from_config(&bare).expect("a silent mock still replays");
        assert_eq!(plan.scripts.len(), 1, "the default script stands in");
        // The direct keys win over the args spelling.
        let direct = serde_json::json!({
            "engineMode": "mock",
            "args": ["--script", "from-args"],
            "script": ["from-key"],
            "scriptCycle": true,
            "scriptDelay": 0.25
        });
        let plan = plan_from_config(&direct).expect("the direct keys yield a plan");
        assert_eq!(plan.scripts, vec!["from-key".to_string(), "from-args".to_string()], "the key's script rides first");
        assert_eq!(plan.delay_ms, 250);
    }

    #[test]
    fn the_replay_advances_per_request_and_cycles_when_asked() {
        let plan = MockPlan { scripts: vec![String::from("one"), String::from("two"), String::from("three")], cycle: false, delay_ms: 0, require_bearer: None };
        let mut replay = MockReplay::new(&plan);
        assert_eq!(replay.next_script(), "one");
        assert_eq!(replay.next_script(), "two");
        assert_eq!(replay.next_script(), "three");
        assert_eq!(replay.next_script(), "three", "without cycle the last script repeats");

        let cycled = MockPlan { scripts: vec![String::from("a"), String::from("b")], cycle: true, delay_ms: 7, require_bearer: None };
        let mut replay = MockReplay::new(&cycled);
        assert_eq!(replay.next_script(), "a");
        assert_eq!(replay.next_script(), "b");
        assert_eq!(replay.next_script(), "a", "with cycle the scripts repeat by position");
        assert_eq!(replay.delay_ms(), 7, "the pacing rides with the replay");
    }

    #[test]
    fn the_chunks_rejoin_to_the_script_with_single_spaces() {
        let chunks = content_chunks("hello  world\nagain");
        assert_eq!(chunks, vec!["hello".to_string(), " world".to_string(), " again".to_string()]);
        let joined: String = chunks.concat();
        assert_eq!(joined, "hello world again");
        assert!(content_chunks("").is_empty(), "an empty script streams nothing");
    }

    #[test]
    fn the_mock_server_answers_health_models_and_a_scripted_completion() {
        let plan = MockPlan { scripts: vec![String::from("alpha beta"), String::from("gamma")], cycle: false, delay_ms: 0, require_bearer: None };
        let server = MockServer::spawn(0, plan).expect("the mock server binds an OS-picked port");
        let port = server.port();
        assert!(port > 0, "an OS-picked port is reported back");

        // Health: the poll every lifecycle waits on.
        let health = exchange(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200"), "health answers: {health}");
        assert!(health.contains("\"status\"") && health.contains("ok"), "the health body says ok: {health}");

        // The model list.
        let models = exchange(port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        assert!(models.contains("mock-script"), "the model list names the scripted model: {models}");

        // A whole completion: the first script, verbatim.
        let ask = serde_json::json!({ "model": "mock", "messages": [ { "role": "user", "content": "hi" } ] }).to_string();
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ask}", ask.len());
        let answer = exchange(port, &req);
        assert!(answer.contains("alpha beta"), "the first request replays the first script: {answer}");

        // The second request takes the second script: the turn counter moved.
        let answer = exchange(port, &req);
        assert!(answer.contains("gamma") && !answer.contains("alpha"), "the second request replays the second script: {answer}");

        // The stream shape: delta frames, then the finish frame, then DONE.
        let stream_ask = serde_json::json!({ "model": "mock", "stream": true }).to_string();
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{stream_ask}", stream_ask.len());
        let sse = exchange(port, &req);
        assert!(sse.contains("text/event-stream"), "the stream answer is an SSE body: {sse}");
        assert!(sse.contains("data: ") && sse.contains("chat.completion.chunk"), "the deltas are OpenAI chunks: {sse}");
        assert!(sse.contains("\"finish_reason\":\"stop\""), "the stream ends on the stop frame: {sse}");
        assert!(sse.contains("data: [DONE]"), "and closes with DONE: {sse}");
        // The usage rides the stream the way a real server sends it: the host's ledger reads the
        // stream's usage chunk, so a scripted replay records the turn like a real completion.
        assert!(sse.contains("\"usage\""), "the stream carries a usage chunk: {sse}");
        assert!(sse.contains("\"choices\":[]"), "and it is the empty-choices shape the spec names: {sse}");
        // The third request repeats the last script, the worker's own rule.
        let answer = exchange(port, &req.replace("\"stream\":true", "\"stream\":false"));
        assert!(answer.contains("gamma"), "the stream request still advanced the turn: {answer}");

        // An unknown path is a named 404, never a hang.
        let missing = exchange(port, "GET /nope HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        assert!(missing.starts_with("HTTP/1.1 404"), "an unknown path is answered: {missing}");

        // Shutdown frees the port: the listener dies and the next bind lands.
        server.shutdown();
        let freed = (0..50).any(|_| {
            std::thread::sleep(Duration::from_millis(20));
            TcpListener::bind(("127.0.0.1", port)).is_ok()
        });
        assert!(freed, "the port is free again after the shutdown");
    }

    #[test]
    fn the_shutdown_ends_the_listener_promptly_and_never_hangs() {
        // The wake connect the shutdown lands must not be served as a completion, and the call
        // itself must return at once: a lifecycle that stops the engine cannot wait on a wedge.
        let server = MockServer::spawn(0, MockPlan::default()).expect("bind");
        let port = server.port();
        let at = std::time::Instant::now();
        server.shutdown();
        assert!(at.elapsed() < Duration::from_millis(500), "the shutdown call itself returned at once");
        let freed = (0..100).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            TcpListener::bind(("127.0.0.1", port)).is_ok()
        });
        assert!(freed, "the listener died within a second of the shutdown");
    }

    #[test]
    fn dropping_the_server_frees_the_port_without_an_explicit_shutdown() {
        let server = MockServer::spawn(0, MockPlan::default()).expect("bind");
        let port = server.port();
        drop(server);
        let freed = (0..50).any(|_| {
            std::thread::sleep(Duration::from_millis(20));
            TcpListener::bind(("127.0.0.1", port)).is_ok()
        });
        assert!(freed, "the drop ends the listener like the explicit shutdown");
    }

    // ---------- Deep-hardening Stage 4: deterministic E2E scenarios ----------

    /// One POST to the mock's chat door, carrying an optional Bearer token, with the answer read
    /// whole. The request builder every scenario below shares.
    fn chat_post(port: u16, ask: &Value, bearer: Option<&str>, stream: bool) -> String {
        let mut ask_value = ask.clone();
        if stream && ask_value.get("stream").is_none() {
            ask_value["stream"] = json!(true);
        }
        let body = ask_value.to_string();
        let mut req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        );
        if let Some(token) = bearer {
            req.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        req.push_str(&format!("Connection: close\r\n\r\n{body}"));
        exchange(port, &req)
    }

    /// The SSE data lines of a raw answer, in order.
    fn sse_lines(answer: &str) -> Vec<Value> {
        answer
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|payload| *payload != "[DONE]")
            .filter_map(|payload| serde_json::from_str::<Value>(payload).ok())
            .collect()
    }

    #[test]
    fn the_mock_replays_a_tool_call_then_the_final_answer() {
        // Scenario 1: the assistant emits a tool call, the host executes a safe local tool, and
        // the second loop synthesizes the final answer. The tool argument names a file inside a
        // temp folder; the host's "execution" is the id guard plus a read of that file, and the
        // result rides back as the tool message the second request carries.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mocktool-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("note.txt"), "the safe local tool result").unwrap();
        let tool_step = json!({
            "tool_calls": [ { "function": { "name": "read_file", "arguments": "{\"path\":\"note.txt\"}" } } ]
        });
        let plan = MockPlan {
            scripts: vec![tool_step.to_string(), String::from("the final synthesized answer")],
            cycle: false,
            delay_ms: 0,
            require_bearer: None,
        };
        let server = MockServer::spawn(0, plan).expect("bind");
        let port = server.port();

        // Loop one: the answer is a tool call, and the finish reason says so.
        let ask = json!({ "model": "mock", "messages": [ { "role": "user", "content": "read the note" } ] });
        let answer = chat_post(port, &ask, None, false);
        assert!(answer.contains("\"finish_reason\":\"tool_calls\""), "the turn closes on tool_calls: {answer}");
        let call_name = answer.split("\"name\":\"").nth(1).and_then(|s| s.split('"').next()).unwrap_or("").to_string();
        assert_eq!(call_name, "read_file", "the call names the tool");

        // The host executes the safe local tool: the path passes the id guard and lands in the
        // temp folder, and the read result is what the transcript records.
        let requested_path = "note.txt";
        let safe = crate::compat::safe_id(requested_path).expect("the tool path passes the id guard");
        let tool_output = std::fs::read_to_string(dir.join(&safe)).expect("the safe local tool reads its file");

        // Loop two: the tool result rides back and the second script is the final answer.
        let ask2 = json!({
            "model": "mock",
            "messages": [
                { "role": "user", "content": "read the note" },
                { "role": "assistant", "content": Value::Null, "tool_calls": [ { "id": "call_mock_0", "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":\"note.txt\"}" } } ] },
                { "role": "tool", "tool_call_id": "call_mock_0", "content": tool_output }
            ]
        });
        let answer2 = chat_post(port, &ask2, None, false);
        assert!(answer2.contains("the final synthesized answer"), "the second loop answers: {answer2}");
        assert!(answer2.contains("\"finish_reason\":\"stop\""), "the turn closes on stop: {answer2}");

        server.shutdown();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_reasoning_channel_streams_separate_from_the_final_answer() {
        // Scenario 2: reasoning deltas ride on reasoning_content and never mix into the answer.
        let step = json!({
            "reasoning": "first thought second thought",
            "content": "the final answer words"
        });
        let plan = MockPlan { scripts: vec![step.to_string()], cycle: false, delay_ms: 0, require_bearer: None };
        let server = MockServer::spawn(0, plan).expect("bind");
        let port = server.port();
        let ask = json!({ "model": "mock", "messages": [ { "role": "user", "content": "think then answer" } ] });
        let answer = chat_post(port, &ask, None, true);
        let frames = sse_lines(&answer);
        let reasoning_seen: Vec<String> = frames
            .iter()
            .filter_map(|f| f["choices"][0]["delta"]["reasoning_content"].as_str().map(String::from))
            .collect();
        let content_seen: Vec<String> = frames
            .iter()
            .filter_map(|f| f["choices"][0]["delta"]["content"].as_str().map(String::from))
            .collect();
        assert!(!reasoning_seen.is_empty(), "the reasoning channel streamed: {answer}");
        assert!(!content_seen.is_empty(), "the answer streamed: {answer}");
        assert_eq!(reasoning_seen.concat(), "first thought second thought", "the reasoning re-joins verbatim");
        assert_eq!(content_seen.concat(), "the final answer words", "the answer re-joins verbatim");
        // The host's own frame reader keeps the two channels apart end to end.
        let mut buf: String = answer
            .lines()
            .filter(|line| line.starts_with("data: "))
            .map(|line| format!("{line}\n"))
            .collect();
        let mut tokens: u64 = 0;
        let mut finished = false;
        let mut end = crate::api::prompt::TurnEnd::default();
        let mut guard = crate::engine::mtp::DeltaGuard { held: String::new(), stopped: false };
        let mut think = crate::api::think_loop::ThinkWatch::fresh();
        let drained = crate::api::prompt::drain_frames(&mut buf, &mut tokens, &mut finished, &[], &mut guard, &mut think, &mut end);
        // The bubble's delta frames carry the answer alone; the reasoning rides its own frames.
        assert!(drained.contains("\"type\":\"reasoning\""), "the reasoning rides its own frames: {drained}");
        for line in drained.lines() {
            if line.contains("\"type\":\"delta\"") {
                assert!(!line.contains("first thought"), "the answer frames never carry the reasoning: {line}");
                assert!(line.contains("the final answer"), "the answer rides in the delta frames: {line}");
            }
        }
        assert!(finished, "the healed stream still closes the turn");
        server.shutdown();
    }

    #[test]
    fn a_mid_stream_failure_cuts_the_stream_and_the_next_request_recovers() {
        // Scenario 3: the stream dies after two content chunks - no finish frame, no DONE - and
        // the next request answers normally. The persisted transcript keeps both halves intact:
        // every row of the session file still parses after the failure and the recovery are saved.
        let step = json!({ "content": "one two three four five", "failAfter": 2 });
        let plan = MockPlan {
            scripts: vec![step.to_string(), String::from("the recovered answer")],
            cycle: false,
            delay_ms: 0,
            require_bearer: None,
        };
        let server = MockServer::spawn(0, plan).expect("bind");
        let port = server.port();
        let ask = json!({ "model": "mock", "messages": [ { "role": "user", "content": "count for me" } ] });

        // The failed stream: exactly the promised chunks, then a clean cut.
        let torn = chat_post(port, &ask, None, true);
        let frames = sse_lines(&torn);
        let content_frames: Vec<&str> = frames
            .iter()
            .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(content_frames.len(), 2, "the stream cut after the promised chunks: {torn}");
        assert!(!torn.contains("[DONE]"), "a torn stream never closes with DONE");
        // The delta frames carry `"finish_reason":null`; what a torn stream must never hold is a
        // CLOSING frame - the finish the client reads as "the answer ended by itself".
        assert!(!torn.contains("\"finish_reason\":\"stop\""), "a torn stream carries no closing frame");
        assert!(!torn.contains("three"), "the chunks after the cut never arrive");

        // The recovered stream: the next script answers whole. The words ride in separate delta
        // frames, so the check re-joins them the way the window reads them.
        let healed = chat_post(port, &ask, None, true);
        assert!(healed.contains("[DONE]"), "the recovered stream closes whole: {healed}");
        let healed_text: String = sse_lines(&healed)
            .iter()
            .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(healed_text, "the recovered answer", "the next request recovers whole: {healed}");

        // The persisted history survives: the partial turn and the recovered turn both save, and
        // every row of the file on disk still parses.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mockfail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        let partial = json!({ "role": "assistant", "content": "one two" });
        let save1 = crate::compat::save_session(
            json!({ "id": "chat-torn", "title": "Torn", "messages": [ { "role": "user", "content": "count for me" }, partial ] }),
            &state,
        );
        assert!(matches!(save1, crate::compat::Reply::Json(ref v, _) if v["written"].as_bool() == Some(true)), "the partial turn saved");
        let healed_row = json!({ "role": "assistant", "content": "one two the recovered answer" });
        let save2 = crate::compat::save_session(
            json!({
                "id": "chat-torn",
                "title": "Torn",
                "messages": [ { "role": "user", "content": "count for me" }, healed_row ]
            }),
            &state,
        );
        assert!(matches!(save2, crate::compat::Reply::Json(ref v, _) if v["written"].as_bool() == Some(true)), "the recovered turn saved");
        let listed = crate::compat::sessions(&state);
        let row = listed["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"].as_str() == Some("chat-torn"))
            .expect("the torn session is listed");
        let raw = std::fs::read_to_string(row["path"].as_str().unwrap()).expect("the session file reads");
        for line in raw.lines() {
            assert!(serde_json::from_str::<Value>(line).is_ok(), "every row of the file still parses: {line}");
        }
        server.shutdown();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_bearer_gate_admits_only_the_profiles_key() {
        // Scenario 4a: the external profile's key is the only token the door admits.
        let plan = MockPlan {
            scripts: vec![String::from("gated answer")],
            cycle: false,
            delay_ms: 0,
            require_bearer: Some(String::from("profile-key-1")),
        };
        let server = MockServer::spawn(0, plan).expect("bind");
        let port = server.port();
        let ask = json!({ "model": "mock", "messages": [ { "role": "user", "content": "hi" } ] });
        let no_header = chat_post(port, &ask, None, false);
        assert!(no_header.starts_with("HTTP/1.1 401"), "a request without the key is refused: {no_header}");
        let wrong = chat_post(port, &ask, Some("wrong-key"), false);
        assert!(wrong.starts_with("HTTP/1.1 401"), "a wrong key is refused: {wrong}");
        let right = chat_post(port, &ask, Some("profile-key-1"), false);
        assert!(right.contains("gated answer"), "the profile's key admits the request: {right}");
        server.shutdown();
    }

    #[test]
    fn the_sanitized_external_body_rides_to_the_mock_with_its_bearer() {
        // Scenario 4b: the StrictOpenAi allow-list strips every host-only key, and the sanitized
        // body reaches the endpoint whole under its Bearer header.
        let plan = MockPlan {
            scripts: vec![String::from("external answer")],
            cycle: false,
            delay_ms: 0,
            require_bearer: Some(String::from("ext-key")),
        };
        let server = MockServer::spawn(0, plan).expect("bind");
        let port = server.port();
        let mut payload = json!({
            "model": "external-model",
            "messages": [ { "role": "user", "content": "hi" } ],
            "stream": false,
            "temperature": 0.4,
            "min_p": 0.05,
            "cache_prompt": true,
            "strict_english": true,
            "memoriesEnabled": false,
            "ephemeral": "a status line"
        });
        crate::api::strict_openai::sanitize(&mut payload);
        for key in ["min_p", "cache_prompt", "strict_english", "memoriesEnabled", "ephemeral"] {
            assert!(payload.get(key).is_none(), "the host-only key {key} never rides to an external endpoint");
        }
        let answer = chat_post(port, &payload, Some("ext-key"), false);
        assert!(answer.contains("external answer"), "the sanitized body is answered: {answer}");
        server.shutdown();
    }
}