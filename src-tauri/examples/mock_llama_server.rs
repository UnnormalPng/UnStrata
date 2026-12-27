//! The test-only mock engine for the integration pipeline test (Stage 9.5b).
//!
//! This is an `example` target: `cargo build` never builds it and nothing ever copies it into
//! Release\. It exists so the in-crate integration test can raise a real process through the real
//! Win32 CreateProcessW + Job Object path, hand it the real planner's argv, and talk real TCP and
//! Server-Sent Events to it - every link of the raise pipeline, exercised against a binary that
//! streams realistic OpenAI chunks instead of loading weights.
//!
//! It mirrors the two behaviours the production raise depends on:
//! * the CLI argv is validated the way the real llama-server validates it - exit 1 with a stderr
//!   sentence on an unknown flag, a `--moe-cache-cpu-share` outside the 0 to 1 range the help page
//!   declares, or a `-m` model file that is not on disk;
//! * a real localhost TCP port is bound and `/health`, `/props`, `/v1/models` are served, and the
//!   chat route streams realistic OpenAI SSE chunks: reasoning_content, tool_calls, timings and
//!   the `[DONE]` sentinel.
//!
//! Std only, no crates, by design. The flag vocabulary below is a compact table of names and value
//! shapes - no help-page parsing lives here, because parsing help prose is exactly the brittle
//! class of bug this release fixed in Stage 9. The drift guard is the integration test itself: it
//! drives the REAL planner's argv (built from the golden help fixture) through this mock, so any
//! vocabulary divergence fails the test loudly.

use std::io::{BufRead, Write};
use std::net::TcpListener;
use std::path::Path;
use std::time::Duration;

/// The value shape a flag carries. The real pages declare exactly two shapes plus the bare switch;
/// the table records which one each known flag has.
#[derive(Clone, Copy)]
enum Shape {
    /// A bare switch: it takes no value.
    Bare,
    /// Takes a value of any shape (paths, patterns, mode words).
    Any,
    /// Takes a non-negative integer.
    Int,
    /// Takes a share from 0 to 1 - the real page's own contract for the MoE cache share.
    Share,
    /// Takes one word from a closed list, exactly as the page prints it.
    Word(&'static [&'static str]),
}

/// The flag vocabulary: the union of everything this release's planner can emit (each gated on the
/// binary's own help page) plus the real server's aliases. An unknown flag is a startup error, the
/// same door the real binary slams.
const KNOWN: &[(&str, Shape)] = &[
    ("-m", Shape::Any),
    ("--model", Shape::Any),
    ("--host", Shape::Any),
    ("--port", Shape::Int),
    ("-np", Shape::Int),
    ("--parallel", Shape::Int),
    ("-t", Shape::Int),
    ("--threads", Shape::Int),
    ("-tb", Shape::Int),
    ("--threads-batch", Shape::Int),
    ("-c", Shape::Int),
    ("--ctx-size", Shape::Int),
    ("-b", Shape::Int),
    ("--batch-size", Shape::Int),
    ("-ub", Shape::Int),
    ("--ubatch-size", Shape::Int),
    ("-ctk", Shape::Any),
    ("--cache-type-k", Shape::Any),
    ("-ctv", Shape::Any),
    ("--cache-type-v", Shape::Any),
    ("-fa", Shape::Word(&["on", "off", "auto"])),
    ("--flash-attn", Shape::Word(&["on", "off", "auto"])),
    ("--jinja", Shape::Bare),
    ("--reasoning-format", Shape::Word(&["none", "deepseek", "deepseek-legacy"])),
    ("-cram", Shape::Int),
    ("--cache-ram", Shape::Int),
    ("--cache-idle-slots", Shape::Bare),
    ("--no-cache-idle-slots", Shape::Bare),
    ("--moe-cache-mib", Shape::Int),
    ("--moe-cache-cpu-share", Shape::Share),
    ("-ot", Shape::Any),
    ("--override-tensor", Shape::Any),
    ("-lzm", Shape::Any),
    ("--lazy-mode", Shape::Any),
    ("-ngl", Shape::Int),
    ("--gpu-layers", Shape::Int),
    ("--n-gpu-layers", Shape::Int),
    ("-ctxcp", Shape::Int),
    ("--ctx-checkpoints", Shape::Int),
    ("--swa-checkpoints", Shape::Int),
    ("-cms", Shape::Int),
    ("--checkpoint-min-step", Shape::Int),
    ("-fit", Shape::Word(&["on", "off"])),
    ("--fit", Shape::Word(&["on", "off"])),
    ("-lm", Shape::Any),
    ("--load-mode", Shape::Any),
    ("-mm", Shape::Any),
    ("--mmproj", Shape::Any),
    ("--no-mmproj-offload", Shape::Bare),
    ("--no-mmap", Shape::Bare),
    ("--no-ui", Shape::Bare),
    ("--no-webui", Shape::Bare),
    ("--slots-endpoint-disable", Shape::Bare),
    ("--slot-save-path", Shape::Any),
    ("--api-key-file", Shape::Any),
    // The page names the draft argument and also prints that it has been removed; the mock
    // accepts the names the page carries so a Stage 9.7 test never trips on them, and the UI
    // must not wire them to a live control.
    ("--draft", Shape::Any),
    ("--draft-n", Shape::Any),
    ("--draft-max", Shape::Any),
];

/// The usage page this mock prints for --help. It names exactly the flags the release's planner
/// gates on, in the real page's shape - option lines at column 0, value hints after them, the one
/// closed list printed as `[on|off|auto]` - so the planner's help_supports and value-shape reads
/// find the same contracts they find on the real binary. It names nothing the planner does not ask
/// about, so a flag never implied here is never expected there.
const HELP_PAGE: &str = "\
usage: mock_llama_server [options]

-m,    --model FNAME                    model path to load
--host HOST                             ip addresses to listen on
--port PORT                             port to listen
-np,   --parallel N                     number of server slots
-t,    --threads N                      number of CPU threads
-tb,   --threads-batch N                number of threads during batch and prompt processing
-c,    --ctx-size N                     size of the prompt context
-b,    --batch-size N                   logical maximum batch size
-ub,   --ubatch-size N                  physical maximum batch size
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
--jinja                                 use jinja template engine for chat
-cram, --cache-ram N                    set the maximum cache size in MiB
--cache-idle-slots                      keep idle slots cached
--no-cache-idle-slots                   do not keep idle slots cached
-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM
--slot-save-path PATH                   path to save slot kv cache
--api-key-file FNAME                    path to file containing API keys
";

/// The real server's death sentence: one stderr line and exit 1.
fn fail(message: &str) -> ! {
    eprintln!("mock_llama_server: {message}");
    std::process::exit(1);
}

/// Validate the argv the way the real binary validates it, and answer the questions the server
/// needs: the port to bind, whether weights were named (-m) - the difference between the weightless
/// service and the weights tree - and the slot cache folder the launch named, if any.
fn validate(argv: &[String]) -> (u16, bool, Option<String>) {
    let mut port: u16 = 0;
    let mut model: Option<&str> = None;
    let mut slot_path: Option<String> = None;
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let (_, shape) = match KNOWN.iter().find(|(name, _)| *name == flag) {
            Some(entry) => entry,
            None => fail(&format!("unknown flag {flag}")),
        };
        if matches!(shape, Shape::Bare) {
            i += 1;
            continue;
        }
        let value = match argv.get(i + 1) {
            Some(v) => v.as_str(),
            None => fail(&format!("{flag} expects a value")),
        };
        match shape {
            Shape::Any | Shape::Bare => {}
            Shape::Int => {
                if value.parse::<u64>().is_err() {
                    fail(&format!("{flag} expects an integer, got {value}"));
                }
            }
            Shape::Share => {
                let n: f64 = value.parse().unwrap_or(f64::NAN);
                if !(n >= 0.0 && n <= 1.0) {
                    fail(&format!("{flag} expects a share from 0 to 1, got {value}"));
                }
            }
            Shape::Word(list) => {
                if !list.contains(&value) {
                    fail(&format!("{flag} expects one of {}, got {value}", list.join(", ")));
                }
            }
        }
        if flag == "--port" {
            port = value.parse::<u32>().unwrap_or(0) as u16;
        }
        if flag == "-m" || flag == "--model" {
            model = Some(value);
        }
        if flag == "--slot-save-path" {
            // The real server refuses a path it cannot create; the mock validates the same way so a
            // bad folder is a startup error here too, never a silent miss at save time.
            if std::fs::create_dir_all(value).is_err() {
                fail(&format!("could not create the slot save path {value}"));
            }
            slot_path = Some(value.to_string());
        }
        i += 2;
    }
    if let Some(path) = model {
        if !Path::new(path).is_file() {
            fail(&format!("model file not found: {path}"));
        }
    }
    (port, model.is_some(), slot_path)
}

fn respond(stream: &mut std::net::TcpStream, status: &str, content_type: &str, body: &str) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

/// The streaming route: realistic OpenAI SSE chunks, one per write, with a small pause between
/// them so the reader sees a stream and not a blob.
fn stream_sse(mut stream: std::net::TcpStream) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(head.as_bytes()).is_err() {
        return;
    }
    let chunks = [
        r#"data: {"id":"chatcmpl-mock","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"Weighing the question..."},"finish_reason":null}"#,
        r#"data: {"id":"chatcmpl-mock","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hello from the mock engine."},"finish_reason":null}"#,
        r#"data: {"id":"chatcmpl-mock","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_mock_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"weather\"}"}}]},"finish_reason":null}"#,
        r#"data: {"id":"chatcmpl-mock","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"timings":{"prompt_ms":1.5,"predicted_ms":42.0,"predicted_n":24}}"#,
        "data: [DONE]",
    ];
    for chunk in chunks {
        if stream.write_all(chunk.as_bytes()).is_err() || stream.write_all(b"\n\n").is_err() {
            return;
        }
        let _ = stream.flush();
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The serve loop: one request per connection, `Connection: close` throughout, which is exactly
/// what the test's readers expect. `has_model` is the difference between the weightless service and
/// the weights tree: a chat ask on the service gets the engine's bare refusal, the tree streams.
/// `slot_path` is the `--slot-save-path` folder: when it is named, `POST /slots/0` answers the
/// save and restore actions the way the real server does - the snapshot is a flat basename inside
/// the folder, and a name that tries to climb is refused.
fn serve(listener: TcpListener, has_model: bool, slot_path: Option<String>) {
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut reader = std::io::BufReader::new(stream.try_clone().expect("the stream clones"));
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
            continue;
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let target = parts.next().unwrap_or("/").to_string();
        // The query rides the target: `?action=save` is the door's action word.
        let (path, query) = match target.find('?') {
            Some(at) => (&target[..at], &target[at + 1..]),
            None => (target.as_str(), ""),
        };
        // The body, when the request carries one: the slot doors read the snapshot name from it.
        let mut content_length: usize = 0;
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header).unwrap_or(0) == 0 {
                break;
            }
            let trimmed = header.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
                content_length = rest.trim().parse().unwrap_or(0);
            }
        }
        let mut body = String::new();
        if content_length > 0 {
            let mut buf = vec![0u8; content_length.min(1024 * 1024)];
            if let Ok(n) = std::io::Read::read_exact(&mut reader, &mut buf) {
                let _ = n;
                body = String::from_utf8_lossy(&buf).into_owned();
            }
        }
        match (method.as_str(), path) {
            ("POST", "/slots/0") => {
                let action = query
                    .split('&')
                    .find_map(|pair| pair.strip_prefix("action="))
                    .unwrap_or("")
                    .to_string();
                let filename = match body.find("\"filename\"") {
                    Some(at) => {
                        let rest = &body[at + "\"filename\"".len()..];
                        let rest = rest.trim_start();
                        let rest = rest.strip_prefix(':').unwrap_or(rest).trim_start();
                        match rest.strip_prefix('"') {
                            Some(after) => after.split('"').next().unwrap_or("").to_string(),
                            None => String::new(),
                        }
                    }
                    None => String::new(),
                };
                match (action.as_str(), slot_path.as_deref()) {
                    ("save", Some(dir)) if is_flat_name(&filename) => {
                        let target_path = Path::new(dir).join(&filename);
                        match std::fs::write(&target_path, b"mock-slot-snapshot") {
                            Ok(()) => respond(&mut stream, "200 OK", "application/json", "{\"success\":true}"),
                            Err(e) => respond(&mut stream, "500 Internal Server Error", "application/json", &format!("{{\"error\":\"{e}\"}}")),
                        }
                    }
                    ("restore", Some(dir)) if is_flat_name(&filename) => {
                        let source = Path::new(dir).join(&filename);
                        if source.is_file() {
                            respond(&mut stream, "200 OK", "application/json", "{\"success\":true}");
                        } else {
                            respond(&mut stream, "404 Not Found", "application/json", "{\"error\":\"snapshot not found\"}");
                        }
                    }
                    _ => respond(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"bad slot action or name\"}"),
                }
            }
            ("GET", "/health") => respond(&mut stream, "200 OK", "application/json", r#"{"status":"ok","model":"mock_llama_server"}"#),
            ("GET", "/props") => respond(&mut stream, "200 OK", "application/json", r#"{"model":"mock_llama_server","n_ctx":4096}"#),
            ("GET", "/v1/models") => respond(&mut stream, "200 OK", "application/json", r#"{"object":"list","data":[{"id":"mock-model","object":"model","owned_by":"mock_llama_server"}]}"#),
            ("POST", p) if p.starts_with("/v1/chat/completions") || p.starts_with("/v1/completions") => {
                // The weightless service answers a chat ask the way the real engine does: with its
                // bare "no model loaded" refusal. Only the weights tree streams. This is the door a
                // chat ask on the idle service must never reach - Stage 9.8 pages the weights in
                // before the ask gets here.
                if has_model {
                    stream_sse(stream);
                } else {
                    respond(&mut stream, "400 Bad Request", "application/json", r#"{"error":{"message":"no model loaded","type":"invalid_request_error"}}"#);
                }
            }
            ("GET", p) if p.starts_with("/v1/chat/completions") || p.starts_with("/v1/completions") => {
                if has_model {
                    stream_sse(stream);
                } else {
                    respond(&mut stream, "400 Bad Request", "application/json", r#"{"error":{"message":"no model loaded","type":"invalid_request_error"}}"#);
                }
            }
            _ => respond(&mut stream, "404 Not Found", "application/json", r#"{"error":"not found"}"#),
        }
    }
}

/// The flat-basename check the real folder contract keeps: only letters, digits, dots, dashes and
/// underscores, and never a `..` hop. A name that tries to climb is refused, exactly as the host's
/// own slot cache refuses it before it ever reaches the door.
fn is_flat_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_')
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    // The planner probes the binary's own page before any raise: --help prints it and exits, the
    // same door the real binary answers, so a probe never touches a port or a weight.
    if argv.iter().any(|a| a == "--help" || a == "-h" || a == "--usage") {
        print!("{HELP_PAGE}");
        return;
    }
    let (port, has_model, slot_path) = validate(&argv);
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => fail(&format!("could not bind 127.0.0.1:{port}: {e}")),
    };
    if let Ok(bound) = listener.local_addr() {
        println!("mock_llama_server listening on {bound}");
    }
    serve(listener, has_model, slot_path);
}