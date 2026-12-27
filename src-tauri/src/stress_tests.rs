//! Stage 5C: the zero-load mock-engine stress suite.
//!
//! Two suites run here, and neither one touches a real GPU, a real card's VRAM, or a real model
//! weight byte:
//!
//!   1. `split_shard_and_dense_pricing_stress` - fifty rapid cycles of offline MoE-plan pricing
//!      across split GGUF shards and a dense model, sitting in an external temp folder beside an
//!      `mmproj-BF16.gguf`, across the whole context ladder (8K..262K) and both computer-use modes.
//!      Every cycle must answer `ok` with a plain-English summary, and the projector must be
//!      detected - the failure this retires is "The host could not price this plan." on a split
//!      pack in an added folder.
//!
//!   2. `mock_engine_lifecycle_stress` - thirty rapid cycles of the in-process mock engine driven
//!      through Load -> /health -> concurrent chat + tool calls + reasoning-flagged asks + telemetry
//!      polling -> Unload -> Restart. Every exchange must answer inside its deadline (zero "No host"
//!      drops), the suite must finish (zero deadlocks), and the listener port must be free again
//!      after every shutdown (zero handle or thread leaks).
//!
//! The fixtures are synthetic GGUF v3 headers: the metadata block and a handful of tensor NAMES,
//! never a data section. The readers price from the header and the file's own length, so a fixture
//! a few hundred bytes long prices exactly like the real artifact it stands in for.

use crate::api::moe_plan_answer;
use crate::engine::mock::{MockPlan, MockServer};
use crate::AppState;
use serde_json::json;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// The synthetic GGUF v3 writer.
// ---------------------------------------------------------------------------

/// One metadata value, spelled the way the readers charge for each kind: a string (8) carries its
/// own u64 length, a 64-bit number (10) is the raw little-endian figure.
fn kv_string(value: &str) -> Vec<u8> {
    let mut out = (value.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(value.as_bytes());
    out
}

fn kv_u64(value: u64) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

/// The metadata block a Qwen-family mixture-of-experts header declares: the architecture, the block
/// and expert counts the planner prices, and the attention shape the KV cache is priced from. The
/// same key set the host's own offline calculator test stands on, so the KV window prices too.
fn moe_metadata_keys() -> Vec<(&'static str, u32, Vec<u8>)> {
    vec![
        ("general.architecture", 8, kv_string("qwen3moe")),
        ("qwen3moe.block_count", 10, kv_u64(48)),
        ("qwen3moe.expert_count", 10, kv_u64(128)),
        ("qwen3moe.attention.head_count", 10, kv_u64(8)),
        ("qwen3moe.attention.head_count_kv", 10, kv_u64(8)),
        ("qwen3moe.attention.key_length", 10, kv_u64(128)),
        ("qwen3moe.attention.value_length", 10, kv_u64(128)),
        ("qwen3moe.context_length", 10, kv_u64(4096)),
    ]
}

/// A dense (non-MoE) metadata block: the architecture says no experts, so the planner prices the
/// weights and cache as one block against the card.
fn dense_metadata_keys() -> Vec<(&'static str, u32, Vec<u8>)> {
    vec![
        ("general.architecture", 8, kv_string("llama")),
        ("llama.block_count", 10, kv_u64(32)),
        ("llama.attention.head_count", 10, kv_u64(8)),
        ("llama.attention.head_count_kv", 10, kv_u64(8)),
        ("llama.attention.key_length", 10, kv_u64(128)),
        ("llama.attention.value_length", 10, kv_u64(128)),
        ("llama.context_length", 10, kv_u64(4096)),
    ]
}

/// One synthetic GGUF v3 file: the magic, the version, the tensor count, the metadata block, and a
/// table of `tensors` block tensor NAMES (no data section - the readers stop at the name table). The
/// tensor shape is the one `scan_model` walks: name, one dimension, a type, an offset.
fn gguf_v3(keys: &[(&str, u32, Vec<u8>)], tensors: u64) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&tensors.to_le_bytes());
    out.extend_from_slice(&(keys.len() as u64).to_le_bytes());
    for (key, kind, value) in keys {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(value);
    }
    for i in 0..tensors {
        let name = format!("blk.{i}.ffn_gate_exps.weight");
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // one dimension
        out.extend_from_slice(&8u64.to_le_bytes()); // that dimension
        out.extend_from_slice(&2u32.to_le_bytes()); // tensor type (Q4_0)
        out.extend_from_slice(&0u64.to_le_bytes()); // data offset
    }
    out
}

/// A tiny but valid GGUF v3 header for the projector file: the readers price the projector by its
/// length and the vision scan finds it by name, so a minimal header is the honest stand-in.
fn mmproj_fixture() -> Vec<u8> {
    gguf_v3(&[("general.architecture", 8, kv_string("qwen3moe"))], 0)
}

// ---------------------------------------------------------------------------
// Suite 1: the offline pricing stress.
// ---------------------------------------------------------------------------

/// Fifty rapid cycles of offline pricing across a split pack, a dense model and the projector, in an
/// external temp folder, across the whole context ladder and both computer-use modes. Zero failures,
/// and the mmproj is detected on every vision ask.
#[test]
fn split_shard_and_dense_pricing_stress() {
    let dir = std::env::temp_dir().join(format!("unstrata-v2-stress-pricing-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // The "added folder": an external directory the release never owns, the shape the task names.
    let external = dir.join("external-models");
    std::fs::create_dir_all(&external).expect("the external folder lands");
    let state = Arc::new(AppState::new(dir.clone(), dir.join("data")));

    // The split pack: two shards beside the projector, exactly the `...-00001-of-00002.gguf` shape.
    let shard1 = external.join("Qwen4-Synth-UD-Q4_K_XL-00001-of-00002.gguf");
    let shard2 = external.join("Qwen4-Synth-UD-Q4_K_XL-00002-of-00002.gguf");
    let mmproj = external.join("mmproj-BF16.gguf");
    let dense = external.join("dense-synth.gguf");
    std::fs::write(&shard1, gguf_v3(&moe_metadata_keys(), 24)).expect("shard 1");
    std::fs::write(&shard2, gguf_v3(&moe_metadata_keys(), 24)).expect("shard 2");
    std::fs::write(&mmproj, mmproj_fixture()).expect("the projector");
    std::fs::write(&dense, gguf_v3(&dense_metadata_keys(), 16)).expect("the dense model");

    let contexts = [8192u64, 16384, 32768, 65536, 131072, 262144];
    let mut failures = 0usize;
    let mut priced = 0usize;

    for cycle in 0..50 {
        let context = contexts[cycle % contexts.len()];
        let computer_use = if cycle % 2 == 0 { "save_work" } else { "full_performance" };

        // The split pack, priced with vision on: the projector must ride the price.
        let ask_split = json!({
            "context": context,
            "kv": if cycle % 3 == 0 { "q8_0" } else { "f16" },
            "vision": true,
            "noMmprojOffload": cycle % 4 == 0,
            "computerUse": computer_use,
        });
        let (value, status) = moe_plan_answer(&state, shard1.display().to_string(), &ask_split);
        if status.as_u16() != 200 || value["status"].as_str() != Some("ok") {
            failures += 1;
            eprintln!("cycle {cycle}: the split pack refused the price: {value}");
            continue;
        }
        let summary = value["summary"].as_str().unwrap_or("");
        if summary.is_empty() || !summary.is_ascii() {
            failures += 1;
            eprintln!("cycle {cycle}: the split summary is missing or not ASCII: {summary}");
        }
        // The projector beside the weights is detected on every vision ask.
        if value["mmprojGiB"].is_null() {
            failures += 1;
            eprintln!("cycle {cycle}: the mmproj was not detected beside the split weights: {value}");
        }
        if !summary.contains("vision projector") {
            failures += 1;
            eprintln!("cycle {cycle}: the summary never names the projector: {summary}");
        }
        // The plain-English sentence the "This computer" card prints whole must ride every answer.
        if !summary.contains("This model will use about") {
            failures += 1;
            eprintln!("cycle {cycle}: the plain-English usage sentence is missing: {summary}");
        }
        priced += 1;

        // The dense model, priced text-only: it answers as one block against the card.
        let ask_dense = json!({
            "context": context,
            "kv": "q4_0",
            "vision": false,
            "computerUse": computer_use,
        });
        let (dense_value, dense_status) = moe_plan_answer(&state, dense.display().to_string(), &ask_dense);
        if dense_status.as_u16() != 200 || dense_value["status"].as_str() != Some("ok") {
            failures += 1;
            eprintln!("cycle {cycle}: the dense model refused the price: {dense_value}");
            continue;
        }
        let dense_summary = dense_value["summary"].as_str().unwrap_or("");
        if dense_summary.is_empty() || !dense_summary.is_ascii() {
            failures += 1;
            eprintln!("cycle {cycle}: the dense summary is missing or not ASCII: {dense_summary}");
        }
        if !dense_summary.contains("This model will use about") {
            failures += 1;
            eprintln!("cycle {cycle}: the dense usage sentence is missing: {dense_summary}");
        }
        priced += 1;
    }

    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(failures, 0, "every one of the 100 prices (50 cycles x split + dense) answered ok");
    assert_eq!(priced, 100, "all 100 prices landed");
}

/// The split pack prices across its WHOLE set, not one part: the leading shard's answer carries the
/// summed bytes of both shards, and the projector is the same file whichever shard is named.
#[test]
fn the_split_pack_prices_across_every_shard_and_detects_the_projector() {
    let dir = std::env::temp_dir().join(format!("unstrata-v2-stress-shard-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let external = dir.join("models");
    std::fs::create_dir_all(&external).expect("the folder lands");
    let state = Arc::new(AppState::new(dir.clone(), dir.join("data")));
    let shard1 = external.join("Qwen4-Synth-UD-Q4_K_XL-00001-of-00002.gguf");
    let shard2 = external.join("Qwen4-Synth-UD-Q4_K_XL-00002-of-00002.gguf");
    std::fs::write(&shard1, gguf_v3(&moe_metadata_keys(), 24)).expect("shard 1");
    std::fs::write(&shard2, gguf_v3(&moe_metadata_keys(), 24)).expect("shard 2");
    std::fs::write(external.join("mmproj-BF16.gguf"), mmproj_fixture()).expect("the projector");

    let ask = json!({ "context": 32768u64, "kv": "q8_0", "vision": true, "computerUse": "save_work" });
    let from_part1 = moe_plan_answer(&state, shard1.display().to_string(), &ask);
    let from_part2 = moe_plan_answer(&state, shard2.display().to_string(), &ask);
    let part_len = std::fs::metadata(&shard1).expect("the part exists").len();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(from_part1.1.as_u16(), 200, "part 1 prices");
    assert_eq!(from_part2.1.as_u16(), 200, "part 2 prices");
    let bytes1 = from_part1.0["bytes"].as_u64().unwrap_or(0);
    let bytes2 = from_part2.0["bytes"].as_u64().unwrap_or(0);
    assert!(bytes1 >= part_len * 2, "the price covers the whole set, not one part: {bytes1} vs {part_len}");
    assert_eq!(bytes1, bytes2, "either shard names the same whole-set price");
    assert!(!from_part1.0["mmprojGiB"].is_null(), "the projector beside the weights is detected");
}

// ---------------------------------------------------------------------------
// Suite 2: the mock-engine lifecycle stress.
// ---------------------------------------------------------------------------

/// One raw HTTP exchange against a bound mock server, with a hard deadline: a request that does not
/// answer inside the deadline is a failure, never a hang. This is the "No host" guard - every ask
/// must come back with a real answer.
fn exchange_deadline(port: u16, request: &str, deadline: Duration) -> Result<String, String> {
    let start = Instant::now();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("connect: {e}"))?;
    stream
        .set_read_timeout(Some(deadline.saturating_sub(start.elapsed()).max(Duration::from_millis(50))))
        .map_err(|e| format!("read timeout: {e}"))?;
    stream.write_all(request.as_bytes()).map_err(|e| format!("write: {e}"))?;
    stream.flush().ok();
    let mut out = String::new();
    stream.read_to_string(&mut out).map_err(|e| format!("read: {e}"))?;
    Ok(out)
}

fn health_request() -> String {
    String::from("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
}

fn chat_request(reasoning: bool, tool: bool, stream: bool) -> String {
    let mut body = json!({ "model": "mock", "stream": stream, "messages": [ { "role": "user", "content": "hi" } ] });
    if reasoning {
        body["reasoning_effort"] = json!("high");
    }
    if tool {
        body["tools"] = json!([ { "type": "function", "function": { "name": "read_slice" } } ]);
    }
    let text = body.to_string();
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        text.len(),
        text
    )
}

fn models_request() -> String {
    String::from("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
}

/// Whether the port is free again: the listener thread is gone and the next bind lands. This is the
/// handle/thread-leak guard - a mock that never released its listener would fail here.
fn port_freed(port: u16) -> bool {
    (0..100).any(|_| {
        std::thread::sleep(Duration::from_millis(10));
        TcpListener::bind(("127.0.0.1", port)).is_ok()
    })
}

/// Thirty rapid cycles of the mock engine through the whole lifecycle, with concurrent chat, tool
/// calls, reasoning-flagged asks and telemetry polling. Zero dropped asks, zero deadlocks, and the
/// listener port free again after every shutdown.
#[test]
fn mock_engine_lifecycle_stress() {
    // A replay that cycles through a reasoning step, a tool-call step and a plain answer, so every
    // concurrent ask lands on a different scripted shape.
    let plan = MockPlan {
        scripts: vec![
            String::from("{\"reasoning\":\"first thought\",\"content\":\"the answer\"}"),
            String::from("{\"tool_calls\":[{\"function\":{\"name\":\"read_slice\",\"arguments\":\"{}\"}}]}"),
            String::from("a plain scripted answer"),
        ],
        cycle: true,
        delay_ms: 0,
        require_bearer: None,
    };

    let deadline = Duration::from_millis(4000);
    let mut cycles_ok = 0usize;
    let mut dropped = 0usize;
    let mut leaks = 0usize;
    let suite_start = Instant::now();

    for cycle in 0..30 {
        // Load: bind the mock listener on an OS-picked port.
        let server = match MockServer::spawn(0, plan.clone()) {
            Ok(s) => s,
            Err(e) => {
                dropped += 1;
                eprintln!("cycle {cycle}: the mock engine could not bind: {e}");
                continue;
            }
        };
        let port = server.port();

        // Health first: the poll every lifecycle waits on.
        if exchange_deadline(port, &health_request(), deadline).is_err() {
            dropped += 1;
            eprintln!("cycle {cycle}: /health did not answer");
        }

        // Concurrent chat + tool calls + reasoning-flagged asks + telemetry polling. Four threads
        // ask at once; every one must answer inside the deadline. The scoped threads join here, so
        // a deadlock would hang the suite and trip the elapsed-time guard below.
        let asks = [
            chat_request(false, false, false),
            chat_request(true, false, false),
            chat_request(false, true, false),
            models_request(),
        ];
        let ask_count = asks.len();
        let successes = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for ask in asks.iter() {
                let request = ask.clone();
                let ok = successes.clone();
                handles.push(scope.spawn(move || {
                    if exchange_deadline(port, &request, deadline).is_ok() {
                        ok.fetch_add(1, Ordering::SeqCst);
                    }
                }));
            }
            for h in handles {
                h.join().expect("the ask thread did not panic");
            }
        });
        let answered = successes.load(Ordering::SeqCst);
        if answered != ask_count {
            dropped += ask_count - answered;
            eprintln!("cycle {cycle}: only {answered} of {ask_count} concurrent asks answered");
        }

        // Unload + Restart: the shutdown frees the port, and a fresh raise binds again.
        server.shutdown();
        drop(server);
        if !port_freed(port) {
            leaks += 1;
            eprintln!("cycle {cycle}: the listener port {port} was never freed - a handle or thread leaked");
        }

        cycles_ok += 1;
    }

    let elapsed = suite_start.elapsed();
    assert_eq!(dropped, 0, "zero asks dropped across the 30 cycles (no 'No host')");
    assert_eq!(leaks, 0, "zero listener handles or threads leaked across the 30 cycles");
    assert_eq!(cycles_ok, 30, "all 30 lifecycle cycles completed");
    // A deadlock would park a thread forever; the whole suite finishing well inside a minute proves
    // none of the 30 cycles wedged.
    assert!(elapsed < Duration::from_secs(60), "the suite finished without deadlocking, in {elapsed:?}");
}

/// The mock replay cycles through its scripts by position, and a reasoning step streams on the
/// reasoning channel while a tool-call step emits OpenAI-shaped call deltas - the two shapes the
/// lifecycle stress leans on.
#[test]
fn the_mock_replay_carries_reasoning_and_tool_calls() {
    let plan = MockPlan {
        scripts: vec![
            String::from("{\"reasoning\":\"think it through\",\"content\":\"the answer\"}"),
            String::from("{\"tool_calls\":[{\"function\":{\"name\":\"read_slice\",\"arguments\":\"{\\\"path\\\":\\\"x\\\"}\"}}]}"),
        ],
        cycle: true,
        delay_ms: 0,
        require_bearer: None,
    };
    let server = MockServer::spawn(0, plan).expect("the mock binds");
    let port = server.port();

    // The reasoning step streams on reasoning_content, separate from the answer.
    let sse = exchange_deadline(port, &chat_request(true, false, true), Duration::from_millis(4000)).expect("the ask answers");
    assert!(sse.contains("text/event-stream"), "the answer is an SSE body");
    assert!(sse.contains("reasoning_content"), "the reasoning rides its own channel: {sse}");

    // The tool-call step emits OpenAI-shaped call deltas.
    let tool = exchange_deadline(port, &chat_request(false, true, true), Duration::from_millis(4000)).expect("the ask answers");
    assert!(tool.contains("tool_calls"), "the tool call rides the deltas: {tool}");

    server.shutdown();
    assert!(port_freed(port), "the port is free after the shutdown");
}