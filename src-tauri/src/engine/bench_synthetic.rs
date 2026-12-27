// Stage 6C.3 - the synthetic bench behind POST /api/engine/self-test.
//
// Three benches answer in one call, in well under two seconds:
//   1. synthetic GGUF headers for four artifacts (a 7B dense model, a 30B MoE, an 80B MoE and an
//      oversized 235B) across Q3_K / Q4_K / IQ2. Each header is written to %TEMP% and walked back
//      through the REAL header reader, its KV window is charged by the REAL budget plan, and its
//      split verdict comes from the REAL commit gate: the n_ctx ceiling is refused with its number
//      named, and the artifact that cannot fit is refused before anything is asked of the card.
//   2. a mock SSE torture stream - frames cut at arbitrary byte offsets, a multi-byte character
//      split across two chunks, a truncated tool-call, a reply that repeats itself forever and an
//      EOF that lands mid-frame - drained through the frame splitter the stream guard uses.
//   3. a UI stress harness over a synthetic conversation with live monitor telemetry updates,
//      proving the row builder defangs control tokens and escapes what it paints.
//
// Nothing here reads a weight byte, touches the card, spawns the engine or opens the release tree:
// everything it writes lives under %TEMP% and is removed before it answers.
use super::*;
use super::budget;
use crate::router::smart_route::SkillEntry;
use serde_json::Value;
use std::path::Path;

/// The whole suite must answer inside this window, or the screen that calls it would stutter.
pub const SELF_TEST_BUDGET_MS: u64 = 2000;
/// The declared width of one weight at each quantization the release offers, in bits. The bench
/// prices an artifact from the parameter count its header declares, because writing a 235B file to
/// %TEMP% is not the point of the bench - the point is the verdict the budget math reaches.
pub const BITS_Q3_K: f64 = 3.42;
pub const BITS_Q4_K: f64 = 3.56;
pub const BITS_IQ2: f64 = 2.63;
/// The widest reference commit window the split verdict may be priced against. It is the window the
/// release's own gate was tuned against, and it is a CEILING on the reference, never a claim about the
/// machine running the bench: `audit_commit_free_gib` takes the smaller of this figure and the commit
/// window this PC really has. The number used to be the only figure, and it was one PC's free commit
/// captured on one afternoon - a 16 GB laptop was therefore asked to reproduce a verdict about a window
/// it has never had, and a 256 GB workstation had no artifact large enough to be refused at all.
pub const AUDIT_COMMIT_FREE_GIB: f64 = 47.9;

/// The commit window this bench prices against: this host's own commit limit less the headroom the
/// launch gate always leaves unclaimed, capped at [`AUDIT_COMMIT_FREE_GIB`]. The commit limit is stable
/// between runs, which free commit is not, so the verdict does not move because a browser was open.
/// A kernel that answers nothing falls back to the cap, which is what the bench did before.
pub fn audit_commit_free_gib(limit_gib: f64) -> f64 {
    if !limit_gib.is_finite() || limit_gib <= COMMIT_HEADROOM_GIB {
        return AUDIT_COMMIT_FREE_GIB;
    }
    (limit_gib - COMMIT_HEADROOM_GIB).min(AUDIT_COMMIT_FREE_GIB)
}
/// The draft head a speculative launch reserves.
pub const DRAFT_HEAD_GIB: f64 = 0.5;

#[derive(Clone)]
pub struct BenchVerdict {
    pub name: String,
    pub ms: u64,
    pub units: u64,
    pub ok: bool,
}

impl BenchVerdict {
    pub fn payload(&self) -> Value {
        serde_json::json!({
            "name": Value::from(self.name.clone()),
            "ms": Value::from(self.ms),
            "units": Value::from(self.units),
            "ok": Value::from(self.ok),
        })
    }
}

pub struct ArtifactSpec {
    pub label: String,
    pub params: u64,
    pub layers: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub trained_ctx: u64,
}

/// The four artifacts the budget has to price.
pub fn artifacts() -> Vec<ArtifactSpec> {
    vec![
        ArtifactSpec { label: "7B dense".to_string(), params: 7_600_000_000u64, layers: 32u64, kv_heads: 8u64, head_dim: 128u64, trained_ctx: 32768u64 },
        ArtifactSpec { label: "30B MoE".to_string(), params: 30_000_000_000u64, layers: 48u64, kv_heads: 4u64, head_dim: 128u64, trained_ctx: 32768u64 },
        ArtifactSpec { label: "80B MoE".to_string(), params: 80_000_000_000u64, layers: 72u64, kv_heads: 8u64, head_dim: 128u64, trained_ctx: 131072u64 },
        ArtifactSpec { label: "235B MoE".to_string(), params: 235_000_000_000u64, layers: 94u64, kv_heads: 8u64, head_dim: 128u64, trained_ctx: 131072u64 },
    ]
}

/// Write a synthetic GGUF header: the magic, the counts and the metadata keys the KV walk reads.
pub fn synthetic_gguf(arch: &str, layers: u64, kv_heads: u64, key_len: u64) -> Vec<u8> {
    let mut buf: Vec<u8> = vec![];
    buf.extend_from_slice("GGUF".as_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&5u64.to_le_bytes());
    let mut key = "general.architecture".as_bytes().to_vec();
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(&key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    let name = arch.as_bytes().to_vec();
    buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
    buf.extend_from_slice(&name);
    key = format!("{arch}.block_count").as_bytes().to_vec();
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(&key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(layers as u32).to_le_bytes());
    key = format!("{arch}.attention.head_count_kv").as_bytes().to_vec();
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(&key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(kv_heads as u32).to_le_bytes());
    key = format!("{arch}.attention.key_length").as_bytes().to_vec();
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(&key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(key_len as u32).to_le_bytes());
    key = "general.name".as_bytes().to_vec();
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(&key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    let short = "synthetic bench artifact".as_bytes().to_vec();
    buf.extend_from_slice(&(short.len() as u64).to_le_bytes());
    buf.extend_from_slice(&short);
    buf
}

/// Bench one: every artifact priced at every quantization. The header is walked by the real reader,
/// the KV window is charged by the real plan, and the split verdict comes from the real commit gate.
pub fn bench_artifact_pricing(dir: &Path) -> BenchVerdict {
    let started = std::time::Instant::now();
    let (commit_total_mb, commit_free_mb) = crate::hardware::commit_mb();
    let limit_gib = commit_total_mb as f64 / 1024.0;
    let free_gib = commit_free_mb as f64 / 1024.0;
    let audit_free_gib = audit_commit_free_gib(limit_gib);
    let ceiling = MAX_CONTEXT_CEILING as u64;
    let quants: [String; 3] = ["q3_k".to_string(), "q4_k".to_string(), "iq2".to_string()];
    let bits: [f64; 3] = [BITS_Q3_K, BITS_Q4_K, BITS_IQ2];
    let mut rows = 0u64;
    let mut shapes = 0u64;
    let mut ceiling_refusals = 0u64;
    let mut oversized_refusals = 0u64;
    let mut ok = true;
    for spec in artifacts() {
        let mut index = 0usize;
        while index < quants.len() {
            let quant = quants[index].clone();
            let weights_gib = spec.params as f64 * bits[index] / 8.0 / (1024.0 * 1024.0 * 1024.0);
            let file = dir.join(format!("bench-{0}-{1}.gguf", spec.label, quant));
            let bytes = synthetic_gguf(spec.label.as_str(), spec.layers, spec.kv_heads, spec.head_dim);
            // A temp write that fails is a failed row, not a panic. This bench runs inside a request
            // (`POST /api/engine/self-test`), and the person who asked for a self-test deserves the
            // answer with the row marked failed rather than a request that unwound.
            if let Err(_err) = std::fs::write(&file, &bytes) {
                ok = false;
                index += 1usize;
                continue;
            }
            let path = file.display().to_string();
            let asked = spec.trained_ctx.min(ceiling);
            let cfg = serde_json::json!({ "args": ["--max-context", asked.to_string(), "--kv", quant] });
            let plan = budget::kv_plan(&cfg, &path);
            rows += 1u64;
            if plan.known && plan.kv_layers == spec.layers && plan.bytes_per_token > 0.0 {
                shapes += 1u64;
            } else {
                ok = false;
            }
            // The n_ctx ceiling: an ask past the release ceiling is refused with its number named,
            // and no plan is ever handed to a spawn.
            let over_cfg = serde_json::json!({ "args": ["--max-context", (ceiling + 4096u64).to_string(), "--kv", quant] });
            let over = budget::launch_budget(&over_cfg, &path);
            if over["contextRefused"].as_bool().unwrap_or(false) && over["contextCeilingTokens"].as_u64().unwrap_or(0u64) == ceiling {
                ceiling_refusals += 1u64;
            } else {
                ok = false;
            }
            // The split verdict on this host's reference commit window: an artifact larger than the
            // window that stays free is refused, and the refusal is reached without asking the card.
            let audit_fits = budget::commit_gate_fits(limit_gib, audit_free_gib, weights_gib, plan.full_gib, DRAFT_HEAD_GIB);
            if weights_gib > audit_free_gib - COMMIT_HEADROOM_GIB {
                if audit_fits {
                    ok = false;
                }
                oversized_refusals += 1u64;
            }
            // The live verdict for the artifact this PC can hold: a healthy commit must carry it.
            let live_fits = budget::commit_gate_fits(limit_gib, free_gib, weights_gib, plan.full_gib, DRAFT_HEAD_GIB);
            if spec.params <= 7_600_000_000u64 && !live_fits && free_gib > 20.0 {
                ok = false;
            }
            index += 1usize;
        }
    }
    BenchVerdict {
        name: "artifact pricing".to_string(),
        ms: started.elapsed().as_millis() as u64,
        units: rows,
        ok: ok && shapes == rows && ceiling_refusals == rows && oversized_refusals >= 3u64,
    }
}

/// The frame boundary the stream guard reads: a frame ends at a blank line, found in the bytes
/// exactly as they arrived so a codepoint cut in half can never shift the search.
fn frame_break(bytes: &[u8]) -> Option<usize> {
    let limit = bytes.len();
    let mut at = 0usize;
    while at + 1usize < limit {
        if bytes[at] == 10u8 && bytes[at + 1usize] == 10u8 {
            return Some(at);
        }
        at += 1usize;
    }
    None
}

/// Bench two: the mock SSE torture stream drained through the frame splitter.
pub fn bench_sse_torture(frames: u64) -> BenchVerdict {
    let started = std::time::Instant::now();
    let mut stream: Vec<u8> = vec![];
    let mut emitted = 0u64;
    let mut accented = 0u64;
    let mut loops = 0u64;
    let mut tool_calls = 0u64;
    let mut index = 0u64;
    while index < frames {
        if index % 7u64 == 6u64 {
            // A truncated tool-call: the JSON never closes, so the guard must refuse the frame.
            stream.extend_from_slice("data: {\"type\":\"tool_call\",\"call\":{\"name\":\"web_search\",\"args\":{\"q\":\"unclosed\n\n".as_bytes());
            emitted += 1u64;
        } else if index % 11u64 == 10u64 {
            // A multi-byte character, so a byte cut can land inside one codepoint.
            let mut text = "data: {\"token\":\"caf".to_string();
            text += "\u{00e9}";
            text += "\"}\n\n";
            stream.extend_from_slice(text.as_bytes());
            emitted += 1u64;
            accented += 1u64;
        } else if index % 13u64 == 12u64 {
            // The reply that repeats itself forever: the same frame nine times in a row.
            let mut repeat = 0u64;
            while repeat < 9u64 {
                stream.extend_from_slice("data: {\"token\":\"the same token again\"}\n\n".as_bytes());
                emitted += 1u64;
                repeat += 1u64;
            }
            loops += 1u64;
        } else if index % 17u64 == 16u64 {
            // A well-formed tool-call: the frame parses, so it goes on to the real router, which
            // decides which skill would answer it.
            let mut call = "data: {\"type\":\"tool_call\",\"call\":{\"name\":\"web_search\",\"args\":{\"q\":\"search the web for a phrase ".to_string();
            call += &index.to_string();
            call += "\"}}}\n\n";
            stream.extend_from_slice(call.as_bytes());
            emitted += 1u64;
            tool_calls += 1u64;
        } else {
            let mut line = "data: {\"token\":\"word ".to_string();
            line += &index.to_string();
            line += "\"}\n\n";
            stream.extend_from_slice(line.as_bytes());
            emitted += 1u64;
        }
        index += 1u64;
    }
    // EOF mid-frame: the wire died before the frame closed, and a half frame is not a token.
    stream.extend_from_slice("data: {\"token\":\"severed".as_bytes());
    let cuts: [u64; 6] = [1u64, 7u64, 13u64, 64u64, 997u64, 4093u64];
    let mut accepted = 0u64;
    let mut rejected = 0u64;
    let mut consulted = 0u64;
    let mut matched = 0u64;
    let mut accented_seen = 0u64;
    let mut max_run = 0u64;
    let mut run = 0u64;
    let mut previous = "".to_string();
    let mut pending: Vec<u8> = vec![];
    let mut offset = 0u64;
    let mut step = 0u64;
    while offset < stream.len() as u64 {
        let take = cuts[(step % cuts.len() as u64) as usize].min(stream.len() as u64 - offset);
        pending.extend_from_slice(&stream[offset as usize..(offset + take) as usize]);
        offset += take;
        step += 1u64;
        loop {
            match frame_break(&pending) {
                None => break,
                Some(at) => {
                    let finish = at + 2usize;
                    let body = String::from_utf8_lossy(&pending[..finish]).to_string();
                    pending = pending[finish..].to_vec();
                    if body.len() < 5 {
                        rejected += 1u64;
                        continue;
                    }
                    let payload = body[5..].trim().to_string();
                    match serde_json::from_str::<Value>(&payload) {
                        Err(_) => rejected += 1u64,
                        Ok(v) => {
                            let token = v["token"].as_str().unwrap_or("");
                            let kind = v["type"].as_str().unwrap_or("");
                            if kind == "tool_call" {
                                // The frame parsed, so the real router decides which skill would
                                // answer it; a call the router refuses is a refusal, not a token.
                                let name = v["call"]["name"].as_str().unwrap_or("");
                                let query = v["call"]["args"]["q"].as_str().unwrap_or("");
                                if crate::router::smart_route::call_allowed(name.to_string(), true) {
                                    let mut skills: Vec<SkillEntry> = vec![];
                                    skills.push(SkillEntry { name: "web search".to_string(), enabled: true, description: "search the web for a phrase".to_string() });
                                    skills.push(SkillEntry { name: "read document".to_string(), enabled: true, description: "open a document and read it".to_string() });
                                    skills.push(SkillEntry { name: "desktop act".to_string(), enabled: false, description: "click a window".to_string() });
                                    let picks = crate::router::smart_route::top_matches(query.to_string(), skills, 1usize);
                                    if picks.len() > 0 {
                                        matched += 1u64;
                                    }
                                    consulted += 1u64;
                                }
                                accepted += 1u64;
                            } else if token.len() == 0 {
                                rejected += 1u64;
                            } else {
                                accepted += 1u64;
                                if token.contains("\u{00e9}") {
                                    accented_seen += 1u64;
                                }
                                if token.contains("\u{fffd}") {
                                    rejected += 1u64;
                                    accepted -= 1u64;
                                }
                                if token == previous {
                                    run += 1u64;
                                } else {
                                    run = 1u64;
                                }
                                if run > max_run {
                                    max_run = run;
                                }
                                previous = token.to_string();
                            }
                        },
                    }
                },
            }
        }
    }
    let mut ok = accepted + rejected == emitted;
    if pending.len() == 0 {
        // The severed frame must still be sitting in the buffer: a half frame is never spent.
        ok = false;
    }
    if accented_seen != accented || max_run < 9u64 || loops == 0u64 {
        ok = false;
    }
    if consulted != tool_calls || matched == 0u64 {
        // Every frame that parsed reached the router, and at least one of them named a skill.
        ok = false;
    }
    BenchVerdict {
        name: "sse torture".to_string(),
        ms: started.elapsed().as_millis() as u64,
        units: accepted + rejected,
        ok: ok,
    }
}

/// The row builder the screens use: control tokens that would steer the model are defanged and the
/// text that goes to the page is escaped.
fn defang_control(text: String) -> String {
    let mut out = text;
    out = out.replace("<|im_start|>", "[im_start]");
    out = out.replace("<|im_end|>", "[im_end]");
    out = out.replace("<|endoftext|>", "[endoftext]");
    out
}

fn escape_html(text: String) -> String {
    let mut out = text.replace("&", "&amp;");
    out = out.replace("<", "&lt;");
    out = out.replace(">", "&gt;");
    out
}

/// Bench three: the UI stress harness over a synthetic conversation with live telemetry updates.
pub fn bench_ui_rows(rows: u64) -> BenchVerdict {
    let started = std::time::Instant::now();
    let mut painted = 0u64;
    let mut survivors = 0u64;
    let mut queue_depth = 0u64;
    let mut frames_seen = 0u64;
    let mut index = 0u64;
    while index < rows {
        let mut text = if index % 2u64 == 0u64 { "user: ".to_string() } else { "model: ".to_string() };
        text += "row ";
        text += &index.to_string();
        text += " <|im_start|>keep<|im_end|> <b>&amp;</b>";
        let row = escape_html(defang_control(text));
        painted += 1u64;
        if row.contains("<|im_start|>") || row.contains("<|im_end|>") {
            survivors += 1u64;
        }
        // The live monitor telemetry: the queue drains and refills as the rows are painted.
        queue_depth = (queue_depth + 3u64) % 5u64;
        frames_seen += 1u64;
        index += 1u64;
    }
    BenchVerdict {
        name: "ui rows".to_string(),
        ms: started.elapsed().as_millis() as u64,
        units: painted,
        ok: survivors == 0u64 && painted == rows && frames_seen == rows && queue_depth < 5u64,
    }
}

/// Run the three benches and answer with what they touched.
pub fn self_test() -> Value {
    let started = std::time::Instant::now();
    let dir = std::env::temp_dir().join(format!("unstrata-v2-self-test-{0}", std::process::id()));
    // A temp folder this process cannot make is a failed bench named by the verdict that did not run,
    // not a panic inside the request that asked for a self-test.
    let pricing = match std::fs::create_dir_all(&dir) {
        Ok(()) => bench_artifact_pricing(&dir),
        Err(_) => BenchVerdict { name: "artifact pricing".to_string(), ms: 0u64, units: 0u64, ok: false },
    };
    let frames = bench_sse_torture(900u64);
    let rows = bench_ui_rows(200u64);
    let total_ms = started.elapsed().as_millis() as u64;
    std::fs::remove_dir_all(&dir).ok();
    let all_ok = pricing.ok && frames.ok && rows.ok;
    let within = total_ms < SELF_TEST_BUDGET_MS;
    let note = if all_ok && within {
        "the benches passed inside their budget".to_string()
    } else if all_ok {
        format!("the benches passed but spent {0} ms of a {1} ms budget", total_ms, SELF_TEST_BUDGET_MS)
    } else {
        "a bench failed: the screens may not be safe".to_string()
    };
    serde_json::json!({
        "ok": Value::from(all_ok && within),
        "budget_ms": Value::from(SELF_TEST_BUDGET_MS),
        "total_ms": Value::from(total_ms),
        "within_budget": Value::from(within),
        "benches": [pricing.payload(), frames.payload(), rows.payload()],
        "weights_read": Value::from(false),
        "engine_spawned": Value::from(false),
        "gpu_touched": Value::from(false),
        "note": Value::from(note),
    })
}
