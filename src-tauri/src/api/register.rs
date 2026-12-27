//! Performance Package 1: the out-of-band task register.
//!
//! The agentic loop learns three things a compaction must never swallow: what the person asked
//! for (`current_goal`), which verifications have passed (`verified_invariants`), and which edit
//! or command hypotheses already failed (`failed_hypotheses`). All three live HERE, beside the
//! session rather than inside the transcript, so collapsing old tool outputs cannot shrink them
//! into a one-line log - and so the newest outbound turn can carry them as an ephemeral suffix
//! while Frame 0 and every historical frame keep their exact bytes for the engine's prefix cache.
//!
//! The register also answers one safety question before a mutating door runs: has this EXACT
//! hypothesis already failed in this session? A repeat is refused while the world has not moved
//! (no file write or delete happened since the failure), because the same action against the same
//! disk produces the same failure. Any mutation clears the block: re-running `cargo test` after
//! an edit is a new experiment, not a repeated hypothesis.

use serde_json::{Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

/// One hypothesis line never grows past this many characters: the register is a pointer to the
/// failure, not a copy of its whole log.
const ENTRY_CHARS: usize = 200;
/// The failed window is bounded like every other session ledger here: newest kept, oldest dropped.
const MAX_FAILED: usize = 64;
const MAX_INVARIANTS: usize = 32;

#[derive(Clone)]
pub(crate) struct FailedHypothesis {
    pub kind: String,
    pub what: String,
    pub at_ms: u64,
    /// The mutation counter at the moment of the failure. A repeat is blocked only while the
    /// counter has not moved: same action, same world, same failure.
    pub mutations_at: u64,
}

#[derive(Default)]
struct RegisterState {
    current_goal: String,
    verified: Vec<String>,
    failed: Vec<(String, FailedHypothesis)>,
}

static REGISTER: LazyLock<Mutex<RegisterState>> = LazyLock::new(|| Mutex::new(RegisterState::default()));
/// Counts every file write and delete this session performs. The register stamps it at each
/// failure so "identical hypothesis" means identical action AND an unmoved world.
static MUTATIONS: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn clip(text: &str) -> String {
    let folded: String = text.chars().filter(|c| !c.is_control() || *c == ' ').collect();
    let one_line = folded.split_whitespace().collect::<Vec<&str>>().join(" ");
    one_line.chars().take(ENTRY_CHARS).collect()
}

/// FNV-1a over the kind and the hypothesis text, in the same style as the router's argument
/// fingerprint: stable for identical requests, and it never leaks the arguments it hashed.
pub(crate) fn fingerprint(kind: &str, hypothesis: &str) -> String {
    const OFFSET: u64 = 14695981039346656037;
    const PRIME: u64 = 1099511628211;
    let mut hash = OFFSET;
    for b in kind.as_bytes().iter().chain(hypothesis.as_bytes()) {
        hash = (hash ^ (*b as u64)).wrapping_mul(PRIME);
    }
    format!("{:016x}", hash)
}

/// The hypothesis a mutating door body carries: the whole request re-serialised through
/// `serde_json::Value`, whose map is ordered, so two identical asks hash alike and any changed
/// argument - a different span, a different command flag - is a new hypothesis by construction.
pub(crate) fn hypothesis_of(body: &[u8]) -> Option<String> {
    let parsed: Value = serde_json::from_slice(body).ok()?;
    serde_json::to_string(&parsed).ok()
}

/// A file write or delete moves the world: call this from the doors that change disk so a failed
/// hypothesis stops blocking the moment re-running it is a genuinely different experiment.
pub(crate) fn note_mutation() {
    MUTATIONS.fetch_add(1, Ordering::SeqCst);
}

pub(crate) fn note_goal(text: &str) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(mut reg) = REGISTER.lock() {
        let clipped = clip(trimmed);
        if reg.current_goal != clipped {
            reg.current_goal = clipped;
        }
    }
}

/// Record a verification that PASSED (a test or check run that ended green). Newest kept, capped.
pub(crate) fn note_verified(line: &str) {
    let clipped = clip(line);
    if clipped.is_empty() {
        return;
    }
    if let Ok(mut reg) = REGISTER.lock() {
        if reg.verified.iter().any(|v| *v == clipped) {
            return;
        }
        reg.verified.push(clipped);
        if reg.verified.len() > MAX_INVARIANTS {
            let excess = reg.verified.len() - MAX_INVARIANTS;
            reg.verified.drain(0..excess);
        }
    }
}

/// Record a failed edit or command hypothesis. Returns its fingerprint.
pub(crate) fn note_failed(kind: &str, hypothesis: &str) -> String {
    let fp = fingerprint(kind, hypothesis);
    if let Ok(mut reg) = REGISTER.lock() {
        let record = FailedHypothesis {
            kind: String::from(kind),
            what: clip(hypothesis),
            at_ms: now_ms(),
            mutations_at: MUTATIONS.load(Ordering::SeqCst),
        };
        reg.failed.retain(|(existing, _)| *existing != fp);
        reg.failed.push((fp.clone(), record));
        if reg.failed.len() > MAX_FAILED {
            let excess = reg.failed.len() - MAX_FAILED;
            reg.failed.drain(0..excess);
        }
    }
    fp
}

/// The failed record for a hypothesis, but only while the world has not moved since it failed.
pub(crate) fn blocking_failure(kind: &str, hypothesis: &str) -> Option<FailedHypothesis> {
    let fp = fingerprint(kind, hypothesis);
    let reg = REGISTER.lock().ok()?;
    let (_, record) = reg.failed.iter().find(|(existing, _)| *existing == fp)?;
    if record.mutations_at == MUTATIONS.load(Ordering::SeqCst) {
        Some(record.clone())
    } else {
        None
    }
}

/// The refusal a mutating door hands back BEFORE running an identical already-failed hypothesis.
pub(crate) fn repeat_refusal(kind: &str, body: &[u8]) -> Option<Value> {
    let hypothesis = hypothesis_of(body)?;
    let hit = blocking_failure(kind, &hypothesis)?;
    Some(serde_json::json!({
        "ok": false,
        "blocked": "failed_hypothesis",
        "error": format!("this exact {0} already failed in this session and nothing on disk has changed since: {1}", kind, hit.what),
        "hint": "change the hypothesis - any different argument makes it a new experiment - or write a file first, which proves the world moved.",
    }))
}

/// Feed the outcome back: a door that refused (HTTP 4xx/5xx) or a command that exited non-zero is
/// a failed hypothesis; a green verification command is an invariant the register remembers.
pub(crate) fn record_outcome(kind: &str, body: &[u8], status: u16, answer: &Value) {
    let Some(hypothesis) = hypothesis_of(body) else { return };
    let exit_code = answer.get("exit_code").and_then(|v| v.as_i64());
    let failed = status >= 400 || exit_code.map(|c| c != 0).unwrap_or(false);
    if failed {
        note_failed(kind, &hypothesis);
        return;
    }
    if kind == "command" {
        let text = hypothesis.to_lowercase();
        if text.contains("cargo test") || text.contains("cargo check") || text.contains("cargo build") {
            note_verified(&(kind.to_string() + ": " + &hypothesis));
        }
    }
}

/// The register as the ephemeral suffix knows it: one compact block, bounded, sanitized by the
/// caller. Empty when the session has learned nothing yet, so a plain chat carries no block at all.
pub(crate) fn prompt_block() -> String {
    let Ok(reg) = REGISTER.lock() else { return String::new() };
    let mut lines: Vec<String> = Vec::new();
    if !reg.current_goal.is_empty() {
        lines.push(format!("goal: {}", reg.current_goal));
    }
    if !reg.verified.is_empty() {
        lines.push(format!("verified invariants: {}", reg.verified.iter().rev().take(6).cloned().collect::<Vec<String>>().join(" | ")));
    }
    if !reg.failed.is_empty() {
        let items: Vec<String> = reg
            .failed
            .iter()
            .rev()
            .take(8)
            .map(|(_, f)| format!("[{}] {}", f.kind, f.what))
            .collect();
        lines.push(format!("failed hypotheses (do not repeat them unchanged): {}", items.join(" | ")));
    }
    let block = lines.join("\n");
    block.chars().take(900).collect()
}

/// A snapshot for the API surface: the same facts as an object, newest lists first.
pub(crate) fn snapshot() -> Value {
    let mut map = Map::new();
    let mut failed: Vec<Value> = Vec::new();
    let mut verified: Vec<Value> = Vec::new();
    let mut goal = String::new();
    if let Ok(reg) = REGISTER.lock() {
        goal = reg.current_goal.clone();
        for v in reg.verified.iter().rev() {
            verified.push(Value::String(v.clone()));
        }
        for (fp, f) in reg.failed.iter().rev() {
            failed.push(serde_json::json!({ "kind": f.kind, "what": f.what, "atMs": f.at_ms, "fingerprint": fp }));
        }
    }
    map.insert(String::from("currentGoal"), Value::String(goal));
    map.insert(String::from("verifiedInvariants"), Value::Array(verified));
    map.insert(String::from("failedHypotheses"), Value::Array(failed));
    Value::Object(map)
}

/// Test-only: wipe the register so unit tests never inherit each other's session.
#[cfg(test)]
pub(crate) fn reset() {
    if let Ok(mut reg) = REGISTER.lock() {
        reg.current_goal = String::new();
        reg.verified.clear();
        reg.failed.clear();
    }
    MUTATIONS.store(0, Ordering::SeqCst);
}

/// The register is one session-wide store, so every test that inspects it - here or in the api
/// suite - takes turns: cargo runs tests on parallel threads, and a shared ledger needs the same
/// discipline the doors give it.
#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_hypothesis_blocks_the_identical_ask_until_the_world_moves() {
        let _guard = test_lock();
        reset();
        let body = serde_json::json!({ "command": "cargo test --offline -j 2" }).to_string();
        assert!(repeat_refusal("command", body.as_bytes()).is_none(), "a first ask is never blocked");
        note_failed("command", &hypothesis_of(body.as_bytes()).unwrap());
        let blocked = repeat_refusal("command", body.as_bytes());
        assert!(blocked.is_some(), "the identical command with nothing written since is refused");
        let reason = blocked.unwrap()["error"].as_str().unwrap_or("").to_string();
        assert!(reason.contains("already failed"), "the refusal names why: {0}", reason);
        note_mutation();
        assert!(repeat_refusal("command", body.as_bytes()).is_none(), "after a write the same command is a new experiment");
    }

    #[test]
    fn any_changed_argument_is_a_new_hypothesis() {
        let _guard = test_lock();
        reset();
        let first = serde_json::json!({ "command": "cargo test", "cwd": "a" }).to_string();
        note_failed("command", &hypothesis_of(first.as_bytes()).unwrap());
        let second = serde_json::json!({ "command": "cargo test", "cwd": "b" }).to_string();
        assert!(repeat_refusal("command", second.as_bytes()).is_none(), "a different cwd is a different hypothesis");
    }

    #[test]
    fn the_fingerprint_never_leaks_the_hypothesis_it_hashed() {
        let fp = fingerprint("edit", "C:\\secrets\\path.rs and some content");
        assert_eq!(fp.len(), 16, "a fixed-width digest");
        assert!(!fp.contains("secrets"), "the digest is hex, not the text");
        assert_eq!(fp, fingerprint("edit", "C:\\secrets\\path.rs and some content"), "and it is stable");
    }

    #[test]
    fn the_register_keeps_goal_invariants_and_failures_as_an_out_of_band_snapshot() {
        let _guard = test_lock();
        reset();
        note_goal("ship package 1 without touching the prefix");
        note_verified("cargo test green");
        note_failed("edit", "span 10:0001 replace in mod.rs");
        let snap = snapshot();
        assert_eq!(snap["currentGoal"].as_str().unwrap_or(""), "ship package 1 without touching the prefix");
        assert_eq!(snap["verifiedInvariants"].as_array().map(|a| a.len()), Some(1));
        assert_eq!(snap["failedHypotheses"].as_array().map(|a| a.len()), Some(1));
        let block = prompt_block();
        assert!(block.contains("goal:") && block.contains("failed hypotheses"), "the ephemeral block carries both: {0}", block);
    }

    #[test]
    fn the_windows_are_bounded_and_the_newest_survive() {
        let _guard = test_lock();
        reset();
        for i in 0..(MAX_FAILED + 10) {
            note_failed("command", &format!("run number {0}", i));
        }
        let reg = REGISTER.lock().unwrap();
        assert_eq!(reg.failed.len(), MAX_FAILED, "the window never grows past its cap");
        let last = reg.failed.last().unwrap();
        assert!(last.1.what.contains("73"), "the newest failure is the one kept: {0}", last.1.what);
        drop(reg);
        // Leave the shared ledger as it was found: other tests build prompts in parallel, and a
        // window full of synthetic runs must not ride out into their ephemeral suffixes.
        reset();
    }
}
