//! The audit trail. Every tool call, every engine request, every refused action and every vision
//! call is written as one JSON line into `Release\data\logs\audit.jsonl`.
//!
//! Two rules this module exists to hold:
//!   * **It never blocks a reply.** The caller tries to push a line into a bounded channel and returns;
//!     the writer runs on its own blocking thread. A full queue drops the new line instead of growing
//!     without limit. A disk that is slow, a file another process has locked, or a folder that does
//!     not exist yet cannot delay a chat frame.
//!   * **It never carries a secret.** Keys, bearer tokens and provider credentials are masked before
//!     the line is built, so the log can be read back by the agent without handing anyone a key.
//!
//! The file rotates at `AUDIT_ROTATE_BYTES`: on Windows the append handle is dropped **before** the
//! rename, because `RenameFileW` refuses a file this process still has open.

use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

/// The folder and the file the trail lives in, relative to the release's own data folder.
pub const AUDIT_DIR: &str = "logs";
pub const AUDIT_FILE: &str = "audit.jsonl";
/// The rotated copy keeps the base name and gains a suffix, so a reader that globs `audit.jsonl*`
/// still finds the older trail and nothing ever overwrites the live file.
pub const AUDIT_ROTATED: &str = "audit.jsonl.1";
/// The cap before a rotation: 10 MB of trail is enough history for a session and small enough that
/// the agent can read the tail of it without swallowing its own context.
pub const AUDIT_ROTATE_BYTES: u64 = 10 * 1024 * 1024;
/// A single line is capped so one enormous tool payload cannot push the whole file over its cap in
/// one write. The payload itself is never truncated - only the copy in the trail.
pub const AUDIT_LINE_MAX_CHARS: usize = 4000;

/// Names that mark a value as a credential. Matched on the lowercased key, so `apiKey`,
/// `API_KEY` and `x-api-key` all read as the same thing.
const SECRET_KEYS: &[&str] = &[
    "apikey",
    "api_key",
    "xapikey",
    "x_api_key",
    "authorization",
    "proxyauthorization",
    "proxy_authorization",
    "access_token",
    "accesstoken",
    "refreshtoken",
    "refresh_token",
    "secret",
    "client_secret",
    "password",
    "passwd",
    "private_key",
    "privatekey",
    "sessiontoken",
    "session_token",
    "sessionkey",
    "boottoken",
    "boot_token",
];

/// Token shapes that appear in a value rather than a key: `Bearer ...`, `sk-...`, `xai-...`, `ghp_...`,
/// and a `key=<value>` pair in a query string.
const SECRET_PREFIXES: &[&str] = &[
    "bearer ",
    "sk-",
    "xai-",
    "ghp_",
    "goop_",
    "psk-",
    "key=",
    "token=",
    "apikey=",
    "api_key=",
];

/// The placeholder a masked value is replaced with. It says what happened without hiding it.
pub const REDACTED: &str = "[redacted]";

fn key_is_secret(name: &str) -> bool {
    let flat: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_lowercase();
    SECRET_KEYS.iter().any(|needle| flat.contains(needle))
}

/// Delimiters that end a credential run: whitespace, a quote, a comma, a brace, a bracket, a closing
/// angle bracket and a query separator. A trailing `"` or `}` must not be swallowed with the secret.
const VALUE_DELIMITERS: &[u8] = &[b' ', b'\t', b'\n', b'\r', b'"', b'\'', b',', b'}', b']', b'>', b'&'];

/// Credential keys spelled inside a JSON payload that arrives as one string - `"authorization":
/// "Bearer ..."`, `"key": "abc"`. `mask_value` catches the same shapes when the payload is a parsed
/// object; this list is what catches them when the payload is raw text, which is how a tool payload
/// or a header dump reaches the trail.
const SECRET_JSON_KEYS: &[&str] = &[
    "\"authorization\":",
    "\"api_key\":",
    "\"apikey\":",
    "\"x_api_key\":",
    "\"x-api-key\":",
    "\"access_token\":",
    "\"accesstoken\":",
    "\"refresh_token\":",
    "\"session_token\":",
    "\"boot_token\":",
    "\"client_secret\":",
    "\"secret\":",
    "\"password\":",
    "\"passwd\":",
    "\"private_key\":",
    "\"key\":",
];

/// Lowercase the ASCII letters and touch nothing else, so the byte offsets of `lower` are exactly the
/// byte offsets of `text`. `str::to_lowercase` can change length (`İ` becomes two bytes), which would
/// let a match land in the middle of a multi-byte letter and split it.
fn lower_ascii(text: &str) -> Vec<u8> {
    text.as_bytes()
        .iter()
        .map(|b| if b.is_ascii_uppercase() { b + 32 } else { *b })
        .collect()
}

/// Mask a string the trail is about to carry. A bearer token, a provider key, a `key=` query pair and
/// a JSON `"key": "..."` value are replaced in place; everything else is left byte-for-byte, because the
/// trail is a record of what happened and must not be rewritten.
pub fn mask_text(text: &str) -> String {
    let bytes = text.as_bytes();
    let lower = lower_ascii(text);
    // The gate keeps clean text out of the mask loop: a literal credential spelling, or any text
    // carrying a fragment a credential key could fold onto. The loop below does the precise work;
    // every key raw_key_at can match folds onto one of these fragments, so a key the literal list
    // never spells still reaches the loop instead of riding its value bare.
    const KEY_FRAGMENTS: [&str; 9] = [
        "secret",
        "password",
        "passwd",
        "token",
        "authorization",
        "api",
        "private",
        "boot",
        "session",
    ];
    let carries_secret = SECRET_PREFIXES
        .iter()
        .chain(SECRET_JSON_KEYS.iter())
        .any(|needle| lower.windows(needle.len()).any(|w| w == needle.as_bytes()))
        || KEY_FRAGMENTS.iter().any(|frag| lower.windows(frag.len()).any(|w| w == frag.as_bytes()));
    if !carries_secret {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let window = &lower[i..];
        if let Some(needle) = SECRET_JSON_KEYS.iter().find(|needle| window.starts_with(needle.as_bytes())) {
            // The key and the colon are part of the record; only the value behind them is a secret.
            out.push_str(&text[i..i + needle.len()]);
            i += needle.len();
            mask_value_after_colon(&mut out, bytes, &mut i);
            continue;
        }
        // RISK-002: a quoted key the literal list never spelled still masks its value when the
        // flat fold reads it as a credential: `secret_key`, `session_key` and the rest fold onto
        // the same words the parsed-object door already matches, so a raw payload under an
        // unlisted key name no longer rides its value bare.
        if bytes[i] == b'"' {
            if let Some(value_at) = raw_key_at(&lower, i) {
                out.push_str(&text[i..value_at]);
                i = value_at;
                mask_value_after_colon(&mut out, bytes, &mut i);
                continue;
            }
        }
        let Some(needle) = SECRET_PREFIXES.iter().find(|needle| window.starts_with(needle.as_bytes())) else {
            // Copy one char at a time so a multi-byte letter is never split.
            let ch = text[i..].chars().next().unwrap_or('\u{0}');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        };
        out.push_str(&text[i..i + needle.len()]);
        i += needle.len();
        // The credential runs to the first delimiter. A trailing `"` or `}` must not be swallowed.
        let start = i;
        while i < bytes.len() && !VALUE_DELIMITERS.contains(&bytes[i]) {
            i += 1;
        }
        if i > start {
            out.push_str(REDACTED);
        }
    }
    out
}

/// Mask the value that follows a credential key's colon: a quoted run up to its closing quote or
/// the line end, or a bare run up to the first delimiter. Layout whitespace between the colon and
/// the value rides out as it is, so a credential spelled on the next line of a pretty-printed
/// payload is still masked.
fn mask_value_after_colon(out: &mut String, bytes: &[u8], i: &mut usize) {
    // The value may sit on the line after its key in a pretty-printed payload or a header dump,
    // so the whole run of whitespace behind the colon is copied as it is before the value gets
    // masked; stopping at a space and a tab only left a credential spelled on the next line bare.
    while *i < bytes.len() && (bytes[*i] == b' ' || bytes[*i] == b'\t' || bytes[*i] == b'\r' || bytes[*i] == b'\n') {
        out.push(bytes[*i] as char);
        *i += 1;
    }
    if *i < bytes.len() && (bytes[*i] == b'"' || bytes[*i] == b'\'') {
        let quote = bytes[*i];
        out.push(quote as char);
        *i += 1;
        let start = *i;
        while *i < bytes.len() && bytes[*i] != quote && bytes[*i] != b'\n' {
            *i += 1;
        }
        if *i > start {
            out.push_str(REDACTED);
        }
        // The closing quote belongs to the payload, not to the credential.
        if *i < bytes.len() {
            out.push(quote as char);
            *i += 1;
        }
    } else {
        let start = *i;
        while *i < bytes.len() && !VALUE_DELIMITERS.contains(&bytes[*i]) {
            *i += 1;
        }
        if *i > start {
            out.push_str(REDACTED);
        }
    }
}

/// Whether the byte at `at` opens a quoted key followed by a colon, and where that value starts.
/// WHY the flat check: the literal key list spells only the spellings it knows, so a raw payload
/// under `secret_key` or `session_key` would ride its value bare past the literal door. The key's
/// characters fold to letters only and match the same credential words the parsed-object door
/// matches; a key that folds to nothing secret is left alone, byte for byte.
fn raw_key_at(lower: &[u8], at: usize) -> Option<usize> {
    if lower.get(at) != Some(&b'"') {
        return None;
    }
    let mut end = at + 1;
    let mut flat = String::new();
    while end < lower.len() && lower[end] != b'"' {
        let b = lower[end];
        if b.is_ascii_alphanumeric() {
            flat.push(b.to_ascii_lowercase() as char);
        } else if b != b'_' && b != b'-' && b != b' ' && b != b'.' {
            return None;
        }
        end += 1;
    }
    if end >= lower.len() || lower[end] != b'"' {
        return None;
    }
    // The colon may sit behind layout whitespace, as a header dump spells it.
    let mut colon = end + 1;
    while colon < lower.len() && (lower[colon] == b' ' || lower[colon] == b'\t' || lower[colon] == b'\r' || lower[colon] == b'\n') {
        colon += 1;
    }
    if lower.get(colon) != Some(&b':') {
        return None;
    }
    if flat.is_empty() || !SECRET_KEYS.iter().any(|needle| flat.contains(needle)) {
        return None;
    }
    Some(colon + 1)
}

/// Mask a JSON payload: any value under a credential-shaped key becomes `REDACTED`, and every string
/// value goes through `mask_text`. Nesting is walked, so a provider body with `{"model":...,
/// "headers":{"Authorization":"Bearer ..."}}` is masked at the depth it actually sits at.
pub fn mask_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (key, inner) in map {
                if key_is_secret(key) {
                    out.insert(key.clone(), Value::String(REDACTED.to_string()));
                } else {
                    out.insert(key.clone(), mask_value(inner));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(mask_value).collect()),
        Value::String(text) => Value::String(mask_text(text)),
        other => other.clone(),
    }
}

/// One trail line: a wall-clock timestamp, the kind of event, and the masked detail. A detail that
/// would make the line absurdly long is trimmed in the trail only; the caller keeps the whole thing.
pub fn trail_line(kind: &str, detail: &Value, at_ms: u64) -> String {
    let masked = mask_value(detail);
    let rendered = serde_json::to_string(&masked).unwrap_or_else(|_| "{}".to_string());
    let trimmed = if rendered.chars().count() > AUDIT_LINE_MAX_CHARS {
        // The envelope stays one parseable object per line even when a payload is enormous, so a
        // reader of the trail never meets half an object: what fits becomes its own string field and
        // the count of what was dropped says so. Only this copy is cut - the caller keeps everything.
        let head: String = rendered.chars().take(AUDIT_LINE_MAX_CHARS).collect();
        serde_json::json!({"kept": head, "charsTrimmed": rendered.chars().count() - AUDIT_LINE_MAX_CHARS}).to_string()
    } else {
        rendered
    };
    format!("{{\"ts\":{at_ms},\"kind\":\"{kind}\",\"detail\":{trimmed}}}\n")
}

/// Maximum events waiting for the writer. A full queue drops the new trail line rather than letting
/// an unbounded backlog consume memory; chat replies never wait for the disk.
pub const AUDIT_QUEUE_CAPACITY: usize = 256;

/// The sender side, held by `AppState`. `record` before the writer task is attached is a no-op, so a
/// unit test that builds an `AppState` never needs a runtime. `done` is set by the writer loop the
/// moment it has drained the channel and closed its handle; `flush` waits on it so a real exit does
/// not leave queued lines behind in the process's memory.
pub struct Audit {
    sender: Mutex<Option<mpsc::Sender<String>>>,
    done: Arc<AtomicBool>,
}

impl Audit {
    pub fn new() -> Audit {
        Audit {
            sender: Mutex::new(None),
            done: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Hand the writer task's receiver end to this handle. Called once, from `serve()`. The completion
    /// flag is reset so a fresh writer loop starts from "not done".
    pub fn attach(&self, sender: mpsc::Sender<String>) -> bool {
        self.done.store(false, Ordering::Relaxed);
        if let Ok(mut slot) = self.sender.lock() {
            *slot = Some(sender);
            return true;
        }
        false
    }

    /// Push one trail line. Returns false when nothing is attached or the channel is gone; a false
    /// answer never surfaces to the caller as an error, because the trail is not a reply.
    pub fn record(&self, kind: &str, detail: &Value, at_ms: u64) -> bool {
        let text = trail_line(kind, detail, at_ms);
        let Ok(slot) = self.sender.lock() else {
            return false;
        };
        let Some(sender) = slot.as_ref() else {
            return false;
        };
        sender.try_send(text).is_ok()
    }

    /// Drain the writer queue and wait for the last queued line to reach disk before returning. The
    /// sender is dropped so the writer loop drains what it has and then exits; the completion flag
    /// tells us when it has finished. Returns false when there was no attached writer to drain (an
    /// unattached trail has nothing pending). Bounded so a stuck writer cannot hold the exit path open
    /// forever.
    pub fn flush(&self) -> bool {
        let had = self.sender.lock().unwrap_or_else(|p| p.into_inner()).take().is_some();
        if !had {
            return false;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while self.done.load(Ordering::Relaxed) != true {
            if std::time::Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        true
    }

    /// The completion flag the writer loop sets, shared with the writer task.
    pub fn done(&self) -> Arc<AtomicBool> {
        self.done.clone()
    }
}

impl Default for Audit {
    fn default() -> Audit {
        Audit::new()
    }
}

fn open_append(path: &Path) -> Option<std::fs::File> {
    std::fs::OpenOptions::new().create(true).append(true).open(path).ok()
}

/// Rotate the trail when it passes the cap. The handle must already be dropped: Windows refuses a
/// rename of a file some handle still points at. The previous rotated file is replaced, so the folder
/// never grows past two files.
pub fn rotate(path: &Path) -> bool {
    let rotated = path.with_file_name(AUDIT_ROTATED);
    match std::fs::rename(path, &rotated) {
        Ok(()) => true,
        Err(_) => false,
    }
}

/// Write one line straight to the trail, bypassing the writer queue. This is what a session-end sweep
/// uses: the queue may still hold lines, and the process is about to be ended by the OS, so the last
/// line has to reach the disk before the handle disappears.
pub fn append_now(path: &Path, line: &str) -> bool {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match open_append(path) {
        Some(mut file) => file.write_all(line.as_bytes()).is_ok(),
        None => false,
    }
}

/// The writer loop. It runs on a blocking thread (`spawn_blocking`), so an append that waits for a
/// lock never occupies a tokio worker. The folder is created here, not at startup: `Release\data\logs`
/// does not exist in a fresh release, and creating it must not fail the app. When the channel closes,
/// `done` is set so a `flush` waiting for the drain can return.
pub fn writer_loop(mut rx: mpsc::Receiver<String>, path: PathBuf, done: Arc<AtomicBool>) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut handle = open_append(&path);
    while let Some(text) = rx.blocking_recv() {
        if handle.is_none() {
            handle = open_append(&path);
        }
        if let Some(file) = handle.as_mut() {
            if file.write_all(text.as_bytes()).is_err() {
                // A refused write drops the handle so the next line tries a fresh open; the trail
                // loses that line and the reply is untouched.
                drop(handle.take());
                continue;
            }
            let _ = file.flush();
        }
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if size >= AUDIT_ROTATE_BYTES {
            // Drop first, then rename: the order is the whole point of this branch.
            drop(handle.take());
            if rotate(&path) {
                handle = open_append(&path);
            }
        }
    }
    drop(handle);
    done.store(true, Ordering::Relaxed);
}

/// The trail path for a release: `<data_dir>/logs/audit.jsonl`.
pub fn audit_path(data_dir: &Path) -> PathBuf {
    data_dir.join(AUDIT_DIR).join(AUDIT_FILE)
}

#[cfg(test)]
mod unit {
    use super::*;

    #[test]
    fn a_bearer_token_and_a_provider_key_never_reach_the_trail() {
        let text = r#"{"headers":{"Authorization":"Bearer sk-SECRET123"},"model":"x","key":"abc"}"#;
        let masked = mask_text(text);
        assert!(!masked.contains("SECRET123"), "the bearer token is gone: {masked}");
        assert!(!masked.contains("abc"), "the key value is gone: {masked}");
        assert!(masked.contains(REDACTED), "the masking is visible");
        assert!(masked.contains("\"model\":\"x\""), "an ordinary field survives byte-for-byte");
    }

    #[test]
    fn a_nested_credential_is_masked_at_the_depth_it_sits_at() {
        let payload = serde_json::json!({
            "provider": "openrouter",
            "slots": [{ "apiKey": "sk-or-VERYSECRET", "base": "http://127.0.0.1:11434/v1" }],
            "note": "plain text stays"
        });
        let masked = mask_value(&payload);
        let rendered = masked.to_string();
        assert!(!rendered.contains("VERYSECRET"), "the key is masked inside the array: {rendered}");
        assert!(rendered.contains("http://127.0.0.1:11434/v1"), "the endpoint is still readable");
        assert!(rendered.contains("plain text stays"), "a note is not a credential");
    }

    #[test]
    fn a_trail_line_is_one_json_object_per_line() {
        let text = trail_line("tool", &serde_json::json!({ "command": "dir" }), 1234);
        assert!(text.ends_with('\n'), "one line per event");
        assert!(text.starts_with("{\"ts\":1234,\"kind\":\"tool\""), "the envelope opens with the stamp");
        assert!(serde_json::from_str::<Value>(text.trim()).is_ok(), "the line parses as json");
    }

    #[test]
    fn a_record_before_the_writer_is_attached_is_a_no_op() {
        let audit = Audit::new();
        assert!(!audit.record("tool", &serde_json::json!({ "command": "dir" }), 1), "nothing is attached yet");
        let (tx, mut rx) = mpsc::channel::<String>(AUDIT_QUEUE_CAPACITY);
        assert!(audit.attach(tx), "the writer end is installed");
        assert!(audit.record("tool", &serde_json::json!({ "command": "dir" }), 7), "the line is queued");
        let queued = rx.blocking_recv().expect("a queued line");
        assert!(queued.contains("\"kind\":\"tool\""), "the queued line names the event");
    }

    #[test]
    fn a_full_audit_queue_drops_the_new_line_without_blocking() {
        let audit = Audit::new();
        let (tx, mut rx) = mpsc::channel::<String>(1);
        assert!(audit.attach(tx), "the bounded writer end is installed");
        assert!(audit.record("tool", &serde_json::json!({ "command": "first" }), 1), "the first line fits");
        assert!(!audit.record("tool", &serde_json::json!({ "command": "second" }), 2), "a full queue drops instead of waiting");
        let queued = rx.try_recv().expect("the first line is queued");
        assert!(queued.contains("first"), "the retained line is the first one");
        assert!(rx.try_recv().is_err(), "no second line was queued");
    }

    #[test]
    fn the_trail_path_names_the_logs_folder() {
        let path = audit_path(Path::new("C:\\Release\\data"));
        assert_eq!(path, PathBuf::from("C:\\Release\\data\\logs\\audit.jsonl"));
        assert_eq!(path.with_file_name(AUDIT_ROTATED), PathBuf::from("C:\\Release\\data\\logs\\audit.jsonl.1"));
    }

    #[test]
    fn a_rotated_trail_leaves_two_files_and_the_new_one_is_appendable() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-audit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch folder");
        let path = dir.join(AUDIT_FILE);
        std::fs::write(&path, "first\n").expect("first line");
        // The handle is dropped before the rename, exactly as the writer loop does.
        let handle = open_append(&path).expect("appendable");
        drop(handle);
        assert!(rotate(&path), "the rename succeeds once the handle is gone");
        assert!(!path.exists(), "the live file moved aside");
        assert!(dir.join(AUDIT_ROTATED).exists(), "the rotated file is there");
        let reopened = open_append(&path).expect("a fresh live file");
        drop(reopened);
        assert!(path.exists(), "the live file was recreated for the next line");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A credential-shaped key can be followed by its value on the next line, which is how a pretty-
    /// printed config or a header dump reaches the trail as raw text. Skipping only spaces and tabs
    /// behind the colon left such a value bare in the record, so the copy that gets read back by an
    /// agent carried the password it was meant to hide.
    #[test]
    fn a_credential_on_the_line_after_its_key_is_still_masked() {
        let pretty = "{\n  \"password\":\n  \"hunter-two\",\n  \"note\": \"kept\"\n}";
        assert!(pretty.contains("\"password\":"), "the key is spelled the trail way");
        let masked = mask_text(pretty);
        assert!(!masked.contains("hunter-two"), "the value behind the key is gone: {masked}");
        assert!(masked.contains(REDACTED), "the masking is visible: {masked}");
        assert!(masked.contains("\"note\": \"kept\""), "an ordinary field survives byte-for-byte: {masked}");
    }

    /// The module's own rule is one json object per line. An oversized payload used to be cut in the
    /// middle of its braces, which left a half object on the trail and no way for a reader to parse it;
    /// the cut now happens inside a field that says how much was dropped.
    #[test]
    fn an_oversized_payload_still_leaves_one_parseable_line() {
        let big = serde_json::json!({"text": "x".repeat(AUDIT_LINE_MAX_CHARS * 2)});
        let line = trail_line("tool", &big, 99);
        assert!(line.ends_with('\n'), "one line per event");
        let parsed = serde_json::from_str::<Value>(line.trim());
        assert!(parsed.is_ok(), "the envelope survives the cut: {line}");
        assert!(line.contains("\"charsTrimmed\":"), "the copy says what it dropped: {line}");
        let kept_bytes = line.len();
        assert!(line.chars().count() < AUDIT_LINE_MAX_CHARS + 200, "the trail copy stays near its cap: {kept_bytes}");
        let short = trail_line("tool", &serde_json::json!({"command": "dir"}), 5);
        assert!(short.contains("\"command\":\"dir\""), "a payload under the cap is kept byte-for-byte: {short}");
    }

    /// RISK-002 regression: a raw payload whose credential key the literal list never spells is
    /// still masked, because the flat fold reads `secret_key` and `session_key` as the secrets
    /// they name. An ordinary key beside them survives byte for byte.
    #[test]
    fn a_raw_credential_under_an_unlisted_key_is_still_masked() {
        let raw = r#"{"secret_key":"bare-value","session_key":"also-bare","note":"kept"}"#;
        let masked = mask_text(raw);
        assert!(!masked.contains("bare-value"), "the unlisted key's value is gone: {masked}");
        assert!(!masked.contains("also-bare"), "and so is the session key's: {masked}");
        assert!(masked.contains(REDACTED), "the mask is visible: {masked}");
        assert!(masked.contains("kept"), "an ordinary field survives: {masked}");
        // The literal list keeps working beside the fold.
        let listed = mask_text(r#"{"password":"hunter-two"}"#);
        assert!(!listed.contains("hunter-two"), "the listed key still masks: {listed}");
        // A key that folds to nothing secret is never touched: ordinary words beside a masked one
        // ride byte for byte. (A bare "key" is a literal entry in the list above and masks by its
        // own right, so it is not the innocent case here.)
        let innocent = mask_text(r#"{"monkey":"banana","color":"blue"}"#);
        assert!(innocent.contains("banana") && innocent.contains("blue"), "an ordinary key rides untouched: {innocent}");
    }
}
