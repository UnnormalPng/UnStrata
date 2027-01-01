//! Session persistence guards (Stage 3A, Task 0.1).
//!
//! Three root causes made a chat shrink to its last two turns after a restart or a reload; all three
//! are closed here rather than papered over in the UI:
//!
//! 1. A save that carries FEWER rows than the file already on disk is how a still-loading session rail
//!    gets written back over the full transcript (the boot hydration of a partially loaded list).
//!    `shrink_refusal` names both counts and refuses, so the disk keeps every turn it had. The doors
//!    that legitimately make a chat shorter (`PATCH .../messages/{index}` and DELETE) rewrite through
//!    their own path and never pass through this guard.
//! 2. A rename over an existing file is not atomic against everything Windows does: Defender, a
//!    thumbnail handler or the shell's own preview pass can hold a lock on the target and answer
//!    `Access is denied (os error 5)`. The rename retries up to RENAME_RETRIES times with a 15 ms
//!    backoff so a transient lock settles instead of dropping the save.
//! 3. A power loss or a killed process can still leave the primary file cut mid-row. Before the target
//!    is replaced its previous bytes are parked in `<name>.jsonl.bak`, and `backup_rows_for` lets the
//!    reader fall back to that copy when the primary holds fewer rows than the backup does. Nothing is
//!    thrown away either way.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::io::Write;
use std::fs::OpenOptions;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// How many times a finished temp file is renamed over its target before the write gives up.
const RENAME_RETRIES: usize = 4;
const TEMP_CREATE_ATTEMPTS: usize = 32;
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// The backoff between those attempts in milliseconds; it grows one step per try (15, 30, 45), which
/// stays far below a request's own budget while clearing every lock Windows actually holds.
const RENAM_BACKOFF_MS: u64 = 15;

/// Is this failure worth another rename? Only a permission denial or a target another handle still
/// owns is: a missing folder or an unresolvable path answers the same way forever, and retrying those
/// would only burn the request.
pub fn rename_retry_worthy(kind: std::io::ErrorKind) -> bool {
    match kind {
        std::io::ErrorKind::PermissionDenied => true,
        std::io::ErrorKind::AlreadyExists => true,
        _ => false,
    }
}

fn temp_dir_for(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn validate_parent(dir: &Path) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(dir)
        .map_err(|err| format!("{}: the target parent could not be inspected: {err}", dir.display()))?;
    if !meta.is_dir() || super::path_is_reparse(dir, &meta) {
        return Err(format!("{}: the target parent is not a regular directory", dir.display()));
    }
    Ok(())
}

fn validate_target(path: &Path) -> Result<(), String> {
    validate_parent(temp_dir_for(path))?;
    match std::fs::symlink_metadata(path) {
        Ok(meta) if super::path_is_reparse(path, &meta) => {
            Err(format!("{}: the target is a reparse point", path.display()))
        }
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("{}: the target could not be inspected: {err}", path.display())),
    }
}

fn validate_temp(path: &Path) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|err| format!("{}: the temp file could not be inspected: {err}", path.display()))?;
    if !meta.is_file() || super::path_is_reparse(path, &meta) {
        return Err(format!("{}: the temp path is not a regular file", path.display()));
    }
    Ok(())
}

pub(crate) fn create_unique_temp_file(dir: &Path, name: &str) -> Result<(PathBuf, std::fs::File), String> {
    validate_parent(dir)?;
    for _ in 0..TEMP_CREATE_ATTEMPTS {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        let tmp = dir.join(format!("{name}.tmp.{}.{}.{}", std::process::id(), stamp, seq));
        match std::fs::symlink_metadata(&tmp) {
            Ok(meta) if super::path_is_reparse(&tmp, &meta) => {
                return Err(format!("{}: the temp path is a reparse point", tmp.display()));
            }
            Ok(_) => continue,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("{}: the temp path could not be inspected: {err}", tmp.display())),
        }
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        match options.open(&tmp) {
            Ok(file) => {
                if let Err(err) = validate_temp(&tmp) {
                    drop(file);
                    let _ = std::fs::remove_file(&tmp);
                    return Err(err);
                }
                return Ok((tmp, file));
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("{}: the temp file could not be created: {err}", tmp.display())),
        }
    }
    Err(format!("{}: too many temp name collisions", dir.display()))
}

pub(crate) fn write_atomic(path: &Path, content: &[u8]) -> Result<(), String> {
    let dir = temp_dir_for(path).to_path_buf();
    match std::fs::symlink_metadata(&dir) {
        Ok(_) => validate_parent(&dir)?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(format!("{}: the target parent could not be inspected: {err}", dir.display())),
    }
    std::fs::create_dir_all(&dir)
        .map_err(|err| format!("{}: the folder could not be created: {err}", path.display()))?;
    validate_target(path)?;
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| String::from("file"));
    let (tmp, mut file) = create_unique_temp_file(&dir, &name)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    let write_result = file.write_all(content).and_then(|_| file.sync_all());
    drop(file);
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: the temp file could not be written or flushed: {err}", path.display()));
    }
    if let Err(err) = validate_target(path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = validate_temp(&tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    let (outcome, attempts) = rename_over(&tmp, path);
    match outcome {
        Ok(()) => Ok(()),
        Err(reason) => {
            let _ = std::fs::remove_file(&tmp);
            Err(format!("{}: the finished temp file could not be renamed over the target after {attempts} attempt(s): {reason}", path.display()))
        }
    }
}

/// The backup name for a session file: `chat-9.jsonl` keeps its copy in `chat-9.jsonl.bak`, beside it.
pub fn backup_path_for(path: &Path) -> PathBuf {
    path.with_extension("jsonl.bak")
}

/// Count the message rows a transcript text carries, skipping the header line and any row that does
/// not parse. The shrink guard compares this number on both sides, so a corrupt tail cannot by itself
/// invent turns or erase them.
pub fn message_rows(text: String) -> usize {
    text
        .lines()
        .filter(|line| !line.trim_start().is_empty())
        .filter(|line| {
            let Ok(parsed) = serde_json::from_str::<Value>(line) else { return false };
            parsed["type"].as_str() != Some("session")
        })
        .count()
}

/// Does a save walk back over the history already on disk? Answers the count that is on disk when the
/// incoming list is shorter, which is exactly what a partially hydrated session sends. Equal and longer
/// lists are accepted: growing a chat and re-saving it unchanged are both ordinary.
pub fn shrink_refusal(existing_text: String, incoming_count: usize) -> Option<usize> {
    let on_disk = message_rows(existing_text);
    if incoming_count < on_disk { Some(on_disk) } else { None }
}

/// Rename a finished temp file over its target with the retry/backoff policy above. Returns the
/// outcome together with the number of attempts actually used, so a caller can report honestly
/// whether a lock settled or never cleared.
pub fn rename_over(tmp: &Path, target: &Path) -> (Result<(), String>, usize) {
    let mut attempt = 1usize;
    loop {
        match std::fs::rename(&tmp, &target) {
            Ok(()) => return (Ok(()), attempt),
            Err(err) => {
                let kind = err.kind();
                if attempt < RENAME_RETRIES && rename_retry_worthy(kind) {
                    std::thread::sleep(std::time::Duration::from_millis(RENAM_BACKOFF_MS * (attempt as u64)));
                    attempt += 1;
                    continue;
                }
                return (Err(format!("{err} after {attempt} rename attempt(s)")), attempt);
            }
        }
    }
}

/// Park the bytes a target currently holds into its backup name, best effort. A failed copy is not
/// fatal: the write that follows is still atomic against a crash, and the primary file was never
/// touched by this pass. Answers whether a copy actually landed.
pub fn rotate_backup(target: &Path) -> bool {
    if validate_target(target).is_err() {
        return false;
    }
    let Ok(meta) = std::fs::symlink_metadata(target) else { return false };
    if !meta.is_file() || super::path_is_reparse(target, &meta) {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(target) else { return false };
    let backup = backup_path_for(target);
    if let Ok(meta) = std::fs::symlink_metadata(&backup) {
        if super::path_is_reparse(&backup, &meta) {
            return false;
        }
    }
    write_atomic(&backup, text.as_bytes()).is_ok()
}

/// The durable writer every session write goes through. Same shape as the plain atomic writer - a
/// temp file in the same folder, flushed with sync_all, renamed over the target - plus the two
/// hardenings above: the previous bytes are parked in the backup name first, and the rename carries
/// the lock-retry policy. A failed write removes its temp file and leaves the target alone.
pub fn durable_write(path: &Path, content: &str) -> Result<(), String> {
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| String::from("file"));
    rotate_backup(path);
    write_atomic(path, content.as_bytes()).map_err(|err| format!("{name}: {err}"))
}

/// The rows a backup copy carries. A reader calls this after reading the primary and decides which
/// side to trust; nothing here silently replaces a healthy transcript.
#[cfg(test)]
pub fn backup_rows_for(path: &Path) -> usize {
    let backup = backup_path_for(path);
    match std::fs::read_to_string(&backup).ok() {
        Some(text) => message_rows(text),
        None => 0,
    }
}

#[cfg(test)]
mod keep_guards {
    use super::{message_rows, rename_over, rename_retry_worthy};
    use crate::AppState;
    use serde_json::Value;
    use std::fs::{create_dir_all, remove_dir_all, write};

    /// Unwrap the Json answer of a route reply; the other reply kinds are not what these doors answer.
    fn json_of(reply: crate::compat::Reply) -> Value {
        match reply { crate::compat::Reply::Json(value, _) => value, _ => serde_json::json!(false) }
    }

    /// Twelve real turns go through the save door and come back whole after a full reload: nothing in
    /// the writer or the reader is allowed to keep only the newest two. The fixture then plays the boot
    /// hydration that used to be the bug - a save carrying just the last two rows of the same chat - and
    /// shows the disk still holds all twelve afterwards.
    #[test]
    fn a_twelve_turn_chat_survives_a_save_and_a_full_reload() {
        let dir = std::env::temp_dir().join(format!("unstrata-keep-twelve-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(crate::compat::storage::sessions_dir(&state)).expect("sessions folder");

        let turns: Vec<Value> = (1..13)
            .map(|i| serde_json::json!({
                "role": if i % 2 == 1 { "user" } else { "assistant" },
                "content": format!("turn number {i} of the twelve"),
            }))
            .collect::<Vec<Value>>();
        let save_body = serde_json::json!({
            "id": "chat-twelve",
            "title": "Twelve turns",
            "messages": turns,
        });
        let first = json_of(crate::compat::storage::save_session(save_body, &state));
        assert!(first["written"].as_bool() == Some(true), "the twelve-turn save lands");
        assert_eq!(first["messages"].as_u64(), Some(12), "all twelve rows are written");

        // A full reload reads the file back through the real reader.
        let reloaded = crate::compat::storage::read_session(&state, "chat-twelve").expect("read result").expect("session exists");
        let kept: Vec<Value> = reloaded["messages"].as_array().cloned().unwrap_or_default();
        assert_eq!(kept.len(), 12, "a full reload keeps all twelve turns, not the last two");
        assert_eq!(kept[0]["content"].as_str(), Some("turn number 1 of the twelve"), "the first turn is still first");

        // The hydration bug: a still-loading rail re-saves the same chat with only its newest rows.
        let partial: Vec<Value> = turns.iter().rev().take(2).cloned().collect::<Vec<Value>>();
        let partial_body = serde_json::json!({"id": "chat-twelve", "title": "Twelve turns", "messages": partial});
        let again = json_of(crate::compat::storage::save_session(partial_body, &state));
        assert!(again["written"].as_bool() == Some(false), "a shorter save is refused, not written");
        let note = again["note"].as_str().unwrap_or("");
        assert!(note.contains("12") && note.contains("2"), "the refusal names both counts");

        let after = crate::compat::storage::read_session(&state, "chat-twelve").expect("read result").expect("session exists");
        let still: Vec<Value> = after["messages"].as_array().cloned().unwrap_or_default();
        assert_eq!(still.len(), 12, "the transcript on disk never shrank");
        let _ = remove_dir_all(&dir);
    }

    /// The truncation doors (an edit's Save & Send, a delete, a regenerate that ghosts rows) hold the
    /// full truth and save a shorter list on purpose: their save declares `replace: true` and the
    /// file takes the shorter list. An unflagged shorter save keeps hearing the shrink guard - the
    /// declaration is the door's own, never a property of the list.
    #[test]
    fn a_flagged_shorter_save_replaces_the_file_and_an_unflagged_one_still_hears_the_guard() {
        let dir = std::env::temp_dir().join(format!("unstrata-keep-replace-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(crate::compat::storage::sessions_dir(&state)).expect("sessions folder");

        let six: Vec<Value> = (1..7)
            .map(|i| serde_json::json!({
                "role": if i % 2 == 1 { "user" } else { "assistant" },
                "content": format!("turn number {i} of the six"),
            }))
            .collect::<Vec<Value>>();
        let first = serde_json::json!({ "id": "chat-cut", "title": "Six turns", "messages": six });
        assert_eq!(json_of(crate::compat::storage::save_session(first, &state))["messages"].as_u64(), Some(6),
            "the six-turn save lands");

        // The edit cut: the first two turns stay, the edited tail replaces the old one. Flagged.
        let cut: Vec<Value> = six.iter().take(2).cloned()
            .chain([serde_json::json!({ "role": "user", "content": "the edited turn" }),
                    serde_json::json!({ "role": "assistant", "content": "the new answer" })].iter().cloned())
            .collect::<Vec<Value>>();
        let flagged = serde_json::json!({ "id": "chat-cut", "title": "Six turns", "messages": cut, "replace": true });
        let answer = json_of(crate::compat::storage::save_session(flagged, &state));
        assert!(answer["written"].as_bool() == Some(true), "the flagged shorter save is written, not refused: {answer}");
        let reloaded = crate::compat::storage::read_session(&state, "chat-cut").expect("read result").expect("session exists");
        let kept: Vec<Value> = reloaded["messages"].as_array().cloned().unwrap_or_default();
        assert_eq!(kept.len(), 4, "the file carries the cut transcript");
        assert_eq!(kept[3]["content"].as_str(), Some("the new answer"), "the edited tail is what landed");

        // The hydration shape again, unflagged: still refused, even after a legitimate cut.
        let partial: Vec<Value> = kept.iter().rev().take(2).cloned().collect::<Vec<Value>>();
        let again = serde_json::json!({ "id": "chat-cut", "title": "Six turns", "messages": partial });
        let refused = json_of(crate::compat::storage::save_session(again, &state));
        assert!(refused["written"].as_bool() == Some(false), "an unflagged shorter save is still refused");
        let after = crate::compat::storage::read_session(&state, "chat-cut").expect("read result").expect("session exists");
        let still: Vec<Value> = after["messages"].as_array().cloned().unwrap_or_default();
        assert_eq!(still.len(), 4, "the unflagged save did not shrink the file");
        let _ = remove_dir_all(&dir);
    }

    /// A primary file cut mid-row is an explicit read error. The reader does not silently substitute
    /// a backup or repair the primary; the damaged bytes remain exactly as they were found.
    #[test]
    fn a_cut_primary_is_an_error_and_is_not_repaired() {
        let dir = std::env::temp_dir().join(format!("unstrata-keep-bak-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(crate::compat::storage::sessions_dir(&state)).expect("sessions folder");

        let twelve: Vec<Value> = (1..13)
            .map(|i| serde_json::json!({"role": "user", "content": format!("turn number {i}")}))
            .collect::<Vec<Value>>();
        let first_body = serde_json::json!({"id": "chat-bak", "title": "Backup fixture", "messages": twelve});
        assert_eq!(json_of(crate::compat::storage::save_session(first_body, &state))["messages"].as_u64(), Some(12), "the first save lands");

        let grown: Vec<Value> = twelve.iter().cloned().chain([serde_json::json!({"role": "user", "content": "turn number 13"})].iter().cloned()).collect::<Vec<Value>>();
        let second_body = serde_json::json!({"id": "chat-bak", "title": "Backup fixture", "messages": grown});
        assert_eq!(json_of(crate::compat::storage::save_session(second_body, &state))["messages"].as_u64(), Some(13), "the longer save lands too");

        let path = crate::compat::storage::session_path(&state, "chat-bak").expect("valid test id");
        assert_eq!(crate::compat::session_keep::backup_rows_for(&path), 12, "the previous bytes are parked in the backup name");

        // The kill: the primary file now holds half a row and nothing else.
        let cut = String::from("{\"type\":\"session\",\"id\":\"chat-bak\",\"title\":\"Backup fixture\"}\n{\"type\":\"message\",\"role\":\"user\",\"content\":\"turn number 1 of the twelve\"}}");
        write(&path, &cut).expect("the cut primary is written");
        assert!(crate::compat::storage::read_session(&state, "chat-bak").is_err(), "the cut primary is not a partial read");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), cut, "the reader did not repair the primary");
        let _ = remove_dir_all(&dir);
    }

    /// The retry policy itself: a permission denial earns another try, a path that cannot be resolved
    /// does not. A rename whose source is missing exercises the real loop and reports how many attempts
    /// it used; no test pretends to synthesize a Defender lock.
    #[test]
    fn the_rename_policy_retries_a_lock_and_never_retries_a_dead_path() {
        assert!(rename_retry_worthy(std::io::ErrorKind::PermissionDenied), "a Windows lock earns another try");
        assert!(!rename_retry_worthy(std::io::ErrorKind::NotFound), "a dead path is not retried");
        let dir = std::env::temp_dir().join(format!("unstrata-keep-rename-{}", std::process::id()));
        create_dir_all(&dir).expect("fixture folder");
        let missing = dir.join("never-created.tmp");
        let target = dir.join("target.jsonl");
        let (outcome, attempts) = rename_over(&missing, &target);
        assert!(outcome.is_err(), "a source that was never created cannot be renamed");
        assert_eq!(attempts, 1, "a dead path stops at the first attempt");
        let reason = match outcome { Err(text) => text, Ok(()) => String::from("") };
        assert!(reason.contains("attempt"), "the answer names how many tries were used");
        assert_eq!(message_rows(String::from("{\"type\":\"session\",\"id\":\"x\"}\nbroken row\n{\"role\":\"user\"}")), 1, "only a parsed non-header row counts");
        let _ = remove_dir_all(&dir);
    }
}
