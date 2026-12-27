//! Windows hooks this app offers the model: the clipboard, the window in front of the person, and the
//! working tree's own diff. All three are read from the OS rather than inferred, and every one of them
//! refuses with the reason when the OS has nothing to say.
//!
//! None of these is a place to run a command: `git diff` is one fixed argv, run in a directory this
//! host already scoped. A request body cannot widen that scope, and cannot choose the program.

use super::tools::{global_tool_scope, tool_scope_root, tools_cwd};
use super::{AppState, Bytes, StatusCode};
use crate::win;
use serde_json::{json, Value};
use std::path::PathBuf;

/// A diff of a whole tree is not something a model should read in one pass. The tail is what names the
/// defect, so the tail survives and the answer says how much was dropped.
pub const DIFF_MAX: usize = 200_000;

/// The clipboard read is capped by the kernel layer; this is the number the answer reports with it.
pub const CLIPBOARD_MAX: usize = win::CLIPBOARD_MAX_CHARS;

/// Keep the end of a stream on a character boundary. A stream cut mid-character would hand the model a
/// replacement glyph where a word used to be.
pub fn clip(text: String, max: usize) -> String {
    if text.len() <= max {
        return text;
    }
    let mut start = text.len() - max;
    while start > 0 && !text.is_char_boundary(start) {
        start += 1;
    }
    text[start..].to_string()
}

/// `GET /api/native/clipboard`. A clipboard another program is holding is refused, not answered with
/// an empty string that reads like a clean read of an empty clipboard.
pub fn clipboard_read() -> (Value, StatusCode) {
    match win::clipboard_text() {
        Ok(text) => {
            let chars = text.chars().count();
            (
                json!({ "text": text, "chars": chars, "max": CLIPBOARD_MAX, "truncated": chars >= CLIPBOARD_MAX }),
                StatusCode::OK,
            )
        }
        Err(why) => (json!({ "error": why }), StatusCode::BAD_REQUEST),
    }
}

/// `POST /api/native/clipboard`. Text goes in as text; an empty ask is refused because wiping the
/// clipboard is a change to the person's machine, not a no-op.
pub fn clipboard_write(body: Bytes) -> (Value, StatusCode) {
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let text = parsed.get("text").and_then(Value::as_str).unwrap_or("");
    if text.trim().is_empty() {
        return (json!({ "error": "the clipboard write was given no text" }), StatusCode::BAD_REQUEST);
    }
    match win::clipboard_set(text) {
        Ok(()) => (json!({ "ok": true, "chars": text.chars().count() }), StatusCode::OK),
        Err(why) => (json!({ "error": why }), StatusCode::BAD_REQUEST),
    }
}

/// `GET /api/native/window`. A desktop with no foreground window is answered honestly: there is no
/// caption to report, and inventing one would send the model off to a window that does not exist.
pub fn window() -> (Value, StatusCode) {
    match win::foreground_window() {
        Some((title, pid)) => (json!({ "title": title, "pid": pid }), StatusCode::OK),
        None => (json!({ "error": "no window is in front of this desktop" }), StatusCode::BAD_REQUEST),
    }
}

/// One fixed argv, run in a scoped directory. `git` is chosen here, never by the request body.
fn run_diff(cwd: PathBuf) -> Result<Value, String> {
    let output = crate::process_runner::run_sync(
        crate::process_runner::ProcessSpec::new("git", &cwd, std::time::Duration::from_secs(10))
            .args(vec![String::from("diff"), String::from("--no-color")])
            .output_caps(DIFF_MAX.saturating_mul(2), DIFF_MAX.saturating_mul(2)),
    )
    .map_err(|why| format!("git is not reachable on this PC: {why}"))?;
    if output.timed_out {
        return Err(String::from("git diff exceeded its 10 second budget"));
    }
    if output.exit_code != 0 {
        let stderr = output.stderr_text();
        // A folder that is not a working tree is a state of the world, not a bad request: the release
        // root of a shipped bundle carries no `.git` at all, and a plate that asks for a diff there
        // deserves the sentence "there is no tree here" rather than a refusal that the page logs as a
        // failed load. git's own first line says exactly that - with a capital N, and in 129 it is a
        // warning rather than a fatal - so the test is made on the lower-cased text.
        if stderr.to_lowercase().contains("not a git repository") {
            return Ok(json!({
                "cwd": cwd.display().to_string(),
                "text": "",
                "chars": 0,
                "truncated": false,
                "repository": false,
                "note": format!("{} is not a git working tree, so there is no diff to read", cwd.display())
            }));
        }
        // The first line is the sentence; the rest of git's stderr is a usage block that buries it.
        let reason = stderr
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("")
            .to_string();
        return Err(format!(
            "git diff failed in {} ({}): {}",
            cwd.display(),
            output.exit_code,
            clip(reason, 200)
        ));
    }
    let text = output.stdout_text();
    let chars = text.chars().count();
    Ok(json!({
        "cwd": cwd.display().to_string(),
        "repository": true,
        "text": clip(text.clone(), DIFF_MAX),
        "chars": chars,
        "truncated": chars > DIFF_MAX,
    }))
}

/// `POST /api/native/diff`. The directory comes from the same scope rule the tool runner uses: inside
/// the tool scope root (the stored workspace root, else the release folder) unless the host opened
/// the scope. The kernel call runs on a blocking thread, so a large tree never stalls the request loop.
pub async fn diff(state: &AppState, body: Bytes) -> (Value, StatusCode) {
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let cwd = match tools_cwd(&tool_scope_root(state), parsed.get("cwd").and_then(Value::as_str), global_tool_scope(state)) {
        Ok(path) => path,
        Err(why) => return (json!({ "error": why }), StatusCode::BAD_REQUEST),
    };
    match tokio::task::spawn_blocking(move || run_diff(cwd)).await {
        Ok(Ok(answer)) => (answer, StatusCode::OK),
        Ok(Err(why)) => (json!({ "error": why }), StatusCode::BAD_REQUEST),
        Err(_) => (json!({ "error": "the diff worker did not finish" }), StatusCode::BAD_REQUEST),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// AUDIT2-004: a release folder carries no git tree, and the diff door used to answer that with a
    /// refusal carrying git's whole usage block. The page logged it as a failed load on every fresh
    /// start. A folder that is not a working tree is a state of the world: the door answers it as one,
    /// with a sentence a person can read.
    #[test]
    fn a_folder_that_is_not_a_git_tree_answers_a_diff_instead_of_a_refusal() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-difftree-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp folder");
        let answer = run_diff(dir.clone()).expect("a folder with no tree is answered, not refused");
        assert_eq!(answer["repository"], serde_json::json!(false), "the door says there is no tree");
        assert_eq!(answer["chars"], 0, "and an empty diff, not an invented one");
        let note = answer["note"].as_str().unwrap_or_default().to_string();
        assert!(note.contains("not a git working tree"), "the note names the state: {note}");
        assert!(!note.contains("usage:"), "git's usage block never reaches the answer: {note}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
