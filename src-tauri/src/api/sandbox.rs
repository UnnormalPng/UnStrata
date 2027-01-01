//! Isolated execution of generated code. A role that writes code gets its answer run, not trusted: the
//! snippet lands in a sandbox folder under the app's own data folder, runs with a wall-clock ceiling, and
//! its stdout and stderr are captured separately. A failure is handed back to the coder with the stderr
//! named, and the corrected snippet is run again - twice at most, never a loop that burns the worker.
//!
//! Nothing here widens the scope of the tool door: the sandbox is a folder this app created, the runner is
//! one of the two it knows, and a snippet that names a command the tool guard blocks stays blocked.

use super::roles;
use super::{AppState, Bytes, StatusCode};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The two runners this app knows. A snippet in any other language is refused rather than guessed at.
pub fn runner_of(language: &str) -> Option<(&'static str, &'static str)> {
    match language {
        "js" => Some(("node.exe", "snippet.js")),
        "ps1" => Some(("powershell.exe", "snippet.ps1")),
        _ => None,
    }
}

/// The ceiling on a snippet: a generated file that fills a screen is not a snippet.
pub const SNIPPET_MAX: usize = 20_000;
/// The wall clock a sandboxed snippet gets before it is cut.
pub const RUN_TIMEOUT_SEC: u64 = 20;
/// How much of each stream is kept: the tail is what names the failure.
pub const STREAM_MAX: usize = 4_000;
/// How many fix rounds the coder gets. Two, then the failure is reported as it is.
pub const FIX_ROUNDS: usize = 2;

/// Each run of a snippet gets its own folder inside the sandbox, so two asks that are alive at once -
/// two roles asking in one turn, or a first attempt and its fix round overlapping - can never write over
/// one another's file or delete it mid-run. The mark counts runs for this process; the id separates
/// processes, which is what a second window would need even though this release serves only one.
static SNIPPET_MARK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The folder generated code runs from. Package 2 moved it from the app's data folder to the one
/// consistent path `%TEMP%\unstrata_sandbox\bin`: a snippet that compiles or drops a binary lands
/// somewhere stable, which is what lets the Defender lock ladder and the Restart Manager talk
/// about the same file a scan touched. Each run still gets its own `run-<mark>` subfolder, so two
/// snippets alive at once never share a file.
pub fn sandbox_dir(_state: &AppState) -> PathBuf {
    crate::win::sandbox_bin_dir()
}

/// The tail of a captured stream, so a long trace still names the defect at the end where it lives.
pub fn tail(text: String) -> String {
    if text.len() <= STREAM_MAX {
        return text;
    }
    let start = text.len() - STREAM_MAX;
    let mut at = start;
    while at < text.len() && !text.is_char_boundary(at) {
        at += 1;
    }
    text[at..].to_string()
}

/// The second ask to the coder: the failure is named, the code is carried, and nothing else is asked for.
pub fn fix_note(language: &str, code: &str, stderr: &str, exit_code: i32) -> String {
    format!(
        "This {language} snippet failed with exit code {exit_code}.\n--- stderr ---\n{}\n--- code ---\n{}\nAnswer with the corrected snippet only, in one block, no commentary.",
        stderr, code
    )
}

/// One run of one snippet. The runner is resolved from the language, the folder is this app's own, and a
/// snippet that outlives the ceiling is cut rather than waited on.
pub async fn run_snippet(state: &AppState, dir: &Path, language: &str, code: &str) -> Result<Value, String> {
    if crate::api::tools::plan_mode_active(state) {
        return Err(String::from("plan mode is read-only: sandbox execution refused"));
    }
    let Some((runner, file)) = runner_of(language) else {
        return Err(format!("this app runs snippets in js and ps1 only; \"{language}\" is not one of them"));
    };
    if code.chars().count() > SNIPPET_MAX {
        return Err(format!("a snippet longer than {SNIPPET_MAX} characters is not a snippet"));
    }
    if let Some(reason) = crate::api::tools::tools_guard_reason(code) {
        return Err(reason);
    }
    if crate::api::tools::path_has_reparse_point(dir, true) {
        return Err(String::from("the sandbox folder or one of its parents is a reparse point"));
    }
    std::fs::create_dir_all(dir).map_err(|why| format!("the sandbox folder could not be made: {why}"))?;
    if crate::api::tools::path_has_reparse_point(dir, false) {
        return Err(String::from("the sandbox folder is not a regular directory"));
    }
    let mark = SNIPPET_MARK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let run_dir = dir.join(format!("run-{}-{}", std::process::id(), mark));
    std::fs::create_dir(&run_dir).map_err(|why| format!("the sandbox run folder could not be made: {why}"))?;
    if crate::api::tools::path_has_reparse_point(&run_dir, false) {
        let _ = std::fs::remove_dir(&run_dir);
        return Err(String::from("the sandbox run folder is not a regular directory"));
    }
    let path = run_dir.join(file);
    let write_result = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .and_then(|mut file| std::io::Write::write_all(&mut file, code.as_bytes()));
    if let Err(why) = write_result {
        let _ = std::fs::remove_dir_all(&run_dir);
        return Err(format!("the snippet could not be written: {why}"));
    }

    let started = std::time::Instant::now();
    let spec = crate::process_runner::ProcessSpec::new(runner, &run_dir, Duration::from_secs(RUN_TIMEOUT_SEC))
        .args(vec![path.to_string_lossy().to_string()])
        .output_caps(STREAM_MAX.saturating_mul(16), STREAM_MAX.saturating_mul(16));
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let waited = crate::process_runner::run_async(spec, cancel).await;
    let _ = std::fs::remove_dir_all(&run_dir);
    let duration_ms = started.elapsed().as_millis() as u64;

    match waited {
        Ok(output) if output.timed_out => Ok(serde_json::json!({
            "ok": false,
            "exitCode": -1,
            "stdout": "",
            "stderr": format!("cut after {RUN_TIMEOUT_SEC}s"),
            "durationMs": duration_ms,
            "language": language,
            "runner": runner,
            "runFolder": run_dir.display().to_string(),
            "timedOut": true,
        })),
        Ok(output) if output.cancelled => Ok(serde_json::json!({
            "ok": false,
            "exitCode": -1,
            "stdout": "",
            "stderr": "cut because the request was cancelled",
            "durationMs": duration_ms,
            "language": language,
            "runner": runner,
            "runFolder": run_dir.display().to_string(),
            "timedOut": true,
        })),
        Ok(output) => {
            if let Some(reason) = output.cleanup_error {
                return Err(format!("the runner cleanup failed: {reason}"));
            }
            Ok(serde_json::json!({
                "ok": output.exit_code == 0,
                "exitCode": output.exit_code,
                "stdout": tail(output.stdout_text()),
                "stderr": tail(output.stderr_text()),
                "durationMs": duration_ms,
                "language": language,
                "runner": runner,
                "runFolder": run_dir.display().to_string(),
                "timedOut": false,
            }))
        }
        Err(why) => Err(format!("the runner could not be waited on: {why}")),
    }
}

/// `POST /api/roles/run` - run a snippet, and if it fails, let the coder fix it and run it again.
pub async fn run(state: &AppState, body: Bytes) -> Result<Value, String> {
    if crate::api::tools::plan_mode_active(state) {
        return Err(String::from("plan mode is read-only: sandbox execution refused"));
    }
    let parsed: Value = serde_json::from_slice(&body).map_err(|_| "a run ask needs a JSON body".to_string())?;
    let language = parsed.get("language").and_then(Value::as_str).unwrap_or("");
    let code = parsed.get("code").and_then(Value::as_str).unwrap_or("");
    if code.trim().is_empty() {
        return Err("the run ask was given no code".to_string());
    }
    let dir = sandbox_dir(state);
    let mut rounds = 0usize;
    let mut current = code.to_string();
    loop {
        rounds += 1;
        let answer = run_snippet(state, &dir, language, &current).await?;
        if answer["ok"].as_bool().unwrap_or(false) {
            return Ok(serde_json::json!({ "ok": true, "rounds": rounds, "answer": answer }));
        }
        if rounds > FIX_ROUNDS {
            return Ok(serde_json::json!({ "ok": false, "rounds": rounds, "answer": answer }));
        }
        let note = fix_note(language, &current, answer["stderr"].as_str().unwrap_or(""), answer["exitCode"].as_i64().unwrap_or(-1) as i32);
        match roles::complete("coder", &note, None).await {
            Ok(fixed) => {
                let text = fixed.text;
                current = strip_fence(&text);
                if current.trim().is_empty() {
                    return Ok(serde_json::json!({ "ok": false, "rounds": rounds, "answer": answer, "note": "the coder answered with no code" }));
                }
            }
            Err(why) => return Ok(serde_json::json!({ "ok": false, "rounds": rounds, "answer": answer, "note": why })),
        }
    }
}

/// The door answer: a run that failed is a refusal with the failure named, never a 200 with a broken run.
pub async fn door(state: &AppState, body: Bytes) -> (Value, StatusCode) {
    if crate::api::tools::plan_mode_active(state) {
        return (
            crate::api::tools::plan_mode_refusal_value("/api/roles/run"),
            StatusCode::FORBIDDEN,
        );
    }
    match run(state, body).await {
        Ok(answer) => {
            let status = if answer["ok"].as_bool().unwrap_or(false) { StatusCode::OK } else { StatusCode::BAD_REQUEST };
            (answer, status)
        }
        Err(why) => (serde_json::json!({ "error": why }), StatusCode::BAD_REQUEST),
    }
}

/// A worker wraps code in a fence more often than it hands it over bare; the fence is consumed, not kept.
pub fn strip_fence(text: &str) -> String {
    let mut lines: Vec<&str> = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            inside = !inside;
            continue;
        }
        if inside {
            lines.push(line);
        }
    }
    if lines.is_empty() {
        return text.to_string();
    }
    lines.join("\n")
}