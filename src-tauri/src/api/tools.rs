use super::*;
// The seeker's session index lives in AppState, so its entry type is named here once.
use crate::search_engine;
// The native command runner and response readers use these stream traits.
use std::io::Read;


/// Limits of the native runner. The reply keeps the field names the retired Python runner answered,
/// so the UI and the agent tool schema need no change.
pub const TOOLS_TIMEOUT_SEC: u64 = 30;
pub const TOOLS_MAX_COMMAND_CHARS: usize = 4000;
pub const TOOLS_MAX_OUTPUT_CHARS: usize = 200_000;
/// Capture files can be spooled for later paging, but no reader may allocate without a ceiling.
pub(crate) const TOOL_FILE_READ_MAX_BYTES: usize = 50 * 1024 * 1024;

/// Fold a command line into the shape the deny-list reads. `cmd.exe` escapes a special character
/// with `^`, so `r^d /s /q` runs as `rd /s /q` and `t^askkill /im legacy.exe` runs as `taskkill`;
/// quoting a token (`"rd"` , `r"d"`) splits it the same way. Both tricks hide a denied action from a
/// needle that only looks at the literal text, so the guard reads the folded line: every `^` is
/// dropped, every quote character is dropped, runs of whitespace collapse to one space. The command
/// that actually runs is never changed - this is the reading side only.
pub(crate) fn fold_command(command: &str) -> String {
    let mut out = String::with_capacity(command.len());
    for ch in command.chars() {
        match ch {
            '^' | '"' | '\'' => continue,
            c if c.is_whitespace() => {
                if !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            c => out.push(c),
        }
    }
    out.trim().to_lowercase()
}

/// The images this host must never be asked to end. Killing the host or its engine mid-run drops the
/// window and the weights without an exit path, so the request is refused before anything runs.
pub(crate) const SELF_PROCESS_IMAGES: [&str; 3] = ["unstrata.exe", "unstrata_v2.exe", "llama-server.exe"];

/// Whether a line ends one of this host's own processes - by image name, or by the PID of this very
/// process. `taskkill /pid 1234` names no image, so the numeric target is compared against
/// `std::process::id()`; a PID the caller invented is not this process and is left alone.
pub(crate) fn self_kill_attempt(folded: &str, own_pid: u32) -> bool {
    let killer = folded.contains("taskkill") || folded.contains("stop-process") || folded.contains("kill-process");
    if !killer {
        return false;
    }
    if SELF_PROCESS_IMAGES.iter().any(|image| folded.contains(image)) {
        return true;
    }
    // `/pid 1234`, `-Id 1234`, `/pid=1234`: the number sits after the flag, or after an '='.
    let tokens: Vec<&str> = folded.split_whitespace().collect();
    for (index, token) in tokens.iter().enumerate() {
        let flag = match token.split_once('=') {
            Some((head, value)) => {
                let name = head.trim_start_matches(|c: char| c == '-' || c == '/');
                if name == "pid" || name == "id" {
                    if let Ok(target) = value.parse::<u32>() {
                        if target == own_pid {
                            return true;
                        }
                    }
                }
                name
            }
            None => token.trim_start_matches(|c: char| c == '-' || c == '/'),
        };
        if flag != "pid" && flag != "id" {
            continue;
        }
        if let Some(next) = tokens.get(index + 1) {
            if let Ok(target) = next.parse::<u32>() {
                if target == own_pid {
                    return true;
                }
            }
        }
    }
    false
}

/// A PowerShell flag that hands the shell a base64 blob. `-e`, `-ec`, `-enc` and `-encodedcommand`
/// are the four spellings; the blob cannot be read, so the whole form is refused. The flag is only
/// honoured after a `powershell`/`pwsh` token, so `grep -e pattern` stays legal.
pub(crate) fn powershell_encoded(folded: &str) -> bool {
    let mut after_shell = false;
    for token in folded.split_whitespace() {
        if token == "powershell" || token == "pwsh" || token.ends_with("powershell.exe") || token.ends_with("pwsh.exe") {
            after_shell = true;
            continue;
        }
        if !after_shell {
            continue;
        }
        let flag = token.trim_start_matches('-').trim_start_matches('/');
        if flag == "e" || flag == "ec" || flag == "enc" || flag == "encodedcommand" {
            return true;
        }
    }
    false
}

/// Filesystem-wide destruction is not what an agent runtime should ever run. The deny-list is
/// deliberately narrow: ordinary repo work (git, python, builds, tests) is untouched. Every needle is
/// matched against `fold_command`, so a caret-escaped or quoted spelling lands on the same needle.
pub(crate) fn tools_guard_reason(command: &str) -> Option<String> {
    const DENY: [(&str, &str); 14] = [
        ("rm -rf /", "rm -rf of a root path"),
        ("rm -rf *", "rm -rf of a wildcard root"),
        ("del /s", "recursive file delete"),
        ("rd /s", "recursive directory delete"),
        ("rmdir /s", "recursive directory remove"),
        ("format c:", "drive format"),
        ("mkfs", "filesystem rebuild"),
        ("reg delete hklm", "registry hive delete"),
        ("reg delete hkcu", "registry hive delete under the current user"),
        ("shutdown /", "system shutdown"),
        ("remove-item -recurse", "recursive removal"),
        ("remove-item -force -recurse", "recursive forced removal"),
        ("/purge", "copy that deletes the destination's extra files"),
        ("del /f /s /q c:\\windows", "deleting the Windows tree"),
    ];
    let folded = fold_command(command);
    // An encoded PowerShell payload is a base64 blob: the guard cannot read what it runs, so the
    // whole form is refused rather than inspected. The same blob is how a prompt-injected command
    // hides its real body from every needle below.
    if powershell_encoded(&folded) {
        return Some(String::from("refused by guard: an encoded PowerShell command (-e / -ec / -enc / -encodedcommand) hides what it runs"));
    }
    // `robocopy Release data /MIR` names the switch apart from the program, so the pair is matched as
    // two tokens rather than as one adjacent needle.
    if folded.contains("robocopy") && (folded.contains("/mir") || folded.contains("/purge")) {
        return Some(String::from(
            "refused by guard: a mirror copy (robocopy /MIR or /PURGE) deletes everything the destination holds that the source no longer has",
        ));
    }
    for (needle, why) in DENY {
        if folded.contains(needle) {
            return Some(format!("refused by guard: {why}"));
        }
    }
    // The needles above read a phrase in one order, but cmd.exe takes its switches in any order, so
    // `del /q /s /f docs` deletes exactly as `del /s /q docs` does and slips past the adjacent needle.
    // The recursive trio is therefore matched by token - the program anywhere on the line plus a
    // recursive switch anywhere on the line - rather than by adjacency. An additive copy (xcopy, robocopy
    // without /MIR or /PURGE) names no such program and stays legal.
    let words: Vec<&str> = folded.split_whitespace().collect();
    let recursive_program = words.iter().any(|word| {
        let name = word.trim_start_matches(|c: char| c == '-' || c == '/');
        name == "del" || name == "erase" || name == "rd" || name == "rmdir"
    });
    let recursive_switch = words.iter().any(|word| {
        let flag = word.trim_start_matches(|c: char| c == '-' || c == '/');
        flag == "s" || flag.starts_with("s:")
    });
    if recursive_program && recursive_switch {
        return Some(String::from("refused by guard: a recursive delete (del / erase / rd / rmdir with /s in any switch order)"));
    }
    if self_kill_attempt(&folded, std::process::id()) {
        return Some(String::from(
            "refused by guard: this host ends its own processes only through its exit path - a command may not taskkill or Stop-Process unstrata.exe, unstrata_v2.exe, legacy.exe or this process's PID",
        ));
    }
    None
}

/// Whether this host lets a command run outside the release root. The request body cannot grant it:
/// a payload that sets `allow_any_cwd` would let the model walk out of the workspace into the whole
/// drive. Only an explicit host setting opens the scope - `UNSTRATA_TOOL_SCOPE_GLOBAL=1` in the
/// environment, or `{"globalScope": true}` in `data/tool_scope.json`.
pub(crate) fn global_tool_scope(state: &AppState) -> bool {
    if std::env::var("UNSTRATA_TOOL_SCOPE_GLOBAL").ok().map(|v| v.trim() == "1").unwrap_or(false) {
        return true;
    }
    let Ok(raw) = std::fs::read(state.data_dir.join("tool_scope.json")) else {
        return false;
    };
    serde_json::from_slice::<Value>(&raw)
        .ok()
        .and_then(|v| v["globalScope"].as_bool())
        .unwrap_or(false)
}

// ---- Stage 9.7c: the workspace root the file and command doors are scoped to ----

/// The file the chosen workspace root is stored in, beside the tool scope switch: one JSON object
/// `{"root": "..."}` naming the absolute folder the person picked for the file and command tools to
/// work inside. Written only through the guarded `/api/workspace` door, which validates first.
const WORKSPACE_FILE: &str = "workspace_root.json";

/// The stored workspace root when it still names a folder that exists. No file, an unreadable file,
/// or a folder that has since moved all answer None, so a stale pointer can never hand a tool a
/// folder that is not there: the doors fall back to the release's own folder instead.
pub(crate) fn stored_workspace_root(state: &AppState) -> Option<PathBuf> {
    let raw = std::fs::read(state.data_dir.join(WORKSPACE_FILE)).ok()?;
    let value: Value = serde_json::from_slice(&raw).ok()?;
    let text = value["root"].as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    let path = PathBuf::from(text);
    path.is_dir().then_some(path)
}

/// The root the `tools_cwd` rule and the file doors treat as home: the stored workspace root when
/// one is set and still exists, else this release's own folder. The default keeps every door
/// byte-identical to the pre-workspace behavior; setting a workspace only moves the boundary.
pub(crate) fn tool_scope_root(state: &AppState) -> PathBuf {
    stored_workspace_root(state).unwrap_or_else(|| state.exe_dir.clone())
}

/// UI Overhaul 2: the standing workspace rules as one ephemeral block. `AGENTS.md` in the active
/// workspace root first, `.unstrata\rules.md` as the nested alternative; both may ride. Bounded and
/// sanitized for the prompt; the caller attaches the block to the newest outbound turn alone, so
/// frame 0 and the engine's cached prefix stay byte-identical while the rules file changes.
pub(crate) fn workspace_rules_block(state: &AppState) -> String {
    const RULES_CAP: usize = 4000;
    let root = tool_scope_root(state);
    let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Workspace).with_data_dir(&state.data_dir);
    let candidates = [root.join("AGENTS.md"), root.join(".unstrata").join("rules.md")];
    let mut parts: Vec<String> = Vec::new();
    for candidate in candidates {
        let Ok(path) = gate.resolve(&candidate.to_string_lossy(), crate::path_gate::AccessMode::Read) else { continue };
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let head: String = trimmed.chars().take(RULES_CAP).collect();
        parts.push(format!("[workspace rules from {}]\n{}", display_path(&path), head));
    }
    if parts.is_empty() {
        return String::new();
    }
    crate::web::crawler::sanitize_for_prompt(&parts.join("\n\n"))
}

/// The folders a workspace root may never name: the OS's own tree and this app's user-data
/// folders. Both the folder itself and everything inside it are protected, and the comparison is
/// case-insensitive because Windows paths are.
fn protected_workspace_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push_env = |name: &str, fallback: &str| {
        let value = std::env::var(name).unwrap_or_else(|_| String::from(fallback));
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            dirs.push(PathBuf::from(trimmed));
        }
    };
    push_env("SystemRoot", "C:\\Windows");
    push_env("windir", "C:\\Windows");
    push_env("ProgramW6432", "C:\\Program Files");
    push_env("ProgramFiles", "C:\\Program Files");
    push_env("ProgramFiles(x86)", "C:\\Program Files (x86)");
    push_env("ProgramData", "C:\\ProgramData");
    // This app's own user-data folders, the ones the operating rules of this project never touch:
    // %LOCALAPPDATA%\Legacy, %APPDATA%\Legacy, Documents\Legacy and Documents\UnStrata\Models.
    for name in ["LOCALAPPDATA", "APPDATA"] {
        if let Ok(base) = std::env::var(name) {
            let base = base.trim();
            if !base.is_empty() {
                dirs.push(PathBuf::from(base).join("UnStrata"));
            }
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let profile = profile.trim();
        if !profile.is_empty() {
            let docs = PathBuf::from(profile).join("Documents");
            dirs.push(docs.join("UnStrata"));
            dirs.push(docs.join("UnStrata").join("Models"));
        }
    }
    dirs.retain(|p| !p.as_os_str().is_empty());
    dirs
}

/// The protected folder a candidate sits on or inside, compared case-insensitively on component
/// boundaries so `C:\Windows-Evil` does not read as inside `C:\Windows`.
pub(crate) fn protected_workspace_hit(candidate: &Path) -> Option<PathBuf> {
    for dir in protected_workspace_dirs() {
        if crate::path_gate::paths_contained(&dir, candidate) {
            return Some(dir);
        }
    }
    None
}

/// The gate every `/api/workspace` write passes through. A candidate must be an absolute path
/// naming a folder that exists, and it may never be a drive root, a dot-dot walk, a folder inside
/// the OS tree, or a folder inside this app's own data folders. The checks run on the given text
/// first (so a protected path is refused even when it does not exist) and the answer is the
/// canonical spelling of the folder.
#[cfg(test)]
pub(crate) fn validate_workspace_root(raw: &str) -> Result<PathBuf, String> {
    validate_workspace_root_with_data(raw, None)
}

pub(crate) fn validate_workspace_root_with_data(raw: &str, data_dir: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(hit) = protected_workspace_hit(Path::new(raw)) {
        return Err(format!(
            "the workspace root {raw} sits inside the protected folder {}; the OS tree and this app's own data folders are never a workspace",
            hit.display()
        ));
    }
    let chosen = crate::path_gate::validate_workspace_root(raw, data_dir)?;
    if let Some(hit) = protected_workspace_hit(&chosen) {
        return Err(format!(
            "the workspace root {} sits inside the protected folder {}; the OS tree and this app's own data folders are never a workspace",
            chosen.display(),
            hit.display()
        ));
    }
    Ok(chosen)
}

/// Persist a validated workspace root, or clear the choice when the request names no path. The
/// store never holds a folder that `validate_workspace_root` would refuse, and a cleared store
/// falls the doors back to the release's own folder.
pub(crate) fn store_workspace_root(state: &AppState, raw: &str) -> Result<PathBuf, String> {
    let chosen = validate_workspace_root_with_data(raw, Some(&state.data_dir))?;
    std::fs::create_dir_all(&state.data_dir).map_err(|e| format!("the data folder cannot be created: {e}"))?;
    let body = serde_json::json!({ "root": chosen.display().to_string(), "setAtMs": super::now_ms() });
    crate::compat::atomic_write_file(&state.data_dir.join(WORKSPACE_FILE), &body.to_string())
        .map_err(|e| format!("the workspace choice cannot be written: {e}"))?;
    Ok(chosen)
}

/// Drop the stored choice: the file and command doors return to the release's own folder.
pub(crate) fn clear_workspace_root(state: &AppState) {
    let _ = std::fs::remove_file(state.data_dir.join(WORKSPACE_FILE));
}

/// The answer `GET /api/workspace` gives: the effective root, the release folder it defaults to,
/// and where the effective one came from.
pub(crate) fn workspace_view(state: &AppState) -> Value {
    let stored = stored_workspace_root(state);
    let effective = stored.clone().unwrap_or_else(|| state.exe_dir.clone());
    serde_json::json!({
        "ok": true,
        "root": effective.display().to_string(),
        "defaultRoot": state.exe_dir.display().to_string(),
        "source": if stored.is_some() { "stored" } else { "default" },
        "globalScope": global_tool_scope(state),
    })
}

/// The working directory a command may run in. It must be an existing directory, and by default it
/// must sit inside the tool scope root (the release's own folder, or the stored workspace root).
/// `allow_any` comes from the host setting, never from the request body.
pub(crate) fn tools_cwd(root: &Path, cwd: Option<&str>, allow_any: bool) -> Result<PathBuf, String> {
    tools_cwd_with_data(root, cwd, allow_any, None)
}

pub(crate) fn tools_cwd_with_data(root: &Path, cwd: Option<&str>, allow_any: bool, data_dir: Option<&Path>) -> Result<PathBuf, String> {
    crate::path_gate::validate_tools_cwd(root, cwd, allow_any, data_dir)
}

/// Split one command line into argv without a shell. Quotes are consumed rather than kept, so
/// `"quoted argument"` reaches the program as `quoted argument`; Windows backslashes stay intact.
pub(crate) fn tools_split(command: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    for ch in command.chars() {
        if ch == '"' {
            quoted = !quoted;
            continue;
        }
        if !quoted && matches!(ch, ' ' | '\t' | '\n' | '\r') {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            continue;
        }
        current.push(ch);
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Keep the tail of a stream so a chatty command cannot flood the model context.
pub(crate) fn tools_tail(text: String) -> String {
    let count = text.chars().count();
    if count <= TOOLS_MAX_OUTPUT_CHARS {
        return text;
    }
    let kept: String = text.chars().skip(count - TOOLS_MAX_OUTPUT_CHARS).collect();
    format!("[... {} characters dropped; tail shown ...]\n{}", count - TOOLS_MAX_OUTPUT_CHARS, kept)
}

/// Phase 9, item 5: what one command answer may carry inline. A command that prints a megabyte of log
/// used to be cut to a tail with no way back, so the model re-ran the whole command to see the middle.
/// Now the full bytes are spilled to a file this host owns and the answer names it; a read of that
/// spool is paged so paging cannot put the megabyte back into the prompt in one call.
pub(crate) const TOOLS_INLINE_PREVIEW_CHARS: usize = 8 * 1024;
pub(crate) const TOOLS_SPOOL_PAGE_CHARS: usize = 28 * 1024;

/// The inline form of a captured stream: head and tail with the gap named, inside the preview budget.
pub(crate) fn tools_inline_preview(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= TOOLS_INLINE_PREVIEW_CHARS {
        return text.to_string();
    }
    let head: String = chars[..2048].iter().collect();
    let tail: String = chars[chars.len() - (TOOLS_INLINE_PREVIEW_CHARS - 2048)..].iter().collect();
    format!("{head}\n...[the full output is in the spool file this answer names; {0} characters were not shown inline]...\n{tail}", chars.len() - TOOLS_INLINE_PREVIEW_CHARS)
}

static LIVE_TOOL_FILES: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

fn live_tool_file(path: &Path) -> bool {
    let files = LIVE_TOOL_FILES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    files.iter().any(|held| held == path)
}

/// Keep a capture or spool fragment out of the age-based sweep while its writer is alive. The lock
/// is held only for the small registry operation, never for file I/O.
struct LiveToolFile {
    path: PathBuf,
}

impl LiveToolFile {
    fn new(path: &Path) -> Self {
        let mut files = LIVE_TOOL_FILES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if !files.iter().any(|held| held == path) {
            files.push(path.to_path_buf());
        }
        Self { path: path.to_path_buf() }
    }
}

impl Drop for LiveToolFile {
    fn drop(&mut self) {
        let mut files = LIVE_TOOL_FILES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        files.retain(|held| held != &self.path);
    }
}

/// Where a stream too large for the answer went. The file lives under `data/temp` with the rest of this
/// host's scratch and is swept by the same pass that sweeps the capture files.
pub(crate) fn spool_tool_output(tmp: &Path, nonce: u128, stream: &str, text: &str) -> Option<std::path::PathBuf> {
    let name = format!("tool-spool-{nonce}-{stream}");
    let (path, mut file) = crate::compat::create_unique_temp_file(tmp, &name).ok()?;
    let _live = LiveToolFile::new(&path);
    let result = std::io::Write::write_all(&mut file, text.as_bytes()).and_then(|_| file.sync_all());
    drop(file);
    if result.is_err() {
        let _ = std::fs::remove_file(&path);
        return None;
    }
    let text_path = path.with_extension("txt");
    if text_path != path {
        if path_has_reparse_point(&text_path, true) || std::fs::rename(&path, &text_path).is_err() {
            let _ = std::fs::remove_file(&path);
            return None;
        }
    }
    Some(text_path)
}

/// Phase 9, item 4: the PowerShell shapes that make a healthy run look like a failure. Windows
/// PowerShell turns the ordinary `stderr` of `cargo`, `git`, `rg` or `node` into a terminating
/// `NativeCommandError` when the script set `$ErrorActionPreference = 'Stop'`, and PowerShell 7 adds
/// `$PSNativeCommandUseErrorActionPreference`, which does the same for any native command that writes
/// to `stderr` at all. A model writes `Stop` because that is good practice in a script, then reads a
/// compile that finished cleanly as a failure. The host rewrites the two settings it knows are wrong
/// for a CLI run, adds `-NoProfile` so a profile cannot change the answer between runs, and says what
/// it changed. The command's own logic is never touched.
pub(crate) fn powershell_rewrites(command: &str) -> (String, Vec<&'static str>) {
    let mut notes: Vec<&'static str> = Vec::new();
    let lowered_cmd = command.to_ascii_lowercase();
    if !(lowered_cmd.contains("powershell") || lowered_cmd.contains("pwsh")) {
        return (command.to_string(), notes);
    }
    let mut line = String::from(command);

    if !line.to_ascii_lowercase().contains("-noprofile") {
        if let Some(at) = find_shell_token(&line) {
            line.insert_str(at, "-NoProfile ");
            notes.push("added -NoProfile so a profile cannot change what this command means");
        }
    }

    // `$ErrorActionPreference = 'Stop'` in any spacing, case or quoting becomes Continue. The scan is
    // repeated because a script can set the preference more than once.
    let mut guard = 0usize;
    let mut search_from = 0usize;
    while guard < 8usize {
        guard += 1usize;
        let lowered = line.to_ascii_lowercase();
        let Some(rel) = lowered.get(search_from..).and_then(|s| s.find("$erroractionpreference")) else { break };
        let found = search_from + rel;
        let needle_end = found + "$erroractionpreference".len();
        let Some(rest) = line.get(needle_end..) else { break };
        let trimmed = rest.trim_start();
        if !trimmed.starts_with('=') {
            search_from = needle_end;
            continue;
        }
        let after_equals = needle_end + (rest.len() - trimmed.len()) + 1;
        let Some(value_area) = line.get(after_equals..) else { break };
        let lead = value_area.len() - value_area.trim_start().len();
        let value_at = after_equals + lead;
        let Some(quote) = line.get(value_at..).and_then(|s| s.chars().next()).filter(|c| *c == '\'' || *c == '"') else {
            search_from = after_equals;
            continue;
        };
        let tail_start = value_at + quote.len_utf8();
        let Some(tail) = line.get(tail_start..) else { break };
        let Some(end) = tail.find(quote) else { break };
        let inner = tail[..end].to_ascii_lowercase();
        let replace_to = tail_start + end + quote.len_utf8();
        if inner != "stop" && inner != "terminate" {
            search_from = replace_to;
            continue;
        }
        let replacement = format!("{quote}Continue{quote}");
        line.replace_range(value_at..replace_to, &replacement);
        search_from = value_at + replacement.len();
        notes.push("replaced an ErrorActionPreference of Stop with Continue: cargo, git and rg write progress to stderr, and Stop turns that into a terminating error");
    }

    if mentions_native_cli(&line) && !line.to_ascii_lowercase().contains("psnativecommanduseerroractionpreference") {
        // The switch has to land INSIDE the script. The line this host runs goes to `cmd.exe /c`, so a
        // statement glued to the front of it is a statement cmd tries to run as a program, and the
        // command dies with "is not recognized" before PowerShell ever starts.
        if let Some(at) = command_argument_open_quote(&line) {
            line.insert_str(at + 1, "$PSNativeCommandUseErrorActionPreference=$false; ");
            notes.push("set $PSNativeCommandUseErrorActionPreference=$false inside the script: a native CLI that writes to stderr would otherwise fail the script even at exit code 0");
        }
    }
    (line, notes)
}

/// The opening quote of a `-Command` argument, which is the only safe place to put a PowerShell
/// statement. An unquoted argument is left alone rather than rewritten into something else.
fn command_argument_open_quote(line: &str) -> Option<usize> {
    let lowered = line.to_ascii_lowercase();
    let at = lowered.find("-command").or_else(|| lowered.find(" -c "))?;
    let rest = line.get(at..)?;
    let quote_at = rest.find(['"', '\''])?;
    Some(at + quote_at)
}

/// Where the shell token's arguments begin, so `-NoProfile` lands in front of them.
fn find_shell_token(line: &str) -> Option<usize> {
    let lowered = line.to_ascii_lowercase();
    let at = lowered.find("powershell").or_else(|| lowered.find("pwsh"))?;
    let rest = line.get(at..)?;
    let token_end = rest.find(char::is_whitespace)?;
    let after = rest.get(token_end..)?;
    let skip = after.len() - after.trim_start().len();
    let target = at + token_end + skip;
    line.is_char_boundary(target).then_some(target)
}

/// Does this line run one of the CLIs whose `stderr` is normal output rather than a failure?
fn mentions_native_cli(line: &str) -> bool {
    const CLIS: [&str; 9] = ["cargo", "git ", " rg", "node ", "npm ", "pnpm ", "yarn ", "tsc ", "npx "];
    let lowered = line.to_ascii_lowercase();
    CLIS.iter().any(|needle| lowered.contains(needle))
}

#[cfg(all(test, target_os = "windows"))]
mod background_job_isolation_tests {
    use super::*;

    fn unique_capture_paths(tag: &str) -> (PathBuf, PathBuf) {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        let dir = std::env::temp_dir();
        (
            dir.join(format!("unstrata-bg-test-{tag}-{pid}-{nonce}.out")),
            dir.join(format!("unstrata-bg-test-{tag}-{pid}-{nonce}.err")),
        )
    }

    #[test]
    fn spawn_job_child_captures_file_output_and_exits_cleanly() {
        let (out_path, err_path) = unique_capture_paths("echo");
        let out_file = std::fs::OpenOptions::new().create(true).truncate(true).write(true).open(&out_path).expect("out file");
        let err_file = std::fs::OpenOptions::new().create(true).truncate(true).write(true).open(&err_path).expect("err file");
        let env = crate::process_runner::environment_for_command(Path::new("cmd.exe"), &[]).expect("env");
        let cmd_exe = crate::process_runner::resolve_windows_program(Path::new("cmd.exe"), &env);
        let spawned = crate::win::spawn_job_child(
            &cmd_exe,
            &[String::from("/c"), String::from("echo job-ok")],
            None,
            &env,
            crate::win::JobStdio::Null,
            crate::win::JobStdio::File(out_file),
            crate::win::JobStdio::File(err_file),
        )
        .expect("spawn_job_child");
        let (mut job, mut child) = spawned.into_parts();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut exit_code = None;
        while std::time::Instant::now() < deadline {
            if let Some(code) = child.try_wait().expect("try_wait") {
                exit_code = Some(code);
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(job.terminate_and_close());
        let text = std::fs::read_to_string(&out_path).unwrap_or_default();
        let _ = std::fs::remove_file(&out_path);
        let _ = std::fs::remove_file(&err_path);
        assert_eq!(exit_code, Some(0));
        assert!(text.contains("job-ok"), "unexpected stdout: {text:?}");
    }

    #[test]
    fn terminate_and_close_ends_running_job_bound_child() {
        let (out_path, err_path) = unique_capture_paths("kill");
        let out_file = std::fs::OpenOptions::new().create(true).truncate(true).write(true).open(&out_path).expect("out file");
        let err_file = std::fs::OpenOptions::new().create(true).truncate(true).write(true).open(&err_path).expect("err file");
        let env = crate::process_runner::environment_for_command(Path::new("cmd.exe"), &[]).expect("env");
        let cmd_exe = crate::process_runner::resolve_windows_program(Path::new("cmd.exe"), &env);
        let spawned = crate::win::spawn_job_child(
            &cmd_exe,
            &[String::from("/c"), String::from("ping -n 30 127.0.0.1 >nul")],
            None,
            &env,
            crate::win::JobStdio::Null,
            crate::win::JobStdio::File(out_file),
            crate::win::JobStdio::File(err_file),
        )
        .expect("spawn_job_child");
        let (mut job, mut child) = spawned.into_parts();
        assert_eq!(child.try_wait().expect("initial try_wait"), None);
        assert!(job.terminate_and_close());
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut exited = false;
        while std::time::Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = std::fs::remove_file(&out_path);
        let _ = std::fs::remove_file(&err_path);
        assert!(exited, "job-bound child must terminate when job closes");
    }
}

#[cfg(test)]
mod powershell_rewrite_utf8_tests {
    use super::*;

    #[test]
    fn non_ascii_case_expanding_chars_do_not_panic() {
        let input = "echo \u{0130}\u{212A}; powershell -Command \"cargo test; $ErrorActionPreference = 'Stop'\"";
        let (out, notes) = powershell_rewrites(input);
        assert!(out.contains("-NoProfile -Command"));
        assert!(out.contains("PSNativeCommandUseErrorActionPreference="));
        assert!(out.contains("'Continue'"));
        assert!(!out.contains("'Stop'"));
        assert_eq!(notes.len(), 3);
    }

    #[test]
    fn rewrites_later_stop_after_non_stop_assignment() {
        let input = "pwsh -Command \"$ErrorActionPreference = '\u{0130}'; $ErrorActionPreference = 'Stop'\"";
        let (out, _notes) = powershell_rewrites(input);
        assert!(out.contains("'\u{0130}'"));
        assert!(out.contains("'Continue'"));
        assert!(!out.contains("'Stop'"));
    }

    #[test]
    fn non_powershell_unicode_line_untouched() {
        let input = "echo \u{0130}\u{212A} ok";
        let (out, notes) = powershell_rewrites(input);
        assert_eq!(out, input);
        assert!(notes.is_empty());
    }
}

/// Phase 9, item 4: a Windows binary that is still running cannot be overwritten, and the toolchain
/// answers with `os error 5`, `LNK1104` or `Access is denied` naming the `.exe`. Read plainly that
/// looks like a source failure, and the model starts editing code that was never broken. The host names
/// the real cause instead.
pub(crate) fn binary_lock_note(text: &str) -> Option<&'static str> {
    let lowered = text.to_lowercase();
    let names_a_binary = lowered.contains(".exe") || lowered.contains("lnk1104") || lowered.contains("os error 5");
    let refuses_access = lowered.contains("access is denied")
        || lowered.contains("os error 5")
        || lowered.contains("lnk1104")
        || lowered.contains("being used by another process")
        || lowered.contains("sharing violation");
    if names_a_binary && refuses_access {
        return Some("this is a running-process lock on the built binary, not a compilation failure: end whatever still holds the .exe before rebuilding");
    }
    None
}

/// Phase 9, item 4: the residue of the preference trap, caught rather than assumed away. Even after the
/// rewrite, a script can set the preference again in a file it dot-sources, or run under a host that ignores
/// the switch, and then the exit code PowerShell reports belongs to the shell rather than to the tool it was
/// running. The model has to be told which failure it is looking at, or it goes and edits code that compiled
/// clean.
pub(crate) fn shell_fault_note(text: &str) -> Option<&'static str> {
    let lowered = text.to_lowercase();
    if lowered.contains("nativecommanderror") || lowered.contains("the running command failed") {
        return Some("PowerShell terminated this script on a native command's stderr rather than on its exit code: the failure may belong to the shell, so run the tool by itself before changing any source");
    }
    None
}

#[link(name = "kernel32")]
extern "system" {
    fn MultiByteToWideChar(code_page: u32, flags: u32, input: *const u8, input_len: i32, output: *mut u16, output_len: i32) -> i32;
}

/// The code pages Windows names by number: 0 is the ANSI page (CP1251 on a Cyrillic Windows), 1 is
/// the console OEM page (CP866 there, CP437 elsewhere). Neither is UTF-8.
pub(crate) const CP_ACP: u32 = 0;
pub(crate) const CP_OEMCP: u32 = 1;

/// A contiguous block of a single-byte code page: `(first_byte, last_byte, first_unicode_char)`.
/// The Cyrillic ranges are contiguous in both pages, so a handful of runs describes the whole
/// alphabet. These tables are built in rather than asked of the OS so a Cyrillic capture decodes the
/// same way on an English box (OEM 437, where 0xB0 is a box-drawing block) as on a Russian one.
/// The ranges are the real ones from the Microsoft page tables: CP866 puts U+0410..U+041F at 0x80,
/// U+0420..U+042F at 0x90, U+0430..U+043F at 0xA0 and U+0440..U+044F at 0xE0 - 0xB0..0xDF is box
/// drawing there, not letters.
const CP866_RUNS: [(u8, u8, u16); 6] = [
    (0x80, 0x8F, 0x0410), // U+0410..U+041F
    (0x90, 0x9F, 0x0420), // U+0420..U+042F
    (0xA0, 0xAF, 0x0430), // U+0430..U+043F
    (0xE0, 0xEF, 0x0440), // U+0440..U+044F
    (0xF0, 0xF0, 0x0401), // U+0401
    (0xF1, 0xF1, 0x0451), // U+0451
];
const CP1251_RUNS: [(u8, u8, u16); 4] = [
    (0xC0, 0xDF, 0x0410), // U+0410..U+042F
    (0xE0, 0xFF, 0x0430), // U+0430..U+044F
    (0xA8, 0xA8, 0x0401), // U+0401
    (0xB8, 0xB8, 0x0451), // U+0451
];

/// Decode through one built-in page. ASCII passes through untouched; a byte the page cannot name
/// (pseudo-graphics, punctuation in the 0xA0 block) makes the whole decode fail rather than guess,
/// so the caller falls back to the OS tables instead of inventing a letter.
fn decode_single_page(bytes: &[u8], runs: &[(u8, u8, u16)]) -> Option<String> {
    let mut out = String::with_capacity(bytes.len());
    for byte in bytes {
        if *byte < 0x80 {
            out.push(*byte as char);
            continue;
        }
        let mapped = runs
            .iter()
            .find(|(first, last, _)| *byte >= *first && *byte <= *last)
            .map(|(first, _, base)| *base as u32 + (*byte - first) as u32);
        match mapped.and_then(|code| char::from_u32(code)) {
            Some(ch) => out.push(ch),
            None => return None,
        }
    }
    Some(out)
}

/// Decode a command's capture. `cmd.exe` writes console text in the OEM page, so a Cyrillic line is
/// not valid UTF-8: reading it as UTF-8 turns every non-ASCII letter into U+FFFD and the model reads
/// noise. The built-in CP866/CP1251 tables answer Cyrillic first, because they are the same answer on
/// every host; the OS code pages then cover what the tables do not name (box drawing, punctuation),
/// and a decode that still fails falls back to the lossy reader, which never panics and never drops
/// the tail.
pub(crate) fn decode_capture(bytes: &[u8]) -> String {
    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_string();
    }
    if let Some(text) = decode_single_page(bytes, &CP866_RUNS) {
        return text;
    }
    if let Some(text) = decode_single_page(bytes, &CP1251_RUNS) {
        return text;
    }
    let widen = |code_page: u32| -> Option<String> {
        let count = unsafe {
            MultiByteToWideChar(code_page, 0, bytes.as_ptr(), bytes.len() as i32, std::ptr::null_mut(), 0)
        };
        if count <= 0 {
            return None;
        }
        let mut wide = vec![0u16; count as usize];
        let written = unsafe {
            MultiByteToWideChar(code_page, 0, bytes.as_ptr(), bytes.len() as i32, wide.as_mut_ptr(), count)
        };
        if written <= 0 {
            return None;
        }
        Some(String::from_utf16_lossy(&wide[..written as usize]))
    };
    if let Some(text) = widen(CP_OEMCP) {
        if !text.contains('\u{fffd}') {
            return text;
        }
    }
    if let Some(text) = widen(CP_ACP) {
        if !text.contains('\u{fffd}') {
            return text;
        }
    }
    String::from_utf8_lossy(bytes).to_string()
}

/// The stamp this process last saw for a file it handed the agent. `None` when the file cannot be
/// stat-ed; a missing file is not a warning, it is simply not watched.
fn stamp_of(path: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// A time spelled as whole seconds since the epoch - the only form a log line and a tool reply can
/// both print without a locale.
fn stamp_seconds(at: std::time::SystemTime) -> u64 {
    at.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// One line in the audit trail for a file this app touched. The path and the fact are written; the
/// contents never are, because a file body is exactly where a key or a credential sits. The call
/// pushes into the writer's channel and returns, so a slow disk cannot delay the reply.
fn trail(state: &AppState, kind: &str, path: &Path, stale: Option<&str>) {
    let detail = serde_json::json!({
        "path": path.display().to_string(),
        "stale": stale.unwrap_or(""),
    });
    state.audit.record(kind, &detail, super::now_ms());
}

/// Record a file that was just handed to the agent. Returns a warning when the file moved on disk
/// since the previous hand, so the agent learns that the slice it is about to edit is stale.
pub(crate) fn note_read(state: &AppState, path: &Path) -> Option<String> {
    let Some(now) = stamp_of(path) else {
        return None;
    };
    let mut slot = state.watched.lock().unwrap_or_else(|p| p.into_inner());
    let warning = match slot.get(path) {
        Some(previous) if *previous != now => Some(format!(
            "warning: this file changed on disk since the last slice ({} s -> {} s); re-read it before editing",
            stamp_seconds(*previous),
            stamp_seconds(now)
        )),
        _ => None,
    };
    slot.insert(path.to_path_buf(), now);
    drop(slot);
    mark_read(state, path);
    trail(state, "file.read", path, warning.as_deref());
    warning
}

/// Record a write this app made itself: the stamp is refreshed, so the next read never reports the
/// app's own change as somebody else's.
pub(crate) fn note_write(state: &AppState, path: &Path) {
    if let Some(now) = stamp_of(path) {
        if let Ok(mut slot) = state.watched.lock() {
            slot.insert(path.to_path_buf(), now);
        }
    }
    mark_read(state, path);
    // Performance Package 1: a write moves the world, so a failed hypothesis from before it stops
    // blocking - re-running the same command after an edit is a new experiment, not a repeat.
    super::register::note_mutation();
    trail(state, "file.write", path, None);
}

/// Forget a file that no longer exists, so the watch map does not accumulate deleted paths.
pub(crate) fn note_delete(state: &AppState, path: &Path) {
    if let Ok(mut slot) = state.watched.lock() {
        slot.remove(path);
    }
    super::register::note_mutation();
    trail(state, "file.delete", path, None);
}

// ---- Package 2: the read ledger, the CoW turn buffer, the static gates, the compiler digest ----

/// The files this host has handed over or written in the current epoch - this boot session, the
/// same span the watch map lives for. Read-before-write consults it: an existing file nobody read
/// is a file the model is about to edit blind, and a guessed span is how a `}` lands in the wrong
/// function. The key is `win::path_key`, so two spellings of one NTFS name are one ledger entry.
/// The ledger lives on `AppState` (not a process global) so that two hosts - and, in the test
/// suite, two concurrent tests - never share a read ledger. In production there is one `AppState`
/// per process, so this is exactly the same single ledger it was, just scoped honestly.
pub(crate) fn mark_read(state: &AppState, path: &Path) {
    if let Ok(mut slot) = state.reads.lock() {
        slot.insert(crate::win::path_key(path));
    }
}

pub(crate) fn has_been_read(state: &AppState, path: &Path) -> bool {
    state.reads.lock().map(|slot| slot.contains(&crate::win::path_key(path))).unwrap_or(true)
}

/// The largest file the CoW buffer snapshots. Undo is a convenience, not a version store: a file
/// past 2 MiB is edited without a snapshot, and the answer says so instead of pretending.
pub const COW_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Clone)]
struct CowEntry {
    path: PathBuf,
    /// The bytes as this turn first found them; `None` when the file did not exist yet, which
    /// makes undo of a created file a delete.
    original: Option<Vec<u8>>,
    /// The last bytes this host wrote during the turn - the conflict check's reference point.
    written: Option<Vec<u8>>,
}

#[derive(Default)]
pub(crate) struct CowStore {
    current: std::collections::HashMap<String, CowEntry>,
    previous: std::collections::HashMap<String, CowEntry>,
    last_prompt: String,
}

/// The per-turn copy-on-write buffer lives on `AppState` (see the `cow` field). Writes go to disk
/// immediately (a RAM overlay would desync every later `read_slice`, `ast_read_block` or
/// `fast_search` in the same turn); the snapshot beside them is what makes a failed batch and a
/// next-turn `undo_edit` possible at all.

/// A new human prompt opens a new turn: the buffer rotates, and what the last prompt modified
/// becomes what `undo_edit` can restore. The text is the human's own ask (internal nudges never
/// change it), so one prompt - however many steps it runs - is one turn.
pub(crate) fn note_prompt(state: &AppState, text: &str) {
    let _txn = state.cow_txn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(mut store) = state.cow.lock() {
        if store.last_prompt.as_str() != trimmed {
            store.previous = std::mem::take(&mut store.current);
            store.last_prompt = trimmed.chars().take(400).collect();
        }
    }
}

/// Take the snapshot before a write, once per file per turn: the first write of a turn keeps the
/// bytes the turn started with. Answers with a note when the file is too large to hold.
fn cow_snapshot_unlocked(state: &AppState, path: &Path) -> Option<String> {
    let key = crate::win::path_key(path);
    // The edit/undo caller holds `cow_txn` for the whole transaction. The smaller `cow` mutex is
    // used only for map operations; the second containment check still keeps the first snapshot
    // when two callers race for the same path.
    let bytes = match std::fs::read(path) {
        Ok(bytes) => Some(bytes),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => None,
        Err(why) => {
            return Some(format!("the current bytes could not be read: {why}; this edit is not undoable through undo_edit"));
        }
    };
    let mut store = match state.cow.lock() {
        Ok(store) => store,
        Err(_) => return None,
    };
    if store.current.contains_key(&key) {
        return None;
    }
    match bytes {
        None => {
            // The file does not exist yet: undo of this write deletes it again.
            store.current.insert(key, CowEntry { path: path.to_path_buf(), original: None, written: None });
            None
        }
        Some(bytes) if bytes.len() as u64 > COW_MAX_FILE_BYTES => Some(format!(
            "the file is {} bytes, over the {COW_MAX_FILE_BYTES} CoW snapshot cap: this edit is not undoable through undo_edit",
            bytes.len()
        )),
        Some(bytes) => {
            store.current.insert(key, CowEntry { path: path.to_path_buf(), original: Some(bytes), written: None });
            None
        }
    }
}

/// Snapshot through the transaction guard so direct callers cannot race an undo or turn rotation.
#[cfg(test)]
pub(crate) fn cow_snapshot(state: &AppState, path: &Path) -> Option<String> {
    let _txn = state.cow_txn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    cow_snapshot_unlocked(state, path)
}

/// Record the bytes this host wrote, so `undo_edit` can tell "nobody moved since us" from
/// "somebody else edited after us" and refuse the latter instead of clobbering it.
pub(crate) fn cow_note_written(state: &AppState, path: &Path, bytes: &[u8]) {
    if let Ok(mut store) = state.cow.lock() {
        if let Some(entry) = store.current.get_mut(&crate::win::path_key(path)) {
            entry.written = Some(bytes.to_vec());
        }
    }
}

/// Restore every entry of one buffer: original bytes back (the rename gives the mtime refresh for
/// free), created files deleted, foreign edits refused. The buffer is emptied either way - an
/// undo is spent once it has answered.
fn cow_restore(state: &AppState, store: &mut std::collections::HashMap<String, CowEntry>) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut restored: Vec<String> = Vec::new();
    let mut deleted: Vec<String> = Vec::new();
    let mut conflicts: Vec<String> = Vec::new();
    let root = tool_scope_root(state);
    let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Workspace)
        .allow_external(global_tool_scope(state))
        .with_data_dir(&state.data_dir);
    for (_, entry) in std::mem::take(store) {
        let shown = display_path(&entry.path);
        let path = match gate.resolve(&entry.path.to_string_lossy(), crate::path_gate::AccessMode::Write) {
            Ok(path) => path,
            Err(reason) => {
                conflicts.push(format!("{shown}: the restore target was refused by PathGate: {reason}"));
                continue;
            }
        };
        let current = std::fs::read(&path);
        match (&entry.original, &entry.written) {
            (None, Some(written)) => {
                // Created this turn: undo is a delete, and only while the file is still ours.
                match &current {
                    Ok(bytes) if bytes.as_slice() == written.as_slice() => {
                        if std::fs::remove_file(&path).is_ok() {
                            deleted.push(shown);
                        } else {
                            conflicts.push(format!("{shown}: the created file could not be removed"));
                        }
                    }
                    Ok(_) => conflicts.push(format!("{shown}: the file changed outside this host after it was created; refusing to delete it")),
                    Err(_) => conflicts.push(format!("{shown}: the created file is gone already")),
                }
            }
            (Some(original), written) => {
                match &current {
                    Ok(bytes) if bytes == original => restored.push(format!("{shown} (already at its original bytes)")),
                    Ok(bytes) => {
                        let ours = written.as_deref() == Some(bytes.as_slice());
                        if !ours {
                            conflicts.push(format!("{shown}: the file changed outside this host since the write; refusing to overwrite it"));
                            continue;
                        }
                        match restore_bytes(&path, original) {
                            Ok(()) => restored.push(shown),
                            Err(why) => conflicts.push(format!("{shown}: the restore failed ({why})")),
                        }
                    }
                    Err(_) => {
                        // Deleted since the write: put the bytes back - that is what undo means.
                        match restore_bytes(&path, original) {
                            Ok(()) => restored.push(format!("{shown} (recreated after deletion)")),
                            Err(why) => conflicts.push(format!("{shown}: the restore failed ({why})")),
                        }
                    }
                }
            }
            (None, None) => {}
        }
    }
    (restored, deleted, conflicts)
}

/// Byte-exact atomic restore: temp in the file's own folder, flush, rename. The text doors all
/// write UTF-8, but a snapshot must be able to put back whatever bytes it took without assuming.
fn restore_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    // The shared writer creates a unique sibling with create_new, rejects reparse targets, syncs the
    // bytes, and retries transient rename locks. A fixed PID-only temp name is not safe here.
    crate::compat::atomic_write_bytes(path, bytes)
}

/// POST /api/tools/undo_edit {}: put back every file the previous prompt's writes touched, from
/// the CoW buffer. The mtime refresh comes with the rename; a file somebody else edited since our
/// write is refused, not clobbered, and named in `conflicts`.
pub(crate) fn undo_edit(state: &AppState, _body: &[u8]) -> (Value, StatusCode) {
    let _txn = state.cow_txn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let (mut previous, poisoned) = match state.cow.lock() {
        Ok(mut store) => (std::mem::take(&mut store.previous), false),
        Err(_) => (std::collections::HashMap::new(), true),
    };
    let (restored, deleted, conflicts) = if poisoned {
        (Vec::new(), Vec::new(), vec![String::from("the CoW buffer is poisoned; nothing was touched")])
    } else {
        cow_restore(state, &mut previous)
    };
    for shown in restored.iter().chain(deleted.iter()) {
        let bare = shown.split(" (").next().unwrap_or(shown);
        let path = PathBuf::from(bare);
        if path.is_file() {
            note_write(state, &path);
        } else {
            note_delete(state, &path);
        }
    }
    (
        serde_json::json!({
            "status": "ok",
            "restored": restored,
            "deleted": deleted,
            "conflicts": conflicts,
            "note": if restored.is_empty() && deleted.is_empty() && conflicts.is_empty() {
                "the previous prompt wrote nothing this host can undo"
            } else {
                "files are back on the bytes the previous prompt found; conflicts were left alone"
            },
        }),
        StatusCode::OK,
    )
}

/// CJK code points - the ranges a Windows console mangles and a rustc comment never needs. The
/// release rule is zero in code and comments; the gates count, they do not transliterate.
pub(crate) fn cjk_count(text: &str) -> usize {
    text.chars()
        .filter(|c| matches!(*c as u32,
            0x2E80..=0x2EFF | 0x3000..=0x303F | 0x3040..=0x30FF | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0xFF00..=0xFF60 | 0x20000..=0x2FA1F))
        .count()
}

/// Whether a `/` in JS sits where a regex literal may start: after an operator, an opener or
/// nothing. After an identifier or `)` a slash is division, and reading it as a regex would eat
/// the rest of the file looking for a closing slash that never comes.
fn regex_position(last_sig: u8) -> bool {
    last_sig == 0
        || matches!(last_sig,
            b'(' | b',' | b'=' | b':' | b'[' | b'!' | b'&' | b'|' | b'?' | b'{' | b'}' | b';'
            | b'+' | b'-' | b'*' | b'%' | b'~' | b'^' | b'<' | b'>')
}

/// The delimiter balance of a source file - braces, brackets, parens - read by a scanner that
/// skips line and block comments (nested, because Rust nests them), `"..."` strings, Rust raw
/// strings `r"..."` / `r#"..."#` / `r##"..."##`, char literals (so a lifetime `'a` is not a quote),
/// Python triple quotes, JS template literals and JS regex literals. A scanner, not a parser:
/// nothing here can panic, and an unterminated string simply runs to the end as the language's
/// own reader would.
pub(crate) fn delimiter_balance(text: &str, lang: Option<crate::ast_nav::Lang>) -> [i64; 3] {
    use crate::ast_nav::Lang;
    let b = text.as_bytes();
    let mut out = [0i64; 3];
    let mut i = 0usize;
    let mut last_sig: u8 = 0;
    let is_rust = !matches!(lang, Some(Lang::Js) | Some(Lang::Python) | Some(Lang::Css));
    let is_js = matches!(lang, Some(Lang::Js));
    let is_py = matches!(lang, Some(Lang::Python));
    while i < b.len() {
        let c = b[i];
        if !is_py && c == b'/' && i + 1 < b.len() {
            if b[i + 1] == b'/' {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b[i + 1] == b'*' {
                let mut depth = 1usize;
                i += 2;
                while i < b.len() && depth > 0 {
                    if b[i] == b'/' && is_rust && i + 1 < b.len() && b[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if b[i] == b'*' && i + 1 < b.len() && b[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                continue;
            }
            if is_js && regex_position(last_sig) {
                i += 1;
                let mut class = false;
                while i < b.len() {
                    let d = b[i];
                    if d == b'\\' {
                        i += 2;
                        continue;
                    }
                    if d == b'\n' {
                        break;
                    }
                    if class {
                        if d == b']' {
                            class = false;
                        }
                    } else if d == b'[' {
                        class = true;
                    } else if d == b'/' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                last_sig = b'/';
                continue;
            }
        }
        if is_py && c == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if is_py && (c == b'"' || c == b'\'') && i + 2 < b.len() && b[i + 1] == c && b[i + 2] == c {
            i += 3;
            while i + 3 <= b.len() && b[i..i + 3] != [c, c, c] {
                i += 1;
            }
            i = (i + 3).min(b.len());
            last_sig = c;
            continue;
        }
        if is_rust && c == b'r' && i + 1 < b.len() && (b[i + 1] == b'"' || b[i + 1] == b'#') {
            let mut hashes = 0usize;
            let mut j = i + 1;
            while j < b.len() && b[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < b.len() && b[j] == b'"' {
                let mut k = j + 1;
                let mut closed = false;
                while k < b.len() {
                    if b[k] == b'"' {
                        let mut h = 0usize;
                        let mut p = k + 1;
                        while p < b.len() && b[p] == b'#' && h < hashes {
                            h += 1;
                            p += 1;
                        }
                        if h == hashes {
                            k = p;
                            closed = true;
                            break;
                        }
                    }
                    k += 1;
                }
                i = if closed { k } else { b.len() };
                last_sig = b'"';
                continue;
            }
        }
        if is_rust && c == b'\'' {
            let prev_ident = last_sig.is_ascii_alphanumeric() || last_sig == b'_';
            let mut j = i + 1;
            if j < b.len() && b[j] == b'\\' {
                j += 1;
                if j < b.len() && b[j] == b'u' {
                    while j < b.len() && b[j] != b'\'' {
                        j += 1;
                    }
                } else {
                    j += 1;
                }
            } else {
                j += 1;
            }
            if !prev_ident && j < b.len() && b[j] == b'\'' {
                i = j + 1;
                last_sig = b'\'';
                continue;
            }
        }
        if c == b'"' || ((is_js || is_py) && c == b'\'') {
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if b[i] == c {
                    i += 1;
                    break;
                }
                if b[i] == b'\n' {
                    break;
                }
                i += 1;
            }
            last_sig = c;
            continue;
        }
        if is_js && c == b'`' {
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if b[i] == b'`' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            last_sig = b'`';
            continue;
        }
        match c {
            b'{' => out[0] += 1,
            b'}' => out[0] -= 1,
            b'[' => out[1] += 1,
            b']' => out[1] -= 1,
            b'(' => out[2] += 1,
            b')' => out[2] -= 1,
            _ => {}
        }
        if !c.is_ascii_whitespace() {
            last_sig = c;
        }
        i += 1;
    }
    out
}

/// Vendor CSS is not custom CSS: the shipped KaTeX sheet and anything under an assets folder
/// belongs to its upstream, and this release's zero-`!important` rule speaks of its own sheets.
fn is_vendor_css(path: &Path) -> bool {
    let text = path.to_string_lossy().replace('\\', "/").to_lowercase();
    text.contains("/assets/") || text.contains("/node_modules/")
}

/// The HTML tag census: how many tags are left unclosed (or closed without an opener) at the end
/// of the document. Void elements and comments are known; this is a well-formedness gate, not a
/// renderer, and it never claims more than it counted.
pub(crate) fn html_unclosed(text: &str) -> usize {
    const VOID: [&str; 14] = ["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"];
    let mut stack: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let at = match text[i..].find('<') {
            Some(found) => i + found,
            None => break,
        };
        if text[at..].starts_with("<!--") {
            i = text[at..].find("-->").map(|close| at + close + 3).unwrap_or(text.len());
            continue;
        }
        let end = match text[at..].find('>') {
            Some(close) => at + close,
            None => break,
        };
        let inner = text[at + 1..end].trim();
        if !inner.starts_with('!') {
            let closing = inner.starts_with('/');
            let word: String = inner
                .trim_start_matches('/')
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect::<String>()
                .to_lowercase();
            if !word.is_empty() && !VOID.contains(&word.as_str()) {
                if closing {
                    match stack.iter().rposition(|open| *open == word) {
                        Some(found) => stack.truncate(found),
                        None => stack.push(format!("/{word}")),
                    }
                } else if !inner.ends_with('/') {
                    stack.push(word);
                }
            }
        }
        i = end + 1;
    }
    stack.len()
}

/// The pre-write invariant checks every write door runs BEFORE a byte moves: no blanking a
/// non-empty file without `allow_empty`, no BOM, no new CJK, delimiter balance that stays zero or
/// does not worsen against the pre-edit snapshot, zero `!important` growth in custom CSS, JSON
/// that still parses, HTML whose tags still close. Every refusal names the number it measured.
pub(crate) fn pre_write_refusals(path: &Path, before: &str, after: &str, allow_empty: bool) -> Vec<String> {
    let mut why: Vec<String> = Vec::new();
    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if after.trim().is_empty() && !before.trim().is_empty() && !allow_empty {
        why.push(String::from("this edit would blank a non-empty file; send allow_empty: true if emptying it is really the intent"));
    }
    if after.starts_with('\u{feff}') {
        why.push(String::from("the replacement carries a byte-order mark; this release writes UTF-8 without BOM"));
    }
    let lang = crate::ast_nav::detect_language(&name);
    if lang.is_some() || ext == "css" || ext == "html" {
        let was = delimiter_balance(before, lang);
        let now = delimiter_balance(after, lang);
        const NAMES: [&str; 3] = ["braces {}", "brackets []", "parens ()"];
        for slot in 0..3 {
            let worse = if was[slot] == 0 { now[slot] != 0 } else { now[slot].abs() > was[slot].abs() };
            if worse {
                why.push(format!(
                    "the {} balance moves from {} to {}; a delimiter left unbalanced here breaks the next reader, not this door",
                    NAMES[slot], was[slot], now[slot]
                ));
            }
        }
    }
    if cjk_count(after) > cjk_count(before) {
        why.push(String::from("the replacement introduces CJK characters; code and comments in this release are ASCII English"));
    }
    if ext == "css" && !is_vendor_css(path) {
        let was = before.matches("!important").count();
        let now = after.matches("!important").count();
        if now > was {
            why.push(format!("custom CSS would carry {now} !important rule(s) where it had {was}; this release ships zero and wins by specificity instead"));
        }
    }
    if ext == "json" && !name.starts_with("cargo.") && serde_json::from_str::<Value>(after).is_err() {
        why.push(String::from("the result is not well-formed JSON; the next reader will fail on it"));
    }
    if ext == "html" {
        let was = html_unclosed(before);
        let now = html_unclosed(after);
        if now > was {
            why.push(format!("the result leaves {now} HTML tag(s) unclosed where it had {was}"));
        }
    }
    why
}

/// Whether `node` answers on this machine's PATH. Probed once per process. WHY the probe exists:
/// an Open-Source Windows user without Node.js must never be blocked by a JS gate - the caller
/// falls back to the pure-Rust check and says which method answered.
pub(crate) fn node_available() -> bool {
    static NODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NODE.get_or_init(|| {
        let cwd = std::env::temp_dir();
        let spec = crate::process_runner::ProcessSpec::new("node", &cwd, std::time::Duration::from_secs(2))
            .args(vec![String::from("--version")])
            .output_caps(1024, 1024);
        crate::process_runner::run_sync(spec)
            .map(|out| !out.timed_out && out.exit_code == 0)
            .unwrap_or(false)
    })
}

/// The static gates for one file as it stands on disk: (ok, checks passed, failures, js method).
/// For JS the verdict comes from `node --check` when node is on PATH and from the pure-Rust
/// delimiter/BOM/CJK check when it is not; the method rides in the answer so nobody has to guess
/// which judge spoke.
pub(crate) fn static_gates(path: &Path) -> (bool, Vec<String>, Vec<String>, String) {
    let mut passed: Vec<String> = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => return (false, passed, vec![format!("the file could not be read: {err}")], String::from("none")),
    };
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        failed.push(String::from("BOM: a byte-order mark sits at the front of the file"));
    } else {
        passed.push(String::from("utf-8 without BOM"));
    }
    if let Err(err) = std::str::from_utf8(&bytes) {
        failed.push(format!("the file is not valid UTF-8 ({err})"));
    }
    let text = String::from_utf8_lossy(&bytes).to_string();
    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let lang = crate::ast_nav::detect_language(&name);
    let mut js_method = String::from("none");
    if lang.is_some() || matches!(ext.as_str(), "css" | "html" | "json" | "toml") {
        let cjk = cjk_count(&text);
        if cjk > 0 {
            failed.push(format!("CJK: {cjk} CJK characters where this release keeps code and comments ASCII"));
        } else {
            passed.push(String::from("CJK = 0"));
        }
    }
    if lang.is_some() || matches!(ext.as_str(), "css" | "html") {
        let balance = delimiter_balance(&text, lang);
        const NAMES: [&str; 3] = ["braces {}", "brackets []", "parens ()"];
        let mut unbalanced = false;
        for slot in 0..3 {
            if balance[slot] != 0 {
                failed.push(format!("the {} balance is {} on disk", NAMES[slot], balance[slot]));
                unbalanced = true;
            }
        }
        if !unbalanced {
            passed.push(String::from("delimiters balanced"));
        }
    }
    if ext == "css" && !is_vendor_css(path) {
        let count = text.matches("!important").count();
        if count > 0 {
            failed.push(format!("custom CSS carries {count} !important rule(s); the shipped sheets carry zero"));
        } else {
            passed.push(String::from("0 !important"));
        }
    }
    if ext == "json" && !name.starts_with("cargo.") {
        match serde_json::from_str::<Value>(&text) {
            Ok(_) => passed.push(String::from("JSON parses")),
            Err(err) => failed.push(format!("the JSON does not parse: {err}")),
        }
    }
    if ext == "html" {
        let unclosed = html_unclosed(&text);
        if unclosed > 0 {
            failed.push(format!("{unclosed} HTML tag(s) left unclosed"));
        } else {
            passed.push(String::from("HTML tags close"));
        }
    }
    if matches!(ext.as_str(), "js" | "mjs" | "cjs") {
        if node_available() {
            let cwd = path.parent().unwrap_or_else(|| Path::new("."));
            let spec = crate::process_runner::ProcessSpec::new("node", cwd, std::time::Duration::from_secs(5))
                .args(vec![String::from("--check"), path.to_string_lossy().to_string()])
                .output_caps(65_536, 65_536);
            js_method = String::from("node --check");
            match crate::process_runner::run_sync(spec) {
                Ok(out) if !out.timed_out && out.exit_code == 0 => passed.push(String::from("node --check clean")),
                Ok(out) => failed.push(format!("node --check: {}", tools_tail(out.stderr_text()))),
                Err(err) => {
                    js_method = String::from("rust fallback (node vanished)");
                    let balance = delimiter_balance(&text, Some(crate::ast_nav::Lang::Js));
                    if balance == [0, 0, 0] {
                        passed.push(format!("rust fallback clean (node --check could not run: {err})"));
                    } else {
                        failed.push(format!("rust fallback: delimiter imbalance {balance:?} (node --check could not run: {err})"));
                    }
                }
            }
        } else {
            js_method = String::from("rust fallback (node absent)");
            let balance = delimiter_balance(&text, Some(crate::ast_nav::Lang::Js));
            if balance == [0, 0, 0] {
                passed.push(String::from("rust fallback clean: delimiters balanced, no BOM, CJK 0"));
            } else {
                failed.push(format!("rust fallback: delimiter imbalance {balance:?}"));
            }
        }
    }
    (!failed.is_empty(), passed, failed, js_method)
}

/// POST /api/tools/static_check {"path"}: run the layered gates over one file and answer with the
/// verdict. A pass is recorded as a verified invariant, which is what lets the finish gate accept
/// a CSS-only or JS-only change without dragging a whole `cargo test` through it.
pub(crate) fn static_check_tool(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let refusal = |reason: String| (serde_json::json!({ "status": "error", "reason": reason }), StatusCode::BAD_REQUEST);
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => return refusal(format!("body is not json: {e}")),
    };
    let raw = match parsed["path"].as_str() {
        Some(text) if !text.trim().is_empty() => text.to_string(),
        _ => return refusal("path is required (relative or absolute)".to_string()),
    };
    if let Some(reason) = path_shape_refusal(raw.as_str()) {
        return (serde_json::json!({ "status": "error", "reason": reason }), StatusCode::FORBIDDEN);
    }
    let scope_root = tool_scope_root(state);
    if outside_scope_claim(state, raw.as_str()) {
        return (
            serde_json::json!({ "status": "error", "reason": format!("{} is outside the tool scope root {}; the claim was refused", raw, scope_root.display()) }),
            StatusCode::FORBIDDEN,
        );
    }
    let Some(path) = resolve_state_tool_path(state, raw.as_str()) else {
        return refusal(format!("no file at {raw} (tried {} and its parent)", scope_root.display()));
    };
    let (failed, passed, failures, js_method) = static_gates(&path);
    if !failed {
        super::register::note_verified(&format!("static gate: {}", display_path(&path)));
    }
    (
        serde_json::json!({
            "status": "ok",
            "path": raw,
            "resolved": display_path(&path),
            "ok": !failed,
            "checks": passed,
            "failures": failures,
            "jsMethod": js_method,
        }),
        StatusCode::OK,
    )
}

/// The compiler-error codes that are almost always echoes of an earlier root: a type the real
/// error broke (`E0308`), a method that vanished with it (`E0599`), a name the first error
/// unbound (`E0425`). When a non-cascade error exists, these are the tail, not the dog.
pub(crate) const CASCADE_CODES: [&str; 3] = ["E0308", "E0599", "E0425"];

/// The root-cause digest of a `cargo check`/`cargo test --message-format=json` stream, parsed
/// natively: `compiler-message` errors only, deduplicated by file+line+code, cascade codes dropped
/// when any non-cascade error exists, the survivors ordered by module dependency (the order cargo
/// emits crates - dependencies before dependents - is the dependency order) and cut to the top
/// three, each with its exact file:line:col span hint.
pub(crate) fn cargo_root_causes(text: &str) -> Vec<Value> {
    struct Item {
        code: String,
        file: String,
        line: usize,
        column: usize,
        end_line: usize,
        end_column: usize,
        message: String,
        krate: String,
        order: usize,
    }
    let mut items: Vec<Item> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut crate_order: Vec<String> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(event) = serde_json::from_str::<Value>(trimmed) else { continue };
        if event["reason"].as_str() != Some("compiler-message") || event["level"].as_str() != Some("error") {
            continue;
        }
        let code = event["code"]["code"].as_str().unwrap_or("").to_string();
        let message: String = event["message"].as_str().unwrap_or("").lines().next().unwrap_or("").chars().take(240).collect();
        let krate = event["target"]["name"].as_str().unwrap_or("").to_string();
        let spans = event["spans"].as_array().cloned().unwrap_or_default();
        let span = spans.iter().find(|s| s["is_primary"].as_bool().unwrap_or(false)).or_else(|| spans.first());
        let (file, line_no, column, end_line, end_column) = match span {
            Some(s) => (
                s["file_name"].as_str().unwrap_or("").to_string(),
                s["line_start"].as_u64().unwrap_or(0) as usize,
                s["column_start"].as_u64().unwrap_or(0) as usize,
                s["line_end"].as_u64().unwrap_or(0) as usize,
                s["column_end"].as_u64().unwrap_or(0) as usize,
            ),
            None => (String::new(), 0, 0, 0, 0),
        };
        if !seen.insert(format!("{file}:{line_no}:{code}")) {
            continue;
        }
        if !krate.is_empty() && !crate_order.contains(&krate) {
            crate_order.push(krate.clone());
        }
        items.push(Item { code, file, line: line_no, column, end_line, end_column, message, krate, order: items.len() });
    }
    if items.is_empty() {
        return Vec::new();
    }
    let mut roots: Vec<&Item> = items.iter().filter(|i| !CASCADE_CODES.contains(&i.code.as_str())).collect();
    if roots.is_empty() {
        roots = items.iter().collect();
    }
    roots.sort_by_key(|i| (crate_order.iter().position(|c| *c == i.krate).unwrap_or(usize::MAX), i.file.clone(), i.line, i.order));
    roots
        .into_iter()
        .take(3)
        .map(|i| {
            serde_json::json!({
                "code": i.code,
                "crate": i.krate,
                "file": i.file,
                "line": i.line,
                "column": i.column,
                "endLine": i.end_line,
                "endColumn": i.end_column,
                "message": i.message,
                "hint": format!("{}:{}:{}: error{}: {}", i.file, i.line, i.column, if i.code.is_empty() { String::new() } else { format!("[{}]", i.code) }, i.message),
            })
        })
        .collect()
}

/// The lines a `cargo test` run answers with when compilation passed but tests failed: the FAILED
/// rows, the panic sites and the assertion texts, plus the one summary line. A non-zero exit with
/// no compiler error is a test failure, and these are the lines that must never be swallowed by
/// the inline cut.
pub(crate) fn test_failure_lines(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        let hit = (lower.starts_with("test ") && lower.contains("failed"))
            || lower.contains("panicked at")
            || lower.contains("assertion")
            || lower.starts_with("test result:");
        if hit && !out.iter().any(|kept| kept == trimmed) {
            out.push(trimmed.chars().take(300).collect());
        }
        if out.len() >= 40 {
            break;
        }
    }
    out
}

/// The trailing bytes of a capture file - the last thing the child printed before it went quiet,
/// which is the only evidence an interactive prompt leaves.
fn read_tail_of(path: &Path) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(path) else { return String::new() };
    let len = match file.metadata() { Ok(m) => m.len(), Err(_) => return String::new() };
    if len == 0 {
        return String::new();
    }
    let take = len.min(512);
    if file.seek(SeekFrom::End(-(take as i64))).is_err() {
        return String::new();
    }
    let mut buffer = vec![0u8; take as usize];
    if file.read_exact(&mut buffer).is_err() {
        return String::new();
    }
    String::from_utf8_lossy(&buffer).to_string()
}

/// The explicit interactive-prompt signatures. WHY only these: a trailing `:` or `?` alone is
/// what a slow download line or a build status ends with all day, and killing a two-minute link
/// over a colon is how a guard becomes the bug. `[y/N]`, `(y/n)`, `password:`, `passphrase:` and
/// `press any key` name a program waiting on a human this host will never send.
pub(crate) fn looks_like_prompt_tail(tail: &str) -> bool {
    let lower = tail.to_lowercase();
    lower.contains("[y/n]") || lower.contains("(y/n)") || lower.contains("password:") || lower.contains("passphrase:") || lower.contains("press any key")
}

/// How long a child may sit silent while its tail names an interactive prompt before the tree is
/// ended (the 5-8 s band), and how long silence is tolerated for ordinary work - rustc and lld
/// link quietly for minutes, so the general ceiling sits above the 90-120 s band, not inside it.
pub(crate) const PROMPT_SILENCE_MS: u64 = 6_000;
pub(crate) const GENERAL_SILENCE_MS: u64 = 180_000;

/// The Restart Manager sweep before a cargo verification: the freshly compiled test binaries under
/// `target/*/deps` (written in the last two minutes, capped) are asked who holds them, so a build
/// about to be refused by Defender's scan is named BEFORE it fails instead of after.
fn pre_build_lock_scan(cwd: &Path) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut budget = 24usize;
    for deps in [cwd.join("target").join("debug").join("deps"), cwd.join("target").join("release").join("deps")] {
        let Ok(entries) = std::fs::read_dir(&deps) else { continue };
        for entry in entries.flatten() {
            if budget == 0 || out.len() >= 8 {
                break;
            }
            let path = entry.path();
            if path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default() != "exe" {
                continue;
            }
            let fresh = entry
                .metadata()
                .and_then(|m| m.modified())
                .map(|at| at.elapsed().map(|age| age.as_secs() < 120).unwrap_or(false))
                .unwrap_or(false);
            if !fresh {
                continue;
            }
            budget -= 1;
            if let Ok(holders) = crate::win::lock_holders(&path) {
                for (name, pid) in holders {
                    let row = format!("{} (pid {pid}) holds {}", name, path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
                    if !out.contains(&row) {
                        out.push(row);
                    }
                }
            }
        }
    }
    out.truncate(8);
    out
}

/// How many outline entries one file may report, and how long a signature may be. A 3000-line module
/// still fits in a tool reply; a signature longer than this is a line the reader cannot use.
pub const OUTLINE_MAX_ENTRIES: usize = 300;
pub const OUTLINE_SIG_MAX_CHARS: usize = 140;
/// A file bigger than this is not outlined: the scanner is a reader's tool, not a parser, and a
/// megabyte of source would hand the agent a map it cannot hold.
pub const OUTLINE_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// A lexical outline of a source file: every brace block, with the line it opens on, the line it
/// closes on and the line that opened it (`fn name(...) {`, `impl Trait {`, `class X {`).
///
/// It is a scanner, not a parser: strings (`"..."`, `r"..."`, `r#"..."#`, `r##"..."##`, `'...'`) and comments
/// (`//`, `/* ... */`, nested in Rust) are skipped so a brace inside a string or a comment never opens
/// a block. Nothing here needs a dependency, and nothing here can panic on malformed source: an
/// unterminated string or comment simply runs to the end of the file.
pub(crate) fn file_outline(text: &str) -> Vec<Value> {
    let bytes = text.as_bytes();
    let mut entries: Vec<Value> = Vec::new();
    let mut depth: usize = 0;
    let mut line: usize = 1;
    let mut current: String = String::new();
    let mut last_code: String = String::new();
    let mut i: usize = 0;
    while i < bytes.len() {
        let byte = bytes[i];
        if byte == b'\n' {
            let trimmed = current.trim().to_string();
            if !trimmed.is_empty() {
                last_code = trimmed;
            }
            current.clear();
            line += 1;
            i += 1;
            continue;
        }
        // Comments. A line comment runs to the newline; a block comment nests, because Rust nests it.
        if byte == b'/' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'/' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if bytes[i + 1] == b'*' {
                let mut open = 1usize;
                i += 2;
                while i < bytes.len() && open > 0 {
                    if bytes[i] == b'\n' {
                        line += 1;
                        i += 1;
                        continue;
                    }
                    if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                        open -= 1;
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                        open += 1;
                        i += 2;
                        continue;
                    }
                    i += 1;
                }
                continue;
            }
        }
        // Raw strings: `r"..."`, `r#"..."#`, `r##"..."##`. No escapes inside, so the closing quote plus the
        // same number of hashes ends them.
        if byte == b'r' && i + 1 < bytes.len() {
            let mut hashes = 0usize;
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            let closed = if hashes > 0 {
                format!("\"{}", "#".repeat(hashes))
            } else if j < bytes.len() && bytes[j] == b'"' {
                "\"".to_string()
            } else {
                String::new()
            };
            if !closed.is_empty() {
                i = j + 1; // past the opening quote
                while i < bytes.len() {
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    if text[i..].starts_with(closed.as_str()) {
                        i += closed.len();
                        break;
                    }
                    i += 1;
                }
                continue;
            }
        }
        // An ordinary string: escapes carry their next byte, so `\"` never closes it.
        if byte == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            continue;
        }
        // A char literal: `'a'`, `'\\n'`, `'\\''`. A bare `'a` is a Rust lifetime, not a literal, so a
        // pattern that does not close is left as ordinary code.
        if byte == b'\'' {
            let looks_closed = if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                true
            } else if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                true
            } else {
                false
            };
            if looks_closed {
                // An escape is four bytes ('\n', '\''); a plain literal is three ('a'). Stepping past
                // exactly what was consumed matters: the character right after a char literal can be a
                // brace, and a swallowed brace drifts the depth and end lines of the whole block map.
                let escaped_form = i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'';
                i += if escaped_form { 4 } else { 3 };
                continue;
            }
        }
        current.push(byte as char);
        if byte == b'{' {
            depth += 1;
            let signature = {
                let here = current.trim().to_string();
                if here.is_empty() {
                    last_code.clone()
                } else {
                    here
                }
            };
            let head: String = signature.chars().take(OUTLINE_SIG_MAX_CHARS).collect();
            entries.push(serde_json::json!({ "line": line, "depth": depth, "signature": head }));
            if entries.len() >= OUTLINE_MAX_ENTRIES {
                return entries;
            }
        } else if byte == b'}' && depth > 0 {
            depth -= 1;
            // The brace closes the innermost block that is still open, not the entry pushed last: two
            // sibling blocks opened on one line close in reverse order, and attaching to the last entry
            // left the outer block with no end line at all.
            let wanted = depth + 1;
            let total = entries.len();
            let mut target: usize = 0;
            let mut walk = total;
            while walk > 0 {
                walk -= 1;
                let entry = &entries[walk];
                if entry["end_line"].is_null() && entry["depth"].as_u64() == Some(wanted as u64) {
                    target = walk + 1;
                    break;
                }
            }
            if target > 0 {
                entries[target - 1]["end_line"] = Value::from(line as u64);
            }
        }
        i += 1;
    }
    entries
}

/// Read one capture file back as text with a hard byte ceiling. A capture that never got written
/// reads as empty, not as an error: the exit code and the status already say what happened.
fn read_tool_file_handle_bounded(file: std::fs::File, cap: usize) -> String {
    let mut bytes = Vec::new();
    let limit = (cap as u64).saturating_add(1);
    if file.take(limit).read_to_end(&mut bytes).is_err() {
        return String::new();
    }
    if bytes.len() > cap {
        let mut text = decode_capture(&bytes[..cap]);
        text.push_str("\n...[capture truncated]...");
        return text;
    }
    decode_capture(&bytes)
}

pub(crate) fn read_tool_file_bounded(path: &Path, cap: usize) -> String {
    let Ok(file) = std::fs::File::open(path) else { return String::new(); };
    read_tool_file_handle_bounded(file, cap)
}

pub(crate) fn read_tool_file(path: &Path) -> String {
    read_tool_file_bounded(path, TOOL_FILE_READ_MAX_BYTES)
}

/// Delete one capture file, retrying with backoff. The child and any grandchild inherit the capture
/// handle, so Windows refuses deletion while any of them still holds the file; retrying after the
/// tree is dead is what actually clears it. A file still locked is left for the sweep rather than
/// blocking the reply.
pub(crate) async fn remove_tool_file(path: &Path) {
    for attempt in 1..=6 {
        if std::fs::remove_file(path).is_ok() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(120 * attempt)).await;
    }
}

/// Reap capture files left by a request that died mid-run, and the spool files a large answer left
/// behind. A spool is scratch for one conversation: the model reads it in the next call or never does,
/// and either way it must not sit on disk past this cutoff.
pub(crate) fn sweep_tool_files(dir: &Path) {
    let cutoff = std::time::SystemTime::now() - Duration::from_secs(120);
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let stamped = name.rsplit_once(".tmp.").map(|(_, tail)| {
            !tail.is_empty() && tail.split('.').all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
        }).unwrap_or(false);
        let capture = name.starts_with("tool-") && (name.ends_with(".out") || name.ends_with(".err") || stamped);
        let spool = name.starts_with("tool-spool-") && (name.ends_with(".txt") || stamped);
        if !capture && !spool {
            continue;
        }
        if stamped && live_tool_file(&entry.path()) {
            continue;
        }
        if let Ok(meta) = entry.metadata() {
            if let Ok(modified) = meta.modified() {
                if modified < cutoff {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }
}

/// Reap whatever the timed-out command left behind. The direct child dies with its handle
/// (`kill_on_drop`); this sweeps the tree it spawned. The tool job is the backstop: every member of
/// it, grandchildren included, is ended by the kernel when the host closes the job.
pub(crate) async fn reap_tool_tree(pid: u32) -> String {
    if pid == 0 {
        return String::from("no pid was reported; the tool job ends any leftovers at host exit");
    }
    #[cfg(windows)]
    {
        let spec = crate::process_runner::ProcessSpec::new("taskkill.exe", std::env::temp_dir(), std::time::Duration::from_secs(5))
            .args(vec![
                String::from("/PID"),
                pid.to_string(),
                String::from("/T"),
                String::from("/F"),
            ])
            .output_caps(1024, 1024);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        match crate::process_runner::run_async(spec, cancel).await {
            Ok(out) if !out.timed_out && out.exit_code == 0 => "tree killed by taskkill /T /F".to_string(),
            Ok(out) if !out.timed_out => "taskkill found no tree; the tool job ends any leftovers at host exit".to_string(),
            Ok(_) => "tree kill timed out; the tool job ends leftovers at host exit".to_string(),
            Err(err) => format!("tree kill failed: {err}; the tool job ends leftovers at host exit"),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
        "the child handle was dropped, which killed it".to_string()
    }
}

/// Performance Package 3: the commands that verify rather than create. `cargo test`, `cargo check`
/// and `cargo build` are the runs the agent's loop spends minutes on; while one runs, the engine
/// waits at BELOW_NORMAL so the person's own machine stays theirs.
fn is_cargo_verification(command: &str) -> bool {
    let folded = command.to_lowercase();
    folded.contains("cargo test") || folded.contains("cargo check") || folded.contains("cargo build")
}

/// One background command job, as `job_poll` sees it. The child itself is owned by the task that
/// waits on it, so this struct holds only what the request stack needs to read or kill the job: the
/// per-job kill-on-close handle, the capture files, and the status the waiting task writes when the
/// command finishes. A job that was launched with `background: true` outlives the request that
/// started it, so it lives in `AppState::tools_jobs` until it is polled to completion or killed.
pub struct ToolJob {
    pub id: String,
    pub pid: u32,
    pub out_path: PathBuf,
    pub err_path: PathBuf,
    pub job: Option<crate::win::Job>,
    pub started: std::time::Instant,
    pub command: String,
    pub cwd: PathBuf,
    pub timeout_sec: u64,
    /// "running" while the child is alive; "finished", "timeout" or "killed" once the waiting task
    /// (or a kill) has settled it. The status is written by the waiting task only while it still
    /// reads "running", so a kill that lands first is never overwritten by a stale finish.
    pub status: String,
    pub exit_code: i32,
    pub reason: String,
    pub duration_ms: u64,
    /// The last 40 lines of stdout / stderr, refreshed by the waiting task when the job settles. A
    /// poll of a running job reads the current file tail directly instead.
    pub stdout_tail: String,
    pub stderr_tail: String,
}

/// The tail `job_poll` returns for a settled job: the last 40 lines of a capture, with no trailing
/// newline. A capture shorter than 40 lines comes back whole.
pub(crate) const JOB_POLL_TAIL_LINES: usize = 40;
pub(crate) fn last_n_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= n {
        return lines.join("\n");
    }
    lines[lines.len() - n..].join("\n")
}

/// Wait on a spawned child with the timeout and the two-tier idle-silence detector, returning the
/// final status (exit code, status, reason, elapsed milliseconds). The inline execute path and the
/// waiting task of a background job share it, so the kill semantics are identical whether the
/// caller waits on the request or polls for the result.
#[cfg(any(target_os = "windows", test))]
fn is_spawn_lock_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    let mut rest = lower.as_str();
    while let Some(pos) = rest.find("error ") {
        let prev_ok = rest[..pos]
            .chars()
            .next_back()
            .map_or(true, |c| !c.is_ascii_alphanumeric());
        let after = &rest[pos + "error ".len()..];
        if prev_ok {
            let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            if matches!(digits.as_str(), "5" | "32") {
                return true;
            }
        }
        rest = after;
    }
    lower.contains("sharing violation") || lower.contains("access is denied")
}

#[cfg(test)]
mod spawn_lock_error_tests {
    use super::*;

    #[test]
    fn matches_exact_lock_codes_without_substring_false_positives() {
        assert!(is_spawn_lock_error("CreateProcessW failed (error 5)"));
        assert!(is_spawn_lock_error("CreateProcessW failed (error 32)"));
        assert!(is_spawn_lock_error("Access is denied. (os error 5)"));
        assert!(is_spawn_lock_error("ERROR 32: sharing violation"));
        assert!(is_spawn_lock_error("sharing violation opening exe"));
        assert!(!is_spawn_lock_error("CreateProcessW failed (error 50)"));
        assert!(!is_spawn_lock_error("CreateProcessW failed (error 53)"));
        assert!(!is_spawn_lock_error("CreateProcessW failed (error 320)"));
        assert!(!is_spawn_lock_error("clock skew or blocked pipe"));
        assert!(!is_spawn_lock_error("thread deadlock detected"));
        assert!(!is_spawn_lock_error("unlock failed (error 2)"));
        assert!(!is_spawn_lock_error("terror 5 in parser"));
    }
}

#[cfg(target_os = "windows")]
async fn terminate_job_child(
    child: &mut crate::win::JobChildProcess,
    pid: u32,
    take_job: impl FnOnce() -> Option<crate::win::Job>,
) -> String {
    let taken = take_job();
    let note = match taken {
        Some(mut job) => {
            let closed = job.terminate_and_close();
            if closed {
                String::from("terminated per-job kill-on-close object")
            } else {
                String::from("terminated per-job kill-on-close object (close reported error)")
            }
        }
        None => reap_tool_tree(pid).await,
    };
    let mut exited = false;
    for _ in 0..40 {
        if !matches!(child.try_wait(), Ok(None)) {
            exited = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    if !exited {
        let fallback = reap_tool_tree(pid).await;
        return format!("{note}; {fallback}");
    }
    note
}

#[cfg(target_os = "windows")]
async fn wait_for_job_child(
    child: &mut crate::win::JobChildProcess,
    pid: u32,
    out_path: &Path,
    err_path: &Path,
    timeout: u64,
    take_job: impl FnOnce() -> Option<crate::win::Job>,
) -> (i32, String, String, u64) {
    let started = std::time::Instant::now();
    let deadline = Duration::from_secs(timeout);
    let mut last_sizes = (0u64, 0u64);
    let mut last_activity = started;
    let mut exit_code = -1i32;
    let mut status = String::from("ok");
    let mut reason = String::from("finished");
    loop {
        match child.try_wait() {
            Ok(Some(code)) => {
                exit_code = code as i32;
                break;
            }
            Ok(None) => {}
            Err(err) => {
                status = String::from("error");
                reason = format!("the command could not be waited on: {err}");
                break;
            }
        }
        let now = std::time::Instant::now();
        if now.duration_since(started) >= deadline {
            let note = terminate_job_child(child, pid, take_job).await;
            status = String::from("timeout");
            reason = format!(
                "killed after {timeout}s: {note}; a command that never exits is usually waiting on an interactive prompt or holding a child it forked - do not repeat this call unchanged, split it or raise the timeout"
            );
            break;
        }
        let sizes = (
            std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0),
            std::fs::metadata(err_path).map(|m| m.len()).unwrap_or(0),
        );
        if sizes != last_sizes {
            last_sizes = sizes;
            last_activity = now;
        }
        let silence = now.duration_since(last_activity);
        if silence >= Duration::from_millis(PROMPT_SILENCE_MS) {
            let tail = format!("{}{}", read_tail_of(err_path), read_tail_of(out_path));
            if looks_like_prompt_tail(&tail) {
                let note = terminate_job_child(child, pid, take_job).await;
                status = String::from("timeout");
                reason = format!(
                    "killed after {}s of silence on an interactive prompt: {note}; stdin is Stdio::null(), so this child waits on a human who cannot answer - pass the answers on the command line or feed a file",
                    silence.as_secs()
                );
                break;
            }
        }
        if silence >= Duration::from_millis(GENERAL_SILENCE_MS) {
            let note = terminate_job_child(child, pid, take_job).await;
            status = String::from("timeout");
            reason = format!(
                "killed after {}s of total silence: {note}; not one byte for the whole general-silence ceiling, which even a quiet linker outgrows",
                silence.as_secs()
            );
            break;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    (exit_code, status, reason, started.elapsed().as_millis() as u64)
}

#[cfg(not(target_os = "windows"))]
async fn wait_for_child(
    child: &mut tokio::process::Child,
    pid: u32,
    out_path: &Path,
    err_path: &Path,
    timeout: u64,
) -> (i32, String, String, u64) {
    let started = std::time::Instant::now();
    let deadline = Duration::from_secs(timeout);
    // Package 2: the two-tier idle-silence detector. Silence alone is normal - rustc and lld link
    // quietly for minutes - so only a tail that names an explicit interactive prompt earns the
    // short cut (PROMPT_SILENCE_MS, the 5-8 s band), while ordinary silence is tolerated up to
    // GENERAL_SILENCE_MS, which sits above the 90-120 s band a long compile lives in. The overall
    // timeout still owns the final word; stdin is Stdio::null(), so a prompt would wait forever.
    let mut last_sizes = (0u64, 0u64);
    let mut last_activity = started;
    let mut exit_code = -1i32;
    let mut status = String::from("ok");
    let mut reason = String::from("finished");
    loop {
        match child.try_wait() {
            Ok(Some(code)) => {
                exit_code = code.code().unwrap_or(-1);
                break;
            }
            Ok(None) => {}
            Err(err) => {
                status = String::from("error");
                reason = format!("the command could not be waited on: {err}");
                break;
            }
        }
        let now = std::time::Instant::now();
        if now.duration_since(started) >= deadline {
            // The tree is swept while the direct child is still alive, so taskkill sees the children
            // it must take down; killing the child afterwards is only the backstop.
            let note = reap_tool_tree(pid).await;
            let _ = child.kill().await;
            status = String::from("timeout");
            reason = format!(
                "killed after {timeout}s: {note}; a command that never exits is usually waiting on an interactive prompt or holding a child it forked - do not repeat this call unchanged, split it or raise the timeout"
            );
            break;
        }
        let sizes = (
            std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0),
            std::fs::metadata(err_path).map(|m| m.len()).unwrap_or(0),
        );
        if sizes != last_sizes {
            last_sizes = sizes;
            last_activity = now;
        }
        let silence = now.duration_since(last_activity);
        if silence >= Duration::from_millis(PROMPT_SILENCE_MS) {
            let tail = format!("{}{}", read_tail_of(err_path), read_tail_of(out_path));
            if looks_like_prompt_tail(&tail) {
                let note = reap_tool_tree(pid).await;
                let _ = child.kill().await;
                status = String::from("timeout");
                reason = format!(
                    "killed after {}s of silence on an interactive prompt: {note}; stdin is Stdio::null(), so this child waits on a human who cannot answer - pass the answers on the command line or feed a file",
                    silence.as_secs()
                );
                break;
            }
        }
        if silence >= Duration::from_millis(GENERAL_SILENCE_MS) {
            let note = reap_tool_tree(pid).await;
            let _ = child.kill().await;
            status = String::from("timeout");
            reason = format!(
                "killed after {}s of total silence: {note}; not one byte for the whole general-silence ceiling, which even a quiet linker outgrows",
                silence.as_secs()
            );
            break;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    (exit_code, status, reason, started.elapsed().as_millis() as u64)
}

/// POST /api/tools/execute, native. One command, one attempt, no retry and no forwarding: the host
/// runs it through `cmd.exe /c` (argv split when `argv` is true or `shell` is false), captures stdout
/// and stderr,
/// and never runs past `TOOLS_TIMEOUT_SEC`. The child joins the release's kill-on-close tool job, so
/// a command that outlives the request cannot survive the host as a zombie. With `background: true`
/// the command is handed to a waiting task and the answer carries the job id instead of the output;
/// `job_poll` reads it and `job_kill` ends it.
pub(crate) async fn tools_execute(state: &Arc<AppState>, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(body)
            .unwrap_or_else(|_| serde_json::json!({ "command": String::from_utf8_lossy(body).to_string() }))
    };
    let command = parsed
        .get("command")
        .or_else(|| parsed.get("cmd"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    // Stage 9.7c: the command's home is the tool scope root - the stored workspace root when one is
    // set, else this release's own folder. The boundary moved; the scope rule did not.
    let root = tool_scope_root(state);
    let root_text = root.to_string_lossy().to_string();

    let answer = |exit_code: i32, status: &str, reason: &str, http: StatusCode| {
        (
            serde_json::json!({
                "exit_code": exit_code,
                "stdout": "",
                "stderr": "",
                "duration_ms": 0,
                "status": status,
                "command": command,
                "cwd": root_text,
                "truncated": false,
                "stdout_chars": 0,
                "stderr_chars": 0,
                "reason": reason,
                "runner": "native",
                "timeout_sec": TOOLS_TIMEOUT_SEC,
            }),
            http,
        )
    };

    // The kill-switch at call time (Stage 4B.1): a body that names a delegation tool asks this host to
    // hand the work off to another agent. With the switch off there is no such surface, so the answer is
    // 403 with the reason frame 0 promised the model would see - not a fall-through to the shell runner,
    // which would run something else under the name the caller never asked for.
    if let Some(tool_name) = parsed["tool"].as_str() {
        let prefs = crate::compat::prefs_snapshot(state);
        // WHY the unset key reads as false: the shipped default for Allow Subagents is Off (prefs.rs and
        // the settings drawer), so a stale prefs file cannot re-open this guard's surface.
        let allow_subagents = prefs["allowSubagents"].as_bool().unwrap_or(false);
        if !crate::router::smart_route::call_allowed(tool_name.to_string(), allow_subagents) {
            return answer(-1, "blocked", crate::router::smart_route::POLICY_REFUSAL, StatusCode::FORBIDDEN);
        }
        // The desktop surface at call time (Phase 6B): a body that names a desktop tool asks this host
        // to read or press hardware. With the App settings switch off there is no such surface, so the
        // answer is 403 with the reason rather than a fall-through that runs something else under a name
        // the caller never meant. WHY the unset key reads as false: Off is the shipped default.
        if !crate::router::smart_route::desktop_call_allowed(tool_name.to_string(), crate::desktop::guard::control_enabled(state)) {
            return answer(-1, "blocked", "Desktop control is off in App settings (desktopControlEnabled)", StatusCode::FORBIDDEN);
        }
    }
    if command.is_empty() {
        return answer(-1, "error", "empty command", StatusCode::BAD_REQUEST);
    }
    // The limit is a character count and the message says characters, so it must be counted in
    // characters: a Cyrillic command is two bytes per letter, and counting bytes refused half of what
    // the documented limit allows.
    if command.chars().count() > TOOLS_MAX_COMMAND_CHARS {
        return answer(-1, "error", &format!("command longer than {TOOLS_MAX_COMMAND_CHARS} characters"), StatusCode::BAD_REQUEST);
    }
    if let Some(reason) = tools_guard_reason(&command) {
        return answer(-1, "blocked", &reason, StatusCode::FORBIDDEN);
    }
    // Phase 9, item 4: a PowerShell line is run with the two preferences that make a clean CLI run look
    // like a failure corrected, and the answer says what was corrected. The guard above ran against the
    // words as asked, so a rewrite can never smuggle a refused command past it.
    let (line, pwsh_rewrites) = powershell_rewrites(&command);
    let command = line;
    // The scope is the host's decision, never the body's. A field named `allow_any_cwd` is refused
    // outright rather than ignored: an ignored field leaves a model believing the ask worked, and the
    // next request would walk out of the workspace into the whole drive. Only the host setting
    // (`UNSTRATA_TOOL_SCOPE_GLOBAL=1` or `data/tool_scope.json`) opens the scope.
    let body_wants_scope = parsed.get("allow_any_cwd").is_some() || parsed.get("allow_any").is_some();
    let allow_any = global_tool_scope(state);
    let cwd = match tools_cwd_with_data(&root, parsed.get("cwd").and_then(|v| v.as_str()), allow_any, Some(&state.data_dir)) {
        Ok(_) if body_wants_scope => return answer(
            -1,
            "error",
            "the request body cannot widen the scope: `allow_any_cwd` is ignored and refused here - open it host-side with globalScope in data/tool_scope.json or UNSTRATA_TOOL_SCOPE_GLOBAL=1",
            StatusCode::BAD_REQUEST,
        ),
        Ok(path) => path,
        Err(reason) if body_wants_scope => return answer(
            -1,
            "error",
            &format!("{reason}; the request body cannot widen the scope (`allow_any_cwd` in the body is ignored and refused, so the directory stays inside the tool scope root)"),
            StatusCode::BAD_REQUEST,
        ),
        Err(reason) => return answer(-1, "error", &reason, StatusCode::BAD_REQUEST),
    };
    // The anti-loop guard for this turn (Stage 4B.1): the same tool with the same arguments inside one
    // turn is a model repeating itself rather than acting on what it already got back. The first three
    // asks run; the fourth and later answer with the note and cost nothing.
    let repeat_call = match super::turn_context_value(&parsed) {
        Some((session_id, turn_id)) => crate::router::smart_route::claim_now(state, &session_id, &turn_id, "execute".to_string(), format!("{} {}", cwd.display(), command)),
        None => false,
    };
    if repeat_call {
        return answer(-1, "repeat", "the exact same call already ran this turn: the model is repeating itself instead of acting on the result it was handed", StatusCode::OK);
    }
    let timeout = parsed
        .get("timeout_sec")
        .and_then(|v| v.as_u64())
        .unwrap_or(TOOLS_TIMEOUT_SEC)
        .clamp(1, TOOLS_TIMEOUT_SEC);
    // Shell semantics are the default: the line goes to `cmd.exe /c`, so the built-ins (echo, set,
    // dir, type) work. `argv: true` or `shell: false` opts into the no-shell path, where the line is
    // split into argv and the first token must be a real program.
    let use_argv = parsed.get("argv").and_then(|v| v.as_bool()).unwrap_or(false)
        || parsed.get("shell").and_then(|v| v.as_bool()) == Some(false);
    // `background: true` hands the command to a waiting task and answers with the job id at once;
    // the result is read with /api/tools/job_poll or ended with /api/tools/job_kill.
    let background = parsed.get("background").and_then(|v| v.as_bool()).unwrap_or(false);

    let (program, args) = if use_argv {
        let argv = tools_split(&command);
        if argv.is_empty() {
            return answer(-1, "error", "command split into zero arguments", StatusCode::BAD_REQUEST);
        }
        (argv[0].clone(), argv[1..].to_vec())
    } else {
        (String::from("cmd.exe"), vec![String::from("/c"), command.clone()])
    };

    // Output is captured to files, not pipes. A child inherits the capture handle, so a full pipe
    // cannot deadlock the parent, and the partial output of a timed-out command is still readable.
    let tmp = state.data_dir.join("temp");
    if std::fs::create_dir_all(&tmp).is_err() {
        return answer(-1, "error", "the temp folder for command capture could not be created", StatusCode::BAD_REQUEST);
    }
    sweep_tool_files(&tmp);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|span| span.as_nanos())
        .unwrap_or(0);
    let (out_path, out_file) = match crate::compat::create_unique_temp_file(&tmp, "tool-capture") {
        Ok(pair) => pair,
        Err(err) => return answer(-1, "error", &format!("the stdout capture file could not be created: {err}"), StatusCode::BAD_REQUEST),
    };
    let (err_path, err_file) = match crate::compat::create_unique_temp_file(&tmp, "tool-capture") {
        Ok(pair) => pair,
        Err(err) => {
            let _ = std::fs::remove_file(&out_path);
            return answer(-1, "error", &format!("the stderr capture file could not be created: {err}"), StatusCode::BAD_REQUEST);
        }
    };
    let out_guard = LiveToolFile::new(&out_path);
    let err_guard = LiveToolFile::new(&err_path);
    // Each spawn attempt gets its own handle to the same uniquely created capture. Retries never
    // truncate a path that another process could have replaced.
    let open_capture = |file: &std::fs::File| file.try_clone();

    // Performance Package 3: a cargo verification steps the ENGINE down to BELOW_NORMAL for the
    // duration of the run - the agent's loop spends minutes in `cargo test`, and the engine has no
    // business holding full priority while it waits. The next generation restores the class itself.
    let verification = is_cargo_verification(command.as_str());
    if verification {
        super::prompt::note_verification_priority(state);
    }
    // Package 2: the Restart Manager sweep before a build. Freshly compiled test binaries that
    // somebody (usually MsMpEng.exe, Defender's scanner) still holds are named HERE, at the door,
    // instead of arriving as an access-denied surprise two minutes into the run.
    let build_locks = if verification { pre_build_lock_scan(&cwd) } else { Vec::new() };
    // Package 2: the Defender lock ladder. A freshly written .exe can answer ERROR_ACCESS_DENIED
    // (5) or ERROR_SHARING_VIOLATION (32) for a beat while the real-time scan finishes; that is a
    // transient lock, not a refusal, so the spawn climbs 15 -> 60 -> 200 ms and tries again. Any
    // other error - or a lock that outlasts the ladder - is reported as it answered, with the
    // Restart Manager's name for whoever holds the file when the kernel will say.
    let (exit_code, status, reason, duration_ms, job_note, job_ceiling, job_closed, spawn_retries) = if background {
    #[cfg(target_os = "windows")]
    {
        let env = match crate::process_runner::environment_for_command(Path::new(&program), &[]) {
            Ok(env) => env,
            Err(err) => {
                let _ = std::fs::remove_file(&out_path);
                let _ = std::fs::remove_file(&err_path);
                return answer(-1, "error", &format!("could not build child environment: {err}"), StatusCode::BAD_REQUEST);
            }
        };
        let resolved_program = crate::process_runner::resolve_windows_program(Path::new(&program), &env);
        let mut spawn_retries = 0usize;
        let spawned = loop {
            let attempt_out = match open_capture(&out_file) {
                Ok(file) => file,
                Err(err) => return answer(-1, "error", &format!("the stdout capture file could not be opened: {err}"), StatusCode::BAD_REQUEST),
            };
            let attempt_err = match open_capture(&err_file) {
                Ok(file) => file,
                Err(err) => {
                    let _ = std::fs::remove_file(&out_path);
                    return answer(-1, "error", &format!("the stderr capture file could not be opened: {err}"), StatusCode::BAD_REQUEST);
                }
            };
            // Background jobs use spawn_job_child so the kill-on-close Job Object is bound to the
            // suspended process before resume, closing the pre-assignment spawn race.
            match crate::win::spawn_job_child(
                &resolved_program,
                args.as_slice(),
                Some(cwd.as_path()),
                &env,
                crate::win::JobStdio::Null,
                crate::win::JobStdio::File(attempt_out),
                crate::win::JobStdio::File(attempt_err),
            ) {
                Ok(child) => break child,
                Err(err)
                    if is_spawn_lock_error(&err)
                        && spawn_retries < crate::win::SPAWN_RETRY_DELAYS_MS.len() =>
                {
                    tokio::time::sleep(Duration::from_millis(crate::win::SPAWN_RETRY_DELAYS_MS[spawn_retries])).await;
                    spawn_retries += 1;
                }
                Err(err) => {
                    let _ = std::fs::remove_file(&out_path);
                    let _ = std::fs::remove_file(&err_path);
                    let mut why = format!("could not start the command: {err}");
                    if is_spawn_lock_error(&err) {
                        why.push_str("; the lock outlasted the retry ladder");
                        let probe = if resolved_program.is_absolute() {
                            resolved_program.clone()
                        } else if program.contains('/') || program.contains('\\') {
                            PathBuf::from(&program)
                        } else {
                            cwd.join(&program)
                        };
                        match crate::win::lock_holders(&probe) {
                            Ok(holders) if !holders.is_empty() => {
                                let names: Vec<String> = holders.iter().map(|(name, holder_pid)| format!("{name} (pid {holder_pid})")).collect();
                                why.push_str(&format!("; the Restart Manager names: {}", names.join(", ")));
                            }
                            Ok(_) => why.push_str("; the Restart Manager sees no holder now - the scan may have just released it"),
                            Err(rm_why) => why.push_str(&format!("; the Restart Manager could not answer: {rm_why}")),
                        }
                    }
                    return answer(-1, "error", &why, StatusCode::BAD_REQUEST);
                }
            }
        };
        let (command_job, mut child) = spawned.into_parts();
        let pid = child.id();
        let job_note = String::from("in a per-job kill-on-close object assigned before resume; the job closes when the job settles or is killed");
        let job_ceiling = serde_json::Value::Null;
        let job_id = format!("job-{nonce}");
        let job = ToolJob {
            id: job_id.clone(),
            pid,
            out_path: out_path.clone(),
            err_path: err_path.clone(),
            job: Some(command_job),
            started: std::time::Instant::now(),
            command: command.clone(),
            cwd: cwd.clone(),
            timeout_sec: timeout,
            status: String::from("running"),
            exit_code: -1,
            reason: String::new(),
            duration_ms: 0,
            stdout_tail: String::new(),
            stderr_tail: String::new(),
        };
        {
            let mut map = state.tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
            map.insert(job_id.clone(), job);
        }
        let tools_jobs = state.tools_jobs.clone();
        let state_for_task = state.clone();
        let job_id_for_task = job_id.clone();
        tokio::spawn(async move {
            let take_job = || {
                let mut map = tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
                map.get_mut(&job_id_for_task).and_then(|job| job.job.take())
            };
            let (exit_code, status, reason, duration_ms) =
                wait_for_job_child(&mut child, pid, &out_path, &err_path, timeout, take_job).await;
            if verification {
                super::prompt::note_generation_priority(&state_for_task);
            }
            let stdout_tail = last_n_lines(&read_tool_file(&out_path), JOB_POLL_TAIL_LINES);
            let stderr_tail = last_n_lines(&read_tool_file(&err_path), JOB_POLL_TAIL_LINES);
            let leftover_job = {
                let mut map = tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
                match map.get_mut(&job_id_for_task) {
                    Some(job) => {
                        if job.status == "running" {
                            job.exit_code = exit_code;
                            job.status = status;
                            job.reason = reason;
                            job.duration_ms = duration_ms;
                            job.stdout_tail = stdout_tail;
                            job.stderr_tail = stderr_tail;
                        }
                        job.job.take()
                    }
                    None => None,
                }
            };
            if let Some(mut job) = leftover_job {
                job.terminate_and_close();
            }
            remove_tool_file(&out_path).await;
            remove_tool_file(&err_path).await;
            drop(out_guard);
            drop(err_guard);
        });
        return (
            serde_json::json!({
                "exit_code": -1,
                "stdout": "",
                "stderr": "",
                "duration_ms": 0,
                "status": "running",
                "command": command,
                "cwd": cwd.to_string_lossy(),
                "truncated": false,
                "stdout_chars": 0,
                "stderr_chars": 0,
                "reason": String::new(),
                "runner": "native",
                "job": job_note,
                "jobCeiling": job_ceiling,
                "timeout_sec": timeout,
                "job_id": job_id,
            }),
            StatusCode::OK,
        );
    }
    #[cfg(not(target_os = "windows"))]
    {
        let mut spawn_retries = 0usize;
        let mut child = loop {
            let attempt_out = match open_capture(&out_file) {
                Ok(file) => file,
                Err(err) => return answer(-1, "error", &format!("the stdout capture file could not be opened: {err}"), StatusCode::BAD_REQUEST),
            };
            let attempt_err = match open_capture(&err_file) {
                Ok(file) => file,
                Err(err) => {
                    let _ = std::fs::remove_file(&out_path);
                    return answer(-1, "error", &format!("the stderr capture file could not be opened: {err}"), StatusCode::BAD_REQUEST);
                }
            };
            let mut cmd = tokio::process::Command::new(program.as_str());
            cmd.args(args.as_slice())
                .current_dir(cwd.as_path())
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::from(attempt_out))
                .stderr(std::process::Stdio::from(attempt_err))
                .kill_on_drop(true);
            match cmd.spawn() {
                Ok(child) => break child,
                Err(err) if crate::win::is_lock_error(&err) && spawn_retries < crate::win::SPAWN_RETRY_DELAYS_MS.len() => {
                    tokio::time::sleep(Duration::from_millis(crate::win::SPAWN_RETRY_DELAYS_MS[spawn_retries])).await;
                    spawn_retries += 1;
                }
                Err(err) => {
                    let _ = std::fs::remove_file(&out_path);
                    let _ = std::fs::remove_file(&err_path);
                    return answer(-1, "error", &format!("could not start the command: {err}"), StatusCode::BAD_REQUEST);
                }
            }
        };
        let pid = child.id().unwrap_or(0);
        let job_id = format!("job-{nonce}");
        let job = ToolJob {
            id: job_id.clone(),
            pid,
            out_path: out_path.clone(),
            err_path: err_path.clone(),
            job: None,
            started: std::time::Instant::now(),
            command: command.clone(),
            cwd: cwd.clone(),
            timeout_sec: timeout,
            status: String::from("running"),
            exit_code: -1,
            reason: String::new(),
            duration_ms: 0,
            stdout_tail: String::new(),
            stderr_tail: String::new(),
        };
        {
            let mut map = state.tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
            map.insert(job_id.clone(), job);
        }
        let tools_jobs = state.tools_jobs.clone();
        let state_for_task = state.clone();
        let job_id_for_task = job_id.clone();
        tokio::spawn(async move {
            let (exit_code, status, reason, duration_ms) =
                wait_for_child(&mut child, pid, &out_path, &err_path, timeout).await;
            if verification {
                super::prompt::note_generation_priority(&state_for_task);
            }
            let stdout_tail = last_n_lines(&read_tool_file(&out_path), JOB_POLL_TAIL_LINES);
            let stderr_tail = last_n_lines(&read_tool_file(&err_path), JOB_POLL_TAIL_LINES);
            {
                let mut map = tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(job) = map.get_mut(&job_id_for_task) {
                    if job.status == "running" {
                        job.exit_code = exit_code;
                        job.status = status;
                        job.reason = reason;
                        job.duration_ms = duration_ms;
                        job.stdout_tail = stdout_tail;
                        job.stderr_tail = stderr_tail;
                    }
                }
            }
            remove_tool_file(&out_path).await;
            remove_tool_file(&err_path).await;
            drop(out_guard);
            drop(err_guard);
        });
        return (
            serde_json::json!({
                "exit_code": -1,
                "stdout": "",
                "stderr": "",
                "duration_ms": 0,
                "status": "running",
                "command": command,
                "cwd": cwd.to_string_lossy(),
                "truncated": false,
                "stdout_chars": 0,
                "stderr_chars": 0,
                "reason": String::new(),
                "runner": "native",
                "job": "no tool job on this host",
                "jobCeiling": serde_json::json!(crate::engine::tools_job_ceiling()),
                "timeout_sec": timeout,
                "job_id": job_id,
            }),
            StatusCode::OK,
        );
    }
    } else {
        let spec = crate::process_runner::ProcessSpec::new(&program, &cwd, Duration::from_secs(timeout))
            .args(args.clone())
            .output_caps(TOOL_FILE_READ_MAX_BYTES, TOOL_FILE_READ_MAX_BYTES);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut spawn_retries = 0usize;
        let result = loop {
            let attempt = crate::process_runner::run_async(spec.clone(), cancel.clone()).await;
            match attempt {
                Err(crate::process_runner::ProcessError::Spawn(reason))
                    if (reason.contains("error 32") || reason.contains("error 5") || reason.to_ascii_lowercase().contains("lock"))
                        && spawn_retries < crate::win::SPAWN_RETRY_DELAYS_MS.len() =>
                {
                    tokio::time::sleep(Duration::from_millis(crate::win::SPAWN_RETRY_DELAYS_MS[spawn_retries])).await;
                    spawn_retries += 1;
                }
                other => break other,
            }
        };
        if verification {
            super::prompt::note_generation_priority(state);
        }
        let (exit_code, status, reason, duration_ms, job_note, job_closed) = match result {
            Ok(output) => {
                let cleanup = output.cleanup_error.clone();
                let job = output.job.clone();
                if let Err(err) = std::fs::write(&out_path, &output.stdout) {
                    return answer(-1, "error", &format!("the stdout capture file could not be written: {err}"), StatusCode::BAD_REQUEST);
                }
                if let Err(err) = std::fs::write(&err_path, &output.stderr) {
                    return answer(-1, "error", &format!("the stderr capture file could not be written: {err}"), StatusCode::BAD_REQUEST);
                }
                let duration_ms = output.duration.as_millis() as u64;
                if output.timed_out {
                    let note = cleanup.clone().unwrap_or_else(|| String::from("process tree terminated"));
                    (-1, String::from("timeout"), format!("killed after {timeout}s: {note}"), duration_ms, job, cleanup.is_none())
                } else if output.cancelled {
                    (-1, String::from("killed"), String::from("killed because the request was cancelled"), duration_ms, job, cleanup.is_none())
                } else {
                    (output.exit_code, String::from("ok"), String::from("finished"), duration_ms, job, cleanup.is_none())
                }
            }
            Err(err) => (-1, String::from("error"), format!("could not start the command: {err}"), 0, String::from("no one-shot job on this host"), false),
        };
        let job_ceiling = serde_json::Value::Null;
        (exit_code, status, reason, duration_ms, job_note, job_ceiling, job_closed, spawn_retries)
    };
    drop(out_file);
    drop(err_file);
    let stdout = read_tool_file(&out_path);
    let stderr = read_tool_file(&err_path);
    remove_tool_file(&out_path).await;
    remove_tool_file(&err_path).await;

    let stdout_chars = stdout.chars().count();
    let stderr_chars = stderr.chars().count();
    let truncated = stdout_chars > TOOLS_INLINE_PREVIEW_CHARS || stderr_chars > TOOLS_INLINE_PREVIEW_CHARS;
    // Phase 9, item 5: what does not fit the inline budget is spilled whole to a file this host owns and
    // named in the answer, so reading the middle of a log costs one `read_slice` instead of a re-run of
    // the command. Nothing is thrown away on the way.
    let mut spooled: Vec<String> = Vec::new();
    let stdout_inline = if stdout_chars > TOOLS_INLINE_PREVIEW_CHARS {
        // The spool carries the whole stream up to the capture ceiling; past that it keeps the tail, so a
        // 50 MB log cannot fill the disk either.
        if let Some(path) = spool_tool_output(&tmp, nonce, "stdout", &tools_tail(stdout.clone())) {
            spooled.push(path.to_string_lossy().to_string());
        }
        tools_inline_preview(&stdout)
    } else {
        stdout.clone()
    };
    let stderr_inline = if stderr_chars > TOOLS_INLINE_PREVIEW_CHARS {
        if let Some(path) = spool_tool_output(&tmp, nonce, "stderr", &tools_tail(stderr.clone())) {
            spooled.push(path.to_string_lossy().to_string());
        }
        tools_inline_preview(&stderr)
    } else {
        stderr.clone()
    };
    // Phase 9, item 4: a locked .exe is reported as a lock, not as a compile error.
    let lock_note = binary_lock_note(&stderr).or_else(|| binary_lock_note(&stdout));
    let fault_note = shell_fault_note(&stderr);
    // Package 2: the root-cause digest. A cargo run that answers `--message-format=json` gets its
    // compiler errors parsed natively - deduplicated, cascade-filtered, top three in dependency
    // order with exact span hints - and a cargo test that exits non-zero keeps the runner's own
    // failure lines whole, so a runtime test failure is never swallowed by the inline cut.
    let (root_causes, test_failures) = if verification {
        let combined = format!("{stdout}\n{stderr}");
        let causes = cargo_root_causes(&combined);
        let failures = if exit_code != 0 { test_failure_lines(&combined) } else { Vec::new() };
        (causes, failures)
    } else {
        (Vec::new(), Vec::new())
    };
    let http = match status.as_str() {
        "blocked" => StatusCode::FORBIDDEN,
        "error" => StatusCode::BAD_REQUEST,
        _ => StatusCode::OK,
    };
    (
        serde_json::json!({
            "exit_code": exit_code,
            "stdout": stdout_inline,
            "stderr": stderr_inline,
            "duration_ms": duration_ms,
            "status": status,
            "command": command,
            "cwd": cwd.to_string_lossy(),
            "truncated": truncated,
            "stdout_chars": stdout_chars,
            "stderr_chars": stderr_chars,
            "spooledTo": spooled,
            "pwshRewrites": pwsh_rewrites,
            "lockSuspected": lock_note.is_some(),
            "lockNote": lock_note.unwrap_or(""),
            "shellFault": fault_note.is_some(),
            "shellFaultNote": fault_note.unwrap_or(""),
            "rootCauses": root_causes,
            "testFailures": test_failures,
            "spawnRetries": spawn_retries,
            "buildLocks": build_locks,
            "reason": reason,
            "runner": "native",
            "job": job_note,
            "jobCeiling": job_ceiling,
            "jobClosed": job_closed,
            "timeout_sec": timeout,
        }),
        http,
    )
}

/// POST /api/tools/job_poll {job_id}: the state of one background command job. A running job reads
/// the current capture tails straight from disk (the waiting task only refreshes the stored tails
/// when the job settles), so a poll never waits on the child. A settled job returns the stored tail,
/// and an unknown id answers with the reason rather than a guess.
pub(crate) async fn tools_job_poll(state: &Arc<AppState>, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(body).unwrap_or(Value::Null)
    };
    let job_id = parsed.get("job_id").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    if job_id.is_empty() {
        return (
            serde_json::json!({
                "exit_code": -1,
                "status": "error",
                "reason": "job_id is required",
                "runner": "native",
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    let (mut answer, running, out_path, err_path) = {
        let map = state.tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
        let Some(job) = map.get(&job_id) else {
            return (
                serde_json::json!({
                    "exit_code": -1,
                    "status": "error",
                    "reason": format!("no background job named {job_id}; it settled and was reaped, or the id was mistyped"),
                    "runner": "native",
                }),
                StatusCode::BAD_REQUEST,
            );
        };
        let running = job.status == "running";
        let elapsed_ms = job.started.elapsed().as_millis() as u64;
        let answer = serde_json::json!({
            "exit_code": job.exit_code,
            "stdout": job.stdout_tail.clone(),
            "stderr": job.stderr_tail.clone(),
            "duration_ms": if running { elapsed_ms } else { job.duration_ms },
            "status": job.status.clone(),
            "command": job.command.clone(),
            "cwd": job.cwd.to_string_lossy(),
            "reason": job.reason.clone(),
            "runner": "native",
            "timeout_sec": job.timeout_sec,
            "job_id": job.id.clone(),
        });
        (answer, running, job.out_path.clone(), job.err_path.clone())
    };
    // Capture reads happen after the map guard is gone. A slow filesystem cannot block job_kill,
    // job completion, or another poll while this request is waiting for disk. The bytes are read
    // before the settlement recheck, so a later path removal cannot turn a valid live read empty.
    if running {
        let live_stdout = last_n_lines(
            &std::fs::File::open(&out_path)
                .map(|file| read_tool_file_handle_bounded(file, TOOL_FILE_READ_MAX_BYTES))
                .unwrap_or_default(),
            JOB_POLL_TAIL_LINES,
        );
        let live_stderr = last_n_lines(
            &std::fs::File::open(&err_path)
                .map(|file| read_tool_file_handle_bounded(file, TOOL_FILE_READ_MAX_BYTES))
                .unwrap_or_default(),
            JOB_POLL_TAIL_LINES,
        );
        // The child may settle while the unlocked capture read is in progress. Re-read the record
        // before choosing the response: a settled record owns the final tails, not a deleted file.
        let settled = {
            let map = state.tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
            let Some(job) = map.get(&job_id) else {
                return (
                    serde_json::json!({
                        "exit_code": -1,
                        "status": "error",
                        "reason": format!("no background job named {job_id}; it settled and was reaped, or the id was mistyped"),
                        "runner": "native",
                    }),
                    StatusCode::BAD_REQUEST,
                );
            };
            if job.status == "running" {
                None
            } else {
                Some((
                    job.stdout_tail.clone(),
                    job.stderr_tail.clone(),
                    job.exit_code,
                    job.duration_ms,
                    job.status.clone(),
                    job.reason.clone(),
                ))
            }
        };
        if let Some((stdout, stderr, exit_code, duration_ms, status, reason)) = settled {
            answer["stdout"] = Value::String(stdout);
            answer["stderr"] = Value::String(stderr);
            answer["exit_code"] = Value::from(exit_code);
            answer["duration_ms"] = Value::from(duration_ms);
            answer["status"] = Value::String(status);
            answer["reason"] = Value::String(reason);
            let mut map = state.tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
            map.remove(&job_id);
        } else {
            answer["stdout"] = Value::String(live_stdout);
            answer["stderr"] = Value::String(live_stderr);
        }
    } else {
        // A settled job has served its last poll; drop it from the map so a long session does not
        // accumulate finished records (the waiting task already cleaned the capture files).
        let mut map = state.tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
        map.remove(&job_id);
    }
    (answer, StatusCode::OK)
}

/// POST /api/tools/job_kill {job_id}: end one background command job. The kill takes ownership of
/// the per-job handle from the map (setting it to None) so the waiting task never closes it twice,
/// closes the job object so the kernel ends every member, and reaps the tree by pid for the fallback
/// where the child sits in the shared tool job. A job that already settled answers with its reason
/// instead of a second kill; a second kill of a running job is refused.
pub(crate) async fn tools_job_kill(state: &Arc<AppState>, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(body).unwrap_or(Value::Null)
    };
    let job_id = parsed.get("job_id").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    if job_id.is_empty() {
        return (
            serde_json::json!({
                "exit_code": -1,
                "status": "error",
                "reason": "job_id is required",
                "runner": "native",
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    let (job_handle, pid) = {
        let mut map = state.tools_jobs.lock().unwrap_or_else(|p| p.into_inner());
        let Some(job) = map.get_mut(&job_id) else {
            return (
                serde_json::json!({
                    "exit_code": -1,
                    "status": "error",
                    "reason": format!("no background job named {job_id}; it settled and was reaped, or the id was mistyped"),
                    "runner": "native",
                }),
                StatusCode::BAD_REQUEST,
            );
        };
        if job.status != "running" {
            return (
                serde_json::json!({
                    "exit_code": job.exit_code,
                    "status": job.status.clone(),
                    "reason": format!("the job already settled as {}: {}", job.status, job.reason),
                    "runner": "native",
                }),
                StatusCode::OK,
            );
        }
        // Take the handle so the waiting task does not close it after we have; the closed job ends
        // every member, and the tree reap covers the shared-tool-job fallback. Mark the record killed
        // before the guard goes away, so the waiting task - which only writes while it reads
        // "running" - never overwrites the kill with a stale finish. Copy the pid before the guard
        // goes away.
        let job_handle = job.job.take();
        let pid = job.pid;
        job.status = String::from("killed");
        job.reason = String::from("killed by the person");
        (job_handle, pid)
    };
    if let Some(mut job) = job_handle {
        job.terminate_and_close();
    }
    let note = reap_tool_tree(pid).await;
    (
        serde_json::json!({
            "exit_code": -1,
            "status": "killed",
            "reason": format!("the background job was killed: {note}"),
            "runner": "native",
            "job_id": job_id,
        }),
        StatusCode::OK,
    )
}

/// Retired with Package 3: the voice bridge on :47932 was the last consumer of `proxy_to`, and the
/// forward is gone with it - `/api/voice/*` is answered natively. One forward helper for a bridge
/// that no longer exists is dead code with a port number on it, so it is deleted rather than gated;
/// the api-error-sentinel rule it embodied (one attempt, never retried) now lives in the native
/// search and voice paths themselves.

/// Does this POST /api/search body ask for the web? The Exa bridge takes `{"query", "num_results",
/// "mode"}`; the local seeker takes `{"q", "scope"}` or `{"pattern"}`. A body that names a local
/// pattern is never forwarded, and a body that names `engine: "web"` always is.
/// The value of one hexadecimal escape digit; 16 marks a byte that is not a digit. Byte arithmetic,
/// because the caller walks bytes and a query may carry raw non-ASCII text.
pub(crate) fn hex_digit(byte: u8) -> u8 {
    match byte {
        // Inclusive ranges: an exclusive `b'a'..b'f'` silently drops the final digit of every
        // class, so `%2f`, `%2F` and `%39` stayed encoded forever. Deep-hardening Stage 1 fuzz.
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        b'A'..=b'F' => byte - b'A' + 10,
        _ => 16,
    }
}

pub(crate) fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            // The escape digits are read from the byte array, not by slicing the string: a query that
            // carries raw non-ASCII text (a Cyrillic or Chinese pattern) has byte offsets sitting inside
            // a character, and slicing there panics in the middle of it.
            let hi = hex_digit(bytes[i + 1]);
            let lo = hex_digit(bytes[i + 2]);
            if hi < 16 && lo < 16 {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

/// Decode one URI path segment exactly once. Unlike query decoding, '+' stays literal; malformed
/// escapes and invalid UTF-8 are rejected instead of being replaced with U+FFFD.
pub(crate) fn percent_decode_strict(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        if i + 2 >= bytes.len() {
            return None;
        }
        let hi = hex_digit(bytes[i + 1]);
        let lo = hex_digit(bytes[i + 2]);
        if hi == 16 || lo == 16 {
            return None;
        }
        out.push((hi << 4) | lo);
        i += 3;
    }
    String::from_utf8(out).ok()
}

/// The cross-session seeker (Task 2.2). ripgrep ships inside this release (`Release\bin\rg.exe`);
/// the pattern is case-insensitive and multiline, the run is bounded by 200 ms and 200 matches so a
/// broad query cannot hang the UI, and only the app's own folders are searched - never a path the
/// caller names outside them.
/// The walk budget for one root. Starting a child process inside this app costs about as much as the
/// walk itself, so a 200 ms budget cut every source root before ripgrep printed anything: the seeker
/// answered an empty list while the same command on the same folders finished in 20 ms. The budget is
/// 6 s, not 1.5 s: on a loaded machine the spawn alone can outrun a second and a half, and a seeker
/// that answers "nothing" because the clock ran out is worse than one that waits - the walk itself
/// finishes in tens of milliseconds on an idle machine, so the ceiling only ever binds under load.
pub(crate) const SEARCH_TIMEOUT_MS: u64 = 6000;
pub(crate) const SEARCH_MAX_MATCHES: usize = 200;

pub(crate) fn search_roots(state: &AppState) -> Vec<std::path::PathBuf> {
    let mut roots = vec![state.data_dir.clone()];
    if let Some(list) = compat::workspaces(state)["workspaces"].as_array() {
        for w in list {
            if let Some(p) = w["path"].as_str() {
                let path = std::path::PathBuf::from(p);
                if path.exists() {
                    roots.push(path);
                }
            }
        }
    }
    roots
}

/// The folders `POST /api/search {"q", "scope": "workspace"}` walks. A workspace scope is not only the
/// chat transcripts: the person is asking about files, so the release's own UI layer and the host's
/// source beside the binary are walked too. Only these named folders are read - weights, the engine
/// binary, the build output and the browser profile are never part of a workspace scan.
pub(crate) fn workspace_roots(state: &AppState) -> Vec<std::path::PathBuf> {
    let mut roots = search_roots(state);
    let mut push = |path: std::path::PathBuf| {
        if path.is_dir() && !roots.contains(&path) {
            roots.push(path);
        }
    };
    push(state.exe_dir.join("ui"));
    if let Some(parent) = state.exe_dir.parent() {
        push(parent.join("src-tauri").join("src"));
    }
    roots
}

fn search_hit_allowed(state: &AppState, root: &std::path::Path, path: &std::path::Path) -> bool {
    let candidate = if path.is_absolute() { path.to_path_buf() } else { root.join(path) };
    if candidate.components().any(|component| {
        component.as_os_str().to_string_lossy().eq_ignore_ascii_case(".git")
    }) {
        return false;
    }
    let gate = if crate::path_gate::paths_contained(&state.data_dir, root) {
        crate::path_gate::PathGate::new(&state.data_dir, crate::path_gate::Scope::Data)
            .with_data_dir(&state.data_dir)
    } else {
        crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Workspace)
            .with_data_dir(&state.data_dir)
    };
    gate.filter_entry(&candidate, crate::path_gate::AccessMode::Read)
}

pub(crate) async fn run_search(state: &AppState, pattern: &str, max: usize, roots: Vec<std::path::PathBuf>) -> Value {
    let rg = state.exe_dir.join("bin").join("rg.exe");
    if !rg.exists() {
        return serde_json::json!({
            "ok": false, "matches": [],
            "note": "The release carries no rg.exe; the seeker cannot run. Copy ripgrep into Release\\bin\\rg.exe."
        });
    }
    let mut matches: Vec<Value> = Vec::new();
    let mut truncated = false;
    for root in &roots {
        if crate::path_gate::path_has_reparse_point(root, false) {
            truncated = true;
            continue;
        }
        let root_gate = if crate::path_gate::paths_contained(&state.data_dir, root) {
            crate::path_gate::PathGate::new(&state.data_dir, crate::path_gate::Scope::Data)
                .with_data_dir(&state.data_dir)
        } else {
            crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Workspace)
                .with_data_dir(&state.data_dir)
        };
        if root_gate.canonical_root().is_err() {
            truncated = true;
            continue;
        }
        let spec = crate::process_runner::ProcessSpec::new(&rg, root, std::time::Duration::from_millis(SEARCH_TIMEOUT_MS))
            .args(vec![
                String::from("--no-follow"),
                String::from("--no-heading"),
                String::from("--line-number"),
                String::from("-i"),
                String::from("--multiline"),
                String::from("--glob"),
                String::from("!logs/**"),
                String::from("--glob"),
                String::from("!*.jsonl"),
                String::from("--glob"),
                String::from("!.vault_history/**"),
                String::from("--max-count"),
                max.to_string(),
                String::from("--regexp"),
                pattern.to_string(),
                root.to_string_lossy().to_string(),
            ])
            .output_caps(2 * 1024 * 1024, 65_536);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let output = crate::process_runner::run_async(spec, cancel).await;
        let Ok(out) = output else {
            truncated = true;
            continue;
        };
        if out.timed_out || (out.exit_code != 0 && out.exit_code != 1) {
            truncated = true;
            continue;
        }
        for line in out.stdout_text().lines() {
            if matches.len() >= max {
                truncated = true;
                break;
            }
            // ripgrep prints `path:line:text`. The roots are absolute, so on Windows the very first
            // colon is the drive letter: splitting there made every match answer file "C" with the
            // rest of the path in the line number. The separator is the colon that is followed by the
            // line number and another colon.
            let bytes = line.as_bytes();
            let mut hit: Option<(usize, usize)> = None;
            for (index, byte) in bytes.iter().enumerate() {
                if *byte != b':' {
                    continue;
                }
                let mut digits = index + 1;
                while digits < bytes.len() && bytes[digits].is_ascii_digit() {
                    digits += 1;
                }
                if digits > index + 1 && digits < bytes.len() && bytes[digits] == b':' {
                    hit = Some((index, digits));
                    break;
                }
            }
            let Some((path_end, line_end)) = hit else { continue };
            let path = &line[..path_end];
            let num = &line[path_end + 1..line_end];
            let text = line[line_end + 1..].trim();
            if !search_hit_allowed(state, root, std::path::Path::new(path)) {
                continue;
            }
            if text.chars().count() > 200 {
                matches.push(serde_json::json!({
                    "file": path, "line": num,
                    "text": text.chars().take(200).collect::<String>(), "cut": true
                }));
            } else {
                matches.push(serde_json::json!({ "file": path, "line": num, "text": text }));
            }
        }
        if matches.len() >= max {
            break;
        }
    }
    serde_json::json!({
        "ok": true,
        "matches": matches,
        "count": matches.len(),
        "truncated": truncated,
        "roots": roots.iter().map(|p| p.display().to_string()).collect::<Vec<String>>(),
        "timeoutMs": SEARCH_TIMEOUT_MS
    })
}

/// The full-history and codebase seeker. WHY one request covers both domains: a reader asking whether
/// an earlier chat already solved something needs the transcripts and the source at the same time, and
/// the older paths answered one domain per request - the second half of the question cost a second
/// round trip plus a cold folder walk again. The transcripts come from the in-RAM index (built once over
/// complete files, kept honest by `save_session`), and the whole scan runs inside spawn_blocking because
/// it is pure CPU file reading: on the async side it would hold the window's message pump open for the
/// length of the walk. The lock above is scoped so it never spans an `.await`.
pub(crate) async fn deep_search(state: &AppState, pattern: String, max: usize) -> Value {
    let snapshot: Vec<search_engine::HistoryEntry> = {
        // Reconciled with the folder on every ask. The index used to be built only while it was EMPTY,
        // so the first `save_session` of this window - one row for one transcript - permanently stopped
        // the folder walk and every later deep query could only ever see that chat. The reconciliation
        // reads only files new to the index, so a steady-state search costs one directory listing.
        let mut slot = state.history_index.lock().unwrap_or_else(|p| p.into_inner());
        search_engine::refresh_history_index(&mut slot, &state.data_dir.join("sessions"));
        slot.iter().map(|entry| entry.clone()).collect()
    };
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for root in workspace_roots(state) {
        let mut root_files: Vec<std::path::PathBuf> = Vec::new();
        search_engine::collect_code_files(&root, 0usize, &mut root_files);
        root_files.retain(|path| search_hit_allowed(state, &root, path));
        files.extend(root_files);
    }
    let session_count = snapshot.len();
    let file_count = files.len();
    // The index also reports the message count it covers, so a reader can see that the history answer
    // came from complete transcripts rather than a truncated tail.
    let history_rows: usize = snapshot.iter().map(|entry| entry.rows).sum();
    let scanned = tokio::task::spawn_blocking(
        move || search_engine::search_parallel(&snapshot, &files, pattern)
    ).await;
    match scanned {
        Err(err) => serde_json::json!({
            "ok": false,
            "chatMatches": [],
            "codeMatches": [],
            "note": format!("the parallel scan could not run: {err}")
        }),
        Ok(pair) => {
            let (chat_rows, code_rows) = pair;
            let chat = search_engine::top_k_chat(&chat_rows);
            let code = search_engine::top_k_code(&code_rows);
            let chat_limit = if chat.len() < max { chat.len() } else { max };
            let code_limit = if code.len() < max { code.len() } else { max };
            serde_json::json!({
                "ok": true,
                "scope": "deep",
                "sessions": session_count,
                "historyRows": history_rows,
                "codeFiles": file_count,
                "chatCount": chat_limit,
                "codeCount": code_limit,
                "chatMatches": chat.iter().take(chat_limit).map(|hit| serde_json::json!({
                    "session": hit.session_id,
                    "title": hit.title,
                    "line": hit.line,
                    "text": hit.text
                })).collect::<Vec<Value>>(),
                "codeMatches": code.iter().take(code_limit).map(|hit| serde_json::json!({
                    "file": hit.path,
                    "line": hit.line,
                    "text": hit.text
                })).collect::<Vec<Value>>()
            })
        }
    }
}

/// Native line slice (agent acceleration). The engine reads exactly the lines it asked for instead
/// of pulling a whole file through a shell command, so a read costs one request and one buffer.
pub(crate) const SLICE_MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;
pub(crate) const SLICE_MAX_LINES: usize = 2000;
pub(crate) const SLICE_MAX_CONTENT_CHARS: usize = 200_000;

/// AUDIT3-008: two name shapes the kernel does not treat as files, refused before anything is opened.
/// The DOS device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`) are handed to a
/// driver rather than to NTFS: a "read" of `CON` waits on a console that is not there, and a write to
/// `NUL` reports success while the bytes go nowhere the person can see. A colon inside a name selects
/// an alternate data stream (`notes.txt:hidden`), which is bytes a directory listing never showed and
/// a diff never compared. The rule runs on the shape of the name, not on what exists: a door that
/// asked the kernel first had already opened the device by the time it learned what it opened. A drive
/// prefix (`C:`) is not a stream, so it is the one colon this check lets through.
pub(crate) fn path_shape_refusal(raw: &str) -> Option<&'static str> {
    crate::path_gate::validate_shape(raw).err().map(|_| "the path was refused by the centralized PathGate")
}

/// Check every existing component, including links that canonicalize would otherwise follow.
/// Missing tail components are allowed only for a write target whose parent is still being resolved.
pub(crate) fn path_has_reparse_point(path: &Path, allow_missing: bool) -> bool {
    crate::path_gate::path_has_reparse_point(path, allow_missing)
}

pub(crate) fn canonical_root(root: &Path) -> Option<PathBuf> {
    if path_has_reparse_point(root, false) {
        return None;
    }
    let real = root.canonicalize().ok()?;
    if !real.is_dir() || path_has_reparse_point(&real, false) {
        return None;
    }
    Some(real)
}

/// Canonicalize the nearest existing ancestor and append the missing tail without following a link.
fn canonical_existing_ancestor(path: &Path) -> Option<PathBuf> {
    let mut ancestor = path;
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if path_has_reparse_point(ancestor, true) {
            return None;
        }
        if ancestor.exists() {
            let mut real = ancestor.canonicalize().ok()?;
            for name in tail.iter().rev() {
                real.push(name);
            }
            return Some(real);
        }
        let name = ancestor.file_name()?;
        tail.push(name.to_os_string());
        ancestor = ancestor.parent()?;
    }
}

fn path_in_folder(path: &Path, folder: &Path) -> bool {
    let folder_real = folder.canonicalize().unwrap_or_else(|_| folder.to_path_buf());
    let real = if path.exists() {
        path.canonicalize().ok()
    } else {
        canonical_existing_ancestor(path)
    };
    real.is_some_and(|candidate| crate::path_gate::paths_contained(&folder_real, &candidate))
}

/// Explicit host-wide scope. It still rejects links, streams, devices and non-files.
fn resolve_global_tool_path(root: &Path, raw: &str) -> Option<PathBuf> {
    let gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Workspace).allow_external(true);
    let real = gate.resolve(raw, crate::path_gate::AccessMode::Read).ok()?;
    if protected_workspace_hit(&real).is_some() {
        return None;
    }
    Some(real)
}

pub(crate) fn resolve_state_tool_path(state: &AppState, raw: &str) -> Option<PathBuf> {
    let root = tool_scope_root(state);
    if global_tool_scope(state) {
        resolve_global_tool_path(&root, raw)
    } else {
        let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Workspace).with_data_dir(&state.data_dir);
        gate.resolve(raw, crate::path_gate::AccessMode::Read).ok()
    }
}

fn outside_scope_claim(state: &AppState, raw: &str) -> bool {
    if global_tool_scope(state) {
        return false;
    }
    let root = tool_scope_root(state);
    let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Workspace).with_data_dir(&state.data_dir);
    gate.resolve(raw, crate::path_gate::AccessMode::Write).is_err()
}

/// User-approved attachments may name an absolute file. The general tool resolver never grants that.
pub(crate) fn resolve_attachment_path_in_root(exe_dir: &Path, raw: &str) -> Option<PathBuf> {
    resolve_attachment_path_in_root_with_data(exe_dir, None, raw)
}

pub(crate) fn resolve_attachment_path_in_root_with_data(exe_dir: &Path, data_dir: Option<&Path>, raw: &str) -> Option<PathBuf> {
    let mut gate = crate::path_gate::PathGate::new(exe_dir, crate::path_gate::Scope::Attachment);
    if let Some(data_dir) = data_dir {
        gate = gate.with_data_dir(data_dir);
    }
    let real = gate.resolve(raw, crate::path_gate::AccessMode::Read).ok()?;
    if protected_workspace_hit(&real).is_some() || crate::path_gate::paths_contained(&exe_dir.join("models"), &real) {
        return None;
    }
    Some(real)
}

pub(crate) fn resolve_attachment_path(state: &AppState, raw: &str) -> Option<PathBuf> {
    if let Some(staged) = staged_read_target(raw) {
        return Some(staged);
    }
    resolve_attachment_path_in_root_with_data(&state.exe_dir, Some(&state.data_dir), raw)
}

/// Header reads stay inside the declared model roots, including the read-only release junction.
pub(crate) fn resolve_model_path_in_roots(exe_dir: &Path, data_dir: &Path, raw: &str) -> Option<PathBuf> {
    let mut allowed_roots = crate::compat::models_roots(exe_dir, data_dir);
    allowed_roots.push(exe_dir.join("models"));
    allowed_roots.push(data_dir.join("models"));
    for root in allowed_roots {
        let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Model).with_data_dir(data_dir);
        if let Ok(real) = gate.resolve(raw, crate::path_gate::AccessMode::Read) {
            return Some(real);
        }
    }
    None
}

pub(crate) fn resolve_model_path(state: &AppState, raw: &str) -> Option<PathBuf> {
    resolve_model_path_in_roots(&state.exe_dir, &state.data_dir, raw)
}

/// The offline planner also accepts an explicitly named absolute GGUF outside the catalog roots.
/// Engine-weight launch resolution deliberately uses `resolve_model_path` alone and stays confined;
/// only this dry-run door gets the external-file exception, still behind the full path gate.
pub(crate) fn resolve_plan_model_path(state: &AppState, raw: &str) -> Option<PathBuf> {
    if let Some(path) = resolve_model_path(state, raw) {
        return Some(path);
    }
    if !Path::new(raw).is_absolute() {
        return None;
    }
    let gate = crate::path_gate::PathGate::new(&state.exe_dir, crate::path_gate::Scope::Model)
        .allow_external(true)
        .with_data_dir(&state.data_dir);
    let real = gate.resolve(raw, crate::path_gate::AccessMode::Read).ok()?;
    if protected_workspace_hit(&real).is_some() {
        return None;
    }
    Some(real)
}

/// Where a scoped file tool lives. Normal tools require a relative path below one canonical root.
#[cfg(test)]
pub(crate) fn resolve_tool_path(root: &Path, raw: &str) -> Option<PathBuf> {
    let gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Workspace).require_relative(true);
    gate.resolve(raw, crate::path_gate::AccessMode::Read).ok()
}

/// The components of a path with `.` dropped and `..` folded against what precedes them, without
/// touching the disk. A drive prefix and the root are kept as the first two entries so a fold can
/// never climb above the volume.
#[cfg(test)]
fn folded_components(path: &Path) -> Vec<std::ffi::OsString> {
    let mut out: Vec<std::ffi::OsString> = Vec::new();
    for component in path.components() {
        match component {
            std::path::Component::Prefix(prefix) => out.push(prefix.as_os_str().to_os_string()),
            std::path::Component::RootDir => out.push(std::ffi::OsString::from("\\")),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if out.len() > 2usize {
                    out.pop();
                }
            }
            std::path::Component::Normal(name) => out.push(name.to_os_string()),
        }
    }
    out
}

/// Does this candidate still live under this base once every `..` is folded away? NTFS treats names
/// case-insensitively, so the comparison does too: `..\\..\\WINDOWS` is the same folder as
/// `..\\..\\windows`, and a different spelling is not a way past the rule.
#[cfg(test)]
pub(crate) fn contained_within(base: &Path, candidate: &Path) -> bool {
    let base_parts = folded_components(base);
    let candidate_parts = folded_components(candidate);
    if base_parts.is_empty() || candidate_parts.len() < base_parts.len() {
        return false;
    }
    candidate_parts[..base_parts.len()]
        .iter()
        .zip(base_parts.iter())
        .all(|(held, wanted)| held.to_string_lossy().to_lowercase() == wanted.to_string_lossy().to_lowercase())
}

/// The read-only door for a claim that names the staged attachment folder. It runs before the general
/// resolver so a staged file is reached by this release's own rules: the verbatim `\\?\` prefix the
/// kernel sometimes prepends is dropped first, a name that walks with `..` is refused before the
/// kernel is asked anything, and a junction or symlink on the claim is refused by its own attribute
/// rather than by what it points at. Only then does the containment check confirm the real path the
/// kernel resolved still sits under the staged folder. This door never widens access anywhere else:
/// a claim outside that folder falls back to whatever rule the caller already applies.
pub(crate) fn staged_read_target(raw: &str) -> Option<PathBuf> {
    if !Path::new(raw).is_absolute() {
        return None;
    }
    let gate = crate::path_gate::PathGate::new(&crate::api::staging::staged_root(), crate::path_gate::Scope::Staged);
    let real = gate.resolve(raw, crate::path_gate::AccessMode::Read).ok()?;
    if !crate::api::staging::staged_read_ok(&real) {
        return None;
    }
    Some(real)
}

/// POST /api/tools/read_slice {"path", "start_line", "end_line"}; lines are 1-based and the range
/// is inclusive, so start_line..=end_line. A file over SLICE_MAX_FILE_BYTES, a range that starts
/// below line 1 or ends before it starts, or a span over SLICE_MAX_LINES is answered with a clear
/// reason instead of a stack trace.
/// The short address of one line (D7-6): `42:a3f1`. FNV-1a over the line's own text, printed as four
/// hex digits. A bare line number is not an address - a file full of `}` and blank lines makes every
/// positional range a guess - while the pair names one line and says what it holds, so a range request
/// that lands on a moved file is refused instead of silently editing the wrong span.
pub(crate) fn line_hash(text: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    format!("{:04x}", (hash & 0xffff) as u16)
}

/// The `line:hash` prefix of one line, 1-based like every other line number this door speaks.
pub(crate) fn line_address(line_no: usize, text: &str) -> String {
    format!("{line_no}:{}", line_hash(text))
}

/// Split a `42:a3f1` address into its line number and its hash half.
pub(crate) fn parse_line_hash(address: &str) -> Option<(u64, String)> {
    let (line, hash) = address.split_once(':')?;
    if line.is_empty() || hash.len() != 4 || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some((line.parse::<u64>().ok()?, hash.to_lowercase()))
}

/// Resolve a `42:a3f1..48:9c02` range against the lines of a file (D7-6, the door 7C's multi_edit will
/// use). BOTH ends have to match the line they name, or the answer is a reason: the two anchors are what
/// prove the span is still the one that was read, and editing a stale span is how a `}` lands in the
/// wrong function. A bare line number is never accepted - identical lines make a positional range a guess.
pub(crate) fn hashline_range(lines: &[String], from: &str, to: &str) -> Result<(usize, usize), String> {
    let (start_no, start_hash) = parse_line_hash(from).ok_or(format!("the range start {from} is not a line:hash address like 42:a3f1"))?;
    let (end_no, end_hash) = parse_line_hash(to).ok_or(format!("the range end {to} is not a line:hash address like 48:9c02"))?;
    if start_no < 1 || end_no < 1 {
        return Err("line addresses are 1-based; line 0 does not exist".to_string());
    }
    if end_no < start_no {
        return Err(format!("the range end {to} sits before its start {from}"));
    }
    for (no, want) in [(start_no, start_hash), (end_no, end_hash)] {
        let Some(text) = lines.get((no - 1) as usize) else {
            return Err(format!("line {no} is past the end of a file that holds {} lines", lines.len()));
        };
        if line_hash(text) != want {
            return Err(format!(
                "line {no} no longer holds what the address {no}:{want} names (it now hashes to {}) - the file moved since it was read",
                line_hash(text)
            ));
        }
    }
    Ok(((start_no - 1) as usize, (end_no - 1) as usize))
}

pub(crate) fn read_slice(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(raw) = parsed["path"].as_str() else {
        return (
            serde_json::json!({ "status": "error", "reason": "path is required (relative or absolute)" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let Some(start_line) = parsed["start_line"].as_u64() else {
        return (
            serde_json::json!({ "status": "error", "reason": "start_line is required (1-based)" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let end_line = match parsed["end_line"].as_u64() {
        Some(n) => n,
        None => start_line,
    };
    if start_line < 1 {
        return (
            serde_json::json!({
                "status": "error",
                "reason": "start_line is 1-based; line 0 does not exist"
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    if end_line < start_line {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("end_line {end_line} is before start_line {start_line}")
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    let span = end_line - start_line + 1;
    // D7-6: the slice arrives addressed. Every line is printed as `42:a3f1 | text`, so a reader can point
    // at a line it has actually seen - by number AND by what that line holds - instead of quoting it or
    // guessing a position. A caller that wants the bare text says so with `hashlines: false`.
    let hashlines = parsed["hashlines"].as_bool().unwrap_or(true);
    if span > SLICE_MAX_LINES as u64 {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("the range spans {span} lines; a slice is capped at {SLICE_MAX_LINES} lines")
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    // A claim that names the staged attachment folder is resolved by this release's own door first, so
    // a staged file keeps its containment proof and the verbatim prefix stays out of what is echoed back.
    if let Some(reason) = path_shape_refusal(raw) {
        return (serde_json::json!({ "status": "error", "reason": reason }), StatusCode::FORBIDDEN);
    }
    let staged = staged_read_target(raw);
    let scope_root = tool_scope_root(state);
    if staged.is_none() && outside_scope_claim(state, raw) {
        return (
            serde_json::json!({ "status": "error", "reason": format!("{} is outside the tool scope root {}; the claim was refused", raw, scope_root.display()) }),
            StatusCode::FORBIDDEN,
        );
    }
    let resolved: Option<PathBuf> = if staged.is_some() { staged } else { resolve_state_tool_path(state, raw) };
    let Some(path) = resolved else {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("no file at {raw} (tried {} and its parent)", scope_root.display())
            }),
            StatusCode::NOT_FOUND,
        );
    };
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if size > SLICE_MAX_FILE_BYTES {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("{} is {size} bytes; a slice is capped at {SLICE_MAX_FILE_BYTES} bytes", path.display())
            }),
            StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST),
        );
    }
    // D7-6: a caller that was shown `42:a3f1 | ...` can name the window it is asking for as well as the
    // positions. Both addresses are checked against the file as it stands now; a mismatch is a refusal
    // with the reason, never a shifted answer handed back as if it were the one that was requested.
    if let (Some(from), Some(to)) = (parsed["start_line_hash"].as_str(), parsed["end_line_hash"].as_str()) {
        let whole = std::fs::read_to_string(&path).unwrap_or_default();
        let lines: Vec<String> = whole.lines().map(String::from).collect();
        if let Err(reason) = hashline_range(&lines, from, to) {
            return (
                serde_json::json!({ "status": "error", "reason": reason }),
                StatusCode::BAD_REQUEST,
            );
        }
    }
    let file = match std::fs::File::open(&path) {
        Ok(handle) => handle,
        Err(e) => {
            // The file resolved a moment ago but cannot be opened: it is gone or unreadable. A
            // vanished file must not stay in the watch map, or a later read of a recreated file
            // would report the old stamp as somebody else's edit.
            note_delete(state, &path);
            return (
                serde_json::json!({ "status": "error", "reason": format!("cannot open {}: {e}", path.display()) }),
                StatusCode::NOT_FOUND,
            );
        }
    };
    use std::io::BufRead;
    // Phase 9, item 5: a spooled command output is paged per call. The whole log sits on disk and every
    // line is reachable by range, but one read must not put a megabyte back into the prompt.
    let page_cap = if path
        .file_name()
        .map(|name| name.to_string_lossy().starts_with("tool-spool-"))
        .unwrap_or(false)
    {
        TOOLS_SPOOL_PAGE_CHARS
    } else {
        SLICE_MAX_CONTENT_CHARS
    };
    let mut content = String::new();
    let mut total_lines = 0usize;
    let mut actual_end = 0usize;
    let mut cut = false;
    for (index, line) in std::io::BufReader::new(file).lines().enumerate() {
        let Ok(text) = line else {
            return (
                serde_json::json!({
                    "status": "error",
                    "reason": format!("{} is not UTF-8 text at line {}", path.display(), index + 1)
                }),
                StatusCode::BAD_REQUEST,
            );
        };
        total_lines = index + 1;
        if cut || total_lines < start_line as usize || total_lines > end_line as usize {
            continue;
        }
        let rendered = if hashlines {
            format!("{} | {}", line_address(total_lines, &text), text)
        } else {
            text
        };
        // The budget counts what is actually handed over, address prefix included: a page measured on
        // the bare text would still arrive oversized once every line is addressed.
        let extra = rendered.chars().count() + if content.is_empty() { 0 } else { 1 };
        if content.chars().count() + extra > page_cap {
            cut = true;
            continue;
        }
        if !content.is_empty() {
            content.push('\n');
        }
        content.push_str(&rendered);
        actual_end = total_lines;
    }
    // The session read ledger (Stage 4B.1): the same span of the same file at the same modification
    // time is text this session already had in hand, so the flag says "repeat" and a caller that keeps
    // asking for it can stop instead of paying the read again.
    let warn = note_read(state, &path);
    let stamp_now = match stamp_of(&path) { Some(at) => stamp_seconds(at), None => 0 };
    let repeat_key = format!("{raw}:{start_line}-{actual_end}");
    let repeat_seen = match super::turn_context_value(&parsed) {
        Some((session_id, _turn_id)) => crate::router::smart_route::note_read_now(state, &session_id, repeat_key, stamp_now),
        None => false,
    };
    // `changed` is read before the warning is moved into the reply, so the flag and the text describe
    // the same observation.
    let changed = warn.is_some();
    // `outline: true` maps the file: every brace block with the line it opens and closes on. The map
    // is built from the whole file, so it stays correct when the slice itself is a narrow window.
    let outline = if parsed["outline"].as_bool() == Some(true) {
        match std::fs::read(&path) {
            Ok(bytes) if bytes.len() as u64 <= OUTLINE_MAX_FILE_BYTES => {
                Value::Array(file_outline(&String::from_utf8_lossy(&bytes)))
            }
            Ok(bytes) => Value::String(format!("outline skipped: {} bytes is over the {OUTLINE_MAX_FILE_BYTES} byte outline cap", bytes.len())),
            Err(err) => Value::String(format!("outline could not be read: {err}")),
        }
    } else {
        Value::Null
    };
    (
        serde_json::json!({
            "status": "ok",
            "path": raw,
            "resolved": display_path(&path),
            "start_line": start_line,
            "end_line": actual_end,
            "total_lines": total_lines,
            "content": content,
            "cut": cut,
            "outline": outline,
            "warning": warn.unwrap_or_default(),
            "changed": changed,
            "repeat_seen": repeat_seen
        }),
        StatusCode::OK,
    )
}

/// The largest number of spans one `multi_edit` request may carry. A door that takes an unbounded list
/// lets a single request hold a whole file's worth of anchors in memory and refuse nothing at the end;
/// 32 is more spans than one turn ever names, and a caller that needs more sends a second request.
pub(crate) const MULTI_EDIT_MAX_EDITS: usize = 32;
/// The largest replacement text one span may carry, in characters. The file cap already bounds the whole
/// document; this bounds one edit, so a runaway generation is refused before it is written.
pub(crate) const MULTI_EDIT_MAX_TEXT_CHARS: usize = 200_000;

/// One edit resolved against a snapshot of the file: the 0-based inclusive span it replaces and the lines
/// that take its place. An empty `lines` is a deletion, which is what an address pair naming a block with
/// `text: ""` means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SpanEdit {
    pub start: usize,
    pub end: usize,
    pub lines: Vec<String>,
}

/// Resolve the Hashline form of one edit: `start_line_hash` and `end_line_hash` must both be `line:hash`
/// addresses, and both anchors must still name the line they point at in this snapshot. A bare
/// `start_line` / `end_line` pair is refused here rather than guessed at: repeated lines (`}`, `)`, blank
/// lines) make a positional range a silent guess about which occurrence was meant.
pub(crate) fn resolve_hashline_edit(lines: &[String], edit: &Value) -> Result<SpanEdit, String> {
    if edit["start_line"].is_number() || edit["end_line"].is_number() {
        return Err("multi_edit addresses spans by line:hash pairs (start_line_hash / end_line_hash); a bare line number is refused because identical lines make a positional range a guess".to_string());
    }
    let from = edit["start_line_hash"].as_str().ok_or("each edit needs start_line_hash and end_line_hash as line:hash addresses like 42:a3f1")?;
    let to = edit["end_line_hash"].as_str().ok_or("each edit needs start_line_hash and end_line_hash as line:hash addresses like 42:a3f1")?;
    let (start, end) = hashline_range_drift(lines, from, to)?;
    let text = match &edit["text"] {
        Value::Null => "",
        Value::String(body) => body.as_str(),
        _ => return Err(format!("the replacement text of the span {from}..{to} must be a string")),
    };
    if text.chars().count() > MULTI_EDIT_MAX_TEXT_CHARS {
        return Err(format!(
            "the replacement text of the span {from}..{to} is {} characters; one edit is capped at {MULTI_EDIT_MAX_TEXT_CHARS}",
            text.chars().count()
        ));
    }
    Ok(SpanEdit { start, end, lines: text.lines().map(String::from).collect() })
}

/// How far from the named line an anchor may be found and still accepted: a clean insertion of a
/// few lines above the span moves the whole file, and re-reading it to re-anchor is a tax the
/// hash exists to cancel. Twenty-five lines is the window; past it the file moved more than an
/// edit did, and the caller should look again.
pub(crate) const HASHLINE_DRIFT_WINDOW: i64 = 25;

/// The drift-aware range resolution. The exact lines answer first (the ordinary case, and the
/// strict rule). When they do not, the pair is searched ONLY inside a +/-25 line window around the
/// named start, and only at the SAME distance the two anchors had when they were read: content
/// that shifted cleanly still matches hash for hash, while a content change fails both halves.
/// A pair that matches at more than one offset is refused - common lines like `}` collide by
/// design, and the pair plus its uniqueness is what tells this span from that one.
pub(crate) fn hashline_range_drift(lines: &[String], from: &str, to: &str) -> Result<(usize, usize), String> {
    let (start_no, start_hash) = parse_line_hash(from).ok_or(format!("the range start {from} is not a line:hash address like 42:a3f1"))?;
    let (end_no, end_hash) = parse_line_hash(to).ok_or(format!("the range end {to} is not a line:hash address like 48:9c02"))?;
    if start_no < 1 || end_no < 1 {
        return Err("line addresses are 1-based; line 0 does not exist".to_string());
    }
    if end_no < start_no {
        return Err(format!("the range end {to} sits before its start {from}"));
    }
    let distance = (end_no - start_no) as usize;
    // The strict answer first: both anchors exactly where they were named.
    let base = (start_no as i64 - 1).max(0) as usize;
    let pair_matches = |offset: usize| -> bool {
        match (lines.get(offset), lines.get(offset + distance)) {
            (Some(head), Some(tail)) => line_hash(head) == start_hash && line_hash(tail) == end_hash,
            _ => false,
        }
    };
    if pair_matches(base) {
        return Ok((base, base + distance));
    }
    // The drift window: every offset whose pair matches, counted so ambiguity can be refused.
    let low = (base as i64 - HASHLINE_DRIFT_WINDOW).max(0) as usize;
    let high = ((base as i64) + HASHLINE_DRIFT_WINDOW).min(lines.len().saturating_sub(1) as i64) as usize;
    let mut found: Vec<usize> = Vec::new();
    for offset in low..=high {
        if offset == base {
            continue;
        }
        if pair_matches(offset) {
            found.push(offset);
        }
    }
    match found.len() {
        0 => {
            // Fall back to the strict refusal so the message names which half broke.
            hashline_range(lines, from, to)
        }
        1 => Ok((found[0], found[0] + distance)),
        many => Err(format!(
            "the span {from}..{to} matches {many} places inside the +/-{HASHLINE_DRIFT_WINDOW} drift window; the pair is not unique, so no span is edited - re-read the file and aim again"
        )),
    }
}

/// Resolve the backward-compatible form: one exact substring that has to appear exactly once. Zero
/// matches is a refusal naming the fact, and more than one is a refusal too - replacing the first of two
/// identical blocks is the same silent wrong-span mistake the address pair exists to prevent.
pub(crate) fn resolve_literal_edit(whole: &str, old: &str, new: &str) -> Result<SpanEdit, String> {
    if old.is_empty() {
        return Err("old_string is empty; name the text to replace, or use a line:hash span".to_string());
    }
    let hits = whole.matches(old).count();
    let shown: String = old.chars().take(80).collect();
    if hits == 0 {
        return Err(format!("old_string ({shown:?}) does not appear in this file"));
    }
    if hits > 1 {
        return Err(format!(
            "old_string appears {hits} times; an ambiguous literal is refused - widen it until it is unique, or address the span with line:hash pairs"
        ));
    }
    let at = whole.find(old).unwrap_or(0);
    // The span is expressed in lines, so both forms end up in the same all-or-nothing apply step. A
    // literal that starts or ends mid-line replaces the whole lines it touches: this door edits a text
    // file by line, and a partial-line splice would rewrite characters nobody named. `start_line` is a
    // count of the lines before the match, so a literal on the first line counts zero - and subtracting
    // one from that without saturating underflowed a usize and panicked the request (found by the live
    // stand on 2026-11-25: editing the first line of a file answered "the handler panicked").
    let start_line = whole[..at].lines().count();
    let end_line = start_line + old.split('\n').count().saturating_sub(1);
    Ok(SpanEdit { start: start_line.saturating_sub(1), end: end_line.saturating_sub(1), lines: new.lines().map(String::from).collect() })
}

/// Apply every span to a copy of the snapshot, highest span first so the earlier indices stay valid.
/// Overlapping spans are refused before anything is touched: two edits claiming one line have no
/// all-or-nothing meaning.
pub(crate) fn apply_span_edits(lines: &[String], edits: &[SpanEdit]) -> Result<Vec<String>, String> {
    let mut ordered: Vec<&SpanEdit> = edits.iter().collect();
    ordered.sort_by_key(|edit| edit.start);
    for pair in ordered.windows(2) {
        if pair[1].start <= pair[0].end {
            return Err(format!(
                "the span starting at line {} overlaps the span {}..{}; one line may be claimed by one edit",
                pair[1].start + 1,
                pair[0].start + 1,
                pair[0].end + 1
            ));
        }
    }
    let mut out = lines.to_vec();
    for edit in ordered.iter().rev() {
        out.splice(edit.start..=edit.end, edit.lines.iter().cloned());
    }
    Ok(out)
}

/// The unified-diff body of the change, built from the spans themselves rather than from a guessed
/// minimum edit script: the door knows exactly which lines it replaced, and a card showing a hunk it did
/// not apply would be worse than no card at all. Three lines of context per hunk, clamped so two hunks
/// never print the same context line twice, `@@` headers whose counts describe the lines actually
/// emitted, and the added / removed totals the transcript card prints beside the file name.
pub(crate) fn span_diff(before: &[String], edits: &[SpanEdit]) -> (String, usize, usize) {
    let mut ordered: Vec<&SpanEdit> = edits.iter().collect();
    ordered.sort_by_key(|edit| edit.start);
    const CONTEXT: usize = 3;
    let mut text = String::new();
    let mut adds = 0usize;
    let mut dels = 0usize;
    // Where each original span lands in the rewritten file: every earlier edit shifted it by its own
    // length difference, which is what the `+` half of the header has to name.
    let mut shift = 0isize;
    // The last original line already printed, so the next hunk starts after it instead of repeating it.
    let mut printed_through: Option<usize> = None;
    for edit in ordered {
        let from = match printed_through {
            Some(prev) => (prev + 1).max(edit.start.saturating_sub(CONTEXT)),
            None => edit.start.saturating_sub(CONTEXT),
        };
        let to = (edit.end + CONTEXT).min(before.len().saturating_sub(1));
        let head: Vec<&String> = before.iter().take(edit.start).skip(from).collect();
        let tail: Vec<&String> = if edit.end < to { before[(edit.end + 1)..=to].iter().collect() } else { Vec::new() };
        let removed = edit.end - edit.start + 1;
        text.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            from + 1,
            head.len() + removed + tail.len(),
            (from as isize + shift + 1).max(1),
            head.len() + edit.lines.len() + tail.len()
        ));
        for line in head.iter() {
            text.push_str(&format!(" {line}\n"));
        }
        for line in &before[edit.start..=edit.end] {
            text.push_str(&format!("-{line}\n"));
            dels += 1;
        }
        for line in &edit.lines {
            text.push_str(&format!("+{line}\n"));
            adds += 1;
        }
        for line in tail.iter() {
            text.push_str(&format!(" {line}\n"));
        }
        shift += edit.lines.len() as isize - removed as isize;
        printed_through = Some(to);
    }
    (text, adds, dels)
}

/// POST /api/tools/multi_edit {"path", "edits": [{"start_line_hash","end_line_hash","text"}, ...]} or the
/// single backward-compatible form {"path", "old_string", "new_string"}, or the Package 2 batch form
/// {"files": [{"path", "edits"|"old_string"/"new_string"}, ...]}.
///
/// D7-6's second half: the addressing `read_slice` prints is only worth having if a write can be aimed
/// with it. Every edit is validated against ONE snapshot of the file, the whole set is applied to a copy,
/// and the copy goes to disk through the same temp-plus-sync-all-plus-rename path every other write in
/// this host uses - so a refusal at any step leaves the original bytes untouched, and a crash mid-write
/// leaves either the old file or the new one, never half of each. A request that mixes the two spellings
/// is refused rather than resolved by precedence: a caller that half-understood the door should learn
/// that, not have part of its intent applied.
///
/// The batch form is one transaction: files apply in order, and if any one of them fails its gates or
/// its anchors, every file already written IN THIS BATCH goes back to the bytes this request found.
/// The per-turn CoW buffer still keeps the turn-start snapshot for `undo_edit`; the batch snapshot is
/// narrower on purpose - rolling a batch back must not undo edits from before the batch.
pub(crate) fn multi_edit(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let _txn = state.cow_txn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let refusal = |reason: String, code: StatusCode| (serde_json::json!({ "status": "error", "reason": reason }), code);
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => return refusal(format!("body is not json: {e}"), StatusCode::BAD_REQUEST),
    };
    if parsed["files"].is_array() {
        let items = parsed["files"].as_array().cloned().unwrap_or_default();
        if items.is_empty() {
            return refusal("files is empty; there is nothing to apply".to_string(), StatusCode::BAD_REQUEST);
        }
        if items.len() > MULTI_EDIT_MAX_EDITS {
            return refusal(format!("{} files in one batch; the cap is {MULTI_EDIT_MAX_EDITS}", items.len()), StatusCode::BAD_REQUEST);
        }
        // Validate every path before the first write. A later denied target must not cause a
        // write/rollback cycle: the batch is refused up front with no partial application.
        let batch_root = tool_scope_root(state);
        let batch_gate = crate::path_gate::PathGate::new(&batch_root, crate::path_gate::Scope::Workspace)
            .allow_external(global_tool_scope(state))
            .with_data_dir(&state.data_dir);
        for (index, item) in items.iter().enumerate() {
            let raw = item["path"].as_str().filter(|text| !text.trim().is_empty());
            let Some(raw) = raw else {
                return refusal(format!("batch file {} has no usable path", index + 1), StatusCode::BAD_REQUEST);
            };
            if resolve_state_tool_path(state, raw).is_none() || write_target_with_gate(&batch_gate, raw).is_none() {
                return refusal(format!("batch file {} of {} was refused by PathGate before any write", index + 1, items.len()), StatusCode::FORBIDDEN);
            }
        }
        let allow_empty = parsed["allow_empty"].as_bool().unwrap_or(false);
        // (ledger key, real path, bytes as this batch found them, whether the file existed). The
        // `existed` flag is kept apart from `bytes` on purpose: a file over the snapshot cap has
        // `bytes == None` just like a file that did not exist, but rolling back must NEVER delete an
        // existing file it merely could not snapshot - only one this batch actually created.
        let mut pre: Vec<(String, PathBuf, Option<Vec<u8>>, bool)> = Vec::new();
        let mut done: Vec<Value> = Vec::new();
        for (index, item) in items.iter().enumerate() {
            let mut item = item.clone();
            if allow_empty && item["allow_empty"].is_null() {
                item["allow_empty"] = Value::Bool(true);
            }
            if let Some(raw) = item["path"].as_str() {
                if let Some(path) = resolve_state_tool_path(state, raw) {
                    let key = crate::win::path_key(&path);
                    if !pre.iter().any(|(held, _, _, _)| *held == key) {
                        let existed = path.is_file();
                        let bytes = std::fs::read(&path).ok().filter(|data| (data.len() as u64) <= COW_MAX_FILE_BYTES);
                        pre.push((key, path, bytes, existed));
                    }
                }
            }
            let (answer, _code) = multi_edit_file(state, &item);
            if answer["status"].as_str() == Some("ok") {
                done.push(answer);
                continue;
            }
            let reason = answer["reason"].as_str().unwrap_or("the edit was refused").to_string();
            let mut rolled_back: Vec<String> = Vec::new();
            let mut rollback_failures: Vec<String> = Vec::new();
            for (_, path, bytes, existed) in pre.iter() {
                let shown = display_path(path);
                match bytes {
                    Some(data) => match restore_bytes(path, data) {
                        Ok(()) => rolled_back.push(shown),
                        Err(why) => rollback_failures.push(format!("{shown}: {why}")),
                    },
                    None => {
                        // No snapshot: either the file was too large to hold (leave it - never delete
                        // what this batch did not create) or it did not exist and this batch made it.
                        if !*existed && path.is_file() {
                            match std::fs::remove_file(path) {
                                Ok(()) => rolled_back.push(format!("{shown} (created by this batch, removed)")),
                                Err(why) => rollback_failures.push(format!("{shown}: the created file could not be removed ({why})")),
                            }
                        } else if !*existed {
                            // Did not exist and was never created: nothing to roll back.
                        } else {
                            rollback_failures.push(format!("{shown}: over the snapshot cap, left as this batch left it"));
                        }
                    }
                }
            }
            for shown in rolled_back.iter() {
                let bare = shown.split(" (").next().unwrap_or(shown);
                let path = PathBuf::from(bare);
                if path.is_file() {
                    note_write(state, &path);
                } else {
                    note_delete(state, &path);
                }
            }
            return (
                serde_json::json!({
                    "status": "error",
                    "reason": format!("batch file {} of {} refused: {reason}", index + 1, items.len()),
                    "rolledBack": rolled_back,
                    "rollbackFailures": rollback_failures,
                    "appliedBeforeFailure": done,
                }),
                StatusCode::BAD_REQUEST,
            );
        }
        return (
            serde_json::json!({
                "status": "ok",
                "batch": true,
                "filesApplied": done.len(),
                "results": done,
            }),
            StatusCode::OK,
        );
    }
    multi_edit_file(state, &parsed)
}

fn multi_edit_file(state: &AppState, parsed: &Value) -> (Value, StatusCode) {
    let refusal = |reason: String, code: StatusCode| (serde_json::json!({ "status": "error", "reason": reason }), code);
    let raw = match parsed["path"].as_str() {
        Some(text) if !text.trim().is_empty() => text.to_string(),
        _ => return refusal("path is required (relative or absolute)".to_string(), StatusCode::BAD_REQUEST),
    };
    let has_hashline = parsed["edits"].is_array();
    let has_literal = parsed["old_string"].is_string() || parsed["new_string"].is_string();
    if has_hashline && has_literal {
        return refusal(
            "a multi_edit request carries one spelling: {\"edits\": [...]} addressed by line:hash pairs, or {\"old_string\", \"new_string\"} - never both".to_string(),
            StatusCode::BAD_REQUEST,
        );
    }
    if !has_hashline && !has_literal {
        return refusal(
            "nothing to do: send {\"edits\": [{\"start_line_hash\",\"end_line_hash\",\"text\"}, ...]} or {\"old_string\", \"new_string\"}".to_string(),
            StatusCode::BAD_REQUEST,
        );
    }
    if let Some(reason) = path_shape_refusal(raw.as_str()) {
        return refusal(reason.to_string(), StatusCode::FORBIDDEN);
    }
    let scope_root = tool_scope_root(state);
    if outside_scope_claim(state, raw.as_str()) {
        return refusal(format!("{} is outside the tool scope root {}; the claim was refused", raw, scope_root.display()), StatusCode::FORBIDDEN);
    }
    let Some(path) = resolve_state_tool_path(state, raw.as_str()) else {
        return refusal(format!("no file at {raw} (tried {} and its parent)", scope_root.display()), StatusCode::NOT_FOUND);
    };
    // A write is a wider door than a read, so it carries the scope rule the command runner already
    // enforces: inside the tool scope root unless the host itself opened the scope, and never into
    // the model folder, which this release treats as read-only at every other layer too.
    if path_in_folder(&path, &state.exe_dir.join("models")) {
        return refusal(format!("{} is inside the read-only model folder", path.display()), StatusCode::FORBIDDEN);
    }
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if size > SLICE_MAX_FILE_BYTES {
        return refusal(format!("{} is {size} bytes; an edit is capped at {SLICE_MAX_FILE_BYTES} bytes", path.display()), StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST));
    }
    let whole = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => return refusal(format!("cannot read {}: {err}", path.display()), StatusCode::NOT_FOUND),
    };
    // Read-Before-Write (the phase gate): an existing file nobody read this epoch is edited blind.
    // The hash anchors prove the SPAN; this proves the model has seen the FILE.
    if !has_been_read(state, &path) {
        return refusal(format!(
            "read-before-write: {} has not been read in this session; call read_slice on it first, then aim the edit at the line:hash addresses it prints",
            display_path(&path)
        ), StatusCode::FORBIDDEN);
    }
    // The CoW snapshot rides before the first byte moves: the bytes as this turn found them, so a
    // failed batch or a next-turn `undo_edit` can put them back.
    let cow_note = cow_snapshot_unlocked(state, &path);
    let allow_empty = parsed["allow_empty"].as_bool().unwrap_or(false);
    // The snapshot every edit is validated against, and the line ending the file actually uses. `lines()`
    // drops the carriage return of a CRLF file, so a rewrite that rejoined with bare newlines would
    // silently rewrite every line of a Windows text file; the ending is detected and put back.
    let lines: Vec<String> = whole.lines().map(String::from).collect();
    let crlf = whole.contains("\r\n");
    let ends_with_newline = whole.ends_with('\n');
    let edits: Vec<SpanEdit> = if has_hashline {
        let list = parsed["edits"].as_array().cloned().unwrap_or_default();
        if list.is_empty() {
            return refusal("edits is empty; there is nothing to apply".to_string(), StatusCode::BAD_REQUEST);
        }
        if list.len() > MULTI_EDIT_MAX_EDITS {
            return refusal(format!("{} edits in one request; the cap is {MULTI_EDIT_MAX_EDITS}", list.len()), StatusCode::BAD_REQUEST);
        }
        let mut resolved: Vec<SpanEdit> = Vec::with_capacity(list.len());
        for (index, edit) in list.iter().enumerate() {
            match resolve_hashline_edit(&lines, edit) {
                Ok(span) => resolved.push(span),
                Err(reason) => return refusal(format!("edit {} refused: {reason}", index + 1), StatusCode::BAD_REQUEST),
            }
        }
        resolved
    } else {
        let old = parsed["old_string"].as_str().unwrap_or("");
        let new = parsed["new_string"].as_str().unwrap_or("");
        match resolve_literal_edit(whole.as_str(), old, new) {
            Ok(span) => vec![span],
            Err(reason) => return refusal(reason, StatusCode::BAD_REQUEST),
        }
    };
    let after = match apply_span_edits(&lines, &edits) {
        Ok(built) => built,
        Err(reason) => return refusal(reason, StatusCode::BAD_REQUEST),
    };
    let (diff, adds, dels) = span_diff(&lines, &edits);
    let joined = if crlf {
        after.iter().map(|line| format!("{line}\r")).collect::<Vec<String>>().join("\n")
    } else {
        after.join("\n")
    };
    let text = if ends_with_newline && !joined.is_empty() { format!("{joined}\n") } else { joined };
    // Phase 9, item 4: a byte-order mark inside a source file is invisible to the model that wrote it
    // and fatal to what reads the file next - rustc reports it as an unexpected character, and a shell
    // reads it into the first command name. The door drops one the edit carried, then reads the file back
    // so the answer states what is really on disk rather than what this function meant to write.
    let (text, bom_stripped) = match text.strip_prefix('\u{feff}') {
        Some(rest) => (rest.to_string(), true),
        None => (text, false),
    };
    // The pre-write invariant checks run against the bytes about to move and the snapshot read a few
    // lines above: blanking, BOM, delimiter balance that may not worsen, CJK, !important growth in
    // custom CSS, JSON well-formedness, HTML tag closure. A refusal here never touches disk.
    let gate_refusals = pre_write_refusals(&path, &whole, &text, allow_empty);
    if !gate_refusals.is_empty() {
        return refusal(format!("the edit is refused before the write: {}", gate_refusals.join("; ")), StatusCode::BAD_REQUEST);
    }
    if let Err(reason) = crate::compat::atomic_write_file(&path, &text) {
        // The durable path removes its own temp file on failure, so the original is still the only
        // version of this file on disk.
        return refusal(format!("the write was refused and the original is untouched: {reason}"), StatusCode::INTERNAL_SERVER_ERROR);
    }
    cow_note_written(state, &path, text.as_bytes());
    let (encoding, encoding_note) = verify_text_file(&path);
    // The watch ledger records that this host changed the file, so a later read reports its own edit
    // rather than somebody else's.
    note_write(state, &path);
    // The blast radius: if this edit moved a public signature or an HTTP route, the call sites
    // across the workspace ride back in the same answer - the model learns them now, not one
    // compiler error at a time.
    let impact = crate::api::ast_api::signature_impact(&state.exe_dir, &whole, &text, &path);
    let mut note = impact.as_ref().and_then(|v| v["note"].as_str()).unwrap_or("").to_string();
    if let Some(cow) = cow_note.as_deref() {
        if !note.is_empty() {
            note.push(' ');
        }
        note.push_str(cow);
    }
    (
        serde_json::json!({
            "status": "ok",
            "path": raw,
            "resolved": display_path(&path),
            "editsApplied": edits.len(),
            "adds": adds,
            "dels": dels,
            "diff": diff,
            "linesBefore": lines.len(),
            "linesAfter": after.len(),
            "lineEnding": if crlf { "crlf" } else { "lf" },
            "encoding": encoding,
            "bomStripped": bom_stripped,
            "encodingNote": encoding_note,
            "signatureImpact": impact.unwrap_or(Value::Null),
            "note": note
        }),
        StatusCode::OK,
    )
}

/// Where a whole-file write lands. `resolve_tool_path` only ever names an existing file, and the
/// shape a model reaches for first - "write this file" - often names one that does not exist yet.
/// The same lexical folding the read doors use still applies: a relative name is joined onto the
/// release root (then the folder carrying it), kept only while it stays inside that base, and the
/// parent has to be a real folder, so a mistyped directory is a refusal that names it instead of a
/// folder a model invented.
fn write_target_with_gate(gate: &crate::path_gate::PathGate, raw: &str) -> Option<PathBuf> {
    let real = gate.resolve(raw, crate::path_gate::AccessMode::Write).ok()?;
    if !real.parent().is_some_and(|parent| parent.is_dir()) {
        return None;
    }
    if std::fs::symlink_metadata(&real).is_ok_and(|meta| !meta.is_file()) {
        return None;
    }
    Some(real)
}

fn resolve_write_target_mode(root: &Path, raw: &str, global: bool) -> Option<PathBuf> {
    let gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Workspace)
        .allow_external(global)
        .require_relative(!global);
    write_target_with_gate(&gate, raw)
}

#[cfg(test)]
pub(crate) fn resolve_write_target(root: &Path, raw: &str) -> Option<PathBuf> {
    resolve_write_target_mode(root, raw, false)
}

pub(crate) fn resolve_state_write_target(state: &AppState, raw: &str) -> Option<PathBuf> {
    let root = tool_scope_root(state);
    if global_tool_scope(state) {
        resolve_write_target_mode(&root, raw, true)
    } else {
        let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Workspace).with_data_dir(&state.data_dir);
        write_target_with_gate(&gate, raw)
    }
}

/// POST /api/tools/write_file {"path", "content"}: create or replace a whole text file. The loop
/// needed this door because `multi_edit` only rewrites a file that already exists and only through a
/// span it can name, so the most common model intent had no path to the disk and the verification
/// gate watched a ledger nothing could fill. Everything else is the contract the edit door already
/// keeps: the shape rule, the scope rule, the read-only model folder, the transactional write that
/// leaves the original bytes in place when it fails, the encoding read-back, and the same answer
/// shape (`path`, `diff`, `adds`, `dels`, `editsApplied`) the edit card and the run ledger read.
pub(crate) fn write_file(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let _txn = state.cow_txn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let refusal = |reason: String, code: StatusCode| (serde_json::json!({ "status": "error", "reason": reason }), code);
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => return refusal(format!("body is not json: {e}"), StatusCode::BAD_REQUEST),
    };
    let raw = match parsed["path"].as_str() {
        Some(text) if !text.trim().is_empty() => text.to_string(),
        _ => return refusal("path is required (relative or absolute)".to_string(), StatusCode::BAD_REQUEST),
    };
    let content = match parsed["content"].as_str() {
        Some(text) => text.to_string(),
        None => return refusal(
            "content is required as a string; to change part of a file send old_string/new_string or edits to /api/tools/multi_edit".to_string(),
            StatusCode::BAD_REQUEST,
        ),
    };
    if content.chars().count() > MULTI_EDIT_MAX_TEXT_CHARS {
        return refusal(
            format!("{} characters; one write is capped at {MULTI_EDIT_MAX_TEXT_CHARS}", content.chars().count()),
            StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST),
        );
    }
    if let Some(reason) = path_shape_refusal(raw.as_str()) {
        return refusal(reason.to_string(), StatusCode::FORBIDDEN);
    }
    let scope_root = tool_scope_root(state);
    if outside_scope_claim(state, raw.as_str()) {
        return refusal(format!("{} is outside the tool scope root {}; the claim was refused", raw, scope_root.display()), StatusCode::FORBIDDEN);
    }
    let path = match resolve_state_write_target(state, raw.as_str()) {
        Some(target) => target,
        None => return refusal(
            format!("{raw} cannot be written: it escapes the tool scope root {}, or its folder does not exist", scope_root.display()),
            StatusCode::NOT_FOUND,
        ),
    };
    if path_in_folder(&path, &state.exe_dir.join("models")) {
        return refusal(format!("{} is inside the read-only model folder", path.display()), StatusCode::FORBIDDEN);
    }
    let whole = std::fs::read_to_string(&path).unwrap_or_default();
    let existed = path.is_file();
    // Read-Before-Write (the phase gate): replacing an existing file nobody read is the same blind
    // edit the span door refuses. A file this host wrote itself counts as read (note_write marks
    // the ledger), so a rewrite of one's own fresh file stays one call.
    if existed && !has_been_read(state, &path) {
        return refusal(format!(
            "read-before-write: {} exists and has not been read in this session; call read_slice on it first, or write a name that does not exist yet",
            display_path(&path)
        ), StatusCode::FORBIDDEN);
    }
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if size > SLICE_MAX_FILE_BYTES {
        return refusal(format!("{} is {size} bytes; a write is capped at {SLICE_MAX_FILE_BYTES} bytes", path.display()), StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST));
    }
    let cow_note = cow_snapshot_unlocked(state, &path);
    let allow_empty = parsed["allow_empty"].as_bool().unwrap_or(false);
    let lines: Vec<String> = whole.lines().map(String::from).collect();
    let crlf = whole.contains("\r\n") || (!existed && content.contains("\r\n"));
    let new_lines: Vec<String> = content.lines().map(String::from).collect();
    let (after, diff, adds, dels) = if !existed {
        let shown: String = new_lines
            .iter()
            .take(200)
            .map(|line| format!("+{line}\n"))
            .collect::<Vec<String>>()
            .join("");
        (new_lines.clone(), format!("--- /dev/null\n+++ b/{raw}\n{shown}"), new_lines.len(), 0usize)
    } else {
        let span = SpanEdit { start: 0, end: lines.len().saturating_sub(1), lines: new_lines.clone() };
        let built = match apply_span_edits(&lines, &[span.clone()]) {
            Ok(built) => built,
            Err(reason) => return refusal(reason, StatusCode::BAD_REQUEST),
        };
        let (diff, adds, dels) = span_diff(&lines, &[span]);
        (built, diff, adds, dels)
    };
    let joined = if crlf {
        after.iter().map(|line| format!("{line}\r")).collect::<Vec<String>>().join("\n")
    } else {
        after.join("\n")
    };
    let ends_with_newline = existed.then(|| whole.ends_with('\n')).unwrap_or(true);
    let text = if ends_with_newline && !joined.is_empty() { format!("{joined}\n") } else { joined };
    // The same BOM rule the span door keeps: the mark is dropped on the way in, never written.
    let (text, bom_stripped) = match text.strip_prefix('\u{feff}') {
        Some(rest) => (rest.to_string(), true),
        None => (text, false),
    };
    if let Some(parent) = path.parent() {
        if let Err(err) = std::fs::create_dir_all(parent) {
            return refusal(format!("cannot open {}: {err}", parent.display()), StatusCode::INTERNAL_SERVER_ERROR);
        }
    }
    // The pre-write invariant checks, identical gates to the span door, run before a byte moves.
    let gate_refusals = pre_write_refusals(&path, &whole, &text, allow_empty);
    if !gate_refusals.is_empty() {
        return refusal(format!("the write is refused before it lands: {}", gate_refusals.join("; ")), StatusCode::BAD_REQUEST);
    }
    if let Err(reason) = crate::compat::atomic_write_file(&path, &text) {
        return refusal(format!("the write was refused and the original is untouched: {reason}"), StatusCode::INTERNAL_SERVER_ERROR);
    }
    cow_note_written(state, &path, text.as_bytes());
    let (encoding, encoding_note) = verify_text_file(&path);
    note_write(state, &path);
    // The blast radius, same report as the span door: a replaced file that moved a public
    // signature or a route names its reference sites in this same answer.
    let impact = crate::api::ast_api::signature_impact(&state.exe_dir, &whole, &text, &path);
    let mut note = impact.as_ref().and_then(|v| v["note"].as_str()).unwrap_or("").to_string();
    if let Some(cow) = cow_note.as_deref() {
        if !note.is_empty() {
            note.push(' ');
        }
        note.push_str(cow);
    }
    (
        serde_json::json!({
            "status": "ok",
            "path": raw,
            "resolved": display_path(&path),
            "created": !existed,
            "editsApplied": 1usize,
            "adds": adds,
            "dels": dels,
            "diff": diff,
            "linesBefore": lines.len(),
            "linesAfter": after.len(),
            "lineEnding": if crlf { "crlf" } else { "lf" },
            "encoding": encoding,
            "bomStripped": bom_stripped,
            "encodingNote": encoding_note,
            "signatureImpact": impact.unwrap_or(Value::Null),
            "note": note
        }),
        StatusCode::OK,
    )
}

/// Phase 9, item 4: read a written file back and name its encoding as it is on disk. The answer carries
/// this rather than an assumption, because the failure the model needs to hear about is the one it cannot
/// see: a mark at the front of the file, or bytes that are not UTF-8 at all.
pub(crate) fn verify_text_file(path: &Path) -> (&'static str, String) {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => return ("unknown", format!("the file could not be read back to check its encoding: {err}")),
    };
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return ("utf-8-bom", String::from("a byte-order mark is on disk at the front of this file; the reader that comes next will not see it"));
    }
    match std::str::from_utf8(&bytes) {
        Ok(_) => ("utf-8", String::new()),
        Err(err) => ("not-utf-8", format!("the file is not valid UTF-8 ({err}); a Rust, PowerShell or Node reader will fail on it")),
    }
}

/// Phase 9, item 3: the workspace as it stood the moment a prompt opened. A file that was already dirty
/// when the model started is somebody else's unfinished work, and holding the model responsible for
/// verifying it is how a run never ends: the gate would refuse `finish_task` over changes the model never
/// made. Inside a git checkout the answer comes from `git status --porcelain`, the only reader here that
/// also knows a file was deleted or renamed rather than merely written.
pub(crate) fn workspace_baseline(root: &Path) -> Value {
    let Some(repo) = git_root(root) else {
        return serde_json::json!({ "git": false, "files": [], "reason": "no .git folder above the tool workspace" });
    };
    let output = crate::process_runner::run_sync(
        crate::process_runner::ProcessSpec::new("git", &repo, std::time::Duration::from_secs(10))
            .args(vec![String::from("status"), String::from("--porcelain")])
            .env_override("GIT_OPTIONAL_LOCKS", "0")
            .output_caps(4 * 1024 * 1024, 1024 * 1024),
    );
    let Ok(output) = output else {
        return serde_json::json!({ "git": true, "repo": repo.to_string_lossy(), "files": [], "reason": "git could not be run to read the workspace state" });
    };
    if output.timed_out || output.exit_code != 0 {
        let why = output.stderr_text().trim().to_string();
        return serde_json::json!({
            "git": true,
            "repo": repo.to_string_lossy(),
            "files": [],
            "reason": if why.is_empty() { String::from("git refused the question") } else { why }
        });
    }
    let text = output.stdout_text();
    let mut files: Vec<Value> = Vec::new();
    for line in text.lines() {
        // `XY path`, or `XY old -> new` for a rename. The first two columns are the state; the name this
        // reader can open is the one the gate has to know about.
        let Some(rest) = line.get(3..) else { continue };
        let name = rest.split(" -> ").last().unwrap_or("").trim_matches('"');
        if name.is_empty() {
            continue;
        }
        let path = repo.join(name);
        let stamp = content_stamp(&path);
        files.push(serde_json::json!({
            "path": name,
            "state": line.get(..2).unwrap_or("  "),
            "hash": stamp,
            "present": !stamp.is_empty()
        }));
    }
    serde_json::json!({ "git": true, "repo": repo.to_string_lossy(), "files": files })
}

/// The repository this workspace sits in, walking up no further than the drive root.
pub(crate) fn git_root(start: &Path) -> Option<std::path::PathBuf> {
    let mut here = start.to_path_buf();
    loop {
        if here.join(".git").exists() {
            return Some(here);
        }
        if !here.pop() {
            return None;
        }
    }
}

/// A cheap content stamp: a hash of the bytes, so a file whose contents came back to where they were
/// reads as unchanged even though its modification time moved.
pub(crate) fn content_stamp(path: &Path) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return String::new();
    };
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

/// POST /api/tools/file_outline {"path", "limit"}. The map of a file without its text: the agent asks
/// where the blocks are, then reads only the one it needs. A file that is not text, is missing or is
/// over the outline cap answers with a reason instead of a stack trace.
pub(crate) fn outline_tool(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(raw) = parsed["path"].as_str() else {
        return (
            serde_json::json!({ "status": "error", "reason": "path is required (relative or absolute)" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let Some(path) = resolve_state_tool_path(state, raw) else {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("no file at {raw} (tried {} and its parent)", display_path(&tool_scope_root(state)))
            }),
            StatusCode::NOT_FOUND,
        );
    };
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if size > OUTLINE_MAX_FILE_BYTES {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("{} is {size} bytes; an outline is capped at {OUTLINE_MAX_FILE_BYTES} bytes", display_path(&path))
            }),
            StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST),
        );
    }
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) => {
            // Same rule as the slice: a file that cannot be opened is forgotten by the watch.
            note_delete(state, &path);
            return (
                serde_json::json!({ "status": "error", "reason": format!("cannot open {}: {e}", display_path(&path)) }),
                StatusCode::NOT_FOUND,
            );
        }
    };
    if bytes.iter().take(4096).any(|b| *b == 0) {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("{} is not text; an outline reads source files only", display_path(&path))
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    let warn = note_read(state, &path);
    let changed = warn.is_some();
    let mut blocks = file_outline(&String::from_utf8_lossy(&bytes));
    let limit = parsed["limit"].as_u64().map(|n| n as usize).unwrap_or(OUTLINE_MAX_ENTRIES);
    let total = blocks.len();
    blocks.truncate(limit.min(OUTLINE_MAX_ENTRIES));
    (
        serde_json::json!({
            "status": "ok",
            "path": raw,
            "resolved": display_path(&path),
            "blocks": blocks,
            "count": total,
            "truncated": total > blocks.len(),
            "warning": warn.unwrap_or_default(),
            "changed": changed
        }),
        StatusCode::OK,
    )
}

/// In-process search (agent acceleration). The folders that hold weights, the engine binary, the
/// build output and the browser profile are skipped; so is anything that is not text. The scan is
/// bounded by file count, file size and wall clock so a broad query cannot hang the UI.
pub(crate) const FAST_SKIP_DIRS: &[&str] = &[
    "target", "node_modules", ".git", ".venv", "__pycache__", "models", "engine", "webview_profile",
    // The audit trail lives here. Searching it would hand the agent its own log as source, and the
    // trail grows every turn, so a search would also get slower every turn.
    "logs",
    // The vault's own snapshot of its notes. A search that walked it would read the agent copies of
    // the notes as if they were notes, and a deleted note would still answer from here.
    ".vault_history",
];
pub(crate) const FAST_BINARY_EXT: &[&str] = &[
    "exe", "dll", "lib", "pdb", "obj", "so", "dylib", "png", "jpg", "jpeg", "gif", "webp", "ico",
    "woff", "woff2", "ttf", "otf", "eot", "pdf", "zip", "gz", "7z", "gguf", "bin", "dat", "pkl",
    "safetensors", "wav", "mp3", "mp4", "sqlite", "db", "pyc", "class", "jar",
];
pub(crate) const FAST_SCAN_MAX_FILES: usize = 12000;
pub(crate) const FAST_SCAN_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
pub(crate) const FAST_SCAN_TIMEOUT_MS: u64 = 2000;
pub(crate) const FAST_SEARCH_DEFAULT_MATCHES: usize = 5;
pub(crate) const FAST_SEARCH_MAX_MATCHES: usize = 50;
pub(crate) const FAST_SEARCH_DEFAULT_CONTEXT: usize = 3;
pub(crate) const FAST_SEARCH_MAX_CONTEXT: usize = 10;

/// The folder a search walks. The release lives inside the project, so the project root - the folder
/// holding Cargo.toml, src or src-tauri - is what the agent means by "the project"; a release that
/// is not inside a project is searched as itself.
pub(crate) fn fast_search_root(state: &AppState) -> PathBuf {
    if let Some(parent) = state.exe_dir.parent() {
        if parent.join("Cargo.toml").is_file()
            || parent.join("src").is_dir()
            || parent.join("src-tauri").is_dir()
        {
            return parent.to_path_buf();
        }
    }
    state.exe_dir.clone()
}

/// A file counts as text when its extension is not a known binary one and its first bytes hold no
/// NUL, which is what a real text file never has.
pub(crate) fn looks_text(path: &Path) -> bool {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if FAST_BINARY_EXT.contains(&ext.to_ascii_lowercase().as_str()) {
            return false;
        }
    }
    let Ok(head) = std::fs::read(path) else {
        return false;
    };
    !head.iter().take(4096).any(|byte| *byte == 0)
}

/// Collect the text files under one directory, skipping the folders FAST_SKIP_DIRS names.
///
/// A junction or a symlink is skipped by its **own** metadata (`symlink_metadata`), never by the
/// metadata of what it points at: `Release\models` is a junction, and following it walks into a tree
/// the release does not own - and a junction chain can loop back into the folder being walked.
/// The audit trail and every session JSONL are skipped too: they are this app's own logs, and a
/// search that reads them back feeds the agent its own history as if it were source.
pub(crate) fn scan_text_files(root: &Path, dir: &Path, depth: usize, out: &mut Vec<PathBuf>, data_dir: Option<&Path>) {
    if depth > 8 || out.len() >= FAST_SCAN_MAX_FILES {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Workspace);
    if let Some(data_dir) = data_dir {
        gate = gate.with_data_dir(data_dir);
    }
    for entry in entries.flatten() {
        if out.len() >= FAST_SCAN_MAX_FILES {
            return;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let mode = if path.is_dir() { crate::path_gate::AccessMode::List } else { crate::path_gate::AccessMode::Read };
        if !gate.filter_entry(&path, mode) {
            continue;
        }
        // A reparse point is refused by the OS attribute, not by a guess about the entry: a junction
        // can point outside this release, and a chain of them can loop back into the folder being
        // walked. `symlink_metadata` alone is not enough on Windows, where a junction's own metadata
        // can read as a plain directory.
        if crate::win::is_reparse_point(&path) || std::fs::symlink_metadata(&path).map(|m| m.is_symlink()).unwrap_or(false) {
            continue;
        }
        if path.is_dir() {
            if FAST_SKIP_DIRS.contains(&name.as_str()) {
                continue;
            }
            scan_text_files(root, &path, depth + 1, out, data_dir);
        } else if path.is_file()
            && !name.ends_with(".jsonl")
            && std::fs::metadata(&path).map(|m| m.len() <= FAST_SCAN_MAX_FILE_BYTES).unwrap_or(false)
            && looks_text(&path)
        {
            out.push(path);
        }
    }
}

/// POST /api/tools/fast_search {"query", "context_lines", "max_matches"}. The query is a plain
/// string, matched case-insensitively. Every hit carries the file relative to the release root, the
/// 1-based line number and the slice [line - context_lines ..= line + context_lines]. The scan stops
/// at max_matches.
/// fast_search is a small dispatcher. The default mode is the plain text search; the two extra
/// modes reuse the outline and reference scanners that already live in this process, so one tool
/// can answer "where is alpha used?" and "what is the shape of this file?" without a new endpoint.
pub(crate) fn fast_search(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let mode = parsed["mode"].as_str().map(str::trim).unwrap_or("search");
    match mode {
        "references" => fast_search_references(state, &parsed),
        "file_outline" => fast_search_file_outline(state, &parsed),
        "search" => fast_search_query(state, &parsed),
        _ => (
            serde_json::json!({
                "status": "error",
                "reason": format!("unknown mode {mode:?}; expected search, references or file_outline")
            }),
            StatusCode::BAD_REQUEST,
        ),
    }
}

/// The plain text search: every source file under the root scanned for the query, with a context
/// slice around each hit. This is the original fast_search behavior and stays the default when no
/// mode is given.
fn fast_search_query(state: &AppState, parsed: &Value) -> (Value, StatusCode) {
    let Some(query) = parsed["query"].as_str().map(str::trim).filter(|text| !text.is_empty()) else {
        return (
            serde_json::json!({ "status": "error", "reason": "query is required (a plain string)" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let context = match parsed["context_lines"].as_u64() {
        Some(n) => (n as usize).min(FAST_SEARCH_MAX_CONTEXT),
        None => FAST_SEARCH_DEFAULT_CONTEXT,
    };
    let max_matches = match parsed["max_matches"].as_u64() {
        Some(n) => (n as usize).min(FAST_SEARCH_MAX_MATCHES).max(1),
        None => FAST_SEARCH_DEFAULT_MATCHES,
    };
    let needle = query.to_lowercase();
    use std::io::BufRead;
    let root = fast_search_root(state);
    let mut files: Vec<PathBuf> = Vec::new();
    scan_text_files(&root, &root, 0, &mut files, Some(&state.data_dir));
    files.sort();
    let started = std::time::Instant::now();
    let mut matches: Vec<Value> = Vec::new();
    let mut truncated = false;
    for path in &files {
        if matches.len() >= max_matches {
            truncated = true;
            break;
        }
        if started.elapsed().as_millis() as u64 > FAST_SCAN_TIMEOUT_MS {
            truncated = true;
            break;
        }
        let Ok(file) = std::fs::File::open(path) else {
            continue;
        };
        let lines: Vec<String> = std::io::BufReader::new(file).lines().collect::<Result<Vec<String>, _>>().unwrap_or_default();
        for (index, line) in lines.iter().enumerate() {
            if !line.to_lowercase().contains(&needle) {
                continue;
            }
            let number = index + 1;
            let from = index.saturating_sub(context);
            let to = (index + context).min(lines.len().saturating_sub(1));
            let snippet = lines[from..=to].join("\n");
            let relative = path.strip_prefix(&root).unwrap_or(path).display().to_string();
            matches.push(serde_json::json!({
                "file": relative.replace('\\', "/"),
                "line": number,
                "snippet": snippet
            }));
            if matches.len() >= max_matches {
                truncated = true;
                break;
            }
        }
    }
    (
        serde_json::json!({
            "status": "ok",
            "query": query,
            "context_lines": context,
            "max_matches": max_matches,
            "matches_count": matches.len(),
            "matches": matches,
            "scanned_files": files.len(),
            "truncated": truncated,
            "root": root.display().to_string(),
            "skipped": FAST_SKIP_DIRS,
            "timeoutMs": FAST_SCAN_TIMEOUT_MS
        }),
        StatusCode::OK,
    )
}

/// The references mode: where a symbol is used across the workspace. Matching is word-boundary and
/// comment-aware (a name inside a comment or string literal never counts), and hits are grouped into
/// definitions, implementation and tests. This is the same sweep the signature-impact report runs,
/// exposed as a tool so the model can ask "where is alpha used?" without editing anything.
fn fast_search_references(state: &AppState, parsed: &Value) -> (Value, StatusCode) {
    let Some(symbol) = parsed["symbol"].as_str().map(str::trim).filter(|text| !text.is_empty()) else {
        return (
            serde_json::json!({ "status": "error", "reason": "symbol is required for references mode" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let max_matches = match parsed["max_matches"].as_u64() {
        Some(n) => (n as usize).min(FAST_SEARCH_MAX_MATCHES).max(1),
        None => FAST_SEARCH_DEFAULT_MATCHES,
    };
    let root = fast_search_root(state);
    // No single file is being edited here, so nothing is skipped: an empty path matches no real file.
    let report = crate::api::ast_api::find_references_grouped(&root, symbol, &PathBuf::new(), max_matches);
    (
        serde_json::json!({
            "status": "ok",
            "mode": "references",
            "symbol": symbol,
            "max_matches": max_matches,
            "root": root.display().to_string(),
            "definitions": report["definitions"],
            "implementation": report["implementation"],
            "tests": report["tests"],
            "total": report["total"]
        }),
        StatusCode::OK,
    )
}

/// The file_outline mode: the block structure of one file. It mirrors the standalone file_outline
/// tool (same resolution, same size and text checks) so a single fast_search call can ask for an
/// outline by path.
fn fast_search_file_outline(state: &AppState, parsed: &Value) -> (Value, StatusCode) {
    let Some(raw) = parsed["path"].as_str().map(str::trim).filter(|text| !text.is_empty()) else {
        return (
            serde_json::json!({ "status": "error", "reason": "path is required for file_outline mode" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let Some(path) = resolve_state_tool_path(state, raw) else {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("no file at {raw} (tried {} and its parent)", display_path(&tool_scope_root(state)))
            }),
            StatusCode::NOT_FOUND,
        );
    };
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if size > OUTLINE_MAX_FILE_BYTES {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("{} is {size} bytes; an outline is capped at {OUTLINE_MAX_FILE_BYTES} bytes", display_path(&path))
            }),
            StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST),
        );
    }
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) => {
            note_delete(state, &path);
            return (
                serde_json::json!({ "status": "error", "reason": format!("cannot open {}: {e}", display_path(&path)) }),
                StatusCode::NOT_FOUND,
            );
        }
    };
    if bytes.iter().take(4096).any(|b| *b == 0) {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("{} is not text; an outline reads source files only", display_path(&path))
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    let mut blocks = file_outline(&String::from_utf8_lossy(&bytes));
    let limit = parsed["limit"].as_u64().map(|n| n as usize).unwrap_or(OUTLINE_MAX_ENTRIES);
    let total = blocks.len();
    blocks.truncate(limit.min(OUTLINE_MAX_ENTRIES));
    (
        serde_json::json!({
            "status": "ok",
            "mode": "file_outline",
            "path": raw,
            "resolved": display_path(&path),
            "blocks": blocks,
            "count": total,
            "truncated": total > blocks.len()
        }),
        StatusCode::OK,
    )
}

/// Audit the working tree for the house rules: UTF-8 without BOM, consistent line endings, zero CJK
/// and no `!important` in CSS. The file list comes from `git status --porcelain` when the workspace
/// is a repository, or from an explicit `paths` list when it is not. The answer is concise: one row
/// per file with its verdicts, plus a short diff stat when git supplied the list.
pub(crate) fn diff_audit(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let root = fast_search_root(state);
    // The file list: git status --porcelain when the workspace is a repo, else an explicit paths list.
    let (mode, files, diff_stats) = match git_modified_files(&root) {
        Some((files, stats)) => ("git".to_string(), files, stats),
        None => {
            let paths = parsed["paths"].as_array().cloned().unwrap_or_default();
            let mut resolved: Vec<PathBuf> = Vec::new();
            for p in &paths {
                if let Some(s) = p.as_str() {
                    if let Some(path) = resolve_state_tool_path(state, s) {
                        resolved.push(path);
                    }
                }
            }
            if resolved.is_empty() {
                return (
                    serde_json::json!({ "status": "error", "reason": "no git workspace and no paths list" }),
                    StatusCode::BAD_REQUEST,
                );
            }
            ("paths".to_string(), resolved, Value::Null)
        }
    };
    let mut rows: Vec<Value> = Vec::new();
    let mut total_cjk = 0usize;
    let mut total_important = 0usize;
    let mut failed = 0usize;
    for path in &files {
        let row = audit_file(path);
        let cjk = row["cjkCount"].as_u64().unwrap_or(0) as usize;
        let important = row["importantCount"].as_u64().unwrap_or(0) as usize;
        total_cjk += cjk;
        total_important += important;
        if !row["ok"].as_bool().unwrap_or(false) {
            failed += 1;
        }
        rows.push(row);
    }
    (
        serde_json::json!({
            "status": "ok",
            "mode": mode,
            "root": root.display().to_string(),
            "files": rows,
            "summary": {
                "checked": rows.len(),
                "failed": failed,
                "totalCjk": total_cjk,
                "totalImportant": total_important
            },
            "diffStats": diff_stats
        }),
        StatusCode::OK,
    )
}

/// The per-file audit: read the bytes once and answer every check. A missing file is reported as an
/// issue rather than an error, so one bad entry never drops the whole report.
fn audit_file(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_default();
    let is_css = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("css"))
        .unwrap_or(false);
    let has_bom = bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF;
    let valid_utf8 = std::str::from_utf8(&bytes).is_ok();
    let text = String::from_utf8_lossy(&bytes);
    // Line endings: a CRLF is a `\n` preceded by `\r`; a bare LF is any other `\n`. Both present is mixed.
    let mut crlf = 0usize;
    let mut lf = 0usize;
    for i in 0..bytes.len() {
        if bytes[i] == b'\n' {
            if i > 0 && bytes[i - 1] == b'\r' {
                crlf += 1;
            } else {
                lf += 1;
            }
        }
    }
    let line_endings = if crlf > 0 && lf > 0 {
        "mixed"
    } else if crlf > 0 {
        "crlf"
    } else if lf > 0 {
        "lf"
    } else {
        "none"
    };
    // CJK count: the unified ideographs plus the kana and fullwidth ranges. A file that is clean
    // carries zero, which is what the house rule asks for.
    let cjk_count = text
        .chars()
        .filter(|c| {
            let cp = *c as u32;
            (0x4E00..=0x9FFF).contains(&cp)
                || (0x3040..=0x30FF).contains(&cp)
                || (0xFF01..=0xFF5E).contains(&cp)
                || (0x2E80..=0x2EFF).contains(&cp)
        })
        .count();
    // `!important` only matters in CSS; elsewhere it is just text and never flagged.
    let important_count = if is_css {
        text.matches("!important").count()
    } else {
        0
    };
    let issues: Vec<&str> = [
        (has_bom, "has BOM"),
        (!valid_utf8, "not valid UTF-8"),
        (line_endings == "mixed", "mixed line endings"),
        (cjk_count > 0, "contains CJK"),
        (important_count > 0, "uses !important in CSS"),
    ]
    .into_iter()
    .filter(|(flag, _)| *flag)
    .map(|(_, msg)| msg)
    .collect();
    serde_json::json!({
        "path": path.display().to_string(),
        "bom": has_bom,
        "validUtf8": valid_utf8,
        "lineEndings": line_endings,
        "cjkCount": cjk_count,
        "importantCount": important_count,
        "isCss": is_css,
        "ok": issues.is_empty(),
        "issues": issues
    })
}

/// The files the working tree changed, as absolute paths, plus concise diff stats. Returns None when
/// the workspace is not a git repository (the caller falls back to an explicit paths list). Git is
/// run with `current_dir` set to the project root so it resolves its own repo; when it is absent or
/// not on PATH the answer is simply None, never an error.
fn git_modified_files(root: &Path) -> Option<(Vec<PathBuf>, Value)> {
    let run_git = |cwd: &Path, args: Vec<String>| {
        crate::process_runner::run_sync(
            crate::process_runner::ProcessSpec::new("git", cwd, std::time::Duration::from_secs(10))
                .args(args)
                .output_caps(4 * 1024 * 1024, 1024 * 1024),
        )
        .ok()
        .filter(|out| !out.timed_out && out.exit_code == 0)
    };
    let out = run_git(root, vec![String::from("rev-parse"), String::from("--show-toplevel")])?;
    let repo_root = PathBuf::from(out.stdout_text().trim());
    let out = run_git(&repo_root, vec![String::from("status"), String::from("--porcelain")])?;
    let mut files: Vec<PathBuf> = Vec::new();
    for line in out.stdout_text().lines() {
        if line.len() < 3 {
            continue;
        }
        // Porcelain: two status chars, a space, then the path. A rename shows as "old -> new"; keep
        // the new name.
        let path = &line[3..];
        let path = path.split(" -> ").last().unwrap_or(path);
        let abs = repo_root.join(path);
        if abs.is_file() {
            files.push(abs);
        }
    }
    // Concise diff stats: added and removed line counts across the working tree.
    let mut added = 0u64;
    let mut removed = 0u64;
    if let Some(out) = run_git(&repo_root, vec![String::from("diff"), String::from("--numstat")]) {
        for line in out.stdout_text().lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2 {
                added += parts[0].parse::<u64>().unwrap_or(0);
                removed += parts[1].parse::<u64>().unwrap_or(0);
            }
        }
    }
    Some((files, serde_json::json!({ "added": added, "removed": removed })))
}

/// Probe a local endpoint. The host is locked to 127.0.0.1 and localhost; the method is GET or HEAD
/// by default, and POST is only allowed for a narrow allowlist of paths. A POST to UnStrata's own host
/// port during an active generation is refused outright, so a probe can never mutate the server it is
/// checking. The answer carries the status, the elapsed time and the (capped) body.
pub(crate) async fn local_probe(_state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(url) = parsed["url"].as_str().map(str::trim).filter(|t| !t.is_empty()) else {
        return (
            serde_json::json!({ "status": "error", "reason": "url is required" }),
            StatusCode::BAD_REQUEST,
        );
    };
    if url.chars().any(|c| c.is_control() || c == ' ') {
        return (serde_json::json!({ "status": "error", "reason": "url path must not contain controls or spaces" }), StatusCode::BAD_REQUEST);
    }
    let method_name = parsed["method"].as_str().map(str::trim).unwrap_or("GET").to_uppercase();
    let method = match method_name.as_str() {
        "GET" => reqwest::Method::GET,
        "HEAD" => reqwest::Method::HEAD,
        "POST" => reqwest::Method::POST,
        _ => {
            return (
                serde_json::json!({ "status": "error", "reason": "method must be GET, HEAD or POST" }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let parsed_url = match reqwest::Url::parse(url) {
        Ok(url) if matches!(url.scheme(), "http" | "https") && url.username().is_empty() && url.password().is_none() => url,
        _ => {
            return (serde_json::json!({ "status": "error", "reason": "url must be http or https without userinfo" }), StatusCode::BAD_REQUEST);
        }
    };
    let Some(host) = parsed_url.host_str().map(|host| host.trim_start_matches('[').trim_end_matches(']').to_string()) else {
        return (serde_json::json!({ "status": "error", "reason": "url has no host" }), StatusCode::BAD_REQUEST);
    };
    let port = parsed_url.port_or_known_default().unwrap_or(0);
    if method == reqwest::Method::POST && !LOCAL_PROBE_POST_ALLOWLIST.iter().any(|path| parsed_url.path() == *path) {
        return (
            serde_json::json!({ "status": "error", "reason": format!("POST is only allowed on the allowlist: {}", LOCAL_PROBE_POST_ALLOWLIST.join(", ")) }),
            StatusCode::BAD_REQUEST,
        );
    }
    if method == reqwest::Method::POST && local_probe_post_port_blocked(port) {
        return (
            serde_json::json!({ "status": "error", "reason": "POST to UnStrata's own API or managed engine port is refused" }),
            StatusCode::BAD_REQUEST,
        );
    }
    let resolved: Vec<std::net::SocketAddr> = if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        vec![std::net::SocketAddr::new(ip, port)]
    } else {
        match tokio::time::timeout(
            Duration::from_millis(800),
            tokio::net::lookup_host((host.as_str(), port)),
        )
        .await
        {
            Ok(Ok(iter)) => iter.collect(),
            _ => {
                return (serde_json::json!({ "status": "error", "reason": "hostname could not be resolved to loopback" }), StatusCode::BAD_REQUEST);
            }
        }
    };
    if resolved.is_empty() || resolved.iter().any(|addr| !addr.ip().is_loopback()) {
        return (serde_json::json!({ "status": "error", "reason": "hostname must resolve only to loopback addresses" }), StatusCode::BAD_REQUEST);
    }
    let request_body = if method == reqwest::Method::POST {
        parsed["body"].as_str().unwrap_or("").to_string()
    } else {
        String::new()
    };
    if request_body.len() > LOCAL_PROBE_MAX_REQUEST_BODY {
        return (
            serde_json::json!({ "status": "error", "reason": format!("POST body exceeds the {LOCAL_PROBE_MAX_REQUEST_BODY} byte cap") }),
            StatusCode::PAYLOAD_TOO_LARGE,
        );
    }
    let mut extra_headers: Vec<(String, String)> = Vec::new();
    if !parsed["headers"].is_null() {
        let Some(headers) = parsed["headers"].as_object() else {
            return (serde_json::json!({ "status": "error", "reason": "headers must be an object" }), StatusCode::BAD_REQUEST);
        };
        for (name, value) in headers {
            let Some(value) = value.as_str() else {
                return (serde_json::json!({ "status": "error", "reason": "header values must be strings" }), StatusCode::BAD_REQUEST);
            };
            if !local_header_name_ok(name)
                || !local_header_value_ok(value)
                || matches!(name.to_ascii_lowercase().as_str(), "host" | "content-length" | "transfer-encoding")
            {
                return (serde_json::json!({ "status": "error", "reason": "header names and values must be safe and may not override Host or framing" }), StatusCode::BAD_REQUEST);
            }
            extra_headers.push((name.clone(), value.to_string()));
        }
    }
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .connect_timeout(Duration::from_millis(800))
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(std::sync::Arc::new(super::modular_tools::LoopbackResolver))
        .no_proxy()
        .build()
    {
        Ok(client) => client,
        Err(err) => {
            return (serde_json::json!({ "status": "error", "reason": format!("the probe client could not be built: {err}") }), StatusCode::INTERNAL_SERVER_ERROR);
        }
    };
    let mut request = client.request(method.clone(), parsed_url.clone());
    for (name, value) in extra_headers {
        request = request.header(name, value);
    }
    if method == reqwest::Method::POST {
        request = request.body(request_body);
    }
    let response = match request.send().await {
        Ok(response) => response,
        Err(err) => {
            return (
                serde_json::json!({ "status": "ok", "connected": false, "error": format!("connect failed: {err}") }),
                StatusCode::OK,
            );
        }
    };
    let status = response.status().as_u16();
    let headers = response
        .headers()
        .iter()
        .map(|(name, value)| serde_json::json!({ "name": name.as_str(), "value": value.to_str().unwrap_or("") }))
        .collect::<Vec<_>>();
    let (bytes, truncated) = match super::modular_tools::read_response_bounded(response, LOCAL_PROBE_MAX_RESPONSE).await {
        Ok(value) => value,
        Err(err) => {
            return (serde_json::json!({ "status": "ok", "connected": true, "error": format!("response read failed: {err}") }), StatusCode::OK);
        }
    };
    let body_text = String::from_utf8_lossy(&bytes).to_string();
    let body_capped = if body_text.len() > LOCAL_PROBE_MAX_BODY {
        body_text.chars().take(LOCAL_PROBE_MAX_BODY).collect::<String>()
    } else {
        body_text
    };
    (
        serde_json::json!({
            "status": "ok",
            "connected": true,
            "method": method_name,
            "host": host,
            "port": port,
            "path": parsed_url.path(),
            "statusCode": status,
            "headers": headers,
            "body": body_capped,
            "bodyBytes": bytes.len(),
            "truncated": truncated,
            "redirectsFollowed": false
        }),
        StatusCode::OK,
    )
}

/// The narrow set of paths a local probe may POST to. Anything else is refused, so the tool stays a
/// read-only-ish diagnostic and cannot drive writes on the host it probes.
pub(crate) const LOCAL_PROBE_POST_ALLOWLIST: &[&str] = &["/api/health", "/api/ping"];

/// The response body cap for a local probe, in characters. A probe should answer with a status and a
/// small body, not dump a megabyte into the context.
pub(crate) const LOCAL_PROBE_MAX_BODY: usize = 2048;
/// Headers plus body are bounded before the response is parsed; the body itself is capped again
/// when it is returned to the model.
pub(crate) const LOCAL_PROBE_MAX_RESPONSE: usize = LOCAL_PROBE_MAX_BODY + 16 * 1024;

/// Only UnStrata's own API and managed engine ports are refused for POST probes. In particular,
/// port 8080 is not a universal block: it may belong to a user's external backend.
pub(crate) fn local_probe_post_port_blocked(port: u16) -> bool {
    port == crate::api_port() || port == crate::engine::engine_port()
}

/// The request-body ceiling for a POST probe. The response has a separate, smaller display cap.
pub(crate) const LOCAL_PROBE_MAX_REQUEST_BODY: usize = 16 * 1024;

fn local_header_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
        })
}

fn local_header_value_ok(value: &str) -> bool {
    !value.chars().any(|ch| ch.is_control())
}

/// A compact out-of-band working-memory checkpoint. It carries a short note and the current stage so
/// the model can record where it is without mutating frame 0. The note is capped so a checkpoint never
/// bloats the context; the reply echoes what was stored. This is a no-op on disk - the value lives in
/// the process and rides the ephemeral suffix, so it is never written to the session ledger.
pub(crate) fn task_checkpoint(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(note) = parsed["note"].as_str().map(str::trim).filter(|t| !t.is_empty()) else {
        return (
            serde_json::json!({ "status": "error", "reason": "note is required" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let stage = parsed["stage"].as_str().map(str::trim).unwrap_or("");
    // The checkpoint is capped so it stays compact. A note longer than the cap is refused rather than
    // truncated, because a checkpoint that silently drops its own content is worse than none.
    if note.chars().count() > TASK_CHECKPOINT_MAX_CHARS {
        return (
            serde_json::json!({ "status": "error", "reason": format!("note is over {TASK_CHECKPOINT_MAX_CHARS} characters") }),
            StatusCode::BAD_REQUEST,
        );
    }
    // The checkpoint rides the ephemeral suffix: it is stored on the state and appended to the
    // suffix the next turn sees, never touching frame 0 or the session ledger. Each call replaces
    // the previous checkpoint in place, so only the latest note ever rides out.
    let mut slot = state.checkpoint.lock().unwrap_or_else(|p| p.into_inner());
    *slot = Some(serde_json::json!({
        "stage": stage,
        "note": note,
        "at": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
    }));
    (
        serde_json::json!({
            "status": "ok",
            "stage": stage,
            "note": note,
            "stored": true,
            "maxChars": TASK_CHECKPOINT_MAX_CHARS
        }),
        StatusCode::OK,
    )
}

/// The cap on a task checkpoint note, in characters. A checkpoint is a working-memory scratchpad, not
/// a note to keep: it stays short enough to ride the ephemeral suffix without bloating the context.
pub(crate) const TASK_CHECKPOINT_MAX_CHARS: usize = 350;

/// The on-demand skill registry (Task SKILLS). Deep engineering rule sets live in
/// Release\data\skills\*.md and are read only when a turn asks for them, so frame 0 carries a
/// two-line pointer instead of the rules themselves. A skill is capped at SKILL_MAX_BYTES: the
/// point of progressive disclosure is that a rule set is small enough to read on demand.
pub(crate) const SKILL_MAX_BYTES: u64 = 32 * 1024;
pub(crate) const SKILL_DIR: &str = "data/skills";
pub(crate) const SKILL_NAME_MAX_CHARS: usize = 64;
/// The names frame 0 advertises. A file that is not in this list is still readable by name; the
/// list only tells the model which rule sets are worth asking for.
pub(crate) const SKILL_NAMES: &[&str] = &["rust_win32", "win_internals"];

/// Three lines: what the registry holds, how to get a rule set, and the read-only trio that checks
/// a claim instead of reciting it. The third line deliberately does not start with either pointer
/// prefix, so the two-line skill pointer stays exactly two lines.
pub(crate) const SKILL_DIRECTIVE: &str = "On-demand system skills: [rust_win32, win_internals].\n\
If deep domain rules are required for the turn, call tool read_skill(name).\n\
Verification tools, read-only: compute_verify checks a calculation, data_probe reports the shape of a large data file without reading it, sys_probe reports the machine's own RAM, commit limit, disk, processes and ports.";

/// A skill name is a file stem and nothing else. Any separator, dot or colon is refused before a
/// path is built, so `../main`, `a/b`, `a\\b`, `a:b` and `a.b` never reach the filesystem at all.
pub(crate) fn skill_name_is_safe(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= SKILL_NAME_MAX_CHARS
        && name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// A path for the response body. Windows canonicalize() answers with the extended `\\?\` form,
/// which is a kernel spelling rather than something a reader wants to see.
pub(crate) fn display_path(path: &Path) -> String {
    let text = path.display().to_string();
    text.strip_prefix("\\\\?\\").unwrap_or(&text).to_string()
}

/// POST /api/tools/read_skill {"name": "rust_win32"}. The path is built from the release's own
/// skills folder, then canonicalized: a symlink or a junction inside that folder cannot point
/// outside it, because the canonical result is checked against the canonical folder.
pub(crate) fn read_skill(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(name) = parsed["name"].as_str() else {
        return (
            serde_json::json!({ "status": "error", "reason": "name is required (a skill file stem)" }),
            StatusCode::BAD_REQUEST,
        );
    };
    if !skill_name_is_safe(name) {
        return (
            serde_json::json!({
                "status": "error",
                "skill": name,
                "reason": "a skill name is limited to [a-zA-Z0-9_-]; separators, dots and colons are refused"
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    let mut known: Vec<String> = SKILL_NAMES.iter().map(|s| String::from(*s)).collect();
    known.extend(crate::compat::skill_names(state));
    known.sort();
    known.dedup();

    let canonical_path = if let Some((_, file)) = crate::compat::skill_folders(state)
        .into_iter()
        .find(|(held, _)| held == name)
    {
        let Some(root) = file.parent().and_then(Path::parent) else {
            return (
                serde_json::json!({ "status": "error", "skill": name, "reason": "invalid skill directory layout" }),
                StatusCode::BAD_REQUEST,
            );
        };
        let (Ok(root_canon), Ok(file_canon)) = (std::fs::canonicalize(root), std::fs::canonicalize(&file)) else {
            return (
                serde_json::json!({ "status": "error", "skill": name, "reason": "cannot resolve skill path" }),
                StatusCode::NOT_FOUND,
            );
        };
        if !file_canon.starts_with(&root_canon) || !file_canon.is_file() {
            return (
                serde_json::json!({ "status": "error", "skill": name, "reason": "skill path escapes its root folder" }),
                StatusCode::FORBIDDEN,
            );
        }
        file_canon
    } else {
        let dir = state.exe_dir.join(SKILL_DIR);
        let gate = crate::path_gate::PathGate::new(&dir, crate::path_gate::Scope::Workspace)
            .with_data_dir(&state.data_dir);
        let canonical_dir = match gate.canonical_root() {
            Ok(path) => path,
            Err(_) => {
                return (
                    serde_json::json!({
                        "status": "error",
                        "skill": name,
                        "reason": format!("no skills folder at {}", dir.display()),
                        "known": known
                    }),
                    StatusCode::NOT_FOUND,
                );
            }
        };
        let path = dir.join(format!("{name}.md"));
        match gate.resolve(&path.to_string_lossy(), crate::path_gate::AccessMode::Read) {
            Ok(path) => path,
            Err(_) => {
                return (
                    serde_json::json!({
                        "status": "error",
                        "skill": name,
                        "reason": format!("no skill named {name} in {}", display_path(&canonical_dir)),
                        "known": known
                    }),
                    StatusCode::NOT_FOUND,
                );
            }
        }
    };
    let size = std::fs::metadata(&canonical_path).map(|m| m.len()).unwrap_or(0);
    if size > SKILL_MAX_BYTES {
        return (
            serde_json::json!({
                "status": "error",
                "skill": name,
                "reason": format!("skill {name} is {size} bytes; a skill is capped at {SKILL_MAX_BYTES} bytes")
            }),
            StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST),
        );
    }
    let Ok(content) = std::fs::read_to_string(&canonical_path) else {
        return (
            serde_json::json!({
                "status": "error",
                "skill": name,
                "reason": format!("cannot read skill {name} as UTF-8 text")
            }),
            StatusCode::BAD_REQUEST,
        );
    };
    (
        serde_json::json!({
            "status": "ok",
            "skill": name,
            "content": content,
            "bytes": content.len(),
            "max_bytes": SKILL_MAX_BYTES,
            "resolved": display_path(&canonical_path)
        }),
        StatusCode::OK,
    )
}

// ===== STAGE 2B: tool-category pruning for Frame 0 =====

/// The gated families, spelled the same way the Settings Tools pane spells them
/// (`Release\ui\src\native-settings.js` PERMISSIONS and `api-client.js` TOOL_ROUTES): a person who
/// switched a family off in the pane expects its tool schemas out of the prompt, not merely its
/// HTTP door refused at call time. The `verify` trio and every other built-in belong to no gated
/// family and are never pruned by this switch.
pub(crate) fn tool_family(name: &str) -> Option<&'static str> {
    match name {
        "execute_command" | "run_shell" | "shell" | "desktop_action" => Some("shell"),
        "web_search" | "exa_search" | "web_read_page" => Some("web"),
        "file_search" | "doc_extract" | "read_document" | "extract_document" | "read_slice" | "fast_search" | "read_skill" | "multi_edit" | "edit_file" | "write_file" | "undo_edit" => Some("docs"),
        _ => None,
    }
}

/// The family a request actually invokes. The shared `/api/search` route is the one case where the
/// path alone is not enough: a web query and a local file pattern have different permission gates.
pub(crate) fn request_tool_family(method: &str, path: &str, body: &[u8]) -> Option<&'static str> {
    match path {
        "/api/tools/execute" | "/api/desktop/action" => Some("shell"),
        "/api/web/search" | "/api/web/read_page" => Some("web"),
        "/api/extract" | "/api/tools/read_slice" | "/api/tools/fast_search" | "/api/tools/read_skill" | "/api/tools/multi_edit" | "/api/tools/write_file" | "/api/tools/undo_edit" => Some("docs"),
        "/api/search" => {
            if method == "GET" {
                return Some("docs");
            }
            let parsed = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
            Some(if crate::api::web::wants_web_search(&parsed) { "web" } else { "docs" })
        }
        _ => None,
    }
}

/// A missing preference keeps the shipped default (all families allowed); an explicit list is the
/// person's allowlist, including an empty list which deliberately allows none of the gated families.
pub(crate) fn tool_family_allowed(prefs: &Value, family: &str) -> bool {
    let Some(list) = prefs.get("toolPermissions").and_then(Value::as_array) else {
        return true;
    };
    list.iter().any(|item| item.as_str() == Some(family))
}

/// The host-side refusal is the same refusal the browser receives before a disabled request leaves.
pub(crate) fn tool_permission_refused(path: &str, family: &str) -> Response<BoxBody> {
    json(
        serde_json::json!({
            "status": "error",
            "error": "tool permission",
            "reason": format!("the {family} tool family is disabled in Settings -> Tools; {path} was not run.")
        }),
        StatusCode::FORBIDDEN,
    )
}

/// The name of one wire tool entry. Both shapes are read: the OpenAI envelope
/// (`{"type":"function","function":{"name":...}}`) and the flat registry shape
/// (`{"name":...}`) the older clients sent.
fn tool_entry_name(entry: &Value) -> String {
    entry["function"]["name"]
        .as_str()
        .or_else(|| entry["name"].as_str())
        .unwrap_or("")
        .to_string()
}

/// Stage 2B: prune the tool schemas whose family the host's `toolPermissions` preference switched
/// off, and keep the survivors in strict alphabetical order. The stored preference is the list of
/// ALLOWED families; a missing key or a value that is not an array is the shipped default - every
/// tool enabled - so pruning never invents a refusal the person never asked for. The alphabetical
/// order is the KV prefix-cache invariant: while the active tool set is unchanged, the tools array
/// serializes to the same bytes on every turn, whatever order a client sent.
/* ===== Wave 4: tri-state SHA-256 content-addressed CoW turn checkpoints =====
   Every turn that touched a file leaves a checkpoint in the session data dir beside the CoW
   buffer that fed it: the bytes the turn started with, the bytes it ended with, both hashed,
   and a copy of the transcript. Restore comes in three states - files, chat, both - and the
   diff inspector answers a line-by-line walk of one file's two sides. Nothing here stores a
   path the workspace does not contain, a build or version-control tree, a weight or binary
   file, or anything above the CoW cap. */

/// SHA-256 as 64 lowercase hex: the streaming schedule in one call, the production form of the
/// test-only whole-slice wrapper in moe_plan.
fn sha_hex(bytes: &[u8]) -> String {
    let mut hasher = crate::engine::moe_plan::Sha256Stream::new();
    hasher.update(bytes);
    hasher.finish_hex()
}

pub(crate) fn checkpoint_root(state: &AppState) -> PathBuf {
    state.data_dir.join("checkpoints")
}

/// The exclusion law: a path outside the workspace root, inside target/.git/node_modules, or a
/// weight or binary file is never checkpointed.
fn checkpoint_excluded(root: &Path, path: &Path) -> bool {
    let Ok(root_real) = root.canonicalize() else {
        return true;
    };
    let real = if path.exists() {
        path.canonicalize().ok()
    } else {
        canonical_existing_ancestor(path)
    };
    let Some(real) = real else {
        return true;
    };
    let Ok(rel) = real.strip_prefix(&root_real) else {
        return true;
    };
    let text = rel.to_string_lossy();
    if text.split(['/', '\\']).any(|part| part == "target" || part == ".git" || part == "node_modules") {
        return true;
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    matches!(ext.as_str(), "gguf" | "exe" | "dll")
}

/// The transcript the checkpoint carries: the session file this window wrote last, when one
/// exists. A window with no transcript checkpoints files only.
fn newest_session_file(state: &AppState, session_id: Option<&str>) -> Option<PathBuf> {
    if let Some(id) = session_id.filter(|id| !id.is_empty()) {
        let path = crate::compat::session_path(state, id)?;
        return path.is_file().then_some(path);
    }
    let dir = state.data_dir.join("sessions");
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    let rows = std::fs::read_dir(&dir).ok()?;
    for row in rows.flatten() {
        let path = row.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        let mtime = row.metadata().and_then(|m| m.modified()).ok()?;
        if best.as_ref().map(|(t, _)| mtime > *t).unwrap_or(true) {
            best = Some((mtime, path));
        }
    }
    best.map(|(_, path)| path)
}

/// Save one checkpoint of the CoW buffer's current turn. Best effort: a checkpoint that cannot
/// be written is a missing convenience, never a failed turn. Answers with the id, or None when
/// the turn touched nothing checkpointable.
pub(crate) fn save_turn_checkpoint(state: &AppState, session_id: Option<&str>) -> Option<String> {
    let _txn = state.cow_txn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let root = tool_scope_root(state);
    let entries: Vec<(PathBuf, Option<Vec<u8>>, Option<Vec<u8>>)> = {
        let store = state.cow.lock().ok()?;
        store
            .current
            .values()
            .map(|entry| (entry.path.clone(), entry.original.clone(), entry.written.clone()))
            .collect()
    };
    if entries.is_empty() {
        return None;
    }
    let id = {
        /* Wave 5 chaos: the id carries a per-process sequence number, so two turns finishing in
           the same millisecond with the same entry set can never collide on one manifest path and
           truncate each other's write. */
        static CKPT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = CKPT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut seed = format!("{}|{seq}|", now_ms());
        for (path, _, _) in &entries {
            seed.push_str(&path.to_string_lossy());
            seed.push('|');
        }
        /* The streaming hasher is the production form of the same schedule; the whole-slice
           wrapper in moe_plan is test-only. */
        let mut hasher = crate::engine::moe_plan::Sha256Stream::new();
        hasher.update(seed.as_bytes());
        format!("ckpt-{}-{}", now_ms(), hasher.finish_hex().chars().take(10).collect::<String>())
    };
    let dir = checkpoint_root(state).join(&id);
    if std::fs::create_dir_all(&dir).is_err() {
        return None;
    }
    let chat = newest_session_file(state, session_id);
    let written = (|| -> Result<(), String> {
        let mut manifest = Vec::new();
        for (path, original, written) in &entries {
            if checkpoint_excluded(&root, path) {
                continue;
            }
            let after = std::fs::read(path)
                .or_else(|_| written.clone().ok_or(()))
                .ok()
                .filter(|b| (b.len() as u64) <= COW_MAX_FILE_BYTES);
            let orig_sha = original.as_ref().map(|b| sha_hex(b));
            if let (Some(sha), Some(bytes)) = (orig_sha.as_ref(), original.as_ref()) {
                crate::compat::atomic_write_bytes(&dir.join(format!("{sha}.bin")), bytes)
                    .map_err(|why| format!("checkpoint blob {sha} could not be written: {why}"))?;
            }
            let after_sha = after.as_ref().map(|b| sha_hex(b));
            if let (Some(sha), Some(bytes)) = (after_sha.as_ref(), after.as_ref()) {
                crate::compat::atomic_write_bytes(&dir.join(format!("{sha}.bin")), bytes)
                    .map_err(|why| format!("checkpoint blob {sha} could not be written: {why}"))?;
            }
            manifest.push(serde_json::json!({
                "path": path.to_string_lossy(),
                "origSha": orig_sha,
                "afterSha": after_sha,
            }));
        }
        if let Some(session_path) = &chat {
            let bytes = std::fs::read(session_path)
                .map_err(|why| format!("the transcript could not be read: {why}"))?;
            crate::compat::atomic_write_bytes(&dir.join("chat.jsonl"), &bytes)
                .map_err(|why| format!("the transcript could not be checkpointed: {why}"))?;
        }
        let wrote = serde_json::json!({ "id": id, "files": manifest, "chat": chat.as_ref().map(|p| p.to_string_lossy().to_string()) });
        crate::compat::atomic_write_file(&dir.join("manifest.json"), &wrote.to_string())
            .map_err(|why| format!("the checkpoint manifest could not be written: {why}"))
    })();
    if written.is_err() {
        let _ = std::fs::remove_dir_all(&dir);
        return None;
    }
    Some(id)
}

/// Wave 9: prune the orphaned checkpoints a truncation left behind. A checkpoint id carries its
/// birth millisecond, so every directory born at or after the cutoff - the replaced turn's own
/// snapshot and every later turn's - goes whole. The blobs an earlier turn still references live
/// in directories born before the cutoff, which this door never touches: content-addressed SHA-256
/// blobs survive the turns that still point at them by construction. The answer counts what went
/// and what stayed.
pub(crate) fn checkpoint_prune(state: &AppState, before_ms: u64) -> (Value, StatusCode) {
    let _txn = state.cow_txn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if before_ms == 0 {
        return (
            serde_json::json!({ "status": "error", "reason": "the cutoff must be a birth time" }),
            StatusCode::BAD_REQUEST,
        );
    }
    let root = checkpoint_root(state);
    let mut removed = 0u64;
    let mut kept = 0u64;
    let Ok(entries) = std::fs::read_dir(&root) else {
        return (serde_json::json!({ "ok": true, "removed": 0, "kept": 0 }), StatusCode::OK);
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let id = entry.file_name().to_string_lossy().to_string();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            kept += 1;
            continue;
        };
        let complete = std::fs::read_to_string(path.join("manifest.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .is_some();
        if !meta.is_dir() || !checkpoint_id_ok(&id) || !complete || path_has_reparse_point(&path, true) {
            kept += 1;
            continue;
        }
        let born = id
            .strip_prefix("ckpt-")
            .and_then(|rest| rest.split('-').next())
            .and_then(|t| t.parse::<u64>().ok());
        match born {
            Some(ts) if ts >= before_ms => {
                if std::fs::remove_dir_all(&path).is_ok() {
                    removed += 1;
                } else {
                    kept += 1;
                }
            }
            _ => kept += 1,
        }
    }
    (
        serde_json::json!({ "ok": true, "removed": removed, "kept": kept }),
        StatusCode::OK,
    )
}

/// The id a checkpoint door accepts: bounded, no path shape, no traversal.
fn checkpoint_id_ok(id: &str) -> bool {
    if id.is_empty() || id.len() > 128 || id == "." || id == ".." || id.contains("..") || id.ends_with('.') {
        return false;
    }
    if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.') {
        return false;
    }
    let stem = id.split('.').next().unwrap_or("").to_ascii_uppercase();
    if matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return false;
    }
    for family in ["COM", "LPT"] {
        if stem.len() == 4 && stem.starts_with(family) {
            if let Some(last) = stem.as_bytes().get(3) {
                if (b'1'..=b'9').contains(last) {
                    return false;
                }
            }
        }
    }
    true
}

fn checkpoint_sha_ok(sha: &str) -> bool {
    sha.len() == 64 && sha.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn checkpoint_blob(dir: &Path, sha: &str) -> Result<Vec<u8>, String> {
    if !checkpoint_sha_ok(sha) {
        return Err(String::from("the checkpoint blob name is not a SHA-256 digest"));
    }
    let blob = dir.join(format!("{sha}.bin"));
    if path_has_reparse_point(&blob, true) {
        return Err(String::from("the checkpoint blob or one of its parents is a reparse point"));
    }
    let meta = std::fs::symlink_metadata(&blob)
        .map_err(|why| format!("the checkpoint blob could not be inspected: {why}"))?;
    if !meta.is_file() || meta.len() > COW_MAX_FILE_BYTES {
        return Err(String::from("the checkpoint blob is not a bounded regular file"));
    }
    let bytes = std::fs::read(&blob).map_err(|why| format!("the checkpoint blob could not be read: {why}"))?;
    if !sha_hex(&bytes).eq_ignore_ascii_case(sha) {
        return Err(String::from("the checkpoint blob bytes do not match their SHA-256 name"));
    }
    Ok(bytes)
}

fn checkpoint_dir(state: &AppState, id: &str) -> Result<PathBuf, String> {
    let root = checkpoint_root(state);
    let dir = root.join(id);
    if path_has_reparse_point(&dir, true) {
        return Err(String::from("the checkpoint folder or one of its parents is a reparse point"));
    }
    let root_real = root.canonicalize().map_err(|why| format!("the checkpoint root could not be read: {why}"))?;
    let dir_real = dir.canonicalize().map_err(|why| format!("the checkpoint folder could not be read: {why}"))?;
    if !crate::path_gate::paths_contained(&root_real, &dir_real) {
        return Err(String::from("the checkpoint folder escapes its root"));
    }
    Ok(dir_real)
}

/// List the checkpoints newest first, manifests parsed, capped so a long session stays readable.
pub(crate) fn checkpoint_list(state: &AppState) -> Value {
    let dir = checkpoint_root(state);
    let mut rows = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for row in entries.flatten() {
            let manifest = row.path().join("manifest.json");
            let Ok(text) = std::fs::read_to_string(&manifest) else { continue };
            let Ok(parsed) = serde_json::from_str::<Value>(&text) else { continue };
            rows.push(parsed);
        }
    }
    rows.sort_by(|a, b| b["id"].as_str().unwrap_or("").cmp(a["id"].as_str().unwrap_or("")));
    rows.truncate(50);
    serde_json::json!({ "ok": true, "checkpoints": rows })
}

struct CheckpointMutation {
    path: PathBuf,
    previous: Option<Vec<u8>>,
}

fn checkpoint_previous(path: &Path) -> Result<Option<Vec<u8>>, String> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(why) => Err(format!("the current bytes could not be read: {why}")),
    }
}

fn rollback_checkpoint(mutations: Vec<CheckpointMutation>) -> Vec<String> {
    let mut errors = Vec::new();
    for mutation in mutations.into_iter().rev() {
        match mutation.previous {
            Some(bytes) => {
                if let Err(why) = crate::compat::atomic_write_bytes(&mutation.path, &bytes) {
                    errors.push(format!("{}: rollback failed: {why}", mutation.path.display()));
                }
            }
            None => {
                match std::fs::remove_file(&mutation.path) {
                    Ok(()) => {}
                    Err(why) if why.kind() == std::io::ErrorKind::NotFound => {}
                    Err(why) => errors.push(format!("{}: rollback delete failed: {why}", mutation.path.display())),
                }
            }
        }
    }
    errors
}

/// Restore one checkpoint in one of three states: the files, the transcript, or both. The
/// containment and exclusion laws are re-checked at restore, so a checkpoint copied from
/// another machine cannot write outside the workspace.
pub(crate) fn restore_checkpoint(state: &AppState, id: &str, what: &str) -> (Value, StatusCode) {
    let _txn = state.cow_txn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if !checkpoint_id_ok(id) {
        return (
            serde_json::json!({ "status": "error", "error": "the checkpoint id carries a path shape this host refuses" }),
            StatusCode::BAD_REQUEST,
        );
    }
    if !matches!(what, "files" | "chat" | "both") {
        return (
            serde_json::json!({ "status": "error", "error": "restore takes one of three states: files, chat or both" }),
            StatusCode::BAD_REQUEST,
        );
    }
    let dir = match checkpoint_dir(state, id) {
        Ok(dir) => dir,
        Err(why) => {
            return (
                serde_json::json!({ "status": "error", "error": why }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Ok(text) = std::fs::read_to_string(dir.join("manifest.json")) else {
        return (
            serde_json::json!({ "status": "error", "error": format!("no checkpoint named {id}") }),
            StatusCode::NOT_FOUND,
        );
    };
    let Ok(manifest) = serde_json::from_str::<Value>(&text) else {
        return (
            serde_json::json!({ "status": "error", "error": "the checkpoint manifest could not be read" }),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    };
    let root = tool_scope_root(state);
    let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Workspace)
        .with_data_dir(&state.data_dir);
    let mut restored = 0u64;
    let mut removed = 0u64;
    let mut chat_restored = false;
    let mut errors: Vec<String> = Vec::new();
    let mut mutations: Vec<CheckpointMutation> = Vec::new();
    if what == "files" || what == "both" {
        let Some(files) = manifest["files"].as_array() else {
            errors.push(String::from("the checkpoint manifest has no file list"));
            return (
                serde_json::json!({ "ok": false, "status": "error", "error": "the checkpoint manifest has no file list", "errors": errors }),
                StatusCode::INTERNAL_SERVER_ERROR,
            );
        };
        for entry in files {
            let raw_path = entry["path"].as_str().unwrap_or("");
            let path = match gate.resolve(raw_path, crate::path_gate::AccessMode::Write) {
                Ok(path) => path,
                Err(why) => {
                    errors.push(format!("{raw_path}: the restore path was refused by PathGate: {why}"));
                    continue;
                }
            };
            if checkpoint_excluded(&root, &path) {
                errors.push(format!("{}: the restore path is excluded", path.display()));
                continue;
            }
            match entry["origSha"].as_str() {
                Some(sha) => {
                    let bytes = match checkpoint_blob(&dir, sha) {
                        Ok(bytes) => bytes,
                        Err(why) => {
                            errors.push(format!("{}: {why}", path.display()));
                            continue;
                        }
                    };
                    let previous = match checkpoint_previous(&path) {
                        Ok(previous) => previous,
                        Err(why) => {
                            errors.push(format!("{}: {why}", path.display()));
                            continue;
                        }
                    };
                    if let Some(parent) = path.parent() {
                        if let Err(why) = std::fs::create_dir_all(parent) {
                            errors.push(format!("{}: the target folder could not be created: {why}", path.display()));
                            continue;
                        }
                    }
                    match crate::compat::atomic_write_bytes(&path, &bytes) {
                        Ok(()) => {
                            mutations.push(CheckpointMutation { path: path.clone(), previous });
                            restored += 1;
                        }
                        Err(why) => errors.push(format!("{}: the atomic restore failed: {why}", path.display())),
                    }
                }
                None => {
                    /* The turn created the file: restoring its absence deletes it. */
                    let previous = match checkpoint_previous(&path) {
                        Ok(previous) => previous,
                        Err(why) => {
                            errors.push(format!("{}: {why}", path.display()));
                            continue;
                        }
                    };
                    match std::fs::remove_file(&path) {
                        Ok(()) => {
                            mutations.push(CheckpointMutation { path: path.clone(), previous });
                            removed += 1;
                        }
                        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {}
                        Err(why) => errors.push(format!("{}: the restore delete failed: {why}", path.display())),
                    }
                }
            }
        }
    }
    if what == "chat" || what == "both" {
        let chat_path = dir.join("chat.jsonl");
        if !chat_path.is_file() {
            errors.push(String::from("the checkpoint has no transcript to restore"));
        } else if let Some(raw_target) = manifest["chat"].as_str() {
            let sessions = state.data_dir.join("sessions");
            let chat_gate = crate::path_gate::PathGate::new(&sessions, crate::path_gate::Scope::Data)
                .with_data_dir(&state.data_dir);
            let target = match chat_gate.resolve(raw_target, crate::path_gate::AccessMode::Write) {
                Ok(target) => target,
                Err(why) => {
                    errors.push(format!("{raw_target}: the transcript target was refused by PathGate: {why}"));
                    PathBuf::new()
                }
            };
            if target.as_os_str().is_empty() {
                /* The error above is the refusal; do not touch a fallback path. */
            } else {
                let bytes = match std::fs::read(&chat_path) {
                    Ok(bytes) => Some(bytes),
                    Err(why) => {
                        errors.push(format!("the checkpoint transcript could not be read: {why}"));
                        None
                    }
                };
                if let Some(bytes) = bytes {
                    let previous = match checkpoint_previous(&target) {
                        Ok(previous) => previous,
                        Err(why) => {
                            errors.push(format!("{}: {why}", target.display()));
                            None
                        }
                    };
                    if errors.is_empty() {
                        if let Some(parent) = target.parent() {
                            if let Err(why) = std::fs::create_dir_all(parent) {
                                errors.push(format!("{}: the transcript folder could not be created: {why}", target.display()));
                            }
                        }
                    }
                    if errors.is_empty() {
                        match crate::compat::atomic_write_bytes(&target, &bytes) {
                            Ok(()) => {
                                mutations.push(CheckpointMutation { path: target, previous });
                                chat_restored = true;
                            }
                            Err(why) => errors.push(format!("{}: the atomic transcript restore failed: {why}", target.display())),
                        }
                    }
                }
            }
        } else {
            errors.push(String::from("the checkpoint manifest has no transcript target"));
        }
    }
    if !errors.is_empty() {
        errors.extend(rollback_checkpoint(mutations));
        return (
            serde_json::json!({
                "ok": false,
                "status": "error",
                "error": "checkpoint restore failed; rollback was attempted",
                "errors": errors,
                "restored": restored,
                "removed": removed,
                "chatRestored": chat_restored,
            }),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    }
    (
        serde_json::json!({
            "ok": true,
            "restored": restored,
            "removed": removed,
            "chatRestored": chat_restored,
        }),
        StatusCode::OK,
    )
}

/// The line-by-line diff inspector: one file's two sides as a walk of same / removed / added
/// lines. The walk is the common prefix and suffix held, the middle shown removed-then-added -
/// honest for the small edits a turn makes, and bounded so a huge file never floods the pane.
pub(crate) fn checkpoint_diff(state: &AppState, id: &str, wanted: &str) -> (Value, StatusCode) {
    if !checkpoint_id_ok(id) {
        return (
            serde_json::json!({ "status": "error", "error": "the checkpoint id carries a path shape this host refuses" }),
            StatusCode::BAD_REQUEST,
        );
    }
    let dir = match checkpoint_dir(state, id) {
        Ok(dir) => dir,
        Err(why) => {
            return (
                serde_json::json!({ "status": "error", "error": why }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Ok(text) = std::fs::read_to_string(dir.join("manifest.json")) else {
        return (
            serde_json::json!({ "status": "error", "error": format!("no checkpoint named {id}") }),
            StatusCode::NOT_FOUND,
        );
    };
    let Ok(manifest) = serde_json::from_str::<Value>(&text) else {
        return (
            serde_json::json!({ "status": "error", "error": "the checkpoint manifest could not be read" }),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    };
    let decoded = percent_decode(wanted);
    let Some(entry) = manifest["files"].as_array().and_then(|files| {
        files.iter().find(|f| f["path"].as_str().map(|p| p == decoded).unwrap_or(false))
    }) else {
        return (
            serde_json::json!({ "status": "error", "error": format!("the checkpoint holds no entry for {wanted}") }),
            StatusCode::NOT_FOUND,
        );
    };
    for sha in [entry["origSha"].as_str(), entry["afterSha"].as_str()].into_iter().flatten() {
        if !checkpoint_sha_ok(sha) {
            return (
                serde_json::json!({ "status": "error", "error": "the checkpoint manifest contains an invalid blob name" }),
                StatusCode::BAD_REQUEST,
            );
        }
    }
    let read_side = |sha: Option<&str>| -> Result<Vec<String>, String> {
        match sha {
            Some(sha) => {
                let bytes = checkpoint_blob(&dir, sha)?;
                Ok(String::from_utf8_lossy(&bytes).lines().map(str::to_string).collect())
            }
            None => Ok(Vec::new()),
        }
    };
    let before = match read_side(entry["origSha"].as_str()) {
        Ok(lines) => lines,
        Err(why) => {
            return (
                serde_json::json!({ "status": "error", "error": format!("the checkpoint original blob is invalid: {why}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let after = match read_side(entry["afterSha"].as_str()) {
        Ok(lines) => lines,
        Err(why) => {
            return (
                serde_json::json!({ "status": "error", "error": format!("the checkpoint resulting blob is invalid: {why}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let mut prefix = 0usize;
    while prefix < before.len() && prefix < after.len() && before[prefix] == after[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < before.len() - prefix
        && suffix < after.len() - prefix
        && before[before.len() - 1 - suffix] == after[after.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let mut lines = Vec::new();
    for (i, line) in before[..prefix].iter().enumerate() {
        lines.push(serde_json::json!({ "kind": "same", "line": i + 1, "text": line }));
    }
    for (i, line) in before[prefix..before.len() - suffix].iter().enumerate() {
        lines.push(serde_json::json!({ "kind": "del", "line": prefix + i + 1, "text": line }));
    }
    for (i, line) in after[prefix..after.len() - suffix].iter().enumerate() {
        lines.push(serde_json::json!({ "kind": "add", "line": prefix + i + 1, "text": line }));
    }
    for (i, line) in before[before.len() - suffix..].iter().enumerate() {
        lines.push(serde_json::json!({ "kind": "same", "line": before.len() - suffix + i + 1, "text": line }));
    }
    lines.truncate(400);
    (
        serde_json::json!({ "ok": true, "path": decoded, "lines": lines }),
        StatusCode::OK,
    )
}

/* ===== Wave 4: the Plan / Build law =====
   Plan mode is read-only at every door: the write and exec tool schemas lose their place in the
   prompt, and a call to one of those doors is refused at the host's chokepoint whatever client
   asked - the window, an MCP bridge or a raw socket. Build mode ("auto" or "manual" in the run
   store) leaves the law untouched, so a window that never chose a mode behaves exactly as before. */

/// The only AI tool names that are read-only in Plan mode. Modular executables and webhooks are
/// deliberately absent: their manifests cannot prove that a call has no side effect.
pub(crate) const PLAN_ALLOWED_TOOLS: &[&str] = &[
    "compute_verify",
    "data_probe",
    "desktop_inspect",
    "desktop_observe",
    "doc_extract",
    "fast_search",
    "file_outline",
    "file_search",
    "read_skill",
    "read_slice",
    "sys_probe",
    "ui_map",
    "ui_zoom",
    "vault_manifest",
    "vault_read",
    "vault_search",
    "visual_inspect",
    "web_crawl_docs",
    "web_read_page",
    "web_search",
];

fn normalized_tool_name(tool_name: &str) -> String {
    let normalized = tool_name.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "read_file" => String::from("read_slice"),
        "read_document" | "extract_document" => String::from("doc_extract"),
        "edit_file" => String::from("multi_edit"),
        "bash" | "shell" | "run_shell" => String::from("execute_command"),
        _ => normalized,
    }
}

pub(crate) fn is_tool_allowed_in_plan_mode(tool_name: &str) -> bool {
    let normalized = normalized_tool_name(tool_name);
    PLAN_ALLOWED_TOOLS.contains(&normalized.as_str())
}

pub(crate) fn plan_mode_tool_refusal(tool_name: &str) -> Value {
    let normalized = normalized_tool_name(tool_name);
    serde_json::json!({
        "status": "error",
        "error": "plan_mode_tool_not_allowed",
        "tool": normalized,
        "reason": "Plan mode allows only read-only inspection, search and read tools; the call was not executed."
    })
}

/// Map a native HTTP tool door to the AI tool name it executes. Human settings and vault routes are
/// intentionally not mapped: Plan mode's AI allowlist must not become a ban on human note editing.
fn ai_tool_context(parsed: &Value) -> bool {
    const KEYS: &[&str] = &["tool", "toolcallid", "tool_call_id", "turnid", "turn_id"];
    let Some(object) = parsed.as_object() else { return false };
    object.iter().any(|(key, value)| {
        if !KEYS.contains(&key.to_ascii_lowercase().as_str()) {
            return false;
        }
        match value {
            Value::Null => false,
            Value::String(text) => !text.trim().is_empty(),
            _ => true,
        }
    })
}

pub(crate) fn plan_mode_request_tool(method: &str, path: &str, body: &[u8]) -> Option<String> {
    let parsed = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
    let name = match path {
        "/api/tools/execute" => "execute_command",
        "/api/tools/read_slice" => "read_slice",
        "/api/tools/multi_edit" => "multi_edit",
        "/api/tools/write_file" => "write_file",
        "/api/tools/undo_edit" => "undo_edit",
        "/api/tools/static_check" => "static_check",
        "/api/tools/fast_search" => "fast_search",
        "/api/tools/file_outline" => "file_outline",
        "/api/tools/diff_audit" => "diff_audit",
        "/api/tools/local_probe" => "local_probe",
        "/api/tools/task_checkpoint" => "task_checkpoint",
        "/api/tools/read_skill" => "read_skill",
        "/api/tools/compute_verify" => "compute_verify",
        "/api/tools/data_probe" => "data_probe",
        "/api/tools/sys_probe" => "sys_probe",
        "/api/tools/modular/run" => {
            let id = parsed["id"].as_str().unwrap_or("");
            return Some(format!("modular:{id}"));
        }
        "/api/web/search" => "web_search",
        "/api/web/read_page" => "web_read_page",
        "/api/web/crawl" => "web_crawl_docs",
        "/api/search" if method == "GET" => "file_search",
        "/api/search" => {
            if crate::api::web::wants_web_search(&parsed) { "web_search" } else { "file_search" }
        }
        "/api/voice/transcribe" => "voice_transcribe",
        "/api/extract" | "/api/docs/convert" => "doc_extract",
        "/api/desktop/inspect" => "desktop_inspect",
        "/api/desktop/action" => "desktop_action",
        "/api/desktop/observe" => "desktop_observe",
        "/api/desktop/act" => "desktop_act",
        "/api/vision/inspect" => "visual_inspect",
        "/api/vision/ui-map" => "ui_map",
        "/api/vision/ui-zoom" => "ui_zoom",
        "/api/vault/manifest" if ai_tool_context(&parsed) => "vault_manifest",
        "/api/vault/read" if ai_tool_context(&parsed) => "vault_read",
        "/api/vault/search" if ai_tool_context(&parsed) => "vault_search",
        "/api/vault/write" if ai_tool_context(&parsed) => "vault_write",
        "/api/vault/rename" if ai_tool_context(&parsed) => "vault_rename",
        "/api/vault/delete" if ai_tool_context(&parsed) => "vault_delete",
        "/api/vault/verify" if ai_tool_context(&parsed) => "vault_verify",
        "/api/vault/toggle" if ai_tool_context(&parsed) => "vault_toggle",
        "/api/vault/delta" if ai_tool_context(&parsed) => "vault_delta",
        "/api/vault/touch" if ai_tool_context(&parsed) => "vault_touch",
        "/api/tools/job_poll" => "job_poll",
        "/api/tools/job_kill" => "job_kill",
        "/api/tools/bootstrap" => "bootstrap",
        "/api/vision/ask" => "visual_ask",
        _ if path.starts_with("/api/tools/modular/") => {
            return Some(format!("modular:{path}"));
        }
        _ if path.starts_with("/api/mcp/") && method != "GET" => "mcp.*",
        _ if path.starts_with("/api/modules/") && method != "GET" => "module:*",
        _ if path.starts_with("/api/vault/") && ai_tool_context(&parsed) => "vault:*",
        _ => return None,
    };
    if name.is_empty() { None } else { Some(normalized_tool_name(name)) }
}

/// Filter schemas that a client supplied itself. The prompt layer applies the same allowlist to its
/// injected catalog; this function covers client-provided arrays without editing prompt.rs.
pub(crate) fn filter_tool_schemas_for_state(state: &AppState, body: Bytes, plan_mode: bool) -> Bytes {
    let Ok(mut value) = serde_json::from_slice::<Value>(&body) else { return body };
    let Some(obj) = value.as_object_mut() else { return Bytes::from(value.to_string()) };
    let Some(listed) = obj.get("tools").and_then(|item| item.as_array()).cloned() else {
        return Bytes::from(value.to_string());
    };
    if listed.is_empty() {
        return Bytes::from(value.to_string());
    }
    let mut kept = Vec::new();
    for entry in listed {
        let name = tool_entry_name(&entry);
        let normalized = normalized_tool_name(&name);
        if plan_mode && !is_tool_allowed_in_plan_mode(&normalized) {
            continue;
        }
        if normalized != crate::api::modules_registry::CORE_TOOLS_ID {
            match crate::api::modules_registry::modular_state(&state.data_dir, &normalized) {
                Ok(state) if !state.enabled() => continue,
                Err(_) => continue,
                _ => {}
            }
        }
        kept.push(entry);
    }
    kept.sort_by(|left, right| {
        tool_entry_name(left).cmp(&tool_entry_name(right)).then_with(|| left.to_string().cmp(&right.to_string()))
    });
    obj.insert(String::from("tools"), Value::Array(kept));
    Bytes::from(value.to_string())
}

/// The single default-deny decision for a Plan Mode HTTP request. `InspectBody` is resolved only
/// after the router has read the raw body; no handler may turn a malformed body into an empty one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PlanRoutePolicy {
    Allow,
    DenyRefused,
    DenyTool(String),
    InspectBody,
}

fn plan_percent_decode(raw: &str) -> Option<String> {
    percent_decode_strict(raw)
}

fn plan_forbidden_path_bytes(raw: &str) -> bool {
    raw.bytes().any(|byte| byte == 0 || byte < 0x20 || byte == 0x7f)
        || raw.chars().any(|ch| matches!(ch, '?' | '#' | '\\'))
        || raw.split('/').any(|segment| segment == "..")
}

fn plan_files_or_artifacts(path: &str) -> bool {
    let decoded = plan_percent_decode(path).unwrap_or_else(|| path.to_string());
    let canonical = |raw: &str| {
        let mut segments = Vec::new();
        for segment in raw.split('/') {
            if segment.is_empty() || segment == "." {
                continue;
            }
            segments.push(segment.to_ascii_lowercase());
        }
        format!("/{}", segments.join("/"))
    };
    for raw in [path, decoded.as_str()] {
        let folded = canonical(raw);
        if folded == "/api/files"
            || folded.starts_with("/api/files/")
            || folded == "/api/artifacts"
            || folded.starts_with("/api/artifacts/")
        {
            return true;
        }
    }
    false
}

fn plan_valid_segment_id(raw: &str) -> bool {
    let Some(decoded) = plan_percent_decode(raw) else { return false };
    !decoded.is_empty()
        && decoded != "."
        && decoded != ".."
        && !decoded.contains('/')
        && !decoded.contains('\\')
        && !decoded.contains('%')
        && !decoded.chars().any(|ch| matches!(ch, '?' | '#'))
        && !decoded.bytes().any(|byte| byte == 0 || byte < 0x20 || byte == 0x7f)
}

fn plan_normalized_path(raw: &str) -> String {
    let mut segments = Vec::new();
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        segments.push(segment.to_ascii_lowercase());
    }
    format!("/{}", segments.join("/"))
}

fn plan_normalized_has_prefix(path: &str, prefix: &str) -> bool {
    path == prefix || path.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('/'))
}

fn plan_noncanonical_raw(raw: &str) -> bool {
    raw.contains("//")
        || (raw.len() > 1 && raw.ends_with('/'))
        || raw.split('/').any(|segment| segment == "." || segment == "..")
}

fn plan_valid_model_path_suffix(path: &str) -> bool {
    let suffix = if let Some(suffix) = path.strip_prefix("/api/models/preset/") {
        suffix
    } else if let Some(suffix) = path.strip_prefix("/api/models/thinking/") {
        suffix
    } else {
        return false;
    };
    if suffix.is_empty() {
        return false;
    }
    let Some(decoded) = plan_percent_decode(suffix) else { return false };
    if decoded.is_empty()
        || decoded.contains('%')
        || decoded.chars().any(|ch| matches!(ch, '?' | '#'))
        || decoded.bytes().any(|byte| byte.is_ascii_control())
    {
        return false;
    }
    let components: Vec<&str> = decoded.split(|ch| ch == '/' || ch == '\\').collect();
    !components.is_empty()
        && components.iter().all(|component| {
            !component.is_empty() && *component != "." && *component != ".."
        })
}

const PLAN_GET_EXACT: &[&str] = &[
    "/metrics", "/v1/metrics", "/v1/models",
    "/api/health", "/api/window", "/api/engine/metrics", "/api/hardware",
    "/api/diagnostics", "/api/bug-report", "/api/telemetry/stream", "/api/disk/drives",
    "/api/workspace/baseline", "/api/engine", "/api/engine/config", "/api/workspace",
    "/api/engine/backend", "/api/engine/kind", "/api/packs/bench", "/api/engine/packs",
    "/api/engine/channels", "/api/engine/updater/progress", "/api/engine/updater/latest",
    "/api/updates/check", "/api/updates/progress", "/api/engine/presets", "/api/app-settings",
    "/api/directive", "/api/roles", "/api/native/clipboard", "/api/native/window",
    "/api/desktop/status", "/api/vision/config", "/api/web/settings", "/api/usage",
    "/api/checkpoints", "/api/modules", "/api/mcp/servers", "/api/tools/modular",
    "/api/chat/last-compaction", "/api/engine/moe-plan", "/api/voice/availability",
    "/api/search", "/api/engine/logs", "/api/models/catalog", "/api/models/paths",
    "/api/setup", "/api/models", "/api/serving", "/api/monitor", "/api/skills",
    "/api/model-providers", "/api/image-models", "/api/runtime", "/api/native",
    "/api/workspaces", "/api/projects", "/api/events", "/api/palette", "/api/app/mode",
    "/api/native/tune/effective", "/api/native/logs", "/api/control/status", "/api/fonts",
    "/api/ui/settings", "/api/prefs", "/api/agent/pending", "/api/agent/tools", "/api/tasks",
    "/api/turn/versions", "/api/run/settings", "/api/chat/folder", "/api/metrics",
    "/api/sessions", "/api/history", "/api/memories", "/api/schemas", "/api/instructions",
    "/api/titlebar", "/api/storage/models-directory", "/api/local-models", "/api/native/models",
    "/api/models/settings", "/api/native/settings", "/api/settings", "/api/engine/export",
    "/api/chat", "/api/chat/stream", "/api/agent/tools/custom",
];

fn plan_get_route_allowed(path: &str) -> bool {
    if PLAN_GET_EXACT.contains(&path) {
        return true;
    }
    let segments: Vec<&str> = path.split('/').skip(1).collect();
    if segments.len() == 3
        && segments[0] == "api"
        && matches!(segments[1], "export" | "sessions" | "models" | "fonts" | "skills")
        && plan_valid_segment_id(segments[2])
    {
        return true;
    }
    if segments.len() == 4 && segments[0] == "api" {
        if segments[1] == "sessions" && segments[3] == "export" && plan_valid_segment_id(segments[2]) {
            return true;
        }
        if segments[1] == "native" && segments[2] == "models" && plan_valid_segment_id(segments[3]) {
            return true;
        }
    }
    if segments.len() == 5
        && segments[0] == "api"
        && segments[1] == "native"
        && segments[2] == "models"
        && matches!(segments[4], "settings" | "settings-file")
        && plan_valid_segment_id(segments[3])
    {
        return true;
    }
    (path.starts_with("/api/models/preset/") || path.starts_with("/api/models/thinking/"))
        && plan_valid_model_path_suffix(path)
}

/// Pure route policy. The caller supplies `req.uri().path()`, never a query string. When Plan Mode
/// is off the caller ignores this decision, preserving the existing router and status behavior.
pub(crate) fn plan_mode_route_policy(method: &str, path: &str) -> PlanRoutePolicy {
    if !path.starts_with('/')
        || path.chars().any(|ch| matches!(ch, '?' | '#' | '\\'))
        || path.bytes().any(|byte| byte.is_ascii_control())
    {
        return PlanRoutePolicy::DenyRefused;
    }
    let Some(decoded) = plan_percent_decode(path) else {
        return PlanRoutePolicy::DenyRefused;
    };
    if decoded.contains('%')
        || decoded.chars().any(|ch| matches!(ch, '?' | '#'))
        || decoded.bytes().any(|byte| byte.is_ascii_control())
        || decoded.contains("//")
        || decoded.split('/').any(|segment| segment == "." || segment == "..")
    {
        return PlanRoutePolicy::DenyRefused;
    }
    let model_path_read = matches!(method, "GET" | "HEAD" | "OPTIONS")
        && (path.starts_with("/api/models/preset/") || path.starts_with("/api/models/thinking/"));
    if decoded.contains('\\') && !model_path_read {
        return PlanRoutePolicy::DenyRefused;
    }
    if model_path_read && !plan_valid_model_path_suffix(path) {
        return PlanRoutePolicy::DenyRefused;
    }
    if !matches!(method, "GET" | "HEAD" | "OPTIONS" | "POST" | "PUT" | "PATCH" | "DELETE") {
        return PlanRoutePolicy::DenyRefused;
    }

    let raw_normalized = plan_normalized_path(path);
    let decoded_normalized = plan_normalized_path(&decoded);
    let backend = ["/api", "/v1", "/admin", "/metrics"].iter().any(|prefix| {
        plan_normalized_has_prefix(&raw_normalized, prefix)
            || plan_normalized_has_prefix(&decoded_normalized, prefix)
    });
    if !backend {
        return if matches!(method, "GET" | "HEAD" | "OPTIONS") {
            PlanRoutePolicy::Allow
        } else {
            PlanRoutePolicy::DenyRefused
        };
    }
    if plan_noncanonical_raw(path) || plan_noncanonical_raw(&decoded) || plan_files_or_artifacts(path) {
        return PlanRoutePolicy::DenyRefused;
    }
    if matches!(method, "GET" | "HEAD") {
        return if plan_get_route_allowed(path) {
            PlanRoutePolicy::Allow
        } else {
            PlanRoutePolicy::DenyRefused
        };
    }
    if method == "OPTIONS" {
        if plan_get_route_allowed(path) {
            return PlanRoutePolicy::Allow;
        }
        for non_get in ["POST", "PUT", "PATCH", "DELETE"] {
            if matches!(
                plan_non_get_route_policy(non_get, path),
                PlanRoutePolicy::Allow | PlanRoutePolicy::InspectBody
            ) {
                return PlanRoutePolicy::Allow;
            }
        }
        return PlanRoutePolicy::DenyRefused;
    }
    plan_non_get_route_policy(method, path)
}

/// The existing audited non-GET groups, reached only after the shared two-layer path checks.
fn plan_non_get_route_policy(method: &str, path: &str) -> PlanRoutePolicy {
    if !path.starts_with('/')
        || path.chars().any(|ch| matches!(ch, '?' | '#' | '\\'))
        || plan_forbidden_path_bytes(path)
    {
        return PlanRoutePolicy::DenyRefused;
    }
    let lower = path.to_ascii_lowercase();
    if lower.contains("%5c") || lower.contains("%00") {
        return PlanRoutePolicy::DenyRefused;
    }
    let Some(decoded) = plan_percent_decode(path) else {
        return PlanRoutePolicy::DenyRefused;
    };
    if plan_forbidden_path_bytes(&decoded) || plan_files_or_artifacts(path) {
        return PlanRoutePolicy::DenyRefused;
    }

    // No mutating GET or method-wildcard arm exists in the audited router. GET/HEAD/OPTIONS are
    // read-only only after the file/artifact and canonical-path checks above.
    if matches!(method, "GET" | "HEAD" | "OPTIONS") {
        return PlanRoutePolicy::Allow;
    }

    let noncanonical = |candidate: &str| {
        candidate.contains("//")
            || (candidate.len() > 1 && candidate.ends_with('/'))
            || candidate.split('/').any(|segment| segment == "." || segment == "..")
    };
    if noncanonical(path) || noncanonical(&decoded) || decoded.contains('%') || lower.contains("%2f") {
        // Pre-flight found no owner%2Frepo caller and compat does not decode model load ids, so no
        // encoded-slash exception is granted for model load/cancel routes.
        return PlanRoutePolicy::DenyRefused;
    }

    if method == "POST" && path == "/api/sessions/save" {
        return PlanRoutePolicy::Allow;
    }

    let segments: Vec<&str> = path.split('/').skip(1).collect();
    if segments.len() >= 3 && segments[0] == "api" && segments[1] == "sessions" {
        let id_ok = plan_valid_segment_id(segments[2]);
        match segments.len() {
            3 if method == "DELETE" && id_ok => return PlanRoutePolicy::Allow,
            4 if method == "PATCH" && id_ok && matches!(segments[3], "title" | "meta") => {
                return PlanRoutePolicy::Allow;
            }
            5 if matches!(method, "PATCH" | "DELETE")
                && id_ok
                && segments[3] == "messages"
                && !segments[4].is_empty()
                && segments[4].bytes().all(|byte| byte.is_ascii_digit())
                && segments[4].parse::<usize>().is_ok() =>
            {
                return PlanRoutePolicy::Allow;
            }
            3 | 4 | 5 => return PlanRoutePolicy::DenyRefused,
            _ => {}
        }
    }
    if segments.len() == 4
        && segments[0] == "api"
        && segments[1] == "models"
        && segments[3] == "cancel"
    {
        return if method == "POST" && plan_valid_segment_id(segments[2]) {
            PlanRoutePolicy::Allow
        } else {
            PlanRoutePolicy::DenyRefused
        };
    }

    if method == "POST" && matches!(
        path,
        "/api/chat"
            | "/api/chat/raw"
            | "/api/chat/stream"
            | "/api/chat/stop"
            | "/v1/chat/completions"
            | "/v1/responses"
            | "/v1/messages"
            | "/v1/messages/count_tokens"
            | "/api/roles/ask"
            | "/api/tools/job_poll"
            | "/api/tools/job_kill"
            | "/api/research/status"
            | "/api/research/cancel"
            | "/api/chat/context-inspect"
            | "/api/chat/search"
            | "/api/mentions/search"
            | "/api/mentions/read"
            | "/api/search"
            | "/api/engine/moe-plan"
            | "/api/tools/read_slice"
            | "/api/tools/fast_search"
            | "/api/tools/file_outline"
            | "/api/tools/read_skill"
            | "/api/web/search"
            | "/api/desktop/inspect"
            | "/api/desktop/observe"
            | "/api/vision/inspect"
            | "/api/vision/ui-map"
            | "/api/vision/ui-zoom"
            | "/api/vault/manifest"
            | "/api/vault/read"
            | "/api/vault/search"
            | "/api/vault/links"
            | "/api/checkpoints/diff"
            | "/api/native/diff"
            | "/api/local-models/inspect"
            | "/api/local-models/browse"
            | "/api/native/local/preview"
            | "/api/models/remote/check"
            | "/api/models/remote/download/status"
            | "/api/models/remote/search"
            | "/api/tools/compute_verify"
            | "/api/tools/data_probe"
            | "/api/tools/sys_probe"
            | "/api/engine/fetch_models"
            | "/api/engine/model-profile"
            | "/api/models/settings"
            | "/api/native/settings"
            | "/api/settings"
    ) {
        return PlanRoutePolicy::Allow;
    }

    if method == "POST" && matches!(path, "/api/engine/start" | "/api/engine/stop" | "/api/models/unload") {
        return PlanRoutePolicy::Allow;
    }
    if method == "POST" && matches!(path, "/api/sessions/save" | "/api/turn/versions/save") {
        return PlanRoutePolicy::Allow;
    }
    if method == "POST"
        && matches!(
            path,
            "/api/run/settings/save"
                | "/api/vault/write"
                | "/api/vault/rename"
                | "/api/vault/delete"
                | "/api/vault/toggle"
                | "/api/vault/touch"
        )
    {
        return PlanRoutePolicy::InspectBody;
    }

    if let Some(tool) = plan_mode_request_tool(method, path, &[]) {
        if !is_tool_allowed_in_plan_mode(&tool) {
            return PlanRoutePolicy::DenyTool(tool);
        }
    }
    PlanRoutePolicy::DenyRefused
}

/// Resolve Group D after the raw body has arrived. Empty, malformed and non-object JSON fail closed.
pub(crate) fn plan_mode_body_policy(path: &str, body: &[u8]) -> PlanRoutePolicy {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return PlanRoutePolicy::DenyRefused;
    };
    if !value.is_object() {
        return PlanRoutePolicy::DenyRefused;
    }
    if !ai_tool_context(&value) {
        return PlanRoutePolicy::Allow;
    }
    let tool = match path {
        "/api/vault/write" => "vault_write",
        "/api/vault/rename" => "vault_rename",
        "/api/vault/delete" => "vault_delete",
        "/api/vault/toggle" => "vault_toggle",
        "/api/vault/touch" => "vault_touch",
        _ => return PlanRoutePolicy::DenyRefused,
    };
    PlanRoutePolicy::DenyTool(String::from(tool))
}

/// Whether the run store holds Plan mode right now. A missing file is Build mode, but a corrupt or
/// unreadable store is fail-closed. Mode spelling is trimmed and ASCII case-insensitive like the CLI.
pub(crate) fn plan_mode_active(state: &AppState) -> bool {
    crate::compat::is_plan_mode_active(&state.data_dir)
}

/// Strip the Plan-banned tool schemas from a payload, keeping strict alphabetical order (the KV
/// prefix-cache invariant: the tools array serializes to the same bytes while the mode is
/// unchanged). A payload that carries no tools is left untouched.
pub(crate) fn prune_plan_mode_tools(obj: &mut serde_json::Map<String, Value>) {
    const TOOLS_KEY: &str = "tools";
    let Some(listed) = obj.get(TOOLS_KEY).and_then(|item| item.as_array()) else { return };
    let kept: Vec<Value> = listed
        .iter()
        .filter(|entry| is_tool_allowed_in_plan_mode(&tool_entry_name(entry)))
        .cloned()
        .collect();
    if kept.len() == listed.len() {
        return;
    }
    let mut kept = kept;
    kept.sort_by(|left, right| {
        tool_entry_name(left).cmp(&tool_entry_name(right)).then_with(|| left.to_string().cmp(&right.to_string()))
    });
    obj.insert(String::from(TOOLS_KEY), Value::Array(kept));
}

/// The shared 403 value keeps direct sandbox callers and HTTP callers on the same contract.
pub(crate) fn plan_mode_refusal_value(path: &str) -> Value {
    serde_json::json!({
        "status": "error",
        "error": "plan mode",
        "reason": format!("the run is in Plan mode, which is read-only: {path} changes something on this machine, so the host refuses it. Switch the run to Build mode to run it.")
    })
}

/// The chokepoint's refusal for a Plan-banned door: one sentence, the mode named, the door named.
pub(crate) fn plan_mode_refused(path: &str) -> Response<BoxBody> {
    json(plan_mode_refusal_value(path), StatusCode::FORBIDDEN)
}

/// UI Overhaul 4: the plain-chat Frame 0 gate. A window whose stored tool list is empty has every
/// family switched off - prune_disabled_tool_categories would take every schema out - so the frame
/// carries no agent payload at all: no schemas, no skill ladder, no modular block. A window with no
/// stored list keeps the shipped default, every family on, and reads false here, so the gate and the
/// prune can never disagree about what "off" means.
pub(crate) fn all_tool_families_off(prefs: &Value) -> bool {
    match prefs.get("toolPermissions").and_then(|v| v.as_array()) {
        Some(list) => list.is_empty(),
        None => false,
    }
}

pub(crate) fn prune_disabled_tool_categories(obj: &mut serde_json::Map<String, Value>, prefs: &Value) {
    const TOOLS_KEY: &str = "tools";
    let listed: Vec<Value> = match obj.get(TOOLS_KEY).and_then(|item| item.as_array()) {
        Some(found) => found.clone(),
        None => return,
    };
    let allowed: Option<Vec<String>> = prefs
        .get("toolPermissions")
        .and_then(|value| value.as_array())
        .map(|list| list.iter().filter_map(|item| item.as_str().map(str::to_string)).collect());
    let total = listed.len();
    let kept: Vec<Value> = listed
        .into_iter()
        .filter(|entry| match (allowed.as_ref(), tool_family(&tool_entry_name(entry))) {
            (Some(kinds), Some(family)) => kinds.iter().any(|kind| kind == family),
            _ => true,
        })
        .collect();
    // Nothing was pruned and the client already sent alphabetical order: the body stays byte for
    // byte, so a turn that changed nothing cannot move the engine's cached prefix.
    if kept.len() == total && kept.windows(2).all(|pair| tool_entry_name(&pair[0]) <= tool_entry_name(&pair[1])) {
        return;
    }
    let mut kept = kept;
    kept.sort_by(|left, right| tool_entry_name(left).cmp(&tool_entry_name(right)));
    obj.insert(String::from(TOOLS_KEY), Value::Array(kept));
}

/* ===== Wave 9: the @mention context doors =====
   Two small POST doors for the composer's mention popover: search lists the workspace's text
   files by relative path, read returns one file's text capped at 400 lines / 12 KB. Both sit
   behind the origin firewall like every other disk-read door, both walk with std::fs only under
   bounded depth and entry counts, and both refuse anything outside the workspace root. A window
   with no workspace folder selected gets an empty list from search - never an error - and a
   reason from read. */

pub(crate) const MENTION_MAX_DEPTH: usize = 6;
pub(crate) const MENTION_MAX_ENTRIES: usize = 4000;
pub(crate) const MENTION_MAX_RESULTS: usize = 40;
pub(crate) const MENTION_READ_LINES: usize = 400;
pub(crate) const MENTION_READ_BYTES: usize = 12 * 1024;

/// The workspace folder the mention doors walk: the root the person selected at runtime (the
/// `POST /api/workspace` door the pill writes) when it still names a folder that exists, else the
/// environment override tests use, else the release's own workspace dir. The saved root comes
/// first so selecting a workspace visibly moves the mention list and the mention read together -
/// one shared active root, and switching leaves no stale scope behind, because every ask re-reads
/// the disk here. `None` when no such folder exists on this disk.
fn validated_mention_root(state: &AppState, root: &Path) -> Option<PathBuf> {
    if !root.is_dir() {
        return None;
    }
    let gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Workspace).with_data_dir(&state.data_dir);
    let norm = gate.resolve(&root.to_string_lossy(), crate::path_gate::AccessMode::List).ok()?;
    if !norm.is_dir() || protected_workspace_hit(&norm).is_some() {
        return None;
    }
    Some(norm)
}

pub(crate) fn mention_root(state: &AppState) -> Option<PathBuf> {
    // The runtime selection first. Revalidate the stored pointer on every ask: a file can be
    // replaced after the original write, and a junction must not silently widen the mention root.
    if let Some(root) = stored_workspace_root(state) {
        if let Some(norm) = validated_mention_root(state, &root) {
            return Some(norm);
        }
    }
    let path = match std::env::var_os("UNSTRATA_V2_WORKSPACE_DIR") {
        Some(named) => PathBuf::from(named),
        None => state.data_dir.join("workspace"),
    };
    validated_mention_root(state, &path)
}

/// Bounded walk: depth and entry caps, dot folders (which covers `.git`), `target`,
/// `node_modules`, reparse points and symlinks skipped, binary extensions and non-UTF-8
/// bytes refused. Each file is read at most MENTION_READ_BYTES + 1 bytes, and larger files
/// are skipped instead of being loaded whole. The walker never follows a junction out of the workspace.
fn mention_walk(root: &Path, dir: &Path, depth: usize, out: &mut Vec<PathBuf>, data_dir: &Path) {
    if depth > MENTION_MAX_DEPTH || out.len() >= MENTION_MAX_ENTRIES {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Workspace).with_data_dir(data_dir);
    for entry in entries.flatten() {
        if out.len() >= MENTION_MAX_ENTRIES {
            return;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let mode = if path.is_dir() { crate::path_gate::AccessMode::List } else { crate::path_gate::AccessMode::Read };
        if !gate.filter_entry(&path, mode) {
            continue;
        }
        if name.starts_with('.') || name == "target" || name == "node_modules" {
            continue;
        }
        if crate::win::is_reparse_point(&path)
            || std::fs::symlink_metadata(&path).map(|m| m.is_symlink()).unwrap_or(false)
        {
            continue;
        }
        if path.is_dir() {
            mention_walk(root, &path, depth + 1, out, data_dir);
        } else if path.is_file() {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if FAST_BINARY_EXT.contains(&ext.as_str()) {
                continue;
            }
            let Ok(file) = std::fs::File::open(&path) else { continue };
            let mut bytes = Vec::new();
            if file.take((MENTION_READ_BYTES + 1) as u64).read_to_end(&mut bytes).is_err()
                || bytes.len() > MENTION_READ_BYTES
                || std::str::from_utf8(&bytes).is_err()
            {
                continue;
            }
            out.push(path);
        }
    }
}

/// POST /api/mentions/search {"query"}: the workspace's text files whose relative path holds the
/// query, capped at forty hits. An empty query lists the first files the bounded walk finds. No
/// workspace folder answers an empty list with a note, never a 500.
pub(crate) fn mention_search(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let query = parsed["query"].as_str().map(str::trim).unwrap_or("").to_lowercase();
    let Some(root) = mention_root(state) else {
        return (
            serde_json::json!({ "status": "ok", "files": [], "note": "no workspace folder is selected" }),
            StatusCode::OK,
        );
    };
    let mut files: Vec<PathBuf> = Vec::new();
    mention_walk(&root, &root, 0, &mut files, &state.data_dir);
    files.sort();
    let mut hits: Vec<Value> = Vec::new();
    for path in &files {
        let rel = path.strip_prefix(&root).unwrap_or(path).to_string_lossy().replace('\\', "/");
        if !query.is_empty() && !rel.to_lowercase().contains(&query) {
            continue;
        }
        let name = rel.rsplit('/').next().unwrap_or(&rel).to_string();
        hits.push(serde_json::json!({ "path": rel, "name": name }));
        if hits.len() >= MENTION_MAX_RESULTS {
            break;
        }
    }
    (
        serde_json::json!({ "status": "ok", "files": hits, "root": root.display().to_string() }),
        StatusCode::OK,
    )
}

/// POST /api/mentions/read {"path"}: one workspace file's text, capped at 400 lines and 12 KB.
/// The path is resolved against the workspace root, canonicalized, and refused when it leaves
/// the root, carries a parent segment, names a binary, or is not UTF-8.
pub(crate) fn mention_read(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let asked = parsed["path"].as_str().unwrap_or("");
    let Some(root) = mention_root(state) else {
        return (
            serde_json::json!({ "status": "error", "reason": "no workspace folder is selected" }),
            StatusCode::NOT_FOUND,
        );
    };
    if asked.is_empty() || asked.contains("..") {
        return (
            serde_json::json!({ "status": "error", "reason": "the path is empty or carries a parent segment" }),
            StatusCode::BAD_REQUEST,
        );
    }
    let ext = Path::new(asked).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if FAST_BINARY_EXT.contains(&ext.as_str()) {
        return (
            serde_json::json!({ "status": "error", "reason": "the file is a binary this host never quotes" }),
            StatusCode::BAD_REQUEST,
        );
    }
    let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Workspace).with_data_dir(&state.data_dir);
    let root_can = gate.canonical_root().unwrap_or_else(|_| root.clone());
    let file_can = match gate.resolve(asked, crate::path_gate::AccessMode::Read) {
        Ok(path) => path,
        Err(_) => {
            return (
                serde_json::json!({ "status": "error", "reason": "the path is outside the workspace or is a protected file" }),
                StatusCode::FORBIDDEN,
            );
        }
    };
    let Ok(bytes) = std::fs::read(&file_can) else {
        return (
            serde_json::json!({ "status": "error", "reason": "the file could not be read" }),
            StatusCode::NOT_FOUND,
        );
    };
    let text = match std::str::from_utf8(&bytes) {
        Ok(t) => t,
        Err(_) => {
            return (
                serde_json::json!({ "status": "error", "reason": "the file is not UTF-8 text" }),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    let mut lines: Vec<&str> = Vec::new();
    let mut used = 0usize;
    let mut truncated = false;
    for line in text.split('\n') {
        if lines.len() >= MENTION_READ_LINES {
            truncated = true;
            break;
        }
        if used + line.len() + 1 > MENTION_READ_BYTES {
            truncated = true;
            break;
        }
        lines.push(line);
        used += line.len() + 1;
    }
    let rel = file_can.strip_prefix(&root_can).unwrap_or(&file_can).to_string_lossy().replace('\\', "/");
    (
        serde_json::json!({ "status": "ok", "path": rel, "text": lines.join("\n"), "lines": lines.len(), "truncated": truncated }),
        StatusCode::OK,
    )
}

#[cfg(test)]
mod mention_tests {
    use super::*;

    fn temp_state(tag: &str) -> (std::path::PathBuf, AppState) {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mentions-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data")).expect("data folder");
        let state = AppState::new(dir.clone(), dir.join("data"));
        (dir, state)
    }

    #[test]
    fn a_window_with_no_workspace_folder_answers_an_empty_list_not_an_error() {
        let (dir, state) = temp_state("empty");
        let (value, status) = mention_search(&state, br#"{"query":"note"}"#);
        assert_eq!(status, StatusCode::OK, "search with no workspace answers 200");
        assert_eq!(value["files"].as_array().map(|a| a.len()).unwrap_or(99), 0, "the list is empty");
        assert_eq!(value["note"].as_str(), Some("no workspace folder is selected"));
        let (value, status) = mention_read(&state, br#"{"path":"notes.md"}"#);
        assert_eq!(status, StatusCode::NOT_FOUND, "read with no workspace names the reason");
        assert!(value["reason"].as_str().unwrap_or("").contains("no workspace folder"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_walk_skips_dot_folders_build_dirs_and_binaries_and_non_utf8() {
        let (dir, state) = temp_state("walk");
        let root = dir.join("data").join("workspace");
        std::fs::create_dir_all(&root).expect("workspace");
        std::fs::write(root.join("notes.md"), b"# notes\nhello\n").expect("file");
        std::fs::create_dir_all(root.join(".git")).expect("git dir");
        std::fs::write(root.join(".git").join("config.md"), b"secret").expect("git file");
        std::fs::create_dir_all(root.join("target")).expect("target dir");
        std::fs::write(root.join("target").join("build.md"), b"built").expect("target file");
        std::fs::create_dir_all(root.join("node_modules")).expect("modules dir");
        std::fs::write(root.join("node_modules").join("pkg.md"), b"dep").expect("dep file");
        std::fs::write(root.join("weights.gguf"), b"GGUF binary").expect("binary");
        std::fs::write(root.join("broken.md"), [0xffu8, 0xfe, 0xfd]).expect("non utf8");
        /* A chain deeper than the cap: the walk stops at MENTION_MAX_DEPTH, so the file at the
           bottom never rides even though it is a text file. */
        let mut chain = root.clone();
        for part in ["a", "b", "c", "d", "e", "f", "g", "h"] {
            chain = chain.join(part);
        }
        let _ = std::fs::create_dir_all(&chain);
        let _ = std::fs::write(chain.join("far.md"), b"far");
        let (value, status) = mention_search(&state, br#"{"query":""}"#);
        assert_eq!(status, StatusCode::OK);
        let names: Vec<String> = value["files"].as_array().unwrap().iter()
            .map(|f| f["path"].as_str().unwrap_or("").to_string()).collect();
        assert!(names.contains(&String::from("notes.md")), "the text file rides: {names:?}");
        assert!(!names.iter().any(|n| n.contains(".git")), "dot folders never ride");
        assert!(!names.iter().any(|n| n.starts_with("target/")), "build dirs never ride");
        assert!(!names.iter().any(|n| n.starts_with("node_modules/")), "dependency trees never ride");
        assert!(!names.iter().any(|n| n.ends_with(".gguf")), "binaries never ride");
        assert!(!names.iter().any(|n| n.contains("broken")), "non-UTF-8 files never ride");
        assert!(!names.iter().any(|n| n.contains("far")), "the depth cap stops the walk");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_walk_skips_files_over_the_read_ceiling_without_reading_them_whole() {
        let (dir, state) = temp_state("walk-cap");
        let root = dir.join("data").join("workspace");
        std::fs::create_dir_all(&root).expect("workspace");
        std::fs::write(root.join("small.md"), b"small text\n").expect("small file");
        std::fs::write(root.join("large.md"), vec![b'x'; MENTION_READ_BYTES + 1]).expect("large file");
        let (value, status) = mention_search(&state, br#"{"query":""}"#);
        assert_eq!(status, StatusCode::OK);
        let names: Vec<String> = value["files"].as_array().unwrap().iter()
            .map(|f| f["path"].as_str().unwrap_or("").to_string()).collect();
        assert!(names.contains(&String::from("small.md")), "the small text file rides: {names:?}");
        assert!(!names.contains(&String::from("large.md")), "the over-ceiling file is skipped: {names:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_read_door_holds_the_root_and_caps_the_slice() {
        let (dir, state) = temp_state("read");
        let root = dir.join("data").join("workspace");
        std::fs::create_dir_all(&root).expect("workspace");
        let mut long = String::new();
        for i in 0..900 {
            long.push_str(&format!("line {i} of the file\n"));
        }
        std::fs::write(root.join("long.md"), long.as_bytes()).expect("long file");
        std::fs::write(root.join("ok.md"), b"first line\nsecond line\n").expect("ok file");
        let outside = dir.join("outside.md");
        std::fs::write(&outside, b"outside the workspace").expect("outside");

        let (value, status) = mention_read(&state, br#"{"path":"ok.md"}"#);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["text"].as_str(), Some("first line\nsecond line\n"));
        assert_eq!(value["truncated"], serde_json::json!(false));

        let (value, status) = mention_read(&state, br#"{"path":"long.md"}"#);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["lines"].as_u64(), Some(MENTION_READ_LINES as u64), "the line cap holds");
        assert_eq!(value["truncated"], serde_json::json!(true));

        let (_value, status) = mention_read(&state, br#"{"path":"..\\outside.md"}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "a parent segment is refused");
        let abs = outside.to_string_lossy().replace('\\', "/");
        let body = serde_json::json!({ "path": abs }).to_string();
        let (_value, status) = mention_read(&state, body.as_bytes());
        assert_eq!(status, StatusCode::FORBIDDEN, "an absolute path outside the root is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_save_writes_atomic_blobs_and_manifest_without_temp_residue() {
        let (dir, state) = temp_state("checkpoint-atomic");
        let workspace = dir.join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");
        store_workspace_root(&state, workspace.to_str().expect("workspace path")).expect("workspace root");
        let file = workspace.join("a.txt");
        std::fs::write(&file, b"after").expect("current bytes");
        state.cow.lock().expect("cow").current.insert(
            String::from("a"),
            CowEntry {
                path: file.clone(),
                original: Some(b"before".to_vec()),
                written: Some(b"after".to_vec()),
            },
        );
        let id = save_turn_checkpoint(&state, None).expect("checkpoint id");
        let checkpoint = checkpoint_root(&state).join(&id);
        let manifest: Value = serde_json::from_slice(&std::fs::read(checkpoint.join("manifest.json")).expect("manifest")).expect("manifest json");
        assert_eq!(manifest["files"].as_array().map(Vec::len), Some(1));
        let sha = sha_hex(b"before");
        assert_eq!(std::fs::read(checkpoint.join(format!("{sha}.bin"))).expect("original blob"), b"before");
        for entry in std::fs::read_dir(&checkpoint).expect("checkpoint entries") {
            let name = entry.expect("entry").file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp."), "atomic temp files are cleaned up: {name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_restore_rolls_back_partial_writes_and_reports_errors() {
        let (dir, state) = temp_state("checkpoint-rollback");
        let workspace = dir.join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");
        store_workspace_root(&state, workspace.to_str().expect("workspace path")).expect("workspace root");
        let first = workspace.join("a.txt");
        let second = workspace.join("b.txt");
        std::fs::write(&first, b"changed-a").expect("first current bytes");
        std::fs::write(&second, b"changed-b").expect("second current bytes");
        let checkpoint = checkpoint_root(&state).join("ckpt-test");
        std::fs::create_dir_all(&checkpoint).expect("checkpoint folder");
        let first_sha = sha_hex(b"original-a");
        let second_sha = sha_hex(b"original-b");
        crate::compat::atomic_write_bytes(&checkpoint.join(format!("{first_sha}.bin")), b"original-a").expect("first blob");
        crate::compat::atomic_write_bytes(&checkpoint.join(format!("{second_sha}.bin")), b"original-b").expect("second blob");
        let manifest = serde_json::json!({
            "id": "ckpt-test",
            "files": [
                { "path": first.to_string_lossy(), "origSha": first_sha, "afterSha": first_sha },
                { "path": second.to_string_lossy(), "origSha": second_sha, "afterSha": second_sha }
            ],
            "chat": null
        });
        crate::compat::atomic_write_file(&checkpoint.join("manifest.json"), &manifest.to_string()).expect("manifest");
        std::fs::remove_file(checkpoint.join(format!("{second_sha}.bin"))).expect("force second blob failure");
        let (value, status) = restore_checkpoint(&state, "ckpt-test", "files");
        assert_ne!(status, StatusCode::OK);
        assert_eq!(value["ok"], serde_json::json!(false));
        assert!(value["errors"].as_array().is_some_and(|errors| !errors.is_empty()));
        assert_eq!(std::fs::read(&first).expect("rolled back first file"), b"changed-a");
        assert_eq!(std::fs::read(&second).expect("untouched second file"), b"changed-b");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_prune_keeps_the_blobs_earlier_turns_still_reference() {
        let (dir, state) = temp_state("prune");
        let root = dir.join("data").join("checkpoints");
        std::fs::create_dir_all(&root).expect("root");
        /* Two checkpoints: one born before the cutoff - an earlier turn still references it and
           its content-addressed blob - and one born after, an orphan of a removed turn. */
        let early = String::from("ckpt-1000-aaaaaaaaaa");
        let late = String::from("ckpt-9000-bbbbbbbbbb");
        let sha = "0".repeat(64);
        for id in [&early, &late] {
            let d = root.join(id);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(format!("{sha}.bin")), b"blob").unwrap();
            let manifest = serde_json::json!({ "id": id, "files": [{ "path": "a.md", "origSha": sha, "afterSha": sha }], "chat": null });
            std::fs::write(d.join("manifest.json"), manifest.to_string()).unwrap();
        }
        let (value, status) = checkpoint_prune(&state, 5000);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["removed"], serde_json::json!(1), "the orphan goes");
        assert_eq!(value["kept"], serde_json::json!(1), "the earlier turn's checkpoint stays");
        assert!(root.join(&early).join("manifest.json").is_file(), "the earlier manifest survives");
        assert!(root.join(&early).join(format!("{sha}.bin")).is_file(), "the shared blob survives");
        assert!(!root.join(&late).exists(), "the orphaned directory is gone whole");
        let (_value, status) = checkpoint_prune(&state, 0);
        assert_eq!(status, StatusCode::BAD_REQUEST, "a zero cutoff is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /* ---- P2-1: the workspace selected at runtime drives the mention doors ---- */

    /// Selecting a workspace through the POST /api/workspace door moves the single shared active
    /// root both @mention doors walk: listing, reading, an A-to-B switch with zero stale results,
    /// the traversal guards, and the reset fallback all follow the selection.
    #[test]
    fn the_selected_workspace_root_drives_both_mention_doors() {
        let (dir, state) = temp_state("selected-root");
        // Two candidate workspaces, each with its own marker file.
        let root_a = dir.join("ws-a");
        let root_b = dir.join("ws-b");
        std::fs::create_dir_all(&root_a).expect("ws-a");
        std::fs::create_dir_all(&root_b).expect("ws-b");
        std::fs::write(root_a.join("a-note.md"), b"content of a\n").expect("a file");
        std::fs::write(root_b.join("b-note.md"), b"content of b\n").expect("b file");

        // Selecting A lists and reads A's file, and only A's.
        let chosen = store_workspace_root(&state, root_a.to_str().unwrap()).expect("A is a valid root");
        assert_eq!(chosen, std::fs::canonicalize(&root_a).unwrap(), "the store canonicalizes the pick");
        let (value, status) = mention_search(&state, br#"{"query":"note"}"#);
        assert_eq!(status, StatusCode::OK);
        let names: Vec<String> = value["files"].as_array().unwrap().iter()
            .map(|f| f["path"].as_str().unwrap_or("").to_string()).collect();
        assert!(names.contains(&String::from("a-note.md")), "A's file rides the list: {names:?}");
        assert!(!names.iter().any(|n| n.contains("b-note")), "B's file never rides while A is selected: {names:?}");
        let (value, status) = mention_read(&state, br#"{"path":"a-note.md"}"#);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["text"].as_str(), Some("content of a\n"), "the read follows the selection");

        // Switching to B leaves zero stale A results behind.
        store_workspace_root(&state, root_b.to_str().unwrap()).expect("B is a valid root");
        let (value, status) = mention_search(&state, br#"{"query":"note"}"#);
        assert_eq!(status, StatusCode::OK);
        let names: Vec<String> = value["files"].as_array().unwrap().iter()
            .map(|f| f["path"].as_str().unwrap_or("").to_string()).collect();
        assert!(names.contains(&String::from("b-note.md")), "B's file rides after the switch: {names:?}");
        assert!(!names.iter().any(|n| n.contains("a-note")), "A's file is gone the moment the switch lands: {names:?}");
        let (_value, status) = mention_read(&state, br#"{"path":"a-note.md"}"#);
        assert_ne!(status, StatusCode::OK, "A's file is unreachable once B is selected");

        // A parent segment is still refused after the selection.
        let (_value, status) = mention_read(&state, br#"{"path":"../ws-a/a-note.md"}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "the parent segment is refused under any root");

        // Resetting the selection falls back to the release's own workspace dir.
        clear_workspace_root(&state);
        let fallback = dir.join("data").join("workspace");
        std::fs::create_dir_all(&fallback).expect("fallback");
        std::fs::write(fallback.join("f-note.md"), b"content of f\n").expect("f file");
        let (value, status) = mention_search(&state, br#"{"query":"note"}"#);
        assert_eq!(status, StatusCode::OK);
        let names: Vec<String> = value["files"].as_array().unwrap().iter()
            .map(|f| f["path"].as_str().unwrap_or("").to_string()).collect();
        assert!(names.contains(&String::from("f-note.md")), "the fallback workspace rides after a reset: {names:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Invalid selections are refused cleanly and never move the active root: a missing folder and
    /// a plain file are both rejected, and a stored pointer whose folder has since moved falls back
    /// instead of handing the mention doors a scope that is not there.
    #[test]
    fn an_invalid_workspace_selection_never_moves_the_mention_root() {
        let (dir, state) = temp_state("invalid-root");
        let good = dir.join("ws-good");
        std::fs::create_dir_all(&good).expect("good root");
        std::fs::write(good.join("g-note.md"), b"g\n").expect("g file");
        store_workspace_root(&state, good.to_str().unwrap()).expect("the good root stores");

        // A missing folder and a plain file are both refused, and the good root stays active.
        let missing = dir.join("ws-missing");
        let err = store_workspace_root(&state, missing.to_str().unwrap()).expect_err("a missing folder is refused");
        assert!(err.contains("exists") || err.contains("not a folder"), "the refusal names the rule: {err}");
        let plain = dir.join("plain.txt");
        std::fs::write(&plain, b"not a folder").expect("plain file");
        let err = store_workspace_root(&state, plain.to_str().unwrap()).expect_err("a plain file is refused");
        assert!(!err.is_empty(), "the refusal carries a reason");
        let (value, status) = mention_search(&state, br#"{"query":"note"}"#);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["files"].as_array().map(|a| a.len()).unwrap_or(99), 1, "the good root is untouched: {value}");

        // A stored pointer whose folder has since moved falls back instead of being a stale scope.
        std::fs::remove_dir_all(&good).expect("the good root goes away");
        let fallback = dir.join("data").join("workspace");
        std::fs::create_dir_all(&fallback).expect("fallback");
        std::fs::write(fallback.join("f-note.md"), b"f\n").expect("f file");
        let (value, status) = mention_search(&state, br#"{"query":"note"}"#);
        assert_eq!(status, StatusCode::OK);
        let names: Vec<String> = value["files"].as_array().unwrap().iter()
            .map(|f| f["path"].as_str().unwrap_or("").to_string()).collect();
        assert!(names.contains(&String::from("f-note.md")), "the moved-away root falls back to the release dir: {names:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod checkpoint_guard_tests {
    use super::*;

    #[test]
    fn checkpoint_ids_and_blob_names_are_bounded() {
        assert!(!checkpoint_id_ok("."));
        assert!(!checkpoint_id_ok(".."));
        assert!(!checkpoint_id_ok("CON"));
        assert!(!checkpoint_id_ok("com1"));
        assert!(!checkpoint_id_ok("ckpt-1."));
        assert!(checkpoint_id_ok("ckpt-123-abc"));
        assert!(checkpoint_sha_ok(&"a".repeat(64)));
        assert!(!checkpoint_sha_ok("../outside"));
        assert!(!checkpoint_sha_ok(&"a".repeat(63)));
    }

    #[test]
    fn restore_rejects_a_bad_blob_name_without_touching_the_file() {
        let root = std::env::temp_dir().join(format!("unstrata-checkpoint-blob-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let exe = root.join("exe");
        let data = root.join("data");
        std::fs::create_dir_all(&exe).expect("workspace");
        std::fs::create_dir_all(&data).expect("data");
        let state = AppState::new(exe.clone(), data.clone());
        let victim = exe.join("victim.txt");
        std::fs::write(&victim, b"keep me").expect("victim");
        let dir = checkpoint_root(&state).join("ckpt-safe");
        std::fs::create_dir_all(&dir).expect("checkpoint");
        let manifest = serde_json::json!({
            "id": "ckpt-safe",
            "files": [{ "path": "victim.txt", "origSha": "../outside", "afterSha": null }],
            "chat": null
        });
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).expect("manifest");
        let (_value, status) = restore_checkpoint(&state, "ckpt-safe", "files");
        assert_ne!(status, StatusCode::OK, "an invalid blob name is refused");
        assert_eq!(std::fs::read(&victim).expect("victim bytes"), b"keep me");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn checkpoint_blobs_verify_bytes_and_accept_uppercase_legacy_names() {
        let root = std::env::temp_dir().join(format!("unstrata-checkpoint-hash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("checkpoint root");
        let original = b"original bytes";
        let sha = sha_hex(original);
        let upper = sha.to_ascii_uppercase();
        let blob = root.join(format!("{upper}.bin"));
        std::fs::write(&blob, original).expect("original blob");
        assert_eq!(checkpoint_blob(&root, &upper).expect("uppercase legacy blob"), original);
        std::fs::write(&blob, b"tampered bytes").expect("tampered blob");
        assert!(checkpoint_blob(&root, &upper).is_err(), "a hash-named blob must contain the named bytes");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn restore_refuses_tampered_blob_bytes_without_touching_the_target() {
        let root = std::env::temp_dir().join(format!("unstrata-checkpoint-tamper-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let exe = root.join("exe");
        let data = root.join("data");
        std::fs::create_dir_all(&exe).expect("workspace");
        std::fs::create_dir_all(&data).expect("data");
        let state = AppState::new(exe.clone(), data);
        let victim = exe.join("victim.txt");
        std::fs::write(&victim, b"keep me").expect("victim");
        let dir = checkpoint_root(&state).join("ckpt-tamper");
        std::fs::create_dir_all(&dir).expect("checkpoint");
        let sha = sha_hex(b"expected original");
        std::fs::write(dir.join(format!("{sha}.bin")), b"not the expected original").expect("tampered blob");
        let manifest = serde_json::json!({
            "id": "ckpt-tamper",
            "files": [{ "path": victim.to_string_lossy(), "origSha": sha, "afterSha": null }],
            "chat": null
        });
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).expect("manifest");
        let (_value, status) = restore_checkpoint(&state, "ckpt-tamper", "files");
        assert_ne!(status, StatusCode::OK, "tampered checkpoint bytes are refused");
        assert_eq!(std::fs::read(&victim).expect("victim bytes"), b"keep me");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prune_keeps_an_incomplete_checkpoint_instead_of_deleting_it() {
        let root = std::env::temp_dir().join(format!("unstrata-checkpoint-prune-incomplete-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = AppState::new(root.join("exe"), root.join("data"));
        let checkpoint = checkpoint_root(&state).join("ckpt-9000-incomplete");
        std::fs::create_dir_all(&checkpoint).expect("incomplete checkpoint");
        let (value, status) = checkpoint_prune(&state, 5000);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["removed"], serde_json::json!(0));
        assert_eq!(value["kept"], serde_json::json!(1));
        assert!(checkpoint.exists(), "a checkpoint still being written is not pruned");
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod spool_guard_tests {
    use super::*;

    #[test]
    fn spool_files_keep_a_text_suffix_and_their_bytes() {
        let root = std::env::temp_dir().join(format!("unstrata-spool-guard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("spool root");
        let path = spool_tool_output(&root, 42, "stdout", "captured text").expect("spool file");
        assert!(path.file_name().unwrap().to_string_lossy().ends_with(".txt"), "the public spool name stays text: {}", path.display());
        assert_eq!(std::fs::read_to_string(&path).expect("spool bytes"), "captured text");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn age_sweep_preserves_a_live_stamped_capture_and_cleans_it_after_release() {
        let root = std::env::temp_dir().join(format!("unstrata-live-capture-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("capture root");
        let path = root.join(format!("tool-capture.tmp.{}.1.1", std::process::id()));
        let file = std::fs::File::create(&path).expect("capture");
        file.set_times(std::fs::FileTimes::new().set_modified(
            std::time::SystemTime::now() - std::time::Duration::from_secs(121)
        )).expect("old capture timestamp");
        drop(file);
        let guard = LiveToolFile::new(&path);
        sweep_tool_files(&root);
        assert!(path.exists(), "a live capture is never age-swept");
        drop(guard);
        sweep_tool_files(&root);
        assert!(!path.exists(), "the same fragment is cleaned after its writer is released");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn job_poll_reads_live_then_stored_tails() {
        let root = std::env::temp_dir().join(format!("unstrata-job-poll-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("job root");
        let out = root.join("out.capture");
        let err = root.join("err.capture");
        std::fs::write(&out, b"live out\n").expect("stdout capture");
        std::fs::write(&err, b"live err\n").expect("stderr capture");
        let state = std::sync::Arc::new(AppState::new(root.clone(), root.join("data")));
        let job = ToolJob {
            id: String::from("job-test"),
            pid: 0,
            out_path: out.clone(),
            err_path: err.clone(),
            job: None,
            started: std::time::Instant::now(),
            command: String::from("test"),
            cwd: root.clone(),
            timeout_sec: 1,
            status: String::from("running"),
            exit_code: -1,
            reason: String::new(),
            duration_ms: 0,
            stdout_tail: String::from("stored out"),
            stderr_tail: String::from("stored err"),
        };
        state.tools_jobs.lock().expect("jobs").insert(job.id.clone(), job);
        let body = br#"{"job_id":"job-test"}"#;
        let (value, status) = tools_job_poll(&state, body).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["stdout"], serde_json::json!("live out"));
        assert_eq!(value["stderr"], serde_json::json!("live err"));
        {
            let mut jobs = state.tools_jobs.lock().expect("jobs");
            let job = jobs.get_mut("job-test").expect("job");
            job.status = String::from("finished");
            job.exit_code = 0;
            job.duration_ms = 42;
            job.stdout_tail = String::from("final out");
            job.stderr_tail = String::from("final err");
            job.reason = String::from("done");
        }
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&err);
        let (value, status) = tools_job_poll(&state, body).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["stdout"], serde_json::json!("final out"));
        assert_eq!(value["stderr"], serde_json::json!("final err"));
        assert_eq!(value["duration_ms"], serde_json::json!(42));
        assert!(state.tools_jobs.lock().expect("jobs").is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}

