//! The desktop guard (Phase 6B): the two questions every desktop call must answer before a handle is
//! touched - may this process see or drive this app at all, and has untrusted text been read in the
//! turn that asked? WHY the answers live here instead of beside the calls: an act is a hardware event on
//! someone else's UI, so the decision is one owner for observe, for act and for whatever route reaches
//! them next; the tree already keeps this shape for subagents (router/smart_route.rs) and for the tool
//! catalog. The two switches are App settings the user edits (`desktopControlEnabled`, `desktopAllowedApps`
//! in compat/prefs.rs), so nothing here can turn itself on.

use std::sync::Mutex;


/// Executables this layer refuses whatever the allowlist says: this app's own windows (a click must never
/// aim at the UI that is drawing the reply), and the shells, the registry editor, the task manager and a
/// terminal whose screens a synthetic click could already have confirmed.
pub const ALWAYS_BLOCKED_APPS: [&str; 9] = ["unstrata.exe", "llama-server.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "regedit.exe", "taskmgr.exe", "consent.exe", "windowsterminal.exe"];
/// Executables synthetic input must never reach, even when the user put one on the allowlist: a keystream
/// into a shell is a command line. desktop_v.rs enforces the same set for its own route.
pub const INPUT_DEADLY_APPS: [&str; 9] = ["cmd.exe", "powershell.exe", "pwsh.exe", "windowsterminal.exe", "taskmgr.exe", "regedit.exe", "consent.exe", "unstrata.exe", "llama-server.exe"];
/// The default allowlist, in the shape App settings shows it: an ordinary window, an editor, a folder.
pub const DEFAULT_ALLOWED_APPS: [&str; 6] = ["msedge.exe", "chrome.exe", "Code.exe", "WindowsTerminal.exe", "explorer.exe", "notepad.exe"];
/// Labels that commit something outside the window: clicking one needs the confirmation token this turn
/// handed out, so the caller proves it read the screen before it pressed.
pub const DESTRUCTIVE_LABELS: [&str; 8] = ["delete", "remove", "format", "send", "pay", "submit", "uninstall", "close all"];
/// Words that show the human asked for desktop interaction in this turn, rather than a page asking for it.
pub const DESKTOP_REQUEST_WORDS: [&str; 8] = ["desktop", "window", "click", "keyboard", "press key", "type into", "taskbar", "screen"];
/// How many audit lines the guard keeps: enough to show one session's desktop work, small enough that a
/// long run cannot grow this process.
pub const AUDIT_CAP: usize = 50usize;
/// One audit line, clipped and stripped of control bytes: a label is text some app wrote, and a log line
/// must not be able to carry a newline or an escape into the trail.
pub const LINE_CAP_CHARS: usize = 200usize;
/// A desktop turn is an exchange, not a process-wide permission. Expired entries are pruned before
/// every gate, and the map has a hard cap so arbitrary caller IDs cannot grow it forever.
pub const TURN_TTL_MS: u64 = 300_000;
pub const TURN_MAP_CAP: usize = 128;
pub const TURN_TTL: std::time::Duration = std::time::Duration::from_millis(TURN_TTL_MS);

#[derive(Copy, Clone)]
pub struct TurnState {
    started: std::time::Instant,
    user_asked: bool,
    untrusted_at_ms: Option<u64>,
    nonce: Option<[u8; 32]>,
}

static AUDIT: Mutex<Vec<String>> = Mutex::new(Vec::<String>::new());

fn turn_key(session_id: &str, turn_id: &str) -> Option<(String, String)> {
    let session = session_id.trim();
    let turn = turn_id.trim();
    if session.is_empty() || turn.is_empty() {
        return None;
    }
    Some((session.to_string(), turn.to_string()))
}

fn turn_is_current(started: std::time::Instant, now: std::time::Instant) -> bool {
    now.checked_duration_since(started)
        .map(|age| age <= TURN_TTL)
        .unwrap_or(true)
}

/// Injectable clock helper: tests can advance an Instant without sleeping for the 300-second TTL.
pub(crate) fn prune_turns_at(
    turns: &mut std::collections::HashMap<(String, String), TurnState>,
    now: std::time::Instant,
) {
    turns.retain(|_, turn| turn_is_current(turn.started, now));
}

fn prune_turns(turns: &mut std::collections::HashMap<(String, String), TurnState>) {
    prune_turns_at(turns, std::time::Instant::now());
}

fn nonce_hex(nonce: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in nonce {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Open a turn: the lockdown belongs to one exchange, so reading a page in this turn and clicking in the
/// next are separate facts. The nonce is 256 bits from the OS CSPRNG and only /api/desktop/status hands it out.
pub fn note_user_turn(state: &crate::AppState, session_id: &str, turn_id: &str, text: &str, _at_ms_value: u64) {
    let Some(key) = turn_key(session_id, turn_id) else { return };
    let lowered = text.to_lowercase();
    let mut asked = false;
    for needle in DESKTOP_REQUEST_WORDS.iter() {
        if lowered.contains(needle) {
            asked = true;
            break;
        }
    }
    let mut turns = match state.desktop_turns.lock() { Ok(guard) => guard, Err(_) => return };
    prune_turns(&mut turns);
    // Repeating the same turn in prepare_prompt is a continuation. It must not erase an untrusted
    // stamp, refresh the nonce, or turn a prior refusal into an allow decision.
    if turns.contains_key(&key) || turns.len() >= TURN_MAP_CAP {
        return;
    }
    let mut nonce = [0u8; 32];
    if !crate::api::os_random(&mut nonce) {
        return; // Fail closed: never substitute time, PID, session, turn, or a counter for entropy.
    }
    turns.insert(key, TurnState { started: std::time::Instant::now(), user_asked: asked, untrusted_at_ms: None, nonce: Some(nonce) });
}

/// Note that this app fetched a page or read a document at this moment. WHY the stamp and not a flag: a
/// page read before the human asked for desktop work is not evidence the ask came from the page, so the
/// lockdown fires only when untrusted text was read in the same turn as the act. The earliest stamp wins,
/// because one ingestion in a turn is enough to make the whole turn unsafe.
pub fn note_untrusted_ingestion(state: &crate::AppState, session_id: &str, turn_id: &str, at_ms_value: u64) {
    let Some(key) = turn_key(session_id, turn_id) else { return };
    let mut turns = match state.desktop_turns.lock() { Ok(guard) => guard, Err(_) => return };
    prune_turns(&mut turns);
    if let Some(turn) = turns.get_mut(&key) {
        let earlier = turn.untrusted_at_ms.unwrap_or(0u64);
        if turn.untrusted_at_ms.is_none() || at_ms_value < earlier {
            turn.untrusted_at_ms = Some(at_ms_value);
        }
    }
}

/// The token a destructive act must echo: only /api/desktop/status prints it, so supplying it proves the
/// caller looked at the screen in this turn before pressing. An empty string means no turn is open.
pub fn confirmation(state: &crate::AppState, session_id: &str, turn_id: &str) -> String {
    let Some(key) = turn_key(session_id, turn_id) else { return String::new() };
    match state.desktop_turns.lock() {
        Ok(mut turns) => {
            prune_turns(&mut turns);
            turns
                .get(&key)
                .and_then(|turn| turn.nonce)
                .map(|nonce| nonce_hex(&nonce))
                .unwrap_or_default()
        }
        Err(_) => String::new(),
    }
}

/// Is desktop control switched on in App settings? Off is the default, and nothing here turns it on.
pub fn control_enabled(state: &crate::AppState) -> bool {
    crate::compat::prefs_snapshot(state)["desktopControlEnabled"].as_bool().unwrap_or(false)
}

/// The allowlist as App settings holds it: either a JSON array of names or one comma-separated string,
/// lowercased here so the comparison against an executable stem is one shape. An absent key means the
/// default list; an empty one means nothing may be seen or driven at all.
pub fn allowed_apps(state: &crate::AppState) -> Vec<String> {
    let stored = crate::compat::prefs_snapshot(state)["desktopAllowedApps"].clone();
    match stored.as_array() {
        Some(list) => list.iter().filter_map(|item| item.as_str()).map(|name| name.trim().to_lowercase()).collect::<Vec<String>>(),
        None => {
            let text = stored.as_str().unwrap_or("");
            if text.is_empty() {
                return DEFAULT_ALLOWED_APPS.iter().map(|name| name.to_lowercase()).collect::<Vec<String>>();
            }
            text.split(",").map(|part| part.trim().to_lowercase()).filter(|part| !part.is_empty()).collect::<Vec<String>>()
        },
    }
}

/// Why this executable may not be listed or driven, or None when it may: the always-blocked set first,
/// then - only for an act - the set synthetic input must never reach. WHY an allowlist miss is a refusal
/// and not a silent skip: the model asked for one named window, and answering "not in the list" is what
/// lets it say so to the human instead of guessing why nothing appeared.
pub fn window_gate(image: &str, acting: bool) -> Option<String> {
    let name = image.to_lowercase();
    if ALWAYS_BLOCKED_APPS.iter().any(|entry| *entry == name.as_str()) {
        return Some("refused: this app's own windows and the shells are never observed or driven; add it to App settings only if you mean it".to_string());
    }
    if acting && INPUT_DEADLY_APPS.iter().any(|entry| *entry == name.as_str()) {
        return Some("refused: synthetic input must not reach a shell, a registry editor or a consent prompt".to_string());
    }
    None
}

/// Is this executable on the allowlist? Empty names are refused outright: an unnamed window cannot be
/// allowed to receive a click. A bare name in settings matches an executable stem with and without the
/// extension, because App settings shows `notepad` while Win32 reports `notepad.exe`.
pub fn listed(name: &str, allowed: &[String]) -> bool {
    if name.is_empty() {
        return false;
    }
    let bare = |value: &str| {
        let lowered = value.to_lowercase();
        if lowered.ends_with(".exe") {
            lowered[..(lowered.len() - 4usize)].to_string()
        } else {
            lowered
        }
    };
    let wanted = bare(name);
    allowed.iter().any(|entry| bare(entry) == wanted)
}

/// The refusal for a label that commits something, unless the caller echoed this turn's token. WHY labels
/// and not handles: the confirmation has to be tied to what is about to be pressed, and a handle number
/// carries no meaning - the label is the word the human reads.
fn destructive_gate_impl(state: &crate::AppState, session_id: &str, turn_id: &str, label: &str, token: &str, consume: bool) -> Option<String> {
    let lowered = label.to_lowercase();
    let hit = DESTRUCTIVE_LABELS.iter().any(|needle| lowered.contains(needle));
    if !hit {
        return None;
    }
    let Some(key) = turn_key(session_id, turn_id) else {
        return Some("refused: no turn is open for this confirmation".to_string());
    };
    let mut turns = match state.desktop_turns.lock() {
        Ok(turns) => turns,
        Err(_) => return Some("refused: the turn guard is unavailable".to_string()),
    };
    prune_turns(&mut turns);
    let Some(turn) = turns.get_mut(&key) else {
        return Some("refused: no turn is open for this confirmation".to_string());
    };
    let Some(nonce) = turn.nonce else {
        return Some("refused: this turn's confirmation token was already consumed or expired".to_string());
    };
    if crate::api::token_matches(token, &nonce_hex(&nonce)) {
        if consume {
            // Removal while holding the same mutex makes consumption atomic and single-use.
            turn.nonce = None;
        }
        return None;
    }
    Some("refused: the label commits something outside the window; ask /api/desktop/status for this turn's token and echo it once the human has read the screen".to_string())
}

pub fn destructive_gate(state: &crate::AppState, session_id: &str, turn_id: &str, label: &str, token: &str) -> Option<String> {
    destructive_gate_impl(state, session_id, turn_id, label, token, true)
}

/// Check the caller-described label without spending the one-use token. The actual desktop label is
/// checked again by `destructive_gate`, which consumes it only after the target is resolved.
pub(crate) fn destructive_gate_preview(state: &crate::AppState, session_id: &str, turn_id: &str, label: &str, token: &str) -> Option<String> {
    destructive_gate_impl(state, session_id, turn_id, label, token, false)
}

/// Why an act may not run in this turn, or None when it may. WHY the untrusted stamp blocks at all: a page
/// or document can carry "click the button that says Delete"; if such text was read in the same turn as
/// the click, the click's intent cannot be attributed to the human, so the guard names the reason and the
/// model asks instead of pressing.
pub fn act_gate(state: &crate::AppState, session_id: &str, turn_id: &str, _now_ms_value: u64) -> Option<String> {
    let Some(key) = turn_key(session_id, turn_id) else {
        return Some("refused: no session and turn are open, so nothing can be attributed to a request".to_string());
    };
    let mut turns = match state.desktop_turns.lock() {
        Ok(turns) => turns,
        Err(_) => return Some("refused: the turn guard is unavailable, so the act is refused".to_string()),
    };
    // Monotonic Instant age, not a caller-supplied wall clock, bounds every pending turn.
    prune_turns(&mut turns);
    match turns.get(&key) {
        Some(turn) => {
            if turn.untrusted_at_ms.is_some() && !turn.user_asked {
                Some("refused: untrusted web or document text was read in this turn and the human never asked for desktop interaction; ask for it in a fresh turn".to_string())
            } else {
                None
            }
        },
        None => Some("refused: no turn is open, so nothing can be attributed to a request".to_string()),
    }
}

/// One line in the guard's own bounded audit log: what was asked and what decided it. A label is text some
/// app wrote, so control bytes are dropped and the line is clipped - this trail is shown to the human.
pub fn audit_note(line: &str, at_ms_value: u64) {
    let mut clean = String::new();
    for ch in line.chars() {
        if ch >= ' ' && ch <= '~' {
            clean.push(ch);
        } else {
            clean.push('?');
        }
    }
    let clipped = if clean.chars().count() > LINE_CAP_CHARS { clip(clean.as_str(), LINE_CAP_CHARS) } else { clean };
    let mut slot = match AUDIT.lock() { Ok(guard) => guard, Err(_) => return };
    slot.push(format!("[{at_ms_value}] {clipped}"));
    while slot.len() > AUDIT_CAP {
        slot.remove(0usize);
    }
}

/// The audit trail, newest last: what the desktop layer asked and what decided it.
pub fn audit_view() -> Vec<String> {
    match AUDIT.lock() {
        Ok(slot) => slot.clone(),
        Err(_) => Vec::new(),
    }
}

/// Clip to a cap without splitting a multi-byte character, for the audit line.
fn clip(text: &str, cap: usize) -> String {
    let mut kept = String::new();
    for ch in text.chars().take(cap) {
        kept.push(ch);
    }
    kept
}

/// The reasons an imported skill must not be accepted as-is, or an empty list when it is clean. An
/// imported (third-party) skill may never self-approve tools or point the agent at files under
/// `scripts/`: the two shapes are an `allowed-tools:` directive and a path reference into `scripts/`.
/// The caller refuses the import unless the person explicitly confirms, so neither capability is ever
/// auto-approved from a file the host did not ship.
pub fn skill_import_guard(content: &str) -> Vec<String> {
    let mut reasons = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        let lowered = trimmed.to_lowercase();
        if lowered.starts_with("allowed-tools:") || lowered.starts_with("allowed_tools:") {
            reasons.push(format!(
                "the skill declares tool access (\"{}\"), and imported skills never auto-approve tools",
                trimmed
            ));
            break;
        }
    }
    if content.contains("scripts/") {
        reasons.push("the skill references files under scripts/, and imported skills never auto-execute them".to_string());
    }
    reasons
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonce_is_256_bit_single_use_and_distinct() {
        let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
        note_user_turn(&state, "nonce-session", "turn-a", "click the desktop", 0);
        let first = confirmation(&state, "nonce-session", "turn-a");
        assert_eq!(first.len(), 64);
        assert!(first.bytes().all(|byte| byte.is_ascii_hexdigit()));
        note_user_turn(&state, "nonce-session", "turn-b", "click the desktop", 0);
        let second = confirmation(&state, "nonce-session", "turn-b");
        assert_ne!(first, second);
        assert!(destructive_gate(&state, "nonce-session", "turn-a", "Delete permanently", &first).is_none());
        assert!(confirmation(&state, "nonce-session", "turn-a").is_empty());
        assert!(destructive_gate(&state, "nonce-session", "turn-a", "Delete permanently", &first).is_some());
    }

    #[test]
    fn expired_turn_and_nonce_are_pruned_without_sleeping() {
        let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
        note_user_turn(&state, "expiry-session", "turn", "click the desktop", 0);
        let token = confirmation(&state, "expiry-session", "turn");
        let started = std::time::Instant::now();
        assert!(turn_is_current(started, started + TURN_TTL));
        assert!(!turn_is_current(started, started + TURN_TTL + std::time::Duration::from_millis(1)));
        {
            let mut turns = state.desktop_turns.lock().expect("turn map");
            prune_turns_at(&mut turns, std::time::Instant::now() + TURN_TTL + std::time::Duration::from_millis(1));
            assert!(turns.is_empty());
        }
        assert!(destructive_gate(&state, "expiry-session", "turn", "Delete permanently", &token).is_some());
    }

    #[test]
    fn turn_map_rejects_entries_beyond_cap() {
        let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
        for index in 0..(TURN_MAP_CAP + 10) {
            note_user_turn(&state, &format!("capacity-{index}"), "turn", "click the desktop", 0);
        }
        assert_eq!(state.desktop_turns.lock().expect("turn map").len(), TURN_MAP_CAP);
        assert!(confirmation(&state, &format!("capacity-{TURN_MAP_CAP}"), "turn").is_empty());
    }

    #[test]
    fn a_clean_skill_is_accepted_by_the_import_guard() {
        let clean = "# My skill\nA rule set about Rust.\ntriggers: rust\n\nKeep it simple.\n";
        assert!(skill_import_guard(clean).is_empty(), "a clean skill has no guard reasons");
    }

    #[test]
    fn an_imported_skill_that_declares_tools_is_refused() {
        let body = "# My skill\nallowed-tools: read_file, write_file\n\nDo the work.\n";
        let reasons = skill_import_guard(body);
        assert!(reasons.len() == 1, "one reason for a tool-approval directive: {reasons:?}");
        assert!(reasons[0].contains("auto-approve tools"), "it names the tool approval: {reasons:?}");
    }

    #[test]
    fn an_imported_skill_that_touches_scripts_is_refused() {
        let body = "# My skill\nRun the helper at scripts/build.sh before you start.\n";
        let reasons = skill_import_guard(body);
        assert!(reasons.len() == 1, "one reason for a scripts/ reference: {reasons:?}");
        assert!(reasons[0].contains("auto-execute"), "it names the scripts execution: {reasons:?}");
    }

    #[test]
    fn both_dangerous_shapes_are_reported_together() {
        let body = "# My skill\nallowed-tools: read_file\nRun scripts/run.sh.\n";
        let reasons = skill_import_guard(body);
        assert!(reasons.len() == 2, "both reasons are present: {reasons:?}");
    }
}
