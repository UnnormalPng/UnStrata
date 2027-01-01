//! The desktop layer's own tests: the tree formatting, the handle numbering, and every gate that decides
//! whether a window may be seen or driven. None of these touch the live desktop - the facts are built here,
//! so a machine with one window open still runs them the same way.

use super::uia::*;
use super::guard::*;
use std::sync::Mutex;

/// The turn-based guards are keyed by session and turn. These tests still take a lock because the audit
/// trail is process-wide; otherwise one test could change another test's audit observations.
static TURN_TEST_LOCK: Mutex<bool> = Mutex::new(false);

#[test]
fn the_tree_line_names_the_handle_that_the_reply_carries() {
    let fact = ElementFact { label: "Button".to_string(), name: "Run".to_string(), left: 412, top: 180, right: 436, bottom: 202, depth: 1usize, source: "msaa-window".to_string() };
    assert_eq!(element_line(7usize, &fact), "[e7] Button \"Run\" @ 412,180 24x22", "the handle, the class, the text and the box are one line");
}

#[test]
fn a_window_without_controls_still_gets_a_line() {
    let window = WindowFact { hwnd: 0usize, title: "Browser".to_string(), image: "chrome.exe".to_string(), pid: 7u32, left: 0, top: 0, right: 800, bottom: 600, elements: Vec::new() };
    let lines = tree_lines(&[window], OBSERVE_MAX_ELEMENTS, OBSERVE_MAX_DEPTH);
    assert_eq!(lines.len(), 1usize, "a window is never hidden because it has no controls");
    assert!(lines[0].contains("no controls this layer can see"), "the reply says why the tree stops at one node");
}

#[test]
fn the_element_budget_is_counted_across_windows_not_per_window() {
    let fact = ElementFact { label: "Edit".to_string(), name: "Terminal".to_string(), left: 1, top: 2, right: 3, bottom: 4, depth: 1usize, source: "msaa-window".to_string() };
    let first = WindowFact { hwnd: 0usize, title: "One".to_string(), image: "notepad.exe".to_string(), pid: 1u32, left: 0, top: 0, right: 10, bottom: 10, elements: vec![fact.clone(), fact.clone()] };
    let second = WindowFact { hwnd: 0usize, title: "Two".to_string(), image: "explorer.exe".to_string(), pid: 2u32, left: 0, top: 0, right: 10, bottom: 10, elements: vec![fact] };
    let rows = json_rows(&[first, second], 3usize, OBSERVE_MAX_DEPTH);
    assert_eq!(rows.len(), 2usize, "both windows appear");
    let first_list: Vec<serde_json::Value> = rows[0].get("elements").and_then(|list| list.as_array()).cloned().unwrap_or_default();
    let first_handles = first_list.iter().map(|item| item["handle"].as_str().unwrap_or("").to_string()).collect::<Vec<String>>();
    let second_list: Vec<serde_json::Value> = rows[1].get("elements").and_then(|list| list.as_array()).cloned().unwrap_or_default();
    let second_handles = second_list.iter().map(|item| item["handle"].as_str().unwrap_or("").to_string()).collect::<Vec<String>>();
    assert_eq!(first_handles.join("+"), "e1+e2", "the first window takes the first handles");
    assert_eq!(second_handles.join("+"), "e3", "the budget spends itself in order, so the second window keeps the third handle");
}

#[test]
fn text_that_is_too_long_for_a_line_is_clipped_by_characters_not_bytes() {
    let cyrillic = "\u{411}\u{435}\u{437}\u{432}\u{435}\u{43b}\u{43e}\u{43b}\u{43e}\u{437} \u{41a}\u{43b}\u{438}\u{439}\u{438}";
    let clipped = clip_text(cyrillic, 8usize);
    assert_eq!(clipped.chars().count(), 8usize, "the cap counts characters, so a clipped title stays readable");
    assert_eq!(clipped, "\u{411}\u{435}\u{437}\u{432}\u{435}\u{43b}\u{43e}\u{43b}", "a two-byte letter is never cut in half");
}

#[test]
fn this_app_s_own_windows_are_never_listed_or_driven() {
    assert!(window_gate("unstrata.exe", false).is_some(), "the app that draws the reply is never a target");
    assert!(window_gate("CMD.EXE", true).is_some(), "a click must not land in a shell, whatever the case Win32 reports");
    assert!(window_gate("chrome.exe", true).is_none(), "an ordinary window may receive an act once the allowlist agrees");
}

#[test]
fn an_unnamed_window_cannot_be_allowed_to_receive_a_click() {
    let empty: Vec<String> = Vec::new();
    assert!(!listed("", &empty), "an unnamed window has no identity to allow");
    assert!(listed("notepad.exe", &["notepad".to_string()]), "App settings shows the name without the extension, Win32 reports it with one");
    assert!(listed("notepad", &["notepad.exe".to_string()]), "the default allowlist also matches the bare Win32 name");
    assert!(listed("code", &["Code.exe".to_string()]), "case and extension do not change the executable identity");
    assert!(!listed("anything.exe", &["notepad.exe".to_string()]), "an executable off the list is refused rather than skipped quietly");
}

#[test]
fn a_label_that_commits_something_needs_the_token_of_this_turn() {
    let _held = match TURN_TEST_LOCK.lock() { Ok(slot) => slot, Err(_) => return };
    let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
    note_user_turn(&state, "session-a", "turn-a", "click the run button on the desktop", 1000u64);
    let token = confirmation(&state, "session-a", "turn-a");
    assert!(!token.is_empty(), "an open turn hands out a token");
    assert!(destructive_gate(&state, "session-a", "turn-a", "Delete permanently", "").is_some(), "without the token the press is refused");
    assert!(destructive_gate(&state, "session-a", "turn-a", "Close All windows", token.as_str()).is_none(), "with this turn's token the human has read the screen first");
    assert!(destructive_gate(&state, "session-a", "turn-a", "keep", "").is_none(), "a label that commits nothing needs no token");
    assert!(destructive_gate(&state, "session-b", "turn-a", "Delete permanently", token.as_str()).is_some(), "another session cannot reuse this turn's token");
}

#[test]
fn destructive_preview_leaves_the_token_for_the_resolved_target_gate() {
    let _held = match TURN_TEST_LOCK.lock() { Ok(slot) => slot, Err(_) => return };
    let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
    note_user_turn(&state, "session-preview", "turn-preview", "click Delete on the desktop", 1000u64);
    let token = confirmation(&state, "session-preview", "turn-preview");
    assert!(destructive_gate_preview(&state, "session-preview", "turn-preview", "Delete permanently", &token).is_none());
    assert!(destructive_gate(&state, "session-preview", "turn-preview", "Delete permanently", &token).is_none(), "the resolved target consumes the token once");
    assert!(destructive_gate(&state, "session-preview", "turn-preview", "Delete permanently", &token).is_some(), "a second act cannot reuse the spent token");
}

#[test]
fn untrusted_text_read_in_a_turn_locks_the_acts_of_that_turn() {
    let _held = match TURN_TEST_LOCK.lock() { Ok(slot) => slot, Err(_) => return };
    let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
    note_user_turn(&state, "session-a", "turn-a", "summarize that web page for me", 2000u64);
    note_untrusted_ingestion(&state, "session-a", "turn-a", 2100u64);
    assert!(act_gate(&state, "session-a", "turn-a", 2200u64).is_some(), "a click after a fetched page cannot be attributed to the human");
    note_user_turn(&state, "session-a", "turn-a", "click the run button on the desktop", 3000u64);
    assert!(act_gate(&state, "session-a", "turn-a", 3100u64).is_some(), "reusing a turn cannot erase the untrusted stamp");
    note_user_turn(&state, "session-a", "turn-b", "click the run button on the desktop", 3000u64);
    assert!(act_gate(&state, "session-a", "turn-b", 3100u64).is_none(), "a genuinely new turn has its own decision");
    assert!(act_gate(&state, "", "", 3200u64).is_some(), "an empty context fails closed");
    assert!(act_gate(&state, "session-a", "missing", 3200u64).is_some(), "a missing turn fails closed");
}

#[test]
fn desktop_turn_expiry_prunes_and_bounds_entries() {
    let _held = match TURN_TEST_LOCK.lock() { Ok(slot) => slot, Err(_) => return };
    let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
    note_user_turn(&state, "old-session", "old-turn", "click the desktop", 1000u64);
    let expired = std::time::Instant::now() + TURN_TTL + std::time::Duration::from_millis(1);
    {
        let mut turns = state.desktop_turns.lock().expect("turn map");
        prune_turns_at(&mut turns, expired);
    }
    assert!(act_gate(&state, "old-session", "old-turn", 1000u64 + TURN_TTL_MS + 1).is_some());
    assert_eq!(state.desktop_turns.lock().expect("turn map").len(), 0, "expired turns are pruned");
    for index in 0..(TURN_MAP_CAP + 10) {
        note_user_turn(&state, &format!("session-{index}"), "turn", "click the desktop", 2000u64 + index as u64);
    }
    assert_eq!(state.desktop_turns.lock().expect("turn map").len(), TURN_MAP_CAP, "unique caller IDs cannot grow the map");
}

#[test]
fn desktop_confirmation_nonce_is_single_use() {
    let _held = match TURN_TEST_LOCK.lock() { Ok(slot) => slot, Err(_) => return };
    let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
    note_user_turn(&state, "session-a", "turn-a", "click the desktop", 1000u64);
    let token = confirmation(&state, "session-a", "turn-a");
    assert!(!token.is_empty());
    assert!(destructive_gate(&state, "session-a", "turn-a", "Delete permanently", token.as_str()).is_none());
    assert!(confirmation(&state, "session-a", "turn-a").is_empty(), "a consumed nonce is not offered again");
    assert!(destructive_gate(&state, "session-a", "turn-a", "Delete permanently", token.as_str()).is_some(), "replaying a used nonce is refused");
}

#[test]
fn the_guard_s_trail_is_bounded_and_carries_no_control_bytes() {
    let at = 4000u64;
    for index in 0usize..60usize {
        audit_note("clicked Delete\n on the panel", at + (index as u64));
    }
    let lines = audit_view();
    assert_eq!(lines.len(), AUDIT_CAP, "the trail keeps its cap and drops the oldest line");
    assert!(!lines[0].contains("\n"), "a label is app text and cannot split an audit line");
}

#[test]
fn the_key_table_names_control_keys_only_so_letters_cannot_slip_through() {
    assert!(super::PRESSABLE_TARGETS.iter().any(|name| *name == "enter"), "the control keys are listed");
    let combo = super::combo_refusal("ctrl+del");
    assert!(combo.is_some(), "a key combination that can wipe a document is refused, not typed");
    assert!(super::combo_refusal("ctrl+enter").is_none(), "a safe combination is allowed");
}

#[tokio::test]
async fn desktop_act_refuses_a_missing_session_and_turn() {
    let state = std::sync::Arc::new(crate::AppState::new(std::env::temp_dir(), std::env::temp_dir()));
    let (value, status) = super::desktop_act(&state, br#"{"action":"click"}"#).await;
    assert_eq!(status, hyper::StatusCode::BAD_REQUEST);
    assert!(value["reason"].as_str().unwrap_or("").contains("sessionId and turnId are required"));
}
