//! The desktop layer's front door (Phase 6B): what the local UI and the tool catalog may ask of the
//! desktop, in this process. Two questions decide every call before a handle is touched - which app this
//! window belongs to (guard.rs) and whether one app answered within its budget (uia.rs). WHY these two
//! doors instead of one: `observe` reads, `act` writes hardware events into someone else's UI, and the
//! difference is who may be blamed for the effect, so the read path never runs a gate that only matters
//! for input and the write path runs every one of them.
//!
//! Every handle call runs inside spawn_blocking, so the window's message pump is not this app's thread,
//! and the whole walk gets one strict budget: a window that stops answering costs OBSERVE_BUDGET_MS and
//! nothing more. Handles never cross out of the blocking task that made them - `act` re-walks the desktop
//! inside one task and drives what it found there, so a handle from an earlier reply is never trusted as
//! still alive.

pub(crate) mod guard;
pub(crate) mod uia;

#[cfg(test)]
pub(crate) mod tests;

use serde_json::Value;
use std::ffi::c_void;
use std::time::Duration;


use crate::api::pinned_coord;



use crate::win::{Input, InputUnion, KeyInput, INPUT_KEYBOARD, send_inputs, flush_stuck_modifiers, window_action};

/// The one budget a whole desktop walk gets, in milliseconds: the census and the drive both pay it, so a
/// window whose deferral never returns costs this much instead of freezing the reply.
pub const OBSERVE_BUDGET_MS: u64 = 5000u64;

/// The control keys press_key may combine with a modifier. Characters are refused on their own because
/// typing them is what type_text does, and a keystroke that means a letter should not arrive through a
/// route named after a combination.
pub const PRESSABLE_TARGETS: [&str; 10] = ["esc", "enter", "tab", "backspace", "space", "up", "down", "left", "right", "home"];
/// The modifiers press_key may hold down, in the order they are released.
pub const PRESSABLE_MODIFIERS: [&str; 4] = ["ctrl", "alt", "shift", "win"];

/// The virtual key for one control name, or None when this app does not know that key at all. These are
/// the Win32 VK codes for the control keys only - a letter is not in this table on purpose.
fn vk_for(name: &str) -> Option<u32> {
    match name {
        "esc" => Some(0x1Bu32),
        "enter" => Some(0x0Du32),
        "tab" => Some(0x09u32),
        "backspace" => Some(0x08u32),
        "space" => Some(0x20u32),
        "up" => Some(0x26u32),
        "down" => Some(0x27u32),
        "left" => Some(0x25u32),
        "right" => Some(0x27u32),
        "home" => Some(0x24u32),
        "ctrl" => Some(0x11u32),
        "alt" => Some(0x12u32),
        "shift" => Some(0x10u32),
        "win" => Some(0x5Bu32),
        _ => None,
    }
}

/// One key event in this crate's INPUT layout: a press carries no flag, a release carries KEYEVENTF_KEYUP.
fn key_event(code: u32, releasing: bool) -> Input {
    Input {
        kind: INPUT_KEYBOARD,
        data: InputUnion {
            key: KeyInput {
                vk: (code as u16),
                scan: 0,
                flags: if releasing { 0x0002u32 } else { 0u32 },
                time: 0,
                extra: 0,
            },
        },
    }
}

/// The events for one combination: every modifier is pressed first, the target key taps, and the modifiers
/// release in reverse so a held modifier cannot leak into the next action.
fn press_events(combo: &str) -> Vec<Input> {
    let mut mods: Vec<u32> = Vec::new();
    let mut target = 0u32;
    for raw in combo.split("+") {
        let name = raw.trim().to_lowercase();
        match vk_for(name.as_str()) {
            Some(code) => {
                if PRESSABLE_MODIFIERS.iter().any(|entry| *entry == name.as_str()) {
                    mods.push(code);
                } else if target == 0u32 {
                    target = code;
                }
            },
            None => {},
        }
    }
    let mut events: Vec<Input> = Vec::new();
    for code in mods.iter() {
        events.push(key_event(*code, false));
    }
    if target != 0u32 {
        events.push(key_event(target, false));
        events.push(key_event(target, true));
    }
    for code in mods.iter().rev() {
        events.push(key_event(*code, true));
    }
    events
}

/// The reason a combination is refused: an unknown name is not guessed at, and two targets are ambiguous.
fn combo_refusal(combo: &str) -> Option<String> {
    let mut target_count = 0usize;
    for raw in combo.split("+") {
        let name = raw.trim().to_lowercase();
        if name.is_empty() {
            return Some("refused: the combination names no key".to_string());
        }
        match vk_for(name.as_str()) {
            Some(_) => {
                if !PRESSABLE_MODIFIERS.iter().any(|entry| *entry == name.as_str()) {
                    target_count += 1usize;
                }
            },
            None => return Some(format!("refused: this app knows the control keys in {0} and the modifiers in {1} only, and {2} is not one of them", PRESSABLE_TARGETS.join(", "), PRESSABLE_MODIFIERS.join(", "), name)),
        }
    }
    if target_count != 1usize {
        return Some("refused: a combination needs exactly one control key; characters go through type_text".to_string());
    }
    None
}

/// The actions this door accepts, so an unknown one answers with the real list.
pub const ACT_NAMES: [&str; 4] = ["click", "type_text", "press_key", "focus_window"];

/// One desktop read: every visible window this process may see, as a bounded tree of handles. The reply
/// carries both shapes - `tree` is what a model quotes to the human, `windows` is what it acts on - and
/// they share one numbering, so `[e7]` in prose is `[e7]` in the request that follows.
pub(crate) async fn desktop_observe(state: &crate::AppState, body: &[u8]) -> (Value, hyper::StatusCode) {
    let parsed: serde_json::Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(_) => return (refusal("body is not json"), hyper::StatusCode::BAD_REQUEST),
    };
    let filter = parsed["window"].as_str().map(str::trim).filter(|text| !text.is_empty()).map(String::from);
    let asked_elements = parsed["maxElements"].as_u64().unwrap_or(uia::OBSERVE_MAX_ELEMENTS as u64);
    let max_elements = if asked_elements > uia::OBSERVE_MAX_ELEMENTS as u64 {
        uia::OBSERVE_MAX_ELEMENTS
    } else {
        asked_elements as usize
    };

    if !guard::control_enabled(state) {
        let reason = "desktop control is off: turn it on in App settings (desktopControlEnabled) before anything can be observed";
        guard::audit_note("observe refused: control off", crate::api::now_ms());
        return (refusal(reason), hyper::StatusCode::BAD_REQUEST);
    }

    let allowed = guard::allowed_apps(state);
    let walked = tokio::time::timeout(
        Duration::from_millis(OBSERVE_BUDGET_MS),
        tokio::task::spawn_blocking(move || uia::census(filter)),
    )
    .await;
    let found: Vec<uia::WindowFact> = match walked {
        Ok(Ok(list)) => list,
        Ok(Err(_)) => {
            let reason = "the desktop walk stopped: the task that read the windows did not finish";
            guard::audit_note("observe refused: walk join", crate::api::now_ms());
            return (refusal(reason), hyper::StatusCode::BAD_GATEWAY);
        },
        Err(_) => {
            let reason = format!("the desktop was not read inside the {OBSERVE_BUDGET_MS} ms budget: a window that does not answer costs this much and nothing more");
            guard::audit_note("observe refused: budget", crate::api::now_ms());
            return (refusal(reason.as_str()), hyper::StatusCode::BAD_GATEWAY);
        },
    };

    let mut notes: Vec<String> = Vec::new();
    if asked_elements > uia::OBSERVE_MAX_ELEMENTS as u64 {
        notes.push(format!("asked for {0} elements, this layer answers with at most {1}", asked_elements, uia::OBSERVE_MAX_ELEMENTS));
    }
    let pair = visible(&allowed, &found);
    for note in pair.1.iter() {
        notes.push(note.clone());
    }
    let kept = pair.0;

    let rows = uia::json_rows(&kept, max_elements, uia::OBSERVE_MAX_DEPTH);
    let lines = uia::tree_lines(&kept, max_elements, uia::OBSERVE_MAX_DEPTH);
    let mut elements = 0usize;
    for window in kept.iter() {
        elements += window.elements.len();
    }
    let answer = serde_json::json!({
        "ok": true,
        "source": "win32-msaa",
        "tree": lines.join("\n"),
        "windows": rows,
        "windowCount": kept.len(),
        "elementCount": elements,
        "capped": kept.len() >= uia::WINDOW_CAP || elements >= max_elements,
        "budgetMs": OBSERVE_BUDGET_MS,
        "guard": serde_json::json!({ "controlEnabled": true, "allowlist": allowed, "alwaysBlocked": guard::ALWAYS_BLOCKED_APPS }),
        "notes": notes,
        "note": format!("{0} window(s) described through the MSAA window-message layer; a WebView2 or Chrome window shows its tree through UIA only, so it appears here as one window with no child controls", kept.len()),
    });
    guard::audit_note(format!("observe: {0} windows kept, {1} skipped", kept.len(), notes.len()).as_str(), crate::api::now_ms());
    (answer, hyper::StatusCode::OK)
}

/// The reason a body was not usable, in the shape every refusal in this tree answers with.
fn refusal(reason: &str) -> Value {
    serde_json::json!({ "ok": false, "status": "error", "reason": reason, "note": reason })
}

/// One hardware act on one window. Every gate runs before the desktop is touched, and the walk that finds
/// the handle and the input that follows it run in ONE blocking task, so a handle number from an earlier
/// reply is re-resolved rather than trusted as still alive: `[e7]` means "the seventh control this walk
/// found", and if the desktop changed underneath it, this call says so instead of clicking a stale address.
pub(crate) async fn desktop_act(state: &std::sync::Arc<crate::AppState>, body: &[u8]) -> (Value, hyper::StatusCode) {
    let parsed: serde_json::Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(_) => return (refusal("body is not json"), hyper::StatusCode::BAD_REQUEST),
    };
    let Some((session_id, turn_id)) = crate::api::request_turn_context(body) else {
        return (refusal("refused: sessionId and turnId are required; an act without an explicit turn is not allowed"), hyper::StatusCode::BAD_REQUEST);
    };
    let action = parsed["action"].as_str().map(str::trim).filter(|text| !text.is_empty()).unwrap_or("").to_string();
    if !ACT_NAMES.iter().any(|name| *name == action) {
        return (refusal(format!("unknown action {0}: this door answers {1} only", action, ACT_NAMES.join(", ")).as_str()), hyper::StatusCode::BAD_REQUEST);
    }

    let handle = parsed["handle"].as_str().map(str::trim).filter(|text| !text.is_empty()).map(String::from);
    let window_hint = parsed["window"].as_str().map(str::trim).filter(|text| !text.is_empty()).map(String::from);
    if handle.is_none() && window_hint.is_none() {
        let reason = "refused: name the window or element to drive (a handle from this reply, or a window title); an unnamed coordinate click cannot be checked against the allowlist";
        guard::audit_note(format!("act refused: no target for {0}", action).as_str(), crate::api::now_ms());
        return (refusal(reason), hyper::StatusCode::BAD_REQUEST);
    }

    let now = crate::api::now_ms();
    if !guard::control_enabled(state) {
        let reason = "desktop control is off: turn it on in App settings (desktopControlEnabled) before anything can be driven";
        guard::audit_note(format!("act refused: control off for {0}", action).as_str(), now);
        return (refusal(reason), hyper::StatusCode::BAD_REQUEST);
    }
    match guard::act_gate(state, &session_id, &turn_id, now) {
        Some(reason) => {
            guard::audit_note(format!("act refused: turn gate for {0}", action).as_str(), now);
            return (refusal(reason.as_str()), hyper::StatusCode::BAD_REQUEST);
        },
        None => {},
    }

    let allowed = guard::allowed_apps(state);
    let text = parsed["text"].as_str().map(String::from).unwrap_or(String::new());
    let combo = parsed["key"].as_str().map(str::trim).filter(|raw| !raw.is_empty()).map(String::from).unwrap_or(String::new());
    if action == "press_key" {
        match combo_refusal(combo.as_str()) {
            Some(reason) => return (refusal(reason.as_str()), hyper::StatusCode::BAD_REQUEST),
            None => {},
        }
    }
    let raw_x = parsed["x"].as_i64().unwrap_or(0);
    let raw_y = parsed["y"].as_i64().unwrap_or(0);
    let label_asked = parsed["label"].as_str().map(String::from).unwrap_or(String::new());
    let token = parsed["confirm"].as_str().map(String::from).unwrap_or(String::new());

    // The destructive gate runs on the label the caller names, and again on the label this walk finds for
    // that handle: a caller may describe a control, but what gets pressed is what the desktop says it is.
    match guard::destructive_gate_preview(state, &session_id, &turn_id, label_asked.as_str(), token.as_str()) {
        Some(reason) => {
            guard::audit_note(format!("act refused: destructive label for {0}", action).as_str(), now);
            return (refusal(reason.as_str()), hyper::StatusCode::BAD_REQUEST);
        },
        None => {},
    }

    let filter = window_hint.clone();
    let action_logged = action.clone();
    let wanted_handle = handle.clone().unwrap_or(String::new());
    let drive_state = state.clone();
    let drive_session = session_id.clone();
    let drive_turn = turn_id.clone();
    let driven = tokio::time::timeout(
        Duration::from_millis(OBSERVE_BUDGET_MS),
        tokio::task::spawn_blocking(move || drive(drive_state, drive_session, drive_turn, &allowed, filter, wanted_handle, action, text, combo, token, raw_x, raw_y)),
    )
    .await;
    match driven {
        Ok(Ok(Ok(answer))) => (answer, hyper::StatusCode::OK),
        Ok(Ok(Err(reason))) => {
            guard::audit_note(format!("act refused: {0}", reason).as_str(), now);
            return (refusal(reason.as_str()), hyper::StatusCode::BAD_REQUEST);
        },
        Ok(Err(_)) => {
            guard::audit_note("act refused: the driver task stopped without finishing", now);
            return (refusal("the desktop was not driven because its driver task stopped"), hyper::StatusCode::BAD_GATEWAY);
        },


        Err(_) => {
            let reason = format!("the desktop was not driven inside the {OBSERVE_BUDGET_MS} ms budget");
            guard::audit_note(format!("act refused: budget for {0}", action_logged).as_str(), now);
            return (refusal(reason.as_str()), hyper::StatusCode::BAD_GATEWAY);
        },
    }
}

/// The windows a reply may describe, in the order it numbers them, plus why each other window was left
/// out. Both doors call this, so `[e7]` means the same control to the reader and to the act that follows.
pub(crate) fn visible(allowed: &[String], found: &[uia::WindowFact]) -> (Vec<uia::WindowFact>, Vec<String>) {
    let mut kept: Vec<uia::WindowFact> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    for window in found.iter() {
        match guard::window_gate(window.image.as_str(), false) {
            Some(reason) => notes.push(format!("skipped {0}: {1}", window.title, reason)),
            None => {
                if !guard::listed(window.image.as_str(), allowed) {
                    notes.push(format!("skipped {0}: its executable is not on the allowlist in App settings", window.title));
                } else {
                    kept.push(window.clone());
                }
            },
        }
    }
    (kept, notes)
}

/// Walk, resolve, gate and drive in ONE blocking task: the handle this walk finds is the handle the input
/// goes to, so a stale `[e7]` from an earlier reply cannot be aimed at memory that has since been recycled.
/// The numbering follows `visible` under this layer's own caps, which is what makes a handle the reader saw
/// in a capped reply still mean the same control here: capping truncates the tail, it never renumbers.
fn drive(state: std::sync::Arc<crate::AppState>, session_id: String, turn_id: String, allowed: &[String], filter: Option<String>, wanted_handle: String, action: String, text: String, combo: String, token: String, raw_x: i64, raw_y: i64) -> Result<Value, String> {
    let filter_asked = filter.is_some();
    let found = uia::census(filter);
    let pair = visible(allowed, &found);
    let kept = pair.0;
    if kept.is_empty() {
        return Err(if filter_asked { "refused: no window that title matches is open and allowed on this desktop".to_string() } else { "refused: no other window is open on this desktop".to_string() });
    }

    let mut window_at = kept.len();
    let mut element_at = kept.len();
    let mut element_index = 0usize;
    let mut used = 0usize;
    for (at, window) in kept.iter().enumerate() {
            if wanted_handle == format!("{0}", at + 1usize) {
            window_at = at;
        }
        for (inner, fact) in window.elements.iter().enumerate() {
            if fact.depth > uia::OBSERVE_MAX_DEPTH || used >= uia::OBSERVE_MAX_ELEMENTS {
                continue;
            }
            used += 1usize;
            if wanted_handle == format!("e{used}") {
                element_at = at;
                element_index = inner;
            }
        }
    }

    let target_window: usize = if !wanted_handle.is_empty() {
        if element_at < kept.len() { element_at } else if window_at < kept.len() { window_at } else {
            return Err("refused: that handle is not on this desktop any more; the windows changed, so observe again and use a handle from that reply".to_string());
        }
    } else if kept.len() == 1usize {
        0usize
    } else {
        return Err("refused: several windows match that title; name one by its handle so exactly one is driven".to_string());
    };

    let window = &kept[target_window];
    let element = if element_at == target_window { Some(&window.elements[element_index]) } else { None };

    match guard::window_gate(window.image.as_str(), true) {
        Some(reason) => return Err(reason),
        None => {},
    }
    if !guard::listed(window.image.as_str(), allowed) {
        return Err("refused: that executable is not on the allowlist in App settings".to_string());
    }

    let label: String = match element {
        Some(fact) => format!("{0} {1}", fact.label, fact.name),
        None => window.title.clone(),
    };
    match guard::destructive_gate(&state, &session_id, &turn_id, label.as_str(), token.as_str()) {
        Some(reason) => return Err(reason),
        None => {},
    }

    let hwnd = window.hwnd as HWND;
    if action == "focus_window" && !uia::answers(hwnd) {
        return Err("refused: the window did not answer its message pump inside the budget, so nothing was moved".to_string());
    }

    match action.as_str() {
        "click" => {
            let (x, y) = match element {
                Some(fact) => (
                    pinned_coord((fact.left as i64 + fact.right as i64) / 2),
                    pinned_coord((fact.top as i64 + fact.bottom as i64) / 2),
                ),
                None => if wanted_handle.is_empty() { (pinned_coord(raw_x), pinned_coord(raw_y)) } else {
                    (pinned_coord((window.left as i64 + window.right as i64) / 2), pinned_coord((window.top as i64 + window.bottom as i64) / 2))
                },
            };
            crate::desktop_vision::perform_click(x, y).map(|_| serde_json::json!({
                "ok": true,
                "action": "click",
                "window": window.title.clone(),
                "image": window.image.clone(),
                "pid": window.pid,
                "target": if element.is_some() { wanted_handle } else { String::from("window center") },
                "label": label,
                "x": x,
                "y": y,
            }))
        }
        "type_text" => {
            if text.is_empty() {
                return Err("refused: there is nothing to type".to_string());
            }
            crate::desktop_vision::perform_type(text.as_str()).map(|_| serde_json::json!({
                "ok": true,
                "action": "type_text",
                "window": window.title.clone(),
                "image": window.image.clone(),
                "pid": window.pid,
                "chars": text.chars().count(),
            }))
        }
        "press_key" => {
            let events = press_events(combo.as_str());
            if events.is_empty() {
                return Err("refused: the combination named no key this app can send".to_string());
            }
            let accepted = send_inputs(&events);
            flush_stuck_modifiers();
            if accepted != events.len() {
                return Err(format!("the OS accepted {0} of {1} key events, so the combination is reported as not sent", accepted, events.len()));
            }
            Ok(serde_json::json!({
                "ok": true,
                "action": "press_key",
                "window": window.title,
                "image": window.image,
                "pid": window.pid,
                "key": combo,
                "events": events.len(),
            }))
        }
        other => {
            let moved = window_action(window.hwnd as u64, if other == "focus_window" { "restore" } else { other });
            Ok(serde_json::json!({
                "ok": moved,
                "action": other,
                "window": window.title.clone(),
                "image": window.image.clone(),
                "pid": window.pid,
                "note": if other == "focus_window" { "the header's restore ran: a minimized window comes back; this layer does not reorder what is in front" } else { other },
            }))
        }
    }
}

/// The handle type as Win32 spells it, so `drive` can turn the integer this walk stored back into the
/// value the calls want. It is used on the thread that made it and never leaves that task.
type HWND = *mut c_void;

/// The status door: is control on, what the allowlist says, this turn's confirmation token, and the guard's
/// own bounded trail. WHY a GET for the token: handing it to /api/desktop/act would be circular, so the
/// token exists to be read first - that read is the proof the human looked at the screen before pressing.
pub(crate) fn desktop_status(state: &crate::AppState, session_id: &str, turn_id: &str) -> Value {
    let allowed = guard::allowed_apps(state);
    serde_json::json!({
        "ok": true,
        "controlEnabled": guard::control_enabled(state),
        "allowlist": allowed,
        "alwaysBlocked": guard::ALWAYS_BLOCKED_APPS,
        "inputDeadly": guard::INPUT_DEADLY_APPS,
        "destructiveLabels": guard::DESTRUCTIVE_LABELS,
        "confirmationToken": guard::confirmation(state, session_id, turn_id),
        "audit": guard::audit_view(),
        "budgetMs": OBSERVE_BUDGET_MS,
    })
}
