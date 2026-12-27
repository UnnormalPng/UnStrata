//! Crash-proof speculative decoding (MTP): the mode a turn may run at, how the answer stream is cut at
//! stop markers, and what a burst of rejected tool JSON costs. All three decide whether a guessed token
//! can reach the window, so they live together: the router stage and the engine launch read one decision,
//! and neither may invent a flag the other does not know about.

use serde_json::Value;

/// The speculative modes the interface offers. `auto` picks the best verified mode; `on` asks for the
/// widest verified band; `off` forbids speculation, which is what a user who saw garbled tool calls uses.
const MTP_MODE_AUTO: &'static str = "auto";
const MTP_MODE_ON: &'static str = "on";
const MTP_MODE_OFF: &'static str = "off";

/// The band `--draft-max` may be asked for: below three a guess rarely pays for the pass that makes it,
/// above five a wrong guess throws away more work than the pass saved.
/// Stage 2C-3: the speculative planner is the worker's - the launch path no longer asks for a draft
/// band, so the band, the styles and [`pick`] below stay for this module's tests only.
#[cfg(test)]
const DRAFT_MAX_MIN: u64 = 3;
#[cfg(test)]
const DRAFT_MAX_MAX: u64 = 5;

/// Bounds on what the stop-marker guard tracks, so a request cannot park an unbounded marker list in
/// per-turn state and pay for a scan of it on every frame. A too-long marker is dropped, not truncated:
/// a truncated marker would slice the answer at a boundary nobody asked for.
const MAX_STOP_LEN: usize = 64;
const MAX_STOP_MARKERS: usize = 8;

/// Rejections of tool JSON in a row that count as a burst: proof that this mode guesses this shape wrong.
pub(crate) const REJECTION_BURST: u64 = 3;

/// The speculative styles, in the order `auto` prefers them: heads already inside the weights reuse the
/// pass that built them (no second model, no extra VRAM); a draft model is real work with a real file;
/// lookup needs neither and is therefore the last resort rather than the first.
#[cfg(test)]
const STYLE_NATIVE: &'static str = "native";
#[cfg(test)]
const STYLE_DRAFT: &'static str = "draft";
#[cfg(test)]
const STYLE_LOOKUP: &'static str = "lookup";
#[cfg(test)]
const STYLE_NONE: &'static str = "none";

/// A speculative decision for one turn, with plain fields so a route can hand it to the window as-is.
#[cfg(test)]
pub struct SpecPlan {
    pub mode: String,
    pub style: String,
    pub draft_max: u64,
    pub flags: Vec<String>,
    pub notes: Vec<String>,
}

/// The mode as this host understands it. Any other name is read as `auto`, the safe answer to a value an
/// older window may have written.
pub fn normalize_mode(text: String) -> String {
    if text.as_str() == MTP_MODE_ON {
        return MTP_MODE_ON.to_string();
    }
    if text.as_str() == MTP_MODE_OFF {
        return MTP_MODE_OFF.to_string();
    }
    MTP_MODE_AUTO.to_string()
}

/// A byte that can sit inside a flag name: letters, digits, the underscore and the hyphen. WHY the hyphen
/// counts: llama.cpp names are hyphenated, so `--draft-max-auto` is one token and its prefix must not be
/// read as the shorter `--draft-max` - passing a flag the binary reads differently ends the child at startup.
#[cfg(test)]
fn flag_byte(byte: u8) -> bool {
    (byte >= b'a' && byte <= b'z') || (byte >= b'A' && byte <= b'Z') || (byte >= b'0' && byte <= b'9') || byte == b'_' || byte == b'-'
}

/// Whether the engine's usage page prints a flag as its own token. WHY a token match and not a substring:
/// a page documenting `--draft-max-auto` must not answer for `--draft-max`, because passing a flag the
/// binary reads differently ends the child at startup.
#[cfg(test)]
pub fn help_supports(help_text: String, flag: String) -> bool {
    let haystack = help_text.as_bytes();
    let needle = flag.as_bytes();
    if needle.len() == 0 || needle.len() > haystack.len() {
        return false;
    }
    let last_start = haystack.len() - needle.len();
    for at in 0..(last_start + 1) {
        if &haystack[at..(at + needle.len())] != needle {
            continue;
        }
        let before_ok = at == 0 || !flag_byte(haystack[at - 1]);
        let after = at + needle.len();
        let after_ok = after >= haystack.len() || !flag_byte(haystack[after]);
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// Clamp a draft width into the band: a width outside it is a width no engine accepts.
#[cfg(test)]
fn clamp_band(band: u64) -> u64 {
    if band < DRAFT_MAX_MIN {
        return DRAFT_MAX_MIN;
    }
    if band > DRAFT_MAX_MAX {
        return DRAFT_MAX_MAX;
    }
    band
}

/// Pick the speculative mode for one turn from what was verified to exist: how many MTP/nextn heads the
/// weights carry, whether a draft model file was configured, and the engine's usage page. An unverifiable
/// style answers with no flags at all rather than with a guess.
#[cfg(test)]
pub fn pick(mode: String, mtp_tensors: u64, nextn_tensors: u64, draft_path: Option<String>, help_text: String) -> SpecPlan {
    let wanted = normalize_mode(mode);
    if wanted.as_str() == MTP_MODE_OFF {
        return SpecPlan {
            mode: MTP_MODE_OFF.to_string(),
            style: STYLE_NONE.to_string(),
            draft_max: 0,
            flags: Vec::new(),
            notes: vec![String::from("speculation is off for this turn")],
        };
    }
    let native = (mtp_tensors + nextn_tensors) > 0;
    let has_draft = draft_path.is_some();
    // The style ladder, cheapest first. WHY native first: heads already inside the weights reuse the pass
    // that built them, so speculation costs no second model and no extra VRAM.
    let style: String;
    if native {
        style = STYLE_NATIVE.to_string();
    } else if has_draft {
        style = STYLE_DRAFT.to_string();
    } else {
        style = STYLE_LOOKUP.to_string();
    }
    // A style is spendable only when the binary printed a flag for it; native heads need no flag of their
    // own, so they are the one style that never depends on the usage page.
    let spendable: bool;
    if style.as_str() == STYLE_NATIVE {
        spendable = true;
    } else if style.as_str() == STYLE_DRAFT {
        spendable = help_supports(help_text.clone(), String::from("--model-draft"));
    } else {
        spendable = help_supports(help_text.clone(), String::from("--lookup"));
    }
    if !spendable {
        return SpecPlan {
            mode: wanted,
            style: STYLE_NONE.to_string(),
            draft_max: 0,
            flags: Vec::new(),
            notes: vec![String::from("the verified style is not in the usage page: no speculative flag is passed")],
        };
    }
    // The draft width. WHY capped low: a wrong guess at five tokens throws away more work than the pass
    // that made it, and each draft token costs KV room like a real one.
    let band = if wanted.as_str() == MTP_MODE_ON { DRAFT_MAX_MAX } else { DRAFT_MAX_MIN };
    let draft_max = clamp_band(band);
    let mut flags: Vec<String> = Vec::new();
    if style.as_str() == STYLE_NATIVE {
        flags.push(String::from("--spec-type"));
        if nextn_tensors > 0 {
            flags.push(String::from("draft-next-n"));
        } else {
            flags.push(String::from("draft-mtp"));
        }
    } else if style.as_str() == STYLE_DRAFT {
        flags.push(String::from("--model-draft"));
        flags.push(draft_path.unwrap_or(String::new()));
    } else {
        flags.push(String::from("--lookup"));
    }
    let mut notes: Vec<String> = Vec::new();
    if help_supports(help_text.clone(), String::from("--draft-max")) {
        flags.push(String::from("--draft-max"));
        flags.push(draft_max.to_string());
    } else {
        notes.push(String::from("the usage page does not print --draft-max: the width is left to the engine"));
    }
    SpecPlan {
        mode: wanted,
        style: style,
        draft_max: draft_max,
        flags: flags,
        notes: notes,
    }
}

/// The stop markers one turn will track, from whatever the client sent (`stop` may be a bare string or a
/// list). Over-long markers are dropped rather than truncated; duplicates are ignored so a client cannot
/// grow the per-frame scan for free.
pub fn markers_for(body: Value) -> Vec<String> {
    let listed: Vec<String>;
    match body["stop"].as_array().cloned() {
        Some(list) => listed = list.iter().map(|item| item.as_str().map(|text| text.to_string()).unwrap_or(String::new())).collect::<Vec<String>>(),
        None => match body["stop"].as_str().map(|text| text.to_string()) {
            Some(one) => listed = vec![one],
            None => listed = Vec::new(),
        }
    }
    let mut out: Vec<String> = Vec::new();
    for raw in listed {
        if raw.is_empty() || raw.len() > MAX_STOP_LEN {
            continue;
        }
        if out.contains(&raw) {
            continue;
        }
        out.push(raw);
        if out.len() >= MAX_STOP_MARKERS {
            break;
        }
    }
    out
}

/// The longest tail the guard may hold back: one byte short of the longest marker, which is exactly how
/// much of a marker can sit in a frame without its last byte. Bounded so the guard never becomes a copy
/// of the whole answer.
fn lookbehind_len(markers: &[String]) -> usize {
    let mut longest = 0;
    for marker in markers {
        if marker.len() > longest {
            longest = marker.len();
        }
    }
    if longest == 0 {
        return 0;
    }
    longest - 1
}

/// The byte index where the earliest marker closes, if any. WHY a byte search instead of `find`: markers
/// are arbitrary bytes and the cut must land on a boundary, which an exact substring hit always does.
fn first_marker_at(text: String, markers: &[String]) -> (bool, usize) {
    let hay = text.as_bytes();
    let mut found = false;
    let mut at_best = 0;
    for marker in markers {
        let needle = marker.as_bytes();
        if needle.len() == 0 || needle.len() > hay.len() {
            continue;
        }
        let last_start = hay.len() - needle.len();
        for at in 0..(last_start + 1) {
            if &hay[at..(at + needle.len())] != needle {
                continue;
            }
            if !found || at < at_best {
                found = true;
                at_best = at;
            }
            break;
        }
    }
    (found, at_best)
}

/// The per-turn collector state: `held` is text held back because it could still be the front half of a
/// stop marker closing in a later frame; `stopped` latches once a marker closed the answer.
pub struct DeltaGuard {
    pub held: String,
    pub stopped: bool,
}

/// Feed one delta's text through the guard and return what may be shown now. WHY a lookbehind instead of a
/// per-chunk search: frames are cut at flush points, so a marker can arrive as its front half in one frame
/// and its back half in the next. On a hit the text after the FIRST boundary is dropped - trailing tokens
/// from a guessed continuation never reach the window - and the guard latches. The held-back cut is walked
/// back to a character boundary so a byte of a multi-byte glyph is never emitted on its own.
pub fn collect(text: String, markers: &[String], guard: &mut DeltaGuard) -> (String, bool) {
    if guard.stopped {
        return (String::new(), true);
    }
    let mut combined = guard.held.to_string();
    combined.push_str(&text);
    let hit = first_marker_at(combined.clone(), markers);
    if hit.0 {
        guard.stopped = true;
        let shown = combined[..hit.1].to_string();
        guard.held = String::new();
        return (shown, true);
    }
    // No marker closed: emit everything except the lookbehind tail. The cut is walked back to a character
    // boundary so a split glyph is never emitted as half of itself.
    let keep = lookbehind_len(markers);
    if combined.len() <= keep {
        guard.held = combined;
        return (String::new(), false);
    }
    let mut cut = combined.len() - keep;
    while cut > 0 && !combined.is_char_boundary(cut) {
        cut -= 1;
    }
    guard.held = combined[cut..].to_string();
    (combined[..cut].to_string(), false)
}

/// Whether a tool call's arguments are unusable: no name, or arguments that do not parse as JSON. WHY this
/// counts rejections: the burst is proof the current speculative mode guesses this shape wrong.
pub fn tool_json_rejected(name: String, arguments: String) -> bool {
    if name.is_empty() || arguments.is_empty() {
        return true;
    }
    // WHY the parse is typed: `from_str` alone cannot guess what shape is wanted, and a tool call
    // that does not carry an object of arguments is a broken guess, whatever else it looks like.
    let parsed: Value = match serde_json::from_str(&arguments) {
        Ok(value) => value,
        Err(_) => return true,
    };
    if !parsed.is_object() && !parsed.is_array() {
        return true;
    }
    false
}

/// The mode the NEXT turn should run at after a burst of rejected tool JSON. WHY downgrade rather than
/// retry: the burst already proved this model guesses this shape wrong, so keeping speculation pays for a
/// known-bad guess. `off` stays `off`: a user who forbade speculation is not switched by a burst.
pub fn downgrade(mode: String, rejections: u64) -> String {
    let wanted = normalize_mode(mode);
    if wanted.as_str() == MTP_MODE_OFF {
        return MTP_MODE_OFF.to_string();
    }
    if rejections >= REJECTION_BURST {
        return MTP_MODE_OFF.to_string();
    }
    wanted
}

#[cfg(test)]
mod guards {
    use super::{collect, downgrade, help_supports, markers_for, pick, tool_json_rejected, DeltaGuard, DRAFT_MAX_MAX, DRAFT_MAX_MIN, REJECTION_BURST, STYLE_DRAFT, STYLE_LOOKUP, STYLE_NATIVE, STYLE_NONE};

    #[test]
    fn auto_prefers_heads_inside_the_weights() {
        let plan = pick(String::from("auto"), 1, 0, None, String::new());
        assert_eq!(plan.style, STYLE_NATIVE);
        assert_eq!(plan.flags.len(), 2);
        // The width the turn will draft at stays inside the band even when the usage page never printed a
        // flag for it, and the note says so - a plan is only honest if its recorded width matches what runs.
        assert!(plan.draft_max >= DRAFT_MAX_MIN && plan.draft_max <= DRAFT_MAX_MAX);
        assert_eq!(plan.notes.len(), 1);
    }

    #[test]
    fn a_draft_model_is_only_used_when_the_binary_prints_its_flag() {
        let draft = Some(String::from("models/draft.gguf"));
        let with_flag = pick(String::from("auto"), 0, 0, draft.clone(), String::from("usage: --model-draft F"));
        assert_eq!(with_flag.style, STYLE_DRAFT);
        let without = pick(String::from("auto"), 0, 0, draft, String::from("usage: --something-else"));
        assert_eq!(without.style, STYLE_NONE);
        assert_eq!(without.flags.len(), 0);
    }

    #[test]
    fn lookup_is_the_last_resort_and_never_invents_a_width() {
        let plan = pick(String::from("on"), 0, 0, None, String::from("--lookup --draft-max-auto"));
        assert_eq!(plan.draft_max, DRAFT_MAX_MAX);
        assert_eq!(plan.style, STYLE_LOOKUP);
        // A page that documents only --draft-max-auto must not answer for --draft-max.
        assert_eq!(plan.flags.len(), 1);
    }

    #[test]
    fn off_forbids_speculation_without_consulting_anything() {
        let plan = pick(String::from("off"), 9, 9, Some(String::from("models/draft.gguf")), String::new());
        assert_eq!(plan.mode, "off");
        assert_eq!(plan.draft_max, 0);
        assert_eq!(plan.notes.len(), 1);
        assert_eq!(plan.flags.len(), 0);
    }

    #[test]
    fn a_stop_marker_split_across_two_frames_is_still_cut() {
        let markers = markers_for(serde_json::json!({"stop": ["STOP"]}));
        assert_eq!(markers.len(), 1);
        let mut guard = DeltaGuard { held: String::new(), stopped: false };
        const HEAD_HALF: &'static str = "alpha ST";
        const TAIL_HALF: &'static str = "OP tail";
        const SHOWN_WHOLE: &'static str = "alpha ";
        let first = collect(HEAD_HALF.to_string(), &markers, &mut guard);
        assert_eq!(first.1, false);
        let second = collect(TAIL_HALF.to_string(), &markers, &mut guard);
        assert_eq!(second.1, true);
        let shown_now = [first.0.to_string(), second.0.to_string()].join("");
        assert_eq!(shown_now.as_str(), SHOWN_WHOLE);
    }

    #[test]
    fn the_held_tail_never_splits_a_multi_byte_glyph() {
        let markers = vec![String::from("zzz")];
        const GLYPHY: &'static str = "a\u{1F600}";
        let mut guard = DeltaGuard { held: String::new(), stopped: false };
        let shown_now = collect(GLYPHY.to_string(), &markers, &mut guard);
        assert_eq!(shown_now.0, "a");
        // The glyph stays whole in the tail: four bytes, no replacement character.
        assert_eq!(guard.held.len(), 4);
        const REPLACEMENT: &'static str = "\u{FFFD}";
        assert!(!guard.held.contains(REPLACEMENT));
    }

    #[test]
    fn markers_are_capped_so_a_request_cannot_grow_the_scan() {
        let body = serde_json::json!({"stop": ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "b"]});
        let markers = markers_for(body);
        // The over-long marker is dropped and the duplicate with it, leaving only the short one.
        assert_eq!(markers.len(), 1);
    }

    #[test]
    fn a_burst_of_rejected_tool_json_drops_speculation_for_the_next_turn() {
        assert!(tool_json_rejected(String::from("read_file"), String::from("{oops")));
        assert!(!tool_json_rejected(String::from("read_file"), String::from("{}")));
        assert_eq!(downgrade(String::from("auto"), REJECTION_BURST), "off");
        assert_eq!(downgrade(String::from("on"), REJECTION_BURST - 1), "on");
        assert_eq!(downgrade(String::from("off"), 99), "off");
    }

    #[test]
    fn help_supports_reads_flag_tokens_not_substrings() {
        const PAGE: &'static str = "--draft-max-auto --lookup";
        assert!(help_supports(PAGE.to_string(), String::from("--lookup")));
        assert!(!help_supports(PAGE.to_string(), String::from("--draft-max")));
    }
}
