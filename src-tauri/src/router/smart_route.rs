/// The smart-router policy (Stage 4B.1). Everything in this module is arithmetic over strings and
/// small bounded maps: no file is opened, no process is started, no socket is touched. Two questions
/// live here for the layers around it to ask. First, what the model may be told about delegation:
/// with the switch off the subagent tool names never enter the prompt at all, and the frame-0 policy
/// line for a mode is one constant string, so a turn that did not change the mode cannot rewrite the
/// cached prefix - which is exactly what lets llama-server keep the prefix KV-cache instead of
/// re-prefilling the host rules every message. Second, whether this host already did the same thing:
/// an unchanged file read twice and a call the model repeats inside one turn are both answered here,
/// because "already done" is a property of the running session rather than of one request body.
use std::collections::HashMap;

/// The tool names this host would hand a subagent runner. V2 spawns no subagents today, but these
/// names are the contract the prompt advertises, so the kill-switch has something real to strip and
/// something real to refuse when it is switched off.
pub const SUBAGENT_TOOLS: [&'static str; 3] = ["spawn_subagent", "delegate_task", "hand_off_task"];

/// The one line frame 0 carries about subagents. Both forms are constants on purpose: a mode that
/// did not move between turns produces the same bytes, and a byte-identical system frame is what
/// keeps the engine's prefix cache warm instead of re-prefilling the host rules every turn.
pub const POLICY_ALLOWED: &'static str = "[SUBAGENT POLICY] Subagents are allowed for this session.";
pub const POLICY_DISABLED: &'static str = "[SUBAGENT POLICY] Subagents are off: no delegation tool is available and a call that asks for one is refused with 403 Disabled by policy.";

/// The reason a refused subagent call carries back, in the body and in the log line.
pub const POLICY_REFUSAL: &'static str = "Disabled by policy";

/// True when a tool name belongs to the subagent surface.
pub fn is_subagent_tool(name: &str) -> bool {
    SUBAGENT_TOOLS.iter().any(|tool| name == *tool)
}

/// The frame-0 line for a mode. ASCII only, one line, constant per mode.
pub fn policy_line(allow: bool) -> String {
    if allow {
        return String::from(POLICY_ALLOWED);
    }
    String::from(POLICY_DISABLED)
}

/// The tool names the model may see. With the switch off the subagent tools are not annotated and
/// not hidden - they are absent from the list entirely, so the prompt never spends a token on a
/// capability this host will refuse.
pub fn visible_tools(names: Vec<String>, allow: bool) -> Vec<String> {
    if allow {
        return names;
    }
    names.iter().filter(|name| !is_subagent_tool(name.as_str())).map(|name| name.clone()).collect::<Vec<String>>()
}

/// The call-time answer for one tool name. A subagent call is refused when the switch is off,
/// whatever else its arguments say.
pub fn call_allowed(name: String, allow: bool) -> bool {
    if !allow && is_subagent_tool(name.as_str()) {
        return false;
    }
    true
}

/// Every wire tool that can read or drive the Windows desktop or its pixels. Desktop automation Off
/// removes this complete list from Frame 0 and refuses every corresponding call. The names are wire
/// identifiers and must not be renamed without updating all callers and tests.
pub const DESKTOP_TOOLS: [&'static str; 7] = [
    "desktop_inspect", "desktop_action", "desktop_observe", "desktop_act",
    "visual_inspect", "ui_map", "ui_zoom",
];

/// The subset used by the existing per-turn ask gate when Desktop automation is On. This preserves the
/// old On behavior: an unasked turn withholds these three actions but keeps the read-only inspect and the
/// visual tools. Off does not use this subset; it removes all seven names above.
pub const DESKTOP_ASK_TOOLS: [&'static str; 4] = ["desktop_observe", "desktop_act", "desktop_inspect", "desktop_action"];

/// The words that make a question an ask for the desktop. WHY a word list rather than a model: this has
/// to answer before any engine token exists, and it is deliberately the same shape the prompt-injection
/// lockdown in `desktop/guard.rs` reads, so one rule decides both "the human asked for this" and
/// "this turn may press".
pub const DESKTOP_REQUEST_WORDS: [&'static str; 8] = ["desktop", "window", "click", "keyboard", "press key", "type into", "taskbar", "screen"];

/// True when a tool name belongs to the complete desktop/visual surface.
pub fn is_desktop_tool(name: &str) -> bool {
    DESKTOP_TOOLS.iter().any(|tool| name == *tool)
}

/// The read-only inspect is the exception only in the On/per-turn-ask gate. With the switch Off it is
/// removed like every other member of DESKTOP_TOOLS.
pub const DESKTOP_INSPECT_TOOL: &'static str = "desktop_inspect";

/// The desktop actions stripped by the existing On/per-turn-ask gate. The visual tools are not part of
/// this subset, so enabling Desktop automation preserves their previous inclusion behavior.
pub fn is_desktop_tool_stripped(name: &str) -> bool {
    DESKTOP_ASK_TOOLS.iter().any(|tool| name == *tool) && name != DESKTOP_INSPECT_TOOL
}

/// Whether this turn's question asks for desktop or application work at all. The check reads the human's
/// own words only; text ingested from a page or a document is stamped where it is read, never here.
pub fn desktop_requested(query: String) -> bool {
    let lowered = query.to_lowercase();
    DESKTOP_REQUEST_WORDS.iter().any(|needle| lowered.contains(needle))
}

/// Whether the desktop tools may be offered at all this turn: both doors have to agree, the switch in
/// App settings and the ask in the human's own question. WHY both: a switched-on control is a capability
/// the user enabled for the session, not permission to scan the screen during a conversation about
/// something else, so a turn that never mentioned the desktop gets no desktop tools at all.
pub fn desktop_visible(control_on: bool, asked: bool) -> bool {
    control_on && asked
}

/// The call-time answer for one tool name against the desktop switch. A desktop call with the switch off
/// is refused whatever its arguments say, so a client that invents the name cannot reach hardware.
pub fn desktop_call_allowed(name: String, control_on: bool) -> bool {
    if !control_on && is_desktop_tool(name.as_str()) {
        return false;
    }
    true
}

/// One skill as the router sees it: a name, whether the settings drawer switched it on, and the one
/// line of description that belongs to Tier 1. The body of a rule set never enters Tier 1.
pub struct SkillEntry {
    pub name: String,
    pub enabled: bool,
    pub description: String,
}

/// Tier 1 of the skill ladder: a compact index of the skills that are switched on, one per line,
/// each capped so an index can never grow past what a turn can afford. The model reads this once per
/// prompt and asks for nothing; full instructions arrive only through Tier 2 or load_skill.
pub fn tier1_index(entries: Vec<SkillEntry>) -> String {
    const NAME_MAX: usize = 64;
    const LINE_MAX: usize = 96;
    let mut lines: Vec<String> = Vec::new();
    for entry in entries.iter() {
        if !entry.enabled {
            continue;
        }
        if entry.name.is_empty() || entry.name.len() > NAME_MAX {
            continue;
        }
        let note = clip(entry.description.as_str(), LINE_MAX);
        lines.push([entry.name.as_str(), note.as_str()].join(" - "));
    }
    lines.join("\n")
}

/// A shorter copy of a line that never cuts a glyph in half: the walk counts characters, so the cut
/// always lands on a character edge. The cap is a character count, not a byte count.
fn clip(text: &str, cap: usize) -> String {
    if text.chars().count() <= cap {
        return String::from(text);
    }
    let mut cut = 0usize;
    let mut seen = 0usize;
    for ch in text.chars() {
        if seen >= cap {
            break;
        }
        cut += ch.len_utf8();
        seen += 1usize;
    }
    [text[..cut].to_string(), "...".to_string()].join("")
}

/// Tier 2 selection: which enabled skills this turn actually needs. The score is a whole-word overlap
/// between the query and the skill name plus its description - no embedding model, no network, no
/// token spent on scoring. Ties keep the earlier name so two turns that ask the same thing get the
/// same injection, which keeps the prompt prefix stable.
pub fn top_matches(query: String, entries: Vec<SkillEntry>, limit: usize) -> Vec<String> {
    const MAX_PICKS: usize = 2;
    let wanted = limit.min(MAX_PICKS);
    let words = query_words(query.as_str());
    if words.len() == 0 || wanted == 0 {
        return Vec::new();
    }
    let mut scored: Vec<(usize, String)> = Vec::new();
    for entry in entries.iter() {
        if !entry.enabled || entry.name.is_empty() {
            continue;
        }
        let haystack = [entry.name.as_str(), " ", entry.description.as_str()].join("");
        let mut score = 0usize;
        for word in words.iter() {
            if contains_word(haystack.as_str(), word.as_str()) {
                score += 1usize;
            }
        }
        if score > 0 {
            scored.push((score, entry.name.clone()));
        }
    }
    // Insertion sort: the list is at most one entry per enabled skill, and a stable pass keeps the
    // earlier name on a tie, which is what makes the choice reproducible across turns.
    let mut at = 1usize;
    while at < scored.len() {
        let mut step = at;
        while step > 0 && scored[step].0 > scored[step - 1].0 {
            let swap = scored[step].clone();
            scored[step] = scored[step - 1].clone();
            scored[step - 1] = swap;
            step -= 1usize;
        }
        at += 1usize;
    }
    scored.truncate(wanted);
    scored.iter().map(|(_, name)| name.clone()).collect::<Vec<String>>()
}

/// The lower-case words of a line. Words shorter than three characters are noise: two-letter words
/// matched half the skill names in this release and made every turn inject the same two skills.
fn query_words(text: &str) -> Vec<String> {
    const WORD_MIN: usize = 3;
    const UNDERSCORE: u8 = 95;
    let mut runs: Vec<String> = Vec::new();
    let mut run = String::new();
    let bytes = text.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        let byte = bytes[at];
        if (byte >= b'a' && byte <= b'z') || (byte >= b'A' && byte <= b'Z') || (byte >= b'0' && byte <= b'9') || byte == UNDERSCORE {
            run.push(byte as char);
            at += 1usize;
            continue;
        }
        if !run.is_empty() {
            runs.push(run.to_lowercase());
            run = String::new();
        }
        at += 1usize;
    }
    if !run.is_empty() {
        runs.push(run.to_lowercase());
    }
    runs.iter().filter(|word| word.len() >= WORD_MIN).map(|word| word.clone()).collect::<Vec<String>>()
}

/// True when needle sits in haystack as a whole word rather than as a piece of a longer
/// identifier. Matching is case-insensitive and byte-wise, which is enough for ASCII skill names.
fn contains_word(haystack: &str, needle: &str) -> bool {
    let lowered = haystack.to_lowercase();
    let wanted = needle.to_lowercase();
    let hay = lowered.as_bytes();
    let need = wanted.as_bytes();
    if need.len() == 0 || hay.len() < need.len() {
        return false;
    }
    let mut at = 0usize;
    while at + need.len() <= hay.len() {
        let hit = needle_hits(hay, need, at);
        if hit {
            let before_ok = at == 0 || !is_word_byte(hay[at - 1]);
            let after = at + need.len();
            let after_ok = after >= hay.len() || !is_word_byte(hay[after]);
            if before_ok && after_ok {
                return true;
            }
        }
        at += 1usize;
    }
    false
}

/// Byte equality over one window of the haystack. Split out so the word-boundary walk above reads as
/// "does this window match, and is it a whole word".
fn needle_hits(hay: &[u8], need: &[u8], at: usize) -> bool {
    let mut step = 0usize;
    while step < need.len() {
        if hay[at + step] != need[step] {
            return false;
        }
        step += 1usize;
    }
    true
}

fn is_word_byte(byte: u8) -> bool {
    const DASH: u8 = 45;
    (byte >= b'a' && byte <= b'z') || (byte >= b'A' && byte <= b'Z') || (byte >= b'0' && byte <= b'9') || byte == 95 || byte == DASH
}

/// A read the agent already took, keyed by path and block, holding the stamp of the file at that
/// moment. The ledger answers whether a repeat is worth sending again: same key with the same stamp
/// means the bytes cannot have changed, so the host can hand back the earlier answer instead of a
/// second full copy of the same text in the context window.
pub struct ReadLedger {
    pub seen: HashMap<String, u64>,
}

/// Record one read and say whether it repeats an unchanged earlier read. A ledger that grows past
/// its window forgets everything it held: the cap bounds RAM, and forgetting is always safe because
/// the worst case is one extra re-read.
pub fn note_read(ledger: &mut ReadLedger, key: String, stamp: u64) -> bool {
    const LEDGER_MAX: usize = 512;
    if ledger.seen.len() >= LEDGER_MAX && ledger.seen.get(&key).is_none() {
        ledger.seen.clear();
    }
    let repeat = ledger.seen.get(&key).map(|older| *older == stamp).unwrap_or(false);
    ledger.seen.insert(key.clone(), stamp);
    repeat
}

/// The anti-loop guard for one turn: how often the model has already asked for this exact (tool name,
/// arguments) pair. A fourth identical request in a turn is not progress, it is the model re-asking
/// the host, and that is what burns a whole context window without doing any work.
pub const TURN_TOTAL_STEP_LIMIT: u32 = 256;

pub struct TurnGuard {
    pub counts: HashMap<String, u32>,
    pub total_steps: u32,
}

pub fn claim(guard: &mut TurnGuard, name: String, args: String) -> bool {
    const REPEAT_LIMIT: u32 = 3;
    const GUARD_MAX: usize = 256;
    if guard.total_steps >= TURN_TOTAL_STEP_LIMIT {
        return true;
    }
    let fp = args_fingerprint(args.as_str());
    let key = format!("{}#{}", name, fp);
    // A full map refuses a new distinct call instead of clearing the counters and letting a
    // repeated call start over. Existing entries keep their step budget.
    if guard.counts.len() >= GUARD_MAX && !guard.counts.contains_key(&key) {
        return true;
    }
    let older = guard.counts.get(&key).map(|older| *older).unwrap_or(0);
    let next = older.saturating_add(1);
    guard.total_steps = guard.total_steps.saturating_add(1);
    guard.counts.insert(key.clone(), next);
    next > REPEAT_LIMIT
}

/// FNV-1a over the argument text. The guard only needs a stable identity for a call, not a
/// cryptographic digest, and hashing here keeps the arguments themselves out of the map keys.
fn args_fingerprint(args: &str) -> String {
    const OFFSET: u64 = 14695981039346656037;
    const PRIME: u64 = 1099511628211;
    let mut hash = OFFSET;
    let bytes = args.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        hash = (hash ^ (bytes[at] as u64)).wrapping_mul(PRIME);
        at += 1usize;
    }
    format!("{:016x}", hash)
}

/// The ledger and the guard live on `AppState`, not in a request body. They answer "has this host
/// already done this?" for one explicit session or (session, turn) pair. Empty identifiers never
/// create a shared bucket, and both maps have bounded windows so a long-running host cannot grow
/// them without limit.
pub fn note_read_now(state: &crate::AppState, session_id: &str, key: String, stamp: u64) -> bool {
    if session_id.trim().is_empty() {
        return false;
    }
    let mut ledgers = match state.session_ledgers.lock() { Ok(guard) => guard, Err(_) => return false };
    if ledgers.len() >= 64 && !ledgers.contains_key(session_id) {
        ledgers.clear();
    }
    let ledger = ledgers.entry(session_id.to_string()).or_insert_with(|| ReadLedger { seen: HashMap::new() });
    note_read(ledger, key, stamp)
}

pub fn claim_now(state: &crate::AppState, session_id: &str, turn_id: &str, name: String, args: String) -> bool {
    if session_id.trim().is_empty() || turn_id.trim().is_empty() {
        return false;
    }
    let key = (session_id.to_string(), turn_id.to_string());
    let mut guards = match state.turn_guards.lock() { Ok(guard) => guard, Err(_) => return false };
    if guards.len() >= 256 && !guards.contains_key(&key) {
        return true;
    }
    let guard = guards.entry(key).or_insert_with(|| TurnGuard { counts: HashMap::new(), total_steps: 0 });
    claim(guard, name, args)
}

/// Open a turn without erasing an active exchange's counters. A new `(sessionId, turnId)` gets a
/// fresh entry; seeing the same pair again is a tool-loop continuation, not a new turn. The map is
/// bounded, and a full map refuses new tracking rather than clearing repeat evidence.
pub fn begin_turn(state: &crate::AppState, session_id: &str, turn_id: &str) {
    if session_id.trim().is_empty() || turn_id.trim().is_empty() {
        return;
    }
    let key = (session_id.to_string(), turn_id.to_string());
    if let Ok(mut guards) = state.turn_guards.lock() {
        if guards.len() >= 256 && !guards.contains_key(&key) {
            return;
        }
        guards.entry(key).or_insert_with(|| TurnGuard { counts: HashMap::new(), total_steps: 0 });
    }
}

#[cfg(test)]
mod guards {
    use std::collections::HashMap;
    use super::{
        POLICY_ALLOWED, POLICY_DISABLED, POLICY_REFUSAL, SUBAGENT_TOOLS, ReadLedger, SkillEntry, TurnGuard,
        args_fingerprint, call_allowed, claim, contains_word, is_subagent_tool, note_read,
        policy_line, tier1_index, top_matches, visible_tools,
    };

    #[test]
    fn the_off_switch_names_the_refusal_it_actually_answers_with() {
        assert_eq!(policy_line(false).as_str(), POLICY_DISABLED);
        assert_eq!(policy_line(true).as_str(), POLICY_ALLOWED);
        assert_eq!(POLICY_REFUSAL.len(), 18usize);
    }

    #[test]
    fn a_disabled_session_never_sees_the_delegation_tools_it_was_never_given() {
        let names = vec!["execute_command".to_string(), "spawn_subagent".to_string(), "read_skill".to_string()];
        assert_eq!(visible_tools(names, false).len(), 2usize);
        assert_eq!(SUBAGENT_TOOLS.len(), 3usize);
        assert!(is_subagent_tool("delegate_task"), "the name is on the subagent surface");
        assert!(!call_allowed("hand_off_task".to_string(), false), "the switch refuses the call");
        assert!(call_allowed("hand_off_task".to_string(), true), "with the switch on this layer does not refuse it");
    }

    #[test]
    fn the_policy_line_is_the_same_bytes_whenever_the_mode_has_not_moved() {
        let first = policy_line(false);
        let second = policy_line(false);
        assert_eq!(first.as_str(), second.as_str());
        assert!(!first.contains("\n"), "one line only, so the cached prefix cannot shift");
    }

    #[test]
    fn tier_one_carries_the_names_it_switched_on_and_never_the_rest() {
        let entries = vec![
            SkillEntry { name: "rust_win32".to_string(), enabled: true, description: "Win32 handles and FFI rules for this release".to_string() },
            SkillEntry { name: "gepeto".to_string(), enabled: false, description: "launcher rules".to_string() },
        ];
        let index = tier1_index(entries);
        assert!(index.contains("rust_win32"), "the switched-on skill is indexed");
        assert!(!index.contains("gepeto"), "a switched-off skill never reaches the model");
    }

    #[test]
    fn a_long_description_is_clipped_at_a_whole_glyph_and_never_mid_character() {
        let long = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa tail";
        let entry = SkillEntry { name: "long_one".to_string(), enabled: true, description: long.to_string() };
        let index = tier1_index(vec![entry]);
        assert!(index.contains("..."), "the clip leaves its mark");
        assert!(index.len() < 168usize, "an index line stays inside what a turn can afford");
    }

    #[test]
    fn the_two_skills_a_turn_needs_are_the_ones_whose_words_the_turn_actually_used() {
        let entries = vec![
            SkillEntry { name: "rust_win32".to_string(), enabled: true, description: "handles, job objects and FFI for windows".to_string() },
            SkillEntry { name: "csv_probe".to_string(), enabled: true, description: "reading csv logs and counting rows".to_string() },
            SkillEntry { name: "off_one".to_string(), enabled: false, description: "csv rules that are switched off".to_string() },
        ];
        let picked = top_matches("count the rows in this csv log".to_string(), entries, 2usize);
        assert_eq!(picked.len(), 1usize);
        assert_eq!(picked[0].as_str(), "csv_probe");
    }

    #[test]
    fn two_turns_that_ask_the_same_thing_get_the_same_injection_they_were_promised() {
        let build = || vec![
            SkillEntry { name: "rust_win32".to_string(), enabled: true, description: "handles and job objects".to_string() },
            SkillEntry { name: "csv_probe".to_string(), enabled: true, description: "csv rows and counts".to_string() },
        ];
        let first = top_matches("job handles for windows".to_string(), build(), 2usize);
        let second = top_matches("Job HANDLES for Windows".to_string(), build(), 2usize);
        assert_eq!(first.join(",").as_str(), second.join(",").as_str());
    }

    #[test]
    fn a_query_that_names_nothing_worth_matching_injects_nothing_at_all() {
        let entries = vec![SkillEntry { name: "rust_win32".to_string(), enabled: true, description: "handles".to_string() }];
        assert_eq!(top_matches("hi".to_string(), entries, 2usize).len(), 0usize);
    }

    #[test]
    fn an_unchanged_file_read_twice_is_reported_as_a_repeat_and_a_changed_one_is_not() {
        let mut ledger = ReadLedger { seen: HashMap::new() };
        assert!(!note_read(&mut ledger, "C:/x.rs:1-40".to_string(), 11u64), "the first read is never a repeat");
        assert!(note_read(&mut ledger, "C:/x.rs:1-40".to_string(), 11u64), "same stamp means the bytes cannot have moved");
        assert!(!note_read(&mut ledger, "C:/x.rs:1-40".to_string(), 12u64), "a new stamp is a real re-read");
    }

    #[test]
    fn the_anti_loop_guard_stops_at_the_fourth_identical_call_it_never_makes() {
        let mut guard = TurnGuard { counts: HashMap::new(), total_steps: 0 };
        assert!(!claim(&mut guard, "read_slice".to_string(), "{oops".to_string()), "first ask runs");
        assert!(!claim(&mut guard, "read_slice".to_string(), "{oops".to_string()), "second ask runs");
        assert!(!claim(&mut guard, "read_slice".to_string(), "{oops".to_string()), "third ask runs");
        assert!(claim(&mut guard, "read_slice".to_string(), "{oops".to_string()), "the fourth identical ask is a loop");
        assert!(!claim(&mut guard, "read_slice".to_string(), "{other".to_string()), "different arguments are not the same call");
    }

    #[test]
    fn session_and_turn_state_never_fall_back_to_a_shared_bucket() {
        let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
        assert!(!super::note_read_now(&state, "", String::from("key"), 1), "an empty session is not a ledger");
        assert!(!super::claim_now(&state, "", "", String::from("read"), String::from("args")), "an empty turn is not a guard");
        assert!(!super::note_read_now(&state, "session-a", String::from("key"), 1));
        assert!(super::note_read_now(&state, "session-a", String::from("key"), 1));
        assert!(!super::note_read_now(&state, "session-b", String::from("key"), 1), "another session has its own ledger");
        for _ in 0..3 {
            assert!(!super::claim_now(&state, "session-a", "turn-a", String::from("read"), String::from("args")));
        }
        assert!(super::claim_now(&state, "session-a", "turn-a", String::from("read"), String::from("args")));
        assert!(!super::claim_now(&state, "session-b", "turn-a", String::from("read"), String::from("args")), "another turn has its own count");
        super::begin_turn(&state, "session-a", "turn-a");
        assert!(super::claim_now(&state, "session-a", "turn-a", String::from("read"), String::from("args")), "reusing a turn keeps the fourth-call block");
    }

    #[test]
    fn reused_turn_ids_preserve_counters_and_full_maps_fail_closed() {
        let state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
        for _ in 0..3 {
            assert!(!super::claim_now(&state, "session-a", "turn-a", String::from("read"), String::from("args")));
        }
        super::begin_turn(&state, "session-a", "turn-a");
        assert!(super::claim_now(&state, "session-a", "turn-a", String::from("read"), String::from("args")), "the fourth identical call is still blocked");
        let full_state = crate::AppState::new(std::env::temp_dir(), std::env::temp_dir());
        for index in 0..256 {
            assert!(!super::claim_now(&full_state, &format!("session-{index}"), "turn", String::from("read"), String::from("args")));
        }
        assert!(super::claim_now(&full_state, "new-session", "new-turn", String::from("read"), String::from("args")), "a full map refuses instead of resetting evidence");
        assert_eq!(full_state.turn_guards.lock().expect("guard map").len(), 256);
    }

    #[test]
    fn the_turn_total_step_budget_stops_distinct_calls() {
        let mut guard = TurnGuard { counts: HashMap::new(), total_steps: 0 };
        for index in 0..super::TURN_TOTAL_STEP_LIMIT {
            assert!(!claim(&mut guard, String::from("read"), format!("{index}")));
        }
        assert!(claim(&mut guard, String::from("read"), String::from("after-budget")));
        assert_eq!(guard.total_steps, super::TURN_TOTAL_STEP_LIMIT);
        assert!(guard.counts.len() <= 256);
    }

    #[test]
    fn the_argument_fingerprint_is_stable_and_never_leaks_the_arguments_it_hashed() {
        let one = args_fingerprint("{oops");
        let two = args_fingerprint("{oops");
        assert_eq!(one.as_str(), two.as_str());
        assert_eq!(one.len(), 16usize);
        assert!(!one.contains("#"), "the map key holds the digest, not the payload");
    }

    #[test]
    fn a_word_inside_a_longer_identifier_is_not_the_word_the_turn_asked_for() {
        assert!(!contains_word("csv_probe_rules", "pro"), "a piece of an identifier is not a match");
        assert!(contains_word("csv pro rules", "pro"), "the same letters standing between spaces are");
    }
}
