//! The smart auto-matcher: it resolves one global user preference (a thinking level, a reasoning
//! budget, a loop-pass count, a KV mode) against the levels a specific model actually supports, and
//! returns the effective value for this session.
//!
//! The invariant this module exists to enforce: a stored preference is NEVER mutated when a model
//! has fewer supported levels. The file keeps the person's choice (`preferredThinkingLevel`,
//! `preferredLoopPasses`), and the resolution happens per model, in memory, so opening a smaller
//! model never rewrites the file - it only decides what to run for this one.

/// The thinking-level ladder, index is the rank. `off/none (0) < minimal (1) < low (2) < medium (3)
/// < high (4) < xhigh/max (5)`. This is the single ordering every clamping decision is made against.
pub const THINKING_LEVELS: [&str; 6] = ["off", "minimal", "low", "medium", "high", "xhigh"];

/// The rank a level word carries on the ladder. `None` for a word the ladder does not know. The two
/// aliases matter because the templates spell the ends differently: `none` and `off` both mean "no
/// reasoning", `max` and `xhigh` both mean the widest budget.
pub fn thinking_level_rank(level: &str) -> Option<u32> {
    let folded = level.trim().to_lowercase();
    match folded.as_str() {
        "off" | "none" => Some(0),
        "minimal" => Some(1),
        "low" => Some(2),
        "medium" => Some(3),
        "high" => Some(4),
        "xhigh" | "max" => Some(5),
        _ => None,
    }
}

/// The canonical ladder word for a rank, used for display and for the "auto from XHigh" indicator. A
/// rank past the top of the ladder clamps to `xhigh`, the widest budget the ladder knows.
pub fn thinking_level_word(rank: u32) -> &'static str {
    THINKING_LEVELS.get(rank as usize).copied().unwrap_or("xhigh")
}

/// The reasoning budget (in tokens) a ladder rank maps to when the user left the budget on `auto`.
/// Each rung is roughly double the last, which matches how llama.cpp's reasoning budget scales. A
/// rank of 0 (no reasoning) carries a budget of 0: there is nothing to spend.
pub fn thinking_budget_for_rank(rank: u32) -> u64 {
    match rank {
        0 => 0,
        1 => 1024,
        2 => 2048,
        3 => 4096,
        4 => 8192,
        _ => 16384,
    }
}

/// Resolve the effective thinking level for one model from the stored preference rank and the levels
/// that model actually supports.
///
/// * The exact level exists in the supported set -> use it.
/// * The preference is above zero and missing -> pick the HIGHEST supported level at or below the
///   preference (e.g. `xhigh` on a model that only goes to `high` becomes `high`).
/// * Every enabled level exceeds the preference (e.g. `low` asked, but the model only offers
///   `medium/high/xhigh`) -> pick the LOWEST enabled level (`medium`).
/// * For a `toggle` model (only `off`/`on`): rank 0 -> `off`, any rank 1..5 -> `on`.
///
/// Returns `None` only when the model supports no thinking at all (`thinking_kind == "none"`), so the
/// caller leaves the setting untouched. The input `preferred` is never written back: this is a pure
/// resolution, and the stored preference survives the call.
pub fn resolve_thinking_level(
    kind: &str,
    supported: &[String],
    preferred: u32,
) -> Option<String> {
    if kind == "none" || supported.is_empty() {
        return None;
    }
    // The toggle case: the model only offers off/on. Rank 0 is off, anything else is on. This is the
    // mapping the spec asks for (levels map to sensible budgets when the budget is auto).
    if kind == "toggle" {
        return Some(if preferred == 0 { "off".to_string() } else { "on".to_string() });
    }
    // The levels case: work in rank space. Collect the ranks of every supported level.
    let supported_ranks: Vec<u32> = supported
        .iter()
        .filter_map(|level| thinking_level_rank(level))
        .collect();
    if supported_ranks.is_empty() {
        return None;
    }
    // Exact match wins first: the person asked for a level the model has, so run it.
    if supported_ranks.contains(&preferred) {
        return Some(thinking_level_word(preferred).to_string());
    }
    if preferred > 0 {
        // Prefer the highest supported level at or below the preference (downgrade, never upgrade).
        let at_or_below: Vec<u32> = supported_ranks.iter().copied().filter(|r| *r <= preferred).collect();
        if let Some(highest) = at_or_below.into_iter().max() {
            return Some(thinking_level_word(highest).to_string());
        }
    }
    // Every enabled level exceeds the preference: pick the lowest enabled one (never ask for more
    // than the person asked, but do not refuse to reason when the model has no low rung).
    let lowest = supported_ranks.into_iter().min().unwrap();
    Some(thinking_level_word(lowest).to_string())
}

/// The effective reasoning budget for a resolved level: the stored budget when it is set and positive,
/// otherwise the budget the ladder rank implies (so an `auto` budget follows the resolved level).
pub fn resolve_thinking_budget(preferred_budget: u64, level: &str) -> u64 {
    if preferred_budget > 0 {
        return preferred_budget;
    }
    thinking_budget_for_rank(thinking_level_rank(level).unwrap_or(0))
}

/// Clamp one outgoing `reasoning_effort` wire word to the ladder the target model's own chat template
/// declares. WHY: the engine validates the word against the template's declaration and refuses a word
/// the template never named with a 400 - measured on the bundled build 13024, `medium` and `minimal`
/// die against a template that declares only none/low/high/xhigh. The clamp picks the nearest declared
/// level by ladder rank; a tie goes to the higher level, so a depth ask never silently loses its
/// thinking. `none` and `off` are universal pass-throughs and are never clamped. A template that names
/// no ladder (empty levels) answers None: the word rides untouched, because an unreadable or ladderless
/// template is no reason to strip the person's ask.
pub fn clamp_effort_word(word: &str, levels: &[String]) -> Option<String> {
    let folded = word.trim().to_lowercase();
    if folded.is_empty() || folded == "none" || folded == "off" {
        return None;
    }
    let rank = thinking_level_rank(&folded)?;
    if levels.iter().any(|level| level.trim().to_lowercase() == folded) {
        return None;
    }
    let mut best: Option<(u32, u32, String)> = None;
    for level in levels {
        let Some(level_rank) = thinking_level_rank(level) else { continue };
        let distance = level_rank.abs_diff(rank);
        let better = match &best {
            None => true,
            Some((best_distance, best_rank, _)) => distance < *best_distance || (distance == *best_distance && level_rank > *best_rank),
        };
        if better {
            best = Some((distance, level_rank, level.trim().to_lowercase()));
        }
    }
    best.map(|(_, _, word)| word)
}

/// The loop-pass kinds a model's engine supports. `none` is the standard dense/MoE model; `fixed` is
/// an architecture with a fixed number of looped layers (Inkling, Ouro); `fork_flags` is a model that
/// takes `--loop-passes` / `--loop-adapter` / `--loop-cd-omega` at launch; `variable_kv_override` is a
/// model (e.g. dory) that needs `--override-kv` to change its KV per loop.
pub const LOOP_KINDS: [&str; 4] = ["none", "fixed", "fork_flags", "variable_kv_override"];

/// Resolve the effective loop-pass count for one model from the stored preference and what the model
/// actually supports. A fixed model stays at its fixed count (the preference cannot change how many
/// looped layers an architecture has). A fork-flags model clamps the preference to the supported max.
/// A `variable_kv_override` model clamps to the max as well. `none` returns 0.
pub fn resolve_loop_passes(kind: &str, preferred: u64, fixed: Option<u64>, max: u64) -> u64 {
    // An unknown kind is treated as a non-looped model: no passes to resolve. The canonical list is
    // the only set this resolver accepts, so a word outside it never reaches the match below.
    if !LOOP_KINDS.contains(&kind) {
        return 0;
    }
    match kind {
        "fixed" => fixed.unwrap_or(0),
        "none" => 0,
        // fork_flags and variable_kv_override both take a per-request pass count; clamp to the max.
        "fork_flags" | "variable_kv_override" => {
            if max == 0 {
                preferred
            } else {
                preferred.min(max)
            }
        }
        _ => 0,
    }
}

/// The KV mode words a loop model can be set to. `per_loop` keeps a fresh KV per loop (the dory case),
/// `last_loop` keeps only the final loop's KV (cheaper), `shared` shares one KV across loops. A word
/// outside this set is refused at the prefs door, so the resolver only ever sees these three.
pub const LOOP_KV_MODES: [&str; 3] = ["per_loop", "last_loop", "shared"];

/// The effective KV mode for one model: the stored preference when it is a valid mode, else the
/// default for the loop kind (`per_loop` for dory-style overrides, `last_loop` for fixed loops).
pub fn resolve_loop_kv_mode(kind: &str, preferred: Option<&str>) -> &'static str {
    if let Some(mode) = preferred {
        for candidate in LOOP_KV_MODES {
            if mode == candidate {
                return candidate;
            }
        }
    }
    match kind {
        "variable_kv_override" => "per_loop",
        "fixed" => "last_loop",
        _ => "shared",
    }
}

/// The sampling profile the Auto setting applies when the person never named a number of their own.
/// A model that thinks explores: a wide temperature and top-p, because the reasoning block carries the
/// discipline and a greedy decode flattens the exploration the block exists for. A model that does not
/// think stays disciplined: a moderate temperature and top-p with the repetition and presence penalties
/// that keep a non-reasoning answer from drifting. These are the Auto numbers - an explicit setting in
/// the run config always wins over them; this function only answers what Auto would apply, and the
/// model profile carries it so a screen can show the person what they are leaving on the table.
pub fn auto_sampling_defaults(thinking_active: bool) -> serde_json::Value {
    if thinking_active {
        serde_json::json!({
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "min_p": 0.02,
            "note": "auto profile with thinking active: exploration"
        })
    } else {
        serde_json::json!({
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 40,
            "min_p": 0.05,
            "repetition_penalty": 1.05,
            "presence_penalty": 0.2,
            "note": "auto profile without thinking: discipline"
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ladder_orders_the_levels_with_their_aliases() {
        assert_eq!(thinking_level_rank("off"), Some(0));
        assert_eq!(thinking_level_rank("none"), Some(0));
        assert_eq!(thinking_level_rank("minimal"), Some(1));
        assert_eq!(thinking_level_rank("low"), Some(2));
        assert_eq!(thinking_level_rank("medium"), Some(3));
        assert_eq!(thinking_level_rank("high"), Some(4));
        assert_eq!(thinking_level_rank("xhigh"), Some(5));
        assert_eq!(thinking_level_rank("max"), Some(5));
        assert_eq!(thinking_level_rank("bogus"), None);
        // Case and whitespace do not change the rank.
        assert_eq!(thinking_level_rank(" HIGH "), Some(4));
    }

    #[test]
    fn an_exact_supported_level_is_used() {
        let supported = vec!["medium".to_string(), "high".to_string(), "xhigh".to_string()];
        assert_eq!(resolve_thinking_level("levels", &supported, 3), Some("medium".to_string()));
        assert_eq!(resolve_thinking_level("levels", &supported, 4), Some("high".to_string()));
    }

    #[test]
    fn a_missing_higher_level_downgrades_to_the_highest_supported() {
        // xhigh (5) on Bonsai 2.5 which only offers medium/high/xhigh -> the highest at or below 5 is
        // xhigh itself. But xhigh on a model that only goes to high -> high.
        let supported = vec!["medium".to_string(), "high".to_string()];
        assert_eq!(resolve_thinking_level("levels", &supported, 5), Some("high".to_string()));
        // A preference of high (4) where only medium is available -> medium.
        let only_medium = vec!["medium".to_string()];
        assert_eq!(resolve_thinking_level("levels", &only_medium, 4), Some("medium".to_string()));
    }

    #[test]
    fn an_all_higher_supported_set_picks_the_lowest_enabled() {
        // The spec example: `low` (2) asked on Bonsai 2.5 (medium/high/xhigh). Every enabled level
        // exceeds the preference, so pick the lowest enabled (medium).
        let supported = vec!["medium".to_string(), "high".to_string(), "xhigh".to_string()];
        assert_eq!(resolve_thinking_level("levels", &supported, 2), Some("medium".to_string()));
    }

    #[test]
    fn a_toggle_model_maps_zero_to_off_and_anything_else_to_on() {
        let supported = vec!["off".to_string(), "on".to_string()];
        assert_eq!(resolve_thinking_level("toggle", &supported, 0), Some("off".to_string()));
        assert_eq!(resolve_thinking_level("toggle", &supported, 1), Some("on".to_string()));
        assert_eq!(resolve_thinking_level("toggle", &supported, 5), Some("on".to_string()));
    }

    #[test]
    fn a_model_with_no_thinking_returns_none() {
        assert_eq!(resolve_thinking_level("none", &[], 3), None);
        assert_eq!(resolve_thinking_level("none", &["off".to_string()], 3), None);
    }

    #[test]
    fn the_budget_follows_the_resolved_level_when_auto() {
        // Auto budget (0) with a resolved level of high -> 8192.
        assert_eq!(resolve_thinking_budget(0, "high"), 8192);
        assert_eq!(resolve_thinking_budget(0, "medium"), 4096);
        assert_eq!(resolve_thinking_budget(0, "off"), 0);
        // A stored budget wins over the ladder.
        assert_eq!(resolve_thinking_budget(512, "high"), 512);
    }

    #[test]
    fn the_effort_clamp_rounds_to_the_nearest_declared_level() {
        // The Qwen4 ladder: the template declares none/low/high/xhigh, so the wire words that are
        // not on it round to the nearest rung, ties going to the higher one.
        let qwen4 = vec!["none".to_string(), "low".to_string(), "high".to_string(), "xhigh".to_string()];
        assert_eq!(clamp_effort_word("medium", &qwen4).as_deref(), Some("high"));
        assert_eq!(clamp_effort_word("minimal", &qwen4).as_deref(), Some("low"));
        // A declared word rides untouched, and the universal pass-throughs are never clamped.
        assert_eq!(clamp_effort_word("low", &qwen4), None);
        assert_eq!(clamp_effort_word("none", &qwen4), None);
        assert_eq!(clamp_effort_word("off", &qwen4), None);
        // A ladderless template leaves the word alone: nothing to clamp against.
        assert_eq!(clamp_effort_word("medium", &[]), None);
        // A toggle-only set (off/on) clamps onto off rather than dying on an undeclared word:
        // "on" carries no ladder rank, so off is the only clampable rung.
        let toggle = vec!["off".to_string(), "on".to_string()];
        assert_eq!(clamp_effort_word("medium", &toggle).as_deref(), Some("off"));
        // Case and whitespace fold.
        assert_eq!(clamp_effort_word(" MEDIUM ", &qwen4).as_deref(), Some("high"));
    }

    #[test]
    fn loop_passes_clamp_to_the_supported_max() {
        // fork_flags with a max of 8 and a preference of 12 -> 8.
        assert_eq!(resolve_loop_passes("fork_flags", 12, None, 8), 8);
        // A preference below the max is carried.
        assert_eq!(resolve_loop_passes("fork_flags", 3, None, 8), 3);
        // No max known: carry the preference.
        assert_eq!(resolve_loop_passes("fork_flags", 3, None, 0), 3);
    }

    #[test]
    fn a_fixed_model_stays_at_its_fixed_count() {
        // Inkling 2 Mini is fixed at 3 loops; the preference cannot change that.
        assert_eq!(resolve_loop_passes("fixed", 10, Some(3), 3), 3);
        assert_eq!(resolve_loop_passes("fixed", 0, Some(4), 4), 4);
    }

    #[test]
    fn a_none_model_carries_no_loop_passes() {
        assert_eq!(resolve_loop_passes("none", 5, None, 5), 0);
    }

    #[test]
    fn the_loop_kv_mode_falls_back_to_the_kind_default() {
        assert_eq!(resolve_loop_kv_mode("variable_kv_override", None), "per_loop");
        assert_eq!(resolve_loop_kv_mode("fixed", None), "last_loop");
        assert_eq!(resolve_loop_kv_mode("none", None), "shared");
        // A valid stored mode wins.
        assert_eq!(resolve_loop_kv_mode("variable_kv_override", Some("last_loop")), "last_loop");
        // An invalid stored mode falls back.
        assert_eq!(resolve_loop_kv_mode("variable_kv_override", Some("bogus")), "per_loop");
    }

    #[test]
    fn the_auto_sampling_profile_follows_the_thinking_state() {
        // Stage 4: the Auto profile is the honest answer to "what would run without my own numbers".
        let active = auto_sampling_defaults(true);
        assert_eq!(active["temperature"].as_f64(), Some(1.0), "thinking explores");
        assert_eq!(active["top_p"].as_f64(), Some(0.95));
        let quiet = auto_sampling_defaults(false);
        assert_eq!(quiet["temperature"].as_f64(), Some(0.7), "no thinking stays disciplined");
        assert_eq!(quiet["top_p"].as_f64(), Some(0.8));
        assert!(quiet["repetition_penalty"].is_number(), "the discipline profile carries its penalties");
        assert!(quiet["presence_penalty"].is_number());
        // The tag-based kind resolves on the same ladder: off stays off, a rank above zero picks low
        // or high - never a level the template does not carry.
        let levels = vec!["off".to_string(), "low".to_string(), "high".to_string()];
        assert_eq!(resolve_thinking_level("tags", &levels, 0).as_deref(), Some("off"));
        assert_eq!(resolve_thinking_level("tags", &levels, 2).as_deref(), Some("low"));
        assert_eq!(resolve_thinking_level("tags", &levels, 5).as_deref(), Some("high"), "xhigh clamps down to the highest rung the tags carry");
    }
}
