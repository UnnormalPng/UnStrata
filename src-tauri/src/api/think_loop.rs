//! Stage 6E.1, widened by Performance Package 1: the dual-mode anti-loop sentinel.
//!
//! A reasoning model that falls into a phrase loop inside its `<think>` block keeps spending
//! tokens on the same sentence until the completion runs out, and the person waits for nothing
//! but that line again. This watch sits on the live stream, so the run is cancelled the moment
//! the loop is proven and the caller gets a `loop_detected` event to retry on instead of a wall
//! of copied text.
//!
//! Two modes, because the two halves of an answer fail differently:
//!
//! * INSIDE the thinking block (a literal `<think>` in the content stream, or the engine's
//!   reasoning channel, which IS the thinking block): a phrase of at least 40 characters
//!   repeated three consecutive times proves the loop. A tag split across two SSE frames still
//!   arms it, because the held-back tail is carried into the next feed; `</think>` disarms it.
//! * OUTSIDE the thinking block - the answer itself, which is all a pure-Instruct model like
//!   Qwen3-Coder-Next ever produces - only a pathological degenerate loop is proven: one run of
//!   consecutive copies of the same 1..64 character pattern that carries no whitespace at all,
//!   AND spanning at least [`OUT_MIN_TOTAL_RUN`] consecutive characters. Valid syntax is left
//!   alone by construction: indentation and spaced code arrays carry whitespace, so no
//!   whitespace-free pattern ever spans them; a stretched word ("aaaa..."), a Markdown rule, a
//!   code separator, a wide table rule, a long unbreakable token or a URL never reaches the
//!   absolute floor, while a genuinely stuck sampler runs far past it before max_tokens ends the
//!   run. The per-pattern copy floors below still stand: a punctuation-only unit (`------`,
//!   `====`, a `|---|---|` table rule) needs 12 consecutive copies on top of the floor, because
//!   horizontal rules and wide table rows are legal markdown.
//!
//! Detection walks characters, never bytes: a Cyrillic thought is multi-byte UTF-8 and a window
//! cut at a byte offset would land inside a glyph. The work per character is bounded by the ring,
//! not by the length of the thought, and every buffer here is capped.

pub(crate) const MIN_PHRASE: usize = 40;
pub(crate) const REPEATS: usize = 3;
pub(crate) const RING_CHARS: usize = 4096;
pub(crate) const MAX_PERIOD: usize = 341;
pub(crate) const MAX_RETRIES: usize = 2;
/// Package 1: the retry varies the sampler with one gentle, fixed frequency penalty. WHY fixed
/// rather than stepped: the retry is only varied while a loop is live, so a run that answers
/// normally never carries a penalty that could bend its JSON keys, and one known number is a
/// number the run-settings door can show the person.
pub(crate) const RETRY_FREQUENCY_PENALTY: f64 = 0.35;

/// The outside-the-block ladder: a pattern of 1..=64 characters, no whitespace inside it, must
/// repeat this many consecutive times before the stream is cut.
pub(crate) const OUT_MIN_PERIOD: usize = 1;
pub(crate) const OUT_MAX_PERIOD: usize = 64;
pub(crate) const OUT_REPEATS: usize = 6;
/// A pattern made only of punctuation needs this many: `------` and `|---|---|` are syntax, and
/// only a run long past any rule a person would write proves the sampler is stuck.
pub(crate) const OUT_PUNCTUATION_REPEATS: usize = 12;
/// The absolute floor on the outside ladder: a repetition only proves a stuck sampler when the
/// repeated run spans this many consecutive characters. The copy floors above count COPIES, and
/// a copy can be one character - without this floor a stretched word ("aaaa..."), a Markdown
/// rule, a code separator or a long unbreakable token would trip the watch at six characters.
/// No legitimate run of one character, one rule or one token reaches 256; a genuinely stuck
/// generation loop runs far past it, and the cut lands there instead of at max_tokens.
pub(crate) const OUT_MIN_TOTAL_RUN: usize = 256;

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";
const BASE: u64 = 131u64;

pub(crate) struct ThinkWatch {
    armed: bool,
    pending: String,
    ring: Vec<char>,
    ph: Vec<u64>,
    out_ring: Vec<char>,
    out_ph: Vec<u64>,
    pow: Vec<u64>,
    reason: Option<String>,
    out_reason: Option<String>,
    retries: u64,
    /// Persistent inline thinking channel and a possible partial tag tail.
    inline_open: bool,
    inline_pending: String,
}

impl ThinkWatch {
    pub(crate) fn fresh() -> ThinkWatch {
        // The hash math wraps on purpose: a rolling polynomial hash over u64 is defined modulo
        // 2^64, and a plain multiply would trap in a debug build once the power table gets wide.
        let mut pow: Vec<u64> = vec![1u64];
        for _ in 0..MAX_PERIOD {
            pow.push(pow[pow.len() - 1].wrapping_mul(BASE));
        }
        ThinkWatch {
            armed: false,
            pending: String::new(),
            ring: vec![],
            ph: vec![0u64],
            out_ring: vec![],
            out_ph: vec![0u64],
            pow,
            reason: None,
            out_reason: None,
            retries: 0u64,
            inline_open: false,
            inline_pending: String::new(),
        }
    }

    /// Arm the watch without a tag: the engine's reasoning channel is already the thinking block.
    pub(crate) fn begin_implicit(&mut self) {
        self.armed = true;
    }

    /// Split inline thinking across arbitrary batch boundaries. Partial tags stay in
    /// `inline_pending` instead of leaking into either output channel.
    pub(crate) fn split_inline(&mut self, text: &str) -> (String, String) {
        let mut input = self.inline_pending.clone();
        input.push_str(text);
        self.inline_pending.clear();
        let mut answer = String::new();
        let mut thought = String::new();
        let mut at = 0usize;
        loop {
            let needle = if self.inline_open { CLOSE } else { OPEN };
            let hay = &input[at..];
            match hay.find(needle) {
                Some(pos) => {
                    let segment = &hay[..pos];
                    if self.inline_open {
                        thought.push_str(segment);
                    } else {
                        answer.push_str(segment);
                    }
                    at += pos + needle.len();
                    self.inline_open = !self.inline_open;
                }
                None => {
                    let hold = partial_tail(hay);
                    let end = hay.len().saturating_sub(hold);
                    if end > 0 {
                        let segment = &hay[..end];
                        if self.inline_open {
                            thought.push_str(segment);
                        } else {
                            answer.push_str(segment);
                        }
                    }
                    self.inline_pending = hay[end..].to_string();
                    break;
                }
            }
        }
        (answer, thought)
    }

    /// Feed one content chunk through the tag machine and both repeat ladders. Returns true once
    /// a loop has been proven; the caller then cancels the stream.
    pub(crate) fn feed(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        let probe = if self.pending.is_empty() {
            text.to_string()
        } else {
            [self.pending.to_string(), text.to_string()].join("")
        };
        self.pending = String::new();
        let mut at = 0usize;
        loop {
            let needle = if self.armed { CLOSE } else { OPEN };
            let hay = &probe[at..];
            match hay.find(needle) {
                Some(pos) => {
                    self.walk(&probe[at..at + pos]);
                    self.armed = !self.armed;
                    at = at + pos + needle.len();
                }
                None => {
                    let hold = partial_tail(&probe[at..]);
                    let end = probe.len().saturating_sub(hold);
                    if end > at {
                        self.walk(&probe[at..end]);
                    }
                    self.pending = probe[end..].to_string();
                    break;
                }
            }
        }
        self.reason.is_some() || self.out_reason.is_some()
    }

    /// Feed a chunk that arrived on the reasoning channel: it is inside the thinking block by
    /// definition, so no tag is needed and no tag may disarm it.
    pub(crate) fn feed_reasoning(&mut self, text: &str) -> bool {
        self.begin_implicit();
        for c in text.chars() {
            self.step(c);
        }
        self.reason.is_some()
    }

    fn walk(&mut self, text: &str) {
        for c in text.chars() {
            if self.armed {
                self.step(c);
            } else {
                self.step_out(c);
            }
        }
    }

    fn step(&mut self, c: char) {
        let value = (c as u64) + 1u64;
        self.ring.push(c);
        let last = self.ph[self.ph.len() - 1];
        self.ph.push(last.wrapping_mul(BASE).wrapping_add(value));
        if self.ring.len() > RING_CHARS {
            self.ring = self.ring[512..].to_vec();
            self.ph = vec![0u64];
            let mut running: u64 = 0u64;
            for ch in &self.ring {
                running = running.wrapping_mul(BASE).wrapping_add((*ch as u64) + 1u64);
                self.ph.push(running);
            }
        }
        if self.reason.is_some() {
            return;
        }
        self.scan();
    }

    /// One character of the answer channel: the same bounded ring, the outside ladder.
    fn step_out(&mut self, c: char) {
        let value = (c as u64) + 1u64;
        self.out_ring.push(c);
        let last = self.out_ph[self.out_ph.len() - 1];
        self.out_ph.push(last.wrapping_mul(BASE).wrapping_add(value));
        if self.out_ring.len() > RING_CHARS {
            self.out_ring = self.out_ring[512..].to_vec();
            self.out_ph = vec![0u64];
            let mut running: u64 = 0u64;
            for ch in &self.out_ring {
                running = running.wrapping_mul(BASE).wrapping_add((*ch as u64) + 1u64);
                self.out_ph.push(running);
            }
        }
        if self.out_reason.is_some() {
            return;
        }
        self.scan_out();
    }

    /// Three consecutive blocks of the same length, standing at the end of the ring. The hash
    /// comparison is only a filter: a match is confirmed against the characters before anything
    /// is reported, so a collision can never cancel a good answer.
    fn scan(&mut self) {
        let n = self.ring.len();
        for period in MIN_PHRASE..=MAX_PERIOD {
            if n < period * REPEATS {
                break;
            }
            let start = n - period * REPEATS;
            let a = block(&self.ph, &self.pow, start, period);
            let b = block(&self.ph, &self.pow, start + period, period);
            let c = block(&self.ph, &self.pow, start + 2 * period, period);
            if !(a == b && b == c) {
                continue;
            }
            if confirms(&self.ring, start, period, REPEATS) {
                self.reason = Some(format!("thought phrase of {0} chars repeated {1} times", period, REPEATS));
                return;
            }
        }
    }

    /// The answer-channel ladder. A whitespace-free pattern of 1..=64 characters standing at the
    /// end of the ring in 6 consecutive copies is a stuck sampler; a punctuation-only unit needs
    /// 12, because `------` and a wide `|---|` table rule are legal syntax, not entropy. On top
    /// of both copy floors sits the absolute one: the repeated run must span at least
    /// [`OUT_MIN_TOTAL_RUN`] characters, so a stretched word, a rule, a separator or a long
    /// token is never aborted while a genuinely stuck loop still is, far past any syntax.
    fn scan_out(&mut self) {
        let n = self.out_ring.len();
        // No pattern of any period can confirm below the absolute floor: a short ring stands
        // down in one comparison instead of walking 64 periods per character.
        if n < OUT_MIN_TOTAL_RUN {
            return;
        }
        for period in OUT_MIN_PERIOD..=OUT_MAX_PERIOD {
            // Classify the newest copy: whitespace inside the unit means the run is prose, a
            // spaced array or indentation - never a whitespace-free degenerate pattern.
            let mut letters = false;
            let mut whitespace = false;
            for k in (n - period)..n {
                let ch = self.out_ring[k];
                if ch.is_whitespace() { whitespace = true; break; }
                if ch.is_alphanumeric() { letters = true; }
            }
            if whitespace {
                continue;
            }
            let base = if letters { OUT_REPEATS } else { OUT_PUNCTUATION_REPEATS };
            // The copies the absolute floor needs at this period, rounded up: the run must
            // span OUT_MIN_TOTAL_RUN characters before any verdict stands.
            let floor_copies = (OUT_MIN_TOTAL_RUN + period - 1) / period;
            let needed = base.max(floor_copies);
            if n < period * needed {
                continue;
            }
            let start = n - period * needed;
            if !confirms(&self.out_ring, start, period, needed) {
                continue;
            }
            self.out_reason = Some(format!("answer pattern of {0} chars repeated {1} times", period, needed));
            return;
        }
    }
}

fn block(ph: &[u64], pow: &[u64], at: usize, len: usize) -> u64 {
    ph[at + len].wrapping_sub(ph[at].wrapping_mul(pow[len]))
}

fn confirms(ring: &[char], start: usize, period: usize, copies: usize) -> bool {
    for k in 0..period {
        let a = ring[start + k];
        for copy in 1..copies {
            if ring[start + copy * period + k] != a {
                return false;
            }
        }
    }
    true
}

/// The longest tail that could still become a tag, measured in whole characters and returned as
/// the byte length to hold back. A tag split across frames is the whole reason this exists: `<thi`
/// at the end of one frame and `nk>` at the start of the next is one open tag. The walk never cuts
/// a multi-byte glyph, so a Cyrillic thought cannot tear the slice it is handed.
fn partial_tail(text: &str) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let ceiling = smallest(smallest(OPEN.len(), CLOSE.len().saturating_sub(1)), chars.len());
    let mut best = 0usize;
    for k in 1..=ceiling {
        let mut tail = String::new();
        for ch in &chars[chars.len() - k..] {
            tail.push(*ch);
        }
        if OPEN.starts_with(&tail) || CLOSE.starts_with(&tail) {
            best = k;
        }
    }
    let mut bytes = 0usize;
    for ch in &chars[chars.len() - best..] {
        bytes += ch.len_utf8();
    }
    bytes
}

fn smallest(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

/// The varied condition for the next attempt, or None once the cap is spent. WHY one gentle fixed
/// frequency penalty rather than a stepped one: the retry is only varied while the loop is live,
/// so a run that answers normally never carries a penalty that could bend its JSON keys.
pub(crate) fn retry_plan(watch: &mut ThinkWatch) -> Option<serde_json::Value> {
    if watch.retries >= (MAX_RETRIES as u64) {
        return None;
    }
    watch.retries += 1u64;
    Some(serde_json::json!({
        "attempt": watch.retries,
        "frequency_penalty": RETRY_FREQUENCY_PENALTY,
        "reason": reason(watch).unwrap_or_else(|| String::from("loop detected")),
    }))
}

pub(crate) fn loop_detected(watch: &ThinkWatch) -> bool {
    watch.reason.is_some() || watch.out_reason.is_some()
}

pub(crate) fn reason(watch: &ThinkWatch) -> Option<String> {
    watch.reason.clone().or_else(|| watch.out_reason.clone())
}

pub(crate) fn retries(watch: &ThinkWatch) -> u64 {
    watch.retries
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHRASE: &str = "the same sentence again and again inside the thought channel of the model";

    #[test]
    fn a_phrase_repeated_three_times_inside_the_think_block_is_caught() {
        let mut watch = ThinkWatch::fresh();
        assert!(!watch.feed("<think>"), "the tag alone proves nothing");
        for _ in 0..REPEATS {
            watch.feed(PHRASE);
        }
        assert!(loop_detected(&watch), "three copies of one long phrase inside the block prove the loop");
        let why = reason(&watch).unwrap_or_else(|| String::from(""));
        assert!(why.contains("repeated"), "the reason names what was seen: {0}", why);
    }

    #[test]
    fn a_tag_split_across_two_frames_still_arms_the_sentinel() {
        let mut watch = ThinkWatch::fresh();
        assert!(!watch.feed("<thi"), "half a tag is held back, not read as text");
        assert!(!watch.feed("nk>"), "the other half closes the tag and arms the watch");
        for _ in 0..REPEATS {
            watch.feed(PHRASE);
        }
        assert!(loop_detected(&watch), "a tag cut between two SSE frames is still one open tag");
    }

    #[test]
    fn the_same_repetition_outside_the_think_block_is_left_alone() {
        let mut watch = ThinkWatch::fresh();
        for _ in 0..REPEATS {
            watch.feed(PHRASE);
        }
        assert!(!loop_detected(&watch), "prose that repeats a long sentence is the model's own style, not a broken sampler");
    }

    #[test]
    fn a_close_tag_disarms_the_sentinel_for_the_rest_of_the_answer() {
        let mut watch = ThinkWatch::fresh();
        watch.feed("<think>");
        watch.feed("a thought that ends here</think>");
        for _ in 0..REPEATS {
            watch.feed(PHRASE);
        }
        assert!(!loop_detected(&watch), "after the close tag the answer is prose again and stays whole");
    }

    #[test]
    fn an_implicit_open_from_the_prompt_template_arms_without_a_tag() {
        let mut watch = ThinkWatch::fresh();
        watch.begin_implicit();
        for _ in 0..REPEATS {
            watch.feed(PHRASE);
        }
        assert!(loop_detected(&watch), "a template that opens the block itself arms the watch with no tag in the stream");
    }

    #[test]
    fn a_cyrillic_thought_is_measured_in_characters_and_never_panics_on_a_byte_cut() {
        let mut watch = ThinkWatch::fresh();
        let mut thought = String::new();
        for _ in 0..12 {
            thought += "\u{0412}\u{043e}\u{0432}\u{043b}";
        }
        assert!(thought.chars().count() >= MIN_PHRASE, "the phrase clears the floor in characters, not bytes");
        watch.feed("<think>");
        for _ in 0..REPEATS {
            watch.feed(&thought);
        }
        assert!(loop_detected(&watch), "a multi-byte thought is caught the same way an ascii one is");
    }

    #[test]
    fn varied_thought_text_never_trips_the_sentinel() {
        let mut watch = ThinkWatch::fresh();
        watch.feed("<think>");
        for i in 0..200 {
            let line = format!("line {0} differs from the next", i);
            watch.feed(&line);
        }
        assert!(!loop_detected(&watch), "a long varied thought stays whole");
    }

    #[test]
    fn the_retry_plan_stops_at_two_attempts_and_carries_the_gentle_frequency_penalty() {
        let mut watch = ThinkWatch::fresh();
        for _ in 0..REPEATS {
            watch.feed_reasoning(PHRASE);
        }
        let first = retry_plan(&mut watch);
        let second = retry_plan(&mut watch);
        let third = retry_plan(&mut watch);
        assert!(first.is_some() && second.is_some(), "two varied conditions are offered, no more");
        assert!(third.is_none(), "the third ask gets nothing: the cycle stops and reports");
        assert_eq!(2u64, retries(&watch), "the cap is two attempts per step, never a fresh loop of retries");
        let penalty = first.unwrap()["frequency_penalty"].as_f64().unwrap_or(0.0);
        assert_eq!(penalty, RETRY_FREQUENCY_PENALTY, "one gentle number, not a ladder: {0}", penalty);
        assert!(penalty > 0.0 && penalty < 1.0, "gentle means inside the sampler's soft range");
    }

    #[test]
    fn a_short_pattern_is_caught_once_the_run_spans_the_absolute_floor() {
        let mut watch = ThinkWatch::fresh();
        for _ in 0..100 {
            watch.feed("ab");
        }
        assert!(!loop_detected(&watch), "a 200-character run is below the absolute floor: a legitimate answer keeps running");
        for _ in 0..28 {
            watch.feed("ab");
        }
        assert!(loop_detected(&watch), "the same pattern past 256 consecutive characters is a stuck sampler");
        let why = reason(&watch).unwrap_or_else(|| String::from(""));
        assert!(why.starts_with("answer pattern"), "the reason names the outside mode: {0}", why);
    }

    #[test]
    fn a_few_copies_of_a_short_pattern_stay_whole() {
        let mut watch = ThinkWatch::fresh();
        for _ in 0..(OUT_REPEATS - 1) {
            watch.feed("ab");
        }
        assert!(!loop_detected(&watch), "five copies of a two-character pattern are just a word");
        for _ in 0..120 {
            watch.feed("ab");
        }
        assert!(!loop_detected(&watch), "even 250 characters of the pattern stay under the absolute floor");
    }

    #[test]
    fn code_arrays_indentation_and_table_rules_never_trip_the_outside_ladder() {
        let mut watch = ThinkWatch::fresh();
        watch.feed("let zeros = [0, 0, 0, 0, 0, 0, 0, 0];\n");
        watch.feed("    \n        \n    ");
        watch.feed("|---|---|---|---|---|---|");
        watch.feed("\n------\n======\n");
        watch.feed("aaaa\nbbbb\ncccc\n");
        assert!(!loop_detected(&watch), "spaced arrays, indentation, a wide table rule and a horizontal rule are syntax, not entropy");
    }

    #[test]
    fn two_hundred_identical_chars_wide_rules_and_long_tokens_never_abort_a_legitimate_answer() {
        /* The regression the absolute floor exists for: a legitimate answer that carries a long
           run of one character, a wide Markdown table rule, a code separator and an unbreakable
           token is never cut, while a genuine phrase loop inside the block is still caught. */
        let mut watch = ThinkWatch::fresh();
        for _ in 0..200 {
            watch.feed("a");
        }
        assert!(!loop_detected(&watch), "200 identical characters are a stretched word, not a proven loop");
        let mut rule = String::new();
        for _ in 0..20 {
            rule.push_str("|---");
        }
        watch.feed(&rule);
        watch.feed("------------------------------------------------------------\n");
        watch.feed("https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF/resolve/main/Qwen3-Coder-Next-Q4_K_XL-00001-of-00002.gguf");
        assert!(!loop_detected(&watch), "a wide table rule, a 60-dash separator and a long unbreakable URL are all syntax");
        // The genuine loop the sentinel exists for: the same phrase three times inside the block.
        watch.feed("<think>");
        for _ in 0..REPEATS {
            watch.feed(PHRASE);
        }
        assert!(loop_detected(&watch), "a real phrase loop inside the thinking block is still caught");
    }

    #[test]
    fn a_punctuation_only_run_needs_the_absolute_floor_too() {
        let mut watch = ThinkWatch::fresh();
        for _ in 0..100 {
            watch.feed("-");
        }
        assert!(!loop_detected(&watch), "a hundred dashes are still plausibly a rule the model drew");
        for _ in 0..156 {
            watch.feed("-");
        }
        assert!(loop_detected(&watch), "a dash run past the absolute floor proves the sampler is stuck");
    }

    #[test]
    fn a_cyrillic_answer_loop_outside_the_block_is_caught_in_characters() {
        let mut watch = ThinkWatch::fresh();
        for _ in 0..(OUT_MIN_TOTAL_RUN / 4 + 1) {
            watch.feed("\u{0412}\u{043e}\u{0432}\u{043b}");
        }
        assert!(loop_detected(&watch), "a multi-byte answer loop is caught the same way an ascii one is");
    }

    #[test]
    fn the_outside_ladder_restarts_after_the_block_closes() {
        let mut watch = ThinkWatch::fresh();
        watch.feed("<think>");
        // A short burst inside the block: the inside ladder only proves a 40-char phrase loop,
        // and a long repeated run there would be one by construction.
        for _ in 0..8 {
            watch.feed("ab");
        }
        assert!(!loop_detected(&watch), "inside the block only the 40-char phrase rule runs");
        watch.feed("</think>");
        for _ in 0..(OUT_MIN_TOTAL_RUN / 2 + 1) {
            watch.feed("cd");
        }
        assert!(loop_detected(&watch), "after the close tag the answer channel is watched again");
    }
}
