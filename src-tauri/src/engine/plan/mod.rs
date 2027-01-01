//! The argv planner: what gets handed to `llama-server` on a raise, decided from the binary's own
//! help page and the parsed shard set. Split out of the engine module so the launch contract has one
//! home: the value-shape validator that keeps a poisoned argument out of the argv, the
//! flash-attention detection, the expert-cache block, the card-budget offload block and the vision
//! projector pairing each live in their own file, and [`llama_server_argv`] orchestrates them.
use super::*;
use super::budget;
use super::gguf;

pub mod fa;
pub mod moe_cache;
pub mod mmproj;
pub mod offload;
pub mod spec;

// The engine's raise path reaches the vision pairing by its bare name, so mmproj_argv is
// re-exported here next to the orchestrator's own items; the engine module then lifts the whole
// plan into its own namespace with `pub use plan::*`, keeping every external caller unbroken.
pub use mmproj::mmproj_argv;

/// The argv one direct llama-server raise carries, plus the notes that say why every optional flag
/// rode or stood down. Pure function: the help page, the shard scan and the measured VRAM room come
/// in as arguments, so the whole offload policy is testable without a binary, a card or a model.
#[derive(Debug, Clone)]
pub struct LlamaPlan {
    pub args: Vec<String>,
    pub notes: Vec<String>,
    /// The prompt-cache ceiling this plan carries, in MiB. It is charged in the commit budget so the
    /// guard and the argv agree on the same number - a long prefix is never evicted because the cache
    /// was not priced.
    pub cache_ram_mib: u64,
}

/// The prompt-cache ceiling `--cache-ram` carries when the config names none: 8192 MiB, which is the
/// upstream default - stated explicitly so the number in the argv is a decision on the record, not a
/// value the binary picked behind the person's back.
pub const LLAMA_CACHE_RAM_DEFAULT_MIB: u64 = 8192;

/// Whether one help line names the flag as its own token - the same boundary rule `help_supports`
/// uses, applied per line: `-t` must not be "found" inside `--threads` or `-to`.
fn line_names_flag(line: &str, flag: &str) -> bool {
    let bytes = line.as_bytes();
    let needle = flag.as_bytes();
    if needle.is_empty() || needle.len() > bytes.len() {
        return false;
    }
    for at in 0..bytes.len() - needle.len() + 1 {
        if &bytes[at..at + needle.len()] != needle {
            continue;
        }
        let before_ok = at == 0 || !(bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == b'-');
        let after = at + needle.len();
        let after_ok = after >= bytes.len() || !(bytes[after].is_ascii_alphanumeric() || bytes[after] == b'-');
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// The value contracts a flag's own help line declares, read from the page and never guessed. Two
/// shapes exist in the real llama.cpp pages: a numeric range ("from 0 to 1") and a closed word list
/// ("[on|off|auto]" or "('on', 'off', or 'auto')"). A flag the page declares no shape for carries any
/// value - the gate never invents a contract the binary did not print.
fn value_shape_of(help: &str, flag: &str) -> (Option<(f64, f64)>, Option<Vec<String>>) {
    // The flag's own line plus its continuation lines, in the real page's shape: option lines sit at
    // column 0 and start with a dash, continuations are indented, and the section banners
    // ("----- ... -----") also sit at column 0. A new entry starts at a column-0 dash line, a
    // column-0 banner closes the block, and indented lines - blank ones included - continue the
    // entry above. The old rule read "indented dash" as an entry start, which never fires on this
    // page: blocks bled across their neighbours and swallowed foreign contracts - the bleed that
    // made `-t` and `-c` stand down against the real page although it declares no shape for them.
    let mut header = String::new();
    let mut rest = String::new();
    let mut in_block = false;
    for line in help.lines() {
        let trimmed = line.trim_start();
        let at_column_zero = line.len() == trimmed.len();
        let banner = at_column_zero && trimmed.starts_with("---");
        let starts_entry = at_column_zero && trimmed.starts_with('-') && !banner;
        if !in_block {
            if line_names_flag(line, flag) {
                in_block = true;
                header.push_str(line);
                header.push('\n');
            }
        } else if starts_entry || banner {
            break;
        } else {
            rest.push_str(line);
            rest.push('\n');
        }
    }
    if header.is_empty() {
        return (None, None);
    }
    // The flag's own line declares its contract first: a bracketed list or a numeric range printed
    // on the header line is the flag's. Only when the header states no shape do the continuation
    // lines speak - that is where "from 0 to 1" lives for a flag whose header carries only a value
    // placeholder like F or N.
    let (mut range, mut words) = shapes_in(&header);
    if range.is_none() && words.is_none() {
        let (rest_range, rest_words) = shapes_in(&rest);
        range = rest_range;
        words = rest_words;
    }
    (range, words)
}

/// The two shapes a span of help text can declare: a numeric range ("from {lo} to {hi}", both ends
/// required to be numbers) and a closed word list ("[a|b|c]" or "('a', 'b', or 'c')"). Moved
/// verbatim from the block scan, prose guard intact: the moe-cache line reads "computes from the
/// host", and only a "from" whose two sides are real numbers is a contract - prose never is.
fn shapes_in(text: &str) -> (Option<(f64, f64)>, Option<Vec<String>>) {
    // The numeric range: "from {lo} to {hi}", both ends required to be numbers. The scan skips any
    // "from" that is prose (the moe-cache line reads "computes from the host") and takes the first
    // "from" whose two sides are real numbers, so "from 0 to 1" is the contract and prose never is.
    let mut range = None;
    let mut cursor = 0;
    while let Some(at) = text[cursor..].find("from ") {
        let abs = cursor + at;
        let rest = &text[abs + 5..];
        let mut parts = rest.split(" to ");
        let lo_head: String = parts.next().unwrap_or("").trim().chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
        if let Some(hi_raw) = parts.next() {
            let hi_head: String = hi_raw.trim().chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
            if let (Ok(lo_n), Ok(hi_n)) = (lo_head.parse::<f64>(), hi_head.parse::<f64>()) {
                range = Some((lo_n, hi_n));
                break;
            }
        }
        cursor = abs + 5;
    }
    // The closed word list, in either spelling the pages carry: `[a|b|c]` and `('a', 'b', or 'c')`.
    let mut words: Option<Vec<String>> = None;
    if let Some(open) = text.find('[') {
        if let Some(close) = text[open..].find(']') {
            let inner = &text[open + 1..open + close];
            if inner.contains('|') && inner.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == '|') {
                let list: Vec<String> = inner.split('|').map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect();
                if list.len() > 1 {
                    words = Some(list);
                }
            }
        }
    }
    if words.is_none() {
        if let Some(open) = text.find("('") {
            if let Some(close) = text[open..].find("')") {
                let inner = &text[open..open + close + 2];
                let mut list = Vec::new();
                let mut rest = inner;
                while let Some(q1) = rest.find('\'') {
                    rest = &rest[q1 + 1..];
                    match rest.find('\'') {
                        Some(q2) => {
                            let word = &rest[..q2];
                            if !word.is_empty() {
                                list.push(word.to_string());
                            }
                            rest = &rest[q2 + 1..];
                        }
                        None => break,
                    }
                }
                if list.len() > 1 {
                    words = Some(list);
                }
            }
        }
    }
    (range, words)
}

/// Whether a value is legal for the flag according to the shapes the binary's own page declares. A
/// page that names no shape accepts the value; a page that declares a range or a word list refuses any
/// value outside it, so a poisoned argument never reaches the spawn.
pub fn value_shape_ok(help: &str, flag: &str, value: &str) -> bool {
    let (range, words) = value_shape_of(help, flag);
    if let Some((lo, hi)) = range {
        match value.parse::<f64>() {
            Ok(n) if n >= lo && n <= hi => {}
            _ => return false,
        }
    }
    if let Some(list) = words {
        if !list.iter().any(|w| w == value) {
            return false;
        }
    }
    true
}

/// The disk cache belongs to slot_cache.rs, never to llama-server argv. Both the bare and equals
/// spellings are recognized at every planner emission point.
pub fn is_cache_disk_flag(flag: &str) -> bool {
    flag
        .split(|ch: char| ch == '=' || ch.is_ascii_whitespace())
        .next()
        .unwrap_or(flag)
        .replace('_', "-")
        .eq_ignore_ascii_case("--cache-disk")
}

/// Remove a hand-edited or previously assembled disk-cache switch and its separate value. This is
/// a final wall beside the per-flag gate, so no planner path can reintroduce it later.
pub fn strip_cache_disk_args(args: &mut Vec<String>) -> bool {
    let mut kept = Vec::with_capacity(args.len());
    let mut removed = false;
    let mut index = 0;
    while index < args.len() {
        if is_cache_disk_flag(&args[index]) {
            removed = true;
            let inline_value = args[index].contains('=')
                || args[index].chars().any(|ch| ch.is_ascii_whitespace());
            index += 1;
            // Only a bare flag owns the following separate value. An equals form (or an already
            // combined token) must never consume an unrelated positional argument.
            if !inline_value && index < args.len() && !args[index].starts_with('-') {
                index += 1;
            }
            continue;
        }
        kept.push(args[index].clone());
        index += 1;
    }
    *args = kept;
    removed
}

/// Push one capability-gated switch: the flag rides only when the binary's own help page names it,
/// and a stand-down note says why. A free function rather than a closure so the argv vector stays
/// borrowable by the offload block below.
pub fn push_gated(args: &mut Vec<String>, notes: &mut Vec<String>, help: &str, flag: &str, value: Option<String>) {
    if is_cache_disk_flag(flag) {
        notes.push(format!("{flag}: disk cache is owned by slot_cache and is refused"));
        return;
    }
    if moe_plan::help_supports(help.to_string(), flag.to_string()) {
        // The value rides only when the page's own declared shape accepts it. A bare switch swallows
        // whatever flag follows it as its value, so a shape mismatch is a stand-down, never a guess:
        // this is the wall that stops `--moe-cache-cpu-share 50` (the page says "from 0 to 1") from
        // ever reaching a binary that would answer "invalid value" and die before a weight was read.
        if let Some(v) = &value {
            if !value_shape_ok(help, flag, v) {
                notes.push(format!("{flag}: this binary's page declares a value shape {v} does not match, so the switch is not passed"));
                return;
            }
        }
        args.push(flag.to_string());
        if let Some(v) = value {
            args.push(v);
        }
    } else {
        notes.push(format!("{flag}: this binary's help page never named it, so it is not passed"));
    }
}

/// Custom arguments share the engine's denylist before the capability/help gate. Planner-owned
/// flags continue through `push_gated` because they are emitted by the host, not by the user.
pub fn push_custom_gated(args: &mut Vec<String>, notes: &mut Vec<String>, help: &str, flag: &str, value: Option<String>) {
    if super::custom_flag_forbidden(flag) {
        notes.push(format!("{flag}: Legacy-only, auth, TLS or network-exposure vocabulary is refused for custom arguments"));
        return;
    }
    push_gated(args, notes, help, flag, value);
}

/// The person's own launch numbers, read from the run config's clean-shape keys. Every field is
/// None when the config names nothing and the planner keeps its auto-tuned decision; a set field
/// rides in place of the auto value, still gated on the binary's own help page. The config door
/// validated each number's range at the write, and push_gated validates its shape at the launch,
/// so a hand-edited config cannot smuggle a dead launch through either.
#[derive(Debug, Clone, Default)]
pub struct LaunchOverrides {
    pub threads: Option<u64>,
    pub flash_attn: Option<String>,
    pub batch_size: Option<u64>,
    pub ubatch_size: Option<u64>,
    /// Stage 9.9: the batch-thread count (`-tb`). None keeps the server's own default; a set
    /// figure rides ahead of it, still gated on the binary's help page.
    pub threads_batch: Option<u64>,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub moe_cache_mib: Option<u64>,
    pub moe_cache_cpu_share: Option<f64>,
    pub n_gpu_layers: Option<i64>,
    pub n_cpu_moe: Option<u64>,
    pub fit: Option<bool>,
    /// The run config's own load mode (auto, none, mmap, mlock, mmap+mlock, dio): the retired
    /// `--no-mmap` pin's modern successor, riding through the same help-page gate.
    pub load_mode: Option<String>,
    /// The run config's own lazy word (auto, on, off).
    pub lazy_mode: Option<String>,
    /// The speculative mode: off (default), mtp, ngram-mod, or the verified mtp+ngram-mod pair.
    pub spec_mode: Option<String>,
    /// The draft width the MTP or ngram draft may ask for, inside the release's 1..=6 band.
    pub spec_draft_n_max: Option<u64>,
    /// The optional draft floor: the probability under which a draft is truncated.
    pub spec_draft_p_min: Option<f64>,
    /// Computer-use work profile: save_work keeps the desktop reserve, full_performance releases it.
    pub computer_use: Option<String>,
    /// Optional resident KV window, emitted only when the binary advertises the switch.
    pub kv_resident: Option<u64>,
    /// Engine build number from cached capabilities, used to scope build-specific warnings (e.g. #30860).
    pub build_number: Option<u64>,
    /// Internal measured facts for deterministic planning tests. They are not run-config keys and
    /// default to a live probe, preserving the existing public builder signature.
    pub gpu_present: Option<bool>,
    pub vram_total_mib: Option<u64>,
}

/// The first spelling the binary's own page names, so the short form rides when it exists and the
/// long form stands in when it does not.
fn first_named(help: &str, candidates: &[&str]) -> Option<String> {
    candidates
        .iter()
        .find(|flag| moe_plan::help_supports(help.to_string(), (*flag).to_string()))
        .map(|flag| flag.to_string())
}

/// Stage 9.9: the safe hybrid-MoE prefill scheduling. The logical batch rides at 2048 and the
/// physical batch at 1024 - the ceiling that keeps the VRAM compute buffers from spiking on a
/// 16 GB class card - whenever the run config names nothing of its own. A config figure still
/// wins, and a config ubatch above the ceiling is clamped to it, never passed raw.
pub const SAFE_BATCH: u64 = 4096;
pub const SAFE_UBATCH: u64 = 2048;
/// With draft-mtp armed, -ub 4096 inflates compute buffers by ~1.5-1.6 GiB on 8K/32K contexts,
/// starving the MoE expert cache; keep the auto physical batch at 2048 when MTP is active.
pub const SAFE_UBATCH_WITH_MTP: u64 = 2048;
pub const UBATCH_CEILING: u64 = 4096;

/// The ubatch the launch may carry: never above the ceiling, whatever the config asked for.
pub fn clamp_ubatch(v: u64) -> u64 {
    v.min(UBATCH_CEILING)
}

/// Stage 9.9: the batch-thread count for one machine. Prompt processing is throughput-bound, so
/// it may use the whole logical width of the CPU - the decode count (`-t`) stays conservative and
/// bound away from core 0, but the batch count rides every hardware thread the host reports. A
/// host that reports nothing keeps one thread; a count above 64 is capped so a misread topology
/// cannot spawn a thread army.
pub fn batch_threads_for(logical_threads: u64) -> u64 {
    logical_threads.max(1).min(64)
}

pub const HOST_REASONING_FORMAT: &str = "deepseek";

/// Build the direct-launch argv with the auto-tuned decisions and no user overrides. The overrides
/// door is the full builder; this convenience is the shape every pre-9.7b test already knows, so it
/// exists for the test builds and the release profile drops it with the rest of the test-only door.
#[cfg(test)]
pub fn llama_server_argv(
    model: &Path,
    port: u16,
    help: &str,
    scan: Option<&ModelScan>,
    vram_room_mib: u64,
    context_tokens: u64,
    threads: u64,
    kv_type: Option<&str>,
    cache_ram_mib: Option<u64>,
    reasoning_budget: u64,
    free_ram_bytes: u64,
    total_ram_gib: f64,
    commit_free_gib: f64,
    mmproj_bytes: u64,
) -> LlamaPlan {
    llama_server_argv_with_overrides(
        &LaunchOverrides::default(),
        model,
        port,
        help,
        scan,
        vram_room_mib,
        context_tokens,
        threads,
        kv_type,
        cache_ram_mib,
        reasoning_budget,
        free_ram_bytes,
        total_ram_gib,
        commit_free_gib,
        mmproj_bytes,
    )
}

/// Build the direct-launch argv. Every optional switch is gated on the binary's own help page -
/// `help_supports` reads whole tokens, so `-t` cannot be "found" inside `--threads` - and the
/// offload block follows the measured evidence, never a guess:
/// * `-ot "^per_layer_token_embd\.weight$=CPU"` and `--lazy-mode on` ride ONLY when a PLE tensor was
///   actually parsed from the shard set AND the total footprint exceeds the live VRAM budget;
/// * `-ot "\.ffn_.*_exps\.=CPU"` rides under the same footprint test whenever routed-expert tensors
///   were parsed - that is how a standard MoE without PLE (Qwen3-Coder-Next and its family) puts its
///   experts in RAM instead of meeting the card at OOM;
/// * one `--fit off`/`-fit off` (and `--load-mode mmap`/`-lm mmap` when named) rides beside an
///   emitted `-ot`, so the host planner and the server never request conflicting splits;
/// * `--ctx-checkpoints 2` rides only for a hybrid layout (`full_attention_interval` above 1) and
///   only when the page names the switch.
///
/// Stage 9.7b: `overrides` carries the run config's own numbers. A set field rides in place of the
/// auto value - the thread count ahead of the measured one, the batch numbers where the auto plan
/// keeps the server's defaults, the K and V cache types ahead of the folded word, the flash-attn
/// word ahead of the auto arm, the MoE cache numbers ahead of the scan-gated auto values, and the
/// layer count, MoE CPU count and fit switch ahead of the offload block's auto decisions. Every one
/// still rides through push_gated, so the binary's own page remains the final word.
#[allow(clippy::too_many_arguments)]
pub fn llama_server_argv_with_overrides(
    overrides: &LaunchOverrides,
    model: &Path,
    port: u16,
    help: &str,
    scan: Option<&ModelScan>,
    vram_room_mib: u64,
    context_tokens: u64,
    threads: u64,
    kv_type: Option<&str>,
    cache_ram_mib: Option<u64>,
    reasoning_budget: u64,
    free_ram_bytes: u64,
    total_ram_gib: f64,
    commit_free_gib: f64,
    mmproj_bytes: u64,
) -> LlamaPlan {
    let mut args: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    // The computer-use profile is a real budget input, not a dry-run label. Save Work keeps the
    // desktop's 20% card reserve; Full Performance uses the measured room. If the binary advertises
    // the corresponding switch, carry it too, but never invent it for an older build.
    let raw_vram_room_mib = vram_room_mib;
    let vram_room_mib = match overrides.computer_use.as_deref() {
        Some("save_work") => (vram_room_mib as f64 * budget::WORK_CAP_RATIO) as u64,
        _ => vram_room_mib,
    };
    if let Some(mode) = overrides.computer_use.as_deref().filter(|mode| matches!(*mode, "save_work" | "full_performance")) {
        push_gated(&mut args, &mut notes, help, "--computer-use", Some(mode.to_string()));
        notes.push(format!("computer-use mode: {mode}; the offload budget uses the same profile"));
    }
    // The contract every llama.cpp build shares. `-m`, `--host` and `--port` are still gated: a page
    // that does not print them is not a llama.cpp usage page, and silence beats a dead launch.
    push_gated(&mut args, &mut notes, help, "-m", Some(model.display().to_string()));
    push_gated(&mut args, &mut notes, help, "--host", Some("127.0.0.1".to_string()));
    push_gated(&mut args, &mut notes, help, "--port", Some(port.to_string()));
    // One slot: this release fronts the server with its own session layer, and a single slot keeps
    // the KV window priced once instead of once per parallel session.
    push_gated(&mut args, &mut notes, help, "-np", Some("1".to_string()));
    // Stage 9.7b: the run config's own thread count rides ahead of the measured one.
    let threads = overrides.threads.unwrap_or(threads);
    push_gated(&mut args, &mut notes, help, "-t", Some(threads.max(1).to_string()));
    /* Wave 4: the context window rides on the 256-token ladder the engine itself prices on. A
       requested window that is not a multiple snaps DOWN to the nearest one (never up: the ask
       is a ceiling, and rounding up would promise KV the budget did not price), with 256 as the
       floor so a tiny ask still launches. */
    let context_tokens = (context_tokens / 256).max(1) * 256;
    push_gated(&mut args, &mut notes, help, "-c", Some(context_tokens.to_string()));
    if let Some(tokens) = overrides.kv_resident {
        push_gated(&mut args, &mut notes, help, "--kv-resident", Some(tokens.min(context_tokens).to_string()));
    }
    // Stage 9.9: the safe prefill scheduling. The run config's own batch numbers ride when it
    // names them; when it is silent the safe defaults carry the launch - `-b 2048` and
    // `-ub 1024`, the ubatch clamped to the ceiling so a config figure above it can never spike
    // the VRAM compute buffers. The short spelling rides when the page carries it.
    // Pass 8C: compute speculative flags early so auto ubatch stays at 2048 when draft-mtp is
    // armed and so draft-mtp keeps its VRAM headroom reservation below.
    let (auto_spec, auto_spec_note) = if overrides.spec_mode.is_none() {
        spec::auto_spec_mode(help, scan, overrides.build_number, &args)
    } else {
        (None, None)
    };
    let effective_spec_mode = overrides.spec_mode.as_deref().or(auto_spec);
    if let Some(note) = auto_spec_note {
        notes.push(note);
    }
    let (spec_args, spec_notes) = spec::spec_flags(
        help,
        effective_spec_mode,
        overrides.spec_draft_n_max,
        overrides.spec_draft_p_min,
        scan,
        &args,
    );
    let spec_arms_mtp = spec_args.windows(2).any(|w| w[0] == "--spec-type" && w[1].contains("draft-mtp"));
    let batch = overrides.batch_size.unwrap_or(SAFE_BATCH);
    let auto_ubatch = if spec_arms_mtp { SAFE_UBATCH_WITH_MTP } else { SAFE_UBATCH };
    let ubatch = clamp_ubatch(overrides.ubatch_size.unwrap_or(auto_ubatch));
    if overrides.ubatch_size.is_none() && spec_arms_mtp {
        notes.push(format!(
            "-ub {ubatch} auto-selected for draft-mtp: avoiding the ~1.5-1.6 GiB compute buffer spike measured with -ub {UBATCH_CEILING}"
        ));
    } else if spec_arms_mtp && ubatch > SAFE_UBATCH_WITH_MTP {
        notes.push(format!(
            "-ub {ubatch} with draft-mtp rides explicitly: expect ~1.5-1.6 GiB higher compute buffer VRAM vs -ub {SAFE_UBATCH_WITH_MTP}"
        ));
    }
    match first_named(help, &["-b", "--batch-size"]) {
        Some(flag) => push_gated(&mut args, &mut notes, help, &flag, Some(batch.to_string())),
        None => notes.push(String::from("-b: this binary's help page never named it, so the batch size is not passed")),
    }
    match first_named(help, &["-ub", "--ubatch-size"]) {
        Some(flag) => push_gated(&mut args, &mut notes, help, &flag, Some(ubatch.to_string())),
        None => notes.push(String::from("-ub: this binary's help page never named it, so the ubatch size is not passed")),
    }
    // Stage 9.9: the batch-thread count. The host fills this from the machine's own logical width
    // (see `batch_threads_for`); a binary whose page never names `-tb` simply does not carry it.
    if let Some(v) = overrides.threads_batch {
        match first_named(help, &["-tb", "--threads-batch"]) {
            Some(flag) => push_gated(&mut args, &mut notes, help, &flag, Some(v.to_string())),
            None => notes.push(String::from("-tb: this binary's help page never named it, so the batch thread count is not passed")),
        }
    }
    // The family flags, each gated on the binary's own help page so a build that does not name a flag
    // is never passed one it would reject. The scan decides what the model needs; nothing here is
    // guessed from a model name.
    let mut has_vision = false;
    if let Some(scan) = scan {
        let loop_model = gguf::is_loop_model(
            &scan.arch,
            scan.num_loops,
            scan.loop_count,
            scan.loop_start,
            scan.loop_end,
            &scan.recurrent_kv_cache_mode,
        );
        let family = gguf::detect_family(&scan.arch, scan.has_experts, scan.has_ple, loop_model);
        let (thinking_kind, _levels) = gguf::thinking_from_template(&scan.chat_template);
        has_vision = family == "Vision";
        for (flag, value) in budget::family_flags(&scan.arch, &thinking_kind, reasoning_budget) {
            push_gated(&mut args, &mut notes, help, &flag, value);
        }
    }
    // The KV cache types, only in the spelling this binary lists on its own page. Stage 9.7b: the
    // run config's own K and V types ride ahead of the folded --kv word, which decides both sides
    // when the config is silent on them.
    // Wave 3: the V-cache law. A quantized V cache needs Flash Attention - a server asked for
    // `--flash-attn off` beside a quantized `-ctv` dies at model load. When the config's own
    // flash-attn word is off, the V side folds to f16 no matter what the K side or the folded
    // --kv word asked for, and the fold is written into the notes so the person sees why.
    let fa_off = overrides.flash_attn.as_deref() == Some("off");
    let listed = kind::kv_types_of(help);
    let kv_allowed = |held: &str| listed.is_empty() || listed.iter().any(|listed_kind| listed_kind == held);
    let k_kind = overrides.cache_type_k.as_deref().or(kv_type);
    if fa_off {
        let asked = overrides.cache_type_v.as_deref().or(kv_type);
        if let Some(kind) = asked {
            if kind != "f16" {
                notes.push(format!(
                    "flash-attn off folds the V cache to f16: the {kind} the config asked for needs Flash Attention, and this launch runs without it"
                ));
            }
        }
    }
    let v_kind = if fa_off { Some("f16") } else { overrides.cache_type_v.as_deref().or(kv_type) };
    if let Some(k) = k_kind {
        if kv_allowed(k) {
            push_gated(&mut args, &mut notes, help, "-ctk", Some(k.to_string()));
        } else {
            notes.push(format!("kv type {k}: this binary's page lists {} instead", listed.join(", ")));
        }
    }
    if let Some(v) = v_kind {
        if kv_allowed(v) {
            push_gated(&mut args, &mut notes, help, "-ctv", Some(v.to_string()));
        } else {
            notes.push(format!("kv type {v}: this binary's page lists {} instead", listed.join(", ")));
        }
    }
    // Flash attention: the page decides the spelling and whether a value rides; the run config's own
    // word, when it names one, rides ahead of the auto arm.
    let (fa_args, fa_note) = fa::fa_plan(help, &[], overrides.flash_attn.as_deref());
    // The flash-attention switch armed as `on`: either the explicit value or the bare switch,
    // which the engine reads as on. `auto` and `off` are not the B1 #33871 warning's shape. Read
    // before the argv loop below moves the vector.
    let fa_armed_on = fa_args.iter().position(|a| a == "--flash-attn" || a == "-fa").map(|at| {
        match fa_args.get(at + 1) {
            Some(v) => v == "on",
            None => true,
        }
    }).unwrap_or(false);
    for flag in fa_args {
        args.push(flag);
    }
    notes.push(fa_note);
    push_gated(&mut args, &mut notes, help, "--jinja", None);
    // Block 2: the reasoning extraction shape. The binary's page names `--reasoning-format` with a
    // closed list (none | deepseek | deepseek-legacy, default auto). The `deepseek` shape is the one
    // the UI parses: it lifts every thought into `reasoning_content` and keeps `content` as the
    // answer, so the Thinking fold and the answer never bleed into each other. It rides only when
    // the page names the switch; a build without it keeps the page's own auto behaviour.
    if moe_plan::help_supports(help.to_string(), "--reasoning-format".to_string()) {
        args.push(String::from("--reasoning-format"));
        args.push(String::from(HOST_REASONING_FORMAT));
    }
    // The offload block, from the parsed shard set and the live card budget - never from a model name.
    let footprint_bytes = scan.map(|s| s.total_bytes).unwrap_or(0);
    // Spec flags were computed above (before -ub) and are appended after offload below.
    let mtp_headroom_mib: u64 = if spec_arms_mtp && vram_room_mib > 300 { 300 } else { 0 };
    let effective_vram_room_mib = vram_room_mib.saturating_sub(mtp_headroom_mib);
    let gpu_present = overrides
        .gpu_present
        .unwrap_or_else(crate::hardware::gpu_present);
    let vram_total_mib = overrides
        .vram_total_mib
        .unwrap_or_else(crate::hardware::gpu_vram_mib);
    let over_vram = gpu_present && footprint_bytes / (1024 * 1024) > effective_vram_room_mib;
    if mtp_headroom_mib > 0 {
        notes.push(format!("draft-mtp VRAM headroom: reserved {mtp_headroom_mib} MiB (effective room {effective_vram_room_mib} MiB)"));
    }
    let cache_ram_mib = cache_ram_mib.unwrap_or_else(|| {
        budget::cache_ram_for_ram(total_ram_gib, commit_free_gib, footprint_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    });
    push_gated(&mut args, &mut notes, help, "--cache-ram", Some(cache_ram_mib.to_string()));
    mmproj::no_mmproj_offload(&mut args, &mut notes, help, has_vision, mmproj_bytes, effective_vram_room_mib, footprint_bytes);
    let mmproj_in_vram_mib = if has_vision && mmproj_bytes > 0 && !args.iter().any(|a| a == "--no-mmproj-offload") {
        mmproj_bytes.div_ceil(1024 * 1024)
    } else {
        0
    };
    let moe_cache_room_mib = estimate_moe_cache_headroom_mib(
        model,
        scan,
        raw_vram_room_mib
            .saturating_sub(mtp_headroom_mib)
            .saturating_sub(mmproj_in_vram_mib),
        context_tokens,
        ubatch,
        k_kind,
        v_kind,
        spec_arms_mtp,
    );
    let expert_vram_coverage = scan
        .filter(|s| s.has_experts && s.expert_bytes > 0)
        .map(|s| {
            let expert_mib = s.expert_bytes.div_ceil(1024 * 1024).max(1);
            (moe_cache_room_mib as f64 / expert_mib as f64).clamp(0.0, 1.0)
        });
    moe_cache::expert_cache_flags(
        &mut args,
        &mut notes,
        help,
        scan,
        over_vram,
        moe_cache_room_mib,
        vram_total_mib,
        spec_arms_mtp,
        expert_vram_coverage,
        overrides,
    );
    offload::offload_block(&mut args, &mut notes, help, scan, over_vram, effective_vram_room_mib, gpu_present, footprint_bytes, free_ram_bytes, overrides);
    // CPU-offloaded MoE decode is sensitive to OS thread scheduling latency on Windows; raise
    // worker priority (--prio 2) and spin-poll (--poll 0) when the binary exposes them.
    if scan.is_some_and(|s| s.has_experts && over_vram) {
        push_gated(&mut args, &mut notes, help, "--prio", Some(String::from("2")));
        push_gated(&mut args, &mut notes, help, "--poll", Some(String::from("0")));
    }
    args.extend(spec_args);
    notes.extend(spec_notes);
    if let Some(scan) = scan {
        let arch_is_qwen4exp = scan.arch.to_ascii_lowercase().contains("qwen4exp");
        if arch_is_qwen4exp && spec_arms_mtp {
            let affected_30860 = match overrides.build_number {
                Some(b) => b < 13727,
                None => true,
            };
            if affected_30860 {
                notes.push(match overrides.build_number {
                    Some(b) => format!(
                        "upstream #30860: engine build {b} predates the verified b13727 baseline (bundled build 13024 / 2ed8d0971 is inside the affected window) where qwen4exp + --spec-type draft-mtp can abort at model load (GGML_ASSERT(buffer) in llm_graph_input_kpool::set_input); the pair rides anyway - if this launch dies at startup, update the engine channel or set spec_mode off"
                    ),
                    None => String::from(
                        "upstream #30860: the bundled engine build 13024 (2ed8d0971) is inside the affected window where qwen4exp + --spec-type draft-mtp can abort at model load (GGML_ASSERT(buffer) in llm_graph_input_kpool::set_input); the pair rides anyway - if this launch dies at startup, update the engine channel or set spec_mode off",
                    ),
                });
            }
        }
        if arch_is_qwen4exp && fa_armed_on && mmproj_bytes > 0 {
            notes.push(String::from(
                "upstream #33871: a long prefill on some MoE packs crashes with Flash Attention left on; this launch carries qwen4exp + --mmproj + --flash-attn on, the issue's repro shape - if a long prompt crashes the server, set flash_attn off in RUN SETTINGS",
            ));
        }
    }
    // Final argv wall: even a hand-edited planner input cannot enable llama-server's own disk
    // cache. UnStrata's slot_cache.rs remains the only disk-cache owner.
    if strip_cache_disk_args(&mut args) {
        notes.push(String::from("--cache-disk was stripped: slot_cache.rs owns disk caching"));
    }
    // Stage 2C-3: the `strip_legacy_only` wall is gone. The config door refuses the retired
    // stack's flags at the write (`LOCKED_FLAGS`), and this builder writes every flag itself from
    // the help page, so no legacy-only word can reach a llama-server argv.
    LlamaPlan { args, notes, cache_ram_mib }
}

/// Estimate VRAM left for the GPU MoE expert cache after non-offloaded dense weights, live KV
/// cache (including DeltaNet recurrent state and qwen4exp QSA indexer overhead) and the ubatch
/// compute buffer. Falls back to `base_vram_room_mib` when neither expert_bytes nor GGUF KV shape
/// is available (e.g., synthetic unit tests without a GGUF file on disk).
#[allow(clippy::too_many_arguments)]
fn estimate_moe_cache_headroom_mib(
    model: &Path,
    scan: Option<&ModelScan>,
    base_vram_room_mib: u64,
    context: u64,
    ubatch: u64,
    k_kind: Option<&str>,
    v_kind: Option<&str>,
    spec_arms_mtp: bool,
) -> u64 {
    let Some(s) = scan else {
        return base_vram_room_mib;
    };
    let dense_mib = if s.has_experts && s.expert_bytes > 0 {
        let offloaded = s.expert_bytes.saturating_add(if s.has_ple { s.ple_bytes } else { 0 });
        s.total_bytes.saturating_sub(offloaded) / (1024 * 1024)
    } else {
        0
    };
    let kv_mib = if let Some(shape) = crate::engine::gguf_meta(model) {
        let total_kv_layers = shape.kv_layers();
        let live_kv_layers = if !spec_arms_mtp && s.nextn_predict_layers > 0 && total_kv_layers > s.nextn_predict_layers {
            total_kv_layers - s.nextn_predict_layers
        } else {
            total_kv_layers
        };
        let k_str = k_kind.unwrap_or("f16");
        let v_str = v_kind.unwrap_or("f16");
        let base_per_tok = if k_str.eq_ignore_ascii_case(v_str) {
            shape.bytes_per_token_layer(k_str) * live_kv_layers as f64
        } else {
            0.5 * (shape.bytes_per_token_layer(k_str) + shape.bytes_per_token_layer(v_str)) * live_kv_layers as f64
        };
        let qsa_indexer_per_tok = if s.arch.to_ascii_lowercase().contains("qwen4exp") { 1216.0 } else { 0.0 };
        let deltanet_mib: u64 = if s.full_attention_interval > 1 { 68 } else { 0 };
        let cache_mib = (((base_per_tok + qsa_indexer_per_tok) * context as f64) / (1024.0 * 1024.0)).ceil() as u64;
        cache_mib.saturating_add(deltanet_mib)
    } else {
        0
    };
    if dense_mib == 0 && kv_mib == 0 {
        return base_vram_room_mib;
    }
    let compute_mib = ((410.0 + (context as f64 / 1024.0) * 3.0) * (ubatch as f64 / 2048.0)).round().max(512.0) as u64;
    base_vram_room_mib.saturating_sub(dense_mib.saturating_add(kv_mib).saturating_add(compute_mib))
}

#[cfg(test)]
mod fixture_tests {
    use super::{batch_threads_for, clamp_ubatch, llama_server_argv, llama_server_argv_with_overrides, value_shape_ok, LaunchOverrides};
    use crate::engine::moe_plan;
    use std::path::Path;

    /// The golden fixture: the real engine binary's own help page, captured from
    /// Release\engine\upstream-cuda\llama-server.exe --help with any ANSI stripped, saved as
    /// UTF-8 without a BOM. Every contract below is read from this page, never from a synthetic
    /// copy - the page IS the contract the planner gates on.
    const FIXTURE: &str = include_str!("../../../tests/fixtures/llama_help.txt");

    /// The live binary's own page when it sits on this disk, None when it does not: the test that
    /// needs it skips cleanly, so the suite stays green on a machine without the engine package.
    fn live_help() -> Option<String> {
        let exe = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Release/engine/upstream-cuda/llama-server.exe");
        if !exe.is_file() {
            return None;
        }
        let out = std::process::Command::new(&exe).arg("--help").output().ok()?;
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// The flag tokens of one page: words that start with a dash, hold only flag characters and
    /// carry at least one letter (so a default like `-1` is never read as a flag name).
    fn flag_tokens(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        for word in text.split_whitespace() {
            let trimmed = word.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
            if trimmed.len() > 1
                && trimmed.starts_with('-')
                && trimmed.chars().any(|c| c.is_ascii_alphabetic())
                && trimmed.chars().all(|c| c == '-' || c.is_ascii_alphanumeric())
            {
                out.push(trimmed.to_string());
            }
        }
        out
    }

    /// A scan of the Qwen4 expert family: the arch the two B1 warnings name, carrying the MTP heads
    /// the draft-mtp block needs.
    fn qwen4_scan() -> crate::engine::ModelScan {
        crate::engine::ModelScan {
            arch: String::from("qwen4exp"),
            has_mtp: true,
            nextn_predict_layers: 1,
            ..Default::default()
        }
    }

    /// The B1 honesty warning for upstream #30860: the qwen4exp + draft-mtp pair rides (never a
    /// silent refusal), and the note names the pair, the bundled build and the issue. A dense family
    /// carrying the same spec mode never gets the warning.
    #[test]
    fn the_qwen4_mtp_pair_carries_the_30860_honesty_warning() {
        let scan = qwen4_scan();
        let mut overrides = LaunchOverrides::default();
        overrides.spec_mode = Some(String::from("mtp"));
        let plan = llama_server_argv_with_overrides(
            &overrides,
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            Some(&scan),
            0,
            4096,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            64.0,
            20.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("--spec-type draft-mtp"), "the pair rides anyway: {joined}");
        assert!(
            plan.notes.iter().any(|n| n.contains("#30860") && n.contains("13024") && n.contains("2ed8d0971")),
            "and the honesty warning is on the record: {:?}",
            plan.notes
        );
        // A dense family with the same spec mode carries no qwen4exp warning.
        let dense = crate::engine::ModelScan { has_mtp: true, nextn_predict_layers: 1, ..Default::default() };
        let mut plain = LaunchOverrides::default();
        plain.spec_mode = Some(String::from("mtp"));
        let plan2 = llama_server_argv_with_overrides(
            &plain,
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            Some(&dense),
            0,
            4096,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            64.0,
            20.0,
            0,
        );
        assert!(plan2.args.join(" ").contains("--spec-type draft-mtp"), "the dense pair still rides: {}", plan2.args.join(" "));
        assert!(!plan2.notes.iter().any(|n| n.contains("#30860")), "a dense family never carries the qwen4exp warning");
        // An older known build still carries the #30860 warning; b13727+ clears it.
        let mut old_build = LaunchOverrides::default();
        old_build.spec_mode = Some(String::from("mtp"));
        old_build.build_number = Some(13024);
        let plan_old = llama_server_argv_with_overrides(
            &old_build, Path::new("C:/models/dummy.gguf"), 8080, FIXTURE, Some(&scan),
            0, 4096, 8, None, None, 0, 16 * 1024 * 1024 * 1024, 64.0, 20.0, 0,
        );
        assert!(plan_old.notes.iter().any(|n| n.contains("#30860") && n.contains("13024")));
        let mut verified_build = LaunchOverrides::default();
        verified_build.spec_mode = Some(String::from("mtp"));
        verified_build.build_number = Some(13727);
        let plan_verified = llama_server_argv_with_overrides(
            &verified_build, Path::new("C:/models/dummy.gguf"), 8080, FIXTURE, Some(&scan),
            0, 4096, 8, None, None, 0, 16 * 1024 * 1024 * 1024, 64.0, 20.0, 0,
        );
        assert!(!plan_verified.notes.iter().any(|n| n.contains("#30860")), "b13727+ clears the 13024 warning: {:?}", plan_verified.notes);
    }

    /// The B1 honesty warning for upstream #33871: the qwen4exp + --mmproj + flash-attn-on shape
    /// carries the warning; the same launch without the projector or with flash attention off does
    /// not.
    #[test]
    fn the_qwen4_vision_fa_pair_carries_the_33871_honesty_warning() {
        let scan = qwen4_scan();
        let mmproj_bytes = 512 * 1024 * 1024;
        let plan = llama_server_argv_with_overrides(
            &LaunchOverrides::default(),
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            Some(&scan),
            0,
            4096,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            64.0,
            20.0,
            mmproj_bytes,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("--flash-attn on"), "the auto arm rides fa on: {joined}");
        assert!(plan.notes.iter().any(|n| n.contains("#33871")), "the warning is on the record: {:?}", plan.notes);

        // No projector beside the weights: the repro shape is incomplete, no warning.
        let plan2 = llama_server_argv_with_overrides(
            &LaunchOverrides::default(),
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            Some(&scan),
            0,
            4096,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            64.0,
            20.0,
            0,
        );
        assert!(!plan2.notes.iter().any(|n| n.contains("#33871")), "no projector, no warning");

        // Flash attention off: the crash shape needs the mode left on, no warning.
        let mut off = LaunchOverrides::default();
        off.flash_attn = Some(String::from("off"));
        let plan3 = llama_server_argv_with_overrides(
            &off,
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            Some(&scan),
            0,
            4096,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            64.0,
            20.0,
            mmproj_bytes,
        );
        assert!(plan3.args.join(" ").contains("--flash-attn off"), "the config's off rides: {}", plan3.args.join(" "));
        assert!(!plan3.notes.iter().any(|n| n.contains("#33871")), "fa off, no warning");
    }

    #[test]
    fn the_golden_fixture_names_the_vocabulary_the_plan_gates_on() {
        for flag in [
            "-m", "--host", "--port", "-np", "-t", "-c", "--flash-attn", "-fa", "--jinja",
            "--cache-ram", "--moe-cache-mib", "--moe-cache-cpu-share", "-ot", "--override-tensor",
            "-ngl", "--n-gpu-layers", "--fit", "--load-mode", "--mmproj", "--no-mmproj-offload",
            "--lazy-mode", "--ctx-checkpoints", "-ctk", "--api-key-file",
            // The Stage 9.7 control surface: the batch and ubatch sizes, the second KV type, and
            // the draft argument the page names - the page also prints that the argument has been
            // removed, so the UI must never wire it to a live control.
            "-b", "--batch-size", "-ub", "--ubatch-size", "-ctv", "--cache-type-v",
            "--draft", "--draft-n", "--draft-max",
            // The Stage 9.9 control surface: the batch-thread count and the slot cache folder.
            "-tb", "--threads-batch", "--slot-save-path",
            // The Block 2 control surface: the bounded hybrid checkpoint pair and the reasoning
            // extraction shape. The live page names all three, and the plan gates on them.
            "--checkpoint-min-step", "--reasoning-format",
        ] {
            assert!(
                moe_plan::help_supports(FIXTURE.to_string(), flag.to_string()),
                "the real help page must name {flag}: the plan gates on it, and the fixture IS the page"
            );
        }
    }

    /// E2E real-binary verification (env-gated): the planner's argv for the user's real
    /// Qwen4-35B-A3B multi-shard pack, read strictly READ-ONLY (the GGUF header walk and the shard
    /// scan - zero weight bytes), must carry the family contract and name only flags the live
    /// binary's own help page declares. The env names the pack's first shard and its projector;
    /// It is ignored by default so a missing live fixture cannot be mistaken for a passing test.
    #[ignore = "requires a live engine help page and an optional Qwen4 pack"]
    #[test]
    fn the_real_qwen4_pack_argv_validates_against_the_live_page() {
        let Some(help) = live_help() else { return; };
        let shard = std::env::var("UNSTRATA_E2E_QWEN4_SHARD").unwrap_or_default();
        let mmproj = std::env::var("UNSTRATA_E2E_QWEN4_MMPROJ").unwrap_or_default();
        if shard.is_empty() || !Path::new(&shard).is_file() {
            return; // skip: this machine carries no Qwen4 pack
        }
        let scan = crate::engine::scan_model(Path::new(&shard));
        let Some(scan) = scan else {
            panic!("the shard scan must read the Qwen4 header read-only");
        };
        assert!(
            scan.total_bytes > 30_000_000_000,
            "the scan must see the whole two-shard pack, saw {} bytes",
            scan.total_bytes
        );
        assert!(scan.has_experts, "Qwen4-35B-A3B declares routed experts");
        let mmproj_bytes = if mmproj.is_empty() { 0 } else { std::fs::metadata(&mmproj).map(|m| m.len()).unwrap_or(0) };
        let mut overrides = LaunchOverrides::default();
        overrides.moe_cache_mib = Some(2048);
        overrides.moe_cache_cpu_share = Some(0.5);
        let plan = llama_server_argv_with_overrides(
            &overrides,
            Path::new(&shard),
            8080,
            &help,
            Some(&scan),
            0, // no card room: the card is busy, everything plans toward RAM
            4096,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            64.0,
            20.0,
            mmproj_bytes,
        );
        // Every flag the plan pushed is a flag the live page names.
        for arg in &plan.args {
            if arg.starts_with('-') {
                assert!(
                    moe_plan::help_supports(help.clone(), arg.clone()),
                    "the plan pushed {arg}, but the live binary's page never names it"
                );
            }
        }
        let joined = plan.args.join(" ");
        assert!(joined.contains("-np 1"), "the single-slot contract rides: {joined}");
        assert!(joined.contains("--jinja"), "the jinja template rides: {joined}");
        assert!(joined.contains("--reasoning-format deepseek"), "the reasoning extraction rides: {joined}");
        assert!(joined.contains("--moe-cache-mib 2048"), "the config's cache size rides: {joined}");
        assert!(joined.contains("--moe-cache-cpu-share 0.5"), "the config's CPU share rides: {joined}");
        // The launch tail and the projector pairing gate on the same page.
        for tail in ["--api-key-file", "--no-mmproj-offload"] {
            assert!(moe_plan::help_supports(help.clone(), tail.to_string()), "the live page must name {tail}");
        }
        if scan.full_attention_interval > 1 {
            assert!(joined.contains("--ctx-checkpoints"), "the hybrid layout checkpoints its context: {joined}");
            assert!(joined.contains("--checkpoint-min-step"), "the hybrid checkpoint spacing rides: {joined}");
        }
        if !mmproj.is_empty() && mmproj_bytes > 0 {
            let (mm_args, _mm_notes) = super::mmproj::mmproj_argv(&help, Some(Path::new(&mmproj)));
            let mm_joined = mm_args.join(" ");
            assert!(mm_joined.contains("--mmproj"), "the projector pair rides: {mm_joined}");
            for arg in &mm_args {
                if arg.starts_with('-') {
                    assert!(moe_plan::help_supports(help.clone(), arg.clone()), "the projector pushed {arg}");
                }
            }
        }
    }

    #[test]
    fn the_value_gate_reads_the_real_pages_contracts() {
        // The moe-cache-cpu-share line declares "from 0 to 1" on its continuation - the wall that
        // stops a poisoned 50 from ever reaching the spawn.
        assert!(value_shape_ok(FIXTURE, "--moe-cache-cpu-share", "0.5"));
        assert!(value_shape_ok(FIXTURE, "--moe-cache-cpu-share", "0"));
        assert!(!value_shape_ok(FIXTURE, "--moe-cache-cpu-share", "50"), "50 sits outside the page's own 0 to 1 contract");
        assert!(!value_shape_ok(FIXTURE, "--moe-cache-cpu-share", "half"));
        // flash-attn carries the closed list [on|off|auto] on the flag's own line.
        assert!(value_shape_ok(FIXTURE, "--flash-attn", "on"));
        assert!(!value_shape_ok(FIXTURE, "--flash-attn", "maybe"));
        // fit carries [on|off].
        assert!(value_shape_ok(FIXTURE, "--fit", "off"));
        assert!(!value_shape_ok(FIXTURE, "--fit", "yes"));
    }

    #[test]
    fn the_plan_against_the_real_page_pushes_only_flags_the_page_names() {
        let plan = llama_server_argv(
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        assert!(!plan.args.is_empty(), "the plan against the real page must carry the shared contract");
        for arg in &plan.args {
            if arg.starts_with('-') {
                assert!(
                    moe_plan::help_supports(FIXTURE.to_string(), arg.clone()),
                    "the plan pushed {arg}, but the real help page never names it"
                );
            }
        }
        // The shared contract rides whenever the page names it - these are the flags every raise
        // of a real llama.cpp build carries. `-t` and `-c` are in the list because the block
        // boundary fix pinned them: the page names both and declares no shape for either, so the
        // thread count and the context window must reach the engine.
        for flag in ["-m", "--host", "--port", "-t", "-c", "--flash-attn", "--jinja", "--cache-ram"] {
            assert!(
                plan.args.iter().any(|a| a == flag),
                "the plan must carry {flag}: the real page names it"
            );
        }
    }

    #[ignore = "requires a live engine help page"]
    #[test]
    fn the_fixture_is_a_subset_of_the_live_binary_page_when_it_is_present() {
        // Ignored by default: a machine without the engine package must not report a false pass.
        let Some(live) = live_help() else {
            return;
        };
        let live_tokens = flag_tokens(&live);
        for flag in flag_tokens(FIXTURE) {
            assert!(
                live_tokens.iter().any(|t| t == &flag),
                "the fixture names {flag} but the live binary's page does not - the fixture is stale, recapture it from the binary"
            );
        }
    }

    #[test]
    fn the_run_configs_own_numbers_ride_ahead_of_the_auto_plan() {
        // Stage 9.7b: the config's threads, batch and ubatch ride instead of the measured thread
        // count and the server's batch defaults.
        let plan = llama_server_argv_with_overrides(
            &LaunchOverrides {
                threads: Some(16),
                batch_size: Some(512),
                ubatch_size: Some(256),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("-t 16"), "the config's thread count rides instead of the measured one: {joined}");
        assert!(!joined.contains("-t 8"), "the measured thread count does not ride when the config names one: {joined}");
        assert!(joined.contains("-b 512"), "the logical batch size rides: {joined}");
        assert!(joined.contains("-ub 256"), "the physical batch size rides: {joined}");
    }

    #[test]
    fn the_safe_prefill_defaults_ride_when_the_config_names_nothing() {
        // Stage 9.9: a silent config still gets the safe hybrid-MoE scheduling - `-b 2048` and
        // `-ub 1024` - and a config figure above the ceiling is clamped to it, never passed raw.
        let plan = llama_server_argv(
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("-b 4096"), "Pass 8C logical batch rides by default: {joined}");
        assert!(joined.contains("-ub 2048"), "safe physical batch 2048 rides by default without MTP: {joined}");
        // With draft-mtp armed and no explicit ubatch, auto ubatch steps down to 2048.
        let scan = qwen4_scan();
        let mtp_auto = llama_server_argv_with_overrides(
            &LaunchOverrides {
                spec_mode: Some(String::from("mtp")),
                build_number: Some(13727),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            Some(&scan),
            14000,
            8192,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        assert!(mtp_auto.args.join(" ").contains("-ub 2048"), "auto ubatch drops to 2048 under draft-mtp: {}", mtp_auto.args.join(" "));
        // An explicit ubatch 4096 rides raw now (ceiling 4096), and warns when paired with draft-mtp.
        let mtp_explicit = llama_server_argv_with_overrides(
            &LaunchOverrides {
                spec_mode: Some(String::from("mtp")),
                ubatch_size: Some(4096),
                build_number: Some(13727),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            Some(&scan),
            14000,
            8192,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        assert!(mtp_explicit.args.join(" ").contains("-ub 4096"), "explicit ubatch 4096 rides: {}", mtp_explicit.args.join(" "));
        assert!(mtp_explicit.notes.iter().any(|n| n.contains("compute buffer VRAM")));
        // A config ubatch above 4096 is clamped to 4096.
        let capped = llama_server_argv_with_overrides(
            &LaunchOverrides {
                ubatch_size: Some(8192),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let capped_joined = capped.args.join(" ");
        assert!(!capped_joined.contains("-ub 8192"), "a ubatch above the ceiling never rides raw: {capped_joined}");
        assert!(capped_joined.contains("-ub 4096"), "the ceiling clamps it: {capped_joined}");
        // The batch-thread count rides when the host fills it from the machine's logical width.
        let batched = llama_server_argv_with_overrides(
            &LaunchOverrides {
                threads_batch: Some(16),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let batched_joined = batched.args.join(" ");
        assert!(batched_joined.contains("-tb 16"), "the batch-thread count rides: {batched_joined}");
        // And the clamp itself is pure arithmetic, pinned on its own.
        assert_eq!(clamp_ubatch(8192), 4096);
        assert_eq!(clamp_ubatch(4096), 4096);
        assert_eq!(clamp_ubatch(256), 256);
        assert_eq!(batch_threads_for(0), 1, "a host that reports nothing keeps one thread");
        assert_eq!(batch_threads_for(8), 8);
        assert_eq!(batch_threads_for(4096), 64, "a misread topology never spawns a thread army");
    }

    #[test]
    fn moe_cache_disables_below_thrashing_floor() {
        const PAGE: &str = "-m PATH\n--host HOST\n--port N\n-np N\n-t N\n-c N\n-b N\n-ub N\n--jinja\n--cache-ram N\n--moe-cache-fit\n--moe-cache-mib N\n--moe-cache-cpu-share F\n  from 0 to 1\n-ot REGEX\n-ngl N\n--fit [on|off]\n--load-mode MODE\n--lazy-mode MODE\n--no-cache-idle-slots\n--ctx-checkpoints N\n--checkpoint-min-step N\n";
        let mut scan = qwen4_scan();
        scan.has_experts = true;
        scan.total_bytes = 22u64 << 30;
        scan.expert_bytes = 17u64 << 30;
        let tight = llama_server_argv(
            Path::new("C:/models/dummy.gguf"),
            8080,
            PAGE,
            Some(&scan),
            8192,
            262144,
            8,
            Some("q4_0"),
            None,
            0,
            64u64 << 30,
            64.0,
            80.0,
            0,
        );
        let tight_joined = tight.args.join(" ");
        assert!(tight_joined.contains("--moe-cache-mib 0"), "tight headroom disables MoE cache: {tight_joined}");
        assert!(!tight_joined.contains("--moe-cache-fit"), "tight headroom does not arm --moe-cache-fit: {tight_joined}");

        let roomy = llama_server_argv(
            Path::new("C:/models/dummy.gguf"),
            8080,
            PAGE,
            Some(&scan),
            13312,
            262144,
            8,
            Some("q4_0"),
            None,
            0,
            64u64 << 30,
            64.0,
            80.0,
            0,
        );
        let roomy_joined = roomy.args.join(" ");
        assert!(roomy_joined.contains("--moe-cache-fit"), "roomy headroom arms --moe-cache-fit: {roomy_joined}");
    }

    #[test]
    fn the_flash_and_kv_choices_ride_the_configs_own_words() {
        // Stage 9.7b: the config's flash-attn word and K cache type ride ahead of the auto arm and
        // the folded word; the V side falls back to the folded word when the config is silent on it.
        // The fixture page lists no cache types, so any type the page's shape allows rides.
        let plan = llama_server_argv_with_overrides(
            &LaunchOverrides {
                flash_attn: Some(String::from("off")),
                cache_type_k: Some(String::from("q8_0")),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            Some("f16"),
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("--flash-attn off"), "the config's flash-attn word rides instead of auto: {joined}");
        assert!(joined.contains("-ctk q8_0"), "the config's K type rides instead of the folded word: {joined}");
        assert!(joined.contains("-ctv f16"), "the V side falls back to the folded word: {joined}");
    }

    #[test]
    fn the_context_window_snaps_down_to_the_256_ladder() {
        // Wave 4: the ask is a ceiling, so a window that is not a multiple of 256 snaps DOWN to
        // the nearest one and never up; a tiny ask floors at 256.
        for (asked, ridden) in [(30000u64, 29952u64), (32768, 32768), (100, 256), (257, 256)] {
            let plan = llama_server_argv_with_overrides(
                &LaunchOverrides::default(),
                Path::new("C:/models/dummy.gguf"),
                8080,
                FIXTURE,
                None,
                0,
                asked,
                8,
                None,
                None,
                0,
                16 * 1024 * 1024 * 1024,
                32.0,
                20.0,
                0,
            );
            let joined = plan.args.join(" ");
            assert!(joined.contains(&format!("-c {ridden}")), "the ask {asked} rides as -c {ridden}: {joined}");
            assert!(!joined.contains("-c 30000"), "the un-snapped ask never rides");
        }
    }

    #[test]
    fn flash_attn_off_folds_the_v_cache_to_f16() {
        // Wave 3: a quantized V cache needs Flash Attention, so a launch the config turned FA off
        // for must never carry a quantized -ctv - the server would die at load. The fold applies
        // to the folded --kv word AND to an explicit config V type, and the notes say why.
        for explicit_v in [None, Some("q8_0"), Some("q4_0")] {
            let plan = llama_server_argv_with_overrides(
                &LaunchOverrides {
                    flash_attn: Some(String::from("off")),
                    cache_type_k: Some(String::from("q8_0")),
                    cache_type_v: explicit_v.map(String::from),
                    ..LaunchOverrides::default()
                },
                Path::new("C:/models/dummy.gguf"),
                8080,
                FIXTURE,
                None,
                0,
                32768,
                8,
                Some("q8_0"),
                None,
                0,
                16 * 1024 * 1024 * 1024,
                32.0,
                20.0,
                0,
            );
            let joined = plan.args.join(" ");
            assert!(joined.contains("--flash-attn off"), "the config's word still rides: {joined}");
            assert!(!joined.contains("-ctv q8_0") && !joined.contains("-ctv q4_0"), "no quantized V rides an FA-off launch: {joined}");
            assert!(joined.contains("-ctv f16"), "the V side folds to f16: {joined}");
            assert!(plan.notes.iter().any(|n| n.contains("folds the V cache to f16")), "the fold is written into the notes");
        }
        // A launch that keeps Flash Attention carries the V type it was asked for, untouched.
        let plan = llama_server_argv_with_overrides(
            &LaunchOverrides {
                flash_attn: Some(String::from("on")),
                cache_type_v: Some(String::from("q8_0")),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("-ctv q8_0"), "FA on keeps the asked V type: {joined}");
    }

    #[test]
    fn the_moe_cache_numbers_ride_without_the_scan_gate() {
        // Stage 9.7b: the config's MoE cache numbers are the person's own ask and are not gated on
        // the shard scan; the auto values still are.
        let plan = llama_server_argv_with_overrides(
            &LaunchOverrides {
                moe_cache_mib: Some(2048),
                moe_cache_cpu_share: Some(0.25),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("--moe-cache-mib 2048"), "the config's cache size rides without a scan: {joined}");
        assert!(joined.contains("--moe-cache-cpu-share 0.25"), "the config's share rides instead of the auto 0.5: {joined}");
        let auto = llama_server_argv(
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let auto_joined = auto.args.join(" ");
        assert!(!auto_joined.contains("--moe-cache-mib"), "the auto cache size stays off without a spilling scan: {auto_joined}");
        assert!(!auto_joined.contains("--moe-cache-cpu-share"), "and the auto share stays off with it: {auto_joined}");
    }

    #[test]
    fn the_offload_numbers_ride_the_configs_own_choices() {
        // Stage 9.7b: the config's layer count, MoE CPU count and fit switch ride instead of the
        // offload block's auto decisions; without them the auto plan is unchanged.
        let plan = llama_server_argv_with_overrides(
            &LaunchOverrides {
                n_gpu_layers: Some(40),
                n_cpu_moe: Some(8),
                fit: Some(false),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("-ngl 40"), "the config's layer count rides instead of 999: {joined}");
        assert!(!joined.contains("-ngl 999"), "the auto all-layers number does not ride: {joined}");
        assert!(joined.contains("--n-cpu-moe 8"), "the config's MoE CPU count rides: {joined}");
        assert!(joined.contains("--fit off"), "the config's fit choice rides: {joined}");
        let auto = llama_server_argv(
            Path::new("C:/models/dummy.gguf"),
            8080,
            FIXTURE,
            None,
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            32.0,
            20.0,
            0,
        );
        let auto_joined = auto.args.join(" ");
        assert!(!auto_joined.contains("-ngl"), "-ngl stays unset while --fit defaults on: {auto_joined}");
        assert!(!auto_joined.contains("--n-cpu-moe"), "and the MoE CPU count stays off without one: {auto_joined}");
        assert!(!auto_joined.contains("--fit"), "fit stays at the server default without an override: {auto_joined}");
    }

    fn pass5a_scan(bytes: u64, ple: bool) -> crate::engine::gguf::ModelScan {
        crate::engine::gguf::ModelScan { total_bytes: bytes, has_ple: ple, total_layers: 1, ..crate::engine::gguf::ModelScan::default() }
    }

    fn pass5a_count_fit(args: &[String]) -> usize {
        args.iter().filter(|arg| matches!(arg.as_str(), "--fit" | "-fit")).count()
    }

    #[test]
    fn pass5a_fit_is_gated_and_emitted_once_without_cache_disk() {
        let mut args = Vec::new();
        let mut notes = Vec::new();
        let model = pass5a_scan(80u64 << 30, true);
        super::offload::offload_block(
            &mut args, &mut notes, "-ot REGEX\n-ngl N\n--fit [on|off]\n-lm MODE\n--cache-disk\n",
            Some(&model), true, 1, true, model.total_bytes, 0, &LaunchOverrides::default(),
        );
        assert_eq!(pass5a_count_fit(&args), 1, "managed offload emits one fit switch");
        assert!(args.windows(2).any(|pair| matches!(pair[0].as_str(), "--fit" | "-fit") && pair[1] == "off"));
        assert!(!args.iter().any(|arg| arg == "--cache-disk"), "cache-disk never competes with slot_cache");

        let mut legacy_args = Vec::new();
        let mut legacy_notes = Vec::new();
        super::offload::offload_block(
            &mut legacy_args, &mut legacy_notes, "-ot REGEX\n-ngl N\n-lm MODE\n",
            Some(&model), true, 1, true, model.total_bytes, 0, &LaunchOverrides::default(),
        );
        assert_eq!(pass5a_count_fit(&legacy_args), 0, "an unsupported fit flag is never invented");
    }

    #[test]
    fn zero_free_room_is_distinct_from_no_gpu() {
        let model = pass5a_scan(8u64 << 30, true);
        let build = |gpu_present: bool, total_mib: u64| {
            let overrides = LaunchOverrides {
                gpu_present: Some(gpu_present),
                vram_total_mib: Some(total_mib),
                ..LaunchOverrides::default()
            };
            llama_server_argv_with_overrides(
                &overrides,
                Path::new("model.gguf"),
                31000,
                FIXTURE,
                Some(&model),
                0,
                32768,
                8,
                None,
                None,
                0,
                16u64 << 30,
                32.0,
                20.0,
                0,
            )
        };
        let no_gpu = build(false, 0);
        let present_zero_free = build(true, 16_384);
        let has_override = |plan: &super::LlamaPlan| {
            plan.args.iter().any(|arg| matches!(arg.as_str(), "-ot" | "--override-tensor"))
        };
        assert!(!has_override(&no_gpu), "no adapter stays a CPU plan");
        assert!(has_override(&present_zero_free), "a present adapter with zero room is over-VRAM");
    }

    #[test]
    fn pass7b_idle_slot_flag_is_capability_gated_and_disk_cache_is_stripped() {
        let model = pass5a_scan(8u64 << 30, false);
        let mut supported_args = Vec::new();
        let mut supported_notes = Vec::new();
        super::offload::offload_block(
            &mut supported_args,
            &mut supported_notes,
            "-ngl N\n--no-cache-idle-slots\n",
            Some(&model),
            false,
            0,
            false,
            model.total_bytes,
            16u64 << 30,
            &LaunchOverrides::default(),
        );
        assert!(supported_args.iter().any(|arg| arg == "--no-cache-idle-slots"));

        let mut legacy_args = Vec::new();
        let mut legacy_notes = Vec::new();
        super::offload::offload_block(
            &mut legacy_args,
            &mut legacy_notes,
            "-ngl N\n--cache-idle-slots\n",
            Some(&model),
            false,
            0,
            false,
            model.total_bytes,
            16u64 << 30,
            &LaunchOverrides::default(),
        );
        assert!(!legacy_args.iter().any(|arg| arg == "--no-cache-idle-slots"));

        let mut args = vec![
            String::from("--cache-disk"),
            String::from("/tmp/private-cache"),
            String::from("--cache-disk=/tmp/other"),
            String::from("--fit"),
            String::from("off"),
        ];
        assert!(super::strip_cache_disk_args(&mut args));
        assert_eq!(args, vec![String::from("--fit"), String::from("off")]);
        let mut equals_with_positional = vec![
            String::from("--cache-disk=/tmp/other"),
            String::from("model.gguf"),
            String::from("--fit"),
            String::from("off"),
        ];
        assert!(super::strip_cache_disk_args(&mut equals_with_positional));
        assert_eq!(
            equals_with_positional,
            vec![String::from("model.gguf"), String::from("--fit"), String::from("off")]
        );
        let mut gated = Vec::new();
        let mut notes = Vec::new();
        super::push_gated(
            &mut gated,
            &mut notes,
            "--cache-disk\n",
            "--cache-disk=/tmp/private",
            None,
        );
        assert!(gated.is_empty());
    }

    #[test]
    fn pass5a_short_load_mode_and_legacy_checkpoint_spelling_are_gated() {
        let model = pass5a_scan(8u64 << 30, false);
        let mut args = Vec::new();
        let mut notes = Vec::new();
        super::offload::offload_block(
            &mut args, &mut notes, "-ngl N\n-lm MODE\n--ctx-checkpoints N\n--checkpoint-every-n-tokens N\n",
            Some(&model), false, 0, false, model.total_bytes, 16u64 << 30, &LaunchOverrides::default(),
        );
        assert!(args.windows(2).any(|pair| pair[0] == "-lm" && pair[1] == "none"), "short-only load mode uses -lm");
        assert!(!args.iter().any(|arg| matches!(arg.as_str(), "--load-mode" | "--mmap" | "--mlock" | "--no-mmap")));
        assert!(!args.iter().any(|arg| arg == "--cache-disk"));

        let hybrid = crate::engine::gguf::ModelScan { full_attention_interval: 4, ..model };
        let mut hybrid_args = Vec::new();
        let mut hybrid_notes = Vec::new();
        super::offload::offload_block(
            &mut hybrid_args, &mut hybrid_notes, "-ngl N\n--ctx-checkpoints N\n--checkpoint-every-n-tokens N\n",
            Some(&hybrid), false, 0, false, hybrid.total_bytes, 16u64 << 30, &LaunchOverrides::default(),
        );
        assert!(hybrid_args.windows(2).any(|pair| pair[0] == "--checkpoint-every-n-tokens" && pair[1] == "768"));
    }

    #[test]
    fn step28_auto_mtp_arms_on_b13727_and_respects_explicit_off() {
        const PAGE: &str = "-m PATH\n--host HOST\n--port N\n-np N\n-t N\n-c N\n-b N\n-ub N\n--jinja\n--cache-ram N\n--moe-cache-fit\n--moe-cache-mib N\n--moe-cache-cpu-share F\n  from 0 to 1\n-ot REGEX\n-ngl N\n--fit [on|off]\n--load-mode MODE\n--spec-type TYPE\n--spec-draft-n-max N\n--prio N\n--poll N\n";
        let scan = crate::engine::ModelScan {
            arch: String::from("qwen4exp"),
            has_experts: true,
            has_mtp: true,
            nextn_predict_layers: 1,
            total_bytes: 22u64 << 30,
            expert_bytes: 17u64 << 30,
            ..Default::default()
        };
        let b13727 = llama_server_argv_with_overrides(
            &LaunchOverrides { build_number: Some(13727), ..LaunchOverrides::default() },
            Path::new("C:/models/qwen.gguf"), 8080, PAGE, Some(&scan), 12000, 8192,
            8, None, None, 0, 32u64 << 30, 64.0, 40.0, 0,
        );
        let j1 = b13727.args.join(" ");
        assert!(j1.contains("--spec-type draft-mtp"), "b13727+ auto-arms MTP: {j1}");
        assert!(j1.contains("-ub 2048"), "auto MTP keeps -ub 2048: {j1}");
        assert!(j1.contains("--moe-cache-cpu-share 0.70"), "auto MTP uses cpu-share 0.70: {j1}");
        assert!(j1.contains("--prio 2") && j1.contains("--poll 0"), "CPU-offloaded MoE arms prio/poll: {j1}");

        let explicit_off = llama_server_argv_with_overrides(
            &LaunchOverrides {
                build_number: Some(13727),
                spec_mode: Some(String::from("off")),
                ..LaunchOverrides::default()
            },
            Path::new("C:/models/qwen.gguf"), 8080, PAGE, Some(&scan), 12000, 8192,
            8, None, None, 0, 32u64 << 30, 64.0, 40.0, 0,
        );
        assert!(!explicit_off.args.join(" ").contains("--spec-type"), "explicit off suppresses auto MTP");

        let old_build = llama_server_argv_with_overrides(
            &LaunchOverrides { build_number: Some(13024), ..LaunchOverrides::default() },
            Path::new("C:/models/qwen.gguf"), 8080, PAGE, Some(&scan), 12000, 8192,
            8, None, None, 0, 32u64 << 30, 64.0, 40.0, 0,
        );
        assert!(!old_build.args.join(" ").contains("--spec-type"), "pre-b13727 qwen4exp stays safe");
    }

    #[test]
    fn step28_low_coverage_cpu_share_and_expert_ram_headroom() {
        const PAGE: &str = "-m PATH\n--host HOST\n--port N\n-np N\n-t N\n-c N\n-b N\n-ub N\n--jinja\n--cache-ram N\n--moe-cache-fit\n--moe-cache-mib N\n--moe-cache-cpu-share F\n  from 0 to 1\n-ot REGEX\n-ngl N\n--fit [on|off]\n--load-mode MODE\n--spec-type TYPE\n--spec-draft-n-max N\n";
        let big_moe = crate::engine::ModelScan {
            arch: String::from("qwen4exp"),
            has_experts: true,
            has_mtp: true,
            nextn_predict_layers: 1,
            total_bytes: 152u64 << 30,
            expert_bytes: 148u64 << 30,
            ..Default::default()
        };
        let no_mtp = llama_server_argv_with_overrides(
            &LaunchOverrides { spec_mode: Some(String::from("off")), ..LaunchOverrides::default() },
            Path::new("C:/models/big.gguf"), 8080, PAGE, Some(&big_moe), 12000, 8192,
            8, None, None, 0, 64u64 << 30, 128.0, 64.0, 0,
        );
        let j_no = no_mtp.args.join(" ");
        assert!(j_no.contains("--moe-cache-cpu-share 0.85"), "low expert coverage without MTP uses 0.85: {j_no}");
        assert!(j_no.contains("--load-mode mmap"), "148 GiB experts on 64 GiB free RAM stays mmap: {j_no}");

        let with_mtp = llama_server_argv_with_overrides(
            &LaunchOverrides { build_number: Some(13727), ..LaunchOverrides::default() },
            Path::new("C:/models/big.gguf"), 8080, PAGE, Some(&big_moe), 12000, 8192,
            8, None, None, 0, 64u64 << 30, 128.0, 64.0, 0,
        );
        assert!(with_mtp.args.join(" ").contains("--moe-cache-cpu-share 0.85"), "low coverage with MTP uses 0.85");
        assert_eq!(super::moe_cache::auto_moe_cache_cpu_share(true, Some(0.24)), "0.85");
        assert_eq!(super::moe_cache::auto_moe_cache_cpu_share(true, Some(0.49)), "0.70");
        assert_eq!(super::moe_cache::auto_moe_cache_cpu_share(false, None), "0.0");

        let mid_moe = crate::engine::ModelScan {
            arch: String::from("qwen4exp"),
            has_experts: true,
            total_bytes: 22u64 << 30,
            expert_bytes: 18u64 << 30,
            ..Default::default()
        };
        let fits_experts = llama_server_argv(
            Path::new("C:/models/mid.gguf"), 8080, PAGE, Some(&mid_moe), 12000, 8192,
            8, None, None, 0, 23u64 << 30, 32.0, 23.0, 0,
        );
        assert!(fits_experts.args.join(" ").contains("--load-mode none"), "18+4 <= 23 GiB free RAM uses none");
    }

    #[test]
    fn pass8c_moe_cache_fit_replaces_fixed_cap_and_defers_expert_ot() {
        const FIT_PAGE: &str = "-m PATH\n--host HOST\n--port N\n-np N\n-t N\n-c N\n-b N\n-ub N\n--jinja\n--cache-ram N\n--moe-cache-fit\n--moe-cache-mib N\n--moe-cache-cpu-share F\n  from 0 to 1\n-ot REGEX\n-ngl N\n--fit [on|off]\n--load-mode MODE\n--lazy-mode MODE\n--no-cache-idle-slots\n--ctx-checkpoints N\n--checkpoint-min-step N\n";
        let moe = crate::engine::ModelScan {
            arch: String::from("qwen4exp"),
            has_experts: true,
            total_bytes: 25u64 << 30,
            full_attention_interval: 4,
            ..Default::default()
        };
        let auto = llama_server_argv(
            Path::new("C:/models/qwen.gguf"), 8080, FIT_PAGE, Some(&moe), 14000, 8192,
            7, None, None, 0, 32u64 << 30, 64.0, 40.0, 0,
        );
        let aj = auto.args.join(" ");
        assert!(auto.args.iter().any(|a| a == "--moe-cache-fit"), "auto over-VRAM MoE uses --moe-cache-fit: {aj}");
        assert!(!auto.args.iter().any(|a| a == "--moe-cache-mib"), "no fixed cap beside --moe-cache-fit: {aj}");
        assert!(aj.contains("--moe-cache-cpu-share 0.0"), "CPU share remains 0.0: {aj}");
        assert!(aj.contains("-ot \\.ffn_.*_exps\\.=CPU"), "expert -ot stays armed beside --moe-cache-fit: {aj}");
        assert!(aj.contains("-ngl 999"), "-ngl 999 rides with --fit off: {aj}");
        assert!(aj.contains("--fit off"), "--fit off rides beside --moe-cache-fit: {aj}");
        assert!(aj.contains("--load-mode none"), "--load-mode none rides when offloaded MoE fits free RAM with headroom: {aj}");
        assert!(aj.contains("--no-cache-idle-slots"), "--no-cache-idle-slots rides: {aj}");
        assert!(auto.notes.iter().any(|n| n.contains("armed for --moe-cache-fit")));

        // An explicit moe_cache_mib override bypasses --moe-cache-fit and keeps expert -ot.
        let manual = llama_server_argv_with_overrides(
            &LaunchOverrides { moe_cache_mib: Some(4096), ..LaunchOverrides::default() },
            Path::new("C:/models/qwen.gguf"), 8080, FIT_PAGE, Some(&moe), 14000, 8192,
            7, None, None, 0, 32u64 << 30, 64.0, 40.0, 0,
        );
        let mj = manual.args.join(" ");
        assert!(mj.contains("--moe-cache-mib 4096"), "explicit cache size rides: {mj}");
        assert!(!manual.args.iter().any(|a| a == "--moe-cache-fit"), "manual size skips --moe-cache-fit: {mj}");
        assert!(mj.contains("-ot \\.ffn_.*_exps\\.=CPU"), "manual size keeps expert -ot: {mj}");

        // Over-VRAM PLE + MoE exceeding free RAM keeps both -ot pins, mmap, and lazy mode.
        let ple_moe = crate::engine::ModelScan { has_ple: true, total_bytes: 80u64 << 30, ..moe };
        let pm = llama_server_argv(
            Path::new("C:/models/ple.gguf"), 8080, FIT_PAGE, Some(&ple_moe), 14000, 8192,
            7, None, None, 0, 32u64 << 30, 64.0, 40.0, 0,
        );
        let pj = pm.args.join(" ");
        assert!(pm.args.iter().any(|a| a == "--moe-cache-fit"), "{pj}");
        assert!(pj.contains("-ot ^per_layer_token_embd\\.weight$=CPU,\\.ffn_.*_exps\\.=CPU"), "PLE and expert pins both kept: {pj}");
        assert!(pj.contains("--load-mode mmap"), "falls back to mmap when model exceeds free RAM: {pj}");
        assert!(pj.contains("--lazy-mode on"), "lazy mode kept for PLE under mmap: {pj}");

        // Over-VRAM PLE + MoE fitting free RAM with headroom picks --load-mode none and folds lazy mode off.
        let ple_moe_fits = crate::engine::ModelScan { total_bytes: 25u64 << 30, ..ple_moe };
        let pmf = llama_server_argv(
            Path::new("C:/models/ple.gguf"), 8080, FIT_PAGE, Some(&ple_moe_fits), 14000, 8192,
            7, None, None, 0, 32u64 << 30, 64.0, 40.0, 0,
        );
        let pmfj = pmf.args.join(" ");
        assert!(pmfj.contains("-ot ^per_layer_token_embd\\.weight$=CPU,\\.ffn_.*_exps\\.=CPU"), "{pmfj}");
        assert!(pmfj.contains("--load-mode none"), "{pmfj}");
        assert!(pmfj.contains("--lazy-mode off"), "{pmfj}");
    }
}