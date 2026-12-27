//! Which managed local engine this release is aiming at, and what that binary's own help page says
//! it accepts.
//!
//! One managed local engine is first class here (Stage 2C-3): upstream `llama-server.exe` from
//! ggml-org/llama.cpp, run directly. It is a plain OpenAI-compatible server: it takes an explicit
//! port and, when one is named, an API key, and it knows nothing about the retired worker's flags.
//! Passing a flag the server has never heard of is how a launch dies at argument parsing, so every
//! optional flag here is gated on the help page the binary itself printed - the same token-aware
//! reading `moe_plan::help_supports` already uses for the MoE plan, not a new parser.
//!
//! Nothing in this module spawns anything. It decides names, reads text and picks a port; the launch
//! path consumes the answer.

use std::path::Path;

/// The managed local engine binaries this release supports. Stage 2C-3 removed the release's own
/// `legacy.exe` stack and its python API worker: the upstream server is the only kind left, so the
/// enum carries exactly one variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    /// Upstream llama.cpp server, run directly as a managed local worker.
    LlamaServer,
}

impl EngineKind {
    /// The word the doors and the screens use for this kind.
    pub fn label(self) -> &'static str {
        match self {
            EngineKind::LlamaServer => "llama-server",
        }
    }
}

/// The kind a binary path names, or None when it names no engine this release drives. The file stem
/// is the only evidence used: `Llama-Server.EXE` beside a lowercase folder is still the upstream
/// server, and anything else under `engine\` - including the retired `legacy.exe` - answers None
/// rather than being guessed at.
pub fn kind_of(exe: &Path) -> Option<EngineKind> {
    let stem = exe.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
    if stem == "llama-server" || stem == "llama_server" {
        Some(EngineKind::LlamaServer)
    } else {
        None
    }
}

/// The optional switches Phase 7A asks the launch path to gate. Each is named exactly as the help
/// page spells it, because `help_supports` matches whole tokens rather than substrings.
pub const CAPABILITY_FLAGS: [&str; 7] = [
    "--jinja",
    "--fit",
    "--reasoning-budget",
    "--reasoning-budget-soft-message",
    "--override-tensor",
    "-ctk",
    "-ctv",
];

/// What one binary's help page named, out of `CAPABILITY_FLAGS`. A flag the page never printed is
/// never passed: an unsupported switch is a launch that dies before it loads a weight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    named: Vec<&'static str>,
}

impl Capabilities {
    pub fn has(&self, flag: &str) -> bool {
        self.named.iter().any(|held| *held == flag)
    }

    /// The flags this binary accepts, in the order `CAPABILITY_FLAGS` lists them. Reported rather
    /// than re-derived, so a screen can show what the engine answered without parsing the page again.
    pub fn named(&self) -> &[&'static str] {
        &self.named
    }
}

/// Read one help page into a capability set. `help` is the text `moe_plan::probe_help` already caches
/// per binary, so this never costs a second process.
pub fn capabilities_of(help: &str) -> Capabilities {
    let mut named: Vec<&'static str> = Vec::new();
    for flag in CAPABILITY_FLAGS {
        if super::moe_plan::help_supports(help.to_string(), flag.to_string()) {
            named.push(flag);
        }
    }
    Capabilities { named }
}

/// The optional switches this binary accepts, in `CAPABILITY_FLAGS` order. The launch path reads the
/// same list it reports: a flag the page never printed is a flag the launch must not pass.
pub fn capability_args(caps: &Capabilities) -> Vec<String> {
    caps.named().iter().map(|flag| (*flag).to_string()).collect()
}

// ------------------------------------------------- Performance Package 2: family sampling presets

/// The Qwen3-Coder-Next sampling preset: the values the family's own release names - temperature
/// 1.0 with top-p 0.95, min-p 0.01 and top-k 40 - carried as launch defaults so every conversation
/// does not re-discover that a greedy decode flattens this model. `--jinja` rides with them: the
/// family's chat template is what makes its tool blocks parse, and a hand-written grammar over the
/// template is exactly what the package forbids.
/// Stage 2C-3: the preset rode the worker's planned argv; the direct llama-server raise carries no
/// preset block, so the preset family below stays for this module's tests only.
#[cfg(test)]
pub const FAMILY_PRESET_FLAGS: [(&str, Option<&str>); 5] = [
    ("--jinja", None),
    ("--temp", Some("1.0")),
    ("--top-p", Some("0.95")),
    ("--min-p", Some("0.01")),
    ("--top-k", Some("40")),
];

/// Whether a weights file belongs to the Qwen3-Coder-Next family, by its own name only - the file
/// is the evidence, never a guess from the folder it sits in.
#[cfg(test)]
pub fn is_qwen3_coder_next(model_path: &str) -> bool {
    let folded = model_path.to_lowercase().replace('_', "-");
    folded.contains("qwen3-coder-next")
}

/// The preset block one launch carries: only the flags the binary's own help page named, and only
/// where the argv has not already written its own - a person's flag always wins. The note says what
/// rode and what stood down, and the launch log keeps it.
#[cfg(test)]
pub fn family_preset(model_path: &str, help: &str, argv: &[String]) -> (Vec<String>, String) {
    if !is_qwen3_coder_next(model_path) {
        return (Vec::new(), String::from("family preset: these weights name no family with a preset"));
    }
    let mut args: Vec<String> = Vec::new();
    let mut skipped: Vec<&str> = Vec::new();
    for (flag, value) in FAMILY_PRESET_FLAGS {
        if argv.iter().any(|held| held == flag) {
            skipped.push(flag);
            continue;
        }
        if !super::moe_plan::help_supports(help.to_string(), flag.to_string()) {
            skipped.push(flag);
            continue;
        }
        args.push(flag.to_string());
        if let Some(v) = value {
            args.push(v.to_string());
        }
    }
    let note = if args.is_empty() {
        format!("family preset: nothing to add, the page or the argv already answered every flag ({})", skipped.join(", "))
    } else if skipped.is_empty() {
        format!("family preset armed: {}", args.join(" "))
    } else {
        format!("family preset armed: {} (stood down: {})", args.join(" "), skipped.join(", "))
    };
    (args, note)
}

// ------------------------------------------------------------------------------------ D7-3 lookup
/// Stage 2C-3: the prompt-lookup pair, the draft-model flags and [`lookup_plan`] below rode the
/// worker's planned argv; the direct llama-server raise carries no lookup block, so the whole D7-3
/// reader stays for this module's tests only.
/// The prompt-lookup pair. Both must be named by the binary's own help page before either is passed:
/// `--lookup` without the page saying so is an unknown argument, and the launch dies at parsing.
#[cfg(test)]
pub const LOOKUP_FLAGS: [&str; 2] = ["--lookup", "--lookup-cache-dynamic"];
/// The flags that mean "a separate draft model is driving this launch". Lookup and a draft model are
/// two different speculators; running both asks the target to verify two drafts at once.
#[cfg(test)]
pub const DRAFT_MODEL_FLAGS: [&str; 2] = ["-md", "--model-draft"];
/// The moderate draft depth D7-3 asks for. A bigger draft costs memory and verification work that the
/// budget layer has not agreed to, and past a few tokens it stops paying for itself.
#[cfg(test)]
pub const LOOKUP_DRAFT_MAX: u32 = 4;
/// The ceiling for a Sparse MoE target: 4..6, and never above it.
#[cfg(test)]
pub const LOOKUP_DRAFT_MAX_MOE_CEILING: u32 = 6;

/// The lookup block one launch should carry, and the sentence that says why it is or is not there.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub struct LookupPlan {
    pub args: Vec<String>,
    pub note: String,
}

/// Decide the prompt-lookup block (D7-3).
///
/// * the binary's help page has to name BOTH `--lookup` and `--lookup-cache-dynamic`;
/// * a separate draft model (`-md`, `--model-draft`) already in the argv turns lookup off outright -
///   never both speculators on one target;
/// * `--lookup-cache-dynamic` is given an explicit `.bin` FILE, one per workspace, never a folder and
///   never a cache shared between workspaces;
/// * `--draft-max` is 4, or the caller's number clamped into 4..6 for a Sparse MoE target and into
///   exactly 4 for everything else.
#[cfg(test)]
pub fn lookup_plan(help: &str, cache_file: &str, requested_draft: u32, sparse_moe: bool, draft_model_active: bool) -> LookupPlan {
    if draft_model_active {
        return LookupPlan {
            args: Vec::new(),
            note: String::from("prompt lookup stands down: a separate draft model (-md) is already driving this launch"),
        };
    }
    if !LOOKUP_FLAGS.iter().all(|flag| super::moe_plan::help_supports(help.to_string(), (*flag).to_string())) {
        return LookupPlan {
            args: Vec::new(),
            note: String::from("prompt lookup is off: this engine's own help page never named --lookup and --lookup-cache-dynamic"),
        };
    }
    if cache_file.trim().is_empty() {
        return LookupPlan {
            args: Vec::new(),
            note: String::from("prompt lookup is off: no per-workspace lookup cache file was named"),
        };
    }
    let ceiling = if sparse_moe { LOOKUP_DRAFT_MAX_MOE_CEILING } else { LOOKUP_DRAFT_MAX };
    let draft = if requested_draft == 0 {
        LOOKUP_DRAFT_MAX
    } else if requested_draft < LOOKUP_DRAFT_MAX {
        LOOKUP_DRAFT_MAX
    } else if requested_draft > ceiling {
        ceiling
    } else {
        requested_draft
    };
    LookupPlan {
        args: vec![
            String::from("--lookup"),
            String::from("--lookup-cache-dynamic"),
            cache_file.to_string(),
            String::from("--draft-max"),
            draft.to_string(),
        ],
        note: format!("prompt lookup armed: --lookup with a per-workspace cache, --draft-max {draft}"),
    }
}

/// Whether an argv already names a separate draft model.
#[cfg(test)]
pub fn names_draft_model(args: &[String]) -> bool {
    args.iter().any(|flag| DRAFT_MODEL_FLAGS.contains(&flag.as_str()))
}

// --------------------------------------------------------------------------------------- D7-4 KV

/// The KV cache types this binary says it takes, read out of its own help page. Three spellings are
/// recognised, because engine pages print the list differently:
/// * `--kv fp16|int8|q4_0|k8v4` - the release's own stack, a pipe-separated value list;
/// * `-ctk TYPE ... types: f32, f16, bf16, q8_0, q4_0` - llama.cpp's older pages, a comma-separated
///   list on the line that names the cache-type switch;
/// * `allowed values: f32, f16, ...` on the continuation lines under `-ctk` / `-ctv` - the spelling
///   the current llama.cpp pages carry, which may wrap across several indented lines.
/// A page that names no list answers empty, and the caller then falls back to the formats this release
/// already knows rather than inventing one.
pub fn kv_types_of(help: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    fn push(out: &mut Vec<String>, token: String) {
        if !token.is_empty() && !out.iter().any(|held| *held == token) {
            out.push(token);
        }
    }
    fn tokens_of(text: &str) -> Vec<String> {
        text.split(',')
            .map(|token| -> String { token.trim().chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect() })
            .filter(|token| !token.is_empty())
            .collect()
    }
    // A continuation line of the wrapped `allowed values:` list: indented, and built only from list
    // characters. The first line that is not pure list characters ends the block.
    fn is_list_continuation(line: &str) -> bool {
        !line.is_empty()
            && line.starts_with(' ')
            && line.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ',' || c == ' ')
    }
    let lines: Vec<&str> = help.lines().collect();
    // The block state mirrors the planner's own help reader: a new entry starts at a column-0 dash
    // line, indented lines - blank ones included - continue the entry above. The `allowed values:`
    // list lives on the continuation lines, so the parse must track the block, not just the flag line.
    // A page that prints the switch and its list on one indented line (the older spelling) still
    // opens the block, so both page shapes read.
    let mut in_block = false;
    let names_switch = |text: &str| text.contains("-ctk") || text.contains("--cache-type-k") || text.contains("-ctv") || text.contains("--cache-type-v");
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim_end();
        let at_column_zero = line.len() == line.trim_start().len();
        let banner = at_column_zero && line.starts_with("---");
        let starts_entry = at_column_zero && line.starts_with('-') && !banner;
        if starts_entry || banner {
            in_block = !banner && names_switch(line);
        }
        if !in_block && names_switch(line) {
            in_block = true;
        }
        if let Some(pos) = line.find("--kv ") {
            let tail = line[pos + 5..].trim_start();
            let list: String = tail.chars().take_while(|c| !c.is_whitespace()).collect();
            for token in list.split('|') {
                let token = token.trim();
                push(&mut out, token.to_string());
            }
        }
        if in_block {
            if let Some(pos) = line.find("types:") {
                let tail = &line[pos + 6..];
                let list: String = tail.chars().take_while(|c| !matches!(c, '\n' | '.')).collect();
                for token in tokens_of(&list) {
                    push(&mut out, token);
                }
            }
            // The current pages spell the list `allowed values:` on the indented lines under the
            // switch, and the list may wrap: keep folding pure-list continuation lines in.
            if let Some(pos) = line.find("allowed values:") {
                for token in tokens_of(&line[pos + 16..]) {
                    push(&mut out, token);
                }
                let mut j = i + 1;
                while j < lines.len() && is_list_continuation(lines[j]) {
                    for token in tokens_of(lines[j]) {
                        push(&mut out, token);
                    }
                    j += 1;
                }
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn the_binary_name_decides_the_kind_and_nothing_else_does() {
        assert_eq!(kind_of(&PathBuf::from(r"C:\release\engine\llama-server.exe")), Some(EngineKind::LlamaServer));
        // A folder spelled differently must not change the answer, and neither may the case of the file.
        assert_eq!(kind_of(&PathBuf::from(r"C:\Llama_Server\engine\Llama-Server.EXE")), Some(EngineKind::LlamaServer));
        assert_eq!(kind_of(&PathBuf::from("/opt/release/engine/llama_server")), Some(EngineKind::LlamaServer));
        // Stage 2C-3: the retired stack binary and anything else under engine name no kind this
        // release drives; they answer None instead of being guessed at.
        assert_eq!(kind_of(&PathBuf::from(r"C:\release\engine\legacy.exe")), None, "the retired stack binary is no engine of this release");
        assert_eq!(kind_of(&PathBuf::from(r"C:\release\engine\somthing-else.exe")), None);
    }

    /// D7-3: prompt lookup is a help-page decision, never a config wish, and it never shares a launch
    /// with a separate draft model.
    #[test]
    fn lookup_is_armed_only_when_the_page_names_both_flags_and_never_beside_a_draft_model() {
        let llama_help = [
            "usage: llama-server [options]",
            "  --lookup MODE            Enable prompt-lookup speculative decoding",
            "  --lookup-cache-dynamic PATH  Dynamic lookup cache file",
            "  --draft-max N            Maximum number of draft tokens",
            "  -md FN                   Draft model path",
        ].join("\n");
        let page = lookup_plan(&llama_help, r"C:\release\data\lookup_cache\workspace-1.bin", 0, false, false);
        assert_eq!(
            page.args,
            vec!["--lookup", "--lookup-cache-dynamic", r"C:\release\data\lookup_cache\workspace-1.bin", "--draft-max", "4"],
            "the pair, the explicit cache file, and a moderate draft depth"
        );
        assert!(page.note.contains("armed"), "the reason is said out loud: {}", page.note);

        // A separate draft model wins the slot: both speculators on one target is not a launch.
        let with_draft = lookup_plan(&llama_help, r"C:\release\data\lookup_cache\workspace-1.bin", 0, true, true);
        assert!(with_draft.args.is_empty(), "no lookup flag reaches a launch that already names -md");
        assert!(with_draft.note.contains("draft model"), "and the reason names the thing that took the slot: {}", with_draft.note);

        // A page that never printed the pair claims nothing, however much the config wants it.
        let legacy_help = String::from("usage: legacy generate [options]\n  --pack DIR\n  --kv fp16|int8|q4_0|k8v4\n");
        let off = lookup_plan(&legacy_help, r"C:\release\data\lookup_cache\workspace-1.bin", 0, false, false);
        assert!(off.args.is_empty(), "an engine whose page says nothing about lookup gets no lookup flag");

        // The draft depth is clamped: 4 for a dense target whatever is asked, 4..6 for Sparse MoE.
        let dense = lookup_plan(&llama_help, "c.bin", 9, false, false);
        assert!(dense.args.contains(&"4".to_string()), "a dense target stays at 4: {:?}", dense.args);
        let moe = lookup_plan(&llama_help, "c.bin", 9, true, false);
        assert!(moe.args.contains(&"6".to_string()), "a Sparse MoE target is capped at the ceiling of 6: {:?}", moe.args);
        let small = lookup_plan(&llama_help, "c.bin", 1, true, false);
        assert!(small.args.contains(&"4".to_string()), "and never below the moderate floor of 4: {:?}", small.args);

        // No cache file named is no lookup: a shared or missing cache is a cross-workspace leak.
        let nofile = lookup_plan(&llama_help, "", 0, false, false);
        assert!(nofile.args.is_empty(), "the cache file is required by name");

        // The draft-model detector reads the argv, not a config key.
        let argv: Vec<String> = vec!["--model".to_string(), "w.gguf".to_string(), "-md".to_string(), "d.gguf".to_string()];
        assert!(names_draft_model(&argv), "-md in the argv is a draft model");
        let argv2: Vec<String> = vec!["--model".to_string(), "w.gguf".to_string()];
        assert!(!names_draft_model(&argv2), "and its absence is not one");
    }

    #[test]
    fn a_page_that_names_a_switch_is_the_only_thing_that_claims_it() {
        let llama_help = [
            "usage: llama-server [options]",
            "  --jinja                Use chat template from model",
            "  --fit                  Automatically fit model to memory",
            "  --reasoning-budget N   Budget for reasoning tokens",
            "  --override-tensor REGEX  Override tensor placement",
            "  -ctk TYPE              KV cache type for K",
            "  -ctv TYPE              KV cache type for V",
        ].join("\n");
        let caps = capabilities_of(&llama_help);
        assert!(caps.has("--jinja"), "the page prints the chat template switch");
        assert!(caps.has("--fit"), "the page prints the memory fit switch");
        assert!(caps.has("-ctk"), "the short cache type switch is its own token");
        assert!(caps.has("-ctv"), "and so is its sibling");
        // This build of the server has no reasoning soft message; claiming it would kill the launch.
        assert!(!caps.has("--reasoning-budget-soft-message"), "a switch the page never prints is not claimed");
        assert_eq!(caps.named(), vec!["--jinja", "--fit", "--reasoning-budget", "--override-tensor", "-ctk", "-ctv"]);
    }

    #[test]
    fn a_prefix_of_a_printed_switch_is_not_support_for_it() {
        // `-ct` sits inside `-ctk` on the page. The token-aware reader must not read that as the
        // release having a `-ct` switch, and must not read `--reasoning-budget` as the soft-message
        // variant that merely extends it.
        let help = String::from("  -ctk TYPE\n  --reasoning-budget N\n");
        let caps = capabilities_of(&help);
        assert!(caps.has("-ctk"));
        assert!(caps.has("--reasoning-budget"));
        assert!(!caps.has("--reasoning-budget-soft-message"));
        assert_eq!(caps.named(), vec!["--reasoning-budget", "-ctk"]);
    }

    #[test]
    fn an_empty_page_claims_nothing() {
        let caps = capabilities_of("");
        assert!(caps.named().is_empty(), "a binary that printed no page gets no optional flag");
        assert!(capability_args(&caps).is_empty(), "and therefore the launch passes none of them");
    }

    #[test]
    fn the_only_kind_left_carries_the_status_word() {
        // Stage 2C-3 removed the retired stack's label with its launch path: the one word this
        // release prints for an engine is the upstream server's own.
        assert_eq!(EngineKind::LlamaServer.label(), "llama-server");
    }

    #[test]
    fn the_qwen3_coder_next_preset_rides_only_the_flags_the_page_names() {
        // Performance Package 2: the family's own numbers, gated flag by flag on the help page.
        let help = String::from(
            "  --jinja use chat template from model\n  --temp N temperature\n  --top-p N top-p sampling\n  --min-p N min-p sampling\n  --top-k N top-k sampling\n",
        );
        let (args, note) = family_preset("C:\\models\\Qwen3-Coder-Next-IQ3.gguf", &help, &[]);
        assert_eq!(
            args,
            vec!["--jinja", "--temp", "1.0", "--top-p", "0.95", "--min-p", "0.01", "--top-k", "40"],
            "the whole preset rides when the page names every flag"
        );
        assert!(note.contains("armed"), "the note says it rode: {note}");
    }

    #[test]
    fn a_written_flag_wins_and_a_flag_the_page_never_printed_stands_down() {
        // The person's own --temp survives verbatim; --top-p, --min-p and --top-k are not on this
        // page, so passing them would kill the launch at parsing and they are left out.
        let help = String::from("  --jinja use chat template\n  --temp N temperature\n");
        let argv = vec![String::from("--temp"), String::from("0.7")];
        let (args, note) = family_preset("qwen3-coder-next.gguf", &help, &argv);
        assert_eq!(args, vec!["--jinja"], "only the flag the page names and the argv leaves free rides");
        assert!(note.contains("stood down"), "the note names what stood down: {note}");
    }

    #[test]
    fn weights_that_name_no_family_with_a_preset_carry_no_preset() {
        let help = String::from("  --jinja use chat template\n  --temp N temperature\n");
        let (args, note) = family_preset("C:\\models\\Gemma-3-27b-Q4_K.gguf", &help, &[]);
        assert!(args.is_empty(), "another family keeps the engine's own defaults");
        assert!(note.contains("no family"), "and the note says so: {note}");
    }

    #[test]
    fn the_allowed_values_spelling_reads_the_wrapped_list() {
        // The current llama.cpp pages spell the cache-type list `allowed values:` on the indented
        // lines under the switch, and the list wraps across lines. The reader must fold the whole
        // wrapped list in, and must not bleed into an unrelated flag's list after the block ends.
        let page = "\
----- model params -----

-ctk,  --cache-type-k TYPE              KV cache data type for K
                                        allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl,
                                        q5_0, q5_1
                                        (env: LLAMA_ARG_CACHE_TYPE_K)
-ctv,  --cache-type-v TYPE              KV cache data type for V
                                        allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl,
                                        q5_0, q5_1
                                        (env: LLAMA_ARG_CACHE_TYPE_V)
----- sampling -----

-r, --rep-penalty N                     repetition penalty
                                        allowed values: 0.0, 1.0, 2.0
";
        let types = kv_types_of(page);
        for expected in ["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"] {
            assert!(types.iter().any(|t| t == expected), "the wrapped list carries {expected}: {types:?}");
        }
        assert!(!types.iter().any(|t| t == "2.0"), "an unrelated flag's list never bleeds in: {types:?}");
        // The older one-line `types:` spelling still reads, and a page with no list claims nothing.
        let old = "  -ctk TYPE   KV cache type for K, default f16; types: f32, f16, bf16, q8_0, q4_0\n";
        assert_eq!(kv_types_of(old), vec!["f32", "f16", "bf16", "q8_0", "q4_0"]);
        assert!(kv_types_of("usage: nothing here").is_empty());
    }

}
