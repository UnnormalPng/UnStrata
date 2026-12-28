//! The speculative-decoding block of the argv: which `--spec-type` list a launch may carry, the
//! draft width, and the one mutual-exclusion rule that keeps a combined launch from meeting the
//! upstream shared-cparams crash. Every flag rides through the help-page gate like the rest of the
//! planner, and a mode the weights cannot serve is refused with a note, never guessed.
use super::push_gated;
use crate::engine::ModelScan;

/// The speculative modes this release offers: off (the default), the model's own MTP heads, the
/// zero-VRAM ngram-mod lookup, and the verified pair. The pair is offered only because build 13024
/// was measured parsing `draft-mtp,ngram-mod` without an external draft, and only a model that
/// carries MTP heads may ask for it.
pub const SPEC_MODES: [&str; 4] = ["off", "mtp", "ngram-mod", "mtp+ngram-mod"];

/// The draft-width band: the engine's own `--spec-draft-n-max` accepts any positive count, and the
/// release keeps the ask inside a band where a wrong guess cannot cost more than the pass saved.
pub const SPEC_DRAFT_N_MAX_MIN: u64 = 1;
pub const SPEC_DRAFT_N_MAX_DEFAULT: u64 = 2;
pub const SPEC_DRAFT_N_MAX_CEILING: u64 = 6;

/// Minimum verified engine build where `qwen4exp` + `--spec-type draft-mtp` clears upstream #30860.
pub const QWEN4EXP_MTP_MIN_BUILD: u64 = 13727;

/// Whether one scan carries the MTP (next-token prediction) heads `draft-mtp` needs. The metadata
/// key is the authoritative declaration; tensor names carrying `mtp`/`draft` are the fallback for
/// packs that name no key.
pub fn has_mtp_heads(scan: Option<&ModelScan>) -> bool {
    scan.is_some_and(|s| s.has_mtp || s.nextn_predict_layers > 0)
}

/// Auto-selects `"mtp"` when the user left `spec_mode` unset, the weights carry MTP heads, no
/// external draft model is already present, the binary advertises `--spec-type`, and (for
/// `qwen4exp`) the engine build clears the verified #30860 baseline (`b13727+`).
pub fn auto_spec_mode(
    help: &str,
    scan: Option<&ModelScan>,
    build_number: Option<u64>,
    existing: &[String],
) -> (Option<&'static str>, Option<String>) {
    let Some(s) = scan else {
        return (None, None);
    };
    if !has_mtp_heads(Some(s)) || names_external_draft(existing) {
        return (None, None);
    }
    if !super::moe_plan::help_supports(help.to_string(), "--spec-type".to_string()) {
        return (None, None);
    }
    let arch_is_qwen4exp = s.arch.to_ascii_lowercase().contains("qwen4exp");
    if arch_is_qwen4exp && !build_number.is_some_and(|b| b >= QWEN4EXP_MTP_MIN_BUILD) {
        return (None, None);
    }
    let build_label = build_number
        .map(|b| format!("build {b}"))
        .unwrap_or_else(|| String::from("verified arch"));
    (
        Some("mtp"),
        Some(format!(
            "auto spec_mode=mtp armed ({build_label}): weights carry MTP heads and no external draft is set"
        )),
    )
}

/// Whether one argv already names an external draft model. Upstream issues #27839 / #27850: an
/// MTP spec type combined with an external `-md` draft shares one cparams and dies at init (and the
/// patched builds still fault at first inference on some backends), so the two speculators may
/// never ride one launch.
pub fn names_external_draft(args: &[String]) -> bool {
    args.iter().any(|a| a == "-md" || a == "--model-draft" || a == "--spec-draft-model")
}

/// The speculative flags one launch may carry, from the run config's mode and the weights' own
/// evidence. `existing` is the argv built so far, so the mutual-exclusion guard sees whatever the
/// rest of the planner (or a manual flag door) already named. Pure function: the help page, the
/// scan and the config numbers are arguments, so every rule is testable without a binary or a model.
pub fn spec_flags(
    help: &str,
    spec_mode: Option<&str>,
    spec_draft_n_max: Option<u64>,
    spec_draft_p_min: Option<f64>,
    scan: Option<&ModelScan>,
    existing: &[String],
) -> (Vec<String>, Vec<String>) {
    let mut args: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mode = match spec_mode {
        None => return (args, notes),
        Some(m) => m.trim().to_ascii_lowercase(),
    };
    if mode == "off" || mode.is_empty() {
        return (args, notes);
    }
    if !SPEC_MODES.contains(&mode.as_str()) {
        notes.push(format!("spec_mode {mode}: not one of {} - no speculative flag is passed", SPEC_MODES.join(", ")));
        return (args, notes);
    }
    if !super::moe_plan::help_supports(help.to_string(), "--spec-type".to_string()) {
        notes.push(String::from("--spec-type: this binary's help page never named it, so no speculative flag is passed"));
        return (args, notes);
    }
    // The mode's type list. MTP needs the weights' own heads; ngram-mod needs nothing but the page.
    let wants_mtp = mode == "mtp" || mode == "mtp+ngram-mod";
    let wants_ngram = mode == "ngram-mod" || mode == "mtp+ngram-mod";
    let mut types: Vec<&str> = Vec::new();
    if wants_mtp {
        if !has_mtp_heads(scan) {
            notes.push(String::from("spec_mode asks for draft-mtp but the weights carry no MTP heads (no nextn_predict_layers, no mtp/draft tensors): the mode is refused, a launch that dies at model load is never the answer"));
            return (args, notes);
        }
        // The mutual-exclusion guard: an external draft and MTP heads are two speculators, and the
        // upstream combined path is broken (#27839 / #27850). The MTP heads win; the draft stands down.
        if names_external_draft(existing) {
            notes.push(String::from("spec_mode asks for draft-mtp but the argv already names an external draft model (-md): the pair is refused (upstream #27839 / #27850 crash the shared cparams), so the speculative block stands down entirely"));
            return (args, notes);
        }
        // The sibling of the PLE guard, in note form: the weights DECLARE next-token heads through
        // the metadata key but the tensor table names no mtp/draft tensor. The declaration alone is
        // enough to pass the gate above (tensor names are only a fallback signal), so this is a note
        // and never a refusal - a pack whose draft tensors are named in a shape this scan does not
        // recognise must still launch. If the load then dies, the note tells the person the export
        // is the suspect, the same way ple_inconsistency does for a missing PLE table.
        if let Some(s) = scan {
            if s.nextn_predict_layers > 0 && !s.has_mtp {
                notes.push(format!("the weights declare {} next-token prediction heads in their metadata but no mtp/draft tensor is visible in the tensor table: if the engine refuses the draft at load, the export is incomplete - re-export or re-merge it the way a broken PLE pack is", s.nextn_predict_layers));
            }
        }
        types.push("draft-mtp");
    }
    if wants_ngram {
        types.push("ngram-mod");
    }
    args.push(String::from("--spec-type"));
    args.push(types.join(","));
    // The draft width. MTP reads --spec-draft-n-max; the ngram draft reads its own width flag, which
    // rides only when the person named a width and the page carries the switch.
    let width = spec_draft_n_max.unwrap_or(SPEC_DRAFT_N_MAX_DEFAULT).clamp(SPEC_DRAFT_N_MAX_MIN, SPEC_DRAFT_N_MAX_CEILING);
    let mut width_rides = false;
    if wants_mtp {
        push_gated(&mut args, &mut notes, help, "--spec-draft-n-max", Some(width.to_string()));
        width_rides = true;
    } else if spec_draft_n_max.is_some() {
        push_gated(&mut args, &mut notes, help, "--spec-ngram-mod-n-max", Some(width.to_string()));
        width_rides = true;
    }
    // The optional draft floor: a probability under which a draft is truncated. Unset rides nothing.
    if let Some(p) = spec_draft_p_min {
        if p.is_finite() && (0.0..=1.0).contains(&p) {
            push_gated(&mut args, &mut notes, help, "--spec-draft-p-min", Some(p.to_string()));
        } else {
            notes.push(String::from("--spec-draft-p-min: the ask sits outside 0 to 1, so the floor is not passed"));
        }
    }
    if width_rides {
        notes.push(format!("speculative block armed: {} (draft width {})", types.join(","), width));
    } else {
        notes.push(format!("speculative block armed: {} (the engine keeps its own draft width)", types.join(",")));
    }
    (args, notes)
}