//! Pure commit accounting for the direct llama-server raise.
//!
//! The launch path owns hardware readings and the final argv; this module owns only the arithmetic
//! and argv parsing. Keeping it pure makes the WDDM and load-mode cases testable without a GPU.
use super::{budget, gguf};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, PartialEq)]
pub struct CommitCharges {
    pub private_weights_gib: f64,
    pub vram_resident_gib: f64,
    pub wddm_vram_commit_gib: f64,
    /// Host-private projector bytes, kept separate from the model weight slice.
    pub private_aux_gib: f64,
    /// KV bytes not already covered by the fit-on VRAM budget.
    pub kv_cache_gib: f64,
    pub file_backed: bool,
    pub locked: bool,
}

impl CommitCharges {
    /// The existing guard's first slot is an aggregate private weight/VRAM charge. Keeping the
    /// components here makes that aggregation explicit instead of hiding it in call-site arithmetic.
    pub fn dense_staging_gib(&self) -> f64 {
        self.private_weights_gib + self.wddm_vram_commit_gib + self.private_aux_gib
    }
}

fn flag_parts(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((flag, value)) => (flag, Some(value)),
        None => (arg, None),
    }
}

fn option_value<'a>(args: &'a [String], names: &[&str]) -> Option<&'a str> {
    let mut value = None;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = flag_parts(&args[i]);
        if names.iter().any(|name| *name == flag) {
            value = inline.or_else(|| args.get(i + 1).map(String::as_str));
            if inline.is_none() {
                i += 1;
            }
        }
        i += 1;
    }
    value
}

fn option_values<'a>(args: &'a [String], names: &[&str]) -> Vec<&'a str> {
    let mut values = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = flag_parts(&args[i]);
        if names.iter().any(|name| *name == flag) {
            if let Some(value) = inline.or_else(|| args.get(i + 1).map(String::as_str)) {
                values.push(value);
            }
            if inline.is_none() {
                i += 1;
            }
        }
        i += 1;
    }
    values
}

fn has_flag(args: &[String], names: &[&str]) -> bool {
    args.iter()
        .any(|arg| names.iter().any(|name| flag_parts(arg).0 == *name))
}

/// Read the effective load mode, including equals forms and the legacy spellings. The last
/// recognized option wins, as it does on the command line.
pub fn load_mode(args: &[String]) -> String {
    let mut mode = String::from("auto");
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = flag_parts(&args[i]);
        match flag {
            "-lm" | "--load-mode" => {
                if let Some(value) = inline.or_else(|| args.get(i + 1).map(String::as_str)) {
                    mode = value.trim().to_ascii_lowercase();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            "--no-mmap" => mode = String::from("none"),
            "--mmap" => mode = String::from("mmap"),
            "--mlock" => mode = String::from("mmap+mlock"),
            "--direct-io" | "-dio" => mode = String::from("dio"),
            _ => {}
        }
        i += 1;
    }
    mode
}

/// Replace the effective mode while preserving unrelated argv entries. A legacy-only argv cannot
/// be converted to a modern mode without knowing its help-page capabilities, so it returns None.
pub fn replace_load_mode(args: &[String], mode: &str) -> Option<Vec<String>> {
    let flag = args.iter().rev().find_map(|arg| {
        let (flag, _) = flag_parts(arg);
        matches!(flag, "-lm" | "--load-mode").then_some(flag)
    })?;
    let mut out = Vec::with_capacity(args.len() + 2);
    let mut i = 0;
    while i < args.len() {
        let (current, inline) = flag_parts(&args[i]);
        let is_modern = matches!(current, "-lm" | "--load-mode");
        let is_legacy = matches!(
            current,
            "--no-mmap" | "--mmap" | "--mlock" | "--direct-io" | "-dio"
        );
        if is_modern || is_legacy {
            if is_modern && inline.is_none() {
                i += 1;
            }
        } else {
            out.push(args[i].clone());
        }
        i += 1;
    }
    out.push(flag.to_string());
    out.push(mode.to_string());
    Some(out)
}

pub fn has_load_mode_option(args: &[String]) -> bool {
    args.iter().any(|arg| {
        matches!(
            flag_parts(arg).0,
            "-lm" | "--load-mode" | "--no-mmap" | "--mmap" | "--mlock" | "--direct-io" | "-dio"
        )
    })
}

fn replace_option_value(args: &mut [String], names: &[&str], value: &str) -> bool {
    let mut replaced = false;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = flag_parts(&args[i]);
        if names.iter().any(|name| *name == flag) {
            if inline.is_some() {
                args[i] = format!("{flag}={value}");
                replaced = true;
            } else if i + 1 < args.len() {
                args[i + 1] = String::from(value);
                replaced = true;
                i += 1;
            }
        }
        i += 1;
    }
    replaced
}

/// Restore the planner's offload invariant when a hand-edited custom flag arrives after planning.
/// An explicit load-mode choice is never rewritten by this normalization.
pub fn normalize_offload_argv(
    args: &mut Vec<String>,
    notes: &mut Vec<String>,
    help: &str,
    explicit_load_mode: bool,
) {
    let cpu_override = has_cpu_override(args);
    let fit_off = option_value(args, &["--fit", "-fit"])
        .is_some_and(|value| value.eq_ignore_ascii_case("off"))
        || cpu_override;
    if !fit_off {
        return;
    }
    if cpu_override
        && !option_value(args, &["--fit", "-fit"])
            .is_some_and(|value| value.eq_ignore_ascii_case("off"))
    {
        if !replace_option_value(args, &["--fit", "-fit"], "off") {
            for flag in ["--fit", "-fit"] {
                if super::moe_plan::help_supports(help.to_string(), flag.to_string()) {
                    super::plan::push_gated(args, notes, help, flag, Some(String::from("off")));
                    break;
                }
            }
        }
        notes.push(String::from("CPU tensor override forces --fit off so the server cannot auto-fit a conflicting split"));
    }
    if option_value(args, &["-ngl", "--n-gpu-layers", "--gpu-layers"]).is_none() {
        for flag in ["-ngl", "--n-gpu-layers", "--gpu-layers"] {
            if super::moe_plan::help_supports(help.to_string(), flag.to_string()) {
                super::plan::push_gated(args, notes, help, flag, Some(String::from("999")));
                notes.push(String::from("offloaded argv carries -ngl 999 because the planner left it unset under fit-on"));
                break;
            }
        }
    }
    let current_mode = load_mode(args);
    if !explicit_load_mode && current_mode == "none" && cpu_override_for(args, "expert") {
        notes.push(String::from(
            "offloaded MoE keeps automatic --load-mode none; commit guard will fall back to mmap if needed",
        ));
    } else if !explicit_load_mode && matches!(current_mode.as_str(), "auto" | "none") {
        if current_mode == "none" {
            if let Some(replaced) = replace_load_mode(args, "mmap") {
                *args = replaced;
            }
        }
        if !has_load_mode_option(args) || load_mode(args) != "mmap" {
            for flag in ["--load-mode", "-lm"] {
                if super::moe_plan::help_supports(help.to_string(), flag.to_string()) {
                    super::plan::push_gated(args, notes, help, flag, Some(String::from("mmap")));
                    break;
                }
            }
        }
        notes.push(String::from(
            "offloaded automatic load mode uses --load-mode mmap",
        ));
    }
}

fn maps_weights(mode: &str) -> bool {
    matches!(mode, "auto" | "mmap" | "mmap+mlock")
}

fn cpu_override_for(args: &[String], family: &str) -> bool {
    option_values(args, &["-ot", "--override-tensor"])
        .iter()
        .any(|value| {
            let value = value.trim().to_ascii_lowercase();
            if !value.ends_with("=cpu") {
                return false;
            }
            match family {
                "ple" => value.contains("per_layer_token_embd"),
                "expert" => value.contains("ffn_") && value.contains("_exps"),
                _ => false,
            }
        })
}

fn has_cpu_override(args: &[String]) -> bool {
    option_values(args, &["-ot", "--override-tensor"])
        .iter()
        .any(|value| value.trim().to_ascii_lowercase().ends_with("=cpu"))
}

pub fn final_cache_ram_mib(args: &[String], planned_mib: u64) -> Result<u64, String> {
    match option_value(args, &["--cache-ram", "-cram"]) {
        Some(raw) => raw.parse::<u64>().map_err(|_| {
            String::from("final --cache-ram value must be a non-negative number of MiB")
        }),
        None => Ok(planned_mib),
    }
}

fn normalized_kv(raw: Option<&str>) -> String {
    let raw = raw.unwrap_or("f16").trim().to_ascii_lowercase();
    match raw.as_str() {
        "f16" | "fp16" | "bf16" => String::from("fp16"),
        other => String::from(other),
    }
}

fn kv_rates(raw: Option<&str>) -> (f64, f64) {
    let normalized = normalized_kv(raw);
    match normalized.as_str() {
        // These types are accepted by current llama-server pages but are not in the older rate
        // table. Keep their actual widths rather than silently pricing them as FP16.
        "f32" => (4.0, 4.0),
        "f8_e4m3" => (1.0, 1.0),
        _ => gguf::kv_element_rates(&normalized),
    }
}

// This deliberately reads final llama-server argv and KvShape directly. budget::kv_plan is the
// legacy worker budget reader (`--max-context`/`--kv`), not a parser for `-c`/`-ctk`/`-ctv`.
fn direct_kv_cache_gib(args: &[String], shape: Option<&gguf::KvShape>, vram_room_gib: f64) -> f64 {
    let Some(shape) = shape else {
        return 0.0;
    };
    let context = option_value(args, &["-c", "--ctx-size"])
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(shape.trained_ctx);
    if context == 0 || shape.kv_layers() == 0 {
        return 0.0;
    }
    let fit_on = option_value(args, &["--fit", "-fit"])
        .map(|value| value.eq_ignore_ascii_case("on"))
        .unwrap_or(true);
    let cpu_kv = has_flag(args, &["--no-kv-offload", "-nkvo"]);
    // With fit on and a device window, the fit budget already reserves the KV window. Do not add
    // it a second time. Fit-off, CPU KV and very long windows are the paths that need a direct
    // charge; the quantized allocator overhead is deliberately not invented here.
    if fit_on && vram_room_gib > 0.0 && !cpu_kv && context < 131_072 {
        return 0.0;
    }
    let key = normalized_kv(option_value(args, &["-ctk", "--cache-type-k"]));
    let value = normalized_kv(option_value(args, &["-ctv", "--cache-type-v"]));
    let (key_rate, _) = kv_rates(Some(&key));
    let (_, value_rate) = kv_rates(Some(&value));
    let per_token_layer = if shape.mla() {
        // MLA has one latent cache. If K and V differ, use the more expensive side rather than
        // under-reserving an implementation that materializes both.
        shape.kv_lora_rank.saturating_add(shape.qk_rope_head_dim) as f64 * key_rate.max(value_rate)
    } else {
        let width = shape.head_width();
        if width == 0 {
            return 0.0;
        }
        shape.kv_heads.max(1) as f64
            * (width as f64 * key_rate + shape.value_len.max(width) as f64 * value_rate)
    };
    shape.kv_layers() as f64 * per_token_layer * context as f64 / GIB
}

/// Calculate the direct raise's weight, projector, WDDM and KV charges from final argv.
/// `vram_room_mib` is MiB (the hardware API's unit); all returned values are GiB.
pub fn calculate(
    args: &[String],
    weights_gib: f64,
    vram_room_mib: u64,
    scan: Option<&gguf::ModelScan>,
    mmproj_bytes: u64,
    kv_shape: Option<&gguf::KvShape>,
    is_windows: bool,
) -> CommitCharges {
    let weights_gib = weights_gib.max(0.0);
    let vram_room_gib = vram_room_mib as f64 / 1024.0;
    let mode = load_mode(args);
    let file_backed = maps_weights(&mode);
    let locked = matches!(mode.as_str(), "mlock" | "mmap+mlock");

    let ple_cpu = cpu_override_for(args, "ple");
    let expert_cpu = cpu_override_for(args, "expert");
    let any_cpu = has_cpu_override(args);
    let unknown_cpu = any_cpu
        && ((ple_cpu && scan.is_some_and(|s| s.has_ple && s.ple_bytes == 0))
            || (expert_cpu && scan.is_some_and(|s| s.has_experts && s.expert_bytes == 0))
            || (!ple_cpu && !expert_cpu));
    let offloaded_gib = scan.map_or(0.0, |s| {
        let mut bytes = 0u64;
        if ple_cpu {
            bytes = bytes.saturating_add(s.ple_bytes);
        }
        if expert_cpu {
            bytes = bytes.saturating_add(s.expert_bytes);
        }
        bytes as f64 / GIB
    });
    let auto_resident = if vram_room_gib > 0.0 {
        weights_gib.min(vram_room_gib)
    } else {
        0.0
    };
    let raw_ngl = option_value(args, &["-ngl", "--n-gpu-layers", "--gpu-layers"]);
    let mut vram_resident_gib = match raw_ngl {
        None => auto_resident,
        Some(raw) if raw.eq_ignore_ascii_case("auto") => auto_resident,
        Some(raw) => {
            let number = raw.parse::<f64>().ok();
            let all_layers = raw.eq_ignore_ascii_case("all") || number.is_some_and(|n| n < 0.0);
            if !all_layers && number.is_some_and(|n| n <= 0.0) {
                0.0
            } else if let Some(s) = scan.filter(|s| s.total_layers > 0) {
                if unknown_cpu {
                    weights_gib.min(vram_room_gib)
                } else {
                    let layers = if all_layers {
                        s.total_layers
                    } else {
                        (number.unwrap_or(s.total_layers as f64).max(0.0) as u64)
                            .min(s.total_layers)
                    };
                    let fraction = layers as f64 / s.total_layers as f64;
                    (weights_gib - offloaded_gib).max(0.0) * fraction
                }
            } else if unknown_cpu {
                weights_gib.min(vram_room_gib)
            } else {
                (weights_gib - offloaded_gib).max(0.0).min(vram_room_gib)
            }
        }
    };
    vram_resident_gib = vram_resident_gib.max(0.0).min(weights_gib);

    let mmproj_present = option_value(args, &["--mmproj", "-mm"]).is_some();
    let mmproj_cpu = has_flag(args, &["--no-mmproj-offload"]);
    let mmproj_gib = mmproj_bytes as f64 / GIB;
    let mmproj_vram_gib = if mmproj_present && !mmproj_cpu {
        mmproj_gib
    } else {
        0.0
    };
    let mmproj_private_gib = if mmproj_present && mmproj_cpu {
        mmproj_gib
    } else {
        0.0
    };
    // mlock and mmap+mlock both pin host-resident pages; dio and none do not use a file mapping.
    // Charging the locked host slice is conservative and matches the measured mlock/none envelope.
    let private_load = !file_backed || locked;
    let private_weights_gib =
        budget::private_weight_charge_gib(weights_gib, vram_resident_gib, private_load);
    let kv_cache_gib = direct_kv_cache_gib(args, kv_shape, vram_room_gib);
    let moe_cache_vram_gib = if offloaded_gib > 0.0 {
        if let Some(raw_mib) = option_value(args, &["--moe-cache-mib"]) {
            let mib = raw_mib.parse::<f64>().unwrap_or(0.0).max(0.0);
            (mib / 1024.0).min(offloaded_gib)
        } else if has_flag(args, &["--moe-cache-fit"]) && vram_room_gib > 0.0 {
            (vram_room_gib - vram_resident_gib - mmproj_vram_gib - kv_cache_gib)
                .max(0.0)
                .min(offloaded_gib)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let wddm_vram_commit_gib = if is_windows {
        vram_resident_gib + mmproj_vram_gib + moe_cache_vram_gib
    } else {
        0.0
    };

    CommitCharges {
        private_weights_gib,
        vram_resident_gib,
        wddm_vram_commit_gib,
        private_aux_gib: mmproj_private_gib,
        kv_cache_gib,
        file_backed,
        locked,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModeChoice {
    pub args: Vec<String>,
    pub charges: CommitCharges,
    pub fell_back: bool,
    pub none_need_gib: f64,
    pub mmap_need_gib: f64,
}

pub fn required_gib(charges: &CommitCharges, cache_ram_mib: u64) -> f64 {
    budget::required_private_commit_gib(
        charges.dense_staging_gib(),
        0.0,
        0.0,
        charges.kv_cache_gib,
        cache_ram_mib as f64 / 1024.0,
    )
}

pub fn fits_commit(avail_page_file_gib: f64, charges: &CommitCharges, cache_ram_mib: u64) -> bool {
    avail_page_file_gib <= 0.0
        || avail_page_file_gib + 0.001 >= required_gib(charges, cache_ram_mib)
}

/// Choose the final mode and charges. Only an automatic `none` can fall back; an explicit `none`
/// is returned unchanged so the caller's guard refusal retains both needed and available numbers.
#[allow(clippy::too_many_arguments)]
pub fn choose_mode(
    args: &[String],
    weights_gib: f64,
    vram_room_mib: u64,
    scan: Option<&gguf::ModelScan>,
    mmproj_bytes: u64,
    kv_shape: Option<&gguf::KvShape>,
    is_windows: bool,
    avail_page_file_gib: f64,
    cache_ram_mib: u64,
    explicit_none: bool,
) -> ModeChoice {
    let charges = calculate(
        args,
        weights_gib,
        vram_room_mib,
        scan,
        mmproj_bytes,
        kv_shape,
        is_windows,
    );
    let mut choice = ModeChoice {
        args: args.to_vec(),
        charges,
        fell_back: false,
        none_need_gib: 0.0,
        mmap_need_gib: 0.0,
    };
    if load_mode(args) == "none"
        && !explicit_none
        && !fits_commit(avail_page_file_gib, &choice.charges, cache_ram_mib)
    {
        if let Some(mmap_args) = replace_load_mode(args, "mmap") {
            let mmap_charges = calculate(
                &mmap_args,
                weights_gib,
                vram_room_mib,
                scan,
                mmproj_bytes,
                kv_shape,
                is_windows,
            );
            if fits_commit(avail_page_file_gib, &mmap_charges, cache_ram_mib) {
                choice.none_need_gib = required_gib(&choice.charges, cache_ram_mib);
                choice.mmap_need_gib = required_gib(&mmap_charges, cache_ram_mib);
                choice.args = mmap_args;
                choice.charges = mmap_charges;
                choice.fell_back = true;
            }
        }
    }
    choice
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB_BYTES: u64 = 1024 * 1024 * 1024;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| String::from(*value)).collect()
    }

    fn scan(weights_gib: u64, layers: u64, expert_gib: u64) -> gguf::ModelScan {
        gguf::ModelScan {
            total_bytes: weights_gib * GIB_BYTES,
            total_layers: layers,
            has_experts: expert_gib > 0,
            expert_bytes: expert_gib * GIB_BYTES,
            ..Default::default()
        }
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn vram_room_is_mib_and_fit_on_charges_vram_once() {
        let model = scan(30, 40, 0);
        let mmap = calculate(
            &args(&["--fit", "on", "--load-mode", "mmap"]),
            30.0,
            14 * 1024,
            Some(&model),
            0,
            None,
            true,
        );
        close(mmap.vram_resident_gib, 14.0);
        close(mmap.wddm_vram_commit_gib, 14.0);
        close(mmap.private_weights_gib, 0.0);

        let none = calculate(
            &args(&["--fit", "on", "--load-mode=none"]),
            30.0,
            14 * 1024,
            Some(&model),
            0,
            None,
            true,
        );
        close(none.private_weights_gib + none.wddm_vram_commit_gib, 30.0);
        close(none.private_weights_gib, 16.0);
        let non_windows = calculate(
            &args(&["--load-mode", "none"]),
            30.0,
            14 * 1024,
            Some(&model),
            0,
            None,
            false,
        );
        close(non_windows.wddm_vram_commit_gib, 0.0);
    }

    #[test]
    fn cpu_expert_and_ple_overrides_price_the_remaining_vram_slice() {
        let experts = scan(30, 40, 26);
        let expert_args = args(&[
            "-ngl",
            "999",
            "-ot",
            "\\.ffn_.*_exps\\.=CPU",
            "--load-mode",
            "mmap",
        ]);
        let mapped = calculate(&expert_args, 30.0, 14 * 1024, Some(&experts), 0, None, true);
        close(mapped.vram_resident_gib, 4.0);
        close(mapped.wddm_vram_commit_gib, 4.0);
        close(mapped.private_weights_gib, 0.0);

        let mut private_args = expert_args.clone();
        private_args = replace_load_mode(&private_args, "none").expect("modern mode");
        let private = calculate(
            &private_args,
            30.0,
            14 * 1024,
            Some(&experts),
            0,
            None,
            true,
        );
        close(private.vram_resident_gib, 4.0);
        close(
            private.private_weights_gib + private.wddm_vram_commit_gib,
            30.0,
        );
        close(private.private_weights_gib, 26.0);

        let mut ple = scan(30, 40, 0);
        ple.has_ple = true;
        ple.ple_bytes = 20 * GIB_BYTES;
        let ple_args = args(&[
            "-ngl=999",
            "--override-tensor=^per_layer_token_embd\\.weight$=CPU",
            "--load-mode=mmap",
        ]);
        let mapped = calculate(&ple_args, 30.0, 14 * 1024, Some(&ple), 0, None, true);
        close(mapped.vram_resident_gib, 10.0);
    }

    #[test]
    fn missing_scan_or_layer_count_never_drops_wddm_to_zero() {
        let missing = calculate(
            &args(&["-ngl", "999", "--load-mode", "none"]),
            30.0,
            14 * 1024,
            None,
            0,
            None,
            true,
        );
        close(missing.vram_resident_gib, 14.0);
        close(
            missing.private_weights_gib + missing.wddm_vram_commit_gib,
            30.0,
        );

        let mut no_layers = scan(30, 0, 26);
        no_layers.total_layers = 0;
        let known = calculate(
            &args(&[
                "-ngl",
                "999",
                "-ot",
                "\\.ffn_.*_exps\\.=CPU",
                "--load-mode",
                "none",
            ]),
            30.0,
            14 * 1024,
            Some(&no_layers),
            0,
            None,
            true,
        );
        close(known.vram_resident_gib, 4.0);
        close(known.private_weights_gib + known.wddm_vram_commit_gib, 30.0);
    }

    #[test]
    fn equals_forms_and_locked_modes_have_explicit_commit_semantics() {
        let cases = [
            ("--load-mode=none", false, false, 10.0),
            ("-lm=mlock", false, true, 10.0),
            ("--load-mode=mmap+mlock", true, true, 10.0),
            ("--load-mode=dio", false, false, 10.0),
            ("--load-mode=mmap", true, false, 0.0),
        ];
        for (mode, file_backed, locked, private) in cases {
            let charges = calculate(&args(&[mode]), 10.0, 0, None, 0, None, true);
            assert_eq!(charges.file_backed, file_backed, "{mode}");
            assert_eq!(charges.locked, locked, "{mode}");
            close(charges.private_weights_gib, private);
        }
        let replaced = replace_load_mode(&args(&["--load-mode=none", "-c", "32768"]), "mmap")
            .expect("equals form");
        assert_eq!(load_mode(&replaced), "mmap");
        assert!(replaced
            .windows(2)
            .any(|pair| pair[0] == "-c" && pair[1] == "32768"));
    }

    #[test]
    fn automatic_none_falls_back_but_explicit_none_is_left_for_the_guard() {
        let model = scan(30, 40, 0);
        let automatic = choose_mode(
            &args(&["--load-mode", "none"]),
            30.0,
            14 * 1024,
            Some(&model),
            0,
            None,
            true,
            20.0,
            0,
            false,
        );
        assert!(automatic.fell_back);
        assert_eq!(load_mode(&automatic.args), "mmap");
        close(automatic.none_need_gib, 33.5);
        close(automatic.mmap_need_gib, 17.5);

        let explicit = choose_mode(
            &args(&["--load-mode=none"]),
            30.0,
            14 * 1024,
            Some(&model),
            0,
            None,
            true,
            20.0,
            0,
            true,
        );
        assert!(!explicit.fell_back);
        assert_eq!(load_mode(&explicit.args), "none");
        assert!(explicit.charges.private_weights_gib > 0.0);
    }

    #[test]
    fn post_plan_offload_flags_restore_ngl_without_rewriting_explicit_none() {
        let help =
            "-ngl N\n-fit, --fit [on|off]\n-lm, --load-mode MODE\n-ot, --override-tensor PATTERN\n";
        let mut automatic = args(&["--fit", "off"]);
        let mut notes = Vec::new();
        normalize_offload_argv(&mut automatic, &mut notes, help, false);
        assert!(automatic
            .windows(2)
            .any(|pair| pair[0] == "-ngl" && pair[1] == "999"));
        assert_eq!(load_mode(&automatic), "mmap");

        let mut explicit = args(&["-ot", "\\.ffn_.*_exps\\.=CPU", "--load-mode=none"]);
        normalize_offload_argv(&mut explicit, &mut notes, help, true);
        assert!(explicit
            .windows(2)
            .any(|pair| pair[0] == "--fit" && pair[1] == "off"));
        assert!(explicit
            .windows(2)
            .any(|pair| pair[0] == "-ngl" && pair[1] == "999"));
        assert_eq!(load_mode(&explicit), "none");

        let mut auto_expert_none = args(&["-ot", "\\.ffn_.*_exps\\.=CPU", "--load-mode", "none"]);
        normalize_offload_argv(&mut auto_expert_none, &mut notes, help, false);
        assert_eq!(load_mode(&auto_expert_none), "none");
        assert!(auto_expert_none
            .windows(2)
            .any(|pair| pair[0] == "--fit" && pair[1] == "off"));
        assert!(auto_expert_none
            .windows(2)
            .any(|pair| pair[0] == "-ngl" && pair[1] == "999"));

        let mut auto_ple_none = args(&["-ot", "^per_layer_token_embd\\.weight$=CPU", "--load-mode", "none"]);
        normalize_offload_argv(&mut auto_ple_none, &mut notes, help, false);
        assert_eq!(load_mode(&auto_ple_none), "mmap");
    }

    #[test]
    fn final_cache_ram_overrides_are_validated_and_priced() {
        assert_eq!(
            final_cache_ram_mib(&args(&["--cache-ram=0"]), 8192).unwrap(),
            0
        );
        assert_eq!(
            final_cache_ram_mib(&args(&["-cram", "4096"]), 8192).unwrap(),
            4096
        );
        assert!(final_cache_ram_mib(&args(&["--cache-ram", "-1"]), 8192).is_err());
    }

    #[test]
    fn projector_bytes_and_asymmetric_kv_are_charged_only_where_needed() {
        let model = scan(8, 4, 0);
        let gpu_projector = calculate(
            &args(&["--mmproj", "projector.gguf", "--load-mode", "mmap"]),
            8.0,
            16 * 1024,
            Some(&model),
            GIB_BYTES,
            None,
            true,
        );
        close(gpu_projector.wddm_vram_commit_gib, 9.0);
        close(gpu_projector.private_aux_gib, 0.0);
        let cpu_projector = calculate(
            &args(&[
                "--mmproj",
                "projector.gguf",
                "--no-mmproj-offload",
                "--load-mode",
                "mmap",
            ]),
            8.0,
            16 * 1024,
            Some(&model),
            GIB_BYTES,
            None,
            true,
        );
        close(cpu_projector.wddm_vram_commit_gib, 8.0);
        close(cpu_projector.private_aux_gib, 1.0);

        let shape = gguf::KvShape {
            layers: 2,
            kv_heads: 2,
            key_len: 64,
            value_len: 64,
            interval: 1,
            trained_ctx: 32_768,
            ..Default::default()
        };
        let kv_args = args(&[
            "-c",
            "32768",
            "-ctk",
            "q8_0",
            "-ctv",
            "q4_0",
            "--fit",
            "off",
            "--load-mode",
            "none",
        ]);
        let charged = calculate(&kv_args, 8.0, 0, Some(&model), 0, Some(&shape), true);
        close(charged.kv_cache_gib, 0.012_695_312_5);
        let fit_covered = calculate(
            &args(&["-c", "32768", "-ctk", "q8_0", "-ctv", "q4_0", "--fit", "on"]),
            8.0,
            16 * 1024,
            Some(&model),
            0,
            Some(&shape),
            true,
        );
        close(fit_covered.kv_cache_gib, 0.0);
    }
}
