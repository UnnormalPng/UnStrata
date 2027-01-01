//! The card-budget offload block: the `-ot` pins for PLE / routed experts / looped models, the
//! all-layers-on-card `-ngl`, the hybrid checkpoint switch, and the `--fit` / `--load-mode` /
//! lazy-mode decisions that follow from whether an override was emitted. The retired `--no-mmap`
//! host-RAM loading choice is revived here through its modern successor `--load-mode`: the page's own vocabulary
//! (auto, none, mmap, mlock, mmap+mlock, dio) replaces the flag current llama.cpp builds removed.
use super::{first_named, push_gated, LaunchOverrides};
use crate::engine::gguf;
use crate::engine::moe_plan;
use crate::engine::ModelScan;

/// Block 2: the bounded hybrid checkpoint pair. The checkpoint count is capped and never zero (a
/// zero count would disable checkpointing entirely and let a drifted prefix stand), and the minimum
/// spacing is held inside the 512-1024 token band the engine's own page documents as sane: wide
/// enough that a checkpoint never lands mid attention-span, narrow enough that a rollback stays
/// cheap. Both are constants on purpose - the safe values are the release's decision, not a knob a
/// typo can zero out.
pub const HYBRID_CONTEXT_CHECKPOINTS: u64 = 2;
pub const HYBRID_CHECKPOINT_MIN_STEP: u64 = 768;

/// The load modes the engine page itself carries, verified live on build 13024. A word outside this
/// set is refused with a note, never passed: an unknown load mode is a launch that dies at parsing.
pub const LOAD_MODES: [&str; 6] = ["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"];
/// The lazy-mode words the page carries: on (read the tables from disk on demand), auto (on, but
/// only for tensors larger than 4 GiB), off (always resident).
pub const LAZY_MODES: [&str; 3] = ["auto", "on", "off"];

/// Whether one load mode maps the weights through the page cache. `auto`, `mmap` and `mmap+mlock`
/// map; `none`, `mlock` and `dio` read the weights whole into memory instead. Lazy reading requires
/// a mapping load, which is why the fold below exists.
fn mode_maps(mode: &str) -> bool {
    matches!(mode, "auto" | "mmap" | "mmap+mlock")
}

/// The offload block, from the parsed shard set and the live card budget - never from a model name.
/// Every `-ot` pin rides only when the tensor was actually parsed AND the footprint exceeds the live
/// VRAM room; a managed `-ot` split always emits one `--fit off`/`-fit off` (and `--load-mode mmap`
/// or `-lm mmap` when the page names it), so the server cannot guess a conflicting split.
///
/// Stage 9.7b: the run config's own numbers lead. `n_gpu_layers` replaces the all-layers auto number
/// when the config names one, `n_cpu_moe` rides only when the config names it, and an explicit `fit`
/// choice outranks the auto rule - while the `-ot` pins keep following the measured evidence.
#[allow(clippy::too_many_arguments)]
pub fn offload_block(
    args: &mut Vec<String>,
    notes: &mut Vec<String>,
    help: &str,
    scan: Option<&ModelScan>,
    over_vram: bool,
    vram_room_mib: u64,
    gpu_present: bool,
    footprint_bytes: u64,
    free_ram_bytes: u64,
    overrides: &LaunchOverrides,
) {
    let ot_flag = if moe_plan::help_supports(help.to_string(), "-ot".to_string()) {
        Some("-ot")
    } else if moe_plan::help_supports(help.to_string(), "--override-tensor".to_string()) {
        Some("--override-tensor")
    } else {
        None
    };
    let moe_cache_fit_active = args.iter().any(|arg| {
        arg.split('=').next().unwrap_or(arg) == "--moe-cache-fit"
    });
    let mut override_emitted = false;
    if let Some(scan) = scan {
        let mut ot_patterns: Vec<String> = Vec::new();
        if scan.has_ple && over_vram {
            if ot_flag.is_some() {
                ot_patterns.push(String::from("^per_layer_token_embd\\.weight$=CPU"));
                notes.push(String::from("PLE offload armed: per_layer_token_embd parsed from the shards and the footprint exceeds the live VRAM budget, so the table is pinned to CPU"));
            } else {
                notes.push(String::from("PLE detected but this binary names no --override-tensor, so the table cannot be pinned to CPU"));
            }
        }
        if scan.has_experts && over_vram {
            if ot_flag.is_some() {
                ot_patterns.push(String::from("\\.ffn_.*_exps\\.=CPU"));
                if moe_cache_fit_active {
                    notes.push(String::from("expert offload armed for --moe-cache-fit: routed-expert tensors are pinned to CPU via -ot \\.ffn_.*_exps\\.=CPU so --moe-cache-fit sizes the GPU cache from live free VRAM"));
                } else {
                    notes.push(String::from("expert offload armed: routed-expert tensors parsed from the shards and the footprint exceeds the live VRAM budget, so the experts fall to RAM"));
                }
            } else {
                notes.push(String::from("routed experts detected but this binary names no --override-tensor, so they cannot be moved to RAM"));
            }
        }
        if over_vram && gguf::is_loop_model(
            &scan.arch,
            scan.num_loops,
            scan.loop_count,
            scan.loop_start,
            scan.loop_end,
            &scan.recurrent_kv_cache_mode,
        ) {
            if let Some(pattern) = moe_plan::looped_moe_outer_first_offload(scan.loop_start, scan.loop_end, scan.total_layers) {
                if ot_flag.is_some() {
                    ot_patterns.push(pattern);
                    notes.push(String::from("looped-model offload armed: the outer non-looped blocks are pinned to CPU so the hot looped layers stay in VRAM"));
                } else {
                    notes.push(String::from("looped model detected but this binary names no --override-tensor, so the outer blocks cannot be moved to RAM"));
                }
            }
        }
        if let Some(flag) = ot_flag {
            if !ot_patterns.is_empty() {
                args.push(flag.to_string());
                args.push(ot_patterns.join(","));
                override_emitted = true;
            }
        }
    }
    // All layers on the card: with the `-ot` lines above, the listed tensors stay on CPU no matter
    // what `-ngl` says, and a model that fits keeps every byte on the card. The run config's own
    // layer count rides ahead of the auto number when it names one.
    let fit_off = override_emitted || moe_cache_fit_active || overrides.fit == Some(false);
    let fit_flag = first_named(help, &["--fit", "-fit"]);
    // All layers on the card only when --fit is off (or absent). On build 13024, passing an
    // explicit -ngl alongside --fit on disables auto-fitting and triggers CUDA OOM on large MoE.
    match overrides.n_gpu_layers {
        Some(v) => {
            push_gated(args, notes, help, "-ngl", Some(v.to_string()));
            if !fit_off && fit_flag.is_some() {
                notes.push(format!(
                    "-ngl {v} rides explicitly, which disables llama.cpp --fit auto-sizing on this build"
                ));
            }
        }
        None if fit_off || fit_flag.is_none() => {
            push_gated(args, notes, help, "-ngl", Some("999".to_string()));
        }
        None => {
            notes.push(String::from(
                "-ngl left unset so llama.cpp --fit can size layers to live VRAM",
            ));
        }
    }
    // Stage 9.7b: the MoE CPU-layer count rides only when the config names it; unset keeps the
    // server's own split.
    if let Some(v) = overrides.n_cpu_moe {
        push_gated(args, notes, help, "--n-cpu-moe", Some(v.to_string()));
    }
    if scan.is_some_and(|s| s.full_attention_interval > 1) {
        // Block 2: the hybrid layout (Gated DeltaNet + Attention families) checkpoints its context
        // so a slot can roll back to a clean boundary instead of recomputing a drifted prefix. Both
        // values are bounded and never zero: two checkpoints give the window a head and a tail
        // anchor, and the minimum spacing keeps checkpoints from landing inside one attention span.
        // Each rides only through the help gate, so a binary whose page never names the switch is
        // never handed it.
        push_gated(args, notes, help, "--ctx-checkpoints", Some(HYBRID_CONTEXT_CHECKPOINTS.to_string()));
        if let Some(flag) = first_named(help, &["--checkpoint-min-step", "-cms", "--checkpoint-every-n-tokens"]) {
            push_gated(args, notes, help, &flag, Some(HYBRID_CHECKPOINT_MIN_STEP.to_string()));
        }
    }
    // The fit switch: an explicitly managed -ot split always owns the launch, so the server's fit
    // must stand down even if a hand-edited config says fit=true. Otherwise the person's choice
    // leads; with no choice the server keeps its own default. Emit exactly one spelling, preferring
    // the long form when both are advertised and using -fit on short-only builds.
    if fit_off {
        if let Some(flag) = fit_flag.as_deref() {
            if let Some(at) = args.iter().position(|arg| arg == "--fit" || arg == "-fit") {
                if args.get(at + 1).map_or(true, |value| value != "off") {
                    if at + 1 < args.len() {
                        args[at + 1] = String::from("off");
                    } else {
                        args.push(String::from("off"));
                    }
                }
            } else {
                args.push(flag.to_string());
                args.push(String::from("off"));
            }
            if moe_cache_fit_active && !override_emitted {
                notes.push(format!("{flag} off rides: --moe-cache-fit owns the split"));
            } else {
                notes.push(format!("{flag} off rides: the host offload plan owns the split"));
            }
        } else {
            notes.push(String::from("--fit off was wanted but this binary never named -fit/--fit; the default stays"));
        }
    } else {
        if overrides.fit == Some(true) {
            if let Some(flag) = fit_flag.as_deref() {
                push_gated(args, notes, help, flag, Some(String::from("on")));
                notes.push(format!("{flag} on rides: the run config chose it"));
            }
        } else {
            notes.push(format!(
                "fit stays on: the footprint is {} MiB against {} MiB of live VRAM room{}, so no -ot override was emitted and the server keeps its own default",
                footprint_bytes / (1024 * 1024),
                vram_room_mib,
                if scan.is_none() { " (no parsed shard set)" } else { "" }
            ));
        }
    }
    // Keep idle slots warm for the raw external-agent proxy. This negative switch is emitted only
    // when this exact binary's help page advertises it; --cache-idle-slots alone is not enough.
    if moe_plan::help_supports(help.to_string(), "--no-cache-idle-slots".to_string())
        && !args.iter().any(|arg| {
            arg.split('=').next().unwrap_or(arg) == "--no-cache-idle-slots"
        })
    {
        args.push(String::from("--no-cache-idle-slots"));
        notes.push(String::from("--no-cache-idle-slots rides: external V1 inference keeps slot 0 warm"));
    }
    // P2-4: the fully-card-resident predicate. GPU presence is separate from free room: no GPU is
    // a CPU plan, while a present GPU with zero free MiB is an over-VRAM plan, not a resident one.
    let fully_vram_resident = gpu_present && scan.is_some() && !over_vram && !override_emitted;
    // The load-mode and lazy-mode block, the retired --no-mmap pin's modern successor.
    load_mode_block(args, notes, help, overrides, scan, over_vram, free_ram_bytes, fit_off, fully_vram_resident);
    // Direct callers of this block get the same final disk-cache wall as the full plan builder.
    super::strip_cache_disk_args(args);
}

/// The load-mode and lazy-mode block. Rules, in order:
/// 1. the run config's own `load_mode` rides first, gated on the page naming `--load-mode` and the
///    word being in the engine's own vocabulary (auto, none, mmap, mlock, mmap+mlock, dio);
/// 2. an offloaded load (an emitted `-ot`, or a fit-off choice) or the PLE path reads through the
///    map, so `mmap` rides when nothing else chose a mode - the retired pairing, kept;
/// 3. when the whole footprint fits the free system RAM and no mapping decision was made, the
///    weights are loaded whole with `--load-mode none` (no mmap, no mlock stall) - the modern successor of
///    the retired `--no-mmap`. A binary whose page never names `--load-mode` keeps the legacy
///    `--no-mmap` push, so an older engine still gets the legacy choice it understands. The automatic
///    host-RAM choice is skipped for a fully card-resident footprint (P2-4): weights that never live
///    in host RAM have no copy to load whole, so `mmap` - the server's own default behaviour - rides instead;
/// 4. `--lazy-mode` rides the config's own word when it names one, and `on` beside the PLE path
///    when nothing else chose. Lazy reading requires a mapping load, so an auto `on` under a
///    non-mapping mode folds to `off` with a note; an explicit user `on` rides with a verified
///    note (build 13024 was measured serving the pair, other builds may require mmap).
#[allow(clippy::too_many_arguments)]
fn load_mode_block(
    args: &mut Vec<String>,
    notes: &mut Vec<String>,
    help: &str,
    overrides: &LaunchOverrides,
    scan: Option<&ModelScan>,
    over_vram: bool,
    free_ram_bytes: u64,
    fit_off: bool,
    fully_vram_resident: bool,
) {
    let ple_active = scan.is_some_and(|s| s.has_ple && over_vram);
    let load_mode_flag = if moe_plan::help_supports(help.to_string(), "--load-mode".to_string()) {
        Some("--load-mode")
    } else if moe_plan::help_supports(help.to_string(), "-lm".to_string()) {
        Some("-lm")
    } else {
        None
    };
    let page_names_load_mode = load_mode_flag.is_some();
    let page_names_lazy = moe_plan::help_supports(help.to_string(), "--lazy-mode".to_string());
    // 1. The run config's own choice leads.
    let mut mode: Option<String> = None;
    if let Some(asked) = overrides.load_mode.as_deref() {
        let folded = asked.trim().to_ascii_lowercase();
        if !page_names_load_mode {
            notes.push(format!("load_mode {folded}: this binary's page never names --load-mode, so the choice is not passed"));
        } else if !LOAD_MODES.contains(&folded.as_str()) {
            notes.push(format!("load_mode {folded}: not one of {} - the choice is not passed", LOAD_MODES.join(", ")));
        } else {
            notes.push(format!("--load-mode {folded} rides: the run config chose it"));
            mode = Some(folded);
        }
    }
    let expert_offload_active = scan.is_some_and(|s| s.has_experts && over_vram);
    // Only the CPU-resident expert tensors need host RAM (non-expert weights live in VRAM).
    // Fall back to total_bytes when expert_bytes was not reported by the scan.
    let expert_ram_bytes = scan
        .map(|s| if s.expert_bytes > 0 { s.expert_bytes } else { s.total_bytes })
        .unwrap_or(0);
    let fits_free_ram_headroom = scan.is_some()
        && expert_ram_bytes.saturating_add(4u64 << 30) <= free_ram_bytes;
    // 2. The offloaded / PLE pairing. When CPU-offloaded MoE expert weights fit free RAM with
    // 4 GiB headroom, --load-mode none avoids mmap faults on expert reads (measured 53.3 t/s /
    // 790.2 t/s on build 13727). Tight RAM (e.g. 150+ GiB MoE > host RAM) and PLE-only paths keep mmap.
    if mode.is_none() && (fit_off || ple_active) && page_names_load_mode {
        if expert_offload_active && fits_free_ram_headroom {
            notes.push(String::from("--load-mode none rides: CPU-offloaded MoE expert weights fit free RAM with 4 GiB headroom, avoiding mmap faults on expert reads"));
            mode = Some(String::from("none"));
        } else {
            notes.push(String::from("--load-mode mmap rides: an offloaded load reads through the map"));
            mode = Some(String::from("mmap"));
        }
    }
    // 3. Automatic host-RAM loading: the retired --no-mmap's modern successor.
    let fits_free_ram = scan.is_some_and(|s| s.total_bytes <= free_ram_bytes);
    if mode.is_none() && !fit_off && !ple_active && fits_free_ram {
        if fully_vram_resident && overrides.load_mode.is_none() {
            // P2-4: a footprint that fits the card end to end never lives in host RAM - the -ngl
            // above puts every layer on the card and no -ot override spilled a tensor - so there is
            // no host-RAM copy to load whole. mmap keeps the file mapping the OS can page, which is
            // what the server's own default does. An explicit load_mode never reaches this arm:
            // rule 1 already rode a valid one, and a refused word keeps the old choice rather than a new guess.
            if page_names_load_mode {
                notes.push(String::from("--load-mode mmap rides: the footprint fits the card end to end, so no host-RAM copy exists to load whole"));
                mode = Some(String::from("mmap"));
            } else {
                notes.push(String::from("no automatic host-RAM load rides: the footprint fits the card end to end and this binary's page never named --load-mode"));
            }
        } else if page_names_load_mode {
            notes.push(String::from("--load-mode none rides: the whole footprint fits free RAM, avoiding mmap page faults without mlock load latency (measured 9.5s vs 28.1s on build 13024)"));
            mode = Some(String::from("none"));
        } else {
            // The legacy engine keeps the legacy spelling: a page that never names --load-mode is
            // an older build, and --no-mmap is the pin it understands.
            push_gated(args, notes, help, "--no-mmap", None);
        }
    }
    if let Some(m) = mode.as_deref() {
        if let Some(flag) = load_mode_flag {
            args.push(String::from(flag));
            args.push(String::from(m));
        }
    }
    // 4. The lazy word: the config's own when it names one, `on` beside the PLE path otherwise.
    let mut lazy: Option<String> = None;
    let mut user_named_lazy = false;
    if let Some(asked) = overrides.lazy_mode.as_deref() {
        let folded = asked.trim().to_ascii_lowercase();
        if !LAZY_MODES.contains(&folded.as_str()) {
            notes.push(format!("lazy_mode {folded}: not one of {} - the choice is not passed", LAZY_MODES.join(", ")));
        } else {
            user_named_lazy = true;
            lazy = Some(folded);
        }
    }
    if lazy.is_none() && ple_active && page_names_lazy {
        notes.push(String::from("--lazy-mode on rides with the PLE offload so the table stays lazy until a token asks for it"));
        lazy = Some(String::from("on"));
    }
    if lazy.as_deref() == Some("on") {
        let effective = mode.as_deref().unwrap_or("auto");
        if !mode_maps(effective) {
            if user_named_lazy {
                notes.push(String::from("--lazy-mode on rides the non-mapping load mode the config also chose: build 13024 was measured serving the pair, but other builds may require a mapping load"));
            } else {
                notes.push(format!("--lazy-mode on folded to off: the load mode {effective} does not map the weights, and lazy reading requires a map"));
                lazy = Some(String::from("off"));
            }
        }
    }
    if let Some(l) = lazy {
        if page_names_lazy {
            args.push(String::from("--lazy-mode"));
            args.push(l);
        } else {
            notes.push(format!("--lazy-mode {l}: this binary's page never named it, so it is not passed"));
        }
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;

    #[test]
    fn parsed_over_vram_tensors_emit_a_nonempty_override() {
        let scan = crate::engine::ModelScan {
            has_ple: true,
            ..Default::default()
        };
        let mut args = Vec::new();
        let mut notes = Vec::new();
        let overrides = LaunchOverrides::default();
        offload_block(
            &mut args,
            &mut notes,
            "  -ot, --override-tensor REGEX\n",
            Some(&scan),
            true,
            0,
            true,
            1024 * 1024,
            1024 * 1024 * 1024,
            &overrides,
        );
        assert!(args.windows(2).any(|pair| {
            pair[0] == "-ot" && pair[1].contains("per_layer_token_embd")
        }), "the parsed PLE tensor must be pinned instead of emitting an empty override: {args:?}");
        assert!(!args.iter().any(|arg| arg.is_empty()), "no empty argv value is emitted: {args:?}");
    }
}
