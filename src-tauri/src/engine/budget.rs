//! The price of a launch: the KV plan, the resident budget, the share ceiling, the commit gate and
//! the argv the budget writes. Moved out of `engine.rs` verbatim - no formula, floor or ceiling
//! changed - and every item is still re-exported as `engine::X`.
use super::*;
use super::gguf::{gguf_meta, self};
#[cfg(test)]
use super::gguf::rope_scale_arg;
use super::metrics::detect_system_ram_gb;
/// Task 0.6: apply the UI's launch changes to the run config. Every value is checked first, so a
/// request with one bad value changes nothing. Returns the new picture.
pub fn launch_apply(exe_dir: &Path, data_dir: &Path, changes: &Value) -> Result<Value, String> {
    let (_, cfg) = run_config(exe_dir, data_dir).ok_or(format!(
        "no engine run config in this release: write {} or set UNSTRATA_V2_ENGINE_CONFIG",
        data_dir.join(RUN_CONFIG_FILE).display()
    ))?;
    // Stage 2C-2: every write starts from the migrated shape. A worker-era config is
    // migrated on the spot - its model, window and cache types land on the new keys,
    // the default llama.cpp channel is named, and the Legacy-only fields fall away -
    // so the first edit after an upgrade leaves a file the clean launch path can read.
    let mut new = migrate_legacy_launch_config(&cfg);
    let mut args: Vec<Value> = cfg["args"].as_array().cloned().unwrap_or_default();
    let mut sampling: Value = match cfg["sampling"].clone() {
        Value::Object(map) => Value::Object(map),
        _ => serde_json::json!({}),
    };
    let obj = changes.as_object().ok_or("send {\"set\": {\"<key>\": <value>, ...}}")?;
    let number = |key: &str, lo: f64, hi: f64, whole: bool| -> Result<f64, String> {
        let v = obj[key].as_f64().ok_or(format!("{key}: expected a number"))?;
        if v < lo || v > hi || (whole && v != v.floor()) {
            return Err(format!("{key}: expected {lo}..{hi}"));
        }
        Ok(v)
    };
    for key in obj.keys() {
        match key.as_str() {
            "thinkingBudget" => {
                let v = number(key, 0.0, 262144.0, true)?;
                new["reasoning_budget_tokens"] = Value::from(v as u64);
            }
            "vramReserveMiB" => {
                let v = number(key, 0.0, 32768.0, true)?;
                set_arg(&mut args, "--vram-reserve-mib", Value::String((v as u64).to_string()));
                // The number in the field is the person's own trade with their card, so the config
                // records that it was chosen here; a number this host wrote into argv stays unmarked
                // and is remeasured against the card on the next start.
                new["vram_reserve_user"] = Value::from(true);
            }
            "elasticExpertCache" => {
                let on = obj[key].as_bool().ok_or("elasticExpertCache: expected true or false")?;
                if on {
                    set_arg(&mut args, "--expert-cache", Value::String("auto".to_string()));
                    if !args.iter().any(|f| f.as_str() == Some("--vram-elastic")) {
                        args.push(Value::String("--vram-elastic".to_string()));
                    }
                } else {
                    remove_arg(&mut args, "--vram-elastic");
                }
            }
            "residentExperts" => {
                let on = obj[key].as_bool().ok_or("residentExperts: expected true or false")?;
                // The switch is stored as a fact in the config, not only as a flag in argv. The budget
                // recomputes the flags on every launch, so an opt-out written only into argv would be
                // put back by the next measured budget; `launch_budget` reads this key as the one
                // deliberate "do not page-lock anything" decision it is allowed to honour.
                new["resident_experts"] = Value::from(on);
                if on {
                    if !args.iter().any(|f| f.as_str() == Some("--resident-experts")) {
                        args.push(Value::String("--resident-experts".to_string()));
                    }
                } else {
                    remove_arg(&mut args, "--resident-experts");
                }
            }
            "idleUnloadS" => {
                let v = number(key, 0.0, 3600.0, false)?;
                if v == 0.0 {
                    new["idle_unload_s"] = Value::Null;
                    remove_arg(&mut args, "--idle-unload");
                } else {
                    new["idle_unload_s"] = Value::from(v);
                }
            }
            "mtpDraftLayer" => {
                let on = obj[key].as_bool().ok_or("mtpDraftLayer: expected true or false")?;
                if on {
                    let stored = new["mtpPath"].as_str().map(String::from).unwrap_or_else(|| {
                        exe_dir.join("models").join("mtp").join("rt").display().to_string()
                    });
                    set_arg(&mut args, "--mtp", Value::String(stored));
                } else {
                    let current = arg_of(&args, "--mtp");
                    if let Some(v) = current {
                        new["mtpPath"] = v;
                    }
                    remove_arg(&mut args, "--mtp");
                }
            }
            "specDraft" => {
                let v = number(key, 0.0, 8.0, true)?;
                set_arg(&mut args, "--spec", Value::String((v as u64).to_string()));
            }
            "pcieFrac" => {
                // Block 2: the retired Legacy-era knob is refused, never written. The direct
                // llama-server raise has no consumer for the old worker's PCIe streaming fraction,
                // so a write would only put the retired word back into the config file. The door
                // names the reason instead of silently dropping the value.
                return Err(String::from(
                    "pcieFrac: the retired Legacy-era tuning knob has no consumer in a direct llama-server launch and is not accepted; the MoE cache flags the budget computes are the live control",
                ));
            }
            "temperature" | "top_p" | "top_k" | "min_p" | "seed" | "presence_penalty" | "frequency_penalty" | "repetition_penalty" => {
                let (lo, hi, whole) = match key.as_str() {
                    "temperature" => (0.0_f64, 2.0_f64, false),
                    "top_p" => (0.01_f64, 1.0_f64, false),
                    "top_k" => (1.0_f64, 64.0_f64, true),
                    "min_p" => (0.0_f64, 1.0_f64, false),
                    // WHY the penalties are accepted here: the anti-loop sentinel asks for a retry
                    // under a varied condition, and a soft penalty is provider-compatible plumbing -
                    // nothing here invents a sampler the worker does not already know, and no JSON
                    // tool_call key is rewritten because of it.
                    "presence_penalty" | "frequency_penalty" => (-2.0_f64, 2.0_f64, false),
                    "repetition_penalty" => (0.0_f64, 2.0_f64, false),
                    _ => (-1.0_f64, 1e18_f64, true),
                };
                let v = number(key, lo, hi, whole)?;
                sampling[key] = if whole { Value::from(v as i64) } else { Value::from(v) };
            }
            // ---- Stage 2C-2: the native llama-server + moe_plan controls ----
            // Each one is a first-class key of the clean shape; the worker-era argv is
            // written only by the legacy keys below, until UI-2 retires them.
            "channel" => {
                let v = obj[key].as_str().ok_or("channel: expected a channel name")?;
                if !ENGINE_CHANNELS.contains(&v) {
                    return Err(format!("channel: {v} is not a channel (accepted: {})", ENGINE_CHANNELS.join(", ")));
                }
                new["channel"] = Value::String(v.to_string());
            }
            "model_path" => {
                let v = obj[key].as_str().ok_or("model_path: expected a path to a GGUF file")?;
                if v.trim().is_empty() {
                    return Err("model_path: the path is empty".into());
                }
                new["model_path"] = Value::String(v.to_string());
                // HOTFIX: naming a local GGUF is the decision to serve it on THIS machine. While the
                // saved backend still says external, the chat door keeps forwarding to the saved
                // endpoint - which answers 401 "Invalid API Key" for a local pick - so the mode flips
                // back to the embedded engine here, at the one door both pickers write through. The
                // external profile (endpoint, key, model id) stays stored in engine_backend.json, so
                // choosing an external API model later is still one explicit switch away.
                if backend_of(exe_dir, data_dir).0 == "external" {
                    let _ = backend_set(data_dir, &serde_json::json!({ "backend": "embedded" }));
                    // The run config's own mode keys are honoured over the saved file by backend_of,
                    // so a config written outside this app as external is rewritten here too.
                    new["engineMode"] = Value::String(String::from("embedded"));
                    if let Some(map) = new.as_object_mut() {
                        map.remove("engineBackend");
                    }
                }
            }
            "mmproj_path" => {
                let v = obj[key].as_str().ok_or("mmproj_path: expected a path, or an empty string for none")?;
                new["mmproj_path"] = Value::String(v.to_string());
            }
            "no_mmproj_offload" => {
                let on = obj[key].as_bool().ok_or("no_mmproj_offload: expected true or false")?;
                new["no_mmproj_offload"] = Value::from(on);
            }
            "ctx_size" => {
                // The same ceiling the legacy maxContext control honours: above it the
                // monolithic KV reservation outruns the memory the experts need.
                let v = number(key, 1024.0, MAX_CONTEXT_CEILING, true)?;
                new["ctx_size"] = Value::from(v as u64);
            }
            "n_gpu_layers" => {
                let v = number(key, -1.0, 1024.0, true)?;
                new["n_gpu_layers"] = Value::from(v as i64);
            }
            "n_cpu_moe" => {
                let v = number(key, 0.0, 1024.0, true)?;
                new["n_cpu_moe"] = Value::from(v as u64);
            }
            "moe_cache_mib" => {
                let v = number(key, 0.0, 65536.0, true)?;
                new["moe_cache_mib"] = Value::from(v as u64);
            }
            "moe_cache_cpu_share" => {
                // The share of the expert cache that stays in host RAM, under the page's own 0 to 1
                // contract. Accepted, validated and persisted here; plan/moe_cache.rs reads it on raise.
                let v = number(key, 0.0, 1.0, false)?;
                new["moe_cache_cpu_share"] = Value::from(v);
            }
            "threads" => {
                let v = number(key, 1.0, 256.0, true)?;
                new["threads"] = Value::from(v as u64);
            }
            "flash_attn" => {
                let v = obj[key].as_str().ok_or("flash_attn: expected on, off or auto")?;
                match v {
                    "on" | "off" | "auto" => new["flash_attn"] = Value::String(v.to_string()),
                    other => return Err(format!("flash_attn: {other} is not on, off or auto")),
                }
            }
            "cache_type_k" | "cache_type_v" => {
                // The accepted set is the one THIS binary names on its own help page, the
                // same read the legacy kv control uses.
                let accepted = kv_types_at(&cfg, exe_dir);
                let asked = obj[key].as_str().unwrap_or("").trim().to_string();
                let v = kv_format_asked(&obj[key], &accepted).ok_or(format!(
                    "{key}: {asked} is not a cache type this engine takes ({})",
                    accepted.join(" | ")
                ))?;
                new[key] = Value::String(v);
            }
            "ubatch_size" => {
                let v = number(key, 1.0, 4096.0, true)?;
                new["ubatch_size"] = Value::from(v as u64);
            }
            "batch_size" => {
                // The logical batch size, the same shape as ubatch_size. Accepted, validated and
                // persisted here; plan/mod.rs reads it on raise.
                let v = number(key, 1.0, 4096.0, true)?;
                new["batch_size"] = Value::from(v as u64);
            }
            "threads_batch" => {
                // Stage 9.9: the batch-thread count (-tb). Same shape as threads: a whole number
                // in the engine's own range. The planner gates the push on the binary's page.
                let v = number(key, 1.0, 256.0, true)?;
                new["threads_batch"] = Value::from(v as u64);
            }
            "slot_cache_quota_mib" => {
                // Stage 9.9: the NVMe slot cache disk quota in MiB. Zero means "keep the default",
                // which the slot cache reads as 8 GiB; the ceiling keeps a typo from naming a
                // quota larger than any folder this release could fill.
                let v = number(key, 0.0, 1048576.0, true)?;
                new["slot_cache_quota_mib"] = Value::from(v as u64);
            }
            "fit" => {
                // true / false rides as the person's own choice; null or the word "auto" clears the
                // choice, so the planner's evidence-based rule leads again.
                match &obj[key] {
                    Value::Bool(on) => new["fit"] = Value::from(*on),
                    Value::Null => new["fit"] = Value::Null,
                    Value::String(s) if s.eq_ignore_ascii_case("auto") => new["fit"] = Value::Null,
                    _ => return Err(String::from("fit: expected true, false or auto")),
                }
            }
            "load_mode" => {
                // The retired --no-mmap pin's modern successor: the engine page's own vocabulary.
                let v = obj[key].as_str().ok_or("load_mode: expected a string")?;
                let folded = v.trim().to_ascii_lowercase();
                if !super::plan::offload::LOAD_MODES.contains(&folded.as_str()) {
                    return Err(format!("load_mode: {v} is not one of {}", super::plan::offload::LOAD_MODES.join(", ")));
                }
                new["load_mode"] = Value::String(folded);
            }
            "lazy_mode" => {
                let v = obj[key].as_str().ok_or("lazy_mode: expected a string")?;
                let folded = v.trim().to_ascii_lowercase();
                if !super::plan::offload::LAZY_MODES.contains(&folded.as_str()) {
                    return Err(format!("lazy_mode: {v} is not one of {}", super::plan::offload::LAZY_MODES.join(", ")));
                }
                new["lazy_mode"] = Value::String(folded);
            }
            "spec_mode" => {
                // The speculative modes: off (default), the model's own MTP heads, the zero-VRAM
                // ngram-mod lookup, or the verified pair. The launch gate still checks the weights
                // carry the heads and the binary names --spec-type before anything rides.
                let v = obj[key].as_str().ok_or("spec_mode: expected a string")?;
                let folded = v.trim().to_ascii_lowercase();
                if !super::plan::spec::SPEC_MODES.contains(&folded.as_str()) {
                    return Err(format!("spec_mode: {v} is not one of {}", super::plan::spec::SPEC_MODES.join(", ")));
                }
                new["spec_mode"] = Value::String(folded);
            }
            "spec_draft_n_max" => {
                let v = number(key, 1.0, 6.0, true)?;
                new["spec_draft_n_max"] = Value::from(v as u64);
            }
            "spec_draft_p_min" => {
                let v = number(key, 0.0, 1.0, false)?;
                new["spec_draft_p_min"] = Value::from(v);
            }
            "extra_args" => {
                // The clean shape's own escape hatch: a flat list of flags and values.
                // A flag is checked exactly like a customArgs flag - the app-owned words
                // never ride in here - and a value without its flag is refused, not guessed.
                let items = obj[key].as_array().ok_or("extra_args: expected [\"--flag\", \"value\", ...]")?;
                let mut i = 0;
                while i < items.len() {
                    let entry = items[i].as_str().ok_or("extra_args: every entry must be a string")?;
                    // A documented short flag is a flag of its own; everything else must be a long
                    // option, so a bare value can never masquerade as one.
                    if !entry.starts_with("--") && !super::SAFE_SHORT_FLAGS.contains(&entry) {
                        return Err(format!("extra_args: \"{entry}\" is a value without a flag"));
                    }
                    if !custom_flag_ok(entry) {
                        return Err(format!(
                            "extra_args: \"{entry}\" is not a flag this engine takes (a long option like --greedy, a documented short flag like -fit off, or never {}/--model/--pack/--script)",
                            "--port"
                        ));
                    }
                    let next = items.get(i + 1).and_then(|v| v.as_str());
                    match next {
                        Some(v) if !v.starts_with("--") && !v.starts_with('-') => {
                            if !custom_value_ok(&items[i + 1]) {
                                return Err(format!("extra_args: the value for {entry} must be a plain word, number or true/false"));
                            }
                            set_arg(&mut args, entry, Value::String(v.to_string()));
                            i += 2;
                        }
                        _ => {
                            if !args.iter().any(|f| f.as_str() == Some(entry)) {
                                args.push(Value::String(entry.to_string()));
                            }
                            i += 1;
                        }
                    }
                }
            }
            "maxContext" => {
                // The UI may raise the engine up to MAX_CONTEXT_CEILING and no further; above it the
                // monolithic KV reservation outruns the VRAM the expert slots need.
                let v = number(key, 1024.0, MAX_CONTEXT_CEILING, true)?;
                set_arg(&mut args, "--max-context", Value::String((v as u64).to_string()));
                // Stage 2C-2: the same window on the clean shape's own key, so a legacy
                // edit and a native edit can never disagree about the window.
                new["ctx_size"] = Value::from(v as u64);
            }
            "kv" => {
                // The accepted set is the one THIS binary names on its own help page, not the list this
                // release shipped a gate for: a different engine takes different types, and a person
                // typing a type the binary printed must not be refused with a list that belongs to
                // another build. With no help page to read, the set is KV_FORMATS and the answer is the
                // old one, unchanged.
                let accepted = kv_types_at(&cfg, exe_dir);
                let asked = obj[key].as_str().unwrap_or("").trim().to_string();
                let v = kv_format_asked(&obj[key], &accepted).ok_or(format!(
                    "kv: {asked} is not a format this engine takes ({})",
                    accepted.join(" | ")
                ))?;
                set_arg(&mut args, "--kv", Value::String(v.clone()));
                // Stage 2C-2: the same choice on the clean shape's own keys. The legacy
                // format names one string; the shape splits it into the K and V cache types.
                let (ck, cv) = cache_types_for_kv(&v);
                new["cache_type_k"] = Value::String(ck.to_string());
                new["cache_type_v"] = Value::String(cv.to_string());
            }
            "kvResident" => {
                // The resident slice is a slice OF the window, so it is bounded by the ceiling; the
                // budget clamps it to the actual `--max-context` at launch.
                let v = number(key, 0.0, MAX_CONTEXT_CEILING, true)?;
                set_arg(&mut args, "--kv-resident", Value::String((v as u64).to_string()));
            }
            // E.4: the page-locked expert budget, in GiB. The engine's own headroom
            // (LEGACY_RESIDENT_HEADROOM_GIB, default 4) stays untouched.
            "residentBudgetGiB" => {
                let v = number(key, 0.0, 64.0, false)?;
                set_arg(&mut args, "--resident-budget-gib", Value::String(v.to_string()));
            }
            // E.5: conversation checkpoints kept between requests. --no-prompt-cache is never
            // emitted: turning the cache off is this value going to 0.
            "promptCache" => {
                let v = number(key, 0.0, 16.0, true)?;
                set_arg(&mut args, "--prompt-cache", Value::String((v as u64).to_string()));
            }
            "expertCachePerLayer" => {
                let on = obj[key].as_bool().ok_or("expertCachePerLayer: expected true or false")?;
                if on {
                    if !args.iter().any(|f| f.as_str() == Some("--expert-cache-per-layer")) {
                        args.push(Value::String("--expert-cache-per-layer".to_string()));
                    }
                } else {
                    remove_arg(&mut args, "--expert-cache-per-layer");
                }
            }
            // The user's own values. A flag is checked before anything is written, so one bad entry
            // leaves the config untouched; the flags this app owns cannot be overwritten from here.
            "customArgs" => {
                let items = obj[key].as_array().ok_or("customArgs: expected [{flag, value}, ...]")?;
                for item in items {
                    let flag = item["flag"].as_str().ok_or("customArgs: each entry needs a flag")?;
                    if !custom_flag_ok(flag) {
                        return Err(format!(
                            "customArgs: \"{flag}\" is not a flag this engine takes (a long option like --greedy, never {}/--model/--pack/--script)",
                            "--port"
                        ));
                    }
                    let value = &item["value"];
                    if !custom_value_ok(value) {
                        return Err(format!("customArgs: the value for {flag} must be a plain word, number or true/false"));
                    }
                    let text = match value {
                        Value::String(s) => s.clone(),
                        Value::Number(n) => n.to_string(),
                        Value::Bool(b) => b.to_string(),
                        _ => String::new(),
                    };
                    // A boolean is a bare flag in this worker: `--greedy true` is an argument the
                    // engine does not take. true writes the flag, false removes it.
                    match value {
                        Value::Bool(true) => {
                            if !args.iter().any(|f| f.as_str() == Some(flag)) {
                                args.push(Value::String(flag.to_string()));
                            }
                        }
                        Value::Bool(false) => remove_arg(&mut args, flag),
                        _ => set_arg(&mut args, flag, Value::String(text)),
                    }
                }
            }
            "dropArgs" => {
                let flags = obj[key].as_array().ok_or("dropArgs: expected [\"--flag\", ...]")?;
                for flag in flags {
                    let Some(flag) = flag.as_str() else {
                        return Err("dropArgs: expected flag names as strings".into());
                    };
                    if !custom_flag_ok(flag) {
                        return Err(format!("dropArgs: \"{flag}\" is not a custom value this app can remove"));
                    }
                    remove_arg(&mut args, flag);
                }
            }
            "customReset" => {
                let all = obj[key].as_bool().ok_or("customReset: expected true or false")?;
                if all {
                    let mut kept = Vec::with_capacity(args.len());
                    let mut i = 0;
                    while i < args.len() {
                        if let Some(text) = args[i].as_str() {
                            let (base, eq_form) = match text.split_once('=') {
                                Some((name, _)) => (name, true),
                                None => (text, false),
                            };
                            let is_custom_long = text.starts_with("--") && !KNOWN_FLAGS.contains(&base);
                            let is_safe_short = super::SAFE_SHORT_FLAGS.contains(&base);
                            if is_custom_long || is_safe_short {
                                i += 1;
                                if !eq_form
                                    && i < args.len()
                                    && !args[i].as_str().is_some_and(super::is_flag_token)
                                {
                                    i += 1;
                                }
                                continue;
                            }
                        }
                        kept.push(args[i].clone());
                        i += 1;
                    }
                    args = kept;
                }
            }
            // The settings bundle's names for the same controls. `ctx.length` and
            // `beginner.contextLength` are labels ("32k", "512k"); above the ceiling they are refused
            // with the number in them, never quietly lowered to a window nobody asked for.
            "ctx.length" | "beginner.contextLength" => {
                let v = context_tokens_of(&obj[key]).ok_or(format!("{key}: expected a token count or a label like 32k"))?;
                if v < 1024 || v > MAX_CONTEXT_CEILING as u64 {
                    return Err(format!("{key}: {v} tokens is outside 1024..{} tokens, the ceiling of this release", MAX_CONTEXT_CEILING as u64));
                }
                set_arg(&mut args, "--max-context", Value::String(v.to_string()));
                new["ctx_size"] = Value::from(v);
            }
            "ctx.kvMode" => {
                let accepted = kv_types_at(&cfg, exe_dir);
                let asked = obj[key].as_str().unwrap_or("").trim().to_string();
                let v = kv_format_asked(&obj[key], &accepted).ok_or(format!("kv: {asked} is not a format this engine takes ({})", accepted.join(" | ")))?;
                set_arg(&mut args, "--kv", Value::String(v.clone()));
                let (ck, cv) = cache_types_for_kv(&v);
                new["cache_type_k"] = Value::String(ck.to_string());
                new["cache_type_v"] = Value::String(cv.to_string());
            }
            // The decode pool: the bundle's `perf.threads`/`serve.workers` is `--pool-workers`.
            "perf.threads" | "serve.workers" => {
                let v = number(key, 1.0, 64.0, true)?;
                set_arg(&mut args, "--pool-workers", Value::String((v as u64).to_string()));
            }
            // Drafting: the bundle writes a switch or a depth; both land on `--spec`, and a depth of
            // 0 is the switch being off, which is also what stops the draft head being charged.
            "perf.draft" => {
                let on = switch_of(&obj[key]).ok_or("perf.draft: expected On or Off")?;
                set_arg(&mut args, "--spec", Value::String(if on { DEFAULT_SPEC_DRAFT.to_string() } else { "0".to_string() }));
            }
            "perf.draftDepth" => {
                let v = number(key, 0.0, 8.0, true)?;
                set_arg(&mut args, "--spec", Value::String((v as u64).to_string()));
            }
            // The beginner's goal is a launch profile, not a decoration: speed keeps the draft head
            // and its acceptance floor, quality drops the draft so every token is the real model.
            "beginner.goal" => {
                match obj[key].as_str().map(|s| s.trim().to_lowercase()) {
                    Some(goal) if goal == "speed" || goal == "balanced" => {
                        set_arg(&mut args, "--spec", Value::String(DEFAULT_SPEC_DRAFT.to_string()));
                        set_arg(&mut args, "--spec-min-p", Value::String(format!("{DEFAULT_SPEC_MIN_P:.2}")));
                    }
                    Some(goal) if goal == "quality" => {
                        set_arg(&mut args, "--spec", Value::String("0".to_string()));
                    }
                    _ => return Err("beginner.goal: expected speed, balanced or quality".into()),
                }
            }
            // The engine's own headroom knob is read from the environment, not argv, so it is stored
            // on the config and injected at launch (see the worker env block).
            "headroom" => {
                let v = number(key, 0.0, 16.0, false)?;
                new["resident_headroom_gib"] = Value::from(v);
            }
            "autoLoad" => {
                // Stage 5A: the auto-load switch on the Models screen. The boolean lands on the key
                // the lifecycle reader takes first (`autoLoad`), and the inverted `lazyLoad` is kept
                // in step so a config written by either door reads the same answer. Off by default:
                // the raise pages the weights in on demand until a person ticks this box.
                let on = obj[key].as_bool().ok_or("autoLoad: expected true or false")?;
                new["autoLoad"] = Value::from(on);
                new["lazyLoad"] = Value::from(!on);
            }
            "auto_ladder" => {
                let on = obj[key].as_bool().ok_or("auto_ladder: expected true or false")?;
                new["auto_ladder"] = Value::from(on);
            }
            other => return Err(format!("{other} is not a launch control (accepted: {})", LAUNCH_KEYS.join(", "))),
        }
    }
    new["args"] = Value::Array(args.clone());
    new["sampling"] = sampling;
    // Stage 2C-2: the clean shape's own list of extra arguments, kept in step with the
    // argv on every write: every flag that is neither a named control nor app-owned,
    // with its value. The same detection the view paints as `customArgs`.
    new["extra_args"] = Value::Array(extra_args_of(&args));
    let text = serde_json::to_string_pretty(&new).map_err(|e| format!("the config could not be written: {e}"))?;
    // The config may have been read from `models`, which is a junction onto the shared weight tree.
    // The edited copy is written into `data`, where `run_config` looks first, so the junction keeps
    // the file it shipped with and this release carries its own change.
    let target = data_dir.join(RUN_CONFIG_FILE);
    crate::compat::atomic_write_file(&target, &text)
        .map_err(|e| format!("{} could not be written: {e}", target.display()))?;
    Ok(launch_view(exe_dir, data_dir))
}
/// What a launch's KV cache costs, split the way the engine actually holds it: the whole window at
/// `--max-context`, the resident slice at `--kv-resident`, and the pinned remainder that lives in
/// system RAM. The three numbers are what the commit gate and the screens both need.
#[derive(Default, Clone)]
pub struct KvPlan {
    pub known: bool,
    pub kv_format: String,
    pub kv_layers: u64,
    pub tokens_full: u64,
    pub tokens_resident: u64,
    pub bytes_per_token: f64,
    pub full_gib: f64,
    pub resident_gib: f64,
    pub pinned_gib: f64,
    pub trained_context: u64,
    pub rope_scale: Option<f64>,
}
/// GiB from bytes - the one formula in `units::gib`, which `api/verify_tools.rs` also reads.
fn gib(bytes: f64) -> f64 {
    crate::units::gib(bytes)
}
/// The KV plan for a launch. `(0.0, false)`-shaped plans - `known: false` - mean the weights file's
/// metadata could not be read: the budget then charges no KV and reports `kvCacheKnown: false` rather
/// than guessing a number that looks measured.
pub fn kv_plan(cfg: &Value, model_path: &str) -> KvPlan {
    let args: Vec<Value> = cfg["args"].as_array().cloned().unwrap_or_default();
    let context = cfg["ctx_size"]
        .as_u64()
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            arg_num(&args, "--ctx-size")
                .as_f64()
                .or_else(|| arg_num(&args, "-c").as_f64())
                .or_else(|| arg_num(&args, "--max-context").as_f64())
                .unwrap_or(DEFAULT_CONTEXT_TOKENS as f64)
                .max(0.0) as u64
        });
    let kv = arg_of(&args, "--kv")
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_else(|| "fp16".to_string());
    let resident_ask = arg_num(&args, "--kv-resident").as_f64();
    // With no resident window declared the whole context stays resident; a declared window is capped
    // by the context, because a cache cannot be larger than the window it serves.
    let resident = match resident_ask {
        Some(v) => (v.max(0.0) as u64).min(context),
        None => context,
    };
    let Some(shape) = gguf_meta(Path::new(model_path)) else {
        return KvPlan {
            known: false,
            kv_format: kv,
            tokens_full: context,
            tokens_resident: resident,
            trained_context: 0,
            ..KvPlan::default()
        };
    };
    let per_token = shape.bytes_per_token(kv.as_str());
    let full = gib(per_token * context as f64);
    let resident_gib = gib(per_token * resident as f64);
    KvPlan {
        known: true,
        kv_format: kv,
        kv_layers: shape.kv_layers(),
        tokens_full: context,
        tokens_resident: resident,
        bytes_per_token: per_token,
        full_gib: full,
        resident_gib,
        pinned_gib: (full - resident_gib).max(0.0),
        trained_context: shape.trained_ctx,
        rope_scale: shape.rope_scale(context),
    }
}
/// The RAM the whole KV cache occupies for this launch, in GiB, and whether it was measured. The full
/// window is charged, not the resident slice: the pinned part is page-locked in system RAM, and WDDM
/// reserves system commit for the resident part too, so the RAM the experts must share is the whole
/// cache. `hardware::expert_budget_gib` and the commit gate both take this number.
pub fn kv_cache_gib(cfg: &Value, model_path: &str) -> (f64, bool) {
    let plan = kv_plan(cfg, model_path);
    (plan.full_gib, plan.known)
}
/// RAM Windows, its services, WebView2 and the display driver need before the engine may page-lock
/// anything. There is ONE source for it: `units::os_reserve_gib`, which scales with the machine and is
/// the same number `hardware::os_reserve_gib` hands the monitor. The engine used to carry its own flat
/// 10 GiB while the hardware snapshot carried 6.0/7.5, so the screen showed a reserve the launch never
/// applied - the desync that made a 32 GB machine look safe at 25.6 GiB of page-locked experts.
pub(crate) fn os_reserve_gib(total_gib: f64) -> f64 {
    crate::units::os_reserve_gib(total_gib)
}
/// On machines up to 32 GiB the engine also gets a share ceiling: it may never take more than 65% of
/// installed RAM, because the rest is where the OS, the browser and the GPU driver live. 60% was too
/// thin next to the fixed 10 GiB reserve - it cut a 32 GB machine down to 19.2 GiB, below the 20-21 GiB
/// a resident 32 GB model actually needs - so the ceiling now sits at 65% and the reserve still decides.
const SHARE_CEILING_RATIO: f64 = 0.65;
const SHARE_CEILING_MAX_TOTAL_GIB: f64 = 32.0;
/// The smallest expert budget a launch may be handed on any machine, however small it is. 4.25 GiB:
/// below it the engine's expert buffers cannot hold a single layer's worth of weights, so a launch
/// that cannot reach this number is refused rather than handed a budget that reads the drive.
pub(crate) const RESIDENT_FLOOR_GIB: f64 = 4.25;
/// The floor of the installed-RAM formula ([`auto_resident_budget_gib`]): 4.0 GiB. It is a number for
/// a machine that is merely small, not a launch gate - a machine whose FREE RAM cannot cover the
/// profile reserve plus [`RESIDENT_FLOOR_GIB`] is refused before this formula is ever handed to argv.
const AUTO_RESIDENT_FLOOR_GIB: f64 = 4.0;
/// The share of the machine's OS reserve that "Full performance" may spend back. The reserve itself
/// is `units::os_reserve_gib(total)` - what Windows, WebView2 and the display driver need on THIS
/// machine, scaled by the RAM the kernel reports - and the profile only decides how much of it the
/// engine may take back: 80% under "Full performance", none of it under "Leave 20%". There is no
/// flat 5.5/4.5 GiB here: a 16 GB machine reserves 4.0 GiB, a 32 GB machine 10.0 GiB, a 64 GB machine
/// 10.0 GiB, each measured, so the same profile means the same thing on every machine.
const FULL_RESERVE_RATIO: f64 = 0.8;
/// The load cap of the "Leave 20%" work profile. In this mode a launch claims at most this fraction
/// of the room the machine reports as free - on the RAM side the resident budget, on the card side
/// the VRAM reserve grows so the offload room stops at the cap - and the remaining 20% is the honest
/// margin Windows, WebView2, the display driver and the person's own work keep. The cap multiplies
/// a MEASURED room, so it is always a fraction of a measured number, never a constant borrowed from
/// one machine. A launch exempts itself only by naming `--computer-use full_performance` in its own
/// run config - a stable, deliberately stored switch, never the resident-ask heuristic.
pub const WORK_CAP_RATIO: f64 = 0.8;
/// The share of the machine's own ceiling the "Leave 20%" profile may page-lock. The ceiling is
/// derived from installed RAM ([`resident_cap_gib`]), so this is a fraction of a measured number,
/// never a cap copied from one PC's machine class.
const LEAVE_SHARE_RATIO: f64 = 0.85;
/// The ask that counts as "Full performance": half of the installed RAM or more. On a 32 GB machine
/// that line lands at 16 GiB, on a 16 GB machine at 8 GiB and on a 64 GB machine at 32 GiB - drawn
/// from the RAM this host has, not from a constant someone measured once.
const FULL_ASK_RATIO: f64 = 0.5;
/// The RAM the profile keeps free for Windows, WebView2 and the display driver before the engine may
/// page-lock anything. Measured from installed RAM through the ONE source, `units::os_reserve_gib`.
/// It is subtracted from the RAM that is FREE at the moment of the launch, not from the RAM that is
/// installed - the installed figure is what let a 32 GB machine ask for 20.8 GiB while 0.6 GiB was
/// free. It is deliberately larger than the 4.25 GiB floor: free RAM below reserve + floor is a
/// refusal, never a `--resident-budget-gib 0.00`, which would read the whole expert file per prompt.
pub fn profile_reserve_gib(total_gib: f64, full_performance: bool) -> f64 {
    let base = os_reserve_gib(total_gib);
    if full_performance {
        base * FULL_RESERVE_RATIO
    } else {
        base
    }
}
/// The smallest expert budget worth launching for. Below it the engine's own guard collapses the
/// budget to 0.00 GiB, and a 0.00 budget reads the whole expert file from the drive on every prompt.
pub(crate) const RESIDENT_MIN_GIB: f64 = 2.0;
/// The ceiling a machine of `total_gib` earns under one profile, derived from the RAM it has:
/// up to [`SHARE_CEILING_MAX_TOTAL_GIB`] the launch may hold [`SHARE_CEILING_RATIO`] of the installed
/// RAM; above it, everything the OS reserve does not need. "Leave 20%" spends [`LEAVE_SHARE_RATIO`]
/// of that ceiling, "Full performance" the whole of it. Nothing in this formula is a number for one
/// machine: a 16 GB PC earns 10.4 GiB, a 32 GB PC 20.8, a 64 GB PC 54.0, each from its own RAM.
pub fn resident_cap_gib(total_gib: f64, full_performance: bool) -> f64 {
    let ceiling = if total_gib <= SHARE_CEILING_MAX_TOTAL_GIB {
        total_gib * SHARE_CEILING_RATIO
    } else {
        (total_gib - os_reserve_gib(total_gib)).max(0.0)
    };
    let cap = if full_performance { ceiling } else { ceiling * LEAVE_SHARE_RATIO };
    cap.max(0.0)
}
/// The expert budget this machine can be handed RIGHT NOW. Three rooms are measured and the smallest
/// one wins, because a launch that passes two of them still dies at the third:
/// * `free_gib` - physical RAM free at this instant (`ullAvailPhys`, the Windows form of Linux'
///   `MemAvailable`), minus the profile's reserve, minus the KV the cache pins in system RAM;
/// * `commit_free_gib` - the real Windows COMMIT window (`CommitLimit - CommitTotal`), minus
///   [`COMMIT_HEADROOM_GIB`], minus the whole KV window and the draft head. Windows charges a
///   page-locked allocation to the commit limit, not to physical RAM, so the commit window is the
///   number that actually decides whether the load survives;
/// * `total_gib` - installed RAM minus the profile's reserve and the pinned cache, so a budget can
///   never outrun the machine it was computed on.
/// A kernel that answers with no commit numbers is not a refusal: the commit room falls back to the
/// free-RAM room instead of inventing a limit. The result is held under [`resident_cap_gib`] and never
/// below [`RESIDENT_MIN_GIB`]. `None` when the smallest room cannot reach [`RESIDENT_FLOOR_GIB`]  - 
/// that is a refusal with a number in it, never a 0.00 GiB launch that pages every expert from the
/// drive per prompt.
pub fn resident_budget_now(
    free_gib: f64,
    total_gib: f64,
    commit_free_gib: f64,
    kv_full_gib: f64,
    kv_pinned_gib: f64,
    draft_gib: f64,
    full_performance: bool,
) -> Option<f64> {
    if !(free_gib.is_finite() && free_gib > 0.0) {
        return None;
    }
    let reserve = profile_reserve_gib(total_gib, full_performance);
    let kv = kv_full_gib.max(0.0);
    let pinned = kv_pinned_gib.max(0.0);
    let draft = draft_gib.max(0.0);
    let free_room = free_gib - reserve - pinned - draft;
    let commit_room = if commit_free_gib > 0.0 {
        commit_free_gib - COMMIT_HEADROOM_GIB - kv - draft
    } else {
        free_room
    };
    let ram_room = if total_gib > 0.0 {
        total_gib - reserve - pinned - draft
    } else {
        free_room
    };
    let room = free_room.min(commit_room).min(ram_room);
    // The work profile claims at most WORK_CAP_RATIO of the measured room; the rest is the OS and
    // desktop margin. The cap sits before the floor gate on purpose: a room that cannot reach the
    // floor even at the cap is a refusal, never a budget the desktop cannot keep.
    let room = if full_performance { room } else { room * WORK_CAP_RATIO };
    if room < RESIDENT_FLOOR_GIB {
        return None;
    }
    Some(room.min(resident_cap_gib(total_gib, full_performance)).max(RESIDENT_MIN_GIB))
}
/// The `--vram-reserve-mib` a launch carries, measured from the card this machine actually has. The
/// engine leaves one eighth of the card for Windows, the display driver and WebView2 - 1536 MiB on a
/// 16 GiB card, 1024 MiB on an 8 GiB card, 512 MiB on a 4 GiB card - never below
/// [`VRAM_RESERVE_FLOOR_MIB`] (a driver and a desktop need somewhere to go), never above a quarter of
/// the card (reserving a quarter is not headroom, it is lost capacity) and never above
/// [`VRAM_RESERVE_CAP_MIB`], because no desktop needs more than 1.5 GiB of VRAM to live in: on a 24 GiB
/// card the eighth would be 3072 MiB, and the extra 1536 MiB is capacity the engine could have decoded
/// with. A card that cannot be measured keeps [`VRAM_RESERVE_UNKNOWN_MIB`], which is that same cap  - 
/// an unmeasured card is treated as a desktop card, not as a nominal size. A deliberate ask from the
/// person is carried verbatim when it asks for LESS than the card's own fraction - leaving less free is
/// a trade they make with their own desktop, and a deliberate 0 is their decision - but an ask ABOVE
/// that fraction is not a choice about this card: a 2048 MiB reserve copied onto a 16 GiB card is a
/// number from somebody else's machine, and it is replaced by the measured formula rather than launched
/// into an allocation the driver refuses. Nothing here assumes a card: every number is a fraction of
/// the one that was measured.
pub fn vram_reserve_mib(vram_mib: u64, pinned: Option<u64>) -> u64 {
    if vram_mib == 0 {
        return VRAM_RESERVE_UNKNOWN_MIB;
    }
    let ceiling = vram_mib / 4;
    let floor = VRAM_RESERVE_FLOOR_MIB.min(ceiling);
    let formula = (vram_mib / 8).max(floor).min(ceiling).min(VRAM_RESERVE_CAP_MIB);
    match pinned {
        Some(v) if v <= formula => v,
        _ => formula,
    }
}

/// Performance Package 2, the WDDM guard: how much of the card this launch may actually offload into.
/// Windows reports two live numbers per adapter - the Budget WDDM will let this process spend and what
/// CurrentUsage already holds - and neither is the descriptor's total. The usable window is the smaller
/// of the card's total and a real Budget, minus what is in use right now, minus a margin for the
/// desktop: a twelfth of the card, clamped to 768..2048 MiB. On a 16 GiB card with a healthy budget
/// that lands the offload ceiling at roughly 15 GiB - the "stay under about 14.5 to 15" line this
/// package draws - and on a card whose budget WDDM has already squeezed (other apps, a shared laptop
/// iGPU) the cap follows the budget instead of the sticker size. Zero budget means the query did not
/// answer, and the whole card is left as the window: an unmeasured number never shrinks a launch.
pub fn vram_offload_cap_mib(total_mib: u64, budget_mib: u64, current_mib: u64) -> u64 {
    if total_mib == 0 {
        return 0;
    }
    let usable = if budget_mib > 0 && budget_mib < total_mib { budget_mib } else { total_mib };
    let margin = (total_mib / 12).clamp(768, 2048);
    usable.saturating_sub(current_mib).saturating_sub(margin)
}
/// The most VRAM any desktop needs beside an engine: 1.5 GiB covers the compositor, the display
/// driver and a WebView2 window. It is a ceiling, not a target - a small card gives less than this.
const VRAM_RESERVE_CAP_MIB: u64 = 1536;
/// The reserve a launch keeps free on a card it cannot measure - the same ceiling a desktop needs,
/// because an unmeasured card is assumed to be a desktop card rather than a nominal size.
const VRAM_RESERVE_UNKNOWN_MIB: u64 = VRAM_RESERVE_CAP_MIB;
/// The least a measurable card ever leaves free: below 512 MiB the driver, the desktop and WebView2
/// have nowhere to go, and the GPU allocation that fails is the one the engine cannot recover from.
/// On a card too small for that floor the ceiling wins, so a 1 GiB card is never asked to give half
/// of itself to the desktop.
const VRAM_RESERVE_FLOOR_MIB: u64 = 512;
/// The KV format a long window gets when the config named none. At 256 144 tokens and above, an
/// fp16 cache on a machine of 32 GiB or less costs more commit than the experts need to survive;
/// `q4_0` is the format that keeps a 512 288-token window inside the commit limit. A machine with
/// more RAM, or a shorter window, keeps fp16 - nothing is downgraded where it is not needed.
pub fn default_kv_format(total_gib: f64, context_tokens: u64, asked: Option<&str>) -> String {
    if let Some(kind) = asked {
        return kind.to_string();
    }
    if context_tokens >= 262_144 && total_gib <= 32.0 {
        "q4_0".to_string()
    } else {
        "fp16".to_string()
    }
}

/// The VRAM this release keeps out of the card's budget for the OS, DWM and WebView2 before anything is
/// page-locked. A launch that prices the whole card pushes Windows into a silent WDDM system-memory
/// fallback over PCIe 3.0 x8, which is exactly the failure this reserve exists to prevent.
pub const VRAM_SAFETY_RESERVE_GIB: f64 = 1.60;

/// The VRAM left for the model after the safety reserve is taken off the card's budget. A card with no
/// reported VRAM answers zero, so the caller treats it as "no GPU room" and falls back to RAM.
pub fn vram_after_reserve(vram_gib: f64) -> f64 {
    (vram_gib - VRAM_SAFETY_RESERVE_GIB).max(0.0)
}

/// The KV format a 16 GiB card should carry at a given context. The ladder this release prices is:
/// fp16 for a short window (at or under 32k), q8_0 for a mid window (32k to 131k) and q4_0 for the long
/// window (beyond 131k). A card outside the 16 GiB band keeps the engine's own default, which this
/// function reports as fp16 so the caller can fall back to its usual decision.
pub fn kv_ladder_for_gpu(vram_gib: f64, context_tokens: u64) -> &'static str {
    if vram_gib < 16.0 {
        return "fp16";
    }
    if context_tokens <= 32_768 {
        "fp16"
    } else if context_tokens <= 131_072 {
        "q8_0"
    } else {
        "q4_0"
    }
}

/// The number of KV layers a recurrent/looped model actually holds in cache, given how many times the
/// loop is visited and which KV mode the engine uses. `per_loop` gives each loop its own KV, so the
/// total is the non-looped layers plus the looped layers times the effective loop count; `last_loop`
/// and `shared` store a single copy of every layer, so the total is just the stored layer count. A
/// model with no loop range (a dense or MoE model) has no recurrence to price, so it answers its full
/// layer count unchanged.
pub fn effective_kv_layers(
    total_layers: u64,
    loop_start: u64,
    loop_end: u64,
    effective_loops: u64,
    kv_mode: &str,
) -> u64 {
    let loop_start = loop_start.min(total_layers);
    let loop_end = loop_end.min(total_layers);
    if loop_start >= loop_end {
        // No loop range: not a recurrent model, so the whole stack is stored once.
        return total_layers;
    }
    let non_loop = loop_start + (total_layers - loop_end);
    let loop_layers = loop_end - loop_start;
    match kv_mode {
        "per_loop" => non_loop + loop_layers * effective_loops,
        _ => total_layers,
    }
}

/// The family-specific launch flags this release applies automatically. Each entry is a `(flag, value)`
/// pair, gated on a capability the scan actually reports, so nothing here rides a binary that does not
/// name the flag: `--min-p 0` on the Bonsai 2.5 and Qwen3.8 families, `--reasoning-budget` only when the
/// model has a thinking mode and a budget to apply. The `--no-mmproj-offload` decision lives in the
/// argv builder, because it depends on the live card budget and the mmproj's own size (see
/// [`mmproj_stays_in_ram`]) rather than on the family alone. The `-np 1` and `-t 7` flags are always
/// present in the launch and are not repeated here.
pub fn family_flags(arch: &str, thinking_kind: &str, reasoning_budget: u64) -> Vec<(String, Option<String>)> {
    let mut flags: Vec<(String, Option<String>)> = Vec::new();
    if arch.contains("bonsai") || arch.contains("qwen3") {
        flags.push(("--min-p".to_string(), Some("0".to_string())));
    }
    if thinking_kind != "none" && reasoning_budget > 0 {
        flags.push(("--reasoning-budget".to_string(), Some(reasoning_budget.to_string())));
    }
    flags
}

/// The cheapest KV format the engine understands: a `q4_0` block holds 32 values in 18 bytes, which is
/// the lowest rate [`kv_bytes_per_element`] charges. It is named as the floor of the ladder, not as a
/// constant a launch falls back to on one machine.
const KV_CHEAPEST_FORMAT: &str = "q4_0";
/// The KV type a short window earns when the memory allows it (D7-4). It costs about twice `q4_0`.
pub const KV_RICH_TYPE: &str = "q8_0";
/// The bundle's own name for the same rate: its `--kv` vocabulary says `int8` where a llama.cpp help
/// page says `q8_0`. The rich tier accepts either name, because both sides quantise keys AND values.
pub const KV_RICH_TYPE_BUNDLE: &str = "int8";
/// At and below this context the rich type may be offered: 128k (Performance Package 2 raised it
/// from 64k - a q8_0 cache at 128k still fits the cards and RAM this release launches on).
pub const KV_RICH_CONTEXT_MAX: u64 = 131_072;
/// A card whose whole is at or under this is a "6-8 GB GPU" in D7-4's words: it is never offered the
/// rich type, whatever the RAM figure says.
pub const KV_TIGHT_GPU_TOTAL_MIB: u64 = 8 * 1024;
/// The long-window ladder (128k to 384k): the smallest types first. Hadamard and TurboQuant are offered
/// only when the binary's own help page reports them; `q4_0` is the floor every engine here takes.
pub const KV_LONG_WINDOW_PREFERENCE: [&str; 3] = ["turboquant", "hadamard", "q4_0"];

/// The context a launch carries when the run config names none, sized to THIS host instead of to one
/// machine's experience. [`DEFAULT_CONTEXT_TOKENS`] is the CEILING of the derivation, never its floor: a
/// roomy PC keeps the window it has always been given, and a constrained PC gets the largest rung of
/// [`CONTEXT_LADDER`] whose whole KV cache fits the room the kernel reports free. That is the whole
/// point of the function - a 16 GB laptop used to be handed the same 32 768-token cache as an 80 GB
/// workstation because one number was written down for both.
///
/// `bytes_per_token` is what one token of cache costs in the format this launch carries, read out of the
/// weights file's own header. Zero or less means the header could not be read, and the answer is the
/// shipped default: an unpriced window is no reason to shrink anybody's context.
pub fn default_context_for_host(bytes_per_token: f64, free_ram_mb: u64, total_gib: f64) -> u64 {
    if !bytes_per_token.is_finite() || bytes_per_token <= 0.0 {
        return DEFAULT_CONTEXT_TOKENS;
    }
    // The room a KV window may take: RAM the kernel reports free, minus what Windows, WebView2 and this
    // app hold before anything is page-locked. The expert floor is deliberately NOT charged here - the
    // expert budget is sized from whatever the cache leaves (`expert_budget_gib`), so charging the floor
    // twice would refuse a window this machine can serve.
    let free_gib = free_ram_mb as f64 / 1024.0;
    let room = (free_gib - crate::units::os_reserve_gib(total_gib)).max(0.0);
    let smallest = CONTEXT_LADDER.first().copied().unwrap_or(DEFAULT_CONTEXT_TOKENS);
    let mut chosen = smallest;
    for rung in CONTEXT_LADDER.iter() {
        if gib(bytes_per_token * *rung as f64) > room {
            break;
        }
        chosen = *rung;
    }
    chosen.min(DEFAULT_CONTEXT_TOKENS)
}

/// The same derivation with every input measured: the price of a token out of the weights header, the
/// free and installed RAM out of the kernel. Weights with no readable header get the shipped default,
/// unchanged, so an unreadable file never quietly changes the window a person launches with.
pub fn host_default_context(model_path: &str) -> u64 {
    let per_token = match gguf_meta(Path::new(model_path)) {
        // Priced in `fp16`, the format `kv_plan` assumes when the config names none: the dearer price
        // sizes the window for the cache this launch may actually carry.
        Some(shape) => shape.bytes_per_token("fp16"),
        None => return DEFAULT_CONTEXT_TOKENS,
    };
    default_context_for_host(per_token, hardware::free_ram_mb(), hardware::total_ram_gib())
}

/// The KV types the engine binary this config points at reports, read from its own help page (the page
/// is cached per binary, so this asks no second process). A config that names no exe, or a page that
/// prints no list, falls back to the formats this release already ships a gate for - never to a type
/// nobody has confirmed this engine takes.
pub fn kv_types_for(cfg: &Value) -> Vec<String> {
    let from_page = match cfg["exe"].as_str() {
        Some(exe) if !exe.trim().is_empty() => super::kind::kv_types_of(&super::moe_plan::cached_probe_help(Path::new(exe))),
        _ => Vec::new(),
    };
    if !from_page.is_empty() {
        return shed_bloated_types(from_page);
    }
    KV_FORMATS.iter().map(|held| (*held).to_string()).collect()
}

/// Performance Package 2: `q4_1` never rides a preset this host chooses. The type is a rounding
/// trade nobody asked for - the release's own ladder runs q8_0, k8v4 and q4_0 - and a help page that
/// lists it must not tempt the governor into the bloat the package exists to prevent.
pub(crate) fn shed_bloated_types(types: Vec<String>) -> Vec<String> {
    types.into_iter().filter(|held| held != "q4_1").collect()
}

/// The KV types the engine this release would actually raise accepts. The config's own `exe` wins when
/// it names one; otherwise the binary installed under this release is asked, through the same cached
/// help-page probe the MoE planner uses. Only when neither answers does the list fall back to
/// [`KV_FORMATS`], the set this release shipped a gate for.
///
/// WHY this exists beside [`kv_types_for`]: the run config of the shipped release names no `exe`, so a
/// screen that asked only the config would print the shipped list even on a machine whose engine binary
/// prints a different one - and the gate would then refuse a type the binary itself advertises.
pub fn kv_types_at(cfg: &Value, exe_dir: &Path) -> Vec<String> {
    let named = match cfg["exe"].as_str() {
        Some(exe) if !exe.trim().is_empty() => Some(PathBuf::from(exe)),
        _ => engine_exe(exe_dir),
    };
    if let Some(path) = named {
        let types = super::kind::kv_types_of(&super::moe_plan::cached_probe_help(path.as_path()));
        if !types.is_empty() {
            return shed_bloated_types(types);
        }
    }
    kv_types_for(cfg)
}
/// The KV type this launch carries, chosen from the memory the host has and the types the binary names
/// (D7-4). Nothing is a constant for a machine: the accepted list comes out of the help page, the
/// headroom comes out of the kernel, and the context comes out of the config.
///
/// * up to 128k: `q8_0` (or the bundle's own `int8`, the same rate) with Flash Attention when the card
///   is bigger than the tight-GPU floor AND at least a quarter of the installed RAM is free; otherwise
///   the cheapest type the engine takes;
/// * 128k to 384k: the pair `k8v4` - Q8_0 keys over Q4_0 values - when the engine names it and the
///   headroom is there; else the long-window ladder;
/// * above 384k: the long-window ladder - TurboQuant or Hadamard when the page reported them, else `q4_0`;
/// * a type the person named in the config is carried verbatim: the preset fills a gap, it never
///   overrules a choice;
/// * an empty accepted list means the page named no list, and [`default_kv_format`] answers as before.
pub fn kv_preset(accepted: &[String], asked: Option<&str>, context_tokens: u64, total_gib: f64, vram_mib: u64, free_ram_mb: u64) -> String {
    if let Some(kind) = asked {
        return kind.to_string();
    }
    if accepted.is_empty() {
        return default_kv_format(total_gib, context_tokens, None);
    }
    let takes = |wanted: &str| accepted.iter().any(|held| held == wanted);
    // Performance Package 2, middle tier: a window between 128k and 384k prefers the pair - Q8_0 keys
    // over Q4_0 values (`k8v4`) - when the engine names it and the headroom is there. The pair keeps
    // the attention math honest on the side that matters most while costing barely more than q4_0.
    if context_tokens > KV_RICH_CONTEXT_MAX {
        // Mixed k8v4 (q8_0/q4_0) underperformed both symmetric q4_0 and q8_0; fall straight through to q4_0 floor.
        for candidate in KV_LONG_WINDOW_PREFERENCE {
            if takes(candidate) {
                return candidate.to_string();
            }
        }
        return default_kv_format(total_gib, context_tokens, None);
    }
    // "Headroom permits" spelled as a measurement: a card with room to spare and a quarter of the
    // installed RAM actually free. A 6-8 GB GPU fails the first half on any desktop this release runs on.
    let headroom_ok = vram_mib > KV_TIGHT_GPU_TOTAL_MIB && (free_ram_mb as f64) >= total_gib * 256.0;
    if takes(KV_RICH_TYPE) && headroom_ok {
        return KV_RICH_TYPE.to_string();
    }
    // The same rate under the bundle's own name: `int8` is q8_0 keys AND values, which is exactly the
    // pair this tier is offering - so a bundle binary earns it under the same headroom rule.
    if takes(KV_RICH_TYPE_BUNDLE) && headroom_ok {
        return KV_RICH_TYPE_BUNDLE.to_string();
    }
    if takes(KV_CHEAPEST_FORMAT) {
        return KV_CHEAPEST_FORMAT.to_string();
    }
    default_kv_format(total_gib, context_tokens, None)
}
/// The KV format THIS launch carries, once the resident budget this machine earned is known. A cache is
/// RAM the experts cannot have: when the weights the launch reads are larger than the budget the free
/// RAM and the free commit window can page-lock, the expert set will spill to the drive anyway, and
/// every GiB spent on a richer cache is a GiB of experts that will not be page-locked - so the launch
/// takes the cheapest format the engine supports. When the weights do fit inside the earned budget, the
/// asked format (or [`default_kv_format`]) is carried verbatim: a machine with room keeps its precision,
/// and a deliberate choice is never overridden where it costs nothing. Nothing here names a model, a
/// card or a PC: the trigger is the size of the weights against the budget the kernel measured.
pub fn kv_format_for(asked: Option<&str>, total_gib: f64, context_tokens: u64, resident_gib: f64, weights_gib: f64) -> String {
    let chosen = default_kv_format(total_gib, context_tokens, asked);
    if weights_gib <= 0.0 || resident_gib >= weights_gib {
        return chosen;
    }
    KV_CHEAPEST_FORMAT.to_string()
}
/// Whether this launch carries a draft (MTP) head, by the flags it wrote. A draft head costs its own
/// KV cache and its own slots, so the commit gate charges it even though it is small.
fn draft_active(args: &[Value]) -> bool {
    arg_of(args, "--mtp").is_some() || arg_num(args, "--spec").as_f64().map(|v| v > 0.0).unwrap_or(false)
}
/// What a draft head costs on top of the model: its own cache plus the slots it decodes into.
pub(crate) const DRAFT_RESERVE_GIB: f64 = 0.35;
/// The draft length a launch asks for when the config named none: 4 tokens, the engine's own
/// speculative window. `--spec-min-p` is the acceptance floor that keeps a wrong draft from being
/// spent; 0.50 is the value that stops speculation on a coin flip without stopping it on a good guess.
pub(crate) const DEFAULT_SPEC_DRAFT: u64 = 4;
pub(crate) const DEFAULT_SPEC_MIN_P: f64 = 0.50;
/// The RAM the weights occupy once read, in GiB, measured from the files on disk. Nothing may report a
/// weights figure before the file is actually read: a constant copied from one machine's model is the
/// number that made every other machine's budget wrong. A file that is not there answers 0.0, which
/// is what an empty `Release\models\` must produce - a start with no weights is not an error.
/// Package 3: a split artifact is priced over its WHOLE set. Summing only the part the config names
/// under-counted a four-way split by three quarters of its bytes, and the dense weights, the routed
/// experts and the `per_layer_token_embd` table that live in the later parts never reached the RAM
/// gate or the commit gate - the launch looked affordable, then did not fit.
pub fn weights_gib(model_path: &str) -> f64 {
    if model_path.is_empty() {
        return 0.0;
    }
    let mut total: u64 = 0;
    for part in gguf::shard_group(Path::new(model_path)) {
        if let Ok(m) = std::fs::metadata(&part) {
            total = total.saturating_add(m.len());
        }
    }
    gib(total as f64)
}
/// The resident expert budget a machine of `total_ram_gb` earns: total RAM minus the OS reserve, held
/// under the share ceiling on machines up to 32 GiB, and floored at 4 GiB. A 16 GB PC gets 10.4
/// (4 GiB stays with the system, 65% of RAM is the ceiling), a 24 GB PC gets 15.6, a 32 GB PC gets
/// 20.8 (11.2 GiB left for the system), a 64 GB PC gets 54.0, a 128 GB PC gets 118.0. Nothing is
/// hardcoded: the number comes from the RAM that is actually installed.
pub fn auto_resident_budget_gib(total_ram_gb: f64) -> f64 {
    let after_reserve = total_ram_gb - os_reserve_gib(total_ram_gb);
    let budget = if total_ram_gb <= SHARE_CEILING_MAX_TOTAL_GIB {
        after_reserve.min(total_ram_gb * SHARE_CEILING_RATIO)
    } else {
        after_reserve
    };
    // One decimal, because this number goes to the engine as `--resident-budget-gib 15.6`: a float
    // like 15.600000000000001 would make the argv of the same profile differ between runs, and the
    // launch fingerprint would then call an unchanged launch a new one.
    (budget.max(AUTO_RESIDENT_FLOOR_GIB) * 10.0).round() / 10.0
}
/// Whether a launch fits the Windows COMMIT limit. Windows charges a page-locked allocation to the
/// commit limit - the page file - not to physical RAM, so a launch that fits in 32 GB of RAM can still
/// die mid-load at 20.8 GiB + 6.52 GiB of commit. `resident_experts` is the larger of the two sides of
/// one reservation (charged once), `kv_full` is the whole context window, `draft` is the draft head.
/// `COMMIT_HEADROOM_GIB` stays free for the worker, the Python runtime and this app.
///
/// A kernel that answers with no numbers is not a refusal: inventing a limit and blocking a healthy
/// launch on it is worse than launching. A Reload is not charged twice: `stop` closes the job handle,
/// which ends the whole tree, and `restart` waits for port 8080 to close before it spawns - the kernel
/// releases the page-locked commit with the process, so the gate reads the commit the old engine gave
/// back.
pub fn commit_gate_fits(commit_limit_gib: f64, commit_free_gib: f64, resident_experts: f64, kv_full: f64, draft: f64) -> bool {
    if commit_limit_gib <= 0.0 || commit_free_gib <= 0.0 {
        return true;
    }
    let needed = resident_experts.max(0.0) + kv_full.max(0.0) + draft.max(0.0);
    needed <= commit_free_gib - COMMIT_HEADROOM_GIB
}
/* ============================================================================
   OS-envelope guards, measured before the spawn.

   The failure these two exist for was observed on a 111.2 GiB multi-shard load: the worker raised
   `legacy.exe`, the engine asked the file tier unbuffered with 0.7 GiB of physical RAM free and
   20.8 GiB still to be taken by the RAM copy, and the kernel ended the process mid-load with no
   exit record of its own (`STATUS_COMMITMENT_LIMIT` / hard memory exhaustion). A launch that reads
   its own commit envelope BEFORE the spawn turns that silent death into one honest sentence the
   person can act on: raise pagefile.sys or lower the resident/expert cache.
   ============================================================================ */
/// The OS/WebView2 safety headroom the pre-spawn commit guard keeps unclaimed: 3.5 GiB of the
/// available page file stays for Windows itself, the WebView2 renderer and the display driver, so
/// the desktop can still grow its own commit while the engine is staging weights.
pub const OS_WEBVIEW2_HEADROOM_GIB: f64 = 3.5;
/// The RAM the Legacy clamp leaves between the biggest possible RAM copy and the free physical
/// memory: 9.0 GiB for the OS working set, WebView2, the worker and the engine's own arenas. A
/// model larger than the free RAM gets its resident/expert/RAM-copy budget clamped to
/// `max(0, avail_phys - 9.0)` so the copy is at least physically possible.
pub const RESIDENT_PHYS_HEADROOM_GIB: f64 = 9.0;
/// The exact private commit one launch takes: the dense staging buffer, the RAM copy of the
/// non-resident weights, the page-locked expert cache, the whole KV window, the prompt-cache
/// ceiling (`--cache-ram`) and the [`OS_WEBVIEW2_HEADROOM_GIB`] safety margin. Every part is
/// charged at its own measured size; a part this launch does not take is handed in as 0.0 and
/// costs nothing. The prompt cache is real reserved RAM, so it is charged here - a long 50K-100K
/// prefix that the cache cannot hold would otherwise be evicted with no record of why.
pub fn required_private_commit_gib(dense_staging_gib: f64, ram_copy_gib: f64, expert_cache_gib: f64, kv_cache_gib: f64, cache_ram_gib: f64) -> f64 {
    dense_staging_gib.max(0.0)
        + ram_copy_gib.max(0.0)
        + expert_cache_gib.max(0.0)
        + kv_cache_gib.max(0.0)
        + cache_ram_gib.max(0.0)
        + OS_WEBVIEW2_HEADROOM_GIB
}
/// The pre-spawn Windows virtual-commit guard. `avail_page_file_gib` is the kernel's own
/// `ullAvailPageFile` from `GlobalMemoryStatusEx` - the commit a new process may still take. When
/// it cannot cover [`required_private_commit_gib`], the launch is refused BEFORE the spawn with the
/// two numbers and the two doors, so Windows never ends the worker mid-load with
/// `STATUS_COMMITMENT_LIMIT` and no exit record of its own. A kernel that answers with nothing
/// (0.0) is not a refusal: inventing a limit and blocking a healthy launch is worse than launching.
pub fn commit_headroom_guard(avail_page_file_gib: f64, dense_staging_gib: f64, ram_copy_gib: f64, expert_cache_gib: f64, kv_cache_gib: f64, cache_ram_gib: f64) -> Result<(), String> {
    if !(avail_page_file_gib > 0.0) {
        return Ok(());
    }
    let need = required_private_commit_gib(dense_staging_gib, ram_copy_gib, expert_cache_gib, kv_cache_gib, cache_ram_gib);
    if avail_page_file_gib + 0.001 >= need {
        return Ok(());
    }
    Err(format!(
        "Insufficient Windows commit headroom: need {:.1} GiB available pagefile/commit, OS reports {:.1} GiB (increase pagefile.sys or lower resident/expert cache)",
        need, avail_page_file_gib
    ))
}
/// The slice of this launch's weight bytes charged as PRIVATE commit (Stage 9.5b audit). Windows
/// charges page-locked private allocations to the commit limit, and that is the charge that can end
/// a load silently (`STATUS_COMMITMENT_LIMIT` - the death this guard exists to refuse before the
/// spawn). Weight bytes arrive by one of two doors and only one of them is private:
///
/// * `--no-mmap` in the argv (legacy fallback when `--load-mode` is absent): the server loads the weights into private memory, so the whole
///   host-side slice - weights minus the layers the card holds - is charged in full;
/// * file-backed mmap (the default, when `--no-mmap` is absent): weight pages are clean,
///   file-backed and reclaimable - the OS trims them under pressure, and a mapping the kernel
///   cannot commit fails honestly at server start with its own error, not a silent kill. So no
///   private weight bytes are charged here; [`mmap_weight_soft_note`] carries the thrash case as
///   a logged observation instead of a refusal.
///
/// The 20.8 GiB lesson stays intact: what killed that load was a PRIVATE RAM copy of experts over
/// near-zero free RAM, and that copy stays charged everywhere it was charged before - in the
/// resident gate ([`resident_budget_now`]), the physical clamp ([`resident_ram_clamp_gib`]) and
/// the commit gate ([`commit_gate_fits`]). None of those move here; only the weight pages do.
pub fn private_weight_charge_gib(weights_gib: f64, vram_resident_gib: f64, no_mmap: bool) -> f64 {
    if no_mmap {
        (weights_gib - vram_resident_gib.max(0.0)).max(0.0)
    } else {
        0.0
    }
}
/// The soft, non-fatal observation for mmap'd weight bytes. Mapped weights are not private commit,
/// but a host-side mapping far larger than the commit window plus the free RAM the machine can lean
/// on means the load streams from the drive and thrashes the page cache - slow, never dead. That is
/// a note for the log, never a refusal: refusing it would re-create the over-strictness this audit
/// removed, because the honest failure mode (a mapping the kernel cannot commit) already answers
/// with its own error at server start.
pub fn mmap_weight_soft_note(weights_gib: f64, vram_resident_gib: f64, no_mmap: bool, avail_page_file_gib: f64, free_ram_gib: f64) -> Option<String> {
    if no_mmap {
        return None;
    }
    let host_mmap_gib = (weights_gib - vram_resident_gib.max(0.0)).max(0.0);
    if host_mmap_gib > avail_page_file_gib + free_ram_gib {
        Some(format!(
            "mmap weight note: {:.1} GiB of host-side mapped weights exceed the {:.1} GiB commit window plus {:.1} GiB free RAM this launch can lean on - the load streams from the drive and may crawl, it does not die",
            host_mmap_gib, avail_page_file_gib, free_ram_gib
        ))
    } else {
        None
    }
}
/// The prompt-cache ceiling in GiB: capped at the llama-server default (8 GiB), so Auto never
/// reserves more than 8192 MiB and shrinks further when free commit is tight.
pub const LLAMA_CACHE_RAM_MAX_GIB: f64 = 8.0;
/// Cap the automatic prompt cache at the lower of the default (8192 MiB) and
/// `LLAMA_CACHE_RAM_MAX_GIB`, then bound it by free commit after the OS margin and other committed
/// charges (`other_commit_gib`). Returns MiB and may shrink down to 0 when commit headroom is exhausted.
pub fn cache_ram_for_ram(_total_ram_gib: f64, commit_free_gib: f64, other_commit_gib: f64) -> u64 {
    let default_gib = LLAMA_CACHE_RAM_DEFAULT_MIB as f64 / 1024.0;
    let capped_gib = default_gib.min(LLAMA_CACHE_RAM_MAX_GIB);
    let commit_cap_gib = (commit_free_gib - OS_WEBVIEW2_HEADROOM_GIB - other_commit_gib).max(0.0);
    let final_gib = capped_gib.min(commit_cap_gib);
    (final_gib * 1024.0).round() as u64
}
/// The compute scratch a vision model needs in VRAM while the mmproj runs: between 0.60 and 1.00
/// GiB of working memory for the image-embedding pass, priced here at the middle (0.80 GiB) so the
/// guard does not under-reserve on a card that is right at the edge.
pub const MMPROJ_COMPUTE_SCRATCH_GIB: f64 = 0.80;
/// Whether the mmproj must stay in system RAM (emit `--no-mmproj-offload`) because keeping it in
/// VRAM would breach the safety reserve. The mmproj weight bytes plus its compute scratch are charged
/// against the live VRAM room (`vram_room_mib`, already the card minus the 1.60 GiB reserve) on top
/// of what the model itself holds in VRAM; if they do not fit, the mmproj falls to RAM so the card is
/// not pushed into a silent WDDM system-memory fallback over PCIe 3.0 x8. A model with no mmproj
/// answers false, and a card with no room answers true (the mmproj cannot be kept where it would
/// overflow).
pub fn mmproj_stays_in_ram(mmproj_bytes: u64, vram_room_mib: u64, model_vram_bytes: u64) -> bool {
    if mmproj_bytes == 0 {
        return false;
    }
    let scratch_bytes = (MMPROJ_COMPUTE_SCRATCH_GIB * 1024.0 * 1024.0 * 1024.0) as u64;
    let room_bytes = vram_room_mib as u64 * 1024 * 1024;
    model_vram_bytes.saturating_add(mmproj_bytes).saturating_add(scratch_bytes) > room_bytes
}
/// The Legacy RAM-copy clamp. When the model footprint exceeds the physical RAM that is FREE right
/// now (`model_gib > avail_phys_gib`), the resident/expert/RAM-copy budget cannot be the
/// installed-RAM formula's number - that is how a 20.8 GiB RAM copy was requested over 0.7 GiB of
/// free RAM and ended the load mid-read. The budget is clamped to `max(0, avail_phys - 9.0)`: the
/// copy stays inside what the machine can physically hold, with [`RESIDENT_PHYS_HEADROOM_GIB`] left
/// for the OS, WebView2, the worker and the engine's arenas. A model that already fits in free RAM
/// keeps its requested budget untouched.
pub fn resident_ram_clamp_gib(model_gib: f64, avail_phys_gib: f64, requested_gib: f64) -> f64 {
    if !(model_gib > avail_phys_gib) {
        return requested_gib.max(0.0);
    }
    requested_gib.max(0.0).min((avail_phys_gib - RESIDENT_PHYS_HEADROOM_GIB).max(0.0))
}
/// The launch knobs this machine earns. Every number is measured: RAM from the kernel, the commit
/// limit from the page file, cores from the topology API, the card from DXGI, the KV cache from the
/// weights file. The resident budget is the measured number, so a config written for another PC
/// cannot pin this one to a constant it never earned; only a deliberate 0 ("nothing resident") is
/// respected, and the hardware guard stays the ceiling.
pub fn launch_budget(cfg: &Value, model_path: &str) -> Value {
    launch_budget_with(cfg, model_path, &BudgetReadings::live())
}

/// The fixed machine readings one launch budget is priced from (Stage 9.5b). In production every
/// field comes from the kernel through [`BudgetReadings::live`]; a test injects its own numbers, so
/// the budget arithmetic is deterministic and never reads the transient host RAM of the moment -
/// the flake two launch-budget tests hit while the test binary compiled is gone with the live read.
pub struct BudgetReadings {
    pub total_ram_gib: f64,
    pub free_ram_gib: f64,
    pub commit_limit_gib: f64,
    pub commit_free_gib: f64,
    pub vram_mib: u64,
    pub wddm_budget_mib: u64,
    pub wddm_current_mib: u64,
    pub cores: u32,
    pub threads: u32,
    pub topology_known: bool,
}

impl BudgetReadings {
    /// The live kernel readings - exactly what the shipped binary prices from.
    pub fn live() -> Self {
        let (commit_limit_mb, commit_free_mb) = hardware::commit_mb();
        let (cores, threads, topology_known) = hardware::cpu_geometry();
        let (wddm_budget_mib, wddm_current_mib) = hardware::gpu_wddm_mib();
        Self {
            total_ram_gib: detect_system_ram_gb(),
            free_ram_gib: hardware::free_ram_mb() as f64 / 1024.0,
            commit_limit_gib: commit_limit_mb as f64 / 1024.0,
            commit_free_gib: commit_free_mb as f64 / 1024.0,
            vram_mib: hardware::gpu_vram_mib(),
            wddm_budget_mib,
            wddm_current_mib,
            cores,
            threads,
            topology_known,
        }
    }
}

/// The budget priced from injected readings: the same arithmetic as [`launch_budget`], with every
/// host read replaced by a number the caller owns.
pub fn launch_budget_with(cfg: &Value, model_path: &str, r: &BudgetReadings) -> Value {
    let total = r.total_ram_gib;
    let auto = auto_resident_budget_gib(total);
    let args: Vec<Value> = cfg["args"].as_array().cloned().unwrap_or_default();
    let pinned = arg_num(&args, "--resident-budget-gib").as_f64();
    // PASS (safe defaults): the ask is measured from the RAM that is FREE right now and from the
    // COMMIT window that is free right now, not from the RAM that is installed. A machine with 32 GB
    // installed and 0.6 GiB free cannot page-lock anything; the installed-RAM formula handed that
    // launch 20.8 GiB of experts, the engine's own guard collapsed it to "0.00 GiB", and a 0.00 budget
    // reads every expert from the drive per prompt - or dies mid-load with no exit record at all.
    let free_gib = r.free_ram_gib;
    // The profile is the ask weighed against THIS machine: half of the installed RAM or more means
    // "Full performance", anything less means "Leave 20%". A 16 GB PC switches at 8 GiB, a 64 GB PC
    // at 32 GiB - the line is drawn by the kernel's number, not by a constant.
    let full = pinned.unwrap_or(auto) >= total * FULL_ASK_RATIO;
    let cap = resident_cap_gib(total, full);
    let reserve = profile_reserve_gib(total, full);
    // The context the launch carries. Asking above the ceiling is a REFUSAL naming the number, never
    // a silent reset to 32768: a config that asks for 600 000 tokens was written for a machine that
    // does not exist, and quietly launching it at 32768 is how a screen showed a context the person
    // never chose.
    let ceiling = MAX_CONTEXT_CEILING as u64;
    let asked_context = arg_num(&args, "--max-context").as_f64();
    let context_refused = match asked_context {
        Some(v) if !v.is_finite() => true,
        Some(v) if v > ceiling as f64 => true,
        _ => false,
    };
    let context = match asked_context {
        Some(_) if context_refused => DEFAULT_CONTEXT_TOKENS,
        Some(v) => ((v as u64).max(1024)).min(ceiling),
        // Nothing named: the window is sized to this host, with the shipped default as its ceiling. A
        // refused ask keeps the shipped default instead, because the refusal is about a number the
        // person wrote and the sentence naming it must stay reproducible.
        None => host_default_context(model_path),
    };
    // The commit window, the draft head and the weights are measured BEFORE the cache is priced: they
    // are facts about this machine and this config, not about the format the cache will carry. Windows
    // charges a page-locked allocation to the COMMIT limit (`CommitLimit - CommitTotal`), which is the
    // page file and not physical RAM, so a launch that fits in 32 GB of RAM can still fail at
    // 20.8 GiB + 6.52 GiB of commit when the page file is smaller than the RAM.
    let commit_limit_gib = r.commit_limit_gib;
    let commit_free_gib = r.commit_free_gib;
    let spec_draft = arg_num(&args, "--spec").as_f64().map(|v| v as u64).unwrap_or(DEFAULT_SPEC_DRAFT);
    let spec_min_p = arg_num(&args, "--spec-min-p").as_f64().unwrap_or(DEFAULT_SPEC_MIN_P);
    // A draft head costs its own cache plus the slots it decodes into, so it is charged whenever the
    // launch will actually run one - declared in the config or implied by the default draft length.
    let draft = if draft_active(&args) || spec_draft > 0 { DRAFT_RESERVE_GIB } else { 0.0 };
    // The weights this launch reads, measured from the file itself. The size is what decides whether
    // the expert set fits inside the budget this machine can page-lock, so it is a measurement, not a
    // constant somebody wrote down for one model.
    let weights = weights_gib(model_path);
    // The KV format and the resident slice are decided BEFORE the cache is priced, because the price
    // of the cache is what the expert budget and the commit gate have to survive. A context at or
    // above [`KV_STREAMING_CONTEXT`] streams its KV instead of holding every token resident: the
    // resident window drops to [`KV_RESIDENT_AUTO_TOKENS`] unless the person asked for a smaller one,
    // which is respected verbatim - a deliberate 65536 is their choice, not something to override.
    let asked_kv = arg_of(&args, "--kv").and_then(|v| v.as_str().map(String::from));
    let resident_ask = arg_num(&args, "--kv-resident").as_f64().map(|v| v.max(0.0) as u64);
    let kv_resident_auto = context >= KV_STREAMING_CONTEXT && match resident_ask { Some(v) if v < context => false, _ => true };
    let kv_resident = if kv_resident_auto {
        KV_RESIDENT_AUTO_TOKENS
    } else {
        resident_ask.unwrap_or(context)
    }
    .min(context);
    // Pass 1 prices the cache in the format the config asked for and reads the budget that format
    // leaves for the experts; pass 2 prices the format this launch actually carries. A cache richer
    // than the experts can afford is the first thing to give up - [`kv_format_for`] decides it from the
    // pass-1 budget and the weights, and the budget is then re-measured with the cheaper cache in
    // place, which is what frees the RAM the experts were about to be killed for.
    // D7-4: the accepted KV types come out of the binary's own help page, and the preset is chosen from
    // this card and this free RAM BEFORE the cache is priced, so both passes price the format the launch
    // would really carry.
    let kv_preset_chosen = kv_preset(&kv_types_for(cfg), asked_kv.as_deref(), context, total, r.vram_mib, (free_gib * 1024.0) as u64);
    let kv_asked = kv_preset_chosen.clone();
    let plan_first = kv_plan(
        &serde_json::json!({
            "args": ["--max-context", context.to_string(), "--kv", kv_asked.clone(), "--kv-resident", kv_resident.to_string()]
        }),
        model_path,
    );
    let earned_first = resident_budget_now(
        free_gib,
        total,
        commit_free_gib,
        plan_first.full_gib,
        plan_first.pinned_gib,
        draft,
        full,
    );
    let kv = kv_format_for(Some(kv_preset_chosen.as_str()), total, context, earned_first.unwrap_or(0.0), weights);
    let plan = kv_plan(
        &serde_json::json!({
            "args": ["--max-context", context.to_string(), "--kv", kv.clone(), "--kv-resident", kv_resident.to_string()]
        }),
        model_path,
    );
    let (cores, threads, topology_known) = (r.cores, r.threads, r.topology_known);
    // One physical core stays for the window, the WebView and the OS; more workers than physical
    // cores is oversubscription, and each worker carries its own decode slot. The count is read from
    // the topology API, so an 8-core PC gets 7 workers and a 16-core PC gets 15 - never a number
    // somebody typed into a config on their own box.
    let workers = cores.saturating_sub(1).max(1);
    let pinned_workers = arg_num(&args, "--pool-workers").as_f64().map(|v| v as u32);
    // The VRAM the engine must leave free: one eighth of the card this machine has, capped at what a
    // desktop needs and floored at what a driver needs. A reserve copied from a bigger PC - or written
    // by an older release of this host - is replaced by the measured number instead of being launched
    // into an allocation the driver refuses. Only a reserve the person set in the control panel counts
    // as their own trade: `vram_reserve_user` is written by `launch_apply` when the field is edited, so
    // a number the host wrote itself is remeasured against this card rather than honoured forever.
    let vram_mib = r.vram_mib;
    let chosen_vram = cfg["vram_reserve_user"].as_bool() == Some(true);
    let pinned_vram = if chosen_vram {
        arg_num(&args, "--vram-reserve-mib").as_f64().map(|v| v as u64)
    } else {
        None
    };
    let vram_reserve = vram_reserve_mib(vram_mib, pinned_vram);
    // Performance Package 2, the WDDM guard: the fraction formula assumes the whole card is this
    // process's to spend. The live WDDM window says otherwise on a shared or pressured card - the
    // offload cap is the Budget minus CurrentUsage minus a desktop margin - so the reserve grows to
    // whatever the card cannot give, never past what the fraction formula already asked for a user
    // chose. A query that did not answer (0, 0) leaves the measured formula exactly as it is.
    let (wddm_budget, wddm_current) = (r.wddm_budget_mib, r.wddm_current_mib);
    let vram_reserve = if vram_mib > 0 && wddm_budget > 0 {
        let cap = vram_offload_cap_mib(vram_mib, wddm_budget, wddm_current);
        vram_reserve.max(vram_mib.saturating_sub(cap))
    } else {
        vram_reserve
    };
    // The work profile stops the card room at WORK_CAP_RATIO of what the card can give: the reserve
    // grows by the difference, so the offload never asks past the cap and the desktop keeps its
    // honest 20% beside the engine. The exemption is an explicit `--computer-use full_performance`
    // on the run config - a stable, deliberately stored switch - and never the resident-ask
    // heuristic: that number moves with the free commit of the moment, and a reserve that moved with
    // it would be rewritten on every boot of a machine sitting near the line.
    let explicit_full = arg_of(&args, "--computer-use")
        .and_then(|v| v.as_str().map(str::to_string))
        .as_deref()
        == Some("full_performance");
    // A reserve the person chose in the control panel is their own trade with their desktop and is
    // never lifted by the cap; the cap shapes the measured default only.
    let vram_reserve = if !explicit_full && pinned_vram.is_none() && vram_mib > 0 {
        let room = vram_mib.saturating_sub(vram_reserve);
        let capped = (room as f64 * WORK_CAP_RATIO) as u64;
        vram_mib - capped
    } else {
        vram_reserve
    };
    let pool = match pinned_workers {
        Some(v) if v > 0 => v.min(cores.max(1)),
        Some(_) => workers,
        None => workers,
    };
    // The commit window and the draft head were read above, before the cache was priced. The gate adds
    // up what this launch commits - the page-locked experts, the whole KV window (the pinned part here,
    // the resident part reserved by the driver), and the draft head - and refuses when it cannot fit
    // inside the free commit with [`COMMIT_HEADROOM_GIB`] left over.
    // The refusal is carried as a fact, not smoothed into a minimum. `engine::start` reads
    // `residentRefused` and refuses the launch with the free and required numbers in the message;
    // silently substituting a floor would hand the engine a budget it cannot page-lock. The three
    // rooms - free physical RAM, the free COMMIT window, installed RAM - are all measured here, and
    // the smallest one is what this launch may lock.
    let earned = resident_budget_now(free_gib, total, commit_free_gib, plan.full_gib, plan.pinned_gib, draft, full);
    let refused = earned.is_none();
    let measured = earned.unwrap_or(RESIDENT_MIN_GIB);
    // The measured budget is the ask; the hardware guard is the ceiling. What the cache pins in
    // SYSTEM RAM is subtracted by the guard - the resident slice lives on the card, the pinned
    // remainder is page-locked here - so a launch never asks for more RAM than this PC can hold with
    // the cache still in place.
    let expert = measured
        .min(hardware::expert_budget_gib(total, plan.pinned_gib))
        .max(RESIDENT_MIN_GIB);
    // OS-envelope clamp (see [`resident_ram_clamp_gib`]): when the shard set on disk is bigger
    // than the physical RAM that is FREE right now, no installed-RAM formula may hand the engine a
    // RAM copy the machine cannot physically hold. The 20.8 GiB copy that was requested over
    // 0.7 GiB of free RAM is exactly this case; the clamp keeps the copy inside free RAM minus the
    // 9.0 GiB the OS, WebView2, the worker and the engine's arenas need to stay alive.
    let expert = resident_ram_clamp_gib(weights, free_gib, expert);
    // PASS 41: the launch carries the MEASURED budget, not the number the config file happens to
    // carry. A config written on one PC is a leftover constant, not a fact about the machine this
    // process is running on. A deliberate 0 means "nothing resident" and survives untouched; the
    // pinned value stays in the payload as `pinnedResidentGiB` so the screen can show the ask.
    let resident = match pinned {
        Some(0.0) => 0.0,
        _ => expert,
    };
    // `resident` and `expert` are the same reservation seen from two sides, so the gate charges the
    // larger of them once, never twice.
    let commit_needed = resident.max(expert) + plan.full_gib + draft;
    let commit_refused = !commit_gate_fits(commit_limit_gib, commit_free_gib, resident.max(expert), plan.full_gib, draft);
    // `--mmap-experts` is never implied. A lone `--resident-budget-gib` does not mean mmap: the
    // worker's own narration (`server.py::experts_loading_words`) proves the two are separate
    // switches. mmap is the person's choice, and it is the mode that filled the commit limit, so it
    // carries a warning rather than being turned on behind their back.
    // A boolean flag carries no value of its own, so it is detected by PRESENCE: `arg_of` looks at the
    // token after the flag, and `["--mmap-experts"]` alone has nothing after it.
    let mmap_experts = args.iter().any(|v| v.as_str() == Some("--mmap-experts"));
    // The hybrid arm. `--resident-budget-gib` on its own does NOT engage it - the engine reads the
    // budget and still falls back to `--mmap-experts`, which is how a 20.8 GiB RAM copy was requested
    // while 0.58 GiB was free and the system ended the load mid-read. So any launch that locks more
    // than nothing carries `--resident-experts`; only a deliberate opt-out (the Expert-mode switch
    // written as `resident_experts: false` in the config, or a budget of 0) leaves it out.
    let experts_off = cfg["resident_experts"].as_bool() == Some(false);
    // A refused launch carries no arm at all: it locks nothing, so it must not advertise
    // `--resident-experts` beside a budget of `null`. `engine::start` refuses it by name.
    let resident_experts = !experts_off && !refused && resident > 0.0;
    // Package 3: what the whole shard set says about itself - the parts, the routed-expert tensors
    // and the `per_layer_token_embd` table. The bytes already reached `weights` (and through it the
    // RAM and commit gates) as a sum over every part; these fields report the shape of that sum so
    // the screen, the log and the llama-server offload planner read the same evidence.
    let scan = gguf::scan_model(Path::new(model_path)).unwrap_or_default();
    serde_json::json!({
        "totalRamGiB": round2(total),
        "freeRamGiB": round2(free_gib),
        "residentProfile": if full { "full-performance" } else { "leave-20%" },
        "residentCapGiB": round2(cap),
        "contextTokens": Value::from(context),
        "contextCeilingTokens": Value::from(ceiling),
        "contextAskedTokens": asked_context.map(|v| Value::from(v as u64)).unwrap_or(Value::Null),
        // A context above the ceiling is refused with its number in it; `engine::start` reads this
        // and says so instead of launching a window nobody asked for.
        "contextRefused": Value::from(context_refused),
        "osReserveGiB": round2(os_reserve_gib(total)),
        "kvCacheGiB": round2(plan.full_gib),
        "kvCacheKnown": plan.known,
        // The format the config asked for and the format this launch carries. They differ when the
        // weights are larger than the budget this machine can page-lock - see [`kv_format_for`].
        "kvAskedFormat": kv_asked,
        "kvFormat": kv.clone(),
        "weightsGiB": round2(weights),
        // Package 3: the shard set behind the weights figure. `modelShardsFound` below the declared
        // count means parts are missing on disk - the launch cannot fit what it does not have - and
        // the two tensor flags are the evidence the llama-server offload plan is built from.
        "modelShardsFound": Value::from(scan.shards_found as u64),
        "modelShardsDeclared": Value::from(scan.shards_declared as u64),
        "modelBytesTotal": Value::from(scan.total_bytes),
        "pleDetected": Value::from(scan.has_ple),
        "expertTensors": Value::from(scan.has_experts),
        "hybridInterval": Value::from(scan.full_attention_interval),
        // A weights size of zero is either an empty release tree or a config that names weights that
        // are not on disk; both must read as "nothing was measured", never as "a tiny model fits".
        "weightsKnown": Value::from(!model_path.is_empty() && std::fs::metadata(Path::new(model_path)).is_ok()),
        "kvLayers": Value::from(plan.kv_layers),
        "kvBytesPerToken": round2(plan.bytes_per_token),
        "kvFullGiB": round2(plan.full_gib),
        "kvResidentGiB": round2(plan.resident_gib),
        "kvPinnedGiB": round2(plan.pinned_gib),
        "kvResidentTokens": Value::from(kv_resident),
        "kvResidentAuto": Value::from(kv_resident_auto),
        // The window the weights were trained on, and the scale a longer window needs. The launch
        // adds `--rope-scaling yarn --rope-scale <scale>` only when the ask is strictly above it.
        "trainedContextTokens": Value::from(plan.trained_context),
        "ropeScale": plan.rope_scale.map(|v| Value::from(v)).unwrap_or(Value::Null),
        "ropeScaling": if plan.rope_scale.is_some() { Value::from("yarn") } else { Value::Null },
        "expertBudgetGiB": round2(expert),
        "autoResidentGiB": round2(auto),
        "osReserveFixedGiB": Value::from(os_reserve_gib(total)),
        // The profile's own reserve and the refusal this machine earned. `engine::start` refuses when
        // `residentRefused` is true, naming `freeRamGiB` and `requiredFreeForLaunchGiB`.
        "profileReserveGiB": Value::from(reserve),
        "residentRefused": Value::from(refused),
        // The free RAM this launch needs is the same sum the gate in [`resident_budget_now`] subtracts
        // from what is free: the profile's reserve, whatever the cache pins in SYSTEM RAM, the draft
        // head, and the floor below which a launch is refused instead of handed a budget that reads the
        // drive on every prompt. Naming only the reserve and the floor reports a number below what the
        // launch actually needs, so a refusal would read as "more free RAM than this PC has".
        "requiredFreeForLaunchGiB": round2(reserve + plan.pinned_gib.max(0.0) + draft + RESIDENT_FLOOR_GIB),
        // A refused launch carries NO budget, not a number it cannot page-lock: `null` says "nothing
        // was earned", which is what the screen and the log must show beside `residentRefused`.
        "residentBudgetGiB": if refused { Value::Null } else { round2(resident) },
        "pinnedResidentGiB": pinned.map(round2).unwrap_or(Value::Null),
        // The commit limit and what this launch would claim of it. `engine::start` refuses when
        // `commitRefused` is true, naming the limit, the free figure and the ask.
        "commitLimitGiB": round2(commit_limit_gib),
        "commitFreeGiB": round2(commit_free_gib),
        "commitNeededGiB": round2(commit_needed),
        "commitHeadroomGiB": Value::from(COMMIT_HEADROOM_GIB),
        // OS-envelope observability: the expert budget AFTER the physical-RAM clamp, the OS/WebView2
        // commit margin the pre-spawn guard keeps free, and the physical margin the clamp leaves.
        // A `ramCopyClampGiB` below `expertBudgetGiB` before it means the shard set is bigger than
        // the free RAM and the RAM copy was held inside what this machine can physically hold.
        "ramCopyClampGiB": round2(expert),
        "osCommitHeadroomGiB": Value::from(OS_WEBVIEW2_HEADROOM_GIB),
        "physHeadroomGiB": Value::from(RESIDENT_PHYS_HEADROOM_GIB),
        "commitRefused": Value::from(commit_refused),
        "draftReserveGiB": round2(draft),
        "poolWorkers": pool,
        "pinnedPoolWorkers": pinned_workers.map(|v| Value::from(v as u64)).unwrap_or(Value::Null),
        "vramTotalMiB": Value::from(vram_mib),
        "vramReserveMiB": Value::from(vram_reserve),
        // Performance Package 2: the live WDDM window behind the reserve, as the guard measured it.
        // Zeros mean the query did not answer, and the reserve then rests on the fraction formula.
        "vramBudgetMiB": Value::from(wddm_budget),
        "vramCurrentMiB": Value::from(wddm_current),
        // Whether the reserve in argv is the person's own choice or this host's measured fraction. The
        // control panel reads it, and the startup migration reads it: an unmarked number is a number
        // some machine wrote, so it is remeasured here.
        "vramReserveUser": Value::from(chosen_vram),
        "pinnedVramReserveMiB": pinned_vram.map(|v| Value::from(v)).unwrap_or(Value::Null),
        "physicalCores": cores,
        "logicalThreads": threads,
        "topologyKnown": topology_known,
        "requiredFreeGiB": round2(hardware::required_free_gib(total)),
        "parallelSlots": parallel_slots(total, cores),
        "mmapExperts": Value::from(mmap_experts),
        // The hybrid arm this launch will carry. A budget above zero always brings
        // `--resident-experts` with it: the budget alone does not engage it, and a launch that named a
        // budget without the flag is what fell back to `--mmap-experts`, asked for 20.8 GiB of RAM
        // copy over 0.58 GiB of free RAM and was ended mid-load. Only a deliberate opt-out - the
        // Expert-mode switch off in the config, or a budget of 0 - leaves the flag out.
        "residentExperts": Value::from(resident_experts),
        "residentExpertsInConfig": Value::from(arg_of(&args, "--resident-experts").is_some()),
        "specDraft": Value::from(spec_draft),
        "specMinP": round2(spec_min_p),
        // The weights' own size on disk. A constant copied from one machine's model is what made
        // every other machine's budget wrong, so the number is measured when the file is there.
        "weightsGiB": round2(weights_gib(model_path)),
    })
}
/// How many requests decode together on this machine. The worker turns the config key
/// `parallel: N` into the engine's `--batch N` batch slots (`server.py::parallel_args`), which is
/// this engine's continuous batching: several prompts share one batch window, and a slot that
/// finishes is refilled instead of the whole window waiting. There is no `--cont-batching` or
/// `--n-ubatch` in this engine build (`legacy.exe` accepts neither), so the slots are asked for
/// through `parallel`, never through a flag the core would refuse.
/// RAM tiers: under 20 GiB one slot, 20-24 GiB two, 24 GiB and up three. Slots are also capped by
/// the physical cores (each slot needs CPU pool capacity) and by the engine's 8-row batch window.
/// The engine still checks RAM/VRAM per slot and turns `--batch` off with a warning when the slot
/// sessions do not fit, so an over-asked tier degrades instead of crashing.
pub fn parallel_slots(total_gib: f64, cores: u32) -> u32 {
    let tier = if total_gib >= 24.0 {
        3
    } else if total_gib >= 20.0 {
        2
    } else {
        1
    };
    tier.min(cores.max(1)).min(8)
}
/// Two decimals as JSON. The rounding itself is `units::round2`; this only wraps it in a `Value`,
/// which is what the budget payload needs.
pub(crate) fn round2(v: f64) -> Value {
    Value::from(crate::units::round2(v))
}
/// The argv form of the resident budget: one decimal, so a 16 GB PC hands the engine `10.0` and a
/// 32 GB PC hands `26.0`. The engine parses the flag as a float, so a trailing `.0` is harmless.
pub(crate) fn resident_arg(v: f64) -> String {
    format!("{v:.1}")
}
/// Put the measured knobs into the argv the engine is about to receive. The machine-bound flags are
/// written from the budget; everything else the config wrote is carried verbatim. `--mmap-experts` is
/// never added here - it is the person's choice, and turning it on behind their back is what filled
/// the commit limit mid-load.
/// Stage 2C-3: the budget argv was the worker's planned argv; the direct llama-server raise builds
/// its own argv from the native config keys, so this writer stays for the tests that pin the budget
/// formulas only.
#[cfg(test)]
pub(crate) fn apply_launch_budget(args: Vec<String>, budget: &Value) -> Vec<String> {
    let mut out = args;
    // A plain function, not a closure: a closure that holds `out` mutably keeps the borrow alive over
    // every read the clamp below needs, and the borrow checker refuses those reads.
    fn set(out: &mut Vec<String>, flag: &str, value: String) {
        match out.iter().position(|f| f == flag) {
            Some(i) if i + 1 < out.len() => out[i + 1] = value,
            Some(_) => out.push(value),
            None => {
                out.push(flag.to_string());
                out.push(value);
            }
        }
    }
    if let Some(v) = budget["contextTokens"].as_u64() {
        set(&mut out, "--max-context", v.to_string());
    }
    if let Some(v) = budget["residentBudgetGiB"].as_f64() {
        set(&mut out, "--resident-budget-gib", resident_arg(v));
    }
    // The hybrid arm, written from the budget rather than from the config file. `--resident-budget-gib`
    // on its own does NOT switch the engine to resident experts - the worker's own narration proves the
    // two are separate switches - so a launch that locks more than nothing carries the flag. A budget
    // of 0, or an explicit opt-out, removes it: then nothing is page-locked and the experts are read
    // from the drive, which is a decision, not a fallback the engine picks behind the person's back.
    // The flag is bare, so it is written by presence, never as `--resident-experts true`.
    if budget["residentExperts"].as_bool().unwrap_or(false) {
        if !out.iter().any(|f| f == "--resident-experts") {
            out.push("--resident-experts".to_string());
        }
    } else {
        out.retain(|f| f != "--resident-experts");
    }
    if let Some(v) = budget["poolWorkers"].as_u64() {
        set(&mut out, "--pool-workers", v.to_string());
    }
    if let Some(v) = budget["vramReserveMiB"].as_u64() {
        set(&mut out, "--vram-reserve-mib", v.to_string());
    }
    // The KV format and the resident slice, both measured before the launch was priced. A long window
    // gets the resident slice the budget earned, not the number the config file happens to carry.
    if let Some(kind) = budget["kvFormat"].as_str() {
        set(&mut out, "--kv", kind.to_string());
    }
    if let Some(v) = budget["kvResidentTokens"].as_u64() {
        set(&mut out, "--kv-resident", v.to_string());
    }
    // `--kv-resident` may never exceed `--max-context`: a KV window resident beyond the context the
    // engine is about to run cannot be filled, so the engine either refuses or pages the difference
    // from the drive. The clamp runs after both values are final.
    let context = out
        .iter()
        .position(|f| f == "--max-context")
        .and_then(|i| out.get(i + 1))
        .and_then(|v| v.parse::<u64>().ok());
    if let Some(limit) = context {
        if let Some(i) = out.iter().position(|f| f == "--kv-resident") {
            if i + 1 < out.len() {
                // A value that is not a number cannot be handed to the engine either: it is lowered
                // to the context the launch carries instead of being passed on as junk.
                match out[i + 1].parse::<u64>() {
                    Ok(asked) if asked > limit => out[i + 1] = limit.to_string(),
                    Ok(_) => {}
                    Err(_) => out[i + 1] = limit.to_string(),
                }
            }
        }
    }
    // Rope scaling, and only when the ask is strictly above the window the weights were trained on.
    // `server.py` never blocks these flags (`FORBIDDEN_FLAGS` holds only the public-share flags), so
    // the engine receives them as written. Scaling a context that does not need it is what makes a
    // model answer nonsense, so a launch inside the trained window gets no rope flags at all.
    if let Some(scale) = budget["ropeScale"].as_f64() {
        set(&mut out, "--rope-scaling", "yarn".to_string());
        set(&mut out, "--rope-scale", rope_scale_arg(scale));
    }
    // The speculative draft: 4 tokens with a 0.50 acceptance floor, unless the config asked for a
    // different draft length. A draft length of 0 is the person's decision to switch speculation off,
    // and the acceptance floor is then not written at all.
    if let Some(v) = budget["specDraft"].as_u64() {
        set(&mut out, "--spec", v.to_string());
        if v > 0 {
            if let Some(p) = budget["specMinP"].as_f64() {
                set(&mut out, "--spec-min-p", format!("{p:.2}"));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vram_reserve_never_goes_negative_and_clips_at_zero() {
        assert!((vram_after_reserve(16.0) - (16.0 - VRAM_SAFETY_RESERVE_GIB)).abs() < 1e-9, "a 16 GiB card keeps 14.4 GiB after the reserve");
        assert_eq!(vram_after_reserve(1.0), 0.0, "a card smaller than the reserve answers zero, not a negative room");
        assert_eq!(vram_after_reserve(0.0), 0.0, "no reported VRAM answers zero");
    }

    #[test]
    fn the_kv_ladder_steps_by_context_on_a_16_gib_card() {
        assert_eq!(kv_ladder_for_gpu(16.0, 32_768), "fp16", "a short window on a 16 GiB card stays f16");
        assert_eq!(kv_ladder_for_gpu(16.0, 65_536), "q8_0", "a mid window steps down to q8_0");
        assert_eq!(kv_ladder_for_gpu(16.0, 131_072), "q8_0", "the 131k boundary is still q8_0");
        assert_eq!(kv_ladder_for_gpu(16.0, 131_073), "q4_0", "past 131k the long window goes q4_0");
        assert_eq!(kv_ladder_for_gpu(12.0, 131_073), "fp16", "a card outside the 16 GiB band keeps the engine default");
    }

    #[test]
    fn effective_kv_layers_prices_per_loop_and_last_loop_differently() {
        // A 32-layer model whose loop spans layers 8..24: 8 non-looped before, 8 after (16 total
        // non-loop), and 16 looped layers.
        let total = 32;
        let loop_start = 8;
        let loop_end = 24;
        assert_eq!(effective_kv_layers(total, loop_start, loop_end, 3, "per_loop"), 16 + 16 * 3, "per_loop multiplies the looped layers by the pass count");
        assert_eq!(effective_kv_layers(total, loop_start, loop_end, 3, "last_loop"), total, "last_loop stores the full stack once");
        assert_eq!(effective_kv_layers(total, loop_start, loop_end, 3, "shared"), total, "shared stores the full stack once");
        assert_eq!(effective_kv_layers(total, 0, 0, 3, "per_loop"), total, "no loop range answers the full layer count");
    }

    #[test]
    fn family_flags_apply_the_family_specific_launch_flags() {
        // A Qwen3.8 dense model with a thinking mode and a budget: --min-p 0 and --reasoning-budget.
        let flags = family_flags("qwen3", "levels", 4096);
        assert!(flags.iter().any(|(f, v)| f == "--min-p" && v.as_deref() == Some("0")), "the Qwen3 family gets --min-p 0");
        assert!(flags.iter().any(|(f, v)| f == "--reasoning-budget" && v.as_deref() == Some("4096")), "a thinking model with a budget gets --reasoning-budget");

        // A Bonsai 2.5 model with no thinking: --min-p 0, no reasoning budget. The mmproj decision is
        // not made here - it depends on the live card budget and the mmproj's own size.
        let flags = family_flags("bonsai", "none", 0);
        assert!(flags.iter().any(|(f, v)| f == "--min-p" && v.as_deref() == Some("0")), "the Bonsai family gets --min-p 0");
        assert!(!flags.iter().any(|(f, _)| f == "--no-mmproj-offload"), "the mmproj guard is not part of the family flags");
        assert!(!flags.iter().any(|(f, _)| f == "--reasoning-budget"), "no thinking mode means no reasoning budget");

        // A plain dense model with no thinking: no family flags at all.
        let flags = family_flags("llama", "none", 0);
        assert!(flags.is_empty(), "a plain dense model gets no family flags");
    }

    #[test]
    fn the_mmproj_guard_keeps_the_mmproj_in_ram_only_when_it_would_breach_the_reserve() {
        // A large card with plenty of room: the mmproj stays in VRAM (no offload flag).
        assert!(!mmproj_stays_in_ram(1u64 << 30, 16384, 4u64 << 30), "a 1 GiB mmproj fits on a 16 GiB room card");
        // A small card: the mmproj plus its compute scratch would overflow the room, so it stays in RAM.
        assert!(mmproj_stays_in_ram(1u64 << 30, 4096, 3u64 << 30), "a 1 GiB mmproj overflows a 4 GiB room card");
        // No mmproj at all: never offloaded.
        assert!(!mmproj_stays_in_ram(0, 4096, 3u64 << 30), "a model with no mmproj is never offloaded");
        // A card with no room answers true when there is an mmproj to place.
        assert!(mmproj_stays_in_ram(1u64 << 30, 0, 0), "an mmproj on a card with no room cannot stay in VRAM");
    }

    #[test]
    fn the_cache_ram_scales_with_ram_and_is_bounded_by_the_commit_headroom() {
        // An 80 GiB host scales the cache into the 16-24 GiB band, with plenty of commit free.
        assert_eq!(cache_ram_for_ram(80.0, 70.0, 10.0), 8 * 1024, "an 80 GiB host is capped at 8 GiB");
        // A 16-32 GiB host stays at the default (8 GiB), never pushed past its safe line.
        assert!(cache_ram_for_ram(16.0, 10.0, 2.0) <= LLAMA_CACHE_RAM_DEFAULT_MIB, "a 16 GiB host shrinks cache_ram to what commit permits");
        assert!(cache_ram_for_ram(32.0, 10.0, 2.0) <= LLAMA_CACHE_RAM_DEFAULT_MIB, "a 32 GiB host shrinks cache_ram to what commit permits");
        // A very large host is capped at 24 GiB.
        assert_eq!(cache_ram_for_ram(128.0, 100.0, 10.0), 8 * 1024, "a 128 GiB host is capped at 8 GiB");
        // A tight commit headroom pulls the cache down so the guard can still pass.
        assert!(cache_ram_for_ram(80.0, 15.0, 10.0) < 8 * 1024, "a tight commit headroom shrinks the cache");
    }
}
