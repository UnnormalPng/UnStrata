//! Compatibility layer for the original Legacy interface bundle.
//!
//! The bundle asks the host for eleven facts on boot (setup, hardware, models, engine, serving,
//! monitor, skills, providers, image models, runtime, workspaces) and then drives its screens from
//! them. Every answer here is built from THIS app's own state: the engine it raised itself, the
//! hardware it measured, the GGUF files it found on disk. Nothing is forwarded to a foreign host  - 
//! an unknown route still answers 404 with the reason.
//!
//! Shapes follow the bundle's own readers (`library.variants`, `serving.instances`,
//! `runtime.instances`, `monitor.context`, `hardware.gpus`), because those lists are read with
//! `.find()`/`.map()` without a guard: a missing field would throw inside React and the screen
//! would fall into the error boundary.

use crate::engine;
use crate::hardware;
use crate::AppState;
use hyper::StatusCode;
use serde_json::Value;
use std::path::{Path, PathBuf};
mod catalog;
mod fonts;
mod prefs;
mod storage;
mod session_keep;
pub(crate) use session_keep::{create_unique_temp_file, rename_over};
mod telemetry;
mod themes;
// The settings the window paints live in one file on disk; the prompt pass reads them back through this
// alias so a stored preference (how pictures are read, how often frames are sampled) is what the host acts
// on rather than a guess repeated at every layer.
pub(crate) use prefs::{
    merge_write as prefs_merge_write,
    read as prefs_snapshot,
    timeout_seconds as pref_timeout_seconds,
    DEFAULT_RESPONSE_TIMEOUT_SEC,
    DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
};
#[cfg(test)]
mod tests;

pub use catalog::{catalog, display_path, library, model_paths_add, model_paths_remove, model_paths_view, models_roots, purge_ghost_model_paths, resolve_weights, scan_models, strip_verbatim_prefix};
pub use storage::{
    atomic_write_bytes, atomic_write_file, delete_message, delete_schema, delete_instruction, edit_message, export_session, image_models, import_session, load_profile, load_instruction,
    load_schema, memories, memory_index, patch_session_meta, projects, projects_write, providers, rename_session, purge_stale_write_temps, save_memory,
    install_skill_checked, save_schema, save_session, save_instruction, schemas, search, sessions, setup, skills, skill_folders, skill_meta_from_body, skill_names, skill_state, tasks,
    workspaces, instructions,
};
pub use telemetry::hardware_bundle;
use catalog::model_id_of;
use storage::{create_skill, delete_session, delete_skill, log_tail, read_session, save_run_settings, save_tasks, save_turn_versions, set_skill, turn_versions};
/* Wave 4: the run store's reader travels as its own re-export so the Plan / Build law in
   api::tools can read the mode through the same door the run-settings door writes it. */
pub use storage::run_settings;
pub(crate) use storage::{is_plan_mode_active, with_build_mode_write_gate};

pub(crate) use storage::session_path;
#[cfg(test)]
pub(crate) use storage::{safe_id, sessions_dir};

#[cfg(test)]
pub use storage::memories_dir;
pub enum Reply {
    Json(Value, StatusCode),
    /// Load one model: api.rs owns the engine lifecycle, so the start happens there.
    Load(String),
    /// Release the weights.
    Unload,
    /// Stop and raise the same engine again.
    Restart,
    /// The live event stream (monitor frames every second).
    Events,
}

/// The resident KV window the run config asks for (`--kv-resident`). This is NOT the ceiling  - 
/// it is how much of the KV stays resident. The ceiling is `context_max()` below.
pub const CONTEXT_MAX: u64 = 32768;
/// The release's default context window in the screens' words. This is a default and nothing more:
/// the window a launch will actually carry is `context_label(state)`, read from the run config.
pub const DEFAULT_CONTEXT_LABEL: &str = "32k";

/// The context the engine itself reported while coming up (the worker's `READY <ctx>` line, which
/// it publishes on `/props` and `/config`). A run config may ask for more than the engine serves  - 
/// asking for 65536 while the engine serves 32768 would let a prompt overflow the KV, so the
/// ceiling the interface offers is the smaller of the two. No sample means no engine: the declared
/// value stands alone.
pub static REPORTED_CTX: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

pub fn note_reported_ctx(sample: &Value) {
    // Phase 9, item 5: the same fact is spelled four ways across the engines this host drives.
    // llama-server nests it under `default_generation_settings`, the facade publishes `n_ctx` at the
    // top or under `meta`, a vLLM-style build names `max_model_len`, and a debug endpoint hands the
    // number out per slot. The first one present wins; none present means no sample, never a guess.
    let n = sample["default_generation_settings"]["n_ctx"]
        .as_u64()
        .or_else(|| sample["meta"]["n_ctx"].as_u64())
        .or_else(|| sample["n_ctx"].as_u64())
        .or_else(|| sample["max_context"].as_u64())
        .or_else(|| sample["max_model_len"].as_u64())
        .or_else(|| sample["slots"].get(0)?["n_ctx"].as_u64());
    if let Some(n) = n {
        if n > 0 {
            *REPORTED_CTX.lock().unwrap_or_else(|p| p.into_inner()) = Some(n);
        }
    }
}

pub fn clear_reported_ctx() {
    *REPORTED_CTX.lock().unwrap_or_else(|p| p.into_inner()) = None;
}

pub fn reported_ctx() -> Option<u64> {
    *REPORTED_CTX.lock().unwrap_or_else(|p| p.into_inner())
}

/// Whether the engine's own answer says the WEIGHTS are in memory right now. A lazy raise brings the
/// HTTP facade up long before the model is read, so `phase == "Running"` alone is not proof of a
/// load: this comes from the worker's own `loaded` field. No sample means nothing was asked  - 
/// `None`, never a guess.
pub static WEIGHTS_LOADED: std::sync::Mutex<Option<bool>> = std::sync::Mutex::new(None);

pub fn note_weights_loaded(sample: &Value) {
    if let Some(v) = sample["loaded"].as_bool() {
        *WEIGHTS_LOADED.lock().unwrap_or_else(|p| p.into_inner()) = Some(v);
    }
}

pub fn clear_weights_loaded() {
    *WEIGHTS_LOADED.lock().unwrap_or_else(|p| p.into_inner()) = None;
}

pub fn weights_loaded() -> Option<bool> {
    *WEIGHTS_LOADED.lock().unwrap_or_else(|p| p.into_inner())
}

/// A value that follows a flag in the run config's argument list (`--max-context 262144`).
fn arg_u64(cfg: &Value, flag: &str) -> Option<u64> {
    let args = cfg["args"].as_array()?;
    let index = args.iter().position(|a| a.as_str() == Some(flag))?;
    args.get(index + 1).and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok())))
}

/// The same read for a flag whose value is a word (`--kv q8_0`): the settings door writes these
/// with `set_arg`, so the readback below answers what the next launch will really carry.
fn arg_str(cfg: &Value, flag: &str) -> Option<String> {
    let args = cfg["args"].as_array()?;
    let index = args.iter().position(|a| a.as_str() == Some(flag))?;
    args.get(index + 1).and_then(|v| v.as_str()).map(String::from)
}

/// The KV format label this host will launch with. WHY it is read and not written down: the
/// settings door writes `--kv` into the run config, the launch reads that same flag, and a panel
/// that printed a constant beside it would show a format the next launch never carries. With no
/// config naming a format, the answer is the memory ladder's own choice for this card and this
/// window - the same pair of numbers the launch is built from.
fn format_kv_word(raw: &str) -> String {
    match raw.to_ascii_lowercase().as_str() {
        "q8_0" | "int8" => String::from("INT8"),
        "q4_0" => String::from("Q4_0"),
        "f16" | "fp16" => String::from("FP16"),
        "f8_e4m3" => String::from("FP8"),
        "k8v4" => String::from("K8V4"),
        other => other.to_string(),
    }
}

fn kv_label(state: &AppState, context_tokens: u64) -> String {
    let flag_val = |cfg: &Value, names: &[&str]| -> Option<String> {
        let args = cfg["args"].as_array()?;
        for name in names {
            if let Some(v) = arg_str(cfg, name) {
                return Some(v);
            }
            let prefix = format!("{name}=");
            if let Some(v) = args.iter().filter_map(Value::as_str).find_map(|a| a.strip_prefix(&prefix)) {
                return Some(v.to_string());
            }
        }
        None
    };
    if let Some(active) = active_launch_config(state) {
        let k = flag_val(&active, &["-ctk", "--cache-type-k"]);
        let v = flag_val(&active, &["-ctv", "--cache-type-v"]);
        match (k.as_deref(), v.as_deref()) {
            (Some(k), Some(v)) if k.eq_ignore_ascii_case(v) => return format_kv_word(k),
            (Some(k), Some(v)) => return format!("{}/{}", format_kv_word(k), format_kv_word(v)),
            (Some(k), None) | (None, Some(k)) => return format_kv_word(k),
            (None, None) => {}
        }
    }
    let chosen = engine::run_config(&state.exe_dir, &state.data_dir)
        .map(|(_, cfg)| {
            let model = cfg["model_path"].as_str().unwrap_or("").to_string();
            engine::packs::apply_profile_to_config(&state.data_dir, &model, cfg)
        })
        .and_then(|cfg| {
            let k = cfg.get("cache_type_k").and_then(Value::as_str).map(String::from);
            let v = cfg.get("cache_type_v").and_then(Value::as_str).map(String::from);
            match (k.as_deref(), v.as_deref()) {
                (Some(k), Some(v)) if k.eq_ignore_ascii_case(v) => Some(k.to_string()),
                (Some(k), Some(v)) => Some(format!("{}/{}", format_kv_word(k), format_kv_word(v))),
                (Some(k), None) | (None, Some(k)) => Some(k.to_string()),
                (None, None) => arg_str(&cfg, "--kv"),
            }
        })
        .unwrap_or_else(|| {
            let vram_gib = hardware::gpu_vram_mib() as f64 / 1024.0;
            engine::kv_ladder_for_gpu(vram_gib, context_tokens).to_string()
        });
    if chosen.contains('/') { chosen } else { format_kv_word(&chosen) }
}

fn active_launch_config(state: &AppState) -> Option<Value> {
    let running = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
    running.as_ref().map(|running| engine::read_json(&running.config_path)).filter(|cfg| cfg.is_object())
}

pub(crate) fn reparse_decision(is_symlink: bool, is_reparse_point: bool) -> bool {
    is_symlink || is_reparse_point
}

pub(crate) fn path_is_reparse(path: &Path, meta: &std::fs::Metadata) -> bool {
    reparse_decision(meta.file_type().is_symlink(), crate::win::is_reparse_point(path))
}

pub(crate) fn valid_sidecar_shape(name: &str) -> bool {
    !name.is_empty()
        && !name.chars().any(|ch| ch.is_control() || matches!(ch, '?' | '*' | '"' | '<' | '>' | '|'))
        && crate::path_gate::validate_shape(name).is_ok()
}

fn sidecar_name_is_bare(name: &str) -> bool {
    name == "mock" || (!name.contains('/') && !name.contains('\\') && !name.contains(':'))
}

pub(crate) fn confined_model_parts(exe_dir: &Path, data_dir: &Path, path: &Path) -> Option<Vec<PathBuf>> {
    let mut roots = engine::confined_model_roots(exe_dir, data_dir, &models_roots(exe_dir, data_dir));
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        roots.push(parent.to_path_buf());
    }
    engine::gguf::shard_group_with_validator(path, |candidate| {
        engine::confined_model_candidate(&roots, data_dir, candidate)
    })
}

pub(crate) fn confined_model_path(exe_dir: &Path, data_dir: &Path, raw: &str) -> Option<PathBuf> {
    if !valid_sidecar_shape(raw) {
        return None;
    }
    let path = engine::resolve_launch_model_path(exe_dir, data_dir, raw)?;
    confined_model_parts(exe_dir, data_dir, &path)?;
    Some(path)
}

fn sidecar_model_value(exe_dir: &Path, data_dir: &Path, name: &str, resolve_path: bool) -> Option<String> {
    if !valid_sidecar_shape(name) {
        return None;
    }
    if sidecar_name_is_bare(name) {
        return Some(name.to_string());
    }
    let path = confined_model_path(exe_dir, data_dir, name)?;
    if resolve_path {
        Some(strip_verbatim_prefix(&path.display().to_string()))
    } else {
        Some(name.to_string())
    }
}

pub(crate) fn confined_weights_gib(exe_dir: &Path, data_dir: &Path, raw: &str) -> f64 {
    if raw.is_empty() {
        return 0.0;
    }
    let Some(path) = engine::resolve_launch_model_path(exe_dir, data_dir, raw) else {
        return 0.0;
    };
    let Some(parts) = confined_model_parts(exe_dir, data_dir, &path) else {
        return 0.0;
    };
    let mut total = 0u64;
    for part in parts {
        let Ok(meta) = std::fs::symlink_metadata(&part) else {
            return 0.0;
        };
        if !meta.is_file() || path_is_reparse(&part, &meta) {
            return 0.0;
        }
        total = match total.checked_add(meta.len()) {
            Some(total) => total,
            None => return 0.0,
        };
    }
    total as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn declared_context(cfg: &Value) -> Option<u64> {
    cfg.get("ctx_size").and_then(Value::as_u64)
        .or_else(|| arg_u64(cfg, "--max-context"))
        .or_else(|| arg_u64(cfg, "-c"))
}

fn cap_reported_context(declared: u64) -> u64 {
    match reported_ctx() {
        Some(reported) if reported > 0 => reported.min(declared),
        _ => declared,
    }
}

/// The model path in the actual launch record, when an engine is running. The sidecar is written
/// with the final argv, so it is the authoritative source for the active context and profile.
pub(crate) fn active_model_path(state: &AppState) -> Option<String> {
    let name = active_launch_config(state)?.get("model").and_then(Value::as_str)?.to_string();
    sidecar_model_value(&state.exe_dir, &state.data_dir, &name, false)
}

/// The context ceiling this engine actually serves: the final launch argv when a tree is running,
/// otherwise the run config or the requested model's isolated profile. The resident KV number is
/// never substituted for the ceiling.
pub fn context_max(state: &AppState) -> u64 {
    effective_max_context_for_model(state, None)
}

/// The ceiling in the words the screens print: 65536 reads "64k", 32768 reads "32k".
fn context_label(state: &AppState) -> String {
    let ceiling = context_max(state);
    if ceiling % 1024 == 0 {
        format!("{}k", ceiling / 1024)
    } else {
        ceiling.to_string()
    }
}

/// How much KV stays resident, read from `--kv-resident`.
pub fn resident_tokens(state: &AppState) -> u64 {
    engine::run_config(&state.exe_dir, &state.data_dir)
        .and_then(|(_, cfg)| arg_u64(&cfg, "--kv-resident"))
        .unwrap_or(CONTEXT_MAX)
        .min(context_max(state))
}

/// The one context number every screen and every prompt path reads. A running launch keeps its
/// actual argv window; before a raise, the named model's `ctx_size` profile is applied in memory.
pub fn effective_max_context(state: &AppState) -> u64 {
    effective_max_context_for_model(state, None)
}

/// Resolve the context for one model without writing the shared run config. An active launch wins
/// only when it belongs to that model; otherwise the requested model's profile is the override.
pub fn effective_max_context_for_model(state: &AppState, model: Option<&str>) -> u64 {
    if crate::engine::backend_of(&state.exe_dir, &state.data_dir).0 != "external" {
        if let Some(active) = crate::compat::active_model_path(state) {
            let same_model = model.is_none_or(|wanted| wanted.is_empty()
                || engine::model_key(wanted) == engine::model_key(&active));
            if same_model {
                if let Some(eph) = crate::engine::ephemeral_ladder_ctx_for(&active) {
                    return cap_reported_context(eph);
                }
            }
        }
    }
    if let Some(cfg) = active_launch_config(state) {
        let active_model = cfg.get("model").and_then(Value::as_str).unwrap_or("");
        let same_model = model.is_none_or(|wanted| wanted.is_empty()
            || engine::model_key(wanted) == engine::model_key(active_model));
        if same_model {
            return cap_reported_context(declared_context(&cfg).unwrap_or(CONTEXT_MAX));
        }
    }
    let base_cfg = engine::run_config(&state.exe_dir, &state.data_dir)
        .map(|(_, cfg)| cfg)
        .unwrap_or_else(|| serde_json::json!({ "args": [] }));
    let target_model = model
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .or_else(|| base_cfg.get("model_path").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_default();
    let effective_cfg = engine::packs::apply_profile_to_config(&state.data_dir, &target_model, base_cfg);
    let declared = declared_context(&effective_cfg).unwrap_or(CONTEXT_MAX);
    cap_reported_context(declared)
}

/// Two decimals and one decimal come from `units`, so a number a screen prints is the same number a
/// launch applied.
use crate::units::{round1, round2};

/// The KV of the next launch, priced from the weights file itself: the whole window, the slice that
/// stays resident on the card, and the remainder Windows page-locks. `known: false` when the file
/// cannot be read, so a screen shows "not measured" instead of a borrowed number.
fn kv_split(state: &AppState) -> Value {
    let Some((_, cfg)) = engine::run_config(&state.exe_dir, &state.data_dir) else {
        return serde_json::json!({ "known": false });
    };
    let model = engine::resolved_model_path(&cfg, &state.exe_dir).unwrap_or_default();
    let plan = engine::kv_plan(&cfg, &model);
    serde_json::json!({
        "known": plan.known,
        "kvFormat": String::from(plan.kv_format.as_str()),
        "kvLayers": plan.kv_layers,
        "kvBytesPerToken": round2(plan.bytes_per_token),
        "kvFullGiB": round2(plan.full_gib),
        "kvResidentGiB": round2(plan.resident_gib),
        "kvPinnedGiB": round2(plan.pinned_gib),
        "tokensFull": plan.tokens_full,
        "tokensResident": plan.tokens_resident,
        "trainedContextTokens": plan.trained_context,
        "ropeScale": plan.rope_scale,
    })
}

/// The context sizes the interface may offer: the release's own ladder, up to the ceiling this
/// engine serves. Powers of two alone skipped 200 000 and 384 000, the two sizes a 512 288-token
/// window is actually set to.
fn context_ladder(state: &AppState) -> Vec<u64> {
    let ceiling = context_max(state);
    engine::CONTEXT_LADDER.iter().copied().filter(|size| *size <= ceiling).collect()
}

fn ok(value: Value) -> Reply {
    Reply::Json(value, StatusCode::OK)
}

fn refused(reason: &str) -> Reply {
    Reply::Json(serde_json::json!({ "error": String::from(reason) }), StatusCode::BAD_REQUEST)
}

fn status_of(state: &AppState) -> engine::Status {
    let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner()).clone();
    // A Failed note written by an old raise can name weights this disk no longer holds - the pack was
    // swapped, renamed or deleted after the attempt, and the note still recites the traceback of that
    // raise. Re-showing it as the current error sends a person hunting for a file that is not there
    // (this is how a long-gone Qwen3.8-Flash-Next-5-TQ1_0.gguf kept appearing on a clean Models
    // screen). When nothing is running and the configured weights are not on disk, the note the
    // screens read is rewritten to today's fact: not a suppression of the failure, a correction of
    // its subject. The stored status keeps the original note; the process truth decides the wording.
    if status.phase == "Failed" && !engine_up(state) {
        let weights_present = engine::run_config(&state.exe_dir, &state.data_dir)
            .and_then(|(_, cfg)| engine::resolved_model_path(&cfg, &state.exe_dir))
            .map(|path| std::path::Path::new(path.as_str()).is_file())
            .unwrap_or(true);
        if !weights_present {
            status.note = String::from(
                "The engine is down and the weights its config names are not on this disk. The old failure note described an attempt at a file that no longer exists here. Press Load under \"On this disk\" to point the engine at a weight file that does.",
            );
        }
    }
    status
}

fn engine_up(state: &AppState) -> bool {
    // The two atomics, not a mutex and not a blocking connect: this is read on every monitor frame,
    // and a 120 ms blocking probe on the runtime thread is what stalled the window while a stream
    // was live. It also only reports an engine THIS process raised.
    state.engine_is_up()
}

/// The weights file the running engine was raised with, read back from the sidecar config it wrote.
fn loaded_model(exe_dir: &Path, data_dir: &Path) -> Option<String> {
    let path = engine::sidecar_path(data_dir, engine::engine_port());
    let text = std::fs::read_to_string(&path).ok()?;
    let cfg: Value = serde_json::from_str(&text).ok()?;
    let name = engine::sidecar_model(&cfg)?;
    /* Stage 4A: a name that claims to be a weights path but has no file behind it on this disk is a
       ghost - a swapped-out pack or a config that outlived its weights - and every screen must fall
       back to the clean "no model loaded" state instead of painting a name the disk cannot back.
       The mock engine names itself and carries no weights, so it is exempt; a bare id with no path
       separator is an id, not a file claim, and passes through untouched. */
    sidecar_model_value(exe_dir, data_dir, &name, true)
}

/// The KV cache the engine on this port is actually holding, in GiB, plus whether it was measured.
/// The sidecar file this process wrote carries the launch args (`--kv-resident`, `--kv`) and the
/// weights path, so the Monitor charges the cache the engine keeps between requests instead of
/// showing a budget that pretends the cache costs nothing. A stopped engine, a missing sidecar or a
/// pack whose metadata cannot be read charges `0.0` and says so - the same honest zero the launch
/// budget reports, never a number that looks measured.
fn live_kv_cache(state: &AppState) -> (f64, bool) {
    if !engine_up(state) {
        return (0.0, false);
    }
    let path = engine::sidecar_path(&state.data_dir, engine::engine_port());
    let Ok(text) = std::fs::read_to_string(&path) else {
        return (0.0, false);
    };
    let Ok(cfg) = serde_json::from_str::<Value>(&text) else {
        return (0.0, false);
    };
    let Some(name) = engine::sidecar_model(&cfg) else {
        return (0.0, false);
    };
    let Some(path) = confined_model_path(&state.exe_dir, &state.data_dir, &name) else {
        return (0.0, false);
    };
    engine::kv_cache_gib(&cfg, path.to_string_lossy().as_ref())
}
fn phase_word(state: &AppState) -> &'static str {
    match status_of(state).phase {
        "Running" => "idle",
        "Starting" => "reading",
        "Failed" => "error",
        "Missing" => "missing",
        _ => "idle",
    }
}

/// The phase the Monitor's badge board lights. The engine's live state is the honest source while a
/// sample exists; a raising engine is "reading"; with neither, the status word alone decides.
fn monitor_phase(state: &AppState, em: &Value) -> &'static str {
    match em["live"]["state"].as_str() {
        Some("reading") => "reading",
        Some("generating") | Some("thinking") => "generating",
        Some("error") => "error",
        _ => phase_word(state),
    }
}

/// The engine's last `/metrics` sample, taken by the watch task in `api.rs`. Two numbers on the
/// Monitor depend on it and nothing else does: the token rates and the expert/layer set the engine
/// holds in memory. A stopped engine has no sample, so those two read as null - never as zero,
/// which would be a made-up measurement.
pub static ENGINE_METRICS: std::sync::Mutex<Option<Value>> = std::sync::Mutex::new(None);

pub fn engine_metrics() -> Value {
    ENGINE_METRICS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
        .unwrap_or(Value::Null)
}

/// The metrics block the Monitor maps its tiles onto: `live` (speed, queue, context), `hardware`
/// (CPU, RAM, GPU, PCIe, disk), `history` (spark lines), `totals`, `requests`, `engine`.
///
/// While port 8080 answers this is the engine's own `/metrics` sample, so every tile shows a number
/// the engine measured. With no sample the block is null - a stopped engine has nothing to report,
/// and the host readings (CPU, RAM, VRAM, temperature, PCIe) reach the tiles through
/// `hardware_bundle`, which is read from NVML and Win32 regardless of the engine.
fn instance_metrics(em: Value) -> Value {
    if em.is_object() {
        em
    } else {
        Value::Null
    }
}

/// The instance phase in the words the Monitor's state badges understand. `ready` is not one of
/// them: handing it over made the badge board light "Error" for a healthy idle engine.
fn instance_phase(state: &AppState, em: &Value) -> &'static str {
    if matches!(status_of(state).phase, "Loading" | "Starting") {
        return "loading";
    }
    match em["live"]["state"].as_str() {
        Some("reading") => "reading",
        Some("generating") | Some("thinking") => "generating",
        Some("queued") => "idle",
        _ => "idle",
    }
}

/// The expert/layer set the engine holds in memory, as rows the Monitor list reads. Every field
/// comes from the engine's own INFO line; a stopped engine has zero rows, not a row of zeros.
fn engine_experts(em: &Value) -> Vec<Value> {
    let info = &em["engine"];
    if !info.is_object() {
        return Vec::new();
    }
    let mut rows: Vec<Value> = Vec::new();
    if let Some(mib) = info["arena_mib"].as_u64() {
        rows.push(serde_json::json!({ "id": "arena", "kind": "experts", "where": "RAM", "mib": mib, "gb": (mib as f64 / 1024.0).round() }));
    }
    if let Some(slots) = info["expert_slots"].as_u64() {
        rows.push(serde_json::json!({ "id": "slots", "kind": "expert-slots", "count": slots }));
    }
    if let Some(n) = info["resident_experts"].as_u64() {
        rows.push(serde_json::json!({ "id": "resident", "kind": "experts", "where": "resident", "count": n }));
    }
    if let Some(kv) = info["kv"].as_str() {
        rows.push(serde_json::json!({ "id": "kv", "kind": "kv", "quant": String::from(kv) }));
    }
    if let Some(v) = info["batch_slots"].as_u64() {
        rows.push(serde_json::json!({ "id": "batch", "kind": "batch-slots", "count": v }));
    }
    rows
}

/// Tokens the active conversation occupies, from the engine's own live counters: prompt plus what
/// it has generated while a request is in flight, otherwise the last finished request's totals.
/// Nothing here is estimated - no sample means no number.
fn context_used_tokens(em: &Value) -> u64 {
    let live = &em["live"];
    if matches!(live["state"].as_str(), Some("reading") | Some("generating") | Some("thinking")) {
        let prompt = live["prompt_tokens"].as_u64().unwrap_or(0);
        let generated = live["generated"].as_u64().unwrap_or(0);
        // The counters arrive as JSON numbers from the engine's own worker. Each one fits a u64 on
        // its own, but two of them added together could still overflow the counter width, and a
        // wrapped token count would print a small bar for a full context. Saturating keeps the
        // reading honest at the top of the range instead of inventing a reset.
        let used = prompt.saturating_add(generated);
        if used > 0 {
            return used;
        }
    }
    let totals = &em["totals"];
    totals["prompt_tokens"].as_u64().unwrap_or(0).saturating_add(totals["output_tokens"].as_u64().unwrap_or(0))
}

/// The Monitor screen reads `data.hardware` inside the monitor payload, so hardware rides along.
pub fn monitor(state: &AppState) -> Value {
    let status = status_of(state);
    let em = engine_metrics();
    // Measured, not remembered: the weights of the model this engine was raised with, the KV the
    // launch is going to cost, and the commit charge Windows still has room for.
    let loaded = loaded_model(&state.exe_dir, &state.data_dir).unwrap_or_default();
    let weights = confined_weights_gib(&state.exe_dir, &state.data_dir, &loaded);
    let kv = kv_split(state);
    let (commit_total_mb, commit_free_mb) = hardware::commit_mb();
    let commit_total = commit_total_mb as f64 / 1024.0;
    let commit_free = commit_free_mb as f64 / 1024.0;
    // The host readings are taken once per frame. `monitor_frame` runs on the watch tick, and the
    // bundle asks NVML, DXGI and Win32 for every call, so reading it twice per second doubled the
    // probe work on the hot path while both halves were supposed to be the same sample.
    let hw = hardware_bundle(state);
    let ram_total_gb = hw["memory"]["totalGb"].as_f64().unwrap_or(0.0);
    let ram_free_mb = hardware::free_ram_mb();
    let vram_total_mib = hardware::gpu_vram_mib();
    let (wddm_budget_mib, wddm_current_mib) = hardware::gpu_wddm_mib();
    let vram_avail_mib = if wddm_budget_mib > 0 {
        vram_total_mib.min(wddm_budget_mib.saturating_sub(wddm_current_mib))
    } else {
        vram_total_mib
    };
    let vram_safe_room_mib = (engine::vram_after_reserve(vram_avail_mib as f64 / 1024.0) * 1024.0) as u64;
    serde_json::json!({
        "phase": monitor_phase(state, &em),
        "engineStatus": String::from(status.phase),
        "note": String::from(status.note.as_str()),
        // The prompt bar reads these from the engine's live counters; an idle engine has nothing
        // to show, which is answered as 0 rather than as a made-up fill.
        "prompt": {
            "total": em["live"]["prompt_total"].as_u64().unwrap_or(0),
            "done": em["live"]["prompt_read"].as_u64().unwrap_or(0)
        },
        // The memory bar is a real fraction: the weights of the model this engine was raised with,
        // measured from the file itself, against the RAM this machine has. Before the engine is up
        // none of it is resident, so the bar reads 0. The KV split is the other half of what a launch
        // costs, and the commit figures are the ones a refusal is written against.
        "memory": {
            "weightsGb": round1(weights),
            "residentGb": if engine_up(state) { round1(weights) } else { 0.0 },
            "kvFullGiB": kv["kvFullGiB"].as_f64().unwrap_or(0.0),
            "kvResidentGiB": kv["kvResidentGiB"].as_f64().unwrap_or(0.0),
            "kvPinnedGiB": kv["kvPinnedGiB"].as_f64().unwrap_or(0.0),
            "commitLimitGiB": round1(commit_total),
            "commitFreeGiB": round1(commit_free),
            "ramTotalGb": ram_total_gb,
            // The bar is a fraction of what this machine has. When the RAM reading is missing or
            // zero there is no denominator, and dividing by a stand-in of 1 GiB would print a
            // four-digit percent for a model that does not even fit; an unmeasured base answers 0,
            // which the screen renders as "not measured" rather than as a made-up fill.
            "percent": if engine_up(state) && ram_total_gb > 0.0 {
                (weights / ram_total_gb * 100.0).round()
            } else { 0.0 }
        },
        "ramBudget": {
            "totalMiB": (ram_total_gb * 1024.0).round() as u64,
            "freeMiB": ram_free_mb,
            "commitTotalMiB": commit_total_mb,
            "commitFreeMiB": commit_free_mb,
            "weightsMiB": (weights * 1024.0).round() as u64
        },
        "vramBudget": {
            "totalMiB": vram_total_mib,
            "wddmBudgetMiB": wddm_budget_mib,
            "wddmCurrentMiB": wddm_current_mib,
            "availableMiB": vram_avail_mib,
            "safeRoomMiB": vram_safe_room_mib
        },
        "context": {
            "usedTokens": context_used_tokens(&em),
            "maxTokens": effective_max_context(state),
            "residentTokens": resident_tokens(state),
            "trainedContextTokens": kv["trainedContextTokens"].as_u64().unwrap_or(0),
            "ropeScale": kv["ropeScale"].clone(),
            "ladder": Value::Array(context_ladder(state).into_iter().map(Value::from).collect()),
        },
        // Queue and list telemetry come from the engine sample when it exists. A stopped engine
        // answers null/empty rather than inventing a zero backlog or fake instance rows.
        "queue": em["live"]["queue"].clone(),
        "requests": em["requests"].as_array().cloned().unwrap_or_default(),
        "instances": em["instances"].as_array().cloned().unwrap_or_default(),
        "history": em["history"].as_array().cloned().unwrap_or_default(),
        "totals": {
            // Real counts from the engine's own totals; zero means "nothing ran", not "we guessed".
            "tokensIn": em["totals"]["prompt_tokens"].as_u64().unwrap_or(0),
            "tokensOut": em["totals"]["output_tokens"].as_u64().unwrap_or(0),
            "requests": em["totals"]["requests"].as_u64().unwrap_or(0),
            "cachedTokens": em["totals"]["reused"].as_u64().unwrap_or(0),
            "uncachedTokens": em["totals"]["prompt_tokens"].as_u64().unwrap_or(0)
                .saturating_sub(em["totals"]["reused"].as_u64().unwrap_or(0))
        },
        // The engine's own hardware sample is kept beside ours only as history; the live numbers
        // on screen come from NVML and Win32, which do not care whether the engine is up.
        // `throughput` decides whether the speed tiles read "Measured" or "Unavailable": it is a real
        // sensor reading, and while nothing runs the numbers below are honest zeros.
        // The sample is the whole engine payload, not just its hardware block: the Monitor's spark
        // lines and its PCIe/CPU tiles read `sample.history`, and a sample without history drew a
        // flat zero for a sensor that was measuring 100 MB/s and 58% the whole time.
        "telemetry": {
            "throughput": "sensor",
            "sample": {
                "hardware": em["hardware"].as_object().cloned().unwrap_or_default(),
                "hardware_static": em["hardware_static"].as_object().cloned().unwrap_or_default(),
                "history": em["history"].as_object().cloned().unwrap_or_default(),
                "live": em["live"].as_object().cloned().unwrap_or_default(),
                "requests": em["requests"].as_array().cloned().unwrap_or_default(),
                "totals": em["totals"].as_object().cloned().unwrap_or_default(),
                "engine": em["engine"].as_object().cloned().unwrap_or_default(),
                "time": em["time"].as_f64().unwrap_or(0.0)
            }
        },
        // The quantized layers/experts the engine actually holds in memory. Empty while it is down.
        "expert": engine_experts(&em),
        "beginner": { "contextLength": context_label(state) },
        // Prompt reuse counts come from the engine's own totals; 0 means nothing was reused, not
        // that the reading is missing - a stopped engine answers 0 for both because it ran nothing.
        "cache": {
            "requests": em["totals"]["requests"].as_u64().unwrap_or(0),
            "requestsReused": em["totals"]["reused"].as_u64().unwrap_or(0)
        },
        "hardware": hw,
        // Decoding and prefill throughput: the only two Monitor numbers that come from port 8080.
        // The bundle reads `promptTps`, so both spellings are answered. With no sample these are
        // null, which the screen renders as "Unavailable" - a zero here would be an invented rate.
        "outputTps": em["live"]["tok_s"].clone(),
        "decodeTpsMean": em["live"]["tok_s_mean"].clone(),
        "prefillTps": em["live"]["prefill_tok_s_mean"].clone(),
        "promptTps": em["live"]["prefill_tok_s_mean"].clone(),
        "autoLoad": engine::lifecycle_flags(&state.exe_dir, &state.data_dir).auto_load
    })
}

pub fn monitor_frame(state: &AppState) -> Value {
    monitor(state)
}

/// The engine settings in the shape the bundle reads: `beginner` is an object, `expert` is a list of
/// `{id, value}` rows - the bundle calls `engine.expert.map(i => [i.id, i.value])`, so a plain object
/// there throws inside the Models screen.
pub fn engine_settings(state: &AppState) -> (Value, Value) {
    // Prefer the running weights launch sidecar argv, then explicit run_config keys, then release defaults.
    let active = active_launch_config(state).filter(|a| a["weights"].as_bool() == Some(true));
    let cfg = engine::run_config(&state.exe_dir, &state.data_dir).map(|(_, cfg)| cfg);
    let flag_u64 = |src: &Value, names: &[&str]| -> Option<u64> {
        let args = src["args"].as_array()?;
        for &name in names {
            if let Some(v) = arg_u64(src, name) {
                return Some(v);
            }
            let prefix = format!("{name}=");
            if let Some(v) = args.iter().filter_map(Value::as_str).find_map(|a| a.strip_prefix(&prefix)).and_then(|s| s.parse::<u64>().ok()) {
                return Some(v);
            }
        }
        None
    };
    let flag_str = |src: &Value, names: &[&str]| -> Option<String> {
        let args = src["args"].as_array()?;
        for &name in names {
            if let Some(v) = arg_str(src, name) {
                return Some(v);
            }
            let prefix = format!("{name}=");
            if let Some(v) = args.iter().filter_map(Value::as_str).find_map(|a| a.strip_prefix(&prefix)) {
                return Some(v.to_string());
            }
        }
        None
    };
    let ctx_label = context_label(state);
    let kv_mode = kv_label(state, context_max(state));
    let spec = cfg.as_ref().and_then(|c| arg_u64(c, "--spec"));
    let draft = if let Some(act) = active.as_ref() {
        if flag_str(act, &["--spec-type", "--draft", "-md", "--model-draft"]).is_some() {
            String::from("On")
        } else {
            String::from("Off")
        }
    } else if let Some(mode) = cfg.as_ref().and_then(|c| c.get("spec_mode").and_then(Value::as_str)) {
        if mode.eq_ignore_ascii_case("off") { String::from("Off") } else { String::from("On") }
    } else {
        match spec {
            None => String::from("auto"),
            Some(0) => String::from("Off"),
            Some(_) => String::from("On"),
        }
    };
    let goal = match (draft.as_str(), spec) {
        ("Off", _) | (_, Some(0)) => String::from("quality"),
        _ => String::from("speed"),
    };
    let mmap = if let Some(act) = active.as_ref() {
        match flag_str(act, &["--load-mode", "-lm"]).map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("none") => false,
            Some("mmap" | "mlock") => true,
            _ => !act["args"].as_array().is_some_and(|a| a.iter().any(|x| x.as_str() == Some("--no-mmap"))),
        }
    } else {
        match cfg.as_ref().and_then(|c| c.get("load_mode").and_then(Value::as_str)).map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("none") => false,
            _ => true,
        }
    };
    let batch = active.as_ref()
        .and_then(|a| flag_u64(a, &["-b", "--batch-size"]))
        .or_else(|| cfg.as_ref().and_then(|c| c.get("batch_size").and_then(Value::as_u64)))
        .unwrap_or(2048);
    let pool_workers = active.as_ref()
        .and_then(|a| flag_u64(a, &["-t", "--threads"]))
        .or_else(|| cfg.as_ref().and_then(|c| c.get("threads").and_then(Value::as_u64)))
        .or_else(|| cfg.as_ref().and_then(|c| arg_u64(c, "--pool-workers")))
        .unwrap_or(6);
    let flash_attn = if let Some(act) = active.as_ref() {
        match flag_str(act, &["--flash-attn", "-fa"]).map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("off" | "false" | "0") => false,
            _ => true,
        }
    } else {
        match cfg.as_ref().and_then(|c| c.get("flash_attn").and_then(Value::as_str)).map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("off" | "false" | "0") => false,
            _ => true,
        }
    };
    let sampling = cfg.as_ref().and_then(|c| c.get("sampling"));
    let s_temp = sampling.and_then(|s| s.get("temperature").and_then(Value::as_f64)).unwrap_or(0.35);
    let s_top_p = sampling.and_then(|s| s.get("top_p").and_then(Value::as_f64)).unwrap_or(0.9);
    let s_top_k = sampling.and_then(|s| s.get("top_k").and_then(Value::as_i64)).unwrap_or(20);
    let s_repeat = sampling.and_then(|s| s.get("repeat_penalty").and_then(Value::as_f64)).unwrap_or(1.05);
    let s_seed = sampling.and_then(|s| s.get("seed").and_then(Value::as_i64)).unwrap_or(-1);
    let beginner = serde_json::json!({ "contextLength": ctx_label, "goal": goal, "useCoding": true });
    let rows: [(&str, Value); 19] = [
        ("ctx.length", serde_json::json!(ctx_label)),
        ("ctx.kvMode", serde_json::json!(kv_mode)),
        ("mem.mode", serde_json::json!("Automatic")),
        ("mem.expertCache", serde_json::json!(64)),
        ("mem.mmap", serde_json::json!(mmap)),
        ("mem.lock", serde_json::json!(false)),
        ("perf.draft", serde_json::json!(draft)),
        ("perf.draftDepth", serde_json::json!(spec.unwrap_or(engine::DEFAULT_SPEC_DRAFT))),
        ("perf.batch", serde_json::json!(batch)),
        ("perf.threads", serde_json::json!(pool_workers)),
        ("perf.flashAttn", serde_json::json!(flash_attn)),
        ("sample.temp", serde_json::json!(s_temp)),
        ("sample.topP", serde_json::json!(s_top_p)),
        ("sample.topK", serde_json::json!(s_top_k)),
        ("sample.repeat", serde_json::json!(s_repeat)),
        ("sample.seed", serde_json::json!(s_seed)),
        ("server.host", serde_json::json!("Local only")),
        ("server.port", serde_json::json!(engine::engine_port())),
        ("server.parallel", serde_json::json!(1)),
    ];
    let rows_extra: [(&str, Value); 2] = [
        ("server.queue", serde_json::json!(8)),
        ("server.timeout", serde_json::json!(600)),
    ];
    let expert = rows
        .into_iter()
        .chain(rows_extra)
        .map(|(id, value)| serde_json::json!({ "id": id, "value": value, "recommended": value, "label": id }))
        .collect::<Vec<Value>>();
    (beginner, Value::Array(expert))
}

pub fn engine_cfg(state: &AppState) -> Value {
    let status = status_of(state);
    // The lifecycle words come from the one reader, stamped on by the door that holds the config: this
    // body used to inherit a hardcoded `autoLoad: false` out of the status struct and so contradicted
    // `/api/health` on any machine whose run config asks for weights at start.
    let mut payload = status.payload_with(engine::lifecycle_flags(&state.exe_dir, &state.data_dir));
    payload["plan"] = engine::plan(&state.exe_dir, &state.data_dir);
    payload["log"] = Value::String(log_tail(state));
    payload["usable"] = serde_json::json!(true);
    payload["engine"] = serde_json::json!("llama-server");
    payload["version"] = serde_json::json!(status.engine.as_str());
    payload["notice"] = serde_json::json!(String::from(status.note.as_str()));
    let (beginner, expert) = engine_settings(state);
    payload["beginner"] = beginner;
    payload["expert"] = expert;
    payload["max_context"] = serde_json::json!(context_max(state));
    payload["kv_resident"] = serde_json::json!(resident_tokens(state));
    // The batch slots this host actually runs. The engine is given the same number through the
    // sidecar key `parallel`, which server.py turns into `--batch N`; the flat 64 that stood here
    // was a lie on every machine smaller than the reference host.
    let (cores, _threads, _topology_known) = hardware::cpu_geometry();
    payload["expert_slots"] = serde_json::json!(engine::parallel_slots(hardware::total_ram_gib(), cores));
    payload["details"] = serde_json::json!(String::from(status.config.as_str()));
    payload
}

pub fn serving(state: &AppState) -> Value {
    let up = engine_up(state);
    serde_json::json!({
        "port": engine::engine_port(),
        "baseUrl": format!("http://127.0.0.1:{}/v1", engine::engine_port()),
        "running": up,
        "endpoints": [
            { "kind": "openai", "path": "/chat/completions" },
            { "kind": "anthropic", "path": "/messages" },
            { "kind": "models", "path": "/models" }
        ],
        "access": "local",
        "apiKey": null,
        "allowOrigin": "*",
        "sharing": { "enabled": false },
        "tunnel": { "enabled": false, "origin": "" },
        "stats": { "running": 0, "waiting": 0, "completed": 0, "failed": 0, "tokensOut": 0 },
        "requests": [],
        "instances": [],
        "autoLoad": engine::lifecycle_flags(&state.exe_dir, &state.data_dir).auto_load
    })
}

pub fn runtime(state: &AppState) -> Value {
    let lib = library(state);
    let loaded = lib["loaded"].as_str().map(String::from);
    let instances: Vec<Value> = match loaded.as_ref() {
        Some(id) => vec![serde_json::json!({
            "id": String::from(id.as_str()),
            "label": lib["variants"].as_array().and_then(|v| v.iter().find(|x| x["id"].as_str() == Some(id)).and_then(|x| x["name"].as_str()).map(String::from)).unwrap_or_else(|| String::from(id.as_str())),
            "gpuIds": ["gpu:0"],
            "phase": if engine_up(state) { "idle" } else { "loading" },
            "outputTps": null,
            "promptTps": null,
            "active": 0,
            "queued": 0
        })],
        None => Vec::new(),
    };
    serde_json::json!({
        "mode": if instances.is_empty() { "empty" } else { "real" },
        "revision": 0,
        "defaultId": loaded,
        "instances": instances,
        "disk": { "modelsDir": lib["disk"]["modelsDir"].clone() },
        "memory": hardware_bundle(state)["memory"].clone(),
        "capabilities": [],
        "autoLoad": engine::lifecycle_flags(&state.exe_dir, &state.data_dir).auto_load
    })
}

/// `/api/native` in the shape ModelRun reads: a catalog of the families and sizes that are really
/// on this disk, the installation folder, the cards the engine sees, and the loaded instance when
/// there is one. Without `catalog.families` the screen shows "Set up Legacy" instead of the ladder,
/// so the catalog is built from the same scan the Models list uses - never from an invented list.
pub fn native(state: &AppState) -> Value {
    fn gb(bytes: u64) -> f64 {
        (bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0
    }
    /// A gigabyte a card prints: one decimal, never the raw float the kernel reported. The bundle
    /// prints `hardware.ram_gb` and `gpus[].vram_gb` verbatim, so an unrounded figure landed on the
    /// screen as "31.924198150634766 GB RAM" beside "NVIDIA GeForce RTX 4060 Ti - 15.99609375 GB"  - 
    /// numbers nobody can read, and the graphics-memory card looked empty next to the one that names
    /// the model. Rounding keeps the value a finite number, which is what the fit arithmetic reads, and
    /// a card that was never measured stays null instead of becoming 0.
    fn gb1(v: &Value) -> Value {
        match v.as_f64() {
            Some(x) if x.is_finite() => Value::from(round1(x)),
            _ => Value::Null,
        }
    }
    let status = status_of(state);
    let models = scan_models(&state.exe_dir, &state.data_dir);
    let loaded = loaded_model(&state.exe_dir, &state.data_dir);
    let ceiling = context_max(state);
    let ladder = context_ladder(state);
    let roots = models_roots(&state.exe_dir, &state.data_dir);
    let folder = roots
        .first()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| state.exe_dir.join("models").display().to_string());
    let (free_bytes, total_bytes) = roots
        .first()
        .map(|root| {
            let (free_gb, total_gb) = crate::hardware::disk_gb(root);
            ((free_gb * 1024.0 * 1024.0 * 1024.0) as u64, (total_gb * 1024.0 * 1024.0 * 1024.0) as u64)
        })
        .unwrap_or((0, 0));

    let mut families: Vec<(String, Vec<Value>)> = Vec::new();
    let mut installed_models: Vec<Value> = Vec::new();
    let mut usage: serde_json::Map<String, Value> = serde_json::Map::new();
    let mut disk_bytes: u64 = 0;
    for model in &models {
        if model.projector {
            continue;
        }
        disk_bytes += model.bytes;
        usage.insert(
            String::from(model.id.as_str()),
            serde_json::json!({ "bytes": model.bytes, "gb": gb(model.bytes) }),
        );
        installed_models.push(serde_json::json!({
            "model": String::from(model.id.as_str()),
            "model_name": String::from(model.name.as_str()),
            "config": String::from(model.path.as_str()),
            // "ready" means the engine can serve this file right now; a stopped engine is not ready.
            "ready": engine_up(state),
            "context": ceiling,
            "dataFolder": String::from(model.path.as_str()),
            "diskGb": gb(model.bytes),
            "diskBytes": model.bytes,
            "missing_files": []
        }));
        let size = serde_json::json!({
            "id": String::from(model.id.as_str()),
            "model": String::from(model.name.as_str()),
            "about": format!("{} - {} - already on this disk", model.family, model.quant),
            "download_gb": gb(model.bytes),
            // Measured need, not bytes/3: the footprint is the size of THIS file, read from disk.
            // No expert cache is claimed here, so experts_gb stays 0 rather than inventing a second
            // pile of gigabytes. The bundle's own memory reader prefers `memory_gb`; without it it
            // falls back to `experts_gb + 1`, which printed "1 GB RAM + VRAM" for a 23 GB model.
            "ram_needed_gb": round1(model.bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            "memory_gb": round1(model.bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            "mem_total": true,
            "experts_gb": 0.0,
            "on_this_pc": null,
            "installed": true,
            "needsNewerEngine": false,
            "engine_min": null,
            "images": false,
            "imagesCapable": false
        });
        match families.iter_mut().find(|(name, _)| *name == model.family) {
            Some((_, sizes)) => sizes.push(size),
            None => families.push((String::from(model.family.as_str()), vec![size])),
        }
    }
    let families_json: Vec<Value> = families
        .iter()
        .map(|(name, sizes)| {
            serde_json::json!({
                "family": String::from(name.as_str()),
                "title": String::from(name.as_str()),
                "about": "Weights found on this computer.",
                "experimental": false,
                "images": false,
                "sizes": sizes.clone()
            })
        })
        .collect();
    let first = families.first();

    let hw = hardware_bundle(state);
    let gpus: Vec<Value> = hw["gpus"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(n, g)| {
            serde_json::json!({
                "index": n,
                "name": g["name"],
                "vram_gb": gb1(&g["vramGb"]),
                "usable": true,
                "vendor": g["vendor"],
                "uma": false,
                "integrated": false,
                "unified_gb": null,
                "problem": null
            })
        })
        .collect();

    // A leftover sidecar is not a running instance. Rows appear only while our engine is up or
    // actively raising; a stopped engine has zero instances, not a "ready" one.
    let raising = matches!(status.phase, "Loading" | "Starting");
    let instances: Vec<Value> = match loaded.as_ref().filter(|_| engine_up(state) || raising) {
        Some(path) => {
            let stem = Path::new(path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            // Same truth as the rung: while the engine is raising, the instance is "loading",
            // never "ready". A ready instance over a stopped engine is the status lie the UI shows.
            let word = if engine_up(state) { "ready" } else { "loading" };
            vec![serde_json::json!({
                "id": "native:0",
                "apiModelId": String::from(stem.as_str()),
                "model": model_id_of(&PathBuf::from(path)),
                "label": stem,
                "context": ceiling,
                "port": crate::engine::engine_port(),
                "gpus": [0],
                "status": word,
                // The Monitor's state badges and speed tiles read `phase`, not `status`. It carries
                // the engine's live state, so a running engine says idle/reading/generating rather
                // than "ready", which the badge board would have turned into "Error".
                "phase": instance_phase(state, &engine_metrics()),
                "loadedAt": String::from(
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis().to_string())
                        .unwrap_or_else(|_| String::from("0"))
                        .as_str()
                ),
                "error": null,
                // The Monitor maps its tiles onto THIS block: `metrics.live` (speed, queue, context),
                // `metrics.hardware` (CPU, RAM, GPU, PCIe, disk), `metrics.history` (spark lines) and
                // `metrics.totals`. With `metrics: null` every one of those tiles read 0 even though
                // NVML and Win32 were answering - that is why the CPU tile sat at 0% on a machine
                // sitting at 55%. A stopped engine still answers null, which is the honest answer.
                "metrics": if engine_up(state) { instance_metrics(engine_metrics()) } else { Value::Null }
            })]
        }
        None => Vec::new(),
    };

    serde_json::json!({
        "mode": "real",
        "available": true,
        "repo": "local",
        "version": "unstrata-v2 2.0.0",
        "summary": "Weights on this disk; nothing is downloaded by this app.",
        "error": null,
        "visionReader": false,
        "downloadDirectory": folder,
        "downloadFreeBytes": free_bytes,
        "downloadTotalBytes": total_bytes,
        "catalog": {
            "families": families_json,
            "contexts": ladder,
            "recommendation": {
                "family": first.map(|(name, _)| String::from(name.as_str())).unwrap_or_default(),
                "model": first.and_then(|(_, sizes)| sizes.first().and_then(|s| s["id"].as_str()).map(String::from)).unwrap_or_default(),
                "context": ceiling,
                "why": "The weights already on this disk are the only ones this host offers."
            },
            "context_note": format!(
                "Ceiling {} tokens (--max-context); {} tokens stay resident (--kv-resident).",
                ceiling, resident_tokens(state)
            )
        },
        "installed": {
            "models": installed_models,
            "usage": {
                "total_bytes": disk_bytes,
                "total_gb": gb(disk_bytes),
                "shared_bytes": 0,
                "shared_gb": 0,
                "models": Value::Object(usage)
            },
            "data_folder": folder,
            "engine": { "version": "llama-server" }
        },
        "hardware": {
            // Rounded here, not in the bundle: the bundle prints these two figures verbatim, and the
            // card on the Models screen is the only place a person reads what this machine has.
            "ram_gb": gb1(&hw["memory"]["totalGb"]),
            // Named from the binary actually on this disk - and from the explicit choice when one was
            // written - not from a constant: this release drives the upstream llama-server and says so.
            "engine_vendor": crate::engine::managed_kind_label_for(&state.exe_dir, &state.data_dir),
            "gpus": gpus
        },
        "fields": [],
        "instances": instances,
        "defaultId": if loaded.is_some() { Some("native:0") } else { None },
        "jobs": [],
        "capabilities": {
            "updates": false,
            "rollback": false,
            "calibration": false,
            "responses": false,
            "dflash2": false,
            "multipleModels": false,
            "deviceAssignment": false
        },
        "status": String::from(status.phase),
        "note": String::from(status.note.as_str()),
        "logs": log_tail(state),
        "autoLoad": false
    })
}

/// The compat surface. Returns None for a route this layer does not own, so api.rs keeps answering
/// 404 with the live route list for anything genuinely unknown.
/// The model-settings answer the Models screen wants. Deterministic defaults of this host:
/// the default context choice is 32K, the ceiling is what the run config declares
/// (`--max-context`), drafting auto, low-RAM mode off. No red plate, no invented tuning state.
/// One argument of the release run config, read as `flag <value>`.
fn config_arg(cfg: &Value, flag: &str) -> Option<String> {
    let raw = cfg["args"].as_array()?;
    for i in 0..raw.len() {
        if raw[i].as_str() == Some(flag) {
            return raw.get(i + 1).and_then(|v| v.as_str()).map(String::from);
        }
    }
    None
}

/// The settings the model screen reads. The editor parses `values` and `mcp`, and a response
/// without them (or a 404) paints "Couldn't load model settings", so both keys are always present.
/// The numbers come from this release's own config; anything the config does not declare stays
/// blank, which the editor reads as "use Legacy's defaults".
fn model_settings(state: &AppState) -> Value {
    let cfg = engine::run_config(&state.exe_dir, &state.data_dir).map(|(_, c)| c);
    let profile = cfg.clone().unwrap_or_else(engine::default_launch_config);
    let mut values = serde_json::Map::new();
    if let Some(v) = cfg.as_ref().and_then(|c| config_arg(c, "--kv")) {
        values.insert("kv.qtype".into(), Value::String(v));
    }
    if let Some(v) = cfg.as_ref().and_then(|c| config_arg(c, "--max-context")) {
        values.insert("ctx.length".into(), Value::String(v));
    }
    if let Some(v) = cfg.as_ref().and_then(|c| config_arg(c, "--pool-workers")) {
        values.insert("serve.workers".into(), Value::String(v));
    }
    if let Some(v) = cfg.as_ref().and_then(|c| c["sampling"]["min_p"].as_f64()) {
        values.insert("min_p".into(), Value::from(v));
    }
    // The profile text is measured, not asserted: the KV format, the residency mode and the expert
    // cap all come from this host's config and this host's RAM, so a 16 GB PC and a 128 GB PC read
    // different numbers here instead of the same sentence.
    let kv_now = config_arg(&profile, "--kv").unwrap_or_else(|| String::from("q4_0"));
    let args_list: Vec<String> = profile["args"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let mode = engine::weights_mode(&args_list);
    let priority = match mode {
        "mmap" => "low-memory",
        "resident" => "full-residency",
        _ => "balanced",
    };
    let model = engine::resolved_model_path(&profile, &state.exe_dir).unwrap_or_default();
    let (kv_gib, _) = engine::kv_cache_gib(&profile, &model);
    let total = hardware::total_ram_gib();
    let cap = hardware::expert_budget_gib(total, kv_gib);
    let reserve = hardware::os_reserve_gib(total);
    serde_json::json!({
        "context": context_label(state),
        "contextMax": context_max(state),
        "residentTokens": resident_tokens(state),
        "drafting": "auto",
        "lowRamMode": mode == "mmap",
        "readImages": false,
        "gpuIdle": "never",
        "priority": priority,
        "kv": kv_now,
        "weightsMode": mode,
        "residentCapGiB": round1(cap),
        "osReserveGiB": round1(reserve),
        "ramTotalGiB": round1(total),
        "kvFullGiB": round2(kv_gib),
        "engineVendor": "llama-server",
        "engineStatus": String::from(status_of(state).phase),
        "expert": { "ctx.length": context_label(state), "kv.qtype": kv_now },
        "values": values,
        "mcp": {},
        "tuned": null,
        "note": format!(
            "Defaults of this host: default context {}, ceiling {} tokens, resident {} tokens, KV {}, experts {}, drafting auto, low-RAM {}. {} GiB of RAM, {} GiB held back for Windows and the driver, {} GiB the expert budget can reach. Read from {}",
            DEFAULT_CONTEXT_LABEL,
            context_max(state),
            resident_tokens(state),
            kv_now,
            mode,
            priority,
            round1(total),
            round1(reserve),
            round1(cap),
            engine::run_config(&state.exe_dir, &state.data_dir).map(|(p, _)| p.display().to_string()).unwrap_or_else(|| "no release config".into())
        )
    })
}

/// The registry of tools this sovereign agent actually has. Every entry names the endpoint that
/// serves it and the JSON schema of the body that endpoint accepts - the same shapes the native
/// shell route and the host's own routes take.
/// `enabled` is what this machine can do right now; a bridge that is not listening is reported
/// with its port, not hidden. `pub(crate)` so the Package 2 contract test in `api/tests.rs` can
/// compare these endpoints against the HTTP route table and the UI's `TOOL_ROUTES`, which is what
/// makes a dead or mismatched route fail `cargo test` instead of the person's tool call.
pub(crate) fn agent_tools() -> Value {
    serde_json::json!({
        "tools": [
            {
                "id": "execute_command",
                "name": "Execute command",
                "kind": "builtin",
                "category": "system",
                "enabled": true,
                "description": "One console command run natively by the host through cmd.exe /c: a 30 s timeout watchdog, a deny-list for destructive commands (recursive delete, drive format, registry hive delete, shutdown, and any encoded PowerShell -enc / -encodedcommand), and a Win32 job object that ends the tree. Set argv:true (or shell:false) to run without a shell, where the line is split into argv. The working directory is the workspace root: the request body cannot widen the scope, only the host setting can (globalScope in data/tool_scope.json or UNSTRATA_TOOL_SCOPE_GLOBAL=1). Console output is decoded through the Windows code page, so a non-UTF8 line is not turned into replacement characters.",
                "endpoint": format!("POST http://127.0.0.1:{}/api/tools/execute", crate::api_port()),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "one shell line, or an argv list when argv:true" },
                        "cwd": { "type": "string", "description": "must stay inside the workspace root; the body cannot opt out of that rule" },
                        "timeout_sec": { "type": "integer", "minimum": 1, "maximum": 30, "default": 30 },
                        "shell": { "type": "boolean", "default": true },
                        "argv": { "type": "boolean", "default": false }
                    },
                    "required": ["command"],
                    "additionalProperties": false
                }
            },
            {
                "id": "web_search",
                "name": "Web search",
                "kind": "builtin",
                "category": "network",
                "enabled": true,
                "description": "Web search, served natively by this Rust host as a protocol cascade: the provider you configured walks first (Exa through api.exa.ai, Brave, Tavily, or SearXNG), then the keyless DuckDuckGo fallback, so a search never ends on 'no key configured'. Each hop carries a 10 s budget (3 s to connect), at most 10 results come back, the stored result count and domain allow and deny lists shape what survives, and no hop retries. Keys live in Settings -> Tools, EXA_API_KEY or the data folder's web_search.json.",
                "endpoint": "POST /api/web/search | alias POST /api/search with a web query",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "the search query" },
                        "num_results": { "type": "integer", "minimum": 1, "maximum": 10, "default": 5 },
                        "apiKey": {
                            "type": "string",
                            "description": "an Exa key for this call; omit to use EXA_API_KEY or the data folder key file"
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            },
            {
                "id": "voice_transcribe",
                "name": "Voice transcribe",
                "kind": "builtin",
                "category": "media",
                "enabled": true,
                "description": "16 kHz mono WAV in, text out. The host reads the WAV itself with Release\\bin\\whisper-cli.exe (a ggml model from Release\\models; ggml-base.bin or a ggml-tiny variant).",
                "endpoint": "POST /api/voice/transcribe - GET /api/voice/availability",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "a WAV already on disk; omit to post raw WAV bytes" },
                        "model": { "type": "string", "description": "defaults to a ggml model in Release\\models (ggml-base.bin, then whisper-base.bin, then any ggml-tiny variant)" }
                    },
                    "additionalProperties": false
                }
            },
            {
                "id": "file_search",
                "name": "File search",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Use File search for case-insensitive multiline ripgrep regex searches: local ripgrep over this release's own folders, bounded 1.5 s per root and 200 matches, with no bridge. A workspace scope walks the data folder, the declared workspace, Release\\ui and the host's own source; a chat scope reads session transcripts. Use fast_search instead for a plain substring, symbol-reference grouping, or a file outline.",
                "endpoint": "POST /api/search {\"q\", \"scope\", \"max\"} - GET /api/search?q=...",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "q": { "type": "string", "description": "ripgrep regex" },
                        "scope": { "type": "string", "description": "a workspace folder from /api/workspaces" },
                        "max": { "type": "integer", "minimum": 1, "maximum": 200, "default": 200 }
                    },
                    "required": ["q"],
                    "additionalProperties": false
                }
            },
            {
                "id": "web_read_page",
                "name": "Read Web Page (native)",
                "kind": "builtin",
                "category": "network",
                "enabled": true,
                "description": "Fetch one HTTP(S) page in this process and answer with clean text: script, style and noscript blocks are dropped, tags are stripped, whitespace collapses. 10 s timeout, 2 MiB body cap, text capped at 256 KiB.",
                // No bridge, no script, no shell: the host owns the socket.
                "endpoint": "POST /api/web/read_page",
                "reply": "{\"ok\": true, \"url\": \"...\", \"finalUrl\": \"...\", \"status_code\": 200, \"bytes\": N, \"chars\": M, \"truncated\": bool, \"text\": \"...\"}",
                "note": "Only http:// and https:// are readable. Loopback, private IPv4, link-local and IPv6 loopback are refused before any socket is opened, and a redirect that lands on a private address is refused too.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "an http(s) URL to read; loopback and private hosts are refused" },
                        "max_tokens": { "type": "integer", "minimum": 64, "maximum": 8000, "default": 1500 }
                    },
                    "required": ["url"],
                    "additionalProperties": false
                }
            },
            {
                "id": "desktop_inspect",
                "name": "Inspect Window (Win32)",
                "kind": "builtin",
                "category": "desktop",
                "enabled": true,
                "description": "Read a window's visible controls as structure: up to 35 elements with their type, label and screen position. Native Win32 in this process (EnumWindows / EnumChildWindows / GetClassNameW / GetWindowRect); invisible and off-rect controls are dropped.",
                "endpoint": "POST /api/desktop/inspect",
                "reply": "{\"ok\": true, \"window\": \"...\", \"rect\": [l,t,r,b], \"source\": \"win32\", \"count\": N, \"elements\": [{\"id\", \"type\", \"name\", \"class\", \"x\", \"y\", \"rect\"}]}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "window": { "type": "string", "description": "a substring of the window title; omit it to inspect the foreground window" }
                    },
                    "additionalProperties": false
                }
            },
            {
                "id": "desktop_action",
                "name": "Desktop Action (SendInput)",
                "kind": "builtin",
                "category": "desktop",
                "enabled": true,
                "description": "Use Desktop Action (SendInput) only for a raw hardware action at screen coordinates: a left click (move + down + up in a single SendInput call) or Unicode keystrokes. Use desktop_act instead when the target is a handle from desktop_observe. Native Win32, no bridge; coordinates are physical desktop pixels, so display scaling above 100% lands where the inspection reported. A window owned by cmd.exe, powershell.exe, pwsh.exe, WindowsTerminal.exe, Taskmgr.exe, regedit.exe or consent.exe is refused: synthetic input must not reach a shell, a registry editor or a UAC prompt.",
                "endpoint": "POST /api/desktop/action",
                "reply": "{\"ok\": true, \"action\": \"click\"|\"type\", \"x\": N, \"y\": N} or {\"ok\": true, \"action\": \"type\", \"chars\": N}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["click", "type"] },
                        "x": { "type": "integer", "description": "screen x, required for click" },
                        "y": { "type": "integer", "description": "screen y, required for click" },
                        "text": { "type": "string", "description": "the text to type, required for type" }
                    },
                    "required": ["action"],
                    "additionalProperties": false
                }
            },
            {
                "id": "web_crawl_docs",
                "name": "Crawl Site Docs (Native Spider)",
                "kind": "builtin",
                "category": "web",
                "enabled": true,
                "description": "Walk one site's documentation from a seed URL or a sitemap.xml: same-host plus path-prefix scope lock, depth clamped to 1..=2 and pages to 1..=6, local pacing jitter and a per-host breaker. Each page is link-density pruned and BM25-ranked against the focus query before it enters context, Qwen control tokens are defanged and every page is wrapped as external untrusted content.",
                "endpoint": "POST /api/web/crawl",
                "reply": "{\"ok\": true, \"pages\": [{\"url\", \"title\", \"markdown\", \"pruned\", \"score\"}], \"skipped\": [...], \"note\": \"...\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "the seed page or a sitemap.xml to walk" },
                        "focus_query": { "type": "string", "description": "what section of these docs matters now; BM25 ranks by it, document order is kept" },
                        "max_depth": { "type": "integer", "description": "hops from the seed, clamped to 1..=2" },
                        "max_pages": { "type": "integer", "description": "pages to fetch at most, clamped to 1..=6" }
                    },
                    "required": ["url"],
                    "additionalProperties": false
                }
            },
            {
                "id": "desktop_observe",
                "name": "Observe Desktop (MSAA Window Tree)",
                "kind": "builtin",
                "category": "desktop",
                "enabled": true,
                "description": "One bounded snapshot of the desktop as a tree with short handles: [w1] \"Visual Studio Code\" image=code.exe pid=4242 rect=[l,t,r,b] -> [e1] Button \"Run\" @ 412,180 24x22. The MSAA window-message layer is declared in raw FFI (window handles plus WM_* messages through SendMessageTimeout) with a GDI bounding-rect fallback; depth stops at 6 and elements at 150 for the whole reply. This process and its own windows are never listed, and every window whose executable is off the App settings allowlist is refused rather than skipped quietly.",
                "endpoint": "POST /api/desktop/observe",
                "reply": "{\"ok\": true, \"source\": \"win32-msaa\", \"tree\": \"...\", \"windows\": [...], \"windowCount\": N, \"elementCount\": N, \"capped\": bool, \"budgetMs\": 5000, \"guard\": {\"controlEnabled\", \"allowlist\", \"alwaysBlocked\"}, \"notes\": [...]}",
                "note": "Needs desktopControlEnabled on; the honest limit is recorded in docs/QA_ROADMAP.md: WebView2 and Chrome surfaces expose UIA but not MSAA, so a browser window answers with its frame rect and title only.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "window": { "type": "string", "description": "a substring of the window title to narrow the snapshot; omit it for every visible window" }
                    },
                    "additionalProperties": false
                }
            },
            {
                "id": "desktop_act",
                "name": "Act On Desktop (Handle-Bound)",
                "kind": "builtin",
                "category": "desktop",
                "enabled": true,
                "description": "Use Act On Desktop (Handle-Bound) only for a target handle from the desktop_observe tree, so a handle can never name something the snapshot never showed: click an [eN] or [wN] (bounding-rect SendInput), type_text into it, press_key for a safe combination, or focus_window. Use desktop_action instead for raw coordinates or Unicode keystrokes. The target is re-resolved inside the same blocking task that sends the input, the label is re-checked against what the desktop says it is, destructive labels (delete, remove, format, send, pay, submit, uninstall, close all) need this turn's confirmation token from /api/desktop/status, and a turn that ingested untrusted web or document text stays locked unless the human asked for desktop work.",
                "endpoint": "POST /api/desktop/act",
                "reply": "{\"ok\": true, \"action\": \"click\"|\"type_text\"|\"press_key\"|\"focus_window\", \"target\": \"e7\", \"label\": \"...\", \"note\": \"...\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["click", "type_text", "press_key", "focus_window"] },
                        "target": { "type": "string", "description": "the handle from the last snapshot, e.g. e7 or w2; a window title works only when it names exactly one window" },
                        "text": { "type": "string", "description": "required for type_text" },
                        "combo": { "type": "string", "description": "required for press_key, e.g. ctrl+enter" },
                        "token": { "type": "string", "description": "this turn's confirmation token, required for a destructive label" },
                        "x": { "type": "integer", "description": "optional raw screen x when no handle is given" },
                        "y": { "type": "integer", "description": "optional raw screen y when no handle is given" }
                    },
                    "required": ["action"],
                    "additionalProperties": false
                }
            },
            {
                "id": "visual_inspect",
                "name": "Pixel Inspect",
                "kind": "builtin",
                "category": "vision",
                "enabled": true,
                "description": "Read pixels, not structure: a rectangle is captured in this process (WebView2 CapturePreview when the window is live, PrintWindow(PW_RENDERFULLCONTENT) plus BitBlt otherwise) and returned as a valid PNG. sample_points reads the median colour of the 3x3 or 5x5 square around each point as RGB, #RRGGBB and relative luminance; asking the same rectangle twice reports the Pixel-Diff percentage against the previous capture. No model and no API key is involved.",
                "endpoint": "POST /api/vision/inspect",
                "reply": "{\"ok\": true, \"source\": \"capturepreview\"|\"printwindow\"|\"blit\", \"rect\": [x,y,w,h], \"width\", \"height\", \"pngBytes\", \"pngBase64\", \"pixelAsserts\": [{\"x\",\"y\",\"rgb\",\"hex\",\"luminance\"}], \"pixelDiffPercent\": N|null}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rect": {
                            "type": "object",
                            "description": "the rectangle to read, in painted desktop pixels; omit it for the whole window",
                            "properties": {
                                "x": { "type": "integer" },
                                "y": { "type": "integer" },
                                "width": { "type": "integer", "minimum": 1 },
                                "height": { "type": "integer", "minimum": 1 }
                            },
                            "required": ["x", "y", "width", "height"]
                        },
                        "window": { "type": "string", "description": "a substring of the window title to render instead of this app's own window" },
                        "sample_points": {
                            "type": "array",
                            "description": "Pixel-Assert points inside the capture; radius 1 reads a 3x3 median, 2 a 5x5",
                            "items": {
                                "type": "object",
                                "properties": { "x": { "type": "integer" }, "y": { "type": "integer" }, "radius": { "type": "integer", "minimum": 1, "maximum": 4 } },
                                "required": ["x", "y"]
                            }
                        }
                    },
                    "additionalProperties": false
                }
            },
            {
                "id": "ui_map",
                "name": "Layout Map",
                "kind": "builtin",
                "category": "vision",
                "enabled": true,
                "description": "The hybrid layout inspector: a collector runs in the WebView and reports only what is wrong, never a tree. Ten detectors - clipped on each edge against the whole scroll-ancestor chain, overlap, zero height, contrast failure, a surface whose luminance disagrees with the theme, truncated text, vertical crush, an occluded centre, an empty interactive or a dead icon - plus homogeneous list runs collapsed to one line. The dump is 150-250 tokens. If the page does not answer within 650 ms the route says JS_UNRESPONSIVE and returns a window snapshot instead of hanging.",
                "endpoint": "POST /api/vision/ui-map",
                "reply": "{\"ok\": true, \"status\": \"OK\"|\"JS_UNRESPONSIVE\", \"theme\": \"dark\"|\"light\", \"viewport\": [w,h], \"dump\": \"...\", \"count\": N, \"kinds\": [\"CLIPPED_RIGHT\", ...], \"pngBytes\", \"pngBase64\"}",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            },
            {
                "id": "ui_zoom",
                "name": "Layout Zoom",
                "kind": "builtin",
                "category": "vision",
                "enabled": true,
                "description": "The detailed read of one rectangle: the DOM/CSS tree inside it (tag, id, class, rect, background, colour, font, overflow, z-index, text) with a Pixel-Assert at each node's centre, and a crop for a vision model padded by 64 px on every side so the element is read against its border and neighbours rather than alone. The layout dump is attached to the reply. The rectangle is given in painted desktop pixels; the crop is clamped to the desktop.",
                "endpoint": "POST /api/vision/ui-zoom",
                "reply": "{\"ok\": true, \"status\": \"OK\"|\"JS_UNRESPONSIVE\", \"rect\": [x,y,w,h], \"paddedRect\": [x,y,w,h], \"paddingPx\": 64, \"nodes\": [...], \"pixelAsserts\": [...], \"pngBytes\", \"pngBase64\", \"uiMap\": \"...\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rect": {
                            "type": "object",
                            "properties": {
                                "x": { "type": "integer" },
                                "y": { "type": "integer" },
                                "width": { "type": "integer", "minimum": 1 },
                                "height": { "type": "integer", "minimum": 1 }
                            },
                            "required": ["x", "y", "width", "height"]
                        }
                    },
                    "required": ["rect"],
                    "additionalProperties": false
                }
            },
            {
                "id": "read_slice",
                "name": "Read Line Slice",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Read one numbered window of a text file inside the active workspace folder. Lines are 1-based, end_line defaults to start_line, at most 2000 lines and 200000 characters come back, and a file over 8 MiB is refused with the reason. Read a focused window of 200 to 400 lines at a time: a narrow slice keeps the context tight and the line:hash addresses it prints stay stable, so aim the edit at the exact span you read instead of reading the whole file. The host opens the file itself in this process: no shell, no sidecar, no port to wait for.",
                "endpoint": "POST /api/tools/read_slice",
                "reply": "{\"status\": \"ok\", \"path\", \"resolved\", \"start_line\", \"end_line\", \"total_lines\", \"content\", \"cut\": bool}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "a file inside the workspace root, absolute or relative to it" },
                        "start_line": { "type": "integer", "minimum": 1, "description": "1-based first line of the window" },
                        "end_line": { "type": "integer", "minimum": 1, "description": "1-based last line; omit to read only start_line" }
                    },
                    "required": ["path", "start_line"],
                    "additionalProperties": false
                }
            },
            {
                "id": "multi_edit",
                "name": "Transactional Multi-Span Edit",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Change several spans of one text file inside the active workspace folder in a single all-or-nothing write. Spans are addressed the way read_slice prints them - start_line_hash and end_line_hash as line:hash pairs such as 42:a3f1 - so an anchor that no longer names the line it pointed at refuses the whole request instead of editing a neighbour. A bare line number is refused, never guessed at, because identical lines make a positional range a guess. When a clean insertion above the span moved the whole file, the pair is re-found inside a narrow +/-25 line window and only if it matches at exactly one offset; a match that is not unique is refused. The backward-compatible single form {\"old_string\", \"new_string\"} still works and demands the literal appear exactly once. A batch form {\"files\": [{\"path\", \"edits\"|\"old_string\"/\"new_string\"}, ...]} applies several files in order and rolls every file already written in the batch back to the bytes the request found if any one of them fails. Before a byte moves the door runs its invariant checks (no blanking without allow_empty, delimiter balance that may not worsen, no new CJK, no !important growth in custom CSS, JSON/HTML well-formedness) and refuses an existing file nobody read. If the edit moved a public fn/struct/enum/trait signature or an HTTP route, the answer names the reference sites across the workspace. Every write is snapshotted into the per-turn copy-on-write buffer that undo_edit restores. Every edit is validated against one snapshot, applied to a copy and moved into place through the durable temp-and-rename path, so a refusal leaves the original bytes untouched; at most 32 spans and 200000 characters per replacement. The answer carries the unified diff and the add/delete counts the transcript card paints.",
                "endpoint": "POST /api/tools/multi_edit",
                "reply": "{\"status\": \"ok\", \"path\", \"resolved\", \"editsApplied\", \"adds\", \"dels\", \"diff\", \"linesBefore\", \"linesAfter\", \"lineEnding\", \"signatureImpact\", \"note\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "a text file inside the workspace root, absolute or relative to it; a write never widens its own scope" },
                        "edits": {
                            "type": "array",
                            "maxItems": 32,
                            "description": "the spans to replace, all validated against one snapshot of the file",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start_line_hash": { "type": "string", "description": "line:hash address of the first line of the span, as read_slice prints it" },
                                    "end_line_hash": { "type": "string", "description": "line:hash address of the last line of the span, inclusive" },
                                    "text": { "type": "string", "description": "the replacement lines; an empty string deletes the span" }
                                },
                                "required": ["start_line_hash", "end_line_hash"],
                                "additionalProperties": false
                            }
                        },
                        "files": {
                            "type": "array",
                            "maxItems": 32,
                            "description": "batch form: several {path, edits|old_string/new_string} objects applied in order; if any one fails, every file already written in this batch is rolled back"
                        },
                        "old_string": { "type": "string", "description": "backward-compatible form: one literal that must appear exactly once; cannot be combined with edits" },
                        "new_string": { "type": "string", "description": "the text that replaces old_string" },
                        "allow_empty": { "type": "boolean", "default": false, "description": "permit an edit that empties a non-empty file" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            },
            {
                "id": "undo_edit",
                "name": "Undo Last Prompt's Edits",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Put back every file the previous prompt's write_file or multi_edit calls touched, from the per-turn copy-on-write buffer: original bytes are restored through a temp-and-rename (which refreshes the mtime), a file the prompt created is deleted, and a file somebody else edited after this host wrote it is refused and named in conflicts rather than clobbered. The buffer holds at most 2 MiB per file and rotates when a new human prompt starts, so one prompt is one undoable unit. Takes no arguments.",
                "endpoint": "POST /api/tools/undo_edit",
                "reply": "{\"status\": \"ok\", \"restored\": [path], \"deleted\": [path], \"conflicts\": [reason], \"note\"}",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            },
            {
                "id": "static_check",
                "name": "Static Gates For One File",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Run the layered static gates over one file as it stands on disk: UTF-8 without a BOM, CJK = 0, delimiter balance (a scanner that skips strings, raw strings, char literals, comments and JS regexes), zero !important in custom CSS, JSON well-formedness, HTML tag closure - and for JS, node --check when node is on PATH or the pure-Rust delimiter/BOM/CJK check when it is not, so a Windows user without Node.js is never blocked. The answer names which judge answered in jsMethod. A clean pass records a verified invariant, which is what lets finish_task accept a CSS-only or JS-only change without dragging a whole cargo test through it.",
                "endpoint": "POST /api/tools/static_check",
                "reply": "{\"status\": \"ok\", \"path\", \"resolved\", \"ok\": bool, \"checks\": [str], \"failures\": [str], \"jsMethod\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "a file inside the workspace root, absolute or relative to it" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            },
            {
                "id": "fast_search",
                "name": "Fast In-Process Search",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Use Fast In-Process Search for a plain case-insensitive substring scan, not ripgrep regex: this process scans this release's own folders under a 2 s budget, with 5 matches by default and 50 at most, each with a context slice. Folders holding weights, the engine binary, build output and the browser profile are skipped. Use file_search for multiline regex; the read-only references and file_outline modes remain available here for symbol groups and block maps.",
                "endpoint": "POST /api/tools/fast_search",
                "reply": "{\"status\": \"ok\", \"mode\", \"query\", \"context_lines\", \"max_matches\", \"matches_count\", \"matches\": [{\"file\", \"line\", \"snippet\"}], \"scanned_files\", \"truncated\", \"root\", \"skipped\", \"timeoutMs\"} | {\"status\": \"ok\", \"mode\": \"references\", \"symbol\", \"definitions\", \"implementation\", \"tests\", \"total\"} | {\"status\": \"ok\", \"mode\": \"file_outline\", \"path\", \"resolved\", \"blocks\", \"count\", \"truncated\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": { "type": "string", "enum": ["search", "references", "file_outline"], "default": "search", "description": "search scans for a substring; references groups hits for a symbol; file_outline maps one file's blocks" },
                        "query": { "type": "string", "description": "a plain substring, matched case-insensitively (search mode)" },
                        "symbol": { "type": "string", "description": "the symbol to find (references mode)" },
                        "path": { "type": "string", "description": "a source file inside the workspace root (file_outline mode)" },
                        "context_lines": { "type": "integer", "minimum": 0, "maximum": 10, "default": 3, "description": "lines of context kept around each match" },
                        "max_matches": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5 }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            },
            {
                "id": "file_outline",
                "name": "File Outline",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "The map of one source file without its text: every function, impl, struct, enum, trait or module with its 1-based line, its nesting depth and a signature trimmed to 140 characters. At most 300 blocks come back, a file over 2 MiB is refused with the reason, a binary file is refused, and a file that changed on disk since the last read says so. The agent asks where the blocks are, then reads only the one it needs, so a 3000-line module never enters the context whole.",
                "endpoint": "POST /api/tools/file_outline",
                "reply": "{\"status\": \"ok\", \"path\", \"resolved\", \"blocks\": [{\"line\", \"depth\", \"signature\"}], \"count\", \"truncated\", \"warning\", \"changed\": bool}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "a source file inside the workspace root, absolute or relative to it" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 300, "default": 300, "description": "how many blocks to return" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            },
            {
                "id": "diff_audit",
                "name": "Diff Audit",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Audit the working tree for the house rules: UTF-8 without BOM, consistent line endings (CRLF vs LF), zero CJK and no !important in CSS. The file list comes from git status --porcelain when the workspace is a repository, or from an explicit paths list when it is not. The answer is one row per file with its verdicts plus concise diff stats.",
                "endpoint": "POST /api/tools/diff_audit",
                "reply": "{\"status\": \"ok\", \"mode\", \"root\", \"files\": [{\"path\", \"bom\", \"validUtf8\", \"lineEndings\", \"cjkCount\", \"importantCount\", \"isCss\", \"ok\", \"issues\"}], \"summary\": {\"checked\", \"failed\", \"totalCjk\", \"totalImportant\"}, \"diffStats\": {\"added\", \"removed\"}}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "paths": { "type": "array", "items": { "type": "string" }, "description": "explicit file paths to audit; used only when the workspace has no .git" }
                    },
                    "required": [],
                    "additionalProperties": false
                }
            },
            {
                "id": "local_probe",
                "name": "Local Probe",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Use Local Probe only to send an HTTP request to a loopback service (127.0.0.1 or localhost), not to read a data file or census the machine. GET and HEAD are allowed by default; POST is only allowed on a short allowlist, and a POST to UnStrata's own host port is refused while generation is active. A 5 s timeout and a 2 KiB body cap keep the answer small. Use data_probe for file shape and sys_probe for machine facts.",
                "endpoint": "POST /api/tools/local_probe",
                "reply": "{\"status\": \"ok\", \"connected\": bool, \"method\", \"host\", \"port\", \"path\", \"statusCode\": int, \"headers\": [{\"name\", \"value\"}], \"body\", \"bodyBytes\", \"error\"?}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "http or https URL to 127.0.0.1 or localhost" },
                        "method": { "type": "string", "enum": ["GET", "HEAD", "POST"], "default": "GET", "description": "POST is only allowed on the allowlist" },
                        "body": { "type": "string", "description": "optional request body for POST" }
                    },
                    "required": ["url"],
                    "additionalProperties": false
                }
            },
            {
                "id": "task_checkpoint",
                "name": "Task Checkpoint",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Record a compact working-memory checkpoint (at most 350 characters) for a stage transition or a confirmed bug note. It rides the ephemeral suffix on the next turn and never mutates frame 0 or the session ledger, so the engine's cached prefix stays byte-identical.",
                "endpoint": "POST /api/tools/task_checkpoint",
                "reply": "{\"status\": \"ok\", \"stage\", \"note\", \"stored\": true, \"maxChars\": 350}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "note": { "type": "string", "description": "the checkpoint note, at most 350 characters" },
                        "stage": { "type": "string", "description": "the stage this checkpoint belongs to, e.g. build, test, ship" }
                    },
                    "required": ["note"],
                    "additionalProperties": false
                }
            },
            {
                "id": "read_skill",
                "name": "Read Skill Rules",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Load one rule set from Release\\data\\skills on demand. The name is a file stem limited to [a-zA-Z0-9_-], the file is read in this process and capped at 32 KiB, and traversal shapes are refused. The rules enter the context only when a turn asks for them, so the deep rule set never sits in every prompt.",
                "endpoint": "POST /api/tools/read_skill",
                "reply": "{\"status\": \"ok\", \"skill\", \"content\", \"bytes\", \"max_bytes\", \"resolved\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "a skill file stem such as rust_win32; separators, dots and colons are refused" }
                    },
                    "required": ["name"],
                    "additionalProperties": false
                }
            },
            {
                "id": "doc_extract",
                "name": "Extract Document",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Use Extract Document to turn a .docx, .xlsx, .pdf or a plain text file into text the model can read. Served natively by this Rust host: the file is opened in this process, no interpreter and no shell run, 256 KiB of text come back by default under a 1 MiB ceiling, and a file over 32 MiB is refused with the reason. Legacy UI aliases resolve to this same live route; use doc_extract and POST /api/extract rather than a separate conversion tool.",
                "endpoint": "POST /api/extract",
                "reply": "{\"status\": \"ok\", \"ok\": true, \"format\", \"kind\", \"path\", \"resolved\", \"extracted_chars\", \"chars\", \"truncated\", \"max_bytes\", \"bytes_read\", \"content\", \"text\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "a document inside the workspace root, absolute or relative to it" },
                        "base64": { "type": "string", "description": "the raw file bytes as base64, used when no path is on disk" },
                        "max_bytes": { "type": "integer", "minimum": 1, "maximum": 1048576, "default": 262144 }
                    },
                    "additionalProperties": false
                }
            },
            {
                "id": "compute_verify",
                "name": "Verify a Calculation",
                "kind": "builtin",
                "category": "verification",
                "enabled": true,
                "description": "Compute a claim instead of reciting it. Served natively by this Rust process: an arithmetic expression is evaluated on an exact integer path when its operands are integers, a linear expression in x is solved (the line is read at x=0 and x=1 and confirmed at x=2, so a quadratic is refused rather than answered with one root), percentages report the formula they used, and the capacity conversions this release argues about are done in one call - bytes to KiB/MiB/GiB/TiB and decimal GB/TB, bytes to 4 KiB pages, MiB against the adapter's measured VRAM, and tokens x bytesPerToken against the RAM that is free right now. Nothing is read from disk and nothing is spawned; a malformed expression is refused with the offending character.",
                "endpoint": "POST /api/tools/compute_verify",
                "reply": "{\"status\": \"ok\", \"kind\", \"expression\", \"value\", \"exact\", \"integer\", \"x\", \"exactFraction\", \"check\", \"percent\", \"result\", \"formula\", \"bytes\", \"kib\", \"mib\", \"gib\", \"pages\", \"adapterMiB\", \"tokens\", \"slots\", \"freeRamGiB\", \"fits\", \"headroomGiB\", \"note\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string", "enum": ["arithmetic", "solve", "percent", "bytes", "pages", "vram", "kv"], "description": "what to compute; defaults to arithmetic" },
                        "expression": { "type": "string", "description": "for arithmetic and solve: numbers, x, + - * / % ^ and parentheses; anything else is refused" },
                        "mode": { "type": "string", "enum": ["of", "share", "change"], "description": "for percent: a share of a base, or a change from a base" },
                        "value": { "type": "number", "description": "for percent: the percentage, the part, or the new figure" },
                        "of": { "type": "number", "description": "for percent: the base" },
                        "bytes": { "type": "number", "description": "for bytes and pages: the byte count" },
                        "pageSize": { "type": "number", "minimum": 1, "default": 4096, "description": "for pages and kv: the page size a lock is charged in" },
                        "mib": { "type": "number", "description": "for vram: the MiB to compare with the adapter" },
                        "tokens": { "type": "number", "minimum": 0, "description": "for kv: the slot count" },
                        "bytesPerToken": { "type": "number", "minimum": 0.0001, "description": "for kv: bytes one token slot costs" }
                    },
                    "required": ["kind"],
                    "additionalProperties": false
                }
            },
            {
                "id": "data_probe",
                "name": "Probe a Data File",
                "kind": "builtin",
                "category": "verification",
                "enabled": true,
                "description": "Use Probe a Data File to stream and summarize a large JSON, JSONL, CSV or .log file without reading it into the context; it does not send HTTP requests or inspect machine hardware. Served natively by this Rust process under a 64 MiB and 200 000-line walk cap, the reply is a shape - line or row count, a key or column census with counts, level counts for a log, matched counts for a filter, and at most 40 clipped sample rows from an offset window. A filter counts every match while the sample stays capped. Use local_probe for loopback HTTP and sys_probe for machine facts.",
                "endpoint": "POST /api/tools/data_probe",
                "reply": "{\"status\": \"ok\", \"kind\", \"format\", \"path\", \"resolved\", \"sizeBytes\", \"readBytes\", \"lines\", \"rows\", \"matched\", \"truncated\", \"keys\", \"columns\", \"columnsDetail\", \"levels\", \"firstLine\", \"lastLine\", \"samples\", \"note\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "a file inside the workspace root, absolute or relative to it" },
                        "kind": { "type": "string", "enum": ["json", "jsonl", "csv", "log"], "description": "the format; the extension decides it when this is omitted" },
                        "filter": { "type": "string", "description": "a case-insensitive substring a line or row must contain; every match is counted" },
                        "key": { "type": "string", "description": "with equals: a top-level JSON field (or a CSV column) that must match" },
                        "equals": { "type": "string", "description": "the value key must have" },
                        "select": { "type": "array", "items": { "type": "string" }, "description": "fields to return per sample row instead of the raw line" },
                        "offset": { "type": "integer", "minimum": 0, "default": 0, "description": "skip this many matches before sampling" },
                        "take": { "type": "integer", "minimum": 1, "maximum": 40, "default": 5, "description": "how many sample rows the reply carries" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            },
            {
                "id": "sys_probe",
                "name": "Probe the Machine",
                "kind": "builtin",
                "category": "verification",
                "enabled": true,
                "description": "Use Probe the Machine for a read-only census of RAM, commit limit, adapter VRAM, volume free space, matching processes and port listeners; it does not read data-file rows or send an HTTP request. Served natively by this Rust process with GlobalMemoryStatusEx, DXGI, CreateToolhelp32Snapshot and GetExtendedTcpTable, so no process is spawned, none is opened for termination, and no socket is bound. Use data_probe for JSON/JSONL/CSV/log shape and local_probe for a loopback HTTP request.",
                "endpoint": "POST /api/tools/sys_probe",
                "reply": "{\"status\": \"ok\", \"kind\": \"sys_probe\", \"read\": {\"totalRamGiB\", \"usedRamGiB\", \"freeRamGiB\", \"commitLimitGiB\", \"commitFreeGiB\", \"vramMiB\", \"cpuCores\", \"cpuThreads\"}, \"processes\", \"processCensus\", \"ports\", \"disks\", \"ownPid\", \"note\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ports": { "type": "array", "items": { "type": "integer", "minimum": 1, "maximum": 65535 }, "description": "which ports to list listeners for; defaults to the host API, engine and voice ports" },
                        "names": { "type": "array", "items": { "type": "string" }, "description": "name substrings to report; defaults to legacy, unstrata, python" },
                        "disks": { "type": "array", "items": { "type": "string" }, "description": "folders whose volumes to measure, relative to the workspace root" }
                    },
                    "additionalProperties": false
                }
            },
            {
                "id": "install_skill",
                "name": "Install Skill",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Create or update a validated SKILL.md under Release\\data\\skills without bypassing skill_import_guard. Refused in Plan mode (read-only). Provide an ASCII name [a-zA-Z0-9_-] (1..64 chars), one-line description, trigger keywords, and concise Markdown body under 32 KiB; the host writes the header.",
                "endpoint": "POST /api/skills",
                "reply": "{\"status\": \"ok\", \"name\", \"note\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "ASCII [a-zA-Z0-9_-] only, 1..64 chars, no dots, slashes or colons" },
                        "description": { "type": "string", "description": "one-line summary indexed by the router" },
                        "triggers": { "type": "array", "items": { "type": "string" }, "description": "short trigger words or phrases with no colons" },
                        "body": { "type": "string", "description": "Markdown skill instructions under 32 KiB" }
                    },
                    "required": ["name", "description", "triggers", "body"],
                    "additionalProperties": false
                }
            },
            {
                "id": "vault_manifest",
                "name": "List Vault Notes",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "List all Markdown notes under Release\\data\\vault grouped by category, with byte size, token estimate, open task count and summary. Read-only.",
                "endpoint": "POST /api/vault/manifest",
                "reply": "{\"status\": \"ok\", \"categories\": [{\"name\", \"notes\", \"files\": [{\"name\", \"bytes\", \"tokens\", \"openTasks\", \"summary\"}]}], \"notes\", \"tokens\", \"openTasks\", \"folder\"}",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            },
            {
                "id": "vault_read",
                "name": "Read Vault Note",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Read one Markdown note from Release\\data\\vault by category and note name (without .md). Returns sanitized text, fields, line count, hash and token estimate. Read-only.",
                "endpoint": "POST /api/vault/read",
                "reply": "{\"status\": \"ok\", \"category\", \"name\", \"fields\", \"text\", \"lines\", \"hash\", \"tokens\"}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "category": { "type": "string", "description": "category folder name under vault" },
                        "name": { "type": "string", "description": "note name without .md extension" }
                    },
                    "required": ["category", "name"],
                    "additionalProperties": false
                }
            },
            {
                "id": "vault_search",
                "name": "Search Vault Notes",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Search across Markdown notes under Release\\data\\vault and return matching context slices. Read-only.",
                "endpoint": "POST /api/vault/search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "search string across vault notes" },
                        "context_lines": { "type": "integer", "minimum": 0, "description": "lines of context around each match" },
                        "max_matches": { "type": "integer", "minimum": 1, "description": "maximum number of matches to return" }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            },
            {
                "id": "vault_write",
                "name": "Write Vault Note",
                "kind": "builtin",
                "category": "workspace",
                "enabled": true,
                "description": "Create or update one Markdown note under Release\\data\\vault by category and name (without .md). Preserves existing frontmatter fields and writes atomically. Refused in Plan mode (read-only); body must be non-empty and headings must not contain square brackets.",
                "endpoint": "POST /api/vault/write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "category": { "type": "string", "description": "category folder name under vault" },
                        "name": { "type": "string", "description": "note name without .md extension" },
                        "body": { "type": "string", "description": "non-empty Markdown body text" },
                        "title": { "type": "string", "description": "optional display title stored in frontmatter" }
                    },
                    "required": ["category", "name", "body"],
                    "additionalProperties": false
                }
            }
        ],
        "note": "Twenty-seven built-in tools of this release, every one served by this Rust process itself. Modular tools are folders under Release\\tools; they are appended to this list by /api/agent/tools and listed with their manifests by /api/tools/modular."
    })
}

/// UI Overhaul 2: the workspace-aware scope note. The manifest names the "workspace root" in the
/// abstract; this stamps the folder THIS host actually treats as home onto every file-scoped tool
/// description, so the model resolves a relative path against the real boundary instead of guessing
/// between the release folder and the chosen workspace. A description that already names the folder
/// is left alone; an empty root adds nothing.
pub(crate) fn with_workspace_scope(catalog: Value, root: &str) -> Value {
    let trimmed = root.trim();
    if trimmed.is_empty() {
        return catalog;
    }
    let Some(top) = catalog.as_object() else { return catalog; };
    let Some(list) = top.get("tools").and_then(|v| v.as_array()) else { return catalog; };
    let mut out = top.clone();
    let mut stamped: Vec<Value> = Vec::with_capacity(list.len());
    for tool in list {
        let mut copy = tool.clone();
        if let Some(desc) = copy.get("description").and_then(|v| v.as_str()) {
            let scoped = desc.contains("workspace root") || desc.contains("active workspace folder");
            if scoped && !desc.contains(trimmed) {
                copy["description"] = Value::String(format!("{desc} The active workspace root is {trimmed}."));
            }
        }
        stamped.push(copy);
    }
    out.insert(String::from("tools"), Value::Array(stamped));
    Value::Object(out)
}

/// Stage 3: the built-in registry with the folder-installed tools appended. The scan runs on the call,
/// so a folder dropped into `Release\tools` ten minutes after boot is in this list on the next read -
/// there is no registration step to forget and no restart to wait for. A folder whose manifest cannot be
/// read is not appended; `GET /api/tools/modular` says why, in the words of the parser.
pub(crate) fn with_modular_tools(mut registry: Value, state: &AppState) -> Value {
    registry = crate::api::modules_registry::apply_catalog_state(registry, &state.data_dir);
    let (found, _rejected) = crate::api::modular_tools::discover_all(&state.exe_dir, &state.data_dir);
    let appended = found.len();
    if let Some(list) = registry["tools"].as_array_mut() {
        list.extend(found.iter().map(|entry| crate::api::modular_tools::describe(entry, &state.data_dir)));
    }
    if appended > 0 {
        registry["note"] = Value::String(format!(
            "{} built-in tools of this release plus {} modular tool{} from {}, every one served by this process.",
            count_tools(&registry) - appended,
            appended,
            if appended == 1 { "" } else { "s" },
            crate::api::tools::display_path(&crate::api::modular_tools::tools_root(&state.exe_dir))
        ));
    }
    registry
}

fn count_tools(registry: &Value) -> usize {
    registry["tools"].as_array().map(|list| list.len()).unwrap_or(0)
}

pub fn handle(method: &str, path: &str, body: Value, state: &AppState) -> Option<Reply> {
    match (method, path) {
        ("GET", "/api/setup") => Some(ok(setup())),
        ("POST", "/api/setup/step") | ("POST", "/api/setup/complete") => Some(ok(setup())),
        ("GET", "/api/hardware") => Some(ok(hardware_bundle(state))),
        ("GET", "/api/models") => Some(ok(library(state))),
        ("GET", "/api/engine") => Some(ok(engine_cfg(state))),
        ("GET", "/api/serving") => Some(ok(serving(state))),
        ("GET", "/api/monitor") => Some(ok(monitor(state))),
        ("GET", "/api/skills") => Some(ok(skills(state))),
        ("GET", "/api/model-providers") => Some(ok(providers())),
        ("GET", "/api/image-models") => Some(ok(image_models(state))),
        ("GET", "/api/runtime") => Some(ok(runtime(state))),
        ("GET", "/api/native") => Some(ok(native(state))),
        ("GET", "/api/workspaces") => Some(ok(workspaces(state))),
        ("GET", "/api/projects") => Some(ok(projects(&state.data_dir))),
        // A real write to `data/projects.json`: a folder is declared, or a chat is filed into one.
        // The reply carries `written: true` so the rail can re-read the file instead of trusting a
        // browser copy; a refused body answers 400 and changes nothing on disk.
        ("POST", "/api/projects") => Some(projects_write(&state.data_dir, body)),
        ("GET", "/api/events") => Some(Reply::Events),
        // The caption repaint is owned by api.rs, which holds the window handle and calls DWM.
        // The POST is deliberately absent here: a stub would answer ok and the bar would stay dark.
        // The themes the folder holds right now. ./compat/themes.rs reads `ui/themes/*.json` on every
        // ask, so a file dropped in is offered without a rebuild; the chosen id is kept on the host
        // beside the typefaces, not in browser storage. `/api/palette` is that catalog under the one
        // name the shipped switcher asks. The duplicate `/api/themes` catalog and its write door were
        // retired in Batch 2; the DELETE door under `/api/themes/{id}` stays, because it is the only way
        // a custom theme a person made can be taken back out of the folder.
        ("GET", "/api/palette") => Some(themes::themes(state)),
        ("POST", "/api/palette") => Some(themes::theme_save(body, &themes::themes_dir(state), state)),
        ("GET", "/api/app/mode") => {
            let (backend, _) = engine::backend_of(&state.exe_dir, &state.data_dir);
            let remote = backend == "external";
            Some(ok(serde_json::json!({
                "mode": if remote { "external" } else { "local" },
                "remote": remote,
                "backend": backend,
            })))
        }
        // The tuning drawer asks what the engine would actually run with. This host runs the one
        // config beside its own weights, so the honest answer is an empty override set, not a 404.
        ("GET", "/api/native/tune/effective") => Some(ok(serde_json::json!({
            "values": {},
            "fields": [],
            "note": format!("This host runs {} as configured; no per-model tuning overrides exist here.",
                engine::run_config(&state.exe_dir, &state.data_dir).map(|(p, _)| display_path(&state.exe_dir, &p.display().to_string())).unwrap_or_else(|| "Release\\data\\engine_config.json".to_string()))
        }))),
        ("GET", "/api/native/logs") => Some(ok(serde_json::json!({ "log": log_tail(state) }))),
        ("GET", "/api/control/status") => Some(ok(serde_json::json!({
            "ready": true, "app": "UnStrata_V2", "uiPort": crate::api_port(), "enginePort": engine::engine_port()
        }))),
        // The document's typefaces. ./compat/fonts.rs owns the list, the stored choice and the resolved
        // stacks; an empty list here used to leave the switcher with nothing to offer.
        ("GET", "/api/fonts") => Some(fonts::fonts(state)),
        ("POST", "/api/fonts") => Some(fonts::fonts_save(body, state)),
        // The view choices: zoom, log follow, clock format, pins, the recent/memories switches, and the
        // cue switches. ./compat/prefs.rs owns the file they live in, so a browser profile holds none of
        // them and a wiped cache forgets nothing.
        ("GET", "/api/ui/settings") | ("GET", "/api/prefs") => Some(prefs::ui_view(state)),
        ("POST", "/api/ui/settings") | ("POST", "/api/prefs") => Some(prefs::ui_save(body, state)),
        // The updates check is answered natively now (api/mod.rs): the real manifest diff replaces the
        // hard-coded "no updates" body this door used to stand in with.
        // The bundle reads `chats` off this answer and maps each chat's pending call ids. A body
        // without that key made its fetch throw, and the sidebar then showed "Couldn't load tasks."
        // while the task list itself said "No tasks yet". This build has no subagent runner, so the
        // answer names that fact explicitly instead of returning an empty list that the interface
        // could mistake for proof that nothing is running.
        ("GET", "/api/agent/pending") => Some(ok(serde_json::json!({ "available": false, "pending": [], "chats": [] }))),
        // The agent's tool registry. Every tool here is served by this process: the native shell
        // runner on :47931, the native Exa web search the host calls itself, the release's own
        // whisper-cli for dictation (Package 3 retired the Python bridge on :47932 - it is never
        // raised), the ripgrep seeker the host
        // runs itself, the in-process slice reader, substring scanner and skill reader, and the
        // native document extractor on /api/extract. No tool here waits on a sidecar port.
        // The parameter schemas are the real request bodies those routes accept, so Settings -> Tools
        // shows real switches instead of an empty list that told the model it had no tools at all.
        ("GET", "/api/agent/tools") => Some(ok(with_modular_tools(agent_tools(), state))),
        // The board screen groups tasks into four columns and asks for their counts. The list is the
        // host's own file, so the board shows what this machine holds rather than an empty stub.
        ("GET", "/api/tasks") => Some(ok(tasks(&state))),
        ("GET", "/api/turn/versions") => Some(ok(turn_versions(&state))),
        ("GET", "/api/run/settings") => Some(match run_settings(&state) {
        Ok(settings) => ok(settings),
        Err(why) => refused(&why),
    }),
        ("GET", "/api/chat/folder") => Some(ok(projects(&state.data_dir))),
        // The engine counters on the compat surface. `api.rs` answers `/metrics`,
        // `/api/engine/metrics` and `/v1/metrics` before this table is reached; this row keeps a
        // poller that arrives here from reading a 404. A stopped engine has no sample, so the
        // engine block is null rather than a measured zero.
        ("GET", "/api/metrics") | ("GET", "/api/engine/metrics") => Some(ok(serde_json::json!({
            "engine": engine_metrics(),
            "requests": [],
            // The claimed port, not a written-down 8080: the band moves when 8080 is held.
            "note": format!("The engine's own sample, taken every 1.5 s while port {} answers; null means it is not up.", crate::engine::engine_port())
        }))),
        // Sessions on disk and the header search. A GET of /api/search answers honestly with an
        // empty list: the query lives in the POST body, not in the path.
        ("GET", "/api/sessions") | ("GET", "/api/history") => Some(ok(sessions(state))),
        ("POST", "/api/sessions/save") => Some(save_session(body, state)),
        // Task 2.1: the memories folder and its main index. The toggle itself lives in the UI's own
        // storage; the host answers what is on disk and writes only inside the folder.
        ("GET", "/api/memories") => Some(ok(memories(state))),
        ("POST", "/api/memories/save") => Some(save_memory(body, state)),
        // Phase 3.5: the named structured-outputs schemas and the saved system-instruction presets. Both
        // write only inside their own folder under the data dir, and the id is strict-checked so a
        // hostile id cannot escape it.
        ("GET", "/api/schemas") => Some(ok(schemas(state))),
        ("POST", "/api/schemas/save") => Some(save_schema(body, state)),
        ("POST", "/api/schemas/delete") => Some(delete_schema(body, state)),
        ("GET", "/api/instructions") => Some(ok(instructions(state))),
        ("POST", "/api/instructions/save") => Some(save_instruction(body, state)),
        ("POST", "/api/instructions/delete") => Some(delete_instruction(body, state)),
        ("POST", "/api/search") => Some(ok(search(body["q"].as_str().unwrap_or(""), body["scope"].as_str().unwrap_or("catalog"), body["sessionId"].as_str(), state))),
        ("GET", "/api/search") => Some(ok(serde_json::json!({ "matches": [], "engine": "none", "note": "Send POST /api/search with q and scope." }))),
        ("GET", "/api/titlebar") => Some(ok(serde_json::json!({ "ok": true, "app": "UnStrata_V2", "title": "UnStrata_V2" }))),
        // R.3: this host holds no window handle of its own, so it answers honestly instead of
        // pretending the window moved. The UI reads windowSeen and keeps the controls disabled.
        ("POST", "/api/window") => Some(ok(serde_json::json!({
            "ok": false,
            "applied": false,
            "action": "",
            "windowSeen": false,
            "actions": ["minimize", "maximize", "restore", "close"],
            "note": "This host holds no window handle; the OS caption keeps its own controls."
        }))),
        ("GET", "/api/storage/models-directory") => Some(ok(serde_json::json!({
            "directory": models_roots(&state.exe_dir, &state.data_dir).first().map(|p| p.display().to_string()).unwrap_or_default()
        }))),
        ("GET", "/api/local-models") => Some(ok(library(state))),
        ("GET", "/api/native/models") => Some(ok(library(state))),
        // Model settings: the screen asks twice (library settings and native settings). Both are
        // answered with this host's defaults so no red plate appears.
        ("GET", "/api/models/settings") | ("POST", "/api/models/settings") => Some(ok(model_settings(state))),
        ("GET", "/api/native/settings") | ("POST", "/api/native/settings") => Some(ok(model_settings(state))),
        // The header spinner asks /api/settings; an empty object is the honest deterministic answer
        // - there is no settings store on this host beyond the model defaults above.
        ("GET", "/api/settings") | ("POST", "/api/settings") => Some(ok(serde_json::json!({}))),
        ("POST", "/api/native/local/preview") => Some(ok(serde_json::json!({
            "ok": false,
            "note": "V2 lists weight files; it does not preview arbitrary files."
        }))),
        ("POST", "/api/local-models/browse") => Some(ok(serde_json::json!({
            "entries": scan_models(&state.exe_dir, &state.data_dir).iter().map(|m| serde_json::json!({
                "path": String::from(m.path.as_str()),
                "bytes": m.bytes,
                "kind": if m.projector { "projector" } else { "gguf" }
            })).collect::<Vec<Value>>(),
            "roots": models_roots(&state.exe_dir, &state.data_dir).iter().map(|p| p.display().to_string()).collect::<Vec<String>>()
        }))),
        ("POST", "/api/local-models/inspect") => {
            // A body that names no file is a bad request. Returning None here would let the route
            // fall through to api.rs and paint a 404 plate for a call whose shape was fine.
            match body["path"].as_str().map(String::from) {
                Some(path) => {
                    let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    Some(ok(serde_json::json!({
                        "path": String::from(path.as_str()),
                        "bytes": bytes,
                        "kind": if path.to_lowercase().ends_with(".gguf") { "gguf" } else { "file" },
                        "readable": bytes > 0
                    })))
                }
                None => Some(refused("Nothing to inspect: the request names no file path.")),
            }
        }
        ("GET", "/api/workspace") => Some(ok(serde_json::json!({
            "path": workspaces(state)["workspaces"].as_array().and_then(|a| a.first()).and_then(|w| w["path"].as_str()).unwrap_or("").to_string()
        }))),
        ("GET", "/api/engine/export") => Some(ok(engine_cfg(state))),
        ("POST", "/api/engine/start") => None, // api.rs owns the only real start
        ("POST", "/api/engine/stop") => None, // api.rs owns the only real stop
        ("POST", "/api/engine/restart") => Some(Reply::Restart),
        ("POST", "/api/engine/reset") => {
            // The compat layer does not own the start - `api.rs` does - but a reset still means
            // "forget the numbers this config copied and take the ones this machine earns". The
            // machine-bound flags are recomputed here so the picture this route returns is the
            // measured one, not a leftover constant from another PC.
            let mut payload = engine_cfg(state);
            let migrated = engine::migrate_run_config(&state.exe_dir, &state.data_dir);
            if !migrated.is_empty() {
                payload["migrated"] = Value::Array(migrated.into_iter().map(Value::String).collect());
            }
            Some(ok(payload))
        }
        ("POST", "/api/models/unload") => Some(Reply::Unload),
        ("POST", "/api/runtime/load") => {
            // A Load click may name nothing: then it means "load the weights this release's run
            // config already points at". The id is derived from that file's own name exactly the way
            // `scan_models` derives it, so the click never invents a model nobody has on disk.
            let named = body["id"].as_str().or_else(|| body["model"].as_str()).map(String::from);
            match named.or_else(|| declared_model_id(state)) {
                Some(id) => Some(Reply::Load(id)),
                None => Some(refused(&format!(
                    "Nothing to load: {} names no weights file. Write the model path there; the models folder is read-only.",
                    state.data_dir.join(engine::RUN_CONFIG_FILE).display()
                ))),
            }
        }
        ("POST", "/api/local-models") => Some(add_local(body, state)),
        ("POST", "/api/storage/models-directory") => Some(set_models_directory(body, state)),
        // Intentional compat shims: doors the retired client speaks that this host has no state
        // behind (mode, queue, approval, oversize, app mode, quit). They answer ok so an external
        // client never stalls on a 404; they carry no hidden behaviour. The dead
        // POST /api/engine/validate stub was removed in the audit pass - it had no caller and no
        // external consumer; if one ever appears, it returns as a real validator or not at all.
        ("POST", "/api/chat/mode") | ("POST", "/api/chat/approval") | ("POST", "/api/chat/oversize") => {
            Some(ok(serde_json::json!({ "ok": true })))
        }
        ("POST", "/api/chat/upload") => Some(refused("UnStrata_V2 does not store uploaded pictures; attach text and code instead.")),
        ("POST", "/api/app/mode") => Some(ok(serde_json::json!({ "ok": true }))),
        ("POST", "/api/app/quit") => Some(ok(serde_json::json!({ "ok": true }))),
        ("POST", "/api/skills") => Some(create_skill(body, state)),
        ("POST", "/api/skills/add") => Some(create_skill(body, state)),
        ("POST", "/api/serving/tunnel") | ("POST", "/api/serving/share") => {
            Some(refused("Sharing and tunneling are not part of V2: this engine answers on 127.0.0.1 only."))
        }
        // The board writes the list it painted; the answer comes back from the file, so the screen
        // repaints from the host rather than from what it meant to store.
        ("POST", "/api/tasks/save") => Some(save_tasks(&body, state)),
        ("POST", "/api/turn/versions/save") => Some(save_turn_versions(&body, state)),
        ("POST", "/api/run/settings/save") => Some(save_run_settings(&body, state)),
        ("PATCH", "/api/serving") => Some(ok(serving(state))),
        ("PATCH", "/api/image-models") => Some(ok(image_models(state))),
        ("POST", "/api/image-models/apply") => Some(refused("No vision projector is applied in V2 yet.")),
        ("PATCH", "/api/engine") => Some(ok(engine_cfg(state))),
        ("GET", "/v1/models") => None, // api.rs answers this from the engine it raised
        // Names the screens read with GET. An empty list is the honest answer on this host; a 404
        // paints a red plate or trips the error boundary, so these never fail.
        ("GET", "/api/chat") => Some(ok(serde_json::json!({ "messages": [] }))),
        ("GET", "/api/chat/stream") => Some(ok(serde_json::json!({ "messages": [] }))),
        // Stage 3: the folder-installed tools. This is the door the legacy tools screen asked; it now
        // answers with the real scan of `Release\tools`, including the folders that were refused and why.
        ("GET", "/api/agent/tools/custom") => Some(ok(crate::api::modular_tools::listing(&state.exe_dir, &state.data_dir))),
        _ => None,
    }
}

/// A skill is addressed by the stem of its folder beside the app, so the name that arrives in a
/// route path must be a plain stem: no separators, no dots, no colons. The rule matches what the
/// skill reader already refuses, and it keeps an absolute Windows name from replacing the release
/// root in a path join (which would point a write at a file outside this app's own folders).
fn skill_stem_ok(name: &str) -> bool {
    !name.is_empty() && !name.contains('/') && !name.contains('\\') && !name.contains(':')
        && !name.contains('.')
}

fn session_route_id(raw: &str) -> Result<String, Reply> {
    let decoded = storage::decode_session_id(raw).map_err(|why| refused(&why))?;
    if storage::safe_id(&decoded).is_none() {
        return Err(refused("invalid session id"));
    }
    Ok(decoded)
}

/// `POST /api/models/{id}/load`, `PATCH /api/skills/{name}`, `DELETE /api/models/{id}` and the
/// runtime instance actions are prefix routes: they carry the id in the path.
pub fn handle_prefixed(method: &str, path: &str, body: Value, state: &AppState) -> Option<Reply> {
    if let Some(raw_id) = path.strip_prefix("/api/sessions/").and_then(|s| s.strip_suffix("/title")) {
        if method == "PATCH" {
            return Some(match session_route_id(raw_id) {
                Ok(id) => rename_session(&id, body, state),
                Err(reply) => reply,
            });
        }
    }
    // Step 6: one field of the chat's own record - category, pin, custom title, model, token
    // count. Only the header line moves; the message rows are untouched.
    if let Some(raw_id) = path.strip_prefix("/api/sessions/").and_then(|s| s.strip_suffix("/meta")) {
        if method == "PATCH" {
            return Some(match session_route_id(raw_id) {
                Ok(id) => patch_session_meta(&id, body, state),
                Err(reply) => reply,
            });
        }
    }
    // Task 1.3: correct or remove one turn. The index is the row's position in the transcript file,
    // which is the same order the History screen and the next prompt are built in.
    if let Some(tail) = path.strip_prefix("/api/sessions/") {
        if let Some((raw_id, index)) = tail.split_once("/messages/") {
            if method == "PATCH" || method == "DELETE" {
                let id = match session_route_id(raw_id) {
                    Ok(id) => id,
                    Err(reply) => return Some(reply),
                };
                let Ok(index) = index.parse::<usize>() else {
                    return Some(refused("The message index is not a number."));
                };
                return Some(if method == "PATCH" {
                    edit_message(state, &id, index, body)
                } else {
                    delete_message(state, &id, index)
                });
            }
        }
        if method == "GET" || method == "DELETE" {
            let id = match session_route_id(tail) {
                Ok(id) => id,
                Err(reply) => return Some(reply),
            };
            if method == "GET" {
                return Some(match read_session(state, &id) {
                    Ok(Some(session)) => ok(session),
                    Ok(None) => ok(serde_json::json!({ "header": { "id": id }, "messages": [], "note": "No such session on disk yet." })),
                    Err(why) => refused(&why),
                });
            }
            // The rail's row menu offers Delete; invalid ids never reach the filesystem.
            return Some(delete_session(&id, state));
        }
    }
    // A theme this person wrote is theirs to remove. The id is checked before the folder is opened,
    // so a path a request tried to smuggle never reaches the disk; a built-in id answers 403.
    if let Some(id) = path.strip_prefix("/api/themes/").filter(|s| !s.contains('/')) {
        if method == "DELETE" {
            return Some(themes::delete(id, &themes::themes_dir(state)));
        }
    }
    if let Some(id) = path.strip_prefix("/api/models/").and_then(|s| s.strip_suffix("/load")) {
        if method == "POST" {
            return Some(Reply::Load(String::from(id)));
        }
    }
    if let Some(_id) = path.strip_prefix("/api/models/").and_then(|s| s.strip_suffix("/cancel")) {
        if method == "POST" {
            // A cancelled download is not a thing this host can do: the files are already on disk.
            return Some(ok(library(state)));
        }
    }
    if let Some(id) = path.strip_prefix("/api/models/").filter(|s| !s.contains('/')) {
        if method == "DELETE" {
            return Some(refused("UnStrata_V2 never deletes weight files. Remove them on disk yourself."));
        }
        if method == "GET" {
            let lib = library(state);
            return lib["variants"].as_array().and_then(|v| v.iter().find(|x| x["id"].as_str() == Some(id)).cloned())
                .map(|v| ok(v));
        }
    }
    if let Some(id) = path.strip_prefix("/api/runtime/").and_then(|s| s.strip_suffix("/unload")) {
        if method == "POST" {
            let _ = id;
            return Some(Reply::Unload);
        }
    }
    if let Some(id) = path.strip_prefix("/api/runtime/").and_then(|s| s.strip_suffix("/default")) {
        if method == "POST" {
            let _ = id;
            return Some(ok(runtime(state)));
        }
    }
    if let Some(name) = path.strip_prefix("/api/skills/").filter(|s| !s.contains('/')) {
        if method == "PATCH" {
            // The name becomes a folder beside the app and its SKILL.md is rewritten there, so it
            // has to be a plain stem before anything touches the disk.
            if !skill_stem_ok(name) {
                return Some(refused(
                    "A skill is addressed by the stem of its own folder: separators, dots and colons are refused."
                ));
            }
            let enabled = body["enabled"].as_bool().unwrap_or(true);
            set_skill(&state.data_dir, name, enabled);
            // An edited skill is written to the writable data folder, never beside the app: a
            // read-only install keeps every edit alive, and a built-in shadowed by a user copy stays
            // protected on disk while the user copy wins on read. A write that fails is refused with
            // the host's own reason, never swallowed.
            let user_file = state.data_dir.join("skills").join(name).join("SKILL.md");
            let built_in_file = state.exe_dir.join("skills").join(name).join("SKILL.md");
            if (user_file.is_file() || built_in_file.is_file())
                && (body["body"].is_string() || body["description"].is_string() || body["triggers"].is_array())
            {
                let source = if user_file.is_file() { user_file.as_path() } else { built_in_file.as_path() };
                let current = std::fs::read_to_string(source).unwrap_or_default();
                let description = body["description"].as_str().unwrap_or(
                    current.lines().find(|l| !l.trim().is_empty() && !l.starts_with('#') && !l.trim().starts_with("triggers:") && !l.trim().starts_with("owner:")).unwrap_or("")
                );
                // The triggers ride along only when the request names them: an edit that omits them
                // keeps the stored ones instead of wiping the line, the same way an omitted
                // description keeps the stored prose.
                let triggers: Vec<String> = match body["triggers"].as_array() {
                    Some(list) => list.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
                    None => current
                        .lines()
                        .find(|l| l.trim().starts_with("triggers:"))
                        .map(|l| l.split(':').nth(1).unwrap_or("").split(',').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect::<Vec<String>>())
                        .unwrap_or_default(),
                };
                let text = body["body"].as_str().unwrap_or(current.as_str());
                let content = format!("# {name}\nowner: user\n{}\ntriggers: {}\n\n{}\n", description.trim(), triggers.join(", "), text);
                if content.len() as u64 > crate::api::tools::SKILL_MAX_BYTES {
                    return Some(refused(&format!(
                        "Skill exceeds {} bytes cap ({} bytes).",
                        crate::api::tools::SKILL_MAX_BYTES,
                        content.len()
                    )));
                }
                let reasons = crate::desktop::guard::skill_import_guard(&content);
                if !reasons.is_empty() {
                    return Some(refused(&format!(
                        "Imported skills never auto-approve tools or auto-execute scripts/: {}",
                        reasons.join("; ")
                    )));
                }
                if let Err(reason) = atomic_write_file(&user_file, &content) {
                    return Some(refused(&reason));
                }
                crate::api::tools::note_write(state, &user_file);
            }
            return Some(ok(skills(state)));
        }
        if method == "DELETE" {
            // UI Overhaul 2: the Skills screen's Remove door. A folder the person wrote is removed
            // whole; a folder the release shipped answers the refusal instead.
            return Some(delete_skill(state, name));
        }
        if method == "GET" {
            let lib = skills(state);
            return lib.as_array().and_then(|v| v.iter().find(|x| x["name"].as_str() == Some(name)).cloned()).map(|v| ok(v));
        }
    }
    // Per-model settings. The screen GETs `/api/native/models/{id}/settings` and
    // `/api/native/models/{id}/settings-file`, and PATCHes/POSTs them to save. A 404 here paints
    // "Couldn't load model settings", so every one of these four names answers 200. Saving is
    // accepted and answered with the same defaults: this host keeps its config in the release
    // folder and does not rewrite files behind the engine.
    if let Some(rest) = path.strip_prefix("/api/native/models/") {
        if rest.ends_with("/settings") && (method == "GET" || method == "PATCH") {
            return Some(ok(model_settings(state)));
        }
        if rest.ends_with("/settings-file") && (method == "GET" || method == "POST") {
            return Some(ok(model_settings(state)));
        }
        if method == "GET" && !rest.contains('/') {
            let lib = library(state);
            return lib["variants"].as_array().and_then(|v| v.iter().find(|x| x["id"].as_str() == Some(rest)).cloned()).map(|v| ok(v));
        }
    }
    // The bundle's job runner posts `/api/native/operations` with kinds install, load, remove and
    // update-engine. Nothing here downloads: the weights already live in the release folder, so an
    // install is reported as already done, a load raises the engine, and a removal is refused.
    if path == "/api/native/operations" && method == "POST" {
        let kind = body["kind"].as_str().unwrap_or("").to_string();
        return Some(match kind.as_str() {
            "install" | "download" => ok(serde_json::json!({
                "id": format!("install-{kind}"),
                "kind": kind,
                "state": "done",
                "result": {
                    "install": { "download": { "percent": 100, "bytes": 0 } },
                    "note": "The weights of this host live in the release models folder and are already on disk. Nothing is downloaded."
                }
            })),
            "load" => {
                let named = body["args"]["model"].as_str().unwrap_or("").to_string();
                let id = if named.is_empty() {
                    library(state)["variants"].as_array().and_then(|v| v.first()).and_then(|v| v["id"].as_str()).unwrap_or("").to_string()
                } else {
                    named
                };
                Reply::Load(id)
            }
            "remove" | "unload" => refused("UnStrata_V2 does not delete weights. Release the engine with Stop Engine and keep the files."),
            "update-engine" => refused("UnStrata_V2 does not update the engine from the internet. The engine binary is this release's own."),
            other => ok(serde_json::json!({
                "id": format!("op-{other}"),
                "kind": other,
                "state": "done",
                "result": { "note": format!("No operation named {other} is performed by this host.") }
            })),
        });
    }
    if path.starts_with("/api/model-providers/") && method == "POST" {
        return Some(ok(providers()));
    }
    if path.starts_with("/api/workspaces/") && method == "POST" {
        return Some(ok(workspaces(state)));
    }
    if path.starts_with("/api/files/") || path.starts_with("/api/artifacts/") {
        return Some(refused("V2 does not open or preview files outside the UI; the workspace folder is listed on the Models screen."));
    }
    None
}

fn add_local(body: Value, state: &AppState) -> Reply {
    let path = match body["path"].as_str() {
        Some(p) if Path::new(p).is_file() => String::from(p),
        _ => return refused("That path is not a file this app can read."),
    };
    if !path.to_lowercase().ends_with(".gguf") {
        return refused("Only .gguf files are model files.");
    }
    // The catalog is a scan of the declared roots, so a file outside them is reported honestly.
    let inside = models_roots(&state.exe_dir, &state.data_dir).iter().any(|root| Path::new(&path).starts_with(root));
    if !inside {
        return refused("The model lives outside the declared model folders. Point UNSTRATA_V2_MODELS_DIR at that folder and reload.");
    }
    ok(library(state))
}

/// The models directory is fixed: `<release>\models`. The screen may ask to change it, and the
/// answer is a refusal that names the folder - moving the catalog elsewhere would re-open a door
/// to the official Legacy's trees, which this host no longer reads at all.
fn set_models_directory(_body: Value, state: &AppState) -> Reply {
    let own = state.exe_dir.join("models").display().to_string();
    ok(serde_json::json!({
        "library": library(state),
        "imageModels": image_models(state),
        "runtime": runtime(state),
        "hardware": hardware_bundle(state),
        "setup": setup(),
        "directory": own,
        "changed": false,
        "note": format!("The models folder of this host is fixed at {own}. Weights belong to the release; V2 does not read any other folder.")
    }))
}

/// The model file behind a catalog id, or None when the id names nothing on disk.
pub fn model_path_for(state: &AppState, id: &str) -> Option<String> {
    scan_models(&state.exe_dir, &state.data_dir)
        .into_iter()
        .filter(|m| !m.projector)
        .find(|m| m.id == id)
        .map(|m| m.path)
}

/// The id of the weights the run config declares, so a Load click that names nothing still points at
/// a real file. The path is folded lexically against the exe folder - never canonicalised, so a
/// junction in the models folder is not followed - and the id comes from the file's own name.
fn declared_model_id(state: &AppState) -> Option<String> {
    let (_, cfg) = engine::run_config(&state.exe_dir, &state.data_dir)?;
    let path = engine::resolved_model_path(&cfg, &state.exe_dir)?;
    Some(model_id_of(Path::new(path.as_str())))
}

#[cfg(test)]
mod route_guards {
    use super::{context_used_tokens, refused, skill_stem_ok};
    use super::Reply;
    use serde_json::Value;

    #[test]
    fn a_skill_name_is_a_plain_stem_before_any_path_is_built() {
        // The real guard, not a copy of it: an absolute Windows name would replace the release
        // root in a path join and point the SKILL.md write at a file outside this app.
        assert!(skill_stem_ok("coding-rules"), "a plain folder stem is accepted");
        assert!(!skill_stem_ok(""), "an empty stem names no skill");
        assert!(!skill_stem_ok(".."), "a dot stem walks out of the skills folder");
        assert!(!skill_stem_ok("../other"), "a walk is refused even before the separator check");
        assert!(!skill_stem_ok(r"C:\Users\dev\SKILL.md"), "an absolute name replaces the base path");
        assert!(!skill_stem_ok("C:evil"), "a drive prefix needs no separator to escape");
        assert!(!skill_stem_ok("nested/deep"), "a nested name is not one skill folder");
    }

    #[test]
    fn token_counters_from_the_engine_saturate_instead_of_wrapping() {
        // The live branch of the real reader, fed the widest sample it can be handed. The bound is
        // derived from the counter width itself, never typed in as a constant.
        let wide = serde_json::json!({
            "live": { "state": "generating", "prompt_tokens": u64::MAX - 1, "generated": 7 },
            "totals": { "prompt_tokens": 0, "output_tokens": 0 }
        });
        assert_eq!(context_used_tokens(&wide), u64::MAX,
            "two counters that would overflow the width saturate at its top");
        let idle = serde_json::json!({
            "live": { "state": "queued" },
            "totals": { "prompt_tokens": 1_024, "output_tokens": 512 }
        });
        assert_eq!(context_used_tokens(&idle), 1_536, "a finished request reads its own totals");
        let nothing = Value::Null;
        assert_eq!(context_used_tokens(&nothing), 0, "no sample means no tokens, not a guess");
    }

    #[test]
    fn a_refusal_carries_the_reason_and_bad_request() {
        // The shape the bundle's error reader expects: key `error`, status 4xx.
        let reply = refused("Nothing to inspect: the request names no file path.");
        let shape = match reply {
            Reply::Json(_, status) => status.is_client_error(),
            _ => false,
        };
        assert!(shape, "a refusal is a Json reply with a 4xx status");
    }
}


