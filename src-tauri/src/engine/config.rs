//! The run config and its migration: where the launch config lives, how
//! it is read, how a worker-era config is migrated to the clean shape,
//! and the weights-path readers every launch door depends on. Split out
//! of the engine module so the config has one home and the launch logic
//! reads cleanly.
use super::*;

/// The run config, read dynamically: `UNSTRATA_V2_ENGINE_CONFIG` when the operator points at a file
/// of their own, then this release's own `data/engine_config.json`. That one file is the whole launch
/// config: `models/` is the shared, read-only weight folder, so a config left there by another install
/// is never read and never written. The weights path comes out of this file; the code never names a
/// model, and no install folder outside this release is ever read.
/// The name of the run config. It is read from `data` and written only into `data`, so the junction
/// under `models` is never modified.
pub const RUN_CONFIG_FILE: &str = "engine_config.json";

/// The launch profile this release raises with when nothing has been written yet. It names no model,
/// no folder and no machine: every machine-bound number is measured at launch by `launch_budget`, and
/// the weights are bound from the catalog. An empty `Release\models\` therefore still yields a config
/// the screens can show and the worker can raise, instead of an error on first start.
pub fn default_launch_config() -> Value {
    serde_json::json!({
        "engineMode": "embedded",
        // D7-1: the service raises itself on window open. Named here so a fresh install reads the two
        // lifecycle switches from the config itself instead of from three defaults in three files.
        "autoStart": true,
        // The lazy decision is a config key, not an engine flag: the screens read `lazyLoad` and the
        // raise translates it into when weights are asked for. A direct llama-server argv carries no
        // `--lazy-load` word, so putting one in the config would be an unknown flag the engine
        // refuses - and it would also be reported to the person as one of their own custom
        // arguments, which it is not.
        "lazyLoad": true,
        "args": [
            "--max-context",
            DEFAULT_CONTEXT_TOKENS.to_string(),
            "--kv-resident",
            DEFAULT_CONTEXT_TOKENS.to_string()
        ]
    })
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn preserve_corrupt_config(path: &Path, raw: &[u8], data_dir: &Path) {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".corrupt.{:016x}", fnv1a64(raw)));
    let backup = PathBuf::from(name);
    let backup_name = backup
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_else(|| "corrupt-config".into());
    let _ = crate::compat::with_build_mode_write_gate(data_dir, || {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&backup) {
            Ok(mut file) => {
                if let Err(error) = std::io::Write::write_all(&mut file, raw) {
                    let _ = std::fs::remove_file(&backup);
                    eprintln!("[unstrata_v2] config {} backup {backup_name} could not be written: {error}", path.display());
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => eprintln!("[unstrata_v2] config {} backup {backup_name} could not be created: {error}", path.display()),
        }
    });
}

/// Path-based reader kept separate from environment selection so tests never mutate process env.
fn read_config_value(path: &Path, data_dir: &Path) -> Option<Value> {
    let raw = match std::fs::read(path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            eprintln!("[unstrata_v2] config {} could not be read: {error}", path.display());
            return None;
        }
    };
    let text = match std::str::from_utf8(&raw) {
        Ok(text) => text,
        Err(error) => {
            preserve_corrupt_config(path, &raw, data_dir);
            eprintln!("[unstrata_v2] config {} is not UTF-8: {error}", path.display());
            return None;
        }
    };
    let body = text.strip_prefix('\u{feff}').unwrap_or(text);
    match serde_json::from_str::<Value>(body) {
        Ok(value) => Some(value),
        Err(error) => {
            preserve_corrupt_config(path, &raw, data_dir);
            eprintln!("[unstrata_v2] config {} is corrupt JSON: {error}", path.display());
            None
        }
    }
}

/// The launch config: this release's own `data/engine_config.json`, or [`default_launch_config`] when
/// that file has not been written yet. A config the operator names through
/// `UNSTRATA_V2_ENGINE_CONFIG` wins over both, because it is the one file they chose.
pub fn run_config(exe_dir: &Path, data_dir: &Path) -> Option<(PathBuf, Value)> {
    let _ = exe_dir;
    let named = std::env::var_os("UNSTRATA_V2_ENGINE_CONFIG").map(PathBuf::from);
    let candidates: Vec<PathBuf> = match named {
        Some(p) => vec![p],
        None => vec![data_dir.join(RUN_CONFIG_FILE)],
    };
    for path in candidates {
        let Some(value) = read_config_value(&path, data_dir) else {
            continue;
        };
        // This release's launch config: an object that carries the argv array, or one that names
        // `engineMode` on its own - the mock switch the guides describe as the one key that decides
        // the mode, and a mock raise needs no argv at all. An object with neither is not a launch
        // config, and the defaults stand in for it.
        if value.is_object() && (value["args"].is_array() || value["engineMode"].is_string()) {
            let mut value = value;
            if !value["args"].is_array() {
                value
                    .as_object_mut()
                    .expect("an object config is an object")
                    .insert(String::from("args"), serde_json::json!([]));
            }
            // Block 2: the retired `legacy_tune` block is stripped IN MEMORY, at the one door that
            // reads the file. The user's file on disk is never rewritten for it: the direct
            // llama-server raise has no consumer for the old worker's tuning knobs, so the block is
            // dropped from the picture every screen and the planner see, and it falls out of the
            // file on its own the next time a real setting is written through launch_apply.
            strip_retired_tuning(&mut value);
            return Some((path, value));
        }
    }
    Some((data_dir.join(RUN_CONFIG_FILE), default_launch_config()))
}

/// Drop the retired `sampling.legacy_tune` block from a config object, in memory only. The block
/// belonged to the retired worker's tuning knobs (the PCIe streaming fraction among them); a direct
/// llama-server raise reads none of it, and leaving it in the picture only let the old words resurface
/// on screens and in launch views. A config without the block is returned untouched.
pub fn strip_retired_tuning(cfg: &mut Value) {
    let Some(sampling) = cfg.get_mut("sampling").and_then(|s| s.as_object_mut()) else {
        return;
    };
    sampling.remove("legacy_tune");
    // An empty sampling object left behind by the strip is noise; drop it too.
    if sampling.is_empty() {
        if let Some(map) = cfg.as_object_mut() {
            map.remove("sampling");
        }
    }
}

/// Stage 5A: purge the references the disk no longer backs. Reads the run config and probes two
/// saved paths: the named weights (`fs::metadata().is_file()`) and the speculative draft layer
/// (`--mtp`, a directory the engine must find at spawn). A weights reference that is gone is
/// cleared and the first verified local weight takes its place when the scan found one; a draft
/// path that is gone takes the `--mtp` flag and its remembered key with it, so the next start does
/// not die on a missing directory. A config whose references are all still on disk is left exactly
/// as it is, and the file is rewritten once, only when something actually changed. Only this
/// release's own config under `data\` is rewritten, and a mock config is never touched. Returns
/// the log lines worth printing - empty when there was no ghost to purge.
pub fn purge_ghost_model(exe_dir: &Path, data_dir: &Path) -> Vec<String> {
    if crate::compat::is_plan_mode_active(data_dir) {
        return Vec::new();
    }
    let Some((path, cfg)) = run_config(exe_dir, data_dir) else {
        return Vec::new();
    };
    if !path.starts_with(data_dir) || cfg["engineMode"].as_str() == Some("mock") {
        return Vec::new();
    }
    let mut lines: Vec<String> = Vec::new();
    let mut new = cfg.clone();
    // 1. The weights reference.
    if let Some(raw) = model_path(&cfg) {
        let resolved = resolve_launch_path(&raw, exe_dir);
        let on_disk = std::fs::metadata(&resolved).map(|m| m.is_file()).unwrap_or(false);
        // The fallback is the first scanned model that is a real file and not a vision projector: a
        // projector is not a chat model, and a scan entry that is itself missing must not become the
        // next ghost. The scan already walks the roots, so this is a list filter, not a second walk.
        let fallback = crate::compat::scan_models(exe_dir, data_dir)
            .into_iter()
            .find(|m| !m.projector && std::fs::metadata(&m.path).map(|x| x.is_file()).unwrap_or(false))
            .map(|m| m.path);
        match ghost_action(Some(raw.as_str()), on_disk, fallback.as_deref()) {
            GhostAction::Keep => {}
            GhostAction::Repoint(target) => {
                strip_model_refs(&mut new);
                new["model_path"] = Value::String(target.clone());
                lines.push(format!("ghost model cleared: {} is no longer on disk; repointed to {}", raw, target));
            }
            GhostAction::Clear => {
                strip_model_refs(&mut new);
                lines.push(format!(
                    "ghost model cleared: {} is no longer on disk and no local weight replaces it; no model selected",
                    raw
                ));
            }
        }
    }
    // 2. The draft-layer path: --mtp names a directory the engine reads at spawn, so a directory
    // that is gone is a launch that dies before it answers. The flag and the key that remembers
    // it leave together; the switch simply reads off until somebody points it at a real draft.
    let mtp_ghost = new["args"]
        .as_array()
        .and_then(|args| arg_of(args, "--mtp"))
        .and_then(|v| v.as_str().map(String::from));
    if let Some(raw) = mtp_ghost {
        let resolved = resolve_launch_path(&raw, exe_dir);
        if !Path::new(&resolved).exists() {
            if let Some(args) = new["args"].as_array_mut() {
                remove_arg(args, "--mtp");
            }
            if let Some(obj) = new.as_object_mut() {
                obj.remove("mtpPath");
            }
            lines.push(format!(
                "ghost draft layer cleared: {} is no longer on this disk; the speculative draft stays off",
                raw
            ));
        }
    }
    if lines.is_empty() {
        return Vec::new();
    }
    let Some(result) = crate::compat::with_build_mode_write_gate(data_dir, || write_json(data_dir, &path, &new)) else {
        return Vec::new();
    };
    match result {
        Ok(()) => lines,
        Err(e) => vec![format!("the run config {} could not be rewritten: {e}", path.display())],
    }
}

/// Take every model reference out of a config: the `--model` / `--native` / `--ple-gguf` flags and
/// their values from `args`, and the `model_path` key. After this the config names no weights, so
/// `model_path` reads None and the caller can write a fresh one (or leave the config weightless).
fn strip_model_refs(cfg: &mut Value) {
    if let Some(args) = cfg["args"].as_array_mut() {
        for flag in MODEL_FLAGS {
            remove_arg(args, flag);
        }
    }
    if let Some(obj) = cfg.as_object_mut() {
        obj.remove("model_path");
    }
}

/// Whether the run config asks for the weights at start.
///
/// The screens and `default_launch_config` write `lazyLoad`; the worker's own derived config writes
/// `lazy_load`, because that is the key `server.py` reads. The old reader looked only at the worker's
/// spelling in the RUN config, so the `lazyLoad` switch the screens write never reached it. All three
/// spellings are read now, in this order, so a config written by either door is honoured:
/// * `autoLoad` (the word the API and the screens print) wins when it is present;
/// * then `lazyLoad`, inverted - the key this layer writes;
/// * then `lazy_load`, inverted - the worker's spelling, kept readable for configs already on disk;
/// * nothing named: false, so the default raise is IDLE (the other half of D7-1).
pub fn weights_at_start(exe_dir: &Path, data_dir: &Path) -> bool {
    match run_config(exe_dir, data_dir) {
        Some((_, cfg)) => weights_at_start_in(&cfg),
        // No run config on disk: the idle default, which is what `default_launch_config` names with
        // `"lazyLoad": true` for exactly this reason.
        None => false,
    }
}

/// The same decision over a config this layer already read, so a caller that holds the run config does
/// not open the file a second time and risk painting two answers from one screen.
pub fn weights_at_start_in(cfg: &Value) -> bool {
    match cfg["autoLoad"].as_bool() {
        Some(v) => v,
        None => match cfg["lazyLoad"].as_bool() {
            Some(v) => !v,
            None => match cfg["lazy_load"].as_bool() {
                Some(v) => !v,
                None => false,
            },
        },
    }
}

/// Migrate a worker-era run config to the clean shape, on read. Every new-shape
/// key this function can fill from the config's own values is filled; keys the
/// config already names are left verbatim, so the function is idempotent and a
/// migrated config never changes underneath a screen. The Legacy-only fields the
/// clean shape does not carry (the pack, the resident budget, the expert profile,
/// the legacy-vision pairing) are not translated - they are ignored here and fall
/// out of the file with the next write that reaches it. Unknown legacy keys are
/// ignored the same way: a config this layer cannot read still answers a view.
pub fn migrate_legacy_launch_config(cfg: &Value) -> Value {
    let mut out = cfg.clone();
    if channel_is_known(&out) {
        return out;
    }
    let args = cfg["args"].as_array().cloned().unwrap_or_default();
    // The channel: the default llama.cpp channel. The router's own file carries a
    // manual channel choice; this is the config's own default, never a guess at it.
    out["channel"] = Value::String(default_launch_channel().to_string());
    // The weights: the model flag the worker-era config carried (--native, --model,
    // --ple-gguf) or the `model` key, whichever names a file.
    if out["model_path"].is_null() {
        if let Some(named) = model_path(cfg) {
            out["model_path"] = Value::String(named);
        }
    }
    // The window: the worker-era `--max-context` is the same control under the new name.
    if out["ctx_size"].is_null() {
        let asked = arg_num(&args, "--max-context");
        if let Some(tokens) = asked.as_u64().filter(|v| *v >= 1024) {
            out["ctx_size"] = Value::from(tokens);
        }
    }
    // The cache: the worker-era `--kv` format stands for a llama.cpp cache type pair.
    if out["cache_type_k"].is_null() {
        if let Some(kv) = arg_of(&args, "--kv").and_then(|v| v.as_str().map(String::from)) {
            let (k, v) = cache_types_for_kv(&kv);
            out["cache_type_k"] = Value::String(k.to_string());
            if out["cache_type_v"].is_null() {
                out["cache_type_v"] = Value::String(v.to_string());
            }
        }
    }
    // The extra arguments: every custom flag the argv already carries.
    if out["extra_args"].is_null() {
        let extra = extra_args_of(&args);
        if !extra.is_empty() {
            out["extra_args"] = Value::Array(extra);
        }
    }
    out
}

/// The hand-edit trap note: the launch consumes custom flags ONLY from the `args` array
/// (`append_custom_args` reads `extra_args_of(cfg_args)`), while the top-level `extra_args` key is
/// the launch view's mirror of that array. A person who hand-edits a top-level `extra_args` entry
/// into the config expects the flag to ride; it silently would not. This helper names the words
/// the argv does not carry, so the launch can log the refusal instead of letting the key look
/// honored. `None` when the key is absent, empty, or fully mirrored by the argv.
pub fn hand_edited_extra_args_note(cfg: &Value) -> Option<String> {
    let extra = cfg.get("extra_args")?.as_array()?;
    if extra.is_empty() {
        return None;
    }
    let args = cfg.get("args").and_then(|a| a.as_array()).cloned().unwrap_or_default();
    let mirrored = extra_args_of(&args);
    let missing: Vec<String> = extra
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .filter(|entry| !mirrored.iter().any(|m| m.as_str() == Some(entry.as_str())))
        .collect();
    if missing.is_empty() {
        None
    } else {
        Some(format!(
            "the run config carries a top-level extra_args key ([{}]) that the args array does not carry: the launch reads custom flags from the args array only, so these words are ignored - move them into args (or set them through the Models screen), where the launch gate validates every flag against the engine's own help page",
            missing.join(", ")
        ))
    }
}

/// The weights file the config names, or None when it names none. The args spellings are read
/// first; the top-level `model_path` key stands in when the args carry none. A config with no args
/// key at all still answers from `model_path`: the key order must not hide the name.
pub fn model_path(cfg: &Value) -> Option<String> {
    if let Some(raw) = cfg["args"].as_array() {
        for i in 0..raw.len() {
            if MODEL_FLAGS.contains(&raw[i].as_str().unwrap_or("")) {
                if let Some(v) = raw.get(i + 1).and_then(|v| v.as_str()) {
                    if !v.is_empty() {
                        return Some(v.to_string());
                    }
                }
            }
        }
    }
    cfg["model_path"].as_str().filter(|s| !s.is_empty()).map(|s| s.to_string())
}

/// Resolve a path the config wrote, lexically, against this release folder. A relative entry
/// (`models/weights.gguf`, `data/expert-profiles/x.bin`) is joined to `exe_dir`; `.` and `..` are
/// folded by string arithmetic. Nothing here touches the filesystem: no canonicalisation, no
/// junction expansion, so `Release\models\` stays the read-only folder it is and a shared weight tree
/// behind it is never rewritten into a real path.
pub fn resolve_launch_path(raw: &str, exe_dir: &Path) -> String {
    let path = Path::new(raw);
    let joined = if path.is_relative() { exe_dir.join(path) } else { path.to_path_buf() };
    crate::lexical_path(&joined).display().to_string()
}

/// The weights file the config names, resolved against the release folder, or None when it names
/// none. Relative paths are folded here because the sizes of the launch - weights, KV, the pinned
/// remainder - are read from this file, and a relative name is only meaningful next to `exe_dir`.
pub fn resolved_model_path(cfg: &Value, exe_dir: &Path) -> Option<String> {
    model_path(cfg).map(|raw| resolve_launch_path(raw.as_str(), exe_dir))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "unstrata-config-test-{}-{id}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch config directory");
        dir
    }

    fn backups(dir: &Path, config: &Path) -> Vec<PathBuf> {
        let prefix = format!("{}.corrupt.", config.file_name().unwrap().to_string_lossy());
        let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
            .expect("scratch directory")
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().starts_with(&prefix))
                    .unwrap_or(false)
            })
            .collect();
        found.sort();
        found
    }

    #[test]
    fn corrupt_config_bytes_get_deterministic_non_duplicate_backups() {
        let dir = scratch("corrupt");
        let path = dir.join(RUN_CONFIG_FILE);
        let bad_json = b"{ definitely not json";
        std::fs::write(&path, bad_json).expect("corrupt JSON fixture");
        assert!(read_config_value(&path, &dir).is_none());
        assert!(read_config_value(&path, &dir).is_none());
        let first = backups(&dir, &path);
        assert_eq!(first.len(), 1, "repeated reads must not duplicate a backup");
        assert_eq!(std::fs::read(&first[0]).expect("JSON backup"), bad_json);

        let bad_utf8 = [0xFF, 0xFE, 0xFD];
        std::fs::write(&path, bad_utf8).expect("invalid UTF-8 fixture");
        assert!(read_config_value(&path, &dir).is_none());
        let all = backups(&dir, &path);
        assert_eq!(all.len(), 2, "distinct corrupt bytes need a distinct hash");
        assert!(all.iter().any(|backup| std::fs::read(backup).expect("UTF-8 backup") == bad_utf8));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn valid_json_and_utf8_bom_load_without_corrupt_backups() {
        let dir = scratch("valid");
        let path = dir.join(RUN_CONFIG_FILE);
        let valid = br#"{"engineMode":"mock"}"#;
        std::fs::write(&path, valid).expect("valid config fixture");
        assert_eq!(read_config_value(&path, &dir).expect("valid config")["engineMode"], "mock");
        assert!(backups(&dir, &path).is_empty());

        let mut bom = vec![0xEF, 0xBB, 0xBF];
        bom.extend_from_slice(valid);
        std::fs::write(&path, bom).expect("BOM config fixture");
        assert_eq!(read_config_value(&path, &dir).expect("BOM config")["engineMode"], "mock");
        assert!(backups(&dir, &path).is_empty());

        std::fs::write(&path, br#"{"other":true}"#).expect("non-launch JSON fixture");
        assert!(read_config_value(&path, &dir).is_some(), "valid JSON is not corrupt merely because launch keys are absent");
        assert!(backups(&dir, &path).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_mode_suppresses_corrupt_backups_and_ghost_purge_writes() {
        let dir = scratch("plan-suppress");
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        let path = data.join(RUN_CONFIG_FILE);
        std::fs::write(&path, b"{ definitely not json").expect("corrupt config fixture");
        std::fs::write(data.join("run_settings.json"), br#"{"mode":"plan"}"#).expect("plan settings");
        let (_, cfg) = run_config(&dir, &data).expect("in-memory default config");
        assert_eq!(cfg, default_launch_config(), "Plan Mode returns the default without writing");
        assert!(backups(&data, &path).is_empty(), "Plan Mode must not create .corrupt backups");
        assert!(purge_ghost_model(&dir, &data).is_empty(), "Plan Mode ghost purge is a no-op");
        assert_eq!(std::fs::read_dir(&data).expect("data entries").count(), 2, "no write side effects");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
