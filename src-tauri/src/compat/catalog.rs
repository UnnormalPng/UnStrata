//! Model discovery for the compat layer: the roots this host scans, the GGUF rows it builds, the
//! catalog and library payloads, and the resolver that turns a requested name into a real file.

use super::{context_max, engine_up, kv_split, loaded_model, resident_tokens, status_of};
use super::telemetry::hardware_bundle;
use crate::engine;
use crate::hardware;
use crate::units::round1;
use crate::AppState;
use serde_json::Value;
use std::path::{Path, PathBuf};
/// Where model files live on this machine. Declared roots only; nothing is invented.
/// Two built-in roots, in this order: `<release>\models`, which this host reads and never writes
/// (it is a junction onto the shared weight tree), and `<release>\data\models`, the folder this
/// release downloads into. The official Legacy's `Documents\Legacy` and `%LOCALAPPDATA%\Legacy` are
/// never scanned - this host has no tether to them at all. `UNSTRATA_V2_MODELS_DIR` only exists so
/// the tests can point the scan at a temporary folder; it never defaults to a foreign tree.
///
/// Stage 3B adds a third kind: the extra folders the operator added through the Models screen's
/// "+ Add Local Model / Folder..." bar, stored in `data\model_paths.json`. They scan last, only
/// while the folder exists, and the two built-in roots are never removed by the bar.
pub const MODEL_PATHS_FILE: &str = "model_paths.json";
/// The ceiling on extra scan folders. A person who needs more than eight folders of weights has a
/// library problem, not a scanner problem, and eight is enough to keep the walk bounded.
pub const MODEL_PATHS_MAX: usize = 8;

/// Strip the kernel's verbatim prefixes from a path string: `\\?\C:\x` becomes `C:\x` and
/// `\\?\UNC\server\share` becomes `\\server\share`. Windows `canonicalize()` answers the verbatim
/// form, and storing or printing that form showed the person a path no file dialog recognises and
/// made every allowance check compare two spellings of the same folder. One spelling of a path,
/// at the source: every stored, displayed and compared path goes through here.
pub fn strip_verbatim_prefix(path: &str) -> String {
    if let Some(rest) = path.strip_prefix(r"\\?\UNC\") {
        return format!("\\\\{rest}");
    }
    if let Some(rest) = path.strip_prefix(r"\\?\") {
        return rest.to_string();
    }
    path.to_string()
}

/// A stored path normalized the same way on both sides of a comparison, so a legacy entry stored
/// with the verbatim prefix still matches the plain spelling a new add or remove names.
fn same_folder(left: &str, right: &str) -> bool {
    PathBuf::from(strip_verbatim_prefix(left.trim())) == PathBuf::from(strip_verbatim_prefix(right.trim()))
}

fn extra_model_roots(data_dir: &Path) -> Vec<PathBuf> {
    let stored = engine::read_json(&data_dir.join(MODEL_PATHS_FILE));
    let mut out: Vec<PathBuf> = Vec::new();
    if let Some(list) = stored["paths"].as_array() {
        for entry in list {
            let Some(raw) = entry.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            // A legacy entry stored with the verbatim prefix is read back in its plain spelling.
            let path = PathBuf::from(strip_verbatim_prefix(raw));
            if path.is_dir() && !out.contains(&path) {
                out.push(path);
            }
        }
    }
    out
}

pub fn models_roots(exe_dir: &Path, data_dir: &Path) -> Vec<PathBuf> {
    let named = std::env::var_os("UNSTRATA_V2_MODELS_DIR").map(PathBuf::from);
    let root = named.unwrap_or_else(|| exe_dir.join("models"));
    let mut roots: Vec<PathBuf> = Vec::new();
    if root.is_dir() {
        roots.push(root);
    }
    let own = data_dir.join("models");
    if own.is_dir() && !roots.contains(&own) {
        roots.push(own);
    }
    for extra in extra_model_roots(data_dir) {
        if !roots.contains(&extra) {
            roots.push(extra);
        }
    }
    roots
}

/// The stored extra folders exactly as written, for the screen's Remove controls. A folder that
/// has since moved away is still listed - the person should see and remove the stale entry - but
/// it is marked as missing so the row can say so.
fn stored_model_paths(data_dir: &Path) -> Vec<String> {
    let stored = engine::read_json(&data_dir.join(MODEL_PATHS_FILE));
    stored
        .get("paths")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()))
                .map(|raw| strip_verbatim_prefix(raw))
                .collect()
        })
        .unwrap_or_default()
}

/// GET /api/models/paths: the roots this scan walks, each with its kind, its GGUF count and its
/// weight bytes, plus the stored extra list for the Remove controls.
pub fn model_paths_view(exe_dir: &Path, data_dir: &Path) -> Value {
    let roots: Vec<Value> = models_roots(exe_dir, data_dir)
        .iter()
        .map(|root| {
            let mut files: Vec<PathBuf> = Vec::new();
            walk(root, 0, &mut files);
            let bytes: u64 = files.iter().filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum();
            let kind = if *root == exe_dir.join("models") {
                "release"
            } else if *root == data_dir.join("models") {
                "data"
            } else {
                "added"
            };
            serde_json::json!({
                "path": root.display().to_string(),
                "kind": kind,
                "gguf": files.len(),
                "bytes": bytes,
            })
        })
        .collect();
    let added: Vec<Value> = stored_model_paths(data_dir)
        .iter()
        .map(|p| serde_json::json!({ "path": p, "present": Path::new(p).is_dir() }))
        .collect();
    serde_json::json!({
        "roots": roots,
        "added": added,
        "max": MODEL_PATHS_MAX,
    })
}

/// POST /api/models/paths {action: "add", path}: store one extra scan folder. The folder must
/// exist and be a directory - a scan root that is not there is a typo, not a queue - and the
/// ceiling is eight. The stored list keeps insertion order, so the screen lists what was added.
pub fn model_paths_add(data_dir: &Path, requested: &str) -> Result<Value, String> {
    let trimmed = requested.trim();
    if trimmed.is_empty() {
        return Err("Name a folder to add.".to_string());
    }
    let path = PathBuf::from(strip_verbatim_prefix(trimmed));
    if !path.is_dir() {
        return Err(format!("{} is not a folder on this disk.", path.display()));
    }
    // The canonical answer carries the kernel's verbatim prefix; the stored and displayed form is
    // the plain one, so the person sees `C:\Users\...\Models` and not `\\?\C:\Users\...\Models`.
    let canonical = path.canonicalize().map_err(|e| format!("{} could not be resolved: {e}", path.display()))?;
    let canonical_shown = strip_verbatim_prefix(&canonical.display().to_string());
    let mut list = stored_model_paths(data_dir);
    if list.iter().any(|p| same_folder(p, &canonical_shown)) {
        return Ok(serde_json::json!({ "ok": true, "note": format!("{} is already a scan folder.", canonical_shown) }));
    }
    if list.len() >= MODEL_PATHS_MAX {
        return Err(format!("The scan already holds {MODEL_PATHS_MAX} folders. Remove one before adding another."));
    }
    list.push(canonical_shown.clone());
    write_model_paths(data_dir, &list)?;
    Ok(serde_json::json!({ "ok": true, "note": format!("Scanning {}.", canonical_shown) }))
}

/// POST /api/models/paths {action: "remove", path}: drop one extra scan folder. The two built-in
/// roots are not in the stored list, so they cannot be removed through this door at all.
pub fn model_paths_remove(data_dir: &Path, requested: &str) -> Result<Value, String> {
    let trimmed = requested.trim();
    if trimmed.is_empty() {
        return Err("Name the folder to remove.".to_string());
    }
    let path = PathBuf::from(strip_verbatim_prefix(trimmed));
    let canonical = path.canonicalize().ok();
    let canonical_shown = canonical.as_ref().map(|c| strip_verbatim_prefix(&c.display().to_string()));
    let mut list = stored_model_paths(data_dir);
    let before = list.len();
    list.retain(|p| {
        // Both spellings of the same folder match: a legacy entry stored with the verbatim prefix
        // leaves the list when the plain spelling is named, and vice versa.
        if canonical_shown.as_deref().is_some_and(|shown| same_folder(p, shown)) {
            return false;
        }
        // A stale entry that no longer resolves can still be named by its stored string.
        !same_folder(p, trimmed)
    });
    if list.len() == before {
        return Err(format!("{} is not an added scan folder.", trimmed));
    }
    write_model_paths(data_dir, &list)?;
    Ok(serde_json::json!({ "ok": true, "note": format!("Stopped scanning {}.", trimmed) }))
}

fn write_model_paths(data_dir: &Path, list: &[String]) -> Result<(), String> {
    let value = serde_json::json!({ "paths": list });
    engine::write_json(data_dir, &data_dir.join(MODEL_PATHS_FILE), &value)
}

/// Stage 5A: the ghost scan-folder purge. The stored list can hold a folder somebody deleted or
/// moved since it was added. The scan already skips such an entry on read (`extra_model_roots`
/// probes with `is_dir`), but a ghost that stays in the file keeps showing in the added-folders
/// list forever and keeps a Remove door pointed at nothing. This drops the entries whose folder
/// is gone and rewrites the file only when something actually changed. Returns the log lines -
/// empty when every stored folder is still a folder on this disk.
pub fn purge_ghost_model_paths(data_dir: &Path) -> Vec<String> {
    let list = stored_model_paths(data_dir);
    if list.is_empty() {
        return Vec::new();
    }
    let kept: Vec<String> = list.iter().cloned().filter(|p| Path::new(p).is_dir()).collect();
    if kept.len() == list.len() {
        return Vec::new();
    }
    let gone: Vec<String> = list
        .iter()
        .filter(|p| !Path::new(p.as_str()).is_dir())
        .cloned()
        .collect();
    match write_model_paths(data_dir, &kept) {
        Ok(()) => gone
            .iter()
            .map(|p| format!("ghost scan folder cleared: {p} is no longer a folder on this disk"))
            .collect(),
        Err(e) => vec![format!("the scan folder list could not be rewritten: {e}")],
    }
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 3 {
        return;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(_) => continue,
        };
        // The declared root itself may be a junction; only entries below it are inspected here.
        if meta.file_type().is_symlink() || crate::win::is_reparse_point(&path) {
            continue;
        }
        if meta.is_dir() {
            walk(&path, depth + 1, out);
        } else if path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase().ends_with(".gguf") {
            out.push(path);
        }
    }
}

/// The quant a file name declares: the last segment that looks like a quant tag. The GGUF tags this
/// release names are Q-family (Q8_0, Q4_K_M, Q6_K), IQ/TQ families, and the plain float widths; a
/// Q-family tag needs a digit right after the letter so the model line itself ("Qwen3.8") never reads
/// as one. A sharded pack ends its name with `-00001-of-00002`, so an all-digit segment and the word
/// between the two counters are skipped: they are the shard's place in the pack, not its quant.
/// A name that declares nothing answers "unknown", which is what the screen prints for it.
fn quant_of(stem: &str) -> String {
    let parts: Vec<&str> = stem.split('-').collect();
    for part in parts.iter().rev() {
        let upper = part.to_uppercase();
        let shard_counter = !upper.is_empty() && upper.chars().all(|c| c.is_ascii_digit());
        if shard_counter || upper == "OF" {
            continue;
        }
        let q_family_tag = upper.starts_with("Q") && upper.chars().nth(1).map(|c| c.is_ascii_digit()).unwrap_or(false);
        if upper.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false)
            || upper.starts_with("TQ")
            || upper.starts_with("IQ")
            || q_family_tag
            || upper == "BF16"
            || upper == "F16"
            || upper == "F32"
        {
            return String::from(*part);
        }
    }
    String::from("unknown")
}

/// The family a file name declares: the model line before the quant tag.
fn family_of(stem: &str) -> String {
    let parts: Vec<&str> = stem.split('-').collect();
    let head: Vec<&str> = parts.iter().take(2).copied().collect();
    if head.is_empty() {
        return String::from("local");
    }
    head.join("-").to_lowercase()
}

#[derive(Clone)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub family: String,
    pub quant: String,
    pub path: String,
    pub bytes: u64,
    pub projector: bool,
}

/// Stage 3B: the estimate the Models screen prints beside a row, in billions of parameters. The
/// GGUF format stores no parameter count, so the figure is derived from the file's own bytes and
/// its quant's bits-per-weight - the same arithmetic a person would do by hand, marked with a
/// tilde on the screen so an estimate never reads as a measurement. Unknown quants price at 4.5
/// bits, the middle of the Q4 family this machine actually runs.
pub fn est_params_billion(quant: &str, bytes: u64) -> f64 {
    let q = quant.to_ascii_lowercase();
    let bpw = if q.contains("f32") {
        32.0
    } else if q.contains("f16") {
        16.0
    } else if q.contains("q8") {
        8.5
    } else if q.contains("q6") {
        6.6
    } else if q.contains("q5") {
        5.7
    } else if q.contains("q4") {
        if q.contains("_k") || q.contains("km") {
            4.85
        } else {
            4.5
        }
    } else if q.contains("q3") {
        3.9
    } else if q.contains("q2") {
        2.62
    } else if q.contains("iq1") || q.contains("tq1") {
        1.7
    } else {
        4.5
    };
    ((bytes as f64) * 8.0 / bpw / 1e9 * 10.0).round() / 10.0
}

/// Stage 3B: the projector a row auto-detects, if one sits beside it. The rule is the pairing a
/// person would do by eye: same folder, and one stem is the other's with the `mmproj` tag and its
/// separators removed - `mmproj-Qwen3-VL.gguf` beside `Qwen3-VL-Q4_K_M.gguf`, or the reverse
/// spelling. The longest match wins, so a family-specific projector beats a bare `mmproj.gguf`.
/// Stage 5C: two honest fallbacks keep an added folder from answering "no vision file": a shard
/// suffix (`-00001-of-00002`) is stripped before the stem comparison, because a split pack's row
/// names one part while its projector names the family; and a projector whose own stem is only a
/// precision tag (`mmproj-BF16.gguf`, `mmproj.gguf`) is the folder's generic projector and pairs
/// with any weights file sitting beside it.
fn mmproj_for(model: &Model, projectors: &[Model]) -> Option<String> {
    let dir = Path::new(model.path.as_str()).parent()?;
    let clean = |stem: &str| -> String {
        stem.to_ascii_lowercase()
            .trim_start_matches("mmproj")
            .trim_start_matches(|c: char| c == '-' || c == '_' || c == ' ' || c == '.')
            .to_string()
    };
    // The shard grammar off the model's stem: `qwen4-...-00001-of-00002` prices as the family
    // `qwen4-...`, and the projector beside it is named for the family too.
    let unshard = |stem: &str| -> String {
        let lower = stem.to_ascii_lowercase();
        match lower.rfind("-of-") {
            Some(at) => match lower[..at].rfind('-') {
                Some(dash) => {
                    let digits = &lower[dash + 1..at];
                    if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                        lower[..dash].to_string()
                    } else {
                        lower.clone()
                    }
                }
                None => lower.clone(),
            },
            None => lower.clone(),
        }
    };
    let mine = unshard(model.name.as_str());
    if mine.is_empty() {
        return None;
    }
    // A projector stem that is only a precision tag (or nothing at all) is the folder's generic
    // projector: it pairs with any weights file beside it, which is the `mmproj-BF16.gguf` case.
    let generic_tag = |stem: &str| -> bool {
        matches!(stem, "" | "bf16" | "f16" | "f32" | "fp16" | "fp32" | "q4_0" | "q8_0" | "mmproj")
    };
    let mut best: Option<(usize, String)> = None;
    let mut generic: Option<String> = None;
    for p in projectors.iter().filter(|p| p.projector) {
        if Path::new(p.path.as_str()).parent() != Some(dir) {
            continue;
        }
        let theirs = clean(p.name.as_str());
        if generic_tag(&theirs) {
            let candidate = p.name.clone();
            if generic.as_ref().map(|held| candidate.len() > held.len()).unwrap_or(true) {
                generic = Some(candidate);
            }
            continue;
        }
        if theirs.is_empty() || !(mine.starts_with(theirs.as_str()) || theirs.starts_with(mine.as_str())) {
            continue;
        }
        if best.as_ref().map(|(score, _)| theirs.len() > *score).unwrap_or(true) {
            best = Some((theirs.len(), p.name.clone()));
        }
    }
    // The family match wins; the folder's generic projector stands in when none names the family.
    best.map(|(_, name)| name).or(generic)
}

pub(super) fn model_id_of(path: &Path) -> String {
    // The id keeps the dots and underscores a file name really carries: the pack on this disk is
    // `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf`, so its id is `qwen3.8-flash-next-gyro-s-tq1_0`.
    // Turning every separator into `-` invented an id no UI button and no config ever names.
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_lowercase();
    stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' { c } else { '-' })
        .collect::<String>()
}

/// The position of a split-shard file name: (prefix, index, total) of the
/// `prefix-NNNNN-of-MMMMM.gguf` grammar. None for a plain single-file name. The grammar is the one
/// `engine/gguf.rs` walks with; the catalog needs the INDEX too, to know which part is the pack's
/// leading shard and which are the secondary ones the dropdown hides.
fn shard_position(file_name: &str) -> Option<(String, u64, u64)> {
    let lower = file_name.to_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let stem = &file_name[..file_name.len() - 5];
    let of_at = stem.rfind("-of-")?;
    let total: u64 = stem[of_at + 4..].parse().ok()?;
    if total < 1 || total > 99_999 {
        return None;
    }
    let before_of = &stem[..of_at];
    // The digits are gathered back-to-front (the counter is right-aligned in the stem), so they
    // are turned around again before the parse: "00001" read as "10000" would hide the leading
    // shard as if it were a secondary one.
    let digits: String = before_of
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    if digits.is_empty() {
        return None;
    }
    let index: u64 = digits.parse().ok()?;
    let prefix = before_of[..before_of.len() - digits.len()].to_string();
    Some((prefix, index, total))
}

pub fn scan_models(exe_dir: &Path, data_dir: &Path) -> Vec<Model> {
    let declared_roots = models_roots(exe_dir, data_dir);
    let validation_roots = engine::confined_model_roots(exe_dir, data_dir, &declared_roots);
    scan_models_with_validator(exe_dir, data_dir, |candidate| {
        engine::confined_model_candidate(&validation_roots, data_dir, candidate)
    })
}

pub(crate) fn scan_models_with_validator<F>(exe_dir: &Path, data_dir: &Path, mut validate: F) -> Vec<Model>
where
    F: FnMut(&Path) -> Option<PathBuf>,
{
    let declared_roots = models_roots(exe_dir, data_dir);
    let mut files: Vec<PathBuf> = Vec::new();
    for root in &declared_roots {
        walk(root, 0, &mut files);
    }
    // A vision pair is not a chat model. Its two halves live under data/models/vision/<slug>/ and the
    // bridge owns that folder as one bound pair; listing the halves here would offer a person a
    // projector as if it were a model they could load.
    let vision_root = data_dir.join("models").join("vision");
    files.retain(|found| !crate::path_gate::paths_contained(&vision_root, found));
    files.sort();
    // Validate each complete group before it can influence the catalog. A failed group is omitted,
    // never partially listed or replaced by a single-file fallback.
    let mut bytes_by_path = std::collections::HashMap::new();
    files.retain(|path| {
        let Some(parts) = engine::gguf::shard_group_with_validator(path, &mut validate) else {
            return false;
        };
        let mut bytes = 0u64;
        for part in parts {
            let meta = match std::fs::symlink_metadata(&part) {
                Ok(meta) => meta,
                Err(_) => return false,
            };
            if !meta.is_file() || super::path_is_reparse(&part, &meta) {
                return false;
            }
            bytes = match bytes.checked_add(meta.len()) {
                Some(total) => total,
                None => return false,
            };
        }
        bytes_by_path.insert(path.clone(), bytes);
        true
    });
    // A split pack (`*-00001-of-0000N.gguf` ..) is ONE logical model: the leading shard stands for
    // the whole set and the secondary shards are hidden from the catalog and the dropdown. The
    // key of a group is the folder plus the prefix plus the declared total, so two different packs
    // with the same prefix in different folders stay separate.
    let mut leading: std::collections::HashMap<(PathBuf, String, u64), PathBuf> = std::collections::HashMap::new();
    for path in &files {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        if let Some((prefix, index, total)) = shard_position(&name) {
            let key = (path.parent().unwrap_or(Path::new("")).to_path_buf(), prefix, total);
            let better = leading.get(&key).map(|held| {
                let held_name = held.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                shard_position(&held_name).map(|(_, held_index, _)| held_index).unwrap_or(u64::MAX) > index
            }).unwrap_or(true);
            if better {
                leading.insert(key, path.clone());
            }
        }
    }
    let mut out: Vec<Model> = Vec::new();
    let mut ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    for path in files {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        if let Some((prefix, index, total)) = shard_position(&name) {
            let key = (path.parent().unwrap_or(Path::new("")).to_path_buf(), prefix, total);
            // A secondary shard of a pack the scan already saw is hidden: one entry per pack.
            if index > 1 && leading.get(&key).is_some() {
                continue;
            }
        }
        let id = model_id_of(&path);
        // One id, one row: the same weights found through two roots must not become two versions.
        if !ids.insert(id.clone()) {
            continue;
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
        // A split pack prices across its WHOLE set: the row's bytes are the sum of every part on
        // disk, not the one part this entry names.
        let bytes: u64 = bytes_by_path.get(&path).copied().unwrap_or(0);
        let projector = stem.to_lowercase().starts_with("mmproj");
        let family = family_of(&stem);
        let quant = quant_of(&stem);
        out.push(Model {
            id,
            name: stem,
            family,
            quant,
            path: path.display().to_string(),
            bytes,
            projector,
        });
    }
    out
}

/// The path a screen prints. The release folder's own name comes first - `Release\models\...`  - 
/// because the person reads this line to find the file, and an absolute `C:\Users\...\Release\...`
/// string hides which tree is theirs. Nothing here ever names `Documents\Legacy`: the scan only
/// walks this release's own `models` folder.
pub fn display_path(exe_dir: &Path, path: &str) -> String {
    let full = PathBuf::from(path);
    match full.strip_prefix(exe_dir) {
        Ok(rel) => match exe_dir.file_name() {
            Some(name) => name.to_string_lossy().to_string() + "\\" + &rel.display().to_string(),
            None => rel.display().to_string(),
        },
        Err(_) => String::from(path),
    }
}

/// The weights file a request names. A caller may give the catalog id, the printed release path
/// (`Release\models\...`), a path relative to the release folder or an absolute one; every form is
/// resolved against this release's own scan, and a file that is not on disk is refused by name.
pub fn resolve_weights(exe_dir: &Path, data_dir: &Path, requested: &str) -> Option<String> {
    let trimmed = requested.trim();
    if trimmed.is_empty() || crate::path_gate::validate_shape(trimmed).is_err() {
        return None;
    }
    let requested_path = Path::new(trimmed);
    // Absolute external files remain the picker's documented exception. Relative paths must never
    // be probed against the process CWD; they are anchored and gated below.
    if requested_path.is_absolute() {
        if super::confined_model_parts(exe_dir, data_dir, requested_path).is_some() {
            return Some(String::from(trimmed));
        }
        return None;
    }
    let models = scan_models(exe_dir, data_dir);
    if let Some(found) = models.iter().find(|m| m.id == trimmed || m.name == trimmed) {
        return Some(String::from(found.path.as_str()));
    }
    // `Release\models\file.gguf` - the release folder's own name is not part of the real path.
    let folder = exe_dir.file_name().and_then(|n| n.to_str()).unwrap_or("Release");
    let back = format!("{folder}\\");
    let slash = format!("{folder}/");
    let stripped = match trimmed.strip_prefix(back.as_str()) {
        Some(rest) => rest,
        None => match trimmed.strip_prefix(slash.as_str()) {
            Some(rest) => rest,
            None => trimmed,
        },
    };
    let candidate = exe_dir.join(stripped);
    let raw = candidate.to_string_lossy();
    let mut roots = models_roots(exe_dir, data_dir);
    roots.push(exe_dir.join("models"));
    roots.push(data_dir.join("models"));
    for root in roots {
        let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Model).with_data_dir(data_dir);
        if let Ok(resolved) = gate.resolve(raw.as_ref(), crate::path_gate::AccessMode::Read) {
            if resolved.is_file() {
                return Some(candidate.display().to_string());
            }
        }
    }
    None
}

/// The path inside a repository that holds this file. A sharded pack ships under its quant folder
/// (`IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`), so a link built from the bare
/// file name would point at a place the repository does not have; the path comes from the official
/// table's own file list, never from a guess. A single-file pack sits at the root of its repo.
fn repo_file_of(stem: &str, files: &[&str]) -> String {
    for entry in files {
        let path_in_repo = entry.to_string();
        let tail: &str = match path_in_repo.rfind('/') {
            Some(i) => &path_in_repo[i + 1..],
            None => path_in_repo.as_str()
        };
        if Path::new(tail).file_stem().and_then(|s| s.to_str()).unwrap_or("") == stem {
            return path_in_repo;
        }
    }
    format!("{stem}.gguf")
}

/// Where these weights came from. The repository is the one the official catalog names for that
/// pack - Gyro, Swift, GSQ-RCO or Unsloth - matched by the file's own name, so the source is named
/// file by file and never invented. A pack the operator placed themselves has no repo: it is theirs,
/// and the answer says so.
pub fn repo_source(model: &Model) -> Value {
    let stem = Path::new(model.path.as_str())
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    for (_, repo, name, _, files, _) in OFFICIAL_CATALOG {
        if !(stem == *name || stem.starts_with(name)) {
            continue;
        }
        let inside = repo_file_of(&stem, files);
        return serde_json::json!({
            "repo": *repo,
            "file": inside,
            "url": format!("https://huggingface.co/{repo}/resolve/main/{inside}")
        });
    }
    serde_json::json!({ "repo": null, "file": format!("{stem}.gguf"), "url": null })
}

/// The repository this release downloads Gyro weights from. One constant, named in the catalog,
/// so a Download button and a screen never disagree about where the bytes come from.
pub const GYRO_REPO: &str = "agentionai/Qwen3.8-Flash-Next-Gyro-GGUF";

/// `/api/models/catalog`: the ladder the Models screen is built from. Every profile is either a
/// file this disk really holds (state `downloaded`) or a file of the official repository that is
/// not here yet (state `missing`, with the real byte size of the repo's file). The last row is the
/// operator's own GGUF - a file they pick themselves, never a fabricated name.
pub fn catalog(state: &AppState) -> Value {
    let models = scan_models(&state.exe_dir, &state.data_dir);
    let up = engine_up(state);
    let raising = matches!(status_of(state).phase, "Loading" | "Starting");
    let loaded = loaded_model(&state.exe_dir, &state.data_dir).filter(|_| up || raising);
    let ceiling = context_max(state);
    let ram_total = hardware_bundle(state)["memory"]["totalGb"].as_f64().unwrap_or(0.0);
    // Read once for the whole ladder: every row of one screen shares this window's KV choice.
    let kv_choice = kv_split(state);

    let mut profiles: Vec<Value> = Vec::new();
    for m in models.iter().filter(|m| !m.projector) {
        let serving = loaded.as_deref() == Some(m.path.as_str());
        profiles.push(serde_json::json!({
            "id": String::from(m.id.as_str()),
            "name": String::from(m.name.as_str()),
            "family": String::from(m.family.as_str()),
            "quant": String::from(m.quant.as_str()),
            "category": category_of(m.name.as_str()),
            "kind": "gguf",
            "state": if serving && raising { "loading" } else if serving && up { "loaded" } else { "downloaded" },
            "onDisk": true,
            "path": display_path(&state.exe_dir, m.path.as_str()),
            "absPath": String::from(m.path.as_str()),
            "bytes": m.bytes,
            "diskGb": (m.bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round(),
            "downloadGb": (m.bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round(),
            "ramNeededGb": round1(m.bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            "contextMax": ceiling,
            "kv": kv_choice.clone(),
            "repo": repo_source(m),
            "downloadable": false,
            "canLoad": true,
        }));
    }
    // The official catalog's tree, category by category, for the packs this disk does not hold yet.
    // Every row is copied from the official catalog file; a pack that is not on this disk is shown
    // as missing with the repository's own file list, never as a file this app made up.
    for (category, repo, name, quant, files, size_b) in OFFICIAL_CATALOG {
        if profiles.iter().any(|p| p["name"].as_str() == Some(name)) {
            continue;
        }
        // The file this row would land on once the operator downloads it. The row is built before
        // that happens, so the path is named here and measured once below.
        let candidate = state.exe_dir.join("models").join(format!("{name}.gguf"));
        let candidate_name = candidate.display().to_string();
        let measured_gib = super::confined_weights_gib(&state.exe_dir, &state.data_dir, &candidate_name);
        profiles.push(serde_json::json!({
            "id": name.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' { c } else { '-' }).collect::<String>(),
            "name": String::from(*name),
            "family": String::from(*repo).split('/').next().unwrap_or("").to_string(),
            "quant": String::from(*quant),
            "category": String::from(*category),
            "kind": "gguf",
            "state": "missing",
            "onDisk": false,
            "path": format!("Release\\models\\{name}.gguf"),
            "absPath": candidate_name,
            "bytes": *size_b,
            "diskGb": (*size_b as f64 / (1024.0 * 1024.0 * 1024.0)).round(),
            "downloadGb": (*size_b as f64 / (1024.0 * 1024.0 * 1024.0)).round(),
            // RAM a pack needs is measured from the file once it is on this disk; a pack that is not
            // here yet is stated as unknown rather than as a borrowed footprint of somebody else's
            // model. An unmeasured row answers null, never 0.0: zero would read as "this 158 GB pack
            // costs no RAM", which is the claim that let an absent file price itself under the budget.
            "ramNeededGb": if measured_gib > 0.0 { Value::from(round1(measured_gib)) } else { Value::Null },
            "contextMax": ceiling,
            "repo": {
                "repo": String::from(*repo),
                "file": files[0],
                "files": *files,
                "url": format!("https://huggingface.co/{repo}/resolve/main/{files0}", files0 = files[0])
            },
            "downloadable": true,
            "canLoad": false,
        }));
    }
    profiles.push(serde_json::json!({
        "id": "own-gguf",
        "name": "Use your own GGUF...",
        "family": "local",
        "quant": "as named by the file",
        "category": "Custom GGUF",
        "kind": "picker",
        "state": "picked",
        "onDisk": false,
        "path": "",
        "absPath": "",
        "bytes": 0,
        "diskGb": null,
        "downloadGb": null,
        "ramNeededGb": null,
        "contextMax": ceiling,
        "repo": { "repo": null, "file": null, "url": null },
        "downloadable": false,
        "canLoad": false,
        "note": "Pick any .gguf on this computer; the engine loads the file you point at. RAM it needs is whatever that file's own size demands.",
        "ramTotalGb": ram_total
    }));
    // The category tree the Models screen groups rows by. The order is the official catalog's own:
    // Gyro, Swift, GSQ-RCO, Unsloth, then the operator's own GGUF. A category only appears if a row
    // of it exists, so an empty group never shows as a section with nothing in it.
    let mut categories: Vec<Value> = Vec::new();
    for name in ["Gyro models", "Swift models", "GSQ-RCO models", "Unsloth models", "Custom GGUF"] {
        let rows: Vec<&Value> = profiles.iter().filter(|p| p["category"].as_str() == Some(name)).collect();
        if rows.is_empty() {
            continue;
        }
        let repo = rows
            .iter()
            .find_map(|p| p["repo"]["repo"].as_str())
            .unwrap_or("");
        categories.push(serde_json::json!({
            "id": name.to_lowercase().replace(' ', "-"),
            "name": String::from(name),
            "repository": repo,
            "count": rows.len(),
            "downloaded": rows.iter().filter(|p| p["state"].as_str() == Some("downloaded")).count(),
            "missing": rows.iter().filter(|p| p["state"].as_str() == Some("missing")).count(),
        }));
    }
    serde_json::json!({
        "mode": "real",
        "repository": GYRO_REPO,
        "catalogSource": "this release's own catalog table (Release\\models + the download manifest)",
        "categories": categories,
        "modelsDir": display_path(&state.exe_dir, &models_roots(&state.exe_dir, &state.data_dir).first().map(|p| p.display().to_string()).unwrap_or_default()),
        "enginePortOpen": up,
        "profiles": profiles,
        "downloads": downloads(state),
        "ramTotalGb": ram_total
    })
}

/// The repositories the official catalog draws weights from. Each name is taken from the
/// official Legacy's own catalog file (`Programs\Legacy\control\data\gguf_fingerprints.json`), not
/// written by this app.
pub const SWIFT_REPO: &str = "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF";
pub const GSQ_REPO: &str = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF";
pub const GSQ_CODER_REPO: &str = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
pub const UNSLOTH_REPO: &str = "unsloth/Qwen3.8-Flash-Next-GGUF";

/// The category tree of the official catalog: category, repository, pack name, quant, the files the
/// repository ships and the size the official catalog records for the pack. A sharded pack ships
/// several files, so a Download row names every shard it has to fetch - one shard is not a model.
/// Copied row for row from the official catalog file; no file name here is invented.
pub const OFFICIAL_CATALOG: &[(&str, &str, &str, &str, &[&str], u64)] = &[
    ("Gyro models", GYRO_REPO, "Qwen3.8-Flash-Next-Gyro-S-TQ1_0", "TQ1_0", &["Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf"], 58_487_015_808),
    ("Gyro models", GYRO_REPO, "Qwen3.8-Flash-Next-Gyro-M-TQ2_0", "TQ2_0", &["Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf"], 91_965_774_272),
    ("Gyro models", GYRO_REPO, "Qwen3.8-Flash-Next-Gyro-L-TQ3_0", "TQ3_0", &["Qwen3.8-Flash-Next-Gyro-L-TQ3_0.gguf"], 108_323_559_808),
    ("Swift models", SWIFT_REPO, "Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0", "Q2_0", &["Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf", "Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf"], 66_538_928_640),
    ("Swift models", SWIFT_REPO, "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS", "IQ2_XS", &["Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf", "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf"], 68_141_143_040),
    ("Swift models", SWIFT_REPO, "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS", "IQ3_XXS", &["Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"], 75_955_048_960),
    ("Swift models", SWIFT_REPO, "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S", "IQ3_S", &["Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"], 83_732_712_960),
    ("GSQ-RCO models", GSQ_REPO, "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0", "Q2_0", &["Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf", "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf"], 66_412_853_760),
    ("GSQ-RCO models", GSQ_REPO, "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS", "IQ2_XS", &["IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf", "IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf"], 68_015_068_160),
    ("GSQ-RCO models", GSQ_REPO, "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS", "IQ3_XXS", &["IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"], 75_828_974_080),
    ("GSQ-RCO models", GSQ_REPO, "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S", "IQ3_S", &["IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"], 83_606_638_080),
    ("GSQ-RCO models", GSQ_CODER_REPO, "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M", "IQ1_M", &["IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf", "IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf"], 58_397_560_320),
    ("Unsloth models", UNSLOTH_REPO, "Qwen3.8-Flash-Next-UD-IQ4_XS", "UD-IQ4_XS", &["UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf", "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf", "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf"], 93_671_559_680),
    ("Unsloth models", UNSLOTH_REPO, "Qwen3.8-Flash-Next-UD-Q4_K_XL", "UD-Q4_K_XL", &["UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf", "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf", "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf"], 111_323_630_080),
    ("Unsloth models", UNSLOTH_REPO, "Qwen3.8-Flash-Next-UD-Q5_K_XL", "UD-Q5_K_XL", &["UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00006.gguf", "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00002-of-00006.gguf", "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00003-of-00006.gguf", "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00004-of-00006.gguf", "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00005-of-00006.gguf", "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00006-of-00006.gguf"], 158_275_381_760),
    ("Unsloth models", UNSLOTH_REPO, "Qwen3.8-Flash-Next-UD-Q6_K_XL", "UD-Q6_K_XL", &["UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00006.gguf", "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00002-of-00006.gguf", "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00003-of-00006.gguf", "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00004-of-00006.gguf", "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00005-of-00006.gguf", "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00006-of-00006.gguf"], 169_154_357_760),
    ("Unsloth models", UNSLOTH_REPO, "Qwen3.8-Flash-Next-Q8_0", "Q8_0", &["Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf", "Q8_0/Qwen3.8-Flash-Next-Q8_0-00002-of-00006.gguf", "Q8_0/Qwen3.8-Flash-Next-Q8_0-00003-of-00006.gguf", "Q8_0/Qwen3.8-Flash-Next-Q8_0-00004-of-00006.gguf", "Q8_0/Qwen3.8-Flash-Next-Q8_0-00005-of-00006.gguf", "Q8_0/Qwen3.8-Flash-Next-Q8_0-00006-of-00006.gguf"], 188_214_008_320),
];

/// The category a file on this disk belongs to, read from its own name. A pack this app did not
/// recognise is `Custom GGUF`, which is honest: the operator placed it, no repository is claimed.
pub fn category_of(stem: &str) -> &'static str {
    if stem.contains("Gyro") {
        "Gyro models"
    } else if stem.contains("Swift") {
        "Swift models"
    } else if stem.contains("GSQ-RCO") {
        "GSQ-RCO models"
    } else if stem.contains("UD-") || stem.contains("Q8_0") {
        "Unsloth models"
    } else {
        "Custom GGUF"
    }
}

/// The download rows this process reports, newest first. A row is a native resumable fetch of this
/// release; its progress is the bytes on disk against the size the repository names, never a guess.
pub fn downloads(state: &AppState) -> Vec<Value> {
    state.downloads.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

/// The model catalog the Models screen draws: one variant per GGUF file, each with its own
/// Load action. Projector files are listed beside the catalog, never as a loadable version.
fn scan_catalog_row(
    path: &Path,
    roots: &[PathBuf],
    data_dir: &Path,
) -> Result<Option<engine::ModelScan>, String> {
    let mut validate = |candidate: &Path| engine::confined_model_candidate(roots, data_dir, candidate);
    let scan = engine::gguf::scan_model_with_validator(path, &mut validate);
    if scan.is_none() && engine::gguf::shard_group_with_validator(path, &mut validate).is_none() {
        return Err(String::from("catalog shard group failed confinement validation"));
    }
    Ok(scan)
}

pub fn library(state: &AppState) -> Value {
    let models = scan_models(&state.exe_dir, &state.data_dir);
    // Stage 3B: the projectors beside the weights, gathered once so each row can name its own
    // auto-detected mmproj without a second walk of the tree.
    let projector_models: Vec<Model> = models.iter().filter(|m| m.projector).cloned().collect();
    let loaded = loaded_model(&state.exe_dir, &state.data_dir);
    let root = models_roots(&state.exe_dir, &state.data_dir).first().cloned().unwrap_or(state.exe_dir.clone());
    let (free_gb, total_gb) = hardware::disk_gb(&root);
    let ceiling = context_max(state);
    // One measurement per screen, not one per card: the RAM in the machine, the KV shape this
    // window runs and what is resident now are the same for every row of the ladder, so they are
    // read once here. A probe set per row was how a five-model disk paid five hardware probes
    // (DXGI, NVML, Win32) and five GGUF header reads for one click on the Models screen.
    let ram_total = hardware_bundle(state)["memory"]["totalGb"].as_f64().unwrap_or(0.0);
    let kv_choice = kv_split(state);
    let resident_now = resident_tokens(state);
    // One status source for every screen. A sidecar alone is not proof of a loaded model: only a
    // live engine on 8080 counts. While it is raising, nothing may say "Ready" or "Running".
    let engine_phase = status_of(state).phase;
    let up = engine_up(state);
    let raising = matches!(engine_phase, "Loading" | "Starting");
    let loaded_here = loaded.clone().filter(|_| up || raising);
    let variant_state = if raising {
        "loading"
    } else if engine_phase == "Unloading" {
        "unloading"
    } else if up {
        "loaded"
    } else {
        "downloaded"
    };
    let validation_roots = engine::confined_model_roots(
        &state.exe_dir,
        &state.data_dir,
        &models_roots(&state.exe_dir, &state.data_dir),
    );
    let variants: Vec<Value> = models
        .iter()
        .filter(|m| !m.projector)
        .filter_map(|m| {
            let path = Path::new(m.path.as_str());
            let scan = match scan_catalog_row(path, &validation_roots, &state.data_dir) {
                Ok(scan) => scan,
                Err(_) => return None,
            };
            // One confined header scan supplies both the architecture facts and the byte total.
            let row_gib = scan.as_ref().map(|scan| scan.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
                .unwrap_or_else(|| m.bytes as f64 / (1024.0 * 1024.0 * 1024.0));
            // Stage 3B: the three facts the row now names beside quant and size. The architecture
            // is read from the file's own header when one can be read; a file that will not parse
            // simply shows no architecture rather than a guessed one. The parameter figure is the
            // bytes-and-quant estimate the screen prints with a tilde. The projector is the mmproj
            // that sits beside this file in the same folder, matched by stem.
            //
            // Stage 8: a file whose NAME declares no quant tag (a test copy, a renamed trunk) no
            // longer reads "(unknown)" in the dropdown when its own header can answer: the
            // dominant tensor type carries the real quantisation name. The estimate prices from
            // the header's name too, so the row never invents one it cannot name.
            let arch = scan.as_ref().map(|s| s.arch.clone()).filter(|a| !a.is_empty());
            // The PLE verdict before the click: a weights file that declares per-layer embeddings in
            // its metadata but carries no per_layer_token_embd tensor is an incomplete or mis-merged
            // export the raise would refuse. The census already read this header for the architecture
            // and the quant, so the warning rides the same answer at no extra cost.
            let ple_warning = scan.as_ref().and_then(engine::ple_inconsistency);
            let quant_label = if m.quant == "unknown" {
                let named = engine::quant_name_for_type(scan.as_ref().map(|s| s.quant_type).unwrap_or(0));
                if named.is_empty() { m.quant.clone() } else { named.to_string() }
            } else {
                m.quant.clone()
            };
            let params_bn = if m.bytes > 0 { Some(est_params_billion(quant_label.as_str(), m.bytes)) } else { None };
            let mmproj = mmproj_for(m, &projector_models);
            Some(serde_json::json!({
                "id": String::from(m.id.as_str()),
                "name": String::from(m.name.as_str()),
                "family": String::from(m.family.as_str()),
                "quant": String::from(quant_label.as_str()),
                "arch": arch,
                "paramsBn": params_bn,
                "pleWarning": ple_warning,
                "mmproj": mmproj,
                // A file that lies in `Release\models\` is DOWNLOADED. Not "installed", not
                // "ready": the engine being down never changes what is on the disk.
                "state": if loaded_here.as_deref() == Some(m.path.as_str()) { variant_state } else { "downloaded" },
                "diskGb": (m.bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round(),
                "downloadGb": (m.bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round(),
                // The exact byte count beside the rounded gigabytes: the vision card asks the route
                // door for bytes, and a figure rounded to whole gigabytes would turn a 78 GB file
                // into a budget that is off by most of a gigabyte.
                "bytes": m.bytes,
                // The card names the footprint of THIS file, measured from the file itself: the bytes
                // its weights occupy, and the KV the window this release runs will cost. Nothing is
                // invented, and nothing is claimed as "in use" until the engine actually serves them.
                "ramNeededGb": round1(row_gib),
                "memoryGb": if up || raising { round1(row_gib) } else { 0.0 },
                "ramTotalGb": ram_total,
                "contextMax": ceiling,
                "residentTokens": resident_now,
                // Beside the KV choice: what the whole window costs and what stays resident, so the
                // ladder is chosen against a number rather than against a guess.
                "kv": kv_choice.clone(),
                "local": true,
                // What the screen prints, and what the engine is handed. The UI shows the release's
                // own path; the worker needs the absolute one.
                "path": display_path(&state.exe_dir, m.path.as_str()),
                "absPath": String::from(m.path.as_str()),
                "repo": repo_source(m),
                "progress": null,
                "error": null,
            }))
        })
        .collect();
    let loaded_id = variants
        .iter()
        .find(|v| matches!(v["state"].as_str(), Some("loaded") | Some("loading") | Some("unloading")))
        .and_then(|v| v["id"].as_str())
        .map(String::from);
    let projectors: Vec<Value> = models
        .iter()
        .filter(|m| m.projector)
        .map(|m| serde_json::json!({ "name": String::from(m.name.as_str()), "path": String::from(m.path.as_str()), "diskGb": (m.bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round() }))
        .collect();
    serde_json::json!({
        "mode": "real",
        "loaded": loaded_id.clone(),
        "current": loaded_id,
        // No phantom gigabytes: memory in use by a model is zero until the engine is actually up.
        "status": if up { "Loaded" } else if raising { "Loading weights..." } else { "No model loaded" },
        "modelMemoryGb": if up || raising {
            round1(super::confined_weights_gib(&state.exe_dir, &state.data_dir, loaded_here.as_deref().unwrap_or("")))
        } else {
            0.0
        },
        "enginePortOpen": up,
        "disk": {
            "usedGb": (total_gb - free_gb).max(0.0).round(),
            "freeGb": free_gb.round(),
            "totalGb": total_gb.round(),
            // The screen names the folder that holds the weights; it is this release's own folder,
            // printed as `Release\models`, never as somebody else's tree.
            "modelsDir": models_roots(&state.exe_dir, &state.data_dir).first().map(|p| display_path(&state.exe_dir, &p.display().to_string())).unwrap_or_default()
        },
        "variants": variants,
        // The download jobs this process is running, with the child's own byte counts.
        "downloads": downloads(state),
        "projectors": projectors,
        "autoLoad": engine::lifecycle_flags(&state.exe_dir, &state.data_dir).auto_load,
        "ours": true
    })
}

#[cfg(test)]
mod ladder {
    use super::{catalog, models_roots, quant_of, repo_source};
    use serde_json::Value;
    use std::fs::{create_dir_all, remove_dir_all, write};
    use crate::AppState;
    use std::path::Path;

    /// A sharded pack prints its quant tag, not the index of one shard. Every GSQ-RCO, Swift and
    /// Unsloth row ships as several files named `-00001-of-00002`, so a reader that accepts any
    /// all-digit segment as a quant reads "00002" onto the Models screen: the shard counter and the
    /// word between the two counters are skipped, and the tag itself survives.
    #[test]
    fn a_shard_names_its_quant_and_not_its_place_in_the_pack() {
        let shard = ["Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S", "-00001-of-00002"].join("");
        assert_eq!(quant_of(&shard), "IQ3_S", "the tag, not the shard counter");
        let unsloth = ["Qwen3.8-Flash-Next-UD-Q6_K_XL", "-00003-of-00006"].join("");
        assert_eq!(quant_of(&unsloth), "Q6_K_XL", "the Q-family tag, without the folder prefix");
        let whole = "Qwen3.8-Flash-Next-Gyro-S-TQ1_0";
        assert_eq!(quant_of(whole), "TQ1_0", "a single-file pack keeps its own tag");
        let bare = "Qwen3.8-Flash-Next";
        assert_eq!(quant_of(&bare), "unknown", "a name that declares no quant says so");
    }

    /// The path a repository row carries names the folder the repository really keeps a shard in,
    /// taken from the official table's own file list. A link built from the bare file name would
    /// point at a place the repository does not have.
    #[test]
    fn a_shard_links_to_the_folder_the_repository_keeps_it_in() {
        let pack = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S";
        let stem = [pack, "-00001-of-00002"].join("");
        let model = super::Model {
            id: "gsq-shard".to_string(),
            name: stem.clone(),
            family: "qwen3.8".to_string(),
            quant: quant_of(&stem),
            path: Path::new("Release").join("models").join([stem.as_str(), ".gguf"].join("")).display().to_string(),
            bytes: 1,
            projector: false,
        };
        let row = repo_source(&model);
        assert_eq!(row["repo"].as_str(), Some("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"), "the official repository is named");
        let inside = row["file"].as_str().unwrap_or("");
        assert!(inside.starts_with("IQ3_S/"), "the link names the folder the repo keeps the shard in: {inside}");
        assert!(inside.contains(stem.as_str()), "and the shard itself: {inside}");
    }

    /// Stage 5A: ghost scan folders. The stored list can hold a folder somebody deleted or moved
    /// since it was added. The scan skips such an entry on read, but the file keeps it forever and
    /// the Remove door points at nothing. The purge drops the entries whose folder is gone,
    /// rewrites the file once, leaves the live entries untouched, and is idempotent.
    #[test]
    fn a_deleted_scan_folder_leaves_the_stored_list() {
        let dir = std::env::temp_dir().join(["unstrata-v2-ghostfolders-".to_string(), std::process::id().to_string()].join(""));
        let _ = remove_dir_all(&dir);
        let data = dir.join("data");
        create_dir_all(&data).expect("data folder");
        let live = dir.join("live");
        let gone = dir.join("gone");
        create_dir_all(&live).expect("live folder");
        create_dir_all(&gone).expect("gone folder");
        write(
            data.join("model_paths.json"),
            serde_json::json!({ "paths": [live.display().to_string(), gone.display().to_string()] }).to_string(),
        )
        .expect("paths file");
        remove_dir_all(&gone).expect("delete the ghost folder");
        let lines = super::purge_ghost_model_paths(&data);
        assert_eq!(lines.len(), 1, "one honest line: {}", lines.join(" | "));
        let stored: Value = serde_json::from_str(
            &std::fs::read_to_string(data.join("model_paths.json")).expect("rewritten"),
        )
        .expect("json");
        let kept: Vec<String> = stored["paths"]
            .as_array()
            .map(|list| list.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();
        assert_eq!(kept.len(), 1, "the live folder survives: {kept:?}");
        assert_eq!(kept[0], live.display().to_string(), "and it is the live one: {kept:?}");
        assert!(super::purge_ghost_model_paths(&data).is_empty(), "the sweep is idempotent");
        let _ = remove_dir_all(&dir);
    }

    /// A pack that is not on this disk costs nothing measured. Its RAM figure answers null, never
    /// 0.0: zero reads as "this 158 GB pack needs no RAM", which is the claim that let an absent
    /// file price itself under the budget. The row that really is on disk still carries a number.
    #[test]
    fn a_pack_that_is_not_on_this_disk_costs_nothing_measured() {
        let dir = std::env::temp_dir().join(["unstrata-v2-catalog-".to_string(), std::process::id().to_string()].join(""));
        let _ = remove_dir_all(&dir);
        create_dir_all(&dir).expect("temp folder");
        let models = dir.join("models");
        create_dir_all(&models).expect("models folder");
        let present = models.join(["Qwen3.8-Flash-Next-Gyro-S-TQ1_0", ".gguf"].join(""));
        write(&present, "fixture").expect("weights file");
        create_dir_all(&dir.join("data")).expect("data folder");
        let state = AppState::new(dir.clone(), dir.join("data"));
        let payload = catalog(&state);
        let rows: Vec<Value> = payload["profiles"].as_array().map(|a| a.to_vec()).unwrap_or(Vec::<Value>::new());
        let missing: Vec<&Value> = rows.iter().filter(|r| r["state"].as_str().unwrap_or("") == "missing").collect();
        assert!(!missing.is_empty(), "the official packs that are not here still appear as rows");
        for row in missing {
            assert!(row["ramNeededGb"].is_null(), "an unmeasured pack says unknown, never 0.0");
        }
        let on_disk: Vec<&Value> = rows.iter().filter(|r| r["onDisk"].as_bool() == Some(true)).collect();
        assert_eq!(on_disk.len(), 1, "the fixture is the only pack on this disk");
        let first_row = on_disk[0];
        assert!(first_row["ramNeededGb"].as_f64().map(|v| v >= 0.0).unwrap_or(false), "a measured footprint is a number");
    }

    /// Stage 3B: the extra scan folders the Models screen's bar manages. Add stores one, the scan
    /// walks it and finds its GGUF, a second add of the same folder is a no-op note, a folder that
    /// is not there is refused, and remove drops it again. The two built-in roots are never in the
    /// stored list, so no remove can touch them.
    #[test]
    fn an_added_scan_folder_joins_the_walk_and_leaves_cleanly() {
        let dir = std::env::temp_dir().join(["unstrata-v2-paths-".to_string(), std::process::id().to_string()].join(""));
        let _ = remove_dir_all(&dir);
        create_dir_all(&dir).expect("temp folder");
        create_dir_all(dir.join("data")).expect("data folder");
        let shelf = dir.join("my-weights");
        create_dir_all(&shelf).expect("extra folder");
        write(shelf.join(["Extra-Pack-Q4_K_M", ".gguf"].join("")), "fixture").expect("weights file");
        let data = dir.join("data");
        let exe = dir.clone();
        // The stored entry is the canonical path, so the walk compares against the same spelling.
        let shelf_canon = shelf.canonicalize().expect("canonical shelf");
        // Before the add, the extra folder is not a root.
        assert!(!models_roots(&exe, &data).contains(&shelf_canon), "an unadded folder is not scanned");
        let added = super::model_paths_add(&data, shelf.display().to_string().as_str()).expect("add");
        assert_eq!(added["ok"].as_bool(), Some(true));
        // The roots carry the plain spelling now (the verbatim prefix is stripped at the source),
        // so the comparison normalizes both sides the same way.
        assert!(
            models_roots(&exe, &data).iter().any(|r| super::same_folder(&r.display().to_string(), &shelf_canon.display().to_string())),
            "the added folder joins the walk"
        );
        let found = super::scan_models(&exe, &data);
        assert!(found.iter().any(|m| m.name.contains("Extra-Pack")), "the scan finds the folder's GGUF");
        // A second add of the same folder is a note, not a duplicate.
        let again = super::model_paths_add(&data, shelf.display().to_string().as_str()).expect("re-add");
        assert_eq!(again["ok"].as_bool(), Some(true));
        assert_eq!(super::stored_model_paths(&data).len(), 1, "one folder, one entry");
        // A folder that is not there is a refusal, not a queue.
        let missing = super::model_paths_add(&data, dir.join("nope").display().to_string().as_str());
        assert!(missing.is_err(), "a missing folder is refused");
        // The view names the roots and the stored list.
        let view = super::model_paths_view(&exe, &data);
        assert_eq!(view["added"].as_array().map(|a| a.len()), Some(1), "the view lists the stored folder");
        assert_eq!(view["max"].as_u64(), Some(super::MODEL_PATHS_MAX as u64));
        // Remove drops it, and removing again refuses.
        let removed = super::model_paths_remove(&data, shelf.display().to_string().as_str()).expect("remove");
        assert_eq!(removed["ok"].as_bool(), Some(true));
        assert!(!models_roots(&exe, &data).contains(&shelf_canon), "the folder left the walk");
        assert!(super::model_paths_remove(&data, shelf.display().to_string().as_str()).is_err(), "a second remove refuses");
        let _ = remove_dir_all(&dir);
    }

    /// Stage 3B: the row's auto-detected projector and its parameter estimate. The pairing is the
    /// one a person does by eye - same folder, stems that match once the `mmproj` tag is peeled -
    /// and the longest match wins over a bare projector. The estimate is bytes over bits-per-weight,
    /// priced per quant family, and an unknown quant prices at the Q4 middle.
    #[test]
    fn a_row_names_its_projector_and_prices_its_estimate() {
        let model = super::Model {
            id: "q3vl".to_string(),
            name: "Qwen3-VL-8B-Q4_K_M".to_string(),
            family: "qwen3-vl".to_string(),
            quant: "Q4_K_M".to_string(),
            path: Path::new("shelf").join("Qwen3-VL-8B-Q4_K_M.gguf").display().to_string(),
            bytes: 5_000_000_000,
            projector: false,
        };
        let bare = super::Model {
            id: "mmproj".to_string(),
            name: "mmproj".to_string(),
            family: "mmproj".to_string(),
            quant: "F16".to_string(),
            path: Path::new("shelf").join("mmproj.gguf").display().to_string(),
            bytes: 900_000_000,
            projector: true,
        };
        let specific = super::Model {
            id: "mmproj-qwen3vl".to_string(),
            name: "mmproj-Qwen3-VL".to_string(),
            family: "mmproj".to_string(),
            quant: "F16".to_string(),
            path: Path::new("shelf").join("mmproj-Qwen3-VL.gguf").display().to_string(),
            bytes: 900_000_000,
            projector: true,
        };
        let elsewhere = super::Model {
            id: "mmproj-far".to_string(),
            name: "mmproj-Qwen3-VL-8B".to_string(),
            family: "mmproj".to_string(),
            quant: "F16".to_string(),
            path: Path::new("other").join("mmproj-Qwen3-VL-8B.gguf").display().to_string(),
            bytes: 900_000_000,
            projector: true,
        };
        assert_eq!(
            super::mmproj_for(&model, &[bare.clone(), specific.clone(), elsewhere.clone()]).as_deref(),
            Some("mmproj-Qwen3-VL"),
            "the longest same-folder match wins"
        );
        assert_eq!(super::mmproj_for(&model, &[elsewhere.clone()]).as_deref(), None, "a folder away is not a pair");
        assert_eq!(super::mmproj_for(&model, &[]).as_deref(), None, "no projector means no pair");
        // The estimate: 5 GB at the Q4_K price is about 8.2 billion parameters.
        let bn = super::est_params_billion("Q4_K_M", 5_000_000_000);
        assert!((7.5..9.0).contains(&bn), "the Q4_K estimate lands near 8.2B, got {bn}");
        assert!(super::est_params_billion("F16", 1_000_000_000) < super::est_params_billion("Q4_K_M", 1_000_000_000),
            "an F16 byte prices fewer parameters than a Q4 byte");
        assert!(super::est_params_billion("something-odd", 1_000_000_000) > 0.0, "an unknown quant still prices");
    }

    /// Stage 4A: the ghost-model purge. A sidecar whose model name claims a weights path that is
    /// not a file on this disk reads as nothing loaded, so every screen falls back to the clean
    /// "No model loaded" state; a file that exists is the loaded model; the mock names itself and
    /// is exempt.
    #[test]
    fn a_sidecar_naming_a_file_off_the_disk_does_not_count_as_loaded() {
        let _port_slot = super::super::engine::PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-loaded-ghost-{}", std::process::id()));
        let exe = dir.join("release");
        let sidecar_dir = exe.join("data").join("sidecar");
        create_dir_all(&sidecar_dir).expect("sidecar folder");
        let port = super::super::engine::engine_port();
        let sidecar = sidecar_dir.join(format!("engine-{port}.json"));
        write(&sidecar, r#"{"sidecar":{"model":"C:\\nope\\ghost-pack.gguf"}}"#).expect("sidecar");
        assert!(super::super::loaded_model(&exe, &exe.join("data")).is_none(), "a ghost file is not a loaded model");
        // A real file on disk is the loaded model, and the mock's self-name passes through.
        let real = exe.join("real.gguf");
        write(&real, "weights").expect("weights");
        let escaped = real.display().to_string().replace('\\', "\\\\");
        write(&sidecar, format!("{{\"sidecar\":{{\"model\":\"{escaped}\"}}}}")).expect("real sidecar");
        assert_eq!(
            super::super::loaded_model(&exe, &exe.join("data")).as_deref(),
            Some(real.display().to_string().as_str()),
            "a file on disk is the loaded model"
        );
        write(&sidecar, r#"{"sidecar":{"model":"mock"}}"#).expect("mock sidecar");
        assert_eq!(super::super::loaded_model(&exe, &exe.join("data")).as_deref(), Some("mock"), "the mock names itself");
        let _ = remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod split_pack {
    use super::{scan_models, strip_verbatim_prefix, model_paths_add, model_paths_remove, stored_model_paths};
    use std::path::Path;
    use std::fs::{create_dir_all, remove_dir_all, write};

    /// A split pack is ONE logical model in the catalog: the leading shard stands for the whole set,
    /// the secondary shards are hidden, and the row's bytes price across every part on disk. A
    /// single-file pack beside it stays its own row.
    #[test]
    fn a_split_pack_is_one_entry_priced_across_every_shard() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-splitpack-{}", std::process::id()));
        let _ = remove_dir_all(&dir);
        let models_dir = dir.join("models");
        create_dir_all(&models_dir).expect("models folder");
        create_dir_all(dir.join("data")).expect("data folder");
        // A two-part pack: 100 bytes in the first part, 50 in the second.
        write(models_dir.join("Pack-Test-Q4_K_XL-00001-of-00002.gguf"), vec![b'a'; 100]).expect("shard 1");
        write(models_dir.join("Pack-Test-Q4_K_XL-00002-of-00002.gguf"), vec![b'b'; 50]).expect("shard 2");
        // A single-file pack beside it.
        write(models_dir.join("Solo-Pack-Q8_0.gguf"), vec![b'c'; 10]).expect("single file");
        let found = scan_models(&dir, &dir.join("data"));
        let pack_rows: Vec<&super::Model> = found.iter().filter(|m| m.name.contains("Pack-Test")).collect();
        assert_eq!(pack_rows.len(), 1, "the secondary shard is hidden: one entry per pack");
        assert!(pack_rows[0].name.contains("00001-of-00002"), "the leading shard stands for the pack");
        assert_eq!(pack_rows[0].bytes, 150, "the row prices across both parts");
        assert_eq!(pack_rows[0].quant, "Q4_K_XL", "the quant tag survives the shard counters");
        assert!(found.iter().any(|m| m.name.contains("Solo-Pack")), "the single-file pack keeps its own row");
        let _ = remove_dir_all(&dir);
    }

    /// The kernel's verbatim prefix is stripped at the source: a plain folder path, a verbatim path
    /// and a UNC verbatim path all normalize to the one plain spelling, and a folder added through
    /// the door is stored - and walked - without the prefix the Windows canonicalize answers with.
    #[test]
    fn the_verbatim_prefix_is_stripped_from_stored_and_walked_paths() {
        assert_eq!(strip_verbatim_prefix(r"\\?\E:\Weights\Models"), r"E:\Weights\Models");
        assert_eq!(strip_verbatim_prefix(r"\\?\UNC\server\share\Models"), r"\\server\share\Models");
        assert_eq!(strip_verbatim_prefix(r"C:\plain"), r"C:\plain");
        let dir = std::env::temp_dir().join(format!("unstrata-v2-verbatim-{}", std::process::id()));
        let _ = remove_dir_all(&dir);
        create_dir_all(dir.join("data")).expect("data folder");
        let shelf = dir.join("added-weights");
        create_dir_all(&shelf).expect("extra folder");
        write(shelf.join("Added-Pack-Q4_K_M.gguf"), vec![b'w'; 20]).expect("weights file");
        let data = dir.join("data");
        model_paths_add(&data, shelf.display().to_string().as_str()).expect("add");
        let stored = stored_model_paths(&data);
        assert_eq!(stored.len(), 1, "one folder, one entry");
        assert!(!stored[0].starts_with(r"\\?\"), "the stored folder is the plain spelling, never the verbatim one");
        assert!(Path::new(stored[0].as_str()).is_dir(), "the plain spelling still names the folder");
        // The scan walks the added folder through the plain spelling.
        let found = scan_models(&dir, &data);
        assert!(found.iter().any(|m| m.name.contains("Added-Pack")), "the added folder GGUF is found");
        // Removing by the plain spelling drops it.
        let removed = model_paths_remove(&data, shelf.display().to_string().as_str()).expect("remove");
        assert_eq!(removed["ok"].as_bool(), Some(true));
        assert!(stored_model_paths(&data).is_empty(), "the folder left the stored list");
        let _ = remove_dir_all(&dir);
    }
}
