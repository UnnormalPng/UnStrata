//! The incremental self-updater for the UnStrata release itself.
//!
//! The engine channels have their own updater (engine/updater.rs: GitHub Releases, staging, rollback).
//! This module syncs the part of the release that lives in the repository: the tracked UI tree under
//! `Release/ui/` and, when a release asset publishes one, `Release/unstrata.exe` itself.
//!
//! The contract, in the order the doors run:
//!   * `check` fetches `update-manifest.json` from the repository and compares it against the bytes on
//!     this disk, file by file, by SHA-256. The answer is a plan: which files would be added, which
//!     updated, which removed - and nothing else. A file that already matches is never touched.
//!   * `apply` walks that plan: every changed file is downloaded to a sibling `.update-tmp`, verified
//!     by size and SHA-256, then renamed over the old one (atomic on the same volume). Removed files
//!     are deleted, and only files the manifest itself names.
//!   * When the plan changes `unstrata.exe`, the new binary lands as `unstrata.exe.new`, and this host
//!     spawns it with `--replace-pid <pid>`: the new image waits for this process to exit, moves the
//!     `.new` file over the old one and starts the canonical instance. The running image is never
//!     overwritten in place.
//!
//! The hard exclusions: `Release/data/`, `Release/models/` and `Release/engine/` are never synced.
//! User data, sessions, the usage ledger and model weights are the person's; a sync that could write
//! them would be a different product. The guard is checked on every path the module handles, both
//! when reading the manifest and when writing a file.
//!
//! Everything pure (the guard, the manifest reader, the diff) is unit-tested offline; the two network
//! calls (`fetch_manifest`, `download_file`) are the only parts that touch the wire.

use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// The repository the manifest and the files are read from. A policy constant the operator moves with
/// an environment variable, never a value someone edited into source for one machine.
pub const UPDATE_REPO_DEFAULT: &str = "UnnormalPng/UnStrata";
/// The branch the manifest is read from, movable the same way.
pub const UPDATE_REF_DEFAULT: &str = "main";
/// The manifest file name inside the repository.
pub const MANIFEST_NAME: &str = "update-manifest.json";
/// The release binary the manifest may name; it needs a published release asset to be downloadable.
pub const SELF_BINARY: &str = "unstrata.exe";

/// The folders a sync may never write, whatever the manifest says.
const PROTECTED_ROOTS: [&str; 3] = ["data", "models", "engine"];
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_MANIFEST_ENTRIES: usize = 10_000;
const MAX_UI_FILE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_SELF_BINARY_BYTES: u64 = 256 * 1024 * 1024;

fn max_bytes_for_path(rel: &str) -> u64 {
    if rel.eq_ignore_ascii_case(SELF_BINARY) { MAX_SELF_BINARY_BYTES } else { MAX_UI_FILE_BYTES }
}

fn repo_slug_ok(repo: &str) -> bool {
    let mut parts = repo.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else { return false };
    let seg_ok = |s: &str| !s.is_empty() && s.len() <= 100 && s != "." && s != ".." && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    seg_ok(owner) && seg_ok(name)
}

fn ref_name_ok(branch: &str) -> bool {
    !branch.is_empty() && branch.len() <= 128 && !branch.starts_with('/') && !branch.ends_with('/') && !branch.contains("..") && !branch.contains("//") && branch.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/'))
}

fn validated_update_base() -> Result<String, String> {
    let raw = if let Ok(base) = std::env::var("UNSTRATA_V2_UPDATE_BASE") {
        let trimmed = base.trim();
        if !trimmed.is_empty() {
            if trimmed.ends_with('/') { trimmed.to_string() } else { format!("{trimmed}/") }
        } else {
            update_base_from_repo_ref()?
        }
    } else {
        update_base_from_repo_ref()?
    };
    Ok(crate::net_guards::SafeUrl::parse_https(&raw)?.as_str().to_string())
}

fn update_base_from_repo_ref() -> Result<String, String> {
    let repo = std::env::var("UNSTRATA_V2_UPDATE_REPO").unwrap_or_else(|_| String::from(UPDATE_REPO_DEFAULT));
    let repo = repo.trim();
    if !repo_slug_ok(repo) {
        return Err(format!("invalid UNSTRATA_V2_UPDATE_REPO value: {repo}"));
    }
    let branch = std::env::var("UNSTRATA_V2_UPDATE_REF").unwrap_or_else(|_| String::from(UPDATE_REF_DEFAULT));
    let branch = branch.trim();
    if !ref_name_ok(branch) {
        return Err(format!("invalid UNSTRATA_V2_UPDATE_REF value: {branch}"));
    }
    Ok(format!("https://raw.githubusercontent.com/{repo}/{branch}/"))
}

/// The base URL files are downloaded from: an explicit environment override first, then the raw
/// content host of the configured repository at the configured ref.
pub fn update_base() -> String {
    if let Ok(base) = std::env::var("UNSTRATA_V2_UPDATE_BASE") {
        let trimmed = base.trim();
        if !trimmed.is_empty() {
            return if trimmed.ends_with('/') { trimmed.to_string() } else { format!("{trimmed}/") };
        }
    }
    let repo = std::env::var("UNSTRATA_V2_UPDATE_REPO").unwrap_or_else(|_| String::from(UPDATE_REPO_DEFAULT));
    let branch = std::env::var("UNSTRATA_V2_UPDATE_REF").unwrap_or_else(|_| String::from(UPDATE_REF_DEFAULT));
    format!("https://raw.githubusercontent.com/{repo}/{branch}/")
}

/// Whether a manifest path may be synced at all: a clean relative path with no traversal, no drive
/// prefix and no protected root. The check runs on every read and every write, so a hostile or
/// careless manifest can never point this module at the person's data, weights or engine.
pub fn sync_allowed(rel: &str) -> bool {
    if rel.is_empty() || rel.len() > 400 {
        return false;
    }
    if rel.bytes().any(|b| b < 0x20 || b == 0x7f) || rel.contains(':') || rel.contains('\\') || rel.starts_with('/') {
        return false;
    }
    let mut first_lower: Option<String> = None;
    for part in rel.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.ends_with('.') || part.ends_with(' ') {
            return false;
        }
        if first_lower.is_none() {
            first_lower = Some(part.to_ascii_lowercase());
        }
    }
    match first_lower {
        Some(first) => !PROTECTED_ROOTS.contains(&first.as_str()),
        None => false,
    }
}

/// One row of the diff plan.
pub struct DiffEntry {
    pub path: String,
    pub action: &'static str,
    pub size: u64,
    pub url: Option<String>,
}

/// The manifest reader: the `files` map and the `removed` list, each path guarded. A manifest that is
/// not an object, or whose files are not an object, is an error - never an empty plan that reads as
/// "nothing to do".
fn read_manifest(body: &Value) -> Result<(Map<String, Value>, Vec<String>), String> {
    let obj = body.as_object().ok_or_else(|| String::from("the manifest is not a JSON object"))?;
    let files = obj.get("files").and_then(Value::as_object).ok_or_else(|| String::from("the manifest carries no files map"))?;
    if files.len() > MAX_MANIFEST_ENTRIES {
        return Err(format!("the manifest lists too many files (limit {MAX_MANIFEST_ENTRIES})"));
    }
    let mut clean: Map<String, Value> = Map::new();
    for (key, value) in files {
        if !sync_allowed(key) {
            return Err(format!("the manifest names a protected or malformed path: {key}"));
        }
        let sha = value.get("sha256").and_then(Value::as_str).unwrap_or("");
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("the manifest carries an invalid sha256 for {key}"));
        }
        if let Some(size) = value.get("size").and_then(Value::as_u64) {
            let cap = max_bytes_for_path(key);
            if size > cap {
                return Err(format!("the manifest size for {key} exceeds the {cap}-byte limit"));
            }
        }
        if let Some(url) = value.get("url").and_then(Value::as_str) {
            crate::net_guards::SafeUrl::parse_https(url)
                .map_err(|e| format!("the manifest URL for {key} was refused: {e}"))?;
        }
        clean.insert(key.clone(), value.clone());
    }
    let mut removed: Vec<String> = Vec::new();
    if let Some(list) = obj.get("removed").and_then(Value::as_array) {
        if list.len() > MAX_MANIFEST_ENTRIES {
            return Err(format!("the manifest lists too many removals (limit {MAX_MANIFEST_ENTRIES})"));
        }
        for item in list {
            if let Some(path) = item.as_str() {
                if sync_allowed(path) {
                    removed.push(path.to_string());
                } else {
                    return Err(format!("the manifest removes a protected or malformed path: {path}"));
                }
            }
        }
    }
    Ok((clean, removed))
}

/// The pure diff: for every manifest file, the local hash the injector answers decides added,
/// updated or untouched; every removed path this disk still holds is a removal. No file is read and
/// no file is written here, which is what makes the whole comparison testable offline.
pub fn diff_plan(
    files: &Map<String, Value>,
    removed: &[String],
    local: impl Fn(&str) -> Option<String>,
) -> Vec<DiffEntry> {
    let mut entries: Vec<DiffEntry> = Vec::new();
    let mut keys: Vec<&String> = files.keys().collect();
    keys.sort();
    for key in keys {
        let want = &files[key];
        let sha = want.get("sha256").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
        let size = want.get("size").and_then(Value::as_u64).unwrap_or(0);
        let url = want.get("url").and_then(Value::as_str).map(str::to_string);
        match local(key) {
            None => entries.push(DiffEntry { path: key.clone(), action: "added", size, url }),
            Some(have) if have != sha => entries.push(DiffEntry { path: key.clone(), action: "updated", size, url }),
            Some(_) => {}
        }
    }
    for path in removed {
        if local(path).is_some() {
            entries.push(DiffEntry { path: path.clone(), action: "removed", size: 0, url: None });
        }
    }
    entries
}

/// The SHA-256 of one file on disk, lower-case hex, or `None` when the file is not there.
fn local_sha(path: &Path) -> Option<String> {
    if crate::path_gate::path_has_reparse_point(path, true) {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let mut stream = crate::engine::moe_plan::Sha256Stream::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        stream.update(&buffer[..read]);
    }
    Some(stream.finish_hex())
}

/// The check body: the plan as the screen reads it, with the counts and the version the manifest
/// declares. The exe row is named when it differs but no release asset publishes it - a plan that
/// cannot be fulfilled is reported, never silently dropped.
pub fn check(release_root: &Path) -> Result<Value, String> {
    let body = fetch_manifest()?;
    let (files, removed) = read_manifest(&body)?;
    let entries = diff_plan(&files, &removed, |rel| local_sha(&release_root.join(rel)));
    let mut by_action: BTreeMap<&str, usize> = BTreeMap::new();
    let mut rows: Vec<Value> = Vec::new();
    let mut exe_needs_asset = false;
    for entry in &entries {
        *by_action.entry(entry.action).or_insert(0) += 1;
        if entry.path == SELF_BINARY && entry.action != "removed" && entry.url.is_none() {
            exe_needs_asset = true;
        }
        rows.push(json!({
            "path": entry.path,
            "action": entry.action,
            "size": entry.size,
            "downloadable": entry.url.is_some() || entry.path != SELF_BINARY,
        }));
    }
    Ok(json!({
        "ok": true,
        "version": body.get("version").and_then(Value::as_str).unwrap_or("unknown"),
        "base": update_base(),
        "files": rows,
        "added": by_action.get("added").copied().unwrap_or(0),
        "updated": by_action.get("updated").copied().unwrap_or(0),
        "removed": by_action.get("removed").copied().unwrap_or(0),
        "exeNeedsPublishedAsset": exe_needs_asset,
    }))
}

// ---------- the apply progress the screen polls ----------

#[derive(Default)]
struct ApplyProgress {
    phase: String,
    path: String,
    done: u64,
    total: u64,
    received: u64,
    declared: u64,
    error: String,
}

static APPLY_PROGRESS: std::sync::Mutex<Option<ApplyProgress>> = std::sync::Mutex::new(None);

fn note(phase: &str, path: &str, done: u64, total: u64, received: u64, declared: u64) {
    if let Ok(mut slot) = APPLY_PROGRESS.lock() {
        *slot = Some(ApplyProgress {
            phase: phase.to_string(),
            path: path.to_string(),
            done,
            total,
            received,
            declared,
            error: String::new(),
        });
    }
}

fn note_apply_error(reason: &str) {
    if let Ok(mut slot) = APPLY_PROGRESS.lock() {
        let (path, done, total) = slot.as_ref().map(|p| (p.path.clone(), p.done, p.total)).unwrap_or_default();
        *slot = Some(ApplyProgress {
            phase: String::from("failed"),
            path,
            done,
            total,
            received: 0,
            declared: 0,
            error: reason.to_string(),
        });
    }
}

/// The progress body the UI polls: the phase, the file in flight, the files done against the plan
/// and the percent of one file to one decimal.
pub fn apply_progress() -> Option<Value> {
    APPLY_PROGRESS.lock().ok().and_then(|slot| slot.as_ref().map(|p| {
        let percent = if p.declared > 0 {
            serde_json::json!(((p.received as f64 / p.declared as f64) * 1000.0).round() / 10.0)
        } else {
            Value::Null
        };
        json!({
            "phase": p.phase,
            "path": p.path,
            "done": p.done,
            "total": p.total,
            "percent": percent,
            "error": String::from(p.error.as_str()),
        })
    }))
}

fn http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(120))
        .redirect(crate::net_guards::SafeUrl::https_redirect_policy(5))
        .user_agent(concat!("UnStrata_V2/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("could not construct HTTP client: {e}"))
}

/// The manifest fetch: one bounded HTTPS GET against the configured base.
fn fetch_manifest() -> Result<Value, String> {
    let base = validated_update_base()?;
    let url = format!("{base}{MANIFEST_NAME}");
    let safe_url = crate::net_guards::SafeUrl::parse_https(&url)?;
    let response = http_client()?
        .get(safe_url.as_str())
        .send()
        .map_err(|e| format!("the manifest could not be fetched: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("the manifest answered HTTP {status} at {}", safe_url.as_str()));
    }
    if let Some(len) = response.content_length() {
        if len > MAX_MANIFEST_BYTES {
            return Err(format!("the manifest exceeds the {MAX_MANIFEST_BYTES}-byte limit"));
        }
    }
    let bytes = crate::net_guards::bounded_io::read_to_vec_capped(response, MAX_MANIFEST_BYTES)
        .map_err(|e| format!("the manifest body was refused: {e}"))?;
    serde_json::from_slice::<Value>(&bytes).map_err(|e| format!("the manifest is not JSON: {e}"))
}

/// One bounded HTTPS download with on-the-fly SHA-256 and a single reused 64 KiB buffer.
fn download_file_hashed(
    url: &str,
    mut file: std::fs::File,
    max_bytes: u64,
    entry_path: &str,
    done: u64,
    total: u64,
) -> Result<(u64, String), String> {
    let safe_url = crate::net_guards::SafeUrl::parse_https(url)?;
    let mut response = http_client()?
        .get(safe_url.as_str())
        .send()
        .map_err(|e| format!("{}: {e}", safe_url.as_str()))?;
    if !response.status().is_success() {
        return Err(format!("{} answered HTTP {}", safe_url.as_str(), response.status()));
    }
    if let Some(len) = response.content_length() {
        if len > max_bytes {
            return Err(format!("{entry_path}: declared size {len} exceeds limit {max_bytes}"));
        }
    }
    let declared = response.content_length().unwrap_or(max_bytes);
    let result = crate::net_guards::bounded_io::copy_capped_and_sha256(
        &mut response,
        &mut file,
        max_bytes,
        |received| note("downloading", entry_path, done, total, received, declared),
    )
    .map_err(|e| format!("{}: {e}", safe_url.as_str()))?;
    file.flush().map_err(|e| format!("{}: the download could not be flushed: {e}", entry_path))?;
    file.sync_all().map_err(|e| format!("{}: the download could not be synced: {e}", entry_path))?;
    Ok(result)
}

/// The apply: walk the plan, download and verify every changed file, delete the removed ones, and
/// hand the binary swap to the replacement image. Runs on a worker thread; the progress door reads
/// the same counters the download writes.
pub fn apply(release_root: &Path) -> Result<Value, String> {
    let body = fetch_manifest()?;
    let (files, removed) = read_manifest(&body)?;
    let entries = diff_plan(&files, &removed, |rel| local_sha(&release_root.join(rel)));
    let total = entries.len() as u64;
    if total == 0 {
        note("done", "", 0, 0, 0, 0);
        return Ok(json!({ "ok": true, "applied": 0, "message": "every tracked file already matches the manifest" }));
    }
    let base = validated_update_base()?;
    let mut done = 0u64;
    let mut applied: Vec<String> = Vec::new();
    let mut handoff = false;
    for entry in &entries {
        let rel = Path::new(entry.path.as_str());
        let dest = release_root.join(rel);
        if let Err(reason) = crate::download::prepare_download_target(release_root, &dest, true) {
            return Err(format!("{}: {reason}", entry.path));
        }
        note("working", &entry.path, done, total, 0, 0);
        match entry.action {
            "removed" => {
                match std::fs::remove_file(&dest) {
                    Ok(()) => applied.push(format!("removed {}", entry.path)),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => return Err(format!("{}: the removal failed: {err}", entry.path)),
                }
            }
            _ => {
                let url = entry.url.clone().unwrap_or_else(|| format!("{base}{}", entry.path));
                let tmp_name = with_update_tmp(&dest)
                    .file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .unwrap_or_else(|| String::from("update"));
                let parent = dest.parent().ok_or_else(|| format!("{}: the destination has no parent", entry.path))?;
                let (tmp, file) = crate::compat::create_unique_temp_file(parent, &tmp_name)
                    .map_err(|err| format!("{}: {err}", dest.display()))?;
                let want = files.get(&entry.path).and_then(|v| v.get("sha256")).and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
                let want_size = files.get(&entry.path).and_then(|v| v.get("size")).and_then(Value::as_u64).unwrap_or(0);
                let cap = if want_size > 0 { want_size } else { max_bytes_for_path(&entry.path) };
                let (actual_size, sha) = match download_file_hashed(&url, file, cap, &entry.path, done, total) {
                    Ok(res) => res,
                    Err(err) => {
                        let _ = std::fs::remove_file(&tmp);
                        return Err(err);
                    }
                };
                if sha != want || (want_size > 0 && actual_size != want_size) {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(format!("{}: the downloaded bytes do not match the manifest digest", entry.path));
                }
                if entry.path == SELF_BINARY {
                    // The running image is never overwritten: the new binary lands as `.new` and the
                    // replacement instance moves it over the old one after this process exits.
                    let new_path = release_root.join(SELF_BINARY).with_extension("exe.new");
                    if let Err(reason) = crate::download::prepare_download_target(release_root, &new_path, true) {
                        let _ = std::fs::remove_file(&tmp);
                        return Err(format!("{}: {reason}", new_path.display()));
                    }
                    let (rename_result, _) = crate::compat::rename_over(&tmp, &new_path);
                    if let Err(err) = rename_result {
                        let _ = std::fs::remove_file(&tmp);
                        return Err(format!("{}: {err}", new_path.display()));
                    }
                    handoff = true;
                    applied.push(format!("staged {SELF_BINARY}.new"));
                } else {
                    let (rename_result, _) = crate::compat::rename_over(&tmp, &dest);
                    if let Err(err) = rename_result {
                        let _ = std::fs::remove_file(&tmp);
                        return Err(format!("{}: {err}", dest.display()));
                    }
                    applied.push(format!("updated {}", entry.path));
                }
            }
        }
        done += 1;
    }
    if handoff {
        note("handoff", SELF_BINARY, done, total, 0, 0);
        spawn_replacement(release_root);
    } else {
        note("done", "", done, total, 0, 0);
    }
    Ok(json!({ "ok": true, "applied": applied.len(), "message": applied.join("; "), "handoff": handoff }))
}

/// The sibling temp name a download lands under before the rename.
fn with_update_tmp(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "update".to_string());
    name.push_str(".update-tmp");
    dest.with_file_name(name)
}

/// Stage 5A: purge stale update temps. A download that was cut mid-flight (crash, power loss, a
/// kill) leaves a sibling `.update-tmp` beside its target. These are pure temps - a successful
/// apply renames them over the target - so a stale one is bytes nothing reads, and the boot sweep
/// removes them instead of letting the release tree carry dead files. The user-data folders
/// (`data`, `models`, `engine`) are never walked: the updater refuses them on every plan path, so
/// no temp can exist there, and this sweep must not enter them either. Returns the log lines -
/// empty when the tree carries no stale temp.
pub fn purge_stale_update_temp(exe_dir: &Path) -> Vec<String> {
    let Some(root) = crate::api::tools::canonical_root(exe_dir) else {
        return vec![String::from("the release root could not be canonicalized; no stale temp was removed")];
    };
    let mut lines: Vec<String> = Vec::new();
    let mut stack: Vec<PathBuf> = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        if crate::api::tools::path_has_reparse_point(&dir, false) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.starts_with(&root) || crate::api::tools::path_has_reparse_point(&path, false) {
                continue;
            }
            if path.is_dir() {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if matches!(name.to_ascii_lowercase().as_str(), "data" | "models" | "engine") {
                    continue;
                }
                stack.push(path);
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.ends_with(".update-tmp") {
                match std::fs::remove_file(&path) {
                    Ok(()) => lines.push(format!("stale update temp cleared: {}", path.display())),
                    Err(_) => {}
                }
            }
        }
    }
    lines
}

/// Self-relaunch needs the normal Windows loader baseline plus proxy configuration, but never the
/// boot token, API keys, update overrides, or any other inherited secret. The PID handoff is argv only.
fn updater_env_from_parent(
    parent: &[(String, String)],
    program: &Path,
) -> Result<Vec<(String, String)>, String> {
    crate::process_runner::updater_environment_from_parent(parent, program)
}

fn updater_child_env(program: &Path) -> Result<Vec<(String, String)>, String> {
    let parent: Vec<(String, String)> = std::env::vars().collect();
    updater_env_from_parent(&parent, program)
}

/// Both updater hops use this one builder so the inherited environment is always cleared first.
fn build_updater_command(
    program: &Path,
    env: Vec<(String, String)>,
    args: Vec<String>,
) -> std::process::Command {
    let mut command = std::process::Command::new(program);
    command.env_clear().envs(env).args(args);
    command
}

/// Pass 9B bucket 3: deliberately outside ProcessRunner; this replacement must outlive the exiting parent.
/// Spawn the staged binary with `--replace-pid`: the new image waits for this process to exit, moves
/// `unstrata.exe.new` over the old one and starts the canonical instance. A failure to spawn is
/// reported through the progress door, never swallowed: the staged `.new` file stays on disk and the
/// next check names the difference again.
fn spawn_replacement(release_root: &Path) {
    let new_path = release_root.join(SELF_BINARY).with_extension("exe.new");
    if crate::path_gate::path_has_reparse_point(&new_path, true) {
        note_apply_error("the staged replacement binary is a reparse point; nothing was spawned");
        return;
    }
    if !new_path.exists() {
        note_apply_error("the staged binary is not on disk; the swap was not prepared");
        return;
    }
    let pid = std::process::id();
    let env = match updater_child_env(&new_path) {
        Ok(env) => env,
        Err(error) => {
            note_apply_error(&format!("the replacement environment could not be filtered: {error}"));
            return;
        }
    };
    let mut command = build_updater_command(&new_path, env, vec![format!("--replace-pid={pid}")]);
    match command.spawn() {
        Ok(_) => {}
        Err(e) => note_apply_error(&format!("the replacement image could not start: {e}")),
    }
}

/// Parse `--replace-pid=<pid>` from this process's command line. The replacement image is started
/// with it; a normal boot carries no such argument and never reaches the handoff.
pub fn replace_pid_arg() -> Option<u32> {
    for arg in std::env::args().skip(1) {
        if let Some(value) = arg.strip_prefix("--replace-pid=") {
            if let Ok(pid) = value.parse::<u32>() {
                return Some(pid);
            }
        }
    }
    None
}

/// Pass 9B bucket 3: the canonical relaunch is detached and must not join a kill-on-close job.
/// The replacement flow: wait for the old image's process to exit, move the staged `unstrata.exe.new`
/// over the canonical `unstrata.exe` and start the canonical instance. On success this function does
/// not return - the canonical image takes over and this copy steps aside. A staged file that vanished
/// or a move that fails returns instead, so this copy boots from the image it is and the next check
/// names the difference again; nothing here overwrites a running image in place.
pub fn await_and_replace(pid: u32, release_root: &Path) {
    // Bounded wait: the old instance exits right after it spawns this one, but a stuck process must
    // never park the replacement forever. Five minutes at 250 ms steps.
    let mut waited = 0;
    while crate::win_ffi::process_still_active(pid) && waited < 1200 {
        std::thread::sleep(std::time::Duration::from_millis(250));
        waited += 1;
    }
    let new_path = release_root.join(SELF_BINARY).with_extension("exe.new");
    let canonical = release_root.join(SELF_BINARY);
    if crate::path_gate::path_has_reparse_point(&new_path, true) || crate::path_gate::path_has_reparse_point(&canonical, true) {
        eprintln!("[unstrata_v2] the replacement or canonical path is a reparse point; nothing was moved");
        return;
    }
    if !new_path.exists() {
        eprintln!("[unstrata_v2] the staged binary is gone; this copy boots from the image it is");
        return;
    }
    if let Err(e) = std::fs::rename(&new_path, &canonical) {
        eprintln!("[unstrata_v2] the staged binary could not be moved over the old one: {e}; this copy boots from the image it is");
        return;
    }
    let env = match updater_child_env(&canonical) {
        Ok(env) => env,
        Err(error) => {
            eprintln!("[unstrata_v2] the canonical environment could not be filtered: {error}; this copy boots from the image it is");
            return;
        }
    };
    let mut command = build_updater_command(&canonical, env, Vec::new());
    match command.spawn() {
        Ok(_) => std::process::exit(0),
        Err(e) => {
            eprintln!("[unstrata_v2] the canonical image could not start: {e}; this copy boots from the image it is");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updater_env_filter_strips_secrets_and_preserves_required_variables() {
        let parent = vec![
            (String::from("UNSTRATA_V2_BOOT_TOKEN"), String::from("synthetic")),
            (String::from("UNSTRATA_V2_V1_API_KEY"), String::from("synthetic")),
            (String::from("OPENAI_API_KEY"), String::from("synthetic")),
            (String::from("GITHUB_TOKEN"), String::from("synthetic")),
            (String::from("MY_CUSTOM_SECRET"), String::from("synthetic")),
            (String::from("PATH"), String::from("C:\\Windows\\System32")),
            (String::from("SystemRoot"), String::from("C:\\Windows")),
            (String::from("TEMP"), String::from("C:\\Temp")),
            (String::from("HTTP_PROXY"), String::from("http://proxy.invalid")),
            (String::from("https_proxy"), String::from("http://proxy.invalid")),
            (String::from("NO_PROXY"), String::from("localhost")),
            (String::from("UNRELATED"), String::from("discard")),
        ];
        let filtered = updater_env_from_parent(&parent, Path::new("C:\\Release\\unstrata.exe"))
            .expect("filtered updater environment");
        let keys: Vec<String> = filtered.iter().map(|(key, _)| key.to_ascii_uppercase()).collect();
        for forbidden in [
            "UNSTRATA_V2_BOOT_TOKEN",
            "UNSTRATA_V2_V1_API_KEY",
            "OPENAI_API_KEY",
            "GITHUB_TOKEN",
            "MY_CUSTOM_SECRET",
            "UNRELATED",
        ] {
            assert!(!keys.iter().any(|key| key == forbidden), "{forbidden} leaked");
        }
        for required in ["PATH", "SYSTEMROOT", "TEMP", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"] {
            assert!(keys.iter().any(|key| key == required), "{required} was stripped");
        }
    }

    #[test]
    fn updater_env_and_command_keep_only_safe_handoff_variables() {
        let parent = vec![
            (String::from("SYSTEMROOT"), String::from("C:\\Windows")),
            (String::from("WINDIR"), String::from("C:\\Windows")),
            (String::from("PATH"), String::from("C:\\Windows\\System32")),
            (String::from("PATHEXT"), String::from(".EXE;.BAT")),
            (String::from("COMSPEC"), String::from("C:\\Windows\\System32\\cmd.exe")),
            (String::from("LOCALAPPDATA"), String::from("C:\\Users\\Test\\AppData\\Local")),
            (String::from("APPDATA"), String::from("C:\\Users\\Test\\AppData\\Roaming")),
            (String::from("USERPROFILE"), String::from("C:\\Users\\Test")),
            (String::from("PROGRAMDATA"), String::from("C:\\ProgramData")),
            (String::from("PROGRAMFILES"), String::from("C:\\Program Files")),
            (String::from("PROGRAMFILES(X86)"), String::from("C:\\Program Files (x86)")),
            (String::from("COMMONPROGRAMFILES"), String::from("C:\\Program Files\\Common Files")),
            (String::from("COMMONPROGRAMFILES(X86)"), String::from("C:\\Program Files (x86)\\Common Files")),
            (String::from("TEMP"), String::from("C:\\Temp")),
            (String::from("TMP"), String::from("C:\\Temp")),
            (String::from("SYSTEMDRIVE"), String::from("C:")),
            (String::from("HOMEDRIVE"), String::from("C:")),
            (String::from("HOMEPATH"), String::from("\\Users\\Test")),
            (String::from("ALLUSERSPROFILE"), String::from("C:\\ProgramData")),
            (String::from("HTTP_PROXY"), String::from("http://proxy.invalid")),
            (String::from("HTTPS_PROXY"), String::from("https://proxy.invalid")),
            (String::from("NO_PROXY"), String::from("localhost")),
            (String::from("ALL_PROXY"), String::from("http://proxy.invalid")),
            (String::from("WEBVIEW2_RUNTIME_DIR"), String::from("C:\\WebView2")),
            (String::from("CUDA_VISIBLE_DEVICES"), String::from("0")),
            (String::from("GGML_CUDA_ENABLE"), String::from("1")),
            (String::from("GGML_VK_ENABLE"), String::from("1")),
            (String::from("VULKAN_SDK"), String::from("C:\\Vulkan")),
            (String::from("VK_ICD_FILENAMES"), String::from("C:\\vk_icd.json")),
            (String::from("CUDA_API_TOKEN"), String::from("synthetic")),
            (String::from("WEBVIEW2_API_KEY"), String::from("synthetic")),
            (String::from("UNSTRATA_V2_BOOT_TOKEN"), String::from("synthetic")),
            (String::from("LLAMA_ARG_API_KEY"), String::from("synthetic")),
            (String::from("OPENAI_API_KEY"), String::from("synthetic")),
            (String::from("UNRELATED"), String::from("discard")),
        ];
        let filtered = updater_env_from_parent(&parent, Path::new("C:\\Release\\unstrata.exe"))
            .expect("valid Windows environment keys");
        let keys: Vec<String> = filtered.iter().map(|(key, _)| key.to_ascii_uppercase()).collect();
        for required in [
            "SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "LOCALAPPDATA", "APPDATA",
            "USERPROFILE", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
            "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)", "TEMP", "TMP", "SYSTEMDRIVE",
            "HOMEDRIVE", "HOMEPATH", "ALLUSERSPROFILE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
            "ALL_PROXY", "WEBVIEW2_RUNTIME_DIR", "CUDA_VISIBLE_DEVICES", "GGML_CUDA_ENABLE",
            "GGML_VK_ENABLE", "VULKAN_SDK", "VK_ICD_FILENAMES",
        ] {
            assert!(keys.iter().any(|key| key == required), "{required} was stripped");
        }
        for forbidden in [
            "CUDA_API_TOKEN", "WEBVIEW2_API_KEY", "UNSTRATA_V2_BOOT_TOKEN",
            "LLAMA_ARG_API_KEY", "OPENAI_API_KEY", "UNRELATED",
        ] {
            assert!(!keys.iter().any(|key| key == forbidden), "{forbidden} leaked");
        }
        let command = build_updater_command(
            Path::new("C:\\Release\\unstrata.exe"),
            filtered,
            vec![String::from("--replace-pid=42")],
        );
        let command_keys: Vec<String> = command
            .get_envs()
            .map(|(key, _)| key.to_string_lossy().into_owned().to_ascii_uppercase())
            .collect();
        for required in ["PATH", "SYSTEMROOT", "HTTP_PROXY", "CUDA_VISIBLE_DEVICES", "WEBVIEW2_RUNTIME_DIR"] {
            assert!(command_keys.iter().any(|key| key == required), "command lost {required}");
        }
        for forbidden in ["CUDA_API_TOKEN", "WEBVIEW2_API_KEY", "UNSTRATA_V2_BOOT_TOKEN", "LLAMA_ARG_API_KEY"] {
            assert!(!command_keys.iter().any(|key| key == forbidden), "command leaked {forbidden}");
        }
        assert_eq!(command.get_args().count(), 1);
        assert_eq!(command.get_args().next().unwrap().to_string_lossy(), "--replace-pid=42");
        // get_envs does not expose env_clear; both spawn sites use this shared builder.
    }

    #[test]
    fn the_guard_refuses_every_path_that_is_not_a_clean_release_file() {
        assert!(sync_allowed("ui/src/native.js"), "a tracked UI file is syncable");
        assert!(sync_allowed("unstrata.exe"), "the binary itself is nameable (the asset rule decides downloadability)");
        assert!(!sync_allowed("data/sessions/x.jsonl"), "sessions are the person's");
        assert!(!sync_allowed("Data/sessions/x.jsonl"), "case variation of data is refused");
        assert!(!sync_allowed("MODELS/w.gguf"), "case variation of models is refused");
        assert!(!sync_allowed("Engine/llama-server.exe"), "case variation of engine is refused");
        assert!(!sync_allowed("ui\\src\\x.js"), "backslash spelling is refused");
        assert!(!sync_allowed("ui/src./x.js"), "trailing dot segment is refused");
        assert!(!sync_allowed("models/w.gguf"), "weights are never synced");
        assert!(!sync_allowed("engine/upstream-cuda/llama-server.exe"), "the engine tree is never synced");
        assert!(!sync_allowed("../escape.js"), "traversal is refused");
        assert!(!sync_allowed("ui/../../data/x"), "traversal inside a clean prefix is refused");
        assert!(!sync_allowed("C:/windows/x.js"), "a drive prefix is refused");
        assert!(!sync_allowed("/etc/x"), "an absolute path is refused");
        assert!(!sync_allowed(""), "an empty path is refused");
        assert!(sync_allowed("ui/src/x.js"), "the forward-slash spelling is allowed");
    }

    #[test]
    fn the_manifest_reader_refuses_a_hostile_or_malformed_document() {
        let bad = serde_json::json!({ "files": { "data/x": { "sha256": "a", "size": 1 } } });
        assert!(read_manifest(&bad).is_err(), "a manifest naming protected data is refused whole");
        let no_files = serde_json::json!({ "version": "1" });
        assert!(read_manifest(&no_files).is_err(), "a manifest with no files map is an error, not an empty plan");
        let not_obj = serde_json::json!([]);
        assert!(read_manifest(&not_obj).is_err(), "a manifest that is not an object is an error");
        let bad_sha = serde_json::json!({ "files": { "ui/a.js": { "sha256": "ab", "size": 2 } } });
        assert!(read_manifest(&bad_sha).is_err(), "short sha256 is refused");
        let bad_url = serde_json::json!({ "files": { "ui/a.js": { "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "size": 2, "url": "http://example.com/a.js" } } });
        assert!(read_manifest(&bad_url).is_err(), "non-HTTPS entry URL is refused");
        let bad_size = serde_json::json!({ "files": { "ui/a.js": { "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "size": 99_999_999_u64 } } });
        assert!(read_manifest(&bad_size).is_err(), "oversized UI entry is refused");
        let good = serde_json::json!({ "version": "1", "files": { "ui/a.js": { "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "size": 2 } }, "removed": ["ui/gone.js"] });
        let (files, removed) = read_manifest(&good).expect("the good manifest reads");
        assert_eq!(files.len(), 1);
        assert_eq!(removed, vec!["ui/gone.js".to_string()]);
    }

    #[test]
    fn the_diff_is_pure_and_decides_added_updated_and_removed_from_the_hashes_alone() {
        let mut files = Map::new();
        files.insert(String::from("ui/keep.js"), serde_json::json!({ "sha256": "aa", "size": 1 }));
        files.insert(String::from("ui/change.js"), serde_json::json!({ "sha256": "bb", "size": 2 }));
        files.insert(String::from("ui/new.js"), serde_json::json!({ "sha256": "cc", "size": 3 }));
        let removed = vec![String::from("ui/gone.js")];
        // The injector answers: keep.js matches, change.js differs, new.js is absent, gone.js exists.
        let local = |rel: &str| -> Option<String> {
            match rel {
                "ui/keep.js" => Some(String::from("aa")),
                "ui/change.js" => Some(String::from("xx")),
                "ui/gone.js" => Some(String::from("gg")),
                _ => None,
            }
        };
        let plan = diff_plan(&files, &removed, local);
        let actions: Vec<(&str, &str)> = plan.iter().map(|e| (e.path.as_str(), e.action)).collect();
        assert_eq!(actions, vec![
            ("ui/change.js", "updated"),
            ("ui/new.js", "added"),
            ("ui/gone.js", "removed"),
        ], "the manifest rows come sorted by path and the removals follow: {actions:?}");
        // A disk that matches every hash and holds nothing removed produces an empty plan.
        let clean = diff_plan(&files, &[], |rel| files.get(rel).and_then(|v| v.get("sha256")).and_then(Value::as_str).map(str::to_string));
        assert!(clean.is_empty(), "a matching disk is never touched");
    }

    #[test]
    fn the_temp_name_is_a_sibling_and_the_base_honours_the_environment() {
        let dest = Path::new("C:/rel/ui/src/x.js");
        let tmp = with_update_tmp(dest);
        assert_eq!(tmp.file_name().unwrap().to_string_lossy(), "x.js.update-tmp");
        assert_eq!(tmp.parent().unwrap(), Path::new("C:/rel/ui/src"), "the temp sits beside the target, so the rename stays on one volume");
        // The default base is the raw content host of the default repository at the default ref.
        std::env::remove_var("UNSTRATA_V2_UPDATE_BASE");
        std::env::remove_var("UNSTRATA_V2_UPDATE_REPO");
        std::env::remove_var("UNSTRATA_V2_UPDATE_REF");
        assert_eq!(update_base(), "https://raw.githubusercontent.com/UnnormalPng/UnStrata/main/");
    }

    /// Stage 5A: the boot sweep removes stale update temps from the release tree but never enters
    /// the user-data folders: a temp beside a plan target is dead bytes, and data, models and
    /// engine are refused on every plan path, so the sweep must not delete in them either.
    #[test]
    fn the_boot_sweep_clears_stale_update_temps_and_never_enters_user_data() {
        let dir = std::env::temp_dir().join(["unstrata-v2-tempsweep-".to_string(), std::process::id().to_string()].join(""));
        let _ = std::fs::remove_dir_all(&dir);
        let ui = dir.join("ui").join("src");
        let data = dir.join("data");
        let engine = dir.join("engine");
        std::fs::create_dir_all(&ui).expect("ui");
        std::fs::create_dir_all(&data).expect("data");
        std::fs::create_dir_all(&engine).expect("engine");
        std::fs::write(ui.join("x.js.update-tmp"), "stale").expect("stale temp");
        std::fs::write(data.join("y.json.update-tmp"), "stale").expect("data temp");
        std::fs::write(engine.join("z.exe.update-tmp"), "stale").expect("engine temp");
        let lines = purge_stale_update_temp(&dir);
        assert_eq!(lines.len(), 1, "only the release-tree temp is cleared: {}", lines.join(" | "));
        assert!(!ui.join("x.js.update-tmp").exists(), "the stale temp is gone");
        assert!(data.join("y.json.update-tmp").exists(), "the data folder was never entered");
        assert!(engine.join("z.exe.update-tmp").exists(), "the engine folder was never entered");
        assert!(purge_stale_update_temp(&dir).is_empty(), "the sweep is idempotent");
        let _ = std::fs::remove_dir_all(&dir);
    }
}