//! Storage for the compat layer: sessions, memories, skills, workspaces, providers, projects and
//! exports. Reads report what is on disk; writes go through `atomic_write_file` and stay inside the
//! data folder. `log_tail`, `set_skill` and `create_skill` are shared with the routes through
//! `pub(super)`; the atomic writer is re-exported by `compat/mod.rs` for the rest of the crate.

use super::{ok, refused, scan_models, Reply};
use crate::AppState;
use serde_json::Value;
use std::path::{Path, PathBuf};
// The seeker's session index lives in AppState, so its entry type is named here once.
use crate::search_engine;
pub fn skill_state(data_dir: &Path) -> serde_json::Map<String, Value> {
    let path = data_dir.join("skills.json");
    match std::fs::read_to_string(&path).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) {
        Some(v) => v.as_object().cloned().unwrap_or_default(),
        None => serde_json::Map::new(),
    }
}

pub(super) fn set_skill(data_dir: &Path, name: &str, enabled: bool) {
    let mut map = skill_state(data_dir);
    map.insert(String::from(name), serde_json::json!(enabled));
    let _ = atomic_write_file(&data_dir.join("skills.json"), &Value::Object(map).to_string());
}

/// The skills this host actually has: folders with a SKILL.md, beside the app and in the live
/// skills folder. Nothing is invented, and a toggle is stored so it survives a restart.
/// The bundle reads `skills` as a list of Skill objects and calls `.filter` on it straight away,
/// so every field it touches is present: id, name, description, body, triggers, enabled,
/// source, onlyIn, sizeKb, useCount, lastUsedAt.
/// The skill folders this host actually has, as (name, path to SKILL.md) pairs: the release folder
/// plus, when the operator opts in, the live skills directory. Nothing is invented; the caller decides
/// what to do with each pair. Shared by `skills` and by the prompt layer so both read the same set of
/// folders.
pub fn skill_folders(state: &AppState) -> Vec<(String, PathBuf)> {
    let mut found: Vec<(String, PathBuf)> = Vec::new();
    // The writable data folder comes first: a skill the person wrote or edited shadows a built-in of
    // the same name, so the user copy wins on read and the release folder stays untouched. The
    // release folder next, then the operator's own opt-in folder. A read-only install keeps every
    // user skill alive in the data folder.
    let mut roots: Vec<PathBuf> = vec![state.data_dir.join("skills"), state.exe_dir.join("skills")];
    if let Some(named) = std::env::var_os("UNSTRATA_V2_SKILLS_DIR") {
        roots.push(PathBuf::from(named));
    }
    let mut seen: Vec<String> = Vec::new();
    for root in roots {
        let entries = match std::fs::read_dir(&root) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if dir.is_dir() && dir.join("SKILL.md").is_file() {
                if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
                    if !seen.iter().any(|held| held == name) {
                        seen.push(String::from(name));
                        found.push((String::from(name), dir.join("SKILL.md")));
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// The names of every skill folder this host actually has. The prompt layer uses only the names;
/// `skills` uses the full pairs.
pub fn skill_names(state: &AppState) -> Vec<String> {
    skill_folders(state).into_iter().map(|(name, _)| name).collect()
}

pub fn skills(state: &AppState) -> Value {
    let found = skill_folders(state);
    let stored = skill_state(&state.data_dir);
    let out: Vec<Value> = found
        .iter()
        .map(|(name, file)| {
            let body = std::fs::read_to_string(file).unwrap_or_default();
            let size_kb = (body.len() as f64 / 1024.0).round() as u64;
            // The description is the first prose line after the heading - read from the file,
            // never made up. The owner marker and a triggers line are metadata, not prose: a skill
            // this host wrote must never show "owner: user" as its description.
            let description = body
                .lines()
                .find(|line| !line.trim().is_empty() && !line.trim().starts_with('#') && !line.trim().starts_with("triggers:") && !line.trim().starts_with("owner:"))
                .map(|line| line.trim().to_string())
                .unwrap_or_default();
            let triggers = body
                .lines()
                .find(|line| line.trim().starts_with("triggers:"))
                .map(|line| {
                    line.split(':').nth(1).unwrap_or("").split(',').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect::<Vec<String>>()
                })
                .unwrap_or_default();
            serde_json::json!({
                "id": String::from(name.as_str()),
                "name": String::from(name.as_str()),
                "description": description,
                "body": body,
                "triggers": triggers,
                "enabled": stored.get(name.as_str()).and_then(|v| v.as_bool()).unwrap_or(true),
                "source": "local",
                "onlyIn": null,
                "sizeKb": size_kb,
                "useCount": 0,
                "lastUsedAt": null
            })
        })
        .collect();
    Value::Array(out)
}

/// `POST /api/skills` writes a real skill folder next to the app. Nothing is faked: the file
/// lands on disk and the next read of /api/skills shows it.
pub(super) fn create_skill(body: Value, state: &AppState) -> Reply {
    let name = match body["name"].as_str().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(n) => String::from(n),
        None => return refused("A skill needs a name."),
    };
    // The stem law every other skills door follows, applied BEFORE anything touches the disk: a
    // traversal, a separator or an absolute name is refused with a 400, never mangled into a
    // dash-named folder. The old sanitize mapped "../evil" onto "---evil" and wrote it; the honest
    // answer names the rule instead.
    if !super::skill_stem_ok(&name) {
        return refused("A skill is addressed by the stem of its own folder: separators, dots and colons are refused.");
    }
    // The writable data folder holds every skill this host creates: a read-only install keeps the
    // write alive, and the `owner: user` marker is what makes the folder removable later.
    let dir = state.data_dir.join("skills").join(name.as_str());
    if let Err(err) = std::fs::create_dir_all(&dir) {
        return refused(&format!("The skill folder could not be created: {err}"));
    }
    let description = body["description"].as_str().unwrap_or("").trim();
    let text = body["body"].as_str().unwrap_or("");
    let triggers: Vec<String> = body["triggers"].as_array().cloned().unwrap_or_default().into_iter().filter_map(|v| v.as_str().map(String::from)).collect();
    let file = dir.join("SKILL.md");
    let content = format!("# {name}\nowner: user\n{description}\ntriggers: {}\n\n{text}\n", triggers.join(", "));
    // An imported (third-party) skill must never self-approve tools or point the agent at files
    // under scripts/: the guard names each offending shape, and the import is refused unless the
    // request carries an explicit confirmation for it. A skill the host did not ship therefore
    // never auto-approves allowed-tools or auto-executes scripts/.
    let confirm = body["confirm"].as_bool().unwrap_or(false);
    let reasons = crate::desktop::guard::skill_import_guard(&content);
    if !reasons.is_empty() && !confirm {
        return refused(&format!(
            "Imported skills never auto-approve tools or auto-execute scripts/: {}",
            reasons.join("; ")
        ));
    }
    if let Err(err) = atomic_write_file(&file, &content) {
        return refused(&format!("The skill file could not be written: {err}"));
    }
    crate::api::tools::note_write(state, &file);
    ok(skills(state))
}

/// Shared parser for description and triggers in SKILL.md (matches `skills()`).
pub fn skill_meta_from_body(body: &str) -> (String, Vec<String>) {
    let description = body
        .lines()
        .find(|line| {
            let t = line.trim();
            !t.is_empty()
                && !t.starts_with('#')
                && !t.starts_with("triggers:")
                && !t.starts_with("owner:")
        })
        .map(|line| line.trim().to_string())
        .unwrap_or_default();
    let triggers = body
        .lines()
        .find(|line| line.trim().starts_with("triggers:"))
        .map(|line| {
            line.split(':')
                .nth(1)
                .unwrap_or("")
                .split(',')
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect::<Vec<String>>()
        })
        .unwrap_or_default();
    (description, triggers)
}

/// Strict skill installation for `skill_creator` and CLI.
/// Refused in Plan mode, capped at SKILL_MAX_BYTES (32 KiB), and never accepts a guard-bypass flag.
pub fn install_skill_checked(
    state: &AppState,
    name: &str,
    description: &str,
    triggers: &[String],
    body: &str,
) -> Result<PathBuf, String> {
    if crate::api::tools::plan_mode_active(state) {
        return Err(String::from("plan mode is read-only: skill installation refused"));
    }
    let name = name.trim();
    if !super::skill_stem_ok(name) || !crate::api::tools::skill_name_is_safe(name) {
        return Err(String::from("invalid skill name: use ASCII [a-zA-Z0-9_-], max 64 chars"));
    }
    let desc = description.replace(['\r', '\n'], " ");
    let clean_triggers: Vec<String> = triggers
        .iter()
        .map(|t| t.replace([':', ',', '\r', '\n'], " ").trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    let content = format!(
        "# {name}\nowner: user\n{}\ntriggers: {}\n\n{}\n",
        desc.trim(),
        clean_triggers.join(", "),
        body.trim()
    );
    if content.len() as u64 > crate::api::tools::SKILL_MAX_BYTES {
        return Err(format!(
            "skill exceeds {} bytes cap ({} bytes)",
            crate::api::tools::SKILL_MAX_BYTES,
            content.len()
        ));
    }
    let reasons = crate::desktop::guard::skill_import_guard(&content);
    if !reasons.is_empty() {
        return Err(format!("skill_import_guard rejected skill: {}", reasons.join("; ")));
    }
    let dir = state.data_dir.join("skills").join(name);
    std::fs::create_dir_all(&dir)
        .map_err(|err| format!("skill folder could not be created: {err}"))?;
    let file = dir.join("SKILL.md");
    atomic_write_file(&file, &content)?;
    crate::api::tools::note_write(state, &file);
    Ok(file)
}

/// `DELETE /api/skills/{name}` removes one folder the person wrote (UI Overhaul 2). A folder carrying
/// this layer's `owner: user` marker is the person's own and is removed whole; a folder the release
/// shipped is protected and answers the refusal instead, because a door that takes away a shipped
/// skill would be worse than no door at all. The stem is checked before any path is touched, and the
/// stored toggle for a removed folder is dropped with it.
pub(super) fn delete_skill(state: &AppState, name: &str) -> Reply {
    if !super::skill_stem_ok(name) {
        return refused("A skill is addressed by the stem of its own folder: separators, dots and colons are refused.");
    }
    let found = skill_folders(state);
    let Some((_, file)) = found.into_iter().find(|(held, _)| held == name) else {
        return refused("No skill folder carries that name.");
    };
    let body = std::fs::read_to_string(&file).unwrap_or_default();
    if !body.contains("owner: user") {
        return refused("Built-in release skills are protected: remove them on disk yourself, beside the release.");
    }
    let dir = match file.parent() {
        Some(parent) => parent.to_path_buf(),
        None => return refused("The skill folder could not be located."),
    };
    if let Err(err) = std::fs::remove_dir_all(&dir) {
        return refused(&format!("The skill folder could not be removed: {err}"));
    }
    let mut map = skill_state(&state.data_dir);
    map.remove(name);
    let _ = atomic_write_file(&state.data_dir.join("skills.json"), &Value::Object(map).to_string());
    ok(skills(state))
}

/// The workspace is this release's own folder (`<release>\data\workspace`). `UNSTRATA_V2_WORKSPACE_DIR`
/// only redirects it for tests; the official Legacy's `Documents\Legacy\Workspace` is never used.
pub fn workspaces(state: &AppState) -> Value {
    let own = state.data_dir.join("workspace");
    let path = std::env::var_os("UNSTRATA_V2_WORKSPACE_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| own.clone());
    let _ = std::fs::create_dir_all(&path);
    serde_json::json!({
        "workspaces": [{
            "id": "unstrata-v2",
            "name": "UnStrata_V2 Workspace",
            "path": path.display().to_string(),
            "sessions": []
        }],
        "sessions": []
    })
}

pub fn setup() -> Value {
    serde_json::json!({
        "complete": true,
        "dismissed": true,
        "flowVersion": 2,
        "choices": {},
        "steps": [],
        "app": { "version": "2.0.0" },
        "py": { "version": "3.12" }
    })
}

pub fn providers() -> Value {
    // The bundle's provider panel reads `providers.connections.find(...)` and
    // `providers.catalog.find(...)`. A payload that carries neither key throws inside the panel and
    // the whole screen falls into the app's error boundary, so both lists are always present.
    serde_json::json!({
        "providers": [],
        "connections": [],
        "discovered": [],
        "catalog": [],
        "active": null,
        "remoteModel": null
    })
}

pub fn image_models(state: &AppState) -> Value {
    let models: Vec<Value> = scan_models(&state.exe_dir, &state.data_dir)
        .iter()
        .filter(|m| m.projector)
        .map(|m| serde_json::json!({ "id": String::from(m.id.as_str()), "name": String::from(m.name.as_str()), "path": String::from(m.path.as_str()), "state": "installed" }))
        .collect();
    // The Models screen reads `imageModels.variants.find(...)` and `imageModels.generationAvailable`
    // unconditionally; a payload without `variants` throws there. The variants list is the same
    // projectors the screen already lists, in the shape the bundle expects.
    let variants: Vec<Value> = models
        .iter()
        .map(|m| serde_json::json!({
            "id": m["id"].clone(),
            "name": m["name"].clone(),
            "path": m["path"].clone(),
            "state": "installed",
            "images": true
        }))
        .collect();
    serde_json::json!({
        "mode": "real",
        "selected": null,
        "models": models,
        "variants": variants,
        "generationAvailable": false,
        "apply": { "ready": false }
    })
}

/// `GET /api/projects` and `GET /api/chat/folder`: the real `data/projects.json`, not a constant.
/// The file is written by `touch_project` - one row per session - so the folder view follows the
/// transcripts on disk. A missing or unreadable file answers with the empty structure, which is the
/// honest state ("nothing filed"), not an error the screen has to catch. Rows that declare a folder
/// go to `folders`; everything else is `unfiled`.
pub fn projects(data_dir: &Path) -> Value {
    let (rows, declared) = read_projects_doc(data_dir);
    let mut folders: Vec<Value> = Vec::new();
    let mut unfiled: Vec<Value> = Vec::new();
    for row in rows {
        if row["folder"].as_str().is_some() {
            folders.push(row);
        } else {
            unfiled.push(row);
        }
    }
    // A folder the UI declared but has not filed a chat into yet is still a real folder: it is on
    // disk, and the rail must show it rather than wait for the first chat to arrive.
    let mut names: Vec<String> = declared.iter().filter_map(|f| f.as_str()).map(String::from).collect();
    for row in &folders {
        if let Some(name) = row["folder"].as_str() {
            if !names.iter().any(|n| n == name) {
                names.push(name.to_string());
            }
        }
    }
    serde_json::json!({ "folders": folders, "unfiled": unfiled, "projects": unfiled, "declared": names })
}

/// The index document on disk: the chat rows plus the folder names this release declared.
/// A missing or unreadable file is the honest empty state, not an error the screen must catch.
fn read_projects_doc(data_dir: &Path) -> (Vec<Value>, Vec<Value>) {
    let parsed = std::fs::read_to_string(data_dir.join("projects.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let rows = parsed
        .as_ref()
        .and_then(|value| value["projects"].as_array().cloned())
        .unwrap_or_default();
    let folders = parsed
        .as_ref()
        .and_then(|value| value["folders"].as_array().cloned())
        .unwrap_or_default();
    (rows, folders)
}

/// The one way a file under `data` is written (spec v5.1, Block 1.2). The content goes into a
/// uniquely created temp file in the same folder, is flushed to the disk with `sync_all()`, and is
/// then renamed over the target with the lock-retry policy of `session_keep::rename_over`. The temp
/// file is removed when any step fails, so a refused write leaves no residue.
pub fn atomic_write_bytes(path: &Path, content: &[u8]) -> Result<(), String> {
    super::session_keep::write_atomic(path, content)
}

pub fn atomic_write_file(path: &Path, content: &str) -> Result<(), String> {
    atomic_write_bytes(path, content.as_bytes())
}

/// Stage 6 post-audit dig: the crash-remnant sweep. `atomic_write_file` lands its bytes in a sibling
/// `{name}.tmp.{pid}.{timestamp}.{seq}` and renames them over the target; a process ended between those two steps
/// leaves the temp behind as dead bytes nothing reads - the release carried one such remnant
/// (`turn_versions.json.tmp.<pid>.<seq>`) until this sweep existed. The boot walk removes files whose
/// name carries the writer's own stamp, two folders deep - the data root, the folders the writers sit
/// in, and `sessions\` where the session writer drops its temps beside the chat files - and never
/// touches anything else: a file without the `.tmp.<digits>.<digits>` stamp is somebody's data,
/// however odd its name looks. Returns the log lines - empty on a clean folder.
pub fn purge_stale_write_temps(data_dir: &Path) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut stack: Vec<(PathBuf, u8)> = vec![(data_dir.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(meta) = std::fs::symlink_metadata(&dir) else { continue };
        if !meta.is_dir() || super::path_is_reparse(&dir, &meta) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
            if super::path_is_reparse(&path, &meta) {
                continue;
            }
            if meta.is_dir() {
                if depth < 2 {
                    stack.push((path, depth + 1));
                }
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let Some((base, tail)) = name.rsplit_once(".tmp.") else { continue };
            let stamped = !base.is_empty()
                && !tail.is_empty()
                && tail
                    .split('.')
                    .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()));
            if !stamped {
                continue;
            }
            match std::fs::remove_file(&path) {
                Ok(()) => lines.push(format!("stale write temp cleared: {}", path.display())),
                Err(_) => {}
            }
        }
    }
    lines
}

/// The one writer of `projects.json`. The document goes through `atomic_write_file`, so a crash in
/// the middle of a write never leaves a half-written index behind.
fn write_projects_doc(data_dir: &Path, rows: Vec<Value>, folders: Vec<Value>) -> Result<(), String> {
    // First-run guard: on a clean system the data folders do not exist yet. The folders the session
    // files and the engine sidecar write into are created before the index is written, so the first
    // write of any kind cannot land in a folder nobody made. An existing folder is not an error; a
    // folder that cannot be created is reported with the folder it tried to create.
    std::fs::create_dir_all(data_dir.join("sessions"))
        .map_err(|err| format!("the sessions folder could not be created: {err}"))?;
    std::fs::create_dir_all(data_dir.join("sidecar"))
        .map_err(|err| format!("the sidecar folder could not be created: {err}"))?;
    let payload = serde_json::json!({ "projects": rows, "folders": folders });
    atomic_write_file(&data_dir.join("projects.json"), &payload.to_string())
}

/// `POST /api/projects` - a real write to `data/projects.json`.
/// `{"folder": "Name"}` declares a folder; `{"id": "...", "folder": "Name"}` files a chat into it;
/// `{"id": "...", "folder": null}` puts a chat back to unfiled. A folder name is one plain name:
/// no path separators, no control characters, at most 64 characters - a name that could escape the
/// index is refused, never written.
pub fn projects_write(data_dir: &Path, body: Value) -> Reply {
    let folder_raw = body.get("folder");
    let folder = folder_raw
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let unfile = folder_raw.is_some() && folder_raw.and_then(|v| v.as_str()).is_none();
    let id = body["id"].as_str().filter(|s| !s.is_empty()).map(String::from);
    if folder.is_none() && id.is_none() {
        return refused("nothing to write: the body needs a folder name, or an id with a folder");
    }
    if let Some(name) = &folder {
        if name.len() > 64 || name.contains('/') || name.contains('\\') || name.chars().any(|c| c < ' ') {
            return refused("a folder name must be a plain name: no path separators, no control characters, at most 64 characters");
        }
    }
    let (mut rows, mut folders) = read_projects_doc(data_dir);
    if let Some(name) = &folder {
        if !folders.iter().any(|f| f.as_str() == Some(name.as_str())) {
            folders.push(Value::String(name.clone()));
        }
    }
    if let Some(sid) = &id {
        match rows.iter().position(|r| r["id"].as_str() == Some(sid.as_str())) {
            Some(at) => {
                if let Some(row) = rows[at].as_object_mut() {
                    match &folder {
                        Some(name) => { row.insert(String::from("folder"), Value::String(name.clone())); }
                        None if unfile => { row.remove("folder"); }
                        None => {}
                    }
                }
            }
            // A chat that has no row yet still keeps its binding: the row is created here, and
            // `touch_project` carries the folder over when the session is first written.
            None => {
                let mut row = serde_json::json!({ "id": sid, "title": "Untitled chat", "updatedAt": now_iso() });
                if let Some(name) = &folder {
                    row["folder"] = Value::String(name.clone());
                }
                rows.push(row);
            }
        }
    }
    let names: Vec<String> = folders.iter().filter_map(|f| f.as_str()).map(String::from).collect();
    match write_projects_doc(data_dir, rows.clone(), folders) {
        Ok(()) => ok(serde_json::json!({
            "ok": true,
            "written": true,
            "folder": folder,
            "id": id,
            "declared": names,
            "projects": rows
        })),
        Err(err) => refused(&format!("projects.json could not be written: {err}")),
    }
}

/// ---------- sessions on disk ----------
/// A session is a JSONL file: one header line, then one line per message. Nothing is written
/// until a real message exists, so "New chat" never leaves an empty file behind.
pub(crate) fn sessions_dir(state: &AppState) -> PathBuf {
    state.data_dir.join("sessions")
}

/// The clock this layer writes into a transcript and into the project index: ISO-8601 UTC with
/// milliseconds, e.g. `2026-11-24T09:31:51.123Z`.
///
/// Fix 7 (2026-11-24): the function was named `now_iso` and answered a bare epoch-millisecond count
/// (`"1764000000000"`). Every `createdAt`, `updatedAt` and `editedAt` on disk was therefore a number in
/// a field the interface parses with `Date.parse`, which answers NaN for it - so the rail's relative
/// clock read zero and a transcript's own timestamps were readable by nothing but this process. The
/// name now says what the value is. The calendar walk is std-only: no chrono, no new crate.
pub(super) fn now_iso() -> String {
    iso_utc_from_ms(now_ms())
}

/// Milliseconds since the Unix epoch. Ids and file names are stamped with this, never with the ISO
/// clock: an ISO stamp carries `:` and `.`, which are not safe in a Windows file name.
pub(super) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// The civil-date walk of a Unix millisecond count: Howard Hinnant's `civil_from_days`, run in the
/// direction this layer needs. Verified against the epoch, a leap day and the 400-year era edge.
pub(super) fn iso_utc_from_ms(ms: u64) -> String {
    let secs = (ms / 1000) as i64;
    let millis = ms % 1000;
    let days = secs.div_euclid(86_400);
    let second_of_day = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // day of era, 0..146096
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // year of era
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // day of year, 0-based
    let mp = (5 * doy + 2) / 153; // month counted from March
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    let h = second_of_day / 3600;
    let mi = (second_of_day % 3600) / 60;
    let s = second_of_day % 60;
    format!("{year:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{millis:03}Z")
}

pub(crate) fn session_path(state: &AppState, id: &str) -> Option<PathBuf> {
    // Never rename a hostile id to a different chat. The caller validates this Option and answers
    // HTTP 400; valid app ids remain byte-for-byte stems such as chat-123, abc_123 and import-123.
    let safe = safe_id(id)?;
    Some(sessions_dir(state).join(format!("{safe}.jsonl")))
}

/// ---------- session metadata (Step 6) ----------
/// The metadata a session header carries beside the title and the clock. Step 6 adds five fields
/// for the History screen and the rail: `category` files a chat into one of this person's own
/// folders, `pinned` holds a chat at the top of the rail, `custom_title` is the name the person
/// typed (a rename through the header menu), `model` names the weight that answered, and
/// `token_count` totals the turn's billed output tokens.
///
/// Backward compatibility is the whole point of the type: every field is `#[serde(default)]`, so a
/// header written before this step - `type`, `id`, `title`, `createdAt`, `updatedAt` - parses as-is
/// and answers with the zero values. Fields this view does not know are left untouched in the
/// header itself, so no existing `.jsonl` needs a migration and nothing on disk is rewritten until
/// a write genuinely changes one of these values or the transcript itself.
#[derive(serde::Deserialize, serde::Serialize, Clone, Debug, Default)]
pub struct SessionMeta {
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub custom_title: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub token_count: u64,
}

/// The typed view of one header. Missing metadata fields keep their serde defaults, but a
/// non-object header or a present field with the wrong type is an explicit parse error. In
/// particular, corrupt metadata must never become default metadata and then be written back.
fn read_meta(header: &Value) -> Result<SessionMeta, String> {
    if !header.is_object() {
        return Err(String::from("the session header is not a JSON object"));
    }
    serde_json::from_value::<SessionMeta>(header.clone())
        .map_err(|err| format!("the session header metadata is invalid: {err}"))
}

/// Writes the five fields back into a header map: values present are written, values cleared are
/// removed so an old row does not linger under a new state. Only these five keys are touched -
/// every other field of the header passes through untouched.
fn apply_meta(header: &mut serde_json::Map<String, Value>, meta: &SessionMeta) {
    match &meta.category {
        Some(name) => {
            header.insert(String::from("category"), Value::String(name.clone()));
        }
        None => {
            header.remove("category");
        }
    }
    if meta.pinned {
        header.insert(String::from("pinned"), serde_json::json!(true));
    } else {
        header.remove("pinned");
    }
    match &meta.custom_title {
        Some(name) => {
            header.insert(String::from("custom_title"), Value::String(name.clone()));
        }
        None => {
            header.remove("custom_title");
        }
    }
    match &meta.model {
        Some(name) => {
            header.insert(String::from("model"), Value::String(name.clone()));
        }
        None => {
            header.remove("model");
        }
    }
    if meta.token_count > 0 {
        header.insert(String::from("token_count"), serde_json::json!(meta.token_count));
    } else {
        header.remove("token_count");
    }
}

/// The billed output tokens of one message row, read under the spellings the writers actually use
/// (`tokensOut` from the closing frame, `tokens` from the older rows). First key wins, so a row
/// that carries both is not counted twice. A row that carries neither contributes nothing.
fn row_tokens(row: &Value) -> u64 {
    ["tokensOut", "tokens", "outputTokens"]
        .iter()
        .find_map(|key| row.get(*key).and_then(|v| v.as_u64()))
        .unwrap_or(0)
}

/// A category is one plain name, the same law the projects folder follows: no path separators, no
/// control characters, at most 64 characters. A name that could escape the index is refused.
fn clean_category(raw: Option<&Value>) -> Result<Option<String>, String> {
    let Some(value) = raw else { return Ok(None) };
    if value.is_null() {
        return Ok(Some(String::new()));
    }
    let Some(text) = value.as_str() else {
        return Err(String::from("\"category\" was not a name or null"));
    };
    let name = text.trim().to_string();
    if name.is_empty() {
        return Ok(Some(String::new()));
    }
    if name.len() > 64 || name.contains('/') || name.contains('\\') || name.chars().any(|c| c < ' ') {
        return Err(String::from("a category must be a plain name: no path separators, no control characters, at most 64 characters"));
    }
    Ok(Some(name))
}

/// A title or model name from a request: trimmed, bounded, null clears it. An empty string clears.
fn clean_text_field(value: &Value, max: usize, label: &str) -> Result<Option<String>, String> {
    if value.is_null() {
        return Ok(Some(String::new()));
    }
    let Some(text) = value.as_str() else {
        return Err(format!("\"{label}\" was not text or null"));
    };
    let name = text.trim().to_string();
    if name.len() > max {
        return Err(format!("\"{label}\" was longer than {max} characters"));
    }
    Ok(Some(name))
}

/// Overlay body-provided meta over stored meta. The body may use either spelling of a camelCase
/// key (`customTitle` or `custom_title`); a key that is absent keeps the stored value, a key that
/// is present - including null - replaces it.
fn overlay_meta(stored: &SessionMeta, body: &Value) -> Result<SessionMeta, String> {
    let mut out = stored.clone();
    if let Some(name) = clean_category(body.get("category"))? {
        out.category = if name.is_empty() { None } else { Some(name) };
    }
    for key in ["pinned"] {
        if let Some(value) = body.get(key) {
            let Some(flag) = value.as_bool() else {
                return Err(format!("\"{key}\" was not true or false"));
            };
            out.pinned = flag;
        }
    }
    if let Some(value) = body.get("custom_title").or_else(|| body.get("customTitle")) {
        let name = clean_text_field(value, 200, "custom_title")?;
        out.custom_title = match name {
            Some(n) if !n.is_empty() => Some(n),
            _ => None,
        };
    }
    if let Some(value) = body.get("model") {
        let name = clean_text_field(value, 200, "model")?;
        out.model = match name {
            Some(n) if !n.is_empty() => Some(n),
            _ => None,
        };
    }
    if let Some(value) = body.get("token_count").or_else(|| body.get("tokenCount")) {
        if value.is_null() {
            out.token_count = 0;
        } else {
            let Some(count) = value.as_u64() else {
                return Err(String::from("\"token_count\" was not a whole number or null"));
            };
            out.token_count = count;
        }
    }
    Ok(out)
}

struct SessionDocument {
    header: Value,
    messages: Vec<Value>,
    meta: SessionMeta,
}

/// Parse a complete JSONL document without changing it. Any malformed row, non-object row, missing
/// header, duplicate header or invalid metadata is corruption, not a license to return a partial
/// transcript or to manufacture a default header on a later write.
fn parse_session_text(text: &str, id: &str) -> Result<SessionDocument, String> {
    let mut header = None;
    let mut messages = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let parsed: Value = serde_json::from_str(line)
            .map_err(|err| format!("session {id} row {} is malformed: {err}", index + 1))?;
        if !parsed.is_object() {
            return Err(format!("session {id} row {} is not a JSON object", index + 1));
        }
        if parsed["type"].as_str() == Some("session") {
            if header.is_some() {
                return Err(format!("session {id} has more than one session header"));
            }
            header = Some(parsed);
        } else {
            messages.push(parsed);
        }
    }
    let header = header.ok_or_else(|| format!("session {id} has no session header"))?;
    let meta = read_meta(&header)?;
    Ok(SessionDocument { header, messages, meta })
}

/// Read one file for the sidebar/search isolation boundary. The caller logs the filename and error
/// and continues; this function itself never writes, trims, backups or repairs anything.
fn read_session_document(path: &Path, id: &str) -> Result<SessionDocument, String> {
    let bytes = std::fs::read(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let text = String::from_utf8(bytes).map_err(|_| format!("session {id} is not valid UTF-8"))?;
    parse_session_text(&text, id)
}

/// `GET /api/sessions/{id}` and the internal session reader. NotFound is `Ok(None)`; a valid file is
/// `Ok(Some(value))`; invalid ids, I/O failures, invalid UTF-8 and every corrupt/partial row are an
/// explicit `Err`. The primary bytes and any backup files are left untouched.
pub(super) fn read_session(state: &AppState, id: &str) -> Result<Option<Value>, String> {
    let path = session_path(state, id).ok_or_else(|| String::from("invalid session id"))?;
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("{}: {err}", path.display())),
    };
    let text = String::from_utf8(bytes).map_err(|_| format!("session {id} is not valid UTF-8"))?;
    let document = parse_session_text(&text, id)?;
    let SessionDocument { header, messages, mut meta } = document;
    if meta.token_count == 0 {
        meta.token_count = messages.iter().map(row_tokens).sum();
    }
    Ok(Some(serde_json::json!({
        "header": header,
        "meta": serde_json::to_value(&meta).unwrap_or(Value::Null),
        "messages": messages,
        // The existing wire schema keeps these counters; strict reads never drop or backfill rows.
        "droppedRows": 0,
        "backupRows": 0
    })))
}

/// Wire noise that must never reach an export: the thinking channel markers, the pinned system
/// frame, memory routing flags and the compaction digest. An export is a document for a human.
fn sanitize_export(text: &str) -> String {
    let kept: Vec<&str> = text
        .split('\n')
        .filter(|line| {
            let t = line.trim_start();
            !(t.starts_with("[CONVERSATION_DIGEST]")
                || t.starts_with("[MEMORY]")
                || t.starts_with("<system-directive>")
                || t.starts_with("<thinking>")
                || t.starts_with("</thinking>"))
        })
        .collect();
    kept.join("\n")
        .replace("<|im_start|>", "")
        .replace("<|im_end|>", "")
        .replace("<think>", "")
        .replace("</think>", "")
}

/// The text of a message row. A multimodal content list keeps its text parts and names its
/// attachments instead of inlining bytes into a document.
fn message_text(m: &Value) -> String {
    if let Some(s) = m["content"].as_str() {
        return s.to_string();
    }
    let parts = m["content"].as_array().cloned().unwrap_or_default();
    parts
        .iter()
        .map(|p| match p["type"].as_str() {
            Some("text") => p["text"].as_str().unwrap_or("").to_string(),
            _ => format!("[attachment: {}]", p["type"].as_str().unwrap_or("file")),
        })
        .collect::<Vec<String>>()
        .join("\n")
}

/// The marks that would otherwise open a tag or an attribute of their own. The quotes are escaped with
/// the angle brackets because a turn's role is written inside `data-role="..."`: a role read off disk
/// that carried a quote would otherwise close that attribute and start one of its own.
fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
        .replace('"', "&quot;").replace('\'', "&#39;")
}

/// `GET /api/export/{id}?format=md|html|json` and `GET /api/sessions/{id}/export?format=...`.
/// System directives, thinking markers and memory routing flags are stripped; the answer carries
/// the body, the MIME type and a file name the UI hands straight to a download. Deep-hardening
/// Stage 2 widened the record: every turn now carries its clock, the reasoning trace and a tool
/// call summary, and the envelope carries the model name and the token count the session header
/// holds. Every user, model and imported string is HTML-escaped before it lands in the HTML body.
pub fn export_session(state: &AppState, id: &str, format: &str) -> Reply {
    let session = match read_session(state, id) {
        Ok(Some(session)) => session,
        Ok(None) => return refused("No such session on disk to export."),
        Err(why) => return refused(&why),
    };
    let messages: Vec<Value> = session["messages"].as_array().cloned().unwrap_or_default();
    let turns: Vec<Value> = messages
        .iter()
        .filter(|m| m["role"].as_str() != Some("system"))
        .map(|m| {
            let mut turn = serde_json::json!({
                "role": m["role"].as_str().unwrap_or("user"),
                "text": sanitize_export(&message_text(m)),
            });
            if let Some(obj) = turn.as_object_mut() {
                if let Some(at) = m["at"].as_str().filter(|s| !s.trim().is_empty()) {
                    obj.insert(String::from("at"), serde_json::json!(at));
                }
                let reasoning = m["reasoning"].as_str().map(sanitize_export).unwrap_or_default();
                if !reasoning.trim().is_empty() {
                    obj.insert(String::from("reasoning"), serde_json::json!(reasoning));
                }
                // The tool call summary names each call and keeps the head of its arguments: the
                // summary is a record of what the turn did, not a re-runnable command.
                let mut tools: Vec<Value> = Vec::new();
                for call in m["tool_calls"].as_array().cloned().unwrap_or_default() {
                    let name = call["function"]["name"].as_str().or_else(|| call["name"].as_str()).unwrap_or("");
                    if name.trim().is_empty() {
                        continue;
                    }
                    let args = call["function"]["arguments"].as_str().or_else(|| call["arguments"].as_str()).unwrap_or("");
                    let head: String = args.chars().take(240).collect();
                    let cut = args.chars().count() > 240;
                    tools.push(serde_json::json!({ "name": name, "arguments": if cut { format!("{head}...") } else { head } }));
                }
                if !tools.is_empty() {
                    obj.insert(String::from("tools"), serde_json::Value::Array(tools));
                }
            }
            turn
        })
        .collect();
    if turns.is_empty() {
        return refused("The session has no user or assistant turns to export.");
    }
    let header = session["header"].clone();
    let meta = match read_meta(&header) {
        Ok(meta) => meta,
        Err(why) => return refused(&why),
    };
    let title = header["title"].as_str().unwrap_or("Untitled chat").to_string();
    let safe_title: String = title
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let exported_at = now_iso();
    match format {
        "json" => ok(serde_json::json!({
            "ok": true, "format": "json", "contentType": "application/json",
            "filename": format!("{safe_title}.json"),
            "body": serde_json::json!({
                "title": title,
                "id": id,
                "exportedAt": exported_at,
                "model": meta.model,
                "tokenCount": meta.token_count,
                "turns": turns
            }).to_string()
        })),
        "html" => {
            let mut body = String::new();
            for t in &turns {
                let role = t["role"].as_str().unwrap_or("user");
                // The role is text that came off disk and it lands inside an attribute, so it goes
                // through the same escape as the body of the turn.
                let at = t["at"].as_str().map(html_escape).unwrap_or_default();
                body.push_str(&format!(
                    "<div class=\"turn\" data-role=\"{}\"><strong>{}</strong> <span class=\"at\">{}</span><pre>{}</pre>",
                    html_escape(role),
                    if role == "assistant" { "Assistant" } else { "You" },
                    at,
                    html_escape(t["text"].as_str().unwrap_or(""))
                ));
                if let Some(reasoning) = t["reasoning"].as_str().filter(|s| !s.trim().is_empty()) {
                    body.push_str(&format!(
                        "<pre class=\"reasoning\"><strong>Reasoning</strong>\n{}</pre>",
                        html_escape(reasoning)
                    ));
                }
                if let Some(tools) = t["tools"].as_array() {
                    if !tools.is_empty() {
                        body.push_str("<ul class=\"tools\">");
                        for tool in tools {
                            body.push_str(&format!(
                                "<li><strong>{}</strong>: <code>{}</code></li>",
                                html_escape(tool["name"].as_str().unwrap_or("")),
                                html_escape(tool["arguments"].as_str().unwrap_or(""))
                            ));
                        }
                        body.push_str("</ul>");
                    }
                }
                body.push_str("</div>\n");
            }
            let model_line = meta.model.as_deref().map(html_escape).unwrap_or_else(|| String::from("unknown model"));
            ok(serde_json::json!({
                "ok": true, "format": "html", "contentType": "text/html; charset=utf-8",
                "filename": format!("{safe_title}.html"),
                "body": format!(
                    "<!doctype html>\n<meta charset=\"utf-8\">\n<title>{}</title>\n<style>body{{max-width:760px;margin:24px auto;font-family:system-ui;background:#000000;color:#ffffff}}pre{{white-space:pre-wrap;word-break:break-word}}.at{{opacity:0.6;font-size:0.85em}}.reasoning{{opacity:0.75;border-left:2px solid #525252;padding-left:12px}}.tools{{opacity:0.8}}.meta{{opacity:0.6;font-size:0.9em}}</style>\n<h1>{}</h1>\n<p class=\"meta\">Model: {} - exported {} - {} turns</p>\n{}",
                    html_escape(&title), html_escape(&title), model_line, html_escape(&exported_at), turns.len(), body
                )
            }))
        }
        _ => {
            let mut body = format!("# {}\n\n", title);
            let model_name = meta.model.as_deref().unwrap_or("unknown model");
            body.push_str(&format!("_Model: {} - exported {} - {} turns_\n\n", model_name, exported_at, turns.len()));
            for t in &turns {
                let speaker = if t["role"].as_str() == Some("assistant") { "Assistant" } else { "You" };
                match t["at"].as_str() {
                    Some(at) => body.push_str(&format!("## {speaker} ({at})\n\n")),
                    None => body.push_str(&format!("## {speaker}\n\n")),
                }
                body.push_str(t["text"].as_str().unwrap_or(""));
                body.push('\n');
                if let Some(reasoning) = t["reasoning"].as_str().filter(|s| !s.trim().is_empty()) {
                    body.push_str("\n> **Reasoning**\n");
                    for line in reasoning.lines() {
                        body.push_str("> ");
                        body.push_str(line);
                        body.push('\n');
                    }
                }
                if let Some(tools) = t["tools"].as_array().filter(|a| !a.is_empty()) {
                    body.push('\n');
                    for tool in tools {
                        body.push_str(&format!(
                            "- tool call: `{}` ({})\n",
                            tool["name"].as_str().unwrap_or(""),
                            tool["arguments"].as_str().unwrap_or("")
                        ));
                    }
                }
                body.push('\n');
            }
            ok(serde_json::json!({
                "ok": true, "format": "markdown", "contentType": "text/markdown; charset=utf-8",
                "filename": format!("{safe_title}.md"),
                "body": body
            }))
        }
    }
}

/// Bounds the import door enforces before anything touches the disk: a transcript is a list of
/// turns, not a stream of arbitrary rows, and one turn is a bounded amount of text.
const IMPORT_MAX_MESSAGES: usize = 20_000;
const IMPORT_MAX_TEXT: usize = 512 * 1024;
const IMPORT_MAX_TITLE: usize = 200;

/// `POST /api/sessions/import` - bring a transcript in from a JSON export (or any body carrying a
/// `turns` or `messages` array). The schema is validated row by row, the size bounds above are
/// enforced, every text field passes through the same wire-noise scrub the export uses, the role
/// is pinned to user or assistant, and the transcript is persisted under a fresh collision-safe
/// id so an import can never overwrite an existing session. The original file is never read for
/// this write and never changed by it.
pub fn import_session(state: &AppState, body: &Value) -> Reply {
    if !body.is_object() {
        return refused("the import body must be a JSON object");
    }
    let rows = match body["messages"].as_array().or_else(|| body["turns"].as_array()) {
        Some(rows) => rows,
        None => return refused("the import body must carry a 'messages' or 'turns' array"),
    };
    if rows.is_empty() {
        return refused("the import carries no messages");
    }
    if rows.len() > IMPORT_MAX_MESSAGES {
        return refused(&format!("the import carries {} rows; {} is the ceiling for one session", rows.len(), IMPORT_MAX_MESSAGES));
    }
    let mut title = body["title"]
        .as_str()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| String::from("Imported chat"));
    if title.chars().count() > IMPORT_MAX_TITLE {
        title = title.chars().take(IMPORT_MAX_TITLE).collect();
    }
    let mut messages: Vec<Value> = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        if !row.is_object() {
            return refused(&format!("message {index}: a row must be a JSON object"));
        }
        let role = row["role"].as_str().unwrap_or("");
        if role != "user" && role != "assistant" {
            return refused(&format!("message {index}: the role must be 'user' or 'assistant', got {role:?}"));
        }
        let raw_text = match row["text"].as_str().or_else(|| row["content"].as_str()) {
            Some(text) => text,
            None => return refused(&format!("message {index}: the row carries no text")),
        };
        if raw_text.chars().count() > IMPORT_MAX_TEXT {
            return refused(&format!("message {index}: the text is larger than the {} KiB per-turn ceiling", IMPORT_MAX_TEXT / 1024));
        }
        let mut out = serde_json::Map::new();
        out.insert(String::from("role"), serde_json::json!(role));
        out.insert(String::from("content"), serde_json::json!(sanitize_export(raw_text)));
        if let Some(at) = row["at"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
            out.insert(String::from("at"), serde_json::json!(at));
        }
        if let Some(reason) = row["reasoning"].as_str().map(sanitize_export).filter(|s| !s.trim().is_empty()) {
            out.insert(String::from("reasoning"), serde_json::json!(reason));
        }
        messages.push(Value::Object(out));
    }
    if messages.is_empty() {
        return refused("every imported row was empty after sanitising");
    }
    // A collision-safe id: the clock seed plus a counter, checked against the store until the name
    // is free. An import never lands on top of an existing session.
    let base = format!("import-{}", now_ms());
    let mut id = base.clone();
    let mut attempt = 0usize;
    while sessions_dir(state).join(format!("{id}.jsonl")).exists() {
        attempt += 1;
        id = format!("{base}-{attempt}");
    }
    let save = save_session(
        serde_json::json!({ "id": id.as_str(), "title": title.as_str(), "messages": messages }),
        state,
    );
    match save {
        Reply::Json(value, _) if value["written"].as_bool() == Some(true) => ok(serde_json::json!({
            "ok": true, "imported": true, "id": id, "title": title, "messages": messages.len()
        })),
        _ => refused("the imported session could not be written to the store"),
    }
}

/// Rewrites a session file from a message list, keeping the header line intact.
fn rewrite_session(state: &AppState, id: &str, header: &Value, messages: &[Value]) -> Result<usize, String> {
    let path = session_path(state, id).ok_or_else(|| String::from("invalid session id"))?;
    let stamp = now_iso();
    let mut head = header.clone();
    if let Some(obj) = head.as_object_mut() {
        obj.insert(String::from("type"), serde_json::json!("session"));
        obj.insert(String::from("updatedAt"), serde_json::json!(stamp));
    }
    let mut lines = Vec::with_capacity(messages.len() + 1);
    lines.push(head.to_string());
    for m in messages {
        let mut row = m.clone();
        if let Some(obj) = row.as_object_mut() {
            obj.entry("type").or_insert_with(|| serde_json::json!("message"));
            // Fix 3 (2026-11-24): the edit and delete doors rewrite the transcript too, so they stamp an
            // unstamped row exactly as save_session does. A message cannot lose its clock by being edited.
            let stamped = obj
                .get("at")
                .and_then(|v| v.as_str())
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            if !stamped {
                obj.insert("at".to_string(), serde_json::json!(stamp.as_str()));
            }
        }
        lines.push(row.to_string());
    }
    let dir = sessions_dir(state);
    std::fs::create_dir_all(&dir).map_err(|e| format!("the sessions folder could not be created: {e}"))?;
    // The durable writer, not the plain atomic one: a rewrite replaces an existing transcript, so its
    // previous bytes are parked in the `.bak` name first and the rename carries the lock-retry policy
    // that clears a Defender or shell handle on the target.
    crate::compat::session_keep::durable_write(&path, &format!("{}\n", lines.join("\n")))
        .map_err(|e| format!("the session could not be rewritten: {e}"))?;
    Ok(messages.len())
}

/// `PATCH /api/sessions/{id}/messages/{index}` - correct a turn in place (Task 1.3). The body names
/// the new text; the role is kept, so an assistant row stays an assistant row.
pub fn edit_message(state: &AppState, id: &str, index: usize, body: Value) -> Reply {
    let session = match read_session(state, id) {
        Ok(Some(session)) => session,
        Ok(None) => return refused("No such session on disk to edit."),
        Err(why) => return refused(&why),
    };
    let mut messages: Vec<Value> = session["messages"].as_array().cloned().unwrap_or_default();
    let Some(row) = messages.get_mut(index) else {
        return refused("That message index is not in this session.");
    };
    let text = ["text", "content"]
        .iter()
        .find_map(|k| body[k].as_str().map(String::from))
        .ok_or("edit_message: expected { text: ... }")
        .unwrap_or_default();
    if text.trim().is_empty() {
        return refused("An empty correction is not written: delete the message instead.");
    }
    row["content"] = serde_json::json!(text);
    row["editedAt"] = serde_json::json!(now_iso());
    match rewrite_session(state, id, &session["header"], &messages) {
        Ok(count) => ok(serde_json::json!({
            "ok": true, "written": true, "id": id, "index": index, "messages": count,
            "note": "The turn was corrected on disk; the next request is built from the corrected transcript."
        })),
        Err(err) => refused(&err),
    }
}

/// `DELETE /api/sessions/{id}/messages/{index}` - the row leaves the transcript, so the next prompt
/// is rebuilt without it (Task 1.3 point 3).
pub fn delete_message(state: &AppState, id: &str, index: usize) -> Reply {
    let session = match read_session(state, id) {
        Ok(Some(session)) => session,
        Ok(None) => return refused("No such session on disk to edit."),
        Err(why) => return refused(&why),
    };
    let messages: Vec<Value> = session["messages"].as_array().cloned().unwrap_or_default();
    if index >= messages.len() {
        return refused("That message index is not in this session.");
    }
    let kept: Vec<Value> = messages
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != index)
        .map(|(_, m)| m.clone())
        .collect();
    // An explicit DELETE is allowed to leave an empty transcript. The session header remains, so
    // reopening it shows an empty chat instead of resurrecting the deleted turn.
    match rewrite_session(state, id, &session["header"], &kept) {
        Ok(count) => ok(serde_json::json!({
            "ok": true, "written": true, "id": id, "removed": index, "messages": count,
            "note": "The turn is gone from the transcript; the next request carries the remaining turns only."
        })),
        Err(err) => refused(&err),
    }
}

/// The memories folder (Task 2.1). It is created on first use so a fresh release has somewhere to
/// put knowledge and a main index the UI can toggle on.
pub const MEMORIES_DIR: &str = "memories";
pub const MEMORY_INDEX_FILE: &str = "Main_Tree_Of_Memories.txt";

pub fn memories_dir(state: &AppState) -> PathBuf {
    state.data_dir.join(MEMORIES_DIR)
}

/// The main index. An empty index is an empty string - the prompt then carries no memory frame
/// rather than a frame claiming knowledge that does not exist.
pub fn memory_index(state: &AppState) -> String {
    let dir = memories_dir(state);
    let index = dir.join(MEMORY_INDEX_FILE);
    if !index.exists() {
        let _ = std::fs::create_dir_all(dir.join("Knowledge"));
        let _ = std::fs::create_dir_all(dir.join("Plans"));
        let _ = atomic_write_file(&index, "# Main tree of memories\n\n(no memories stored yet)\n");
    }
    std::fs::read_to_string(&index).unwrap_or_default()
}

/// `GET /api/memories` - the index plus the files the UI can list.
pub fn memories(state: &AppState) -> Value {
    let dir = memories_dir(state);
    let mut files: Vec<Value> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if let Ok(inner) = std::fs::read_dir(&path) {
                    for child in inner.flatten() {
                        if child.path().is_file() {
                            files.push(serde_json::json!({
                                "folder": path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string(),
                                "name": child.path().file_name().and_then(|n| n.to_str()).unwrap_or("").to_string(),
                                "bytes": child.metadata().map(|m| m.len()).unwrap_or(0)
                            }));
                        }
                    }
                }
            }
        }
    }
    serde_json::json!({
        "directory": dir.display().to_string(),
        "index": memory_index(state),
        "files": files,
        "enabledKey": "unstrata.memories.enabled.v1"
    })
}

/// `POST /api/memories/save` - write one memory file inside the folder. The UI names a file, never
/// a directory anywhere else on the machine.
pub fn save_memory(body: Value, state: &AppState) -> Reply {
    let name = body["name"].as_str().filter(|s| !s.is_empty()).map(String::from).unwrap_or_else(|| format!("memory-{}", now_ms()));
    let safe: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '-' })
        .collect();
    let folder = if body["folder"].as_str() == Some("Plans") { "Plans" } else { "Knowledge" };
    let text = body["text"].as_str().unwrap_or("").to_string();
    if text.trim().is_empty() {
        return refused("Nothing to store: the memory has no text.");
    }
    let dir = memories_dir(state).join(folder);
    if let Err(err) = std::fs::create_dir_all(&dir) {
        return refused(&format!("the memories folder could not be created: {err}"));
    }
    let path = dir.join(safe);
    if let Err(err) = atomic_write_file(&path, &text) {
        return refused(&format!("the memory could not be written: {err}"));
    }
    // The write is ours, so the file watch is refreshed here: the next slice of this file must not
    // report this very write as somebody else's change.
    crate::api::tools::note_write(state, &path);
    ok(serde_json::json!({ "ok": true, "written": true, "path": path.display().to_string() }))
}

/// The structured-outputs schemas folder (Phase 3.5). A named JSON Schema document lives here as
/// `{id}.json`; the id is the file stem, so the strict filename checks below are the only path guards.
pub const SCHEMAS_DIR: &str = "schemas";

pub fn schemas_dir(state: &AppState) -> PathBuf {
    state.data_dir.join(SCHEMAS_DIR)
}

/// The saved system-instruction presets folder (Phase 3.5). A preset lives here as `{id}.json` with
/// its name, text, the include-memories switch and the time it was last written. The id is the file
/// stem, so the same strict filename checks are the only path guards.
pub const INSTRUCTIONS_DIR: &str = "instructions";

pub fn instructions_dir(state: &AppState) -> PathBuf {
    state.data_dir.join(INSTRUCTIONS_DIR)
}

/// Decode one raw path id exactly once, without lossy UTF-8 replacement. The HTTP router passes
/// `req.uri().path()` through unchanged; compat session routes therefore own this single decode.
/// A second decode is never performed: a residual '%' is rejected by `safe_id`.
pub(crate) fn decode_session_id(raw: &str) -> Result<String, String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(String::from("the session id has an incomplete percent escape"));
            }
            let hex = |byte: u8| -> Option<u8> {
                match byte {
                    b'0'..=b'9' => Some(byte - b'0'),
                    b'a'..=b'f' => Some(byte - b'a' + 10),
                    b'A'..=b'F' => Some(byte - b'A' + 10),
                    _ => None,
                }
            };
            let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) else {
                return Err(String::from("the session id has an invalid percent escape"));
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| String::from("the session id is not valid UTF-8"))
}

/// The one place a schema or instruction id may become a file name. It rejects the empty string and
/// anything that could escape the folder or confuse the Windows file system: `..`, `/` or `\`, the
/// colon that opens an NTFS alternate data stream (`name::$DATA`), control characters, a trailing
/// dot or space (the shell strips them and lands on a different name), and the reserved device names
/// (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`) that open a device no matter what
/// extension is appended. A rejected id never touches the disk.
pub fn safe_id(id: &str) -> Option<String> {
    if id.is_empty()
        || id.contains("..")
        || id.contains('/')
        || id.contains('\\')
        || id.contains(':')
        || id.contains('%')
        || id.contains('?')
        || id.contains('*')
        || id.contains('<')
        || id.contains('>')
        || id.contains('"')
        || id.contains('|')
        // A lossy URL decoder uses U+FFFD for invalid UTF-8. Reject it here as well as in the
        // strict session decoder, so even an already-decoded export route cannot rename a file.
        || id.contains('\u{fffd}')
    {
        return None;
    }
    if id.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return None;
    }
    if id.ends_with('.') || id.ends_with(' ') {
        return None;
    }
    // Windows reserves these names even with an extension: CON.jsonl and NUL.txt are devices.
    let stem = id.split('.').next().unwrap_or(id);
    if is_windows_reserved_name(stem) {
        return None;
    }
    Some(String::from(id))
}

/// The device names Windows reserves regardless of extension: opening `CON.json` for write opens the
/// console, not a file. The check is on the whole id, case-insensitive, because the extension is
/// appended by the caller and cannot save a reserved stem.
fn is_windows_reserved_name(id: &str) -> bool {
    const RESERVED: [&str; 22] = [
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    let upper = id.to_ascii_uppercase();
    RESERVED.contains(&upper.as_str())
}

/// `GET /api/schemas` - every named schema on disk, with the object the prompt layer can attach.
pub fn schemas(state: &AppState) -> Value {
    let dir = schemas_dir(state);
    let mut list: Vec<Value> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let id = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
            if id.is_empty() {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            list.push(serde_json::json!({
                "id": id.clone(),
                "name": parsed["name"].as_str().unwrap_or(&id).to_string(),
                "schema": parsed["schema"],
                "bytes": path.metadata().map(|m| m.len()).unwrap_or(0)
            }));
        }
    }
    list.sort_by(|a, b| a["id"].as_str().unwrap_or("").cmp(b["id"].as_str().unwrap_or("")));
    serde_json::json!({
        "directory": dir.display().to_string(),
        "schemas": list,
    })
}

/// `POST /api/schemas/save` - write one named schema inside the folder. The id is strict-checked so a
/// hostile id cannot escape the folder; the schema must be a JSON object.
pub fn save_schema(body: Value, state: &AppState) -> Reply {
    let id = match body["id"].as_str() {
        Some(id) => match safe_id(id) {
            Some(id) => id,
            None => return refused("the schema id may not contain '..', '/' or '\\'"),
        },
        None => return refused("the schema id is missing"),
    };
    let name = body["name"].as_str().map(String::from).unwrap_or_else(|| String::from(&id));
    let schema = match body["schema"].as_object() {
        Some(s) => s.clone(),
        None => return refused("the schema must be a JSON object"),
    };
    let doc = serde_json::json!({ "name": name, "schema": schema });
    let path = schemas_dir(state).join(format!("{id}.json"));
    if let Err(err) = atomic_write_file(&path, &doc.to_string()) {
        return refused(&format!("the schema could not be written: {err}"));
    }
    ok(serde_json::json!({ "ok": true, "written": true, "id": id, "path": path.display().to_string() }))
}

/// `POST /api/schemas/delete` - remove one named schema by id.
pub fn delete_schema(body: Value, state: &AppState) -> Reply {
    let id = match body["id"].as_str() {
        Some(id) => match safe_id(id) {
            Some(id) => id,
            None => return refused("the schema id may not contain '..', '/' or '\\'"),
        },
        None => return refused("the schema id is missing"),
    };
    let path = schemas_dir(state).join(format!("{id}.json"));
    if !path.exists() {
        return refused(&format!("no schema named '{id}' is stored"));
    }
    if let Err(err) = std::fs::remove_file(&path) {
        return refused(&format!("the schema could not be removed: {err}"));
    }
    ok(serde_json::json!({ "ok": true, "deleted": true, "id": id }))
}

/// Resolve one named schema by id for the prompt layer. Returns the name to use in the response
/// format and the schema object; None when the id is unsafe or the file is missing or unreadable.
pub fn load_schema(state: &AppState, id: &str) -> Option<(String, Value)> {
    let Some(id) = safe_id(id) else {
        return None;
    };
    let path = schemas_dir(state).join(format!("{id}.json"));
    let text = std::fs::read_to_string(&path).ok()?;
    let parsed: Value = serde_json::from_str(&text).ok()?;
    let schema = parsed["schema"].as_object()?;
    let name = parsed["name"].as_str().unwrap_or(id.as_str()).to_string();
    Some((name, Value::Object(schema.clone())))
}

/// `GET /api/instructions` - every saved system-instruction preset on disk.
pub fn instructions(state: &AppState) -> Value {
    let dir = instructions_dir(state);
    let mut list: Vec<Value> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let id = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
            if id.is_empty() {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            list.push(serde_json::json!({
                "id": id.clone(),
                "name": parsed["name"].as_str().unwrap_or(&id).to_string(),
                "text": parsed["text"].as_str().unwrap_or("").to_string(),
                "include_memories": parsed["include_memories"].as_bool().unwrap_or(false),
                "updated_at": parsed["updated_at"].as_str().unwrap_or("").to_string(),
                "bytes": path.metadata().map(|m| m.len()).unwrap_or(0)
            }));
        }
    }
    list.sort_by(|a, b| a["id"].as_str().unwrap_or("").cmp(b["id"].as_str().unwrap_or("")));
    serde_json::json!({
        "directory": dir.display().to_string(),
        "instructions": list,
    })
}

/// `POST /api/instructions/save` - write one saved preset inside the folder. The id is strict-checked;
/// the text must be non-empty.
pub fn save_instruction(body: Value, state: &AppState) -> Reply {
    let id = match body["id"].as_str() {
        Some(id) => match safe_id(id) {
            Some(id) => id,
            None => return refused("the instruction id may not contain '..', '/' or '\\'"),
        },
        None => return refused("the instruction id is missing"),
    };
    let name = body["name"].as_str().map(String::from).unwrap_or_else(|| String::from(&id));
    let text = body["text"].as_str().unwrap_or("").to_string();
    if text.trim().is_empty() {
        return refused("the instruction has no text");
    }
    let include_memories = body["include_memories"].as_bool().unwrap_or(false);
    let path = instructions_dir(state).join(format!("{id}.json"));
    let doc = serde_json::json!({
        "id": id.clone(),
        "name": name,
        "text": text,
        "include_memories": include_memories,
        "updated_at": now_iso(),
    });
    if let Err(err) = atomic_write_file(&path, &doc.to_string()) {
        return refused(&format!("the instruction could not be written: {err}"));
    }
    ok(serde_json::json!({ "ok": true, "written": true, "id": id, "path": path.display().to_string() }))
}

/// `POST /api/instructions/delete` - remove one saved preset by id.
pub fn delete_instruction(body: Value, state: &AppState) -> Reply {
    let id = match body["id"].as_str() {
        Some(id) => match safe_id(id) {
            Some(id) => id,
            None => return refused("the instruction id may not contain '..', '/' or '\\'"),
        },
        None => return refused("the instruction id is missing"),
    };
    let path = instructions_dir(state).join(format!("{id}.json"));
    if !path.exists() {
        return refused(&format!("no instruction named '{id}' is stored"));
    }
    if let Err(err) = std::fs::remove_file(&path) {
        return refused(&format!("the instruction could not be removed: {err}"));
    }
    ok(serde_json::json!({ "ok": true, "deleted": true, "id": id }))
}

/// Resolve one saved preset by id for the prompt layer. Returns the text and the include-memories
/// switch; None when the id is unsafe or the file is missing or unreadable.
pub fn load_instruction(state: &AppState, id: &str) -> Option<(String, bool)> {
    let Some(id) = safe_id(id) else {
        return None;
    };
    let path = instructions_dir(state).join(format!("{id}.json"));
    let text = std::fs::read_to_string(&path).ok()?;
    let parsed: Value = serde_json::from_str(&text).ok()?;
    let text = parsed["text"].as_str().unwrap_or("").to_string();
    if text.trim().is_empty() {
        return None;
    }
    let include_memories = parsed["include_memories"].as_bool().unwrap_or(false);
    Some((text, include_memories))
}

/// The list the History screen and the catalog search read. Files with no messages are listed
/// as empty but never created here - creating is the save route's job.
///
/// Step 6: every row also carries the session's meta in the camelCase the screens read -
/// `category`, `pinned`, `customTitle`, `model`, `tokenCount`. A file written before Step 6 answers
/// with the zero values and a `tokenCount` summed from the rows themselves, so the History columns
/// are honest numbers rather than blanks; `title` carries the custom title when there is one.
pub fn sessions(state: &AppState) -> Value {
    let dir = sessions_dir(state);
    let mut out: Vec<Value> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let id = match path.file_stem().and_then(|s| s.to_str()) {
                Some(id) if safe_id(id).is_some() => id.to_string(),
                _ => {
                    crate::log(&state.data_dir, &format!("sessions: skipping {}: invalid filename or session id", path.display()));
                    continue;
                }
            };
            let document = match read_session_document(&path, &id) {
                Ok(document) => document,
                Err(why) => {
                    // One bad file must not blank the sidebar or prevent valid chats from listing.
                    crate::log(&state.data_dir, &format!("sessions: skipping {}: {why}", path.display()));
                    continue;
                }
            };
            let SessionDocument { header, messages, mut meta } = document;
            if meta.token_count == 0 {
                meta.token_count = messages.iter().map(row_tokens).sum();
            }
            let title = header["title"].as_str().unwrap_or("Untitled chat");
            let updated = header["updatedAt"].as_str().unwrap_or("");
            let display = meta.custom_title.clone().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| title.to_string());
            out.push(serde_json::json!({
                "id": id, "title": display, "updatedAt": updated, "messages": messages.len(),
                "path": path.display().to_string(),
                "category": meta.category,
                "pinned": meta.pinned,
                "customTitle": meta.custom_title,
                "model": meta.model,
                "tokenCount": meta.token_count
            }));
        }
    }
    out.sort_by(|a, b| {
        // Pinned chats ride at the top; inside each group the newest clock still leads.
        let pin = |row: &Value| if row["pinned"].as_bool().unwrap_or(false) { 1u8 } else { 0u8 };
        pin(b).cmp(&pin(a)).then_with(|| b["updatedAt"].as_str().unwrap_or("").cmp(a["updatedAt"].as_str().unwrap_or("")))
    });
    serde_json::json!({ "sessions": out, "directory": sessions_dir(state).display().to_string() })
}

/// A row the engine produced nothing for: an assistant line with no text, no reasoning, no error,
/// zero tokens and no duration. This is exactly what a failed cold start leaves behind, and storing
/// it is what makes a reopened transcript show an empty bubble (spec v5.1, Block 1.1). A row that
/// carries an error is kept: that one is a real answer with a reason in it.
fn is_broken_empty_row(row: &Value) -> bool {
    if row["role"].as_str() != Some("assistant") {
        return false;
    }
    if !row["content"].as_str().unwrap_or("").trim().is_empty() {
        return false;
    }
    if row["content"].as_array().map(|parts| !parts.is_empty()).unwrap_or(false) {
        return false;
    }
    if ["reasoning", "reasoning_content"]
        .iter()
        .any(|key| row.get(*key).and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false))
    {
        return false;
    }
    // Any error marker at all - a string, a flag, an object - means the row is a failure the UI
    // still has to show, so it is not a broken empty row.
    if row.get("error").map(|v| !v.is_null()).unwrap_or(false) {
        return false;
    }
    // A tool-call-only assistant turn has no prose, but its structured calls are still a real turn.
    if row["tool_calls"].as_array().map(|calls| !calls.is_empty()).unwrap_or(false) {
        return false;
    }
    // Fix 5 (2026-11-24): the count is read under both spellings. The closing frame of a stream and the
    // transcript write say `tokensOut`; the rows this check was written against said `tokens`. Reading
    // only the old key made every new row look tokenless, so an answer that cost 12 tokens but carried
    // no text - a reasoning-only turn, a turn cut after its first token - was called broken and dropped.
    let tokens = row["tokensOut"]
        .as_u64()
        .or_else(|| row["tokens"].as_u64())
        .unwrap_or(0);
    if tokens > 0 {
        return false;
    }
    row["durationMs"].as_u64().unwrap_or(0) <= 1
}

/// `POST /api/sessions/save`. An empty message list is refused: that refusal is what keeps
/// "New chat" from writing a junk file. Rows the engine produced nothing for are dropped here, so a
/// failed start never lands in the transcript; a list that empties after the drop is refused too.
pub fn save_session(body: Value, state: &AppState) -> Reply {
    let messages: Vec<Value> = body["messages"].as_array().cloned().unwrap_or_default();
    let id = body["id"].as_str().filter(|s| !s.is_empty()).map(String::from).unwrap_or_else(|| format!("chat-{}", now_ms()));
    let declared_replace = body["replace"].as_bool().unwrap_or(false);
    let path = match session_path(state, id.as_str()) {
        Some(path) => path,
        None => return refused("invalid session id"),
    };
    // Validate the complete existing document before any write. A corrupt primary is never
    // overwritten with a degraded read or with default header metadata.
    let existing = match read_session(state, id.as_str()) {
        Ok(existing) => existing,
        Err(why) => return refused(&why),
    };
    // A new empty chat is still refused. An explicit replacement of an existing session may carry
    // zero messages: that is how deleting its first or only turn persists across reload.
    let allow_empty = declared_replace && existing.is_some();
    if messages.is_empty() && !allow_empty {
        return ok(serde_json::json!({
            "ok": false,
            "written": false,
            "note": "Nothing to save: the session has no messages yet. A file is written only when a real message is sent."
        }));
    }
    let dropped = messages.iter().filter(|row| is_broken_empty_row(row)).count();
    let kept: Vec<Value> = messages
        .iter()
        .filter(|row| !is_broken_empty_row(row))
        .cloned()
        .collect();
    if kept.is_empty() && !allow_empty {
        return ok(serde_json::json!({
            "ok": false,
            "written": false,
            "droppedBroken": dropped,
            "note": format!("Nothing to save: {dropped} assistant row(s) carried no text, no reasoning, no error and no tokens, so they were dropped instead of stored. A broken answer is not a message.")
        }));
    }
    let title = body["title"].as_str().filter(|s| !s.trim().is_empty()).map(|s| s.trim().to_string()).unwrap_or_else(|| String::from("Untitled chat"));
    let stamp = now_iso();
    // Step 6: the header is carried, not rebuilt. The file on disk keeps its own createdAt and its
    // own meta (category, pinned, custom title, model, token count); the body may move any of them
    // by carrying a new value, and a save that says nothing leaves them exactly as they were. A
    // token count the body does not name is summed from the rows being written, so the number is
    // the transcript's own, not a guess. Before Step 6 this line threw the header away on every
    // save - a pinned chat unpinned itself, a filed chat unfiled, a born timestamp reset.
    let disk_head = existing.as_ref().map(|session| session["header"].clone());
    // Preserve unknown header fields as well as the five typed metadata fields.
    let mut head_map = disk_head
        .as_ref()
        .and_then(|header| header.as_object().cloned())
        .unwrap_or_default();
    let created = disk_head
        .as_ref()
        .and_then(|h| h["createdAt"].as_str())
        .filter(|s| !s.trim().is_empty())
        .map(String::from)
        .unwrap_or_else(|| stamp.clone());
    let mut meta = match disk_head.as_ref().map(read_meta).transpose() {
        Ok(Some(meta)) => meta,
        Ok(None) => SessionMeta::default(),
        Err(why) => return refused(&why),
    };
    meta = match overlay_meta(&meta, &body) {
        Ok(clean) => clean,
        Err(why) => return refused(&why),
    };
    // The count is re-summed from the rows on every save unless the body names one - a stored
    // figure from an older, shorter transcript must not ride along and under-report the grown chat.
    // Only an explicit body value (the one honest writer of a number the rows do not carry) sticks.
    let body_named_count = body
        .get("token_count")
        .or_else(|| body.get("tokenCount"))
        .is_some();
    if !body_named_count {
        meta.token_count = kept.iter().map(row_tokens).sum();
    }
    head_map.insert(String::from("type"), serde_json::json!("session"));
    head_map.insert(String::from("id"), serde_json::json!(id.as_str()));
    head_map.insert(String::from("title"), serde_json::json!(title.as_str()));
    head_map.insert(String::from("createdAt"), serde_json::json!(created.as_str()));
    head_map.insert(String::from("updatedAt"), serde_json::json!(stamp.as_str()));
    apply_meta(&mut head_map, &meta);
    let header = Value::Object(head_map);
    let mut lines = Vec::with_capacity(kept.len() + 1);
    lines.push(header.to_string());
    for m in &kept {
        let mut row = m.clone();
        if let Some(obj) = row.as_object_mut() {
            obj.entry("type").or_insert_with(|| serde_json::json!("message"));
            // Fix 3 (2026-11-24): every message line carries the moment it was written. The screen
            // stamps its own rows, but a transcript rebuilt from the DOM used to hand over role and
            // content only, so the file ended up half stamped and half not - and the meta line under
            // an unstamped message printed nothing. A row that arrives without a clock gets the clock
            // of this write; a row that carries one keeps it, because that is the turn's own time.
            let stamped = obj
                .get("at")
                .and_then(|v| v.as_str())
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            if !stamped {
                obj.insert("at".to_string(), serde_json::json!(stamp.as_str()));
            }
        }
        lines.push(row.to_string());
    }
    let dir = sessions_dir(state);
    if let Err(err) = std::fs::create_dir_all(&dir) {
        return refused(&format!("the sessions folder could not be created: {err}"));
    }
    // First-run guard: the engine sidecar folder is created in the same pass, so the first save on a
    // clean system leaves both folders the runtime needs. This one is not fatal - the session is
    // already about to be written, and the engine reports its own sidecar error when it writes one.
    let _ = std::fs::create_dir_all(state.data_dir.join("sidecar"));
    // The shrink guard: a save that carries FEWER turns than the file on disk is how a still-loading
    // session rail used to erase history after a restart or a reload. The fuller transcript stays on
    // disk untouched; the doors that legitimately make a chat shorter (an edit or a delete) rewrite
    // through their own path and never pass here.
    //
    // The one exception is an explicit declaration: the window's own truncation doors (an edit's
    // Save & Send, a delete, a regenerate that ghosts rows) hold the FULL truth of the chat and save
    // it shorter on purpose, so their save carries `replace: true`. A flagged save replaces the
    // file with the list it carries; an unflagged one keeps the guard exactly as it was, so a
    // partially hydrated rail can still never erase history.
    let carried = kept.len();
    let on_disk_text = if existing.is_some() {
        match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) => return refused(&format!("the existing session could not be read: {err}")),
        }
    } else {
        String::new()
    };
    if !declared_replace {
        if let Some(on_disk) = crate::compat::session_keep::shrink_refusal(on_disk_text, carried) {
            return ok(serde_json::json!({
                "ok": false,
                "written": false,
                "onDisk": on_disk,
                "carried": carried,
                "note": format!("This save carried {carried} turn(s) while the transcript on disk holds {on_disk}; a shorter list is how a still-loading session would erase history. The turns on disk are kept untouched - grow the chat or use the edit and delete doors to change it.")
            }));
        }
    }
    let payload = format!("{}\n", lines.join("\n"));
    if let Err(err) = crate::compat::session_keep::durable_write(&path, &payload) {
        return refused(&format!("the session could not be written: {err}"));
    }
    // Slot-0 KV ownership is NOT touched here. Saving, branching or renaming a chat in storage says
    // nothing about which conversation occupies the engine's slot 0; re-keying the snapshot from a
    // storage save would restore one conversation's KV into another's. Ownership is set when a local
    // chat turn is dispatched and cleared on teardown (see engine::claim_slot_owner).
    crate::api::tools::note_write(state, &path);
    // The seeker's in-RAM index of sessions, refreshed right after the durable write and never
    // written to disk: a save touches one transcript, so the index moves by one entry rather than
    // rebuilding over the whole folder. A session this process had never seen (its first message) is
    // added once; reopening the same chat later updates that same entry instead of appending a copy
    // that would make the next full-history scan read the transcript twice.
    {
        let mut slot = state.history_index.lock().unwrap_or_else(|p| p.into_inner());
        let entry = search_engine::HistoryEntry {
            id: id.as_str().to_string(),
            title: title.clone(),
            updated: stamp.as_str().to_string(),
            path: path.display().to_string(),
            rows: kept.len(),
        };
        if !search_engine::remember_entry(&mut slot, entry.clone()) {
            search_engine::note_new_session(&mut slot, entry);
        }
    }
    touch_project(state, id.as_str(), title.as_str(), path.display().to_string(), stamp.as_str());
    ok(serde_json::json!({
        "ok": true,
        "written": true,
        "id": id,
        "title": title,
        "messages": kept.len(),
        "droppedBroken": dropped,
        "meta": serde_json::to_value(&meta).unwrap_or(Value::Null),
        "path": path.display().to_string()
    }))
}

/// `PATCH /api/sessions/{id}/title`. Rewrites the header line in place and updates projects.json.
pub fn rename_session(id: &str, body: Value, state: &AppState) -> Reply {
    let title = body["title"].as_str().filter(|s| s.trim().is_empty() == false).map(|s| s.trim().to_string());
    let Some(title) = title else { return refused("A chat needs a title."); };
    let path = match session_path(state, id) {
        Some(path) => path,
        None => return refused("invalid session id"),
    };
    match read_session(state, id) {
        Ok(Some(_)) => {}
        Ok(None) => return ok(serde_json::json!({ "ok": false, "note": "That session is not on disk yet; nothing to rename." })),
        Err(why) => return refused(&why),
    }
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => return refused(&format!("the session could not be read: {err}")),
    };
    let stamp = now_iso();
    let mut lines: Vec<String> = Vec::new();
    let mut header_written = false;
    for line in text.lines() {
        let parsed: Value = match serde_json::from_str::<Value>(line) {
            Ok(parsed) => parsed,
            Err(err) => return refused(&format!("the session header could not be parsed: {err}")),
        };
        if parsed["type"].as_str() == Some("session") {
            let mut header = parsed.clone();
            if let Some(obj) = header.as_object_mut() {
                obj.insert("title".into(), serde_json::json!(title.as_str()));
                // Step 6: a rename through this door is a name the person typed, so the header also
                // carries it as custom_title. Title stays the canonical field every reader uses;
                // custom_title says the name is owned by the person, not auto-titled by a later save.
                obj.insert("custom_title".into(), serde_json::json!(title.as_str()));
                obj.insert("updatedAt".into(), serde_json::json!(stamp.as_str()));
            }
            lines.push(header.to_string());
            header_written = true;
        } else {
            lines.push(String::from(line));
        }
    }
    if !header_written {
        return refused("That transcript carries no session header line to rename.");
    }
    if let Err(err) = atomic_write_file(&path, &format!("{}\n", lines.join("\n"))) {
        return refused(&format!("the session could not be rewritten: {err}"));
    }
    crate::api::tools::note_write(state, &path);
    touch_project(state, id, title.as_str(), path.display().to_string(), stamp.as_str());
    ok(serde_json::json!({ "ok": true, "id": id, "title": title, "path": path.display().to_string() }))
}

/// `PATCH /api/sessions/{id}/meta` - the rail menu and the History screen move one field of a
/// chat: `category`, `pinned`, `custom_title`, `model`, `token_count`. Only the header line of the
/// transcript is rewritten; the message rows pass through untouched, byte for byte. A field the
/// body does not carry keeps its stored value, a field carried as null or an empty name is cleared.
/// A custom title also lands in `title`, so every screen that reads the transcript - rail, History,
/// search results - shows the typed name without learning about the new field first.
pub fn patch_session_meta(id: &str, body: Value, state: &AppState) -> Reply {
    let path = match session_path(state, id) {
        Some(path) => path,
        None => return refused("invalid session id"),
    };
    match read_session(state, id) {
        Ok(Some(_)) => {}
        Ok(None) => return refused("That session is not on disk yet; there is no header to move."),
        Err(why) => return refused(&why),
    }
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => return refused(&format!("the session could not be read: {err}")),
    };
    let mut lines: Vec<String> = Vec::new();
    let mut header_written = false;
    let mut meta_err: Option<String> = None;
    let mut meta_out = SessionMeta::default();
    let stamp = now_iso();
    for line in text.lines() {
        let parsed: Value = match serde_json::from_str::<Value>(line) {
            Ok(parsed) => parsed,
            Err(err) => return refused(&format!("the session header could not be parsed: {err}")),
        };
        if parsed["type"].as_str() == Some("session") && !header_written {
            // The overlay is refused before anything is written: a body with one bad field leaves
            // the file exactly as it was, with the reason named in the answer.
            let stored_meta = match read_meta(&parsed) {
                Ok(meta) => meta,
                Err(why) => return refused(&why),
            };
            match overlay_meta(&stored_meta, &body) {
                Ok(clean) => {
                    let mut header = parsed.clone();
                    if let Some(obj) = header.as_object_mut() {
                        apply_meta(obj, &clean);
                        if let Some(name) = &clean.custom_title {
                            obj.insert(String::from("title"), Value::String(name.clone()));
                        }
                        obj.insert(String::from("updatedAt"), serde_json::json!(stamp.as_str()));
                    }
                    lines.push(header.to_string());
                    header_written = true;
                    meta_out = clean;
                }
                Err(why) => {
                    meta_err = Some(why);
                    break;
                }
            }
        } else {
            lines.push(String::from(line));
        }
    }
    if let Some(why) = meta_err {
        return refused(&why);
    }
    if !header_written {
        return refused("That transcript carries no session header line to move.");
    }
    if let Err(err) = atomic_write_file(&path, &format!("{}\n", lines.join("\n"))) {
        return refused(&format!("the session header could not be rewritten: {err}"));
    }
    crate::api::tools::note_write(state, &path);
    // The index rows follow the display name, the same way rename_session carries it: the rail,
    // the projects folder and the History screen keep one answer for one chat.
    let display = meta_out.custom_title.clone().unwrap_or_default();
    if !display.is_empty() {
        touch_project(state, id, display.as_str(), path.display().to_string(), stamp.as_str());
    }
    ok(serde_json::json!({
        "ok": true, "written": true, "id": id,
        "meta": serde_json::to_value(&meta_out).unwrap_or(Value::Null),
        "title": display,
        "path": path.display().to_string()
    }))
}

/// `DELETE /api/sessions/{id}`. A chat is one JSONL file this app wrote, so deleting it is deleting that
/// file and dropping its row from projects.json. The id goes through the same sanitizer `session_path`
/// uses, so a path a request tried to smuggle never reaches the disk. A chat that is not on disk answers
/// ok with the reason rather than an error: by the time a person presses Delete the row in the rail may
/// already be gone, and the outcome they wanted is true either way.
pub fn delete_session(id: &str, state: &AppState) -> Reply {
    let path = match session_path(state, id) {
        Some(path) => path,
        None => return refused("invalid session id"),
    };
    if !path.is_file() {
        return ok(serde_json::json!({
            "ok": true, "deleted": false, "id": id,
            "note": "That chat was not on disk; nothing was left behind."
        }));
    }
    if let Err(err) = std::fs::remove_file(&path) {
        return refused(&format!("the chat could not be removed: {err}"));
    }
    let (rows, folders) = read_projects_doc(&state.data_dir);
    let _ = write_projects_doc(&state.data_dir, rows.into_iter().filter(|r| r["id"].as_str() != Some(id)).collect(), folders);
    // Fix 6 (2026-11-24): the seeker keeps an in-RAM index of sessions that a save folds in place. A
    // delete folded nothing, so the deleted chat stayed in history results with a path that no longer
    // opens, and every later query offered a snippet from a file that is gone.
    {
        let mut slot = state.history_index.lock().unwrap_or_else(|p| p.into_inner());
        search_engine::forget_entry(&mut slot, id);
    }
    // The stream gate keeps a per-session cut generation only to stop that chat's live streams. Cut
    // the chat's streams FIRST so any generation still parked ends on a cut it can observe, then drop
    // the generation: forget_session refuses to prune while a stream is still parked, so the baseline
    // a live stream holds is never orphaned below a recreated entry. Without the cut, a delete that
    // raced a live generation could leave that stream uncuttable by its session.
    state.cut_session(id);
    state.forget_session(id);
    ok(serde_json::json!({ "ok": true, "deleted": true, "id": id, "path": path.display().to_string() }))
}

/// data/projects.json - one row per session, kept in step with the JSONL header.
fn touch_project(state: &AppState, id: &str, title: &str, path: String, stamp: &str) {
    // A chat that already lives in a folder keeps that binding: the row is rewritten, the folder is
    // carried over. Erasing it here would unfile a chat on every save and on every rename.
    let (mut rows, folders) = read_projects_doc(&state.data_dir);
    let folder: Option<String> = rows
        .iter()
        .find(|r| r["id"].as_str() == Some(id))
        .and_then(|r| r["folder"].as_str())
        .map(String::from);
    rows.retain(|r| r["id"].as_str() != Some(id));
    let mut row = serde_json::json!({ "id": id, "title": title, "path": path, "updatedAt": stamp });
    if let Some(name) = folder {
        row["folder"] = Value::String(name);
    }
    rows.push(row);
    let _ = write_projects_doc(&state.data_dir, rows, folders);
}

/// One answer holds at most this many rows, whichever engine scans.
const SEARCH_MATCH_MAX: usize = 200;

/// The search the header magnifier asks for. `bin/rg.exe` is used when it exists beside the app;
/// otherwise the same scan runs in Rust, so the search never depends on a foreign binary.
pub fn search(query: &str, scope: &str, id: Option<&str>, state: &AppState) -> Value {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return serde_json::json!({ "matches": [], "engine": "none", "note": "Empty query." });
    }
    let rg = state.exe_dir.join("bin").join("rg.exe");
    let files: Vec<PathBuf> = if scope == "chat" {
        match id {
            Some(sid) => match session_path(state, sid) {
                Some(path) => vec![path],
                None => Vec::new(),
            },
            None => Vec::new(),
        }
    } else {
        let dir = sessions_dir(state);
        match std::fs::read_dir(&dir) {
            Ok(entries) => entries.flatten().map(|e| e.path()).filter(|p| p.extension().and_then(|x| x.to_str()) == Some("jsonl")).collect(),
            Err(_) => Vec::new(),
        }
    };
    let mut matches: Vec<Value> = Vec::new();
    let mut engine = String::from("rust");
    // The cap stops the whole scan, not one file: the history scope walks every session on disk, so a
    // per-file cap would still hand back files x 200 rows for one click.
    let mut truncated = false;
    // A file this pass could not read is counted, because "no matches" and "nothing was searched" are
    // different answers and the screen has to be able to tell them apart.
    let mut unreadable = 0usize;
    // Validate every file before either search engine sees it. A corrupt file is counted and
    // skipped, never searched as a degraded partial transcript.
    let mut searchable = Vec::new();
    for file in &files {
        let id = file.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let valid = safe_id(id).is_some() && read_session_document(file, id).is_ok();
        if valid {
            searchable.push(file.clone());
        } else {
            unreadable += 1;
            crate::log(&state.data_dir, &format!("search: skipping {}: unreadable or corrupt session", file.display()));
        }
    }
    if rg.is_file() {
        engine = String::from("rg");
        for file in &searchable {
            // -F keeps the query literal, which is what the Rust scan below does: as a regex a query
            // like "." matched every line and an unbalanced "[" failed the run with no output at all.
            // --no-filename pins each row to "<line>:<text>", so the loop's own path names the row and
            // a session name that contains a colon cannot shift the parts.
            let output = std::process::Command::new(&rg)
                .arg("-a").arg("-n").arg("-i").arg("-F").arg("--no-filename")
                .arg("--").arg(query.trim())
                .arg(file)
                .output();
            let Ok(out) = output else { unreadable += 1; continue };
            // rg answers 0 when it found something and 1 when the file simply had no match; anything
            // else is a run that failed, so those lines were never searched.
            let rg_code = out.status.code();
            if rg_code.is_none() || rg_code.unwrap_or(0) > 1 { unreadable += 1; continue; }
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let parts: Vec<&str> = line.splitn(2, ':').collect();
                if parts.len() < 2 { continue; }
                if parts[0].is_empty() || !parts[0].chars().all(|c| c.is_ascii_digit()) { continue; }
                matches.push(serde_json::json!({ "file": file.display().to_string(), "line": parts[0], "text": parts[1].trim().chars().take(240).collect::<String>() }));
                if matches.len() >= SEARCH_MATCH_MAX { truncated = true; break; }
            }
            if truncated { break; }
        }
    } else {
        for file in &searchable {
            let Ok(text) = std::fs::read_to_string(file) else { unreadable += 1; continue };
            let mut number = 0usize;
            for line in text.lines() {
                number += 1;
                if line.to_lowercase().contains(&needle) {
                    matches.push(serde_json::json!({ "file": file.display().to_string(), "line": number.to_string(), "text": line.trim().chars().take(240).collect::<String>() }));
                    if matches.len() >= SEARCH_MATCH_MAX { truncated = true; break; }
                }
            }
            if truncated { break; }
        }
    }
    let mut notes: Vec<String> = Vec::new();
    if files.is_empty() {
        notes.push("No session files on disk for that scope yet.".to_string());
    }
    if truncated {
        notes.push(format!("The scan stopped at {SEARCH_MATCH_MAX} rows."));
    }
    if unreadable > 0 {
        let scanned = files.len();
        notes.push(format!("{unreadable} of {scanned} files could not be read, so their lines were not searched."));
    }
    let note: String = notes.join(" ");
    serde_json::json!({
        "matches": matches,
        "engine": engine,
        "scope": scope,
        "files": files.len(),
        "unreadable": unreadable,
        "truncated": truncated,
        "note": note
    })
}


pub(super) fn log_tail(state: &AppState) -> String {
    let path = state.data_dir.join("sidecar").join("worker.err.log");
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    text.lines().rev().take(40).collect::<Vec<&str>>().into_iter().rev().collect::<Vec<&str>>().join("\n")
}

/// The task list this host holds. The board screen and the composer share one list, so it lives on
/// the host beside the sessions instead of in one window's storage.
fn tasks_path(state: &AppState) -> PathBuf {
    state.data_dir.join("tasks.json")
}

/// A task line the board can paint. The canonical shape is id/title/status/note/done;
/// text and done remain as aliases for the composer's older /plan drawer.
const TASK_LINE_MAX: usize = 400;
const TASK_CAP: usize = 40;
const TASK_STATUSES: [&str; 4] = ["running", "waiting", "needs_attention", "done"];

fn task_title(item: &Value) -> String {
    ["title", "name", "text"]
        .iter()
        .find_map(|key| item.get(*key).and_then(|v| v.as_str()))
        .unwrap_or("")
        .trim()
        .to_string()
}

fn task_status(item: &Value) -> Result<String, String> {
    if item.get("done").is_some_and(|value| !value.is_boolean()) {
        return Err(String::from("a task line carried a done flag that was not true or false"));
    }
    let done = item.get("done").and_then(|d| d.as_bool()).unwrap_or(false);
    let status = match item.get("status") {
        Some(Value::String(value)) => value.clone(),
        Some(_) => return Err(String::from("a task line carried a status that was not text")),
        None if done => String::from("done"),
        None => String::from("running"),
    };
    if !TASK_STATUSES.contains(&status.as_str()) {
        return Err(String::from("a task line carried an unknown status"));
    }
    Ok(status)
}

/// Stored frames, cleaned on the way out: legacy text/done rows and rich rows answer the same shape.
pub fn task_list(state: &AppState) -> Vec<Value> {
    let stored = std::fs::read_to_string(tasks_path(state))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let Some(list) = stored.and_then(|v| v.get("tasks").and_then(|l| l.as_array()).cloned()) else { return Vec::new() };
    list
        .iter()
        .enumerate()
        .filter_map(|(index, item)| {
            let title = task_title(item);
            if title.is_empty() || title.len() > TASK_LINE_MAX { return None; }
            let status = task_status(item).ok()?;
            let id = item.get("id").and_then(|v| v.as_str()).filter(|id| !id.is_empty())
                .map(String::from).unwrap_or_else(|| format!("task-{}", index + 1));
            let note = item.get("note").or_else(|| item.get("detail"))
                .and_then(|v| v.as_str()).unwrap_or("").to_string();
            Some(serde_json::json!({
                "id": id,
                "title": title.clone(),
                "text": title,
                "status": status.clone(),
                "note": note,
                "done": status == "done"
            }))
        })
        .collect()
}

/// The board's answer: the list plus counts computed from its canonical statuses.
pub fn tasks(state: &AppState) -> Value {
    let list = task_list(state);
    let count = |status: &str| list.iter().filter(|task| task["status"].as_str() == Some(status)).count();
    serde_json::json!({
        "tasks": list,
        "running": count("running"),
        "waiting": count("waiting"),
        "needs_attention": count("needs_attention"),
        "done": count("done")
    })
}

/// Stores the list. Both the rich board shape and the composer's legacy text/done shape are accepted.
pub(super) fn save_tasks(body: &Value, state: &AppState) -> Reply {
    let Some(list) = body.get("tasks").and_then(|v| v.as_array()) else {
        return refused("the task write carried no task list");
    };
    if list.len() > TASK_CAP {
        return refused(&format!("the task list was longer than {TASK_CAP} lines"));
    }
    let mut clean: Vec<Value> = Vec::new();
    for (index, item) in list.iter().enumerate() {
        let title = task_title(item);
        if title.is_empty() || title.len() > TASK_LINE_MAX {
            return refused("a task line was empty or longer than the board can paint");
        }
        let status = match task_status(item) {
            Ok(status) => status,
            Err(reason) => return refused(&reason),
        };
        let id = match item.get("id") {
            Some(Value::String(value)) if !value.is_empty() && value.len() <= 80 => value.clone(),
            Some(_) => return refused("a task line carried an invalid id"),
            None => format!("task-{}", index + 1),
        };
        let note = item.get("note").or_else(|| item.get("detail"))
            .and_then(|v| v.as_str()).unwrap_or("").to_string();
        clean.push(serde_json::json!({
            "id": id,
            "title": title.clone(),
            "text": title,
            "status": status.clone(),
            "note": note,
            "done": status == "done"
        }));
    }
    let written = serde_json::json!({ "tasks": clean });
    if let Err(why) = atomic_write_file(&tasks_path(state), &written.to_string()) {
        return refused(&format!("the task list could not be written: {why}"));
    }
    ok(tasks(state))
}
/// The alternate answers a turn carries - the versions a person steps through after a regenerate.
/// They are conversation content, so they live beside the sessions, not in the view choices: a version
/// is words, and words belong to the transcript that produced them.
const VERSION_KEYS_CAP: usize = 40;
const VERSION_CAP: usize = 8;
const VERSION_TEXT_MAX: usize = 4000;

fn turn_versions_path(state: &AppState) -> std::path::PathBuf {
    state.data_dir.join("turn_versions.json")
}

/// The store as the version bar reads it. A file that was written by another release, or half-written,
/// answers as an empty store rather than a broken one: the bar paints no versions and a new turn writes
/// a clean file.
pub fn turn_versions(state: &AppState) -> Value {
    let path = turn_versions_path(state);
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let map = parsed.get("versions").and_then(|v| v.as_object()).cloned().unwrap_or_default();
    serde_json::json!({ "versions": map })
}

/// Stores the versions. Every bound the bar paints is checked here rather than clamped, so a write that
/// would overflow the bar names the turn it came from instead of silently dropping an answer.
pub(super) fn save_turn_versions(body: &Value, state: &AppState) -> Reply {
    let Some(map) = body.get("versions").and_then(|v| v.as_object()) else {
        return refused("the version write carried no version map");
    };
    if map.len() > VERSION_KEYS_CAP {
        return refused(&format!("the version map held more than {VERSION_KEYS_CAP} turns"));
    }
    let mut clean = serde_json::Map::new();
    for (key, entry) in map {
        if key.len() > 64 {
            return refused("a version key was longer than the bar can carry");
        }
        let versions = entry.get("versions").and_then(|v| v.as_array());
        let Some(list) = versions else {
            return refused(&format!("the turn \"{key}\" carried no version list"));
        };
        if list.len() > VERSION_CAP {
            return refused(&format!("the turn \"{key}\" held more than {VERSION_CAP} versions"));
        }
        let mut texts: Vec<String> = Vec::new();
        for item in list {
            let Some(text) = item.as_str() else {
                return refused(&format!("the turn \"{key}\" held a version that was not text"));
            };
            if text.is_empty() || text.len() > VERSION_TEXT_MAX {
                return refused(&format!("the turn \"{key}\" held a version the bar cannot paint"));
            }
            texts.push(text.to_string());
        }
        if texts.is_empty() {
            continue;
        }
        let active = entry.get("active").and_then(|v| v.as_u64()).unwrap_or(0);
        if active as usize >= texts.len() {
            return refused(&format!("the turn \"{key}\" pointed at a version it does not have"));
        }
        clean.insert(key.clone(), serde_json::json!({ "versions": texts, "active": active }));
    }
    let written = serde_json::json!({ "versions": clean });
    if let Err(why) = atomic_write_file(&turn_versions_path(state), &written.to_string()) {
        return refused(&format!("the version store could not be written: {why}"));
    }
    ok(turn_versions(state))
}
/// The run-side choices: how deep the model thinks, how it samples, what it refuses, and the stop
/// strings a turn ends on. These are asks the wire carries, not view choices, so they live in their own
/// file - `data\run_settings.json` - beside the engine's launch arguments.
const RUN_LEVELS: [&str; 6] = ["off", "low", "medium", "high", "max", "auto"];
const RUN_MODES: [&str; 3] = ["auto", "manual", "plan"];
/// How much of the machine the loaded worker may take. `max` raises the whole engine tree above
/// normal; `background` gives it a lower priority and a narrower CPU affinity, so a generation can
/// run while the person's own programs stay responsive.
const RUN_PROFILES: [&str; 2] = ["max", "background"];
const RUN_STOP_CAP: usize = 16;
const RUN_STOP_MAX: usize = 120;
const RUN_SYSTEM_MAX: usize = 4000;

fn run_settings_path(state: &AppState) -> std::path::PathBuf {
    state.data_dir.join("run_settings.json")
}

fn read_run_settings(path: &Path) -> Result<Value, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Value::Object(serde_json::Map::new()));
        }
        Err(err) => return Err(format!("{}: {err}", path.display())),
    };
    // A single UTF-8 BOM is accepted; a second BOM remains malformed JSON and fails closed.
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let parsed: Value = serde_json::from_str(text)
        .map_err(|err| format!("{}: malformed run settings: {err}", path.display()))?;
    if !parsed.is_object() {
        return Err(format!("{}: run settings must be a JSON object", path.display()));
    }
    Ok(parsed)
}

/// The choices as the composer reads them. Only NotFound may produce an empty object. An I/O
/// failure, malformed JSON or a non-object JSON value is an explicit error; no caller may turn a
/// corrupt settings file into defaults and then patch it back over the original bytes.
pub fn run_settings(state: &AppState) -> Result<Value, String> {
    read_run_settings(&run_settings_path(state))
}

/// Serializes the in-process mode check with every lazy run-settings write. External OS-process
/// edits remain outside this lock; the atomic writer still protects the file from partial reads.
static RUN_SETTINGS_MODE_GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// The single fail-closed Plan Mode source of truth for API, engine and prompt callers.
pub(crate) fn is_plan_mode_active(data_dir: &Path) -> bool {
    match read_run_settings(&data_dir.join("run_settings.json")) {
        Ok(settings) => settings
            .get("mode")
            .and_then(Value::as_str)
            .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("plan")),
        Err(_) => true,
    }
}

/// Run a synchronous lazy writer only while Build Mode is still active. The read guard remains
/// held for the whole closure, and poison recovery keeps a panicking writer from disabling the gate.
pub(crate) fn with_build_mode_write_gate<T>(data_dir: &Path, f: impl FnOnce() -> T) -> Option<T> {
    let _guard = RUN_SETTINGS_MODE_GATE.read().unwrap_or_else(|e| e.into_inner());
    if is_plan_mode_active(data_dir) {
        return None;
    }
    Some(f())
}

/// The load profile the engine launch must apply. The engine takes a folder rather than the whole
/// app state, so this reads the same file the door writes. Missing settings keep the legacy `max`
/// default; unreadable, malformed, non-object or unknown settings fail closed to `background`
/// instead of silently raising full resources from a corrupt record. The String signature is kept
/// so no engine caller needs a refactor.
pub fn load_profile(data_dir: &std::path::Path) -> String {
    let path = data_dir.join("run_settings.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return "max".to_string(),
        Err(_) => return "background".to_string(),
    };
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let parsed: Value = match serde_json::from_str::<Value>(text) {
        Ok(parsed) if parsed.is_object() => parsed,
        _ => return "background".to_string(),
    };
    match parsed.get("loadProfile") {
        None => "max".to_string(),
        Some(value) => match value.as_str() {
            Some(v) if RUN_PROFILES.contains(&v) => v.to_string(),
            _ => "background".to_string(),
        },
    }
}

/// Stores the run choices. Every bound is refused rather than clamped, so a slider that drifted out of
/// range names the field instead of quietly rewriting a sampling setting the wire would carry.
pub(super) fn save_run_settings(body: &Value, state: &AppState) -> Reply {
    let Some(map) = body.as_object() else {
        return refused("the run write carried no settings object");
    };
    // This is the sole run_settings.json writer. Keep the write guard over the synchronous
    // read-modify-atomic-write; no network I/O or mode-gate reader is called while it is held.
    let _mode_gate = RUN_SETTINGS_MODE_GATE.write().unwrap_or_else(|e| e.into_inner());
    // A mode-only or sampling-only write is a patch, not a replacement of the run record. Start with
    // the host's current record so sibling system and sampling choices survive every selector write.
    // Corrupt/unreadable settings are refused before the atomic writer can touch the original file.
    let mut clean = match run_settings(state) {
        Ok(settings) => match settings.as_object() {
            Some(map) => map.clone(),
            None => return refused("run settings must be a JSON object"),
        },
        Err(why) => return refused(&why),
    };
    for (key, value) in map {
        if value.is_null() && matches!(key.as_str(), "temperature" | "minP" | "topK" | "topP" | "repeatPenalty" | "presencePenalty" | "output") {
            // Null is the Auto spelling: remove the stored override so the next turn omits it and
            // lets the model/generation_config.json default answer. Explicit numeric zero is not null.
            clean.remove(key);
            continue;
        }
        match key.as_str() {
            "thinking" => {
                if !value.as_str().is_some_and(|v| RUN_LEVELS.contains(&v)) {
                    return refused("\"thinking\" was not a thinking level this window offers");
                }
            }
            "mode" => {
                if !value.as_str().is_some_and(|v| RUN_MODES.contains(&v)) {
                    return refused("\"mode\" was not a run mode this window offers");
                }
            }
            "loadProfile" => {
                if !value.as_str().is_some_and(|v| RUN_PROFILES.contains(&v)) {
                    return refused("\"loadProfile\" was not a load profile this app runs");
                }
            }
            "system" => {
                let Some(text) = value.as_str() else {
                    return refused("\"system\" was not text");
                };
                if text.len() > RUN_SYSTEM_MAX {
                    return refused("\"system\" was longer than the wire carries");
                }
            }
            "temperature" => {
                let Some(v) = value.as_f64() else {
                    return refused("\"temperature\" was not a number");
                };
                if !(0.0..=1.0).contains(&v) {
                    return refused("\"temperature\" was outside the range this window paints");
                }
            }
            "minP" => {
                let Some(v) = value.as_f64() else {
                    return refused("\"minP\" was not a number");
                };
                if !(0.0..=0.2).contains(&v) {
                    return refused("\"minP\" was outside the range this window paints");
                }
            }
            "topK" => {
                let Some(v) = value.as_u64() else {
                    return refused("\"topK\" was not a whole number");
                };
                // Zero is an explicit caller override and must survive normalization; values above
                // the painted band are still refused rather than silently rewritten.
                if v > 100 {
                    return refused("\"topK\" was outside the range this window paints");
                }
            }
            // Step 7A: the two sampling asks the run column gained. The bands are the ones the run
            // plate draws, narrowed from the engine's own sampling validation (engine/budget.rs
            // accepts top_p 0.01..1 and repetition_penalty 0..2); a figure outside the plate is a
            // figure no slider paints, so it is refused rather than clamped.
            "topP" => {
                let Some(v) = value.as_f64() else {
                    return refused("\"topP\" was not a number");
                };
                if !(0.01..=1.0).contains(&v) {
                    return refused("\"topP\" was outside the range this window paints");
                }
            }
            "repeatPenalty" => {
                let Some(v) = value.as_f64() else {
                    return refused("\"repeatPenalty\" was not a number");
                };
                if !(0.5..=2.0).contains(&v) {
                    return refused("\"repeatPenalty\" was outside the range this window paints");
                }
            }
            // Stage 9.7c-C4: the presence penalty joins the run plate's sampling asks. The band is
            // the engine's own sampling validation (engine/budget.rs accepts presence_penalty -2..2),
            // so a figure outside the band no slider paints is refused rather than clamped.
            "presencePenalty" => {
                let Some(v) = value.as_f64() else {
                    return refused("\"presencePenalty\" was not a number");
                };
                if !(-2.0..=2.0).contains(&v) {
                    return refused("\"presencePenalty\" was outside the range this window paints");
                }
            }
            "output" => {
                let Some(v) = value.as_u64() else {
                    return refused("\"output\" was not a whole number");
                };
                if v < 1 || v > 65536 {
                    return refused("\"output\" was outside the range this window paints");
                }
            }
            "stop" => {
                let Some(list) = value.as_array() else {
                    return refused("\"stop\" was not a list");
                };
                if list.len() > RUN_STOP_CAP {
                    return refused(&format!("\"stop\" held more than {RUN_STOP_CAP} strings"));
                }
                for item in list {
                    let Some(text) = item.as_str() else {
                        return refused("\"stop\" held a value that was not text");
                    };
                    if text.is_empty() || text.len() > RUN_STOP_MAX {
                        return refused("\"stop\" held a string the composer cannot paint");
                    }
                }
            }
            other => return refused(&format!("this host stores no run choice called \"{other}\"")),
        }
        clean.insert(key.clone(), value.clone());
    }
    if let Err(why) = atomic_write_file(&run_settings_path(state), &serde_json::Value::Object(clean).to_string()) {
        return refused(&format!("the run settings could not be written: {why}"));
    }
    match run_settings(state) {
        Ok(settings) => ok(settings),
        Err(why) => refused(&why),
    }
}

#[cfg(test)]
mod disk_guards {
    use super::{export_session, patch_session_meta, read_session, save_session, search, session_path, sessions, sessions_dir};
    use super::SEARCH_MATCH_MAX;
    use crate::compat::Reply;
    use crate::AppState;
    use serde_json::Value;
    use std::fs::{create_dir_all, remove_dir_all, write};

    /// The cap belongs to the answer, not to the file: the history scope walks every transcript on
    /// disk, so a stop that only left the inner loop would let each file pay its own 200 rows and hand
    /// the board twice the rows it can paint. The fixture writes two chats longer than the cap and asks
    /// for one answer, then reads back what the real search returned.
    #[test]
    fn a_search_answer_stops_at_one_cap_across_every_session_file() {
        let dir = std::env::temp_dir().join(format!("unstrata-search-cap-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(sessions_dir(&state)).expect("sessions folder");
        // Longer than the cap on its own, so a per-file stop would still answer with both files full.
        let rows = (1..300)
            .map(|i| format!("{{\"type\":\"message\",\"role\":\"user\",\"content\":\"needle number {i}\"}}\n"))
            .collect::<Vec<String>>()
            .join("");
        for name in &["cap-one", "cap-two"] {
            let head = serde_json::json!({ "type": "session", "id": name, "title": "Cap fixture", "updatedAt": "1" }).to_string();
            let fixture = format!("{head}\n{rows}");
            write(sessions_dir(&state).join(format!("{name}.jsonl")), &fixture).expect("fixture written");
        }
        let answer = search("needle", "all", None, &state);
        let matches: Vec<Value> = answer["matches"].as_array().cloned().unwrap_or_default();
        assert_eq!(matches.len(), SEARCH_MATCH_MAX, "one cap for the whole scan, not one per file");
        assert_eq!(answer["truncated"].as_bool(), Some(true), "the stop is reported, not hidden");
        assert_eq!(answer["unreadable"].as_u64(), Some(0), "both files were searched");
        let first_row = &matches[0];
        assert!(!first_row["file"].as_str().unwrap_or("").is_empty(), "a row names the file it came from");
        assert!(!first_row["line"].as_str().unwrap_or("").is_empty(), "a row names the line it came from");
        assert!(first_row["text"].as_str().unwrap_or("").contains("needle number"), "a row carries the matched text");
        let _ = remove_dir_all(&dir);
    }

    /// A malformed middle row is an explicit read error. GET is side-effect-free: the original bytes
    /// remain intact and no `.corrupt` backup is created as a side effect of reading.
    #[test]
    fn a_corrupt_row_is_an_error_and_leaves_bytes_untouched() {
        let dir = std::env::temp_dir().join(format!("unstrata-mid-row-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(sessions_dir(&state)).expect("sessions folder");
        let head = serde_json::json!({ "type": "session", "id": "chat-mid", "title": "Middle cut", "updatedAt": "1" }).to_string();
        let good_one = serde_json::json!({ "type": "message", "role": "user", "content": "before the break" }).to_string();
        let good_two = serde_json::json!({ "type": "message", "role": "assistant", "content": "after the break" }).to_string();
        let half_row = "{\"type\":\"message\",\"role\":\"assistant\",\"content\":\"half a row";
        let fixture = format!("{head}\n{good_one}\n{half_row}\n{good_two}\n");
        let path = session_path(&state, "chat-mid").expect("valid test id");
        write(&path, &fixture).expect("fixture written");
        assert!(read_session(&state, "chat-mid").is_err(), "a malformed row is not a partial read");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), fixture, "GET changed no bytes");
        assert!(!path.with_extension("jsonl.corrupt").exists(), "GET created no backup");
        let _ = remove_dir_all(&dir);
    }

    /// A turn's role is text that came off disk, and the html export writes it inside an attribute. An
    /// unescaped quote there closes that attribute and opens one of the exporter's own, so both the role
    /// and the body of a turn have to leave their quotes and brackets as entities.
    #[test]
    fn an_export_never_lets_a_turn_role_open_an_attribute() {
        let dir = std::env::temp_dir().join(format!("unstrata-role-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(sessions_dir(&state)).expect("sessions folder");
        let _ = save_session(
            serde_json::json!({
                "id": "chat-role",
                "title": "A role with quotes",
                "messages": [{ "role": "user\" onclick=\"boom", "content": "text with \"quotes\" and <tags>" }]
            }),
            &state,
        );
        let payload = match export_session(&state, "chat-role", "html") {
            Reply::Json(found, _) => found,
            _ => panic!("an html export carries a json envelope"),
        };
        assert_eq!(payload["ok"].as_bool(), Some(true), "the export answers with its envelope");
        let body_text = payload["body"].as_str().unwrap_or("");
        assert!(body_text.contains("data-role=\"user&quot; onclick=&quot;boom\""), "the role cannot close its own attribute");
        assert!(!body_text.contains("\" onclick=\""), "no attribute of the exporter's own is opened by the role");
        assert!(body_text.contains("&quot;quotes&quot;"), "the turn text keeps its quotes escaped");
        assert!(body_text.contains("&lt;tags&gt;"), "a tag in the text stays text");
        let _ = remove_dir_all(&dir);
    }

    /// Step 6 promises that a transcript written before the meta fields exist still opens, still
    /// lists, and answers with honest zero values - no migration, no rewrite on read. The fixture
    /// is written byte-for-byte the way the pre-Step-6 save path wrote it.
    #[test]
    fn a_session_written_before_the_meta_fields_still_opens_and_lists_clean() {
        let dir = std::env::temp_dir().join(format!("unstrata-meta-read-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(sessions_dir(&state)).expect("sessions folder");
        let head = "{\"type\":\"session\",\"id\":\"chat-old\",\"title\":\"Old layout\",\"createdAt\":\"2026-01-01T00:00:00.000Z\",\"updatedAt\":\"2026-01-02T00:00:00.000Z\"}";
        let first = "{\"type\":\"message\",\"role\":\"user\",\"content\":\"asked before the step\",\"at\":\"2026-01-02T00:00:00.000Z\"}";
        let second = "{\"type\":\"message\",\"role\":\"assistant\",\"content\":\"answered before the step\",\"tokensOut\":12,\"at\":\"2026-01-02T00:00:01.000Z\"}";
        write(session_path(&state, "chat-old").expect("valid test id"), format!("{head}\n{first}\n{second}\n")).expect("fixture written");
        let session = read_session(&state, "chat-old").expect("the old file still opens").expect("the old file exists");
        assert_eq!(session["meta"]["pinned"].as_bool(), Some(false), "a missing pin flag reads as not pinned");
        assert!(session["meta"]["category"].is_null(), "a missing category reads as none");
        assert_eq!(session["meta"]["token_count"].as_u64(), Some(12), "the token count falls back to the rows' own sums");
        let listing = sessions(&state);
        let row = listing["sessions"].as_array().expect("a list").iter().find(|r| r["id"] == "chat-old").expect("the old chat is listed");
        assert_eq!(row["tokenCount"].as_u64(), Some(12), "the list counts tokens from the rows");
        assert_eq!(row["pinned"].as_bool(), Some(false), "the list pins nothing it was not told to");
        assert_eq!(row["title"].as_str(), Some("Old layout"), "the title is unchanged");
        // The read must not have rewritten the file: the header line is still the pre-step bytes.
        let raw = std::fs::read_to_string(session_path(&state, "chat-old").expect("valid test id")).expect("still on disk");
        assert!(raw.starts_with(head), "reading an old transcript does not rewrite it");
        let _ = remove_dir_all(&dir);
    }

    /// The `...` menu moves one field at a time through `PATCH /api/sessions/{id}/meta`. Only the
    /// header line may change: the message rows leave byte for byte, and a custom title lands in
    /// `title` as well so every existing reader shows the typed name.
    #[test]
    fn moving_one_meta_field_rewrites_only_the_header_line() {
        let dir = std::env::temp_dir().join(format!("unstrata-meta-move-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(sessions_dir(&state)).expect("sessions folder");
        let head = "{\"type\":\"session\",\"id\":\"chat-move\",\"title\":\"Plain chat\",\"createdAt\":\"2026-01-01T00:00:00.000Z\",\"updatedAt\":\"2026-01-02T00:00:00.000Z\"}";
        let first = "{\"type\":\"message\",\"role\":\"user\",\"content\":\"the first turn\",\"at\":\"2026-01-02T00:00:00.000Z\"}";
        write(session_path(&state, "chat-move").expect("valid test id"), format!("{head}\n{first}\n")).expect("fixture written");
        let answer = match patch_session_meta("chat-move", serde_json::json!({ "pinned": true, "category": "Research", "custom_title": "Kept notes" }), &state) {
            Reply::Json(found, _) => found,
            _ => panic!("a meta write answers with its envelope"),
        };
        assert_eq!(answer["ok"].as_bool(), Some(true), "the move is reported");
        assert_eq!(answer["meta"]["pinned"].as_bool(), Some(true), "the answer carries the moved field");
        let raw = std::fs::read_to_string(session_path(&state, "chat-move").expect("valid test id")).expect("still on disk");
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines[1], first, "the message row is byte-for-byte untouched");
        let header: Value = serde_json::from_str(lines[0]).expect("the header still parses");
        assert_eq!(header["createdAt"].as_str(), Some("2026-01-01T00:00:00.000Z"), "the born clock survives the move");
        assert_eq!(header["category"].as_str(), Some("Research"), "the chat is filed");
        assert_eq!(header["pinned"].as_bool(), Some(true), "the chat is pinned");
        assert_eq!(header["title"].as_str(), Some("Kept notes"), "the typed name lands in title too");
        // Clearing comes back through the same door: null removes the field, the rest stays.
        match patch_session_meta("chat-move", serde_json::json!({ "category": null }), &state) {
            Reply::Json(found, _) => assert!(found["meta"]["category"].is_null(), "null clears the category"),
            _ => panic!("a meta clear answers with its envelope"),
        }
        let raw = std::fs::read_to_string(session_path(&state, "chat-move").expect("valid test id")).expect("still on disk");
        let header: Value = serde_json::from_str(raw.lines().next().unwrap_or("")).expect("the header parses");
        assert!(header.get("category").is_none(), "a cleared field leaves the file, not a null stub");
        assert_eq!(header["pinned"].as_bool(), Some(true), "the pin stayed through the clear");
        let _ = remove_dir_all(&dir);
    }

    /// A save must not erase the person's own marks: pin, folder and custom title survive a new
    /// turn, a token count the body does not name is summed from the rows, and a smuggled
    /// category name is refused with the file left exactly as it was.
    #[test]
    fn a_save_carries_the_stored_meta_and_refuses_a_smuggled_category() {
        let dir = std::env::temp_dir().join(format!("unstrata-meta-keep-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(sessions_dir(&state)).expect("sessions folder");
        match save_session(serde_json::json!({ "id": "chat-keep", "title": "Working chat", "messages": [{ "role": "user", "content": "one", "tokensOut": 3 }] }), &state) {
            Reply::Json(found, _) => assert_eq!(found["written"].as_bool(), Some(true), "the first save lands"),
            _ => panic!("a save answers with its envelope"),
        }
        match patch_session_meta("chat-keep", serde_json::json!({ "pinned": true, "category": "Notes" }), &state) {
            Reply::Json(found, _) => assert_eq!(found["ok"].as_bool(), Some(true), "the marks are set"),
            _ => panic!("a meta write answers with its envelope"),
        }
        // The next turn arrives with no meta of its own - the marks have to ride along.
        match save_session(serde_json::json!({ "id": "chat-keep", "title": "Working chat", "messages": [
            { "role": "user", "content": "one", "tokensOut": 3 },
            { "role": "assistant", "content": "two", "tokensOut": 9 }
        ] }), &state) {
            Reply::Json(found, _) => {
                assert_eq!(found["written"].as_bool(), Some(true), "the second save lands");
                assert_eq!(found["meta"]["pinned"].as_bool(), Some(true), "the pin survived the save");
                assert_eq!(found["meta"]["category"].as_str(), Some("Notes"), "the folder survived the save");
                assert_eq!(found["meta"]["token_count"].as_u64(), Some(12), "the count is the rows' own sum");
            }
            _ => panic!("a save answers with its envelope"),
        }
        // A category name that could escape the index is refused, and the file keeps its bytes.
        let before = std::fs::read_to_string(session_path(&state, "chat-keep").expect("valid test id")).expect("on disk");
        match patch_session_meta("chat-keep", serde_json::json!({ "category": "..\\outside" }), &state) {
            Reply::Json(found, _) => {
                assert_ne!(found["ok"].as_bool(), Some(true), "the smuggled name is refused");
            }
            _ => panic!("a refused write still answers with its json envelope"),
        }
        let after = std::fs::read_to_string(session_path(&state, "chat-keep").expect("valid test id")).expect("still on disk");
        assert_eq!(before, after, "a refused meta write leaves the file exactly as it was");
        let _ = remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod run_settings_tests {
    use super::{run_settings, save_run_settings};
    use crate::compat::Reply;
    use crate::AppState;

    #[test]
    fn mode_only_write_preserves_sibling_run_settings() {
        let dir = std::env::temp_dir().join(format!("unstrata-w21-run-merge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data")).expect("data folder");
        let state = AppState::new(dir.clone(), dir.join("data"));
        std::fs::write(
            dir.join("data").join("run_settings.json"),
            r#"{"system":"keep me","temperature":0.2,"output":123}"#,
        )
        .expect("existing run record");
        match save_run_settings(&serde_json::json!({"mode":"plan"}), &state) {
            Reply::Json(answer, status) => {
                assert_eq!(status, hyper::StatusCode::OK, "{answer}");
                let saved = run_settings(&state).expect("valid run settings");
                assert_eq!(saved["mode"].as_str(), Some("plan"));
                assert_eq!(saved["system"].as_str(), Some("keep me"), "System prompt survives a mode-only write");
                assert_eq!(saved["temperature"].as_f64(), Some(0.2), "sampling sibling survives");
                assert_eq!(saved["output"].as_u64(), Some(123), "output sibling survives");
            }
            _ => panic!("run settings write answers with JSON"),
        }
        match save_run_settings(&serde_json::json!({"temperature":null}), &state) {
            Reply::Json(answer, status) => {
                assert_eq!(status, hyper::StatusCode::OK, "{answer}");
                let saved = run_settings(&state).expect("valid run settings");
                assert!(saved.get("temperature").is_none(), "Auto/null removes only the sampling override");
                assert_eq!(saved["system"].as_str(), Some("keep me"));
                assert_eq!(saved["mode"].as_str(), Some("plan"));
                assert_eq!(saved["output"].as_u64(), Some(123));
            }
            _ => panic!("run settings write answers with JSON"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn single_bom_run_settings_parse_and_save_without_a_bom() {
        let dir = std::env::temp_dir().join(format!("unstrata-batch2b1b-bom-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data")).expect("data folder");
        let state = AppState::new(dir.clone(), dir.join("data"));
        let path = dir.join("data").join("run_settings.json");
        let mut plan = vec![0xEF, 0xBB, 0xBF];
        plan.extend_from_slice(br#"{"mode":"plan","system":"keep"}"#);
        std::fs::write(&path, plan).expect("BOM plan fixture");
        assert!(super::is_plan_mode_active(&dir.join("data")));
        assert_eq!(run_settings(&state).expect("single BOM")["system"].as_str(), Some("keep"));
        match save_run_settings(&serde_json::json!({"temperature":0.2}), &state) {
            Reply::Json(_, status) => assert_eq!(status, hyper::StatusCode::OK),
            _ => panic!("run settings write answers with JSON"),
        }
        let saved = std::fs::read_to_string(&path).expect("saved settings");
        assert!(!saved.starts_with('\u{feff}'));
        let saved: serde_json::Value = serde_json::from_str(&saved).expect("clean saved JSON");
        assert_eq!(saved["mode"].as_str(), Some("plan"));
        assert_eq!(saved["system"].as_str(), Some("keep"));
        assert_eq!(saved["temperature"].as_f64(), Some(0.2));

        let mut manual = vec![0xEF, 0xBB, 0xBF];
        manual.extend_from_slice(br#"{"mode":"manual","loadProfile":"background"}"#);
        std::fs::write(&path, manual).expect("BOM manual fixture");
        assert!(!super::is_plan_mode_active(&dir.join("data")));
        assert_eq!(super::load_profile(&dir.join("data")), "background");

        let mut double = vec![0xEF, 0xBB, 0xBF, 0xEF, 0xBB, 0xBF];
        double.extend_from_slice(br#"{"mode":"plan"}"#);
        std::fs::write(&path, double).expect("double BOM fixture");
        let before = std::fs::read(&path).expect("double BOM bytes");
        assert!(run_settings(&state).is_err());
        assert!(super::is_plan_mode_active(&dir.join("data")));
        match save_run_settings(&serde_json::json!({"mode":"auto"}), &state) {
            Reply::Json(_, status) => assert_eq!(status, hyper::StatusCode::BAD_REQUEST),
            _ => panic!("run settings write answers with JSON"),
        }
        assert_eq!(std::fs::read(&path).expect("unchanged bytes"), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mode_write_gate_serializes_lazy_writers_and_suppresses_plan_writes() {
        let dir = std::env::temp_dir().join(format!("unstrata-batch2b1c-gate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let data = dir.join("data");
        let exe = dir.join("Release");
        std::fs::create_dir_all(&data).expect("gate data folder");
        let state = std::sync::Arc::new(AppState::new(exe.clone(), data.clone()));
        let settings = data.join("run_settings.json");
        std::fs::write(&settings, br#"{"mode":"auto"}"#).expect("Build settings");
        let config = data.join("engine_config.json");
        std::fs::write(&config, serde_json::json!({
            "engineMode": "embedded",
            "model_path": data.join("missing.gguf").display().to_string(),
            "args": []
        }).to_string()).expect("ghost config");
        let directive = data.join(crate::api::prompt::SYSTEM_DIRECTIVE_FILE);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut handles = Vec::new();
        {
            let state = state.clone();
            let tx = tx.clone();
            handles.push(std::thread::spawn(move || {
                let _ = save_run_settings(&serde_json::json!({"temperature":0.2}), &state);
                tx.send(()).expect("save result");
            }));
        }
        {
            let state = state.clone();
            let tx = tx.clone();
            handles.push(std::thread::spawn(move || {
                let _ = crate::api::prompt::system_directive(&state);
                tx.send(()).expect("directive result");
            }));
        }
        {
            let exe = exe.clone();
            let data = data.clone();
            let tx = tx.clone();
            handles.push(std::thread::spawn(move || {
                let _ = crate::engine::run_config(&exe, &data);
                tx.send(()).expect("config result");
            }));
        }
        {
            let exe = exe.clone();
            let data = data.clone();
            let tx = tx.clone();
            handles.push(std::thread::spawn(move || {
                let _ = crate::engine::purge_ghost_model(&exe, &data);
                tx.send(()).expect("purge result");
            }));
        }
        for _ in 0..4 {
            rx.recv_timeout(std::time::Duration::from_secs(15)).expect("mode gate deadlocked");
        }
        for handle in handles {
            handle.join().expect("writer thread");
        }
        assert!(directive.exists(), "Build Mode created the lazy directive");
        assert_eq!(run_settings(&state).expect("saved settings")["temperature"].as_f64(), Some(0.2));

        std::fs::write(&settings, br#"{"mode":"plan"}"#).expect("Plan settings");
        let marker = data.join("gate-marker.txt");
        assert!(super::with_build_mode_write_gate(&data, || {
            std::fs::write(&marker, "suppressed").expect("marker write");
        }).is_none());
        assert!(!marker.exists(), "Plan Mode suppressed the gated write");
        let _ = std::fs::remove_file(&directive);
        assert_eq!(crate::api::prompt::system_directive(&state), crate::api::prompt::DEFAULT_SYSTEM_DIRECTIVE);
        assert!(!directive.exists(), "Plan Mode did not recreate the directive");

        std::fs::write(&settings, br#"{"mode":"auto"}"#).expect("Build settings again");
        assert!(super::with_build_mode_write_gate(&data, || {
            std::fs::write(&marker, "allowed").expect("marker write");
        }).is_some());
        assert!(marker.exists(), "Build Mode allowed the gated write");

        std::fs::write(&settings, br#"{"mode":"plan"}"#).expect("Plan settings again");
        std::fs::write(&config, b"{ definitely not json").expect("corrupt config");
        let (_, cfg) = crate::engine::run_config(&exe, &data).expect("in-memory default");
        assert_eq!(cfg, crate::engine::default_launch_config());
        let corrupt_backups = std::fs::read_dir(&data).expect("data entries").flatten().filter(|entry| {
            entry.file_name().to_string_lossy().starts_with("engine_config.json.corrupt.")
        }).count();
        assert_eq!(corrupt_backups, 0, "Plan Mode created no corrupt backup");
        assert!(crate::engine::purge_ghost_model(&exe, &data).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod pass2_storage_tests {
    use super::{decode_session_id, delete_session, patch_session_meta, read_session, rename_session, run_settings, save_run_settings, save_session, safe_id, session_path, sessions};
    use crate::compat::{handle_prefixed, Reply};
    use crate::AppState;
    use hyper::StatusCode;
    use serde_json::Value;
    use std::path::PathBuf;

    fn temp_state(label: &str) -> (AppState, PathBuf) {
        let dir = std::env::temp_dir().join(format!("unstrata-pass2-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data")).expect("isolated data directory");
        let state = AppState::new(dir.clone(), dir.join("data"));
        (state, dir)
    }

    fn fixture(state: &AppState, id: &str, bytes: &[u8]) -> PathBuf {
        let path = session_path(state, id).expect("valid fixture id");
        std::fs::create_dir_all(path.parent().expect("sessions parent")).expect("sessions folder");
        std::fs::write(&path, bytes).expect("fixture bytes");
        path
    }

    fn assert_bad_request(reply: Option<Reply>) {
        match reply {
            Some(Reply::Json(_, status)) => assert_eq!(status, StatusCode::BAD_REQUEST),
            _ => panic!("invalid session id must answer HTTP 400"),
        }
    }

    #[test]
    fn n21_ids_decode_once_and_fail_closed_at_routes() {
        for bad in ["a/b", "a\\b", "a b", "../x", "CON", "NUL.jsonl", "a%2Fb", "%2E%2E", "a%252Fb", "%2561", "a?b", "a*b"] {
            assert!(safe_id(bad).is_none(), "invalid id accepted: {bad}");
        }
        let valid = ["abc-123", "abc_123", "1764000000000"];
        let (valid_state, valid_dir) = temp_state("n21-valid");
        let paths: Vec<PathBuf> = valid.iter().map(|id| session_path(&valid_state, id).expect("valid id")).collect();
        assert_eq!(paths.len(), 3);
        assert_ne!(paths[0], paths[1]);
        let _ = std::fs::remove_dir_all(&valid_dir);
        for (raw, decoded) in [("a%2Fb", "a/b"), ("%2E%2E", ".."), ("a%252Fb", "a%2Fb"), ("%2561", "%61")] {
            assert_eq!(decode_session_id(raw).as_deref(), Ok(decoded));
            assert!(safe_id(decoded).is_none(), "decoded collision accepted: {raw}");
        }
        assert!(decode_session_id("%FF").is_err(), "invalid UTF-8 must not be lossy");

        let (state, dir) = temp_state("n21-routes");
        for raw in ["a/b", "a%2Fb", "%2E%2E", "a%252Fb", "%2561", "%FF"] {
            assert_bad_request(handle_prefixed("GET", &format!("/api/sessions/{raw}"), Value::Null, &state));
        }
        assert_bad_request(handle_prefixed("PATCH", "/api/sessions/%FF/title", serde_json::json!({"title":"x"}), &state));
        assert_bad_request(Some(save_session(serde_json::json!({"id":"a b", "messages":[{"role":"user","content":"x"}]}), &state)));
        assert_bad_request(handle_prefixed("DELETE", "/api/sessions/CON", Value::Null, &state));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn n21_reserved_devices_and_trailing_characters_are_covered() {
        let stems = [
            "CON", "PRN", "AUX", "NUL",
            "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
            "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
        ];
        for stem in stems {
            for id in [stem.to_string(), stem.to_ascii_lowercase(), format!("{stem}.jsonl"), format!("{}.txt", stem.to_ascii_lowercase())] {
                assert!(safe_id(&id).is_none(), "reserved device id accepted: {id}");
            }
        }
        for id in ["abc.", "abc ", "abc. ", "abc\t", "abc\n"] {
            assert!(safe_id(id).is_none(), "trailing/control character accepted: {id:?}");
        }
    }

    #[test]
    fn n22_invalid_utf8_read_has_zero_disk_writes() {
        let (state, dir) = temp_state("n22-utf8");
        let path = fixture(&state, "bad-utf8", b"{\"type\":\"session\",\"id\":\"bad-utf8\"}\n\xff");
        let before = std::fs::read(&path).expect("original bytes");
        assert!(read_session(&state, "bad-utf8").is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(!path.with_extension("jsonl.corrupt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn n23_missing_is_default_but_corrupt_settings_are_never_patched() {
        let (state, dir) = temp_state("n23-settings");
        assert_eq!(run_settings(&state).expect("missing settings"), serde_json::json!({}));
        assert!(!crate::api::tools::plan_mode_active(&state), "a missing store is Build mode");
        let path = dir.join("data").join("run_settings.json");
        for corrupt in ["not json", "[]"] {
            std::fs::write(&path, corrupt).expect("corrupt fixture");
            assert!(run_settings(&state).is_err(), "corrupt settings accepted: {corrupt}");
            assert!(crate::api::tools::plan_mode_active(&state), "corrupt settings must fail Plan Mode closed");
            assert_eq!(super::load_profile(&dir.join("data")), "background", "engine resources fail closed too");
            let before = std::fs::read(&path).unwrap();
            match save_run_settings(&serde_json::json!({"mode":"plan"}), &state) {
                Reply::Json(_, status) => assert_eq!(status, StatusCode::BAD_REQUEST),
                _ => panic!("run settings patch must answer JSON"),
            }
            assert_eq!(std::fs::read(&path).unwrap(), before, "corrupt settings were overwritten");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn n24_bad_headers_block_writes_and_listing_is_isolated() {
        let (state, dir) = temp_state("n24-list");
        let bad = fixture(&state, "bad-header", b"not json\n{\"role\":\"user\",\"content\":\"x\"}\n");
        let before = std::fs::read(&bad).unwrap();
        assert!(read_session(&state, "bad-header").is_err());
        match save_session(serde_json::json!({"id":"bad-header", "messages":[{"role":"user","content":"new"}]}), &state) {
            Reply::Json(_, status) => assert_eq!(status, StatusCode::BAD_REQUEST),
            _ => panic!("corrupt header save must answer JSON"),
        }
        assert_eq!(std::fs::read(&bad).unwrap(), before, "corrupt header was overwritten");

        let good = fixture(&state, "good", b"{\"type\":\"session\",\"id\":\"good\",\"title\":\"Good\",\"updatedAt\":\"1\"}\n{\"role\":\"user\",\"content\":\"ok\"}\n");
        let other = fixture(&state, "abc_123", b"{\"type\":\"session\",\"id\":\"abc_123\",\"title\":\"Other\",\"updatedAt\":\"2\"}\n{\"role\":\"user\",\"content\":\"ok\"}\n");
        let invalid = dir.join("data").join("sessions").join("invalid-utf8.jsonl");
        std::fs::write(&invalid, b"\xff\xfe").unwrap();
        let invalid_before = std::fs::read(&invalid).unwrap();
        let listed = sessions(&state);
        let ids: Vec<&str> = listed["sessions"].as_array().unwrap().iter().filter_map(|row| row["id"].as_str()).collect();
        assert!(ids.contains(&"good") && ids.contains(&"abc_123"), "valid chats must remain listed: {ids:?}");
        assert!(!ids.contains(&"bad-header") && !ids.contains(&"invalid-utf8"));
        assert_eq!(std::fs::read(&bad).unwrap(), before);
        assert_eq!(std::fs::read(&invalid).unwrap(), invalid_before);
        assert!(good.is_file() && other.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn n22_corrupt_save_and_metadata_refuse_but_delete_still_works() {
        let (state, dir) = temp_state("n22-delete");
        let path = fixture(&state, "bad-header", b"not json\n{\"role\":\"user\",\"content\":\"x\"}\n");
        let before = std::fs::read(&path).unwrap();
        for reply in [
            save_session(serde_json::json!({"id":"bad-header", "messages":[{"role":"user","content":"new"}]}), &state),
            rename_session("bad-header", serde_json::json!({"title":"new"}), &state),
            patch_session_meta("bad-header", serde_json::json!({"pinned":true}), &state),
        ] {
            match reply {
                Reply::Json(_, status) => assert_eq!(status, StatusCode::BAD_REQUEST),
                _ => panic!("corrupt write must answer JSON"),
            }
            assert_eq!(std::fs::read(&path).unwrap(), before, "corrupt file was overwritten");
        }
        match delete_session("bad-header", &state) {
            Reply::Json(answer, status) => {
                assert_eq!(status, StatusCode::OK);
                assert_eq!(answer["deleted"].as_bool(), Some(true));
            }
            _ => panic!("delete must answer JSON"),
        }
        assert!(!path.exists(), "intentional delete did not remove the corrupt file");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
