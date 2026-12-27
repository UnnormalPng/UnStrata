//! Stage 3: the persistent module and outgoing-MCP registry.
//!
//! The registry is a user-data file, not a release manifest. Discovery never writes it: a GET can
//! show an implicit available module, but only an explicit state or MCP mutation persists a row.
//! Removed rows are tombstones. They survive release-file updates because discovery consults this
//! file before a modular tool can be advertised or run.

use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[cfg(not(windows))]
use std::process::Stdio;

pub(crate) const MODULES_STATE_FILE: &str = "modules-state.json";
pub(crate) const REGISTRY_VERSION: u32 = 1;
pub(crate) const CORE_TOOLS_ID: &str = "core.tools";
pub(crate) const FFMPEG_ID: &str = "optional.ffmpeg";
pub(crate) const UV_PYTHON_ID: &str = "optional.uv-python";
pub(crate) const MCP_PREFIX: &str = "mcp.";
pub(crate) const MAX_MCP_NAME_CHARS: usize = 128;
pub(crate) const MAX_MCP_ARGS: usize = 64;
pub(crate) const MAX_MCP_ARG_CHARS: usize = 4_000;
pub(crate) const MAX_MCP_ENV_KEYS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ModuleState {
    Available,
    Installed,
    Disabled,
    Removed,
}

impl ModuleState {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            ModuleState::Available => "available",
            ModuleState::Installed => "installed",
            ModuleState::Disabled => "disabled",
            ModuleState::Removed => "removed",
        }
    }

    pub(crate) fn enabled(self) -> bool {
        matches!(self, ModuleState::Available | ModuleState::Installed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ModuleKind {
    Builtin,
    Runtime,
    Mcp,
}

impl ModuleKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            ModuleKind::Builtin => "builtin",
            ModuleKind::Runtime => "runtime",
            ModuleKind::Mcp => "mcp",
        }
    }
}

/// One stable registry row. MCP configuration lives on the same row as its lifecycle state, so a
/// tombstone cannot be separated from the command or URL it belongs to. `env_keys` contains names
/// only; this struct intentionally has no environment-value field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ModuleRecord {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) kind: ModuleKind,
    pub(crate) state: ModuleState,
    #[serde(default)]
    pub(crate) version: String,
    #[serde(default)]
    pub(crate) provenance: Option<Value>,
    #[serde(default)]
    pub(crate) updated_at: u64,
    #[serde(default)]
    pub(crate) reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) transport: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) command: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) args: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) env_keys: Vec<String>,
}

impl ModuleRecord {
    pub(crate) fn new(id: &str, name: &str, kind: ModuleKind, state: ModuleState) -> Self {
        ModuleRecord {
            id: id.to_string(),
            name: name.to_string(),
            kind,
            state,
            version: String::new(),
            provenance: Some(serde_json::json!({ "source": kind.as_str() })),
            updated_at: 0,
            reason: None,
            transport: None,
            url: None,
            command: None,
            args: Vec::new(),
            env_keys: Vec::new(),
        }
    }

    pub(crate) fn view(&self) -> Value {
        let mut value = serde_json::json!({
            "id": self.id,
            "name": self.name,
            "kind": self.kind.as_str(),
            "state": self.state.as_str(),
            "enabled": self.state.enabled(),
            "version": self.version,
            "provenance": self.provenance,
            "updated_at": self.updated_at,
            "reason": self.reason,
            "tombstone": self.state == ModuleState::Removed,
        });
        if let Some(transport) = &self.transport {
            value["transport"] = Value::String(transport.clone());
        }
        if let Some(url) = &self.url {
            value["url"] = Value::String(url.clone());
        }
        if let Some(command) = &self.command {
            value["command"] = Value::String(command.clone());
        }
        if !self.args.is_empty() {
            value["args"] = Value::Array(self.args.iter().cloned().map(Value::String).collect());
        }
        if !self.env_keys.is_empty() {
            value["envKeys"] = Value::Array(self.env_keys.iter().cloned().map(Value::String).collect());
        }
        value
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Registry {
    #[serde(default = "registry_version")]
    pub(crate) version: u32,
    #[serde(default)]
    pub(crate) modules: BTreeMap<String, ModuleRecord>,
}

fn registry_version() -> u32 {
    REGISTRY_VERSION
}

impl Default for Registry {
    fn default() -> Self {
        Registry { version: REGISTRY_VERSION, modules: BTreeMap::new() }
    }
}

pub(crate) fn state_path(data_dir: &Path) -> PathBuf {
    data_dir.join(MODULES_STATE_FILE)
}

/// Strict loading is used by execution and mutation doors so a damaged tombstone cannot resurrect a
/// disabled module. The lenient view used by startup and GET handlers falls back to defaults for a
/// missing or corrupt JSON document.
fn load_strict(data_dir: &Path) -> Result<Registry, String> {
    let path = state_path(data_dir);
    let raw = match std::fs::read(&path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Registry::default()),
        Err(err) => return Err(format!("the module registry could not be read: {err}")),
    };
    let registry: Registry = serde_json::from_slice(&raw)
        .map_err(|err| format!("the module registry is not valid JSON: {err}"))?;
    if registry.version != REGISTRY_VERSION {
        return Err(format!("the module registry version {} is not supported", registry.version));
    }
    for (key, record) in &registry.modules {
        if key != &record.id {
            return Err(format!("the module registry key {key:?} does not match its row id"));
        }
    }
    Ok(registry)
}

pub(crate) fn load(data_dir: &Path) -> Result<Registry, String> {
    match load_strict(data_dir) {
        Ok(registry) => Ok(registry),
        Err(reason) => {
            let path = state_path(data_dir);
            match std::fs::read(&path) {
                Ok(_) => Ok(Registry::default()),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Registry::default()),
                Err(_) => Err(reason),
            }
        }
    }
}

static REGISTRY_TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Atomic temp-and-rename persistence. Every writer uses a unique sibling temporary file, syncs it,
/// and retries only the transient Windows sharing errors during the bounded rename window.
#[cfg(test)]
pub(crate) fn save(data_dir: &Path, registry: &Registry) -> Result<(), String> {
    let _guard = REGISTRY_WRITE_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    save_inner(data_dir, registry)
}

fn save_inner(data_dir: &Path, registry: &Registry) -> Result<(), String> {
    std::fs::create_dir_all(data_dir).map_err(|err| format!("the data folder could not be created: {err}"))?;
    let path = state_path(data_dir);
    let serial = REGISTRY_TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp = data_dir.join(format!("{MODULES_STATE_FILE}.{}.{serial}.tmp", std::process::id()));
    let written = std::fs::File::create(&temp).and_then(|mut file| {
        serde_json::to_writer_pretty(&mut file, registry).map_err(|err| std::io::Error::new(std::io::ErrorKind::Other, err))?;
        file.sync_all()
    });
    if let Err(err) = written {
        let _ = std::fs::remove_file(&temp);
        return Err(format!("the module registry could not be written: {err}"));
    }
    rename_with_retry(&temp, &path)
}

fn rename_with_retry(temp: &Path, path: &Path) -> Result<(), String> {
    for attempt in 0..5u32 {
        match std::fs::rename(temp, path) {
            Ok(()) => return Ok(()),
            Err(err) => {
                let transient_windows = cfg!(target_os = "windows") && matches!(err.raw_os_error(), Some(5) | Some(32));
                if !transient_windows || attempt == 4 {
                    let _ = std::fs::remove_file(temp);
                    return Err(format!("the module registry could not be stored: {err}"));
                }
                std::thread::sleep(std::time::Duration::from_millis(10 * (attempt + 1) as u64));
            }
        }
    }
    Err(String::from("the module registry rename retry window ended"))
}

pub(crate) fn record(data_dir: &Path, id: &str) -> Result<Option<ModuleRecord>, String> {
    Ok(load_strict(data_dir)?.modules.get(id).cloned())
}

static REGISTRY_WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn put(data_dir: &Path, mut record: ModuleRecord) -> Result<ModuleRecord, String> {
    let _guard = REGISTRY_WRITE_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    record.updated_at = super::now_ms();
    let mut registry = load_strict(data_dir)?;
    registry.modules.insert(record.id.clone(), record.clone());
    save_inner(data_dir, &registry)?;
    Ok(record)
}

pub(crate) fn mcp_module_id(id: &str) -> String {
    format!("{MCP_PREFIX}{id}")
}

pub(crate) fn mcp_id_is_safe(id: &str) -> bool {
    super::modular_tools::id_is_safe(id)
}

pub(crate) fn runtime_id_known(id: &str) -> bool {
    id == FFMPEG_ID || id == UV_PYTHON_ID
}

/// Accept the short names in API requests while always persisting the canonical optional.* ids.
pub(crate) fn normalize_runtime_id(id: &str) -> Option<&'static str> {
    match id {
        "ffmpeg" | FFMPEG_ID => Some(FFMPEG_ID),
        "uv-python" | UV_PYTHON_ID => Some(UV_PYTHON_ID),
        _ => None,
    }
}

pub(crate) fn runtime_name(id: &str) -> &'static str {
    match id {
        FFMPEG_ID => "FFmpeg",
        UV_PYTHON_ID => "Isolated uv Python",
        _ => "Optional runtime",
    }
}

pub(crate) fn implicit_record(id: &str, name: &str, kind: ModuleKind) -> ModuleRecord {
    ModuleRecord::new(id, name, kind, if kind == ModuleKind::Mcp { ModuleState::Installed } else { ModuleState::Available })
}

/// The native tool catalog is the source of built-in ids. Keeping it here avoids a second list that
/// can drift from the routes the model actually sees.
pub(crate) fn builtin_records() -> Vec<ModuleRecord> {
    let mut rows = vec![implicit_record(CORE_TOOLS_ID, "Built-in tool routes", ModuleKind::Builtin)];
    if let Some(tools) = crate::compat::agent_tools()["tools"].as_array() {
        for tool in tools {
            let Some(id) = tool["id"].as_str() else { continue };
            let name = tool["name"].as_str().unwrap_or(id);
            rows.push(implicit_record(id, name, ModuleKind::Builtin));
        }
    }
    rows
}

pub(crate) fn builtin_record(data_dir: &Path, id: &str) -> Result<Option<ModuleRecord>, String> {
    if let Some(found) = record(data_dir, id)? {
        return Ok(Some(found));
    }
    Ok(builtin_records().into_iter().find(|row| row.id == id))
}

/// Apply lifecycle state to a catalog without deleting rows. The prompt layer already filters
/// `enabled:false`; API clients can still see the tombstone and its reason.
pub(crate) fn apply_catalog_state(mut catalog: Value, data_dir: &Path) -> Value {
    let registry = match load_strict(data_dir) {
        Ok(registry) => registry,
        Err(_) => {
            if let Some(tools) = catalog["tools"].as_array_mut() {
                for tool in tools {
                    tool["enabled"] = Value::Bool(false);
                    tool["module_state"] = Value::String(String::from("unreadable"));
                }
            }
            return catalog;
        }
    };
    // core.tools is a protected umbrella. A legacy disabled or removed row may remain visible for
    // Restore, but it must never disable the built-in catalog or its dispatch routes.
    if let Some(tools) = catalog["tools"].as_array_mut() {
        for tool in tools {
            let Some(id) = tool["id"].as_str().map(str::to_string) else { continue };
            let state = registry.modules.get(&id).map(|row| row.state).unwrap_or(ModuleState::Available);
            let blocked = !state.enabled();
            tool["enabled"] = Value::Bool(!blocked);
            tool["module_state"] = Value::String(state.as_str().to_string());
            if let Some(row) = registry.modules.get(&id) {
                tool["module_kind"] = Value::String(row.kind.as_str().to_string());
                tool["tombstone"] = Value::Bool(row.state == ModuleState::Removed);
            }
        }
    }
    catalog
}

/// A structured refusal shared by native route enforcement and modular tool dispatch.
pub(crate) fn execution_refusal(id: &str, state: ModuleState) -> (Value, StatusCode) {
    let removed = state == ModuleState::Removed;
    (
        serde_json::json!({
            "ok": false,
            "status": if removed { "removed" } else { "disabled" },
            "code": if removed { "module_removed" } else { "module_disabled" },
            "error": if removed { "module_removed" } else { "module_disabled" },
            "reason": if removed {
                format!("module {id} is removed; an explicit restore or install is required")
            } else {
                format!("module {id} is disabled; it was not executed")
            },
            "module": { "id": id, "state": state.as_str() },
        }),
        StatusCode::FORBIDDEN,
    )
}

pub(crate) fn registry_refusal(reason: &str) -> (Value, StatusCode) {
    (
        serde_json::json!({
            "ok": false,
            "status": "registry_unreadable",
            "code": "module_registry_unreadable",
            "error": reason,
        }),
        StatusCode::SERVICE_UNAVAILABLE,
    )
}

/// Read the state used by modular dispatch. The legacy switch file remains a fallback for old
/// data folders; the new registry, when present, is authoritative.
pub(crate) fn modular_state(data_dir: &Path, id: &str) -> Result<ModuleState, String> {
    if let Some(row) = record(data_dir, id)? {
        return Ok(row.state);
    }
    if super::modular_tools::disabled_ids(data_dir).iter().any(|item| item == id) {
        return Ok(ModuleState::Disabled);
    }
    Ok(ModuleState::Available)
}

/// Native route to module ids. `core.tools` is an umbrella; the specific id is also checked so a
/// single built-in tool can be disabled without taking the whole catalog down.
pub(crate) fn route_module_ids(method: &str, path: &str, body: &[u8]) -> Vec<String> {
    if path.starts_with("/api/modules") || path.starts_with("/api/mcp/") || path.starts_with("/api/tools/modular/") {
        return Vec::new();
    }
    let specific: Option<String> = match path {
        "/api/tools/execute" => Some(String::from("execute_command")),
        "/api/web/search" => Some(String::from("web_search")),
        "/api/search" => {
            if method == "GET" {
                Some(String::from("file_search"))
            } else {
                let parsed = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
                Some(String::from(if crate::api::web::wants_web_search(&parsed) { "web_search" } else { "file_search" }))
            }
        }
        "/api/voice/transcribe" => Some(String::from("voice_transcribe")),
        "/api/tools/fast_search" => Some(String::from("fast_search")),
        "/api/tools/file_outline" => Some(String::from("file_outline")),
        "/api/web/read_page" => Some(String::from("web_read_page")),
        "/api/desktop/inspect" => Some(String::from("desktop_inspect")),
        "/api/desktop/action" => Some(String::from("desktop_action")),
        "/api/web/crawl" => Some(String::from("web_crawl_docs")),
        "/api/extract" | "/api/docs/convert" => Some(String::from("doc_extract")),
        "/api/desktop/observe" => Some(String::from("desktop_observe")),
        "/api/desktop/act" => Some(String::from("desktop_act")),
        "/api/vision/inspect" => Some(String::from("visual_inspect")),
        "/api/vision/ui-map" => Some(String::from("ui_map")),
        "/api/vision/ui-zoom" => Some(String::from("ui_zoom")),
        "/api/tools/read_slice" => Some(String::from("read_slice")),
        "/api/tools/multi_edit" => Some(String::from("multi_edit")),
        "/api/tools/write_file" => Some(String::from("multi_edit")),
        "/api/tools/undo_edit" => Some(String::from("undo_edit")),
        "/api/tools/static_check" => Some(String::from("static_check")),
        "/api/tools/diff_audit" => Some(String::from("diff_audit")),
        "/api/tools/local_probe" => Some(String::from("local_probe")),
        "/api/tools/task_checkpoint" => Some(String::from("task_checkpoint")),
        "/api/tools/read_skill" => Some(String::from("read_skill")),
        "/api/tools/compute_verify" => Some(String::from("compute_verify")),
        "/api/tools/data_probe" => Some(String::from("data_probe")),
        "/api/tools/sys_probe" => Some(String::from("sys_probe")),
        _ => None,
    };
    let native_tool_route = path.starts_with("/api/tools/")
        || path.starts_with("/api/web/")
        || path.starts_with("/api/desktop/")
        || path.starts_with("/api/vision/")
        || path == "/api/extract"
        || path == "/api/docs/convert"
        || path == "/api/search"
        || path == "/api/voice/transcribe";
    let mut ids = Vec::new();
    if native_tool_route {
        ids.push(CORE_TOOLS_ID.to_string());
    }
    if let Some(id) = specific {
        ids.push(id);
    }
    ids
}

/// Return a refusal before a native route handler can spawn, write, or fetch. This is a read-only
/// registry check; it never performs the route's own side effect.
pub(crate) fn route_refusal(data_dir: &Path, method: &str, path: &str, body: &[u8]) -> Option<(Value, StatusCode)> {
    if method == "POST" && (path == "/api/extract" || path == "/api/docs/convert") {
        let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let video = parsed["path"].as_str()
            .and_then(|raw| std::path::Path::new(raw).extension().and_then(|ext| ext.to_str()))
            .map(|ext| ext.to_ascii_lowercase())
            .is_some_and(|ext| super::extract_media::VIDEO_EXT.iter().any(|wanted| *wanted == ext.as_str()));
        if video {
            match record(data_dir, FFMPEG_ID) {
                Ok(Some(row)) if !row.state.enabled() => return Some(execution_refusal(FFMPEG_ID, row.state)),
                Err(reason) => return Some(registry_refusal(&reason)),
                _ => {}
            }
        }
    }
    for id in route_module_ids(method, path, body) {
        // The umbrella is required for dispatch. Ignore even a legacy disabled/removed row here;
        // module_state_action provides Restore/Enable so the saved state can be repaired explicitly.
        if id.as_str() == CORE_TOOLS_ID {
            continue;
        }
        match record(data_dir, &id) {
            Ok(Some(row)) if !row.state.enabled() => return Some(execution_refusal(&id, row.state)),
            Ok(_) => {}
            Err(reason) => return Some(registry_refusal(&reason)),
        }
    }
    None
}

/// The combined modules/runtimes/MCP view. It only reads disk and the registry; in particular it
/// does not verify by spawning a runtime and does not probe an outgoing server.
pub(crate) fn modules_view(exe_dir: &Path, data_dir: &Path) -> Result<Value, String> {
    let registry = load(data_dir)?;
    let mut rows: Vec<Value> = Vec::new();
    for implicit in builtin_records() {
        let row = registry.modules.get(&implicit.id).cloned().unwrap_or(implicit);
        rows.push(row.view());
    }
    let (found, _) = super::modular_tools::discover_all(exe_dir, data_dir);
    for entry in found {
        let id = entry.manifest.id.clone();
        let name = if entry.manifest.name.trim().is_empty() { id.clone() } else { entry.manifest.name.clone() };
        let implicit = implicit_record(&id, &name, ModuleKind::Builtin);
        let mut row = registry.modules.get(&id).cloned().unwrap_or(implicit);
        row.provenance = Some(serde_json::json!({
            "source": "modular-tools",
            "manifest": crate::api::tools::display_path(&entry.manifest_path),
        }));
        rows.push(row.view());
    }
    let runtime_rows = super::managed_runtimes::runtime_views(data_dir)?;
    rows.extend(runtime_rows.iter().cloned());
    let mut servers = Vec::new();
    for row in registry.modules.values().filter(|row| row.kind == ModuleKind::Mcp) {
        servers.push(row.view());
        rows.push(row.view());
    }
    Ok(serde_json::json!({
        "ok": true,
        "version": REGISTRY_VERSION,
        "state_file": crate::api::tools::display_path(&state_path(data_dir)),
        "modules": rows,
        "runtimes": runtime_rows,
        "mcp_servers": servers,
    }))
}

fn parse_body(body: &[u8]) -> Result<Value, (Value, StatusCode)> {
    serde_json::from_slice(body).map_err(|err| {
        (serde_json::json!({ "ok": false, "error": format!("the body is not JSON: {err}") }), StatusCode::BAD_REQUEST)
    })
}

fn bad_request(message: impl Into<String>) -> (Value, StatusCode) {
    (serde_json::json!({ "ok": false, "error": message.into() }), StatusCode::BAD_REQUEST)
}

fn conflict(message: impl Into<String>) -> (Value, StatusCode) {
    (serde_json::json!({ "ok": false, "error": message.into() }), StatusCode::CONFLICT)
}

/// `POST /api/modules/state` with `{id, action}`. Actions are enable, disable, remove, restore and
/// install. Runtime installation and deletion have their own verified doors; this door never
/// downloads or deletes a runtime payload.
pub(crate) fn module_state_action(exe_dir: &Path, data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed = match parse_body(body) {
        Ok(value) => value,
        Err(pair) => return pair,
    };
    let raw_id = parsed["id"].as_str().unwrap_or("").trim();
    let id = normalize_runtime_id(raw_id).unwrap_or(raw_id);
    let action = parsed["action"].as_str().unwrap_or("").trim();
    if id.is_empty() || action.is_empty() {
        return bad_request("the body needs {id, action}");
    }
    if let Some(short) = id.strip_prefix(MCP_PREFIX) {
        if !mcp_id_is_safe(short) {
            return bad_request("the MCP module id is not a safe dynamic id");
        }
    }
    let runtime = runtime_id_known(id);
    let mcp = id.starts_with(MCP_PREFIX) || mcp_id_is_safe(id) && record(data_dir, &mcp_module_id(id)).ok().flatten().is_some();
    let module_id = if mcp && !id.starts_with(MCP_PREFIX) { mcp_module_id(id) } else { id.to_string() };
    if module_id.as_str() == CORE_TOOLS_ID && matches!(action, "disable" | "remove") {
        return (
            serde_json::json!({
                "ok": false,
                "status": "protected",
                "code": "core_tools_protected",
                "error": "core.tools (Built-in tool routes) is required for built-in tool dispatch; disable and remove are refused. Use restore to repair a legacy state.",
                "module": { "id": CORE_TOOLS_ID, "action": action },
            }),
            StatusCode::FORBIDDEN,
        );
    }
    let existing = match record(data_dir, &module_id) {
        Ok(row) => row,
        Err(reason) => return registry_refusal(&reason),
    };
    let modular = if runtime || mcp {
        false
    } else {
        super::modular_tools::discover_all(exe_dir, data_dir).0.iter().any(|entry| entry.manifest.id == module_id)
    };
    let builtin = !runtime && !mcp && (module_id == CORE_TOOLS_ID || builtin_record(data_dir, &module_id).ok().flatten().is_some() || modular);
    if !runtime && !mcp && !builtin {
        return bad_request(format!("module {module_id} is not registered"));
    }
    let kind = if runtime { ModuleKind::Runtime } else if mcp { ModuleKind::Mcp } else { ModuleKind::Builtin };
    let name = existing.as_ref().map(|row| row.name.clone()).unwrap_or_else(|| {
        if runtime { runtime_name(&module_id).to_string() } else if mcp { module_id.clone() } else { module_id.clone() }
    });
    let current = existing.as_ref().map(|row| row.state).unwrap_or(if kind == ModuleKind::Mcp { ModuleState::Installed } else { ModuleState::Available });
    if runtime && matches!(action, "remove") {
        return bad_request("use POST /api/modules/runtime/remove for a verified runtime deletion");
    }
    if runtime && action == "install" {
        return bad_request("use POST /api/modules/runtime/install with a pinned SHA-256");
    }
    if current == ModuleState::Removed && !matches!(action, "restore" | "install" | "remove") {
        return conflict("a removed module must be explicitly restored or installed");
    }
    let next = match action {
        "enable" => {
            if current == ModuleState::Removed {
                return conflict("a removed module must be explicitly restored or installed");
            }
            if kind == ModuleKind::Mcp { ModuleState::Installed } else if current == ModuleState::Installed { ModuleState::Installed } else { ModuleState::Available }
        }
        "disable" => ModuleState::Disabled,
        "remove" => ModuleState::Removed,
        "restore" | "install" => {
            if kind == ModuleKind::Mcp { ModuleState::Installed } else { ModuleState::Available }
        }
        _ => return bad_request("action must be enable, disable, remove, restore or install"),
    };
    let mut row = existing.unwrap_or_else(|| implicit_record(&module_id, &name, kind));
    row.kind = kind;
    row.state = next;
    row.reason = if next == ModuleState::Removed { Some(String::from("removed by explicit user action")) } else { None };
    match put(data_dir, row) {
        Ok(row) => (serde_json::json!({ "ok": true, "module": row.view() }), StatusCode::OK),
        Err(reason) => (serde_json::json!({ "ok": false, "error": reason }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.chars().count() <= MAX_MCP_NAME_CHARS && !name.chars().any(|c| c.is_control())
}

fn valid_env_keys(value: &Value) -> Result<Vec<String>, String> {
    let Some(list) = value.as_array() else { return Err(String::from("envKeys must be an array of names")); };
    if list.len() > MAX_MCP_ENV_KEYS {
        return Err(format!("envKeys holds more than {MAX_MCP_ENV_KEYS} names"));
    }
    let mut keys = Vec::new();
    for item in list {
        let Some(key) = item.as_str() else { return Err(String::from("every envKeys entry must be a string")); };
        let mut chars = key.chars();
        let valid_start = chars.next().map(|c| c == '_' || c.is_ascii_alphabetic()).unwrap_or(false);
        if !valid_start || !chars.all(|c| c == '_' || c.is_ascii_alphanumeric()) || key.len() > 128 {
            return Err(format!("env key {key:?} is not a plain environment variable name"));
        }
        if !keys.iter().any(|existing| existing == key) {
            keys.push(key.to_string());
        }
    }
    Ok(keys)
}

fn valid_args(value: &Value) -> Result<Vec<String>, String> {
    let Some(list) = value.as_array() else { return Err(String::from("args must be an array")); };
    if list.len() > MAX_MCP_ARGS {
        return Err(format!("args holds more than {MAX_MCP_ARGS} entries"));
    }
    let mut args = Vec::new();
    for item in list {
        let Some(arg) = item.as_str() else { return Err(String::from("every arg must be a string")); };
        if arg.chars().count() > MAX_MCP_ARG_CHARS || arg.chars().any(|c| c.is_control()) {
            return Err(String::from("an arg is too long or contains control characters"));
        }
        args.push(arg.to_string());
    }
    Ok(args)
}

fn valid_stdio_command(command: &str) -> Result<(), String> {
    let command = command.trim();
    if command.is_empty() || command.len() > 1_024 || command.chars().any(|c| c.is_control()) {
        return Err(String::from("stdio command must be a non-empty path or executable name"));
    }
    if command.split(['/', '\\']).any(|segment| segment == "..") {
        return Err(String::from("stdio command must not contain a .. path segment"));
    }
    if command.chars().any(|c| matches!(c, '|' | '&' | ';' | '<' | '>' | '$' | '`')) {
        return Err(String::from("stdio command must be a direct executable path, never a shell command"));
    }
    let path = Path::new(command);
    if (command.contains('/') || command.contains('\\') || command.contains(':')) && !path.is_absolute() {
        return Err(String::from("a stdio command containing a path must be absolute"));
    }
    if !path.is_absolute() && !command.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.') {
        return Err(String::from("a bare stdio executable name contains unsafe characters"));
    }
    crate::win::reject_batch_program(path)?;
    Ok(())
}

fn stdio_shell_wrapper(command: &str) -> bool {
    let name = Path::new(command)
        .file_name()
        .unwrap_or_else(|| Path::new(command).as_os_str())
        .to_string_lossy()
        .to_ascii_lowercase();
    matches!(name.as_str(), "cmd" | "cmd.exe" | "command" | "command.com")
}

fn valid_http_url(url: &str) -> Result<String, String> {
    let url = url.trim();
    if url.is_empty() || url.len() > 2_048 {
        return Err(String::from("the MCP URL is empty or too long"));
    }
    super::web::read_page_target(url)?;
    Ok(url.to_string())
}

/// Validate and normalize one outgoing server. No network or process is started here.
pub(crate) fn validate_mcp_config(parsed: &Value, existing: Option<&ModuleRecord>) -> Result<ModuleRecord, String> {
    if parsed.get("env").is_some() || parsed.get("envValues").is_some() || parsed.get("headers").is_some() {
        return Err(String::from("secret values and header maps are not accepted; register env key names only"));
    }
    let id = parsed["id"].as_str().unwrap_or("").trim();
    if !mcp_id_is_safe(id) {
        return Err(String::from("MCP id must be a lowercase word over a-z, 0-9, _ and -"));
    }
    let module_id = mcp_module_id(id);
    let name = parsed["name"].as_str().map(str::trim)
        .or_else(|| existing.map(|row| row.name.as_str()))
        .unwrap_or("")
        .trim()
        .to_string();
    if !valid_name(&name) {
        return Err(String::from("MCP name must be non-empty and at most 128 characters"));
    }
    let transport = parsed["transport"].as_str().map(str::trim)
        .or_else(|| existing.and_then(|row| row.transport.as_deref()))
        .unwrap_or("")
        .to_string();
    if transport != "stdio" && transport != "http" {
        return Err(String::from("MCP transport must be stdio or http"));
    }
    let args = match parsed.get("args") {
        Some(value) => valid_args(value)?,
        None => existing.map(|row| row.args.clone()).unwrap_or_default(),
    };
    let env_keys = match parsed.get("envKeys") {
        Some(value) => valid_env_keys(value)?,
        None => existing.map(|row| row.env_keys.clone()).unwrap_or_default(),
    };
    let mut row = existing.cloned().unwrap_or_else(|| implicit_record(&module_id, &name, ModuleKind::Mcp));
    row.id = module_id;
    row.name = name;
    row.kind = ModuleKind::Mcp;
    row.transport = Some(transport.clone());
    row.args = args;
    row.env_keys = env_keys;
    row.provenance = Some(serde_json::json!({ "source": "user-registered" }));
    row.reason = None;
    match transport.as_str() {
        "stdio" => {
            let command = parsed["command"].as_str().map(str::trim)
                .or_else(|| existing.and_then(|row| row.command.as_deref()))
                .unwrap_or("")
                .trim();
            valid_stdio_command(command)?;
            row.command = Some(command.to_string());
            row.url = None;
        }
        "http" => {
            let url = parsed["url"].as_str().map(str::trim)
                .or_else(|| existing.and_then(|row| row.url.as_deref()))
                .unwrap_or("");
            row.url = Some(valid_http_url(url)?);
            row.command = None;
            row.args.clear();
        }
        _ => unreachable!(),
    }
    if row.state == ModuleState::Removed {
        return Err(String::from("a removed MCP server must be explicitly restored before it is updated"));
    }
    row.state = ModuleState::Installed;
    Ok(row)
}

pub(crate) fn mcp_list(data_dir: &Path) -> Result<Value, String> {
    let registry = load(data_dir)?;
    let servers: Vec<Value> = registry.modules.values().filter(|row| row.kind == ModuleKind::Mcp).map(ModuleRecord::view).collect();
    Ok(serde_json::json!({ "ok": true, "servers": servers }))
}

pub(crate) fn mcp_add(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed = match parse_body(body) {
        Ok(value) => value,
        Err(pair) => return pair,
    };
    let id = parsed["id"].as_str().unwrap_or("").trim();
    let module_id = mcp_module_id(id);
    match record(data_dir, &module_id) {
        Ok(Some(_)) => return conflict("an MCP server with this id already exists; restore it explicitly if it is removed"),
        Ok(None) => {}
        Err(reason) => return registry_refusal(&reason),
    }
    let row = match validate_mcp_config(&parsed, None) {
        Ok(row) => row,
        Err(reason) => return bad_request(reason),
    };
    match put(data_dir, row) {
        Ok(row) => (serde_json::json!({ "ok": true, "server": row.view() }), StatusCode::OK),
        Err(reason) => (serde_json::json!({ "ok": false, "error": reason }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) fn mcp_update(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed = match parse_body(body) {
        Ok(value) => value,
        Err(pair) => return pair,
    };
    let id = parsed["id"].as_str().unwrap_or("").trim();
    let module_id = mcp_module_id(id);
    let existing = match record(data_dir, &module_id) {
        Ok(Some(row)) if row.kind == ModuleKind::Mcp => row,
        Ok(_) => return bad_request("the MCP server does not exist"),
        Err(reason) => return registry_refusal(&reason),
    };
    let row = match validate_mcp_config(&parsed, Some(&existing)) {
        Ok(row) => row,
        Err(reason) => return bad_request(reason),
    };
    match put(data_dir, row) {
        Ok(row) => (serde_json::json!({ "ok": true, "server": row.view() }), StatusCode::OK),
        Err(reason) => (serde_json::json!({ "ok": false, "error": reason }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) fn mcp_toggle(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed = match parse_body(body) {
        Ok(value) => value,
        Err(pair) => return pair,
    };
    let id = parsed["id"].as_str().unwrap_or("").trim();
    let Some(enabled) = parsed["enabled"].as_bool() else { return bad_request("the body needs {id, enabled}"); };
    let module_id = mcp_module_id(id);
    let mut row = match record(data_dir, &module_id) {
        Ok(Some(row)) if row.kind == ModuleKind::Mcp => row,
        Ok(_) => return bad_request("the MCP server does not exist"),
        Err(reason) => return registry_refusal(&reason),
    };
    if row.state == ModuleState::Removed && enabled {
        return conflict("a removed MCP server must be explicitly restored");
    }
    row.state = if enabled { ModuleState::Installed } else { ModuleState::Disabled };
    match put(data_dir, row) {
        Ok(row) => (serde_json::json!({ "ok": true, "server": row.view() }), StatusCode::OK),
        Err(reason) => (serde_json::json!({ "ok": false, "error": reason }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) fn mcp_remove(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed = match parse_body(body) {
        Ok(value) => value,
        Err(pair) => return pair,
    };
    let id = parsed["id"].as_str().unwrap_or("").trim();
    let module_id = mcp_module_id(id);
    let mut row = match record(data_dir, &module_id) {
        Ok(Some(row)) if row.kind == ModuleKind::Mcp => row,
        Ok(_) => return bad_request("the MCP server does not exist"),
        Err(reason) => return registry_refusal(&reason),
    };
    row.state = ModuleState::Removed;
    row.reason = Some(String::from("removed by explicit user action; configuration retained for restore"));
    match put(data_dir, row) {
        Ok(row) => (serde_json::json!({ "ok": true, "server": row.view() }), StatusCode::OK),
        Err(reason) => (serde_json::json!({ "ok": false, "error": reason }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

fn mcp_row_for_probe(data_dir: &Path, body: &[u8]) -> Result<ModuleRecord, (Value, StatusCode)> {
    let parsed = match parse_body(body) {
        Ok(value) => value,
        Err(pair) => return Err(pair),
    };
    let id = parsed["id"].as_str().unwrap_or("").trim();
    match record(data_dir, &mcp_module_id(id)) {
        Ok(Some(row)) if row.kind == ModuleKind::Mcp && row.state.enabled() => Ok(row),
        Ok(Some(row)) => Err(execution_refusal(&row.id, row.state)),
        Ok(None) => Err(bad_request("the MCP server does not exist")),
        Err(reason) => Err(registry_refusal(&reason)),
    }
}

/// Explicit POST health probe. GET listing never reaches either branch below.
pub(crate) async fn mcp_probe(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let row = match mcp_row_for_probe(data_dir, body) {
        Ok(row) => row,
        Err(pair) => return pair,
    };
    match row.transport.as_deref() {
        Some("http") => probe_http(&row).await,
        Some("stdio") => probe_stdio(&row).await,
        _ => bad_request("the MCP server has no valid transport"),
    }
}

async fn probe_http(row: &ModuleRecord) -> (Value, StatusCode) {
    let Some(url) = row.url.as_deref() else { return bad_request("the HTTP MCP server has no URL"); };
    if let Err(reason) = super::web::read_page_target(url) {
        return bad_request(reason);
    }
    // An empty gate deliberately means no extra domain policy; the existing reader still applies
    // its SSRF, DNS, redirect and scheme checks on every hop.
    let gate = super::web::DomainGate { allow: Vec::new(), deny: Vec::new() };
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .connect_timeout(Duration::from_millis(800))
        .redirect(super::web::guarded_redirect_policy(gate))
        .dns_resolver(std::sync::Arc::new(super::web::SsrfGuardResolver))
        .no_proxy()
        .build()
    {
        Ok(client) => client,
        Err(err) => return (serde_json::json!({ "ok": false, "status": "probe_error", "error": format!("the probe client could not be built: {err}") }), StatusCode::BAD_GATEWAY),
    };
    let payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "UnStrata", "version": env!("CARGO_PKG_VERSION") }
        }
    });
    let response = match client.post(url).header("accept", "application/json, text/event-stream").json(&payload).send().await {
        Ok(response) => response,
        Err(err) => return (serde_json::json!({ "ok": false, "status": "probe_error", "error": format!("the MCP endpoint could not be reached: {err}") }), StatusCode::BAD_GATEWAY),
    };
    let status = response.status();
    let mut response = response;
    let read = tokio::time::timeout(Duration::from_secs(10), async {
        let mut bytes = Vec::new();
        let mut saw_protocol = false;
        while bytes.len() < 65_536 {
            match response.chunk().await {
                Ok(Some(piece)) => {
                    let remaining = 65_536usize.saturating_sub(bytes.len());
                    let take = piece.len().min(remaining);
                    bytes.extend_from_slice(&piece[..take]);
                    let text = String::from_utf8_lossy(&bytes);
                    if text.contains("\"jsonrpc\"") || text.contains("\"result\"") || text.contains("\"error\"") || text.contains("event: message") {
                        saw_protocol = true;
                        break;
                    }
                }
                Ok(None) => break,
                Err(err) => return Err(err.to_string()),
            }
        }
        if !saw_protocol {
            return Err(String::from("the MCP endpoint did not return a JSON-RPC answer"));
        }
        Ok::<(), String>(())
    }).await;
    match read {
        Ok(Ok(())) if status.is_success() => (serde_json::json!({ "ok": true, "status": "ok", "id": row.id, "transport": "http", "http_status": status.as_u16(), "protocol": "jsonrpc" }), StatusCode::OK),
        Ok(Ok(())) => (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "http_status": status.as_u16(), "error": format!("the MCP endpoint answered HTTP {status}") }), StatusCode::BAD_GATEWAY),
        Ok(Err(reason)) => (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": reason }), StatusCode::BAD_GATEWAY),
        Err(_) => (serde_json::json!({ "ok": false, "status": "probe_timeout", "id": row.id, "error": "the MCP endpoint did not answer within 10 seconds" }), StatusCode::GATEWAY_TIMEOUT),
    }
}

#[cfg(windows)]
fn read_probe_line(file: std::fs::File, cap: usize) -> Result<String, String> {
    use std::io::Read as _;
    let mut reader = std::io::BufReader::new(file);
    let mut bytes = Vec::new();
    let mut one = [0u8; 1];
    loop {
        let got = reader.read(&mut one).map_err(|err| err.to_string())?;
        if got == 0 || one[0] == b'\n' {
            break;
        }
        if bytes.len() >= cap {
            return Err(String::from("the registered command answer exceeds the probe line bound"));
        }
        bytes.push(one[0]);
    }
    String::from_utf8(bytes).map_err(|err| err.to_string())
}

#[cfg(windows)]
async fn probe_stdio_windows(row: &ModuleRecord, payload: Value) -> (Value, StatusCode) {
    let command = row.command.as_deref().unwrap_or("");
    let env = match crate::process_runner::environment_for_command(Path::new(command), &row.env_keys) {
        Ok(env) => env,
        Err(reason) => {
            return (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": reason }), StatusCode::BAD_GATEWAY);
        }
    };
    let cwd = std::env::temp_dir();
    let args = row.args.clone();
    let mut child = match crate::win::spawn_job_child(
        Path::new(command),
        &args,
        Some(&cwd),
        &env,
        crate::win::JobStdio::Piped,
        crate::win::JobStdio::Piped,
        crate::win::JobStdio::Null,
    ) {
        Ok(child) => child,
        Err(reason) => {
            return (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": format!("the registered command could not start: {reason}") }), StatusCode::BAD_GATEWAY);
        }
    };
    let write_result = async {
        let Some(stdin) = child.stdin.take() else { return Err(String::from("the child stdin pipe is missing")); };
        let mut line = serde_json::to_string(&payload).map_err(|err| err.to_string())?;
        line.push('\n');
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            use std::io::Write as _;
            let mut stdin = stdin;
            stdin.write_all(line.as_bytes()).map_err(|err| err.to_string())?;
            stdin.flush().map_err(|err| err.to_string())?;
            Ok(())
        })
        .await
        .map_err(|err| err.to_string())?
    }
    .await;
    if let Err(reason) = write_result {
        let cleanup = child.kill();
        let reason = match cleanup {
            Ok(()) => reason,
            Err(cleanup) => format!("{reason}; job cleanup failed: {cleanup}"),
        };
        return (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": reason }), StatusCode::BAD_GATEWAY);
    }
    let read_result = tokio::time::timeout(Duration::from_secs(10), async {
        let Some(stdout) = child.stdout.take() else { return Err(String::from("the child stdout pipe is missing")); };
        let line = tokio::task::spawn_blocking(move || read_probe_line(stdout, 65_536))
            .await
            .map_err(|err| err.to_string())??;
        let answer: Value = serde_json::from_str(line.trim()).map_err(|err| format!("the registered command did not answer with JSON-RPC: {err}"))?;
        if answer.get("result").is_some() || answer.get("error").is_some() {
            Ok::<(), String>(())
        } else {
            Err(String::from("the registered command answer is not a JSON-RPC response"))
        }
    })
    .await;
    let cleanup = child.kill();
    match (read_result, cleanup) {
        (Ok(Ok(())), Ok(())) => (serde_json::json!({ "ok": true, "status": "ok", "id": row.id, "transport": "stdio", "protocol": "jsonrpc" }), StatusCode::OK),
        (Ok(Ok(())), Err(reason)) => (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": format!("the registered command job cleanup failed: {reason}") }), StatusCode::BAD_GATEWAY),
        (Ok(Err(reason)), Ok(())) => (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": reason }), StatusCode::BAD_GATEWAY),
        (Ok(Err(reason)), Err(cleanup)) => (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": format!("{reason}; job cleanup failed: {cleanup}") }), StatusCode::BAD_GATEWAY),
        (Err(_), Ok(())) => (serde_json::json!({ "ok": false, "status": "probe_timeout", "id": row.id, "error": "the registered command did not answer within 10 seconds" }), StatusCode::GATEWAY_TIMEOUT),
        (Err(_), Err(reason)) => (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": format!("the registered command timed out and job cleanup failed: {reason}") }), StatusCode::BAD_GATEWAY),
    }
}

async fn probe_stdio(row: &ModuleRecord) -> (Value, StatusCode) {
    let Some(command) = row.command.as_deref() else { return bad_request("the stdio MCP server has no command"); };
    if let Err(reason) = valid_stdio_command(command) {
        return bad_request(reason);
    }
    if stdio_shell_wrapper(command) {
        return bad_request(String::from("stdio MCP shell wrappers are refused; register a direct executable"));
    }
    let payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "UnStrata", "version": env!("CARGO_PKG_VERSION") }
        }
    });
    #[cfg(windows)]
    {
        probe_stdio_windows(row, payload).await
    }
    #[cfg(not(windows))]
    {
    let env = match crate::process_runner::environment_for_command(Path::new(command), &row.env_keys) {
        Ok(env) => env,
        Err(reason) => return (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": reason }), StatusCode::BAD_GATEWAY),
    };
    let cwd = std::env::temp_dir();
    let mut command_process = tokio::process::Command::new(command);
    command_process
        .args(&row.args)
        .current_dir(&cwd)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    for (key, value) in &env {
        command_process.env(key, value);
    }
    #[cfg(windows)]
    command_process.creation_flags(crate::engine::CREATE_NO_WINDOW);
    let mut child = match command_process.spawn() {
        Ok(child) => child,
        Err(err) => return (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": format!("the registered command could not start: {err}") }), StatusCode::BAD_GATEWAY),
    };
    let write_result = async {
        use tokio::io::AsyncWriteExt;
        let Some(mut stdin) = child.stdin.take() else { return Err(String::from("the child stdin pipe is missing")); };
        let mut line = serde_json::to_string(&payload).map_err(|err| err.to_string())?;
        line.push('\n');
        stdin.write_all(line.as_bytes()).await.map_err(|err| err.to_string())?;
        stdin.flush().await.map_err(|err| err.to_string())?;
        Ok::<(), String>(())
    }.await;
    if let Err(reason) = write_result {
        let _ = child.kill().await;
        return (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": reason }), StatusCode::BAD_GATEWAY);
    }
    let read_result = tokio::time::timeout(Duration::from_secs(10), async {
        use tokio::io::AsyncBufReadExt;
        let Some(stdout) = child.stdout.take() else { return Err(String::from("the child stdout pipe is missing")); };
        let mut reader = tokio::io::BufReader::new(stdout);
        let mut line = String::new();
        let read = reader.read_line(&mut line).await.map_err(|err| err.to_string())?;
        if read == 0 {
            return Err(String::from("the registered command closed stdout without a JSON-RPC answer"));
        }
        let answer: Value = serde_json::from_str(line.trim()).map_err(|err| format!("the registered command did not answer with JSON-RPC: {err}"))?;
        if answer.get("result").is_some() || answer.get("error").is_some() {
            Ok::<(), String>(())
        } else {
            Err(String::from("the registered command answer is not a JSON-RPC response"))
        }
    }).await;
    let _ = child.kill().await;
    match read_result {
        Ok(Ok(())) => (serde_json::json!({ "ok": true, "status": "ok", "id": row.id, "transport": "stdio", "protocol": "jsonrpc" }), StatusCode::OK),
        Ok(Err(reason)) => (serde_json::json!({ "ok": false, "status": "probe_error", "id": row.id, "error": reason }), StatusCode::BAD_GATEWAY),
        Err(_) => (serde_json::json!({ "ok": false, "status": "probe_timeout", "id": row.id, "error": "the registered command did not answer within 10 seconds" }), StatusCode::GATEWAY_TIMEOUT),
    }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn scratch(tag: &str) -> PathBuf {
        let serial = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir().join(format!("unstrata-stage3-registry-{}-{serial}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("scratch root");
        let _ = tag;
        root
    }

    fn write_tool(exe_dir: &Path, id: &str) {
        let dir = super::super::modular_tools::tools_root(exe_dir).join(id);
        std::fs::create_dir_all(&dir).expect("tool folder");
        let manifest = serde_json::json!({
            "id": id,
            "name": "Demo tool",
            "description": "Temp-dir lifecycle test tool",
            "runtime": "executable",
            "entrypoint": "missing.exe",
            "args": [],
            "timeout_ms": 5000,
            "enabled": true,
            "approval_required": false,
            "parameters": { "type": "object", "properties": {} }
        });
        std::fs::write(dir.join(super::super::modular_tools::MODULAR_MANIFEST_NAME), manifest.to_string()).expect("manifest");
    }

    #[tokio::test]
    async fn tombstones_survive_simulated_update_scans_and_block_execution() {
        let root = scratch("tombstones");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        write_tool(&exe_dir, "demo_tool");
        let (value, status) = module_state_action(&exe_dir, &data_dir, br#"{"id":"demo_tool","action":"disable"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        // Simulate the file half of an app_update manifest apply: the manifest is replaced, while
        // the user registry is deliberately not rewritten.
        let mut files = serde_json::Map::new();
        files.insert(String::from("tools/demo_tool/tool.json"), serde_json::json!({ "sha256": "new", "size": 10 }));
        let plan = crate::app_update::diff_plan(&files, &[], |_| Some(String::from("old")));
        assert_eq!(plan[0].action, "updated");
        write_tool(&exe_dir, "demo_tool");
        assert_eq!(record(&data_dir, "demo_tool").expect("registry").expect("row").state, ModuleState::Disabled);
        assert!(super::super::modular_tools::enabled_tools(&exe_dir, &data_dir).is_empty());
        let (answer, status) = super::super::modular_tools::run(&exe_dir, &data_dir, br#"{"id":"demo_tool","args":{}}"#).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(answer["status"], "disabled");
        let (value, status) = module_state_action(&exe_dir, &data_dir, br#"{"id":"demo_tool","action":"remove"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        write_tool(&exe_dir, "demo_tool");
        let (answer, status) = super::super::modular_tools::run(&exe_dir, &data_dir, br#"{"id":"demo_tool","args":{}}"#).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(answer["status"], "removed");
        assert_eq!(answer["code"], "module_removed");
        let (value, status) = module_state_action(&exe_dir, &data_dir, br#"{"id":"demo_tool","action":"restore"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(super::super::modular_tools::enabled_tools(&exe_dir, &data_dir).len(), 1);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn core_tools_protection_and_legacy_state_are_fail_safe() {
        let root = scratch("native");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        for action in ["disable", "remove"] {
            let body = format!(r#"{{"id":"core.tools","action":"{action}"}}"#);
            let (value, status) = module_state_action(&exe_dir, &data_dir, body.as_bytes());
            assert_eq!(status, StatusCode::FORBIDDEN, "{value}");
            assert_eq!(value["code"], "core_tools_protected");
            assert!(value["error"].as_str().unwrap_or("").contains("required for built-in tool dispatch"));
        }

        // Simulate a state written by an older release before the umbrella was protected.
        let mut legacy = implicit_record(CORE_TOOLS_ID, "Built-in tool routes", ModuleKind::Builtin);
        legacy.state = ModuleState::Disabled;
        put(&data_dir, legacy).expect("legacy registry");
        assert!(route_refusal(&data_dir, "POST", "/api/tools/execute", br#"{"command":"echo ok"}"#).is_none());
        let catalog = apply_catalog_state(crate::compat::agent_tools(), &data_dir);
        assert!(catalog["tools"].as_array().expect("tools").iter().all(|tool| tool["enabled"].as_bool().unwrap_or(false)));

        let (value, status) = module_state_action(&exe_dir, &data_dir, br#"{"id":"core.tools","action":"restore"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(record(&data_dir, CORE_TOOLS_ID).expect("registry").expect("core row").state, ModuleState::Available);
        assert!(route_refusal(&data_dir, "POST", "/api/tools/execute", br#"{"command":"echo ok"}"#).is_none());
        std::fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn mcp_crud_validation_and_get_have_no_spawn_or_secret_values() {
        let root = scratch("mcp");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        // Read-only views do not even create the registry file.
        let _ = modules_view(&exe_dir, &data_dir).expect("module view");
        let _ = mcp_list(&data_dir).expect("MCP list");
        assert!(!state_path(&data_dir).exists());
        let http = serde_json::json!({
            "id": "http_server", "name": "HTTP server", "transport": "http",
            "url": "https://example.com/mcp", "envKeys": ["API_TOKEN"]
        });
        let (value, status) = mcp_add(&data_dir, http.to_string().as_bytes());
        assert_eq!(status, StatusCode::OK, "{value}");
        // A partial update keeps the existing transport, URL and environment key names.
        let (value, status) = mcp_update(&data_dir, br#"{"id":"http_server","name":"Renamed"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["server"]["url"], "https://example.com/mcp");
        assert_eq!(value["server"]["envKeys"][0], "API_TOKEN");
        let marker = root.join("stdio-was-spawned.txt");
        let stdio = serde_json::json!({
            "id": "stdio_server", "name": "Stdio server", "transport": "stdio", "command": "cmd.exe",
            "args": ["/c", format!("echo spawned > \"{}\"", marker.display())]
        });
        let (value, status) = mcp_add(&data_dir, stdio.to_string().as_bytes());
        assert_eq!(status, StatusCode::OK, "{value}");
        let _ = modules_view(&exe_dir, &data_dir).expect("module view with stdio row");
        let _ = mcp_list(&data_dir).expect("MCP list with stdio row");
        assert!(!marker.exists(), "GET listing never spawned the registered stdio command");
        let unsafe_url = serde_json::json!({ "id": "unsafe", "name": "Unsafe", "transport": "http", "url": "http://127.0.0.1:9/mcp" });
        let (_, status) = mcp_add(&data_dir, unsafe_url.to_string().as_bytes());
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let traversal = serde_json::json!({ "id": "bad_path", "name": "Bad", "transport": "stdio", "command": "..\\evil.exe" });
        let (_, status) = mcp_add(&data_dir, traversal.to_string().as_bytes());
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let secret = serde_json::json!({ "id": "secret", "name": "Secret", "transport": "stdio", "command": "cmd.exe", "env": { "TOKEN": "do-not-store" } });
        let (_, status) = mcp_add(&data_dir, secret.to_string().as_bytes());
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (value, status) = mcp_toggle(&data_dir, br#"{"id":"http_server","enabled":false}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["server"]["state"], "disabled");
        let (value, status) = mcp_probe(&data_dir, br#"{"id":"http_server"}"#).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "a disabled probe cannot reach the network: {value}");
        let (value, status) = mcp_remove(&data_dir, br#"{"id":"stdio_server"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["server"]["state"], "removed");
        let (_, status) = mcp_update(&data_dir, br#"{"id":"stdio_server","name":"No"}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (value, status) = module_state_action(&exe_dir, &data_dir, br#"{"id":"mcp.stdio_server","action":"restore"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["module"]["state"], "installed");
        let raw = std::fs::read_to_string(state_path(&data_dir)).expect("persisted registry");
        assert!(!raw.contains("do-not-store"));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn w1_1_mcp_batch_and_shell_commands_are_refused() {
        assert!(valid_stdio_command("server.bat").is_err());
        assert!(valid_stdio_command("server.CMD").is_err());
        assert!(valid_stdio_command("server.exe").is_ok());
        assert!(stdio_shell_wrapper("cmd.exe"));
        assert!(stdio_shell_wrapper("C:\\Windows\\System32\\cmd.exe"));
        assert!(!stdio_shell_wrapper("server.exe"));
    }
}

#[cfg(test)]
mod pass9a_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let serial = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!("unstrata-registry-pass9a-{tag}-{}-{serial}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).expect("scratch");
            Scratch(root)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn missing_and_corrupt_json_fall_back_to_defaults() {
        let scratch = Scratch::new("load");
        let data = scratch.0.join("data");
        std::fs::create_dir_all(&data).expect("data");
        assert!(load(&data).expect("missing registry").modules.is_empty());
        std::fs::write(state_path(&data), b"{not json").expect("corrupt fixture");
        assert!(load(&data).expect("corrupt registry falls back").modules.is_empty());
        assert!(load_strict(&data).is_err(), "execution remains fail-closed");
        assert!(modules_view(&scratch.0.join("Release"), &data).is_ok(), "startup view falls back without panicking");
        let before = std::fs::read(state_path(&data)).expect("corrupt bytes");
        let (value, status) = module_state_action(&scratch.0.join("Release"), &data, br#"{"id":"read_slice","action":"disable"}"#);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{value}");
        assert_eq!(std::fs::read(state_path(&data)).expect("preserved bytes"), before, "POST must not wipe a corrupt registry");
    }

    #[test]
    fn atomic_round_trip_protects_core_and_rejects_unknown_ids() {
        let scratch = Scratch::new("save");
        let data = scratch.0.join("data");
        let exe = scratch.0.join("Release");
        std::fs::create_dir_all(&data).expect("data");
        save(&data, &Registry::default()).expect("initial save");
        assert_eq!(load(&data).expect("round trip").version, REGISTRY_VERSION);
        let leftovers: Vec<PathBuf> = std::fs::read_dir(&data)
            .expect("data")
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().and_then(|value| value.to_str()) == Some("tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temporary files are renamed or removed");
        let (value, status) = module_state_action(&exe, &data, br#"{"id":"not_registered","action":"disable"}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        let (value, status) = module_state_action(&exe, &data, br#"{"id":"mcp.bad/id","action":"disable"}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        let (value, status) = module_state_action(&exe, &data, br#"{"id":"core.tools","action":"disable"}"#);
        assert_eq!(status, StatusCode::FORBIDDEN, "{value}");
        assert_eq!(value["code"], "core_tools_protected");
    }

    #[test]
    fn disabled_module_gates_routes_execution_and_sorted_schemas() {
        let scratch = Scratch::new("disabled");
        let data = scratch.0.join("data");
        let exe = scratch.0.join("Release");
        std::fs::create_dir_all(&data).expect("data");
        let (value, status) = module_state_action(&exe, &data, br#"{"id":"read_slice","action":"disable"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        let refusal = route_refusal(&data, "POST", "/api/tools/read_slice", br#"{"path":"x"}"#).expect("route refusal");
        assert_eq!(refusal.1, StatusCode::FORBIDDEN);
        assert_eq!(refusal.0["error"], "module_disabled");
        let (value, status) = module_state_action(&exe, &data, br#"{"id":"optional.ffmpeg","action":"disable"}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        let video = route_refusal(&data, "POST", "/api/extract", br#"{"path":"clip.mp4"}"#).expect("video runtime refusal");
        assert_eq!(video.1, StatusCode::FORBIDDEN);
        assert_eq!(video.0["error"], "module_disabled");
        assert!(route_refusal(&data, "POST", "/api/extract", br#"{"path":"notes.txt"}"#).is_none());
        let state = crate::AppState::new(exe, data);
        let body = hyper::body::Bytes::from(
            serde_json::json!({
                "tools": [
                    {"function":{"name":"web_search"}},
                    {"function":{"name":"multi_edit"}},
                    {"function":{"name":"fast_search"}},
                    {"function":{"name":"read_slice"}},
                    {"function":{"name":"write_file"}}
                ]
            })
            .to_string(),
        );
        let filtered = crate::api::tools::filter_tool_schemas_for_state(&state, body, true);
        let value: Value = serde_json::from_slice(&filtered).expect("filtered JSON");
        let names: Vec<String> = value["tools"]
            .as_array()
            .expect("tools")
            .iter()
            .map(|entry| entry["function"]["name"].as_str().unwrap_or("").to_string())
            .collect();
        assert_eq!(names, vec![String::from("fast_search"), String::from("web_search")]);
    }
}
