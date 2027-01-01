//! Stage 3: the folder-based modular tool loader.
//!
//! A modular tool is one folder under `Release\tools\<tool_id>\` holding a `tool.json` manifest and
//! whatever the manifest points at (a `.py` file, a script, a binary, a webhook URL). Dropping a
//! folder in is the whole installation: no Rust edit, no UI edit, no rebuild. The scanner reads the
//! folder on every question, so `Reload Tools` sees a folder that appeared ten seconds after boot.
//!
//! The contract with a tool is one JSON object in on stdin and one JSON object out on stdout for the
//! two process runtimes; the `http` runtime posts the same object to a loopback webhook and reads the
//! same object back. Nothing is scraped out of a pretty-printed log: a tool that answers with prose is
//! reported as `bad_output` with its raw bytes beside the reason, which is the difference between a
//! tool the model can chain and one it has to guess at.
//!
//! `enabled` in the manifest is the author's default; a press of the switch in
//! App Settings -> Tools writes the person's own answer to `Release\data\modular_tools.json`, which is
//! what actually gates the tool. The manifest is never rewritten here, so re-importing a folder keeps
//! its original default and a person's choice survives an update of the folder.

use super::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::Write as _;

/// The folder beside the app that holds one subfolder per tool.
pub(crate) const MODULAR_TOOLS_FOLDER: &str = "tools";
/// The manifest name inside each tool folder.
pub(crate) const MODULAR_MANIFEST_NAME: &str = "tool.json";
/// Where the person's own enable/disable answer is stored, beside the other host-owned prefs.
pub(crate) const MODULAR_STATE_FILE: &str = "modular_tools.json";
/// A tool with no `timeout_ms` gets this ceiling, which is the built-in shell runner's ceiling.
pub(crate) const MODULAR_DEFAULT_TIMEOUT_MS: u64 = 30_000;
/// Below this a tool cannot finish a spawn: a Windows process creation alone costs tens of ms.
pub(crate) const MODULAR_MIN_TIMEOUT_MS: u64 = 250;
/// Above this a runaway tool holds a request thread for a working minute after minute.
pub(crate) const MODULAR_MAX_TIMEOUT_MS: u64 = 600_000;
pub(crate) const MODULAR_MAX_ID_CHARS: usize = 64;
pub(crate) const MODULAR_MAX_ARG_CHARS: usize = 4_000;
pub(crate) const MODULAR_MAX_ARGS: usize = 64;
/// The JSON arguments written to stdin. A tool that needs more than this wants a file path, not a pipe.
pub(crate) const MODULAR_MAX_STDIN_BYTES: usize = 512 * 1024;
/// The stdout/stderr ceiling per stream, matching `TOOLS_MAX_OUTPUT_CHARS`.
pub(crate) const MODULAR_MAX_OUTPUT_CHARS: usize = 200_000;
/// The header a local webhook may be called with, beyond the two this host sets itself.
pub(crate) const MODULAR_MAX_HEADER_CHARS: usize = 512;

/// One `tool.json`, as authored. Every field is typed here so a wrong shape is a parse error naming the
/// field, rather than a tool that half works and fails at the call.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Manifest {
    pub(crate) id: String,
    #[serde(default)]
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) description: String,
    pub(crate) runtime: String,
    /// executable: the program to run, inside the tool folder or an absolute file on this machine.
    /// http: the loopback webhook the tool POSTs to.
    /// http: the loopback URL to post to.
    #[serde(default)]
    pub(crate) entrypoint: String,
    /// executable only: an alternative spelling of `entrypoint`, so a manifest reads like a command line.
    #[serde(default)]
    pub(crate) command: String,
    #[serde(default)]
    pub(crate) args: Vec<String>,
    /// A subfolder of the tool folder to run in. Absolute paths are refused.
    #[serde(default)]
    pub(crate) working_dir: String,
    /// http only: POST by default, GET for a read-only webhook.
    #[serde(default)]
    pub(crate) method: String,
    /// http only: static request headers.
    #[serde(default)]
    pub(crate) headers: BTreeMap<String, String>,
    #[serde(default)]
    pub(crate) timeout_ms: Option<u64>,
    #[serde(default = "default_enabled")]
    pub(crate) enabled: bool,
    #[serde(default)]
    pub(crate) approval_required: bool,
    /// The JSON Schema of the arguments object. Free-form, because the host passes it through to the
    /// model verbatim; the only rule is that it is an object schema.
    #[serde(default)]
    pub(crate) parameters: Value,
}

fn default_enabled() -> bool {
    true
}

/// A tool id is a folder name and nothing else: a lowercase word over `[a-z0-9_-]`. Any separator, dot
/// or colon is refused before a path is built, so a manifest cannot aim the loader at a sibling folder
/// or an absolute path by naming itself `..\..\bin` or `a:b`.
pub(crate) fn id_is_safe(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MODULAR_MAX_ID_CHARS
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// The runtimes this host has an adapter for. Anything else is reported with the list. The Python
/// runtime is gone with Stage 1: this release runs no interpreter of any kind, so a manifest that
/// names one is refused at the scan with the sentence above instead of raising a process nobody ships.
pub(crate) const MODULAR_RUNTIMES: [&str; 2] = ["executable", "http"];

pub(crate) fn runtime_known(runtime: &str) -> bool {
    MODULAR_RUNTIMES.contains(&runtime)
}

/// The timeout the host will actually enforce. A missing value takes the default; an out-of-band value
/// is refused rather than silently clamped, because a tool author who asked for 50 ms meant to ask.
pub(crate) fn timeout_ms_of(manifest: &Manifest) -> Result<u64, String> {
    match manifest.timeout_ms {
        None => Ok(MODULAR_DEFAULT_TIMEOUT_MS),
        Some(ms) if ms < MODULAR_MIN_TIMEOUT_MS => Err(format!(
            "timeout_ms {ms} is below the {MODULAR_MIN_TIMEOUT_MS} ms floor a Windows spawn costs"
        )),
        Some(ms) if ms > MODULAR_MAX_TIMEOUT_MS => Err(format!(
            "timeout_ms {ms} is above the {MODULAR_MAX_TIMEOUT_MS} ms ceiling of one tool call"
        )),
        Some(ms) => Ok(ms),
    }
}

/// Parse one manifest. The folder name is checked against `id` here, so a folder rename that left the
/// old id inside answers with the mismatch instead of registering a tool under a folder nobody owns.
pub(crate) fn parse_manifest(text: &str, folder: &str) -> Result<Manifest, String> {
    let manifest: Manifest = serde_json::from_str(text)
        .map_err(|err| format!("tool.json is not a readable manifest: {err}"))?;
    if !id_is_safe(&manifest.id) {
        return Err(format!(
            "id {:?} is not a lowercase word over a-z, 0-9, _ and - (max {MODULAR_MAX_ID_CHARS} chars)",
            manifest.id
        ));
    }
    if !folder.eq_ignore_ascii_case(&manifest.id) {
        return Err(format!(
            "id {:?} does not match the folder {:?} it sits in",
            manifest.id, folder
        ));
    }
    if !runtime_known(&manifest.runtime) {
        return Err(format!(
            "runtime {:?} has no adapter; this host runs {}",
            manifest.runtime,
            MODULAR_RUNTIMES.join(", ")
        ));
    }
    timeout_ms_of(&manifest)?;
    if manifest.args.len() > MODULAR_MAX_ARGS {
        return Err(format!(
            "args holds {} entries; {MODULAR_MAX_ARGS} is the ceiling",
            manifest.args.len()
        ));
    }
    if manifest.args.iter().any(|a| a.chars().count() > MODULAR_MAX_ARG_CHARS) {
        return Err(format!(
            "an arg is longer than {MODULAR_MAX_ARG_CHARS} characters; pass a file path instead"
        ));
    }
    match manifest.runtime.as_str() {
        "executable" => {
            if manifest.entrypoint.trim().is_empty() && manifest.command.trim().is_empty() {
                return Err(format!(
                    "a {} tool needs an entrypoint (or command)",
                    manifest.runtime
                ));
            }
            // DEAD-006: one rule for both spellings. The old check refused an entrypoint carrying
            // a colon or a leading separator while command carried no rule at all, so
            // "C:\tools\x.exe" rode in command and was refused in entrypoint - the opposite of
            // what the field doc promises, and the reason executable_command already carried an
            // absolute branch no scanned entrypoint could ever reach. The climb rule is the one
            // that matters: a ".." segment walks out of the tool folder. An absolute file on this
            // machine is allowed for both spellings, exactly as executable_command runs either name.
            if manifest.entrypoint.split(['/', '\\']).any(|seg| seg == "..")
                || manifest.command.split(['/', '\\']).any(|seg| seg == "..")
            {
                return Err(
                    "the entrypoint or command must not climb out of the tool folder with a .. segment".to_string()
                );
            }
        }
        "http" => {
            if !loopback_url(&manifest.entrypoint) {
                return Err(format!(
                    "an http tool must name a loopback url (http://127.0.0.1:<port>/..., http://localhost:<port>/... or http://[::1]:<port>/...); got {:?}",
                    manifest.entrypoint
                ));
            }
            if !manifest.method.is_empty()
                && manifest.method.to_uppercase() != "POST"
                && manifest.method.to_uppercase() != "GET"
            {
                return Err(format!("method {:?} is neither POST nor GET", manifest.method));
            }
            for (key, value) in &manifest.headers {
                if key.is_empty()
                    || key.len() > MODULAR_MAX_HEADER_CHARS
                    || value.len() > MODULAR_MAX_HEADER_CHARS
                {
                    return Err(format!("header {key:?} is longer than {MODULAR_MAX_HEADER_CHARS} characters"));
                }
                if key.chars().any(|c| c.is_control()) || value.chars().any(|c| c.is_control()) {
                    return Err(String::from("header names and values must not contain control characters"));
                }
                if key.eq_ignore_ascii_case("host")
                    || key.eq_ignore_ascii_case("content-length")
                    || key.eq_ignore_ascii_case("transfer-encoding")
                {
                    return Err(format!(
                        "header {key:?} belongs to this host, not to a manifest"
                    ));
                }
            }
        }
        _ => {}
    }
    if !manifest.parameters.is_null() {
        if !manifest.parameters.is_object() {
            return Err("parameters must be a JSON Schema object".to_string());
        }
        let kind = manifest.parameters.get("type").and_then(Value::as_str);
        if kind != Some("object") {
            return Err("parameters must describe an object schema (\"type\": \"object\")".to_string());
        }
    }
    Ok(manifest)
}

/// Whether a URL points at this machine. A modular tool is a local webhook by definition, so a manifest
/// that aims outside the loopback is refused at the scan rather than run at the call.
pub(crate) fn loopback_url(url: &str) -> bool {
    let parsed = match reqwest::Url::parse(url.trim()) {
        Ok(parsed) => parsed,
        Err(_) => return false,
    };
    if !matches!(parsed.scheme(), "http" | "https") || !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = host.parse::<std::net::Ipv4Addr>() {
        return ip == std::net::Ipv4Addr::new(127, 0, 0, 1);
    }
    if let Ok(ip) = host.parse::<std::net::Ipv6Addr>() {
        return ip == std::net::Ipv6Addr::new(0, 0, 0, 0, 0, 0, 0, 1);
    }
    false
}

/// Resolve a modular HTTP hostname only when every answer is a loopback IP. The client uses this
/// resolver for the connection itself, so a DNS answer cannot change between validation and dialing.
pub(crate) struct LoopbackResolver;

impl reqwest::dns::Resolve for LoopbackResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            let host = name.as_str().to_string();
            let addrs: Vec<std::net::SocketAddr> = match tokio::net::lookup_host((host.as_str(), 0u16)).await {
                Ok(iter) => iter.collect(),
                Err(err) => return Err(Box::new(err) as Box<dyn std::error::Error + Send + Sync>),
            };
            if addrs.is_empty() || addrs.iter().any(|addr| !addr.ip().is_loopback()) {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::AddrNotAvailable,
                    format!("{host} did not resolve only to loopback addresses"),
                )) as Box<dyn std::error::Error + Send + Sync>);
            }
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// The schema the model is shown. A manifest that named none gets an empty object schema, which tells
/// the model the call takes no arguments rather than leaving it to invent some.
pub(crate) fn schema_of(manifest: &Manifest) -> Value {
    if manifest.parameters.is_object() {
        return manifest.parameters.clone();
    }
    serde_json::json!({ "type": "object", "properties": {} })
}

/// One entry of the scan: the manifest plus the folder it was read from.
#[derive(Debug)]
pub(crate) struct Found {
    pub(crate) manifest: Manifest,
    pub(crate) dir: PathBuf,
    pub(crate) manifest_path: PathBuf,
}

pub(crate) fn tools_root(exe_dir: &Path) -> PathBuf {
    exe_dir.join(MODULAR_TOOLS_FOLDER)
}

/// Walk `Release\tools` one level. A folder with no `tool.json` is not a tool and is left out in
/// silence; a folder whose manifest cannot be read is reported with the reason it could not, so an
/// enthusiast who mistyped `timout_ms` sees the sentence instead of a tool that will not appear.
/// Test-only: the live door is `discover_all`, which walks the release folder AND the flat data
/// folder; this single-root reader exists so the shipped-folder specification test reads the
/// release tree through the same rules the loader uses.
#[cfg(test)]
pub(crate) fn discover(exe_dir: &Path) -> (Vec<Found>, Vec<Value>) {
    discover_root(&tools_root(exe_dir))
}

/// Stage 4: the flat manifests the person drops beside the release, under their own data folder:
/// `<data_dir>\tools\<id>.json`, one manifest per file. The file's stem is its id - the same rule the
/// folder layout keeps - and a relative entrypoint resolves against the tools folder itself, so a
/// binary placed beside its manifest runs exactly like one in a tool folder. A file that is not a
/// readable manifest is reported with the reason, never silently skipped.
pub(crate) fn discover_flat(data_dir: &Path) -> (Vec<Found>, Vec<Value>) {
    let root = data_dir.join(MODULAR_TOOLS_FOLDER);
    let mut found = Vec::new();
    let mut rejected = Vec::new();
    let entries = match std::fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(_) => return (found, rejected),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if ext != "json" {
            continue;
        }
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) => {
                rejected.push(serde_json::json!({ "file": format!("{stem}.json"), "reason": format!("the manifest could not be read: {err}") }));
                continue;
            }
        };
        match parse_manifest(&text, &stem) {
            Ok(manifest) => found.push(Found {
                manifest,
                dir: root.clone(),
                manifest_path: path,
            }),
            Err(reason) => rejected.push(serde_json::json!({ "file": format!("{stem}.json"), "reason": reason })),
        }
    }
    (found, rejected)
}

/// The full scan the doors read: the folder tools under the release first, then the flat manifests
/// under the person's data folder. A flat manifest whose id a folder tool already holds is rejected by
/// name - the folder layout keeps its name, and one tool per id is the contract.
pub(crate) fn discover_all(exe_dir: &Path, data_dir: &Path) -> (Vec<Found>, Vec<Value>) {
    let (mut found, mut rejected) = discover_root(&tools_root(exe_dir));
    let (flat, flat_rejected) = discover_flat(data_dir);
    rejected.extend(flat_rejected);
    let mut taken: std::collections::BTreeSet<String> = found.iter().map(|entry| entry.manifest.id.clone()).collect();
    for entry in flat {
        let name = entry.manifest_path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        if taken.insert(entry.manifest.id.clone()) {
            found.push(entry);
        } else {
            rejected.push(serde_json::json!({ "file": name, "reason": format!("id {:?} is already taken by a folder tool", entry.manifest.id) }));
        }
    }
    found.sort_by(|a, b| a.manifest.id.cmp(&b.manifest.id));
    (found, rejected)
}

pub(crate) fn discover_root(root: &Path) -> (Vec<Found>, Vec<Value>) {
    let mut found = Vec::new();
    let mut rejected = Vec::new();
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(_) => return (found, rejected),
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let manifest_path = dir.join(MODULAR_MANIFEST_NAME);
        if !dir.is_dir() || !manifest_path.is_file() {
            continue;
        }
        let folder = dir
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_default();
        let text = match std::fs::read_to_string(&manifest_path) {
            Ok(text) => text,
            Err(err) => {
                rejected.push(serde_json::json!({ "folder": folder, "reason": format!("tool.json could not be read: {err}") }));
                continue;
            }
        };
        match parse_manifest(&text, &folder) {
            Ok(manifest) => found.push(Found {
                manifest,
                dir,
                manifest_path,
            }),
            Err(reason) => rejected.push(serde_json::json!({ "folder": folder, "reason": reason })),
        }
    }
    found.sort_by(|a, b| a.manifest.id.cmp(&b.manifest.id));
    (found, rejected)
}

/// The person's own switches: `{"disabled": ["id", ...]}`. A missing file or a missing key means every
/// tool is at its manifest default, which is what a fresh release looks like.
fn state_path(data_dir: &Path) -> PathBuf {
    data_dir.join(MODULAR_STATE_FILE)
}

/// One list out of the state file. `disabled` gates the tool; `chat_grants` is the person's answer to a
/// manifest that asked for approval, recorded by a switch in App settings -> Tools rather than by a
/// dialog in the middle of a run (a blocking dialog parks the renderer and the run stops reading its own
/// stream, which is the failure this release already refused elsewhere).
fn state_list(data_dir: &Path, key: &str) -> Vec<String> {
    let text = match std::fs::read_to_string(state_path(data_dir)) {
        Ok(text) => text,
        Err(_) => return Vec::new(),
    };
    serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| v.get(key).and_then(Value::as_array).cloned())
        .map(|list| {
            list.iter()
                .filter_map(|entry| entry.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn disabled_ids(data_dir: &Path) -> Vec<String> {
    let mut list = state_list(data_dir, "disabled");
    if let Ok(registry) = crate::api::modules_registry::load(data_dir) {
        for row in registry.modules.values() {
            if row.state == crate::api::modules_registry::ModuleState::Disabled {
                if !list.iter().any(|item| item == &row.id) {
                    list.push(row.id.clone());
                }
            } else {
                // A persisted non-disabled row is authoritative over an older legacy switch.
                list.retain(|item| item != &row.id);
            }
        }
    }
    list.sort();
    list.dedup();
    list
}

/// Which approval-required tools the person has let the chat call. Turning this on is the gesture the
/// manifest asked for; without it a chat call is refused before the tool starts.
pub(crate) fn chat_grants(data_dir: &Path) -> Vec<String> {
    state_list(data_dir, "chat_grants")
}

/// The chat grant for one tool: on only where the manifest asked for approval and the person said yes.
pub(crate) fn chat_granted(data_dir: &Path, id: &str) -> bool {
    chat_grants(data_dir).iter().any(|entry| entry == id)
}

/// Replace one list in the state file, leaving the other key alone.
fn write_state_list(data_dir: &Path, key: &str, list: &[String]) -> Result<(), String> {
    let path = state_path(data_dir);
    let mut kept = std::fs::read_to_string(&path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    let mut sorted = list.to_vec();
    sorted.sort();
    sorted.dedup();
    kept.insert(key.to_string(), Value::Array(sorted.iter().map(|entry| Value::String(entry.clone())).collect()));
    let value = Value::Object(kept);
    let temp = path.with_extension("json.tmp");
    let written = std::fs::File::create(&temp).and_then(|mut file| {
        serde_json::to_writer_pretty(&mut file, &value).map_err(|err| std::io::Error::new(std::io::ErrorKind::Other, err))?;
        file.flush()?;
        Ok(())
    });
    match written {
        Ok(()) => std::fs::rename(&temp, &path).map_err(|err| format!("the switch could not be stored: {err}")),
        Err(err) => {
            let _ = std::fs::remove_file(&temp);
            Err(format!("the switch could not be written: {err}"))
        }
    }
}

/// Record the approval a manifest asked for, or take it back. Refused for a tool that never asked, so
/// the grant list stays a list of real doors and not a place a name can be parked.
pub(crate) fn set_chat_grant(data_dir: &Path, id: &str, allowed: bool, asked: bool) -> Result<(), String> {
    if !id_is_safe(id) {
        return Err(format!("{id:?} is not a tool id of this host"));
    }
    if !asked && !allowed {
        return Err(format!("{id} never asked for approval, so there is nothing to take back"));
    }
    if !asked {
        return Err(format!("{id} does not ask for approval, so there is nothing to grant"));
    }
    let mut list = chat_grants(data_dir);
    list.retain(|entry| entry != id);
    if allowed {
        list.push(id.to_string());
    }
    write_state_list(data_dir, "chat_grants", &list)
}

/// Write one switch: the tool's own on/off, leaving the approval grants alone.
pub(crate) fn set_enabled(data_dir: &Path, id: &str, on: bool) -> Result<(), String> {
    if !id_is_safe(id) {
        return Err(format!("{id:?} is not a tool id this host would have registered"));
    }
    let existing = crate::api::modules_registry::record(data_dir, id)?;
    if existing.as_ref().map(|row| row.state == crate::api::modules_registry::ModuleState::Removed).unwrap_or(false) {
        return Err(format!("{id} is removed; restore or install it explicitly before changing its switch"));
    }
    let mut row = existing.unwrap_or_else(|| {
        crate::api::modules_registry::implicit_record(id, id, crate::api::modules_registry::ModuleKind::Builtin)
    });
    row.state = if on { crate::api::modules_registry::ModuleState::Available } else { crate::api::modules_registry::ModuleState::Disabled };
    row.reason = None;
    crate::api::modules_registry::put(data_dir, row)?;
    let mut list = disabled_ids(data_dir);
    list.retain(|entry| entry != id);
    if !on {
        list.push(id.to_string());
    }
    write_state_list(data_dir, "disabled", &list)
}

/// One tool as the UI and the model see it. `runtime_badge` is the word the Settings plate prints;
/// `command` is what would really run, so a person can read the command before trusting the tool.
pub(crate) fn describe(found: &Found, data_dir: &Path) -> Value {
    let id = found.manifest.id.clone();
    let disabled = disabled_ids(data_dir);
    let registry_state = crate::api::modules_registry::modular_state(data_dir, &id);
    let registry_error = registry_state.as_ref().err().cloned();
    let state = registry_state.as_ref().copied().unwrap_or(crate::api::modules_registry::ModuleState::Available);
    let removed = state == crate::api::modules_registry::ModuleState::Removed;
    let switched_off = disabled.iter().any(|entry| entry == &id) || state == crate::api::modules_registry::ModuleState::Disabled;
    let enabled = found.manifest.enabled && !switched_off && !removed && registry_error.is_none();
    let timeout = timeout_ms_of(&found.manifest).unwrap_or(MODULAR_DEFAULT_TIMEOUT_MS);
    let mut note = String::new();
    if let Some(ref reason) = registry_error {
        note = format!("the module registry is unreadable; execution is blocked: {reason}");
    } else if removed {
        note = String::from("removed by the user; an explicit restore or install is required");
    } else if !found.manifest.enabled {
        note = String::from("turned off by the manifest author");
    } else if switched_off {
        note = String::from("turned off here (App settings -> Tools)");
    }
    let entrypoint = if found.manifest.entrypoint.trim().is_empty() {
        found.manifest.command.clone()
    } else {
        found.manifest.entrypoint.clone()
    };
    let command = match found.manifest.runtime.as_str() {
        "executable" => {
            let mut line = vec![entrypoint.clone()];
            line.extend(found.manifest.args.iter().cloned());
            line.join(" ")
        }
        _ => format!(
            "{} {}",
            if found.manifest.method.is_empty() {
                String::from("POST")
            } else {
                found.manifest.method.to_uppercase()
            },
            entrypoint
        ),
    };
    serde_json::json!({
        "id": found.manifest.id,
        "name": if found.manifest.name.trim().is_empty() { found.manifest.id.clone() } else { found.manifest.name.clone() },
        "description": found.manifest.description,
        "kind": "modular",
        "category": "modular",
        "runtime": found.manifest.runtime,
        "runtime_badge": match found.manifest.runtime.as_str() {
            "executable" => "Native CLI",
            _ => "HTTP",
        },
        "runtime_how": match found.manifest.runtime.as_str() {
            "executable" => String::from("this process, in a one-shot job object"),
            _ => String::from("one loopback request, no retry"),
        },
        "enabled": enabled,
        "module_state": if registry_error.is_some() { String::from("unreadable") } else { state.as_str().to_string() },
        "module_kind": "builtin",
        "tombstone": removed,
        "registry_error": registry_error,
        "manifest_enabled": found.manifest.enabled,
        "approval_required": found.manifest.approval_required,
        "chat_granted": chat_granted(data_dir, &found.manifest.id),
        "timeout_ms": timeout,
        "parameters": schema_of(&found.manifest),
        "entrypoint": entrypoint,
        "args": found.manifest.args,
        "working_dir": found.manifest.working_dir,
        "dir": crate::api::tools::display_path(&found.dir),
        "manifest": crate::api::tools::display_path(&found.manifest_path),
        "command": command,
        "endpoint": format!("POST /api/tools/modular/run"),
        "note": note,
    })
}

/// `GET /api/tools/modular` and the list the model directive is built from.
pub(crate) fn listing(exe_dir: &Path, data_dir: &Path) -> Value {
    let (found, rejected) = discover_all(exe_dir, data_dir);
    let tools: Vec<Value> = found.iter().map(|entry| describe(entry, data_dir)).collect();
    let enabled = tools.iter().filter(|t| t["enabled"].as_bool().unwrap_or(false)).count();
    serde_json::json!({
        "ok": true,
        "tools": tools,
        "rejected": rejected,
        "root": crate::api::tools::display_path(&tools_root(exe_dir)),
        "note": format!(
            "{} modular tool{} in {}, {} enabled. {}",
            tools.len(),
            if tools.len() == 1 { "" } else { "s" },
            crate::api::tools::display_path(&tools_root(exe_dir)),
            enabled,
            if rejected.is_empty() { "Every manifest on this disk reads clean.".to_string() } else { format!("{} folder{} refused: see rejected.", rejected.len(), if rejected.len() == 1 { " was" } else { "s were" }) }
        ),
    })
}

/// The names the chat loop and the Tools selector work with.
pub(crate) fn enabled_tools(exe_dir: &Path, data_dir: &Path) -> Vec<Value> {
    let (found, _) = discover_all(exe_dir, data_dir);
    found
        .iter()
        .map(|entry| describe(entry, data_dir))
        .filter(|tool| tool["enabled"].as_bool().unwrap_or(false))
        .collect()
}

/// Frame 0's notice about the modular tools. A model that is not told the tool exists cannot call it,
/// and a model that is told about a tool the person switched off will call it and read a refusal, so
/// this is built from the enabled list only, on every prompt.
pub(crate) fn directive(exe_dir: &Path, data_dir: &Path) -> String {
    let tools = enabled_tools(exe_dir, data_dir);
    if tools.is_empty() {
        return String::new();
    }
    let mut lines = vec![String::from(
        "Modular tools installed under Release\\tools (one folder per tool, discovered at call time).",
    )];
    for tool in tools {
        let name = tool["name"].as_str().unwrap_or("");
        let id = tool["id"].as_str().unwrap_or("");
        let description = tool["description"].as_str().unwrap_or("");
        let approval = if tool["approval_required"].as_bool().unwrap_or(false) {
            " Asks the person for approval before it runs."
        } else {
            ""
        };
        let schema = tool["parameters"].to_string();
        lines.push(format!(
            "- {name} (id {id}, runtime {}, timeout {} ms): {description}{approval} Arguments schema: {schema}",
            tool["runtime_badge"].as_str().unwrap_or(""),
            tool["timeout_ms"].as_u64().unwrap_or(MODULAR_DEFAULT_TIMEOUT_MS),
        ));
    }
    lines.push(String::from(
        "Call one by putting its id in a tool call whose arguments are the JSON object its schema describes.",
    ));
    lines.join("\n")
}

/// What one child produced. Kept as a plain record so both adapters and the tests read the same fields.
pub(crate) struct ProcessOutcome {
    pub(crate) program: String,
    pub(crate) argv: Vec<String>,
    pub(crate) cwd: String,
    pub(crate) exit_code: i32,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) duration_ms: u64,
    pub(crate) timed_out: bool,
    pub(crate) job: String,
    pub(crate) spawn_error: Option<String>,
    pub(crate) stdin_written: bool,
}

#[cfg(any(not(windows), test))]
async fn read_bounded<R>(mut reader: R, cap: usize) -> Result<(Vec<u8>, bool), String>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    use tokio::io::AsyncReadExt;
    let mut data = Vec::with_capacity(cap.min(8192));
    let mut buffer = [0u8; 8192];
    let mut truncated = false;
    loop {
        let read = reader.read(&mut buffer).await.map_err(|err| err.to_string())?;
        if read == 0 {
            break;
        }
        let remaining = cap.saturating_sub(data.len());
        let take = read.min(remaining);
        if take > 0 {
            data.extend_from_slice(&buffer[..take]);
        }
        if take < read {
            truncated = true;
        }
    }
    Ok((data, truncated))
}

fn with_truncation_marker(bytes: Vec<u8>, truncated: bool) -> Vec<u8> {
    if !truncated {
        return bytes;
    }
    // Append ASCII marker bytes without lossy-decoding the capture before the shared decoder runs.
    let mut marked = bytes;
    marked.extend_from_slice(b"\n...[TRUNCATED]...");
    marked
}

pub(crate) fn push_bounded_chunk(data: &mut Vec<u8>, truncated: &mut bool, chunk: &[u8], cap: usize) {
    let remaining = cap.saturating_sub(data.len());
    let take = chunk.len().min(remaining);
    if take > 0 {
        data.extend_from_slice(&chunk[..take]);
    }
    if take < chunk.len() {
        *truncated = true;
    }
}

pub(crate) async fn read_response_bounded(mut response: reqwest::Response, cap: usize) -> Result<(Vec<u8>, bool), String> {
    let mut data = Vec::with_capacity(cap.min(8192));
    let mut truncated = false;
    while let Some(chunk) = response.chunk().await.map_err(|err| err.to_string())? {
        push_bounded_chunk(&mut data, &mut truncated, &chunk, cap);
        if truncated {
            break;
        }
    }
    Ok((data, truncated))
}

pub(crate) async fn run_process(
    program: &str,
    argv: &[String],
    cwd: &Path,
    stdin: Option<&str>,
    timeout_ms: u64,
) -> ProcessOutcome {
    let started = std::time::Instant::now();
    let mut outcome = ProcessOutcome {
        program: program.to_string(),
        argv: argv.to_vec(),
        cwd: cwd.to_string_lossy().to_string(),
        exit_code: -1,
        stdout: String::new(),
        stderr: String::new(),
        duration_ms: 0,
        timed_out: false,
        job: String::from("no one-shot job on this host"),
        spawn_error: None,
        stdin_written: false,
    };
    let mut spec = crate::process_runner::ProcessSpec::new(program, cwd, Duration::from_millis(timeout_ms))
        .args(argv.to_vec())
        .env_allowlist(Vec::new())
        .output_caps(MODULAR_MAX_OUTPUT_CHARS.saturating_mul(4), MODULAR_MAX_OUTPUT_CHARS.saturating_mul(4))
        .max_stdin_bytes(MODULAR_MAX_STDIN_BYTES);
    if let Some(payload) = stdin {
        spec = spec.stdin(payload.as_bytes().to_vec());
    }
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    match crate::process_runner::run_async(spec, cancel).await {
        Ok(result) => {
            outcome.exit_code = result.exit_code;
            outcome.timed_out = result.timed_out;
            outcome.job = result.job;
            outcome.stdin_written = result.stdin_written;
            if let Some(reason) = result.cleanup_error {
                outcome.spawn_error = Some(format!("the tool job cleanup failed: {reason}"));
            }
            if !result.timed_out && !result.cancelled {
                outcome.stdout = decode_capture(&with_truncation_marker(result.stdout, result.stdout_truncated));
                outcome.stderr = decode_capture(&with_truncation_marker(result.stderr, result.stderr_truncated));
            }
            if result.cancelled {
                outcome.spawn_error = Some(String::from("the tool process was cancelled"));
            }
        }
        Err(err) => outcome.spawn_error = Some(format!("could not start {program}: {err}")),
    }
    outcome.duration_ms = started.elapsed().as_millis() as u64;
    outcome
}

/// Child stdout/stderr are byte captures, not files to re-encode. Reuse the command decoder's UTF-8,
/// CP866/CP1251 and Windows code-page contract; only this capture path removes a leading UTF-8 BOM.
fn decode_capture(bytes: &[u8]) -> String {
    let decoded = crate::api::tools::decode_capture(bytes);
    let text = decoded.strip_prefix('\u{feff}').unwrap_or(&decoded);
    if text.chars().count() > MODULAR_MAX_OUTPUT_CHARS {
        let head: String = text.chars().take(MODULAR_MAX_OUTPUT_CHARS).collect();
        return format!("{head}\n...[TRUNCATED]...");
    }
    text.to_string()
}

/// The JSON a tool is handed on stdin: the arguments object exactly as the caller sent it. Kept pure so
/// the size rule and the exact bytes a tool sees are pinned by a test.
pub(crate) fn stdin_payload(args: &Value) -> Result<String, String> {
    let text = serde_json::to_string(args).unwrap_or_else(|_| String::from("{}"));
    if text.len() > MODULAR_MAX_STDIN_BYTES {
        return Err(format!(
            "the arguments are {} bytes; {MODULAR_MAX_STDIN_BYTES} is the ceiling a tool is handed on stdin",
            text.len()
        ));
    }
    Ok(text)
}

/// The tool's own stdout as a JSON object. Anything else is `bad_output` with the raw bytes beside the
/// reason: the person sees what the tool actually printed instead of an empty plate.
pub(crate) fn parse_tool_answer(stdout: &str) -> (Option<Value>, Option<String>) {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return (None, Some(String::from("the tool printed nothing on stdout; the contract is one JSON object")));
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(value) if value.is_object() => (Some(value), None),
        Ok(value) => (
            None,
            Some(format!(
                "the tool answered with {} where the contract is one JSON object",
                if value.is_array() { "an array" } else { "a bare value" }
            )),
        ),
        Err(err) => {
            let head: String = trimmed.chars().take(400).collect();
            (None, Some(format!("the tool's stdout is not JSON ({err}); it began: {head}")))
        }
    }
}

/// The working directory a tool runs in: its own folder, or the subfolder `working_dir` names. A
/// `working_dir` that escapes the tool folder is refused at the call, because a manifest written by an
/// enthusiast must not be able to aim a tool at the release root or at a neighbouring disk.
pub(crate) fn workdir_of(dir: &Path, working_dir: &str) -> Result<PathBuf, String> {
    let gate = crate::path_gate::PathGate::new(dir, crate::path_gate::Scope::Workspace).require_relative(true);
    if working_dir.trim().is_empty() {
        let canonical = gate.canonical_root()?;
        if !canonical.is_dir() {
            return Err(format!("the tool folder {0:?} is not a directory", dir));
        }
        return Ok(dir.to_path_buf());
    }
    gate.resolve(working_dir, crate::path_gate::AccessMode::List)
        .map_err(|reason| format!("working_dir {working_dir:?} was refused: {reason}"))
}

/// The program and argv an executable tool runs. A bare name is left bare for PATH to answer; a path is
/// checked against the tool folder, where a relative spelling must land, or is accepted as an absolute
/// file the person put on this machine.
pub(crate) fn executable_command(dir: &Path, manifest: &Manifest) -> Result<(String, Vec<String>), String> {
    let named = if manifest.command.trim().is_empty() {
        manifest.entrypoint.clone()
    } else {
        manifest.command.clone()
    };
    let joined = dir.join(&named);
    if joined.is_file() {
        return Ok((joined.to_string_lossy().to_string(), manifest.args.clone()));
    }
    let absolute = PathBuf::from(&named);
    if named.contains('\\') || named.contains('/') || named.contains(':') {
        if absolute.is_file() {
            return Ok((named, manifest.args.clone()));
        }
        return Err(format!("{named} is not a file on this disk"));
    }
    Ok((named, manifest.args.clone()))
}

/// Run one modular tool for `POST /api/tools/modular/run` and for the chat loop. The answer always
/// carries the real stdin and stdout of the call, so a Test Run shows what happened rather than what
/// the manifest promised would happen.
#[cfg(test)]
pub(crate) async fn run(exe_dir: &Path, data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    run_with_plan_mode(exe_dir, data_dir, body, false).await
}

pub(crate) async fn run_with_plan_mode(exe_dir: &Path, data_dir: &Path, body: &[u8], plan_mode: bool) -> (Value, StatusCode) {
    let parsed: Value = if body.is_empty() {
        Value::Null
    } else {
        match serde_json::from_slice(body) {
            Ok(value) => value,
            Err(err) => {
                return (
                    serde_json::json!({ "ok": false, "error": format!("the body is not JSON: {err}") }),
                    StatusCode::BAD_REQUEST,
                );
            }
        }
    };
    let id = parsed.get("id").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if !id_is_safe(&id) {
        return (
            serde_json::json!({ "ok": false, "error": format!("{id:?} is not a tool id of this host") }),
            StatusCode::BAD_REQUEST,
        );
    }
    if plan_mode {
        return (crate::api::tools::plan_mode_tool_refusal(&id), StatusCode::FORBIDDEN);
    }
    let (found, rejected) = discover_all(exe_dir, data_dir);
    let entry = match found.iter().find(|tool| tool.manifest.id == id) {
        Some(entry) => entry,
        None => {
            let why = rejected
                .iter()
                .find(|item| item["folder"].as_str() == Some(id.as_str()))
                .and_then(|item| item["reason"].as_str())
                .map(|reason| format!("its manifest was refused at the scan: {reason}"))
                .unwrap_or_else(|| format!("no folder named {id} with a tool.json sits in {}", crate::api::tools::display_path(&tools_root(exe_dir))));
            return (serde_json::json!({ "ok": false, "id": id, "error": why }), StatusCode::NOT_FOUND);
        }
    };
    let described = describe(entry, data_dir);
    if let Some(reason) = described["registry_error"].as_str() {
        return crate::api::modules_registry::registry_refusal(reason);
    }
    if described["module_state"].as_str() == Some("removed") {
        return crate::api::modules_registry::execution_refusal(&id, crate::api::modules_registry::ModuleState::Removed);
    }
    if !described["enabled"].as_bool().unwrap_or(false) {
        return (
            serde_json::json!({
                "ok": false,
                "id": id,
                "status": "disabled",
                "error": described["note"].as_str().unwrap_or("this tool is switched off"),
            }),
            StatusCode::FORBIDDEN,
        );
    }
    let args = match parsed.get("args") {
        Some(value) if value.is_object() => value.clone(),
        Some(Value::Null) | None => Value::Object(serde_json::Map::new()),
        Some(other) => {
            return (
                serde_json::json!({ "ok": false, "id": id, "error": format!("args must be a JSON object, not {}", other) }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    // The approval door is checked after the request shape, so a malformed call is answered as the
    // malformed call it is (400) rather than borrowing the door's 403, and before anything is started.
    if entry.manifest.approval_required && !chat_granted(data_dir, &id) {
        return (
            serde_json::json!({
                "ok": false,
                "id": id,
                "status": "approval_required",
                "approval_required": true,
                "name": described["name"],
                "error": format!(
                    "{} asks the person before it runs and no grant is recorded. Nothing was started. Run it from App settings -> Tools (Test Run), or turn on Allow in chat for it and call again.",
                    described["name"].as_str().unwrap_or(id.as_str())
                ),
            }),
            StatusCode::FORBIDDEN,
        );
    }
    let timeout_ms = match timeout_ms_of(&entry.manifest) {
        Ok(ms) => ms,
        Err(why) => return (serde_json::json!({ "ok": false, "id": id, "error": why }), StatusCode::BAD_REQUEST),
    };
    let stdin = match stdin_payload(&args) {
        Ok(text) => text,
        Err(why) => return (serde_json::json!({ "ok": false, "id": id, "error": why }), StatusCode::BAD_REQUEST),
    };
    let cwd = match workdir_of(&entry.dir, &entry.manifest.working_dir) {
        Ok(path) => path,
        Err(why) => return (serde_json::json!({ "ok": false, "id": id, "error": why }), StatusCode::BAD_REQUEST),
    };
    match entry.manifest.runtime.as_str() {
        "http" => {
            let (value, status) = run_http(entry, &args, timeout_ms).await;
            (with_echo(&value, &stdin), status)
        }
        _ => {
            let (program, argv) = match executable_command(&entry.dir, &entry.manifest) {
                Ok(pair) => pair,
                Err(why) => return (serde_json::json!({ "ok": false, "id": id, "error": why }), StatusCode::BAD_REQUEST),
            };
            let outcome = run_process(&program, &argv, &cwd, Some(&stdin), timeout_ms).await;
            (process_answer(&outcome, &described, &stdin), StatusCode::OK)
        }
    }
}

/// The http branch keeps its own echo line so the plate reads the same shape as the process branches.
fn with_echo(value: &Value, stdin: &str) -> Value {
    let mut out = value.clone();
    if let Some(map) = out.as_object_mut() {
        map.entry("stdin".to_string()).or_insert_with(|| Value::String(stdin.to_string()));
    }
    out
}

/// A tool that ran and failed answers 200 with `ok: false` and its own exit code: the failure is the
/// answer the model must read and chain from, not a transport error. A tool that could not be started
/// at all is the same shape with `status: "error"`, because the person's next move is in the plate, not
/// in an HTTP code.
fn process_answer(outcome: &ProcessOutcome, described: &Value, stdin: &str) -> Value {
    let mut answer = serde_json::json!({
        "ok": false,
        "id": described["id"],
        "name": described["name"],
        "runtime": described["runtime"],
        "program": outcome.program,
        "argv": outcome.argv,
        "cwd": outcome.cwd,
        "job": outcome.job,
        "stdin": stdin,
        "stdin_sent": outcome.stdin_written,
        "duration_ms": outcome.duration_ms,
        "exit_code": outcome.exit_code,
        "timed_out": outcome.timed_out,
        "stdout": outcome.stdout,
        "stderr": outcome.stderr,
    });
    if let Some(err) = &outcome.spawn_error {
        answer["error"] = Value::String(err.clone());
        answer["status"] = Value::String("error".into());
        return answer;
    }
    if outcome.timed_out {
        answer["status"] = Value::String("timeout".into());
        answer["error"] = Value::String(format!(
            "the tool was cut at {} ms and its job closed with it; the child tree died with it",
            described["timeout_ms"].as_u64().unwrap_or(MODULAR_DEFAULT_TIMEOUT_MS)
        ));
        return answer;
    }
    let (result, reason) = parse_tool_answer(&outcome.stdout);
    if let Some(reason) = reason {
        answer["status"] = Value::String("bad_output".into());
        answer["error"] = Value::String(reason);
        return answer;
    }
    answer["ok"] = Value::Bool(outcome.exit_code == 0);
    answer["status"] = Value::String(if outcome.exit_code == 0 { "ok".into() } else { "failed".into() });
    answer["result"] = result.unwrap_or(Value::Null);
    if outcome.exit_code != 0 {
        answer["error"] = Value::String(format!(
            "the tool exited {code}; its own answer is beside this line",
            code = outcome.exit_code
        ));
    }
    answer
}

/// The webhook branch: one POST (or GET) to a loopback URL, the arguments as the JSON body, the answer
/// read back as JSON. One attempt, no retry: a webhook that refused once is reported as refused.
pub(crate) async fn run_http(entry: &Found, args: &Value, timeout_ms: u64) -> (Value, StatusCode) {
    if !loopback_url(&entry.manifest.entrypoint) {
        return (
            serde_json::json!({ "ok": false, "id": entry.manifest.id, "status": "error", "error": "the HTTP target is not an allowed loopback URL" }),
            StatusCode::OK,
        );
    }
    let ceiling = Duration::from_millis(timeout_ms);
    let client = match reqwest::Client::builder()
        .timeout(ceiling)
        .connect_timeout(Duration::from_millis(800))
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(std::sync::Arc::new(LoopbackResolver))
        .no_proxy()
        .build()
    {
        Ok(client) => client,
        Err(err) => {
            return (
                serde_json::json!({ "ok": false, "id": entry.manifest.id, "status": "error", "error": format!("the request could not be built: {err}") }),
                StatusCode::OK,
            );
        }
    };
    let method = if entry.manifest.method.is_empty() {
        reqwest::Method::POST
    } else {
        reqwest::Method::from_bytes(entry.manifest.method.to_uppercase().as_bytes())
            .unwrap_or_else(|_| reqwest::Method::POST)
    };
    let mut request = client.request(method.clone(), entry.manifest.entrypoint.as_str());
    for (key, value) in &entry.manifest.headers {
        request = request.header(key.as_str(), value.as_str());
    }
    if method.as_str() != "GET" {
        request = request.json(args);
    }
    let started = std::time::Instant::now();
    let base = serde_json::json!({
        "ok": false,
        "id": entry.manifest.id,
        "name": entry.manifest.name,
        "runtime": "http",
        "url": entry.manifest.entrypoint,
        "method": method.as_str(),
        "timeout_ms": timeout_ms,
    });
    match request.send().await {
        Ok(response) => {
            let code = response.status().as_u16();
            let (bytes, truncated) = match read_response_bounded(response, MODULAR_MAX_OUTPUT_CHARS.saturating_mul(4)).await {
                Ok(value) => value,
                Err(err) => {
                    let mut answer = base.clone();
                    answer["duration_ms"] = Value::from(started.elapsed().as_millis() as u64);
                    answer["status"] = Value::String("error".into());
                    answer["error"] = Value::String(format!("the response could not be read: {err}"));
                    return (answer, StatusCode::OK);
                }
            };
            let text = decode_capture(&with_truncation_marker(bytes, truncated));
            let mut answer = base;
            answer["http_status"] = Value::from(code);
            answer["duration_ms"] = Value::from(started.elapsed().as_millis() as u64);
            answer["stdout"] = Value::String(text.clone());
            let (result, reason) = parse_tool_answer(&text);
            match result {
                Some(value) => {
                    answer["ok"] = Value::Bool(code < 400);
                    answer["status"] = Value::String(if code < 400 { "ok".into() } else { "failed".into() });
                    answer["result"] = value;
                }
                None => {
                    answer["status"] = Value::String("bad_output".into());
                    answer["error"] = Value::String(reason.unwrap_or_default());
                }
            }
            (answer, StatusCode::OK)
        }
        Err(err) => {
            let mut answer = base;
            answer["duration_ms"] = Value::from(started.elapsed().as_millis() as u64);
            answer["status"] = if err.is_timeout() { "timeout".into() } else { "error".into() };
            answer["error"] = Value::String(format!(
                "{} could not be reached: {err}",
                entry.manifest.entrypoint
            ));
            (answer, StatusCode::OK)
        }
    }
}

/// `POST /api/tools/modular/grant` {"id","allowed"}: the person's answer to a manifest that asked for
/// approval before the chat may call it. The manifest is re-read here, so a grant cannot be parked on a
/// name that has no folder or never asked.
pub(crate) fn grant(exe_dir: &Path, data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let id = parsed.get("id").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let Some(allowed) = parsed.get("allowed").and_then(Value::as_bool) else {
        return (
            serde_json::json!({ "ok": false, "error": "the body needs {\"id\": \"...\", \"allowed\": true|false}" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let (found, _) = discover_all(exe_dir, data_dir);
    let asked = found
        .iter()
        .find(|entry| entry.manifest.id == id)
        .map(|entry| entry.manifest.approval_required)
        .unwrap_or(false);
    match set_chat_grant(data_dir, &id, allowed, asked) {
        Ok(()) => (
            serde_json::json!({ "ok": true, "id": id, "allowed": allowed, "chat_grants": chat_grants(data_dir) }),
            StatusCode::OK,
        ),
        Err(why) => (serde_json::json!({ "ok": false, "id": id, "error": why }), StatusCode::BAD_REQUEST),
    }
}

/// `POST /api/tools/modular/toggle` {"id","enabled"}.
pub(crate) fn toggle(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let id = parsed.get("id").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let on = parsed.get("enabled").and_then(Value::as_bool);
    let Some(on) = on else {
        return (
            serde_json::json!({ "ok": false, "error": "the body needs {\"id\": \"...\", \"enabled\": true|false}" }),
            StatusCode::BAD_REQUEST,
        );
    };
    match set_enabled(data_dir, &id, on) {
        Ok(()) => (
            serde_json::json!({ "ok": true, "id": id, "enabled": on, "disabled": disabled_ids(data_dir) }),
            StatusCode::OK,
        ),
        Err(why) => (serde_json::json!({ "ok": false, "id": id, "error": why }), StatusCode::BAD_REQUEST),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_decoder_handles_cyrillic_pages_and_bom() {
        let phrase = "Привет мир";
        assert_eq!(decode_capture(phrase.as_bytes()), phrase);
        let mut with_bom = vec![0xEF, 0xBB, 0xBF];
        with_bom.extend_from_slice(phrase.as_bytes());
        assert_eq!(decode_capture(&with_bom), phrase);
        assert_eq!(decode_capture(b"plain ASCII capture"), "plain ASCII capture");
        let cp866 = [0x8F, 0xE0, 0xA8, 0xA2, 0xA5, 0xE2, 0x20, 0xAC, 0xA8, 0xE0];
        assert_eq!(decode_capture(&cp866), phrase);
        let cp1251 = [0xCF, 0xF0, 0xE8, 0xE2, 0xE5, 0xF2, 0x20, 0xEC, 0xE8, 0xF0];
        assert_eq!(decode_capture(&cp1251), phrase);
    }

    #[test]
    fn invalid_capture_bytes_keep_the_ascii_tail_without_panicking() {
        let decoded = decode_capture(&[0xF0, 0x28, 0x8C, 0x28]);
        assert!(decoded.ends_with('('), "invalid bytes must not drop the ASCII tail: {decoded:?}");
    }

    /// A scratch folder under the system temp folder, removed when the test ends: a real path on a real
    /// disk, so nothing here is a stand-in for the filesystem, and nothing is written into the release.
    fn scratch(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("unstrata-modular-{}-{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("scratch folder");
        base
    }

    /// The manifest every test starts from, as a value so a test can change one field by name instead of
    /// editing a serialised string and hoping the key spacing still matches.
    fn manifest_value(id: &str, runtime: &str) -> Value {
        serde_json::json!({
            "id": id,
            "name": "Demo tool",
            "description": "A tool the tests install.",
            "runtime": runtime,
            "entrypoint": "tool.exe",
            "args": [],
            "timeout_ms": 5000,
            "enabled": true,
            "approval_required": false,
            "parameters": { "type": "object", "properties": { "text": { "type": "string" } }, "required": ["text"] }
        })
    }

    fn write_manifest(dir: &Path, value: &Value) {
        std::fs::create_dir_all(dir).expect("tool folder");
        std::fs::write(dir.join(MODULAR_MANIFEST_NAME), serde_json::to_vec(value).expect("manifest json"))
            .expect("manifest");
    }

    #[test]
    fn a_clean_manifest_parses_and_keeps_its_schema() {
        let text = manifest_value("demo_tool", "executable").to_string();
        let manifest = parse_manifest(&text, "demo_tool").expect("the manifest reads clean");
        assert_eq!(manifest.id, "demo_tool");
        assert_eq!(manifest.runtime, "executable");
        assert_eq!(timeout_ms_of(&manifest).expect("timeout"), 5000);
        assert!(manifest.enabled, "a manifest that says nothing about the switch is on");
        assert!(!manifest.approval_required);
        let schema = schema_of(&manifest);
        assert_eq!(schema["properties"]["text"]["type"], "string", "the schema the model is shown is the authored one");
    }

    #[test]
    fn a_typo_in_a_key_is_refused_not_ignored() {
        let mut value = manifest_value("demo_tool", "executable");
        let ms = value["timeout_ms"].take();
        value.as_object_mut().expect("object").remove("timeout_ms");
        value["timout_ms"] = ms;
        let why = parse_manifest(&value.to_string(), "demo_tool").expect_err("a misspelt key must not pass");
        assert!(why.contains("timout_ms"), "the reason names the key: {why}");
    }

    #[test]
    fn a_folder_rename_cannot_leave_the_old_id_behind() {
        let text = manifest_value("demo_tool", "executable").to_string();
        let why = parse_manifest(&text, "other_folder").expect_err("a mismatched folder is refused");
        assert!(why.contains("does not match the folder"), "{why}");
    }

    #[test]
    fn an_id_carrying_a_separator_is_refused_before_any_path_is_built() {
        assert!(!id_is_safe(""));
        assert!(!id_is_safe(".."));
        assert!(!id_is_safe("../bin"));
        assert!(!id_is_safe("a\\b"));
        assert!(!id_is_safe("a:b"));
        assert!(!id_is_safe("Upper"));
        assert!(id_is_safe("word_counter"));
        let mut value = manifest_value("escape_tool", "executable");
        value["id"] = Value::String("../../bin".to_string());
        assert!(parse_manifest(&value.to_string(), "../../bin").is_err(), "a path-shaped id never reaches the scanner");
    }

    #[test]
    fn an_unknown_runtime_names_the_three_this_host_runs() {
        let mut value = manifest_value("demo_tool", "executable");
        value["runtime"] = Value::String("javascript".to_string());
        let why = parse_manifest(&value.to_string(), "demo_tool").expect_err("there is no adapter for javascript");
        assert!(why.contains("executable, http"), "{why}");
    }

    #[test]
    fn a_timeout_outside_the_band_is_refused_rather_than_clamped() {
        let mut low = manifest_value("demo_tool", "executable");
        low["timeout_ms"] = Value::from(50);
        let why = parse_manifest(&low.to_string(), "demo_tool").expect_err("50 ms is under the floor");
        assert!(why.contains("floor"), "{why}");
        let mut high = manifest_value("demo_tool", "executable");
        high["timeout_ms"] = Value::from(99_999_999u64);
        let why = parse_manifest(&high.to_string(), "demo_tool").expect_err("27 hours is over the ceiling");
        assert!(why.contains("ceiling"), "{why}");
        let mut absent = manifest_value("demo_tool", "executable");
        absent.as_object_mut().expect("object").remove("timeout_ms");
        let manifest = parse_manifest(&absent.to_string(), "demo_tool").expect("no timeout is legal");
        assert_eq!(timeout_ms_of(&manifest).expect("default"), MODULAR_DEFAULT_TIMEOUT_MS);
    }

    #[test]
    fn an_http_tool_must_name_a_loopback_url() {
        assert!(loopback_url("http://127.0.0.1:47931/api/engine"));
        assert!(loopback_url("http://localhost:8080/hooks/tool"));
        assert!(loopback_url("http://[::1]:8080/x"));
        assert!(!loopback_url("https://example.com/tool"));
        assert!(!loopback_url("ftp://127.0.0.1/tool"));
        assert!(!loopback_url("127.0.0.1:8080"));
        assert!(!loopback_url("http://user@127.0.0.1:47931/api"), "userinfo is refused");
        assert!(!loopback_url("http://127.0.0.1.nip.io:47931/api"), "a DNS name is not a literal loopback IP");
        assert!(!loopback_url("http://127.0.0.2:47931/api"), "only 127.0.0.1 is allowed");
        assert!(!loopback_url("http://[::2]:47931/api"), "only ::1 is allowed");
        let mut away = manifest_value("demo_tool", "http");
        away["entrypoint"] = Value::String("https://example.com/hook".to_string());
        let why = parse_manifest(&away.to_string(), "demo_tool").expect_err("a public webhook is refused");
        assert!(why.contains("loopback"), "{why}");
        let mut local = manifest_value("demo_tool", "http");
        local["entrypoint"] = Value::String("http://127.0.0.1:5599/hook".to_string());
        let manifest = parse_manifest(&local.to_string(), "demo_tool").expect("a loopback webhook reads clean");
        assert_eq!(manifest.entrypoint, "http://127.0.0.1:5599/hook");
        let mut method = local.clone();
        method["method"] = Value::String("PUT".to_string());
        assert!(parse_manifest(&method.to_string(), "demo_tool").expect_err("PUT has no door here").contains("method"));
        let mut header = local.clone();
        header["headers"] = serde_json::json!({ "Host": "elsewhere.example" });
        assert!(
            parse_manifest(&header.to_string(), "demo_tool")
                .expect_err("a manifest may not rewrite the Host header")
                .contains("Host"),
            "the reason names the header"
        );
        let mut injected = local.clone();
        injected["headers"] = serde_json::json!({ "X-Test": "ok\r\nInjected: yes" });
        assert!(parse_manifest(&injected.to_string(), "demo_tool").is_err(), "CRLF in a header value is refused");
    }

    #[tokio::test]
    async fn an_http_redirect_is_returned_without_a_second_request() {
        use std::io::Read as _;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("redirect listener");
        let port = listener.local_addr().unwrap().port();
        let hits = Arc::new(AtomicUsize::new(0));
        let server_hits = hits.clone();
        let server = std::thread::spawn(move || {
            if let Ok(mut stream) = listener.incoming().next().unwrap() {
                server_hits.fetch_add(1, Ordering::SeqCst);
                let mut buffer = [0u8; 4096];
                let _ = stream.read(&mut buffer);
                let response = "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/landed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let mut value = manifest_value("demo_tool", "http");
        value["entrypoint"] = Value::String(format!("http://127.0.0.1:{port}/hook"));
        value["method"] = Value::String(String::from("GET"));
        let manifest = parse_manifest(&value.to_string(), "demo_tool").expect("loopback manifest");
        let entry = Found { manifest, dir: PathBuf::new(), manifest_path: PathBuf::new() };
        let (answer, status) = run_http(&entry, &serde_json::json!({}), 2_000).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(answer["http_status"].as_u64(), Some(302), "the redirect response is returned: {answer}");
        assert_eq!(hits.load(Ordering::SeqCst), 1, "no redirect target was contacted");
        let _ = server.join();
    }

    #[test]
    fn a_working_dir_cannot_leave_the_tool_folder() {
        let root = scratch("workdir");
        let tool_dir = root.join("tool");
        std::fs::create_dir_all(&tool_dir).expect("tool folder");
        assert_eq!(workdir_of(&tool_dir, "").expect("empty means the folder"), tool_dir);
        assert!(workdir_of(&tool_dir, "..").is_err(), "a parent escape is refused");
        assert!(workdir_of(&tool_dir, "C:\\Windows").is_err(), "an absolute path is refused");
        let inner = tool_dir.join("sub");
        std::fs::create_dir_all(&inner).expect("sub folder");
        let resolved = workdir_of(&tool_dir, "sub").expect("a real subfolder is legal");
        assert!(resolved.to_string_lossy().ends_with("sub"), "{resolved:?}");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_scan_reads_a_real_folder_and_reports_a_broken_one() {
        let root = scratch("scan");
        let tools = root.join("tools");
        let good = tools.join("word_counter");
        write_manifest(&good, &manifest_value("word_counter", "executable"));
        std::fs::write(good.join("tool.exe"), b"MZ").expect("program");
        let broken = tools.join("broken_tool");
        std::fs::create_dir_all(&broken).expect("broken tool folder");
        std::fs::write(broken.join(MODULAR_MANIFEST_NAME), b"{ not json").expect("broken manifest");
        // A folder with no manifest is not a tool, and a loose file is not a tool either.
        std::fs::create_dir_all(tools.join("not_a_tool")).expect("bare folder");
        std::fs::write(tools.join("loose.py"), b"x").expect("loose file");
        let (found, rejected) = discover_root(&tools);
        assert_eq!(found.len(), 1, "only a folder with a readable manifest is a tool");
        assert_eq!(found[0].manifest.id, "word_counter");
        assert_eq!(rejected.len(), 1, "the unreadable manifest is reported, not swallowed");
        assert_eq!(rejected[0]["folder"], "broken_tool");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_flat_manifest_under_the_data_folder_is_discovered_and_keeps_its_own_name() {
        // Stage 4: the person's data folder carries flat tool manifests beside the release's folder
        // tools. The file's stem is the id, a relative entrypoint resolves against the flat folder,
        // and a folder tool keeps its id when both hold one.
        let root = scratch("flat");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        let flat_dir = data_dir.join("tools");
        std::fs::create_dir_all(tools_root(&exe_dir)).expect("tools root");
        std::fs::create_dir_all(&flat_dir).expect("flat tools root");
        let mut manifest = manifest_value("flat_tool", "executable");
        manifest["entrypoint"] = Value::String(String::from("echo-tool.exe"));
        std::fs::write(flat_dir.join("flat_tool.json"), manifest.to_string()).expect("flat manifest");
        let (found, rejected) = discover_all(&exe_dir, &data_dir);
        assert_eq!(found.len(), 1, "the flat manifest is discovered: {found:?} {rejected:?}");
        assert_eq!(found[0].manifest.id, "flat_tool");
        assert_eq!(found[0].dir, flat_dir, "a relative entrypoint resolves against the flat folder");
        assert!(rejected.is_empty(), "nothing is rejected in the clean case: {rejected:?}");
        // A folder tool keeps its id against a flat copy of the same name.
        let folder_tool = tools_root(&exe_dir).join("flat_tool");
        write_manifest(&folder_tool, &manifest_value("flat_tool", "executable"));
        let (found2, rejected2) = discover_all(&exe_dir, &data_dir);
        assert_eq!(found2.len(), 1, "one tool per id: {found2:?}");
        assert_eq!(found2[0].manifest_path, folder_tool.join(MODULAR_MANIFEST_NAME), "the folder layout keeps its name");
        assert!(
            rejected2.iter().any(|row| row["reason"].as_str().unwrap_or("").contains("already taken")),
            "the collision is named in the rejected list: {rejected2:?}"
        );
        // A flat file whose stem does not match its id is refused by the parser's own words.
        std::fs::write(flat_dir.join("other_name.json"), manifest.to_string()).expect("mismatched flat manifest");
        let (_, rejected3) = discover_all(&exe_dir, &data_dir);
        assert!(
            rejected3.iter().any(|row| row["file"].as_str().unwrap_or("").contains("other_name") && row["reason"].as_str().unwrap_or("").contains("does not match")),
            "the stem rule holds for flat manifests too: {rejected3:?}"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_switch_written_here_gates_the_listing_and_survives_a_rescan() {
        let root = scratch("switch");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        let tool = tools_root(&exe_dir).join("word_counter");
        write_manifest(&tool, &manifest_value("word_counter", "executable"));
        std::fs::create_dir_all(&data_dir).expect("data folder");
        let first = listing(&exe_dir, &data_dir);
        assert_eq!(first["ok"], Value::Bool(true), "a scan answers, it does not fail");
        assert_eq!(first["tools"].as_array().expect("tools").len(), 1);
        assert_eq!(first["tools"][0]["enabled"], Value::Bool(true), "the manifest default is on");
        assert_eq!(first["tools"][0]["runtime_badge"], "Native CLI", "the plate's badge word");
        set_enabled(&data_dir, "word_counter", false).expect("the switch stores");
        let again = listing(&exe_dir, &data_dir);
        assert_eq!(again["tools"][0]["enabled"], Value::Bool(false), "the person's answer gates it");
        assert!(again["tools"][0]["note"].as_str().expect("note").contains("App settings"), "{again}");
        assert_eq!(disabled_ids(&data_dir), vec![String::from("word_counter")]);
        set_enabled(&data_dir, "word_counter", true).expect("the switch stores back");
        assert!(disabled_ids(&data_dir).is_empty(), "switching it on again leaves no stale id");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_bad_switch_body_is_refused() {
        let root = scratch("toggle");
        std::fs::create_dir_all(&root).expect("data folder");
        let (value, status) = toggle(&root, br#"{"id":"../escape","enabled":false}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(value["error"].as_str().expect("reason").contains("tool id"), "{value}");
        let (value, status) = toggle(&root, br#"{"id":"demo"}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "a switch with no answer is not a write");
        assert!(value["error"].as_str().expect("reason").contains("enabled"), "{value}");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn an_approval_grant_exists_only_for_a_tool_that_asked() {
        let root = scratch("grant");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        let asking = tools_root(&exe_dir).join("asking_tool");
        let quiet = tools_root(&exe_dir).join("quiet_tool");
        let mut one = manifest_value("asking_tool", "executable");
        one["approval_required"] = Value::Bool(true);
        write_manifest(&asking, &one);
        write_manifest(&quiet, &manifest_value("quiet_tool", "executable"));
        // A grant for a tool that never asked is refused, so the list stays a list of real doors.
        let (value, status) = grant(&exe_dir, &data_dir, br#"{"id":"quiet_tool","allowed":true}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert!(value["error"].as_str().expect("reason").contains("does not ask"), "{value}");
        let (value, status) = grant(&exe_dir, &data_dir, br#"{"id":"no_folder","allowed":true}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "a name with no folder has no door to open");
        assert!(value["error"].as_str().expect("reason").contains("does not ask"), "{value}");
        // The person's answer is stored, listed, and taken back again.
        let (value, status) = grant(&exe_dir, &data_dir, br#"{"id":"asking_tool","allowed":true}"#);
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(chat_grants(&data_dir), vec![String::from("asking_tool")]);
        assert_eq!(
            listing(&exe_dir, &data_dir)["tools"]
                .as_array()
                .expect("tools")
                .iter()
                .find(|tool| tool["id"] == "asking_tool")
                .expect("the tool is listed")["chat_granted"],
            Value::Bool(true),
            "the plate reads the grant back"
        );
        assert_eq!(disabled_ids(&data_dir), Vec::<String>::new(), "a grant does not disturb the switches");
        let (_, status) = grant(&exe_dir, &data_dir, br#"{"id":"asking_tool","allowed":false}"#);
        assert_eq!(status, StatusCode::OK);
        assert!(chat_grants(&data_dir).is_empty(), "taking it back leaves no stale name");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_stdin_payload_is_the_arguments_object_and_is_capped() {
        let args = serde_json::json!({ "text": "hello", "n": 2 });
        let sent = stdin_payload(&args).expect("small");
        let back: Value = serde_json::from_str(&sent).expect("the tool is handed JSON");
        assert_eq!(back["text"], "hello", "the arguments travel as they were sent");
        assert_eq!(back["n"], 2);
        let big = serde_json::json!({ "text": "x".repeat(MODULAR_MAX_STDIN_BYTES + 10) });
        assert!(stdin_payload(&big).expect_err("over the ceiling").contains("ceiling"));
    }

    #[test]
    fn a_tool_that_prints_prose_is_reported_with_its_own_bytes() {
        let (result, reason) = parse_tool_answer("  {\"ok\": true, \"words\": 3}  ");
        assert!(result.is_some() && reason.is_none(), "padded JSON still reads");
        let (result, reason) = parse_tool_answer(" counted 3 words for you ");
        assert!(result.is_none());
        let reason = reason.expect("reason");
        assert!(reason.contains("not JSON"), "{reason}");
        assert!(reason.contains("counted 3 words"), "the raw bytes ride beside the reason: {reason}");
        let (_, reason) = parse_tool_answer("");
        assert!(reason.as_deref().unwrap_or_default().contains("nothing"), "{reason:?}");
        let (_, reason) = parse_tool_answer("[1,2]");
        assert!(reason.as_deref().unwrap_or_default().contains("an array"), "{reason:?}");
    }

    #[cfg(windows)]
    fn powershell() -> String {
        std::env::var("SystemRoot")
            .map(|root| Path::new(&root).join("System32\\WindowsPowerShell\\v1.0\\powershell.exe").to_string_lossy().to_string())
            .unwrap_or_else(|_| String::from("powershell.exe"))
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn a_real_child_receives_the_stdin_and_answers_with_json() {
        // The child is the Windows PowerShell this machine ships, not a stand-in: it reads the bytes this
        // host wrote on stdin and answers with a JSON object built out of them.
        let script = "$in=[Console]::In.ReadToEnd(); $o=$in | ConvertFrom-Json; \
                      [Console]::Out.Write((ConvertTo-Json -Compress -InputObject ([pscustomobject]@{ok=$true;echo=$o.text}))); \
                      [Console]::Error.Write('a line on stderr')";
        let argv = vec![
            String::from("-NoProfile"),
            String::from("-NonInteractive"),
            String::from("-Command"),
            script.to_string(),
        ];
        let outcome = run_process(&powershell(), &argv, &std::env::temp_dir(), Some("{\"text\":\"ping\"}"), 5_000).await;
        assert!(outcome.spawn_error.is_none(), "{:?}", outcome.spawn_error);
        assert!(outcome.stdin_written, "the arguments were written and the pipe closed");
        assert_eq!(outcome.exit_code, 0, "stdout {} stderr {}", outcome.stdout, outcome.stderr);
        let (result, reason) = parse_tool_answer(&outcome.stdout);
        assert!(reason.is_none(), "the child answered JSON: {} / {}", outcome.stdout, reason.unwrap_or_default());
        assert_eq!(result.expect("json")["echo"], "ping", "the tool saw what this host sent it");
        assert!(outcome.stderr.contains("a line on stderr"), "stderr is captured beside stdout");
        assert!(outcome.job.contains("job"), "the child joined a one-shot job: {}", outcome.job);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn bounded_reader_caps_output_but_drains_the_source() {
        let input = std::io::Cursor::new(vec![b'x'; 128]);
        let (bytes, truncated) = read_bounded(input, 32).await.expect("the bounded read completes");
        assert_eq!(bytes.len(), 32, "only the configured byte cap is retained");
        assert!(truncated, "the excess is marked instead of hidden");
    }

    #[tokio::test]
    async fn a_child_that_outruns_its_timeout_is_cut_and_marked() {
        let argv = vec![
            String::from("-NoProfile"),
            String::from("-NonInteractive"),
            String::from("-Command"),
            String::from("Start-Sleep -Seconds 5"),
        ];
        let outcome = run_process(&powershell(), &argv, &std::env::temp_dir(), Some("{}"), 500).await;
        assert!(outcome.timed_out, "the wait was cut at 500 ms");
        assert!(outcome.duration_ms < 4_000, "the cut is its own answer, not a full sleep: {} ms", outcome.duration_ms);
        let described = serde_json::json!({ "id": "slow_tool", "name": "Slow", "runtime": "executable", "timeout_ms": 500 });
        let answer = process_answer(&outcome, &described, "{}");
        assert_eq!(answer["status"], "timeout", "{answer}");
        assert_eq!(answer["ok"], Value::Bool(false), "a cut tool is not a passing one");
        assert!(answer["error"].as_str().expect("reason").contains("500 ms"), "{answer}");
    }

    #[tokio::test]
    async fn a_call_for_a_tool_that_is_not_on_disk_names_the_folder_it_looked_in() {
        let root = scratch("missing-call");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        std::fs::create_dir_all(tools_root(&exe_dir)).expect("tools root");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        let (value, status) = run(&exe_dir, &data_dir, br#"{"id":"no_such_tool","args":{}}"#).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(value["error"].as_str().expect("reason").contains("no_such_tool"), "{value}");
        let (value, status) = run(&exe_dir, &data_dir, br#"{"id":"../escape","args":{}}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "an escape never reaches the scanner");
        assert!(value["error"].as_str().expect("reason").contains("tool id"), "{value}");
        std::fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn a_disabled_tool_and_an_unapproved_tool_start_nothing() {
        let root = scratch("gates");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        let mut value = manifest_value("quiet_tool", "executable");
        value["entrypoint"] = Value::String("nope.exe".to_string());
        let tool = tools_root(&exe_dir).join("quiet_tool");
        write_manifest(&tool, &value);
        // Switched off by the person: the call is refused before the missing binary is even looked for.
        set_enabled(&data_dir, "quiet_tool", false).expect("switch");
        let (answer, status) = run(&exe_dir, &data_dir, br#"{"id":"quiet_tool","args":{}}"#).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(answer["status"], "disabled", "{answer}");
        set_enabled(&data_dir, "quiet_tool", true).expect("switch back");
        // Now the manifest asks for approval: without it nothing runs. With a plain args object the next
        // honest fact is the missing program, which is a different status and proves the door opened.
        let mut asking = value.clone();
        asking["approval_required"] = Value::Bool(true);
        write_manifest(&tool, &asking);
        let (answer, status) = run(&exe_dir, &data_dir, br#"{"id":"quiet_tool","args":{}}"#).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "an approval door is a refusal, not a run");
        assert_eq!(answer["status"], "approval_required", "{answer}");
        assert_eq!(answer["approval_required"], Value::Bool(true), "the UI reads the flag to raise the card");
        let (answer, status) = run(&exe_dir, &data_dir, br#"{"id":"quiet_tool","args":{},"approval":true}"#).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "a caller cannot assert approval without a grant: {answer}");
        let granted = grant(&exe_dir, &data_dir, br#"{"id":"quiet_tool","allowed":true}"#);
        assert_eq!(granted.1, StatusCode::OK, "the person can grant the tool: {granted:?}");
        let (answer, status) = run(&exe_dir, &data_dir, br#"{"id":"quiet_tool","args":{}}"#).await;
        assert_eq!(status, StatusCode::OK, "a granted tool really runs: {answer}");
        assert_eq!(answer["status"], "error", "and the missing program is the next fact: {answer}");
        // Arguments that are not an object are refused before anything is written to a pipe.
        let (answer, status) = run(&exe_dir, &data_dir, br#"{"id":"quiet_tool","args":"hello"}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
        assert!(answer["error"].as_str().expect("reason").contains("JSON object"), "{answer}");
        std::fs::remove_dir_all(&root).ok();
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn a_manifest_pointed_at_a_real_script_runs_the_whole_path() {
        // Manifest on disk, scan, approval gate open, a real child process, JSON back out of it.
        let root = scratch("e2e");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        let tool = tools_root(&exe_dir).join("echo_tool");
        std::fs::create_dir_all(&tool).expect("tool folder");
        std::fs::write(
            tool.join("run.ps1"),
            "$in=[Console]::In.ReadToEnd(); $o=$in | ConvertFrom-Json; \
             ConvertTo-Json -Compress -InputObject ([pscustomobject]@{ok=$true;words=$o.text.Split().Length})",
        )
        .expect("script");
        write_manifest(
            &tool,
            &serde_json::json!({
                "id": "echo_tool",
                "name": "Echo",
                "description": "Counts words through the host's own shell.",
                "runtime": "executable",
                "command": powershell(),
                "entrypoint": "run.ps1",
                "args": ["-NoProfile", "-NonInteractive", "-File", tool.join("run.ps1").to_string_lossy()],
                "timeout_ms": 5000,
                "enabled": true,
                "approval_required": false,
                "parameters": { "type": "object", "properties": { "text": { "type": "string" } } }
            }),
        );
        let (answer, status) = run(&exe_dir, &data_dir, br#"{"id":"echo_tool","args":{"text":"one two three"}}"#).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert_eq!(answer["ok"], Value::Bool(true), "the child passed: {}", answer["error"]);
        assert_eq!(answer["result"]["words"], 3, "the answer the tool produced: {}", answer["stdout"]);
        assert!(answer["stdin"].as_str().expect("stdin").contains("one two three"), "the plate can show what was sent");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_reference_tools_shipped_in_this_release_read_clean() {
        // The folders the release ships are the specification. They are read off the real disk, so a
        // manifest that drifts from the loader's own rules fails `cargo test` rather than a user's Friday.
        let release = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("Release");
        let root = tools_root(&release);
        if !root.is_dir() {
            return;
        }
        let (found, rejected) = discover(&release);
        // The reference tools are gone with Stage 1 (the Python demo and the PowerShell demo went with
        // them): an empty folder is the honest answer of this release, and nothing is shipped to read.
        if found.is_empty() {
            assert!(rejected.is_empty(), "a shipped manifest must read clean: {rejected:?}");
            return;
        }
        assert!(!found.is_empty(), "Release\\tools ships reference tools under {}", root.display());
        assert!(rejected.is_empty(), "a shipped manifest must read clean: {rejected:?}");
        for tool in &found {
            assert!(
                !tool.manifest.description.trim().is_empty() && !tool.manifest.parameters.get("properties").map(Value::is_null).unwrap_or(true),
                "{} advertises a description and a properties object, which is all a model has to go on",
                tool.manifest.id
            );
        }
    }

    #[test]
    fn the_frame_zero_notice_lists_enabled_tools_only() {
        let root = scratch("directive");
        let exe_dir = root.join("Release");
        let data_dir = root.join("data");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        assert!(directive(&exe_dir, &data_dir).is_empty(), "no folder, no notice");
        let mut on = manifest_value("on_tool", "executable");
        on["name"] = Value::String("Word counter".to_string());
        write_manifest(&tools_root(&exe_dir).join("on_tool"), &on);
        let mut off = manifest_value("off_tool", "executable");
        off["name"] = Value::String("Hidden tool".to_string());
        off["enabled"] = Value::Bool(false);
        off["approval_required"] = Value::Bool(true);
        write_manifest(&tools_root(&exe_dir).join("off_tool"), &off);
        let text = directive(&exe_dir, &data_dir);
        assert!(text.contains("Word counter") && text.contains("id on_tool"), "{text}");
        assert!(!text.contains("Hidden tool"), "a tool the manifest turned off is not advertised");
        assert!(text.contains("Arguments schema"), "the model is shown the schema: {text}");
        set_enabled(&data_dir, "on_tool", false).expect("switch");
        assert!(!directive(&exe_dir, &data_dir).contains("Word counter"), "a switch here takes the tool out of the prompt");
        // An approval tool that IS enabled is advertised, and says so, so the model expects the door.
        let mut asking = manifest_value("ask_tool", "executable");
        asking["name"] = Value::String("Asking tool".to_string());
        asking["approval_required"] = Value::Bool(true);
        write_manifest(&tools_root(&exe_dir).join("ask_tool"), &asking);
        let text = directive(&exe_dir, &data_dir);
        assert!(text.contains("Asking tool") && text.contains("Asks the person for approval"), "{text}");
        std::fs::remove_dir_all(&root).ok();
    }

    /// DEAD-006 regression: the climb rule is one rule for both spellings - a ".." segment is
    /// refused on the entrypoint and on the command alike, and an absolute file is accepted by
    /// both, exactly as the field doc promises and executable_command already runs.
    #[test]
    fn the_climb_rule_covers_entrypoint_and_command_alike() {
        let mut climb_entry = manifest_value("demo_tool", "executable");
        climb_entry["entrypoint"] = Value::String("..\\..\\bin\\evil.exe".to_string());
        assert!(
            parse_manifest(&climb_entry.to_string(), "demo_tool").is_err(),
            "an entrypoint climb is refused"
        );
        let mut climb_cmd = manifest_value("demo_tool", "executable");
        climb_cmd["entrypoint"] = Value::String(String::new());
        climb_cmd["command"] = Value::String("..\\evil.exe".to_string());
        assert!(
            parse_manifest(&climb_cmd.to_string(), "demo_tool").is_err(),
            "a command climb is refused the same way"
        );
        let mut absolute = manifest_value("demo_tool", "executable");
        absolute["entrypoint"] = Value::String("C:\\tools\\anywhere\\tool.exe".to_string());
        assert!(
            parse_manifest(&absolute.to_string(), "demo_tool").is_ok(),
            "an absolute entrypoint rides, as the doc promises"
        );
        let mut absolute_cmd = manifest_value("demo_tool", "executable");
        absolute_cmd["entrypoint"] = Value::String(String::new());
        absolute_cmd["command"] = Value::String("C:\\Windows\\System32\\cmd.exe".to_string());
        assert!(
            parse_manifest(&absolute_cmd.to_string(), "demo_tool").is_ok(),
            "an absolute command was already legal and stays so"
        );
        // A bare name and a relative subfolder keep riding untouched.
        let bare = manifest_value("demo_tool", "executable");
        assert!(parse_manifest(&bare.to_string(), "demo_tool").is_ok(), "the bare name is unchanged");
        let mut sub = manifest_value("demo_tool", "executable");
        sub["entrypoint"] = Value::String("bin\\tool.exe".to_string());
        assert!(parse_manifest(&sub.to_string(), "demo_tool").is_ok(), "a relative subfolder is unchanged");
    }
}
