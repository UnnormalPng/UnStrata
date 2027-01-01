//! Stage 3: optional managed runtimes under the user's data folder.
//!
//! Nothing here is bundled in Release. An install is a pinned download (or a local mock archive in
//! tests), verified by size and SHA-256 before promotion, and then verified again when the managed
//! binary is used. Runtime removal writes a tombstone before deleting only its own version folder.

use super::*;
use serde::{Deserialize, Serialize};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) const RUNTIMES_FOLDER: &str = "runtimes";
pub(crate) const MAX_RUNTIME_BYTES: u64 = 512 * 1024 * 1024;
pub(crate) const MAX_RUNTIME_ENTRIES: usize = crate::engine::updater::UPDATER_MAX_ENTRIES;
static STAGING_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[cfg(not(target_os = "windows"))]
static RUNTIME_LIFECYCLE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "windows")]
struct RuntimeLock {
    handle: *mut std::ffi::c_void,
}

#[cfg(not(target_os = "windows"))]
struct RuntimeLock {
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Drop for RuntimeLock {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        {
            if !self.handle.is_null() {
                unsafe {
                    crate::win_ffi::ReleaseMutex(self.handle);
                    crate::win_ffi::CloseHandle(self.handle);
                }
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(target_os = "windows")]
fn runtime_lock_name(data_dir: &Path, id: &str, version: &str) -> String {
    let root = data_dir.canonicalize().unwrap_or_else(|_| data_dir.to_path_buf());
    let root_text = root.to_string_lossy().to_ascii_lowercase();
    let mut stream = crate::engine::moe_plan::Sha256Stream::new();
    stream.update(root_text.as_bytes());
    stream.update(b"\0");
    stream.update(id.as_bytes());
    stream.update(b"\0");
    stream.update(version.as_bytes());
    format!("Local\\UnstrataRuntime-{}", stream.finish_hex())
}

fn acquire_runtime_lock(data_dir: &Path, id: &str, version: &str) -> Result<RuntimeLock, String> {
    #[cfg(target_os = "windows")]
    {
        const WAIT_OBJECT_0: u32 = 0;
        const WAIT_ABANDONED: u32 = 0x80;
        let name = runtime_lock_name(data_dir, id, version);
        let wide = crate::win_ffi::wide(&name);
        let handle = unsafe { crate::win_ffi::CreateMutexW(std::ptr::null(), 0, wide.as_ptr()) };
        if handle.is_null() {
            return Err(format!("the runtime lock could not be created: error {}", unsafe { crate::win_ffi::GetLastError() }));
        }
        let waited = unsafe { crate::win_ffi::WaitForSingleObject(handle, 5000) };
        if waited == WAIT_ABANDONED {
            // The previous owner died. Release the ownership granted by the wait before returning
            // an error, so this abandoned mutex cannot wedge every later promotion attempt.
            unsafe {
                crate::win_ffi::ReleaseMutex(handle);
                crate::win_ffi::CloseHandle(handle);
            }
            return Err(String::from("the previous runtime owner exited; inspect the runtime state before retrying"));
        }
        if waited != WAIT_OBJECT_0 {
            unsafe { crate::win_ffi::CloseHandle(handle) };
            return Err(format!("the runtime is busy in another process (wait result {waited})"));
        }
        Ok(RuntimeLock { handle })
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (data_dir, id, version);
        Ok(RuntimeLock {
            _guard: RUNTIME_LIFECYCLE_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner()),
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct InstallRequest {
    pub(crate) id: String,
    pub(crate) version: String,
    pub(crate) url: String,
    pub(crate) sha256: String,
    pub(crate) size: u64,
    pub(crate) format: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RuntimeProvenance {
    url: String,
    sha256: String,
    size: u64,
    format: String,
    binary: String,
    binary_sha256: String,
    verified: bool,
}

fn bad_request(message: impl Into<String>) -> (Value, StatusCode) {
    (serde_json::json!({ "ok": false, "error": message.into() }), StatusCode::BAD_REQUEST)
}

fn internal_error(message: impl Into<String>) -> (Value, StatusCode) {
    (serde_json::json!({ "ok": false, "error": message.into() }), StatusCode::INTERNAL_SERVER_ERROR)
}

/// A single safe path component. Dots are allowed in versions, but no traversal, separator, drive,
/// control character or empty component can reach a filesystem join.
pub(crate) fn safe_component(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value != "."
        && value != ".."
        && !value.contains("..")
        && !value.contains('/')
        && !value.contains('\\')
        && !value.contains(':')
        && value.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

fn binary_name(id: &str) -> &'static str {
    match id {
        super::modules_registry::FFMPEG_ID => {
            if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" }
        }
        super::modules_registry::UV_PYTHON_ID => {
            if cfg!(windows) { "uv.exe" } else { "uv" }
        }
        _ => "runtime",
    }
}

pub(crate) fn runtime_root(data_dir: &Path, id: &str) -> PathBuf {
    data_dir.join(RUNTIMES_FOLDER).join(id)
}

pub(crate) fn version_dir(data_dir: &Path, id: &str, version: &str) -> PathBuf {
    runtime_root(data_dir, id).join(version)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|err| format!("the runtime file could not be opened: {err}"))?;
    let mut stream = crate::engine::moe_plan::Sha256Stream::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(|err| format!("the runtime file could not be read: {err}"))?;
        if read == 0 {
            break;
        }
        stream.update(&buffer[..read]);
    }
    Ok(stream.finish_hex())
}

fn canonical_existing_dir(path: &Path) -> Result<PathBuf, String> {
    crate::download::reject_download_reparse_components(path)?;
    let metadata = std::fs::symlink_metadata(path).map_err(|err| format!("the runtime folder could not be inspected: {err}"))?;
    if !metadata.is_dir() {
        return Err(String::from("the runtime target is not a regular folder"));
    }
    let canonical = path.canonicalize().map_err(|err| format!("the runtime folder could not be canonicalized: {err}"))?;
    crate::download::reject_download_reparse_components(&canonical)?;
    Ok(canonical)
}

fn canonical_runtime_version(data_dir: &Path, id: &str, version: &str) -> Result<PathBuf, String> {
    if !super::modules_registry::runtime_id_known(id) || !safe_component(version) {
        return Err(String::from("the runtime id or version is not safe"));
    }
    let root = canonical_existing_dir(&runtime_root(data_dir, id))?;
    let target = canonical_existing_dir(&version_dir(data_dir, id, version))?;
    if !target.starts_with(&root) || target == root {
        return Err(String::from("the runtime version escapes its own registry folder"));
    }
    Ok(target)
}

fn relative_binary_name(path: &Path, root: &Path) -> Result<String, String> {
    let relative = path.strip_prefix(root).map_err(|_| String::from("the runtime binary escapes its version folder"))?;
    let text = relative.to_string_lossy().replace('\\', "/");
    if text.is_empty() || text.split('/').any(|segment| segment == ".." || segment.is_empty()) {
        return Err(String::from("the runtime binary has an unsafe relative path"));
    }
    Ok(text)
}

/// Find the expected executable without following a junction or symlink. The walk is bounded and
/// returns the shortest relative path so nested ZIP layouts are deterministic.
fn find_binary(root: &Path, id: &str) -> Result<PathBuf, String> {
    let expected = binary_name(id);
    let mut found: Vec<PathBuf> = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    let mut visited = 0usize;
    while let Some(dir) = stack.pop() {
        visited += 1;
        if visited > MAX_RUNTIME_ENTRIES {
            return Err(String::from("the runtime archive has too many entries"));
        }
        crate::download::reject_download_reparse_components(&dir)?;
        let entries = std::fs::read_dir(&dir).map_err(|err| format!("the runtime staging folder could not be read: {err}"))?;
        for entry in entries.flatten() {
            let path = entry.path();
            crate::download::reject_download_reparse_components(&path)?;
            let metadata = entry.metadata().map_err(|err| format!("the runtime entry could not be inspected: {err}"))?;
            if metadata.is_dir() {
                stack.push(path);
            } else if metadata.is_file() && entry.file_name().to_string_lossy().eq_ignore_ascii_case(expected) {
                found.push(path);
            }
        }
    }
    found.sort_by(|left, right| {
        let a = left.strip_prefix(root).unwrap_or(left).components().count();
        let b = right.strip_prefix(root).unwrap_or(right).components().count();
        a.cmp(&b).then_with(|| left.cmp(right))
    });
    found.into_iter().next().ok_or_else(|| format!("the runtime payload does not contain {expected}"))
}

fn provenance_from_record(record: &super::modules_registry::ModuleRecord) -> Result<RuntimeProvenance, String> {
    let value = record.provenance.clone().ok_or_else(|| String::from("the runtime has no provenance"))?;
    let parsed: RuntimeProvenance = serde_json::from_value(value).map_err(|err| format!("the runtime provenance is invalid: {err}"))?;
    if parsed.binary_sha256.len() != 64 || !parsed.binary_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(String::from("the runtime binary digest is not a SHA-256 value"));
    }
    if !safe_relative_binary(&parsed.binary) {
        return Err(String::from("the runtime binary path is unsafe"));
    }
    Ok(parsed)
}

fn safe_relative_binary(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 1_024
        && !value.starts_with('/')
        && !value.starts_with('\\')
        && !value.contains(':')
        && !value.split(['/', '\\']).any(|segment| segment.is_empty() || segment == "." || segment == "..")
        && !value.chars().any(|c| c.is_control())
}

/// Pure inspection used by GET views and ffmpeg resolution. It hashes bytes but writes nothing and
/// starts no process.
pub(crate) fn inspect_runtime(data_dir: &Path, id: &str, version: &str) -> Result<(PathBuf, String), String> {
    let record = super::modules_registry::record(data_dir, id)?
        .ok_or_else(|| String::from("the runtime is not registered"))?;
    if record.kind != super::modules_registry::ModuleKind::Runtime {
        return Err(String::from("the registry id is not a runtime"));
    }
    if record.state == super::modules_registry::ModuleState::Removed {
        return Err(String::from("the runtime is removed"));
    }
    let version = if version.is_empty() { record.version.as_str() } else { version };
    let provenance = provenance_from_record(&record)?;
    let root = canonical_runtime_version(data_dir, id, version)?;
    let binary = root.join(&provenance.binary);
    crate::download::reject_download_reparse_components(&binary)?;
    let metadata = std::fs::symlink_metadata(&binary).map_err(|err| format!("the runtime binary is missing: {err}"))?;
    if !metadata.is_file() {
        return Err(String::from("the runtime binary is not a regular file"));
    }
    let canonical = binary.canonicalize().map_err(|err| format!("the runtime binary could not be canonicalized: {err}"))?;
    if !canonical.starts_with(&root) {
        return Err(String::from("the runtime binary escapes its version folder"));
    }
    crate::download::reject_download_reparse_components(&canonical)?;
    let actual = sha256_file(&canonical)?;
    if !actual.eq_ignore_ascii_case(&provenance.binary_sha256) {
        return Err(String::from("the runtime binary SHA-256 does not match its provenance"));
    }
    Ok((canonical, actual))
}

/// Build the read-only runtime rows shown by GET /api/modules.
pub(crate) fn runtime_views(data_dir: &Path) -> Result<Vec<Value>, String> {
    let registry = super::modules_registry::load(data_dir)?;
    let mut rows = Vec::new();
    for id in [super::modules_registry::FFMPEG_ID, super::modules_registry::UV_PYTHON_ID] {
        let implicit = super::modules_registry::implicit_record(id, super::modules_registry::runtime_name(id), super::modules_registry::ModuleKind::Runtime);
        let record = registry.modules.get(id).cloned().unwrap_or(implicit);
        let mut versions = Vec::new();
        let root = runtime_root(data_dir, id);
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    if let Some(name) = entry.file_name().to_str() {
                        if safe_component(name) {
                            versions.push(Value::String(name.to_string()));
                        }
                    }
                }
            }
        }
        versions.sort_by(|left, right| left.as_str().unwrap_or("").cmp(right.as_str().unwrap_or("")));
        let verified = if record.state == super::modules_registry::ModuleState::Installed {
            inspect_runtime(data_dir, id, "").is_ok()
        } else {
            false
        };
        let mut row = record.view();
        row["runtime"] = serde_json::json!({
            "id": id,
            "root": crate::api::tools::display_path(&root),
            "version": record.version,
            "versions": versions,
            "binary": binary_name(id),
            "verified": verified,
            "managed": record.state == super::modules_registry::ModuleState::Installed,
        });
        rows.push(row);
    }
    Ok(rows)
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn validate_request(request: &InstallRequest) -> Result<(), String> {
    if !super::modules_registry::runtime_id_known(&request.id) {
        return Err(String::from("runtime id must be optional.ffmpeg or optional.uv-python"));
    }
    if !safe_component(&request.version) {
        return Err(String::from("runtime version is not a safe path component"));
    }
    if !valid_sha256(&request.sha256) {
        return Err(String::from("runtime install requires a 64-character SHA-256"));
    }
    if request.size == 0 || request.size > MAX_RUNTIME_BYTES {
        return Err(format!("runtime size must be between 1 and {MAX_RUNTIME_BYTES} bytes"));
    }
    if request.format != "raw" && request.format != "zip" {
        return Err(String::from("runtime format must be raw or zip"));
    }
    Ok(())
}

fn validate_download_url(raw: &str) -> Result<(), String> {
    let url = reqwest::Url::parse(raw.trim()).map_err(|err| format!("the runtime URL could not be parsed: {err}"))?;
    if url.scheme() != "http" && url.scheme() != "https" {
        return Err(String::from("runtime downloads require http or https"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(String::from("credentials in a runtime URL are refused"));
    }
    let host = url.host_str().ok_or_else(|| String::from("the runtime URL has no host"))?;
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let loopback = super::modular_tools::loopback_url(raw);
    if !loopback && super::web::ssrf_blocked_host(host) {
        return Err(String::from("a runtime URL may use explicit loopback or a public host, never a private address"));
    }
    Ok(())
}

/// Download with no redirect following and a hard byte ceiling. Loopback is allowed only for an
/// explicit literal-loopback test/source URL; public names still use the existing DNS SSRF guard.
fn download_to_file(request: &InstallRequest, root: &Path) -> Result<PathBuf, String> {
    validate_download_url(&request.url)?;
    let loopback = super::modular_tools::loopback_url(&request.url);
    let mut builder = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .connect_timeout(std::time::Duration::from_millis(800))
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy();
    if loopback {
        builder = builder.dns_resolver(std::sync::Arc::new(super::modular_tools::LoopbackResolver));
    } else {
        builder = builder.dns_resolver(std::sync::Arc::new(super::web::SsrfGuardResolver));
    }
    let client = builder.build().map_err(|err| format!("the runtime download client could not be built: {err}"))?;
    let mut response = client.get(&request.url).send().map_err(|err| format!("the runtime download failed: {err}"))?;
    if !response.status().is_success() {
        return Err(format!("the runtime download answered HTTP {}", response.status()));
    }
    if response.content_length().map(|length| length > request.size).unwrap_or(false) {
        return Err(String::from("the runtime download declares more bytes than the pinned size"));
    }
    let (destination, mut file) = crate::compat::create_unique_temp_file(root, ".download")
        .map_err(|err| format!("the runtime staging file could not be created: {err}"))?;
    let result = (|| -> Result<(), String> {
        let mut total = 0u64;
        let mut buffer = vec![0u8; 64 * 1024];
        loop {
            let read = response.read(&mut buffer).map_err(|err| format!("the runtime download stream failed: {err}"))?;
            if read == 0 {
                break;
            }
            total += read as u64;
            if total > request.size {
                return Err(String::from("the runtime download exceeded the pinned size"));
            }
            file.write_all(&buffer[..read]).map_err(|err| format!("the runtime staging file could not be written: {err}"))?;
        }
        file.flush().map_err(|err| format!("the runtime staging file could not be flushed: {err}"))?;
        file.sync_all().map_err(|err| format!("the runtime staging file could not be synced: {err}"))?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = result {
        let _ = std::fs::remove_file(&destination);
        return Err(err);
    }
    Ok(destination)
}

fn staging_dir(data_dir: &Path, id: &str) -> PathBuf {
    let serial = STAGING_COUNTER.fetch_add(1, Ordering::SeqCst);
    data_dir
        .join(RUNTIMES_FOLDER)
        .join(format!(".staging-{}-{serial}", std::process::id()))
        .join(id)
}

/// Local, offline half of an install. The caller supplies already downloaded bytes; this function
/// performs the same size, digest, archive and promotion checks as the network door.
#[cfg(test)]
pub(crate) fn install_runtime_bytes(data_dir: &Path, request: &InstallRequest, bytes: &[u8]) -> Result<Value, String> {
    let mut request = request.clone();
    if let Some(id) = super::modules_registry::normalize_runtime_id(&request.id) {
        request.id = id.to_string();
    }
    validate_request(&request)?;
    let root = data_dir.join(RUNTIMES_FOLDER);
    std::fs::create_dir_all(&root).map_err(|err| format!("the runtime root could not be created: {err}"))?;
    crate::download::reject_download_reparse_components(&root)?;
    let (stage, mut file) = crate::compat::create_unique_temp_file(&root, ".download")
        .map_err(|err| format!("the runtime bytes could not be staged: {err}"))?;
    let write_result = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&stage);
        return Err(format!("the runtime bytes could not be staged: {err}"));
    }
    let result = install_runtime_file(data_dir, &request, &stage);
    let _ = std::fs::remove_file(&stage);
    result
}

fn install_runtime_file(data_dir: &Path, request: &InstallRequest, stage: &Path) -> Result<Value, String> {
    validate_request(request)?;
    crate::engine::updater::validate_download_file(stage, request.size, &request.sha256)
        .map_err(|err| format!("runtime verification failed: {err}"))?;
    let final_dir = version_dir(data_dir, &request.id, &request.version);
    if std::fs::symlink_metadata(&final_dir).is_ok() {
        let removed = super::modules_registry::record(data_dir, &request.id)?
            .map(|row| row.state == super::modules_registry::ModuleState::Removed)
            .unwrap_or(false);
        if removed {
            return Err(String::from("the previous runtime removal left this folder; retry Remove after the Windows lock is released before reinstalling"));
        }
        return Err(String::from("that runtime version is already installed; choose a new version"));
    }
    let staging = staging_dir(data_dir, &request.id);
    if staging.exists() {
        crate::download::reject_download_reparse_components(&staging)?;
        std::fs::remove_dir_all(&staging).map_err(|err| format!("the old runtime staging folder could not be removed: {err}"))?;
    }
    std::fs::create_dir_all(&staging).map_err(|err| format!("the runtime staging folder could not be created: {err}"))?;
    crate::download::reject_download_reparse_components(&staging)?;
    let outcome = (|| {
        if request.format == "zip" {
            crate::engine::updater::extract_zip_to_dir_with_limits(stage, &staging, MAX_RUNTIME_BYTES, MAX_RUNTIME_BYTES, MAX_RUNTIME_ENTRIES)?;
        } else {
            std::fs::copy(stage, staging.join(binary_name(&request.id))).map_err(|err| format!("the raw runtime could not be staged: {err}"))?;
        }
        let binary = find_binary(&staging, &request.id)?;
        let relative = relative_binary_name(&binary, &staging)?;
        let binary_sha256 = sha256_file(&binary)?;
        let provenance = RuntimeProvenance {
            url: request.url.clone(),
            sha256: request.sha256.to_ascii_lowercase(),
            size: request.size,
            format: request.format.clone(),
            binary: relative,
            binary_sha256,
            verified: true,
        };
        let provenance_value = serde_json::to_value(&provenance).map_err(|err| err.to_string())?;
        let provenance_bytes = serde_json::to_vec_pretty(&provenance_value).map_err(|err| err.to_string())?;
        crate::compat::atomic_write_bytes(&staging.join("runtime.json"), &provenance_bytes)
            .map_err(|err| format!("the runtime provenance could not be written: {err}"))?;
        let _lifecycle = acquire_runtime_lock(data_dir, &request.id, &request.version)?;
        if std::fs::symlink_metadata(&final_dir).is_ok() {
            return Err(String::from("that runtime version is already installed; choose a new version"));
        }
        let final_parent = final_dir.parent().ok_or_else(|| String::from("the runtime version has no parent folder"))?;
        std::fs::create_dir_all(final_parent).map_err(|err| format!("the runtime parent could not be created: {err}"))?;
        crate::download::reject_download_reparse_components(final_parent)?;
        crate::download::reject_download_reparse_components(&final_dir)?;
        let (rename_result, _) = crate::compat::rename_over(&staging, &final_dir);
        if let Err(err) = rename_result {
            return Err(format!("the verified runtime could not be promoted: {err}"));
        }
        let mut record = super::modules_registry::implicit_record(
            &request.id,
            super::modules_registry::runtime_name(&request.id),
            super::modules_registry::ModuleKind::Runtime,
        );
        record.state = super::modules_registry::ModuleState::Installed;
        record.version = request.version.clone();
        record.provenance = Some(provenance_value);
        match super::modules_registry::put(data_dir, record) {
            Ok(record) => Ok(serde_json::json!({ "ok": true, "runtime": record.view() })),
            Err(reason) => {
                if crate::download::reject_download_reparse_components(&final_dir).is_ok() {
                    let _ = std::fs::remove_dir_all(&final_dir);
                }
                Err(reason)
            }
        }
    })();
    if staging.exists() && crate::download::reject_download_reparse_components(&staging).is_ok() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    outcome
}

/// Network door for POST /api/modules/runtime/install.
pub(crate) async fn install_route(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(err) => return bad_request(format!("the body is not JSON: {err}")),
    };
    let mut request = InstallRequest {
        id: parsed["id"].as_str().unwrap_or("").trim().to_string(),
        version: parsed["version"].as_str().unwrap_or("").trim().to_string(),
        url: parsed["url"].as_str().unwrap_or("").trim().to_string(),
        sha256: parsed["sha256"].as_str().unwrap_or("").trim().to_ascii_lowercase(),
        size: parsed["size"].as_u64().unwrap_or(0),
        format: parsed["format"].as_str().unwrap_or("raw").trim().to_string(),
    };
    if let Some(id) = super::modules_registry::normalize_runtime_id(&request.id) {
        request.id = id.to_string();
    }
    if let Err(reason) = validate_request(&request) {
        return bad_request(reason);
    }
    if let Err(reason) = validate_download_url(&request.url) {
        return bad_request(reason);
    }
    let owned = data_dir.to_path_buf();
    match tokio::task::spawn_blocking(move || {
        let root = owned.join(RUNTIMES_FOLDER);
        if let Err(err) = std::fs::create_dir_all(&root) {
            return Err(format!("the runtime root could not be created: {err}"));
        }
        crate::download::reject_download_reparse_components(&root)?;
        let result = download_to_file(&request, &root).and_then(|stage| {
            let result = install_runtime_file(&owned, &request, &stage);
            let _ = std::fs::remove_file(&stage);
            result
        });
        result
    }).await {
        Ok(Ok(value)) => (value, StatusCode::OK),
        Ok(Err(reason)) => bad_request(reason),
        Err(err) => internal_error(format!("the runtime install thread was cancelled: {err}")),
    }
}

fn verify_body(data_dir: &Path, body: &[u8], allow_removed: bool) -> Result<(String, String), (Value, StatusCode)> {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(err) => return Err(bad_request(format!("the body is not JSON: {err}"))),
    };
    let mut id = parsed["id"].as_str().unwrap_or("").trim().to_string();
    let version = parsed["version"].as_str().unwrap_or("").trim().to_string();
    if let Some(canonical) = super::modules_registry::normalize_runtime_id(&id) {
        id = canonical.to_string();
    }
    if !super::modules_registry::runtime_id_known(&id) {
        return Err(bad_request("runtime id must be optional.ffmpeg or optional.uv-python"));
    }
    if !version.is_empty() && !safe_component(&version) {
        return Err(bad_request("runtime version is not a safe path component"));
    }
    let record = match super::modules_registry::record(data_dir, &id) {
        Ok(Some(record)) => record,
        Ok(None) => return Err(bad_request("the runtime is not registered")),
        Err(reason) => return Err(super::modules_registry::registry_refusal(&reason)),
    };
    if record.state == super::modules_registry::ModuleState::Removed && !allow_removed {
        return Err(bad_request("a removed runtime must be installed again explicitly"));
    }
    Ok((id, if version.is_empty() { record.version } else { version }))
}

pub(crate) async fn verify_route(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let (id, version) = match verify_body(data_dir, body, false) {
        Ok(pair) => pair,
        Err(pair) => return pair,
    };
    let owned = data_dir.to_path_buf();
    match tokio::task::spawn_blocking(move || {
        let _lifecycle = acquire_runtime_lock(&owned, &id, &version)?;
        let (path, digest) = inspect_runtime(&owned, &id, &version)?;
        let mut record = super::modules_registry::record(&owned, &id)?
            .ok_or_else(|| String::from("the runtime is not registered"))?;
        if let Some(provenance) = record.provenance.as_mut().and_then(Value::as_object_mut) {
            provenance.insert(String::from("verified"), Value::Bool(true));
            provenance.insert(String::from("binary_sha256"), Value::String(digest.clone()));
        }
        let record = super::modules_registry::put(&owned, record)?;
        Ok::<Value, String>(serde_json::json!({ "ok": true, "runtime": record.view(), "path": crate::api::tools::display_path(&path), "sha256": digest }))
    }).await {
        Ok(Ok(value)) => (value, StatusCode::OK),
        Ok(Err(reason)) => bad_request(reason),
        Err(err) => internal_error(format!("the runtime verify thread was cancelled: {err}")),
    }
}

/// Remove only the explicitly requested runtime folder. Lock errors are retried briefly; no lock
/// file or another process's handle is ever deleted. A persistent lock remains an explicit error,
/// and the tombstone stays in place so a later Remove can retry after the OS releases the handle.
fn remove_runtime_dir(target: &Path) -> Result<(), String> {
    let mut last_lock = None;
    for attempt in 0..4 {
        match std::fs::remove_dir_all(target) {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => {
                if crate::win::is_lock_error(&err) {
                    last_lock = Some(err);
                    if attempt < 3 {
                        std::thread::sleep(std::time::Duration::from_millis(200));
                        continue;
                    }
                    break;
                }
                return Err(format!("the runtime folder could not be removed: {err}"));
            }
        }
    }
    let reason = last_lock.map(|err| err.to_string()).unwrap_or_else(|| String::from("unknown lock error"));
    Err(format!("the runtime folder is still locked; retry Remove after the Windows lock is released: {reason}"))
}

pub(crate) async fn remove_route(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let (id, version) = match verify_body(data_dir, body, true) {
        Ok(pair) => pair,
        Err(pair) => return pair,
    };
    let owned = data_dir.to_path_buf();
    match tokio::task::spawn_blocking(move || {
        let _lifecycle = acquire_runtime_lock(&owned, &id, &version)?;
        let raw_target = version_dir(&owned, &id, &version);
        let mut record = super::modules_registry::record(&owned, &id)?
            .ok_or_else(|| String::from("the runtime is not registered"))?;
        if record.version != version {
            return Err(String::from("the requested version is not the registered runtime version"));
        }
        // Tombstone first: a failed delete leaves an explicit removal that can be retried safely.
        if record.state != super::modules_registry::ModuleState::Removed {
            record.state = super::modules_registry::ModuleState::Removed;
            record.reason = Some(String::from("runtime removed by explicit user action"));
            super::modules_registry::put(&owned, record.clone())?;
        }
        match std::fs::symlink_metadata(&raw_target) {
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok::<Value, String>(serde_json::json!({ "ok": true, "runtime": record.view(), "removed": crate::api::tools::display_path(&raw_target) }));
            }
            Err(err) => return Err(format!("the runtime target could not be inspected: {err}")),
        }
        let target = canonical_runtime_version(&owned, &id, &version)?;
        remove_runtime_dir(&target)?;
        Ok::<Value, String>(serde_json::json!({ "ok": true, "runtime": record.view(), "removed": crate::api::tools::display_path(&target) }))
    }).await {
        Ok(Ok(value)) => (value, StatusCode::OK),
        Ok(Err(reason)) => bad_request(reason),
        Err(err) => internal_error(format!("the runtime remove thread was cancelled: {err}")),
    }
}

/// Resolve ffmpeg for media extraction. A managed row is used only after its actual binary hash
/// matches. The old bundled binary remains a fallback, but if no usable binary exists the caller
/// gets an explicit capability_missing error instead of a fake extraction.
pub(crate) fn ffmpeg_capability(data_dir: &Path, exe_dir: &Path) -> Value {
    let record = match super::modules_registry::record(data_dir, super::modules_registry::FFMPEG_ID) {
        Ok(Some(record)) => record,
        Ok(None) => super::modules_registry::implicit_record(
            super::modules_registry::FFMPEG_ID,
            super::modules_registry::runtime_name(super::modules_registry::FFMPEG_ID),
            super::modules_registry::ModuleKind::Runtime,
        ),
        Err(reason) => return serde_json::json!({ "ok": false, "status": "capability_missing", "capability": "ffmpeg", "error": reason }),
    };
    if !record.state.enabled() {
        return serde_json::json!({
            "ok": false,
            "status": "capability_missing",
            "capability": "ffmpeg",
            "state": record.state.as_str(),
            "error": format!("managed ffmpeg is {}; install or restore it explicitly", record.state.as_str()),
        });
    }
    if record.state == super::modules_registry::ModuleState::Installed {
        return match inspect_runtime(data_dir, super::modules_registry::FFMPEG_ID, "") {
            Ok((path, digest)) => serde_json::json!({
                "ok": true,
                "status": "ok",
                "capability": "ffmpeg",
                "path": crate::api::tools::display_path(&path),
                "managed": true,
                "sha256": digest,
            }),
            Err(reason) => serde_json::json!({
                "ok": false,
                "status": "capability_missing",
                "capability": "ffmpeg",
                "managed": true,
                "error": format!("the managed ffmpeg is not verified: {reason}"),
            }),
        };
    }
    let bundled = exe_dir.join("bin").join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });
    if bundled.is_file() {
        return serde_json::json!({
            "ok": true,
            "status": "ok",
            "capability": "ffmpeg",
            "path": crate::api::tools::display_path(&bundled),
            "managed": false,
        });
    }
    serde_json::json!({
        "ok": false,
        "status": "capability_missing",
        "capability": "ffmpeg",
        "managed": false,
        "error": "ffmpeg is not installed; no frame of the clip was sampled",
    })
}

pub(crate) fn ffmpeg_path(data_dir: &Path, exe_dir: &Path) -> Result<PathBuf, String> {
    let capability = ffmpeg_capability(data_dir, exe_dir);
    if capability["ok"].as_bool() != Some(true) {
        return Err(capability["error"].as_str().unwrap_or("ffmpeg capability is missing").to_string());
    }
    let shown = capability["path"].as_str().unwrap_or("");
    if shown.is_empty() {
        return Err(String::from("ffmpeg capability did not name a binary"));
    }
    // The capability view uses the display path only for people. Resolve the actual path again from
    // the same trusted locations rather than feeding a display string back into a process.
    let record = super::modules_registry::record(data_dir, super::modules_registry::FFMPEG_ID)?;
    if record.as_ref().map(|row| row.state == super::modules_registry::ModuleState::Installed).unwrap_or(false) {
        let (path, _) = inspect_runtime(data_dir, super::modules_registry::FFMPEG_ID, "")?;
        return Ok(path);
    }
    let bundled = exe_dir.join("bin").join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });
    if bundled.is_file() {
        return Ok(bundled);
    }
    let _ = shown;
    Err(String::from("ffmpeg capability is missing"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn scratch(tag: &str) -> PathBuf {
        let serial = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir().join(format!("unstrata-stage3-runtime-{}-{serial}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("scratch root");
        let _ = tag;
        root
    }

    fn request(id: &str, version: &str, bytes: &[u8], format: &str) -> InstallRequest {
        InstallRequest {
            id: id.to_string(),
            version: version.to_string(),
            url: String::from("mock://local"),
            sha256: crate::engine::moe_plan::sha256_hex(bytes),
            size: bytes.len() as u64,
            format: format.to_string(),
        }
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn runtime_lock_name_uses_one_canonical_root_identity() {
        let root = scratch("lock-name");
        let data = root.join("data");
        std::fs::create_dir_all(&data).expect("data root");
        let first = runtime_lock_name(&data, "optional.ffmpeg", "1.0.0");
        let second = runtime_lock_name(&data.join("."), "optional.ffmpeg", "1.0.0");
        assert_eq!(first, second, "path spelling cannot bypass a cross-process lock");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn verified_raw_runtime_is_used_then_removed_with_a_tombstone() {
        let root = scratch("raw");
        let data_dir = root.join("data");
        let exe_dir = root.join("Release");
        let bytes = b"fake managed ffmpeg";
        let request = request(super::modules_registry::FFMPEG_ID, "1.0.0", bytes, "raw");
        let value = install_runtime_bytes(&data_dir, &request, bytes).expect("verified raw install");
        assert_eq!(value["ok"], true);
        let (path, digest) = inspect_runtime(&data_dir, super::modules_registry::FFMPEG_ID, "").expect("verified path");
        assert!(path.ends_with(binary_name(super::modules_registry::FFMPEG_ID)));
        assert_eq!(digest, crate::engine::moe_plan::sha256_hex(bytes));
        let capability = ffmpeg_capability(&data_dir, &exe_dir);
        assert_eq!(capability["ok"], true);
        assert_eq!(capability["managed"], true);
        let state = AppState::new(exe_dir.clone(), data_dir.clone());
        assert_eq!(super::super::extract_cache::ffmpeg_capability(&state)["ok"], true);
        let (value, status) = verify_route(&data_dir, br#"{"id":"optional.ffmpeg"}"#).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        let (value, status) = remove_route(&data_dir, br#"{"id":"optional.ffmpeg"}"#).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert!(!version_dir(&data_dir, super::modules_registry::FFMPEG_ID, "1.0.0").exists());
        let record = super::modules_registry::record(&data_dir, super::modules_registry::FFMPEG_ID).expect("registry").expect("row");
        assert_eq!(record.state, super::modules_registry::ModuleState::Removed);
        assert_eq!(ffmpeg_capability(&data_dir, &exe_dir)["status"], "capability_missing");
        std::fs::remove_dir_all(&root).ok();
    }

    #[cfg(target_os = "windows")]
    #[tokio::test]
    async fn locked_runtime_removal_is_retryable_and_preserves_live_lock() {
        let root = scratch("locked-remove");
        let data_dir = root.join("data");
        let bytes = b"fake managed ffmpeg";
        let install = request(super::modules_registry::FFMPEG_ID, "1.0.0", bytes, "raw");
        install_runtime_bytes(&data_dir, &install, bytes).expect("verified raw install");
        let target = version_dir(&data_dir, super::modules_registry::FFMPEG_ID, "1.0.0");

        // A zero-sharing directory handle is a synthetic live Windows lock. It belongs to this
        // test process and is closed before the recovery half of the test.
        let handle = unsafe {
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            const GENERIC_READ: u32 = 0x8000_0000;
            const OPEN_EXISTING: u32 = 3;
            let wide = crate::win_ffi::wide(&target.to_string_lossy());
            crate::win_ffi::CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                0,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS,
                std::ptr::null_mut(),
            )
        };
        assert!(!handle.is_null(), "the synthetic live lock must open");

        let (value, status) = remove_route(&data_dir, br#"{"id":"optional.ffmpeg"}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert!(target.exists(), "a live lock must not be deleted");
        let record = super::modules_registry::record(&data_dir, super::modules_registry::FFMPEG_ID)
            .expect("registry").expect("row");
        assert_eq!(record.state, super::modules_registry::ModuleState::Removed);
        let result = install_runtime_bytes(&data_dir, &install, bytes);
        assert!(result.is_err(), "reinstall must not delete a locked leftover");
        assert!(target.exists(), "the failed reinstall preserved the locked folder");

        unsafe { crate::win_ffi::CloseHandle(handle); }
        let (value, status) = remove_route(&data_dir, br#"{"id":"optional.ffmpeg"}"#).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert!(!target.exists(), "the retry removes the folder after the lock is released");
        install_runtime_bytes(&data_dir, &install, bytes).expect("same-version reinstall after lock release");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hash_mismatch_is_refused_before_promotion() {
        let root = scratch("mismatch");
        let data_dir = root.join("data");
        let bytes = b"not the pinned bytes";
        let mut request = request(super::modules_registry::FFMPEG_ID, "1.0.0", bytes, "raw");
        request.sha256 = String::from("0000000000000000000000000000000000000000000000000000000000000000");
        let result = install_runtime_bytes(&data_dir, &request, bytes);
        assert!(result.is_err());
        assert!(!version_dir(&data_dir, super::modules_registry::FFMPEG_ID, "1.0.0").exists());
        assert!(super::modules_registry::record(&data_dir, super::modules_registry::FFMPEG_ID).expect("registry").is_none());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn mock_zip_installs_nested_binary_and_tampering_disables_capability() {
        let root = scratch("zip");
        let data_dir = root.join("data");
        let exe_dir = root.join("Release");
        let payload = b"zip ffmpeg payload";
        let name = format!("bin/{}", binary_name(super::modules_registry::FFMPEG_ID));
        let archive = crate::engine::updater::one_entry_zip(&name, payload);
        let request = request(super::modules_registry::FFMPEG_ID, "2.0.0", &archive, "zip");
        install_runtime_bytes(&data_dir, &request, &archive).expect("verified mock zip");
        let (path, _) = inspect_runtime(&data_dir, super::modules_registry::FFMPEG_ID, "").expect("nested binary");
        assert!(path.ends_with(binary_name(super::modules_registry::FFMPEG_ID)));
        std::fs::write(&path, b"tampered").expect("tamper mock binary");
        assert!(inspect_runtime(&data_dir, super::modules_registry::FFMPEG_ID, "").is_err());
        assert_eq!(ffmpeg_capability(&data_dir, &exe_dir)["status"], "capability_missing");
        std::fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn loopback_install_route_verifies_a_small_mock_payload() {
        let root = scratch("loopback");
        let data_dir = root.join("data");
        let payload = b"loopback ffmpeg";
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
        let port = listener.local_addr().expect("listener address").port();
        let server_payload = payload.to_vec();
        let server = std::thread::spawn(move || {
            let _ = listener.set_nonblocking(true);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut buffer = [0u8; 4096];
                        let _ = stream.read(&mut buffer);
                        let header = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", server_payload.len());
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(&server_payload);
                        return;
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        if std::time::Instant::now() >= deadline {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(_) => return,
                }
            }
        });
        let body = serde_json::json!({
            "id": "ffmpeg",
            "version": "3.0.0",
            "url": format!("http://127.0.0.1:{port}/ffmpeg.exe"),
            "sha256": crate::engine::moe_plan::sha256_hex(payload),
            "size": payload.len() as u64,
            "format": "raw"
        });
        let (value, status) = install_route(&data_dir, body.to_string().as_bytes()).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["ok"], true);
        server.join().expect("loopback server");
        assert!(inspect_runtime(&data_dir, super::modules_registry::FFMPEG_ID, "").is_ok());
        std::fs::remove_dir_all(&root).ok();
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn abandoned_runtime_lock_allows_a_clean_retry() {
        const ROOT_ENV: &str = "UNSTRATA_TEST_ABANDONED_LOCK_ROOT";
        const OWNER_ENV: &str = "UNSTRATA_TEST_ABANDONED_LOCK_OWNER";
        if matches!(std::env::var(OWNER_ENV), Ok(value) if value == "1") {
            let root = PathBuf::from(std::env::var(ROOT_ENV).expect("owner root"));
            let data = root.join("data");
            std::fs::create_dir_all(&data).expect("owner data");
            let _guard = acquire_runtime_lock(&data, "abandoned-test", "1").expect("owner lock");
            std::fs::write(root.join("owner-ready"), b"ready").expect("owner ready marker");
            std::thread::sleep(std::time::Duration::from_secs(3));
            std::process::exit(0);
        }
        let root = scratch("abandoned-lock");
        let data_dir = root.join("data");
        std::fs::create_dir_all(&data_dir).expect("data root");
        let mut child = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "api::managed_runtimes::tests::abandoned_runtime_lock_allows_a_clean_retry",
                "--test-threads=1",
            ])
            .env(ROOT_ENV, &root)
            .env(OWNER_ENV, "1")
            .spawn()
            .expect("abandoned owner process");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !root.join("owner-ready").exists() {
            assert!(std::time::Instant::now() < deadline, "owner did not acquire the lock");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let abandoned = acquire_runtime_lock(&data_dir, "abandoned-test", "1");
        let status = child.wait().expect("owner process wait");
        assert!(status.success(), "owner process failed: {status}");
        match abandoned {
            Err(message) => assert!(message.contains("previous runtime owner exited"), "{message}"),
            Ok(_) => panic!("the first wait must report the abandoned owner"),
        }
        let retry = acquire_runtime_lock(&data_dir, "abandoned-test", "1");
        assert!(retry.is_ok(), "releasing the abandoned wait must permit retry");
        drop(retry);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn absent_ffmpeg_is_an_honest_capability_missing_result() {
        let root = scratch("absent");
        let data_dir = root.join("data");
        let exe_dir = root.join("Release");
        let capability = ffmpeg_capability(&data_dir, &exe_dir);
        assert_eq!(capability["ok"], false);
        assert_eq!(capability["status"], "capability_missing");
        assert!(ffmpeg_path(&data_dir, &exe_dir).is_err());
        assert!(!safe_component("../escape"));
        assert!(!safe_component("1/2"));
        std::fs::remove_dir_all(&root).ok();
    }
}
