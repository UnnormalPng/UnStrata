//! Selective engine packs, cached capabilities and per-model engine profiles.
//!
//! Managed payloads live below `data_dir/engines/<engine_id>/<version>`. The release tree is only a
//! read fallback for old installations. Every managed download keeps the updater's published
//! SHA-256 gate; a custom binary is a separate, explicit opt-in and never weakens that gate.

use super::{moe_plan, updater};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const ENGINE_IDS: [&str; 4] = [
    "llama-cpp-cuda",
    "llama-cpp-vulkan",
    "external-openai",
    "custom-binary",
];
pub const REGISTRY_FILE: &str = "registry.json";
pub const CAPABILITY_FILE: &str = "capabilities.json";
/// Bump this when cached capabilities can no longer be safely reused without raw probe text.
pub const CAPABILITY_CACHE_SCHEMA_VERSION: u32 = 1;

static PACK_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
thread_local! {
    static FAIL_REGISTRY_SAVE: std::cell::Cell<bool> = std::cell::Cell::new(false);
    static HASH_CALLS: std::cell::Cell<usize> = std::cell::Cell::new(0);
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PackRegistry {
    #[serde(default)]
    pub engines: BTreeMap<String, PackSlot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackSlot {
    #[serde(default = "managed_kind")]
    pub kind: String,
    #[serde(default = "stable_channel")]
    pub channel: String,
    #[serde(default)]
    pub active_version: Option<String>,
    #[serde(default)]
    pub prev_version: Option<String>,
    #[serde(default)]
    pub pinned_version: Option<String>,
    #[serde(default)]
    pub pending_first_run: bool,
    #[serde(default)]
    pub rollback: Option<RollbackRecord>,
    #[serde(default)]
    pub rollback_reason: Option<String>,
    #[serde(default)]
    pub versions: BTreeMap<String, PackVersion>,
    #[serde(default)]
    pub custom: Option<CustomBinary>,
}

impl Default for PackSlot {
    fn default() -> Self {
        Self {
            kind: managed_kind(),
            channel: stable_channel(),
            active_version: None,
            prev_version: None,
            pinned_version: None,
            pending_first_run: false,
            rollback: None,
            rollback_reason: None,
            versions: BTreeMap::new(),
            custom: None,
        }
    }
}

fn managed_kind() -> String { String::from("managed") }
fn stable_channel() -> String { String::from("stable") }

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PackVersion {
    pub relative_path: String,
    #[serde(default)]
    pub archive_sha256: Option<String>,
    #[serde(default)]
    pub binary_sha256: Option<String>,
    #[serde(default = "stable_channel")]
    pub channel: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomBinary {
    pub path: String,
    pub sha256: String,
    pub provenance: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackRecord {
    pub from_version: String,
    pub to_version: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(default)]
pub struct CapabilitySet {
    pub flash_attn: bool,
    pub mmproj: bool,
    #[serde(rename = "no_mmproj_offload", alias = "supports_no_mmproj_offload")]
    pub supports_no_mmproj_offload: bool,
    pub mtp: bool,
    pub draft: bool,
    #[serde(rename = "moe_cache_fit", alias = "supports_moe_cache_fit")]
    pub supports_moe_cache_fit: bool,
    pub device_offload: bool,
    pub reasoning: bool,
    pub supports_fit: bool,
    pub supports_ctx_checkpoints: bool,
    /// The modern spelling when present, otherwise the legacy checkpoint spacing flag.
    pub checkpoint_min_step_flag: Option<String>,
    pub supports_legacy_checkpoint_every_n_tokens: bool,
    pub supports_no_cache_idle_slots: bool,
    pub supports_cache_disk: bool,
    pub supports_load_mode: bool,
    pub legacy_load_flags: Vec<String>,
    pub supports_reasoning_format: bool,
    pub build_number: Option<u32>,
    pub flags: Vec<String>,
}

impl CapabilitySet {
    /// Parse only tokens printed by the binary. No flag is inferred from a model or a product name.
    pub fn from_help(help: &str) -> Self {
        Self::from_help_and_version(help, "")
    }

    pub fn from_help_and_version(help: &str, version: &str) -> Self {
        let supports = |flag: &str| moe_plan::help_supports(help.to_string(), flag.to_string());
        let mut flags = Vec::new();
        let mut add = |flag: &str| {
            if supports(flag) && !flags.iter().any(|held| held == flag) {
                flags.push(flag.to_string());
            }
        };
        for flag in [
            "-m", "--model", "--host", "--port", "-np", "--parallel", "-t", "--threads",
            "-c", "--ctx-size", "--max-context", "-b", "--batch-size", "-ub", "--ubatch-size",
            "-fa", "--flash-attn", "--mmproj", "--no-mmproj-offload", "--mtp", "--model-draft",
            "--spec-draft-model", "--spec-type", "--spec", "--lookup", "--draft-max", "--draft-max-auto",
            "--moe-cache-fit", "-ngl", "--n-gpu-layers", "--gpu-layers", "--override-tensor", "-fit", "--fit",
            "--reasoning-budget", "--reasoning-effort", "--reasoning-format", "--ctx-checkpoints", "-cms",
            "--checkpoint-min-step", "--checkpoint-every-n-tokens", "--no-cache-idle-slots", "--cache-idle-slots",
            "--cache-disk", "--cache-ram", "--slot-save-path", "-ctk", "-ctv", "-tb", "--threads-batch",
            "-lm", "--load-mode", "--mmap", "--mlock", "--no-mmap",
        ] {
            add(flag);
        }
        let flash_attn = supports("-fa") || supports("--flash-attn");
        let mmproj = supports("--mmproj");
        let supports_no_mmproj_offload = supports("--no-mmproj-offload");
        let draft = supports("--model-draft") || supports("--spec-draft-model") || supports("--draft-max") || supports("--draft-max-auto") || supports("--lookup");
        let mtp = draft || supports("--mtp") || supports("--spec-type") || supports("--spec");
        let supports_moe_cache_fit = supports("--moe-cache-fit");
        let supports_fit = supports("-fit") || supports("--fit");
        let device_offload = supports_no_mmproj_offload || supports_fit || supports("-ngl") || supports("--n-gpu-layers") || supports("--gpu-layers") || supports("--override-tensor");
        let reasoning = supports("--reasoning-budget") || supports("--reasoning-effort");
        let supports_reasoning_format = supports("--reasoning-format");
        let supports_ctx_checkpoints = supports("--ctx-checkpoints");
        let supports_legacy_checkpoint_every_n_tokens = supports("--checkpoint-every-n-tokens");
        let checkpoint_min_step_flag = if supports("--checkpoint-min-step") {
            Some(String::from("--checkpoint-min-step"))
        } else if supports("-cms") {
            Some(String::from("-cms"))
        } else if supports_legacy_checkpoint_every_n_tokens {
            Some(String::from("--checkpoint-every-n-tokens"))
        } else {
            None
        };
        // Only the negative switch is safe to emit. A build advertising --cache-idle-slots alone
        // does not prove that it also accepts --no-cache-idle-slots.
        let supports_no_cache_idle_slots = supports("--no-cache-idle-slots");
        let supports_cache_disk = supports("--cache-disk");
        let supports_load_mode = supports("-lm") || supports("--load-mode");
        let legacy_load_flags = ["--mmap", "--mlock", "--no-mmap"]
            .into_iter()
            .filter(|flag| supports(flag))
            .map(String::from)
            .collect();
        let build_number = Self::parse_build_number(version);
        Self {
            flash_attn,
            mmproj,
            supports_no_mmproj_offload,
            mtp,
            draft,
            supports_moe_cache_fit,
            device_offload,
            reasoning,
            supports_fit,
            supports_ctx_checkpoints,
            checkpoint_min_step_flag,
            supports_legacy_checkpoint_every_n_tokens,
            supports_no_cache_idle_slots,
            supports_cache_disk,
            supports_load_mode,
            legacy_load_flags,
            supports_reasoning_format,
            build_number,
            flags,
        }
    }

    fn parse_build_number(version: &str) -> Option<u32> {
        let bytes = version.as_bytes();
        let mut i = 0;
        while i + 5 <= bytes.len() {
            if bytes[i..i + 5].eq_ignore_ascii_case(b"build")
                && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
            {
                let mut j = i + 5;
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b':' | b'=') {
                    j += 1;
                }
                if j > i + 5 {
                    let start = j;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    let end_ok = j == bytes.len() || !bytes[j].is_ascii_alphanumeric();
                    if j > start && end_ok {
                        if let Ok(build) = version[start..j].parse::<u32>() {
                            return Some(build);
                        }
                    }
                }
            }
            i += 1;
        }
        let mut after_commit = false;
        let mut pos = 0;
        while pos < bytes.len() {
            if !bytes[pos].is_ascii_alphanumeric() {
                pos += 1;
                continue;
            }
            let start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_alphanumeric() {
                pos += 1;
            }
            let token = &bytes[start..pos];
            if after_commit {
                after_commit = false;
                continue;
            }
            if token.eq_ignore_ascii_case(b"commit") {
                after_commit = true;
                continue;
            }
            if token.len() > 1
                && matches!(token[0], b'b' | b'B')
                && token[1..].iter().all(|b| b.is_ascii_digit())
            {
                if let Ok(build) = version[start + 1..pos].parse::<u32>() {
                    return Some(build);
                }
            }
        }
        None
    }

    /// Builds 10105..=10144 spell `-lm mlock` as an mmap alias; newer and unknown builds do not.
    pub fn load_mode_mlock_is_mmap_quirk(&self) -> bool {
        matches!(self.build_number, Some(10105..=10144))
    }

    pub fn supports_draft_slot_kv(&self) -> bool {
        self.build_number.is_some_and(|build| build >= 11669)
    }

    /// PR #24779 landed around b10145, not at build 24779. Unknown builds stay conservative.
    pub fn supports_utf8_win_args(&self) -> bool {
        self.build_number.is_some_and(|build| build >= 10145)
    }

    pub fn needs_non_ascii_path_warning(&self) -> bool {
        !self.supports_utf8_win_args()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityEntry {
    pub canonical_path: String,
    pub sha256: String,
    pub size: u64,
    pub capabilities: CapabilitySet,
    pub help: String,
    pub version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CapabilityCache {
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub entries: BTreeMap<String, CapabilityEntry>,
}

struct ProbeOutcome {
    capabilities: CapabilitySet,
    help: String,
    version: String,
    sha256: String,
    probed: bool,
}

/// The stable identity used by launch reuse. The metadata triple avoids re-hashing a large
/// executable on every status/Load read; SHA-256 is computed only on a cold or changed entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryIdentity {
    pub canonical_path: String,
    pub sha256: String,
    pub size: u64,
    pub mtime_nanos: u128,
}

#[derive(Clone)]
struct IdentityCacheEntry {
    identity: BinaryIdentity,
    help: String,
    version: String,
}

#[cfg(not(test))]
static BINARY_IDENTITY_CACHE: std::sync::LazyLock<Mutex<BTreeMap<String, IdentityCacheEntry>>> =
    std::sync::LazyLock::new(|| Mutex::new(BTreeMap::new()));
#[cfg(test)]
thread_local! {
    static BINARY_IDENTITY_CACHE: std::cell::RefCell<BTreeMap<String, IdentityCacheEntry>> =
        std::cell::RefCell::new(BTreeMap::new());
}
const BINARY_IDENTITY_CACHE_CAPACITY: usize = 8;

fn with_binary_identity_cache<R>(f: impl FnOnce(&mut BTreeMap<String, IdentityCacheEntry>) -> R) -> R {
    #[cfg(not(test))]
    {
        let mut cache = BINARY_IDENTITY_CACHE.lock().unwrap_or_else(|p| p.into_inner());
        f(&mut cache)
    }
    #[cfg(test)]
    {
        BINARY_IDENTITY_CACHE.with(|cache| f(&mut cache.borrow_mut()))
    }
}

/// Forget all in-process identity/help entries after a pack or channel mutation. The on-disk
/// capability cache remains valid because its keys still contain the actual SHA-256.
pub fn invalidate_binary_identity_cache() {
    with_binary_identity_cache(|cache| cache.clear());
}

fn identity_cache_entry(exe: &Path, force: bool) -> Result<IdentityCacheEntry, String> {
    if !exe.is_file() {
        return Err(format!("engine binary {} is not a file", exe.display()));
    }
    let canonical = exe.canonicalize().map_err(|e| format!("cannot resolve {}: {e}", exe.display()))?;
    let metadata = std::fs::metadata(&canonical).map_err(|e| format!("cannot stat {}: {e}", canonical.display()))?;
    let mtime_nanos = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let key = canonical.display().to_string();
    let identity = BinaryIdentity {
        canonical_path: key.clone(),
        sha256: String::new(),
        size: metadata.len(),
        mtime_nanos,
    };
    if !force {
        let cached = with_binary_identity_cache(|cache| cache.get(&key).cloned());
        if let Some(entry) = cached {
            if entry.identity.canonical_path == identity.canonical_path
                && entry.identity.size == identity.size
                && entry.identity.mtime_nanos == identity.mtime_nanos
            {
                return Ok(entry);
            }
        }
    }
    let sha256 = sha256_file(&canonical)?;
    let entry = IdentityCacheEntry {
        identity: BinaryIdentity { sha256, ..identity },
        help: String::new(),
        version: String::new(),
    };
    with_binary_identity_cache(|cache| {
        cache.insert(key, entry.clone());
        while cache.len() > BINARY_IDENTITY_CACHE_CAPACITY {
            if let Some(oldest) = cache.keys().next().cloned() {
                cache.remove(&oldest);
            } else {
                break;
            }
        }
    });
    Ok(entry)
}

fn remember_identity_probe(identity: &BinaryIdentity, help: String, version: String) {
    with_binary_identity_cache(|cache| {
        if let Some(entry) = cache.get_mut(&identity.canonical_path) {
            if entry.identity == *identity {
                entry.help = help;
                entry.version = version;
            }
        }
    });
}

/// Return the cached identity, hashing only when the canonical path/size/mtime triple is new.
pub fn binary_identity_for_launch(exe: &Path) -> Result<BinaryIdentity, String> {
    identity_cache_entry(exe, false).map(|entry| entry.identity)
}

fn registry_path(data_dir: &Path) -> PathBuf {
    data_dir.join("engines").join(REGISTRY_FILE)
}

fn capability_path(data_dir: &Path) -> PathBuf {
    data_dir.join("engines").join(CAPABILITY_FILE)
}

fn load_registry(data_dir: &Path) -> Result<PackRegistry, String> {
    let path = registry_path(data_dir);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(PackRegistry::default()),
        Err(error) => return Err(format!("engine registry {} could not be read: {error}", path.display())),
    };
    let body: &[u8] = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
    let value: Value = serde_json::from_slice(body)
        .map_err(|error| format!("engine registry {} is malformed JSON: {error}", path.display()))?;
    serde_json::from_value(value)
        .map_err(|error| format!("engine registry {} has an invalid schema: {error}", path.display()))
}

pub(crate) fn registry_is_readable(data_dir: &Path) -> bool {
    load_registry(data_dir).is_ok()
}

fn save_registry(data_dir: &Path, registry: &PackRegistry) -> Result<(), String> {
    #[cfg(test)]
    if FAIL_REGISTRY_SAVE.with(|fail| fail.get()) {
        return Err(String::from("injected registry save failure"));
    }
    let value = serde_json::to_value(registry).map_err(|e| format!("engine registry could not be encoded: {e}"))?;
    super::write_json(data_dir, &registry_path(data_dir), &value)
}

fn load_capability_cache(data_dir: &Path) -> CapabilityCache {
    let value = super::read_json(&capability_path(data_dir));
    let cache: CapabilityCache = serde_json::from_value(value).unwrap_or_default();
    if cache.schema_version == CAPABILITY_CACHE_SCHEMA_VERSION {
        cache
    } else {
        // Pre-Pass-5A rows have no schema and may lack both new fields and raw probe text.
        // Treat the whole old table as a miss so an explicit probe can rebuild it safely.
        CapabilityCache { schema_version: CAPABILITY_CACHE_SCHEMA_VERSION, entries: BTreeMap::new() }
    }
}

fn save_capability_cache(data_dir: &Path, cache: &CapabilityCache) -> Result<(), String> {
    let mut current = cache.clone();
    current.schema_version = CAPABILITY_CACHE_SCHEMA_VERSION;
    let value = serde_json::to_value(current).map_err(|e| format!("capability cache could not be encoded: {e}"))?;
    super::write_json(data_dir, &capability_path(data_dir), &value)
}

pub const BENCH_CACHE_FILE: &str = "benchmark.json";

fn bench_cache_path(data_dir: &Path) -> PathBuf {
    data_dir.join("engines").join(BENCH_CACHE_FILE)
}

fn load_bench_cache_unlocked(data_dir: &Path) -> super::pack_bench::BenchCache {
    super::pack_bench::load_bench_cache(&bench_cache_path(data_dir))
}

fn save_bench_cache_unlocked(data_dir: &Path, cache: &super::pack_bench::BenchCache) -> Result<(), String> {
    super::pack_bench::save_bench_cache(&bench_cache_path(data_dir), cache)
}

/// Read-only cache access for the admin GET door. No probe or process is started here.
pub fn load_bench_cache(data_dir: &Path) -> super::pack_bench::BenchCache {
    let _guard = PACK_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    load_bench_cache_unlocked(data_dir)
}

#[cfg(test)]
pub fn save_bench_cache(data_dir: &Path, cache: &super::pack_bench::BenchCache) -> Result<(), String> {
    let _guard = PACK_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    save_bench_cache_unlocked(data_dir, cache)
}

/// Insert one completed record and update the binary/architecture restore index only when the
/// continuation supplied actual cache telemetry. Inconclusive rows never overwrite a known verdict.
pub fn record_bench_result(data_dir: &Path, record: &super::pack_bench::BenchRecord) -> Result<(), String> {
    let _guard = PACK_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut cache = load_bench_cache_unlocked(data_dir);
    let key = record.key.cache_key()?;
    let index_key = super::pack_bench::disk_restore_index_key(&record.key.binary_sha256, &record.model_arch)?;
    let measured_at_unix = record.metrics.measured_at_unix;
    cache.records.insert(key, record.clone());
    let index_entry = match &record.metrics.disk_restore {
        super::pack_bench::DiskRestoreVerdict::Compatible { restored_cache_n, prompt_tokens, snapshot_bytes, .. } => {
            Some(super::pack_bench::DiskRestoreIndexEntry {
                binary_sha256: record.key.binary_sha256.clone(),
                model_arch: record.model_arch.clone(),
                reusable: true,
                restored_cache_n: *restored_cache_n,
                observed_cache_n: *restored_cache_n,
                prompt_tokens: *prompt_tokens,
                snapshot_bytes: *snapshot_bytes,
                measured_at_unix,
            })
        }
        super::pack_bench::DiskRestoreVerdict::IncompatibleZeroReuse { expected_prompt_tokens, observed_cache_n, snapshot_bytes } => {
            Some(super::pack_bench::DiskRestoreIndexEntry {
                binary_sha256: record.key.binary_sha256.clone(),
                model_arch: record.model_arch.clone(),
                reusable: false,
                restored_cache_n: 0,
                observed_cache_n: *observed_cache_n,
                prompt_tokens: *expected_prompt_tokens,
                snapshot_bytes: *snapshot_bytes,
                measured_at_unix,
            })
        }
        super::pack_bench::DiskRestoreVerdict::Inconclusive { .. } => None,
    };
    if let Some(entry) = index_entry {
        cache.disk_restore.insert(index_key, entry);
    }
    save_bench_cache_unlocked(data_dir, &cache)
}

pub fn cached_bench_records(data_dir: &Path) -> Vec<super::pack_bench::BenchRecord> {
    load_bench_cache(data_dir).records.into_values().collect()
}

pub fn disk_restore_compatibility(
    data_dir: &Path,
    binary_sha256: &str,
    model_arch: &str,
) -> Option<super::pack_bench::DiskRestoreIndexEntry> {
    let key = super::pack_bench::disk_restore_index_key(binary_sha256, model_arch).ok()?;
    load_bench_cache(data_dir).disk_restore.get(&key).cloned()
}

/// Read the newest benchmark metrics for the exact launched binary, weights fingerprint and
/// architecture. Missing keys are a cache miss, never a reason to ban disk slot caching.
pub fn bench_metrics_for_slot(
    data_dir: &Path,
    binary_sha256: &str,
    model_fingerprint: &str,
    model_arch: &str,
) -> Option<super::pack_bench::BenchMetrics> {
    if binary_sha256.is_empty() || model_fingerprint.is_empty() || model_arch.is_empty() {
        return None;
    }
    load_bench_cache(data_dir)
        .records
        .values()
        .filter(|record| {
            record.key.binary_sha256 == binary_sha256
                && record.key.model_fingerprint == model_fingerprint
                && record.model_arch == model_arch
        })
        .max_by_key(|record| record.metrics.measured_at_unix)
        .map(|record| record.metrics.clone())
}

pub fn bench_view(data_dir: &Path) -> Value {
    let cache = load_bench_cache(data_dir);
    json!({
        "ok": true,
        "schemaVersion": cache.schema_version,
        "records": cached_bench_records(data_dir),
        "diskRestore": cache.disk_restore,
    })
}

/// Optional query-scoped lookup used by GET /api/packs/bench. The full diskRestore map remains in
/// the response; this adds one explicit (binary, architecture) verdict when both keys are supplied.
pub fn bench_view_with_compatibility(data_dir: &Path, binary_sha256: &str, model_arch: &str) -> Value {
    let mut view = bench_view(data_dir);
    if !binary_sha256.is_empty() && !model_arch.is_empty() {
        view["compatibility"] = json!(disk_restore_compatibility(data_dir, binary_sha256, model_arch));
    }
    view
}

fn valid_engine_id(id: &str) -> bool { ENGINE_IDS.contains(&id) }

fn valid_version(version: &str) -> bool {
    !version.is_empty()
        && version.len() <= 128
        && version != "."
        && version != ".."
        && !version.contains("..")
        && version.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn engine_dir(data_dir: &Path, id: &str) -> PathBuf {
    data_dir.join("engines").join(id)
}

fn version_dir(data_dir: &Path, id: &str, version: &str) -> PathBuf {
    engine_dir(data_dir, id).join(version)
}

fn binary_name() -> &'static str {
    if cfg!(windows) { "llama-server.exe" } else { "llama-server" }
}

fn binary_in(dir: &Path) -> Option<PathBuf> {
    let path = dir.join(binary_name());
    path.is_file().then_some(path)
}

/// Validate a registry version before it can become active again. The lexical id rule is backed by
/// canonical containment and an on-disk executable check, so stale or traversing records fail closed.
fn validate_version_target(data_dir: &Path, id: &str, version: &str, slot: &PackSlot) -> Result<(), String> {
    if !valid_version(version) {
        return Err(format!("version {version:?} is not a valid pack version id"));
    }
    let record = slot.versions.get(version)
        .ok_or_else(|| format!("version {version} is not present in the pack registry"))?;
    let expected_relative = format!("engines/{id}/{version}");
    if record.relative_path != expected_relative {
        return Err(format!("version {version} has an invalid registry path"));
    }
    let root = engine_dir(data_dir, id);
    let canonical_root = root.canonicalize()
        .map_err(|error| format!("pack root {}: {error}", root.display()))?;
    let target = version_dir(data_dir, id, version);
    let canonical_target = target.canonicalize()
        .map_err(|error| format!("version {version} folder is missing or unreadable: {error}"))?;
    if canonical_target.parent() != Some(canonical_root.as_path()) || !canonical_target.starts_with(&canonical_root) {
        return Err(format!("version {version} resolves outside the pack root"));
    }
    if !canonical_target.is_dir() || binary_in(&canonical_target).is_none() {
        return Err(format!("version {version} has no engine binary on disk"));
    }
    Ok(())
}

fn validate_rollback_target(
    data_dir: &Path,
    id: &str,
    failed_version: &str,
    previous: &str,
    slot: &PackSlot,
) -> Result<(), String> {
    if previous == failed_version || slot.active_version.as_deref() == Some(previous) {
        return Err(String::from("rollback target must differ from the active and failed versions"));
    }
    validate_version_target(data_dir, id, previous, slot)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    #[cfg(test)]
    HASH_CALLS.with(|calls| calls.set(calls.get() + 1));
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut stream = moe_plan::Sha256Stream::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(|e| format!("cannot hash {}: {e}", path.display()))?;
        if count == 0 { break; }
        stream.update(&buffer[..count]);
    }
    Ok(stream.finish_hex())
}

fn cache_key(canonical: &Path, sha256: &str) -> String {
    format!("{}::{}", canonical.display(), sha256)
}

fn cached_entry(data_dir: &Path, canonical: &Path, sha256: &str) -> Option<CapabilityEntry> {
    let mut entry = load_capability_cache(data_dir).entries.get(&cache_key(canonical, sha256))?.clone();
    // A capabilities row without raw --help is not a valid launch contract, even if its JSON has
    // the current schema. Force an explicit re-probe instead of inventing conservative defaults.
    if entry.help.trim().is_empty() {
        return None;
    }
    entry.capabilities = CapabilitySet::from_help_and_version(&entry.help, &entry.version);
    Some(entry)
}

fn store_probe(data_dir: &Path, canonical: &Path, sha256: &str, size: u64, help: String, version: String) -> Result<CapabilitySet, String> {
    let capabilities = if version.trim().is_empty() {
        CapabilitySet::from_help(&help)
    } else {
        CapabilitySet::from_help_and_version(&help, &version)
    };
    let entry = CapabilityEntry {
        canonical_path: canonical.display().to_string(),
        sha256: sha256.to_string(),
        size,
        capabilities: capabilities.clone(),
        help,
        version,
    };
    let mut cache = load_capability_cache(data_dir);
    cache.entries.insert(cache_key(canonical, sha256), entry);
    // A binary is large; keep the on-disk probe table bounded without touching any payload.
    while cache.entries.len() > 32 {
        if let Some(first) = cache.entries.keys().next().cloned() {
            cache.entries.remove(&first);
        } else {
            break;
        }
    }
    save_capability_cache(data_dir, &cache)?;
    Ok(capabilities)
}

fn probe_capabilities(data_dir: &Path, exe: &Path) -> Result<ProbeOutcome, String> {
    probe_capabilities_with_force(data_dir, exe, false)
}

fn probe_capabilities_with_force(data_dir: &Path, exe: &Path, force: bool) -> Result<ProbeOutcome, String> {
    let cached_identity = identity_cache_entry(exe, force)?;
    let identity = cached_identity.identity.clone();
    let canonical = PathBuf::from(&identity.canonical_path);
    if !force {
        if let Some(entry) = cached_entry(data_dir, &canonical, &identity.sha256) {
            remember_identity_probe(&identity, entry.help.clone(), entry.version.clone());
            return Ok(ProbeOutcome {
                capabilities: entry.capabilities,
                help: entry.help,
                version: entry.version,
                sha256: identity.sha256,
                probed: true,
            });
        }
    }
    // This is the only probe door. Callers invoke it from install, custom registration or an
    // explicit POST probe; GET views use cached_entry or the existing in-memory read-only cache.
    let help = moe_plan::probe_help_fresh(&canonical);
    // The build number comes only from --version; probe it with the same engine-only env profile as
    // --help even when the help page succeeded. A version-only result is never persisted as help.
    let version = moe_plan::probe_version_fresh(&canonical);
    let probed = !help.trim().is_empty() || !version.trim().is_empty();
    // Never persist an empty/timed-out help page (or a version-only fallback) as a valid cache
    // entry. A version-only smoke check still succeeds, but the next launch must probe again.
    let capabilities = if help.trim().is_empty() {
        invalidate_binary_identity_cache();
        CapabilitySet::from_help_and_version("", &version)
    } else {
        let capabilities = store_probe(data_dir, &canonical, &identity.sha256, identity.size, help.clone(), version.clone())?;
        remember_identity_probe(&identity, help.clone(), version.clone());
        capabilities
    };
    Ok(ProbeOutcome { capabilities, help, version, sha256: identity.sha256, probed })
}

fn protected_custom_path(path: &Path) -> bool {
    let text = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    text.contains("/downloads/")
        || text.contains("/models/")
        
        || text.contains("ui_backup_before_overhaul")
}

fn register_custom_binary_impl(data_dir: &Path, path: &str, probe: bool) -> Result<Value, String> {
    // A custom path may have been replaced in place; invalidate before hashing/probing it.
    invalidate_binary_identity_cache();
    let raw = PathBuf::from(path.trim());
    if raw.as_os_str().is_empty() {
        return Err(String::from("custom binary: a path is required"));
    }
    // Check the spelling before any filesystem operation, so a protected folder is never inspected.
    if protected_custom_path(&raw) {
        return Err(String::from("custom binary: protected model, download and backup folders are refused"));
    }
    if !raw.is_file() {
        return Err(format!("custom binary {} is not a file", raw.display()));
    }
    let canonical = raw.canonicalize().map_err(|e| format!("custom binary cannot be resolved: {e}"))?;
    if protected_custom_path(&canonical) {
        return Err(String::from("custom binary: the resolved path is protected"));
    }
    let sha256 = sha256_file(&canonical)?;
    let outcome = if probe {
        probe_capabilities(data_dir, &canonical)?
    } else {
        ProbeOutcome { capabilities: CapabilitySet::default(), help: String::new(), version: String::new(), sha256: sha256.clone(), probed: false }
    };
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut registry = load_registry(data_dir)?;
    let slot = registry.engines.entry(String::from("custom-binary")).or_default();
    slot.kind = String::from("custom");
    let previous = slot.active_version.clone();
    slot.custom = Some(CustomBinary {
        path: canonical.display().to_string(),
        sha256,
        provenance: String::from("user-opt-in"),
    });
    slot.active_version = Some(String::from("custom"));
    slot.prev_version = previous.filter(|v| v != "custom");
    slot.pending_first_run = true;
    slot.rollback = None;
    slot.rollback_reason = None;
    let response_sha = slot.custom.as_ref().map(|c| c.sha256.clone()).unwrap_or_default();
    save_registry(data_dir, &registry)?;
    invalidate_binary_identity_cache();
    Ok(json!({
        "ok": true,
        "engineId": "custom-binary",
        "path": canonical.display().to_string(),
        "sha256": response_sha,
        "provenance": "user-opt-in",
        "probed": outcome.probed,
        "capabilities": serde_json::to_value(outcome.capabilities).unwrap_or(Value::Null),
    }))
}

pub fn register_custom_binary(data_dir: &Path, path: &str) -> Result<Value, String> {
    register_custom_binary_impl(data_dir, path, true)
}

pub fn remove_custom_binary(data_dir: &Path) -> Result<Value, String> {
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut registry = load_registry(data_dir)?;
    let slot = registry.engines.get_mut("custom-binary").ok_or(String::from("custom binary is not registered"))?;
    if slot.active_version.as_deref() == Some("custom") && slot.prev_version.is_none() {
        return Err(String::from("select another engine before removing the active custom binary"));
    }
    let removed = slot.custom.take().ok_or(String::from("custom binary is not registered"))?;
    slot.active_version = slot.prev_version.take();
    slot.pending_first_run = false;
    save_registry(data_dir, &registry)?;
    invalidate_binary_identity_cache();
    // The user's executable is never deleted; only the opt-in registration is removed.
    Ok(json!({ "ok": true, "removed": removed.path, "note": "the registration was removed; the user's file was left untouched" }))
}

/// Explicitly refresh one installed pack's capability page. This is the only API door that asks
/// for a fresh spawn; the request is mutating and therefore already behind the host guards.
pub fn probe_pack(data_dir: &Path, exe_dir: &Path, id: &str, version: Option<&str>) -> Result<Value, String> {
    if !valid_engine_id(id) {
        return Err(String::from("unknown engine pack slot"));
    }
    if id == "external-openai" {
        return Err(String::from("an external server profile has no local binary to probe"));
    }
    let (exe, chosen) = {
        let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let registry = load_registry(data_dir)?;
        let slot = registry.engines.get(id).cloned().unwrap_or_default();
        match id {
            "custom-binary" => {
                let custom = slot.custom.as_ref().ok_or_else(|| String::from("register a custom binary first"))?;
                if protected_custom_path(Path::new(&custom.path)) {
                    return Err(String::from("the registered custom path is protected"));
                }
                let path = PathBuf::from(&custom.path);
                if !path.is_file() {
                    return Err(String::from("the registered custom binary is not on disk"));
                }
                let actual = sha256_file(&path)?;
                if !actual.eq_ignore_ascii_case(&custom.sha256) {
                    return Err(String::from("the custom binary changed after opt-in; register it again explicitly"));
                }
                (path, String::from("custom"))
            }
            _ => {
                let registered = version.filter(|v| !v.is_empty()).map(str::to_string)
                    .or_else(|| slot.active_version.clone());
                if let Some(chosen) = registered {
                    if !valid_version(&chosen) || !slot.versions.contains_key(&chosen) {
                        return Err(format!("version {chosen} is not installed"));
                    }
                    let exe = binary_in(&version_dir(data_dir, id, &chosen))
                        .ok_or_else(|| format!("version {chosen} has no engine binary"))?;
                    (exe, chosen)
                } else {
                    // A legacy bundled binary remains readable, but it needs one explicit POST
                    // probe before the launch planner can use its capability page.
                    let channel = source_channel(id).ok_or_else(|| String::from("not a managed binary slot"))?;
                    let exe = super::channel_exe(exe_dir, channel)
                        .or_else(|| super::legacy_engine_exe(exe_dir))
                        .ok_or_else(|| String::from("choose an installed pack version or bundled engine first"))?;
                    (exe, String::from("bundled"))
                }
            }
        }
    };
    let outcome = probe_capabilities_with_force(data_dir, &exe, true)?;
    let provenance = if id == "custom-binary" { "user-opt-in" } else if chosen == "bundled" { "bundled-read-fallback" } else { "managed-pack" };
    Ok(json!({
        "ok": true,
        "engineId": id,
        "version": chosen,
        "path": exe.display().to_string(),
        "sha256": outcome.sha256,
        "provenance": provenance,
        "capabilities": serde_json::to_value(outcome.capabilities).unwrap_or(Value::Null),
        "probe": {
            "helpChars": outcome.help.chars().count(),
            "version": outcome.version,
            "probed": outcome.probed
        }
    }))
}

pub fn ensure_cached_help_for_path(data_dir: &Path, exe: &Path) -> Result<String, String> {
    let cached = cached_help_for_path(data_dir, exe);
    if !cached.trim().is_empty() {
        return Ok(cached);
    }
    {
        let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let registry = load_registry(data_dir)?;
        if let Some(custom) = registry.engines.get("custom-binary").and_then(|s| s.custom.as_ref()) {
            if !custom.path.is_empty() && paths_match(Path::new(&custom.path), exe) {
                if protected_custom_path(exe) {
                    return Err(String::from("the registered custom path is protected"));
                }
                let actual = sha256_file(exe)?;
                if !actual.eq_ignore_ascii_case(&custom.sha256) {
                    return Err(String::from("the custom binary changed after opt-in; register it again explicitly"));
                }
            }
        }
    }
    let _install_guard = super::updater::InstallBusyGuard::claim()
        .ok_or_else(|| String::from("another engine pack operation is already running"))?;
    let outcome = probe_capabilities_with_force(data_dir, exe, false)?;
    if outcome.help.trim().is_empty() {
        return Err(format!("capability probe returned empty help output for {}", exe.display()));
    }
    Ok(outcome.help)
}

pub fn pack_id_for_legacy_channel(channel: &str) -> Option<&'static str> {
    match channel {
        "upstream-cuda" => Some("llama-cpp-cuda"),
        "upstream-vulkan" => Some("llama-cpp-vulkan"),
        _ => None,
    }
}

fn source_channel(id: &str) -> Option<&'static str> {
    match id {
        "llama-cpp-cuda" => Some("upstream-cuda"),
        "llama-cpp-vulkan" => Some("upstream-vulkan"),
        _ => None,
    }
}

fn require_digest(digest: Option<String>, name: &str) -> Result<String, String> {
    digest.filter(|d| d.len() == 64 && d.chars().all(|c| c.is_ascii_hexdigit()))
        .ok_or_else(|| format!("{name} has no published SHA-256; managed installation is refused"))
}

fn new_managed_staging(data_dir: &Path, id: &str) -> Result<PathBuf, String> {
    if !valid_engine_id(id) {
        return Err(format!("{id} is not a known engine pack slot"));
    }
    static STAGING_MARK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let parent = data_dir.join("engines").join(".staging");
    if crate::path_gate::path_has_reparse_point(&parent, true) {
        return Err(String::from("the engine staging parent is a reparse point"));
    }
    std::fs::create_dir_all(&parent).map_err(|e| format!("cannot create staging parent: {e}"))?;
    if crate::path_gate::path_has_reparse_point(&parent, false) {
        return Err(String::from("the engine staging parent is not a regular directory"));
    }
    for _ in 0..128 {
        let mark = STAGING_MARK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let staging = parent.join(format!("{id}-{}-{mark}", std::process::id()));
        match std::fs::create_dir(&staging) {
            Ok(()) => {
                if crate::path_gate::path_has_reparse_point(&staging, false) {
                    let _ = std::fs::remove_dir(&staging);
                    return Err(String::from("the new engine staging folder is not a regular directory"));
                }
                return Ok(staging);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("cannot create staging folder: {err}")),
        }
    }
    Err(String::from("could not allocate a unique engine staging folder"))
}

fn remove_managed_staging(path: &Path) {
    if !crate::path_gate::path_has_reparse_point(path, false) {
        let _ = std::fs::remove_dir_all(path);
    }
}

struct ManagedStagingGuard {
    path: PathBuf,
    keep: bool,
}

impl Drop for ManagedStagingGuard {
    fn drop(&mut self) {
        if !self.keep {
            remove_managed_staging(&self.path);
        }
    }
}

fn download_managed(data_dir: &Path, id: &str, channel: &str, requested_version: Option<&str>) -> Result<(PathBuf, String, String, Option<PathBuf>, PathBuf), String> {
    let source_name = source_channel(id).ok_or_else(|| format!("{id} is not a managed binary slot"))?;
    let source = updater::channel_source(source_name).ok_or_else(|| format!("{source_name} has no upstream source"))?;
    if !matches!(channel, "stable" | "nightly" | "pinned") {
        return Err(String::from("update channel must be stable, nightly or pinned"));
    }
    let staging = new_managed_staging(data_dir, id)?;
    let mut staging_guard = ManagedStagingGuard { path: staging.clone(), keep: false };
    let releases = updater::fetch_release_list(source.repo)?;
    let picked = releases.iter().find(|release| {
        if release.get("draft").and_then(Value::as_bool).unwrap_or(false) { return false; }
        let prerelease = release.get("prerelease").and_then(Value::as_bool).unwrap_or(false);
        if channel == "stable" && prerelease { return false; }
        if channel == "nightly" && !prerelease { return false; }
        if channel == "pinned" {
            return requested_version.is_some_and(|wanted| release.get("tag_name").and_then(Value::as_str) == Some(wanted));
        }
        true
    }).and_then(|release| {
        let assets = updater::parse_release_assets(release);
        updater::pick_asset(&assets, source_name).map(|asset| (release.clone(), assets, asset))
    }).ok_or_else(|| format!("no {} release for {id} matches the requested channel", channel))?;
    let (release, assets, main) = picked;
    let version = release.get("tag_name").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if !valid_version(&version) {
        remove_managed_staging(&staging);
        return Err(String::from("the upstream release tag is not a safe version folder name"));
    }
    let main_digest = require_digest(updater::resolve_digest(&assets, &main)?, &main.name)?;
    let main_path = updater::download_asset(source_name, &main, &staging, Some(&main_digest))?;
    let cudart_path = if source.has_cudart {
        let cudart = updater::paired_cudart(&assets, &main.name)
            .ok_or_else(|| String::from("the CUDA runtime archive is missing"))?;
        let cudart_digest = require_digest(updater::resolve_digest(&assets, cudart)?, &cudart.name)?;
        Some(updater::download_asset(source_name, cudart, &staging, Some(&cudart_digest))?)
    } else {
        None
    };
    staging_guard.keep = true;
    Ok((main_path, version, main_digest, cudart_path, staging))
}

fn promote_staged_version(
    data_dir: &Path,
    id: &str,
    version: &str,
    staging: &Path,
    archive_sha256: &str,
    binary_sha256: &str,
    channel: &str,
) -> Result<Value, String> {
    if !valid_engine_id(id) || source_channel(id).is_none() || !valid_version(version) {
        return Err(String::from("invalid managed engine id or version"));
    }
    let final_dir = version_dir(data_dir, id, version);
    let root_raw = engine_dir(data_dir, id);
    if crate::path_gate::path_has_reparse_point(&root_raw, true) || crate::path_gate::path_has_reparse_point(&final_dir, true) {
        return Err(String::from("the engine pack destination contains a reparse point"));
    }
    std::fs::create_dir_all(&root_raw).map_err(|e| format!("cannot create engine pack folder: {e}"))?;
    if crate::path_gate::path_has_reparse_point(&root_raw, false) {
        return Err(String::from("the engine pack root is not a regular directory"));
    }
    let root = root_raw.canonicalize().map_err(|e| format!("cannot resolve engine pack root: {e}"))?;
    // The version is validated as one plain path component, so joining it to the canonical root is
    // both the containment check and the exact promotion destination on Windows verbatim paths.
    let final_canonical = root.join(version);
    if final_canonical.parent() != Some(root.as_path()) || !final_canonical.starts_with(&root) {
        return Err(String::from("refusing to promote outside the engine pack root"));
    }
    if final_dir.exists() {
        return Err(format!("version {version} already exists; refusing to overwrite a user-selected pack"));
    }
    // A malformed registry is refused before the folder is renamed.
    let mut registry = load_registry(data_dir)?;
    std::fs::rename(staging, &final_dir).map_err(|e| format!("cannot promote {version}: {e}"))?;
    let slot = registry.engines.entry(id.to_string()).or_default();
    let previous = slot.active_version.clone();
    slot.kind = managed_kind();
    slot.channel = channel.to_string();
    slot.pinned_version = (channel == "pinned").then(|| version.to_string());
    slot.prev_version = previous.clone();
    slot.active_version = Some(version.to_string());
    slot.pending_first_run = true;
    slot.rollback = None;
    slot.rollback_reason = None;
    slot.versions.insert(version.to_string(), PackVersion {
        relative_path: format!("engines/{id}/{version}"),
        archive_sha256: Some(archive_sha256.to_string()),
        binary_sha256: Some(binary_sha256.to_string()),
        channel: channel.to_string(),
    });
    if let Err(error) = save_registry(data_dir, &registry) {
        invalidate_binary_identity_cache();
        return match std::fs::rename(&final_dir, staging) {
            Ok(()) => Err(format!("registry save failed for {version}: {error}; promoted folder was restored to staging")),
            Err(revert) => Err(format!("registry save failed for {version}: {error}; reverting the folder also failed: {revert}")),
        };
    }
    invalidate_binary_identity_cache();
    Ok(json!({ "ok": true, "engineId": id, "version": version, "previousVersion": previous, "pendingFirstRun": true }))
}

pub fn install_pack(data_dir: &Path, id: &str, channel: &str, requested_version: Option<&str>) -> Result<Value, String> {
    if !valid_engine_id(id) {
        return Err(format!("{id} is not a known engine pack slot"));
    }
    if !matches!(channel, "stable" | "nightly" | "pinned") {
        return Err(String::from("update channel must be stable, nightly or pinned"));
    }
    if id == "external-openai" {
        let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let mut registry = load_registry(data_dir)?;
        let slot = registry.engines.entry(id.to_string()).or_default();
        slot.kind = String::from("external");
        slot.active_version = Some(String::from("external"));
        slot.channel = channel.to_string();
        save_registry(data_dir, &registry)?;
        invalidate_binary_identity_cache();
        return Ok(json!({ "ok": true, "engineId": id, "note": "external server profile registered; no binary was downloaded" }));
    }
    if id == "custom-binary" {
        return Err(String::from("use the custom binary registration door for this slot"));
    }
    if channel == "pinned" && requested_version.is_none() {
        let registry = load_registry(data_dir)?;
        let version = registry.engines.get(id).and_then(|s| s.pinned_version.clone().or_else(|| s.active_version.clone()))
            .ok_or_else(|| String::from("pinned install needs an installed version"))?;
        return select_pack(data_dir, id, Some(&version));
    }
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (main_zip, version, archive_sha, cudart_zip, staging) = download_managed(data_dir, id, channel, requested_version)?;
    let _staging_guard = ManagedStagingGuard { path: staging.clone(), keep: false };
    let version_staging = staging.join(&version);
    if crate::path_gate::path_has_reparse_point(&version_staging, true) {
        return Err(String::from("the version staging path is a reparse point"));
    }
    std::fs::create_dir(&version_staging).map_err(|e| format!("cannot create version staging folder: {e}"))?;
    if crate::path_gate::path_has_reparse_point(&version_staging, false) {
        return Err(String::from("the version staging folder is not a regular directory"));
    }
    let extracted = updater::extract_zip_to_dir(&main_zip, &version_staging).map_err(|e| format!("engine archive extraction failed: {e}"))?;
    let _ = extracted;
    if let Some(cudart) = cudart_zip.as_deref() {
        updater::extract_zip_to_dir(cudart, &version_staging).map_err(|e| format!("CUDA runtime extraction failed: {e}"))?;
        updater::hoist_nested_dlls(&version_staging);
    }
    let exe = binary_in(&version_staging).ok_or_else(|| String::from("the archive does not contain llama-server.exe at its root"))?;
    let binary_sha = sha256_file(&exe)?;
    let probe = probe_capabilities(data_dir, &exe)?;
    if !probe.probed {
        remove_managed_staging(&version_staging);
        return Err(String::from("the new engine did not print a version or help page; nothing was promoted"));
    }
    let result = promote_staged_version(data_dir, id, &version, &version_staging, &archive_sha, &binary_sha, channel);
    let _ = std::fs::remove_file(&main_zip);
    if let Some(path) = cudart_zip { let _ = std::fs::remove_file(path); }
    remove_managed_staging(&staging);
    result.map(|mut value| {
        value["capabilities"] = serde_json::to_value(probe.capabilities).unwrap_or(Value::Null);
        value["probe"] = json!({ "helpChars": probe.help.chars().count(), "version": probe.version, "probed": probe.probed });
        value
    })
}

pub fn select_pack(data_dir: &Path, id: &str, version: Option<&str>) -> Result<Value, String> {
    if !valid_engine_id(id) { return Err(String::from("unknown engine pack slot")); }
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut registry = load_registry(data_dir)?;
    let slot = registry.engines.entry(id.to_string()).or_default();
    let chosen = match id {
        "external-openai" => String::from("external"),
        "custom-binary" => {
            if slot.custom.is_none() { return Err(String::from("register a custom binary first")); }
            String::from("custom")
        }
        _ => version.ok_or_else(|| String::from("select needs an installed version"))?.to_string(),
    };
    if id != "external-openai" && id != "custom-binary" && (!valid_version(&chosen) || !slot.versions.contains_key(&chosen)) {
        return Err(format!("version {chosen} is not installed"));
    }
    if id != "external-openai" && id != "custom-binary" && binary_in(&version_dir(data_dir, id, &chosen)).is_none() {
        return Err(format!("version {chosen} has no engine binary"));
    }
    let previous = slot.active_version.clone();
    slot.prev_version = previous.filter(|old| old != &chosen);
    slot.active_version = Some(chosen.clone());
    slot.pending_first_run = true;
    slot.rollback = None;
    slot.rollback_reason = None;
    let previous_version = slot.prev_version.clone();
    save_registry(data_dir, &registry)?;
    invalidate_binary_identity_cache();
    Ok(json!({ "ok": true, "engineId": id, "activeVersion": chosen, "previousVersion": previous_version }))
}

pub fn pin_pack(data_dir: &Path, id: &str, version: &str) -> Result<Value, String> {
    if source_channel(id).is_none() || !valid_version(version) {
        return Err(String::from("only a managed installed version can be pinned"));
    }
    select_pack(data_dir, id, Some(version))?;
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut registry = load_registry(data_dir)?;
    let slot = registry.engines.get_mut(id).ok_or(String::from("pack is not registered"))?;
    slot.channel = String::from("pinned");
    slot.pinned_version = Some(version.to_string());
    save_registry(data_dir, &registry)?;
    invalidate_binary_identity_cache();
    Ok(json!({ "ok": true, "engineId": id, "channel": "pinned", "pinnedVersion": version }))
}

pub fn set_channel(data_dir: &Path, id: &str, channel: &str) -> Result<Value, String> {
    if !valid_engine_id(id) || !matches!(channel, "stable" | "nightly" | "pinned") {
        return Err(String::from("unknown engine id or update channel"));
    }
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut registry = load_registry(data_dir)?;
    let slot = registry.engines.entry(id.to_string()).or_default();
    if channel == "pinned" && slot.pinned_version.is_none() && slot.active_version.is_none() {
        return Err(String::from("pin an installed version before choosing Pinned"));
    }
    slot.channel = channel.to_string();
    save_registry(data_dir, &registry)?;
    invalidate_binary_identity_cache();
    Ok(json!({ "ok": true, "engineId": id, "channel": channel }))
}

pub fn remove_pack(data_dir: &Path, id: &str, version: &str) -> Result<Value, String> {
    if source_channel(id).is_none() || !valid_version(version) {
        return Err(String::from("only an inactive managed version can be removed"));
    }
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut registry = load_registry(data_dir)?;
    let original_registry = registry.clone();
    let slot = registry.engines.get_mut(id).ok_or(String::from("pack is not registered"))?;
    if slot.active_version.as_deref() == Some(version) {
        // Validate the fallback before changing even the in-memory active state.
        let previous = slot.prev_version.clone().ok_or_else(|| String::from("select another version before removing the only active pack"))?;
        validate_rollback_target(data_dir, id, version, &previous, slot)?;
        slot.active_version = Some(previous);
        slot.prev_version = None;
        slot.pending_first_run = true;
    }
    let root = engine_dir(data_dir, id);
    let target = version_dir(data_dir, id, version);
    let canonical_root = root.canonicalize().unwrap_or_else(|_| root.clone());
    let canonical_target = target.canonicalize().map_err(|_| String::from("the version folder does not exist"))?;
    if canonical_target.parent() != Some(canonical_root.as_path()) || !canonical_target.starts_with(&canonical_root) {
        return Err(String::from("refusing to remove a path outside the pack root"));
    }
    // Detach first. A save failure leaves both the old registry and the directory untouched.
    slot.versions.remove(version);
    if slot.prev_version.as_deref() == Some(version) { slot.prev_version = None; }
    save_registry(data_dir, &registry)?;
    if let Err(error) = std::fs::remove_dir_all(&canonical_target) {
        // The directory is still present, so restore the old registry if possible rather than
        // leaving an unregistered directory behind after a partial mutation.
        return match save_registry(data_dir, &original_registry) {
            Ok(()) => Err(format!("cannot remove pack version: {error}; registry was restored")),
            Err(restore) => Err(format!("cannot remove pack version: {error}; registry restore also failed: {restore}")),
        };
    }
    invalidate_binary_identity_cache();
    Ok(json!({ "ok": true, "engineId": id, "removedVersion": version }))
}

fn profile_set(data_dir: &Path, model: &str) -> Value {
    let found = crate::engine::model_settings_for(data_dir, model).unwrap_or_else(|| json!({}));
    if found.get("set").and_then(Value::as_object).is_some() {
        found.get("set").cloned().unwrap_or_else(|| json!({}))
    } else {
        found
    }
}

pub fn profile_for_model(data_dir: &Path, model: &str) -> Value {
    profile_set(data_dir, model)
}


fn number_in(set: &Value, key: &str, lo: f64, hi: f64, whole: bool) -> Result<(), String> {
    let Some(value) = set.get(key).and_then(Value::as_f64) else { return Ok(()); };
    if !value.is_finite() || value < lo || value > hi || (whole && value.fract() != 0.0) {
        return Err(format!("{key} is outside the permitted profile range"));
    }
    Ok(())
}

fn word_in(set: &Value, key: &str, allowed: &[&str]) -> Result<(), String> {
    if let Some(word) = set.get(key).and_then(Value::as_str) {
        if !allowed.contains(&word) { return Err(format!("{key} is not an allowed profile value")); }
    }
    Ok(())
}

pub fn save_model_profile(data_dir: &Path, model: &str, changes: &Value) -> Result<Value, String> {
    if model.trim().is_empty() { return Err(String::from("profile: model identifier is empty")); }
    let incoming = changes.as_object().ok_or(String::from("profile: expected a settings object"))?;
    const ALLOWED: &[&str] = &[
        "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "repetition_penalty", "presence_penalty",
        "max_tokens", "ctx_size", "reasoning", "thinking", "vision_mode", "flash_attn", "mtp", "mtp_draft",
        "engine_id", "pinned_version", "customArgs", "computerUseMode", "readPictures", "no_mmproj_offload",
        "calcContext", "calcKv", "cache_type_k", "cache_type_v", "kv_resident",
    ];
    for key in incoming.keys() {
        if !ALLOWED.contains(&key.as_str()) { return Err(format!("profile: unsupported setting {key}")); }
    }
    let mut merged = profile_set(data_dir, model).as_object().cloned().unwrap_or_default();
    for (key, value) in incoming { merged.insert(key.clone(), value.clone()); }
    let set = Value::Object(merged);
    number_in(&set, "temperature", 0.0, 2.0, false)?;
    number_in(&set, "top_p", 0.01, 1.0, false)?;
    number_in(&set, "top_k", 1.0, 64.0, true)?;
    number_in(&set, "min_p", 0.0, 1.0, false)?;
    number_in(&set, "repeat_penalty", 0.0, 2.0, false)?;
    number_in(&set, "repetition_penalty", 0.0, 2.0, false)?;
    number_in(&set, "max_tokens", 1.0, 1_048_576.0, true)?;
    number_in(&set, "ctx_size", 1024.0, super::MAX_CONTEXT_CEILING, true)?;
    word_in(&set, "reasoning", &["low", "auto", "high"])?;
    word_in(&set, "thinking", &["off", "none", "low", "medium", "high", "max", "auto"])?;
    word_in(&set, "vision_mode", &["auto", "cpu", "gpu"])?;
    word_in(&set, "flash_attn", &["auto", "on", "off"])?;
    word_in(&set, "mtp", &["off", "auto", "on"])?;
    number_in(&set, "calcContext", 512.0, super::MAX_CONTEXT_CEILING as f64, true)?;
    number_in(&set, "kv_resident", 0.0, super::MAX_CONTEXT_CEILING as f64, true)?;
    word_in(&set, "computerUseMode", &["save_work", "full_performance"])?;
    for key in ["readPictures", "no_mmproj_offload"] {
        if set.get(key).is_some_and(|value| !value.is_boolean()) {
            return Err(format!("profile: {key} must be true or false"));
        }
    }
    for key in ["calcKv", "cache_type_k", "cache_type_v"] {
        if let Some(value) = set.get(key) {
            let Some(word) = value.as_str() else { return Err(format!("profile: {key} must be a KV format")); };
            if !["f16", "q8_0", "q4_0", "int8", "fp16"].contains(&word) {
                return Err(format!("profile: {key} is not an allowed KV format"));
            }
        }
    }
    if set.get("computerUseMode").is_some_and(|value| !value.is_string()) {
        return Err(String::from("profile: computerUseMode must be save_work or full_performance"));
    }
    if let Some(id) = set.get("engine_id").and_then(Value::as_str) {
        if id != "auto" && !valid_engine_id(id) { return Err(String::from("profile: unknown engine binding")); }
    }
    if let Some(version) = set.get("pinned_version").and_then(Value::as_str) {
        if !version.is_empty() && !valid_version(version) { return Err(String::from("profile: invalid pinned version")); }
    }
    if let Some(draft) = set.get("mtp_draft").and_then(Value::as_str) {
        if draft.len() > 200 || draft.chars().any(|c| matches!(c, '\n' | '\r' | '\0')) {
            return Err(String::from("profile: invalid draft configuration"));
        }
    }
    super::model_preset_save(data_dir, model, &set)
}

pub fn apply_profile_to_config(data_dir: &Path, model: &str, mut cfg: Value) -> Value {
    let profile = profile_set(data_dir, model);
    let context = profile.get("ctx_size").or_else(|| profile.get("calcContext")).and_then(Value::as_u64);
    if let Some(context) = context { cfg["ctx_size"] = json!(context); }
    if let Some(word) = profile.get("flash_attn").and_then(Value::as_str) { cfg["flash_attn"] = json!(word); }
    if let Some(word) = profile.get("vision_mode").and_then(Value::as_str) { cfg["vision_mode"] = json!(word); }
    if let Some(enabled) = profile.get("readPictures").and_then(Value::as_bool) {
        cfg["read_pictures"] = json!(enabled);
        if enabled && profile.get("vision_mode").is_none() { cfg["vision_mode"] = json!("cpu"); }
    }
    if let Some(enabled) = profile.get("no_mmproj_offload").and_then(Value::as_bool) {
        cfg["no_mmproj_offload"] = json!(enabled);
        if enabled && profile.get("vision_mode").is_none() { cfg["vision_mode"] = json!("cpu"); }
    }
    if let Some(word) = profile.get("computerUseMode").and_then(Value::as_str) { cfg["computer_use"] = json!(word); }
    if let Some(word) = profile.get("calcKv").and_then(Value::as_str) {
        cfg["cache_type_k"] = json!(word);
        cfg["cache_type_v"] = json!(word);
    }
    for key in ["cache_type_k", "cache_type_v"] {
        if let Some(word) = profile.get(key).and_then(Value::as_str) { cfg[key] = json!(word); }
    }
    if let Some(tokens) = profile.get("kv_resident").and_then(Value::as_u64) { cfg["kv_resident"] = json!(tokens); }
    if let Some(word) = profile.get("mtp").and_then(Value::as_str) {
        cfg["spec_mode"] = json!(if word == "off" { "off" } else { "mtp" });
    }
    if let Some(reasoning) = profile.get("reasoning").and_then(Value::as_str) {
        cfg["reasoning_effort"] = json!(reasoning);
    }
    if let Some(sampling) = profile.as_object() {
        if !cfg["sampling"].is_object() { cfg["sampling"] = json!({}); }
        let target = cfg["sampling"].as_object_mut();
        if let Some(target) = target {
            for key in ["temperature", "top_p", "top_k", "min_p", "max_tokens"] {
                if let Some(value) = sampling.get(key) { target.insert(key.to_string(), value.clone()); }
            }
            if let Some(value) = sampling.get("repeat_penalty").or_else(|| sampling.get("repetition_penalty")) {
                target.insert(String::from("repetition_penalty"), value.clone());
            }
        }
    }
    cfg
}

/// Apply saved defaults to an outbound request without overwriting an explicit client value.
/// The model identifier is resolved before this function is called, so one model's profile cannot
/// leak into another model's request.
pub fn apply_profile_to_request(data_dir: &Path, model: &str, request: &mut Value) {
    if !request.is_object() { return; }
    let profile = profile_set(data_dir, model);
    let sampling_missing = match request.get("sampling") {
        None => true,
        Some(Value::Object(map)) if map.is_empty() => true,
        _ => false,
    };
    if sampling_missing {
        let mut sampling = request.get("sampling").and_then(Value::as_object).cloned().unwrap_or_default();
        for key in ["temperature", "top_p", "top_k", "min_p", "max_tokens"] {
            if let Some(value) = profile.get(key) { sampling.insert(key.to_string(), value.clone()); }
        }
        if let Some(value) = profile.get("repeat_penalty").or_else(|| profile.get("repetition_penalty")) {
            sampling.insert(String::from("repetition_penalty"), value.clone());
        }
        if !sampling.is_empty() { request["sampling"] = Value::Object(sampling); }
    }
    if request.get("reasoning_effort").is_none() {
        if let Some(word) = profile.get("reasoning").and_then(Value::as_str) {
            if word == "low" || word == "high" {
                request["reasoning_effort"] = json!(word);
            }
        }
    }
    if request.get("max_tokens").is_none() {
        if let Some(value) = profile.get("max_tokens") { request["max_tokens"] = value.clone(); }
    }
}

fn paths_match(left: &Path, right: &Path) -> bool {
    if left == right { return true; }
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// A benchmark executable must be a registered pack binary or one of the release engine channels.
/// Arbitrary executables are rejected before hashing, probing, or spawning them.
pub fn validate_bench_binary(data_dir: &Path, exe_dir: Option<&Path>, binary: &Path) -> Result<(), String> {
    if !binary.is_file() {
        return Err(String::from("benchmark binary is not a file"));
    }
    let registry = load_registry(data_dir).map_err(|error| format!("cannot read the pack registry: {error}"))?;
    for (id, slot) in &registry.engines {
        if id == "external-openai" || !valid_engine_id(id) {
            continue;
        }
        if let Some(custom) = slot.custom.as_ref() {
            if verified_custom_path(custom).is_some_and(|path| paths_match(&path, binary)) {
                return Ok(());
            }
        }
        for (version, record) in &slot.versions {
            if !valid_version(version) || record.relative_path != format!("engines/{id}/{version}") {
                continue;
            }
            let candidate = version_dir(data_dir, id, version).join(binary_name());
            if paths_match(&candidate, binary) {
                let root = engine_dir(data_dir, id).canonicalize()
                    .map_err(|error| format!("cannot resolve pack root: {error}"))?;
                let target = candidate.canonicalize()
                    .map_err(|error| format!("cannot resolve pack binary: {error}"))?;
                if target.starts_with(&root) {
                    return Ok(());
                }
            }
        }
    }
    if let Some(exe_dir) = exe_dir {
        let mut candidates = Vec::new();
        if let Some(path) = super::engine_exe(exe_dir) {
            candidates.push(path);
        }
        for channel in super::ENGINE_CHANNELS.iter().copied() {
            if let Some(path) = super::channel_exe(exe_dir, channel) {
                candidates.push(path);
            }
        }
        if candidates.iter().any(|candidate| {
            if !paths_match(candidate, binary) {
                return false;
            }
            let (Ok(target), Some(parent)) = (candidate.canonicalize(), candidate.parent()) else {
                return false;
            };
            let Ok(root) = parent.canonicalize() else {
                return false;
            };
            target.starts_with(&root)
        }) {
            return Ok(());
        }
    }
    Err(String::from("benchmark binary is not a registered pack or an approved release engine path"))
}

/// Weights must be a real GGUF file below one of the model roots already approved by the app.
pub fn validate_bench_model(exe_dir: Option<&Path>, data_dir: &Path, model: &Path) -> Result<(), String> {
    let is_gguf = model.extension().map(|extension| extension.to_string_lossy().to_ascii_lowercase() == "gguf").unwrap_or(false);
    if !is_gguf || !model.is_file() {
        return Err(String::from("benchmark model must be an existing .gguf file"));
    }
    let canonical = model.canonicalize().map_err(|error| format!("cannot resolve benchmark model: {error}"))?;
    let roots = match exe_dir {
        Some(exe_dir) => crate::compat::models_roots(exe_dir, data_dir),
        None => vec![data_dir.join("models")],
    };
    for root in roots {
        let Ok(root) = root.canonicalize() else { continue; };
        if canonical.starts_with(&root) {
            return Ok(());
        }
    }
    Err(String::from("benchmark model is outside the approved model roots"))
}

/// Live harness only: explicitly probe a new approved binary into the isolated capability cache.
/// This is never called by GET or by the normal admin POST route.
#[cfg(test)]
pub fn probe_bench_binary_for_live(data_dir: &Path, exe_dir: &Path, binary: &Path) -> Result<CapabilitySet, String> {
    validate_bench_binary(data_dir, Some(exe_dir), binary)?;
    let canonical = binary.canonicalize().map_err(|error| format!("cannot resolve benchmark binary: {error}"))?;
    let _identity = binary_identity_for_launch(&canonical)?;
    probe_capabilities(data_dir, &canonical).map(|outcome| outcome.capabilities)
}

fn find_slot_and_version(registry: &PackRegistry, data_dir: &Path, exe: &Path) -> Option<(String, String)> {
    for (id, slot) in &registry.engines {
        if !valid_engine_id(id) { continue; }
        if let Some(custom) = slot.custom.as_ref() {
            if verified_custom_path(custom).is_some_and(|path| paths_match(&path, exe)) {
                return Some((id.clone(), String::from("custom")));
            }
        }
        if let Some(version) = slot.active_version.as_ref().filter(|version| valid_version(version)) {
            if id != "custom-binary" && id != "external-openai" && paths_match(&version_dir(data_dir, id, version).join(binary_name()), exe) {
                return Some((id.clone(), version.clone()));
            }
        }
    }
    None
}

pub fn first_run_succeeded(data_dir: &Path, exe: &Path, weights: bool) -> Result<(), String> {
    if !weights { return Ok(()); }
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut registry = load_registry(data_dir)?;
    let Some((id, _version)) = find_slot_and_version(&registry, data_dir, exe) else { return Ok(()); };
    let slot = registry.engines.get_mut(&id).expect("slot was just found");
    if slot.pending_first_run {
        slot.pending_first_run = false;
        save_registry(data_dir, &registry)?;
    }
    Ok(())
}

fn clean_reason(reason: &str) -> String {
    let cleaned: String = reason.chars().map(|c| if matches!(c, '\r' | '\n' | '\0') { ' ' } else { c }).collect();
    cleaned.chars().take(240).collect()
}

pub fn first_run_failed(data_dir: &Path, exe: &Path, weights: bool, reason: &str) -> Result<Value, String> {
    if !weights { return Ok(json!({ "ok": true, "rolledBack": false })); }
    let _guard = PACK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut registry = load_registry(data_dir)?;
    let Some((id, failed_version)) = find_slot_and_version(&registry, data_dir, exe) else {
        return Ok(json!({ "ok": true, "rolledBack": false }));
    };
    let slot = registry.engines.get_mut(&id).expect("slot was just found");
    if !slot.pending_first_run { return Ok(json!({ "ok": true, "rolledBack": false })); }
    let previous = slot.prev_version.clone();
    if let Some(previous_version) = previous.as_deref() {
        validate_rollback_target(data_dir, &id, &failed_version, previous_version, slot)?;
    }
    let record = RollbackRecord {
        from_version: failed_version.clone(),
        to_version: previous.clone(),
        reason: clean_reason(reason),
    };
    let rolled_back = previous.is_some();
    if rolled_back {
        slot.active_version = previous.clone();
        slot.prev_version = Some(failed_version.clone());
        slot.pinned_version = previous.clone();
    } else {
        // There is no known-good sibling to select. Keep the failed pack visible, but disarm the
        // first-run retry and require an explicit user selection instead of looping forever.
        slot.prev_version = None;
        slot.pinned_version = slot.active_version.clone();
    }
    slot.pending_first_run = false;
    slot.channel = String::from("pinned");
    slot.rollback_reason = Some(record.reason.clone());
    slot.rollback = Some(record);
    let active_for_response = slot.active_version.clone();
    let reason_for_response = slot.rollback.as_ref().map(|r| r.reason.clone()).unwrap_or_default();
    save_registry(data_dir, &registry)?;
    invalidate_binary_identity_cache();
    Ok(json!({
        "ok": true,
        "rolledBack": rolled_back,
        "engineId": id,
        "activeVersion": active_for_response,
        "reason": reason_for_response.clone(),
        "rollbackReason": reason_for_response.clone(),
        "rollback_reason": reason_for_response,
        "note": if rolled_back { "rolled back to the previous known-good version" } else { "no previous version exists; automatic retry is disarmed" }
    }))
}

fn verified_custom_path(custom: &CustomBinary) -> Option<PathBuf> {
    if protected_custom_path(Path::new(&custom.path)) { return None; }
    let path = PathBuf::from(&custom.path);
    if !path.is_file() { return None; }
    let actual = sha256_file(&path).ok()?;
    actual.eq_ignore_ascii_case(&custom.sha256).then_some(path)
}

fn active_binary(data_dir: &Path, id: &str) -> Option<PathBuf> {
    let registry = load_registry(data_dir).ok()?;
    let slot = registry.engines.get(id)?;
    match id {
        "external-openai" => None,
        "custom-binary" => slot.custom.as_ref().and_then(verified_custom_path),
        _ => {
            let version = slot.active_version.as_ref().filter(|version| valid_version(version))?;
            binary_in(&version_dir(data_dir, id, version))
        }
    }
}

pub fn default_binary(data_dir: &Path) -> Option<PathBuf> {
    for id in ["llama-cpp-cuda", "llama-cpp-vulkan", "custom-binary"] {
        if let Some(path) = active_binary(data_dir, id) { return Some(path); }
    }
    None
}

pub fn resolve_model_binary(data_dir: &Path, model: &str, fallback: Option<PathBuf>) -> Option<PathBuf> {
    if !registry_is_readable(data_dir) {
        return None;
    }
    let profile = profile_set(data_dir, model);
    let id = profile.get("engine_id").and_then(Value::as_str).unwrap_or("auto");
    if id != "auto" && valid_engine_id(id) {
        if id == "external-openai" { return None; }
        if id == "custom-binary" { return active_binary(data_dir, id); }
        let registry = load_registry(data_dir).ok()?;
        let slot = registry.engines.get(id)?;
        let version = profile.get("pinned_version").and_then(Value::as_str).filter(|v| valid_version(v))
            .or(slot.pinned_version.as_deref().filter(|v| valid_version(v)))
            .or(slot.active_version.as_deref().filter(|v| valid_version(v)))?;
        return binary_in(&version_dir(data_dir, id, version));
    }
    // Auto keeps the existing GGUF/hardware router as its first choice, then uses an installed pack.
    fallback.or_else(|| default_binary(data_dir))
}

pub fn is_custom_binary(data_dir: &Path, exe: &Path) -> bool {
    let Some(registry) = load_registry(data_dir).ok() else { return false; };
    registry.engines.get("custom-binary").and_then(|s| s.custom.as_ref())
        .is_some_and(|custom| verified_custom_path(custom).is_some_and(|path| paths_match(&path, exe)))
}

fn cached_entry_for_exe(data_dir: &Path, exe: &Path) -> Option<CapabilityEntry> {
    // A warm in-process entry avoids the full executable hash. A changed size/mtime forces a new
    // digest, so a replaced binary can never inherit capabilities from the old file.
    let identity = identity_cache_entry(exe, false).ok()?.identity;
    let canonical = PathBuf::from(&identity.canonical_path);
    let entry = cached_entry(data_dir, &canonical, &identity.sha256)?;
    remember_identity_probe(&identity, entry.help.clone(), entry.version.clone());
    Some(entry)
}

/// Read the cached help page without ever spawning `--help` or `--version`.
pub fn cached_help_for_path(data_dir: &Path, exe: &Path) -> String {
    cached_entry_for_exe(data_dir, exe).map(|entry| entry.help).unwrap_or_default()
}

pub fn cached_capabilities_for_path(data_dir: &Path, exe: &Path) -> Option<CapabilitySet> {
    cached_entry_for_exe(data_dir, exe).map(|entry| entry.capabilities)
}

pub fn pack_view(data_dir: &Path) -> Value {
    let registry = match load_registry(data_dir) {
        Ok(registry) => registry,
        Err(error) => return json!({ "ok": false, "error": error }),
    };
    let mut rows = Vec::new();
    for id in ENGINE_IDS {
        let slot = registry.engines.get(id).cloned().unwrap_or_default();
        let mut versions = slot.versions.clone();
        let root = engine_dir(data_dir, id);
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() { continue; }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue; };
                if !valid_version(name) || binary_in(&path).is_none() || versions.contains_key(name) { continue; }
                versions.insert(name.to_string(), PackVersion {
                    relative_path: format!("engines/{id}/{name}"),
                    archive_sha256: None,
                    binary_sha256: None,
                    channel: slot.channel.clone(),
                });
            }
        }
        let active = slot.active_version.clone();
        let capabilities = active.as_ref().and_then(|version| {
            if id == "custom-binary" {
                slot.custom.as_ref()
                    .filter(|custom| !protected_custom_path(Path::new(&custom.path)))
                    .and_then(|custom| cached_capabilities_for_path(data_dir, Path::new(&custom.path)))
            } else if id != "external-openai" {
                binary_in(&version_dir(data_dir, id, version)).and_then(|exe| cached_capabilities_for_path(data_dir, &exe))
            } else {
                None
            }
        });
        rows.push(json!({
            "engineId": id,
            "kind": slot.kind,
            "available": true,
            "installed": !versions.is_empty() || slot.custom.is_some() || id == "external-openai",
            "channel": slot.channel,
            "activeVersion": active,
            "prevVersion": slot.prev_version,
            "pinnedVersion": slot.pinned_version,
            "pendingFirstRun": slot.pending_first_run,
            "rollbackReason": slot.rollback_reason.clone(),
            "rollback_reason": slot.rollback_reason,
            "rollback": slot.rollback,
            "versions": versions.into_iter().map(|(name, version)| json!({
                "version": name,
                "channel": version.channel,
                "archiveSha256": version.archive_sha256,
                "binarySha256": version.binary_sha256,
            })).collect::<Vec<_>>(),
            "custom": slot.custom,
            "capabilities": capabilities,
        }));
    }
    json!({ "ok": true, "packs": rows, "storage": data_dir.join("engines").display().to_string() })
}

pub fn profile_view(data_dir: &Path, exe_dir: &Path, model: &str) -> Value {
    let profile = profile_for_model(data_dir, model);
    let path = crate::compat::resolve_weights(exe_dir, data_dir, model);
    let fallback = super::resolve_llama_server(exe_dir, data_dir, path.as_deref().map(Path::new));
    let bound = resolve_model_binary(data_dir, model, fallback);
    let capabilities = bound.as_ref().and_then(|exe| cached_capabilities_for_path(data_dir, exe));
    let model_vision = match &path {
        Some(path) => super::vision_file(path.as_str()).is_some(),
        None => false,
    };
    json!({
        "ok": true,
        "model": model,
        "profile": profile,
        "engineId": profile.get("engine_id").and_then(Value::as_str).unwrap_or("auto"),
        "pinnedVersion": profile.get("pinned_version").and_then(Value::as_str).unwrap_or(""),
        "enginePath": bound.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        "capabilities": capabilities,
        "modelVision": model_vision,
        "visionSupported": capabilities.as_ref().is_some_and(|c| c.mmproj),
        "flashAttnSupported": capabilities.as_ref().is_some_and(|c| c.flash_attn),
        "mtpSupported": capabilities.as_ref().is_some_and(|c| c.mtp),
    })
}

/// Apply the profile's vision and external-draft choices after the ordinary planner has built argv.
/// Every optional flag is still gated by the binary's own help text.
pub fn apply_profile_arg_overrides(
    data_dir: &Path,
    model: &str,
    help: &str,
    args: &mut Vec<String>,
    has_vision: bool,
    mmproj_bytes: u64,
    vram_room_mib: u64,
    footprint_bytes: u64,
) {
    let profile = profile_set(data_dir, model);
    let explicit_mode = profile.get("vision_mode").and_then(Value::as_str);
    let legacy_cpu = profile.get("readPictures").and_then(Value::as_bool) == Some(true)
        || profile.get("no_mmproj_offload").and_then(Value::as_bool) == Some(true);
    let mode = explicit_mode.unwrap_or(if legacy_cpu { "cpu" } else { "auto" });
    args.retain(|arg| arg != "--no-mmproj-offload");
    let mut vision_notes = Vec::new();
    super::plan::mmproj::no_mmproj_offload_for_mode(
        args,
        &mut vision_notes,
        help,
        has_vision,
        mmproj_bytes,
        vram_room_mib,
        footprint_bytes,
        mode,
    );
    let mtp = profile.get("mtp").and_then(Value::as_str).unwrap_or("off");
    let draft = profile.get("mtp_draft").and_then(Value::as_str).unwrap_or("");
    if mtp == "off" {
        remove_option_value(args, "--model-draft");
        remove_option_value(args, "--spec-draft-model");
        remove_draft_mtp_spec(args);
    } else if !draft.is_empty() && !args.iter().any(|arg| arg == "--spec-type") {
        for flag in ["--model-draft", "--spec-draft-model"] {
            if moe_plan::help_supports(help.to_string(), flag.to_string()) {
                args.push(flag.to_string());
                args.push(draft.to_string());
                break;
            }
        }
    }
}

fn remove_option_value(args: &mut Vec<String>, flag: &str) {
    let mut at = 0;
    while at < args.len() {
        if args[at] == flag {
            args.remove(at);
            if at < args.len() { args.remove(at); }
        } else {
            at += 1;
        }
    }
}

fn remove_draft_mtp_spec(args: &mut Vec<String>) {
    let mut at = 0;
    while at < args.len() {
        let draft_mtp = args[at] == "--spec-type"
            && args.get(at + 1).is_some_and(|value| value.contains("draft-mtp"));
        if draft_mtp {
            args.remove(at);
            if at < args.len() { args.remove(at); }
        } else {
            at += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("unstrata-packs-{label}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&path).expect("temp dir");
        path
    }

    fn fake_version(data_dir: &Path, id: &str, version: &str, channel: &str) -> PathBuf {
        let staging = data_dir.join("engines").join(".staging").join(format!("{id}-{version}"));
        std::fs::create_dir_all(&staging).expect("staging");
        std::fs::write(staging.join(binary_name()), b"fake engine").expect("binary");
        promote_staged_version(data_dir, id, version, &staging, &"a".repeat(64), &"b".repeat(64), channel).expect("promote");
        version_dir(data_dir, id, version)
    }

    #[test]
    fn registry_persists_versions_and_active_selection() {
        let dir = temp_dir("registry");
        fake_version(&dir, "llama-cpp-cuda", "v1", "stable");
        fake_version(&dir, "llama-cpp-cuda", "v2", "stable");
        let registry = load_registry(&dir).expect("registry");
        let slot = &registry.engines["llama-cpp-cuda"];
        assert_eq!(slot.active_version.as_deref(), Some("v2"));
        assert_eq!(slot.prev_version.as_deref(), Some("v1"));
        assert!(slot.pending_first_run);
        assert!(registry_path(&dir).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_opt_in_does_not_relax_managed_digest_gate() {
        let dir = temp_dir("custom");
        let binary = dir.join("ik_llama-server.exe");
        std::fs::write(&binary, b"custom").expect("custom binary");
        let result = register_custom_binary_impl(&dir, binary.to_str().unwrap(), false).expect("opt in");
        assert_eq!(result["provenance"], "user-opt-in");
        assert!(require_digest(None, "managed.zip").is_err());
        assert!(protected_custom_path(Path::new("C:\\Downloads\\engine.exe")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capability_parser_and_disk_cache_never_probe_on_read() {
        let dir = temp_dir("caps");
        let help = "-fa, --flash-attn [on|off|auto]\n--mmproj FILE\n--no-mmproj-offload\n--model-draft FILE\n--moe-cache-fit\n-ngl N\n";
        let caps = CapabilitySet::from_help(help);
        assert!(caps.flash_attn && caps.mmproj && caps.supports_no_mmproj_offload && caps.mtp && caps.draft && caps.supports_moe_cache_fit && caps.device_offload);
        assert!(!CapabilitySet::from_help("usage only").flash_attn);
        let exe = dir.join("engine.exe");
        std::fs::write(&exe, b"abc").expect("exe");
        let canonical = exe.canonicalize().expect("canonical");
        let sha = sha256_file(&exe).expect("sha");
        store_probe(&dir, &canonical, &sha, 3, help.to_string(), String::new()).expect("cache");
        assert!(cached_capabilities_for_path(&dir, &exe).is_some());
        let cold = dir.join("cold.exe");
        std::fs::write(&cold, b"cold").expect("cold");
        assert!(cached_capabilities_for_path(&dir, &cold).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pass5a_pre_schema_cache_without_raw_probe_is_a_miss() {
        let dir = temp_dir("old-cache");
        let exe = dir.join("engine.exe");
        std::fs::write(&exe, b"abc").expect("exe");
        let canonical = exe.canonicalize().expect("canonical");
        let sha = sha256_file(&exe).expect("sha");
        let key = cache_key(&canonical, &sha);
        let mut entries = BTreeMap::new();
        entries.insert(key, json!({
            "canonical_path": canonical.display().to_string(),
            "sha256": sha,
            "size": 3,
            "capabilities": CapabilitySet::default(),
            "help": "",
            "version": ""
        }));
        std::fs::create_dir_all(dir.join("engines")).expect("engines folder");
        std::fs::write(capability_path(&dir), json!({ "entries": entries }).to_string()).expect("old cache");
        invalidate_binary_identity_cache();
        assert!(cached_capabilities_for_path(&dir, &exe).is_none(), "stale row must not become a launch contract");
        assert!(cached_help_for_path(&dir, &exe).is_empty());
        let cache = load_capability_cache(&dir);
        assert_eq!(cache.schema_version, CAPABILITY_CACHE_SCHEMA_VERSION);
        assert!(cache.entries.is_empty(), "old schema is invalidated as a cache miss");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pass5a_schema_one_reparses_new_flags_from_raw_help() {
        let dir = temp_dir("pass5a-reparse");
        let exe = dir.join("engine.exe");
        std::fs::write(&exe, b"abc").expect("exe");
        let canonical = exe.canonicalize().expect("canonical");
        let sha = sha256_file(&exe).expect("sha");
        let key = cache_key(&canonical, &sha);
        let help = "-m FILE\n--host HOST\n--port PORT\n--cache-ram N\n--slot-save-path PATH\n-ngl N\n";
        let mut entries = BTreeMap::new();
        entries.insert(key, json!({
            "canonical_path": canonical.display().to_string(),
            "sha256": sha,
            "size": 3,
            "capabilities": CapabilitySet::default(),
            "help": help,
            "version": "llama-server: version b13494"
        }));
        std::fs::create_dir_all(dir.join("engines")).expect("engines folder");
        std::fs::write(
            capability_path(&dir),
            json!({ "schema_version": CAPABILITY_CACHE_SCHEMA_VERSION, "entries": entries }).to_string(),
        ).expect("Pass 5A cache fixture");
        invalidate_binary_identity_cache();
        let capabilities = cached_capabilities_for_path(&dir, &exe).expect("reparsed capabilities");
        for flag in ["--cache-ram", "--slot-save-path", "-ngl", "-m", "--host", "--port"] {
            assert!(capabilities.flags.iter().any(|held| held == flag), "missing {flag} after re-parse");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bench_paths_require_registered_binary_and_approved_gguf_root() {
        let dir = temp_dir("bench-paths");
        let version = fake_version(&dir, "llama-cpp-cuda", "v1", "stable");
        let registered = version.join(binary_name());
        validate_bench_binary(&dir, None, &registered).expect("registered binary");
        let arbitrary = dir.join("arbitrary.exe");
        std::fs::write(&arbitrary, b"not an engine").expect("arbitrary file");
        assert!(validate_bench_binary(&dir, None, &arbitrary).is_err());
        let models = dir.join("models");
        std::fs::create_dir_all(&models).expect("models root");
        let model = models.join("model.gguf");
        std::fs::write(&model, b"gguf fixture").expect("model fixture");
        validate_bench_model(None, &dir, &model).expect("approved model root");
        let outside = dir.join("outside.gguf");
        std::fs::write(&outside, b"gguf fixture").expect("outside fixture");
        assert!(validate_bench_model(None, &dir, &outside).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pass5a_capability_fixtures_cover_legacy_mid_modern_and_unknown_builds() {
        let legacy = CapabilitySet::from_help_and_version(
            "usage: llama-server\n--mmap\n--mlock\n--no-mmap\n--checkpoint-every-n-tokens N\n",
            "llama-server: version b10100",
        );
        assert!(!legacy.supports_fit && !legacy.supports_load_mode);
        assert_eq!(legacy.checkpoint_min_step_flag.as_deref(), Some("--checkpoint-every-n-tokens"));
        assert!(!legacy.supports_utf8_win_args() && legacy.needs_non_ascii_path_warning());
        assert!(!legacy.supports_draft_slot_kv());

        let mid = CapabilitySet::from_help_and_version(
            "usage: llama-server\n-lm MODE\n--checkpoint-every-n-tokens N\n",
            "llama-server: version b10120",
        );
        assert!(mid.supports_load_mode);
        assert!(mid.load_mode_mlock_is_mmap_quirk());
        assert!(!mid.supports_utf8_win_args() && !mid.supports_draft_slot_kv());

        let modern_help = "usage: llama-server\n-fit, --fit [on|off]\n--ctx-checkpoints N\n-cms, --checkpoint-min-step N\n--no-cache-idle-slots\n--cache-idle-slots\n--cache-disk\n-lm, --load-mode MODE\n--no-mmproj-offload\n--moe-cache-fit\n--reasoning-format FORMAT\n";
        let modern = CapabilitySet::from_help_and_version(modern_help, "llama-server: version b13494+");
        assert!(modern.supports_fit && modern.supports_ctx_checkpoints);
        assert_eq!(modern.checkpoint_min_step_flag.as_deref(), Some("--checkpoint-min-step"));
        assert!(modern.supports_no_cache_idle_slots && modern.supports_cache_disk && modern.supports_load_mode);
        assert!(modern.supports_no_mmproj_offload && modern.supports_moe_cache_fit && modern.supports_reasoning_format);
        assert!(modern.supports_draft_slot_kv() && modern.supports_utf8_win_args());
        assert!(!modern.load_mode_mlock_is_mmap_quirk());

        let unknown = CapabilitySet::from_help_and_version(modern_help, "version unknown");
        assert_eq!(unknown.build_number, None);
        assert!(!unknown.supports_utf8_win_args() && unknown.needs_non_ascii_path_warning());
        assert!(!unknown.supports_draft_slot_kv() && !unknown.load_mode_mlock_is_mmap_quirk());

        let paren = CapabilitySet::from_help_and_version(
            modern_help,
            "version: 1.2.0-dev (build 13727, commit cda1baf93)\r\nbuilt with Clang 22.1.8 for Windows x86_64\r\n",
        );
        assert_eq!(paren.build_number, Some(13727));
        assert!(paren.supports_draft_slot_kv() && paren.supports_utf8_win_args());
        assert!(!paren.needs_non_ascii_path_warning());

        let commit_only = CapabilitySet::from_help_and_version(modern_help, "version: 1.2.0 (commit b99999)");
        assert_eq!(commit_only.build_number, None);

        let old_json = r#"{"flash_attn":true,"mmproj":true,"no_mmproj_offload":true,"mtp":false,"draft":false,"moe_cache_fit":true,"device_offload":true,"reasoning":false,"flags":[]}"#;
        let old: CapabilitySet = serde_json::from_str(old_json).expect("old cached capability JSON remains readable");
        assert!(old.flash_attn && old.supports_no_mmproj_offload && old.supports_moe_cache_fit);
        assert!(!old.supports_fit && old.build_number.is_none());
        let encoded = serde_json::to_value(&old).expect("capability JSON encoding");
        assert_eq!(encoded["no_mmproj_offload"], true, "the existing UI capability key remains serialized");
        assert_eq!(encoded["moe_cache_fit"], true);
    }

    #[test]
    fn pass7b_negative_idle_slot_flag_requires_exact_capability() {
        let positive_only = CapabilitySet::from_help("--cache-idle-slots\n");
        assert!(!positive_only.supports_no_cache_idle_slots);
        let negative = CapabilitySet::from_help("--no-cache-idle-slots\n");
        assert!(negative.supports_no_cache_idle_slots);
    }

    #[test]
    fn failed_first_run_rolls_back_and_pins_the_good_version() {
        let dir = temp_dir("rollback");
        let old = fake_version(&dir, "llama-cpp-cuda", "v1", "stable");
        let new = fake_version(&dir, "llama-cpp-cuda", "v2", "stable");
        let result = first_run_failed(&dir, &new.join(binary_name()), true, "early exit\nOOM").expect("rollback");
        assert_eq!(result["rolledBack"], true);
        let registry = load_registry(&dir).expect("registry");
        let slot = &registry.engines["llama-cpp-cuda"];
        assert_eq!(slot.active_version.as_deref(), Some("v1"));
        assert_eq!(slot.channel, "pinned");
        assert!(!slot.pending_first_run);
        assert!(slot.rollback.as_ref().expect("reason").reason.contains("OOM"));
        assert!(slot.rollback_reason.as_deref().is_some_and(|reason| reason.contains("OOM")));
        first_run_succeeded(&dir, &old.join(binary_name()), true).expect("good first run");
        assert!(!load_registry(&dir).expect("registry").engines["llama-cpp-cuda"].pending_first_run);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn first_install_failure_disarms_retry_without_inventing_a_rollback() {
        let dir = temp_dir("rollback-no-previous");
        let only = fake_version(&dir, "llama-cpp-cuda", "v1", "stable");
        let result = first_run_failed(&dir, &only.join(binary_name()), true, "OOM").expect("failure record");
        assert_eq!(result["rolledBack"], false);
        let slot = &load_registry(&dir).expect("registry").engines["llama-cpp-cuda"];
        assert_eq!(slot.active_version.as_deref(), Some("v1"));
        assert!(!slot.pending_first_run);
        assert!(slot.rollback_reason.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_profiles_do_not_leak_sampling_or_reasoning() {
        let dir = temp_dir("profiles");
        save_model_profile(&dir, "a.gguf", &json!({ "temperature": 0.2, "reasoning": "low", "ctx_size": 8192 })).expect("a");
        save_model_profile(&dir, "b.gguf", &json!({ "temperature": 1.1, "reasoning": "high", "ctx_size": 16384 })).expect("b");
        let a = profile_for_model(&dir, "a.gguf");
        let b = profile_for_model(&dir, "b.gguf");
        assert_eq!(a["temperature"], 0.2);
        assert_eq!(b["temperature"], 1.1);
        assert_eq!(a["reasoning"], "low");
        assert_eq!(b["reasoning"], "high");
        let cfg_a = apply_profile_to_config(&dir, "a.gguf", json!({ "args": [] }));
        let cfg_b = apply_profile_to_config(&dir, "b.gguf", json!({ "args": [] }));
        assert_eq!(cfg_a["ctx_size"], 8192);
        assert_eq!(cfg_b["ctx_size"], 16384);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_model_file_names_never_share_a_profile() {
        let dir = temp_dir("duplicate-names");
        save_model_profile(&dir, "C:\\one\\same.gguf", &json!({ "temperature": 0.2 })).expect("first");
        save_model_profile(&dir, "C:\\two\\same.gguf", &json!({ "temperature": 1.1 })).expect("second");
        assert_eq!(crate::engine::model_settings_for(&dir, "C:\\one\\same.gguf").expect("first full key")["temperature"], 0.2);
        assert_eq!(crate::engine::model_settings_for(&dir, "C:\\two\\same.gguf").expect("second full key")["temperature"], 1.1);
        assert!(crate::engine::model_settings_for(&dir, "same.gguf").is_none(), "an ambiguous bare name is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vision_auto_cpu_gpu_args_are_capability_gated() {
        let dir = temp_dir("vision");
        save_model_profile(&dir, "vision.gguf", &json!({ "vision_mode": "cpu" })).expect("cpu");
        let help = "--mmproj FILE\n--no-mmproj-offload\n";
        let mut args = vec![String::from("--mmproj"), String::from("projector.gguf")];
        apply_profile_arg_overrides(&dir, "vision.gguf", help, &mut args, true, 100, 10, 1000);
        assert!(args.iter().any(|arg| arg == "--no-mmproj-offload"));
        save_model_profile(&dir, "vision.gguf", &json!({ "vision_mode": "gpu" })).expect("gpu");
        apply_profile_arg_overrides(&dir, "vision.gguf", help, &mut args, true, 100, 10, 1000);
        assert!(!args.iter().any(|arg| arg == "--no-mmproj-offload"));
        save_model_profile(&dir, "vision.gguf", &json!({ "vision_mode": "auto" })).expect("auto");
        apply_profile_arg_overrides(&dir, "vision.gguf", help, &mut args, true, 100, 10, 1000);
        assert!(args.iter().any(|arg| arg == "--no-mmproj-offload"));
        apply_profile_arg_overrides(&dir, "vision.gguf", "--mmproj FILE", &mut args, true, 100, 10, 1000);
        assert!(!args.iter().any(|arg| arg == "--no-mmproj-offload"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_view_uses_disk_cache_without_a_cold_probe() {
        let dir = temp_dir("get-no-spawn");
        let version = fake_version(&dir, "llama-cpp-cuda", "v1", "stable");
        let exe = version.join(binary_name());
        let canonical = exe.canonicalize().expect("canonical");
        let sha = sha256_file(&exe).expect("sha");
        let help = "--mmproj FILE\n--no-mmproj-offload\n";
        store_probe(&dir, &canonical, &sha, 11, help.to_string(), String::new()).expect("cache");
        let _ = pack_view(&dir);
        // The fake bytes cannot execute. A hidden probe would replace this good cache entry with an
        // empty page; the read-only view must leave the original evidence untouched.
        assert_eq!(cached_help_for_path(&dir, &exe), help);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn profile_defaults_and_requests_stay_isolated() {
        let dir = temp_dir("profile-defaults");
        save_model_profile(&dir, "a.gguf", &json!({
            "temperature": 0.2, "reasoning": "low", "ctx_size": 8192, "max_tokens": 123,
            "computerUseMode": "full_performance", "readPictures": true, "calcKv": "q4_0",
            "kv_resident": 4096, "flash_attn": "on", "mtp": "on", "mtp_draft": "draft.gguf"
        })).expect("a");
        save_model_profile(&dir, "b.gguf", &json!({ "temperature": 1.1, "reasoning": "high", "ctx_size": 16384, "vision_mode": "gpu", "mtp": "off" })).expect("b");
        let cfg_a = apply_profile_to_config(&dir, "a.gguf", json!({ "args": [] }));
        assert_eq!(cfg_a["ctx_size"], 8192);
        assert_eq!(cfg_a["computer_use"], "full_performance");
        assert_eq!(cfg_a["read_pictures"], true);
        assert_eq!(cfg_a["vision_mode"], "cpu");
        assert_eq!(cfg_a["cache_type_k"], "q4_0");
        assert_eq!(cfg_a["kv_resident"], 4096);
        assert_eq!(cfg_a["flash_attn"], "on");
        assert_eq!(cfg_a["spec_mode"], "mtp");
        let mut request_a = json!({ "model": "a.gguf", "messages": [] });
        apply_profile_to_request(&dir, "a.gguf", &mut request_a);
        assert_eq!(request_a["sampling"]["temperature"], 0.2);
        assert_eq!(request_a["reasoning_effort"], "low");
        assert_eq!(request_a["max_tokens"], 123);
        let mut request_b = json!({ "model": "b.gguf", "messages": [] });
        apply_profile_to_request(&dir, "b.gguf", &mut request_b);
        assert_eq!(request_b["sampling"]["temperature"], 1.1);
        assert_eq!(request_b["reasoning_effort"], "high");
        assert!(request_b.get("computerUseMode").is_none());
        assert!(save_model_profile(&dir, "bad.gguf", &json!({ "computerUseMode": "turbo" })).is_err());
        assert!(save_model_profile(&dir, "bad.gguf", &json!({ "readPictures": "yes" })).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_vision_and_mtp_overrides_reach_argv() {
        let dir = temp_dir("legacy-argv");
        save_model_profile(&dir, "vision.gguf", &json!({ "readPictures": true, "mtp": "on", "mtp_draft": "draft.gguf" })).expect("vision");
        let help = "--mmproj FILE\n--no-mmproj-offload\n--model-draft FILE\n--spec-type TYPE\n";
        let mut args = vec![String::from("--mmproj"), String::from("projector.gguf")];
        apply_profile_arg_overrides(&dir, "vision.gguf", help, &mut args, true, 100, 10, 1000);
        assert!(args.iter().any(|arg| arg == "--no-mmproj-offload"));
        assert!(args.windows(2).any(|pair| pair[0] == "--model-draft" && pair[1] == "draft.gguf"));
        save_model_profile(&dir, "vision.gguf", &json!({ "vision_mode": "gpu", "mtp": "off" })).expect("gpu");
        let mut args = vec![
            String::from("--model-draft"), String::from("draft.gguf"),
            String::from("--spec-type"), String::from("draft-mtp"),
            String::from("--no-mmproj-offload"),
        ];
        apply_profile_arg_overrides(&dir, "vision.gguf", help, &mut args, true, 100, 10, 1000);
        assert!(!args.iter().any(|arg| arg == "--model-draft" || arg == "--spec-type" || arg == "--no-mmproj-offload"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_plan_carries_p19_p21_flash_kv_and_mtp_overrides() {
        let help = concat!(
            "-m FILE\n--host HOST\n--port PORT\n-np N\n-t N\n-c N\n",
            "--kv-resident N\n-ctk TYPE\n-ctv TYPE\n--flash-attn [on|off|auto]\n",
            "--computer-use MODE\n--spec-type TYPE\n"
        );
        let mut overrides = crate::engine::LaunchOverrides::default();
        overrides.computer_use = Some(String::from("full_performance"));
        overrides.kv_resident = Some(4096);
        overrides.cache_type_k = Some(String::from("q4_0"));
        overrides.cache_type_v = Some(String::from("q4_0"));
        overrides.flash_attn = Some(String::from("on"));
        overrides.spec_mode = Some(String::from("mtp"));
        let scan = crate::engine::ModelScan { has_mtp: true, ..Default::default() };
        let plan = crate::engine::llama_server_argv_with_overrides(
            &overrides, Path::new("model.gguf"), 27000, help, Some(&scan), 1024, 8192,
            4, Some("q4_0"), None, 0, 0, 32.0, 0.0, 100,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("-c 8192"), "{joined}");
        assert!(joined.contains("--kv-resident 4096"), "{joined}");
        assert!(joined.contains("--computer-use full_performance"), "{joined}");
        assert!(joined.contains("-ctk q4_0"), "{joined}");
        assert!(joined.contains("--flash-attn on"), "{joined}");
        assert!(joined.contains("--spec-type draft-mtp"), "{joined}");
    }

    struct RegistrySaveFailure;
    impl RegistrySaveFailure {
        fn new() -> Self {
            FAIL_REGISTRY_SAVE.with(|flag| flag.set(true));
            Self
        }
    }
    impl Drop for RegistrySaveFailure {
        fn drop(&mut self) {
            FAIL_REGISTRY_SAVE.with(|flag| flag.set(false));
        }
    }

    #[test]
    fn w1_2_registry_load_and_atomic_save_are_fail_closed() {
        let dir = temp_dir("w1-registry-load");
        assert!(load_registry(&dir).expect("missing registry").engines.is_empty());
        std::fs::create_dir_all(dir.join("engines")).expect("engines folder");
        let path = registry_path(&dir);
        let malformed = b"{not-json\n";
        std::fs::write(&path, malformed).expect("malformed fixture");
        assert!(load_registry(&dir).is_err());
        assert_eq!(std::fs::read(&path).expect("corrupt bytes remain"), malformed);

        let atomic_dir = temp_dir("w1-atomic-save");
        save_registry(&atomic_dir, &PackRegistry::default()).expect("atomic save");
        let bytes = std::fs::read(registry_path(&atomic_dir)).expect("saved registry");
        let _: PackRegistry = serde_json::from_slice(&bytes).expect("valid registry JSON");
        let leftovers = std::fs::read_dir(atomic_dir.join("engines"))
            .expect("registry folder")
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp."))
            .count();
        assert_eq!(leftovers, 0, "atomic save leaves no temp files");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&atomic_dir);
    }

    fn assert_rollback_rejected(previous: &str, remove_previous: bool) {
        let dir = temp_dir("w1-rollback-validation");
        let old = fake_version(&dir, "llama-cpp-cuda", "v1", "stable");
        let new = fake_version(&dir, "llama-cpp-cuda", "v2", "stable");
        {
            let mut registry = load_registry(&dir).expect("registry");
            let slot = registry.engines.get_mut("llama-cpp-cuda").expect("slot");
            slot.prev_version = Some(previous.to_string());
            save_registry(&dir, &registry).expect("seed rollback record");
        }
        if remove_previous {
            std::fs::remove_dir_all(&old).expect("remove previous folder");
        }
        let result = first_run_failed(&dir, &new.join(binary_name()), true, "crash");
        assert!(result.is_err(), "invalid previous version {previous:?} was accepted");
        let registry = load_registry(&dir).expect("registry after refusal");
        assert_eq!(registry.engines["llama-cpp-cuda"].active_version.as_deref(), Some("v2"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w1_2_rollback_rejects_invalid_previous_versions() {
        assert_rollback_rejected("v2", false);
        assert_rollback_rejected("../v1", false);
        assert_rollback_rejected("v9", false);
        assert_rollback_rejected("v1", true);
    }

    #[test]
    fn w1_2_remove_save_failure_preserves_directory() {
        let dir = temp_dir("w1-remove-save-failure");
        fake_version(&dir, "llama-cpp-cuda", "v1", "stable");
        fake_version(&dir, "llama-cpp-cuda", "v2", "stable");
        let target = version_dir(&dir, "llama-cpp-cuda", "v1");
        let _failure = RegistrySaveFailure::new();
        let result = remove_pack(&dir, "llama-cpp-cuda", "v1");
        assert!(result.is_err());
        assert!(target.exists(), "save failure must not delete the pack directory");
        let registry = load_registry(&dir).expect("registry after refusal");
        let slot = &registry.engines["llama-cpp-cuda"];
        assert_eq!(slot.active_version.as_deref(), Some("v2"));
        assert!(slot.versions.contains_key("v1"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w1_2_promote_save_failure_restores_staging() {
        let dir = temp_dir("w1-promote-save-failure");
        fake_version(&dir, "llama-cpp-cuda", "v1", "stable");
        let staging = dir.join("engines").join(".staging").join("w1-v2");
        std::fs::create_dir_all(&staging).expect("staging folder");
        std::fs::write(staging.join(binary_name()), b"fake engine").expect("staged binary");
        let final_dir = version_dir(&dir, "llama-cpp-cuda", "v2");
        let _failure = RegistrySaveFailure::new();
        let result = promote_staged_version(
            &dir,
            "llama-cpp-cuda",
            "v2",
            &staging,
            &"a".repeat(64),
            &"b".repeat(64),
            "stable",
        );
        assert!(result.is_err());
        assert!(!final_dir.exists(), "failed promotion must not leave a dangling active folder");
        assert!(staging.exists(), "failed promotion must restore the staging folder");
        let registry = load_registry(&dir).expect("registry after refusal");
        let slot = &registry.engines["llama-cpp-cuda"];
        assert_eq!(slot.active_version.as_deref(), Some("v1"));
        assert!(!slot.versions.contains_key("v2"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ui_window_preferences_do_not_leak_into_engine_config() {
        let dir = temp_dir("ui-isolation");
        std::fs::write(dir.join("ui_prefs.json"), json!({
            "calcContext": 32768, "calcKv": "q8_0", "computerUseMode": "save_work", "readPictures": true, "mtpMode": "on"
        }).to_string()).expect("ui prefs");
        let cfg = apply_profile_to_config(&dir, "global.gguf", json!({ "args": [] }));
        assert!(cfg.get("ctx_size").is_none(), "legacy ui_prefs.calcContext must not leak");
        assert!(cfg.get("cache_type_k").is_none(), "legacy ui_prefs.calcKv must not leak");
        assert!(cfg.get("computer_use").is_none(), "legacy ui_prefs.computerUseMode must not leak");
        assert!(cfg.get("spec_mode").is_none(), "legacy ui_prefs.mtpMode must not leak");
        save_model_profile(&dir, "global.gguf", &json!({ "ctx_size": 4096, "vision_mode": "gpu", "computerUseMode": "full_performance" })).expect("override");
        let cfg = apply_profile_to_config(&dir, "global.gguf", json!({ "args": [] }));
        assert_eq!(cfg["ctx_size"], 4096);
        assert_eq!(cfg["vision_mode"], "gpu");
        assert_eq!(cfg["computer_use"], "full_performance");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod pass4_identity_tests {
    use super::*;

    #[test]
    fn identity_and_help_cache_hit_without_rehash_and_invalidate_on_mutation() {
        let dir = std::env::temp_dir().join(format!("unstrata-pass4-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("identity test folder");
        let exe = dir.join("llama-server.exe");
        std::fs::write(&exe, b"first binary").expect("binary fixture");
        invalidate_binary_identity_cache();
        HASH_CALLS.with(|calls| calls.set(0));

        let first = binary_identity_for_launch(&exe).expect("first identity");
        assert_eq!(HASH_CALLS.with(|calls| calls.get()), 1);
        let second = binary_identity_for_launch(&exe).expect("cached identity");
        assert_eq!(second, first);
        assert_eq!(HASH_CALLS.with(|calls| calls.get()), 1, "unchanged metadata must not re-hash");

        store_probe(
            &dir,
            Path::new(&first.canonical_path),
            &first.sha256,
            first.size,
            String::from("usage: --help"),
            String::from("llama version 1"),
        ).expect("probe cache fixture");
        assert_eq!(cached_help_for_path(&dir, &exe), "usage: --help");
        assert_eq!(cached_help_for_path(&dir, &exe), "usage: --help");
        assert_eq!(HASH_CALLS.with(|calls| calls.get()), 1, "help cache hits must not re-hash");

        std::fs::write(&exe, b"a different and longer binary").expect("mutated binary");
        let changed = binary_identity_for_launch(&exe).expect("changed identity");
        assert_ne!(changed.sha256, first.sha256);
        assert_eq!(HASH_CALLS.with(|calls| calls.get()), 2, "mutation must invalidate the metadata triple");

        set_channel(&dir, "llama-cpp-cuda", "nightly").expect("channel mutation");
        let _ = binary_identity_for_launch(&exe).expect("identity after pack hook");
        assert_eq!(HASH_CALLS.with(|calls| calls.get()), 3, "explicit pack hook must invalidate the cache");
        invalidate_binary_identity_cache();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod pass6a_pack_tests {
    use super::*;

    #[test]
    fn slot_benchmark_identity_parity_and_missing_cache_are_silent() {
        let dir = std::env::temp_dir().join(format!("unstrata-pass6a-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("engines")).expect("benchmark test folder");
        assert!(bench_metrics_for_slot(&dir, "binary", "fingerprint", "arch").is_none());
        assert!(disk_restore_compatibility(&dir, "binary", "arch").is_none());

        let mut cache = crate::engine::pack_bench::BenchCache {
            schema_version: crate::engine::pack_bench::BENCH_CACHE_SCHEMA_VERSION,
            ..Default::default()
        };
        let mut record = crate::engine::pack_bench::BenchRecord::default();
        record.key.binary_sha256 = String::from("binary");
        record.key.model_fingerprint = String::from("fingerprint");
        record.model_arch = String::from("arch");
        record.metrics.measured_at_unix = 7;
        cache.records.insert(String::from("record"), record);
        let index_key = crate::engine::pack_bench::disk_restore_index_key("binary", "arch").expect("index key");
        cache.disk_restore.insert(
            index_key,
            crate::engine::pack_bench::DiskRestoreIndexEntry {
                binary_sha256: String::from("binary"),
                model_arch: String::from("arch"),
                reusable: true,
                ..Default::default()
            },
        );
        save_bench_cache(&dir, &cache).expect("benchmark fixture");

        assert!(bench_metrics_for_slot(&dir, "binary", "fingerprint", "arch").is_some());
        assert!(bench_metrics_for_slot(&dir, "binary", "FINGERPRINT", "arch").is_none());
        assert!(bench_metrics_for_slot(&dir, "binary", "fingerprint", "Arch").is_none());
        assert!(disk_restore_compatibility(&dir, "binary", "arch").is_some());
        assert!(disk_restore_compatibility(&dir, "BINARY", "arch").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
