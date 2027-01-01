//! Offline-testable pack benchmark scaffold.
//!
//! The module never starts a benchmark on its own. The admin route and the ignored live harness
//! are the only callers of the production runner. All protocol decisions are pure functions or
//! are driven through the three small traits below, so the offline tests use mocks and never open
//! a socket or spawn a process.

use super::packs::{self, CapabilitySet};
use crate::win::WindowsTdrStatus;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const BENCH_CACHE_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_BENCH_PROMPT_TOKENS: u32 = 1024;
pub const MIN_DISK_PROMPT_TOKENS: u32 = 512;
pub const MAX_SWEEP_RUNS: usize = 32;

fn default_true() -> bool { true }
fn default_series_turns() -> u32 { 3 }
fn default_prompt_tokens() -> u32 { DEFAULT_BENCH_PROMPT_TOKENS }
fn default_estimated_restore_ms() -> u64 { 250 }
fn default_min_net_savings_ms() -> u64 { 50 }

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuIdentity {
    pub adapter_name: String,
    pub total_vram_mib: u64,
}

/// Every input that can change a benchmark result. Dynamic MoE occupancy is deliberately not a
/// field here: a cache lookup must not miss merely because the device cache grew between runs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchKey {
    pub binary_sha256: String,
    pub model_fingerprint: String,
    pub gpu_id: GpuIdentity,
    pub ctx_size: u32,
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub flash_attn: bool,
    pub parallel: u32,
    pub threads: u32,
    pub threads_batch: u32,
    pub load_mode: String,
    pub ctx_checkpoints: u32,
    pub checkpoint_min_step: u32,
    pub spec_mode: String,
    pub mmproj_fingerprint: String,
    pub chat_template_sha256: String,
}

pub fn disk_restore_index_key(binary_sha256: &str, model_arch: &str) -> Result<String, String> {
    serde_json::to_string(&(binary_sha256, model_arch))
        .map_err(|error| format!("disk restore index key could not be encoded: {error}"))
}

impl BenchKey {
    pub fn defaults() -> Self {
        Self {
            ctx_size: 8192,
            batch_size: 2048,
            ubatch_size: 1024,
            cache_type_k: String::from("f16"),
            cache_type_v: String::from("f16"),
            flash_attn: true,
            parallel: 1,
            threads: 1,
            threads_batch: 1,
            load_mode: String::from("mmap"),
            ctx_checkpoints: 8,
            checkpoint_min_step: 256,
            spec_mode: String::from("off"),
            ..Self::default()
        }
    }

    pub fn cache_key(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|error| format!("benchmark key could not be encoded: {error}"))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchMemoryMetrics {
    pub idle_vram_mib: Option<u64>,
    pub post_load_vram_mib: Option<u64>,
    pub peak_vram_mib: Option<u64>,
    pub idle_host_ram_mib: Option<u64>,
    pub peak_host_ram_mib: Option<u64>,
    pub peak_commit_mib: Option<u64>,
    pub wddm_shared_spill_mib: Option<u64>,
    pub spill_detected: bool,
    pub series_turns: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", content = "detail")]
pub enum DiskRestoreVerdict {
    Compatible {
        restored_cache_n: u32,
        prompt_tokens: u32,
        save_ms: u64,
        restore_ms: u64,
        snapshot_bytes: u64,
    },
    IncompatibleZeroReuse {
        expected_prompt_tokens: u32,
        observed_cache_n: u32,
        snapshot_bytes: u64,
    },
    Inconclusive {
        reason: String,
    },
}

impl Default for DiskRestoreVerdict {
    fn default() -> Self {
        Self::Inconclusive { reason: String::from("not measured") }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NonThinkingPrefixCheck {
    pub turns: u32,
    pub empty_think_blocks: u32,
    pub injected_empty_think: bool,
    pub stripped_empty_think: bool,
    pub prefix_reset_detected: bool,
    pub note: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchMetrics {
    pub cold_prefill_tok_s: Option<f64>,
    pub cold_prefill_tokens: u32,
    pub cold_prefill_ms: u64,
    pub decode_tok_s: Option<f64>,
    pub decode_tokens: u32,
    pub memory: BenchMemoryMetrics,
    pub disk_restore: DiskRestoreVerdict,
    pub non_thinking_prefix_check: Option<NonThinkingPrefixCheck>,
    pub tdr_status: WindowsTdrStatus,
    pub tdr_delay_ms: u64,
    pub tdr_level: u32,
    pub measured_at_unix: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchRecord {
    pub key: BenchKey,
    pub model_arch: String,
    pub metrics: BenchMetrics,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DiskRestoreIndexEntry {
    pub binary_sha256: String,
    pub model_arch: String,
    pub reusable: bool,
    pub restored_cache_n: u32,
    pub observed_cache_n: u32,
    pub prompt_tokens: u32,
    pub snapshot_bytes: u64,
    pub measured_at_unix: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchCache {
    pub schema_version: u32,
    pub records: BTreeMap<String, BenchRecord>,
    pub disk_restore: BTreeMap<String, DiskRestoreIndexEntry>,
}

impl Default for BenchCache {
    fn default() -> Self {
        Self { schema_version: 0, records: BTreeMap::new(), disk_restore: BTreeMap::new() }
    }
}

impl BenchCache {
    fn empty() -> Self {
        Self { schema_version: BENCH_CACHE_SCHEMA_VERSION, records: BTreeMap::new(), disk_restore: BTreeMap::new() }
    }
}

#[cfg(test)]
thread_local! {
    static TEST_CACHE_TAG: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
static TEST_CACHE_TAG_NEXT: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
fn test_cache_tag() -> u64 {
    TEST_CACHE_TAG.with(|tag| {
        if tag.get() == 0 {
            let next = TEST_CACHE_TAG_NEXT.fetch_add(1, Ordering::Relaxed);
            tag.set(next);
            next
        } else {
            tag.get()
        }
    })
}

/// Test builds give each test thread its own cache pathname. The production pathname is unchanged;
/// the existing atomic writer adds its own pid/sequence temp suffix beside this isolated target.
fn cache_storage_path(path: &Path) -> PathBuf {
    #[cfg(test)]
    {
        let name = path.file_name().map(|n| n.to_string_lossy()).unwrap_or_else(|| "benchmark.json".into());
        path.with_file_name(format!("{name}.thread-{}", test_cache_tag()))
    }
    #[cfg(not(test))]
    {
        path.to_path_buf()
    }
}

pub fn load_bench_cache(path: &Path) -> BenchCache {
    let path = cache_storage_path(path);
    let value = std::fs::read(&path).ok().and_then(|bytes| {
        let body: &[u8] = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
        serde_json::from_slice(body).ok()
    }).unwrap_or_else(|| json!({}));
    let cache: BenchCache = serde_json::from_value(value).unwrap_or_default();
    if cache.schema_version == BENCH_CACHE_SCHEMA_VERSION {
        cache
    } else {
        BenchCache::empty()
    }
}

pub fn save_bench_cache(path: &Path, cache: &BenchCache) -> Result<(), String> {
    let mut current = cache.clone();
    current.schema_version = BENCH_CACHE_SCHEMA_VERSION;
    let value = serde_json::to_value(current).map_err(|error| format!("benchmark cache could not be encoded: {error}"))?;
    let text = serde_json::to_string_pretty(&value).map_err(|error| format!("benchmark cache could not be encoded: {error}"))?;
    crate::compat::atomic_write_file(&cache_storage_path(path), &text)
}

#[derive(Clone, Debug)]
pub struct BenchSpec {
    pub binary_path: PathBuf,
    pub model_path: PathBuf,
    pub model_arch: String,
    pub capabilities: CapabilitySet,
    pub key: BenchKey,
    /// Runtime occupancy only. It is intentionally absent from `key` and from every cache key.
    pub moe_cache_mib: u64,
    pub series_turns: u32,
    pub non_thinking_probe: bool,
    pub prompt_tokens: u32,
    pub min_net_savings_ms: u64,
    pub estimated_restore_ms: u64,
}

impl BenchSpec {
    pub fn normalized(mut self) -> Self {
        if self.key.ctx_size == 0 { self.key.ctx_size = 8192; }
        if self.key.batch_size == 0 { self.key.batch_size = 2048; }
        if self.key.ubatch_size == 0 { self.key.ubatch_size = 1024; }
        if self.key.parallel == 0 { self.key.parallel = 1; }
        if self.key.threads == 0 { self.key.threads = 1; }
        if self.key.threads_batch == 0 { self.key.threads_batch = self.key.threads; }
        if self.key.cache_type_k.is_empty() { self.key.cache_type_k = String::from("f16"); }
        if self.key.cache_type_v.is_empty() { self.key.cache_type_v = String::from("f16"); }
        if self.key.load_mode.is_empty() { self.key.load_mode = String::from("mmap"); }
        if self.key.checkpoint_min_step == 0 { self.key.checkpoint_min_step = 256; }
        if self.key.spec_mode.is_empty() { self.key.spec_mode = String::from("off"); }
        if self.prompt_tokens == 0 { self.prompt_tokens = DEFAULT_BENCH_PROMPT_TOKENS; }
        if self.key.ctx_checkpoints > 0 && self.prompt_tokens < MIN_DISK_PROMPT_TOKENS {
            self.prompt_tokens = MIN_DISK_PROMPT_TOKENS;
        }
        self
    }

    pub fn benchmark_key(&self) -> BenchKey {
        // Read the dynamic occupancy explicitly to document that it is not a key input.
        let _dynamic_moe_cache_mib = self.moe_cache_mib;
        self.key.clone()
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct BenchRunRequest {
    #[serde(default)]
    pub binary: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub model_arch: String,
    #[serde(default)]
    pub capabilities: CapabilitySet,
    #[serde(default)]
    pub key: Option<BenchKey>,
    #[serde(default)]
    pub moe_cache_mib: u64,
    #[serde(default = "default_series_turns")]
    pub series_turns: u32,
    #[serde(default = "default_true")]
    pub non_thinking_probe: bool,
    #[serde(default = "default_prompt_tokens")]
    pub prompt_tokens: u32,
    #[serde(default = "default_estimated_restore_ms")]
    pub estimated_restore_ms: u64,
    #[serde(default = "default_min_net_savings_ms")]
    pub min_net_savings_ms: u64,
    #[serde(default)]
    pub sweep: bool,
    #[serde(default)]
    pub ctx_size: Option<u32>,
    #[serde(default)]
    pub threads: Option<u32>,
    #[serde(default)]
    pub load_mode: Option<String>,
    #[serde(default)]
    pub ctx_checkpoints: Option<u32>,
}

impl Default for BenchRunRequest {
    fn default() -> Self {
        Self {
            binary: String::new(), model: String::new(), model_arch: String::new(),
            capabilities: CapabilitySet::default(), key: None, moe_cache_mib: 0,
            series_turns: 3, non_thinking_probe: true,
            prompt_tokens: DEFAULT_BENCH_PROMPT_TOKENS, estimated_restore_ms: 250,
            min_net_savings_ms: 50, sweep: false, ctx_size: None, threads: None,
            load_mode: None, ctx_checkpoints: None,
        }
    }
}

const MAX_BENCH_SERIES_TURNS: u32 = 64;
const MAX_BENCH_PROMPT_TOKENS: u32 = 65_536;
const MAX_BENCH_CTX_SIZE: u32 = super::MAX_CONTEXT_CEILING as u32;
const MAX_BENCH_THREADS: u32 = 256;
const MAX_BENCH_BATCH_SIZE: u32 = 4_096;
const MAX_BENCH_CTX_CHECKPOINTS: u32 = 32;
const MAX_BENCH_CHECKPOINT_MIN_STEP: u32 = MAX_BENCH_CTX_SIZE;
const MAX_BENCH_MOE_CACHE_MIB: u64 = 65_536;
const MAX_BENCH_DURATION_MS: u64 = 3_600_000;
const MAX_BENCH_TEXT_BYTES: usize = 256;
const MAX_BENCH_MODEL_ARCH_BYTES: usize = 128;
const BENCH_LOAD_MODES: &[&str] = &["none", "mmap", "mlock", "dio"];
const BENCH_SPEC_MODES: &[&str] = &["off", "none", "mtp", "ngram-mod", "mtp+ngram-mod"];
const BENCH_KV_TYPES: &[&str] = &[
    "f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1",
    "fp16", "int8", "k8v4",
];

fn check_bench_upper(name: &str, value: u64, ceiling: u64) -> Result<(), String> {
    if value > ceiling {
        return Err(format!("{name} must be <= {ceiling}; got {value}"));
    }
    Ok(())
}

fn validate_bench_text(name: &str, value: &str) -> Result<(), String> {
    let unsafe_char = value.chars().any(|ch| {
        ch.is_control() || matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
    });
    if value.len() > MAX_BENCH_TEXT_BYTES || unsafe_char {
        return Err(format!("{name} is too long or contains unsafe characters"));
    }
    Ok(())
}

fn sanitize_bench_model_arch(value: &str) -> Result<String, String> {
    let arch = value.trim();
    if arch.is_empty() {
        return Ok(String::new());
    }
    if arch.len() > MAX_BENCH_MODEL_ARCH_BYTES
        || !arch.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.')
        })
    {
        return Err(String::from("model_arch must be a bounded ASCII architecture name"));
    }
    Ok(arch.to_string())
}

fn validate_bench_mode(name: &str, value: &str, allowed: &[&str]) -> Result<String, String> {
    let mode = value.trim().to_ascii_lowercase();
    if mode.is_empty() || allowed.contains(&mode.as_str()) {
        Ok(mode)
    } else {
        Err(format!("{name} {mode} is not in the benchmark whitelist"))
    }
}

fn validate_bench_key(key: &BenchKey) -> Result<(), String> {
    check_bench_upper("key.ctx_size", u64::from(key.ctx_size), u64::from(MAX_BENCH_CTX_SIZE))?;
    check_bench_upper("key.batch_size", u64::from(key.batch_size), u64::from(MAX_BENCH_BATCH_SIZE))?;
    check_bench_upper("key.ubatch_size", u64::from(key.ubatch_size), u64::from(MAX_BENCH_BATCH_SIZE))?;
    check_bench_upper("key.parallel", u64::from(key.parallel), u64::from(MAX_BENCH_THREADS))?;
    check_bench_upper("key.threads", u64::from(key.threads), u64::from(MAX_BENCH_THREADS))?;
    check_bench_upper("key.threads_batch", u64::from(key.threads_batch), u64::from(MAX_BENCH_THREADS))?;
    check_bench_upper("key.ctx_checkpoints", u64::from(key.ctx_checkpoints), u64::from(MAX_BENCH_CTX_CHECKPOINTS))?;
    check_bench_upper("key.checkpoint_min_step", u64::from(key.checkpoint_min_step), u64::from(MAX_BENCH_CHECKPOINT_MIN_STEP))?;
    for (name, value) in [
        ("key.binary_sha256", key.binary_sha256.as_str()),
        ("key.model_fingerprint", key.model_fingerprint.as_str()),
        ("key.gpu_id.adapter_name", key.gpu_id.adapter_name.as_str()),
        ("key.mmproj_fingerprint", key.mmproj_fingerprint.as_str()),
        ("key.chat_template_sha256", key.chat_template_sha256.as_str()),
    ] {
        validate_bench_text(name, value)?;
    }
    validate_bench_mode("key.load_mode", &key.load_mode, BENCH_LOAD_MODES)?;
    validate_bench_mode("key.spec_mode", &key.spec_mode, BENCH_SPEC_MODES)?;
    validate_bench_mode("key.cache_type_k", &key.cache_type_k, BENCH_KV_TYPES)?;
    validate_bench_mode("key.cache_type_v", &key.cache_type_v, BENCH_KV_TYPES)?;
    Ok(())
}

fn validate_bench_run_request(request: &BenchRunRequest) -> Result<(), String> {
    check_bench_upper("series_turns", u64::from(request.series_turns), u64::from(MAX_BENCH_SERIES_TURNS))?;
    check_bench_upper("prompt_tokens", u64::from(request.prompt_tokens), u64::from(MAX_BENCH_PROMPT_TOKENS))?;
    check_bench_upper("moe_cache_mib", request.moe_cache_mib, MAX_BENCH_MOE_CACHE_MIB)?;
    check_bench_upper("estimated_restore_ms", request.estimated_restore_ms, MAX_BENCH_DURATION_MS)?;
    check_bench_upper("min_net_savings_ms", request.min_net_savings_ms, MAX_BENCH_DURATION_MS)?;
    if let Some(value) = request.ctx_size {
        check_bench_upper("ctx_size", u64::from(value), u64::from(MAX_BENCH_CTX_SIZE))?;
    }
    if let Some(value) = request.threads {
        check_bench_upper("threads", u64::from(value), u64::from(MAX_BENCH_THREADS))?;
    }
    if let Some(value) = request.ctx_checkpoints {
        check_bench_upper("ctx_checkpoints", u64::from(value), u64::from(MAX_BENCH_CTX_CHECKPOINTS))?;
    }
    if let Some(key) = &request.key {
        validate_bench_key(key)?;
    }
    if let Some(mode) = &request.load_mode {
        validate_bench_mode("load_mode", mode, BENCH_LOAD_MODES)?;
    }
    Ok(())
}

fn validate_bench_spec_for_run(spec: &BenchSpec) -> Result<(), String> {
    validate_bench_key(&spec.key)?;
    check_bench_upper("series_turns", u64::from(spec.series_turns), u64::from(MAX_BENCH_SERIES_TURNS))?;
    check_bench_upper("prompt_tokens", u64::from(spec.prompt_tokens), u64::from(MAX_BENCH_PROMPT_TOKENS))?;
    check_bench_upper("moe_cache_mib", spec.moe_cache_mib, MAX_BENCH_MOE_CACHE_MIB)?;
    validate_bench_text("model_arch", &spec.model_arch)?;
    // HTTP requests cap both duration fields above. Synthetic BenchSpec durations
    // only feed an f64 advisory comparison and retain the existing u64::MAX fixture.
    Ok(())
}

fn sanitize_http_evidence(
    request: &BenchRunRequest,
    cached_capabilities: Option<CapabilitySet>,
    scanned_arch: &str,
) -> Result<(CapabilitySet, String), String> {
    let capabilities = cached_capabilities.ok_or_else(|| {
        String::from("benchmark capabilities are not cached; run the pack probe first; no benchmark process was started")
    })?;
    let model_arch = if scanned_arch.is_empty() {
        sanitize_bench_model_arch(&request.model_arch)?
    } else {
        sanitize_bench_model_arch(scanned_arch)?
    };
    // request.capabilities is deliberately ignored at the HTTP boundary.
    Ok((capabilities, model_arch))
}

fn scan_bench_model_with_validator<F>(
    model: &Path,
    mut validate: F,
) -> Result<Option<super::ModelScan>, String>
where
    F: FnMut(&Path) -> Option<PathBuf>,
{
    let scan = super::gguf::scan_model_with_validator(model, &mut validate);
    if scan.is_none() && super::gguf::shard_group_with_validator(model, validate).is_none() {
        return Err(String::from("the benchmark model shard group failed confinement validation"));
    }
    Ok(scan)
}

fn scan_bench_model_confined(model: &Path, data_dir: &Path) -> Result<Option<super::ModelScan>, String> {
    let scan_roots = match model.parent() {
        Some(parent) => vec![parent.to_path_buf()],
        None => return Err(String::from("the benchmark model has no parent directory")),
    };
    scan_bench_model_with_validator(model, |candidate| {
        super::confined_model_candidate(&scan_roots, data_dir, candidate)
    })
}

fn hash_bytes(bytes: &[u8]) -> String {
    let mut stream = super::moe_plan::Sha256Stream::new();
    stream.update(bytes);
    stream.finish_hex()
}

pub fn current_gpu_identity() -> GpuIdentity {
    let snapshot = crate::hardware::snapshot();
    GpuIdentity {
        adapter_name: snapshot["gpu"]["name"].as_str().unwrap_or("unknown").to_string(),
        total_vram_mib: snapshot["gpu"]["vramTotalMb"].as_u64().unwrap_or(0),
    }
}

impl BenchRunRequest {
    pub fn into_spec(self, data_dir: &Path, exe_dir: Option<&Path>) -> Result<BenchSpec, String> {
        self.into_spec_impl(data_dir, exe_dir, false)
    }

    fn into_spec_http(self, data_dir: &Path, exe_dir: Option<&Path>) -> Result<BenchSpec, String> {
        self.into_spec_impl(data_dir, exe_dir, true)
    }

    fn into_spec_impl(
        self,
        data_dir: &Path,
        exe_dir: Option<&Path>,
        http_boundary: bool,
    ) -> Result<BenchSpec, String> {
        validate_bench_run_request(&self)?;
        if self.binary.trim().is_empty() || self.model.trim().is_empty() {
            return Err(String::from("benchmark request needs binary and model paths"));
        }
        let binary = PathBuf::from(&self.binary);
        let model = PathBuf::from(&self.model);
        packs::validate_bench_binary(data_dir, exe_dir, &binary)?;
        packs::validate_bench_model(exe_dir, data_dir, &model)?;
        let binary = binary.canonicalize().map_err(|error| format!("cannot resolve benchmark binary: {error}"))?;
        let model = model.canonicalize().map_err(|error| format!("cannot resolve benchmark model: {error}"))?;
        let cached_for_http = if http_boundary {
            Some(packs::cached_capabilities_for_path(data_dir, &binary).ok_or_else(|| {
                String::from("benchmark capabilities are not cached; run the pack probe first; no benchmark process was started")
            })?)
        } else {
            None
        };
        let identity = packs::binary_identity_for_launch(&binary)?;
        let scan = scan_bench_model_confined(&model, data_dir)?;
        let scanned_arch = scan.as_ref().map(|scan| scan.arch.as_str()).unwrap_or("");
        let (capabilities, model_arch) = if http_boundary {
            sanitize_http_evidence(&self, cached_for_http, scanned_arch)?
        } else {
            let model_arch = if self.model_arch.trim().is_empty() {
                scanned_arch.to_string()
            } else {
                self.model_arch.clone()
            };
            let capabilities = if self.capabilities == CapabilitySet::default() {
                packs::cached_capabilities_for_path(data_dir, &binary)
                    .ok_or_else(|| String::from("benchmark capabilities are not cached; run the pack probe first; no benchmark process was started"))?
            } else {
                self.capabilities.clone()
            };
            (capabilities, model_arch)
        };
        let mut key = self.key.unwrap_or_else(BenchKey::defaults);
        if key.binary_sha256.is_empty() { key.binary_sha256 = identity.sha256; }
        if key.model_fingerprint.is_empty() { key.model_fingerprint = super::slot_cache::model_fingerprint(&model); }
        if key.gpu_id.adapter_name.is_empty() || key.gpu_id.total_vram_mib == 0 {
            key.gpu_id = current_gpu_identity();
        }
        if key.mmproj_fingerprint.is_empty() {
            if let Some(mmproj) = super::vision_file(model.to_string_lossy().as_ref()) {
                key.mmproj_fingerprint = super::slot_cache::model_fingerprint(&mmproj);
            }
        }
        if key.chat_template_sha256.is_empty() {
            if let Some(scan) = scan.as_ref().filter(|scan| !scan.chat_template.is_empty()) {
                key.chat_template_sha256 = hash_bytes(scan.chat_template.as_bytes());
            }
        }
        if let Some(ctx) = self.ctx_size { key.ctx_size = ctx; }
        if let Some(threads) = self.threads { key.threads = threads; }
        if let Some(mode) = self.load_mode { key.load_mode = mode; }
        if let Some(checkpoints) = self.ctx_checkpoints { key.ctx_checkpoints = checkpoints; }
        if key.threads_batch == 0 || key.threads_batch == 1 && key.threads > 1 {
            key.threads_batch = key.threads;
        }
        Ok(BenchSpec {
            binary_path: binary,
            model_path: model,
            model_arch,
            capabilities,
            key,
            moe_cache_mib: self.moe_cache_mib,
            series_turns: self.series_turns,
            non_thinking_probe: self.non_thinking_probe,
            prompt_tokens: self.prompt_tokens,
            min_net_savings_ms: self.min_net_savings_ms,
            estimated_restore_ms: self.estimated_restore_ms,
        }.normalized())
    }

    #[cfg(test)]
    pub fn from_env() -> Result<Self, String> {
        let binary = std::env::var("UNSTRATA_BENCH_BIN").map_err(|_| String::from("UNSTRATA_BENCH_BIN is not set"))?;
        let model = std::env::var("UNSTRATA_BENCH_MODEL").map_err(|_| String::from("UNSTRATA_BENCH_MODEL is not set"))?;
        let mut request = Self { binary, model, ..Self::default() };
        if let Ok(raw) = std::env::var("UNSTRATA_BENCH_CTX") {
            request.ctx_size = Some(raw.trim().parse().map_err(|_| String::from("UNSTRATA_BENCH_CTX is not a number"))?);
        }
        if let Ok(raw) = std::env::var("UNSTRATA_BENCH_THREADS") {
            request.threads = Some(raw.trim().parse().map_err(|_| String::from("UNSTRATA_BENCH_THREADS is not a number"))?);
        }
        if let Ok(raw) = std::env::var("UNSTRATA_BENCH_LOAD_MODE") {
            request.load_mode = Some(raw);
        }
        if let Ok(raw) = std::env::var("UNSTRATA_BENCH_CHECKPOINTS") {
            request.ctx_checkpoints = Some(raw.trim().parse().map_err(|_| String::from("UNSTRATA_BENCH_CHECKPOINTS is not a number"))?);
        }
        Ok(request)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchPhase { Warm, Disk }

#[derive(Clone, Debug)]
pub struct BuiltArgv {
    pub args: Vec<String>,
    pub warnings: Vec<String>,
}

fn has_flag(capabilities: &CapabilitySet, flag: &str) -> bool {
    capabilities.flags.iter().any(|held| held == flag)
}

fn push_option(args: &mut Vec<String>, flag: &str, value: impl ToString) {
    args.push(flag.to_string());
    args.push(value.to_string());
}

fn push_capability_option(
    args: &mut Vec<String>,
    capabilities: &CapabilitySet,
    flags: &[&str],
    value: impl ToString,
) -> Result<(), String> {
    let flag = flags.iter().find(|flag| has_flag(capabilities, flag)).copied()
        .ok_or_else(|| format!("benchmark requires one of {} in the capability page", flags.join("/")))?;
    push_option(args, flag, value);
    Ok(())
}

fn ascii_path(path: &Path) -> bool {
    path.as_os_str().to_string_lossy().is_ascii() && !path.as_os_str().to_string_lossy().contains('\0')
}

/// Build only flags justified by the cached capability page. The disk phase has three hard
/// requirements: no RAM prompt cache, an ASCII slot folder, and a non-zero checkpoint target.
pub fn build_benchmark_argv(spec: &BenchSpec, phase: BenchPhase, port: u16, slot_dir: &Path) -> Result<BuiltArgv, String> {
    let capabilities = &spec.capabilities;
    let key = &spec.key;
    if let Some(flag) = capabilities.checkpoint_min_step_flag.as_deref() {
        if !matches!(flag, "--checkpoint-min-step" | "-cms" | "--checkpoint-every-n-tokens") {
            return Err(format!("unsupported benchmark checkpoint flag {flag}"));
        }
    }
    validate_bench_key(key)?;
    let cache_type_k = if key.cache_type_k.trim().is_empty() {
        String::from("f16")
    } else {
        key.cache_type_k.trim().to_ascii_lowercase()
    };
    let cache_type_v = if key.cache_type_v.trim().is_empty() {
        String::from("f16")
    } else {
        key.cache_type_v.trim().to_ascii_lowercase()
    };
    let mut args = Vec::new();
    let mut warnings = Vec::new();
    push_capability_option(&mut args, capabilities, &["-m", "--model"], spec.model_path.display().to_string())?;
    push_capability_option(&mut args, capabilities, &["--host"], "127.0.0.1")?;
    push_capability_option(&mut args, capabilities, &["--port"], port)?;
    push_capability_option(&mut args, capabilities, &["-np", "--parallel"], key.parallel.max(1))?;
    push_capability_option(&mut args, capabilities, &["-c", "--ctx-size", "--max-context"], key.ctx_size)?;
    push_capability_option(&mut args, capabilities, &["-t", "--threads"], key.threads.max(1))?;
    push_capability_option(&mut args, capabilities, &["-b", "--batch-size"], key.batch_size.max(1))?;
    push_capability_option(&mut args, capabilities, &["-ub", "--ubatch-size"], key.ubatch_size.max(1))?;
    if let Some(flag) = if has_flag(capabilities, "-tb") { Some("-tb") } else if has_flag(capabilities, "--threads-batch") { Some("--threads-batch") } else { None } {
        push_option(&mut args, flag, key.threads_batch.max(1));
    } else {
        warnings.push(String::from("batch thread flag is not present in the cached capability page"));
    }
    if has_flag(capabilities, "-ctk") { push_option(&mut args, "-ctk", &cache_type_k); }
    if has_flag(capabilities, "-ctv") { push_option(&mut args, "-ctv", &cache_type_v); }
    if let Some(flag) = if has_flag(capabilities, "-ngl") {
        Some("-ngl")
    } else if has_flag(capabilities, "--n-gpu-layers") {
        Some("--n-gpu-layers")
    } else if has_flag(capabilities, "--gpu-layers") {
        Some("--gpu-layers")
    } else {
        None
    } {
        // Match the existing direct-launch planner: 999 asks for every layer the binary supports.
        push_option(&mut args, flag, 999);
    } else {
        warnings.push(String::from("GPU layer flag is not present; the benchmark will use the engine default"));
    }
    if capabilities.flash_attn {
        let flag = if has_flag(capabilities, "-fa") {
            "-fa"
        } else if has_flag(capabilities, "--flash-attn") {
            "--flash-attn"
        } else {
            return Err(String::from("flash attention is advertised without a flag spelling"));
        };
        push_option(&mut args, flag, if key.flash_attn { "on" } else { "off" });
    }
    if capabilities.supports_fit {
        let flag = if has_flag(capabilities, "-fit") {
            "-fit"
        } else if has_flag(capabilities, "--fit") {
            "--fit"
        } else {
            return Err(String::from("fit is advertised without a -fit/--fit spelling"));
        };
        push_option(&mut args, flag, "off");
    }
    let mode = if key.load_mode.trim().is_empty() {
        String::from("mmap")
    } else {
        key.load_mode.trim().to_ascii_lowercase()
    };
    if !matches!(mode.as_str(), "none" | "mmap" | "mlock" | "dio") {
        return Err(format!("unsupported benchmark load mode {mode}"));
    }
    if capabilities.supports_load_mode {
        let flag = if has_flag(capabilities, "-lm") { "-lm" } else if has_flag(capabilities, "--load-mode") { "--load-mode" } else {
            return Err(String::from("load mode is advertised without a -lm/--load-mode spelling"));
        };
        push_option(&mut args, flag, &mode);
        if mode == "mlock" && capabilities.load_mode_mlock_is_mmap_quirk() {
            warnings.push(format!("build {} spells -lm mlock as an mmap alias", capabilities.build_number.unwrap_or(0)));
        }
    } else {
        match mode.as_str() {
            "mmap" if has_flag(capabilities, "--mmap") => args.push(String::from("--mmap")),
            "mlock" if has_flag(capabilities, "--mlock") => args.push(String::from("--mlock")),
            "mlock" if has_flag(capabilities, "--no-mmap") => {
                args.push(String::from("--no-mmap"));
                warnings.push(String::from("legacy --no-mmap is the closest available mlock pin"));
            }
            _ => warnings.push(format!("load mode {mode} has no legacy capability spelling")),
        }
    }
    if capabilities.supports_ctx_checkpoints {
        if phase == BenchPhase::Disk && key.ctx_checkpoints == 0 {
            return Err(String::from("disk restore refuses a zero checkpoint target"));
        }
        push_option(&mut args, "--ctx-checkpoints", key.ctx_checkpoints);
    } else if phase == BenchPhase::Disk {
        return Err(String::from("disk restore requires --ctx-checkpoints in the capability page"));
    }
    if let Some(flag) = capabilities.checkpoint_min_step_flag.as_deref() {
        push_option(&mut args, flag, key.checkpoint_min_step.max(1));
    }
    let spec_mode = key.spec_mode.trim().to_ascii_lowercase();
    let spec_active = !matches!(spec_mode.as_str(), "" | "off" | "none");
    if spec_active {
        if !capabilities.supports_draft_slot_kv() {
            warnings.push(format!("spec mode {spec_mode} is active on a build without draft slot KV support (build >= b11669 required)"));
        }
        if has_flag(capabilities, "--spec-type") {
            let upstream_mode = match spec_mode.as_str() {
                "mtp" => "draft-mtp",
                "mtp+ngram-mod" => "draft-mtp,ngram-mod",
                other => other,
            };
            push_option(&mut args, "--spec-type", upstream_mode);
        } else {
            warnings.push(String::from("spec mode is active but --spec-type is not in the capability page"));
        }
    }
    if phase == BenchPhase::Disk {
        if !has_flag(capabilities, "--cache-ram") {
            return Err(String::from("disk restore requires --cache-ram in the capability page"));
        }
        if !has_flag(capabilities, "--slot-save-path") {
            return Err(String::from("disk restore requires --slot-save-path in the capability page"));
        }
        if !ascii_path(slot_dir) {
            return Err(String::from("disk restore slot path must be plain ASCII"));
        }
        push_option(&mut args, "--cache-ram", 0);
        push_option(&mut args, "--slot-save-path", slot_dir.display().to_string());
    }
    // --cache-disk is intentionally never emitted: slot_cache.rs owns the production disk cache.
    Ok(BuiltArgv { args, warnings })
}

#[derive(Clone, Debug)]
pub struct BenchSweepConfig {
    pub thread_pairs: Vec<(u32, u32)>,
    pub load_modes: Vec<String>,
    pub ctx_checkpoints: Vec<u32>,
}

pub fn bounded_sweep_config(capabilities: &CapabilitySet, physical: u32, logical: u32) -> BenchSweepConfig {
    let physical = physical.max(1).min(MAX_BENCH_THREADS);
    let logical = logical.max(physical).min(MAX_BENCH_THREADS);
    let mut thread_pairs = vec![(physical, logical)];
    if logical != physical { thread_pairs.push((logical, logical)); }
    let load_modes = if capabilities.supports_load_mode {
        vec![String::from("none"), String::from("mmap"), String::from("mlock"), String::from("dio")]
    } else {
        let mut modes = Vec::new();
        if has_flag(capabilities, "--mmap") { modes.push(String::from("mmap")); }
        if has_flag(capabilities, "--mlock") || has_flag(capabilities, "--no-mmap") { modes.push(String::from("mlock")); }
        modes
    };
    BenchSweepConfig { thread_pairs, load_modes, ctx_checkpoints: vec![0, 8, 16, 32] }
}

pub fn build_sweep_specs(spec: &BenchSpec, physical: u32, logical: u32) -> Vec<BenchSpec> {
    let config = bounded_sweep_config(&spec.capabilities, physical, logical);
    let mut result = Vec::new();
    'threads: for (threads, threads_batch) in config.thread_pairs {
        for load_mode in &config.load_modes {
            for ctx_checkpoints in &config.ctx_checkpoints {
                if result.len() >= MAX_SWEEP_RUNS { break 'threads; }
                let mut next = spec.clone();
                next.key.threads = threads;
                next.key.threads_batch = threads_batch;
                next.key.load_mode = load_mode.clone();
                next.key.ctx_checkpoints = *ctx_checkpoints;
                // A zero checkpoint row is warm-only; the disk protocol never changes the target.
                result.push(next.normalized());
            }
        }
    }
    result
}

/// SSD writes are worthwhile only when the measured cold prefill can pay for restore plus the
/// requested margin. Unknown rates never turn into a false yes.
pub fn should_use_disk_slot_cache(
    prompt_tokens: u32,
    cold_prefill_tok_s: Option<f64>,
    estimated_restore_ms: u64,
    min_net_savings_ms: u64,
) -> bool {
    if prompt_tokens < MIN_DISK_PROMPT_TOKENS {
        return false;
    }
    let Some(rate) = cold_prefill_tok_s.filter(|rate| rate.is_finite() && *rate > 0.0) else {
        return false;
    };
    let cold_ms = prompt_tokens as f64 * 1000.0 / rate;
    cold_ms - estimated_restore_ms as f64 >= min_net_savings_ms as f64
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BenchTelemetryFormat {
    #[default]
    Unknown,
    LlamaTimings,
    OpenAiUsage,
    AnthropicUsage,
}

#[derive(Clone, Debug, Default)]
pub struct BenchTelemetry {
    pub format: BenchTelemetryFormat,
    pub cache_n: Option<u32>,
    pub prompt_tokens: Option<u32>,
    pub total_input_tokens: Option<u32>,
    pub uncached_input_tokens: Option<u32>,
    pub prompt_per_second: Option<f64>,
    pub prompt_ms: Option<u64>,
    pub predicted_tokens: Option<u32>,
    pub predicted_per_second: Option<f64>,
    pub predicted_ms: Option<u64>,
}

fn u32_field(value: &Value, key: &str) -> Option<u32> {
    value.get(key).and_then(Value::as_u64).and_then(|number| u32::try_from(number).ok())
}

fn f64_field(value: &Value, key: &str) -> Option<f64> {
    value.get(key).and_then(Value::as_f64).filter(|number| number.is_finite())
}

fn u64_field(value: &Value, key: &str) -> Option<u64> {
    value.get(key).and_then(Value::as_u64)
}

pub fn parse_bench_telemetry(body: &Value) -> BenchTelemetry {
    if let Some(timings) = body.get("timings").and_then(Value::as_object) {
        let timings_val = Value::Object(timings.clone());
        let cache_n = u32_field(&timings_val, "cache_n");
        let prompt_n = u32_field(&timings_val, "prompt_n");
        let predicted_tokens = u32_field(&timings_val, "predicted_n");
        let usage_prompt_tokens = body
            .get("usage")
            .and_then(|u| u32_field(u, "prompt_tokens"));
        // llama-server reports timings.prompt_n as newly evaluated (uncached) prompt tokens and
        // timings.cache_n as tokens reused from KV cache; usage.prompt_tokens (when present) is
        // their sum. Fall back to cache_n + prompt_n when usage is absent.
        let total_input_tokens = usage_prompt_tokens.or_else(|| match (prompt_n, cache_n) {
            (Some(p), Some(c)) => Some(p.saturating_add(c)),
            (Some(p), None) => Some(p),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        });
        let uncached = match (prompt_n, total_input_tokens, cache_n) {
            (Some(p), _, _) => Some(p),
            (None, Some(total), Some(cached)) => total.checked_sub(cached),
            _ => None,
        };
        return BenchTelemetry {
            format: BenchTelemetryFormat::LlamaTimings,
            cache_n,
            prompt_tokens: total_input_tokens.or(prompt_n),
            total_input_tokens,
            uncached_input_tokens: uncached,
            prompt_per_second: f64_field(&timings_val, "prompt_per_second"),
            prompt_ms: u64_field(&timings_val, "prompt_ms"),
            predicted_tokens,
            predicted_per_second: f64_field(&timings_val, "predicted_per_second"),
            predicted_ms: u64_field(&timings_val, "predicted_ms"),
        };
    }
    let Some(usage) = body.get("usage").and_then(Value::as_object) else {
        return BenchTelemetry::default();
    };
    let usage = Value::Object(usage.clone());
    if usage.get("prompt_tokens").is_some() {
        let prompt_tokens = u32_field(&usage, "prompt_tokens");
        let cached = usage.get("prompt_tokens_details").and_then(|details| u32_field(details, "cached_tokens"));
        let predicted_tokens = u32_field(&usage, "completion_tokens");
        return BenchTelemetry {
            format: BenchTelemetryFormat::OpenAiUsage,
            cache_n: cached,
            prompt_tokens,
            total_input_tokens: prompt_tokens,
            uncached_input_tokens: prompt_tokens.and_then(|prompt| cached.and_then(|cached| prompt.checked_sub(cached))),
            predicted_tokens,
            ..BenchTelemetry::default()
        };
    }
    if usage.get("input_tokens").is_some()
        || usage.get("cache_read_input_tokens").is_some()
        || usage.get("cache_creation_input_tokens").is_some()
    {
        let input = u32_field(&usage, "input_tokens");
        let cache_read = u32_field(&usage, "cache_read_input_tokens");
        let cache_creation = u32_field(&usage, "cache_creation_input_tokens");
        let total = input.and_then(|input| {
            cache_read.and_then(|read| cache_creation.and_then(|created| {
                input.checked_add(read).and_then(|sum| sum.checked_add(created))
            }))
        });
        // The three fields above are separate. If a cache field is absent, the known input is still
        // reported instead of being replaced by a misleading zero or a double count.
        let total = total.or_else(|| {
            let mut total = input.unwrap_or(0);
            let mut known = input.is_some();
            for value in [cache_read, cache_creation].into_iter().flatten() {
                total = total.saturating_add(value);
                known = true;
            }
            known.then_some(total)
        });
        let uncached = input.and_then(|input| cache_creation.map(|created| input.saturating_add(created)));
        return BenchTelemetry {
            format: BenchTelemetryFormat::AnthropicUsage,
            cache_n: cache_read,
            prompt_tokens: total,
            total_input_tokens: total,
            uncached_input_tokens: uncached,
            predicted_tokens: u32_field(&usage, "output_tokens"),
            ..BenchTelemetry::default()
        };
    }
    BenchTelemetry::default()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchCompletionRequest {
    pub messages: Vec<BenchMessage>,
    pub max_tokens: u32,
    pub enable_thinking: bool,
}

impl BenchCompletionRequest {
    pub fn single(prompt: String, max_tokens: u32, enable_thinking: bool) -> Self {
        Self {
            messages: vec![BenchMessage { role: String::from("user"), content: prompt }],
            max_tokens,
            enable_thinking,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BenchHttpResponse {
    pub body: Value,
    pub elapsed: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotAction { Save, Restore }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotActionOutcome { Saved, Restored, CacheMiss }

pub trait BenchProcessController {
    type Child;
    fn start(&mut self, plan: &BenchLaunchPlan) -> Result<Self::Child, String>;
    fn stop(&mut self, child: &mut Self::Child) -> Result<(), String>;
    fn is_alive(&mut self, child: &mut Self::Child) -> bool;
}

pub trait BenchHttpClient {
    fn health(&mut self, port: u16) -> Result<(), String>;
    fn completion(&mut self, port: u16, request: &BenchCompletionRequest) -> Result<BenchHttpResponse, String>;
    fn slot_action(&mut self, port: u16, action: SlotAction, slot_dir: &Path, filename: &str) -> Result<SlotActionOutcome, String>;
}

pub trait BenchMemorySampler {
    fn sample(&mut self) -> MemorySample;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MemorySample {
    pub vram_mib: Option<u64>,
    pub host_ram_mib: Option<u64>,
    pub commit_mib: Option<u64>,
    pub wddm_shared_spill_mib: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct BenchLaunchPlan {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: PathBuf,
    pub log_path: PathBuf,
    pub warnings: Vec<String>,
}

pub fn build_launch_plan(
    spec: &BenchSpec,
    phase: BenchPhase,
    port: u16,
    slot_dir: &Path,
    log_path: &Path,
) -> Result<BenchLaunchPlan, String> {
    let built = build_benchmark_argv(spec, phase, port, slot_dir)?;
    let parent_env: Vec<(String, String)> = std::env::vars().collect();
    let env = crate::win::build_engine_env_for_command(&parent_env, &spec.binary_path.to_string_lossy())?;
    Ok(BenchLaunchPlan {
        program: spec.binary_path.clone(),
        args: built.args,
        env,
        cwd: spec.binary_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf(),
        log_path: log_path.to_path_buf(),
        warnings: built.warnings,
    })
}

pub struct WindowsBenchProcessController;

impl BenchProcessController for WindowsBenchProcessController {
    #[cfg(target_os = "windows")]
    type Child = crate::win::JobBoundChild;
    #[cfg(not(target_os = "windows"))]
    type Child = ();

    fn start(&mut self, plan: &BenchLaunchPlan) -> Result<Self::Child, String> {
        #[cfg(target_os = "windows")]
        {
            let log = std::fs::File::create(&plan.log_path)
                .map_err(|error| format!("benchmark log could not be created: {error}"))?;
            let stderr = log.try_clone().map_err(|error| format!("benchmark log could not be cloned: {error}"))?;
            crate::win::spawn_job_child(
                &plan.program,
                &plan.args,
                Some(&plan.cwd),
                &plan.env,
                crate::win::JobStdio::Null,
                crate::win::JobStdio::File(log),
                crate::win::JobStdio::File(stderr),
            )
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = plan;
            Err(String::from("the production benchmark process controller requires Windows"))
        }
    }

    fn stop(&mut self, child: &mut Self::Child) -> Result<(), String> {
        #[cfg(target_os = "windows")]
        {
            child.kill()
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = child;
            Err(String::from("the production benchmark process controller requires Windows"))
        }
    }

    fn is_alive(&mut self, child: &mut Self::Child) -> bool {
        #[cfg(target_os = "windows")]
        {
            matches!(child.try_wait(), Ok(None))
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = child;
            false
        }
    }
}

pub struct LoopbackBenchHttp {
    probe: reqwest::blocking::Client,
    completion: reqwest::blocking::Client,
    slot: reqwest::blocking::Client,
}

impl LoopbackBenchHttp {
    pub fn new() -> Self {
        let probe = reqwest::blocking::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(3))
            .build()
            .expect("benchmark probe client configuration");
        let completion = reqwest::blocking::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(300))
            .build()
            .expect("benchmark completion client configuration");
        let slot = reqwest::blocking::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(60))
            .build()
            .expect("benchmark slot client configuration");
        Self { probe, completion, slot }
    }
}

impl BenchHttpClient for LoopbackBenchHttp {
    fn health(&mut self, port: u16) -> Result<(), String> {
        let response = self.probe.get(format!("http://127.0.0.1:{port}/health")).send()
            .map_err(|error| format!("benchmark health probe failed: {error}"))?;
        if response.status().is_success() { Ok(()) } else { Err(format!("benchmark health answered {}", response.status())) }
    }

    fn completion(&mut self, port: u16, request: &BenchCompletionRequest) -> Result<BenchHttpResponse, String> {
        let started = Instant::now();
        let body = json!({
            "messages": request.messages,
            "stream": false,
            "max_tokens": request.max_tokens,
            "temperature": 0,
            "enable_thinking": request.enable_thinking,
        });
        let response = self.completion
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(&body)
            .send()
            .map_err(|error| format!("benchmark completion request failed: {error}"))?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("benchmark completion answered {status}"));
        }
        let raw = crate::net_guards::bounded_io::read_to_vec_capped(response, 16 * 1024 * 1024)
            .map_err(|error| format!("benchmark completion body could not be read: {error}"))?;
        let body = serde_json::from_slice::<Value>(&raw)
            .map_err(|error| format!("benchmark completion returned invalid JSON: {error}"))?;
        Ok(BenchHttpResponse { body, elapsed: started.elapsed() })
    }

    fn slot_action(&mut self, port: u16, action: SlotAction, _slot_dir: &Path, filename: &str) -> Result<SlotActionOutcome, String> {
        let action_name = match action { SlotAction::Save => "save", SlotAction::Restore => "restore" };
        let response = self.slot
            .post(format!("http://127.0.0.1:{port}/slots/0?action={action_name}"))
            .json(&json!({ "filename": filename }))
            .send()
            .map_err(|error| format!("benchmark slot request failed: {error}"))?;
        let status = response.status();
        if status.is_success() {
            return Ok(match action { SlotAction::Save => SlotActionOutcome::Saved, SlotAction::Restore => SlotActionOutcome::Restored });
        }
        if action == SlotAction::Restore && status == reqwest::StatusCode::NOT_FOUND {
            return Ok(SlotActionOutcome::CacheMiss);
        }
        Err(format!("benchmark slot action answered {status}"))
    }
}

pub struct WindowsBenchMemorySampler;

impl BenchMemorySampler for WindowsBenchMemorySampler {
    fn sample(&mut self) -> MemorySample {
        let snapshot = crate::hardware::snapshot();
        let vram = snapshot["gpu"]["vramUsedMb"].as_u64();
        let host_ram = snapshot["ram"]["usedMb"].as_u64();
        let (commit_limit, commit_free) = crate::hardware::commit_mb();
        let commit = (commit_limit > 0).then_some(commit_limit.saturating_sub(commit_free));
        let (wddm_budget, _wddm_current) = crate::hardware::gpu_wddm_mib();
        let spill = match (vram, wddm_budget > 0) {
            (Some(used), true) if used > wddm_budget => Some(used - wddm_budget),
            _ => None,
        };
        MemorySample { vram_mib: vram, host_ram_mib: host_ram, commit_mib: commit, wddm_shared_spill_mib: spill }
    }
}

#[derive(Default)]
struct MemoryAccumulator {
    idle_vram: Option<u64>,
    post_load_vram: Option<u64>,
    peak_vram: Option<u64>,
    idle_host_ram: Option<u64>,
    peak_host_ram: Option<u64>,
    peak_commit: Option<u64>,
    peak_spill: Option<u64>,
    spill_detected: bool,
    series_turns: u32,
}

impl MemoryAccumulator {
    fn peaks(&mut self, sample: MemorySample) {
        self.peak_vram = max_option(self.peak_vram, sample.vram_mib);
        self.peak_host_ram = max_option(self.peak_host_ram, sample.host_ram_mib);
        self.peak_commit = max_option(self.peak_commit, sample.commit_mib);
        self.peak_spill = max_option(self.peak_spill, sample.wddm_shared_spill_mib);
        self.spill_detected |= sample.wddm_shared_spill_mib.is_some_and(|spill| spill > 0);
    }

    fn idle(&mut self, sample: MemorySample) {
        self.idle_vram = sample.vram_mib;
        self.idle_host_ram = sample.host_ram_mib;
        self.peaks(sample);
    }

    fn post_load(&mut self, sample: MemorySample) {
        self.post_load_vram = sample.vram_mib;
        self.peaks(sample);
    }

    fn turn(&mut self, sample: MemorySample) {
        self.peaks(sample);
        self.series_turns += 1;
    }

    fn finish(&self) -> BenchMemoryMetrics {
        BenchMemoryMetrics {
            idle_vram_mib: self.idle_vram,
            post_load_vram_mib: self.post_load_vram,
            peak_vram_mib: self.peak_vram,
            idle_host_ram_mib: self.idle_host_ram,
            peak_host_ram_mib: self.peak_host_ram,
            peak_commit_mib: self.peak_commit,
            wddm_shared_spill_mib: self.peak_spill,
            spill_detected: self.spill_detected,
            series_turns: self.series_turns,
        }
    }
}

fn max_option(current: Option<u64>, next: Option<u64>) -> Option<u64> {
    match (current, next) {
        (Some(current), Some(next)) => Some(current.max(next)),
        (Some(current), None) => Some(current),
        (None, next) => next,
    }
}

fn response_text(body: &Value) -> String {
    body.pointer("/choices/0/message/content").and_then(Value::as_str)
        .or_else(|| body.pointer("/choices/0/text").and_then(Value::as_str))
        .unwrap_or("").to_string()
}

fn empty_think_blocks(text: &str) -> u32 {
    let mut count = 0;
    let mut rest = text;
    while let Some(at) = rest.find("<think>") {
        let after = &rest[at + "<think>".len()..];
        let Some(close) = after.find("</think>") else { break; };
        if after[..close].trim().is_empty() { count += 1; }
        rest = &after[close + "</think>".len()..];
    }
    count
}

fn evaluate_non_thinking_prefix(first: &BenchHttpResponse, second: &BenchHttpResponse) -> NonThinkingPrefixCheck {
    let first_text = response_text(&first.body);
    let second_text = response_text(&second.body);
    let first_empty = empty_think_blocks(&first_text);
    let second_empty = empty_think_blocks(&second_text);
    let first_cache = parse_bench_telemetry(&first.body).cache_n;
    let second_cache = parse_bench_telemetry(&second.body).cache_n;
    let cache_reset = match (first_cache, second_cache) {
        (Some(first), Some(second)) => second < first || (second == 0 && (first_empty != second_empty)),
        _ => false,
    };
    NonThinkingPrefixCheck {
        turns: 2,
        empty_think_blocks: first_empty + second_empty,
        injected_empty_think: first_empty == 0 && second_empty > 0,
        stripped_empty_think: first_empty > 0 && second_empty == 0,
        prefix_reset_detected: cache_reset,
        note: String::from("two-turn non-thinking check; missing cache telemetry is not a reset"),
    }
}

pub fn classify_disk_restore(
    continuation: Result<BenchHttpResponse, String>,
    expected_prompt_tokens: u32,
    snapshot_bytes: u64,
    save_ms: u64,
    restore_ms: u64,
) -> DiskRestoreVerdict {
    let response = match continuation {
        Ok(response) => response,
        Err(reason) => return DiskRestoreVerdict::Inconclusive { reason: format!("restore continuation failed: {reason}") },
    };
    let telemetry = parse_bench_telemetry(&response.body);
    let Some(cache_n) = telemetry.cache_n else {
        return DiskRestoreVerdict::Inconclusive {
            reason: format!(
                "cache telemetry is absent (format={:?}, total_input={:?}, uncached_input={:?}); no compatibility verdict is possible",
                telemetry.format, telemetry.total_input_tokens, telemetry.uncached_input_tokens
            ),
        };
    };
    if cache_n == 0 {
        return DiskRestoreVerdict::IncompatibleZeroReuse {
            expected_prompt_tokens,
            observed_cache_n: cache_n,
            snapshot_bytes,
        };
    }
    DiskRestoreVerdict::Compatible {
        restored_cache_n: cache_n,
        prompt_tokens: telemetry.total_input_tokens.or(telemetry.prompt_tokens).unwrap_or(expected_prompt_tokens),
        save_ms,
        restore_ms,
        snapshot_bytes,
    }
}

fn deterministic_prompt(target_tokens: u32) -> String {
    let target_tokens = target_tokens.clamp(1, MAX_BENCH_PROMPT_TOKENS) as usize;
    let pairs = target_tokens / 2;
    let odd = target_tokens % 2 == 1;
    let pair_text = "benchmark token ";
    let single_text = "benchmark ";
    let capacity = pairs.saturating_mul(pair_text.len()) + if odd { single_text.len() } else { 0 };
    let mut prompt = String::with_capacity(capacity);
    for _ in 0..pairs {
        prompt.push_str(pair_text);
    }
    if odd {
        prompt.push_str(single_text);
    }
    prompt
}

fn prompt_token_count(prompt: &str) -> u32 {
    prompt.split_whitespace().count().min(u32::MAX as usize) as u32
}

fn benchmark_port_band() -> Result<(u16, u16), String> {
    let raw_base = std::env::var("UNSTRATA_V2_ENGINE_PORT_BASE")
        .map_err(|_| String::from("set UNSTRATA_V2_ENGINE_PORT_BASE to an isolated non-8080 band before benchmarking"))?;
    let base = raw_base.trim().parse::<u32>()
        .map_err(|_| String::from("UNSTRATA_V2_ENGINE_PORT_BASE must be a number"))?;
    let band = match std::env::var("UNSTRATA_V2_ENGINE_PORT_BAND") {
        Ok(raw) => raw.trim().parse::<u32>().map_err(|_| String::from("UNSTRATA_V2_ENGINE_PORT_BAND must be a number"))?,
        Err(_) => u32::from(super::ENGINE_PORT_BAND_WIDTH),
    };
    if base == 0 || band == 0 || band > 256 {
        return Err(String::from("the benchmark port band is outside the usable loopback range"));
    }
    let end = u64::from(base) + u64::from(band) - 1;
    if end > 65_535 {
        return Err(String::from("the benchmark port band is outside the usable loopback range"));
    }
    if u64::from(super::ENGINE_PORT_BASE) >= u64::from(base) && u64::from(super::ENGINE_PORT_BASE) <= end {
        return Err(String::from("the benchmark port band must not include port 8080"));
    }
    Ok((base as u16, band as u16))
}

fn allocate_bench_port() -> Result<u16, String> {
    let (base, _band) = benchmark_port_band()?;
    #[cfg(test)]
    {
        // Offline mocks never bind a socket; the production band is still read from the same env.
        return Ok(base);
    }
    #[cfg(not(test))]
    {
        use std::sync::atomic::{AtomicU16, Ordering};
        static NEXT_OFFSET: AtomicU16 = AtomicU16::new(0);
        let band = _band.max(1);
        let start = NEXT_OFFSET.fetch_add(1, Ordering::Relaxed) % band;
        for step in 0..band {
            let offset = (start + step) % band;
            let Some(port) = base.checked_add(offset) else { continue; };
            if port == crate::api_port() { continue; }
            if std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).is_ok() {
                NEXT_OFFSET.store((offset + 1) % band, Ordering::Relaxed);
                return Ok(port);
            }
        }
        Err(String::from("no free loopback port remains in the benchmark band"))
    }
}

struct BenchSlotGuard {
    path: PathBuf,
}

impl BenchSlotGuard {
    fn new(path: PathBuf) -> Result<Self, String> {
        if !ascii_path(&path) {
            return Err(String::from("benchmark slot path must be plain ASCII"));
        }
        std::fs::create_dir_all(&path).map_err(|error| format!("benchmark slot folder could not be created: {error}"))?;
        Ok(Self { path })
    }
}

impl Drop for BenchSlotGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn directory_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let Ok(metadata) = entry.metadata() else { continue; };
            if metadata.is_file() { total = total.saturating_add(metadata.len()); }
        }
    }
    total
}

fn wait_for_health<C: BenchProcessController, H: BenchHttpClient>(
    controller: &mut C,
    http: &mut H,
    child: &mut C::Child,
    port: u16,
) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(900);
    loop {
        if !controller.is_alive(child) {
            return Err(String::from("benchmark engine exited before /health answered"));
        }
        if http.health(port).is_ok() { return Ok(()); }
        if Instant::now() >= deadline {
            return Err(String::from("benchmark engine did not answer /health within 900 seconds"));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

struct WarmOutcome {
    cold_prefill_tok_s: Option<f64>,
    cold_prefill_tokens: u32,
    cold_prefill_ms: u64,
    decode_tok_s: Option<f64>,
    decode_tokens: u32,
    memory: BenchMemoryMetrics,
    non_thinking: Option<NonThinkingPrefixCheck>,
}

fn rate_from_tokens(tokens: Option<u32>, milliseconds: Option<u64>) -> Option<f64> {
    match (tokens, milliseconds) {
        (Some(tokens), Some(ms)) if tokens > 0 && ms > 0 => Some(tokens as f64 * 1000.0 / ms as f64),
        _ => None,
    }
}

fn run_warm_phase<C: BenchProcessController, H: BenchHttpClient, M: BenchMemorySampler>(
    controller: &mut C,
    http: &mut H,
    sampler: &mut M,
    child: &mut C::Child,
    spec: &BenchSpec,
    port: u16,
    memory: &mut MemoryAccumulator,
) -> Result<WarmOutcome, String> {
    wait_for_health(controller, http, child, port)?;
    memory.post_load(sampler.sample());
    let prompt = deterministic_prompt(spec.prompt_tokens);
    let request = BenchCompletionRequest::single(prompt.clone(), 32, true);
    let response = http.completion(port, &request)?;
    let telemetry = parse_bench_telemetry(&response.body);
    let prompt_ms = telemetry.prompt_ms.unwrap_or_else(|| response.elapsed.as_millis() as u64);
    let cold_prefill_tok_s = telemetry.prompt_per_second.or_else(|| rate_from_tokens(telemetry.prompt_tokens, Some(prompt_ms)));
    let cold_prefill_tokens = telemetry.prompt_tokens.unwrap_or(0);
    let predicted_ms = telemetry.predicted_ms.unwrap_or_else(|| response.elapsed.as_millis() as u64);
    let decode_tok_s = telemetry.predicted_per_second.or_else(|| rate_from_tokens(telemetry.predicted_tokens, Some(predicted_ms)));
    let decode_tokens = telemetry.predicted_tokens.unwrap_or(0);
    for turn in 0..spec.series_turns {
        let request = BenchCompletionRequest {
            messages: vec![
                BenchMessage { role: String::from("user"), content: prompt.clone() },
                BenchMessage { role: String::from("assistant"), content: String::from("benchmark checkpoint") },
                BenchMessage { role: String::from("user"), content: format!("series turn {}", turn + 1) },
            ],
            max_tokens: 16,
            enable_thinking: true,
        };
        let _ = http.completion(port, &request)?;
        memory.turn(sampler.sample());
    }
    let non_thinking = if spec.non_thinking_probe {
        let first_request = BenchCompletionRequest::single(prompt.clone(), 8, false);
        let second_request = BenchCompletionRequest {
            messages: vec![
                BenchMessage { role: String::from("user"), content: prompt.clone() },
                BenchMessage { role: String::from("assistant"), content: String::from("benchmark checkpoint") },
                BenchMessage { role: String::from("user"), content: String::from("continue without thinking") },
            ],
            max_tokens: 8,
            enable_thinking: false,
        };
        match (http.completion(port, &first_request), http.completion(port, &second_request)) {
            (Ok(first), Ok(second)) => Some(evaluate_non_thinking_prefix(&first, &second)),
            _ => Some(NonThinkingPrefixCheck {
                turns: 0,
                note: String::from("non-thinking probe request failed; no prefix conclusion"),
                ..NonThinkingPrefixCheck::default()
            }),
        }
    } else {
        None
    };
    Ok(WarmOutcome {
        cold_prefill_tok_s,
        cold_prefill_tokens,
        cold_prefill_ms: prompt_ms,
        decode_tok_s,
        decode_tokens,
        memory: memory.finish(),
        non_thinking,
    })
}

fn run_disk_phase<C: BenchProcessController, H: BenchHttpClient>(
    controller: &mut C,
    http: &mut H,
    spec: &BenchSpec,
    port: u16,
    slot_dir: &Path,
    run_dir: &Path,
    cold_prefill_tok_s: Option<f64>,
    start_index: &mut usize,
    warnings: &mut Vec<String>,
) -> DiskRestoreVerdict {
    let result = (|| -> Result<DiskRestoreVerdict, String> {
        if spec.key.ctx_checkpoints == 0 {
            return Ok(DiskRestoreVerdict::Inconclusive { reason: String::from("disk restore requires nonzero checkpoints") });
        }
        // SSD economics is advisory policy, never a gate on the measurement itself. The live
        // restore phase must run whenever checkpoints and slot support allow it, even when a small
        // chat would not benefit from an SSD write in normal operation.
        if !should_use_disk_slot_cache(spec.prompt_tokens, cold_prefill_tok_s, spec.estimated_restore_ms, spec.min_net_savings_ms) {
            warnings.push(String::from("SSD economics advisory: disk restore is slower than cold prefill for this prompt; the verification measurement will still run"));
        }
        let prompt = deterministic_prompt(spec.prompt_tokens.max(MIN_DISK_PROMPT_TOKENS));
        let expected_tokens = prompt_token_count(&prompt);
        let filename = String::from("pack-bench.slot");
        let save_plan = build_launch_plan(spec, BenchPhase::Disk, port, slot_dir, &run_dir.join(format!("engine-{}.log", *start_index)))?;
        *start_index += 1;
        let mut child = controller.start(&save_plan)?;
        wait_for_health(controller, http, &mut child, port)?;
        let save_request = BenchCompletionRequest::single(prompt.clone(), 1, true);
        let _ = http.completion(port, &save_request)?;
        let save_started = Instant::now();
        let save = http.slot_action(port, SlotAction::Save, slot_dir, &filename);
        let save_ms = save_started.elapsed().as_millis() as u64;
        if save? != SlotActionOutcome::Saved {
            return Err(String::from("slot save did not confirm a snapshot"));
        }
        let snapshot_bytes = directory_bytes(slot_dir);
        controller.stop(&mut child)?;
        drop(child);
        let restore_plan = build_launch_plan(spec, BenchPhase::Disk, port, slot_dir, &run_dir.join(format!("engine-{}.log", *start_index)))?;
        *start_index += 1;
        let mut fresh = controller.start(&restore_plan)?;
        wait_for_health(controller, http, &mut fresh, port)?;
        let restore_started = Instant::now();
        let restore = http.slot_action(port, SlotAction::Restore, slot_dir, &filename);
        let restore_ms = restore_started.elapsed().as_millis() as u64;
        match restore? {
            SlotActionOutcome::Restored => {}
            SlotActionOutcome::CacheMiss => {
                return Ok(DiskRestoreVerdict::Inconclusive { reason: String::from("slot restore reported a cache miss") });
            }
            SlotActionOutcome::Saved => return Err(String::from("slot restore returned an invalid outcome")),
        }
        let continuation = http.completion(port, &BenchCompletionRequest::single(prompt, 1, true));
        let verdict = classify_disk_restore(continuation, expected_tokens, snapshot_bytes, save_ms, restore_ms);
        controller.stop(&mut fresh)?;
        drop(fresh);
        Ok(verdict)
    })();
    match result {
        Ok(verdict) => verdict,
        Err(reason) => DiskRestoreVerdict::Inconclusive { reason },
    }
}

static BENCH_RUN_ACTIVE: AtomicBool = AtomicBool::new(false);

pub struct PackBenchRunGuard;

impl PackBenchRunGuard {
    pub fn claim() -> Option<Self> {
        BENCH_RUN_ACTIVE.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).ok().map(|_| Self)
    }
}

impl Drop for PackBenchRunGuard {
    fn drop(&mut self) {
        BENCH_RUN_ACTIVE.store(false, Ordering::Release);
    }
}

pub struct PackBenchRunner<C, H, M> {
    controller: C,
    http: H,
    sampler: M,
    data_dir: PathBuf,
    exe_dir: Option<PathBuf>,
    next_run: u64,
}

impl<C: BenchProcessController, H: BenchHttpClient, M: BenchMemorySampler> PackBenchRunner<C, H, M> {
    pub fn new(controller: C, http: H, sampler: M, data_dir: PathBuf) -> Self {
        Self { controller, http, sampler, data_dir, exe_dir: None, next_run: 0 }
    }

    fn with_exe_dir(mut self, exe_dir: PathBuf) -> Self {
        self.exe_dir = Some(exe_dir);
        self
    }

    #[cfg(test)]
    pub fn run_request(&mut self, request: BenchRunRequest) -> Result<Vec<BenchRecord>, String> {
        self.run_request_impl(request, false)
    }

    pub fn run_http_request(&mut self, request: BenchRunRequest) -> Result<Vec<BenchRecord>, String> {
        self.run_request_impl(request, true)
    }

    fn run_request_impl(&mut self, request: BenchRunRequest, http_boundary: bool) -> Result<Vec<BenchRecord>, String> {
        let sweep = request.sweep;
        let spec = if http_boundary {
            request.into_spec_http(&self.data_dir, self.exe_dir.as_deref())?
        } else {
            request.into_spec(&self.data_dir, self.exe_dir.as_deref())?
        };
        if sweep {
            let (physical, logical, _) = crate::hardware::cpu_geometry();
            let specs = build_sweep_specs(&spec, physical as u32, logical as u32);
            let mut records = Vec::new();
            for spec in specs {
                records.push(self.run(spec)?);
            }
            Ok(records)
        } else {
            Ok(vec![self.run(spec)?])
        }
    }

    pub fn run(&mut self, spec: BenchSpec) -> Result<BenchRecord, String> {
        validate_bench_spec_for_run(&spec)?;
        let spec = spec.normalized();
        self.next_run += 1;
        let run_dir = self.data_dir.join("engines").join("pack_bench_runs").join(format!("{}-{}", std::process::id(), self.next_run));
        std::fs::create_dir_all(&run_dir).map_err(|error| format!("benchmark run folder could not be created: {error}"))?;
        let slot_guard = BenchSlotGuard::new(run_dir.join("slots"))?;
        let slot_dir = slot_guard.path.clone();
        let port = allocate_bench_port()?;
        let mut memory = MemoryAccumulator::default();
        memory.idle(self.sampler.sample());
        let mut start_index = 0usize;
        let warm_plan = build_launch_plan(&spec, BenchPhase::Warm, port, &slot_dir, &run_dir.join(format!("engine-{start_index}.log")))?;
        start_index += 1;
        let mut warnings = warm_plan.warnings.clone();
        let mut child = self.controller.start(&warm_plan)?;
        let warm = {
            let result = run_warm_phase(&mut self.controller, &mut self.http, &mut self.sampler, &mut child, &spec, port, &mut memory);
            let stop = self.controller.stop(&mut child);
            drop(child);
            let warm = result?;
            stop?;
            warm
        };
        // `memory` was finished by the warm phase; a fresh accumulator is used only if a future
        // phase needs more samples. The disk phase deliberately does not rewrite peak memory.
        let disk_restore = run_disk_phase(
            &mut self.controller,
            &mut self.http,
            &spec,
            port,
            &slot_dir,
            &run_dir,
            warm.cold_prefill_tok_s,
            &mut start_index,
            &mut warnings,
        );
        let tdr = crate::win::read_windows_tdr_status();
        let metrics = BenchMetrics {
            cold_prefill_tok_s: warm.cold_prefill_tok_s,
            cold_prefill_tokens: warm.cold_prefill_tokens,
            cold_prefill_ms: warm.cold_prefill_ms,
            decode_tok_s: warm.decode_tok_s,
            decode_tokens: warm.decode_tokens,
            memory: warm.memory,
            disk_restore,
            non_thinking_prefix_check: warm.non_thinking,
            tdr_delay_ms: tdr.tdr_delay_ms,
            tdr_level: tdr.tdr_level,
            tdr_status: tdr,
            measured_at_unix: SystemTime::now().duration_since(UNIX_EPOCH).map(|duration| duration.as_secs()).unwrap_or(0),
        };
        let record = BenchRecord { key: spec.benchmark_key(), model_arch: spec.model_arch.clone(), metrics, warnings: std::mem::take(&mut warnings) };
        packs::record_bench_result(&self.data_dir, &record)?;
        Ok(record)
    }
}

impl PackBenchRunner<WindowsBenchProcessController, LoopbackBenchHttp, WindowsBenchMemorySampler> {
    pub fn production(data_dir: PathBuf, exe_dir: PathBuf) -> Self {
        Self::new(WindowsBenchProcessController, LoopbackBenchHttp::new(), WindowsBenchMemorySampler, data_dir)
            .with_exe_dir(exe_dir)
    }
}

/// Resolve an isolation path without creating it: existing ancestors are canonicalized, while
/// missing trailing components are appended after the closest existing ancestor.
#[cfg(test)]
fn canonical_isolation_path(path: &Path) -> PathBuf {
    let mut ancestor = path.to_path_buf();
    let mut tail = Vec::new();
    while !ancestor.exists() {
        let Some(name) = ancestor.file_name() else { break; };
        tail.push(name.to_os_string());
        if !ancestor.pop() {
            break;
        }
    }
    let mut resolved = ancestor.canonicalize().unwrap_or(ancestor);
    for name in tail.iter().rev() {
        resolved.push(name.as_os_str());
    }
    resolved
}

/// The ignored live harness is compiled with the offline tests but never executed by them.
#[cfg(test)]
#[ignore = "live engine benchmark requires explicit UNSTRATA_BENCH_BIN and UNSTRATA_BENCH_MODEL"]
#[test]
fn live_pack_bench_harness() {
    let request = BenchRunRequest::from_env().expect("live benchmark environment");
    let data_dir = match std::env::var("UNSTRATA_BENCH_DATA_DIR") {
        Ok(raw) => PathBuf::from(raw),
        Err(_) => std::env::temp_dir().join("unstrata-pack-bench-live"),
    };
    let release_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap_or(Path::new(".")).to_path_buf();
    let exe_dir = match std::env::var("UNSTRATA_BENCH_EXE_DIR") {
        Ok(raw) => PathBuf::from(raw),
        Err(_) => release_root.clone(),
    };
    let absolute = |path: &Path| if path.is_absolute() { path.to_path_buf() } else { release_root.join(path) };
    let data_dir = absolute(&data_dir);
    let exe_dir = absolute(&exe_dir);
    if data_dir.components().any(|component| matches!(component, std::path::Component::ParentDir)) {
        panic!("UNSTRATA_BENCH_DATA_DIR must not contain '..' components");
    }
    let active_data_dir = absolute(Path::new("data"));
    let data_canonical = canonical_isolation_path(&data_dir);
    let active_canonical = canonical_isolation_path(&active_data_dir);
    if data_canonical == active_canonical
        || data_canonical.starts_with(&active_canonical)
        || active_canonical.starts_with(&data_canonical)
    {
        panic!("UNSTRATA_BENCH_DATA_DIR must name an isolated directory outside the active app data tree");
    }
    std::fs::create_dir_all(&data_dir).expect("live benchmark isolated data directory");
    let data_canonical = data_dir.canonicalize().expect("canonical live benchmark data directory");
    let active_canonical = canonical_isolation_path(&active_data_dir);
    if data_canonical == active_canonical
        || data_canonical.starts_with(&active_canonical)
        || active_canonical.starts_with(&data_canonical)
    {
        panic!("UNSTRATA_BENCH_DATA_DIR must name an isolated directory outside the active app data tree");
    }
    let data_dir = data_canonical;
    packs::validate_bench_model(Some(&exe_dir), &data_dir, Path::new(&request.model))
        .expect("live benchmark model path");
    if request.capabilities == CapabilitySet::default() {
        packs::probe_bench_binary_for_live(&data_dir, &exe_dir, Path::new(&request.binary))
            .expect("live capability probe; no benchmark process was started");
    }
    let mut runner = PackBenchRunner::production(data_dir, exe_dir);
    let records = runner.run_request(request).expect("live pack benchmark");
    for record in records {
        println!(
            "arch={} prefill_tok_s={:?} decode_tok_s={:?} peak_vram_mib={:?} peak_host_ram_mib={:?} disk_restore={:?}",
            record.model_arch,
            record.metrics.cold_prefill_tok_s,
            record.metrics.decode_tok_s,
            record.metrics.memory.peak_vram_mib,
            record.metrics.memory.peak_host_ram_mib,
            record.metrics.disk_restore,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "unstrata-pack-bench-{label}-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, AtomicOrdering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("benchmark temp dir");
        path
    }

    fn modern_capabilities() -> CapabilitySet {
        CapabilitySet::from_help_and_version(
            concat!(
                "--model FILE\n--host HOST\n--port PORT\n--parallel N\n--threads N\n--ctx-size N\n--batch-size N\n--ubatch-size N\n-ngl N\n",
                "-tb N\n-ctk TYPE\n-ctv TYPE\n-fa, --flash-attn [on|off]\n",
                "-fit, --fit [on|off]\n-lm, --load-mode MODE\n--ctx-checkpoints N\n",
                "-cms, --checkpoint-min-step N\n--cache-ram N\n--slot-save-path PATH\n--spec-type TYPE\n"
            ),
            "llama-server: version b13494",
        )
    }

    fn fixture_spec() -> BenchSpec {
        let mut key = BenchKey::defaults();
        key.binary_sha256 = String::from("binary-sha");
        key.model_fingerprint = String::from("model-fingerprint");
        key.gpu_id = GpuIdentity { adapter_name: String::from("test gpu"), total_vram_mib: 16384 };
        BenchSpec {
            binary_path: PathBuf::from("bench.exe"),
            model_path: PathBuf::from("model.gguf"),
            model_arch: String::from("test-arch"),
            capabilities: modern_capabilities(),
            key,
            moe_cache_mib: 0,
            series_turns: 2,
            non_thinking_probe: false,
            prompt_tokens: 1024,
            min_net_savings_ms: 0,
            estimated_restore_ms: 1,
        }
    }

    fn response(body: Value) -> BenchHttpResponse {
        BenchHttpResponse { body, elapsed: Duration::from_millis(10) }
    }

    fn timings(cache_n: u32, prompt_n: u32) -> Value {
        json!({
            "timings": {
                "cache_n": cache_n,
                "prompt_n": prompt_n,
                "prompt_per_second": 1000.0,
                "prompt_ms": 1024,
                "predicted_n": 32,
                "predicted_per_second": 100.0,
                "predicted_ms": 320
            }
        })
    }

    fn sample(vram: u64, ram: u64, commit: u64, spill: Option<u64>) -> MemorySample {
        MemorySample {
            vram_mib: Some(vram),
            host_ram_mib: Some(ram),
            commit_mib: Some(commit),
            wddm_shared_spill_mib: spill,
        }
    }

    #[derive(Clone, Default)]
    struct MockProcessState {
        starts: usize,
        stops: usize,
        plans: Vec<Vec<String>>,
    }

    #[derive(Clone, Default)]
    struct MockController {
        state: Arc<Mutex<MockProcessState>>,
    }

    struct MockChild {
        alive: bool,
    }

    impl BenchProcessController for MockController {
        type Child = MockChild;

        fn start(&mut self, plan: &BenchLaunchPlan) -> Result<Self::Child, String> {
            let mut state = self.state.lock().expect("mock process state");
            state.starts += 1;
            state.plans.push(plan.args.clone());
            Ok(MockChild { alive: true })
        }

        fn stop(&mut self, child: &mut Self::Child) -> Result<(), String> {
            child.alive = false;
            self.state.lock().expect("mock process state").stops += 1;
            Ok(())
        }

        fn is_alive(&mut self, child: &mut Self::Child) -> bool { child.alive }
    }

    #[derive(Clone, Default)]
    struct MockHttpState {
        responses: VecDeque<Result<BenchHttpResponse, String>>,
        requests: Vec<BenchCompletionRequest>,
        slot_actions: Vec<SlotAction>,
    }

    #[derive(Clone, Default)]
    struct MockHttp {
        state: Arc<Mutex<MockHttpState>>,
    }

    impl BenchHttpClient for MockHttp {
        fn health(&mut self, _port: u16) -> Result<(), String> { Ok(()) }

        fn completion(&mut self, _port: u16, request: &BenchCompletionRequest) -> Result<BenchHttpResponse, String> {
            let mut state = self.state.lock().expect("mock http state");
            state.requests.push(request.clone());
            state.responses.pop_front().unwrap_or_else(|| Ok(response(timings(0, 1024))))
        }

        fn slot_action(&mut self, _port: u16, action: SlotAction, slot_dir: &Path, filename: &str) -> Result<SlotActionOutcome, String> {
            self.state.lock().expect("mock http state").slot_actions.push(action);
            match action {
                SlotAction::Save => {
                    std::fs::create_dir_all(slot_dir).map_err(|error| error.to_string())?;
                    std::fs::write(slot_dir.join(filename), b"snapshot").map_err(|error| error.to_string())?;
                    Ok(SlotActionOutcome::Saved)
                }
                SlotAction::Restore => Ok(SlotActionOutcome::Restored),
            }
        }
    }

    #[derive(Clone, Default)]
    struct MockSampler {
        samples: Arc<Mutex<VecDeque<MemorySample>>>,
    }

    impl BenchMemorySampler for MockSampler {
        fn sample(&mut self) -> MemorySample {
            self.samples.lock().expect("mock sampler").pop_front().unwrap_or_default()
        }
    }

    type MockRunner = PackBenchRunner<MockController, MockHttp, MockSampler>;

    fn mock_runner(
        data_dir: &Path,
        responses: Vec<Result<BenchHttpResponse, String>>,
        samples: Vec<MemorySample>,
    ) -> (MockRunner, Arc<Mutex<MockProcessState>>, Arc<Mutex<MockHttpState>>) {
        let process = Arc::new(Mutex::new(MockProcessState::default()));
        let http = Arc::new(Mutex::new(MockHttpState {
            responses: responses.into_iter().collect(),
            ..MockHttpState::default()
        }));
        let sampler = MockSampler { samples: Arc::new(Mutex::new(samples.into_iter().collect())) };
        let runner = PackBenchRunner::new(
            MockController { state: process.clone() },
            MockHttp { state: http.clone() },
            sampler,
            data_dir.to_path_buf(),
        );
        (runner, process, http)
    }

    fn run_mock(
        spec: BenchSpec,
        responses: Vec<Result<BenchHttpResponse, String>>,
        samples: Vec<MemorySample>,
    ) -> (BenchRecord, MockProcessState, MockHttpState, PathBuf) {
        let data_dir = temp_dir("state");
        let (mut runner, process, http) = mock_runner(&data_dir, responses, samples);
        let record = runner.run(spec).expect("mock benchmark");
        let process = process.lock().expect("mock process state").clone();
        let http = http.lock().expect("mock http state").clone();
        (record, process, http, data_dir)
    }

    #[test]
    fn unapproved_binary_is_rejected_before_process_start() {
        let data_dir = temp_dir("path-guard");
        let binary = data_dir.join("arbitrary.exe");
        let model = data_dir.join("model.gguf");
        std::fs::write(&binary, b"not an engine").expect("binary fixture");
        std::fs::write(&model, b"gguf fixture").expect("model fixture");
        let (mut runner, process, _) = mock_runner(&data_dir, Vec::new(), Vec::new());
        let request = BenchRunRequest {
            binary: binary.to_string_lossy().to_string(),
            model: model.to_string_lossy().to_string(),
            ..BenchRunRequest::default()
        };
        assert!(runner.run_request(request).is_err());
        assert_eq!(process.lock().expect("mock process state").starts, 0);
    }

    #[test]
    fn uncached_approved_binary_fails_before_process_start() {
        let release_root = temp_dir("release-root");
        let engine_dir = release_root.join("engine");
        let models_dir = release_root.join("models");
        std::fs::create_dir_all(&engine_dir).expect("engine dir");
        std::fs::create_dir_all(&models_dir).expect("models dir");
        let binary_name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
        let binary = engine_dir.join(binary_name);
        let model = models_dir.join("model.gguf");
        std::fs::write(&binary, b"new engine").expect("binary fixture");
        std::fs::write(&model, b"gguf fixture").expect("model fixture");
        let data_dir = temp_dir("uncached-data");
        let (mut runner, process, _) = mock_runner(&data_dir, Vec::new(), Vec::new());
        runner = runner.with_exe_dir(release_root);
        let request = BenchRunRequest {
            binary: binary.to_string_lossy().to_string(),
            model: model.to_string_lossy().to_string(),
            ..BenchRunRequest::default()
        };
        let error = runner.run_request(request).expect_err("uncached binary must be refused");
        assert!(error.contains("capabilities are not cached"));
        assert_eq!(process.lock().expect("mock process state").starts, 0);
    }

    #[test]
    fn cache_key_is_deterministic_and_excludes_dynamic_moe_occupancy() {
        let spec = fixture_spec();
        let first = spec.benchmark_key();
        let mut changed = spec.clone();
        changed.moe_cache_mib = 999_999;
        assert_eq!(first, changed.benchmark_key());
        assert_eq!(first.cache_key().expect("key"), changed.benchmark_key().cache_key().expect("key"));
        let encoded = serde_json::to_value(&first).expect("key JSON");
        assert!(encoded.get("moe_cache_mib").is_none());
    }

    #[test]
    fn cache_schema_invalidation_and_atomic_save_load() {
        let dir = temp_dir("cache");
        let path = dir.join("engines").join("benchmark.json");
        let actual = cache_storage_path(&path);
        std::fs::create_dir_all(actual.parent().expect("cache parent")).expect("cache parent dir");
        std::fs::write(&actual, json!({ "schema_version": 0, "records": {}, "disk_restore": {} }).to_string())
            .expect("old cache fixture");
        let invalid = load_bench_cache(&path);
        assert_eq!(invalid.schema_version, BENCH_CACHE_SCHEMA_VERSION);
        assert!(invalid.records.is_empty());
        let mut cache = BenchCache::empty();
        cache.records.insert(String::from("key"), BenchRecord::default());
        packs::save_bench_cache(&dir, &cache).expect("atomic cache save");
        let loaded = load_bench_cache(&path);
        assert_eq!(loaded.schema_version, BENCH_CACHE_SCHEMA_VERSION);
        assert_eq!(loaded.records.len(), 1);
        let leftovers = std::fs::read_dir(actual.parent().expect("cache parent")).expect("cache dir").flatten()
            .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp."))
            .count();
        assert_eq!(leftovers, 0);
    }

    #[test]
    fn parallel_cache_saves_use_isolated_thread_paths() {
        let dir = temp_dir("parallel-cache");
        let path = dir.join("benchmark.json");
        let handles: Vec<_> = (0..4).map(|index| {
            let path = path.clone();
            std::thread::spawn(move || {
                let mut cache = BenchCache::empty();
                cache.records.insert(format!("key-{index}"), BenchRecord::default());
                save_bench_cache(&path, &cache).expect("thread cache save");
                assert_eq!(load_bench_cache(&path).records.len(), 1);
            })
        }).collect();
        for handle in handles { handle.join().expect("cache thread"); }
    }

    #[test]
    fn argv_builder_covers_legacy_mid_modern_and_restore_rules() {
        let mut legacy = fixture_spec();
        legacy.capabilities = CapabilitySet::from_help_and_version(
            "-m FILE\n--host HOST\n--port PORT\n-np N\n-t N\n-c N\n-b N\n-ub N\n--mmap\n--mlock\n--no-mmap\n--checkpoint-every-n-tokens N\n",
            "llama-server: version b10100",
        );
        legacy.key.load_mode = String::from("mlock");
        let built = build_benchmark_argv(&legacy, BenchPhase::Warm, 27000, Path::new("slots")).expect("legacy argv");
        assert!(built.args.iter().any(|arg| arg == "--mlock"));
        assert!(built.args.iter().any(|arg| arg == "--checkpoint-every-n-tokens"));
        assert!(!built.args.iter().any(|arg| arg == "--cache-disk" || arg == "-fit"));

        let mut mid = fixture_spec();
        mid.capabilities = CapabilitySet::from_help_and_version(
            "-m FILE\n--host HOST\n--port PORT\n-np N\n-t N\n-c N\n-b N\n-ub N\n-lm MODE\n--checkpoint-every-n-tokens N\n",
            "llama-server: version b10120",
        );
        mid.key.load_mode = String::from("mlock");
        mid.key.spec_mode = String::from("mtp");
        let built = build_benchmark_argv(&mid, BenchPhase::Warm, 27000, Path::new("slots")).expect("mid argv");
        assert!(built.args.windows(2).any(|pair| pair[0] == "-lm" && pair[1] == "mlock"));
        assert!(built.warnings.iter().any(|warning| warning.contains("mmap alias")));
        assert!(built.warnings.iter().any(|warning| warning.contains("b11669")));

        let mut modern = fixture_spec();
        let slot = std::env::temp_dir().join("unstrata-bench-ascii");
        let built = build_benchmark_argv(&modern, BenchPhase::Disk, 27000, &slot).expect("modern disk argv");
        assert_eq!(built.args.iter().filter(|arg| *arg == "-fit").count(), 1);
        assert!(!built.args.iter().any(|arg| arg == "--cache-disk"));
        assert!(built.args.windows(2).any(|pair| pair[0] == "--cache-ram" && pair[1] == "0"));
        assert!(built.args.windows(2).any(|pair| pair[0] == "--ctx-checkpoints" && pair[1] == "8"));
        assert!(built.args.windows(2).any(|pair| pair[0] == "--slot-save-path"));
        assert!(built.args.windows(2).any(|pair| pair[0] == "--model" && pair[1] == "model.gguf"));
        assert!(built.args.windows(2).any(|pair| pair[0] == "--ctx-size" && pair[1] == "8192"));
        assert!(built.args.windows(2).any(|pair| pair[0] == "-ngl" && pair[1] == "999"));
        modern.key.ctx_checkpoints = 0;
        assert!(build_benchmark_argv(&modern, BenchPhase::Disk, 27000, &slot).is_err());
    }

    #[test]
    fn telemetry_parsers_keep_each_usage_format_separate() {
        let llama = parse_bench_telemetry(&timings(128, 896));
        assert_eq!(llama.format, BenchTelemetryFormat::LlamaTimings);
        assert_eq!(llama.cache_n, Some(128));
        assert_eq!(llama.total_input_tokens, Some(1024));
        assert_eq!(llama.uncached_input_tokens, Some(896));

        let llama_restore = parse_bench_telemetry(&timings(1007, 19));
        assert_eq!(llama_restore.cache_n, Some(1007));
        assert_eq!(llama_restore.total_input_tokens, Some(1026));
        assert_eq!(llama_restore.uncached_input_tokens, Some(19));

        let openai = parse_bench_telemetry(&json!({
            "usage": {
                "prompt_tokens": 1024,
                "completion_tokens": 32,
                "prompt_tokens_details": { "cached_tokens": 128 }
            }
        }));
        assert_eq!(openai.format, BenchTelemetryFormat::OpenAiUsage);
        assert_eq!(openai.cache_n, Some(128));
        assert_eq!(openai.total_input_tokens, Some(1024), "cached tokens are inside prompt_tokens");
        assert_eq!(openai.uncached_input_tokens, Some(896));

        let anthropic = parse_bench_telemetry(&json!({
            "usage": {
                "input_tokens": 800,
                "cache_read_input_tokens": 128,
                "cache_creation_input_tokens": 72,
                "output_tokens": 32
            }
        }));
        assert_eq!(anthropic.format, BenchTelemetryFormat::AnthropicUsage);
        assert_eq!(anthropic.cache_n, Some(128));
        assert_eq!(anthropic.total_input_tokens, Some(1000), "Anthropic cache_read is separate from input_tokens");
        assert_eq!(anthropic.uncached_input_tokens, Some(872));
    }

    #[test]
    fn ssd_economics_rejects_tiny_chats_and_unknown_rates() {
        assert!(!should_use_disk_slot_cache(400, Some(1000.0), 1, 0));
        assert!(should_use_disk_slot_cache(8192, Some(1000.0), 250, 50));
        assert!(!should_use_disk_slot_cache(8192, None, 250, 50));
    }

    #[test]
    fn mocked_happy_path_restarts_and_captures_four_metrics() {
        let responses = vec![
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(1024, 0))),
        ];
        let samples = vec![
            sample(100, 1000, 500, None),
            sample(200, 2000, 600, None),
            sample(300, 3000, 700, None),
            sample(400, 4000, 800, Some(25)),
        ];
        let (record, process, http, data_dir) = run_mock(fixture_spec(), responses, samples);
        assert!(matches!(record.metrics.disk_restore, DiskRestoreVerdict::Compatible { .. }));
        assert_eq!(process.starts, 3, "warm, save, and fresh restore processes");
        assert_eq!(process.stops, 3, "every process is stopped and reaped");
        assert_eq!(http.slot_actions, vec![SlotAction::Save, SlotAction::Restore]);
        assert_eq!(record.metrics.memory.peak_vram_mib, Some(400));
        assert_eq!(record.metrics.memory.peak_host_ram_mib, Some(4000));
        assert_eq!(record.metrics.memory.peak_commit_mib, Some(800));
        assert_eq!(record.metrics.memory.series_turns, 2);
        assert!(record.metrics.memory.spill_detected);
        assert_eq!(record.metrics.cold_prefill_tok_s, Some(1000.0));
        assert_eq!(record.metrics.decode_tok_s, Some(100.0));
        let run_dir = data_dir.join("engines").join("pack_bench_runs").join(format!("{}-1", std::process::id()));
        assert!(!run_dir.join("slots").exists(), "temporary slot files are removed");
        assert_eq!(packs::load_bench_cache(&data_dir).records.len(), 1);
        let compatibility = packs::disk_restore_compatibility(&data_dir, "binary-sha", "test-arch").expect("restore index");
        assert!(compatibility.reusable);
    }

    #[test]
    fn disk_measurement_runs_even_when_ssd_economics_advises_no() {
        let mut spec = fixture_spec();
        spec.min_net_savings_ms = u64::MAX;
        let responses = vec![
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(1024, 0))),
        ];
        let (record, process, _, _) = run_mock(spec, responses, vec![sample(1, 1, 1, None); 4]);
        assert_eq!(process.starts, 3, "economics must not suppress save/restart/restore");
        assert!(matches!(record.metrics.disk_restore, DiskRestoreVerdict::Compatible { .. }));
        assert!(record.warnings.iter().any(|warning| warning.contains("SSD economics advisory")));
    }

    #[test]
    fn mocked_zero_reuse_is_incompatible_but_missing_telemetry_is_inconclusive() {
        let responses = vec![
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
        ];
        let (record, process, _, _) = run_mock(fixture_spec(), responses, vec![sample(1, 1, 1, None); 4]);
        assert!(matches!(
            record.metrics.disk_restore,
            DiskRestoreVerdict::IncompatibleZeroReuse { observed_cache_n: 0, .. }
        ));
        assert_eq!(process.starts, 3);
        assert_eq!(process.stops, 3);

        let responses = vec![
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(timings(0, 1024))),
            Ok(response(json!({}))),
        ];
        let (record, _, _, _) = run_mock(fixture_spec(), responses, vec![sample(1, 1, 1, None); 4]);
        assert!(matches!(record.metrics.disk_restore, DiskRestoreVerdict::Inconclusive { .. }));
    }

    #[test]
    fn mocked_non_thinking_probe_detects_empty_think_prefix_reset() {
        let mut spec = fixture_spec();
        spec.key.ctx_checkpoints = 0;
        spec.series_turns = 0;
        spec.non_thinking_probe = true;
        let first = json!({
            "choices": [{ "message": { "content": "<think></think>" } }],
            "timings": { "cache_n": 100, "prompt_n": 1024, "predicted_n": 1 }
        });
        let second = json!({
            "choices": [{ "message": { "content": "answer" } }],
            "timings": { "cache_n": 0, "prompt_n": 1024, "predicted_n": 1 }
        });
        let responses = vec![Ok(response(timings(100, 1024))), Ok(response(first)), Ok(response(second))];
        let (record, process, http, _) = run_mock(spec, responses, vec![sample(1, 1, 1, None); 1]);
        let check = record.metrics.non_thinking_prefix_check.expect("non-thinking result");
        assert_eq!(check.turns, 2);
        assert!(check.stripped_empty_think);
        assert!(check.prefix_reset_detected);
        assert_eq!(process.starts, 1);
        assert_eq!(process.stops, 1);
        assert_eq!(http.requests.len(), 3);
        assert!(http.requests.iter().skip(1).all(|request| !request.enable_thinking));
    }

    #[test]
    fn sweep_matrix_is_bounded_and_zero_checkpoint_rows_stay_warm_only() {
        let specs = build_sweep_specs(&fixture_spec(), 8, 16);
        assert!(!specs.is_empty());
        assert!(specs.len() <= MAX_SWEEP_RUNS);
        assert!(specs.iter().any(|spec| spec.key.threads == 8 && spec.key.threads_batch == 16));
        assert!(specs.iter().any(|spec| spec.key.threads == 16 && spec.key.threads_batch == 16));
        assert!(specs.iter().any(|spec| spec.key.load_mode == "dio"));
        assert!(specs.iter().any(|spec| spec.key.ctx_checkpoints == 0));
        assert!(specs.iter().filter(|spec| spec.key.ctx_checkpoints > 0).all(|spec| spec.prompt_tokens >= MIN_DISK_PROMPT_TOKENS));
    }

    #[test]
    fn windows_tdr_reader_is_safe_and_default_is_two_seconds() {
        let default = WindowsTdrStatus::default();
        assert_eq!(default.tdr_delay_ms, 2000);
        assert_eq!(default.tdr_level, 3, "TdrLevelRecover is the effective default");
        assert!(default.summary().contains("2000 ms"));
        let _ = crate::win::read_windows_tdr_status();
        let note = crate::engine::death_note("", None, 123);
        assert!(note.contains("windows TDR diagnostics"));
    }

    #[test]
    fn batch2a2_request_bounds_reject_extreme_values_and_accept_high_ctx() {
        let mut request = BenchRunRequest::default();
        request.series_turns = MAX_BENCH_SERIES_TURNS + 1;
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.prompt_tokens = MAX_BENCH_PROMPT_TOKENS + 1;
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.ctx_size = Some(MAX_BENCH_CTX_SIZE + 1);
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.threads = Some(MAX_BENCH_THREADS + 1);
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.ctx_checkpoints = Some(MAX_BENCH_CTX_CHECKPOINTS + 1);
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.moe_cache_mib = MAX_BENCH_MOE_CACHE_MIB + 1;
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.estimated_restore_ms = MAX_BENCH_DURATION_MS + 1;
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.min_net_savings_ms = u64::MAX;
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.key = Some(BenchKey {
            binary_sha256: String::from("../escape"),
            ..BenchKey::defaults()
        });
        assert!(validate_bench_run_request(&request).is_err());
        request = BenchRunRequest::default();
        request.key = Some(BenchKey {
            cache_type_k: String::from("f16 --evil"),
            ..BenchKey::defaults()
        });
        assert!(validate_bench_run_request(&request).is_err());

        request = BenchRunRequest::default();
        request.series_turns = MAX_BENCH_SERIES_TURNS;
        request.prompt_tokens = MAX_BENCH_PROMPT_TOKENS;
        request.ctx_size = Some(MAX_BENCH_CTX_SIZE);
        request.threads = Some(MAX_BENCH_THREADS);
        request.ctx_checkpoints = Some(MAX_BENCH_CTX_CHECKPOINTS);
        request.moe_cache_mib = MAX_BENCH_MOE_CACHE_MIB;
        request.estimated_restore_ms = MAX_BENCH_DURATION_MS;
        request.min_net_savings_ms = MAX_BENCH_DURATION_MS;
        assert!(validate_bench_run_request(&request).is_ok());
        request = BenchRunRequest::default();
        request.series_turns = 0;
        request.prompt_tokens = 0;
        request.ctx_size = Some(0);
        request.threads = Some(0);
        request.ctx_checkpoints = Some(0);
        assert!(validate_bench_run_request(&request).is_ok());
    }

    #[test]
    fn batch2a2_deterministic_prompt_is_bounded_and_exact() {
        for target in [1u32, 2, 3, 4, 1024, MAX_BENCH_PROMPT_TOKENS] {
            let prompt = deterministic_prompt(target);
            assert_eq!(prompt_token_count(&prompt), target);
        }
        assert_eq!(deterministic_prompt(4), "benchmark token benchmark token ");
        assert_eq!(deterministic_prompt(1), "benchmark ");
        let small = deterministic_prompt(1024);
        let large = deterministic_prompt(MAX_BENCH_PROMPT_TOKENS);
        assert_eq!(large.len(), small.len() * 64);
        assert_eq!(prompt_token_count(&deterministic_prompt(u32::MAX)), MAX_BENCH_PROMPT_TOKENS);
    }

    #[test]
    fn batch2a2_argv_rejects_untrusted_modes_and_flags() {
        let slot = Path::new("slots");
        let mut spec = fixture_spec();
        spec.key.spec_mode = String::from("--evil");
        assert!(build_benchmark_argv(&spec, BenchPhase::Warm, 27000, slot).is_err());
        spec = fixture_spec();
        spec.key.cache_type_k = String::from("f16 --evil");
        assert!(build_benchmark_argv(&spec, BenchPhase::Warm, 27000, slot).is_err());
        spec = fixture_spec();
        spec.capabilities.checkpoint_min_step_flag = Some(String::from("--evil"));
        assert!(build_benchmark_argv(&spec, BenchPhase::Warm, 27000, slot).is_err());
        spec = fixture_spec();
        spec.key.spec_mode = String::from("mtp+ngram-mod");
        spec.key.cache_type_k = String::from("Q4_0");
        let built = build_benchmark_argv(&spec, BenchPhase::Warm, 27000, slot).expect("valid argv");
        assert!(built.args.windows(2).any(|pair| {
            pair[0] == "--spec-type" && pair[1] == "draft-mtp,ngram-mod"
        }));
        assert!(built.args.windows(2).any(|pair| pair[0] == "-ctk" && pair[1] == "q4_0"));
    }

    #[test]
    fn batch2a2_http_evidence_ignores_spoofed_capabilities_and_arch() {
        let mut request = BenchRunRequest::default();
        request.capabilities = CapabilitySet {
            flags: vec![String::from("--evil")],
            ..CapabilitySet::default()
        };
        request.model_arch = String::from("../spoof");
        let cached = modern_capabilities();
        let (capabilities, arch) = sanitize_http_evidence(&request, Some(cached.clone()), "scanned-arch")
            .expect("scanned evidence wins");
        assert_eq!(capabilities, cached);
        assert_eq!(arch, "scanned-arch");
        request.model_arch = String::from("ui-arch");
        let (_, arch) = sanitize_http_evidence(&request, Some(cached.clone()), "")
            .expect("sanitized UI fallback");
        assert_eq!(arch, "ui-arch");
        request.model_arch = String::from("../spoof");
        assert!(sanitize_http_evidence(&request, Some(cached.clone()), "").is_err());
        assert!(sanitize_http_evidence(&request, None, "scanned-arch").is_err());
    }

    #[test]
    fn batch2a2_confined_shards_accept_valid_and_reject_escaping() {
        let root = temp_dir("batch2a2-shards");
        let data = root.join("data");
        let models = root.join("models");
        std::fs::create_dir_all(&data).expect("data dir");
        std::fs::create_dir_all(&models).expect("models dir");
        let bytes = crate::engine::bench_synthetic::synthetic_gguf("test-arch", 1, 1, 64);
        let first = models.join("pack-00001-of-00002.gguf");
        let second = models.join("pack-00002-of-00002.gguf");
        std::fs::write(&first, &bytes).expect("first shard");
        std::fs::write(&second, &bytes).expect("second shard");
        let scan = scan_bench_model_confined(&first, &data).expect("confined shard group");
        assert_eq!(scan.as_ref().map(|scan| scan.arch.as_str()), Some("test-arch"));
        // A rejecting validator models an escaping sibling without a privileged symlink.
        let rejecting = |candidate: &Path| {
            if candidate == second.as_path() { None } else { Some(candidate.to_path_buf()) }
        };
        assert!(scan_bench_model_with_validator(&first, rejecting).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn batch2a2_sweep_bounds_are_capped() {
        let config = bounded_sweep_config(&modern_capabilities(), u32::MAX, u32::MAX);
        assert!(config.thread_pairs.iter().all(|(threads, batch)| {
            *threads <= MAX_BENCH_THREADS && *batch <= MAX_BENCH_THREADS
        }));
        assert_eq!(config.ctx_checkpoints, vec![0, 8, 16, 32]);
        let specs = build_sweep_specs(&fixture_spec(), u32::MAX, u32::MAX);
        assert!(specs.len() <= MAX_SWEEP_RUNS);
        assert!(specs.iter().all(|spec| {
            spec.key.threads <= MAX_BENCH_THREADS
                && spec.key.threads_batch <= MAX_BENCH_THREADS
                && spec.key.ctx_checkpoints <= MAX_BENCH_CTX_CHECKPOINTS
        }));
    }
}
