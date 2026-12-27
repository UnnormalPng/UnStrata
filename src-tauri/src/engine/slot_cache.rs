//! Stage 9.9: the NVMe context slot cache. A llama-server raised with `--slot-save-path` can write
//! its slot KV state to disk (`POST /slots/0?action=save`) and read it back
//! (`POST /slots/0?action=restore`), so a reloaded engine can warm straight into the conversation
//! instead of re-processing the whole prefix. This module owns the safety rails around that door:
//!
//! * every snapshot basename is keyed by `(model_sha + ctx + ctk + ctv + frame0 + session_id)`, so a
//!   model swap, a window change, a cache-type change, a Frame 0 policy change or a different chat
//!   can never restore a stale DeltaNet/KV state - the key simply does not match and nothing is
//!   restored;
//! * every basename is a flat name: no path separators, no parent hops, only the safe alphabet,
//!   checked before it ever rides a request;
//! * the cache folder carries a disk quota (default 8 GiB, configurable through the run config's
//!   `slot_cache_quota_mib`), enforced as a least-recently-used eviction so the NVMe never fills
//!   unboundedly.
//!
//! Std only plus the crate's own reqwest client; every save and restore is best effort - a cache
//! miss costs a warm-up, never a refusal.
use super::moe_plan::Sha256Stream;
use std::path::{Path, PathBuf};

/// The default disk quota for the slot cache folder: 8 GiB.
pub const DEFAULT_QUOTA_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// The run config key that names a custom quota, in MiB.
pub const QUOTA_CONFIG_KEY: &str = "slot_cache_quota_mib";
/// The folder under the resolved data dir where snapshots land.
pub const SLOT_CACHE_DIR: &str = "slot_cache";

/// The slot cache folder for one data dir. The data dir itself is the one `resolve_data_dir`
/// picked at boot - never a hardcoded release path.
pub fn slot_dir(data_dir: &Path) -> PathBuf {
    data_dir.join(SLOT_CACHE_DIR)
}

/// The configured disk quota in bytes: the run config's `slot_cache_quota_mib` when it names one,
/// the 8 GiB default otherwise. A config the folder cannot read keeps the default - a quota is a
/// ceiling on cache growth, never a reason to refuse anything.
pub fn quota_bytes(data_dir: &Path) -> u64 {
    let path = data_dir.join(crate::engine::RUN_CONFIG_FILE);
    if let Ok(text) = std::fs::read_to_string(&path) {
        let body = text.strip_prefix('\u{feff}').unwrap_or(text.as_str());
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
            if let Some(mib) = value[QUOTA_CONFIG_KEY].as_u64() {
                // Zero means "keep the default": a quota of 0 MiB would evict every snapshot on
                // every raise, which is not a choice anyone makes on purpose.
                if mib > 0 {
                    return mib.saturating_mul(1024 * 1024);
                }
            }
        }
    }
    DEFAULT_QUOTA_BYTES
}

/// One part of a snapshot key folded to the safe alphabet: every character outside
/// `[A-Za-z0-9_-]` becomes `_`. Dots are folded too, not kept: a part that could spell `..` is
/// the one shape a basename must never carry, so the fold is absolute rather than conditional.
fn sanitize_part(part: &str) -> String {
    let mut out = String::with_capacity(part.len());
    for ch in part.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    out
}

/// Whether a name is a flat basename: non-empty, only the safe alphabet, and no `..` hop.
pub fn is_flat_basename(name: &str) -> bool {
    if name.is_empty() || name.contains("..") {
        return false;
    }
    name.chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_')
}

/// The owner of slot 0 is a tuple, not just a session name: the Frame 0 hash is part of the KV
/// identity and must travel with the session through every handover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotOwner {
    pub session: String,
    pub frame0: String,
}

impl SlotOwner {
    pub fn new(session: &str, frame0: &str) -> Option<Self> {
        if session.trim().is_empty() || frame0.trim().is_empty() {
            None
        } else {
            Some(Self { session: session.to_string(), frame0: frame0.to_string() })
        }
    }
}

/// The effective snapshot identity captured from the actual launch argv. It is captured once at
/// launch and is never recomputed from a later, unapplied run_settings.json edit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchedSnapshotConfig {
    pub model_sha: String,
    pub context: u64,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub flash_attn: String,
    /// Identity inputs for the Pass 5B compatibility index and benchmark cache. Empty means unknown.
    pub binary_sha256: String,
    pub model_arch: String,
    pub model_fingerprint: String,
}

impl LaunchedSnapshotConfig {
    pub fn snapshot_key(&self, frame0: &str, session: &str) -> String {
        let cache_type_v = if self.flash_attn.eq_ignore_ascii_case("off") {
            "f16"
        } else {
            self.cache_type_v.as_str()
        };
        snapshot_key(
            self.model_sha.as_str(),
            self.context,
            self.cache_type_k.as_str(),
            cache_type_v,
            frame0,
            session,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotCacheAction {
    Save,
    Restore,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotCacheCompatibility {
    Compatible,
    IncompatibleZeroReuse,
    #[allow(dead_code)]
    Inconclusive,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotCacheDecision {
    Allow,
    SkipIncompatible,
    SkipSsdEconomics,
}

/// Pure Pass 5B policy. Unknown or inconclusive compatibility never bans a binary. SSD economics
/// applies only to saves; an unknown prompt size always allows the existing best-effort behavior.
pub struct SlotCachePolicy;

impl SlotCachePolicy {
    pub fn decide(
        action: SlotCacheAction,
        compatibility: SlotCacheCompatibility,
        prompt_tokens: Option<u32>,
        metrics: Option<&super::pack_bench::BenchMetrics>,
    ) -> SlotCacheDecision {
        if compatibility == SlotCacheCompatibility::IncompatibleZeroReuse {
            return SlotCacheDecision::SkipIncompatible;
        }
        if action != SlotCacheAction::Save {
            return SlotCacheDecision::Allow;
        }
        let Some(prompt_tokens) = prompt_tokens else {
            return SlotCacheDecision::Allow;
        };
        let measured = metrics.and_then(|metrics| {
            let rate = metrics
                .cold_prefill_tok_s
                .filter(|rate| rate.is_finite() && *rate > 0.0)?;
            let restore_ms = match &metrics.disk_restore {
                super::pack_bench::DiskRestoreVerdict::Compatible { restore_ms, .. } => *restore_ms,
                _ => return None,
            };
            Some((rate, restore_ms))
        });
        if let Some((rate, restore_ms)) = measured {
            if !super::pack_bench::should_use_disk_slot_cache(
                prompt_tokens,
                Some(rate),
                restore_ms,
                50,
            ) {
                return SlotCacheDecision::SkipSsdEconomics;
            }
        } else if prompt_tokens < super::pack_bench::MIN_DISK_PROMPT_TOKENS {
            return SlotCacheDecision::SkipSsdEconomics;
        }
        SlotCacheDecision::Allow
    }
}

pub fn compatibility_from_index(
    entry: Option<&super::pack_bench::DiskRestoreIndexEntry>,
) -> SlotCacheCompatibility {
    match entry {
        Some(entry) if entry.reusable => SlotCacheCompatibility::Compatible,
        Some(_) => SlotCacheCompatibility::IncompatibleZeroReuse,
        None => SlotCacheCompatibility::Unknown,
    }
}

static POLICY_SKIP_LOGGED: std::sync::LazyLock<
    std::sync::Mutex<std::collections::BTreeSet<(String, String)>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::BTreeSet::new()));

/// Emit one structured skip record per binary/architecture pair, not one record per request.
pub fn log_policy_skip(
    data_dir: &Path,
    binary_sha256: &str,
    model_arch: &str,
    action: SlotCacheAction,
    decision: SlotCacheDecision,
) {
    if decision == SlotCacheDecision::Allow
        || binary_sha256.is_empty()
        || model_arch.is_empty()
    {
        return;
    }
    let key = (binary_sha256.to_string(), model_arch.to_string());
    let inserted = POLICY_SKIP_LOGGED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key);
    if inserted {
        let action = match action {
            SlotCacheAction::Save => "save",
            SlotCacheAction::Restore => "restore",
        };
        let reason = match decision {
            SlotCacheDecision::SkipIncompatible => "IncompatibleZeroReuse",
            SlotCacheDecision::SkipSsdEconomics => "SSD economics",
            SlotCacheDecision::Allow => unreachable!(),
        };
        crate::log(
            data_dir,
            &format!("slot cache: skipped {action} for binary={binary_sha256} arch={model_arch}: {reason}\n"),
        );
    }
}

/// The snapshot basename for one `(model_sha, ctx, ctk, ctv, frame0, session_id)` tuple. Every
/// component is sanitized, so the result is always a flat basename no matter what the inputs carry.
/// Any change to any component produces a different key, which is exactly how a stale snapshot is
/// invalidated: the old key is never asked for again, and the quota eviction reclaims the file.
/// The `frame0` component is the hash of the policy-driven Frame 0 (the system directive, the tool
/// policy line, the skill index): a directive edit or a tool-policy flip changes the KV prefix, so
/// a snapshot taken under the old Frame 0 must never restore into the new one.
fn bounded_part(part: &str, max: usize) -> String {
    let sanitized = sanitize_part(part);
    if sanitized.len() > max {
        sanitized[..max].to_string()
    } else {
        sanitized
    }
}

pub fn snapshot_key(model_sha: &str, ctx: u64, ctk: &str, ctv: &str, frame0: &str, session_id: &str) -> String {
    // Every component is bounded: a long session id or cache-type string can never turn into a
    // Windows path-length regression. All slices are ASCII because sanitize_part is ASCII-only.
    format!(
        "{}-{}-{}-{}-{}-{}.bin",
        bounded_part(model_sha, 32),
        ctx,
        bounded_part(ctk, 16),
        bounded_part(ctv, 16),
        bounded_part(frame0, 16),
        bounded_part(session_id, 32)
    )
}

/// The shard-set prefix one llama.cpp splitter name carries: `model-00001-of-00003.gguf` answers
/// `Some("model-")`, a single-file weights name answers None. The index digits between the last
/// dash and `-of-` must be all digits, so a name that merely contains `-of-` never matches.
fn shard_prefix(file_name: &str) -> Option<String> {
    let stem = match file_name.rfind('.') {
        Some(dot) if dot > 0 => &file_name[..dot],
        _ => file_name,
    };
    let at = stem.find("-of-")?;
    let head = &stem[..at];
    let dash = head.rfind('-')?;
    let index = &head[dash + 1..];
    if index.is_empty() || !index.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(head[..dash + 1].to_string())
}

/// A bounded content fingerprint of one weights file: the file size, its last-write time and the
/// first and last megabyte of its bytes, folded through SHA-256. Hashing the whole shard set at
/// save time would stall the very unload it serves; this digest changes whenever the file is
/// replaced, appended or rewritten, which is the invalidation the snapshot key needs.
///
/// A named file that is one shard of a splitter set also folds every sibling shard's name, size and
/// write time into the digest - stat only, no byte reads. Without that fold the key covered the
/// named shard alone, and a set whose OTHER shard was replaced kept its old key: the snapshot would
/// restore KV state computed against weights the launch was no longer running.
pub fn model_fingerprint(path: &Path) -> String {
    let mut stream = Sha256Stream::new();
    let meta = std::fs::metadata(path).ok();
    match &meta {
        Some(m) => {
            stream.update(&m.len().to_le_bytes());
            if let Ok(modified) = m.modified() {
                let nanos = modified
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                stream.update(&nanos.to_le_bytes());
            }
        }
        None => stream.update(b"missing"),
    }
    const SAMPLE: usize = 1024 * 1024;
    // The sample is read through seeks, never through a whole-file read: a shard set is tens of
    // gigabytes, and pulling one into RAM at save time would stall (or kill) the very unload the
    // fingerprint serves. Head and tail megabytes plus the length and the write time are the
    // digest; a rewritten or replaced file changes all of them.
    if let Ok(mut file) = std::fs::File::open(path) {
        use std::io::{Read, Seek, SeekFrom};
        let mut head = vec![0u8; SAMPLE];
        let head_read = file.read(&mut head).unwrap_or(0);
        stream.update(&head[..head_read]);
        let len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if len > head_read as u64 {
            let tail_from = len.saturating_sub(SAMPLE as u64);
            if file.seek(SeekFrom::Start(tail_from)).is_ok() {
                let mut tail = vec![0u8; (len - tail_from) as usize];
                let tail_read = file.read(&mut tail).unwrap_or(0);
                stream.update(&tail[..tail_read]);
            }
        }
    }
    // The shard-set fold. Sorted before it rides the digest, so a directory enumeration order can
    // never move the key, and a non-shard name folds nothing: the single-file behaviour is exactly
    // what it always was.
    if let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) {
        if let Some(prefix) = shard_prefix(name) {
            let mut siblings: Vec<(String, u64, u64)> = Vec::new();
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let sibling = entry.path();
                    let Some(sib_name) = sibling.file_name().and_then(|n| n.to_str()).map(String::from) else {
                        continue;
                    };
                    if sib_name == name || !sib_name.starts_with(&prefix) {
                        continue;
                    }
                    if !sib_name.to_ascii_lowercase().ends_with(".gguf") {
                        continue;
                    }
                    let Ok(sib_meta) = entry.metadata() else { continue };
                    let nanos = sib_meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos() as u64)
                        .unwrap_or(0);
                    siblings.push((sib_name, sib_meta.len(), nanos));
                }
            }
            siblings.sort();
            for (sib_name, len, nanos) in siblings {
                stream.update(sib_name.as_bytes());
                stream.update(&len.to_le_bytes());
                stream.update(&nanos.to_le_bytes());
            }
        }
    }
    stream.finish_hex()
}

/// Fold the launch-time model fingerprint and the filtered effective-argv signature into one
/// launch identity. The signature excludes per-launch API keys, ports and slot paths, so those
/// operational details cannot drift a snapshot key while the effective model/KV config stays fixed.
#[allow(dead_code)]
pub fn launched_model_fingerprint(path: &Path, launch_signature: &str) -> String {
    let fingerprint = model_fingerprint(path);
    launched_model_fingerprint_from_fingerprint(&fingerprint, launch_signature)
}

/// Fold an already captured model fingerprint and the launch signature without reading the weights
/// twice. The snapshot key remains keyed by this combined identity.
pub fn launched_model_fingerprint_from_fingerprint(
    model_fingerprint: &str,
    launch_signature: &str,
) -> String {
    let mut stream = Sha256Stream::new();
    stream.update(model_fingerprint.as_bytes());
    stream.update(launch_signature.as_bytes());
    stream.finish_hex()
}

/// The least-recently-used eviction: walk the folder's `*.bin` files oldest-write first and delete
/// them until the folder fits the quota. Returns the bytes freed. A folder that already fits is
/// left exactly as it is.
pub fn enforce_quota(dir: &Path, quota_bytes: u64) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut files: Vec<(PathBuf, u64, std::time::SystemTime)> = Vec::new();
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("bin") {
            continue;
        }
        total = total.saturating_add(meta.len());
        let written = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        files.push((path, meta.len(), written));
    }
    if total <= quota_bytes {
        return 0;
    }
    // Oldest write first: the file written longest ago is the one least likely to be asked for.
    files.sort_by(|a, b| a.2.cmp(&b.2));
    let mut freed = 0u64;
    for (path, len, _) in files {
        if total.saturating_sub(freed) <= quota_bytes {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            freed = freed.saturating_add(len);
        }
    }
    freed
}

// ---------- slot-0 ownership: (session, Frame 0) whose KV the engine's slot 0 holds ----------

static SLOT_CLAIM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Default)]
struct SlotOwnerState {
    owner: Option<SlotOwner>,
    /// Last deterministic prompt size for the current owner, used only for save economics.
    prompt_tokens: Option<u32>,
}

static SLOT_OWNER_STATE: std::sync::LazyLock<std::sync::Mutex<SlotOwnerState>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(SlotOwnerState::default()));
static LAUNCHED_SNAPSHOT_CONFIG: std::sync::LazyLock<std::sync::Mutex<Option<LaunchedSnapshotConfig>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(None));

/// Bump the claim sequence and return the new value. Every ownership change - a dispatch claim's
/// handover, a teardown's clear, a restore watcher's owner set - moves it. The bump is made while
/// holding SLOT_OWNER_STATE so compare-and-set ownership installation is race-free with clear.
pub fn bump_slot_claim_seq() -> u64 {
    SLOT_CLAIM_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1
}

pub fn slot_claim_seq() -> u64 {
    SLOT_CLAIM_SEQ.load(std::sync::atomic::Ordering::SeqCst)
}

pub fn slot_owner() -> Option<SlotOwner> {
    SLOT_OWNER_STATE.lock().unwrap_or_else(|p| p.into_inner()).owner.clone()
}

/// The last prompt size recorded for the current owner. None is deliberately allowed by the policy.
#[cfg(test)]
pub fn slot_owner_prompt_tokens() -> Option<u32> {
    SLOT_OWNER_STATE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .prompt_tokens
}

pub fn slot_owner_prompt_tokens_for(session: &str, frame0: &str) -> Option<u32> {
    let state = SLOT_OWNER_STATE.lock().unwrap_or_else(|p| p.into_inner());
    state
        .owner
        .as_ref()
        .filter(|owner| {
            owner.session == session && owner.frame0 == frame0
        })
        .and_then(|_| state.prompt_tokens)
}

/// Record a prompt size only if the owner tuple still matches after an awaited handover.
pub fn record_slot_owner_prompt_tokens(session: &str, frame0: &str, prompt_tokens: Option<u32>) {
    let mut state = SLOT_OWNER_STATE.lock().unwrap_or_else(|p| p.into_inner());
    let matches = state.owner.as_ref().is_some_and(|owner| {
        owner.session == session && owner.frame0 == frame0
    });
    if matches {
        state.prompt_tokens = prompt_tokens;
    }
}

/// Compatibility view for callers that only need the session. New handovers use `slot_owner()` so
/// the Frame 0 component is never lost.
pub fn slot_owner_session() -> Option<String> {
    slot_owner().map(|owner| owner.session)
}

/// Frame 0 for the current owner only. A raise watcher uses the incoming Frame 0 as a fallback;
/// no per-session history survives a clear, so an old run cannot resurrect a stale key.
pub fn slot_owner_frame0_for(session: &str) -> Option<String> {
    SLOT_OWNER_STATE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .owner
        .as_ref()
        .filter(|owner| owner.session == session && !owner.frame0.is_empty())
        .map(|owner| owner.frame0.clone())
}

fn set_slot_owner_inner(state: &mut SlotOwnerState, id: &str, frame0: &str) {
    state.owner = Some(SlotOwner { session: id.to_string(), frame0: frame0.to_string() });
    state.prompt_tokens = None;
    bump_slot_claim_seq();
}

/// Record a fully valid owner tuple. Empty session/Frame 0 values never create a fast-path owner.
#[cfg(test)]
pub fn set_slot_owner(id: &str, frame0: &str) {
    if id.trim().is_empty() || frame0.trim().is_empty() {
        clear_slot_owner_session();
        return;
    }
    let mut state = SLOT_OWNER_STATE.lock().unwrap_or_else(|p| p.into_inner());
    set_slot_owner_inner(&mut state, id, frame0);
}

/// Install an owner only if no clear/claim has advanced the epoch while an await was in flight.
/// The sequence check and the owner write share one mutex, so stop cannot slip between them.
pub fn set_slot_owner_if_claim_seq(id: &str, frame0: &str, expected_seq: u64) -> bool {
    let Some(owner) = SlotOwner::new(id, frame0) else { return false };
    let mut state = SLOT_OWNER_STATE.lock().unwrap_or_else(|p| p.into_inner());
    if slot_claim_seq() != expected_seq {
        return false;
    }
    set_slot_owner_inner(&mut state, &owner.session, &owner.frame0);
    true
}

/// Invalidate slot-0 ownership. No per-session Frame 0 history is retained after this clear.
pub fn clear_slot_owner_session() {
    let mut state = SLOT_OWNER_STATE.lock().unwrap_or_else(|p| p.into_inner());
    state.owner = None;
    state.prompt_tokens = None;
    bump_slot_claim_seq();
}

pub fn set_launched_snapshot_config(config: LaunchedSnapshotConfig) {
    *LAUNCHED_SNAPSHOT_CONFIG.lock().unwrap_or_else(|p| p.into_inner()) = Some(config);
}

pub fn launched_snapshot_config() -> Option<LaunchedSnapshotConfig> {
    LAUNCHED_SNAPSHOT_CONFIG.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

pub fn clear_launched_snapshot_config() {
    *LAUNCHED_SNAPSHOT_CONFIG.lock().unwrap_or_else(|p| p.into_inner()) = None;
}

#[cfg(test)]
pub fn reset_slot_state_for_tests() {
    {
        let mut state = SLOT_OWNER_STATE.lock().unwrap_or_else(|p| p.into_inner());
        state.owner = None;
        state.prompt_tokens = None;
        bump_slot_claim_seq();
    }
    clear_launched_snapshot_config();
}

// ---------- the engine doors ----------

/// Ask the engine on `port` to write slot 0's KV state to `filename` inside the slot cache folder.
/// Best effort: the quota is enforced first so the folder never grows past it, and any failure
/// comes back as a reason sentence the caller logs - never a refusal of the unload it serves.
pub async fn save_snapshot_with_timeout(
    port: u16,
    dir: &Path,
    quota_bytes: u64,
    filename: &str,
    timeout: std::time::Duration,
) -> Result<(), String> {
    if !is_flat_basename(filename) {
        return Err(format!("the snapshot name {filename:?} is not a flat basename"));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("the slot cache folder could not be created: {e}"))?;
    enforce_quota(dir, quota_bytes);
    let url = format!("http://127.0.0.1:{port}/slots/0?action=save");
    let body = serde_json::json!({ "filename": filename }).to_string();
    let status = post_slot_action_status_with_timeout(&url, &body, timeout).await?;
    if status.is_success() {
        Ok(())
    } else {
        Err(format!("the engine answered {} on the slot door", status.as_u16()))
    }
}

pub async fn save_snapshot(port: u16, dir: &Path, quota_bytes: u64, filename: &str) -> Result<(), String> {
    // Handover saves are deliberately bounded to five seconds; restores keep the full 60 s budget.
    save_snapshot_with_timeout(port, dir, quota_bytes, filename, std::time::Duration::from_secs(5)).await
}

/// Restore outcomes. A cache miss or compatibility skip means no old KV will be restored; the
/// incoming turn can still own the fresh KV it is about to write. Transport errors are different:
/// they leave ownership unset so a later request can retry safely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreOutcome {
    Restored,
    CacheMiss,
    /// Compatibility policy refused the read; record the incoming owner without restoring.
    Skipped,
}

/// Ask the engine on `port` to read `filename` back into slot 0. `Ok(CacheMiss)` means either
/// there is no local snapshot or the engine answered 404; transport and other HTTP failures stay
/// errors so the caller never installs a false owner.
pub async fn restore_snapshot(port: u16, dir: &Path, filename: &str) -> Result<RestoreOutcome, String> {
    if !is_flat_basename(filename) {
        return Err(format!("the snapshot name {filename:?} is not a flat basename"));
    }
    if !dir.join(filename).is_file() {
        return Ok(RestoreOutcome::CacheMiss);
    }
    // The host's watch can report the tree up before the server has finished initializing its
    // slots, and a restore POST into a half-born server is how KV state turns into corruption.
    // The health probe is the gate: no health answer, no restore - the warm-up simply stands down.
    let health = format!("http://127.0.0.1:{port}/health");
    let probe = crate::api::loopback_probe_client().get(health).send().await;
    match probe {
        Ok(response) if response.status().is_success() => {}
        Ok(response) => return Err(format!("the engine is not ready yet (health answered {})", response.status().as_u16())),
        Err(e) => return Err(format!("the engine is not answering health yet: {e}")),
    }
    let url = format!("http://127.0.0.1:{port}/slots/0?action=restore");
    let body = serde_json::json!({ "filename": filename }).to_string();
    let status = post_slot_action_status(&url, &body).await?;
    if status.is_success() {
        Ok(RestoreOutcome::Restored)
    } else if status == reqwest::StatusCode::NOT_FOUND {
        Ok(RestoreOutcome::CacheMiss)
    } else {
        Err(format!("the engine answered {} on the slot door", status.as_u16()))
    }
}

/// One POST to a slot action door with the engine's own Bearer key, bounded by a 60 s ceiling: a
/// snapshot of a huge KV window is real work, but it must never pin the caller forever.
async fn post_slot_action_status_with_timeout(
    url: &str,
    body: &str,
    timeout: std::time::Duration,
) -> Result<reqwest::StatusCode, String> {
    let request = crate::api::loopback_slot_client()
        .post(url)
        .body(body.to_string())
        .timeout(timeout);
    let request = super::with_local_engine_auth(request);
    let response = request
        .send()
        .await
        .map_err(|e| format!("the engine on the slot door did not answer: {e}"))?;
    Ok(response.status())
}

async fn post_slot_action_status(url: &str, body: &str) -> Result<reqwest::StatusCode, String> {
    post_slot_action_status_with_timeout(url, body, crate::api::LOOPBACK_SLOT_TIMEOUT).await
}



#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn a_key_changes_when_any_component_changes_and_never_carries_a_separator() {
        let base = snapshot_key("abc123", 32768, "q8_0", "q8_0", "f0aa11", "chat-1");
        assert!(is_flat_basename(&base), "the key is a flat basename: {base}");
        assert_ne!(base, snapshot_key("abc124", 32768, "q8_0", "q8_0", "f0aa11", "chat-1"), "a model change invalidates");
        assert_ne!(base, snapshot_key("abc123", 65536, "q8_0", "q8_0", "f0aa11", "chat-1"), "a window change invalidates");
        assert_ne!(base, snapshot_key("abc123", 32768, "f16", "q8_0", "f0aa11", "chat-1"), "a K type change invalidates");
        assert_ne!(base, snapshot_key("abc123", 32768, "q8_0", "f16", "f0aa11", "chat-1"), "a V type change invalidates");
        assert_ne!(base, snapshot_key("abc123", 32768, "q8_0", "q8_0", "f0bb22", "chat-1"), "a Frame 0 change invalidates");
        assert_ne!(base, snapshot_key("abc123", 32768, "q8_0", "q8_0", "f0aa11", "chat-2"), "a session change invalidates");
        assert_eq!(base, snapshot_key("abc123", 32768, "q8_0", "q8_0", "f0aa11", "chat-1"), "the same tuple lands on the same key");
    }

    #[test]
    fn hostile_components_fold_flat_and_never_climb() {
        let key = snapshot_key("../../etc", u64::MAX, "../x", "a\\b", "../../f0", "..");
        assert!(is_flat_basename(&key), "the folded key is still flat: {key}");
        assert!(!key.contains('\\') && !key.contains('/') && !key.contains(".."), "no separator and no hop rides: {key}");
        let hostile = snapshot_key("m", 1, "k", "v", "f0/../x", "chat/../secret");
        assert!(is_flat_basename(&hostile), "the session fold is flat: {hostile}");
        assert!(!hostile.contains(".."), "the hop folded away: {hostile}");
    }

    #[test]
    fn the_flat_basename_check_refuses_every_shape_the_folder_must_never_see() {
        assert!(is_flat_basename("abc-123_x.y.bin"));
        assert!(!is_flat_basename(""));
        assert!(!is_flat_basename("../escape.bin"));
        assert!(!is_flat_basename("a/b.bin"));
        assert!(!is_flat_basename("a\\b.bin"));
        assert!(!is_flat_basename("C:x.bin"));
    }

    #[test]
    fn the_quota_evicts_the_least_recently_written_snapshots_first() {
        let dir = std::env::temp_dir().join(format!("unstrata-slot-quota-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the folder creates");
        // Three snapshots of 100 bytes each against a 150-byte quota: the two oldest must go,
        // leaving the newest alone inside the ceiling.
        let mut paths = Vec::new();
        for name in ["old.bin", "middle.bin", "new.bin"] {
            let path = dir.join(name);
            std::fs::write(&path, vec![7u8; 100]).expect("the snapshot writes");
            paths.push(path);
        }
        // Stagger the write times so the LRU order is unambiguous: old < middle < new.
        let base = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1000);
        for (i, path) in paths.iter().enumerate() {
            let f = std::fs::OpenOptions::new().write(true).open(path).expect("the file opens");
            f.set_modified(base + std::time::Duration::from_secs(i as u64)).expect("the time sets");
        }
        let freed = enforce_quota(&dir, 150);
        assert_eq!(freed, 200, "the two oldest snapshots pay for the quota");
        assert!(!dir.join("old.bin").exists(), "the oldest is gone");
        assert!(!dir.join("middle.bin").exists(), "the middle is gone");
        assert!(dir.join("new.bin").exists(), "the newest stays");
        // A folder that fits keeps everything.
        let freed2 = enforce_quota(&dir, 1000);
        assert_eq!(freed2, 0, "a folder inside the quota is left alone");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_fingerprint_changes_when_the_file_changes() {
        let dir = std::env::temp_dir().join(format!("unstrata-slot-fp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the folder creates");
        let path = dir.join("m.gguf");
        std::fs::write(&path, b"first").expect("the file writes");
        let first = model_fingerprint(&path);
        assert_eq!(first.len(), 64, "the fingerprint is a SHA-256 hex");
        std::fs::write(&path, b"second").expect("the file rewrites");
        let second = model_fingerprint(&path);
        assert_ne!(first, second, "a rewritten model invalidates the fingerprint");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A shard set is fingerprinted as a set: replacing a sibling shard that the launch never names
    /// must still change the key, or the snapshot would restore KV state against weights the engine
    /// is no longer running. A single-file name folds nothing, whatever sits beside it.
    #[test]
    fn a_replaced_sibling_shard_changes_the_fingerprint_and_a_lone_file_folds_nothing() {
        let dir = std::env::temp_dir().join(format!("unstrata-slot-shards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the folder creates");
        let first_shard = dir.join("m-00001-of-00002.gguf");
        let second_shard = dir.join("m-00002-of-00002.gguf");
        std::fs::write(&first_shard, b"shard one").expect("the first shard writes");
        std::fs::write(&second_shard, b"shard two").expect("the second shard writes");
        let before = model_fingerprint(&first_shard);
        // The sibling is replaced: different bytes, different length. The named shard never moved.
        std::fs::write(&second_shard, b"a completely different second shard").expect("the sibling rewrites");
        let after = model_fingerprint(&first_shard);
        assert_ne!(before, after, "a replaced sibling shard invalidates the key");
        // A file whose name carries no shard index folds no siblings at all.
        let lone = dir.join("model.gguf");
        std::fs::write(&lone, b"lone").expect("the lone file writes");
        let lone_before = model_fingerprint(&lone);
        std::fs::write(dir.join("model-extra.gguf"), b"beside").expect("a neighbour appears");
        let lone_after = model_fingerprint(&lone);
        assert_eq!(lone_before, lone_after, "a non-shard name ignores its neighbours");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn benchmark_metrics(rate: Option<f64>, restore_ms: u64) -> crate::engine::pack_bench::BenchMetrics {
        crate::engine::pack_bench::BenchMetrics {
            cold_prefill_tok_s: rate,
            disk_restore: crate::engine::pack_bench::DiskRestoreVerdict::Compatible {
                restored_cache_n: 1,
                prompt_tokens: 8192,
                save_ms: 1,
                restore_ms,
                snapshot_bytes: 1,
            },
            ..Default::default()
        }
    }

    #[test]
    fn compatibility_gate_skips_only_explicit_zero_reuse() {
        for action in [SlotCacheAction::Save, SlotCacheAction::Restore] {
            assert_eq!(
                SlotCachePolicy::decide(
                    action,
                    SlotCacheCompatibility::IncompatibleZeroReuse,
                    None,
                    None,
                ),
                SlotCacheDecision::SkipIncompatible
            );
        }
        for compatibility in [
            SlotCacheCompatibility::Compatible,
            SlotCacheCompatibility::Inconclusive,
            SlotCacheCompatibility::Unknown,
        ] {
            assert_eq!(
                SlotCachePolicy::decide(SlotCacheAction::Save, compatibility, Some(8192), None),
                SlotCacheDecision::Allow
            );
            assert_eq!(
                SlotCachePolicy::decide(SlotCacheAction::Restore, compatibility, None, None),
                SlotCacheDecision::Allow
            );
        }
    }

    #[test]
    fn ssd_economics_gate_is_save_only_and_conservative() {
        let fast = benchmark_metrics(Some(1000.0), 250);
        let slow = benchmark_metrics(Some(1000.0), 10_000);
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Save, SlotCacheCompatibility::Compatible, Some(8192), Some(&slow)),
            SlotCacheDecision::SkipSsdEconomics
        );
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Save, SlotCacheCompatibility::Compatible, Some(8192), Some(&fast)),
            SlotCacheDecision::Allow
        );
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Restore, SlotCacheCompatibility::Compatible, Some(8192), Some(&slow)),
            SlotCacheDecision::Allow
        );
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Save, SlotCacheCompatibility::Unknown, Some(400), None),
            SlotCacheDecision::SkipSsdEconomics
        );
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Save, SlotCacheCompatibility::Unknown, Some(400), Some(&fast)),
            SlotCacheDecision::SkipSsdEconomics
        );
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Save, SlotCacheCompatibility::Unknown, None, Some(&slow)),
            SlotCacheDecision::Allow
        );
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Save, SlotCacheCompatibility::Unknown, Some(8192), None),
            SlotCacheDecision::Allow
        );
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Save, SlotCacheCompatibility::Unknown, Some(8192), Some(&benchmark_metrics(None, 250))),
            SlotCacheDecision::Allow
        );
    }

    #[test]
    fn a_save_skip_does_not_change_owner_or_restore_policy() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _port_slot = crate::engine::PortSlotGuard::acquire();
        reset_slot_state_for_tests();
        set_slot_owner("A", "f0-a");
        record_slot_owner_prompt_tokens("A", "f0-a", Some(8192));
        let owner = slot_owner();
        let sequence = slot_claim_seq();
        let decision = SlotCachePolicy::decide(
            SlotCacheAction::Save,
            SlotCacheCompatibility::Compatible,
            slot_owner_prompt_tokens(),
            Some(&benchmark_metrics(Some(1000.0), 10_000)),
        );
        assert_eq!(decision, SlotCacheDecision::SkipSsdEconomics);
        assert_eq!(slot_owner(), owner);
        assert_eq!(slot_claim_seq(), sequence);
        assert_eq!(
            SlotCachePolicy::decide(SlotCacheAction::Restore, SlotCacheCompatibility::Compatible, None, None),
            SlotCacheDecision::Allow
        );
        reset_slot_state_for_tests();
    }

    #[test]
    fn prompt_tokens_are_isolated_by_exact_owner_tuple_and_cleared() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _port_slot = crate::engine::PortSlotGuard::acquire();
        reset_slot_state_for_tests();
        set_slot_owner("A", "f0-a");
        record_slot_owner_prompt_tokens("A", "f0-a", Some(32));
        assert_eq!(slot_owner_prompt_tokens_for("A", "f0-a"), Some(32));
        assert_eq!(slot_owner_prompt_tokens_for("A", "f0-other"), None);
        assert_eq!(slot_owner_prompt_tokens_for("B", "f0-a"), None);

        set_slot_owner("B", "f0-b");
        assert_eq!(slot_owner_prompt_tokens(), None);
        record_slot_owner_prompt_tokens("B", "f0-b", Some(8192));
        assert_eq!(slot_owner_prompt_tokens_for("B", "f0-b"), Some(8192));
        assert_eq!(slot_owner_prompt_tokens_for("A", "f0-a"), None);
        clear_slot_owner_session();
        assert_eq!(slot_owner_prompt_tokens_for("B", "f0-b"), None);
        reset_slot_state_for_tests();
    }
}