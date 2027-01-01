//! The engine lifecycle. This module is the only place that may raise a managed local engine, and
//! it raises exactly one - `llama-server.exe`, the llama.cpp HTTP server - from exactly one call:
//! `POST /api/engine/start`, which is the UI's Start Engine button.
//!
//! The law this module exists to enforce: the window never loads weights. Opening `unstrata.exe`
//! touches no port, spawns nothing and allocates nothing, because on this PC the resident engine
//! already holds ~23 GB and free RAM is a few hundred megabytes - an automatic load would page
//! through the PCIe bus and die.
//!
//! The raise is the direct llama-server spawn: the binary is resolved from the engine channels (or
//! the legacy flat `engine\llama-server.exe`), priced by [`budget`] against the card and the free
//! physical RAM, and spawned into a kill-on-close Job Object BEFORE it can page-lock weights.
//! `<claimed>` is the first free loopback port of the band that starts at 8080 - see
//! [`claim_engine_port`] - and every door in this release reads that same claim back through
//! [`engine_port`]. Closing the window closes the job handle and the whole tree dies at once.
//! The retired worker stack - the python server behind `uv run`, the pack binding, the owner pipe -
//! is gone with Stage 2C-3; the tombstones below name what was removed and where it lived.
use crate::hardware;
use crate::units::round1;
use crate::win::Job;
use serde_json::Value;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::sync::Arc;
/// The lifecycle now lives in four files: this one owns the launch plumbing, the process control and
/// the saved state; `gguf` reads a weights file's metadata; `budget` prices a launch and writes its
/// argv; `metrics` reads RAM, process liveness and the death notes. Nothing moved out of `engine.rs`
/// changed shape - every item stays reachable as `engine::X`, exactly as before.
mod budget;
mod direct_commit;
// Crate-visible (not just re-exports): the download path reads this module's block-layout table
// directly so the EOF gate and any future size arithmetic share ONE table, never a copy of it.
pub(crate) mod gguf;
mod metrics;
// The smart auto-matcher: it resolves the global thinking/loop preferences against the levels a
// specific model supports, returning the effective value for this session without ever mutating the
// stored preference. It is its own file because the clamping rule (downgrade, never upgrade; when
// every rung exceeds the preference, take the lowest) is the one decision the whole RUN SETTINGS
// screen depends on, and it must be pinned by a unit test without a model on disk.
pub mod matcher;
// The cloud engine updater: it pulls the channel binaries from GitHub Releases, validates them with
// two independent checks (byte count against the declared size, then SHA-256 against the release
// digest) and stages them into Release/engine/<channel>/ with a strict rollback to <channel>_prev/.
// It never touches Release/bin/ or anything outside the engine folder. It is public because the API
// registers its routes and reports its status.
// The old channel install/delete helpers remain as offline compatibility fixtures. Production
// installs and removals use engine::packs, so dead-code lint for this legacy module is intentional.
#[allow(dead_code)]
pub mod updater;
// Selective engine packs, cached capabilities and per-model engine bindings live beside the
// legacy channel resolver. The new store is under data_dir; Release remains read-only fallback.
pub mod packs;
// Offline-testable four-metric pack benchmark scaffold. It is never started at boot; the protected
// admin route and the explicitly ignored live harness are its only production entry points.
pub mod pack_bench;
// The MoE offload planner lives in its own file because it is the only reader that may price a
// mixture-of-experts artifact against the card: it probes the binary's flag page, walks a GGUF v3
// header without touching a weight byte, and turns both into one argv-safe plan. It is public because
// the router stage reads the same plan over `/api/engine/moe-plan` for the person's screen.
pub mod moe_plan;
// Speculative decoding (MTP) is its own file because one decision feeds three places: which mode a turn
// runs at, how the answer stream is cut at stop markers, and what a burst of rejected tool JSON costs.
// It is public so the router stage reads the same pick the engine launch uses.
pub mod mtp;
// Stage 2C-1: the mock replay hook. It is its own file because the mock raise is no longer a mode of
// the worker stack: `engineMode: "mock"` is raised here as an in-process OpenAI-compatible listener
// that replays a scripted completion, so startup, health polling and restart are verifiable without
// python, without `serve\server.py`, without `legacy.exe` and without a GGUF weight on disk.
pub mod mock;
// The self-test bench is its own file because it is the only code in this process that invents an
// artifact: it writes a synthetic header, tortures the frame splitter and paints synthetic rows, all
// inside %TEMP% and all inside two seconds. It is public because the UI asks for it over
// `POST /api/engine/self-test`, and it never reads a weights file, spawns the engine or asks the
// card for one allocation.
pub mod bench_synthetic;
// Which managed local engine this release is aiming at, and what that binary's own help page says it
// accepts. It is its own file because the answer is a decision layer, not a launch: it names kinds,
// reads a cached help page for capability tokens, picks a free port and builds the network argv. It
// is public because the status bodies report the kind and the launch path consumes the argv.
pub mod kind;
// The reply-language mask: it reads the vocabulary out of a GGUF header and turns it into the two
// token-id lists a `logit_bias` is built from. It is its own file because it is the only reader that
// decodes a token PIECE (byte-level BPE and SentencePiece spell differently), and because a mask
// built on guessed ids censors the wrong characters. It is public because the request path builds the
// outbound payload and a status door reports what the mask holds.
pub mod vocab_mask;
mod config;
pub use config::*;
mod plan;
pub use plan::*;
// Stage 9.9: the NVMe context slot cache. Its own file because the safety rails - the snapshot
// key, the flat basename check and the LRU quota - are the whole point of the feature: a stale
// DeltaNet/KV state restored into a different model or window is corruption, so every snapshot
// basename is keyed by (model_sha + ctx + ctk + ctv + session_id) and every save and restore is
// best effort behind those rails.
pub mod slot_cache;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod chaos;
// Stage 9.5b: the full production pipeline (real planner argv, real Win32 spawn, real Job Object,
// real TCP + SSE, clean teardown) driven against the external mock engine example target. The
// module is Windows-only: the pipeline it proves is the Win32 one.
#[cfg(all(test, windows))]
mod mock_pipeline;
// The engine port slot is a process-wide static, and the tests that touch it are not all clean: a
// launch path such as `start_guard` claims a loopback port and never releases it, so a leftover claim
// would let another test read a port the base would not report. This lock serializes every test that
// reads or writes the slot, and the RAII guard stands the slot back down on both ends, so each such
// test starts from a clean claim and leaves one behind. It keeps `cargo test` deterministic even while
// an external process holds 8080 (the hunt then lands on 8081 and would otherwise leak into the plan).
#[cfg(test)]
pub static PORT_SLOT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(test)]
pub struct PortSlotGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}
#[cfg(test)]
impl PortSlotGuard {
    pub fn acquire() -> Self {
        // This test-only mutex protects no production state. If a test panics, its Drop guard has
        // already reset the port slot, so reclaiming the empty mutex is safe and unmasks the next failure.
        let lock = PORT_SLOT_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        release_engine_port();
        PortSlotGuard { _lock: lock }
    }
}
#[cfg(test)]
impl Drop for PortSlotGuard {
    fn drop(&mut self) {
        release_engine_port();
    }
}
// The split keeps every name reachable as `engine::X`, exactly as it was in `engine.rs`. AUDIT2-T04:
// the `allow(unused_imports)` is gone, and what it hid is now named. The first block of each group is
// what a running app reads; the second is read only by tests, so it is built only under test - a
// re-export nothing in the shipped binary reaches is dead code with an import's face on it. Four names
// (`KvShape`, `ClipShape`, `engine_death_line`, `KvPlan`) were in neither group: nothing outside their
// own module ever read them, and they are gone.
pub use budget::{
    kv_cache_gib, kv_plan, launch_apply, launch_budget, parallel_slots,
    profile_reserve_gib, weights_gib, WORK_CAP_RATIO,
};

#[cfg(test)]
pub use budget::{
    auto_resident_budget_gib, commit_gate_fits, commit_headroom_guard, default_kv_format, kv_format_for, kv_preset,
    launch_budget_with, mmap_weight_soft_note, private_weight_charge_gib, BudgetReadings,
    required_private_commit_gib, resident_budget_now, resident_cap_gib,
    resident_ram_clamp_gib, vram_offload_cap_mib, vram_reserve_mib,
    OS_WEBVIEW2_HEADROOM_GIB, RESIDENT_PHYS_HEADROOM_GIB,
};

pub(crate) use budget::{kv_ladder_for_gpu, round2, resident_arg, vram_after_reserve, DEFAULT_SPEC_DRAFT};
// scan_model remains re-exported for test-only callers.
#[allow(unused_imports)]
pub use gguf::{weights_mode, weights_mode_of, scan_model, ModelScan, gguf_meta, gguf_meta_from_bytes, shard_group, quant_name_for_type, ple_inconsistency};

#[cfg(test)]
pub use gguf::{
    kv_bytes_per_element, kv_element_rates, resolve_kv_shape, rope_scale_arg,
};

pub use metrics::{
    death_note, health_death, launch_log_path, load_percent_of, log_tail,
    process_alive, process_exit_code, record_death_in_log, top_memory_processes, watch_ready_reason,
};

#[cfg(test)]
pub use metrics::{crash_words, detect_system_ram_gb, exit_words, parse_exit_code};

// The private numbers a test still checks by name: crate-internal, and only under test, so a
// release build never carries an import it does not use.
#[cfg(test)]
pub(crate) use budget::{
    apply_launch_budget, DEFAULT_SPEC_MIN_P, DRAFT_RESERVE_GIB, RESIDENT_MIN_GIB,
    shed_bloated_types,
};

#[cfg(test)]
pub(crate) use metrics::death_from_health_body;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
/// The kernel's handle number for an open file. Every child this release raises is given its stdio
/// by number, through PROC_THREAD_ATTRIBUTE_HANDLE_LIST, so the handle has to be read out here.
/// Off Windows there are no handle numbers and the handle-list spawn is refused.
#[cfg(target_os = "windows")]
fn file_handle(file: &std::fs::File) -> u64 {
    use std::os::windows::io::AsRawHandle;
    file.as_raw_handle() as usize as u64
}

#[cfg(not(target_os = "windows"))]
fn file_handle(_file: &std::fs::File) -> u64 {
    0
}

/// The per-launch API key for the local llama-server, and the private file that carries it to the
/// binary. The key is generated at launch and written under the data directory; the server reads it
/// through `--api-key-file` and every internal request from this process attaches it as a Bearer
/// header. The slot is `None` when no local engine is running (or the binary refused the flag), so
/// external mode and the worker path never leak the local key.
static ENGINE_API_KEY: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// The file name of the private key file under the data directory. A fixed name is safe because only
/// one engine runs at a time; a stale copy from a crashed launch is removed before a fresh one is
/// written.
pub const ENGINE_API_KEY_FILE: &str = "engine-api-key.txt";

/// Generate a per-launch API key: 32 bytes of OS cryptographic entropy, hex encoded. The entropy
/// comes from `BCryptGenRandom` (the system-preferred RNG in bcrypt.dll) through the shared
/// `os_random` helper - no randomness crate, and full OS entropy for the loopback-only token that is
/// rotated on every launch and deleted when the engine stops.
pub fn new_engine_api_key() -> String {
    let mut bytes = [0u8; 16];
    if crate::api::os_random(&mut bytes) {
        let mut out = String::with_capacity(32);
        for byte in bytes {
            out.push_str(&format!("{byte:02x}"));
        }
        return out;
    }
    // Fail closed: never substitute time, pid, or a counter for OS entropy.
    String::new()
}

/// The current Bearer header for the local engine, or `None` when there is no key to send.
pub fn engine_auth_header() -> Option<String> {
    ENGINE_API_KEY.lock().ok().and_then(|g| g.clone()).filter(|k| !k.is_empty()).map(|k| format!("Bearer {}", k))
}

/// Install the per-launch key, or clear it on stop.
pub fn set_engine_api_key(key: Option<String>) {
    if let Ok(mut g) = ENGINE_API_KEY.lock() {
        *g = key;
    }
}

/// Remove the per-launch API key file from the data directory and clear the in-memory slot. The
/// server reads the file only at startup, so this is safe once the engine is dead; it also makes a
/// stopped engine's token impossible to reuse.
pub fn clear_engine_api_key(data_dir: &Path) {
    let _ = std::fs::remove_file(data_dir.join(ENGINE_API_KEY_FILE));
    set_engine_api_key(None);
}

/// Attach the local engine's Bearer header to a request when a key is set. The header is only ever
/// attached to this app's own loopback port: in external mode the local key is never sent and the
/// external profile's own key rides instead (Stage 3B). The worker path never sets
/// the slot either; only a direct llama-server launch with `--api-key-file` does.
pub fn with_engine_auth(req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    if crate::api::external_mode() {
        // Stage 3B: an external provider may need its own key. The stored profile field wins; the
        // UNSTRATA_EXTERNAL_API_KEY environment variable is the fallback. The local key is never
        // sent to a foreign provider.
        if let Some(key) = external_key() {
            return req.header("authorization", format!("Bearer {key}"));
        }
        return req;
    }
    if let Some(h) = engine_auth_header() {
        return req.header("authorization", h);
    }
    req
}

/// Attach only this app's local engine Bearer header. Never attaches `external_key()`,
/// even when `external_mode()` is active or changes concurrently.
pub fn with_local_engine_auth(req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    if let Some(h) = engine_auth_header() {
        return req.header("authorization", h);
    }
    req
}

/// Removes the private key file and clears the in-memory slot when the launch ends, for any reason.
/// The guard stands up only when a key file was actually written, so a refused launch leaves nothing
/// behind.
struct ApiKeyFileGuard {
    path: PathBuf,
    active: bool,
}
impl Drop for ApiKeyFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
            set_engine_api_key(None);
        }
    }
}

/// The first port of the band this release raises its engine on: 8080. It is a starting point, not an
/// invariant. `claim_engine_port` walks up from here to the first loopback port nothing is holding, so a
/// machine where somebody else already owns 8080 still gets an engine of its own instead of a refusal.
/// The sentence this line used to carry - "It is never hunted, never moved, never adopted from somebody
/// else" - described a fixed port that turned a foreign listener into a dead launch. The hunt replaced
/// it; the refusal to adopt stays: a server this release did not raise is never driven as its own.
pub const ENGINE_PORT_BASE: u16 = 8080;
/// How far above [`ENGINE_PORT_BASE`] a launch may look for a free loopback port: 64 ports. The band is
/// narrow on purpose - a wide hunt would cross the ranges Windows hands out dynamically, and a port that
/// the OS later gives to another program would break a running engine.
pub const ENGINE_PORT_BAND_WIDTH: u16 = 64;

/// The base of the engine port band on this machine. `ENGINE_PORT_BASE` is the default; an operator who
/// already owns 8080 moves the whole band with `UNSTRATA_V2_ENGINE_PORT_BASE` instead of editing source,
/// which is what makes the band a stated policy of an open-source release rather than a fact baked into
/// it. A value that is not a usable port is ignored, and the default answers.
///
/// Step 7A put a person's own choice above both: the Models screen stores `enginePort` in
/// `data\ui_prefs.json`, and `compat/prefs.rs` hands the validated figure over through
/// [`set_preferred_engine_port`]. The check here is repeated rather than trusted - this function is
/// every door's reader, and the one port the base may never be is the port the UnStrata UI/API host
/// binds, whatever the environment or the file said. The choice applies when the tree is raised, so
/// changing it never disturbs a running engine.
pub fn engine_port_base() -> u16 {
    let pref = ENGINE_PORT_PREF.load(Ordering::Relaxed);
    if pref > 0 && pref != crate::api_port() && u32::from(pref) + u32::from(engine_port_band()) <= 65_536 {
        return pref;
    }
    static BASE: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *BASE.get_or_init(|| match std::env::var("UNSTRATA_V2_ENGINE_PORT_BASE") {
        Ok(raw) => match raw.trim().parse::<u32>() {
            // The band must stay inside the usable range and must not wrap past 65535, so a base is
            // only honoured when the whole band fits above it.
            Ok(v) if v >= 1 && v + engine_port_band() as u32 <= 65_536 => v as u16,
            _ => ENGINE_PORT_BASE,
        },
        Err(_) => ENGINE_PORT_BASE,
    })
}

/// The base the person chose on the Models screen (Step 7A), or 0 for "nobody chose - answer the
/// operator's base". One atomic slot: the write comes from the preference door, every read from
/// [`engine_port_base`], and a fresh choice takes effect on the next raise because an engine that is
/// already up holds its claim until it is released.
static ENGINE_PORT_PREF: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

/// Take the chosen base port. A port that names the UnStrata UI/API host's own port is refused here
/// as well as at the preference door - the collision rule lives with both halves - and a base whose
/// 64-port claim hunt would run past 65535 is refused too, standing the preference back down to the
/// shipped base rather than clamping a person's number into a different one.
pub fn set_preferred_engine_port(port: u16) {
    if port == 0 || port == crate::api_port() || u32::from(port) + u32::from(engine_port_band()) > 65_536 {
        ENGINE_PORT_PREF.store(0, Ordering::Relaxed);
        return;
    }
    ENGINE_PORT_PREF.store(port, Ordering::Relaxed);
}

/// The width of the engine port band: how many loopback ports a launch may hunt across.
/// `ENGINE_PORT_BAND_WIDTH` is the default, `UNSTRATA_V2_ENGINE_PORT_BAND` the operator's choice.
pub fn engine_port_band() -> u16 {
    static BAND: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *BAND.get_or_init(|| match std::env::var("UNSTRATA_V2_ENGINE_PORT_BAND") {
        Ok(raw) => match raw.trim().parse::<u32>() {
            Ok(v) if v >= 1 && v <= 256 => v as u16,
            _ => ENGINE_PORT_BAND_WIDTH,
        },
        Err(_) => ENGINE_PORT_BAND_WIDTH,
    })
}

/// The port this process claimed for its engine service. Zero means "nothing claimed yet", in which case
/// every reader answers the base of the band, so a status body printed before any launch still names a
/// real, single number rather than a different guess per door.
static ENGINE_PORT_SLOT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

/// The engine port this release raises, and talks to, on this machine. One read of one slot: the sidecar
/// file name, the worker's `--port`, the status bodies and the internal stream client all name the same
/// number because they all call this.
pub fn engine_port() -> u16 {
    let claimed = ENGINE_PORT_SLOT.load(Ordering::Relaxed);
    if claimed == 0 {
        engine_port_base()
    } else {
        claimed
    }
}

/// Take the first loopback port in the band that nothing is listening on, and remember it as this
/// process' engine port. A port already held is skipped, never adopted: the listener on it is somebody
/// else's process, and driving it would mean sending our keys and our weights path to a server this
/// release did not raise and cannot stop. If the whole band is held, the base is claimed so the launch
/// refusal can name a real port instead of inventing one.
/// Step 7A adds one rule to the hunt: the UnStrata UI/API host's own port is never a candidate. The
/// chosen base and the default band cannot reach it today, but a person is allowed to pick a base
/// whose band walks past :47931, and the hunt must step over it rather than collide with the page
/// that is already serving the window.
pub fn claim_engine_port() -> u16 {
    let base = engine_port_base();
    for offset in 0..engine_port_band() {
        let Some(port) = base.checked_add(offset) else {
            break;
        };
        if port == crate::api_port() {
            continue;
        }
        if !port_open(port) {
            ENGINE_PORT_SLOT.store(port, Ordering::Relaxed);
            return port;
        }
    }
    ENGINE_PORT_SLOT.store(base, Ordering::Relaxed);
    base
}

/// Stand the claim down when the service is stopped, so the next launch hunts for a free port again
/// instead of holding a number that is no longer ours.
pub fn release_engine_port() {
    ENGINE_PORT_SLOT.store(0, Ordering::Relaxed);
}

/// Test support: swap the claimed engine port so a runtime test can point every door that reads
/// the port at its own in-test mock listener. The swap is only ever made under
/// [`PORT_SLOT_LOCK`] - the queue every engine test joins - and a [`PortSlotGuard`] stands the
/// slot back down on both ends, so no test ever observes another test's claim.
#[cfg(test)]
pub fn set_engine_port_for_tests(port: u16) {
    ENGINE_PORT_SLOT.store(port, Ordering::Relaxed);
}

/// Test support: an empty `Running` the teardown contract can be driven against - a real (empty)
/// kill-on-close job, no child, no mock listener. [`stop`] ends it exactly as it ends a real
/// raise: the job closes in one kernel call and the ownership and generation moves land first.
#[cfg(test)]
pub fn running_for_test(data_dir: &Path) -> Running {
    Running {
        pid: 0,
        port: 0,
        launch_generation: next_launch_generation(),
        load_epoch: load_generation(),
        launch_stop_epoch: current_launch_stop_epoch(),
        load_invalidated: false,
        intentional_stop: new_launch_stop_token(),
        job: Job::create_kill_on_close().expect("an empty kill-on-close job is available"),
        owner_pipe: Mutex::new(None),
        mock: None,
        config_path: data_dir.join("engine_config_stop_test.json"),
        data_dir: data_dir.to_path_buf(),
        engine_path: data_dir.join("engine"),
        launcher: String::from("test"),
        signature: String::from("test-signature"),
        started_at_ms: 0,
        lazy: false,
        weights: false,
        profile: String::from("max"),
        slot_snapshot: None,
        model_gib: 0.0,
    }
}
/// What an IDLE service raise is charged above the OS reserve (D7-1). The facade is a python process of
/// a few tens of megabytes; two GiB is the room for it to answer, hold a request body and let this app
/// keep painting, and nothing more. The weights' floor is not charged here - `load_guard` charges it at
/// the moment the weights are asked for.
pub const IDLE_RAISE_MARGIN_GIB: f64 = 2.0;
/// The flags that name the weights. A config that names none is refused, never patched.
pub const MODEL_FLAGS: &[&str] = &["--native", "--ple-gguf", "--model"];
// Stage 2C-3: `NETWORK_FLAGS` is gone with `engine_args`. The worker that owned the address and
// the port is retired; the direct launch writes `--host`, `--port` and its API key itself, and a
// config can never carry them as user flags (`LOCKED_FLAGS` refuses the write).
/// Flags of the mock replay a legacy config may still carry (`--script / --script-cycle /
/// --script-delay`). Stage 2C-1 moved the replay into the standalone mock hook, so these words
/// never reach an engine argv; they stay in this list only so `launch_view` can report what a
/// worker-era config still carries.
pub const MOCK_FLAGS: &[&str] = &["--script", "--script-cycle", "--script-delay"];
/// The KV formats the engine THIS release ships accepts - `legacy.exe` help says
/// `--kv fp16|int8|q4_0|k8v4` and its parser refuses anything else with "legacy generate: --kv must be
/// fp16, int8, q4_0 or k8v4". `q8_0` is not one of them, so the UI must not offer it on this build.
/// This list is the FALLBACK, not the answer: the accepted set for a launch comes from the binary's own
/// help page (`kind::kv_types_of` through `budget::kv_types_at`), so a different engine binary is gated
/// and painted by the types it actually names instead of by the vocabulary of one build.
pub const KV_FORMATS: &[&str] = &["fp16", "int8", "q4_0", "k8v4"];
/// Every key `launch_apply` accepts. The refusal names this list, so a key the UI invents gets the
/// real set of controls instead of a vague "not supported"; presets are checked against it too.
/// Stage 2C-2: the launch controls are the native llama-server and moe_plan shape - `channel` plus
/// the model, memory and thread fields - beside the legacy keys the shipped UI still writes until
/// UI-2. The Legacy-only controls (`pack`, `--native`, the pack dir, the resident budget, the
/// expert profile, the legacy-vision pairing) are gone: a config left over from the worker era is
/// migrated by `migrate_legacy_launch_config`, never edited by a control that no longer exists.
pub const LAUNCH_KEYS: &[&str] = &[
    // ---- the native llama-server + moe_plan shape (Stage 2C-2) ----
    "channel",
    "model_path",
    "mmproj_path",
    "no_mmproj_offload",
    "ctx_size",
    "auto_ladder",
    "n_gpu_layers",
    "n_cpu_moe",
    "moe_cache_mib",
    "moe_cache_cpu_share",
    "threads",
    "flash_attn",
    "cache_type_k",
    "cache_type_v",
    "ubatch_size",
    "batch_size",
    "threads_batch",
    "slot_cache_quota_mib",
    "fit",
    // The load-mode / lazy-mode / speculative-decoding controls: the retired --no-mmap pin's modern
    // successor and the verified speculative block, each gated on the binary's own help page at launch.
    "load_mode",
    "lazy_mode",
    "spec_mode",
    "spec_draft_n_max",
    "spec_draft_p_min",
    "extra_args",
    // ---- the legacy keys the shipped UI still writes until UI-2 ----
    "thinkingBudget",
    "vramReserveMiB",
    "elasticExpertCache",
    "residentExperts",
    "idleUnloadS",
    "mtpDraftLayer",
    "specDraft",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "maxContext",
    "kv",
    "kvResident",
    "residentBudgetGiB",
    "promptCache",
    "expertCachePerLayer",
    "customArgs",
    "dropArgs",
    "customReset",
    // The keys the settings bundle writes. They are the same controls under different names, so a
    // bundle edit lands on a real engine argument instead of being dropped as "not a launch control".
    "ctx.length",
    "ctx.kvMode",
    "beginner.contextLength",
    "beginner.goal",
    "perf.threads",
    "perf.draft",
    "perf.draftDepth",
    "serve.workers",
    "headroom",
    // Stage 5A: the auto-load switch. The checkbox on the Models screen writes this key; the
    // lifecycle reader (`weights_at_start_in`) takes it as the first spelling of "weights at
    // start", so the switch and the reader can never disagree. Off by default: a person loads a
    // model, this release does not do it on their behalf.
    "autoLoad",
];
/// The context ceiling the UI may raise the engine to: 1 048 576 tokens, so a native one-million
/// window model can use the 1M preset. Nothing may default to it, and a config that asks for more is
/// refused with the number in it, never silently lowered. Safety stays where it always was: the
/// resident and commit gates price the window against this machine, and a window above the weights'
/// trained context rides the rope scale the GGUF scan already computes.
pub const MAX_CONTEXT_CEILING: f64 = 1_048_576.0;
/// The context ladder the screens offer. It is the engine's own ladder, not a binary one: 200 000
/// and 384 000 are windows this engine serves, and a ladder of powers of two would skip them.
pub const CONTEXT_LADDER: &[u64] = &[8_192, 32_768, 65_536, 131_072, 204_800, 262_144, 393_216, 524_288, 1_048_576];
/// The fallback context window when the run config names none: 262144 tokens.
/// At or above 65536 tokens, the automatic resident KV slice is capped at 32768
/// tokens unless a smaller explicit slice is requested; the remaining KV is
/// charged to system RAM/commit. Weight and expert placement is separately
/// bounded by measured VRAM and RAM, with file-backed data streamed from SSD/HDD
/// when it does not fit in memory.
pub const DEFAULT_CONTEXT_TOKENS: u64 = 262_144;
/// From this context up, the launch streams its KV instead of holding every token resident: the
/// resident window drops to [`KV_RESIDENT_AUTO_TOKENS`] unless the person asked for a smaller one.
pub const KV_STREAMING_CONTEXT: u64 = 65_536;
/// The resident KV window a long context earns by default. The rest of the window stays in RAM and
/// is read as the prompt grows; holding 524 288 tokens resident is what made the commit limit run out.
pub const KV_RESIDENT_AUTO_TOKENS: u64 = 32_768;
/// The commit headroom the launch gate leaves unclaimed: 4 GiB of the page file must stay free, so
/// Windows can still grow its own commit while the engine is page-locking experts.
pub const COMMIT_HEADROOM_GIB: f64 = 4.0;
/// CREATE_NO_WINDOW: the engine worker never shows a console.
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// The ceiling of a startup wait. Reading tens of gigabytes of weights and filling the expert slots
/// of every layer takes minutes on a slow drive; the worker's own log says the expert cache can
/// freeze the machine for 1-3 minutes. A 120 s ceiling declared a healthy load dead, so the wait now
/// covers a full 512 288-token raise: 900 s. Since the model-size-aware clock below exists this is
/// the release's absolute outer bound - no scaled deadline may outlast it - and the tests pin it.
pub const READY_TIMEOUT_SECS: u64 = 900;
/* ============================================================================
   Model-size-aware startup readiness.

   A fixed short ceiling declared a healthy multi-shard load dead: a 111.2 GiB GGUF set still
   reading its shards from NVMe was killed by the Job Object before it could answer 8080. The
   deadline therefore scales with the shard set itself: a 120 s base (the idle facade, the tokenizer
   and the first mmap pass) plus 2.0 s per GiB of model files, capped at 420 s so even a 110+ GiB
   load gets a full seven minutes and nobody waits an hour on a wedged worker. The watcher polls
   every 500 ms, so a child that exits early is still reported dead in under a second - the long
   ceiling only buys time from a process that is demonstrably still alive.
   ============================================================================ */
/// The base of the scaled readiness clock: 120 s for everything that is not the weights read.
pub const READY_BASE_SECS: u64 = 120;
/// The per-GiB allowance of the scaled readiness clock: 2.0 s per GiB of model files.
pub const READY_PER_GIB_SECS: f64 = 2.0;
/// The ceiling of the scaled readiness clock: 420 s, reached at 150 GiB and named for the
/// 110+ GiB multi-shard loads this release is asked to raise.
pub const READY_CEILING_SECS: u64 = 420;
/// The readiness deadline a launch of `total_model_gib` earns: [`READY_BASE_SECS`] plus
/// [`READY_PER_GIB_SECS`] per GiB, never below the base and never above [`READY_CEILING_SECS`].
/// A model size of 0 (nothing measured) keeps the base - the same clock the idle facade gets.
/// The scaled clock can never outlast the release's outer bound [`READY_TIMEOUT_SECS`].
pub fn startup_ready_timeout_secs(total_model_gib: f64) -> u64 {
    let gib = if total_model_gib.is_finite() { total_model_gib.max(0.0) } else { 0.0 };
    let scaled = READY_BASE_SECS as f64 + READY_PER_GIB_SECS * gib;
    (scaled.round() as u64).clamp(READY_BASE_SECS, READY_CEILING_SECS.min(READY_TIMEOUT_SECS))
}
/// A process holding more than this much memory is named in the refusal, so the reason is real.
const BIG_PROCESS_MB: u64 = 4_096;
static LAUNCH_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Manual Stop also cancels launches which have not been adopted yet. This epoch is deliberately
/// separate from LOAD_GENERATION: an ordinary stop/start inside a restart must not cancel itself.
static LAUNCH_STOP_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn current_launch_stop_epoch() -> u64 {
    LAUNCH_STOP_EPOCH.load(Ordering::SeqCst)
}

/// Invalidate pending raises and the current load epoch without waiting for the launch mutex.
pub fn cancel_pending_launches() -> u64 {
    let epoch = LAUNCH_STOP_EPOCH.fetch_add(1, Ordering::SeqCst) + 1;
    next_load_generation();
    epoch
}

pub(crate) fn next_launch_generation() -> u64 {
    LAUNCH_GENERATION.fetch_add(1, Ordering::SeqCst) + 1
}

pub(crate) fn launch_generation_is_current(generation: u64) -> bool {
    LAUNCH_GENERATION.load(Ordering::SeqCst) == generation
}

fn new_launch_stop_token() -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))
}

/// The engine this app raised and still owns. `None` means Stopped, which is the state the window
/// opens in and the state it returns to on close.
pub struct Running {
    pub pid: u32,
    /// The immutable loopback port bound for this launch. Readiness probes never read the mutable
    /// process-wide port slot after the launch has started.
    pub port: u16,
    /// Monotonic lifecycle generation captured by this launch's readiness watcher.
    pub launch_generation: u64,
    /// Load epoch this Running value belongs to. A fresh launch advances it; an old Running value
    /// must never clear the new launch's owner or launched snapshot configuration.
    load_epoch: u64,
    /// Manual-Stop epoch captured with this raise. Adoption checks it so a late spawn cannot
    /// resurrect an engine after the person pressed Stop.
    launch_stop_epoch: u64,
    /// Whether this value already invalidated its load epoch (normally through `stop`).
    load_invalidated: bool,
    /// Per-launch intentional-stop token; it is set before any teardown begins.
    pub intentional_stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub job: Job,
    /// The write end of the retired worker's stdin pipe. Stage 2C-3: the worker is gone, so every
    /// raise now carries `None` here; the field and the drop in `stop` stay because the `Running`
    /// contract is read by every door. The engine tree is ended by the job handle, never by a wait
    /// on the child.
    owner_pipe: Mutex<Option<OwnerPipe>>,
    /// Stage 2C-1: the in-process mock server this raise owns, when the run config said
    /// `engineMode: "mock"`. `None` for every real raise: the mock is a listener inside this
    /// process, not a worker tree, and stopping it is dropping the listener, not closing a job.
    mock: Option<mock::MockServer>,
    pub config_path: PathBuf,
    pub data_dir: PathBuf,
    pub engine_path: PathBuf,
    pub launcher: String,
    /// Deterministic fingerprint of THIS raise: normalized weights, resolved binary identity and
    /// effective profile/config/mmproj inputs. Ephemeral ports/keys and live memory readings are
    /// excluded, so Load can reuse an occupied engine without a false reload.
    pub signature: String,
    pub started_at_ms: u64,
    /// Whether this raise came up WITHOUT the weights (`--lazy`). The screens and the status note
    /// must say "server up, weights down" instead of claiming a load that never happened.
    pub lazy: bool,
    /// Whether this raise carries weights: `true` when the child was raised with `-m` (the weights
    /// are resident once the engine answers), `false` for the weightless service raise and the mock.
    /// The host's own fact about THIS tree - the status bodies read it, so `weightsLoaded` never
    /// depends on a probe the engine may not answer.
    pub weights: bool,
    /// The load profile this raise was made under: `max` raises the tree and releases EcoQoS,
    /// `background` lowers it and asks for the throttle. Read from the host's run file at launch, so
    /// a profile changed while the engine is up applies to the NEXT raise, not to this one.
    pub profile: String,
    /// Effective model/KV launch identity captured from this raise's final argv. Snapshot keys use
    /// this launched value, never a later raw run_settings.json edit.
    pub slot_snapshot: Option<slot_cache::LaunchedSnapshotConfig>,
    /// The size of the shard set this raise reads, in GiB. The readiness watcher scales its
    /// deadline with this number ([`startup_ready_timeout_secs`]); 0.0 means nothing was measured,
    /// which keeps the base clock.
    pub model_gib: f64,
}

impl Running {
    /// The file THIS raise's engine writes its own words to, which is where a death note must look.
    /// The worker path keeps `legacy.exe`'s stderr under `sidecar\`; the direct `llama-server` raise
    /// has no worker and was handed `engine_runtime.log` at its spawn, so the launcher decides.
    pub fn log_path(&self) -> PathBuf {
        launch_log_path(&self.data_dir, self.launcher.as_str())
    }

    pub fn launch_cancelled(&self) -> bool {
        self.launch_stop_epoch != current_launch_stop_epoch()
    }

    /// Stop a raise which was overtaken by a manual Stop before it could be adopted.
    pub fn stop_if_launch_cancelled(&mut self) -> bool {
        if !self.launch_cancelled() {
            return false;
        }
        stop(self);
        true
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // The supervisor takes a dead Running without calling stop. Drop is the final teardown
        // backstop for that path, but an old value replaced by a fresh launch must not clear the
        // fresh launch's state.
        if !self.load_invalidated && self.load_epoch == load_generation() {
            next_load_generation();
        }
    }
}

/// One raw handle this app owns and must close on drop. The worker's stdin pipe is handed to the
/// kernel by number, so it is kept as a number rather than as a std pipe.
pub struct OwnerPipe {
    handle: u64,
}

impl Drop for OwnerPipe {
    fn drop(&mut self) {
        crate::win::close_handle(self.handle);
    }
}

/// Where the engine stands right now. Every screen reads this and none of them may crash on it.
#[derive(Clone)]
pub struct Status {
    pub phase: &'static str,
    pub note: String,
    pub pid: u32,
    pub started_at_ms: u64,
    pub config: String,
    pub launcher: String,
    pub engine: String,
}

impl Status {
    pub fn stopped() -> Status {
        Status {
            phase: "Stopped",
            // No port number here: the service raises on the first free port of the band that
            // starts at the base, and the Models screen prints the claimed port from the host's
            // own answer. A sentence that wrote 8080 down lied on every machine where the band
            // had already moved.
            note: "No weights loaded. Press Start Engine on the Models screen to raise the engine.".into(),
            pid: 0,
            started_at_ms: 0,
            config: String::new(),
            launcher: String::new(),
            engine: String::new(),
        }
    }
    /// The engine's identity as the run config declares it: its mode and the model it names.
    /// A status with no config path answers with the shipped mode and an empty model id, so a
    /// stopped engine still reports a local engine rather than nothing.
    pub fn identity(&self) -> (String, String) {
        let cfg = if self.config.is_empty() {
            Value::Null
        } else {
            read_json(Path::new(&self.config))
        };
        // Stage 2C-3: the default mode word is the config's own vocabulary - "embedded", "mock" or
        // "external" - and a stopped engine with no config reads as the shipped embedded engine.
        let mode = cfg["engineMode"].as_str().unwrap_or("embedded").to_string();
        let mut model_id = cfg["model_name"].as_str().unwrap_or("").to_string();
        // The path the file-existence check prices: the legacy `--native` entry first, then
        // whatever the modern config names through `model_path` or the MODEL_FLAGS spellings. The
        // modern config carries no `model_name` at all, so the weights file's own name stands in
        // for the id there; the legacy shape rides the same code path unchanged.
        let named = cfg["args"]
            .as_array()
            .and_then(|args| {
                args.windows(2)
                    .find(|w| w[0].as_str() == Some("--native"))
                    .and_then(|w| w[1].as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
            })
            .or_else(|| config::model_path(&cfg))
            .unwrap_or_else(|| model_id.clone());
        if model_id.is_empty() && !named.is_empty() {
            model_id = Path::new(&named)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default();
        }
        // Stage 4A: a name this disk cannot back with a file is not a loaded model. A stale config
        // survives a swapped-out pack, so when the named file does not exist the identity answers
        // empty and every screen falls back to the clean "no model loaded" state instead of
        // painting a ghost. The mock engine names itself and has no weights, so it is exempt; an
        // external provider answers its own model list, so it is exempt too.
        let model_id = if mode == "mock" || mode == "external" || model_id.is_empty() {
            model_id
        } else if Path::new(&named).is_file() {
            model_id
        } else {
            String::new()
        };
        (mode, model_id)
    }
    pub fn payload(&self) -> Value {
        let (engine_mode, model_id) = self.identity();
        serde_json::json!({
            "status": self.phase,
            "running": self.phase == "Running",
            "port": engine_port(),
            "pid": self.pid,
            "note": String::from(self.note.as_str()),
            "startedAtMs": self.started_at_ms,
            "config": String::from(self.config.as_str()),
            "launcher": String::from(self.launcher.as_str()),
            "engine": String::from(self.engine.as_str()),
            // The engine is this release's own local llama-server, never a remote API: the UI keys
            // its hardware telemetry off these fields and would otherwise treat the model as external.
            "is_local": true,
            "provider": "local",
            "engine_mode": engine_mode,
            "model_id": model_id,
            "job": "JOB_OBJECT_LIMIT_KILL_ON_CLOSE | JOB_OBJECT_LIMIT_PRIORITY_CLASS (ABOVE_NORMAL)",
            // No lifecycle word here. A status body used to carry a hardcoded `autoLoad: false`, which
            // disagreed with `/api/health`, `/api/engine` and the plan on every machine whose run
            // config asked for weights at start; the status struct cannot read that config, so it no
            // longer claims to know the answer. A door that holds the config stamps the three words with
            // `payload_with`, from the one reader.
        })
    }

    /// The status body with `autoStart`, `autoLoad` and `lazyLoad` stamped on it by the door that owns
    /// the run config. Every route that answers a client with a status body goes through this, so the
    /// three words mean the same thing in every body on the machine.
    pub fn payload_with(&self, lifecycle: LifecycleFlags) -> Value {
        let mut body = self.payload();
        body["autoStart"] = Value::Bool(lifecycle.auto_start);
        body["autoLoad"] = Value::Bool(lifecycle.auto_load);
        body["lazyLoad"] = Value::Bool(lifecycle.lazy_load());
        body
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Everything the engine needs lives inside this release folder. The official Legacy's
/// `%LOCALAPPDATA%\Legacy` and `Documents\Legacy` are never read: no component scan, no PATH scan,
/// no socket of the official program. `<release>\engine` is the only source.
/// The managed local engine this release carries: an upstream `engine\llama-server.exe`, either in
/// the legacy flat location or in one of the channel folders. Stage 2C-3 removed the release's own
/// `legacy.exe` stack and its python API worker from the launch path: the upstream server is the
/// only engine this release raises. The official Legacy's `%LOCALAPPDATA%\Legacy` and
/// `Documents\Legacy` are never read: no component scan, no PATH scan, no socket of the official
/// program. `<release>\engine` is the only source.
///
/// Finding a binary is not the same as being able to raise it: a binary under `engine\` whose name
/// names no kind this release drives - the retired `legacy.exe`, a stray file - is never raised,
/// and the status bodies answer honestly about it instead of launching a worker contract it has
/// never heard of.
pub fn engine_exe(exe_dir: &Path) -> Option<PathBuf> {
    let upstream = exe_dir.join("engine").join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" });
    upstream.is_file().then_some(upstream)
}

/// The managed engine and its kind. This REPORTS what is on disk; the launch path raises it
/// directly. A binary whose stem names no kind this release drives answers None, so a retired
/// `legacy.exe` sitting in `engine\` is never mistaken for an engine.
pub fn managed_engine(exe_dir: &Path) -> Option<(PathBuf, kind::EngineKind)> {
    engine_exe(exe_dir).and_then(|exe| kind::kind_of(&exe).map(|found| (exe, found)))
}

// Package 3 retired `managed_kind_label`, the discovery-only reader: every status body now names the
// engine the launch path would actually raise - choice included - through `managed_kind_label_for`.
// A word printed from discovery alone could disagree with the binary the next start would raise, and
// two doors disagreeing about which engine this release carries is exactly what the old comment here
// warned against.

/* ============================================================================
   Package 3: the explicit engine choice. Stage 2C-3 pruned it to the one kind left.

   The choice lives in this release's own `data\engine_kind.json` - one small file, the same
   pattern `engine_backend.json` uses for embedded-vs-external. It used to decide between the
   release's own stack and the upstream server; the stack is gone, so the only choice left names
   the upstream server. A `legacy` word written by an older build is not a choice any more: it
   answers None, and `selected_engine` falls back to whatever llama-server is on this disk - the
   migration is the fallback itself, no rewrite of the file needed.
   ============================================================================ */

/// The file holding the explicit engine choice. Like every other saved state, it lives under `data`.
pub const ENGINE_KIND_FILE: &str = "engine_kind.json";

/// The engine labels the choice accepts, in the order the screen lists them. The literal is the very
/// word `EngineKind::label` returns - kind.rs pins it with a test, so this const cannot drift.
pub const ENGINE_KIND_CHOICES: [&str; 1] = ["llama-server"];

/// The explicit choice as written, when it names one of the kinds this release still drives. A word
/// the retired stack wrote - `legacy` - no file, a foreign word, a half-written JSON body - answers
/// None, which means the CHOICE does not decide and `selected_engine` answers from what is actually
/// on this disk.
pub fn engine_kind_choice(data_dir: &Path) -> Option<&'static str> {
    let read = read_json(&data_dir.join(ENGINE_KIND_FILE));
    let named = read["engine"].as_str()?;
    ENGINE_KIND_CHOICES.iter().copied().find(|held| *held == named)
}

/// The engine this release would actually raise: the llama-server binary the choice and the disk
/// agree on. With no choice written - or with a `legacy` word the retired stack left behind - a
/// release that carries a llama-server binary, in a channel folder or the legacy flat location,
/// raises it directly: no python worker, no proprietary run-config requirement. A choice naming a
/// binary the release does not have falls back to discovery rather than refusing every status body
/// - and the refusal belongs to the write path, which will not store a choice for a missing binary
/// in the first place.
pub fn selected_engine(exe_dir: &Path, data_dir: &Path) -> Option<(PathBuf, kind::EngineKind)> {
    if !packs::registry_is_readable(data_dir) {
        return None;
    }
    if let Some(exe) = packs::default_binary(data_dir) {
        return Some((exe, kind::EngineKind::LlamaServer));
    }
    if let Some(exe) = resolve_llama_server(exe_dir, data_dir, None) {
        return Some((exe, kind::EngineKind::LlamaServer));
    }
    managed_engine(exe_dir).or_else(|| {
        any_llama_server_on_disk(exe_dir, data_dir).map(|exe| (exe, kind::EngineKind::LlamaServer))
    })
}

/* ============================================================================
   Stage 5A: the structured codes a failed raise carries.

   A raise that fails before any byte of the model moves is one of three facts, and the window can
   only offer the right repair when it knows which one: no engine binary on this disk at all, an
   engine with no weights named, or a raise the machine refused for some other reason. The codes
   below are the words every door - Start, Load and the chat's auto-raise - stamp onto the failure,
   so the UI paints one action button instead of dumping the reason as chat text. Stage 5A also
   retires the Legacy-era resident-budget failure: a missing engine is `engine_missing`, decided
   from the disk, never from a page-locked budget number a legacy config may still carry.
   ============================================================================ */

/// The structured code for "no llama-server binary anywhere this release looks".
pub const CODE_ENGINE_MISSING: &str = "engine_missing";
/// The structured code for "an engine is present but no weights file is named or on disk".
pub const CODE_MODEL_MISSING: &str = "model_missing";
/// The structured code for any other raise refusal: the memory gate, a ceiling, a spawn error.
pub const CODE_ENGINE_FAILED: &str = "engine_failed";

/// The structured code one failed raise carries, decided from the disk rather than from the reason
/// sentence, so the same failure is coded the same way through every door. No engine binary on disk
/// is `engine_missing` first; with an engine present the raise failed for some other reason, so the
/// code is `engine_failed`. A raise that names no weights is the service raise and succeeds, so the
/// old "no weights named" model_missing case is gone; `named_model` stays in the signature for the
/// callers but the classifier no longer reads it.
pub fn raise_error_code(exe_dir: &Path, data_dir: &Path, named_model: Option<&Path>) -> &'static str {
    // The mock raise needs no binary and no weights, so it is never "missing": it falls through to
    // the generic code below, which is the honest word for a mock failure.
    let _ = named_model;
    if let Some((_, cfg)) = run_config(exe_dir, data_dir) {
        if mock::is_mock_config(&cfg) {
            return CODE_ENGINE_FAILED;
        }
    }
    if selected_engine(exe_dir, data_dir).is_none() {
        return CODE_ENGINE_MISSING;
    }
    CODE_ENGINE_FAILED
}

/// The lifecycle phases a manual Start may follow: a Stopped slot is the normal path, and a Missing
/// one is the clean-PC card - pressing Start on it re-tries the raise and answers engine_missing with
/// a fresh code instead of bouncing off the stored card with a bare conflict. Every other phase
/// (Running, Starting, Failed, ...) conflicts.
pub fn start_may_follow(phase: &str) -> bool {
    phase == LIFECYCLE_STOPPED || phase == LIFECYCLE_MISSING
}

// ==========================================================================
// Package 4: engine channels - isolated llama-server builds under engine/<channel>/
//
// Each channel is its own folder holding one llama-server.exe, so a release can carry several upstream
// builds side by side without them stepping on each other. The router in this section decides which
// channel a model should run on; the updater installs the channels into these folders; the launch path
// resolves the binary from the answer. Nothing here touches Release/bin or the legacy flat location
// except to fall back to it.
// ==========================================================================

/// The five engine channels, in the order the screens list them. The three upstream channels carry
/// llama.cpp builds (CUDA, Vulkan, CPU); `prism-ml` carries the PrismML custom-quant and MTP builds;
/// `custom` is a slot for a binary the person places there themselves.
pub const ENGINE_CHANNELS: [&str; 5] = ["upstream-cuda", "upstream-vulkan", "upstream-cpu", "prism-ml", "custom"];

/// The llama-server binary for one channel, if that channel is installed on this disk. A name outside
/// the five channels answers None, so a typo in the prefs can never point at a folder.
pub fn channel_exe(exe_dir: &Path, channel: &str) -> Option<PathBuf> {
    if !ENGINE_CHANNELS.contains(&channel) {
        return None;
    }
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    // The resolved engine folder (the updater's writable home) is checked first; the bundled folder
    // beside the executable stays as the fallback so a pre-bundled read-only engine still runs.
    let exe = crate::resolve_engine_dir(exe_dir).join(channel).join(name);
    if exe.is_file() {
        return Some(exe);
    }
    let exe = exe_dir.join("engine").join(channel).join(name);
    if exe.is_file() {
        Some(exe)
    } else {
        None
    }
}

/// The channels currently installed (their binary present on disk), in the order `ENGINE_CHANNELS` lists
/// them. The updater and the Models screen both read this to paint what is present.
pub fn installed_channels(exe_dir: &Path) -> Vec<String> {
    ENGINE_CHANNELS
        .iter()
        .filter(|c| channel_exe(exe_dir, c).is_some())
        .map(|c| c.to_string())
        .collect()
}

/// The first installed channel in canonical order, or None when no channel is on disk. This is the auto
/// route's default when it has no model to profile against (a status view, a help probe).
pub fn first_installed_channel(exe_dir: &Path) -> Option<&'static str> {
    ENGINE_CHANNELS.iter().copied().find(|c| channel_exe(exe_dir, c).is_some())
}

/// The legacy fallback binary, `engine/llama-server.exe`, for backward compatibility with installs that
/// carry the engine at the old flat location. This is what a release without any channel directories
/// resolves to, and what an auto route falls back to when its ideal channel is not installed.
pub fn legacy_engine_exe(exe_dir: &Path) -> Option<PathBuf> {
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    // Same two-step lookup as `channel_exe`: the resolved engine folder first, then the bundled
    // folder so the old flat layout keeps resolving on read-only installs.
    let exe = crate::resolve_engine_dir(exe_dir).join(name);
    if exe.is_file() {
        return Some(exe);
    }
    let exe = exe_dir.join("engine").join(name);
    if exe.is_file() {
        Some(exe)
    } else {
        None
    }
}

/* ============================================================================
   Release recovery: direct disk discovery. A release that carries its engine
   somewhere the five-channel layout does not name - a folder the updater staged
   by hand, a portable copy that keeps `engine\` beside a different directory,
   the UnStrata data folder of an isolated test instance - still has to find the
   binary that is right there on disk. These readers walk the engine roots this
   release is allowed to read and answer with the first valid `llama-server.exe`
   they meet, with no install-manifest JSON in the picture: the file itself is
   the evidence. The official Legacy's folders are never read.
   ============================================================================ */

/// One engine root walked flat first, then one level deep: `root\llama-server.exe`
/// answers before `root\<any folder>\llama-server.exe`, so a flat binary keeps its
/// precedence over a staged subfolder.
pub fn scan_llama_server(root: &Path) -> Option<PathBuf> {
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    let flat = root.join(name);
    if flat.is_file() {
        return Some(flat);
    }
    let entries = std::fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let exe = path.join(name);
        if exe.is_file() {
            return Some(exe);
        }
    }
    None
}

/// Every engine root this release may read, in discovery order: the resolved
/// engine folder, the folder beside the executable, the folder beside THAT (a
/// portable copy keeps its engine one level out), the data folder's own `engine\`,
/// then this app's own UnStrata folders under Documents and LOCALAPPDATA. The
/// official Legacy's `Documents\Legacy` and `%LOCALAPPDATA%\Legacy` are never
/// named here and never read.
pub fn discovery_roots(exe_dir: &Path, data_dir: &Path) -> Vec<PathBuf> {
    let mut roots = vec![
        crate::resolve_engine_dir(exe_dir),
        exe_dir.join("engine"),
    ];
    if let Some(parent) = exe_dir.parent() {
        roots.push(parent.join("engine"));
    }
    roots.push(data_dir.join("engine"));
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        if !profile.is_empty() {
            roots.push(Path::new(&profile).join("Documents").join("UnStrata").join("engine"));
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        if !local.is_empty() {
            roots.push(Path::new(&local).join("UnStrata").join("engine"));
        }
    }
    roots
}

/// The broad answer: the custom path the person stored when it still names a file,
/// then the first valid binary the engine roots hold. `None` only when the disk
/// really carries no llama-server this release may raise.
pub fn any_llama_server_on_disk(exe_dir: &Path, data_dir: &Path) -> Option<PathBuf> {
    custom_engine_path(data_dir).or_else(|| {
        discovery_roots(exe_dir, data_dir)
            .iter()
            .find_map(|root| scan_llama_server(root))
    })
}

/// The routing mode the person set on the Models screen: `auto` (the router picks the channel from the
/// model and the GPU) or `manual` (strictly the chosen channel). Absent means auto, the shipped default.
pub fn engine_route_mode(data_dir: &Path) -> &'static str {
    match read_json(&data_dir.join("ui_prefs.json"))["engineRouteMode"].as_str() {
        Some("manual") => "manual",
        _ => "auto",
    }
}

/// The channel the person chose in manual mode. None when no channel is set (manual then falls back to
/// the legacy binary, which keeps an old install working) or when the stored word is not one of the five
/// channels.
pub fn manual_engine_channel(data_dir: &Path) -> Option<&'static str> {
    let view = read_json(&data_dir.join("ui_prefs.json"));
    match view["manualEngineChannel"].as_str() {
        Some(ch) => ENGINE_CHANNELS.iter().copied().find(|c| *c == ch),
        None => None,
    }
}

/// The custom binary path the person named for the `custom` channel, when one is stored and the
/// file it names really exists on this disk. The custom channel is the slot for a build the person
/// placed themselves; a path that no longer resolves answers None, so the launch falls back to the
/// channel folder's own binary instead of raising a promise the disk does not keep.
pub fn custom_engine_path(data_dir: &Path) -> Option<PathBuf> {
    let prefs = read_json(&data_dir.join("ui_prefs.json"));
    let stored = prefs["customEnginePath"].as_str().unwrap_or("").trim();
    if stored.is_empty() {
        return None;
    }
    let path = PathBuf::from(stored);
    path.is_file().then_some(path)
}

/// Store the custom binary path for the `custom` channel. The path must name a file that exists:
/// a choice the disk cannot back is a refusal with the path in it, the same rule the engine-kind
/// door carries. An empty path clears the stored choice.
pub fn set_custom_engine_path(data_dir: &Path, path: &str) -> Result<(), String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        let mut view = read_json(&data_dir.join("ui_prefs.json"));
        if let Some(obj) = view.as_object_mut() {
            obj.remove("customEnginePath");
        }
        return write_json(data_dir, &data_dir.join("ui_prefs.json"), &view)
            .map_err(|e| format!("the prefs file could not be written: {e}"));
    }
    let candidate = PathBuf::from(trimmed);
    if !candidate.is_file() {
        return Err(format!(
            "the custom engine path {} is not a file on this disk; the choice is never stored for a binary the release cannot raise",
            trimmed
        ));
    }
    let mut view = read_json(&data_dir.join("ui_prefs.json"));
    if !view.is_object() {
        return Err("the prefs file is not a JSON object".into());
    }
    if let Some(obj) = view.as_object_mut() {
        obj.insert("customEnginePath".to_string(), serde_json::json!(trimmed));
    }
    write_json(data_dir, &data_dir.join("ui_prefs.json"), &view)
        .map_err(|e| format!("the prefs file could not be written: {e}"))
}

/// Set the routing mode (`auto` or `manual`) and, when manual, the channel the person chose. Both are
/// written to `ui_prefs.json` and validated against the same two lists the readers trust, so a value
/// that would not survive the prefs validator is refused here instead of landing on disk. A switch to
/// auto forgets the manual choice so the status cannot show a stale channel. The optional custom path
/// rides the same door for the `custom` channel: it is stored only when it names a file on disk.
pub fn set_engine_route(data_dir: &Path, mode: &str, channel: Option<&str>, custom_path: Option<&str>) -> Result<Value, String> {
    if mode != "auto" && mode != "manual" {
        return Err(format!("{} is not a routing mode; use auto or manual", mode));
    }
    if let Some(path) = custom_path {
        set_custom_engine_path(data_dir, path)?;
    }
    let mut view = read_json(&data_dir.join("ui_prefs.json"));
    if !view.is_object() {
        return Err("the prefs file is not a JSON object".into());
    }
    if let Some(obj) = view.as_object_mut() {
        obj.insert("engineRouteMode".to_string(), serde_json::json!(mode));
        match channel {
            Some(ch) => {
                if !ENGINE_CHANNELS.contains(&ch) {
                    return Err(format!("{} is not one of the engine channels", ch));
                }
                obj.insert("manualEngineChannel".to_string(), serde_json::json!(ch));
            }
            None => {
                obj.remove("manualEngineChannel");
            }
        }
    }
    write_json(data_dir, &data_dir.join("ui_prefs.json"), &view)
        .map(|_| serde_json::json!({ "ok": true, "mode": mode, "channel": channel.unwrap_or("") }))
}

fn unresolved_model_profile_response(model: &str, profile: &gguf::ModelProfile) -> Value {
    let effective_thinking_level = matcher::resolve_thinking_level(
        &profile.thinking_kind,
        &profile.thinking_levels,
        0,
    );
    let effective_thinking_budget = effective_thinking_level
        .as_ref()
        .map(|level| matcher::resolve_thinking_budget(0, level))
        .unwrap_or(0);
    let effective_loop_passes = matcher::resolve_loop_passes(
        &profile.loop_kind,
        0,
        profile.loop_fixed,
        profile.loop_passes_max,
    );
    let effective_loop_kv_mode = matcher::resolve_loop_kv_mode(&profile.loop_kind, None);
    let effective_kv_layers = budget::effective_kv_layers(
        profile.total_layers,
        profile.loop_start,
        profile.loop_end,
        effective_loop_passes,
        effective_loop_kv_mode,
    );
    let thinking_active = effective_thinking_level
        .as_ref()
        .map(|level| level != "off" && level != "none")
        .unwrap_or(false);
    let auto_sampling = matcher::auto_sampling_defaults(thinking_active);
    let target_channel = target_channel_with_presence(profile, false, 0, false);
    let pack_profile = serde_json::json!({
        "ok": true,
        "model": model,
        "profile": {},
        "engineId": "auto",
        "pinnedVersion": "",
        "enginePath": "",
        "capabilities": null,
        "modelVision": false,
        "visionSupported": false,
        "flashAttnSupported": false,
        "mtpSupported": profile.has_mtp,
    });
    serde_json::json!({
        "ok": true,
        "packProfile": pack_profile,
        "arch": profile.arch.clone(),
        "quant": profile.quant.clone(),
        "has_mtp": profile.has_mtp,
        "has_ple": profile.has_ple,
        "moe": profile.has_experts,
        "family": profile.family.clone(),
        "sizeClass": profile.size_class.clone(),
        "parameterCount": profile.parameter_count,
        "thinkingKind": profile.thinking_kind.clone(),
        "thinkingLevels": profile.thinking_levels.clone(),
        "thinkingSupported": profile.thinking_kind != "none",
        "autoSampling": auto_sampling,
        "profileSampling": serde_json::json!({}),
        "loopKind": profile.loop_kind.clone(),
        "loopFixed": profile.loop_fixed,
        "loopPassesMax": profile.loop_passes_max,
        "targetChannel": target_channel,
        "effectiveThinkingLevel": effective_thinking_level,
        "effectiveThinkingBudget": effective_thinking_budget,
        "effectiveLoopPasses": effective_loop_passes,
        "effectiveLoopKvMode": effective_loop_kv_mode,
        "effectiveKvLayers": effective_kv_layers,
    })
}

/// The profile of one model and the channel the router would pick for it. This is the read side of the
/// Models screen's routing reason: the architecture and quant name, whether it carries an MTP head or a
/// PLE tensor, and the target channel for this machine's GPU. It never loads weights or starts anything.
pub fn model_profile_view(exe_dir: &Path, data_dir: &Path, model: &str) -> Value {
    // Validate raw input before resolve_weights can touch the filesystem. Trimming is allowed for
    // clean names, but empty input and ASCII control characters are always refused.
    let trimmed = model.trim();
    if trimmed.is_empty() || model.chars().any(|ch| ch.is_ascii_control()) {
        return serde_json::json!({ "ok": false, "note": "invalid model path" });
    }
    if crate::path_gate::validate_shape(trimmed).is_err() {
        return serde_json::json!({ "ok": false, "note": "invalid model path" });
    }
    let resolved = resolve_launch_model_path(exe_dir, data_dir, trimmed);
    let profile = match resolved.as_deref() {
        Some(found) => {
            let roots = found.parent().map(|parent| vec![parent.to_path_buf()]).unwrap_or_default();
            gguf::model_profile_with_validator(found, |candidate| {
                confined_model_candidate(&roots, data_dir, candidate)
            })
        }
        None => gguf::model_profile_from_filename_only(trimmed),
    };
    match profile {
        Some(profile) => {
            if resolved.is_none() {
                return unresolved_model_profile_response(trimmed, &profile);
            }
            // The effective values are resolved per model from the stored global preferences, never
            // written back: opening a smaller model decides what to run for this one without touching
            // the file. The preference rank is read as a number (0..5); a missing or non-numeric value
            // falls back to 0 (no reasoning), which is the safe default.
            let prefs = read_json(&data_dir.join("ui_prefs.json"));
            let profile_reasoning = packs::profile_for_model(data_dir, trimmed);
            let preferred_rank = match profile_reasoning.get("reasoning").and_then(Value::as_str) {
                Some("low") => 1,
                Some("high") => 5,
                _ => prefs["preferredThinkingLevel"].as_u64().unwrap_or(0) as u32,
            };
            let preferred_budget = prefs["preferredThinkingBudget"].as_u64().unwrap_or(0);
            let preferred_loop_passes = prefs["preferredLoopPasses"].as_u64().unwrap_or(0);
            let preferred_loop_kv_mode = prefs["preferredLoopKvMode"].as_str();

            let effective_thinking_level =
                matcher::resolve_thinking_level(&profile.thinking_kind, &profile.thinking_levels, preferred_rank);
            let effective_thinking_budget = effective_thinking_level
                .as_ref()
                .map(|level| matcher::resolve_thinking_budget(preferred_budget, level))
                .unwrap_or(0);
            let effective_loop_passes = matcher::resolve_loop_passes(
                &profile.loop_kind,
                preferred_loop_passes,
                profile.loop_fixed,
                profile.loop_passes_max,
            );
            let effective_loop_kv_mode = matcher::resolve_loop_kv_mode(&profile.loop_kind, preferred_loop_kv_mode);
            // The KV layers a recurrent model actually holds in cache: the looped layers times the
            // effective pass count (per_loop), or the full stack once (last_loop/shared). A dense or
            // MoE model answers its total layer count.
            let effective_kv_layers = budget::effective_kv_layers(
                profile.total_layers,
                profile.loop_start,
                profile.loop_end,
                effective_loop_passes,
                effective_loop_kv_mode,
            );

            serde_json::json!({
                "ok": true,
                "packProfile": packs::profile_view(data_dir, exe_dir, trimmed),
                "arch": profile.arch,
                "quant": profile.quant,
                "has_mtp": profile.has_mtp,
                "has_ple": profile.has_ple,
                // The routed-expert fact the Expert-settings MoE fields read: a dense model hides
                // them instead of showing controls the launch would ignore.
                "moe": profile.has_experts,
                "family": profile.family,
                // Batch 3: the size class Frame 0 adapts to, and the declared count behind it.
                // "small" marks the tiny dense family whose frame drops the agent payload; the
                // screens can name the class instead of guessing from the file name.
                "sizeClass": profile.size_class,
                "parameterCount": profile.parameter_count,
                "thinkingKind": profile.thinking_kind,
                "thinkingLevels": profile.thinking_levels,
                // Stage 4: the capability words the screens read. `thinkingSupported` is the honest
                // false for a template with no thinking markers at all, so the UI can hide the
                // reasoning controls instead of showing a dead switch; `autoSampling` is the profile
                // the Auto setting would apply for this model's resolved thinking state.
                "thinkingSupported": profile.thinking_kind != "none",
                "autoSampling": matcher::auto_sampling_defaults(
                    effective_thinking_level.as_ref().map(|level| level != "off" && level != "none").unwrap_or(false)
                ),
                // Stage 9.7c-backend: the model's own sampling defaults, read from the dedicated
                // `<stem>.generation_config.json` beside the weights (or the bare-file rule) and
                // never invented here. RUN SETTINGS reads this next to `autoSampling` as the honest
                // AUTO reset state: what the weights' own config asks for, then what Auto would
                // apply on top.
                "profileSampling": match resolved.as_deref() {
                    Some(found) => model_sampling_defaults(&found.display().to_string()),
                    None => serde_json::json!({}),
                },
                "loopKind": profile.loop_kind,
                "loopFixed": profile.loop_fixed,
                "loopPassesMax": profile.loop_passes_max,
                "targetChannel": target_channel_with_presence(
                    &profile,
                    hardware::cuda_available(),
                    hardware::gpu_vram_mib(),
                    hardware::gpu_present(),
                ),
                "effectiveThinkingLevel": effective_thinking_level,
                "effectiveThinkingBudget": effective_thinking_budget,
                "effectiveLoopPasses": effective_loop_passes,
                "effectiveLoopKvMode": effective_loop_kv_mode,
                "effectiveKvLayers": effective_kv_layers,
            })
        }
        None => serde_json::json!({
            "ok": false,
            "note": "could not read the model profile"
        }),
    }
}

/// The effective thinking budget for one model, resolved from the stored global preferences and the
/// model's own thinking capability. A model with no thinking mode, or a preference that resolves to no
/// level, answers 0 (no budget), which is the safe default the engine treats as "no reasoning cap". The
/// stored preferences are only read here, never written: the same invariant that keeps the auto-matcher
/// from overwriting a person's choice when it opens a smaller model.
fn effective_thinking_budget(data_dir: &Path, model: Option<&str>, scan: &gguf::ModelScan) -> u64 {
    let prefs = read_json(&data_dir.join("ui_prefs.json"));
    let profile_reasoning = model.and_then(|model| packs::profile_for_model(data_dir, model).get("reasoning").and_then(Value::as_str).map(String::from));
    let preferred_rank = match profile_reasoning.as_deref() {
        Some("low") => 1,
        Some("high") => 5,
        _ => prefs["preferredThinkingLevel"].as_u64().unwrap_or(0) as u32,
    };
    let preferred_budget = prefs["preferredThinkingBudget"].as_u64().unwrap_or(0);
    let (kind, levels) = gguf::thinking_from_template(&scan.chat_template);
    let level = matcher::resolve_thinking_level(&kind, &levels, preferred_rank);
    level.as_ref().map(|l| matcher::resolve_thinking_budget(preferred_budget, l)).unwrap_or(0)
}

/// The channel the router picks for one model, from its profile and the GPU the machine has. PrismML
/// custom models (a PTQ1_0 or PQ2_0 quant, or an MTP head) go to `prism-ml`; everything else goes to
/// the upstream CUDA channel when a CUDA card is present, else Vulkan when there is any GPU, else CPU.
/// The two hardware facts are parameters so the decision can be pinned by a unit test without a model
/// on disk or a card in the machine.
pub fn target_channel(profile: &gguf::ModelProfile, cuda_available: bool, vram_mib: u64) -> &'static str {
    if profile.quant == "PTQ1_0" || profile.quant == "PQ2_0" || profile.has_mtp {
        return "prism-ml";
    }
    default_channel(cuda_available, vram_mib)
}

pub fn target_channel_with_presence(
    profile: &gguf::ModelProfile,
    cuda_available: bool,
    vram_mib: u64,
    gpu_present: bool,
) -> &'static str {
    if gpu_present == (vram_mib > 0) {
        return target_channel(profile, cuda_available, vram_mib);
    }
    if profile.quant == "PTQ1_0" || profile.quant == "PQ2_0" || profile.has_mtp {
        return "prism-ml";
    }
    default_channel_with_presence(cuda_available, vram_mib, gpu_present)
}

/// The channel the router picks for a standard (non-PrismML) model, from the GPU the machine has: CUDA
/// when a CUDA card is present, else Vulkan when there is any GPU, else CPU. The two hardware facts are
/// parameters so the decision can be pinned by a unit test without a card in the machine. The same answer
/// the Models screen shows as the install target when no model is loaded yet.
pub fn default_channel(cuda_available: bool, vram_mib: u64) -> &'static str {
    default_channel_with_presence(cuda_available, vram_mib, vram_mib > 0)
}

pub fn default_channel_with_presence(
    cuda_available: bool,
    vram_mib: u64,
    gpu_present: bool,
) -> &'static str {
    // CUDA is preferred when NVML proves an NVIDIA device. Otherwise any hardware adapter takes
    // Vulkan, even when its free room is zero; only a proven absence of adapters takes CPU.
    if cuda_available {
        "upstream-cuda"
    } else if gpu_present || vram_mib > 0 {
        "upstream-vulkan"
    } else {
        "upstream-cpu"
    }
}

/// The channel the auto route wants for this launch: the router's answer for the named model, or the
/// first installed channel when there is no model to profile. If no channel is installed, the
/// hardware-aware default is used instead of a developer-rig CUDA assumption.
fn auto_target_channel(exe_dir: &Path, data_dir: &Path, model: Option<&Path>) -> &'static str {
    match model {
        Some(m) => {
            let fallback_profile = gguf::model_profile_from_filename_only(m.to_string_lossy().as_ref());
            let fallback_channel = match fallback_profile {
                Some(profile) => target_channel_with_presence(&profile, false, 0, false),
                None => default_launch_channel(),
            };
            let Some(parent) = m.parent() else {
                return fallback_channel;
            };
            let roots = vec![parent.to_path_buf()];
            match gguf::model_profile_with_validator(m, |candidate| {
                confined_model_candidate(&roots, data_dir, candidate)
            }) {
                Some(profile) => target_channel_with_presence(
                    &profile,
                    hardware::cuda_available(),
                    hardware::gpu_vram_mib(),
                    hardware::gpu_present(),
                ),
                None => fallback_channel,
            }
        }
        None => first_installed_channel(exe_dir).unwrap_or_else(default_launch_channel),
    }
}

/// Resolve the llama-server binary to launch, given the routing mode and the optional weights file.
/// Auto mode routes through the router and falls back cleanly (legacy binary, then any installed
/// channel) when the ideal channel is not installed; manual mode launches strictly the chosen channel.
/// Returns None when no llama-server is available on this disk.
pub fn resolve_llama_server(exe_dir: &Path, data_dir: &Path, model: Option<&Path>) -> Option<PathBuf> {
    let fallback = if engine_route_mode(data_dir) == "manual" {
        // Manual keeps its strict legacy choice. A per-model pack binding is applied afterwards and
        // deliberately outranks this fallback, just as an explicit user selection should.
        match manual_engine_channel(data_dir) {
            Some("custom") => custom_engine_path(data_dir).or_else(|| channel_exe(exe_dir, "custom")),
            Some(ch) => channel_exe(exe_dir, ch),
            None => legacy_engine_exe(exe_dir),
        }
    } else {
        let target = auto_target_channel(exe_dir, data_dir, model);
        channel_exe(exe_dir, target)
            .or(legacy_engine_exe(exe_dir))
            .or_else(|| installed_channels(exe_dir).into_iter().map(|c| channel_exe(exe_dir, &c)).find_map(|o| o))
            .or_else(|| any_llama_server_on_disk(exe_dir, data_dir))
    };
    let model_name = model.map(|p| p.display().to_string()).unwrap_or_default();
    packs::resolve_model_binary(data_dir, &model_name, fallback)
}

/// The word the status bodies print for the engine this release would actually raise - the choice
/// included. Stage 2C-3: llama-server is the only kind left, so it is also the word a release with
/// no binary on disk reports; the retired `legacy` word is gone from every status body.
pub fn managed_kind_label_for(exe_dir: &Path, data_dir: &Path) -> &'static str {
    selected_engine(exe_dir, data_dir).map(|(_, found)| found.label()).unwrap_or("llama-server")
}

/// The engine-kind picture the screen paints: what is chosen, what is effective, and which binaries
/// are actually on this disk. `POST /api/engine/kind` answers with the same body after a write, so
/// the screen always paints the stored state rather than the click.
pub fn engine_kind_options(exe_dir: &Path, data_dir: &Path) -> Value {
    let chosen = engine_kind_choice(data_dir);
    let (effective, path) = match selected_engine(exe_dir, data_dir) {
        Some((exe, found)) => (found.label(), exe.display().to_string()),
        None => ("llama-server", String::new()),
    };
    let options: Vec<Value> = ENGINE_KIND_CHOICES
        .iter()
        .map(|label| {
            let exe = exe_dir.join("engine").join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" });
            serde_json::json!({
                "label": *label,
                "path": exe.display().to_string(),
                "present": exe.is_file(),
            })
        })
        .collect();
    serde_json::json!({
        "engine": effective,
        "chosen": chosen.map(String::from).unwrap_or_default(),
        "enginePath": path,
        "options": options,
    })
}

/// Write the engine choice. The label must be one of the kinds this release still drives AND its
/// binary must be on this disk: a choice that names a missing binary is a refusal with the path in
/// it, not a stored promise the next start cannot keep. A `legacy` word an older build wrote is no
/// longer a choice: the write refuses it, and the screen repaints from the one kind left.
pub fn set_engine_kind_choice(exe_dir: &Path, data_dir: &Path, label: &str) -> Result<Value, String> {
    let chosen = ENGINE_KIND_CHOICES
        .iter()
        .copied()
        .find(|held| *held == label)
        .ok_or(format!("engine: expected one of {}; got \"{label}\"", ENGINE_KIND_CHOICES.join(", ")))?;
    let exe = exe_dir.join("engine").join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" });
    if !exe.is_file() {
        return Err(format!(
            "the {} engine is not on this disk: {} does not exist. Place the binary there first; the choice is never stored for a binary the release cannot raise",
            chosen,
            exe.display()
        ));
    }
    write_json(data_dir, &data_dir.join(ENGINE_KIND_FILE), &serde_json::json!({ "engine": chosen }))?;
    Ok(engine_kind_options(exe_dir, data_dir))
}

// Stage 2C-3 removed the worker stack with the launch path it served: `api_worker` (the python
// and serve/server.py pair), `uv_launcher` and `worker_launch_argv` are gone. The direct
// llama-server raise is the only raise this release has, and the retired binaries are never
// searched for, never spawned and never named as a launcher.

/// Retired: the command runner and the search reader scripts no longer run and their script
/// constants are gone. Shell execution is native in the api module, so :47937 is never raised and
/// never listened on; web search is a native HTTPS call there, so :47936 is never raised, never
/// listened on and never probed. Package 3 retired the third bridge the same way: voice runs straight
/// through `Release\bin\whisper-cli.exe`, so `whisper_bridge.py` is never raised on :47932 and the
/// constant naming it is gone with it.

/// Phase 9, item 5: the paths this release probes for the context ceiling the engine actually serves,
/// in the order it tries them. `/props` is llama-server's, `/config` is the facade's, `/slots` is what
/// a debug build or a different kind answers when the first two are not there.
pub const CTX_PROBE_PATHS: [&str; 3] = ["/props", "/config", "/slots"];

/// The negative cache for that probe. The poller runs every 1.5 s, and an engine with no `/props` at
/// all - Ollama answers 404, some builds answer 405 for `/slots` - used to be asked again forever,
/// which is thousands of pointless requests per hour on a busy machine. A refusal is remembered per
/// endpoint URL, so it costs one request; a restarted engine claims a different port, which is a
/// different URL and is asked from scratch.
static CTX_PROBE_REFUSED: Mutex<Vec<(String, u16)>> = Mutex::new(Vec::new());

/// Has this exact endpoint already refused the context probe?
pub fn ctx_probe_refused(url: &str) -> bool {
    let Ok(list) = CTX_PROBE_REFUSED.lock() else {
        return false;
    };
    list.iter().any(|(at, _)| at == url)
}

/// Remember a refusal. Only 404 and 405 are cached: a timeout, a 500 or a dropped connection is a live
/// engine having a bad moment, and the next poll has to try it again.
pub fn note_ctx_probe_refusal(url: &str, status: u16) {
    if status != 404 && status != 405 {
        return;
    }
    let Ok(mut list) = CTX_PROBE_REFUSED.lock() else {
        return;
    };
    if !list.iter().any(|(at, _)| at == url) {
        list.push((String::from(url), status));
    }
}

/// What the cache holds, for the status body and the tests.
pub fn ctx_probe_refusals() -> Vec<(String, u16)> {
    match CTX_PROBE_REFUSED.lock() {
        Ok(list) => list.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Forget the cache: used when the engine is stopped or restarted, and by the tests.
pub fn clear_ctx_probe_cache() {
    match CTX_PROBE_REFUSED.lock() {
        Ok(mut list) => list.clear(),
        Err(poisoned) => poisoned.into_inner().clear(),
    }
}

/// One kill-on-close job for the tool bridges, capped at 32 live processes. It is deliberately NOT
/// the engine's job: stopping the engine must not stop the tools, and closing the window must stop
/// both. The handle lives for the life of this process, so the kernel ends every bridge the moment
/// the host exits.
#[cfg(not(target_os = "windows"))]
static TOOLS_JOB: std::sync::OnceLock<Result<(Job, bool), String>> = std::sync::OnceLock::new();

/// Whether the tool job's `JOB_OBJECT_LIMIT_ACTIVE_PROCESS` ceiling is in force. The shell route
/// reports this in its reply, so a host whose kernel refused the flag says so instead of implying a
/// cap it does not have. Only non-Windows still reports through the shared slot; Windows creates
/// and binds a per-job kill-on-close object before resume via `win::spawn_job_child`.
#[cfg(not(target_os = "windows"))]
pub fn tools_job_ceiling() -> Option<u32> {
    match TOOLS_JOB.get_or_init(|| Job::create_tools()) {
        Ok((_job, ceiling_refused)) => Some(if *ceiling_refused { 0 } else { crate::win::TOOLS_JOB_ACTIVE_PROCESS_LIMIT }),
        Err(_) => None,
    }
}

// Stage 2C-3: `ensure_tool_bridges` is gone with the launch path that called it. The tool cycle it
// answered for is already native - dictation is answered by the release's own native whisper-cli under
// `POST /api/voice/transcribe`, shell execution and web search live in the api module - so there
// was never anything left to raise on :47932, :47936 or :47937, and no bridge folder is consulted.



/// The flags a run config must never carry as a copy: the page-locked expert budget, the VRAM the
/// engine leaves free and the decode pool. Written on one PC they are facts about THAT PC; on another
/// machine they are a lie the engine dies on. A config that survived a release with
/// `--resident-budget-gib 14.0`, `--vram-reserve-mib 2048` and `--pool-workers 7` asked a 16 GiB card
/// to give away 2 GiB and a PC with 0.58 GiB of free RAM to page-lock 20.8 GiB - the system ended the
/// load mid-read and the engine fell back to `--mmap-experts` behind the person's back.
const MACHINE_BOUND_FLAGS: &[&str] = &[
    "--resident-budget-gib",
    "--vram-reserve-mib",
    "--pool-workers",
    "--resident-experts",
    // The cache format is machine-bound too: it is chosen against the weights and the budget this PC
    // can page-lock, so a format copied from a bigger machine is lowered here, not launched.
    "--kv",
];
/// How far above the measured number a stored resident budget may sit before the config is rewritten.
/// The budget follows the RAM that is free right now, which moves by a few hundred megabytes between
/// two starts; rewriting the file on every wiggle would make the config look unstable without fixing
/// anything. A copy from another machine is far outside this band, and only an ask ABOVE the measured
/// one is ever lowered - a smaller number somebody wrote is their own trade with their RAM.
const MIGRATE_TOLERANCE_GIB: f64 = 0.5;

/// Rewrite a run config that carries numbers copied from another machine. Every machine-bound flag in
/// [`MACHINE_BOUND_FLAGS`] is recomputed from THIS machine - the RAM that is free, the free commit
/// window, installed RAM, the measured card, the physical cores - and the hybrid expert arm is written
/// whenever the measured budget locks more than nothing, because `--resident-budget-gib` on its own
/// does not engage it. A launch that earned nothing has both flags taken out, so the config cannot
/// advertise a budget this PC cannot page-lock.
///
/// The file is rewritten only when something actually changed, as UTF-8 without a BOM, and only when
/// it is this release's own config under `data\`: a file the operator named through
/// `UNSTRATA_V2_ENGINE_CONFIG` is theirs, `Release\models\` is read-only, and a mock start takes none
/// of these flags. Returns the lines worth printing to the log - empty when the config was already
/// honest.
pub fn migrate_run_config(exe_dir: &Path, data_dir: &Path) -> Vec<String> {
    let Some((path, cfg)) = run_config(exe_dir, data_dir) else {
        return Vec::new();
    };
    if !path.starts_with(data_dir) || cfg["engineMode"].as_str() == Some("mock") {
        return Vec::new();
    }
    let mut args: Vec<Value> = cfg["args"].as_array().cloned().unwrap_or_default();
    // Only a config that carries a machine-bound number is rewritten. Everything else it holds is the
    // person's own choice and survives verbatim, and a config that carries none of these has nothing
    // stale in it - a fresh default is left exactly as it is.
    if !args.iter().any(|v| MACHINE_BOUND_FLAGS.contains(&v.as_str().unwrap_or(""))) {
        return Vec::new();
    }
    // The weights the config names; a config that names none prices a cache of nothing, which is what
    // an empty `models\` folder deserves, and the numbers that do not depend on the file still hold.
    let model = resolved_model_path(&cfg, exe_dir).unwrap_or_default();
    let budget = launch_budget(&cfg, &model);
    let mut lines: Vec<String> = Vec::new();
    // The resident budget: the smallest of the free RAM, the free commit window and the installed RAM,
    // minus what the OS, the KV cache and the draft head already owe.
    let refused = budget["residentRefused"].as_bool().unwrap_or(false);
    let stored_budget = arg_num(&args, "--resident-budget-gib").as_f64();
    if refused {
        if stored_budget.is_some() {
            lines.push(format!(
                "--resident-budget-gib {} removed: {:.1} GiB of RAM is free and this PC needs {:.1} GiB free, so nothing can be page-locked here",
                stored_budget.map(|v| format!("{v:.1}")).unwrap_or_default(),
                round2(budget["freeRamGiB"].as_f64().unwrap_or(0.0)).as_f64().unwrap_or(0.0),
                round2(budget["requiredFreeForLaunchGiB"].as_f64().unwrap_or(0.0)).as_f64().unwrap_or(0.0)
            ));
            remove_arg(&mut args, "--resident-budget-gib");
        }
    } else if let Some(measured) = budget["residentBudgetGiB"].as_f64() {
        let want = resident_arg(measured);
        match stored_budget {
            // Only an ask ABOVE what this PC can page-lock is rewritten - a copied constant from a
            // bigger machine. A smaller stored number is the person's own trade with their RAM and is
            // left verbatim; migration never spends more than somebody asked for.
            Some(v) if v > measured + MIGRATE_TOLERANCE_GIB => {
                lines.push(format!("--resident-budget-gib {v:.1} -> {want} (the RAM and commit this PC has free right now)"));
                set_arg(&mut args, "--resident-budget-gib", Value::String(want));
            }
            Some(_) => {}
            None => {
                lines.push(format!("--resident-budget-gib {want} added (the RAM and commit this PC has free right now)"));
                set_arg(&mut args, "--resident-budget-gib", Value::String(want));
            }
        }
    }
    // The budget is recomputed over the rewritten args before the remaining machine-bound flags are
    // priced: the resident ask feeds the profile the VRAM cap reads, so a migration that moved the
    // ask must price everything below with the ask it just wrote, never with the stale one -
    // otherwise the config would carry numbers this very machine recomputes differently on boot.
    let mut cfg_now = cfg.as_object().cloned().unwrap_or_default();
    cfg_now.insert(String::from("args"), Value::Array(args.clone()));
    let budget = launch_budget(&Value::Object(cfg_now), &model);
    // The VRAM the engine leaves free: a fraction of the card this machine actually has.
    if let Some(want) = budget["vramReserveMiB"].as_u64() {
        let stored = arg_num(&args, "--vram-reserve-mib").as_f64().map(|v| v as u64);
        if stored != Some(want) {
            let card = budget["vramTotalMiB"].as_u64().unwrap_or(0);
            lines.push(format!(
                "--vram-reserve-mib {} -> {} (a fraction of the {card} MiB card this machine has)",
                stored.map(|v| v.to_string()).unwrap_or_else(|| "none".to_string()),
                want
            ));
            set_arg(&mut args, "--vram-reserve-mib", Value::String(want.to_string()));
        }
    }
    // The KV format: a cache richer than the budget this machine can page-lock is lowered to the
    // cheapest format the engine supports, because the experts spill to the drive anyway and every GiB
    // of cache is a GiB of experts that will not be page-locked. A format this PC can afford is the
    // person's choice and survives verbatim - migration never buys a richer cache than somebody asked
    // for, it only buys a cheaper one.
    let stored_kv = arg_of(&args, "--kv").and_then(|v| v.as_str().map(str::to_string));
    if let Some(want) = budget["kvFormat"].as_str() {
        if stored_kv.as_deref() != Some(want) {
            lines.push(format!(
                "--kv {} -> {want} ({} GiB of weights against {:.1} GiB this PC can page-lock)",
                stored_kv.as_deref().unwrap_or("none"),
                round2(budget["weightsGiB"].as_f64().unwrap_or(0.0)).as_f64().unwrap_or(0.0),
                budget["residentBudgetGiB"].as_f64().unwrap_or(0.0)
            ));
            set_arg(&mut args, "--kv", Value::String(want.to_string()));
        }
    }
    // The decode pool: one worker per physical core, one core left for the window and the WebView. A
    // stored count ABOVE the cores this machine has is a copy from another box and is lowered; a
    // smaller deliberate count is the person's own trade and is left alone.
    if let Some(want) = budget["poolWorkers"].as_u64() {
        let stored = arg_num(&args, "--pool-workers").as_f64().map(|v| v as u64);
        if stored.map(|v| v > want).unwrap_or(true) {
            lines.push(format!(
                "--pool-workers {} -> {} ({} physical cores, one left for the window)",
                stored.map(|v| v.to_string()).unwrap_or_else(|| "none".to_string()),
                want,
                budget["physicalCores"].as_u64().unwrap_or(0)
            ));
            set_arg(&mut args, "--pool-workers", Value::String(want.to_string()));
        }
    }
    // The hybrid arm. A budget above zero needs the flag with it; a launch that earned nothing must
    // not carry it. The flag is bare, so it is written by presence, never as `--resident-experts true`.
    let want_experts = budget["residentExperts"].as_bool().unwrap_or(false);
    let has_experts = args.iter().any(|v| v.as_str() == Some("--resident-experts"));
    if want_experts && !has_experts {
        args.push(Value::String("--resident-experts".to_string()));
        lines.push("--resident-experts added (--resident-budget-gib alone does not engage it)".to_string());
    } else if !want_experts && has_experts {
        remove_arg(&mut args, "--resident-experts");
        lines.push("--resident-experts removed (this launch locks nothing)".to_string());
    }
    if lines.is_empty() {
        return Vec::new();
    }
    let mut new = cfg.clone();
    new["args"] = Value::Array(args);
    if let Err(e) = write_json(data_dir, &path, &new) {
        return vec![format!("the run config {} could not be rewritten: {e}", path.display())];
    }
    lines
}

/// Stage 5A: the ghost-model decision, stated once so a unit test can pin it without a disk.
///
/// A run config that names a model file which is no longer on disk is a dead pointer: the Models
/// screen would offer a model that cannot load, and a launch would fail on a missing path. The
/// decision has three outcomes, and only the middle two rewrite anything:
/// * a config that names no model at all is left alone (`Keep`);
/// * a config whose named file still exists is left alone (`Keep`);
/// * a config whose named file is gone is repointed at the first verified local weight when the
///   scan found one (`Repoint`), or cleared to "no model selected" when it found none (`Clear`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GhostAction {
    /// The saved model is absent or still on disk: the config stands as it is.
    Keep,
    /// The saved model is gone and the scan named no replacement: the reference is cleared.
    Clear,
    /// The saved model is gone and the scan named a replacement: the reference is repointed.
    Repoint(String),
}

/// The pure heart of the ghost purge. `saved` is the model the config names (None when it names
/// none), `on_disk` says whether that file is really there, and `fallback` is the first verified
/// local weight the scan found (None when the disk holds nothing to fall back to). This function
/// touches no filesystem: the caller does the `is_file` probe and the scan, then asks here what to
/// do, so the whole decision is unit-testable offline.
pub fn ghost_action(saved: Option<&str>, on_disk: bool, fallback: Option<&str>) -> GhostAction {
    let saved = saved.map(str::trim).filter(|s| !s.is_empty());
    match saved {
        // Nothing named, or the named file is really there: nothing to purge.
        None => GhostAction::Keep,
        Some(_) if on_disk => GhostAction::Keep,
        // The named file is gone: repoint at a verified weight, or clear the reference.
        Some(_) => match fallback.map(str::trim).filter(|s| !s.is_empty()) {
            Some(path) => GhostAction::Repoint(path.to_string()),
            None => GhostAction::Clear,
        },
    }
}



/// Stage 6 Phase 1: the model's own sampling defaults, read from its generation config - never
/// from a filename or family string. Two rules, in this order:
/// * the stem file beside the weights (`<stem>.generation_config.json`) wins when it exists;
/// * a bare `generation_config.json` is honoured ONLY when the weights live in their own
///   dedicated subdirectory - a parent folder that holds exactly one `.gguf`. In a flat shared
///   root the bare file belongs to whichever model wrote it last, so reading it there would
///   leak one model's sampling into another's turn.
/// Only the four keys the wire carries are taken (`temperature`, `top_p`, `top_k`, `min_p`); the
/// rest of the file is the weights' own training config and has no place in a chat request. When
/// neither rule finds a file, the answer is an empty object: no per-architecture table is
/// invented here, because upstream documents none, and the engine's own documented server
/// defaults stay in force. The caller merges this UNDER explicit values, never over them.
pub fn model_sampling_defaults(model: &str) -> Value {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return serde_json::json!({});
    }
    let path = Path::new(trimmed);
    let parent = path.parent().unwrap_or(Path::new(""));
    let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or("");
    let stem_file = parent.join(format!("{stem}.generation_config.json"));
    let chosen = if stem_file.is_file() {
        Some(stem_file)
    } else {
        let gguf_count = std::fs::read_dir(parent)
            .ok()
            .map(|rd| {
                rd.flatten()
                    .filter(|e| {
                        let p = e.path();
                        p.is_file()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("")
                                .to_lowercase()
                                .ends_with(".gguf")
                    })
                    .count()
            })
            .unwrap_or(0);
        let bare = parent.join("generation_config.json");
        if gguf_count == 1 && bare.is_file() {
            Some(bare)
        } else {
            None
        }
    };
    let Some(file) = chosen else {
        return serde_json::json!({});
    };
    let Ok(text) = std::fs::read_to_string(&file) else {
        return serde_json::json!({});
    };
    let Ok(value) = serde_json::from_str::<Value>(text.strip_prefix('\u{feff}').unwrap_or(&text)) else {
        return serde_json::json!({});
    };
    let mut out = serde_json::Map::new();
    for key in ["temperature", "top_p", "top_k", "min_p"] {
        if let Some(v) = value.get(key).cloned() {
            if v.is_f64() || v.is_i64() || v.is_u64() {
                out.insert(key.to_string(), v);
            }
        }
    }
    Value::Object(out)
}

/// The backend this app runs on. `embedded` (the default) raises this release's own
/// `Release\engine\llama-server.exe` directly; `external` treats an OpenAI-compatible server
/// somebody else already raised as the engine and never starts a subprocess. The choice is stored in
/// `data\engine_backend.json`, so switching backends never rewrites the shipped run config or
/// anything under `models\`.
pub const BACKEND_FILE: &str = "engine_backend.json";
/// An OpenAI-compatible base URL: `http://127.0.0.1:8080/v1`, `http://127.0.0.1:11434/v1`. Only
/// http(s) with a host is accepted, and a trailing slash is dropped so the proxy never builds a
/// double slash in front of `chat/completions`.
pub fn external_endpoint(cfg: &Value) -> Option<String> {
    let raw = cfg["externalEndpoint"].as_str().map(str::trim).filter(|s| !s.is_empty())?;
    if raw.len() > 400 || raw.chars().any(char::is_control) {
        return None;
    }
    let url = reqwest::Url::parse(raw).ok()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    if !url.username().is_empty() || url.password().is_some() {
        return None;
    }
    if url.query().is_some() || url.fragment().is_some() {
        return None;
    }
    let host = url.host_str()?.trim_start_matches('[').trim_end_matches(']');
    if host.is_empty() {
        return None;
    }
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    if lower == "metadata.google.internal" || lower == "metadata.goog" {
        return None;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        let bad = match ip {
            std::net::IpAddr::V4(v4) => {
                v4.is_link_local() || v4.is_unspecified() || v4.is_multicast() || v4.is_broadcast()
            }
            std::net::IpAddr::V6(v6) => {
                let seg = v6.segments();
                let is_link_local = (seg[0] & 0xffc0) == 0xfe80;
                let mapped_bad = seg[0] == 0
                    && seg[1] == 0
                    && seg[2] == 0
                    && seg[3] == 0
                    && seg[4] == 0
                    && (seg[5] == 0xffff || seg[5] == 0)
                    && {
                        let v4 = std::net::Ipv4Addr::new(
                            (seg[6] >> 8) as u8,
                            seg[6] as u8,
                            (seg[7] >> 8) as u8,
                            seg[7] as u8,
                        );
                        v4.is_link_local() || v4.is_unspecified() || v4.is_multicast() || v4.is_broadcast()
                    };
                is_link_local || v6.is_unspecified() || v6.is_multicast() || mapped_bad
            }
        };
        if bad {
            return None;
        }
    }
    Some(url.as_str().trim_end_matches('/').to_string())
}

/// The backend in force and the endpoint it names. A run config that says
/// `engineMode: "external"` or `engineBackend: "external"` is honoured too, so a config written
/// outside this app works without the data file. Without either, the answer is embedded.
/// Whether the engine this release talks to is a process it raised itself or a server somebody else
/// owns. Reported rather than re-inferred at each door: a screen that prints a local RAM budget for a
/// machine this app does not control is printing a number it has no power over, and Phase 7A asks for
/// that number to be named Unmanaged instead.
pub fn backend_is_local(exe_dir: &Path, data_dir: &Path) -> bool {
    backend_of(exe_dir, data_dir).0 != "external"
}

pub fn backend_of(exe_dir: &Path, data_dir: &Path) -> (&'static str, Option<String>) {
    let saved = read_json(&data_dir.join(BACKEND_FILE));
    let config = run_config(exe_dir, data_dir).map(|(_, cfg)| cfg);
    // An explicit modern profile wins over legacy run-config fields. Without this precedence an
    // embedded write could never disconnect a legacy external profile: the old field won again on
    // the very next read and the proxy silently returned to the provider.
    let external = match saved["backend"].as_str() {
        Some("external") => true,
        Some("embedded") => false,
        _ => config.as_ref().and_then(|c| c["engineMode"].as_str()) == Some("external")
            || config.as_ref().and_then(|c| c["engineBackend"].as_str()) == Some("external"),
    };
    if !external {
        return ("embedded", None);
    }
    let endpoint = external_endpoint(&saved).or_else(|| config.as_ref().and_then(external_endpoint));
    ("external", endpoint)
}

/// Write the backend choice. `external` needs a usable endpoint; anything else is refused and the
/// file stays untouched, so a bad URL cannot leave the host pointing at nothing.
///
/// Stage 3B: the file also carries the external profile - the API key, the model override and the
/// StrictOpenAi switch. A write that omits one of those keys keeps the stored value, so saving the
/// endpoint again never blanks the key, and saving the key never blanks the endpoint.
pub fn backend_set(data_dir: &Path, incoming: &Value) -> Result<Value, String> {
    let saved = read_json(&data_dir.join(BACKEND_FILE));
    let asked = incoming["backend"].as_str().unwrap_or("embedded");
    let normalized = if asked == "external" { "external" } else { "embedded" };
    let base = if normalized == "external" {
        external_endpoint(&serde_json::json!({ "externalEndpoint": incoming["externalEndpoint"].as_str().map(str::trim).unwrap_or("") }))
            .ok_or("An external provider needs an http(s) endpoint URL, for example http://127.0.0.1:11434/v1")?
    } else {
        // HOTFIX: an embedded write keeps the stored endpoint. The local-model pick flips the mode
        // through this door, and blanking the endpoint there would destroy the saved provider for a
        // switch that never asked to lose it - the endpoint only matters on an external write, and
        // that write validates its own.
        saved["externalEndpoint"].as_str().unwrap_or("").to_string()
    };
    let clean_field = |value: Option<&Value>, stored: &Value| -> String {
        match value {
            // An explicit null clears the field; a missing key keeps what is stored.
            None => stored.as_str().unwrap_or("").to_string(),
            Some(v) if v.is_null() => String::new(),
            Some(v) => v.as_str().map(str::trim).unwrap_or("").chars().take(200).collect(),
        }
    };
    let origin_of = |raw: &str| -> Option<(String, String, Option<u16>)> {
        let url = reqwest::Url::parse(raw.trim()).ok()?;
        let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
        Some((url.scheme().to_ascii_lowercase(), host, url.port_or_known_default()))
    };
    let same_origin = if normalized == "external" {
        let prev = saved["externalEndpoint"].as_str().unwrap_or("");
        match (origin_of(prev), origin_of(&base)) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
    } else {
        true
    };
    let empty_key = Value::String(String::new());
    let stored_key = if same_origin { &saved["apiKey"] } else { &empty_key };
    let api_key = clean_field(incoming.get("apiKey"), stored_key);
    let model_id = clean_field(incoming.get("modelId"), &saved["modelId"]);
    let strict = incoming
        .get("strictOpenAi")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| saved["strictOpenAi"].as_bool().unwrap_or(true));
    let value = serde_json::json!({
        "backend": normalized,
        "externalEndpoint": base,
        "apiKey": api_key,
        "modelId": model_id,
        "strictOpenAi": strict,
    });
    write_json(data_dir, &data_dir.join(BACKEND_FILE), &value)?;
    Ok(value)
}

/// What the Models screen's external profile card shows. The key itself is never answered back: the
/// card learns only whether one is set and where it came from (the stored field or the environment),
/// so a screen scrape of the loopback port never carries the secret.
pub fn backend_profile(data_dir: &Path) -> Value {
    let saved = read_json(&data_dir.join(BACKEND_FILE));
    let field_set = saved["apiKey"].as_str().map(|s| !s.trim().is_empty()).unwrap_or(false);
    let env_set = std::env::var_os("UNSTRATA_EXTERNAL_API_KEY")
        .map(|v| !v.is_empty())
        .unwrap_or(false);
    serde_json::json!({
        "apiKeySet": field_set || env_set,
        "apiKeySource": if field_set { "field" } else if env_set { "env" } else { "none" },
        "modelId": saved["modelId"].as_str().unwrap_or(""),
        "strictOpenAi": saved["strictOpenAi"].as_bool().unwrap_or(true),
    })
}

/// The external profile's live slots. The key and the model override ride with the base URL: the
/// proxy reads them per request, so a save takes effect on the very next turn without a restart.
/// The key falls back to `UNSTRATA_EXTERNAL_API_KEY` when no field is stored, which keeps the
/// secret out of the data folder for operators who prefer the environment.
pub static EXTERNAL_KEY: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
pub static MODEL_OVERRIDE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

pub fn set_external_key(key: Option<&str>) {
    let mut slot = EXTERNAL_KEY.lock().unwrap_or_else(|p| p.into_inner());
    *slot = key.unwrap_or("").trim().to_string();
}

pub fn set_model_override(model: Option<&str>) {
    let mut slot = MODEL_OVERRIDE.lock().unwrap_or_else(|p| p.into_inner());
    *slot = model.unwrap_or("").trim().to_string();
}

/// The key an external request should carry, if any: the stored field first, the environment second.
pub fn external_key() -> Option<String> {
    let slot = EXTERNAL_KEY.lock().unwrap_or_else(|p| p.into_inner());
    if !slot.is_empty() {
        return Some(slot.clone());
    }
    drop(slot);
    std::env::var("UNSTRATA_EXTERNAL_API_KEY").ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// The model name an external request should be rewritten to, if the profile names one. Only an
/// external backend has an override: the local engine serves exactly the weights it loaded. This
/// is the profile's stored field - the provider's self-reported id lives in the api layer.
pub fn external_model_override() -> Option<String> {
    if !crate::api::external_mode() {
        return None;
    }
    let slot = MODEL_OVERRIDE.lock().unwrap_or_else(|p| p.into_inner());
    if slot.is_empty() {
        None
    } else {
        Some(slot.clone())
    }
}

/// The two lifecycle switches, read once, from one place.
///
/// Before this, `autoStart` was answered by three doors with three different rules - `/api/health`
/// printed a hard `false`, `plan` printed a hard `false`, and `/api/engine` printed
/// `auto_start_enabled(...)`, which since D7-1 is TRUE while the field still said `autoLoad`. The
/// screen that reads that field (`pollEngine` in Release/ui/src/inspector.js) therefore painted the
/// auto-start switch from a field whose name says the opposite. One struct, one reader: every status
/// body, plan and screen prints these two facts, and `lazyLoad` is derived from `autoLoad` instead of
/// being a third thing that can disagree with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleFlags {
    /// The engine SERVICE may raise itself when the window opens (D7-1). It never names weights.
    pub auto_start: bool,
    /// The next raise pages the weights in before it answers. False by default: a person loads a
    /// model, this release does not do it on their behalf.
    pub auto_load: bool,
}

impl LifecycleFlags {
    /// The raise brings the HTTP facade only; the weights page in on the first request that needs
    /// them. This is `autoLoad` spelled for the screens, never an independent switch.
    pub fn lazy_load(self) -> bool {
        !self.auto_load
    }
    /// The word the screens print beside a raise.
    pub fn weights_mode(self) -> &'static str {
        if self.auto_load {
            "at-start"
        } else {
            "on-demand"
        }
    }
}

/// The canonical read of both switches. `autoStart` comes from the switch the person saved, then from
/// the run config, then true (D7-1). `autoLoad` comes from the run config and is false unless that
/// config explicitly asks for weights at start.
pub fn lifecycle_flags(exe_dir: &Path, data_dir: &Path) -> LifecycleFlags {
    LifecycleFlags {
        auto_start: auto_start_enabled(exe_dir, data_dir),
        auto_load: weights_at_start(exe_dir, data_dir),
    }
}



// Stage 2C-3: `lazy_load_enabled` and `worker_extra_flags` are gone. The idle-facade raise they
// served belonged to the python worker: a direct llama-server launch always reads the whole shard
// set at spawn, so there is no "raise without weights" mode left to spell. The lifecycle words
// themselves stay - `lifecycle_flags` still reads `autoStart`/`autoLoad`/`lazyLoad` for the status
// bodies and the screens.

/// Task 0.6: the launch controls the UI exposes. Each one lands where the worker actually reads
/// it - sampling keys in `sampling`, engine options in `args`, the rest as top-level config keys.
/// Nothing here invents a CLI flag: the flags are the ones this engine already accepts.
fn arg_of(args: &[Value], flag: &str) -> Option<Value> {
    args.iter()
        .position(|f| f.as_str() == Some(flag))
        .and_then(|i| args.get(i + 1))
        .cloned()
}

/// A numeric engine argument, read back as a number. The config stores argv values as strings  - 
/// the worker hands them to the engine verbatim - so a UI view must not show `"1536"` as text.
fn arg_num(args: &[Value], flag: &str) -> Value {
    match arg_of(args, flag) {
        Some(v) => match v.as_str().and_then(|s| s.parse::<f64>().ok()) {
            // Whole values come back as integers: a UI reading `vramReserveMiB` expects a number,
            // and a float like 1536.0 is not an integer for serde's `as_u64`.
            Some(n) if n.fract() == 0.0 && n >= 0.0 => Value::from(n as u64),
            Some(n) => Value::from(n),
            None => v,
        },
        None => Value::Null,
    }
}

fn set_arg(args: &mut Vec<Value>, flag: &str, value: Value) {
    match args.iter().position(|f| f.as_str() == Some(flag)) {
        Some(i) if i + 1 < args.len() => {
            args[i + 1] = value;
        }
        Some(_) => {
            args.push(value);
        }
        None => {
            args.push(Value::String(flag.to_string()));
            args.push(value);
        }
    }
}

/// Remove a flag from the args. A flag that carries a value loses the entry after it; a BARE flag
/// (--resident-experts, --vram-elastic, --expert-cache-per-layer) loses only itself. The old form
/// always removed the following entry, so switching elasticExpertCache or residentExperts off
/// deleted the next engine option from the config as well.
pub(super) fn is_flag_token(s: &str) -> bool {
    s.starts_with("--")
        || (s.len() > 1 && s.starts_with('-') && s.as_bytes()[1].is_ascii_alphabetic())
}

fn remove_arg(args: &mut Vec<Value>, flag: &str) {
    while let Some(i) = args.iter().position(|f| {
        f.as_str()
            .map(|s| s == flag || (s.starts_with(flag) && s.as_bytes().get(flag.len()) == Some(&b'=')))
            .unwrap_or(false)
    }) {
        let eq_form = args[i].as_str().map(|s| s.contains('=')).unwrap_or(false);
        args.remove(i);
        if !eq_form && i < args.len() && !args[i].as_str().map(is_flag_token).unwrap_or(false) {
            args.remove(i);
        }
    }
}

/// The launch picture the Models screen shows: current values plus the exact argv the next
/// start will carry. A missing config answers with the reason, never with invented defaults.
/* ============================================================================
   Stage 2C-2: the clean llama.cpp + moe_plan config shape, and the migration a
   worker-era config takes to reach it. The launch controls (launch_apply) and
   the screen (launch_view) read this shape; a config that still carries the
   Legacy keys is migrated on read and persisted on the next write, and any
   legacy key this layer does not know is ignored, never fatal.
   ============================================================================ */

/// The default channel is chosen from measured hardware, never from a developer's CUDA rig.
/// Explicit channel choices still win in `launch_channel`.
pub fn default_launch_channel() -> &'static str {
    default_channel_with_presence(
        hardware::cuda_available(),
        hardware::gpu_vram_mib(),
        hardware::gpu_present(),
    )
}

/// The llama.cpp cache types a legacy Legacy `--kv` format stands for, as a
/// (K, V) pair. `k8v4` splits the way its name says: 8-bit keys, 4-bit values.
pub fn cache_types_for_kv(kv: &str) -> (&'static str, &'static str) {
    match kv {
        "fp16" | "f16" => ("f16", "f16"),
        "int8" | "q8_0" => ("q8_0", "q8_0"),
        "q4_0" | "q4" => ("q4_0", "q4_0"),
        "k8v4" => ("q8_0", "q4_0"),
        _ => ("f16", "f16"),
    }
}

/// Whether this run config names a channel this release knows. A config with no
/// `channel` key - every config written before Stage 2C-2 - has not been migrated.
pub fn channel_is_known(cfg: &Value) -> bool {
    let named = cfg["channel"].as_str().unwrap_or("");
    ENGINE_CHANNELS.contains(&named)
}

/// The channel this config raises on: its own `channel` when it names a known one,
/// the default llama.cpp channel otherwise. One reader for every door.
pub fn launch_channel<'a>(cfg: &'a Value) -> &'a str {
    if let Some(named) = cfg["channel"].as_str().filter(|named| ENGINE_CHANNELS.contains(named)) {
        return named;
    }
    default_launch_channel()
}

/// The extra arguments a run config carries, as a flat list: every flag that is
/// neither a named control nor app-owned, each with its value when it has one.
/// The same detection the launch view paints as `customArgs`, so the clean shape's
/// `extra_args` key and the screen's custom list can never disagree.
pub fn extra_args_of(args: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let Some(text) = args[i].as_str() else {
            i += 1;
            continue;
        };
        // A custom entry is a safe short flag or an unowned long option; a dash-prefixed token
        // outside the known and locked sets is captured too, so the launch can NOTE the refusal
        // instead of the word vanishing silently. Every other token is a value of some flag and is
        // skipped.
        if is_custom_flag_token(text)
            || (text.starts_with('-') && !KNOWN_FLAGS.contains(&text) && !LOCKED_FLAGS.contains(&text))
        {
            out.push(args[i].clone());
            // A value is a plain word or number: a dash-prefixed token is always a flag of its own,
            // never this flag's value, so `-fit -lm` reads as two flags, not one flag and a value.
            let next = args.get(i + 1).and_then(|v| v.as_str());
            if next.is_some_and(|n| !n.starts_with('-')) {
                out.push(args[i + 1].clone());
                i += 2;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}


pub fn launch_view(exe_dir: &Path, data_dir: &Path) -> Value {
    let lifecycle = lifecycle_flags(exe_dir, data_dir);
    let Some((path, cfg)) = run_config(exe_dir, data_dir) else {
        return serde_json::json!({
            "ready": false,
            "note": format!(
                "No engine run config in this release: write {}. The models folder is read-only.",
                data_dir.join(RUN_CONFIG_FILE).display()
            )
        });
    };
    let args = cfg["args"].as_array().cloned().unwrap_or_default();
    // Stage 2C-2: the clean llama.cpp + moe_plan shape. A config that already carries the new keys
    // reads them verbatim; a config left over from the worker era reads the migration of its own
    // values, so the screen never shows a Legacy field the launch no longer honours.
    let migrated = migrate_legacy_launch_config(&cfg);
    // Anything in the args that is not one of the named controls is a value the user typed in.
    // The screen lists them so a saved custom flag can be edited or deleted by name.
    let mut custom: Vec<Value> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let Some(text) = args[i].as_str() else {
            i += 1;
            continue;
        };
        if is_custom_flag_token(text) {
            let next = args.get(i + 1).and_then(|v| v.as_str());
            custom.push(serde_json::json!({
                "flag": String::from(text),
                "value": next.filter(|n| !n.starts_with('-')).map(String::from).unwrap_or_default(),
            }));
            if next.is_some_and(|n| !n.starts_with('-')) {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    // What the next start will actually carry, measured from this PC and from the weights file.
    // Beside the pinned values, so a 18.0 that a smaller host cannot hold is visible as the number
    // the launch replaces it with, and a KV cache the file cannot describe is marked unmeasured.
    let hardware_budget = if cfg["engineMode"].as_str() == Some("mock") {
        Value::Null
    } else {
        launch_budget(&cfg, &resolved_model_path(&cfg, exe_dir).unwrap_or_default())
    };
    // What the engine binary on this disk says it accepts. This view reads only the canonical-path
    // and SHA-256 disk cache; a cold GET never spawns `--help`.
    // Pack install, custom registration and the explicit POST probe populate that cache. A release
    // with no engine binary reports no kind and no capabilities rather than assuming flags. The
    // screen needs both forms: the seven switches as a yes-or-no grid, and the exact tokens a launch
    // is allowed to carry for this binary.
    //
    // The page is the binary's own words, which matters for the release's stack: `legacy.exe --help`
    // prints its generate CLI (--pack, --tokens, --gpu, --ple-*, --kv), not a llama.cpp server page,
    // so the llama.cpp switches honestly read false here. `helpChars` is reported beside the grid so
    // a screen can tell "this binary does not name that switch" from "the probe printed nothing".
    let engine_caps = selected_engine(exe_dir, data_dir).map(|(exe, found)| {
        let help = packs::cached_help_for_path(data_dir, &exe);
        let caps = kind::capabilities_of(&help);
        let grid: serde_json::Map<String, Value> = kind::CAPABILITY_FLAGS
            .iter()
            .map(|flag| (String::from(*flag), Value::Bool(caps.has(flag))))
            .collect();
        serde_json::json!({
            "kind": found.label(),
            "helpChars": help.chars().count(),
            "switches": Value::Object(grid),
            "acceptedArgs": kind::capability_args(&caps),
        })
    }).unwrap_or(Value::Null);
    serde_json::json!({
        "ready": true,
        "config": path.display().to_string(),
        "engineMode": cfg["engineMode"].clone(),
        "hardwareBudget": hardware_budget,
        // The managed engine this release carries and the switches its own help page names. Reported,
        // not assumed: a flag the binary never printed is a flag the launch must not pass.
        "engineCapabilities": engine_caps,
        // Package 3: the explicit engine choice - what is chosen, what is effective on this disk,
        // and which binaries are present. The Models screen paints this and writes through
        // `POST /api/engine/kind`; an empty `chosen` means discovery still decides.
        "engineKind": engine_kind_options(exe_dir, data_dir),
        "thinkingBudget": cfg["reasoning_budget_tokens"].clone(),
        "vramReserveMiB": arg_num(&args, "--vram-reserve-mib"),
        "elasticExpertCache": args.iter().any(|f| f.as_str() == Some("--vram-elastic")),
        "residentExperts": args.iter().any(|f| f.as_str() == Some("--resident-experts")),
        "idleUnloadS": cfg["idle_unload_s"].clone(),
        "mtpDraftLayer": arg_of(&args, "--mtp").is_some(),
        // When the draft layer is off the flag is gone from the args, so the path is read back
        // from the config key that remembers it for the next switch on.
        "mtpPath": arg_of(&args, "--mtp").unwrap_or_else(|| cfg["mtpPath"].clone()),
        "specDraft": arg_num(&args, "--spec"),
        "sampling": cfg["sampling"].clone(),
        "maxContext": arg_num(&args, "--max-context"),
        "kv": arg_of(&args, "--kv").unwrap_or(Value::Null),
        "kvResident": arg_num(&args, "--kv-resident"),
        // The memory knobs the engine actually takes: --resident-budget-gib (the RAM ceiling for
        // page-locked experts), --prompt-cache (conversation checkpoints kept between requests) and
        // --expert-cache-per-layer (each layer gets its own VRAM slots).
        "residentBudgetGiB": arg_num(&args, "--resident-budget-gib"),
        "promptCache": arg_num(&args, "--prompt-cache"),
        "expertCachePerLayer": args.iter().any(|f| f.as_str() == Some("--expert-cache-per-layer")),
        // The knobs the launch derives rather than pins, so the screen can show what the next start
        // will actually carry: the pool size, the draft acceptance floor, YaRN, the trained window,
        // the weights' own size and the profile copied out of the weights folder.
        "poolWorkers": arg_num(&args, "--pool-workers"),
        "specMinP": arg_num(&args, "--spec-min-p"),
        "ropeScaling": arg_of(&args, "--rope-scaling").unwrap_or(Value::Null),
        "ropeScale": arg_num(&args, "--rope-scale"),
        "residentHeadroomGiB": cfg["resident_headroom_gib"].clone(),
        // Stage 2C-2: the native llama-server + moe_plan fields. Each one reads the config's own
        // new-shape key, or the migration of a worker-era config, so the screen paints the shape
        // the next raise actually carries. The Legacy-only fields (pack, pack dir, resident budget,
        // expert profile, legacy-vision) are gone from this view with the controls that wrote them.
        "channel": Value::String(launch_channel(&migrated).to_string()),
        "modelPath": migrated["model_path"].clone(),
        "mmprojPath": migrated["mmproj_path"].clone(),
        "noMmprojOffload": migrated["no_mmproj_offload"].clone(),
        "ctxSize": migrated["ctx_size"].clone(),
        "nGpuLayers": migrated["n_gpu_layers"].clone(),
        "nCpuMoe": migrated["n_cpu_moe"].clone(),
        "moeCacheMiB": migrated["moe_cache_mib"].clone(),
        "moeCacheCpuShare": migrated["moe_cache_cpu_share"].clone(),
        "threads": migrated["threads"].clone(),
        "flashAttn": migrated["flash_attn"].clone(),
        "cacheTypeK": migrated["cache_type_k"].clone(),
        "cacheTypeV": migrated["cache_type_v"].clone(),
        "ubatchSize": migrated["ubatch_size"].clone(),
        // Stage 9.9: the batch scheduling pair and the slot cache quota, so the Models screen can
        // paint what the next raise actually carries and write the person's own numbers back.
        "batchSize": migrated["batch_size"].clone(),
        "threadsBatch": migrated["threads_batch"].clone(),
        "slotCacheQuotaMiB": migrated["slot_cache_quota_mib"].clone(),
        "fit": migrated["fit"].clone(),
        // The load-mode / lazy-mode / speculative controls, so the Models screen paints what the
        // next raise actually carries and writes the person's own choices back.
        "loadMode": migrated["load_mode"].clone(),
        "lazyMode": migrated["lazy_mode"].clone(),
        "specMode": migrated["spec_mode"].clone(),
        "specDraftNMax": migrated["spec_draft_n_max"].clone(),
        "specDraftPMin": migrated["spec_draft_p_min"].clone(),
        "extraArgs": migrated["extra_args"].clone(),
        "weightsGiB": Value::from(weights_gib(&resolved_model_path(&cfg, exe_dir).unwrap_or_default())),
        // Whether the next raise will take images. The mmproj beside the weights decides; the screen
        // shows the file it found, so an offer of an attachment is a fact and not a guess.
        "vision": vision_file(&resolved_model_path(&cfg, exe_dir).unwrap_or_default()).is_some(),
        "visionFile": vision_file(&resolved_model_path(&cfg, exe_dir).unwrap_or_default())
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        // A config left over from a mock run names worker options the engine refuses; the screen
        // shows them instead of letting the next start fail with a mystery error.
        "mockFlags": mock_flags_in(&cfg),
        "maxContextCeiling": Value::from(MAX_CONTEXT_CEILING as u64),
        // The sizes the interface may offer for the context. The bundle caps its own selector at 32k;
        // this layer builds the ladder from here, so a longer window is a real choice without editing
        // the minified bundle.
        "contextLadder": Value::Array(
            CONTEXT_LADDER.iter().copied().filter(|size| *size <= MAX_CONTEXT_CEILING as u64).map(|size| Value::from(size)).collect()
        ),
        "kvFormats": Value::Array(budget::kv_types_at(&cfg, exe_dir).iter().map(|f| Value::String(f.clone())).collect()),
        "args": args,
        "customArgs": Value::Array(custom),
        "autoStart": Value::Bool(lifecycle.auto_start),
        // The decoupling switch: true means the next raise brings the HTTP facade up only, and the
        // weights are allocated by the first request. Derived from `autoLoad`, never stored beside it.
        "autoLoad": Value::Bool(lifecycle.auto_load),
        "lazyLoad": Value::Bool(lifecycle.lazy_load()),
    })
}

// Stage 2C-3: `packs_on_disk` is gone. It listed the profile pack folders for the UI's pack picker
// and fed the worker-era pack helpers; the 2C-2 launch view no longer reports a pack list, and the
// refusal-ban vocabulary is read by `api::prompt` scanning `models\packs` itself. The pack folders
// on disk are user data and stay untouched.

/// A context length as the settings bundle writes it: a label ("32k", "512k") or a plain token
/// count. A label is multiplied by 1024, so "200k" is 204 800 and "384k" is 393 216 - the same
/// numbers the ladder offers. Anything that is not a number or a k-label yields None, and the caller
/// refuses rather than guessing a window.
pub fn context_tokens_of(v: &Value) -> Option<u64> {
    match v {
        Value::Number(n) => n.as_f64().filter(|f| *f >= 1.0).map(|f| f as u64),
        Value::String(s) => {
            let text = s.trim().to_lowercase();
            if let Some(rest) = text.strip_suffix('k') {
                let n: f64 = rest.trim().parse().ok()?;
                return Some((n * 1024.0).round() as u64);
            }
            text.parse::<u64>().ok()
        }
        _ => None,
    }
}

/// A KV format as the bundle writes it: "INT8", "Q4_0", "FP16", "K8V4". Folded to the name the
/// engine takes; an unknown name yields None so the caller can name the accepted set.
pub fn kv_format_of(v: &Value) -> Option<String> {
    let raw = v.as_str()?.trim().to_lowercase();
    match raw.as_str() {
        "fp16" | "f16" => Some("fp16".to_string()),
        "int8" | "q8_0" | "q8" => Some("int8".to_string()),
        "q4_0" | "q4" => Some("q4_0".to_string()),
        "k8v4" => Some("k8v4".to_string()),
        other => KV_FORMATS.contains(&other).then(|| other.to_string()),
    }
}

/// The same read, but against the types THIS engine binary names on its own help page. A spelling the
/// binary itself lists is carried verbatim: the fold above maps `q8_0` onto `int8` because the shipped
/// `legacy.exe` has no q8_0, and on a binary whose page prints both types that fold would quietly
/// replace the type a person chose with a different one. With no help page the accepted list is
/// [`KV_FORMATS`] and the answer is identical to [`kv_format_of`].
pub fn kv_format_asked(v: &Value, accepted: &[String]) -> Option<String> {
    let raw = v.as_str()?.trim().to_lowercase();
    if accepted.iter().any(|held| held == &raw) {
        return Some(raw);
    }
    let folded = kv_format_of(v)?;
    if accepted.iter().any(|held| held == &folded) {
        return Some(folded);
    }
    None
}

/// A switch the bundle writes as a word ("On"/"Off") or as a real boolean.
fn switch_of(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.trim().to_lowercase().as_str() {
            "on" | "true" | "yes" | "1" => Some(true),
            "off" | "false" | "no" | "0" => Some(false),
            _ => None,
        },
        Value::Number(n) => n.as_f64().map(|f| f != 0.0),
        _ => None,
    }
}


/// The mock-only flags a config still carries. Empty means the config is a real-engine config.
pub fn mock_flags_in(cfg: &Value) -> Vec<String> {
    cfg["args"]
        .as_array()
        .map(|args| {
            args.iter()
                .filter_map(|f| f.as_str())
                .filter(|f| MOCK_FLAGS.contains(f))
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}

// Stage 2C-3: `mock_worker_flags` and `owner_attest_key` are gone. The mock replay no longer
// rides a worker argv - Stage 2C-1 moved it into the standalone mock hook, which reads the
// script keys straight from the config - and the owner-pipe attestation key belonged to the
// retired worker's `--owner-fd` contract. A direct llama-server raise carries no owner pipe.

/// Whether something already listens on `port`. A quick connect, never a conversation. The socket is
/// set to TCP_NODELAY before it is dropped: a loopback probe must not sit in Nagle's wait, and hyper's
/// own connector already sets the flag for every HTTP connection this app makes.
pub fn port_open(port: u16) -> bool {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    match std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(120)) {
        Ok(stream) => {
            let _ = stream.set_nodelay(true);
            true
        }
        Err(_) => false,
    }
}

/// The same probe without blocking the caller. `port_open` above parks an OS thread for up to 120 ms;
/// inside the async runtime that thread is the one serving requests and pumping the window, so every
/// route that asks about 8080 while a stream is live uses this instead.
pub async fn port_open_async(port: u16) -> bool {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    match tokio::time::timeout(Duration::from_millis(120), tokio::net::TcpStream::connect(addr)).await {
        Ok(Ok(stream)) => {
            let _ = stream.set_nodelay(true);
            true
        }
        Ok(Err(_)) => false,
        Err(_) => false,
    }
}

/// A managed engine is Running only when its tracked pid is alive AND that pid owns the listener.
/// A bare open port is never enough: another process may have taken the loopback port.
pub fn port_owned_by_pid(pid: u32, port: u16) -> bool {
    if !process_alive(pid) {
        return false;
    }
    #[cfg(windows)]
    {
        match crate::win::listen_pids_on_port(port) {
            Ok(rows) => rows.iter().any(|(_, owner)| *owner == pid),
            Err(_) => false,
        }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// The kernel facts gathered for one sidecar candidate. Job membership is supplementary only:
/// `IsProcessInJob(..., NULL, ...)` describes membership in any job, not ownership by this app.
struct OrphanProcessFacts {
    active: bool,
    created: Option<u64>,
    image: Option<String>,
    job_member: Option<bool>,
}

/// Every strong ownership fact must match before a candidate can be ended. The pure decision keeps
/// the safety rule testable without starting or terminating a real engine process.
fn verified_orphan_ownership(
    record: &Value,
    file_port: u16,
    root: &Path,
    pid: u32,
    me: u32,
    ancestors: &std::collections::HashSet<u32>,
    facts: OrphanProcessFacts,
) -> bool {
    let _supplementary_job_member = facts.job_member;
    if pid == 0 || pid == me || ancestors.contains(&pid) || !facts.active {
        return false;
    }
    if record["pid"].as_u64() != Some(u64::from(pid))
        || record["raisedBy"].as_str() != Some("unstrata.exe")
        || record["launcher"].as_str() != Some("llama-server")
        || record["port"].as_u64() != Some(u64::from(file_port))
        || !record["model"].is_string()
        || !record["weights"].is_boolean()
    {
        return false;
    }
    let Some(started) = record["startedAtMs"].as_u64() else {
        return false;
    };
    let Some(created) = facts.created else {
        return false;
    };
    if created.abs_diff(started) > 5000 {
        return false;
    }
    let Some(exe) = record["exe"].as_str() else {
        return false;
    };
    let Ok(exe_real) = Path::new(exe).canonicalize() else {
        return false;
    };
    if !exe_real.starts_with(root) {
        return false;
    }
    let Some(image) = facts.image else {
        return false;
    };
    let Ok(image_real) = Path::new(&image).canonicalize() else {
        return false;
    };
    let image_shown = crate::compat::strip_verbatim_prefix(&image_real.display().to_string()).to_lowercase();
    let exe_shown = crate::compat::strip_verbatim_prefix(&exe_real.display().to_string()).to_lowercase();
    image_shown == exe_shown
}

/// Ends engine processes that belong to THIS release tree and survived a previous window.
///
/// Two hard rules, because this app can be running inside a live engine of its own:
///   * a candidate must live under `exe_dir` - anything outside our tree is never touched;
///   * a candidate in our own parent chain is never touched, so whatever runtime raised this window
///     can never be reaped by us.
/// Returns the lines it ended, for the log and for `/api/engine`.
pub fn reap_owned_strays(exe_dir: &Path, data_dir: &Path) -> Vec<String> {
    let Ok(root) = exe_dir.canonicalize() else {
        return vec![String::from("the release root could not be canonicalized; nothing was ended")];
    };
    let rows = match crate::win::process_rows() {
        Ok(rows) => rows,
        Err(reason) => return vec![format!("the process census refused: {reason}; nothing was ended")],
    };
    let me = std::process::id();
    let mut parent_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for (pid, parent, _) in rows {
        parent_of.insert(pid, parent);
    }
    let mut ancestors: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut cursor = me;
    for _ in 0..32 {
        ancestors.insert(cursor);
        match parent_of.get(&cursor) {
            Some(next) if *next != cursor && *next != 0 => cursor = *next,
            _ => break,
        }
    }
    let mut ended: Vec<String> = Vec::new();
    let Ok(entries) = std::fs::read_dir(data_dir.join("sidecar")) else {
        return ended;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(port_text) = name.strip_prefix("engine-").and_then(|rest| rest.strip_suffix(".json")) else {
            continue;
        };
        let Ok(file_port) = port_text.parse::<u16>() else {
            continue;
        };
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let Ok(record) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let Some(pid) = record["pid"].as_u64().and_then(|value| u32::try_from(value).ok()) else {
            continue;
        };
        let Some(process) = crate::win::open_process_handle(pid) else {
            continue;
        };
        let Some((created, image)) = process.identity() else {
            continue;
        };
        let facts = OrphanProcessFacts {
            active: process.active(),
            created: Some(created),
            image: Some(image),
            job_member: crate::win::child_in_job(pid),
        };
        if !verified_orphan_ownership(&record, file_port, &root, pid, me, &ancestors, facts) {
            continue;
        }
        // Terminate the same process object that supplied the identity facts. A reused PID cannot
        // turn this into a kill of an unrelated process.
        if process.terminate() {
            ended.push(format!("llama-server pid {pid}: ended from a validated sidecar"));
        } else {
            ended.push(format!("llama-server pid {pid}: could not be ended (left alone)"));
        }
    }
    for line in &ended {
        crate::log(data_dir, &format!("reap of our own leftovers: {line}\n"));
    }
    ended
}

/// The modest floor a weights raise is charged when the model's own size cannot be read: the engine's
/// buffers and working set for the smallest model this release can serve. A tiny model is priced by this
/// floor, not by a host-wide threshold - a 0.5 GB tester on a machine already holding a big model is a
/// start this release can honour, and the old host-wide number refused exactly the small models a test
/// machine, or a second window, would reach for.
const MIN_ENGINE_FOOTPRINT_GIB: f64 = 2.5;
/// The safety margin a weights raise is charged on top of the weights themselves: the KV cache the
/// launch will hold, the compute buffers, and the slack that keeps a busy machine from being pushed into
/// a swap storm by the first batch.
const WEIGHT_SAFETY_MARGIN_GIB: f64 = 2.0;

/// The free RAM a weights raise needs, priced from the model's OWN footprint: the OS reserve of this
/// machine plus the larger of the modest engine floor and the weights plus the safety margin. A small
/// model is charged its own size, not the host's whole threshold; a large model is charged what it really
/// carries. `weights_gib` is 0 when the file's size cannot be read, and the floor carries the charge.
pub fn weight_raise_need_gib(total_gib: f64, weights_gib: f64) -> f64 {
    hardware::os_reserve_gib(total_gib) + (weights_gib + WEIGHT_SAFETY_MARGIN_GIB).max(MIN_ENGINE_FOOTPRINT_GIB)
}

/// The comparison the guard makes: does `free_mb` of free RAM admit a start that needs `need_gib`? One
/// place, so the guard and its tests answer the same question with the same rounding.
pub fn ram_admits(free_mb: u64, need_gib: f64) -> bool {
    free_mb >= (need_gib * 1024.0).round() as u64
}

/// The total size of a weights set in GiB: every GGUF shard the launch names plus the mmproj that pairs
/// with it. A path that cannot be read contributes nothing, and the modest floor carries the charge. A
/// `-0000N-of-M` name is priced as its whole family, so a two-shard launch is charged both parts once.
fn weights_set_gib(model: &str) -> f64 {
    let path = Path::new(model);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let shard_prefix = stem.split("-0000").next().unwrap_or(stem);
    let is_shard = shard_prefix != stem;
    let mut total: u64 = 0;
    if is_shard {
        if let Some(parent) = path.parent() {
            if let Ok(entries) = std::fs::read_dir(parent) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if name.ends_with(".gguf") && name.starts_with(shard_prefix) {
                        if let Ok(meta) = std::fs::metadata(&p) {
                            total += meta.len();
                        }
                    }
                }
            }
        }
    } else if let Ok(meta) = std::fs::metadata(path) {
        total += meta.len();
    }
    if let Some(mm) = vision_file(model) {
        if let Ok(meta) = std::fs::metadata(&mm) {
            total += meta.len();
        }
    }
    total as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// The guard that keeps the blue screen away. The threshold is priced from the raise itself: an idle
/// service is charged the OS reserve plus a small working margin, and a weights raise is charged the OS
/// reserve plus what THOSE weights carry (`weight_raise_need_gib`) - a small model on a machine already
/// holding a big one is no longer refused by a host-wide number that has nothing to do with its size.
/// Returns Err with the honest reason when a start would page the machine to death, or when no loopback
/// port in the engine band is free. A mock start loads no weights, so only the port rule applies.
///
/// The idle case is D7-1's: a lazy raise brings up the HTTP facade and pages no weight byte until a
/// request asks for one, so it is charged the OS reserve plus `IDLE_RAISE_MARGIN_GIB`, and the weights
/// charge belongs to `load_guard`, which runs where the weights are actually asked for. The protection
/// does not disappear; it moves to the moment the memory is really taken.
/// The one RAM-refusal sentence both memory doors speak. The census, the "who" explanation and the
/// arithmetic were written twice - once in `start_guard`, once in `load_guard` - and the two copies
/// drifted ("Close it." versus "Free it.", one carrying the model note, the other not). The builder
/// takes only what differs between the doors; the sentence shape itself lives here once.
///
/// "Refused: something else is holding memory" told nobody anything. When the census comes back
/// empty the honest sentence says so and names the two remaining explanations, instead of pointing
/// at a phantom process the person cannot go and close.
fn ram_refusal(
    free_mb: u64,
    need_mb: u64,
    total_gib: f64,
    os_reserve_gib: f64,
    floor_gib: f64,
    what: &str,
    margin_wording: &str,
    model_note: &str,
    holders_verb: &str,
    lead_before_who: &str,
    closing: &str,
) -> String {
    let holders = top_memory_processes(3);
    let named: Vec<String> = holders.iter().map(|(n, mb)| format!("{n} {mb} MB")).collect();
    let who = if named.is_empty() {
        "No single process stands out, so the room is held by the system cache or by a process this \
         app is not allowed to open."
            .to_string()
    } else {
        format!("{} is holding memory. {holders_verb}", named.join(", "))
    };
    format!(
        "Free RAM {free_mb} MB is below the {need_mb} MB {what} needs on a {total_gib:.1} GiB machine: short by {} MB. The OS and this app keep {os_reserve_gib:.1} GiB, plus a {floor_gib:.1} GiB {margin_wording}.{model_note} {lead_before_who}{who} {closing}",
        need_mb.saturating_sub(free_mb)
    )
}

pub fn start_guard(mock: bool, model: Option<&str>) -> Result<(), String> {
    // Fix 8 (7A.1b): the port is hunted, not assumed. This is the launch path, and it is the one place
    // that claims a loopback port for the service; every other door reads the claim back through
    // `engine_port`. A single held port is no longer a dead launch - only a band with nothing free is.
    let port = claim_engine_port();
    if port_open(port) {
        return Err(format!(
            "Every loopback port from {} to {} is held by another process, so UnStrata_V2 cannot raise an engine of its own",
            engine_port_base(),
            engine_port_base() + engine_port_band() - 1
        ));
    }
    if mock {
        return Ok(());
    }
    let total = hardware::total_ram_gib();
    let os_reserve = hardware::os_reserve_gib(total);
    let idle = model.is_none();
    let weights_gib = model.map(weights_set_gib).unwrap_or(0.0);
    let need_gib = if idle { os_reserve + IDLE_RAISE_MARGIN_GIB } else { weight_raise_need_gib(total, weights_gib) };
    let need_mb = (need_gib * 1024.0).round() as u64;
    let floor = need_gib - os_reserve;
    let free = hardware::free_ram_mb();
    if !ram_admits(free, need_gib) && std::env::var("UNSTRATA_V2_START_FORCE").unwrap_or_default() != "1" {
        let what = if idle { "an idle service with nothing resident" } else { "a start that pages the weights" };
        // The refusal names the weights this raise carries, so a person sees WHY a small model was
        // charged little or a large one was charged a great deal, instead of a host-wide number.
        let model_note = if !idle && weights_gib > 0.0 {
            format!(" The model this raise names carries {:.1} GiB of weights.", weights_gib)
        } else {
            String::new()
        };
        return Err(ram_refusal(
            free,
            need_mb,
            total,
            os_reserve,
            floor,
            what,
            if idle { "service margin" } else { "the weights this model carries plus the safety margin" },
            &model_note,
            "Close it.",
            "",
            "Then press Start Service on the Models screen.",
        ));
    }
    Ok(())
}

/// The memory gate for a WEIGHT load, which is where the memory is actually taken. It prices the load
/// from the weights themselves (`weight_raise_need_gib`), the same measure `start_guard` charges a
/// weights raise: a service may come up idle on a machine that could not hold these weights, and the
/// person learns that when they ask for the weights, from this sentence naming what they carry.
pub fn load_guard(model: Option<&str>) -> Result<(), String> {
    let total = hardware::total_ram_gib();
    let os_reserve = hardware::os_reserve_gib(total);
    let weights_gib = model.map(weights_set_gib).unwrap_or(0.0);
    let need_gib = weight_raise_need_gib(total, weights_gib);
    let need_mb = (need_gib * 1024.0).round() as u64;
    let floor = need_gib - os_reserve;
    let free = hardware::free_ram_mb();
    if !ram_admits(free, need_gib) && std::env::var("UNSTRATA_V2_START_FORCE").unwrap_or_default() != "1" {
        return Err(ram_refusal(
            free,
            need_mb,
            total,
            os_reserve,
            floor,
            "loading these weights",
            "margin for the weights",
            "",
            "Free it.",
            "The service is up and idle; ",
            "Then press Load model again.",
        ));
    }
    Ok(())
}

/// What a start would run, without running it. `/api/engine` shows this so the screen can say
/// whether the engine is even raisable on this PC.
/// The vision file that pairs with a weight file: a `*mmproj*.gguf` sitting beside it. Stage 2C-3:
/// the upstream server reads the mmproj directly - the retired `legacy-vision.exe` encoder and its
/// pairing are gone - so the file's presence IS the capability, bound from the weights folder and
/// never from a wish. Nothing outside this release's own folders is read: the search stays in the
/// weights folder.
pub fn vision_file(model: &str) -> Option<PathBuf> {
    let folder = Path::new(model).parent()?;
    let model_name = Path::new(model)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_lowercase();
    let roots = vec![folder.to_path_buf()];
    let data_dir = Path::new("");
    // HOTFIX: universal pairing. A folder may hold several projectors - a quant-specific one and
    // the repository's universal `mmproj-BF16.gguf` / `mmproj-F16.gguf`. The rank decides which
    // pairs with THESE weights: a projector that names the weights' own quant first, then the
    // universal precision projectors (BF16 / F16 pair with every quant of the repository), then
    // any other projector as the last honest fallback. The old sort picked the alphabetically
    // first name, which could seat a family-specific projector of a DIFFERENT model in front of
    // the pair this file belongs to.
    let mut ranked: Vec<(u8, String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(folder).ok()? {
        let path = entry.ok()?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
        if !name.contains("mmproj") || !name.ends_with(".gguf") {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            return None;
        };
        if reparse_metadata(&meta) || !meta.is_file() {
            continue;
        }
        if confined_model_candidate(&roots, data_dir, &path).is_none() {
            continue;
        }
        let quant_tagged = quant_in_name(&model_name).is_some_and(|q| name.contains(&q));
        let universal = name.contains("bf16") || name.contains("f16") || name.contains("fp16");
        let rank = if quant_tagged { 0 } else if universal { 1 } else { 2 };
        ranked.push((rank, name, path));
    }
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked.first().map(|(_, _, path)| path.clone())
}

/// The quant tag a GGUF file name carries, lowercased (`q4_k_xl`, `q8_0`, ...), or None. The same
/// spelling rule the catalog reader uses: a `Q` / `IQ` / `TQ` digit run followed by its letters.
fn quant_in_name(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut at = 0usize;
    while at < bytes.len() {
        let b = bytes[at];
        if (b == b'q' || b == b'i' || b == b't')
            && at + 1 < bytes.len()
            && bytes[at + 1].is_ascii_digit()
        {
            let mut end = at + 2;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            let tag = &lower[at..end];
            // A shard tail or a word that merely starts with q is not a quant: require at least
            // one letter after the digit (`q4_k_xl`, `q8_0`), and skip bare `qwen`-style words.
            if tag.len() > 2 && tag[1..].chars().next().is_some_and(|c| c.is_ascii_digit()) {
                return Some(tag.to_string());
            }
        }
        at += 1;
    }
    None
}

// Stage 2C-3: `vision_on` and `vision_pair` are gone. The `--vision` flag and the `legacy-vision.exe`
// encoder pairing belonged to the retired stack's worker contract; the upstream server takes images
// through the mmproj beside the weights, so the capability is the file's presence alone.

/// Whether this release can take images at all: the mmproj beside the weights the run config names.
/// The chat layer asks this before forwarding image parts, so a request the engine would refuse is
/// refused here with the folder that is missing named.
pub fn vision_ready(exe_dir: &Path, data_dir: &Path) -> bool {
    match run_config(exe_dir, data_dir) {
        Some((_, cfg)) => vision_file(&resolved_model_path(&cfg, exe_dir).unwrap_or_default()).is_some(),
        None => false,
    }
}

pub fn plan(exe_dir: &Path, data_dir: &Path) -> Value {
    // Stage 2C-3: the plan answers for the one engine this release raises. The uv/python/worker
    // columns are gone with the worker stack; `ready` is the direct raise's own answer - a binary
    // on disk and weights named by the config.
    let engine = selected_engine(exe_dir, data_dir).map(|(exe, _)| exe);
    let config = run_config(exe_dir, data_dir);
    let model = config.as_ref().and_then(|(_, cfg)| model_path(cfg));
    // The two lifecycle facts, read from the config this function already holds.
    let auto_load = config.as_ref().map(|(_, cfg)| weights_at_start_in(cfg)).unwrap_or(false);
    let auto_start = auto_start_enabled(exe_dir, data_dir);
    serde_json::json!({
        "ready": engine.is_some() && model.is_some(),
        "port": engine_port(),
        "launcher": "llama-server",
        "worker": String::from("no API worker: this release raises llama-server directly"),
        "engine": engine.map(|p| p.display().to_string()).unwrap_or_else(|| "no engine package installed".into()),
        "config": config.as_ref().map(|(p, _)| p.display().to_string()).unwrap_or_default(),
        "model": model.clone().unwrap_or_else(|| "the run config names no weights".into()),
        // Whether images can be taken at all: the mmproj beside the weights decides, not a setting.
        "vision": vision_file(&model.clone().unwrap_or_default()).is_some(),
        "visionFile": vision_file(&model.clone().unwrap_or_default()).map(|p| p.display().to_string()).unwrap_or_default(),
        "freeRamMb": hardware::free_ram_mb(),
        // The start threshold is computed from this PC's RAM, not from a constant: a 16 GB host
        // needs 8 GiB free, a 32 GB host 11.5 GiB. `minFreeRamMb` is kept as the same measured
        // number so a screen that still reads it gets the truth instead of a stale 16 000.
        "requiredFreeMb": (hardware::required_free_gib(hardware::total_ram_gib()) * 1024.0).round() as u64,
        "minFreeRamMb": (hardware::required_free_gib(hardware::total_ram_gib()) * 1024.0).round() as u64,
        "totalRamGiB": round2(hardware::total_ram_gib()),
        "osReserveGiB": round2(hardware::os_reserve_gib(hardware::total_ram_gib())),
        "physicalCores": hardware::cpu_geometry().0,
        "logicalThreads": hardware::cpu_geometry().1,
        "topologyKnown": hardware::cpu_geometry().2,
        // The batch slots a start would ask the server for (`parallel` -> the engine's `--batch N`).
        "parallelSlots": parallel_slots(hardware::total_ram_gib(), hardware::cpu_geometry().0),
        "enginePortOpen": port_open(engine_port()),
        // The same two facts every other door prints, read from the same place. This row used to print
        // a hard `autoLoad: false` beside a hard `autoStart` rule of its own, so the plan disagreed with
        // `/api/health` and with `/api/engine` about what the next raise does.
        "autoLoad": auto_load,
        "autoStart": auto_start,
        "lazyLoad": !auto_load,
        "weightsAtStart": auto_load,
    })
}

/// Raise the engine with the weights the run config names.
pub fn start(exe_dir: &Path, data_dir: &Path) -> Result<Running, String> {
    start_with_model(exe_dir, data_dir, None)
}

// Stage 2C-3: the pack binding is gone with the worker stack. `PACK_NAME`, `pack_dir`,
// `pack_dir_for`, `pack_serves`, `pack_note` and `PATH_FLAGS` served the retired `--pack`
// contract - the argument builder that always bound a pack folder for `legacy.exe`. The upstream
// server takes a GGUF directly and needs no pack. The pack folders themselves under
// `models\packs` stay on disk as user data; the refusal-ban vocabulary reader in the api module
// scans them for their tokenizer without going through a pack binding.



// Stage 2C-3: `weights_present`, `repoint_path`, `repoint_paths`, `stage_expert_profile`,
// `profile_key` and `expert_profile_args` are gone. The weights check belonged to the worker's
// start sequence - the direct launch names its file and refuses with its own sentence when it is
// missing. The path repointing and the expert-profile staging served the retired `--pack` /
// `--expert-profile` argv contract; the direct launch resolves every path it needs through
// `resolve_launch_path` and carries no expert profile flag.

// Stage 2C-3: `repoint_cwd`, `repoint_tokenizer`, `bind_pack`, `with_model` and the `Planned`
// struct are gone. They built the worker's argv - the config's own arguments with the pack bound,
// the model swapped in and the paths repointed for the release folder. The direct launch builds
// its own argv in `llama_server_argv` from the help page, the shard scan and the measured card
// room, and takes the weights file the action names.

// Stage 2C-3: `lookup_cache_file`, `lookup_for_launch` and `planned_args` are gone. Prompt lookup
// was bound in the worker's argv builder from the config's `lookupDraftMax` and the engine help
// page; the direct launch carries no lookup flags, and the kind module's `lookup_plan` remains
// pinned by its own tests for any future raise that asks for it. The planned-argv fingerprint the
// Load route compared against died with the worker's `/load` contract: a direct launch reads the
// whole shard set at spawn, so there is no idle tree to hand new flags to.

// Stage 2C-3: `stable_worker_env` is gone. The LEGACY_* and PYTHON* environment block described
// the python worker's world; a direct llama-server raise is spawned with the release folder as its
// working directory and carries no worker environment.

/// The fingerprint of a launch: the final argument list plus the environment block that describes
/// the profile. FNV-1a over the joined list: this is a comparison, not a security boundary. A direct
/// llama-server raise signs its argv with an empty environment block.
fn normalized_launch_arg_is_excluded(arg: &str) -> bool {
    let flag = arg.split('=').next().unwrap_or(arg).to_ascii_lowercase();
    matches!(
        flag.as_str(),
        "--api-key-file"
            | "--api-key"
            | "--port"
            | "--host"
            | "--slot-save-path"
            | "--auth"
            | "--authorization"
            | "--token"
            | "--access-token"
            | "--bearer-token"
            | "--header"
            | "--proxy"
            | "--url"
            | "--ssl-key-file"
    )
}

fn normalized_launch_args(args: &[String]) -> Vec<String> {
    let mut filtered = Vec::new();
    let mut skip_value = false;
    for arg in args {
        if skip_value {
            skip_value = false;
            continue;
        }
        if normalized_launch_arg_is_excluded(arg) {
            // Every excluded option above takes a separate value unless it uses `=value`.
            skip_value = !arg.contains('=');
            continue;
        }
        filtered.push(arg.clone());
    }
    filtered
}

fn sensitive_signature_env_key(key: &str) -> bool {
    let folded = key.to_ascii_lowercase();
    folded.contains("token")
        || folded.contains("secret")
        || folded.contains("password")
        || folded.contains("credential")
        || folded.contains("authorization")
        || folded.contains("api_key")
        || folded.contains("api-key")
        || folded.contains("apikey")
        || folded == "auth"
}

pub fn launch_signature(args: &[String], env: &[(String, String)]) -> String {
    let mut parts = normalized_launch_args(args);
    for (key, value) in env {
        if !sensitive_signature_env_key(key) {
            parts.push(format!("{key}={value}"));
        }
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2333;
    for part in &parts {
        for byte in part.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100_0000_0000_01b3);
        }
        hash ^= 0x1f;
        hash = hash.wrapping_mul(0x100_0000_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Add the resolved binary and its content identity to the canonical launch signature. The
/// fingerprint is comparison-only and never prints the binary path or any credential.
pub fn launch_signature_with_binary(
    args: &[String],
    env: &[(String, String)],
    binary: &Path,
    binary_identity: &str,
) -> String {
    let canonical = binary.canonicalize().unwrap_or_else(|_| binary.to_path_buf());
    let mut parts = args.to_vec();
    parts.push(format!("binary={}", crate::lexical_path(&canonical).display()));
    parts.push(format!("binary-identity={binary_identity}"));
    launch_signature(&parts, env)
}

fn fingerprint_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut clean = serde_json::Map::new();
            for (key, value) in map {
                let folded = key.to_ascii_lowercase();
                let compact: String = folded.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
                if matches!(
                    compact.as_str(),
                    "freerammb"
                        | "freeramgib"
                        | "ramfreemb"
                        | "ramfreegib"
                        | "vramroommib"
                        | "vramcurrentmib"
                        | "vramfreemib"
                        | "vramfreegib"
                        | "wddmcurrent"
                        | "wddmcurrentmib"
                        | "commitfreegib"
                        | "freecommitmb"
                        | "freecommitgib"
                ) {
                    continue;
                }
                if folded.contains("api_key") || folded.contains("apikey")
                    || folded == "token" || folded == "boot_token" || folded == "api_token"
                    || folded == "access_token" || folded == "refresh_token" || folded.ends_with("_token")
                    || folded.contains("bearer") || folded.contains("authorization")
                    || folded == "auth" || folded.ends_with("auth") || folded == "externalkey"
                    || folded.contains("secret") || folded.contains("password") || folded.contains("credential")
                {
                    continue;
                }
                if matches!(key.as_str(), "args" | "customArgs" | "extra_args" | "custom_args") {
                    if let Some(args) = value.as_array() {
                        let strings: Vec<String> = args.iter().filter_map(Value::as_str).map(String::from).collect();
                        clean.insert(key.clone(), Value::Array(normalized_launch_args(&strings).into_iter().map(Value::String).collect()));
                        continue;
                    }
                }
                clean.insert(key.clone(), fingerprint_json(value));
            }
            Value::Object(clean)
        }
        Value::Array(values) => Value::Array(values.iter().map(fingerprint_json).collect()),
        other => other.clone(),
    }
}

fn normalized_file(path: &Path) -> String {
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    crate::lexical_path(&canonical).display().to_string()
}

/// Deterministic inputs captured before any live VRAM/RAM sizing. Dynamic offload flags are
/// intentionally absent: an already-running 50 GB model must not look like a different launch just
/// because its memory is now occupied.
pub fn deterministic_launch_fingerprint(
    data_dir: &Path,
    model_path: &Path,
    engine: &Path,
    cfg: &Value,
) -> Result<String, String> {
    let identity = packs::binary_identity_for_launch(engine)?;
    let model_name = model_path.display().to_string();
    let profile = packs::profile_for_model(data_dir, &model_name);
    let mmproj = vision_file(&model_name).map(|path| {
        let identity = packs::binary_identity_for_launch(&path).ok();
        let content = identity.map(|entry| entry.sha256).unwrap_or_else(|| {
            std::fs::metadata(&path)
                .map(|meta| format!("{}:{}", meta.len(), meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0)))
                .unwrap_or_else(|_| String::from("unavailable"))
        });
        format!("{}={content}", normalized_file(&path))
    }).unwrap_or_default();
    let capability_controls = packs::cached_capabilities_for_path(data_dir, engine).map(|caps| {
        serde_json::json!({
            "supports_fit": caps.supports_fit,
            "supports_ctx_checkpoints": caps.supports_ctx_checkpoints,
            "checkpoint_min_step_flag": caps.checkpoint_min_step_flag,
            "supports_no_cache_idle_slots": caps.supports_no_cache_idle_slots,
            "supports_cache_disk": caps.supports_cache_disk,
            "supports_load_mode": caps.supports_load_mode,
            "supports_no_mmproj_offload": caps.supports_no_mmproj_offload,
            "supports_moe_cache_fit": caps.supports_moe_cache_fit,
            "supports_reasoning_format": caps.supports_reasoning_format,
            "load_mode_mlock_is_mmap_quirk": caps.load_mode_mlock_is_mmap_quirk(),
            "supports_draft_slot_kv": caps.supports_draft_slot_kv(),
            "legacy_load_flags": caps.legacy_load_flags,
            "flags": caps.flags,
            "build_number": caps.build_number
        })
    }).unwrap_or(Value::Null);
    let parts = vec![
        format!("model={}", normalized_file(model_path)),
        format!("config={}", fingerprint_json(cfg)),
        format!("profile={}", fingerprint_json(&profile)),
        format!("capabilities={}", fingerprint_json(&capability_controls)),
        format!("mmproj={mmproj}"),
    ];
    Ok(launch_signature_with_binary(&parts, &[], engine, &identity.sha256))
}

/// Compute the same deterministic inputs for a Load request without reading live free VRAM/RAM.
pub fn deterministic_load_fingerprint(
    exe_dir: &Path,
    data_dir: &Path,
    model_path: &Path,
) -> Result<String, String> {
    let engine = resolve_llama_server(exe_dir, data_dir, Some(model_path))
        .ok_or_else(|| String::from("no llama-server binary is available for this model"))?;
    let cfg = run_config(exe_dir, data_dir).map(|(_, cfg)| cfg).unwrap_or_else(default_launch_config);
    let cfg = packs::apply_profile_to_config(data_dir, &model_path.display().to_string(), cfg);
    deterministic_launch_fingerprint(data_dir, model_path, &engine, &cfg)
}

/// The Load reuse predicate. Occupied memory is deliberately not an input: only the deterministic
/// launch inputs and the host's weights-loaded fact decide whether reuse is safe.
pub fn launch_reuse_matches(running: &str, candidate: &str, weights_loaded: bool) -> bool {
    weights_loaded && !running.is_empty() && running == candidate
}

// Stage 2C-3: `planned_signature` and `load_can_reuse_worker` are gone. The Load route no longer
// compares a planned fingerprint against the worker's: the worker's `/load` contract died with the
// worker stack, and a direct launch answers a Load of weights it already holds from its sidecar,
// then re-raises the tree on anything else.

/* ============================================================================
   Package 3: the direct llama-server launch. Stage 2C-3 made it the only launch.

   Upstream `llama-server.exe` is a plain OpenAI-compatible server: it takes `-m` and a port, and it
   knows nothing about this release's old worker contract. This block raises it directly:
   capability-checked flags only (the binary's own `--help` page decides what rides), the whole
   shard set priced before the card is asked, and the retired stack's proprietary flags kept
   strictly out of its argv - `LOCKED_FLAGS` refuses them at the config door, so the argv filter
   that used to stand here is no longer needed.
   ============================================================================ */

// Stage 2C-3: `LEGACY_ONLY_FLAGS` and `strip_legacy_only` are gone. They filtered the retired
// stack's argv contract out of every llama-server raise. The config door now refuses those flags
// at the write (`LOCKED_FLAGS` in `launch_apply`), so a legacy-only word can never reach a
// config's `args`, and the direct launch writes every flag it carries itself from the help page.

/// Whether a path is safe for a child in its own spelling: ASCII survives BOTH the UTF-16 command line
/// the kernel hands a child and the ANSI code-page spelling a plain `main` may read argv through. Only
/// a path with other characters in it - Cyrillic, CJK, an emoji in a user name - can be mangled.
pub fn is_ascii_path(path: &Path) -> bool {
    path.as_os_str().to_string_lossy().is_ascii()
}

/// The weights path a direct `llama-server` raise hands the child, and the sentence that says what was
/// done with it. An ASCII path is passed exactly as the person wrote it; a non-ASCII one is passed in
/// the kernel's 8.3 short form, which is pure ASCII and therefore survives an engine build that reads
/// its command line through the ANSI code page. `short` is the kernel's answer, injected rather than
/// called, because 8.3 generation is a per-volume switch: a volume that has it turned off answers
/// `None`, and the honest answer there is the long spelling plus a note saying the fallback was
/// refused - never a path that does not exist.
///
/// The engine binary itself never needs this: `CreateProcessW` is handed the program in UTF-16, and
/// the child's working directory stays inside `engine\` exactly as the worker path leaves it, so no
/// relative resolution changes for a launch that was already working.
pub fn child_weights_path(path: &Path, short: Option<&str>) -> (String, Option<String>) {
    let own = path.display().to_string();
    if is_ascii_path(path) {
        return (own, None);
    }
    match short {
        Some(form) if form != own && !form.is_empty() => (
            form.to_string(),
            Some(format!(
                "the weights path is not plain ASCII, so the child is handed the kernel's 8.3 form of it: {own} -> {form}"
            )),
        ),
        _ => (
            own.clone(),
            Some(format!(
                "the weights path {own} is not plain ASCII and this volume gives no 8.3 short form, so the long spelling is passed as it stands; move the release tree to an ASCII folder if the engine cannot open it"
            )),
        ),
    }
}

/// Raise `engine\llama-server.exe` directly on a selected `.gguf`. No python worker, no
/// `serve\server.py`, no proprietary run-config requirement: the model file the person picked IS the
/// launch. Stage 2C-3 made this the only raise this release has. The raise joins the kill-on-close
/// job, so closing the window ends it the same way, and every optional flag it carries was named by
/// the binary's own help page.
fn start_llama_server(exe_dir: &Path, data_dir: &Path, model: Option<&str>) -> Result<Running, String> {
    // The kind decision: this path is only reached for a llama-server launch, and the resolved
    // engine is llama-server by construction - `selected_engine` answers None for every binary
    // whose name names no kind this release drives, so the retired `legacy.exe` never reaches here.
    let (_engine, found) = selected_engine(exe_dir, data_dir)
        .ok_or("no engine package: this release raises the upstream llama-server, and no llama-server.exe is installed. Press Install Engine in the window to fetch a llama.cpp build, or place one in engine/ or one of the engine/<channel> folders.")?;
    // Our own leftovers first (the census only ends images under this release folder), then the RAM
    // and port guard. A direct launch always reads weights, so it is charged the weights floor -
    // there is no idle facade in this path and the guard says so honestly.
    for line in reap_owned_strays(exe_dir, data_dir) {
        eprintln!("[unstrata_v2] {line}");
    }
    // The guard charges what THIS raise actually takes: the weightless service costs the OS reserve
    // plus a small working margin, the weights raise is charged the full weights floor. The commit
    // gate itself runs only on the weights path - a service raise never pages a weight byte.
    start_guard(false, model)?;
    // ---- The weightless SERVICE raise: the real llama-server up on its port, answering /health,
    // zero weights resident. No -m, no shard scan, no plan, no commit gate: the service costs a few
    // hundred MB and comes up in a second or two, and the model's tens of GiB are asked for only
    // when a Load does. This is the raise auto-start and Service Start use. ----
    if model.is_none() {
        let engine = resolve_llama_server(exe_dir, data_dir, None)
            .ok_or("no llama-server binary: no channel is installed and there is no legacy engine/llama-server.exe. Press Install Engine in the window to fetch a llama.cpp build, or place one in engine/ or in one of the engine/<channel> folders.")?;
        if kind::kind_of(&engine) != Some(kind::EngineKind::LlamaServer) {
            return Err(format!("the resolved engine is not llama-server: {}", engine.display()));
        }
        let help = packs::ensure_cached_help_for_path(data_dir, &engine)?;
        let mut args: Vec<String> = vec![
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            engine_port().to_string(),
        ];
        if moe_plan::help_supports(help.to_string(), "--offline".to_string()) {
            args.push("--offline".to_string());
        }
        crate::log(
            data_dir,
            "llama-server service raise: the weightless standby - no -m, no shard scan, no commit gate. The service answers /health and waits; the weights are asked for at Load.\n",
        );
        let service_fingerprint = deterministic_launch_fingerprint(data_dir, Path::new(""), &engine, &default_launch_config())?;
        return finish_engine_raise(&engine, found, &mut args, &help, data_dir, "", false, 0.0, None, service_fingerprint);
    }
    // ---- The WEIGHTS raise: the file this action names is the whole requirement. ----
    let Some(raw) = model else {
        // Unreachable: the service branch above returned for every None.
        return Err(String::from("start_llama_server: the weights path was reached with no model named"));
    };
    let Some(model_path) = resolve_launch_model_path(exe_dir, data_dir, raw) else {
        return Err(format!("the weights file {} is not on disk or is not allowed", raw));
    };
    if !model_path.is_file() {
        return Err(format!("the weights file {} is not on disk", model_path.display()));
    }
    let is_gguf = model_path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase() == "gguf")
        .unwrap_or(false);
    if !is_gguf {
        return Err(format!("the llama-server launch takes a .gguf weights file; {} is not one", model_path.display()));
    }
    // Resolve the binary now that the model is known: the auto route reads the weights' profile (quant,
    // MTP) and the GPU to pick the channel, falling back to the legacy binary when the ideal channel is
    // not installed; manual uses the chosen channel strictly. `resolve_llama_server` only ever returns an
    // upstream server binary, so the kind check below keeps the invariant honest rather than trusting it.
    let engine = resolve_llama_server(exe_dir, data_dir, Some(&model_path))
        .ok_or("no llama-server binary: no channel is installed and there is no legacy engine/llama-server.exe. Press Install Engine in the window to fetch a llama.cpp build, or place one in engine/ or one of the engine/<channel> folders.")?;
    if kind::kind_of(&engine) != Some(kind::EngineKind::LlamaServer) && !packs::is_custom_binary(data_dir, &engine) {
        return Err(format!("the resolved engine is not llama-server: {}", engine.display()));
    }
    // The spelling the child is handed. An ASCII path rides as written; a Cyrillic or CJK parent
    // folder is swapped for the kernel's 8.3 form so a build that reads argv through the ANSI code
    // page still finds the file. The scan and the run record keep the true long path either way.
    let kernel_short = if is_ascii_path(&model_path) {
        None
    } else {
        crate::win::short_path(&model_path)
    };
    let (model_for_child, path_note) = child_weights_path(&model_path, kernel_short.as_deref());
    if let Some(note) = path_note.as_deref() {
        crate::log(data_dir, &format!("llama-server weights path: {note}\n"));
    }
    // The help page (primed off-worker by the route) and the shard scan: the two pieces of evidence
    // every optional flag below is decided from.
    let help = packs::ensure_cached_help_for_path(data_dir, &engine)?;
    let capabilities = packs::cached_capabilities_for_path(data_dir, &engine);
    if !is_ascii_path(&model_path) && capabilities.as_ref().map_or(true, |caps| caps.needs_non_ascii_path_warning()) {
        crate::log(data_dir, "llama-server weights path: non-ASCII path with an older or unknown engine build; the 8.3 ASCII fallback remains required for argv safety\n");
    }
    let scan_roots = match model_path.parent() {
        Some(parent) => vec![parent.to_path_buf()],
        None => return Err(String::from("the weights file has no parent directory")),
    };
    let scan = gguf::scan_model_with_validator(&model_path, |candidate| {
        confined_model_candidate(&scan_roots, data_dir, candidate)
    });
    if scan.is_none() && gguf::shard_group_with_validator(&model_path, |candidate| {
        confined_model_candidate(&scan_roots, data_dir, candidate)
    }).is_none() {
        return Err(String::from("the weights shard group failed confinement validation"));
    }
    // A weights file that declares per-layer embeddings but carries no PLE tensor is a broken
    // export: refused here with its reason, never spawned to die mid-load with a bare tensor error.
    if let Some(problem) = scan.as_ref().and_then(gguf::ple_inconsistency) {
        return Err(problem);
    }
    // The live card room: the WDDM budget Windows actually grants, minus what is already in use,
    // clamped by the card's own size. A DXGI that does not answer leaves the room at the static size.
    let (wddm_budget, wddm_current) = hardware::gpu_wddm_mib();
    let vram_total = hardware::gpu_vram_mib();
    let vram_room = if wddm_budget > 0 { vram_total.min(wddm_budget.saturating_sub(wddm_current)) } else { vram_total };
    // The safety reserve: never plan more than (VRAM - 1.60 GiB), so the OS and other card tenants keep
    // their headroom and Windows is not pushed into a silent WDDM system-memory fallback over PCIe.
    let vram_room = (budget::vram_after_reserve(vram_room as f64 / 1024.0) * 1024.0) as u64;
    // The context window: the run config's own `ctx_size` key first, the legacy `--max-context`
    // word next, the shipped default last, and the ceiling is the ceiling - refused with its
    // number, never silently lowered.
    let cfg = run_config(exe_dir, data_dir).map(|(_, c)| c).unwrap_or_else(default_launch_config);
    // Per-model launch overrides are applied in memory. They never rewrite the shared run config,
    // so switching models cannot leak context, vision, FlashAttention or MTP choices to the next one.
    let mut cfg = packs::apply_profile_to_config(data_dir, &model_path.display().to_string(), cfg);
    if let Some(ephemeral_ctx) = ephemeral_ladder_ctx_for(&model_path.display().to_string()) {
        cfg["ctx_size"] = Value::from(ephemeral_ctx);
    } else {
        clear_ephemeral_ladder_ctx();
    }
    let cfg = cfg;
    let launch_fingerprint = deterministic_launch_fingerprint(data_dir, &model_path, &engine, &cfg)?;
    let cfg_args: Vec<Value> = cfg["args"].as_array().cloned().unwrap_or_default();
    let custom_mode_args: Vec<String> = extra_args_of(&cfg_args)
        .into_iter()
        .filter_map(|value| value.as_str().map(String::from))
        .collect();
    let custom_none_requested = direct_commit::load_mode(&custom_mode_args) == "none";
    // The hand-edit trap, named at the door: a top-level extra_args key the argv does not carry is
    // ignored by the launch, so the person hears WHY their hand-edited flag never rode.
    if let Some(note) = hand_edited_extra_args_note(&cfg) {
        crate::log(data_dir, &format!("launch note: {note}\n"));
    }
    let context = context_from_config(&cfg, &cfg_args)?;
    // Stage 9.7b: the clean-shape keys are the person's own numbers. Each one the config names
    // rides the plan ahead of the auto-tuned decision; each one the config leaves silent keeps
    // the auto decision exactly as it was.
    let mut overrides = LaunchOverrides {
        threads: cfg.get("threads").and_then(Value::as_u64),
        flash_attn: cfg.get("flash_attn").and_then(Value::as_str).map(String::from),
        batch_size: cfg.get("batch_size").and_then(Value::as_u64),
        ubatch_size: cfg.get("ubatch_size").and_then(Value::as_u64),
        // Stage 9.9: the config's own batch-thread count rides when it names one; when it is
        // silent the safe default scales to this machine's logical width, so prompt processing
        // uses every hardware thread while the decode count above stays conservative.
        threads_batch: Some(cfg.get("threads_batch").and_then(Value::as_u64).unwrap_or_else(|| {
            let (_, logical, _) = hardware::cpu_geometry();
            batch_threads_for(logical.max(1) as u64)
        })),
        cache_type_k: cfg.get("cache_type_k").and_then(Value::as_str).map(String::from),
        cache_type_v: cfg.get("cache_type_v").and_then(Value::as_str).map(String::from),
        moe_cache_mib: cfg.get("moe_cache_mib").and_then(Value::as_u64),
        moe_cache_cpu_share: cfg.get("moe_cache_cpu_share").and_then(Value::as_f64),
        n_gpu_layers: cfg.get("n_gpu_layers").and_then(Value::as_i64),
        n_cpu_moe: cfg.get("n_cpu_moe").and_then(Value::as_u64),
        fit: cfg.get("fit").and_then(Value::as_bool),
        load_mode: cfg.get("load_mode").and_then(Value::as_str).map(String::from),
        lazy_mode: cfg.get("lazy_mode").and_then(Value::as_str).map(String::from),
        spec_mode: cfg.get("spec_mode").and_then(Value::as_str).map(String::from),
        spec_draft_n_max: cfg.get("spec_draft_n_max").and_then(Value::as_u64),
        spec_draft_p_min: cfg.get("spec_draft_p_min").and_then(Value::as_f64),
        computer_use: cfg.get("computer_use").and_then(Value::as_str).map(String::from),
        kv_resident: cfg.get("kv_resident").and_then(Value::as_u64),
        build_number: packs::cached_capabilities_for_path(data_dir, &engine)
            .and_then(|caps| caps.build_number)
            .map(|n| n as u64),
        gpu_present: None,
        vram_total_mib: None,
    };
    // Probe once for routing and pass both facts into the pure planner. A zero free-room value
    // therefore cannot be mistaken for the absence of a GPU.
    overrides.gpu_present = Some(hardware::gpu_present());
    overrides.vram_total_mib = Some(vram_total);
    let explicit_none = overrides.load_mode.as_deref().is_some_and(|mode| mode.eq_ignore_ascii_case("none"))
        || custom_none_requested;
    // The KV type, folded from the config's own `--kv` word into the spelling llama.cpp lists.
    let kv_type = arg_of(&cfg_args, "--kv")
        .and_then(|v| v.as_str().map(String::from))
        .and_then(|raw| kv_format_of(&Value::String(raw)))
        .map(|folded| match folded.as_str() {
            "int8" => "q8_0".to_string(),
            "fp16" => "f16".to_string(),
            other => other.to_string(),
        })
        .or_else(|| {
            // No explicit KV type and a 16 GiB class card: pick from the ladder by context so a large
            // window stays resident without the user naming a format. Smaller cards keep their default.
            let vram_gib = vram_total as f64 / 1024.0;
            if vram_gib >= 16.0 {
                Some(budget::kv_ladder_for_gpu(vram_gib, context).to_string())
            } else {
                None
            }
        });
    let threads = moe_plan::engine_threading(hardware::cpu_geometry().0 as usize).0 as u64;
    // The reasoning budget the launch carries, resolved from the stored preferences and this model's
    // own thinking capability. A model with no thinking mode answers 0, which the family flags treat as
    // "no --reasoning-budget".
    let reasoning_budget = scan.as_ref().map(|s| effective_thinking_budget(data_dir, Some(model_path.to_string_lossy().as_ref()), s)).unwrap_or(0);
    // The system-RAM readings the load-mode and cache-ram decisions are made from: free RAM for the
    // --load-mode (legacy --no-mmap) fit test, total RAM arg, and the free commit for the cache-ram
    // headroom bound. The mmproj weight bytes come from the file that sits beside the weights.
    let free_ram_bytes = hardware::free_ram_mb() as u64 * 1024 * 1024;
    let total_ram_gib = hardware::total_ram_gib();
    let commit_free_gib = hardware::commit_mb().1 as f64 / 1024.0;
    let mmproj_bytes = vision_file(model_for_child.as_str())
        .and_then(|p| std::fs::metadata(&p).ok())
        .map(|m| m.len() as u64)
        .unwrap_or(0);
    let mut plan = llama_server_argv_with_overrides(
        &overrides,
        Path::new(model_for_child.as_str()),
        engine_port(),
        &help,
        scan.as_ref(),
        vram_room,
        context,
        threads,
        kv_type.as_deref(),
        cfg["cacheRamMiB"].as_u64(),
        reasoning_budget,
        free_ram_bytes,
        total_ram_gib,
        commit_free_gib,
        mmproj_bytes,
    );
    for note in &plan.notes {
        crate::log(data_dir, &format!("llama-server plan: {note}\n"));
    }
    // Stage 5A: the vision pair rides on the argv itself. A projector beside the weights is named
    // with --mmproj when this binary's own help page carries the switch; without the flag the server
    // raises the weights text-only and every image ask finds no encoder. The --no-mmproj-offload
    // decision already rode inside the plan above: the two flags are compatible - one names the file,
    // the other keeps it off the card when the live reserve would be breached.
    if let Some(mmproj) = vision_file(model_for_child.as_str()) {
        let (flags, pair_notes) = mmproj_argv(&help, Some(mmproj.as_path()));
        plan.args.extend(flags);
        for note in &pair_notes {
            plan.notes.push(note.clone());
        }
        crate::log(data_dir, &format!("llama-server vision pair: {}\n", mmproj.display()));
    }
    if let Some(s) = scan.as_ref() {
        crate::log(
            data_dir,
            &format!(
                "llama-server weights: {} part(s) of {}, {} bytes, {} tensors, arch {}, PLE {}, routed experts {}, hybrid interval {}\n",
                s.shards_found, s.shards_declared, s.total_bytes, s.tensors, s.arch, s.has_ple, s.has_experts, s.full_attention_interval
            ),
        );
    }
    if scan.is_none() {
        crate::log(data_dir, "llama-server weights: the shard scan refused this file (not a GGUF v3 header), so no tensor-family evidence was read and no offload override is emitted\n");
    }
    // Keep the launch evidence for the final-argv commit plan below. The guard itself runs after
    // custom and profile overrides, so it prices the argv that will actually be spawned.
    let avail_page_file_gib = hardware::commit_mb().1 as f64 / 1024.0;
    let gib = 1024.0 * 1024.0 * 1024.0;
    let weights_total = scan
        .as_ref()
        .map(|s| s.total_bytes as f64 / gib)
        .filter(|v| *v > 0.0)
        .or_else(|| std::fs::metadata(&model_path).ok().map(|m| m.len() as f64 / gib))
        .unwrap_or(0.0);
    // The readiness clock scales with the shard set: the scan's own byte total when the header
    // was readable, the single file's length otherwise, 0.0 when nothing could be measured.
    let model_gib = scan
        .as_ref()
        .map(|s| s.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        .filter(|v| *v > 0.0)
        .or_else(|| std::fs::metadata(&model_path).ok().map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0)))
        .unwrap_or(0.0);
    let mut args = plan.args;
    // Stage 9.7b: the person's own flags ride last, each gated on this binary's own page. Before
    // this door they were persisted and never delivered; now the config's custom list reaches the
    // engine with its values, and a flag the page never named stands down with a note.
    let mut custom_notes: Vec<String> = Vec::new();
    append_custom_args(&mut args, &mut custom_notes, &help, &cfg_args);
    if custom_none_requested && direct_commit::load_mode(&args) != "none" {
        let Some(replaced) = direct_commit::replace_load_mode(&args, "none") else {
            return Err(String::from("explicit --load-mode none cannot be represented by this engine's argv"));
        };
        args = replaced;
        custom_notes.push(String::from("explicit --load-mode none retained after the planner's automatic mode"));
    }
    for note in &custom_notes {
        crate::log(data_dir, &format!("llama-server plan: {note}\n"));
    }
    packs::apply_profile_arg_overrides(
        data_dir,
        &model_path.display().to_string(),
        &help,
        &mut args,
        vision_file(model_for_child.as_str()).is_some(),
        mmproj_bytes,
        vram_room,
        scan.as_ref().map(|s| s.total_bytes).unwrap_or(0),
    );
    let explicit_load_mode = overrides.load_mode.is_some() || direct_commit::has_load_mode_option(&custom_mode_args);
    let mut override_notes = Vec::new();
    direct_commit::normalize_offload_argv(&mut args, &mut override_notes, &help, explicit_load_mode);
    for note in &override_notes {
        crate::log(data_dir, &format!("llama-server plan: {note}\n"));
    }

    // Price the final argv, not the planner's earlier snapshot. The first guard slot is an
    // aggregate of private weights, WDDM-backed VRAM and host-private projector bytes; KV and the
    // prompt cache retain their own slots. This keeps the existing guard signature and its
    // guard-before-spawn wiring while making post-planner overrides visible to it.
    let cache_ram_mib = direct_commit::final_cache_ram_mib(&args, plan.cache_ram_mib)?;
    let kv_shape = shard_group(&model_path)
        .first()
        .and_then(|path| gguf::gguf_meta(path))
        .or_else(|| gguf::gguf_meta(&model_path));
    let choice = direct_commit::choose_mode(
        &args,
        weights_total,
        vram_room,
        scan.as_ref(),
        mmproj_bytes,
        kv_shape.as_ref(),
        cfg!(windows),
        avail_page_file_gib,
        cache_ram_mib,
        explicit_none,
    );
    let direct_commit::ModeChoice {
        args: chosen_args,
        charges,
        fell_back,
        none_need_gib,
        mmap_need_gib,
    } = choice;
    args = chosen_args;
    if fell_back {
        crate::log(
            data_dir,
            &format!(
                "launch note: automatic --load-mode none needs {none_need_gib:.1} GiB commit, but OS reports {avail_page_file_gib:.1} GiB; falling back to --load-mode mmap, which needs {mmap_need_gib:.1} GiB\n"
            ),
        );
    }
    if let Err(note) = budget::commit_headroom_guard(
        avail_page_file_gib,
        charges.dense_staging_gib(),
        0.0,
        0.0,
        charges.kv_cache_gib,
        cache_ram_mib as f64 / 1024.0,
    ) {
        crate::log(data_dir, &format!("launch refused before the spawn: {note}\n"));
        return Err(note);
    }
    if charges.file_backed && !charges.locked {
        if let Some(note) = budget::mmap_weight_soft_note(
            weights_total,
            charges.vram_resident_gib,
            false,
            avail_page_file_gib,
            hardware::free_ram_mb() as f64 / 1024.0,
        ) {
            crate::log(data_dir, &format!("launch note: {note}\n"));
        }
    }

    let mut launched = capture_launched_snapshot_config(
        model_path.as_path(),
        &args,
        context,
        kv_type.as_deref(),
        overrides.cache_type_k.as_deref(),
        overrides.cache_type_v.as_deref(),
        overrides.flash_attn.as_deref(),
    );
    if let Some(config) = launched.as_mut() {
        config.binary_sha256 = packs::binary_identity_for_launch(&engine)
            .map(|identity| identity.sha256)
            .unwrap_or_default();
        config.model_arch = scan.as_ref().map(|scan| scan.arch.clone()).unwrap_or_default();
    }
    finish_engine_raise(&engine, found, &mut args, &help, data_dir, &model_path.display().to_string(), true, model_gib, launched, launch_fingerprint)
}

static EPHEMERAL_LADDER_CTX: std::sync::LazyLock<std::sync::Mutex<Option<(String, u64)>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(None));

#[derive(Clone, Debug)]
struct AutoLadderRuntime {
    phase: &'static str,
    from_ctx: u64,
    to_ctx: u64,
    started_ms: u64,
}

static AUTO_LADDER_RUNTIME: std::sync::LazyLock<std::sync::Mutex<AutoLadderRuntime>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(AutoLadderRuntime {
        phase: "idle",
        from_ctx: 0,
        to_ctx: 0,
        started_ms: 0,
    }));

pub fn set_ephemeral_ladder_ctx(model_path: &str, ctx: u64) {
    let key = model_key(model_path);
    *EPHEMERAL_LADDER_CTX.lock().unwrap_or_else(|p| p.into_inner()) = Some((key, ctx));
}

pub fn clear_ephemeral_ladder_ctx() {
    *EPHEMERAL_LADDER_CTX.lock().unwrap_or_else(|p| p.into_inner()) = None;
}

#[cfg(test)]
pub fn ephemeral_ladder_ctx() -> Option<u64> {
    EPHEMERAL_LADDER_CTX
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .map(|(_, ctx)| *ctx)
}

pub fn ephemeral_ladder_ctx_for(model_path: &str) -> Option<u64> {
    let key = model_key(model_path);
    let guard = EPHEMERAL_LADDER_CTX.lock().unwrap_or_else(|p| p.into_inner());
    match guard.as_ref() {
        Some((stored, ctx)) if *stored == key => Some(*ctx),
        _ => None,
    }
}

pub fn set_auto_ladder_phase(phase: &'static str, from_ctx: u64, to_ctx: u64) {
    let mut guard = AUTO_LADDER_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    guard.phase = phase;
    guard.from_ctx = from_ctx;
    guard.to_ctx = to_ctx;
    guard.started_ms = if phase == "idle" { 0 } else { now_ms() };
}

pub fn clamp_ladder_ceiling(ceiling: u64, trained_ctx: u64) -> u64 {
    if trained_ctx > 0 { ceiling.min(trained_ctx) } else { ceiling }
}

pub fn auto_ladder_ceiling(exe_dir: &Path, data_dir: &Path, active_model: Option<&str>) -> u64 {
    let ceiling = MAX_CONTEXT_CEILING as u64;
    let Some(model) = active_model.map(str::trim).filter(|m| !m.is_empty()) else {
        return ceiling;
    };
    let disk_cfg = run_config(exe_dir, data_dir)
        .map(|(_, c)| c)
        .unwrap_or_else(default_launch_config);
    let base_cfg = packs::apply_profile_to_config(data_dir, model, disk_cfg);
    let trained_ctx = resolve_launch_model_path(exe_dir, data_dir, model)
        .map(|path| kv_plan(&base_cfg, path.to_string_lossy().as_ref()).trained_context)
        .unwrap_or(0);
    clamp_ladder_ceiling(ceiling, trained_ctx)
}

pub fn auto_ladder_status(exe_dir: &Path, data_dir: &Path, active_model: Option<&str>) -> Value {
    let disk_cfg = run_config(exe_dir, data_dir)
        .map(|(_, c)| c)
        .unwrap_or_else(default_launch_config);
    let enabled = disk_cfg
        .get("auto_ladder")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let model_opt = active_model.map(str::trim).filter(|m| !m.is_empty());
    let base_cfg = match model_opt {
        Some(m) => packs::apply_profile_to_config(data_dir, m, disk_cfg),
        None => disk_cfg,
    };
    let base_args: Vec<Value> = base_cfg["args"].as_array().cloned().unwrap_or_default();
    let base_ctx = context_from_config(&base_cfg, &base_args).unwrap_or(DEFAULT_CONTEXT_TOKENS);
    let eph = match model_opt {
        Some(m) => ephemeral_ladder_ctx_for(m),
        None => None,
    };
    let trained_ctx = model_opt
        .and_then(|m| resolve_launch_model_path(exe_dir, data_dir, m))
        .map(|path| kv_plan(&base_cfg, path.to_string_lossy().as_ref()).trained_context)
        .unwrap_or(0);
    let active_ctx = eph.unwrap_or(base_ctx);
    let rt = AUTO_LADDER_RUNTIME.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let elapsed_ms = if rt.phase != "idle" && rt.started_ms > 0 {
        now_ms().saturating_sub(rt.started_ms)
    } else {
        0
    };
    serde_json::json!({
        "enabled": enabled,
        "phase": rt.phase,
        "fromCtx": rt.from_ctx,
        "toCtx": rt.to_ctx,
        "elapsedMs": elapsed_ms,
        "baseCtx": base_ctx,
        "activeCtx": active_ctx,
        "ephemeral": eph.is_some(),
        "rungs": [262_144u64, 524_288u64, 1_048_576u64],
        "trainedContextTokens": trained_ctx,
        "maxContextCeiling": MAX_CONTEXT_CEILING as u64,
        "ceiling": clamp_ladder_ceiling(MAX_CONTEXT_CEILING as u64, trained_ctx),
    })
}

#[cfg(test)]
mod ephemeral_ladder_tests {
    use super::{
        clear_ephemeral_ladder_ctx, ephemeral_ladder_ctx, ephemeral_ladder_ctx_for,
        set_auto_ladder_phase, set_ephemeral_ladder_ctx, AUTO_LADDER_RUNTIME,
    };

    #[test]
    fn ephemeral_ladder_ctx_is_scoped_and_clearable() {
        let model_a = "C:\\models\\alpha-test.gguf";
        let model_b = "C:\\models\\beta-test.gguf";
        clear_ephemeral_ladder_ctx();
        assert_eq!(ephemeral_ladder_ctx(), None);

        set_ephemeral_ladder_ctx(model_a, 524_288);
        assert_eq!(ephemeral_ladder_ctx_for(model_a), Some(524_288));
        assert_eq!(ephemeral_ladder_ctx_for(model_b), None);

        set_auto_ladder_phase("restarting", 262_144, 524_288);
        {
            let rt = AUTO_LADDER_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
            assert_eq!(rt.phase, "restarting");
            assert_eq!(rt.from_ctx, 262_144);
            assert_eq!(rt.to_ctx, 524_288);
        }

        set_auto_ladder_phase("idle", 0, 0);
        clear_ephemeral_ladder_ctx();
        assert_eq!(ephemeral_ladder_ctx_for(model_a), None);
    }
}

/// The context window a launch carries: the run config's own `ctx_size` key first, the legacy
/// `--max-context` word next, the shipped default last. A named window above the release ceiling
/// is refused with its number, never silently lowered; a word that is not a number falls through
/// to the default, exactly as the inline reading always did.
pub(crate) fn context_from_config(cfg: &Value, cfg_args: &[Value]) -> Result<u64, String> {
    let ceiling = MAX_CONTEXT_CEILING as u64;
    if let Some(asked) = cfg.get("ctx_size").and_then(Value::as_u64) {
        if asked > ceiling {
            return Err(above_ceiling_note(asked, ceiling));
        }
        return Ok(asked);
    }
    if let Some(raw) = arg_of(cfg_args, "--max-context") {
        // The config stores argv values as strings, and a JSON string's Display carries its quotes,
        // so the number is read through as_str - the old to_string parse never once succeeded and
        // every string window silently fell through to the default.
        if let Some(asked) = raw
            .as_f64()
            .map(|n| n as u64)
            .or_else(|| raw.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
        {
            if asked > ceiling {
                return Err(above_ceiling_note(asked, ceiling));
            }
            return Ok(asked);
        }
    }
    Ok(DEFAULT_CONTEXT_TOKENS)
}

fn above_ceiling_note(asked: u64, ceiling: u64) -> String {
    format!(
        "the engine is not raised: {asked} tokens is above MAX_CONTEXT_CEILING, the {ceiling}-token window this release allows. The ceiling is a release-wide cap; the RAM and commit headroom this machine actually has is measured by the resident and commit gates, which name their own numbers."
    )
}

fn arg_value<'a>(args: &'a [String], flags: &[&str]) -> Option<&'a str> {
    args.iter().enumerate().find_map(|(index, arg)| {
        if let Some((name, value)) = arg.split_once('=') {
            if flags.contains(&name) {
                return Some(value);
            }
        }
        if flags.contains(&arg.as_str()) {
            args.get(index + 1).map(String::as_str)
        } else {
            None
        }
    })
}

fn flash_arg_value<'a>(args: &'a [String]) -> Option<&'a str> {
    args.iter().enumerate().find_map(|(index, arg)| {
        if let Some(value) = arg.strip_prefix("--flash-attn=").or_else(|| arg.strip_prefix("-fa=")) {
            return Some(value);
        }
        if arg != "--flash-attn" && arg != "-fa" {
            return None;
        }
        match args.get(index + 1) {
            Some(value) if !value.starts_with('-') => Some(value.as_str()),
            _ => Some("on"),
        }
    })
}

/// Hash only effective launch facts. Per-launch credentials, dynamic ports and slot paths are
/// excluded; no secret or boot token is printed or used as a snapshot key input.
fn snapshot_launch_signature(args: &[String]) -> String {
    let mut filtered = Vec::new();
    let mut skip_value = false;
    for arg in args {
        if skip_value {
            skip_value = false;
            continue;
        }
        if matches!(arg.as_str(), "--api-key-file" | "--api-key" | "--port" | "--host" | "--slot-save-path") {
            skip_value = true;
            continue;
        }
        if arg.starts_with("--api-key-file=") || arg.starts_with("--api-key=") || arg.starts_with("--port=") || arg.starts_with("--host=") || arg.starts_with("--slot-save-path=") {
            continue;
        }
        filtered.push(arg.clone());
    }
    launch_signature(&filtered, &[])
}

/// Capture the effective profile-applied launch config after the final argv has been assembled.
/// Raw run config is used only as a fallback for a flag the binary did not print; the resulting
/// value is frozen in Running and in the process-wide launched snapshot identity.
fn capture_launched_snapshot_config(
    model_path: &Path,
    args: &[String],
    context: u64,
    kv_type: Option<&str>,
    cache_k: Option<&str>,
    cache_v: Option<&str>,
    flash: Option<&str>,
) -> Option<slot_cache::LaunchedSnapshotConfig> {
    if !model_path.is_file() {
        return None;
    }
    let context = arg_value(args, &["-c", "--ctx-size", "--max-context"])
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(context);
    let kv = arg_value(args, &["--kv"]).or(kv_type).unwrap_or("auto");
    let cache_type_k = arg_value(args, &["-ctk", "--cache-type-k"]).or(cache_k).unwrap_or(kv).to_string();
    let flash_attn = flash_arg_value(args).or(flash).unwrap_or("auto").to_string();
    let cache_type_v = arg_value(args, &["-ctv", "--cache-type-v"]).map(str::to_string).or_else(|| {
        if flash_attn.eq_ignore_ascii_case("off") {
            Some(String::from("f16"))
        } else {
            Some(cache_v.unwrap_or(kv).to_string())
        }
    }).unwrap_or_else(|| kv.to_string());
    let signature = snapshot_launch_signature(args);
    let model_fingerprint = slot_cache::model_fingerprint(model_path);
    let model_sha = slot_cache::launched_model_fingerprint_from_fingerprint(
        &model_fingerprint,
        &signature,
    );
    Some(slot_cache::LaunchedSnapshotConfig {
        model_sha,
        context,
        cache_type_k,
        cache_type_v,
        flash_attn,
        binary_sha256: String::new(),
        model_arch: String::new(),
        model_fingerprint,
    })
}

/// Stage 9.9: the snapshot basename the host writes and reads for one launch's conversation. The
/// key is keyed by `(model fingerprint, context window, cache types, Frame 0 hash, session)`, so a
/// model swap, a window change, a cache-type change, a Frame 0 policy change or a different chat can
/// never restore a stale DeltaNet/KV state - the key simply does not match. Returns `None` when the
/// weights file cannot be read at all: a snapshot of nothing is worse than no snapshot.
#[cfg(test)]
pub fn slot_snapshot_name(exe_dir: &Path, data_dir: &Path, frame0: &str) -> Option<String> {
    let owner = slot_cache::slot_owner()?;
    // Legacy callers that installed only a session get the supplied Frame 0 as a fallback. All
    // new claims install a non-empty owner tuple, so their stored Frame 0 always wins.
    let owner_frame0 = if owner.frame0.is_empty() { frame0 } else { owner.frame0.as_str() };
    slot_snapshot_name_for(exe_dir, data_dir, owner_frame0, &owner.session)
}

/// The key for an explicitly named owner. Only the effective config captured at launch is used;
/// raw run config is deliberately not re-read here, so mid-run edits cannot drift the active key.
fn slot_snapshot_name_for(_exe_dir: &Path, _data_dir: &Path, frame0: &str, session: &str) -> Option<String> {
    if session.trim().is_empty() || frame0.trim().is_empty() {
        return None;
    }
    let config = slot_cache::launched_snapshot_config()?;
    Some(config.snapshot_key(frame0, session))
}

async fn slot_policy_snapshot(
    data_dir: &Path,
    config: Option<&slot_cache::LaunchedSnapshotConfig>,
) -> (
    slot_cache::SlotCacheCompatibility,
    Option<pack_bench::BenchMetrics>,
) {
    let Some(config) = config else {
        return (slot_cache::SlotCacheCompatibility::Unknown, None);
    };
    let data_dir = data_dir.to_path_buf();
    let binary_sha256 = config.binary_sha256.clone();
    let model_fingerprint = config.model_fingerprint.clone();
    let model_arch = config.model_arch.clone();
    let lookup = move || {
        let compatibility = if binary_sha256.is_empty() || model_arch.is_empty() {
            slot_cache::SlotCacheCompatibility::Unknown
        } else {
            let entry = packs::disk_restore_compatibility(&data_dir, &binary_sha256, &model_arch);
            slot_cache::compatibility_from_index(entry.as_ref())
        };
        let metrics = packs::bench_metrics_for_slot(
            &data_dir,
            &binary_sha256,
            &model_fingerprint,
            &model_arch,
        );
        (compatibility, metrics)
    };
    // pack_bench gives each test thread its own cache pathname. Keep that contract in test builds;
    // production file I/O is moved off the async runtime by the blocking-thread branch below.
    #[cfg(test)]
    let policy = lookup();
    #[cfg(not(test))]
    let policy = match tokio::task::spawn_blocking(lookup).await {
        Ok(policy) => policy,
        Err(_) => (slot_cache::SlotCacheCompatibility::Unknown, None),
    };
    policy
}

async fn save_slot_snapshot_named(
    exe_dir: &Path,
    data_dir: &Path,
    session: &str,
    frame0: &str,
) -> Result<String, String> {
    let name = slot_snapshot_name_for(exe_dir, data_dir, frame0, session)
        .ok_or_else(|| String::from("the launch has no effective snapshot config"))?;
    let config = slot_cache::launched_snapshot_config();
    let (compatibility, metrics) = slot_policy_snapshot(data_dir, config.as_ref()).await;
    let prompt_tokens = slot_cache::slot_owner_prompt_tokens_for(session, frame0);
    let decision = slot_cache::SlotCachePolicy::decide(
        slot_cache::SlotCacheAction::Save,
        compatibility,
        prompt_tokens,
        metrics.as_ref(),
    );
    if decision != slot_cache::SlotCacheDecision::Allow {
        if let Some(config) = config.as_ref() {
            slot_cache::log_policy_skip(
                data_dir,
                &config.binary_sha256,
                &config.model_arch,
                slot_cache::SlotCacheAction::Save,
                decision,
            );
        }
        // A policy skip is a successful best-effort handover, never an error. The existing valid
        // snapshot is left alone and a later restore remains independent of this decision.
        return Ok(name);
    }
    let dir = slot_cache::slot_dir(data_dir);
    let quota = slot_cache::quota_bytes(data_dir);
    let port = engine_port();
    slot_cache::save_snapshot(port, &dir, quota, name.as_str()).await?;
    Ok(name)
}

/// Save the current owner under its stored `(owner_session, owner_frame0)` tuple. The argument is
/// only a legacy fallback for an owner installed without a Frame 0.
pub async fn save_slot_snapshot(exe_dir: &Path, data_dir: &Path, frame0: &str) -> Result<String, String> {
    let owner = slot_cache::slot_owner().ok_or_else(|| String::from("slot 0 has no owner to snapshot"))?;
    let owner_frame0 = if owner.frame0.is_empty() { frame0 } else { owner.frame0.as_str() };
    save_slot_snapshot_named(exe_dir, data_dir, &owner.session, owner_frame0).await
}

/// Save an explicit previous owner. Handover code uses this instead of looking up the mutable
/// current owner after an await, so A can never be saved under B's incoming Frame 0.
pub async fn save_slot_snapshot_for(
    exe_dir: &Path,
    data_dir: &Path,
    owner: &slot_cache::SlotOwner,
) -> Result<String, String> {
    if owner.session.trim().is_empty() || owner.frame0.trim().is_empty() {
        return Err(String::from("the previous owner has no valid session/Frame 0 tuple"));
    }
    save_slot_snapshot_named(exe_dir, data_dir, &owner.session, &owner.frame0).await
}

/// Snapshot captured right before an Auto-Ladder context escalation so the exact file can be
/// restored onto the larger `-c` rung (llama-server b13727 supports cross-context restore).
pub struct LadderSnapshot {
    pub filename: String,
    pub owner: slot_cache::SlotOwner,
}

/// Save the active session's KV state with an explicit timeout for Auto-Ladder escalation.
/// Returns `Ok(None)` when there is no matching session owner or policy skips the save.
pub async fn save_slot_snapshot_for_ladder(
    exe_dir: &Path,
    data_dir: &Path,
    session: Option<&str>,
    timeout: Duration,
) -> Result<Option<LadderSnapshot>, String> {
    let Some(req_session) = session.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let _guard = SLOT_OWNERSHIP_LOCK.lock().await;
    let Some(owner) = slot_cache::slot_owner() else {
        return Ok(None);
    };
    if owner.session != req_session || owner.frame0.trim().is_empty() {
        return Ok(None);
    }
    let Some(name) = slot_snapshot_name_for(exe_dir, data_dir, &owner.frame0, &owner.session) else {
        return Ok(None);
    };
    let config = slot_cache::launched_snapshot_config();
    let (compatibility, metrics) = slot_policy_snapshot(data_dir, config.as_ref()).await;
    let prompt_tokens = slot_cache::slot_owner_prompt_tokens_for(&owner.session, &owner.frame0);
    let decision = slot_cache::SlotCachePolicy::decide(
        slot_cache::SlotCacheAction::Save,
        compatibility,
        prompt_tokens,
        metrics.as_ref(),
    );
    if decision != slot_cache::SlotCacheDecision::Allow {
        if let Some(config) = config.as_ref() {
            slot_cache::log_policy_skip(
                data_dir,
                &config.binary_sha256,
                &config.model_arch,
                slot_cache::SlotCacheAction::Save,
                decision,
            );
        }
        return Ok(None);
    }
    let dir = slot_cache::slot_dir(data_dir);
    let quota = slot_cache::quota_bytes(data_dir);
    let port = engine_port();
    slot_cache::save_snapshot_with_timeout(port, &dir, quota, name.as_str(), timeout).await?;
    Ok(Some(LadderSnapshot { filename: name, owner }))
}

/// Restore a snapshot captured before an Auto-Ladder restart directly by filename, bypassing
/// the ctx-bound key while preserving generation, claim epoch, and compatibility checks.
pub async fn restore_ladder_snapshot(
    data_dir: &Path,
    snapshot: &LadderSnapshot,
    generation: u64,
    claim_seq: u64,
) -> Result<slot_cache::RestoreOutcome, String> {
    let _guard = SLOT_OWNERSHIP_LOCK.lock().await;
    if load_generation() != generation {
        return Err(String::from("the engine tree moved on before the ladder restore"));
    }
    let config = slot_cache::launched_snapshot_config();
    let (compatibility, _) = slot_policy_snapshot(data_dir, config.as_ref()).await;
    let decision = slot_cache::SlotCachePolicy::decide(
        slot_cache::SlotCacheAction::Restore,
        compatibility,
        None,
        None,
    );
    if decision != slot_cache::SlotCacheDecision::Allow {
        if let Some(config) = config.as_ref() {
            slot_cache::log_policy_skip(
                data_dir,
                &config.binary_sha256,
                &config.model_arch,
                slot_cache::SlotCacheAction::Restore,
                decision,
            );
        }
        return Ok(slot_cache::RestoreOutcome::Skipped);
    }
    let dir = slot_cache::slot_dir(data_dir);
    let port = engine_port();
    let outcome = slot_cache::restore_snapshot(port, &dir, snapshot.filename.as_str()).await?;
    if outcome == slot_cache::RestoreOutcome::Restored {
        install_restored_owner(&snapshot.owner.session, &snapshot.owner.frame0, generation, claim_seq)?;
        let fname = snapshot.filename.as_str();
        if !fname.is_empty() && !fname.contains('/') && !fname.contains('\\') && !fname.contains("..") {
            let old_path = dir.join(fname);
            match std::fs::remove_file(&old_path) {
                Ok(()) => crate::log(
                    data_dir,
                    &format!("auto-ladder: removed consumed snapshot {fname}\n"),
                ),
                Err(err) => crate::log(
                    data_dir,
                    &format!("auto-ladder: could not remove consumed snapshot {fname} ({err})\n"),
                ),
            }
        }
    }
    Ok(outcome)
}

/// Stage 9.9: best-effort snapshot restore for a raise watcher, under the same guard a dispatch
/// claim runs under. The arguments are the watcher's captured facts:
/// - `target` is the session that occupied slot 0 before the teardown that preceded this raise,
///   captured while the owner was still recorded. `None` - a standalone Load before any chat turn -
///   skips the restore cleanly instead of keying a snapshot to a placeholder.
/// - `generation` is the load generation captured when the watcher spawned. A different generation
///   now means the tree moved on (unload, reset or a model swap raced the load), so the restore is
///   skipped: the KV the snapshot belongs to is gone.
/// - `claim_seq` is the claim sequence captured at spawn. A newer claim means a chat turn took slot
///   0 while the tree was loading, so ownership is NOT handed back to the target.
/// The restore itself is serialized against [`claim_slot_owner`] with ONE lock, so a snapshot can
/// never be read mid-handover and the two handovers can never interleave.
fn install_restored_owner(target: &str, frame0: &str, generation: u64, claim_seq: u64) -> Result<(), String> {
    if load_generation() != generation {
        return Err(String::from("the restore was invalidated by a stop, restart or model swap"));
    }
    if slot_cache::slot_claim_seq() != claim_seq {
        // A newer claim owns the handover now. The restore may finish its best-effort read, but it
        // must not overwrite that newer owner.
        return Ok(());
    }
    if slot_cache::set_slot_owner_if_claim_seq(target, frame0, claim_seq) {
        Ok(())
    } else {
        Err(String::from("the restore owner epoch changed before installation"))
    }
}

async fn restore_snapshot_for(
    _exe_dir: &Path,
    data_dir: &Path,
    target: &slot_cache::SlotOwner,
) -> Result<(slot_cache::RestoreOutcome, String), String> {
    let name = slot_snapshot_name_for(_exe_dir, data_dir, &target.frame0, &target.session)
        .ok_or_else(|| String::from("the launch has no effective snapshot config"))?;
    let config = slot_cache::launched_snapshot_config();
    let (compatibility, _) = slot_policy_snapshot(data_dir, config.as_ref()).await;
    let decision = slot_cache::SlotCachePolicy::decide(
        slot_cache::SlotCacheAction::Restore,
        compatibility,
        None,
        None,
    );
    if decision != slot_cache::SlotCacheDecision::Allow {
        if let Some(config) = config.as_ref() {
            slot_cache::log_policy_skip(
                data_dir,
                &config.binary_sha256,
                &config.model_arch,
                slot_cache::SlotCacheAction::Restore,
                decision,
            );
        }
        // Zero-reuse restore is a policy skip, not a cache miss: no HTTP request and no restored
        // KV. The caller records the incoming owner for the fresh KV this turn is about to write.
        return Ok((slot_cache::RestoreOutcome::Skipped, name));
    }
    let dir = slot_cache::slot_dir(data_dir);
    let port = engine_port();
    let outcome = slot_cache::restore_snapshot(port, &dir, name.as_str()).await?;
    Ok((outcome, name))
}

pub async fn restore_slot_snapshot(
    exe_dir: &Path,
    data_dir: &Path,
    frame0: &str,
    target: Option<&str>,
    generation: u64,
    claim_seq: u64,
) -> Result<String, String> {
    let target = match target {
        Some(t) => t,
        None => return Err(String::from("no session claimed slot 0 before the load, so there is no conversation to restore")),
    };
    // This is a dedicated handover lock, not an engine lifecycle/status lock. Stop/restart/model
    // swap never await it: they bump LOAD_GENERATION and clear the owner/epoch synchronously.
    let _guard = SLOT_OWNERSHIP_LOCK.lock().await;
    if load_generation() != generation {
        return Err(String::from("the engine tree moved on before the restore"));
    }
    // Use the current tuple when available. With no retained history, the incoming Frame 0 is a
    // safe fallback: a changed policy simply misses instead of restoring an old run's KV.
    let target_frame0 = slot_cache::slot_owner_frame0_for(target).unwrap_or_else(|| frame0.to_string());
    let target_owner = slot_cache::SlotOwner::new(target, &target_frame0)
        .ok_or_else(|| String::from("the restore target has no valid session/Frame 0 tuple"))?;
    match restore_snapshot_for(exe_dir, data_dir, &target_owner).await {
        Ok((_, name)) => {
            // A stale restore may finish its HTTP request, but it can never install an owner after
            // stop or a newer claim. The conditional installation checks both epochs.
            install_restored_owner(&target_owner.session, &target_owner.frame0, generation, claim_seq)?;
            Ok(name)
        }
        Err(why) => {
            clear_claim_if_current(generation, claim_seq);
            Err(why)
        }
    }
}

/// ONE lock serializes every slot-0 ownership handover: a dispatch claim ([`claim_slot_owner`]) and
/// a raise watcher's restore ([`restore_slot_snapshot`]) are the two, and they must never interleave.
/// Held only for the handover itself and released BEFORE the turn's own generation starts, so a
/// second request C cannot hit slot 0 while request B is still saving A, and A is never saved twice.
/// A tokio lock (never a std one) because it is held across the bounded save's `.await`.
pub static SLOT_OWNERSHIP_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

/// The ceiling on the A-to-B transfer save at dispatch time. A snapshot of a large KV window is
/// real work, but a chat that is switching must not wait on it: when this elapses, or the save
/// fails, the transfer proceeds and the previous owner simply warms from scratch next time.
pub const SLOT_SAVE_TIMEOUT: Duration = Duration::from_secs(5);

/// Claim slot 0 for the session this local turn belongs to, BEFORE the turn's prompt reaches the
/// engine so the ordering is right. On an A-to-B transfer the previous owner's KV is saved under
/// A's own key first (bounded and fail-safe - a slow or failing save never blocks B); a stateless
/// turn (no session) invalidates ownership instead, so the dirty KV it is about to write is never
/// snapshotted under a stale session. The same session continuing changes nothing: no save, no
/// clear, no disk work on every turn. Every handover runs under [`SLOT_OWNERSHIP_LOCK`], and the
/// load generation is re-checked after the save's `.await`: a teardown during the save means slot
/// 0's KV is already gone, so ownership is left to the new tree instead of being handed over.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SlotHandover {
    Noop,
    FastPath,
    Set { next: slot_cache::SlotOwner },
    SaveAndSet { previous: slot_cache::SlotOwner, next: slot_cache::SlotOwner },
    SaveAndClear { previous: slot_cache::SlotOwner },
    Invalid,
}

/// Pure handover decision, kept separate from HTTP so the owner/Frame 0 contract is directly
/// testable without a server. A same-session fast path requires BOTH tuple components to match.
fn plan_slot_handover(owner: Option<slot_cache::SlotOwner>, session: Option<&str>, frame0: &str) -> SlotHandover {
    if frame0.trim().is_empty() || session.is_some_and(|id| id.trim().is_empty()) {
        return SlotHandover::Invalid;
    }
    let Some(next_session) = session else {
        return match owner {
            Some(previous) => SlotHandover::SaveAndClear { previous },
            None => SlotHandover::Noop,
        };
    };
    let next = slot_cache::SlotOwner::new(next_session, frame0)
        .expect("non-empty session and Frame 0 were checked above");
    match owner {
        None => SlotHandover::Set { next },
        Some(previous)
            if previous.session == next.session
                && previous.frame0 == next.frame0
                && !previous.frame0.is_empty() => SlotHandover::FastPath,
        Some(previous) => SlotHandover::SaveAndSet { previous, next },
    }
}

fn install_claimed_owner(next: &slot_cache::SlotOwner, generation: u64, claim_seq: u64) -> bool {
    if load_generation() != generation || slot_cache::slot_claim_seq() != claim_seq {
        return false;
    }
    slot_cache::set_slot_owner_if_claim_seq(&next.session, &next.frame0, claim_seq)
}

fn clear_claim_if_current(generation: u64, claim_seq: u64) {
    if load_generation() == generation && slot_cache::slot_claim_seq() == claim_seq {
        slot_cache::clear_slot_owner_session();
    }
}

/// Finish a handover after the save and restore attempts have both settled. Saving A never by
/// itself authorizes B: a restored snapshot, cache miss, or policy skip installs B as the logical
/// owner of the fresh KV this turn writes. An error or lifecycle epoch change leaves no owner.
fn finish_restore_handover(
    next: Option<&slot_cache::SlotOwner>,
    restored: Result<slot_cache::RestoreOutcome, String>,
    generation: u64,
    claim_seq: u64,
) {
    if load_generation() != generation || slot_cache::slot_claim_seq() != claim_seq {
        return;
    }
    // Clear the old tuple before considering B. The clear advances the claim epoch, so installation
    // below uses the fresh sequence rather than the sequence captured before the save.
    slot_cache::clear_slot_owner_session();
    let Some(next) = next else { return };
    match restored {
        Err(_) => return,
        Ok(_) => {}
    }
    let installed_seq = slot_cache::slot_claim_seq();
    install_claimed_owner(next, generation, installed_seq);
}

#[cfg(test)]
pub async fn claim_slot_owner(exe_dir: &Path, data_dir: &Path, frame0: &str, session: Option<&str>) {
    claim_slot_owner_with_prompt(exe_dir, data_dir, frame0, session, None).await;
}

pub async fn claim_slot_owner_with_prompt(
    exe_dir: &Path,
    data_dir: &Path,
    frame0: &str,
    session: Option<&str>,
    prompt_tokens: Option<u32>,
) {
    let _guard = SLOT_OWNERSHIP_LOCK.lock().await;
    let generation = load_generation();
    let claim_seq = slot_cache::slot_claim_seq();
    match plan_slot_handover(slot_cache::slot_owner(), session, frame0) {
        SlotHandover::Noop | SlotHandover::FastPath => {}
        SlotHandover::Set { next } => {
            // A first claim also restores B. A normal miss installs B; an error leaves no owner.
            let restored = restore_snapshot_for(exe_dir, data_dir, &next)
                .await
                .map(|(outcome, _)| outcome);
            finish_restore_handover(Some(&next), restored, generation, claim_seq);
        }
        SlotHandover::SaveAndSet { previous, next } => {
            // The previous tuple is captured before the await. A-to-B and same-session Frame 0
            // changes therefore save A under A's old Frame 0, never under B's/new request's key.
            // Save failure/timeout is deliberately not fatal: B's restore decides ownership.
            let _ = tokio::time::timeout(
                SLOT_SAVE_TIMEOUT,
                save_slot_snapshot_for(exe_dir, data_dir, &previous),
            ).await;
            let restored = restore_snapshot_for(exe_dir, data_dir, &next)
                .await
                .map(|(outcome, _)| outcome);
            finish_restore_handover(Some(&next), restored, generation, claim_seq);
        }
        SlotHandover::SaveAndClear { previous } => {
            // Stateless requests save A under A's tuple if possible, then always invalidate. A
            // later request for A must not take the same-session fast path after this overwrite.
            let _ = tokio::time::timeout(
                SLOT_SAVE_TIMEOUT,
                save_slot_snapshot_for(exe_dir, data_dir, &previous),
            ).await;
            finish_restore_handover(None, Ok(slot_cache::RestoreOutcome::CacheMiss), generation, claim_seq);
        }
        SlotHandover::Invalid => clear_claim_if_current(generation, claim_seq),
    }
    if load_generation() == generation {
        if let Some(session) = session {
            if let Some(owner) = slot_cache::slot_owner().filter(|owner| {
                owner.session == session && owner.frame0 == frame0
            }) {
                slot_cache::record_slot_owner_prompt_tokens(
                    &owner.session,
                    &owner.frame0,
                    prompt_tokens,
                );
            }
        }
    }
    // The dedicated handover lock is released before the turn starts. Lifecycle/status code never
    // waits on it; stop/restart/model swap invalidate the generation and owner epoch instead.
}

/// Slot 0 admission shared by the raw V1 proxy and the existing prompt streams. A raw request is
/// exclusive; existing UI streams are shared holders so they cannot make a new raw request silently
/// thrash the same KV window. Recovery is a third state and rejects every new primary request.
#[derive(Default)]
struct ProxySlot0State {
    raw: bool,
    shared: usize,
    recovering: bool,
}

pub(crate) struct ProxySlot0Coordinator {
    state: Mutex<ProxySlot0State>,
}

impl ProxySlot0Coordinator {
    pub(crate) fn new() -> Self {
        Self { state: Mutex::new(ProxySlot0State::default()) }
    }

    pub(crate) fn try_acquire_raw(self: &Arc<Self>) -> Option<ProxySlot0Permit> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if state.raw || state.shared != 0 || state.recovering {
            return None;
        }
        state.raw = true;
        // A raw request writes Slot 0 without a GUI session claim. Invalidate the old owner and
        // its claim epoch so an in-flight GUI handover cannot install stale KV ownership later.
        slot_cache::clear_slot_owner_session();
        Some(ProxySlot0Permit { coordinator: self.clone(), active: true })
    }

    pub(crate) fn try_acquire_shared(self: &Arc<Self>) -> Option<SharedSlot0Guard> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if state.raw || state.recovering {
            return None;
        }
        state.shared = state.shared.saturating_add(1);
        Some(SharedSlot0Guard { coordinator: self.clone(), active: true })
    }

    pub(crate) fn is_busy(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.raw || state.shared != 0 || state.recovering
    }
}

static PROXY_SLOT0_COORDINATOR: std::sync::LazyLock<Arc<ProxySlot0Coordinator>> =
    std::sync::LazyLock::new(|| Arc::new(ProxySlot0Coordinator::new()));

pub(crate) fn proxy_slot0_coordinator() -> Arc<ProxySlot0Coordinator> {
    PROXY_SLOT0_COORDINATOR.clone()
}

pub(crate) struct ProxySlot0Permit {
    coordinator: Arc<ProxySlot0Coordinator>,
    active: bool,
}

impl ProxySlot0Permit {
    pub(crate) fn into_recovery(mut self) -> ProxySlot0RecoveryPermit {
        self.active = false;
        let mut state = self.coordinator.state.lock().unwrap_or_else(|p| p.into_inner());
        state.raw = false;
        state.recovering = true;
        drop(state);
        ProxySlot0RecoveryPermit { coordinator: self.coordinator.clone(), active: true }
    }
}

impl Drop for ProxySlot0Permit {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        self.coordinator.state.lock().unwrap_or_else(|p| p.into_inner()).raw = false;
    }
}

pub(crate) struct SharedSlot0Guard {
    coordinator: Arc<ProxySlot0Coordinator>,
    active: bool,
}

impl Drop for SharedSlot0Guard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut state = self.coordinator.state.lock().unwrap_or_else(|p| p.into_inner());
        state.shared = state.shared.saturating_sub(1);
    }
}

pub(crate) struct ProxySlot0RecoveryPermit {
    coordinator: Arc<ProxySlot0Coordinator>,
    active: bool,
}

impl Drop for ProxySlot0RecoveryPermit {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        self.coordinator.state.lock().unwrap_or_else(|p| p.into_inner()).recovering = false;
    }
}

/// A monotonic generation of the engine's weights tree. Every teardown - unload, stop, reset,
/// restart, model swap - bumps it. The raise watcher captures the generation when it spawns and
/// re-checks it before restoring a snapshot, so a restore racing an unload or reset is skipped
/// instead of writing KV into a tree that is already gone or being replaced. A counter, not a bare
/// boolean: a new raise after an unload still sees a moved generation and stands down.
static LOAD_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bump the load generation and return the new value. Every engine tree teardown calls this; the
/// owner tuple and launched snapshot identity are cleared here as part of the same invalidation.
pub fn next_load_generation() -> u64 {
    // Advance the epoch first: a claim that captured the old epoch can no longer install after
    // this point. Clearing afterwards also removes any old owner left by an in-flight claim.
    let generation = LOAD_GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    slot_cache::clear_slot_owner_session();
    slot_cache::clear_launched_snapshot_config();
    generation
}

/// Invalidate only if this Running value still belongs to the current load epoch. This matters
/// when a fresh engine is started before the old value is adopted/stopped.
fn invalidate_running(running: &mut Running) {
    if running.load_invalidated {
        return;
    }
    if running.load_epoch == load_generation() {
        next_load_generation();
    }
    running.load_invalidated = true;
}

/// The current load generation. The watcher compares this against the value it captured at spawn.
pub fn load_generation() -> u64 {
    LOAD_GENERATION.load(Ordering::SeqCst)
}

/// Stage 9.7b: the person's own flags ride the launch last, each gated on this binary's own help
/// page. The planner writes the flags it owns; a custom flag the config carries follows with its
/// value. Long flags ride through the help gate as before. The documented short flags (`-fit`,
/// `-lm`, `-lzm`, `-fa`, `-b`, `-ub`, `-t`, `-tb`, `-np`) ride too, but never over a planner
/// decision: the fit / load-mode / lazy / flash-attn controls are deduplicated against the plan
/// (the Models screen's selectors are the door for those), the scheduling numbers replace the
/// planned value when the person names one, and `-np` stands down beside an MTP spec type, which
/// pins the single slot. A short flag outside the safe list, or a value the page's own shape
/// refuses, is noted and dropped - never passed raw, never dropped silently.
pub(crate) fn append_custom_args(args: &mut Vec<String>, notes: &mut Vec<String>, help: &str, cfg_args: &[Value]) {
    let custom = extra_args_of(cfg_args);
    let mut i = 0;
    while i < custom.len() {
        let Some(flag) = custom[i].as_str() else {
            i += 1;
            continue;
        };
        let inline_value = flag.contains('=');
        let value = if inline_value {
            None
        } else {
            custom
                .get(i + 1)
                .and_then(|v| v.as_str())
                .filter(|next| !next.starts_with('-'))
                .map(String::from)
        };
        let step = if value.is_some() { 2 } else { 1 };
        // Raw KV, tensor and GPU-layer spellings are planner-owned. Reject them here, including
        // hand-edited configs, so they cannot append a conflicting value after planning.
        if planner_owned_flag(flag) {
            notes.push(format!("{flag}: planner-owned launch vocabulary; use the clean-shape override instead"));
            i += step;
            continue;
        }
        // The B1 launch-time filter: the draft-model words are planner-owned launch vocabulary.
        // LOCKED_FLAGS refuses the two long spellings at the config door, but a hand-edited
        // engine_config.json never passes the door - so the merge point refuses all three
        // spellings itself. An external draft injected beside a draft-mtp spec type is the
        // upstream #27839 / #27850 broken pair (the two speculators share one cparams and die at
        // init), and the planner decides the draft model, never a manual flag. The value is
        // consumed together with the flag so a draft path can never masquerade as one.
        if PLANNER_DRAFT_FLAGS.contains(&flag) {
            notes.push(format!("{flag}: planner-owned draft vocabulary - a manual config never injects it (an external draft beside a draft-mtp spec type is the upstream #27839 / #27850 broken pair)"));
            i += step;
            continue;
        }
        if custom_flag_forbidden(flag) {
            notes.push(format!("{flag}: Legacy-only, auth, TLS or network-exposure vocabulary is refused for custom arguments"));
            i += step;
            continue;
        }
        if SAFE_SHORT_FLAGS.contains(&flag) {
            append_safe_short(args, notes, help, flag, value);
        } else if flag.starts_with("--") {
            append_custom_long(args, notes, help, flag, value);
        } else {
            notes.push(format!("{flag}: not a flag this door carries (a long option or one of the documented short flags), so it is not passed"));
        }
        i += step;
    }
}

/// The long option a safe short flag stands for, so the shape gate and the dedup reads treat both
/// spellings as one control.
fn short_canonical(short: &str) -> &'static str {
    match short {
        "-fit" => "--fit",
        "-lm" => "--load-mode",
        "-lzm" => "--lazy-mode",
        "-fa" => "--flash-attn",
        "-b" => "--batch-size",
        "-ub" => "--ubatch-size",
        "-t" => "--threads",
        "-tb" => "--threads-batch",
        "-np" => "--parallel",
        _ => "",
    }
}

/// The spellings of one control, short and long, for the dedup and replace reads.
fn control_spellings(canonical: &str) -> Vec<String> {
    let mut names = vec![canonical.to_string()];
    for short in SAFE_SHORT_FLAGS {
        if short_canonical(short) == canonical {
            names.push(short.to_string());
        }
    }
    names
}

/// Whether the argv already names the planner's own value for one control.
fn planner_holds(args: &[String], canonical: &str) -> bool {
    let names = control_spellings(canonical);
    args.iter().any(|arg| {
        let base = arg.split('=').next().unwrap_or(arg);
        names.iter().any(|name| base == name)
    })
}

/// Whether the planned speculative block pins the single slot (an MTP spec type), which the `-np`
/// manual flag must never break.
fn spec_pins_single_slot(args: &[String]) -> bool {
    args.iter().enumerate().any(|(at, a)| {
        a == "--spec-type" && args.get(at + 1).map(|v| v.contains("draft-mtp")).unwrap_or(false)
    })
}

/// Replace the planned value of one control when the argv already carries it.
fn replace_planned_value(args: &mut Vec<String>, canonical: &str, value: &str) -> bool {
    let names = control_spellings(canonical);
    if let Some(at) = args.iter().position(|a| names.iter().any(|n| a == n)) {
        if let Some(slot) = args.get_mut(at + 1) {
            if !slot.starts_with('-') {
                *slot = String::from(value);
                return true;
            }
        }
    }
    false
}

/// One long custom flag, with the dedup rule: the fit / load-mode / lazy / flash-attn controls are
/// planner decisions with a Models-screen selector beside them, so a manual duplicate is noted and
/// dropped; everything else rides the help gate as before.
fn append_custom_long(args: &mut Vec<String>, notes: &mut Vec<String>, help: &str, flag: &str, value: Option<String>) {
    if custom_flag_forbidden(flag) {
        notes.push(format!("{flag}: Legacy-only, auth, TLS or network-exposure vocabulary is refused for custom arguments"));
        return;
    }
    const DEDUP_CONTROLS: [&str; 5] = ["--fit", "--load-mode", "--lazy-mode", "--flash-attn", "--reasoning-format"];
    let flag_name = flag.split('=').next().unwrap_or(flag);
    for canonical in DEDUP_CONTROLS {
        if control_spellings(canonical).iter().any(|n| n == flag_name) && planner_holds(args, canonical) {
            notes.push(format!("{flag}: the planner already decided {canonical} (the Models screen's selector is the door for it), so the manual value is not passed"));
            return;
        }
    }
    plan::push_custom_gated(args, notes, help, flag, value);
}

/// One safe short custom flag: the value is required, vocabulary- and shape-checked against the
/// page's own contract, then deduplicated or replaced exactly as the long spellings are.
fn append_safe_short(args: &mut Vec<String>, notes: &mut Vec<String>, help: &str, flag: &str, value: Option<String>) {
    let Some(value) = value else {
        notes.push(format!("{flag}: this short flag takes a value, so it is not passed"));
        return;
    };
    let canonical = short_canonical(flag);
    // The vocabulary gates for the two flags whose words are a closed set on every build.
    if flag == "-lm" && !plan::offload::LOAD_MODES.contains(&value.as_str()) {
        notes.push(format!("-lm {value}: not one of {} - not passed", plan::offload::LOAD_MODES.join(", ")));
        return;
    }
    if flag == "-lzm" && !plan::offload::LAZY_MODES.contains(&value.as_str()) {
        notes.push(format!("-lzm {value}: not one of {} - not passed", plan::offload::LAZY_MODES.join(", ")));
        return;
    }
    // The page's own declared shape is the final word for every other value.
    if !crate::engine::plan::value_shape_ok(help, canonical, &value) {
        notes.push(format!("{flag} {value}: this binary's page declares a value shape {value} does not match, so the switch is not passed"));
        return;
    }
    match flag {
        // The planner-decided controls dedup against the Models screen's selectors.
        "-fit" | "-lm" | "-lzm" | "-fa" => {
            if planner_holds(args, canonical) {
                notes.push(format!("{flag} {value}: the planner already decided {canonical} (the Models screen's selector is the door for it), so the manual value is not passed"));
            } else {
                push_gated(args, notes, help, canonical, Some(value));
            }
        }
        // The single slot is a safety contract beside an MTP spec type: -np never breaks it.
        "-np" => {
            if spec_pins_single_slot(args) {
                notes.push(String::from("-np: the speculative block pins the single slot (draft-mtp), so the manual slot count is not passed"));
            } else if replace_planned_value(args, canonical, &value) {
                notes.push(format!("-np {value}: the planned slot count rides the manual value"));
            } else {
                push_gated(args, notes, help, canonical, Some(value));
            }
        }
        // The scheduling numbers: the person's own figure replaces the planned one.
        _ => {
            if replace_planned_value(args, canonical, &value) {
                notes.push(format!("{flag} {value}: the planned scheduling figure rides the manual value"));
            } else {
                push_gated(args, notes, help, canonical, Some(value));
            }
        }
    }
}

/// The shared tail every real raise ends with: the per-launch API key, the web-UI switch, the
/// ownership sidecar, the job-bound spawn and the `Running` record. Both raises end here - the
/// weights raise and the weightless service raise - so the spawn mechanics live in exactly one
/// place and can never drift between the two. `weights` is the host's own fact about this tree:
/// `true` when the child was raised with `-m`, `false` for the weightless service.
fn spawn_identity_once(pid: u32, engine: &Path, port: u16, data_dir: &Path) -> bool {
    if !crate::win::process_still_active(pid) || crate::win::child_in_job(pid) != Some(true) {
        return false;
    }
    let Some(created) = crate::win::process_creation_time(pid) else {
        return false;
    };
    if created.abs_diff(now_ms()) > 5000 {
        return false;
    }
    let Ok(real) = engine.canonicalize() else {
        return false;
    };
    let Some(image) = crate::win::process_image_name(pid) else {
        return false;
    };
    let Ok(image_real) = Path::new(&image).canonicalize() else {
        return false;
    };
    let shown = crate::compat::strip_verbatim_prefix(&real.display().to_string()).to_lowercase();
    let image_shown = crate::compat::strip_verbatim_prefix(&image_real.display().to_string()).to_lowercase();
    if shown != image_shown {
        return false;
    }
    let Ok(record_text) = std::fs::read_to_string(sidecar_path(data_dir, port)) else {
        return false;
    };
    let Ok(record) = serde_json::from_str::<Value>(&record_text) else {
        return false;
    };
    if record["raisedBy"].as_str() != Some("unstrata.exe")
        || record["launcher"].as_str() != Some("llama-server")
        || record["port"].as_u64() != Some(u64::from(port))
        || !record["model"].is_string()
        || !record["weights"].is_boolean()
    {
        return false;
    }
    let Some(record_exe) = record["exe"].as_str() else {
        return false;
    };
    let Ok(record_exe_real) = Path::new(record_exe).canonicalize() else {
        return false;
    };
    let record_shown = crate::compat::strip_verbatim_prefix(&record_exe_real.display().to_string()).to_lowercase();
    if record_shown != shown {
        return false;
    }
    let Some(args) = record["args"].as_array() else {
        return false;
    };
    let port_text = port.to_string();
    let equals_form = format!("--port={port}");
    args.windows(2).any(|pair| pair[0].as_str() == Some("--port") && pair[1].as_str() == Some(port_text.as_str()))
        || args.iter().any(|arg| arg.as_str() == Some(equals_form.as_str()))
}

fn spawn_identity_ok(pid: u32, engine: &Path, port: u16, data_dir: &Path) -> bool {
    for _ in 0..40 {
        if spawn_identity_once(pid, engine, port, data_dir) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn finish_engine_raise(
    engine: &Path,
    found: kind::EngineKind,
    args: &mut Vec<String>,
    help: &str,
    data_dir: &Path,
    sidecar_model: &str,
    weights: bool,
    model_gib: f64,
    launched: Option<slot_cache::LaunchedSnapshotConfig>,
    launch_fingerprint: String,
) -> Result<Running, String> {
    // Local isolation: give the server a per-launch API key it reads from a private file, and turn
    // off its web UI. Both are gated on the binary's own help page, so a build that does not name
    // the flag is never passed one it would reject. The key lives in this process's slot for the
    // lifetime of the launch and is attached as a Bearer header to every internal request; the guard
    // removes the file and clears the slot when the launch ends for any reason before the server is
    // up. Once the server is running, the guard is disarmed and `stop` owns the cleanup.
    let mut api_key_guard: Option<ApiKeyFileGuard> = None;
    if moe_plan::help_supports(help.to_string(), "--api-key-file".to_string()) {
        let key_path = data_dir.join(ENGINE_API_KEY_FILE);
        let key = new_engine_api_key();
        if key.is_empty() {
            return Err(String::from("the OS entropy source failed; refusing to start an unauthenticated engine"));
        }
        let mut file = match std::fs::File::create(&key_path) {
            Ok(file) => file,
            Err(err) => {
                return Err(format!("the engine API key file could not be created: {err}; refusing to start without auth"));
            }
        };
        if let Err(err) = file.write_all(key.as_bytes()) {
            let _ = std::fs::remove_file(&key_path);
            return Err(format!("the engine API key file could not be written: {err}; refusing to start without auth"));
        }
        let key_len = key.len();
        set_engine_api_key(Some(key));
        args.push("--api-key-file".to_string());
        args.push(key_path.display().to_string());
        api_key_guard = Some(ApiKeyFileGuard { path: key_path, active: true });
        crate::log(data_dir, &format!("llama-server isolated: per-launch API key written to {} ({} bytes)\n", ENGINE_API_KEY_FILE, key_len));
    }
    if moe_plan::help_supports(help.to_string(), "--no-ui".to_string()) {
        args.push("--no-ui".to_string());
        crate::log(data_dir, "llama-server: --no-ui set; the server's web UI is disabled\n");
    } else if moe_plan::help_supports(help.to_string(), "--no-webui".to_string()) {
        args.push("--no-webui".to_string());
        crate::log(data_dir, "llama-server: --no-webui set; the server's web UI is disabled\n");
    }
    // The monitor probes /slots (see CTX_PROBE_PATHS), so the endpoint must stay enabled; it is only
    // disabled when the probe list stops asking for it, and even then only if the binary names the flag.
    if !CTX_PROBE_PATHS.contains(&"/slots") && moe_plan::help_supports(help.to_string(), "--slots-endpoint-disable".to_string()) {
        args.push("--slots-endpoint-disable".to_string());
        crate::log(data_dir, "llama-server: --slots-endpoint-disable set; the monitor does not query /slots\n");
    }
    // Stage 9.9: the NVMe context slot cache. The folder lives under the data dir this process
    // resolved at boot - never a hardcoded release path - and the flag rides only when the
    // binary's own help page names it. The folder is created and the quota enforced here, so the
    // NVMe never fills unboundedly no matter how many snapshots the session layer writes.
    if moe_plan::help_supports(help.to_string(), "--slot-save-path".to_string()) {
        let cache_dir = slot_cache::slot_dir(data_dir);
        match std::fs::create_dir_all(&cache_dir) {
            Ok(()) => {
                let quota = slot_cache::quota_bytes(data_dir);
                let freed = slot_cache::enforce_quota(&cache_dir, quota);
                if freed > 0 {
                    crate::log(data_dir, &format!("llama-server: slot cache quota reclaimed {freed} byte(s) of older snapshots\n"));
                }
                args.push("--slot-save-path".to_string());
                args.push(cache_dir.display().to_string());
                crate::log(data_dir, &format!("llama-server: --slot-save-path set to {} (quota {} MiB)\n", cache_dir.display(), quota / (1024 * 1024)));
            }
            Err(e) => {
                crate::log(data_dir, &format!("llama-server: the slot cache folder could not be created ({e}); the launch carries no --slot-save-path\n"));
            }
        }
    }
    // The ownership record, same folder and same shape as the worker path writes, so the census and
    // the status bodies read one kind of file for both engines. The `model` field names the weights
    // this tree carries - empty for the weightless service - and the supervisor reads it back to
    // restore the mode a crash ended the tree in.
    let sidecar_dir = data_dir.join("sidecar");
    std::fs::create_dir_all(&sidecar_dir).map_err(|e| format!("the sidecar folder could not be created: {e}"))?;
    let cfg_path = sidecar_path(data_dir, engine_port());
    let sidecar = serde_json::json!({
        "exe": engine.display().to_string(),
        "kind": found.label(),
        "args": args.clone(),
        "model": sidecar_model,
        "port": engine_port(),
        "raisedBy": "unstrata.exe",
        "launcher": "llama-server",
        "weights": weights,
        "uiPort": crate::api_port()
    });
    crate::compat::atomic_write_file(&cfg_path, &sidecar.to_string())
        .map_err(|e| format!("the run record could not be written to {}: {e}", cfg_path.display()))?;
    let runtime_log = data_dir.join("engine_runtime.log");
    let log = std::fs::File::create(&runtime_log).map_err(|e| format!("the runtime log could not be opened: {e}"))?;
    let err = log.try_clone().map_err(|e| format!("the runtime log handle could not be duplicated: {e}"))?;
    let log_handle = file_handle(&log);
    let err_handle = file_handle(&err);
    crate::win::mark_handle_inheritable(log_handle);
    crate::win::mark_handle_inheritable(err_handle);
    let profile = crate::compat::load_profile(data_dir);
    let background = profile == "background";
    let mut job = if background {
        Job::create_engine_background()?
    } else {
        Job::create_engine()?
    };
    // The job is attached while the child still sits suspended at its first instruction (the spawn
    // creates job-bound children with CREATE_SUSPENDED and AssignProcessToJobObject lands before
    // ResumeThread), so llama-server is a member from its first instruction: there is no window
    // where it runs outside the job, and no post-spawn race that could leave it behind when the job
    // handle closes.
    let parent_env: Vec<(String, String)> = std::env::vars().collect();
    let mut engine_env = match crate::win::build_engine_env_for_command(&parent_env, &engine.to_string_lossy()) {
        Ok(env) => env,
        Err(e) => {
            job.close();
            return Err(format!("llama-server environment policy could not be built: {e}"));
        }
    };
    if !weights {
        let hf_dir = data_dir.join("hf_cache");
        if let Err(err) = std::fs::create_dir_all(&hf_dir) {
            job.close();
            return Err(format!("the isolated HF cache folder could not be created at {}: {err}", hf_dir.display()));
        }
        engine_env.retain(|(key, _)| !key.eq_ignore_ascii_case("HF_HOME"));
        engine_env.push((String::from("HF_HOME"), hf_dir.display().to_string()));
        crate::log(data_dir, &format!("llama-server standby: isolated HF_HOME set to {}\n", hf_dir.display()));
    }
    let removed = crate::win::engine_env_removals(&parent_env, &engine_env);
    let pid = match crate::win::spawn_with_handle_list(
        engine,
        args,
        engine.parent(),
        &engine_env,
        &removed,
        None,
        log_handle,
        err_handle,
        CREATE_NO_WINDOW,
        Some(&job),
    ) {
        Ok(pid) => pid,
        Err(e) => {
            job.close();
            return Err(format!("llama-server could not start ({}): {e}", engine.display()));
        }
    };
    if !spawn_identity_ok(pid, engine, engine_port(), data_dir) {
        job.terminate_and_close();
        return Err(String::from("the spawned process identity could not be verified; nothing was adopted"));
    }
    let mut attested = sidecar.clone();
    if let Some(obj) = attested.as_object_mut() {
        obj.insert("pid".into(), serde_json::json!(pid));
        obj.insert("startedAtMs".into(), serde_json::json!(now_ms()));
    }
    if let Err(err) = crate::compat::atomic_write_file(&cfg_path, &attested.to_string()) {
        job.terminate_and_close();
        return Err(format!("the engine ownership record could not be written: {err}"));
    }
    // The attach already happened at spawn; only the per-process priority fallback remains when the
    // kernel refused the job-level limit.
    job.apply_priority_fallback(pid);
    // The same affinity and EcoQoS treatment the worker tree gets: core 0 stays the person's, and
    // the load profile decides the clock class. Refusals are logged, never fatal.
    let (_, engine_mask) = moe_plan::engine_threading(hardware::cpu_geometry().0 as usize);
    if engine_mask != 0 {
        if crate::win::set_affinity(pid, engine_mask) {
            crate::log(data_dir, &format!("llama-server affinity: bound away from core 0 (mask {engine_mask:#x})\n"));
        } else {
            crate::log(data_dir, "llama-server affinity: the kernel refused the mask; every core stays available\n");
        }
    }
    if background {
        let _ = crate::win::apply_execution_throttle_pid(pid);
    } else {
        let _ = crate::win::clear_execution_throttle_pid(pid);
    }
    crate::log(
        data_dir,
        &format!(
            "llama-server raised directly: pid {pid}, port {}, {} args, {}\n",
            engine_port(),
            args.len(),
            if weights {
                format!("weights {sidecar_model}")
            } else {
                String::from("weights none - the weightless service standby")
            }
        ),
    );
    // The server is up and holds the key in memory; the file stays on disk for the lifetime of the
    // launch and `stop` removes it, so the guard disarms itself here instead of deleting it now.
    if let Some(g) = &mut api_key_guard {
        g.active = false;
    }
    if let Some(config) = launched.clone() {
        slot_cache::set_launched_snapshot_config(config);
    } else {
        slot_cache::clear_launched_snapshot_config();
    }
    Ok(Running {
        pid,
        port: arg_value(args, &["--port"])
            .and_then(|value| value.parse::<u16>().ok())
            .unwrap_or_else(engine_port),
        launch_generation: next_launch_generation(),
        load_epoch: load_generation(),
        launch_stop_epoch: current_launch_stop_epoch(),
        load_invalidated: false,
        intentional_stop: new_launch_stop_token(),
        job,
        // No owner pipe: the upstream server has no `--owner-fd` contract. The kill-on-close job is
        // the whole lifecycle, which is exactly what closing the window needs.
        owner_pipe: Mutex::new(None),
        // A direct llama-server raise is never the mock; the mock left through `start_mock`.
        mock: None,
        config_path: cfg_path,
        data_dir: data_dir.to_path_buf(),
        engine_path: engine.to_path_buf(),
        launcher: "llama-server".to_string(),
        signature: launch_fingerprint,
        started_at_ms: now_ms(),
        // The weightless service raises lazy: the screens and the note say "server up, weights
        // down", which is exactly what it is.
        lazy: !weights,
        weights,
        profile,
        slot_snapshot: launched,
        model_gib,
    })
}

/// Stage 2C-1: the mock raise. A config that says `engineMode: "mock"` never touches the python
/// worker, `serve\server.py` or `legacy.exe`: the replay lives in [`mock`], an in-process
/// OpenAI-compatible listener that answers `/health`, `/v1/models` and `/v1/chat/completions`
/// with the scripted completion. The sidecar the Models screen reads is still written, so every
/// door that reports a running engine keeps working; the port guard is the only guard a mock
/// start faces, because a scripted replay loads no weights and needs no RAM.
fn start_mock(exe_dir: &Path, data_dir: &Path, cfg: &Value) -> Result<Running, String> {
    start_guard(true, None)?;
    slot_cache::clear_launched_snapshot_config();
    let plan = mock::plan_from_config(cfg).unwrap_or_default();
    let server = mock::MockServer::spawn(engine_port(), plan)?;
    // The bound figure is the raise's port: the sidecar, the log and every door read this one.
    let port = server.port();
    let sidecar_dir = data_dir.join("sidecar");
    std::fs::create_dir_all(&sidecar_dir).map_err(|e| format!("the sidecar folder could not be created: {e}"))?;
    let cfg_path = sidecar_path(data_dir, port);
    // The sidecar keeps the shape every reader expects: an exe, args, a port and a model name.
    // The mock names itself; there are no weights, no pack and no machine knobs to carry.
    let sidecar = serde_json::json!({
        "exe": "mock",
        "args": Vec::<String>::new(),
        "cwd": Value::Null,
        "tokenizer": Value::Null,
        "model_name": "mock",
        "log": Value::Null,
        "port": port,
        "gpu": Value::Null,
        "lazy_load": false,
        "parallel": Value::Null,
        "vision": Value::Null,
        "engineMode": "mock",
        "sidecar": {
            "raisedBy": "unstrata.exe",
            "launcher": "mock",
            "engineVersion": "mock",
            "model": "mock",
            "sourceConfig": "",
            "uiPort": crate::api_port()
        }
    });
    crate::compat::atomic_write_file(&cfg_path, &sidecar.to_string())
        .map_err(|e| format!("the run config could not be written to {}: {e}", cfg_path.display()))?;
    // The ownership record carries the pid like every other raise, so the screens read one shape.
    let mut attested = sidecar.clone();
    if let Some(obj) = attested.as_object_mut() {
        obj.insert("pid".into(), serde_json::json!(std::process::id()));
        obj.insert("model".into(), serde_json::json!("mock"));
        obj.insert("weights".into(), serde_json::json!(false));
        obj.insert("launcher".into(), serde_json::json!("mock"));
        obj.insert("startedAtMs".into(), serde_json::json!(now_ms()));
    }
    if let Err(e) = crate::compat::atomic_write_file(&cfg_path, &attested.to_string()) {
        eprintln!("[unstrata_v2] the ownership record could not be written: {e}");
    }
    crate::log(data_dir, &format!("mock engine raised in-process on port {port}: scripted replay, no weights, no worker\n"));
    Ok(Running {
        // The mock lives in this process: the pid is ours, and the job is empty. Closing it ends
        // nothing but keeps the `Running` contract - every door reads the same fields.
        pid: std::process::id(),
        port,
        launch_generation: next_launch_generation(),
        load_epoch: load_generation(),
        launch_stop_epoch: current_launch_stop_epoch(),
        load_invalidated: false,
        intentional_stop: new_launch_stop_token(),
        job: Job::create_engine()?,
        owner_pipe: Mutex::new(None),
        mock: Some(server),
        config_path: cfg_path,
        data_dir: data_dir.to_path_buf(),
        // No binary backs a mock raise; the path names the hook, not a file on disk.
        engine_path: exe_dir.join("engine").join("mock"),
        launcher: "mock".to_string(),
        signature: launch_signature_with_binary(&[], &[], Path::new("mock"), "mock"),
        started_at_ms: now_ms(),
        lazy: false,
        weights: false,
        profile: crate::compat::load_profile(data_dir),
        slot_snapshot: None,
        // A scripted replay reads no shard set, so the readiness clock keeps its base.
        model_gib: 0.0,
    })
}

static LAUNCH_BLOCKING_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn start_with_model_inner(exe_dir: &Path, data_dir: &Path, model: Option<&str>) -> Result<Running, String> {
    // Every fresh raise starts a new load epoch, including mock and direct service raises.
    next_load_generation();
    // Stage 2C-1: the explicit mock mode decides before anything else. `engineMode: "mock"` is the
    // standalone replay hook in [`mock`]: an in-process OpenAI-compatible listener that answers
    // /health, /v1/models and /v1/chat/completions with the scripted completion. It needs no python
    // worker, no `serve\server.py`, no `legacy.exe` and no GGUF weight on disk, so startup, health
    // polling and restart are verifiable on a machine that carries none of them.
    if let Some((_, cfg)) = run_config(exe_dir, data_dir) {
        if mock::is_mock_config(&cfg) {
            return start_mock(exe_dir, data_dir, &cfg);
        }
    }
    // Stage 5A: the ghost purge runs before every real raise, not only at boot: a config edited
    // while the window was open can name a weights file somebody deleted since. The rewrite is the
    // point here; the log lines belong to the boot pass, which prints them.
    let _ = purge_ghost_model(exe_dir, data_dir);
    // Stage 2C-3: the direct llama-server raise is the only raise this release has. The worker
    // branch that used to stand here - the serve\server.py plumbing, the planned argv, the owner
    // pipe - is gone with the retired stack. selected_engine answers None for every binary whose
    // name names no kind this release drives, so a leftover legacy.exe under engine\ is refused
    // with the reason instead of raised through a contract it has never heard of.
    match selected_engine(exe_dir, data_dir) {
        Some(_) => match model {
            Some(path) => start_llama_server(exe_dir, data_dir, Some(path)),
            // The SERVICE decision, made in one place: weights ride at start only when the person
            // opted in (`autoLoad`) AND the named file is really on disk. Without both, the raise
            // is the weightless service - the engine answers /health in a second or two and pages
            // no weight byte until a Load asks for one. The commit gate runs only on the weights
            // path, so a service raise succeeds on a machine that could not hold the model.
            None => {
                let (auto_load, named) = run_config(exe_dir, data_dir)
                    .map(|(_, cfg)| (weights_at_start_in(&cfg), resolved_model_path(&cfg, exe_dir)))
                    .unwrap_or((false, None));
                match named {
                    Some(p) if auto_load => {
                        if resolve_launch_model_path(exe_dir, data_dir, &p).is_some() {
                            start_llama_server(exe_dir, data_dir, Some(&p))
                        } else {
                            start_llama_server(exe_dir, data_dir, None)
                        }
                    }
                    _ => start_llama_server(exe_dir, data_dir, None),
                }
            }
        },
        None => Err(String::from(
            "no engine package: this release raises the upstream llama-server, and no llama-server.exe is installed. Press Install Engine in the window to fetch a llama.cpp build, or place one in engine/ or in one of the engine/<channel> folders.",
        )),
    }
}

fn launch_cancelled_error() -> String {
    String::from("the engine launch was cancelled by Stop")
}

fn start_with_model_blocking_at_epoch(
    exe_dir: &Path,
    data_dir: &Path,
    model: Option<&str>,
    stop_epoch: u64,
) -> Result<Running, String> {
    let _launch_guard = LAUNCH_BLOCKING_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    if current_launch_stop_epoch() != stop_epoch {
        return Err(launch_cancelled_error());
    }
    let result = start_with_model_inner(exe_dir, data_dir, model);
    match result {
        Ok(mut running) if current_launch_stop_epoch() != stop_epoch => {
            stop(&mut running);
            Err(launch_cancelled_error())
        }
        other => other,
    }
}

fn finish_launch_at_epoch(result: Result<Running, String>, stop_epoch: u64) -> Result<Running, String> {
    match result {
        Ok(mut running) if current_launch_stop_epoch() != stop_epoch => {
            stop(&mut running);
            Err(launch_cancelled_error())
        }
        other => other,
    }
}

fn run_sync_launch<F, R>(operation: F) -> R
where
    F: FnOnce() -> R,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(operation)
        }
        _ => operation(),
    }
}

/// Synchronous compatibility door for callers that cannot await. Async routes use the
/// spawn_blocking wrappers below; on a multi-thread runtime this keeps a synchronous caller from
/// occupying a Tokio worker with process creation and file hashing.
pub fn start_with_model(exe_dir: &Path, data_dir: &Path, model: Option<&str>) -> Result<Running, String> {
    let stop_epoch = current_launch_stop_epoch();
    let result = run_sync_launch(|| start_with_model_blocking_at_epoch(exe_dir, data_dir, model, stop_epoch));
    finish_launch_at_epoch(result, stop_epoch)
}

/// Async launch door. Process creation, Job Object attachment, probes and cold binary hashing all
/// stay on the blocking thread; the launch mutex is acquired and released inside that closure.
pub async fn start_with_model_async(
    exe_dir: PathBuf,
    data_dir: PathBuf,
    model: Option<String>,
) -> Result<Running, String> {
    let stop_epoch = current_launch_stop_epoch();
    let result = tokio::task::spawn_blocking(move || {
        start_with_model_blocking_at_epoch(&exe_dir, &data_dir, model.as_deref(), stop_epoch)
    })
    .await
    .map_err(|error| format!("the engine launch task failed: {error}"))?;
    finish_launch_at_epoch(result, stop_epoch)
}

/// Raise the engine SERVICE with zero weights: the real llama-server up on its port, answering
/// /health, paging no weight byte and running no commit gate. This is what auto-start, the
/// Service Start button and the post-Unload restart use; the model's tens of GiB are asked for
/// only when a Load does.
fn start_service_inner(exe_dir: &Path, data_dir: &Path) -> Result<Running, String> {
    next_load_generation();
    start_llama_server(exe_dir, data_dir, None)
}

/// End the engine. Closing the job handle ends llama-server in one kernel call, so the weights
/// leave memory on the spot and no zombie survives.
pub fn stop(running: &mut Running) -> Value {
    // Mark THIS launch intentional before the generation moves or any listener/job is terminated.
    // The readiness watcher captured this token and generation at adopt time, so an old watcher
    // stands down as Stopped instead of calling first_run_failed and rolling back a user Stop.
    running.intentional_stop.store(true, Ordering::SeqCst);
    // Every teardown of the engine tree lands here - unload, model swap, restart, backend switch,
    // the idle-service stop, window close - so this is the ONE place the load generation moves and
    // slot-0 ownership dies with the tree. A raise watcher spawned against the tree being ended
    // re-checks the generation before restoring and stands down when it has moved.
    invalidate_running(running);
    // Stage 2C-1: the mock raise is a listener inside this process, not a worker tree. Stopping it
    // is dropping the listener: the port is free again and the next start rebinds it. There is no
    // job to close and no child to reap, so the census the real stop answers is answered directly.
    if let Some(server) = running.mock.take() {
        server.shutdown();
        release_engine_port();
        clear_ctx_probe_cache();
        // UI Overhaul 3: the sidecar this very raise wrote, removed by its own recorded path. The
        // port slot is already released here, so reading `engine_port()` back would name the band's
        // base port, not the port the mock actually bound - when the hunt had landed anywhere above
        // the base, the stale file survived the stop and every reader kept seeing a running engine.
        let _ = std::fs::remove_file(&running.config_path);
        clear_engine_api_key(running.data_dir.as_ref());
        return serde_json::json!({
            "status": "Stopped",
            "running": false,
            "port": engine_port(),
            "pid": running.pid,
            "jobClosed": true,
            "workerGone": true,
            "freedGb": round1(hardware::free_ram_mb() as f64 / 1024.0),
            "note": "The in-process mock engine was shut down; the replay port is free again."
        });
    }
    // The owner pipe is dropped first. Stage 2C-3: every raise now carries `None` here - the
    // retired worker's EOF contract is gone - so this is a no-op the `Running` contract keeps.
    let _ = running.owner_pipe.lock().map(|mut g| g.take());
    let killed = running.job.terminate_and_close();
    // No wait on the child here. Closing the job handle is one synchronous kernel call that already
    // ends llama-server; waiting for a child to be reaped would block
    // the caller - and this runs inside the async runtime, where a blocked worker thread stops every
    // request and freezes the window. The census below only reports whether the pid is still there.
    let gone = !crate::win::process_alive(running.pid);
    // Phase 9, item 5: the negative cache belongs to the engine that refused it. The next one may be a
    // different kind on a different port with different endpoints, so every path is worth asking again.
    clear_ctx_probe_cache();
    // UI Overhaul 3: the same rule as the mock branch above - the sidecar goes by the path this
    // raise recorded, never by re-reading the port slot after the claim may have moved.
    let _ = std::fs::remove_file(&running.config_path);
    // Remove the per-launch API key file and clear the in-memory slot so the stopped engine's token
    // cannot be reused; the server read it only at startup, so this is safe now that the tree is dead.
    clear_engine_api_key(running.data_dir.as_ref());
    serde_json::json!({
        "status": "Stopped",
        "running": false,
        "port": engine_port(),
        "pid": running.pid,
        "jobClosed": killed,
        // The kernel may still be reaping the pid when this answer is built, so this is a census,
        // not a promise; the watch task confirms the port is gone a moment later.
        "workerGone": gone,
        "freedGb": round1(hardware::free_ram_mb() as f64 / 1024.0),
        "note": "The job handle was closed; the whole engine tree is gone."
    })
}

/// The budget a reset is allowed to spend before it answers. Ending the old tree and spawning a
/// fresh worker is a handful of kernel calls; the weights load afterwards and `watch_ready_reason` reports
/// that phase. 2.5 s is the ceiling for the reset itself, not for the load.
pub const RESET_BUDGET_MS: u64 = 2_500;
/// Re-raise the engine from scratch on the same port.
///
/// `stop` closes the job handle, which ends llama-server in one kernel call. Nothing here touches a
/// handle the WebView or the Win32 window owns, so the window stays open through a reset. The port
/// is waited for inside the budget - the kernel releases 8080 when the tree dies, and answering
/// "port is held" a few milliseconds after a reset we caused ourselves would be a lie. Then
/// `start_with_model` reads `engine_config.json` again from disk and raises a fresh server.
///
/// Returns `(fresh_running, previous_pid, elapsed_ms)`.
pub async fn restart(
    exe_dir: PathBuf,
    data_dir: PathBuf,
    running: Option<Running>,
) -> Result<(Running, u32, u64), String> {
    restart_with_model(exe_dir, data_dir, running, None).await
}

/// Owned stop/wait/start operation shared by reset, compatibility restart and Load. The model is
/// captured before the blocking closure, and the launch mutex covers the complete transition.
async fn restart_inner(
    exe_dir: PathBuf,
    data_dir: PathBuf,
    mut running: Option<Running>,
    model: Option<String>,
    service_only: bool,
    expected_stop_epoch: Option<u64>,
) -> Result<(Running, u32, u64), String> {
    let previous_pid = running.as_ref().map(|running| running.pid).unwrap_or(0);
    let at = now_ms();
    let stop_epoch = expected_stop_epoch.unwrap_or_else(current_launch_stop_epoch);
    let result = tokio::task::spawn_blocking(move || {
        // The same mutex covers stop, the port wait and the fresh raise. The guard never crosses
        // an await: this entire operation runs on one blocking thread.
        let _launch_guard = LAUNCH_BLOCKING_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        if current_launch_stop_epoch() != stop_epoch {
            if let Some(running) = running.as_mut() {
                stop(running);
            }
            return Err(launch_cancelled_error());
        }
        if let Some(running) = running.as_mut() {
            stop(running);
        }
        if running.is_some() {
            let deadline = at + RESET_BUDGET_MS;
            while port_open(engine_port()) && now_ms() < deadline {
                std::thread::sleep(Duration::from_millis(40));
            }
        }
        if current_launch_stop_epoch() != stop_epoch {
            return Err(launch_cancelled_error());
        }
        let fresh = if service_only {
            start_service_inner(&exe_dir, &data_dir)?
        } else {
            start_with_model_inner(&exe_dir, &data_dir, model.as_deref())?
        };
        if current_launch_stop_epoch() != stop_epoch {
            let mut fresh = fresh;
            stop(&mut fresh);
            return Err(launch_cancelled_error());
        }
        Ok((fresh, previous_pid, now_ms().saturating_sub(at)))
    })
    .await
    .map_err(|error| format!("the engine restart task failed: {error}"))?;
    match result {
        Ok((mut fresh, _, _)) if current_launch_stop_epoch() != stop_epoch => {
            stop(&mut fresh);
            Err(launch_cancelled_error())
        }
        other => other,
    }
}

pub async fn restart_with_model(
    exe_dir: PathBuf,
    data_dir: PathBuf,
    running: Option<Running>,
    model: Option<String>,
) -> Result<(Running, u32, u64), String> {
    restart_inner(exe_dir, data_dir, running, model, false, None).await
}

pub async fn restart_with_model_at_epoch(
    exe_dir: PathBuf,
    data_dir: PathBuf,
    running: Option<Running>,
    model: Option<String>,
    stop_epoch: u64,
) -> Result<(Running, u32, u64), String> {
    restart_inner(exe_dir, data_dir, running, model, false, Some(stop_epoch)).await
}

pub async fn restart_service(
    exe_dir: PathBuf,
    data_dir: PathBuf,
    running: Option<Running>,
) -> Result<(Running, u32, u64), String> {
    restart_inner(exe_dir, data_dir, running, None, true, None).await
}

/// The one sidecar path every real, mock, and compat reader shares.
pub fn sidecar_path(data_dir: &Path, port: u16) -> PathBuf {
    data_dir.join("sidecar").join(format!("engine-{port}.json"))
}

/// Current records carry top-level model; older records used sidecar.model or model_name.
pub fn sidecar_model(cfg: &Value) -> Option<String> {
    cfg["model"]
        .as_str()
        .or_else(|| cfg["sidecar"]["model"].as_str())
        .or_else(|| cfg["model_name"].as_str())
        .filter(|name| !name.is_empty())
        .map(String::from)
}

/// Remove the sidecar configs a previous run left claiming a loaded model. A stale sidecar is what
/// lets the interface show "Unload / Ready" while nothing is running: the Models screen reads the
/// loaded model from it. Every `engine-<port>.json` record in the folder is swept, but only when
/// its owner is dead or unrecorded: a sidecar whose pid is alive belongs to an engine that is still
/// up - a second window, or a raise this boot has not stopped - and wiping it would blank a live
/// screen. Records that name no owner, or that no longer parse, claim nothing a screen can read, so
/// they go. Any other file in the folder is not this release's shape and is never touched.
pub fn clear_sidecar(data_dir: &Path) {
    let dir = data_dir.join("sidecar");
    let Ok(entries) = std::fs::read_dir(&dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        // Only this release's own engine records: engine-<digits>.json and nothing else.
        let Some(port_part) = name.strip_prefix("engine-").and_then(|rest| rest.strip_suffix(".json")) else { continue };
        if port_part.is_empty() || !port_part.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let path = entry.path();
        let owned_by_the_dead = match std::fs::read_to_string(&path) {
            Ok(text) => {
                let parsed: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).unwrap_or(Value::Null);
                match parsed["pid"].as_u64() {
                    Some(pid) => !crate::win_ffi::process_alive(pid as u32),
                    // A record with no pid names no owner: it cannot be a live engine's claim.
                    None => true,
                }
            }
            // An unreadable record claims nothing a screen can read either.
            Err(_) => true,
        };
        if owned_by_the_dead {
            let _ = std::fs::remove_file(&path);
        }
    }
}
/* ============================================================================
   Saved state the UI owns: presets per case, per-model settings, custom values,
   and the auto-start switch. All three live in this release's own `data\` folder.
   ============================================================================ */
/// Named launch scenarios the user can pick on the Models screen.
pub const PRESETS_FILE: &str = "engine_presets.json";
/// Overrides remembered per weight file / pack id.
pub const MODEL_SETTINGS_FILE: &str = "model_settings.json";
/// App-level switches (auto-start of the engine, telemetry lines, memory toggle).
pub const APP_SETTINGS_FILE: &str = "app_settings.json";
/// Flags this app owns. A custom value written by the user may never overwrite one of them:
/// the address, the weights, the pack and the worker's mock options are not user-editable.
pub const LOCKED_FLAGS: &[&str] = &[
    "--port",
    "--host",
    "--api-key",
    "--api-key-file",
    "--no-api-key",
    "--owner-fd",
    "--config",
    "--engine",
    "--offline",
    "--no-sync",
    "--model",
    "--native",
    "--ple-gguf",
    "--pack",
    "--script",
    "--script-cycle",
    "--script-delay",
    "--active-params",
    // The planner-owned launch words: the weights, the card split, the draft model and the
    // speculative block are decided from the shard scan and the measured card, never from a manual
    // flag. Upstream #27839 / #27850 make a manual -md beside an MTP spec type a broken launch, so
    // the door refuses the pair at the write instead of meeting it at model load.
    "--model-draft",
    "--spec-draft-model",
    "--spec-type",
    "--n-gpu-layers",
    "--gpu-layers",
    // Legacy-only planner/vision controls and auth/TLS/network-exposure options are never custom
    // user flags. Underscore and equals spellings are normalized by custom_flag_forbidden.
    "--vision-mode",
    "--vision",
    "--mmproj",
    "--no-mmproj-offload",
    "--expert-cache",
    "--expert-profile",
    "--cache-disk",
    "--prefill",
    "--vram-reserve-mib",
    "--resident-budget-gib",
    "--expert-cache-per-layer",
    "--resident-experts",
    "--ssl-key-file",
    "--ssl-cert-file",
    "--allow-unauthenticated-tools",
    "--allow-unauthenticated",
    "--proxy",
    "--url",
    "--auth",
    "--token",
    "--access-token",
    "--bearer-token",
];
/// The draft-model words the planner owns, in every spelling. LOCKED_FLAGS already refuses the two
/// long spellings at the config door; this list is the merge point's own defense for a hand-edited
/// config that never passed the door, and it adds the `-md` short spelling to the same refusal.
/// `append_custom_args` reads it, and the spec planner's own mutual-exclusion guard
/// (`plan::spec::names_external_draft`) reads the argv for the same words.
pub const PLANNER_DRAFT_FLAGS: [&str; 3] = ["-md", "--model-draft", "--spec-draft-model"];
/// KV cache, tensor placement and GPU-layer controls are decided by the planner. Clean-shape
/// `LaunchOverrides` values are supported; raw custom spellings must not append a second value.
pub const PLANNER_OWNED_FLAGS: &[&str] = &[
    "--cache-type-k", "-ctk", "--cache-type-v", "-ctv",
    "--override-tensor", "-ot", "-ngl", "--n-gpu-layers", "--gpu-layers",
];

fn planner_owned_flag(flag: &str) -> bool {
    let base = flag.split('=').next().unwrap_or(flag);
    let normalized = base.replace('_', "-").to_ascii_lowercase();
    PLANNER_OWNED_FLAGS.iter().any(|owned| owned.eq_ignore_ascii_case(&normalized))
}

/// The short flags the Manual-flags door may carry: every one is a scheduling or fit switch the
/// engine documents, and none is a routing, weights or safety word. A short flag outside this list
/// is refused at the door and noted at the launch, never passed raw; the pinned safety words
/// (`-m`, `-md`, `-ngl`) are never in it.
pub const SAFE_SHORT_FLAGS: [&str; 9] = ["-fit", "-lm", "-lzm", "-fa", "-b", "-ub", "-t", "-tb", "-np"];
/// Flags the named launch controls write. Anything else in the args is a custom value the user added.
pub const KNOWN_FLAGS: &[&str] = &[
    "--max-context",
    "--kv",
    "--kv-resident",
    "--resident-budget-gib",
    "--prompt-cache",
    "--expert-cache-per-layer",
    "--vram-reserve-mib",
    "--vram-elastic",
    "--resident-experts",
    "--expert-cache",
    "--mtp",
    "--spec",
    "--idle-unload",
    "--no-prompt-cache",
    "--no-elastic-expert-cache",
    // Written by this release's own budget, so a reset must not drop them: the pool size, the draft
    // acceptance floor, YaRN above the trained window, and the profile copied out of the weights folder.
    "--pool-workers",
    "--spec-min-p",
    "--rope-scaling",
    "--rope-scale",
    "--expert-profile",
];
/// A user-supplied flag is a long option of this engine, or one of the documented short flags:
/// `--lower-case-name`, or `-fit` / `-lm` / `-lzm` / `-fa` / `-b` / `-ub` / `-t` / `-tb` / `-np`.
/// Anything else - the pinned safety words, the retired stack's spellings - is refused here.
/// The single denylist used by both config validation and launch-time custom-argument merging.
/// Equals forms are reduced to their flag name and underscores to hyphens before comparison.
pub(crate) fn custom_flag_forbidden(flag: &str) -> bool {
    let base = flag.split('=').next().unwrap_or(flag);
    let normalized = base.replace('_', "-").to_ascii_lowercase();
    plan::is_cache_disk_flag(flag)
        || planner_owned_flag(flag)
        || normalized == "-md"
        || normalized == "--cache-disk"
        || LOCKED_FLAGS.iter().any(|locked| locked.eq_ignore_ascii_case(&normalized))
}

pub fn custom_flag_ok(flag: &str) -> bool {
    if custom_flag_forbidden(flag) {
        return false;
    }
    if SAFE_SHORT_FLAGS.contains(&flag) {
        return true;
    }
    if !flag.starts_with("--") || flag.len() < 3 || flag.len() > 40 {
        return false;
    }
    if LOCKED_FLAGS.contains(&flag) {
        return false;
    }
    flag[2..].chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// Whether one token in the config's args is a custom-flag entry this release carries: a long
/// option the planner does not own, or one of the documented short flags. One reader for the
/// extraction, the launch view and the reset, so the three can never disagree about what is custom.
pub fn is_custom_flag_token(text: &str) -> bool {
    if SAFE_SHORT_FLAGS.contains(&text) {
        return true;
    }
    text.starts_with("--") && !KNOWN_FLAGS.contains(&text) && !LOCKED_FLAGS.contains(&text)
}

/// A user-supplied value: a short plain word/number/path, never a control sequence.
pub fn custom_value_ok(value: &Value) -> bool {
    match value {
        Value::String(s) => s.len() <= 200 && !s.chars().any(|c| c == '\n' || c == '\r' || c == '\0'),
        Value::Number(n) => n.as_f64().map(|v| v.is_finite()).unwrap_or(false),
        Value::Bool(_) => true,
        _ => false,
    }
}

pub(crate) fn read_json(path: &Path) -> Value {
    std::fs::read(path)
        .ok()
        .and_then(|bytes| {
            // A file an external editor saved with a UTF-8 BOM still reads: every other config
            // reader in this crate strips the BOM first, and this one silently answered "no
            // settings" over a perfectly readable file.
            let body: &[u8] = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
            serde_json::from_slice(body).ok()
        })
        .unwrap_or_else(|| serde_json::json!({}))
}

/// Write a JSON store. The target must be inside this release's own `data` folder: `models` is a
/// junction onto the shared weight tree, so a config, a preset or a log must never be written there.
/// The refusal happens before any folder is created and before a byte is opened.
pub(crate) fn write_json(data_dir: &Path, path: &Path, value: &Value) -> Result<(), String> {
    if !path.starts_with(data_dir) {
        return Err(format!(
            "{} is outside this release's data folder {}; UnStrata writes its configs, presets and logs only under data",
            path.display(),
            data_dir.display()
        ));
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let text = serde_json::to_string_pretty(value).map_err(|e| format!("{e}"))?;
    crate::compat::atomic_write_file(path, &text)
        .map_err(|e| format!("{} could not be written: {e}", path.display()))
}

/// The scenarios this app ships. Every key is a launch control `launch_apply` already understands,
/// so applying a preset is the same validated write as pressing Save on a parameter.
pub fn preset_scenarios() -> Vec<Value> {
    macro_rules! scenario {
        ($id:expr, $label:expr, $note:expr, $($k:expr => $v:expr),+) => {
            serde_json::json!({
                "id": $id, "label": $label, "note": $note, "builtin": true,
                "set": serde_json::json!({ $($k: $v),+ })
            })
        };
    }
    vec![
        scenario!("chat-balanced", "Chat, balanced", "Everyday answers: mid context, mid sampling, draft on.",
            "maxContext" => 32768u64, "kv" => "q4_0", "kvResident" => 4096u64, "residentBudgetGiB" => 4.0,
            "promptCache" => 2u64, "specDraft" => 2u64, "idleUnloadS" => 120.0,
            "temperature" => 0.6, "top_p" => 0.9, "top_k" => 40u64, "min_p" => 0.05, "thinkingBudget" => 2048u64),
        scenario!("long-docs", "Long documents / RAG", "Big context, careful sampling, checkpoints kept.",
            "maxContext" => 131072u64, "kv" => "k8v4", "kvResident" => 8192u64, "residentBudgetGiB" => 8.0,
            "promptCache" => 4u64, "specDraft" => 1u64, "idleUnloadS" => 300.0,
            "temperature" => 0.3, "top_p" => 0.85, "top_k" => 20u64, "min_p" => 0.1, "thinkingBudget" => 4096u64),
        scenario!("code-fast", "Code & quick drafts", "Short context, fast drafts, low thinking.",
            "maxContext" => 16384u64, "kv" => "int8", "kvResident" => 2048u64, "residentBudgetGiB" => 2.0,
            "promptCache" => 1u64, "specDraft" => 3u64, "mtpDraftLayer" => true, "idleUnloadS" => 60.0,
            "temperature" => 0.9, "top_p" => 0.95, "top_k" => 64u64, "min_p" => 0.02, "thinkingBudget" => 0u64),
        scenario!("precise", "Math / precise reasoning", "Cold sampling, long thinking, no draft.",
            "maxContext" => 65536u64, "kv" => "fp16", "kvResident" => 4096u64, "residentBudgetGiB" => 6.0,
            "promptCache" => 2u64, "specDraft" => 0u64, "mtpDraftLayer" => false, "idleUnloadS" => 180.0,
            "temperature" => 0.1, "top_p" => 0.7, "top_k" => 10u64, "min_p" => 0.2, "thinkingBudget" => 8192u64),
        scenario!("low-ram", "Low RAM host", "Elastic cache, small budget, quick unload.",
            "maxContext" => 8192u64, "kv" => "q4_0", "kvResident" => 1024u64, "residentBudgetGiB" => 1.0,
            "vramReserveMiB" => 2048u64, "elasticExpertCache" => true, "promptCache" => 0u64, "specDraft" => 0u64,
            "idleUnloadS" => 30.0, "temperature" => 0.5, "top_p" => 0.9, "top_k" => 32u64, "min_p" => 0.05,
            "thinkingBudget" => 1024u64),
        scenario!("batch-experts", "Batch / many experts", "Per-layer slots, big locked budget, slow unload.",
            "maxContext" => 32768u64, "kv" => "q4_0", "residentBudgetGiB" => 10.0, "expertCachePerLayer" => true,
            "residentExperts" => true, "promptCache" => 6u64, "specDraft" => 2u64, "idleUnloadS" => 600.0,
            "temperature" => 0.4, "top_p" => 0.9, "top_k" => 32u64, "min_p" => 0.05, "thinkingBudget" => 2048u64),
        scenario!("cold-minimal", "Minimal footprint", "Nothing resident, nothing cached, unload fast.",
            "maxContext" => 4096u64, "kv" => "q4_0", "kvResident" => 0u64, "residentBudgetGiB" => 0.0,
            "promptCache" => 0u64, "specDraft" => 0u64, "mtpDraftLayer" => false, "idleUnloadS" => 20.0,
            "temperature" => 0.5, "top_p" => 0.9, "top_k" => 32u64, "min_p" => 0.05, "thinkingBudget" => 0u64),
    ]
}

fn presets_path(data_dir: &Path) -> PathBuf {
    data_dir.join(PRESETS_FILE)
}

/// The preset list the Models screen shows: shipped scenarios first, then the user's own saves.
pub fn preset_list(data_dir: &Path) -> Value {
    let saved = read_json(&presets_path(data_dir));
    let user: Vec<Value> = saved["presets"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|p| {
            let mut p = p;
            p["builtin"] = Value::Bool(false);
            p
        })
        .collect();
    let mut all = preset_scenarios();
    all.extend(user);
    serde_json::json!({
        "presets": Value::Array(all),
        "applied": saved["applied"].clone(),
        "note": "Applying a preset writes the launch config; the engine picks it up on the next start."
    })
}

/// Save one preset under a name the user typed. A shipped scenario is never overwritten.
pub fn preset_save(data_dir: &Path, body: &Value) -> Result<Value, String> {
    let id = body["id"].as_str().ok_or("preset: expected an id")?;
    let label = body["label"].as_str().unwrap_or(id).trim();
    if label.is_empty() || label.len() > 60 {
        return Err("preset: the name must be 1..60 characters".into());
    }
    let set = body["set"].as_object().ok_or("preset: expected {set: {...}}")?;
    if set.is_empty() {
        return Err("preset: nothing to remember".into());
    }
    let path = presets_path(data_dir);
    let mut store = read_json(&path);
    let mut list = store["presets"].as_array().cloned().unwrap_or_default();
    let entry = serde_json::json!({ "id": id, "label": label, "note": body["note"].as_str().unwrap_or(""), "set": Value::Object(set.clone()) });
    if let Some(at) = list.iter_mut().position(|p| p["id"].as_str() == Some(id)) {
        list[at] = entry.clone();
    } else {
        if list.len() >= 40 {
            return Err("preset: 40 saved presets is the ceiling".into());
        }
        list.push(entry.clone());
    }
    store["presets"] = Value::Array(list);
    write_json(data_dir, &path, &store)?;
    Ok(preset_list(data_dir))
}

pub fn preset_delete(data_dir: &Path, id: &str) -> Result<Value, String> {
    if preset_scenarios().iter().any(|p| p["id"].as_str() == Some(id)) {
        return Err("preset: a shipped scenario cannot be deleted".into());
    }
    let path = presets_path(data_dir);
    let mut store = read_json(&path);
    let mut list = store["presets"].as_array().cloned().unwrap_or_default();
    let before = list.len();
    list.retain(|p| p["id"].as_str() != Some(id));
    if list.len() == before {
        return Err(format!("preset \"{id}\" is not stored"));
    }
    store["presets"] = Value::Array(list);
    if store["applied"].as_str() == Some(id) {
        store["applied"] = Value::Null;
    }
    write_json(data_dir, &path, &store)?;
    Ok(preset_list(data_dir))
}

/// Apply a named preset: the same validated write as a launch control, plus the preset's own id
/// remembered so the screen can mark which scenario is in force.
pub fn preset_apply(exe_dir: &Path, data_dir: &Path, id: &str) -> Result<Value, String> {
    let all = preset_list(data_dir)["presets"].as_array().cloned().unwrap_or_default();
    let found = all.iter().find(|p| p["id"].as_str() == Some(id)).ok_or(format!("preset \"{id}\" is not listed"))?;
    let set = found["set"].clone();
    let view = launch_apply(exe_dir, data_dir, &set)?;
    let path = presets_path(data_dir);
    let mut store = read_json(&path);
    store["applied"] = Value::String(id.to_string());
    write_json(data_dir, &path, &store)?;
    Ok(serde_json::json!({ "ok": true, "applied": id, "label": found["label"].clone(), "config": view }))
}

fn model_settings_path(data_dir: &Path) -> PathBuf {
    data_dir.join(MODEL_SETTINGS_FILE)
}

/// The per-model shelf's three HTTP doors (`GET /api/model-settings`, `/save`, `/delete`) were retired
/// in Batch 2 with the routes: the window edits what it wants to remember through the run settings, and
/// nothing in the shipped page or the engine named these. What stays is the store itself - a file a
/// person or an operator can still place beside the launch config - and the reader below, which applies
/// it when that model starts.
///
/// The saved overrides for one model, looked up by id, folder name or file name.
pub fn model_settings_for(data_dir: &Path, model: &str) -> Option<Value> {
    let store = read_json(&model_settings_path(data_dir));
    let models = store["models"].as_object()?;
    // The normalized full identifier is the primary key. The exact spelling is a compatibility
    // fallback for older hand-written shelves, never a reason to merge two different models.
    if let Some(found) = models.get(&model_key(model)).or_else(|| models.get(model)) {
        return Some(found.clone());
    }
    let tail = Path::new(model).file_name().map(|n| n.to_string_lossy().to_string())?;
    let mut matches = models.iter().filter(|(key, _)| {
        Path::new(key.as_str()).file_name().map(|n| n.to_string_lossy().to_string()) == Some(tail.clone())
    });
    let first = matches.next().map(|(_, value)| value.clone())?;
    // A bare file name is unambiguous only when one model owns it. Two folders with the same GGUF
    // name must not silently share sampling, reasoning or engine bindings.
    if matches.next().is_some() { return None; }
    Some(first)
}

/// Wave 9: the one shared normalized identifier every per-model door keys on: case-folded,
/// slash-normalized, trimmed. A path that differs only in case or slash style is one model and
/// one shelf, never two - the preset door, the thinking probe and the reader above all speak it.
pub fn model_key(model: &str) -> String {
    model.trim().replace('\\', "/").to_lowercase()
}

/// Wave 9: save one model's parameter preset. The set maps one-to-one onto the run controls the
/// window carries (the sampling asks, the output ceiling, the reasoning level); a set that is not
/// an object of scalars, or carries more parameters than the drawer draws, is refused with the
/// reason instead of stored. The write lands in the resolved data dir, so a read-only install
/// never sees it and a portable one keeps it beside the launch config.
pub fn model_preset_save(data_dir: &Path, model: &str, set: &Value) -> Result<Value, String> {
    let key = model_key(model);
    if key.is_empty() {
        return Err("preset: the model identifier is empty".into());
    }
    let obj = set.as_object().ok_or("preset: expected a set object")?;
    if obj.len() > 24 {
        return Err("preset: a preset carries at most 24 parameters".into());
    }
    for (k, v) in obj {
        if k == "customArgs" && v.is_array() {
            // The older launch shelf stores its custom argv beside the scalar profile fields.
            // Keep that shape intact; every other non-scalar is still refused.
            continue;
        }
        if !v.is_number() && !v.is_string() && !v.is_boolean() {
            return Err(format!("preset: {k} is not a scalar a run control carries"));
        }
    }
    /* The shelf is one read-modify-write store: two saves landing together (the drawer writes one
       the moment a control moves, and a person or a test can move two within a tick) used to
       interleave - both read the old shelf, and the last write carried the stale base, so an
       older set could land over a newer one. One process-wide lock serializes the pair, the same
       shape the usage ledger's open-append-write lock uses; it is never held across an await. */
    static PRESET_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = PRESET_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let path = model_settings_path(data_dir);
    let mut store = read_json(&path);
    let mut models = store["models"].as_object().cloned().unwrap_or_default();
    models.insert(key, set.clone());
    store["models"] = serde_json::Value::Object(models.into_iter().collect());
    write_json(data_dir, &path, &store)?;
    Ok(serde_json::json!({ "ok": true, "model": model, "set": set }))
}

fn has_ascii_drive_prefix(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn strip_local_verbatim_disk_prefix(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        if has_ascii_drive_prefix(rest) && rest.len() > 2 && matches!(rest.as_bytes()[2], b'\\' | b'/') {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

fn confined_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

fn reparse_metadata(meta: &std::fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Component keys are used only for matching a declared root to a candidate. In particular, this
/// is not a string starts_with: `models_evil` cannot be mistaken for `models`.
fn normalized_component_parts(path: &Path) -> Vec<(String, std::ffi::OsString)> {
    let path = strip_local_verbatim_disk_prefix(path);
    path.components()
        .filter_map(|component| {
            let raw = component.as_os_str().to_os_string();
            match component {
                std::path::Component::Prefix(prefix) => Some((
                    prefix.as_os_str().to_string_lossy().to_ascii_lowercase(),
                    raw,
                )),
                std::path::Component::RootDir => Some((std::path::MAIN_SEPARATOR.to_string(), raw)),
                std::path::Component::CurDir => None,
                std::path::Component::ParentDir => Some((String::from(".."), raw)),
                std::path::Component::Normal(name) => {
                    let text = name.to_string_lossy().to_string();
                    let key = if cfg!(target_os = "windows") { text.to_ascii_lowercase() } else { text };
                    Some((key, raw))
                }
            }
        })
        .collect()
}

/// Reject links below the declared root, while deliberately skipping the root itself. Thus a
/// declared Release\\models junction is allowed, but a junction inside that store is not.
fn inner_reparse_in_tail(root: &Path, candidate: &Path) -> bool {
    let candidate = if candidate.is_absolute() || has_ascii_drive_prefix(&candidate.to_string_lossy()) {
        candidate.to_path_buf()
    } else {
        root.join(candidate)
    };
    let root_parts = normalized_component_parts(root);
    let candidate_parts = normalized_component_parts(&candidate);
    let root_keys: Vec<String> = root_parts.iter().map(|(key, _)| key.clone()).collect();
    let candidate_keys: Vec<String> = candidate_parts.iter().map(|(key, _)| key.clone()).collect();
    let matches_root = candidate_keys.len() >= root_keys.len()
        && candidate_keys[..root_keys.len()] == root_keys[..];
    if !matches_root {
        // A candidate may use the canonical target spelling rather than the declared junction
        // spelling. Inspect that root too, otherwise an inner link can bypass the raw-root check.
        if let Ok(canonical) = std::fs::canonicalize(root) {
            if canonical != root {
                return inner_reparse_in_tail(&canonical, &candidate);
            }
        }
        return false;
    }
    if candidate_keys.len() == root_keys.len() {
        return false;
    }
    let mut current = root.to_path_buf();
    for (key, name) in candidate_parts[root_parts.len()..].iter() {
        if key == ".." {
            return true;
        }
        current.push(name);
        match std::fs::symlink_metadata(&current) {
            Ok(meta) if reparse_metadata(&meta) => return true,
            Ok(_) => {}
            Err(_) => return true,
        }
    }
    false
}

/// Build the validation roots once. Declared roots stay in the list alongside their canonical
/// targets so both spellings through a root-level junction remain valid.
pub(crate) fn confined_model_roots(exe_dir: &Path, data_dir: &Path, declared: &[PathBuf]) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    for root in declared {
        if !roots.contains(root) {
            roots.push(root.clone());
        }
    }
    for root in [exe_dir.join("models"), data_dir.join("models")] {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    let canonical: Vec<PathBuf> = roots.iter().filter_map(|root| std::fs::canonicalize(root).ok()).collect();
    for root in canonical {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    roots
}

/// Resolve one candidate through PathGate, then check regular-file status only after the gate has
/// succeeded. Only a local verbatim disk prefix is stripped; UNC and device spellings stay rejected.
pub(crate) fn confined_model_candidate(roots: &[PathBuf], data_dir: &Path, candidate: &Path) -> Option<PathBuf> {
    if !confined_gguf(candidate) {
        return None;
    }
    let plain = strip_local_verbatim_disk_prefix(candidate);
    let raw = plain.to_str()?;
    for root in roots {
        let gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Model).with_data_dir(data_dir);
        if let Ok(resolved) = gate.resolve(raw, crate::path_gate::AccessMode::Read) {
            if inner_reparse_in_tail(root, &plain) {
                continue;
            }
            if confined_gguf(&resolved) && resolved.is_file() {
                return Some(resolved);
            }
        }
    }
    None
}

/// Resolve a model for launch or profiling without probing an unsafe raw path.
/// Declared roots are tried first. An absolute external picker path is allowed only when its
/// parent directory can validate the main file and all sibling shards.
pub(crate) fn resolve_launch_model_path(exe_dir: &Path, data_dir: &Path, raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || raw.chars().any(|ch| ch.is_ascii_control()) {
        return None;
    }
    if crate::path_gate::validate_shape(trimmed).is_err() {
        return None;
    }
    let lexical = resolve_launch_path(trimmed, exe_dir);
    let found = crate::compat::resolve_weights(exe_dir, data_dir, &lexical)?;
    let found_lexical = resolve_launch_path(&found, exe_dir);
    if let Some(path) = crate::api::tools::resolve_model_path_in_roots(exe_dir, data_dir, &found_lexical) {
        return Some(path);
    }
    if !Path::new(&lexical).is_absolute() {
        return None;
    }
    let candidate = PathBuf::from(&lexical);
    let parent = candidate.parent()?;
    let roots = vec![parent.to_path_buf()];
    confined_model_candidate(&roots, data_dir, &candidate)
}

/// Raw lexical validation is intentionally separate from PathGate: no trim, no fallback and no
/// filesystem probe happens until every raw check has passed.
fn normalize_model_input(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.chars().any(|ch| ch.is_control()) {
        return None;
    }
    let first = raw.chars().next()?;
    let last = raw.chars().last()?;
    if first.is_whitespace() || last.is_whitespace() || matches!(first, '/' | '\\') || matches!(last, '/' | '\\') {
        return None;
    }
    if matches!(raw, "." | "./" | ".\\") {
        return None;
    }
    let mut text = raw.to_string();
    if text.starts_with("./") || text.starts_with(".\\") {
        text = text[2..].to_string();
        if text.is_empty() || text.starts_with('/') || text.starts_with('\\') {
            return None;
        }
    }
    let drive = has_ascii_drive_prefix(&text);
    if drive {
        let bytes = text.as_bytes();
        if bytes.len() <= 3 || (bytes[2] != b'\\' && bytes[2] != b'/') {
            return None;
        }
    } else if text.contains(':') {
        return None;
    }
    let remainder = if drive { &text[3..] } else { text.as_str() };
    if remainder.is_empty() || remainder.contains(':') {
        return None;
    }
    for segment in remainder.split(|ch| ch == '/' || ch == '\\') {
        if segment.is_empty() || matches!(segment, "." | "..") || segment.ends_with('.') || segment.ends_with(' ') {
            return None;
        }
    }
    Some(text)
}

/// Wave 9: the reasoning verdict for one model, read from the GGUF header's own chat template -
/// never guessed from the file name. A template that names a reasoning channel (a level ladder or
/// the think tag) is thinking-capable; one that names none, or only an enable_thinking toggle this
/// release's wire cannot carry, is not. The scan reads shard zero of a pack or the single file and
/// never touches a tensor payload.
pub fn model_thinking(exe_dir: &Path, data_dir: &Path, model: &str) -> Value {
    let missing = || serde_json::json!({ "ok": false, "supported": false, "kind": "none", "levels": [], "note": "no weights file answers that model" });
    let Some(normalized) = normalize_model_input(model) else {
        return missing();
    };
    let declared = crate::compat::models_roots(exe_dir, data_dir);
    let roots = confined_model_roots(exe_dir, data_dir, &declared);
    let answer_file = |file: &Path| -> Value {
        match gguf::scan_model_with_validator(file, |candidate| confined_model_candidate(&roots, data_dir, candidate)) {
            Some(scan) => {
                let (kind, levels) = gguf::thinking_from_template(&scan.chat_template);
                serde_json::json!({
                    "ok": true,
                    "supported": kind == "levels" || kind == "tags",
                    "kind": kind,
                    "levels": levels,
                    "effort_levels": gguf::effort_levels(&scan.chat_template),
                    "mtp": scan.has_mtp || scan.nextn_predict_layers > 0,
                    "moe": scan.has_experts,
                    "ple": scan.has_ple,
                })
            }
            None => missing(),
        }
    };

    // Step 2: direct confined resolution. A missing candidate is not an existing match and therefore
    // does not prevent the anchored relative forms below from being tried.
    if let Some(file) = confined_model_candidate(&roots, data_dir, Path::new(&normalized)) {
        return answer_file(&file);
    }

    // Step 3: only strictly relative names get safe, known-directory anchors.
    if !has_ascii_drive_prefix(&normalized) {
        let mut anchors = vec![exe_dir.join(&normalized), data_dir.join(&normalized)];
        let first = normalized.split(|ch| ch == '/' || ch == '\\').next().unwrap_or("");
        let names_dir = |dir: &Path| {
            dir.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case(first))
        };
        if names_dir(exe_dir) {
            if let Some(parent) = exe_dir.parent() {
                anchors.push(parent.join(&normalized));
            }
        }
        if names_dir(data_dir) {
            if let Some(parent) = data_dir.parent() {
                anchors.push(parent.join(&normalized));
            }
        }
        for anchor in anchors {
            if let Some(file) = confined_model_candidate(&roots, data_dir, &anchor) {
                return answer_file(&file);
            }
        }
    }

    // Step 4: catalog fallback only after clean lexical validation and no existing direct/anchor match.
    let wanted = model_key(&normalized);
    for m in crate::compat::scan_models(exe_dir, data_dir) {
        let by_id = model_key(&m.id) == wanted;
        let by_name = model_key(&m.name) == wanted;
        let by_path = model_key(&m.path) == wanted;
        if by_id || by_name || by_path {
            let Some(file) = confined_model_candidate(&roots, data_dir, Path::new(&m.path)) else {
                return missing();
            };
            return answer_file(&file);
        }
    }
    missing()
}

fn app_settings_path(data_dir: &Path) -> PathBuf {
    data_dir.join(APP_SETTINGS_FILE)
}

/// App-level switches. Auto-start is ON by default since D7-1: what it raises is the engine SERVICE -
/// the HTTP facade, a process of a few tens of megabytes - and never the weights, so opening the window
/// still allocates no memory for a model. The run config decides for a machine that has no saved switch
/// yet, and a switch the person saved on the Models screen always wins over the config.
pub fn app_settings(data_dir: &Path) -> Value {
    let store = read_json(&app_settings_path(data_dir));
    serde_json::json!({
        "autoStart": store["autoStart"].as_bool().unwrap_or(true),
        "autoStopOnClose": store["autoStopOnClose"].as_bool().unwrap_or(true),
        "memories": store["memories"].as_bool().unwrap_or(false),
        "telemetry": store["telemetry"].as_bool().unwrap_or(false),
        // D7-1: the default raise is the SERVICE, idle. The sentence has to say what is raised, because
        // "auto-start" next to a weights-loaded engine would read as a promise this release does not make.
        "note": "Auto-start raises the engine service on window open with no weights resident. Load Model is what makes it ModelLoaded."
    })
}

pub fn app_settings_save(data_dir: &Path, body: &Value) -> Result<Value, String> {
    let path = app_settings_path(data_dir);
    let mut store = read_json(&path);
    let obj = body.as_object().ok_or("app settings: expected an object of switches")?;
    // Only the four switches are stored. A launch control sent here would be silently ignored by
    // the app and silently ignored by the engine, so it is refused instead.
    const SWITCHES: [&str; 4] = ["autoStart", "autoStopOnClose", "memories", "telemetry"];
    for key in obj.keys() {
        if !SWITCHES.contains(&key.as_str()) {
            return Err(format!(
                "app settings: {key} is not an app switch (the switches are {})",
                SWITCHES.join(", ")
            ));
        }
        if !obj[key].is_boolean() {
            return Err(format!("app settings: {key} must be true or false"));
        }
        store[key] = obj[key].clone();
    }
    write_json(data_dir, &path, &store)?;
    Ok(app_settings(data_dir))
}

/// Whether the window-open hook may raise the engine. A switch the person saved in
/// `data\app_settings.json` wins; with no saved switch the run config decides, and a config that names
/// nothing RAISES THE SERVICE BY DEFAULT (decision D7-1, 2026-11-24).
///
/// That default is safe only because of what it raises: with `lazyLoad` on, the raise brings the HTTP
/// facade up idle - no weight byte is paged until a request asks for one - so an application launch
/// costs a process and a port, not 23 GB of memory. The old comment here ("an application launch never
/// takes 23 GB of memory") described the lazy path as if it were the weights path; the sentence that
/// belongs to the weights path is `autoLoad`, which stays false. A person who saved autoStart false
/// stays off, and a config that names autoStart false stays off: this is a default, not an override.
pub fn auto_start_enabled(exe_dir: &Path, data_dir: &Path) -> bool {
    let saved = read_json(&app_settings_path(data_dir))["autoStart"].as_bool();
    match saved {
        Some(v) => v,
        None => run_config(exe_dir, data_dir)
            .map(|(_, cfg)| cfg["autoStart"].as_bool().unwrap_or(true))
            .unwrap_or(true),
    }
}

/// The three lifecycle states a person acts on, derived from what the engine reports rather than kept
/// beside it, so no door can disagree with another.
///
/// `Stopped` means there is no service to talk to. `WorkerIdle` means the service process is up or
/// being raised and NOTHING is resident in it: `/health` answers, the card draws its idle watts, the
/// throughput reads zero tokens a second. `ModelLoaded` means weights are resident. These three are
/// deliberately coarser than `engineStatus`, which keeps the transition words - Starting, Loading,
/// Unloading, Failed - because "the service is up and idle" and "nothing is running" are different
/// facts a person acts on, while "it is coming up" is detail beside them.
pub fn lifecycle(phase: &str, weights_loaded: bool) -> &'static str {
    if weights_loaded {
        return "ModelLoaded";
    }
    match phase {
        "Running" | "Starting" | "Loading" | "Unloading" => "WorkerIdle",
        _ => "Stopped",
    }
}

// ---------- Block 2: the one authoritative lifecycle state ----------
//
// Before Block 2 the health frame carried five independent state axes (engineStatus, lifecycle,
// weightsLoaded, weightsMode, model_id) and every screen derived its own word from a different
// subset, so the head could say "service up, no weights" while the Monitor said "Engine stopped".
// These six words are the single vocabulary: every surface reads `state.value` from the health
// frame and paints it verbatim. The derivation is a pure function of four measured facts, so no
// door can compute a different answer.

/// No service is raised: the engine process is down and nothing is resident.
pub const LIFECYCLE_STOPPED: &str = "Stopped";
/// The service is raised and answering, but no weights are resident: the first request pages them.
pub const LIFECYCLE_STANDBY: &str = "Standby";
/// A raise, a weight load or an unload is in flight right now.
pub const LIFECYCLE_LOADING: &str = "Loading";
/// Weights are resident and the engine is idle, ready for the next request.
pub const LIFECYCLE_READY: &str = "Ready";
/// A generation is crossing the bus this very moment.
pub const LIFECYCLE_GENERATING: &str = "Generating";
/// The last raise or load failed; the note on the status carries the reason.
pub const LIFECYCLE_ERROR: &str = "Error";
/// No llama-server binary is on this disk at all: a fresh install, not a crash. The word says which
/// repair the person has in front of them, so a clean PC never reads as a broken one.
pub const LIFECYCLE_MISSING: &str = "Missing";

/// The seven lifecycle words, in the order a screen may list them.
pub const LIFECYCLE_ORDER: [&str; 7] = [
    LIFECYCLE_STOPPED,
    LIFECYCLE_STANDBY,
    LIFECYCLE_LOADING,
    LIFECYCLE_READY,
    LIFECYCLE_GENERATING,
    LIFECYCLE_ERROR,
    LIFECYCLE_MISSING,
];

/// Derive the one authoritative lifecycle word from the four measured facts:
/// `phase` (the status machine's own word), `weights_loaded`, `generating` (frames crossed the
/// bus inside the hot window) and `loading` (a load action holds the in-flight guard). Error wins
/// over everything; a transition in flight wins over the rest; among the settled states the bus
/// decides Generating versus Ready versus Standby.
pub fn unified_lifecycle(phase: &str, weights_loaded: bool, generating: bool, loading: bool) -> &'static str {
    if phase == "Missing" {
        return LIFECYCLE_MISSING;
    }
    if phase == "Failed" {
        return LIFECYCLE_ERROR;
    }
    if loading || matches!(phase, "Starting" | "Loading" | "Unloading") {
        return LIFECYCLE_LOADING;
    }
    match phase {
        "Running" => {
            if generating {
                LIFECYCLE_GENERATING
            } else if weights_loaded {
                LIFECYCLE_READY
            } else {
                LIFECYCLE_STANDBY
            }
        }
        _ => LIFECYCLE_STOPPED,
    }
}

#[cfg(test)]
mod pass3_tests {
    use super::*;
    use slot_cache::SlotOwner;

    static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn owner(session: &str, frame0: &str) -> SlotOwner {
        SlotOwner::new(session, frame0).expect("valid test owner")
    }

    #[tokio::test]
    async fn unchanged_frame0_takes_the_fast_path() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        assert_eq!(
            plan_slot_handover(Some(owner("A", "f0-same")), Some("A"), "f0-same"),
            SlotHandover::FastPath
        );
        slot_cache::reset_slot_state_for_tests();
    }

    #[tokio::test]
    async fn changed_frame0_saves_old_tuple_and_targets_new_tuple() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        match plan_slot_handover(Some(owner("A", "f0-old")), Some("A"), "f0-new") {
            SlotHandover::SaveAndSet { previous, next } => {
                assert_eq!(previous, owner("A", "f0-old"));
                assert_eq!(next, owner("A", "f0-new"));
            }
            other => panic!("changed Frame 0 took the wrong path: {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_to_b_saves_a_under_a_and_targets_b_under_b() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        match plan_slot_handover(Some(owner("A", "f0-a")), Some("B"), "f0-b") {
            SlotHandover::SaveAndSet { previous, next } => {
                assert_eq!(previous, owner("A", "f0-a"));
                assert_eq!(next, owner("B", "f0-b"));
                assert_ne!(previous.frame0, next.frame0);
            }
            other => panic!("A-to-B took the wrong path: {other:?}"),
        }
    }

    #[tokio::test]
    async fn stateless_clears_owner_and_prevents_a_later_fast_path() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        slot_cache::set_slot_owner("A", "f0-a");
        assert!(matches!(
            plan_slot_handover(slot_cache::slot_owner(), None, "f0-other"),
            SlotHandover::SaveAndClear { previous } if previous == owner("A", "f0-a")
        ));
        let generation = load_generation();
        let claim_seq = slot_cache::slot_claim_seq();
        finish_restore_handover(
            None,
            Err(String::from("stateless save A failed")),
            generation,
            claim_seq,
        );
        assert!(slot_cache::slot_owner().is_none());
        assert!(matches!(
            plan_slot_handover(slot_cache::slot_owner(), Some("A"), "f0-a"),
            SlotHandover::Set { .. }
        ));
        slot_cache::reset_slot_state_for_tests();
    }

    #[tokio::test]
    async fn launched_effective_config_controls_keys_and_bounds_names() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        let dir = std::env::temp_dir().join(format!("unstrata-pass3-config-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("test folder");
        let model = dir.join("model.gguf");
        std::fs::write(&model, b"weights").expect("model fixture");
        let args = vec![
            "-m".to_string(), model.display().to_string(),
            "-c".to_string(), "4096".to_string(),
            "-ctk".to_string(), "q8_0".to_string(),
            "-ctv".to_string(), "q8_0".to_string(),
            "--flash-attn".to_string(), "on".to_string(),
            "--api-key-file".to_string(), "test-only".to_string(),
        ];
        let first = capture_launched_snapshot_config(
            &model, &args, 1024, Some("f16"), Some("f16"), Some("q8_0"), Some("on"),
        ).expect("effective launch config");
        assert_eq!(first.context, 4096);
        assert_eq!(first.cache_type_k, "q8_0");
        assert_eq!(first.cache_type_v, "q8_0");
        let first_key = first.snapshot_key("f0", "A");
        let mut larger_args = args.clone();
        let at = larger_args.iter().position(|arg| arg == "4096").expect("context arg");
        larger_args[at] = "8192".to_string();
        let second = capture_launched_snapshot_config(
            &model, &larger_args, 1024, Some("f16"), Some("f16"), Some("q8_0"), Some("on"),
        ).expect("second effective launch config");
        assert_ne!(first_key, second.snapshot_key("f0", "A"));

        slot_cache::set_launched_snapshot_config(first.clone());
        let before = slot_snapshot_name_for(Path::new(""), &dir, "f0", "A").expect("launched key");
        std::fs::write(
            dir.join("run_settings.json"),
            r#"{"loadProfile":"background","args":["--max-context","1"]}"#,
        ).expect("unapplied raw edit");
        let after = slot_snapshot_name_for(Path::new(""), &dir, "f0", "A").expect("still launched key");
        assert_eq!(before, after, "raw mid-run edits drifted the active key");
        let long_key = slot_cache::snapshot_key(
            &"m".repeat(100), 1, &"k".repeat(100), &"v".repeat(100), &"f".repeat(100), &"s".repeat(200),
        );
        assert!(slot_cache::is_flat_basename(&long_key));
        assert!(long_key.len() < 160, "snapshot basename grew too long: {}", long_key.len());
        slot_cache::reset_slot_state_for_tests();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn failed_save_does_not_install_a_false_owner() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        slot_cache::set_slot_owner("A", "f0-a");
        let generation = load_generation();
        let claim_seq = slot_cache::slot_claim_seq();
        finish_restore_handover(
            Some(&owner("B", "f0-b")),
            Err(String::from("save A failed; restore B also failed")),
            generation,
            claim_seq,
        );
        assert!(slot_cache::slot_owner().is_none());
        slot_cache::reset_slot_state_for_tests();
    }

    #[tokio::test]
    async fn policy_skip_restore_records_the_fresh_kv_owner_without_churn() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        slot_cache::set_slot_owner("A", "f0-a");
        let generation = load_generation();
        let claim_seq = slot_cache::slot_claim_seq();
        let b = owner("B", "f0-b");
        finish_restore_handover(
            Some(&b),
            Ok(slot_cache::RestoreOutcome::Skipped),
            generation,
            claim_seq,
        );
        assert_eq!(slot_cache::slot_owner(), Some(b.clone()));
        // Turns two and three take the same-session fast path instead of repeating the skip.
        for _ in 0..2 {
            assert_eq!(
                plan_slot_handover(slot_cache::slot_owner(), Some("B"), "f0-b"),
                SlotHandover::FastPath
            );
        }
        slot_cache::reset_slot_state_for_tests();
    }

    #[tokio::test]
    async fn cache_miss_then_fast_path_then_c_handover_saves_b_frame0() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        let b = owner("B", "f0-b");
        let generation = load_generation();
        let claim_seq = slot_cache::slot_claim_seq();
        // Turn 1 of B: a normal cache miss is a safe claim, not a transport failure.
        finish_restore_handover(Some(&b), Ok(slot_cache::RestoreOutcome::CacheMiss), generation, claim_seq);
        assert_eq!(slot_cache::slot_owner(), Some(b.clone()));
        // Turn 2 of B: the exact session/Frame 0 tuple takes the fast path.
        assert_eq!(
            plan_slot_handover(slot_cache::slot_owner(), Some("B"), "f0-b"),
            SlotHandover::FastPath
        );
        // C handover: the previous tuple is B with B's Frame 0, not A or C's incoming value.
        match plan_slot_handover(slot_cache::slot_owner(), Some("C"), "f0-c") {
            SlotHandover::SaveAndSet { previous, next } => {
                assert_eq!(previous, b);
                assert_eq!(next, owner("C", "f0-c"));
            }
            other => panic!("C handover took the wrong path: {other:?}"),
        }
        slot_cache::reset_slot_state_for_tests();
    }

    #[tokio::test]
    async fn restore_transport_error_leaves_no_owner() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        slot_cache::set_slot_owner("A", "f0-a");
        let generation = load_generation();
        let claim_seq = slot_cache::slot_claim_seq();
        finish_restore_handover(
            Some(&owner("B", "f0-b")),
            Err(String::from("transport error")),
            generation,
            claim_seq,
        );
        assert!(slot_cache::slot_owner().is_none());
        slot_cache::reset_slot_state_for_tests();
    }

    #[test]
    fn dropping_a_dead_running_value_invalidates_load_state() {
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        slot_cache::set_slot_owner("A", "f0-a");
        slot_cache::set_launched_snapshot_config(slot_cache::LaunchedSnapshotConfig {
            model_sha: String::from("model"),
            context: 1024,
            cache_type_k: String::from("f16"),
            cache_type_v: String::from("f16"),
            flash_attn: String::from("on"),
            binary_sha256: String::new(),
            model_arch: String::new(),
            model_fingerprint: String::new(),
        });
        let before = load_generation();
        let running = running_for_test(Path::new(""));
        assert_eq!(running.load_epoch, before);
        drop(running);
        assert!(load_generation() > before);
        assert!(slot_cache::slot_owner().is_none());
        assert!(slot_cache::launched_snapshot_config().is_none());
        slot_cache::reset_slot_state_for_tests();
    }

    #[tokio::test]
    async fn stop_restart_epoch_rejects_stale_restore_and_clears_owner() {
        let _guard = TEST_LOCK.lock().await;
        let _port_slot = PortSlotGuard::acquire();
        slot_cache::reset_slot_state_for_tests();
        slot_cache::set_slot_owner("A", "f0-a");
        {
            let generation = load_generation();
            let claim_seq = slot_cache::slot_claim_seq();
            slot_cache::set_slot_owner("B", "f0-b");
            assert!(install_restored_owner("A", "f0-a", generation, claim_seq).is_ok());
            assert_eq!(slot_cache::slot_owner_session().as_deref(), Some("B"));
        }
        slot_cache::reset_slot_state_for_tests();
        slot_cache::set_slot_owner("A", "f0-a");
        let generation = load_generation();
        let claim_seq = slot_cache::slot_claim_seq();
        next_load_generation();
        slot_cache::clear_slot_owner_session();
        slot_cache::clear_launched_snapshot_config();
        assert!(!install_claimed_owner(&owner("A", "f0-a"), generation, claim_seq));
        assert!(install_restored_owner("A", "f0-a", generation, claim_seq).is_err());
        assert!(slot_cache::slot_owner().is_none(), "stale restore installed an owner");

        let new_generation = load_generation();
        let new_seq = slot_cache::slot_claim_seq();
        assert!(install_claimed_owner(&owner("B", "f0-b"), new_generation, new_seq));
        assert_eq!(slot_cache::slot_owner_session().as_deref(), Some("B"));
        slot_cache::reset_slot_state_for_tests();
    }
}

#[cfg(test)]
mod pass4_fingerprint_tests {
    use super::*;

    #[test]
    fn deterministic_fingerprint_ignores_ephemeral_and_live_values_but_detects_real_changes() {
        let dir = std::env::temp_dir().join(format!("unstrata-pass4-fingerprint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("fingerprint folder");
        let engine = dir.join("llama-server.exe");
        let model = dir.join("model.gguf");
        std::fs::write(&engine, b"engine-one").expect("engine fixture");
        std::fs::write(&model, b"weights").expect("model fixture");
        packs::invalidate_binary_identity_cache();
        let first_cfg = serde_json::json!({
            "ctx_size": 4096,
            "freeRamMb": 100,
            "freeRamGiB": 1.5,
            "vramCurrentMiB": 100,
            "args": ["--port", "27000", "--api-key-file", "one", "--token", "dummy-one", "--auth=dummy-one", "--max-context", "4096"]
        });
        let second_cfg = serde_json::json!({
            "ctx_size": 4096,
            "freeRamMb": 999999,
            "freeRamGiB": 99.5,
            "vramCurrentMiB": 999999,
            "args": ["--port", "27999", "--api-key-file", "two", "--token", "dummy-two", "--auth=dummy-two", "--max-context", "4096"]
        });
        let first = deterministic_launch_fingerprint(&dir, &model, &engine, &first_cfg).expect("first fingerprint");
        let second = deterministic_launch_fingerprint(&dir, &model, &engine, &second_cfg).expect("second fingerprint");
        assert_eq!(first, second, "port, credentials, live memory and key path must not cause a reload");
        let env_a = launch_signature(&[], &[("API_KEY".to_string(), "dummy-one".to_string()), ("CTX".to_string(), "4096".to_string())]);
        let env_b = launch_signature(&[], &[("API_KEY".to_string(), "dummy-two".to_string()), ("CTX".to_string(), "4096".to_string())]);
        assert_eq!(env_a, env_b, "credential environment values never enter a signature");
        let clean = fingerprint_json(&serde_json::json!({"freeRamGiB": 1, "vramCurrentMiB": 2, "ctx_size": 4096}));
        assert!(clean.get("freeRamGiB").is_none() && clean.get("vramCurrentMiB").is_none());
        assert_eq!(clean["ctx_size"], 4096);
        assert!(launch_reuse_matches(&first, &second, true));
        assert!(!launch_reuse_matches(&first, &second, false));

        let mut changed_cfg = second_cfg.clone();
        changed_cfg["ctx_size"] = serde_json::json!(8192);
        let changed_config = deterministic_launch_fingerprint(&dir, &model, &engine, &changed_cfg).expect("config fingerprint");
        assert_ne!(first, changed_config, "effective config changes must reload");
        let sampling_a = fingerprint_json(&serde_json::json!({"sampling": {"max_tokens": 10}}));
        let sampling_b = fingerprint_json(&serde_json::json!({"sampling": {"max_tokens": 20}}));
        assert_ne!(sampling_a, sampling_b, "max_tokens is launch input, not a credential");

        std::fs::write(&engine, b"a longer replacement engine").expect("binary replacement");
        let changed_binary = deterministic_launch_fingerprint(&dir, &model, &engine, &second_cfg).expect("binary fingerprint");
        assert_ne!(second, changed_binary, "binary identity changes must reload");

        let mmproj = dir.join("mmproj-BF16.gguf");
        std::fs::write(&mmproj, b"projector").expect("mmproj fixture");
        let with_mmproj = deterministic_launch_fingerprint(&dir, &model, &engine, &second_cfg).expect("mmproj fingerprint");
        assert_ne!(changed_binary, with_mmproj, "mmproj changes must reload");
        std::fs::remove_file(&mmproj).expect("remove mmproj");
        packs::invalidate_binary_identity_cache();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_keeps_every_real_launch_control() {
        let base = serde_json::json!({
            "ctx_size": 4096,
            "cache_type_k": "q4_0",
            "cache_type_v": "q8_0",
            "flash_attn": "on",
            "threads": 8,
            "threads_batch": 4,
            "ngl": 12,
            "n_gpu_layers": 12,
            "load_mode": "mlock",
            "kv_resident": 1024,
            "moe_cache_mib": 512,
            "moe_cache_cpu_share": 0.5,
            "n_cpu_moe": 4,
            "reasoning_budget_tokens": 128,
            "reasoning_effort": "high",
            "spec_mode": "mtp",
            "custom_args": ["--greedy", "true"],
            "mmproj": "projector.gguf",
            "max_tokens": 123,
            "sampling": {"max_tokens": 123},
            "args": ["--mmproj", "projector.gguf", "--max-tokens", "123"]
        });
        let baseline = fingerprint_json(&base);
        let changes = [
            ("ctx_size", serde_json::json!(8192)),
            ("cache_type_k", serde_json::json!("q8_0")),
            ("cache_type_v", serde_json::json!("q4_0")),
            ("flash_attn", serde_json::json!("off")),
            ("threads", serde_json::json!(7)),
            ("threads_batch", serde_json::json!(3)),
            ("ngl", serde_json::json!(11)),
            ("n_gpu_layers", serde_json::json!(11)),
            ("load_mode", serde_json::json!("none")),
            ("kv_resident", serde_json::json!(2048)),
            ("moe_cache_mib", serde_json::json!(1024)),
            ("moe_cache_cpu_share", serde_json::json!(0.75)),
            ("n_cpu_moe", serde_json::json!(5)),
            ("reasoning_budget_tokens", serde_json::json!(256)),
            ("reasoning_effort", serde_json::json!("low")),
            ("spec_mode", serde_json::json!("off")),
            ("custom_args", serde_json::json!(["--greedy", "false"])),
            ("mmproj", serde_json::json!("other.gguf")),
            ("max_tokens", serde_json::json!(124)),
            ("sampling", serde_json::json!({"max_tokens": 124})),
            ("args", serde_json::json!(["--mmproj", "other.gguf", "--max-tokens", "123"]))
        ];
        for (key, value) in changes {
            let mut changed = base.clone();
            changed[key] = value;
            assert_ne!(baseline, fingerprint_json(&changed), "launch control {key} must affect the fingerprint");
        }
        let credentials = fingerprint_json(&serde_json::json!({
            "requireBearer": "dummy",
            "args": ["--token", "dummy"],
            "customArgs": ["--auth", "dummy"]
        }));
        assert!(credentials.get("requireBearer").is_none());
        assert!(credentials["args"].as_array().is_some_and(|args| args.is_empty()));
        assert!(credentials["customArgs"].as_array().is_some_and(|args| args.is_empty()));
    }

    #[test]
    fn pass5a_new_launch_controls_are_stable_and_sensitive() {
        let args = vec![
            String::from("--fit"), String::from("off"),
            String::from("--ctx-checkpoints"), String::from("2"),
            String::from("-cms"), String::from("768"),
            String::from("--no-cache-idle-slots"),
            String::from("-lm"), String::from("mlock"),
            String::from("--no-mmproj-offload"),
        ];
        let first = launch_signature(&args, &[]);
        let second = launch_signature(&args.clone(), &[]);
        assert_eq!(first, second, "the same planned controls have a stable fingerprint");
        let mut changed = args.clone();
        let at = changed.iter().position(|arg| arg == "mlock").expect("load mode value");
        changed[at] = String::from("mmap");
        assert_ne!(first, launch_signature(&changed, &[]), "a newly emitted load control changes the fingerprint");
        let controls = fingerprint_json(&serde_json::json!({
            "supports_fit": true,
            "supports_ctx_checkpoints": true,
            "checkpoint_min_step_flag": "-cms",
            "supports_no_cache_idle_slots": true,
            "supports_cache_disk": true,
            "supports_load_mode": true,
            "supports_reasoning_format": true,
            "build_number": 13494
        }));
        let mut changed_controls = controls.clone();
        changed_controls["supports_fit"] = serde_json::json!(false);
        assert_ne!(controls, changed_controls, "capability-gated argv inputs are fingerprinted");
    }

    #[test]
    fn pass5a_reasoning_cli_cannot_be_overridden_by_custom_args() {
        let mut args = vec![String::from("--reasoning-format"), String::from("deepseek")];
        let original = args.clone();
        let mut notes = Vec::new();
        let custom = vec![serde_json::json!("--reasoning-format"), serde_json::json!("none")];
        append_custom_args(&mut args, &mut notes, "--reasoning-format FORMAT", &custom);
        assert_eq!(args, original, "the host CLI reasoning format remains authoritative");
        assert!(notes.iter().any(|note| note.contains("planner already decided --reasoning-format")));
    }

    #[test]
    fn pass5a_equals_forms_cannot_override_managed_controls() {
        let mut args = vec![String::from("--fit=off"), String::from("--reasoning-format"), String::from("deepseek")];
        let original = args.clone();
        let mut notes = Vec::new();
        let custom = vec![
            serde_json::json!("--fit=on"),
            serde_json::json!("--reasoning-format=none"),
            serde_json::json!("-fit=on"),
        ];
        append_custom_args(&mut args, &mut notes, "--fit [on|off]\n--reasoning-format FORMAT", &custom);
        assert_eq!(args, original, "equals forms cannot duplicate or override managed controls");
        assert!(notes.iter().any(|note| note.contains("--fit=on") && note.contains("--fit")));
        assert!(notes.iter().any(|note| note.contains("--reasoning-format=none") && note.contains("--reasoning-format")));

        let mut short_args = vec![String::from("--fit"), String::from("off")];
        let short_original = short_args.clone();
        append_custom_long(&mut short_args, &mut notes, "--fit [on|off]", "-fit=on", None);
        assert_eq!(short_args, short_original, "short equals form is deduped too");
    }

    #[tokio::test]
    async fn async_launch_wrapper_runs_on_blocking_thread_without_spawning_a_binary() {
        let _port_slot = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-pass4-async-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("async folder");
        let result = start_with_model_async(dir.clone(), dir.clone(), None).await;
        assert!(result.is_err(), "a missing engine must return its normal error, not spawn anything");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod pass7b_tests {
    use super::*;

    #[test]
    fn cache_disk_is_forbidden_in_custom_args_and_equals_forms() {
        for flag in ["--cache-disk", "--cache-disk=/tmp/private", "--cache_disk", "--cache-disk /tmp/private"] {
            assert!(custom_flag_forbidden(flag), "{flag}");
            assert!(!custom_flag_ok(flag), "{flag}");
        }
        let custom = vec![
            serde_json::json!("--cache-disk"),
            serde_json::json!("/tmp/private"),
            serde_json::json!("--cache-disk=/tmp/other"),
            serde_json::json!("--pooling"),
            serde_json::json!("mean"),
        ];
        let mut args = Vec::new();
        let mut notes = Vec::new();
        append_custom_args(&mut args, &mut notes, "--cache-disk\n--pooling MODE\n", &custom);
        assert!(!args.iter().any(|arg| arg.contains("cache-disk") || arg.contains("cache_disk")));
        assert!(!args.iter().any(|arg| arg == "/tmp/private" || arg == "/tmp/other"));
        assert!(args.windows(2).any(|pair| pair[0] == "--pooling" && pair[1] == "mean"));
    }

    #[test]
    fn proxy_slot0_admission_is_bidirectional_and_raw_clears_gui_owner() {
        let _port_slot = PortSlotGuard::acquire();
        let coordinator = std::sync::Arc::new(ProxySlot0Coordinator::new());
        let shared = coordinator.try_acquire_shared().expect("free GUI admission");
        assert!(coordinator.try_acquire_raw().is_none(), "raw cannot enter a shared GUI stream");
        drop(shared);

        slot_cache::set_slot_owner("gui-session", "frame-zero");
        let raw = coordinator.try_acquire_raw().expect("free raw admission");
        assert!(slot_cache::slot_owner().is_none(), "raw invalidates the old GUI owner");
        assert!(coordinator.try_acquire_shared().is_none(), "GUI cannot enter a raw stream");
        let recovering = raw.into_recovery();
        assert!(coordinator.try_acquire_shared().is_none(), "GUI cannot enter recovery");
        drop(recovering);
        let shared = coordinator.try_acquire_shared().expect("admission after recovery");
        drop(shared);
    }
}
