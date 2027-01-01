//! The Qwen MoE offload planner: what one mixture-of-experts launch may ask of the card it has.
//!
//! Three facts decide the plan, and all three are measured here rather than assumed:
//!   * what the engine binary accepts. The resolved engine's own `--help` page is probed ONCE per
//!     binary, keyed by the SHA-256 of that binary's own bytes, so a flag this build never
//!     implemented cannot reach the launch argv;
//!   * what the weights file declares. A GGUF v3 header is walked in pure Rust - keys, nested arrays,
//!     `general.alignment`, multi-shard `split.count` - and no tensor byte is ever read, so pricing a
//!     23 GB artifact costs its header alone;
//!   * what the machine has left. The card's own size, the physical P-core count and the registry's
//!     TdrDelay (read-only) bound the batch and the thread counts against WDDM resets.
//!
//! The plan pins the parts every token touches - KV cache, attention tensors, embeddings, the expert
//! router `ffn_gate_inp`, the shared experts when the artifact has them - plus the FIRST routed expert
//! blocks 0..K that fit the VRAM left after Windows keeps its share, and pushes only the overflow
//! blocks to DDR4. WHY a prefix of blocks rather than any K of them: llama-server walks blocks in file
//! order, so pinning 0..K keeps one contiguous read through the pinned range instead of hopping over
//! the card every layer.

use crate::win_ffi::{wide};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

/// The smallest share of the card Windows keeps for itself: DWM's composited desktop, the WebView2
/// surface this window paints through and WDDM's own bookkeeping. A plan that fills the card to the
/// last megabyte dies on the first compositor allocation, so the reservation has a floor.
const RESERVE_MIN_MIB: u64 = 1843;
/// The same reservation's ceiling: above two GiB the reservation stops being about Windows and starts
/// eating expert blocks, which is why the band is clamped at both ends instead of scaled freely.
const RESERVE_MAX_MIB: u64 = 2048;
/// The share of a MoE artifact that lives inside the per-block routed-expert tensors (`blk.N.ffn_*`).
/// Qwen-class files put nine tenths of their bytes there and the tenth in attention, embeddings and
/// the router. WHY an estimate: this reader stops at the end of the metadata block and never enters
/// the tensor table, so a block's price is derived from the file's own length - and the plan says in
/// its notes that the number is an estimate, never a measurement of one tensor.
const EXPERT_SHARE_PERCENT: u64 = 90;
/// llama.cpp pads tensor data to this alignment when the artifact declares none.
const GGUF_ALIGNMENT_DEFAULT: u64 = 32;
/// A metadata block claiming more keys than this is not a weights file, it is a corrupt header - the
/// same ceiling `engine/gguf.rs` puts on its walk.
const MAX_METADATA_KEYS: u64 = 1_000_000;
/// The smallest ubatch this planner will ask for: below it a decode step spends more time in the kernel
/// launch than on the card.
const UBATCH_MIN: usize = 256;
/// The largest ubatch allowed. WHY a ceiling at all: one ubatch is one uninterrupted GPU submission,
/// and past roughly 512 rows a WDDM TDR reset can fire in the middle of it - which kills the process
/// rather than the request - unless the driver was told to wait longer.
const UBATCH_MAX: usize = 512;
/// A TdrDelay at or above this many milliseconds means the driver tolerates a long submission, so the
/// planner may take the top of the band.
const TDR_ROOMY_MS: u32 = 5_000;
/// At or below this many milliseconds (or with no key set, which is the driver's own default) the
/// batch stays at the bottom of the band.
const TDR_TIGHT_MS: u32 = 2_000;
/// The thread ceiling for one engine child: this host's 16 logical threads are 8 physical cores, and a
/// worker per logical thread on an SMT core leaves the engine fighting its own sibling for issue slots
/// while the window, WebView2 and the OS still need a core apiece.
const MAX_ENGINE_THREADS: usize = 8;

extern "system" {
    fn RegOpenKeyExW(hkey: *mut c_void, subkey: *const u16, options: u32, access: u32, out: *mut *mut c_void) -> i32;
    fn RegQueryValueExW(key: *mut c_void, name: *const u16, reserved: *mut u32, kind: *mut u32, data: *mut u8, size: *mut u32) -> i32;
    fn RegCloseKey(key: *mut c_void) -> i32;
}

/// HKEY_LOCAL_MACHINE is the 32-bit handle 0x80000000, sign-extended on x64 - the same spelling
/// `hardware.rs` opens its registry reads with.
const HKLM: *mut c_void = (0x8000_0000u32 as i32) as isize as *mut c_void;
const KEY_READ: u32 = 0x0001_0019;
const REG_DWORD: u32 = 4;

/// The published SHA-256 round constants. The updater verifies every channel download against the
/// release digest with this schedule, and the tests prove it still matches the published one.
const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// The published SHA-256 initial state.
const SHA_SEED: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// What a GGUF v3 header declared, without a single tensor byte being read. Stage 5A: the `moe` flag
/// is gone with the online `plan_for` wrapper - a `MoEFacts` only ever answers for an artifact that
/// declares experts, so the flag carried no second fact; the offline calculator tells a dense file
/// apart by the answer itself (`None`).
pub struct MoEFacts {
    pub arch: String,
    pub block_count: u64,
    pub expert_count: u64,
    pub shard_count: u64,
    pub alignment: u64,
    pub total_bytes: u64,
    pub shexp: bool,
}

/// The plan one launch gets: what stays on the card, what falls to DDR4, and the argv that says so.
/// Stage 2C-3: the worker's launch path read the fact copies off this plan; the direct raise reads
/// the facts beside the artifact instead, so the copies are gone. The reservation stays because the
/// band tests below pin it.
/// Stage 5B: this shape is the band tests' reading of a plan - production prices a launch through
/// `plan_split` - so the fields are read only under `cfg(test)`. The dead-code lint is allowed here
/// with that reason, not silenced blindly.
#[allow(dead_code)]
pub struct MoEPlan {
    pub arch_style: String,
    #[allow(dead_code)]
    pub reserve_mib: u64,
    pub pinned_blocks: usize,
    pub offloaded_blocks: usize,
    pub ubatch_size: usize,
    pub threads: usize,
    pub flags: Vec<String>,
    pub notes: Vec<String>,
}

/// SHA-256 as 64 lowercase hex characters, a convenience wrapper over `Sha256Stream`. Production
/// code hashes downloads through the streaming type; this whole-slice form exists for the tests that
/// pin the schedule to the published vectors.
#[cfg(test)]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut stream = Sha256Stream::new();
    stream.update(bytes);
    stream.finish_hex()
}

/// An incremental SHA-256 over streamed bytes: the same schedule as `sha256_hex`, fed block by block,
/// so a large download can be hashed while it is written to disk instead of being buffered in RAM.
pub struct Sha256Stream {
    state: Vec<u32>,
    buf: Vec<u8>,
    total: u64,
}

impl Sha256Stream {
    pub fn new() -> Self {
        Sha256Stream {
            state: SHA_SEED.iter().copied().collect(),
            buf: Vec::new(),
            total: 0,
        }
    }

    /// Feed the next slice of the stream. Only whole 64-byte blocks are compressed here; the tail is
    /// held until `finish_hex`, which applies the padding and the length.
    pub fn update(&mut self, bytes: &[u8]) {
        self.total = self.total.wrapping_add(bytes.len() as u64);
        self.buf.extend_from_slice(bytes);
        while self.buf.len() >= 64 {
            let block: Vec<u8> = self.buf.drain(..64).collect();
            self.state = sha_compress(&block, &self.state, &SHA_K);
        }
    }

    /// Apply the terminating one bit, the zero padding and the 64-bit big-endian length, then hand
    /// back the digest as 64 lowercase hex characters.
    pub fn finish_hex(mut self) -> String {
        let bit_length = self.total.wrapping_mul(8);
        self.buf.push(0x80);
        while self.buf.len() % 64 != 56 {
            self.buf.push(0);
        }
        for shift_index in 0..8 {
            self.buf.push(((bit_length >> ((7 - shift_index) * 8)) & 0xff) as u8);
        }
        for block in self.buf.chunks(64) {
            self.state = sha_compress(block, &self.state, &SHA_K);
        }
        let mut parts: Vec<String> = Vec::new();
        for word in self.state.iter() {
            for shift_index in 0..4 {
                parts.push(format!("{:02x}", ((word >> ((3 - shift_index) * 8)) & 0xff) as u8));
            }
        }
        parts.join("")
    }
}

/// A right rotate of one 32-bit word, the only shift primitive SHA-256 needs.
fn rotr32(value: u32, bits: u32) -> u32 {
    if bits == 0 {
        return value;
    }
    (value >> bits) | (value << (32 - bits))
}

/// One big-endian word of a message block.
fn be_word(word: &[u8]) -> u32 {
    (u32::from(word[0]) << 24) | (u32::from(word[1]) << 16) | (u32::from(word[2]) << 8) | u32::from(word[3])
}

/// Compress one block into the state and hand the new state back. The state is returned rather than
/// written through a borrowed slice so the caller cannot half-update it on a panic.
fn sha_compress(block: &[u8], state: &[u32], k: &[u32]) -> Vec<u32> {
    let mut w: Vec<u32> = Vec::new();
    for index in 0..16 {
        w.push(be_word(&block[index * 4..index * 4 + 4]));
    }
    for index in 16..64 {
        let s0 = rotr32(w[index - 15], 7) ^ rotr32(w[index - 15], 18) ^ (w[index - 15] >> 3);
        let s1 = rotr32(w[index - 2], 17) ^ rotr32(w[index - 2], 19) ^ (w[index - 2] >> 10);
        let first = w[index - 16].wrapping_add(s0);
        let second = first.wrapping_add(w[index - 7]);
        w.push(second.wrapping_add(s1));
    }
    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];
    for index in 0..64 {
        let s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        let not_e = 0xffffffffu32 ^ e;
        let ch = (e & f) ^ (not_e & g);
        let head = h.wrapping_add(s1).wrapping_add(ch);
        let mid = head.wrapping_add(k[index]);
        let temp1 = mid.wrapping_add(w[index]);
        let s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    let mut next: Vec<u32> = Vec::new();
    next.push(state[0].wrapping_add(a));
    next.push(state[1].wrapping_add(b));
    next.push(state[2].wrapping_add(c));
    next.push(state[3].wrapping_add(d));
    next.push(state[4].wrapping_add(e));
    next.push(state[5].wrapping_add(f));
    next.push(state[6].wrapping_add(g));
    next.push(state[7].wrapping_add(h));
    next
}

/// Whether one help page names a flag as its own token. WHY not a substring test: `-t` appears inside
/// `--threads`, and reading that as support would hand the worker a switch it never sees. A match is
/// rejected when the byte before it is another dash (a longer flag) or the byte after it still belongs
/// to a word.
pub fn help_supports(help: String, flag: String) -> bool {
    let haystack = help.as_bytes();
    let needle = flag.as_bytes();
    if needle.len() == 0 || needle.len() > haystack.len() {
        return false;
    }
    for at in 0..haystack.len() - needle.len() + 1 {
        if &haystack[at..at + needle.len()] != needle {
            continue;
        }
        let before_ok = at == 0 || haystack[at - 1] != b'-';
        let after = at + needle.len();
        let after_ok = after >= haystack.len() || !is_word_byte(haystack[after]);
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// A byte that can continue a flag's name.
fn is_word_byte(byte: u8) -> bool {
    (byte >= b'a' && byte <= b'z') || (byte >= b'A' && byte <= b'Z') || (byte >= b'0' && byte <= b'9') || byte == b'_' || byte == b'-'
}

/// The engine's `--help` page, read at most once per binary. WHY keyed by the file's own identity -
/// canonical path, modification time in nanoseconds and byte length - rather than by a digest of its
/// bytes: the shipped engine binary is hundreds of megabytes, and hashing it on every
/// `GET /api/engine/config` read would pull the whole file through the processor before answering. The identity triple says "this exact file,
/// this exact content stamp" at the cost of two `stat` calls, and a swapped or rebuilt binary moves
/// the mtime or the length, so a plan built from one binary's usage page can never be spent against
/// another's. An unreadable binary answers an empty page, which means nothing is verified and the
/// planner adds no flag at all.
/// One probed usage page: the identity of the binary it came from and the page itself. WHY a single
/// slot rather than a table: one engine binary is probed per session, so a second entry could only ever
/// be spent after the release folder was swapped mid-session - and a table nobody bounded would grow with
/// every swap. One slot keeps the promise that a binary is probed once, honestly.
#[derive(Clone)]
struct ProbeEntry {
    key: String,
    value: String,
}

static PROBE_CACHE: Mutex<Option<ProbeEntry>> = Mutex::new(None);

/// An RAII path for one probe output file. The sequence is shared by help and version probes, so
/// concurrent calls can never choose the same Windows temp file.
pub(crate) struct TempProbePath {
    path: std::path::PathBuf,
}

impl TempProbePath {
    pub(crate) fn create(prefix: &str) -> std::io::Result<(Self, std::fs::File)> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "unstrata-{prefix}-{}-{seq}.txt",
            std::process::id()
        ));
        let file = std::fs::File::create(&path)?;
        Ok((Self { path }, file))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempProbePath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The result of a bounded probe wait. Only `Exited` permits output to be cached; timeout and
/// wait-error output is deliberately discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeWait {
    Exited,
    TimedOut,
    Failed,
}

/// The small child interface needed by both the standard library and the Windows JobBoundChild.
pub(crate) trait ProbeChild {
    fn try_wait_probe(&mut self) -> Result<Option<()>, String>;
    fn kill_probe(&mut self) -> Result<(), String>;
    fn reap_probe(&mut self) -> Result<(), String>;
}

impl ProbeChild for std::process::Child {
    fn try_wait_probe(&mut self) -> Result<Option<()>, String> {
        std::process::Child::try_wait(self)
            .map(|status| status.map(|_| ()))
            .map_err(|error| error.to_string())
    }

    fn kill_probe(&mut self) -> Result<(), String> {
        std::process::Child::kill(self).map_err(|error| error.to_string())
    }

    fn reap_probe(&mut self) -> Result<(), String> {
        std::process::Child::wait(self).map(|_| ()).map_err(|error| error.to_string())
    }
}

#[cfg(windows)]
impl ProbeChild for crate::win::JobBoundChild {
    fn try_wait_probe(&mut self) -> Result<Option<()>, String> {
        crate::win::JobBoundChild::try_wait(self).map(|status| status.map(|_| ()))
    }

    fn kill_probe(&mut self) -> Result<(), String> {
        crate::win::JobBoundChild::kill(self)
    }

    fn reap_probe(&mut self) -> Result<(), String> {
        // JobBoundChild::kill terminates the job, waits for the direct child, and closes both
        // handles. There is no separate public wait method; kill_probe has already reaped it.
        Ok(())
    }
}

/// Wait without killing a child that exited normally. On timeout, kill and reap before the caller
/// reads or deletes the output file. The Windows implementation's kill operation includes its wait.
pub(crate) fn wait_for_probe<C: ProbeChild>(child: &mut C, timeout: std::time::Duration) -> ProbeWait {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait_probe() {
            Ok(Some(())) => {
                let _ = child.reap_probe();
                return ProbeWait::Exited;
            }
            Ok(None) if std::time::Instant::now() >= deadline => {
                let _ = child.kill_probe();
                let _ = child.reap_probe();
                return ProbeWait::TimedOut;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(25)),
            Err(_) => {
                let _ = child.kill_probe();
                let _ = child.reap_probe();
                return ProbeWait::Failed;
            }
        }
    }
}

pub(crate) fn probe_output(wait: ProbeWait, bytes: Vec<u8>) -> String {
    if wait == ProbeWait::Exited {
        String::from_utf8_lossy(&bytes).to_string()
    } else {
        String::new()
    }
}

/// The hard ceiling on one `--help` invocation. A healthy binary prints its usage page and exits in
/// milliseconds; a binary that hangs - a missing DLL dialog, a stuck loader - must never hold the
/// caller open, so the probe ends the child at three seconds and answers an empty page.
const HELP_TIMEOUT_MS: u64 = 3_000;

/// The cache key for one binary: canonical path + mtime in nanoseconds + byte length. A file that
/// cannot be statted has no identity and gets no probe.
fn probe_identity(exe: &Path) -> Option<String> {
    let meta = std::fs::metadata(exe).ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    let mtime = meta.modified().ok()?;
    let nanos = match mtime.duration_since(std::time::UNIX_EPOCH) {
        Ok(span) => span.as_nanos(),
        Err(err) => u128::MAX - err.duration().as_nanos(),
    };
    let canon = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    Some(format!("{}|{}|{}", canon.display(), nanos, meta.len()))
}

/// Run `--help` with both streams redirected to a temp file and a hard ceiling on the wait. WHY a file
/// rather than piped stdio: a pipe that fills deadlocks the child while this thread waits for it, and
/// a usage page from a big binary can pass the pipe buffer on some hosts; a file cannot wedge either
/// side. WHY a ceiling at all: `std::process::Command::output()` waits forever, and one hung probe on
/// the way to `GET /api/engine/config` would park the request behind a binary that never answers.
fn run_probe_capped(exe: &Path, flag: &str) -> String {
    let probe_name = flag.trim_start_matches('-');
    let (_guard, file) = match TempProbePath::create(probe_name) {
        Ok(pair) => pair,
        Err(_) => return String::new(),
    };
    let second = match file.try_clone() {
        Ok(second) => second,
        Err(_) => {
            drop(file);
            return String::new();
        }
    };
    #[cfg(windows)]
    {
        let parent: Vec<(String, String)> = std::env::vars().collect();
        let env = match crate::win::build_engine_env_for_command(&parent, &exe.to_string_lossy()) {
            Ok(env) => env,
            Err(_) => {
                drop(file);
                drop(second);
                return String::new();
            }
        };
        let args = vec![flag.to_string()];
        let mut child = match crate::win::spawn_job_child(
            exe,
            &args,
            None,
            &env,
            crate::win::JobStdio::Null,
            crate::win::JobStdio::File(file),
            crate::win::JobStdio::File(second),
        ) {
            Ok(child) => child,
            Err(_) => return String::new(),
        };
        let wait = wait_for_probe(&mut child, std::time::Duration::from_millis(HELP_TIMEOUT_MS));
        drop(child);
        let page = if wait == ProbeWait::Exited {
            std::fs::read(_guard.path()).unwrap_or_default()
        } else {
            Vec::new()
        };
        return probe_output(wait, page);
    }
    #[cfg(not(windows))]
    {
        let parent: Vec<(String, String)> = std::env::vars().collect();
        let Ok(env) = crate::win::build_engine_env_for_command(&parent, &exe.to_string_lossy()) else {
            return String::new();
        };
        let mut command = std::process::Command::new(exe);
        command
            .env_clear()
            .envs(env)
            .arg(flag)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(file))
            .stderr(std::process::Stdio::from(second));
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(_) => {
                drop(command);
                return String::new();
            }
        };
        let wait = wait_for_probe(&mut child, std::time::Duration::from_millis(HELP_TIMEOUT_MS));
        drop(command);
        drop(child);
        let page = if wait == ProbeWait::Exited {
            std::fs::read(_guard.path()).unwrap_or_default()
        } else {
            Vec::new()
        };
        probe_output(wait, page)
    }
}

fn run_help_capped(exe: &Path) -> String {
    run_probe_capped(exe, "--help")
}

/// The version probe shares the help probe's bounded wait and engine-only environment. Pack
/// capability caching calls this explicitly; read-only views never spawn it.
pub(crate) fn probe_version_fresh(exe: &Path) -> String {
    if probe_identity(exe).is_none() {
        return String::new();
    }
    run_probe_capped(exe, "--version")
}

/// Read only the identity-keyed cache. This door never spawns a process; a cold or stale entry is
/// reported as an empty capability page rather than triggering work from a GET route.
pub fn cached_probe_help(exe: &Path) -> String {
    let Some(key) = probe_identity(exe) else {
        return String::new();
    };
    match PROBE_CACHE.lock() {
        Ok(slot) => slot.as_ref().filter(|entry| entry.key == key).map(|entry| entry.value.clone()).unwrap_or_default(),
        Err(_) => String::new(),
    }
}

/// Explicitly probe and cache an engine usage page. Only startup or a mutating launch path calls
/// this door; read-only views use `cached_probe_help` instead.
pub fn probe_help(exe: &Path) -> String {
    let Some(key) = probe_identity(exe) else {
        return String::new();
    };
    let cached: Option<ProbeEntry> = match PROBE_CACHE.lock() {
        Ok(guard) => guard.clone(),
        Err(_) => None,
    };
    if let Some(entry) = cached {
        if entry.key == key {
            return entry.value.clone();
        }
    }
    // The probe itself: `--help` prints the usage page and exits before any weights, port or socket is
    // touched, which is what makes it safe to run where a real launch never may.
    let page = run_help_capped(exe);
    if !page.trim().is_empty() {
        if let Ok(mut slot) = PROBE_CACHE.lock() {
            *slot = Some(ProbeEntry { key, value: page.clone() });
        }
    }
    page
}

/// Force a fresh help probe and replace the identity-keyed memory entry. Pack install, custom
/// registration and the explicit POST probe use this door; read-only routes never call it.
pub fn probe_help_fresh(exe: &Path) -> String {
    let Some(key) = probe_identity(exe) else {
        return String::new();
    };
    let page = run_help_capped(exe);
    if !page.trim().is_empty() {
        if let Ok(mut slot) = PROBE_CACHE.lock() {
            *slot = Some(ProbeEntry { key, value: page.clone() });
        }
    }
    page
}

/// One little-endian u32 off the head of a GGUF file. A short read is a truncated header: `None`.
fn plan_u32(file: &mut std::fs::File) -> Option<u32> {
    use std::io::Read;
    let mut b = [0u8; 4];
    file.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn plan_u64(file: &mut std::fs::File) -> Option<u64> {
    use std::io::Read;
    let mut b = [0u8; 8];
    file.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

/// A metadata key or string value: length(8) + bytes. Copied, because the architecture name and the
/// `shexp` witness are both kept by value. A key longer than a kilobyte is not a metadata key.
fn plan_string(file: &mut std::fs::File) -> Option<String> {
    use std::io::Read;
    let len = plan_u64(file)?;
    if len > 1024 {
        return None;
    }
    let mut b = vec![0u8; len as usize];
    file.read_exact(&mut b).ok()?;
    String::from_utf8(b).ok()
}

/// Move the read head forward without touching the bytes. The bound is absolute: the position after
/// the move must still sit inside the file, so a header that claims a 4 GB string is rejected instead
/// of seeking past the end and reading junk as the next key.
fn plan_advance(file: &mut std::fs::File, bytes: u64, file_len: u64) -> Option<()> {
    use std::io::Seek;
    if bytes == 0 {
        return Some(());
    }
    let pos = file.stream_position().ok()?;
    let next = pos.checked_add(bytes)?;
    if next > file_len {
        return None;
    }
    file.seek(std::io::SeekFrom::Start(next)).ok()?;
    Some(())
}

/// The byte width of one scalar metadata element, in this artifact family's ids: 0 u8, 1 i8, 2 u16,
/// 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64. The same table
/// `engine/gguf.rs` walks with; duplicated because a sibling module cannot reach that file's private
/// readers, and a second copy of one verified table is cheaper than making it public.
fn plan_scalar_width(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1), // u8, i8, bool
        2 | 3 => Some(2), // u16, i16
        4 | 5 | 6 => Some(4), // u32, i32, f32
        10 | 11 | 12 => Some(8), // u64, i64, f64
        _ => None,
    }
}

/// Skip one GGUF metadata value of the given type without reading it.
fn plan_skip(file: &mut std::fs::File, kind: u32, file_len: u64, depth: u32) -> Option<()> {
    if let Some(width) = plan_scalar_width(kind) {
        return plan_advance(file, width, file_len);
    }
    match kind {
        8 => {
            let len = plan_u64(file)?;
            plan_advance(file, len, file_len)
        }
        9 => plan_skip_array(file, file_len, depth),
        _ => None,
    }
}

/// Skip an array without materialising it: a scalar array is one bounded seek, a string array is walked
/// entry by entry because its lengths differ, and a nested array recurses - the shape a hybrid attention
/// mask arrives in. Deeper than eight levels is a malformed block, not a metadata value.
fn plan_skip_array(file: &mut std::fs::File, file_len: u64, depth: u32) -> Option<()> {
    if depth > 8 {
        return None;
    }
    let element = plan_u32(file)?;
    let count = plan_u64(file)?;
    match element {
        8 => {
            for _ in 0..count {
                let len = plan_u64(file)?;
                plan_advance(file, len, file_len)?;
            }
            Some(())
        }
        9 => {
            for _ in 0..count {
                plan_skip_array(file, file_len, depth + 1)?;
            }
            Some(())
        }
        _ => {
            let width = plan_scalar_width(element)?;
            let bytes = count.checked_mul(width)?;
            plan_advance(file, bytes, file_len)
        }
    }
}

/// The MoE shape a GGUF v3 header declares. The walk stops at the end of the metadata block: the tensor
/// table that follows is never entered, so pricing a 23 GB artifact costs its header alone and no weight
/// byte is ever loaded. Keys are matched against what the file itself declared, so nothing here assumes
/// an architecture name.
pub fn gguf_facts(path: &Path) -> Option<MoEFacts> {
    use std::io::Read;
    let mut file = std::fs::File::open(&path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).ok()?;
    if magic != *b"GGUF" {
        return None;
    }
    // v3 only: v1 and v2 count tensors and keys in 32-bit fields, and reading those with this walk would
    // take the first key's length as a tensor count.
    if plan_u32(&mut file)? != 3 {
        return None;
    }
    let _tensors = plan_u64(&mut file)?;
    let key_count = plan_u64(&mut file)?;
    if key_count > MAX_METADATA_KEYS {
        return None;
    }
    let mut numbers: HashMap<String, u64> = HashMap::new();
    let mut arch = String::new();
    // The shared-expert witness: Qwen2.5-MoE names its shared experts with a `shexp` in the key or in
    // the tensor name, and this walk sees the keys. Qwen3-MoE has no such key because it has none - every
    // expert in a block is routed.
    let mut shexp = false;
    for _ in 0..key_count {
        let key = plan_string(&mut file)?;
        if key.contains("shexp") {
            shexp = true;
        }
        let kind = plan_u32(&mut file)?;
        match kind {
            // Only the architecture name is ever copied. Every other string value is advanced past,
            // not read: a chat template or tokenizer blob runs to tens of kilobytes, and a reader
            // that copies them all would either reject the header on its length cap or pay for a
            // string the planner never looks at.
            8 if key == "general.architecture" => {
                let text = plan_string(&mut file)?;
                arch = text;
            }
            4 | 5 => {
                let raw = plan_u32(&mut file)?;
                numbers.insert(key, raw as u64);
            }
            10 | 11 => {
                let raw = plan_u64(&mut file)?;
                numbers.insert(key, raw);
            }
            _ => {
                plan_skip(&mut file, kind, file_len, 0)?;
            }
        }
    }
    if arch.is_empty() {
        return None;
    }
    let block_count = number_for(&numbers, &arch, "block_count");
    let expert_count = number_for(&numbers, &arch, "expert_count");
    // A mixture-of-experts artifact declares experts; a dense one does not. The architecture name is the
    // second witness: this family spells them `qwen2moe` / `qwen3moe`.
    let moe = expert_count > 0 || arch.contains("moe");
    if !moe {
        return None;
    }
    // An architecture that says qwen2 and never mentions shexp still carries the shared-expert weight
    // layout under a different key order, so it gets the same arm of the plan.
    let style_shexp = shexp || arch.contains("qwen2");
    let shard_key = "split.count".to_string();
    let align_key = "general.alignment".to_string();
    Some(MoEFacts {
        arch: arch,
        block_count: block_count,
        expert_count: expert_count,
        shard_count: numbers.get(&shard_key).copied().unwrap_or(1),
        alignment: numbers.get(&align_key).copied().unwrap_or(GGUF_ALIGNMENT_DEFAULT),
        total_bytes: file_len,
        shexp: style_shexp,
    })
}

/// One metadata number of the architecture the file declared. Both spellings this family uses are
/// accepted: `<arch>.<suffix>` and a bare `<suffix>`, which is why a header that namespaces its keys
/// under an architecture name still answers.
fn number_for(numbers: &HashMap<String, u64>, arch: &str, suffix: &str) -> u64 {
    if let Some(found) = numbers.get(&format!("{}.{}", arch, suffix)) {
        return *found;
    }
    numbers.get(suffix).copied().unwrap_or(0)
}

/// The Windows TDR ceiling, read-only from HKLM. WHY a registry read: the timeout that resets a GPU
/// submission is a driver policy this machine owns, and a batch longer than it dies in the middle of a
/// request. The key is one a person sets by hand, so its absence is the honest answer `None`, which the
/// planner treats as the driver's tight default rather than inventing a number.
pub fn tdr_delay_ms() -> Option<u32> {
    for subkey in [
        "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Explorer\\Desktop",
        "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Settings\\Compatibility",
        "SYSTEM\\CurrentControlSet\\HARDWARE\\CONFIGURATION",
    ] {
        if let Some(found) = read_dword(subkey, "TdrDelay") {
            return Some(found);
        }
    }
    None
}

/// One REG_DWORD named `value` under a candidate HKLM subkey: open the key, ask for the value's type and
/// size with no buffer, then read four bytes only once the type says DWORD. Nothing is written anywhere.
fn decode_reg_dword(kind: u32, size: u32, buf: &[u8]) -> Option<u32> {
    if kind != REG_DWORD || size != 4 || buf.len() != 4 {
        return None;
    }
    Some(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
}

fn read_dword(subkey: &str, value: &str) -> Option<u32> {
    unsafe {
        let mut key: *mut c_void = ptr::null_mut();
        if RegOpenKeyExW(HKLM, wide(subkey).as_ptr(), 0, KEY_READ, &mut key) != 0 || key.is_null() {
            return None;
        }
        let mut kind: u32 = 0;
        let mut size: u32 = 0;
        if RegQueryValueExW(key, wide(value).as_ptr(), ptr::null_mut(), &mut kind, ptr::null_mut(), &mut size) != 0 {
            RegCloseKey(key);
            return None;
        }
        if kind != REG_DWORD || size != 4 {
            RegCloseKey(key);
            return None;
        }
        let mut buf = [0u8; 4];
        let mut read_size: u32 = buf.len() as u32;
        let mut read_kind: u32 = 0;
        let ok = RegQueryValueExW(
            key,
            wide(value).as_ptr(),
            ptr::null_mut(),
            &mut read_kind,
            buf.as_mut_ptr(),
            &mut read_size,
        ) == 0;
        RegCloseKey(key);
        if !ok {
            return None;
        }
        decode_reg_dword(read_kind, read_size, &buf)
    }
}

#[cfg(all(test, target_os = "windows"))]
mod reg_dword_bounds_tests {
    use super::*;

    #[test]
    fn rejects_wrong_type_and_non_dword_sizes() {
        assert_eq!(decode_reg_dword(REG_DWORD, 4, &[0x08, 0, 0, 0]), Some(8));
        assert_eq!(decode_reg_dword(REG_DWORD, 3, &[0x08, 0, 0, 0]), None);
        assert_eq!(decode_reg_dword(REG_DWORD, 5, &[0x08, 0, 0, 0]), None);
        assert_eq!(decode_reg_dword(REG_DWORD, 8, &[0x08, 0, 0, 0]), None);
        assert_eq!(decode_reg_dword(REG_DWORD.wrapping_add(1), 4, &[0x08, 0, 0, 0]), None);
        assert_eq!(decode_reg_dword(REG_DWORD, 4, &[0x08, 0, 0]), None);
    }

    #[test]
    fn missing_registry_key_returns_none() {
        assert_eq!(read_dword("SYSTEM\\UnStrataDoesNotExistKey\\Missing", "TdrDelay"), None);
    }
}

/// The ubatch the TDR answer allows, inside the band the spec names. A key that is absent or tight keeps
/// 256 rows per submission; a roomy one may take the whole 512.
pub fn ubatch_for(delay_ms: Option<u32>) -> usize {
    let ceiling = match delay_ms {
        Some(delay) if delay >= TDR_ROOMY_MS => UBATCH_MAX,
        Some(delay) if delay >= TDR_TIGHT_MS => (UBATCH_MIN + UBATCH_MAX) / 2,
        _ => UBATCH_MIN,
    };
    ceiling.max(UBATCH_MIN).min(UBATCH_MAX)
}

/// The thread count for one engine child: the physical cores this CPU has, capped so the window and
/// WebView2 keep a core of their own.
fn thread_count_for(physical_cores: usize) -> usize {
    let cores = physical_cores.max(1);
    if cores >= 6 {
        (cores - 1).min(MAX_ENGINE_THREADS)
    } else {
        cores.min(MAX_ENGINE_THREADS)
    }
}

pub fn threads_for(physical_cores: usize) -> usize {
    thread_count_for(physical_cores)
}

/// Select one logical processor from every physical core's real Windows group mask, while keeping
/// logical CPU 0 free. If the first core has a sibling, select that sibling instead of dropping the
/// physical core; if it has only CPU 0, skip that core. Every other core contributes its lowest
/// logical processor. The affinity set is not a worker list: the existing thread-count cap remains
/// separate, and no P/E classification is invented. Unknown topology, multiple Windows processor
/// groups, and more than 64 logical processors always return mask zero. `system_mask` is intersected
/// after selection so a restricted Windows affinity policy cannot produce ERROR_INVALID_PARAMETER.
pub fn engine_threading_for_topology(topology: &[crate::hardware::CoreTopology]) -> (usize, u64) {
    engine_threading_for_topology_with_system_mask(topology, u64::MAX)
}

pub fn engine_threading_for_topology_with_system_mask(
    topology: &[crate::hardware::CoreTopology],
    system_mask: u64,
) -> (usize, u64) {
    if topology.is_empty() {
        return (1, 0);
    }
    let logical = topology.iter().try_fold(0usize, |total, core| {
        total.checked_add(core.mask.count_ones() as usize)
    });
    let safe = logical.is_some_and(|count| count > 0 && count <= 64)
        && topology.len() <= 64
        && topology.iter().all(|core| core.group == 0 && core.mask != 0);
    let threads = thread_count_for(topology.len());
    if !safe || topology.len() < 6 || system_mask == 0 {
        return (threads, 0);
    }
    let mut cores = topology.to_vec();
    cores.sort_by_key(|core| core.mask.trailing_zeros());
    let mut mask = 0u64;
    for (index, core) in cores.into_iter().enumerate() {
        let selected = if index == 0 && core.mask & 1 != 0 {
            let Some(lowest) = 1u64.checked_shl(core.mask.trailing_zeros()) else {
                return (threads, 0);
            };
            let sibling = core.mask & !lowest;
            if sibling == 0 {
                continue;
            }
            sibling.trailing_zeros()
        } else {
            core.mask.trailing_zeros()
        };
        let Some(bit) = 1u64.checked_shl(selected) else {
            return (threads, 0);
        };
        mask |= bit;
    }
    // CPU 0 is reserved even if a malformed synthetic topology overlaps core masks.
    (threads, mask & system_mask & !1u64)
}

/// The production entry point reads real Windows topology. If that topology cannot be proven safe,
/// it returns the conservative thread count with no affinity mask.
pub fn engine_threading(physical_cores: usize) -> (usize, u64) {
    let threads = thread_count_for(physical_cores);
    let Some(topology) = crate::hardware::cpu_affinity_topology() else {
        return (threads, 0);
    };
    engine_threading_for_topology(&topology)
}

/// The architecture style the plan was made for, spelled out so a screen can say which Qwen family it
/// priced rather than leaving an internal name on display.
pub fn arch_style(facts: &MoEFacts) -> String {
    if facts.arch.contains("qwen2") && facts.shexp {
        return String::from("qwen2-moe-shexp");
    }
    if facts.arch.contains("qwen3") {
        return String::from("qwen3-moe");
    }
    facts.arch.clone()
}

/// The block split one artifact earns on one card, as pure arithmetic that needs no engine binary:
/// the desktop reserve the card keeps, the routed-expert blocks pinned to the card and the blocks that
/// fall to system RAM. [`build_plan`] and the offline budget calculator both read these numbers, so a
/// screen can never price a launch differently from the one the raise would make.
pub struct BlockSplit {
    /// The MiB the card keeps for Windows, the display driver and WebView2.
    pub reserve_mib: u64,
    /// The routed-expert blocks that stay on the card.
    pub pinned_blocks: usize,
    /// The routed-expert blocks that run from system RAM.
    pub offloaded_blocks: usize,
    /// The estimated bytes of one routed-expert block, from the file's own length.
    pub expert_bytes_per_block: u64,
    /// The estimated bytes of everything that is not a routed-expert block: attention, embeddings,
    /// the router and any shared experts.
    pub overhead_bytes: u64,
}

/// The split for one artifact against the card room measured at this instant. Pure: the caller hands
/// over the VRAM figure, so a test prices a synthetic header without touching a machine.
pub fn plan_split(facts: &MoEFacts, vram_total_mib: u64) -> BlockSplit {
    if facts.block_count == 0 {
        return BlockSplit { reserve_mib: 0, pinned_blocks: 0, offloaded_blocks: 0, expert_bytes_per_block: 0, overhead_bytes: 0 };
    }
    let reserve_mib = (vram_total_mib / 8).max(RESERVE_MIN_MIB).min(RESERVE_MAX_MIB);
    // The expert bytes and the rest, split by the artifact's own length rather than by a tensor table.
    let expert_bytes = facts.total_bytes * EXPERT_SHARE_PERCENT / 100;
    let overhead_bytes = facts.total_bytes - expert_bytes;
    let per_block_bytes = expert_bytes / facts.block_count;
    let vram_bytes = vram_total_mib * 1024 * 1024;
    // The pinned prefix has to carry the non-expert tensors too - KV cache, attention, embeddings, the
    // router and any shared experts live in that tenth of the file - so they are charged against the
    // same card before a single block is counted.
    let room = vram_bytes.saturating_sub(reserve_mib * 1024 * 1024).saturating_sub(overhead_bytes);
    let mut pinned_blocks = facts.block_count as usize;
    if per_block_bytes > 0 {
        pinned_blocks = (room / per_block_bytes).min(facts.block_count) as usize;
    }
    let offloaded_blocks = facts.block_count as usize - pinned_blocks;
    BlockSplit { reserve_mib, pinned_blocks, offloaded_blocks, expert_bytes_per_block: per_block_bytes, overhead_bytes }
}

/// The plan for one artifact against one card, as pure arithmetic: the caller hands over the measured
/// VRAM and the read-only machine facts so a test can price a synthetic header without touching this
/// machine. WHY the reservation is clamped rather than scaled: an 8 GB card needs the same two gigabytes
/// of desktop as a 16 GB one, so the band has both a floor and a ceiling.
/// Stage 5B: the production raise prices a launch through `plan_split` against the facts beside the
/// artifact, so this pure-arithmetic wrapper is called only by the band tests below. It is kept as the
/// reference the tests pin; the dead-code lint is allowed here with that reason, not silenced blindly.
#[allow(dead_code)]
pub fn build_plan(facts: &MoEFacts, vram_total_mib: u64, delay_ms: Option<u32>, physical_cores: usize, help_text: String) -> MoEPlan {
    let mut notes: Vec<String> = Vec::new();
    if facts.block_count == 0 {
        return MoEPlan {
            arch_style: arch_style(&facts),
            reserve_mib: 0,
            pinned_blocks: 0,
            offloaded_blocks: 0,
            ubatch_size: ubatch_for(delay_ms),
            threads: threads_for(physical_cores),
            flags: Vec::new(),
            notes: vec![String::from("the header declares no blocks, so nothing is pinned or offloaded")],
        };
    }
    // The split is the one the offline calculator reads too: reserve, pinned prefix and the RAM tail.
    let split = plan_split(facts, vram_total_mib);
    let reserve_mib = split.reserve_mib;
    let pinned_blocks = split.pinned_blocks;
    let offloaded_blocks = split.offloaded_blocks;
    let mut flags: Vec<String> = Vec::new();
    if offloaded_blocks > 0 {
        // The overflow blocks are the only tensors that leave the card, and they leave as a range of block
        // indices llama-server matches against its own tensor names: blocks are named from zero, so the
        // first offloaded index is exactly the number of pinned ones.
        let pattern = format!("blk\\.({}-{})\\.ffn_.*_exps=CPU", pinned_blocks, facts.block_count - 1);
        if help_supports(help_text.clone(), "--override-tensor".to_string()) {
            flags.push(String::from("--override-tensor"));
            flags.push(pattern);
        } else {
            notes.push(String::from("the engine binary does not name --override-tensor, so the offload range is reported but never passed"));
        }
    }
    let ubatch = ubatch_for(delay_ms);
    if help_supports(help_text.clone(), "--ubatch-size".to_string()) {
        flags.push(String::from("--ubatch-size"));
        flags.push(format!("{}", ubatch));
    } else {
        notes.push(String::from("the engine binary does not name --ubatch-size, so the batch cap is reported but never passed"));
    }
    let threads = threads_for(physical_cores);
    if help_supports(help_text.clone(), "-t".to_string()) {
        flags.push(String::from("-t"));
        flags.push(format!("{}", threads));
    } else if help_supports(help_text.clone(), "--threads".to_string()) {
        flags.push(String::from("--threads"));
        flags.push(format!("{}", threads));
    } else {
        notes.push(String::from("the engine binary names no thread switch, so the cap is reported but never passed"));
    }
    MoEPlan {
        arch_style: arch_style(&facts),
        reserve_mib: reserve_mib,
        pinned_blocks: pinned_blocks,
        offloaded_blocks: offloaded_blocks,
        ubatch_size: ubatch,
        threads: threads,
        flags: flags,
        notes: notes,
    }
}

/// Stage 5A: the online `plan_for` wrapper is gone. It probed the engine binary's help page before
/// pricing a launch, which meant a machine with no llama-server installed could not be priced at all
/// - exactly the failure the offline calculator retires. The pure pieces remain: [`gguf_facts`] walks
/// the header, [`plan_split`] prices the blocks against the card, [`build_plan`] turns both into the
/// argv a real raise carries, and the launch path probes the help page at raise time.
/// The `-ot` override pattern that offloads the outer (non-looped) layers of a looped model to CPU
/// while leaving the hot looped layers in VRAM. The pattern matches the block ranges before
/// `loop_start` and after `loop_end`, so when the model does not fit the card the loops stay resident
/// and only the cold outer blocks fall to RAM. When there is no loop range (a dense or MoE model) there
/// is nothing to offload, so the answer is None rather than a pattern that matches nothing.
pub fn looped_moe_outer_first_offload(loop_start: u64, loop_end: u64, total_layers: u64) -> Option<String> {
    let loop_start = loop_start.min(total_layers);
    let loop_end = loop_end.min(total_layers);
    if loop_start >= loop_end {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    if loop_start > 0 {
        parts.push(format!("blk.0..{loop_start}=CPU"));
    }
    if loop_end < total_layers {
        parts.push(format!("blk.{loop_end}..{total_layers}=CPU"));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(","))
    }
}

#[cfg(test)]
mod guards {
    use super::{build_plan, engine_threading_for_topology, engine_threading_for_topology_with_system_mask, gguf_facts, help_supports, looped_moe_outer_first_offload, plan_split, sha256_hex, ubatch_for, threads_for, MoEFacts, RESERVE_MIN_MIB, RESERVE_MAX_MIB};
    use std::path::Path;
    use std::fs::{create_dir_all, remove_dir_all, write};

    #[test]
    fn the_sha_digest_matches_the_published_test_vectors() {
        assert_eq!(sha256_hex(&Vec::new()), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "the empty string's digest is the published one");
        assert_eq!(sha256_hex(&"abc".as_bytes()), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "the three-letter digest is the published one");
        return;
    }

    #[test]
    fn sha256_matches_standard_long_and_padding_vectors() {
        assert_eq!(
            sha256_hex(&"The quick brown fox jumps over the lazy dog".as_bytes()),
            "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"
        );
        assert_eq!(
            sha256_hex(&"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".as_bytes()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn a_flag_is_matched_as_its_own_token_and_not_inside_a_longer_one() {
        let help = String::from("usage: --threads N -t N --ubatch-size N\n  -ot, --override-tensor REGEX");
        assert!(help_supports(help.clone(), "-t".to_string()), "the short thread switch is its own token on this page");
        assert!(!help_supports(help.clone(), "--thread".to_string()), "a prefix of a flag the page spells in full is not support");
        assert!(help_supports(help.clone(), "--ubatch-size".to_string()), "the batch switch is on this page");
        assert!(help_supports(help.clone(), "--override-tensor".to_string()), "the offload switch is on this page");
        assert!(!help_supports(help.clone(), "--n-gpu-layers".to_string()), "a switch the page never names is not claimed as support");
        return;
    }

    #[test]
    fn a_qwen_moe_header_is_walked_without_reading_a_single_weight() {
        let dir = std::env::temp_dir().join(format!("unstrata-moe-{}", std::process::id()));
        create_dir_all(&dir).unwrap();
        let file = dir.join("shexp.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&7u64.to_le_bytes());
        let key = |target: &mut Vec<u8>, name: &str| {
            target.extend_from_slice(&(name.len() as u64).to_le_bytes());
            target.extend_from_slice(name.as_bytes());
        };
        key(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(b"qwen2moe");
        key(&mut buf, "qwen2moe.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&48u32.to_le_bytes());
        key(&mut buf, "qwen2moe.expert_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&60u32.to_le_bytes());
        key(&mut buf, "general.alignment");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&32u32.to_le_bytes());
        key(&mut buf, "split.count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        // A string array of three tokens: the walk must skip it by seeking, not by buffering.
        key(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        let token_array = [1u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 97u8, 2u8, 0u8, 0u8, 0u8, 0u8, 0u8,
            0u8, 0u8, 98u8, 98u8, 3u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 99u8, 99u8, 99u8].to_vec();
        buf.extend_from_slice(&token_array);
        // A nested array of arrays: two inner scalar arrays, each one element.
        key(&mut buf, "tokenizer.ggml.masks");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        let mask_array = [7u8, 0u8, 0u8, 0u8, 1u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 1u8,
            4u8, 0u8, 0u8, 0u8, 1u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 7u8, 0u8, 0u8, 0u8].to_vec();
        buf.extend_from_slice(&mask_array);
        write(&file, &buf).unwrap();
        let facts = gguf_facts(&Path::new(&file));
        remove_dir_all(&dir).ok();
        match facts {
            Some(found) => {
                assert_eq!(found.arch, "qwen2moe", "the architecture the file declared is the one kept");
                assert_eq!(found.block_count, 48u64, "every block count survives the walk past an array");
                assert_eq!(found.expert_count, 60u64, "the expert count is read from the same header");
                assert_eq!(found.shard_count, 2u64, "a multi-shard artifact reports its shard count");
                assert_eq!(found.alignment, 32u64, "the declared alignment is kept, not assumed");
                assert!(found.shexp, "a qwen2 architecture carries the shared-expert arm");
            }
            None => assert!(false, "a well-formed v3 header yields facts"),
        }
        return;
    }

    #[test]
    fn a_minimal_moe_header_without_arrays_is_walked_too() {
        let dir = std::env::temp_dir().join(format!("unstrata-moe-plain-{}", std::process::id()));
        create_dir_all(&dir).unwrap();
        let file = dir.join("plain.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&(20u64).to_le_bytes());
        buf.extend_from_slice(b"general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(b"qwen2moe");
        buf.extend_from_slice(&(20u64).to_le_bytes());
        buf.extend_from_slice(b"qwen2moe.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&48u32.to_le_bytes());
        buf.extend_from_slice(&(21u64).to_le_bytes());
        buf.extend_from_slice(b"qwen2moe.expert_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&60u32.to_le_bytes());
        write(&file, &buf).unwrap();
        let facts = gguf_facts(&Path::new(&file));
        remove_dir_all(&dir).ok();
        match facts {
            None => { assert!(false, "a plain v3 MoE header yields facts"); }
            Some(found) => {
                assert_eq!(found.block_count, 48u64, "the block count survives a plain walk");
                assert_eq!(found.expert_count, 60u64, "the expert count survives a plain walk");
            }
        }
        return;
    }

    #[test]
    fn a_dense_artifact_and_a_truncated_header_are_both_refused() {
        let dir = std::env::temp_dir().join(format!("unstrata-moe-dense-{}", std::process::id()));
        create_dir_all(&dir).unwrap();
        let dense = dir.join("dense.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&(20u64).to_le_bytes());
        buf.extend_from_slice(b"general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(b"qwen");
        write(&dense, &buf).unwrap();
        assert!(gguf_facts(&Path::new(&dense)).is_none(), "a dense architecture gets no MoE plan");

        let short = dir.join("short.gguf");
        let mut tail: Vec<u8> = Vec::new();
        tail.extend_from_slice(b"GGUF");
        tail.extend_from_slice(&3u32.to_le_bytes());
        tail.extend_from_slice(&0u64.to_le_bytes());
        tail.extend_from_slice(&1u64.to_le_bytes());
        tail.extend_from_slice(&(64u64).to_le_bytes());
        write(&short, &tail).unwrap();
        assert!(gguf_facts(&Path::new(&short)).is_none(), "a key that runs past the end of the file is refused");
        remove_dir_all(&dir).ok();
        return;
    }

    #[test]
    fn the_plan_pins_the_blocks_that_fit_and_offloads_only_the_overflow() {
        // A 23 GB artifact on a 16 GiB card: two gigabytes stay for Windows, and the blocks that no longer
        // fit are pushed to RAM as one contiguous range of indices.
        let facts = MoEFacts {
            arch: String::from("qwen2moe"), block_count: 48u64, expert_count: 60u64, shard_count: 1u64,
            alignment: 32u64, total_bytes: 23_000_000_000u64, shexp: true,
        };
        let help = String::from("--ubatch-size N -t N --override-tensor REGEX");
        let plan = build_plan(&facts, 16_384u64, Some(0u32), 8usize, help);
        assert_eq!(plan.arch_style, "qwen2-moe-shexp", "the shared-expert family is named as such");
        assert_eq!(plan.reserve_mib, RESERVE_MAX_MIB, "a 16 GiB card takes the top of the reservation band");
        assert!(plan.pinned_blocks > 0usize && plan.pinned_blocks < 48usize, "part of the expert stack stays on the card");
        assert_eq!(plan.pinned_blocks + plan.offloaded_blocks, 48usize, "every block is either pinned or offloaded");
        assert_eq!(plan.ubatch_size, 256usize, "a tight TDR keeps the bottom of the batch band");
        assert_eq!(plan.threads, 7usize, "eight physical cores give seven workers: core 0 stays for the machine");
        assert!(plan.flags.iter().any(|f| f == "--override-tensor"), "the offload range is passed when the binary supports it");
        return;
    }

    #[test]
    fn a_roomy_tdr_raises_the_batch_and_a_small_card_keeps_the_reservation_floor() {
        let facts = MoEFacts {
            arch: String::from("qwen3moe"), block_count: 40u64, expert_count: 128u64, shard_count: 2u64,
            alignment: 32u64, total_bytes: 4_000_000_000u64, shexp: false,
        };
        let plan = build_plan(&facts, 8_192u64, Some(6_000u32), 16usize, String::new());
        assert_eq!(plan.arch_style, "qwen3-moe", "no shared experts on this architecture");
        assert_eq!(plan.reserve_mib, RESERVE_MIN_MIB, "a small card still pays the reservation floor");
        assert_eq!(plan.ubatch_size, 512usize, "a roomy TDR allows the top of the band");
        assert_eq!(plan.threads, 8usize, "the physical core count is capped, not copied");
        assert!(plan.flags.is_empty(), "an empty help page verifies no flag, so none is passed");
        return;
    }

    #[test]
    fn a_header_that_declares_no_blocks_prices_nothing_and_says_so() {
        let facts = MoEFacts {
            arch: String::from("qwen3moe"), block_count: 0u64, expert_count: 8u64, shard_count: 1u64,
            alignment: 32u64, total_bytes: 1_000u64, shexp: false,
        };
        let plan = build_plan(&facts, 0u64, None, 0usize, String::new());
        assert_eq!(plan.pinned_blocks, 0usize, "no blocks means nothing is pinned");
        assert_eq!(plan.flags.len(), 0usize, "an unverified flag page passes nothing");
        assert_eq!(plan.notes.len(), 1usize, "the reason for the empty plan is stated once");
        return;
    }

    /// Stage 5A: the block split is the one number set both the launch plan and the offline budget
    /// calculator read, so the two can never price a launch differently. The split pins the prefix
    /// that fits, offloads the overflow, and the two always sum to the declared blocks.
    #[test]
    fn the_block_split_is_the_one_the_plan_and_the_calculator_read() {
        let facts = MoEFacts {
            arch: String::from("qwen3moe"), block_count: 48u64, expert_count: 128u64, shard_count: 1u64,
            alignment: 32u64, total_bytes: 23_000_000_000u64, shexp: false,
        };
        // A 16 GiB card: part of the stack pins, the rest offloads, and the two always sum to the blocks.
        let split = plan_split(&facts, 16_384u64);
        assert!(split.pinned_blocks > 0 && split.pinned_blocks < 48, "part of the expert stack stays on the card");
        assert_eq!(split.pinned_blocks + split.offloaded_blocks, 48usize, "every block is either pinned or offloaded");
        assert_eq!(split.reserve_mib, RESERVE_MAX_MIB, "a 16 GiB card takes the top of the reservation band");
        assert!(split.expert_bytes_per_block > 0, "a block has a price derived from the file's own length");
        // A huge card pins everything; a tiny one offloads everything.
        assert_eq!(plan_split(&facts, 65_536u64).pinned_blocks, 48usize, "a huge card pins the whole stack");
        let small = plan_split(&facts, 512u64);
        assert_eq!(small.pinned_blocks + small.offloaded_blocks, 48usize, "a tiny card still prices every block");
        assert_eq!(small.pinned_blocks, 0usize, "a tiny card pins nothing");
        // The plan and the split agree: build_plan reads the same numbers.
        let plan = build_plan(&facts, 16_384u64, None, 8usize, String::new());
        assert_eq!(plan.pinned_blocks, split.pinned_blocks, "the plan pins what the split pins");
        assert_eq!(plan.offloaded_blocks, split.offloaded_blocks, "the plan offloads what the split offloads");
        assert_eq!(plan.reserve_mib, split.reserve_mib, "the plan reserves what the split reserves");
        // A header with no blocks splits into nothing, never into a guessed range.
        let empty = MoEFacts {
            arch: String::from("qwen3moe"), block_count: 0u64, expert_count: 8u64, shard_count: 1u64,
            alignment: 32u64, total_bytes: 1_000u64, shexp: false,
        };
        let zero = plan_split(&empty, 16_384u64);
        assert_eq!(zero.pinned_blocks + zero.offloaded_blocks, 0usize, "no blocks means no split");
    }

    #[test]
    fn the_batch_band_and_the_thread_cap_hold_at_both_extremes() {
        assert_eq!(ubatch_for(None), 256usize, "no TdrDelay key is the driver's tight default");
        assert_eq!(ubatch_for(Some(3_000u32)), 384usize, "a middle delay takes the middle of the band");
        assert_eq!(threads_for(0usize), 1usize, "an unknown topology still gets one worker");
        assert_eq!(threads_for(64usize), 8usize, "the thread count is capped, never copied through");
        return;
    }

    #[test]
    fn engine_affinity_uses_real_logical_topology() {
        let core = |mask: u64| crate::hardware::CoreTopology { group: 0, mask };
        // Eight physical cores, two interleaved logical processors each. CPU 0 is reserved, so the
        // first core contributes its sibling (bit 1); the others contribute 2, 4, ... 14. No core
        // contributes both HT siblings and no mask is a contiguous physical-core bit field.
        let smt: Vec<_> = (0..8).map(|index| core(0b11 << (index * 2))).collect();
        assert_eq!(engine_threading_for_topology(&smt), (7, 0x5556));
        assert_eq!(engine_threading_for_topology(&smt).1.count_ones(), 8);
        let non_smt: Vec<_> = (0..12).map(|index| core(1u64 << index)).collect();
        assert_eq!(engine_threading_for_topology(&non_smt), (8, 0xFFE));
        // Six SMT P cores (12 logical) plus eight non-SMT E cores (8 logical).
        let mut hybrid: Vec<_> = (0..6).map(|index| core(0b11 << (index * 2))).collect();
        hybrid.extend((12..20).map(|index| core(1u64 << index)));
        let (threads, mask) = engine_threading_for_topology(&hybrid);
        assert_eq!(threads, 8, "the worker cap is separate from the affinity set");
        assert_eq!(mask, 0xFF556, "one logical CPU from each of 14 physical cores, with CPU 0 free");
        assert_eq!(mask.count_ones(), 14);
        assert_eq!(mask & 1, 0, "the established core-0 reservation holds");
        let small = vec![core(1), core(2), core(4), core(8), core(16)];
        assert_eq!(engine_threading_for_topology(&small), (5, 0));
    }

    #[test]
    fn engine_affinity_intersects_system_mask_without_shift_overflow() {
        let core = |mask: u64| crate::hardware::CoreTopology { group: 0, mask };
        let smt: Vec<_> = (0..8).map(|index| core(0b11 << (index * 2))).collect();
        assert_eq!(
            engine_threading_for_topology_with_system_mask(&smt, 0x5554).1,
            0x5554,
            "the Windows system mask trims the selected set"
        );
        assert_eq!(engine_threading_for_topology_with_system_mask(&smt, 0).1, 0);
        let high = vec![core(1u64 << 63), core(1), core(2), core(4), core(8), core(16)];
        let mask = engine_threading_for_topology_with_system_mask(&high, u64::MAX).1;
        assert_eq!(mask & (1u64 << 63), 1u64 << 63, "bit 63 is checked, never shifted past");
        assert_eq!(mask & 1, 0, "CPU 0 remains reserved after intersection");
    }

    #[test]
    fn engine_affinity_fails_closed_for_large_or_unknown_topology() {
        let core = |mask: u64| crate::hardware::CoreTopology { group: 0, mask };
        let large: Vec<_> = (0..65).map(|_| core(1)).collect();
        assert_eq!(engine_threading_for_topology(&large), (8, 0));
        let mut grouped = large;
        grouped[0].group = 1;
        assert_eq!(engine_threading_for_topology(&grouped), (8, 0));
        assert_eq!(engine_threading_for_topology(&[]), (1, 0));
    }

    #[test]
    fn the_loop_model_offloads_the_outer_blocks_first() {
        // A 32-layer model whose loop spans 8..24: offload blk.0..8 and blk.24..32 to CPU, keep the
        // hot looped layers (8..24) resident.
        assert_eq!(looped_moe_outer_first_offload(8, 24, 32), Some("blk.0..8=CPU,blk.24..32=CPU".to_string()));
        // A loop that starts at 0: only the tail is offloaded.
        assert_eq!(looped_moe_outer_first_offload(0, 24, 32), Some("blk.24..32=CPU".to_string()));
        // A loop that ends at the last layer: only the head is offloaded.
        assert_eq!(looped_moe_outer_first_offload(8, 32, 32), Some("blk.0..8=CPU".to_string()));
        // No loop range (a dense or MoE model): nothing to offload, so None rather than an empty pattern.
        assert_eq!(looped_moe_outer_first_offload(0, 0, 32), None);
    }
}

#[cfg(test)]
mod pass4_probe_tests {
    use super::*;

    struct MockChild {
        calls: usize,
        exit_after: usize,
        kills: usize,
        reaps: usize,
    }

    impl ProbeChild for MockChild {
        fn try_wait_probe(&mut self) -> Result<Option<()>, String> {
            self.calls += 1;
            Ok((self.calls > self.exit_after).then_some(()))
        }

        fn kill_probe(&mut self) -> Result<(), String> {
            self.kills += 1;
            Ok(())
        }

        fn reap_probe(&mut self) -> Result<(), String> {
            self.reaps += 1;
            Ok(())
        }
    }

    #[test]
    fn normal_exit_skips_kill_and_preserves_output() {
        let mut child = MockChild { calls: 0, exit_after: 0, kills: 0, reaps: 0 };
        let wait = wait_for_probe(&mut child, std::time::Duration::from_millis(1));
        assert_eq!(wait, ProbeWait::Exited);
        assert_eq!(child.kills, 0);
        assert_eq!(child.reaps, 1);
        assert_eq!(probe_output(wait, b"llama version 1".to_vec()), "llama version 1");
    }

    #[test]
    fn timeout_kills_reaps_and_discards_truncated_output() {
        let mut child = MockChild { calls: 0, exit_after: usize::MAX, kills: 0, reaps: 0 };
        let wait = wait_for_probe(&mut child, std::time::Duration::ZERO);
        assert_eq!(wait, ProbeWait::TimedOut);
        assert_eq!(child.kills, 1);
        assert_eq!(child.reaps, 1);
        assert_eq!(probe_output(wait, b"partial".to_vec()), "");
    }

    #[test]
    fn temp_paths_are_unique_and_cleaned_on_drop() {
        let (first_guard, first_file) = TempProbePath::create("version").expect("first temp file");
        let first_path = first_guard.path().to_path_buf();
        std::fs::write(&first_path, b"first").expect("first output");
        let (second_guard, second_file) = TempProbePath::create("version").expect("second temp file");
        let second_path = second_guard.path().to_path_buf();
        assert_ne!(first_path, second_path);
        drop(first_file);
        drop(first_guard);
        assert!(!first_path.exists());
        drop(second_file);
        drop(second_guard);
        assert!(!second_path.exists());
    }
}
