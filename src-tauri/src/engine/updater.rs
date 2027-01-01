//! The cloud engine updater. It pulls the channel binaries from GitHub Releases, validates every
//! download with two independent checks (the received byte count against the declared size, then the
//! SHA-256 against the release digest) and stages it into `Release/engine/<channel>/` with a strict
//! rollback to `Release/engine/<channel>_prev/`. Nothing here ever touches `Release/bin/` or any path
//! outside the engine folder: the staging, the swap and the rollback all live inside one channel's two
//! directories. The SHA-256 helper and the ZIP readers are reused from the rest of the crate, so no
//! new dependency is added.

use super::*;
use crate::api::extract::zip_entry_name_ok;
use crate::engine::moe_plan::Sha256Stream;
use serde_json::Value;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
#[cfg(test)]
use super::gguf::ModelProfile;

/// The ceiling one archive entry may unpack to. The engine binaries are on the order of a few hundred
/// megabytes, so this is far above the document-extraction cap and only exists to stop a lying header
/// from growing a file past what this process can hold.
pub(crate) const UPDATER_MAX_ENTRY_BYTES: usize = 1024 * 1024 * 1024;

/// The aggregate ceiling one archive may unpack to across every entry. The per-entry cap bounds one
/// lying header; this bound stops many plausible headers from summing into a disk flood.
pub(crate) const UPDATER_MAX_TOTAL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Maximum number of central-directory entries accepted during one extraction. Directories and
/// zero-byte files count too, so an archive cannot create an unbounded tree before the walk sees it.
pub(crate) const UPDATER_MAX_ENTRIES: usize = 4096;

/// The progress one in-flight install reports, so the Models screen can paint a percent while a
/// several-hundred-megabyte archive crosses the wire. One slot: one install runs at a time, and a
/// second click is refused by the channel door before it reaches the network.
#[derive(Clone, Default)]
pub(crate) struct InstallProgress {
    pub channel: String,
    pub phase: String,
    pub asset: String,
    pub received: u64,
    pub total: u64,
    /// The exact failure text when the phase is `failed`, empty otherwise. The screen prints this
    /// whole under the button, so a refusal never collapses into a bare "failed" word.
    pub error: String,
}

pub(crate) static INSTALL_PROGRESS: std::sync::Mutex<Option<InstallProgress>> = std::sync::Mutex::new(None);

/// The single-install lock: one extract-and-swap at a time, process-wide. The route claims it before
/// the engine leaves its slot and the task releases it when it ends, so a second install request
/// during an in-flight download is a conflict instead of a second extract into the same staging
/// folder. The progress slot above reports; this one refuses.
pub(crate) static INSTALL_BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Claim the single install slot. True when this request owns it, false when one is already running.
pub(crate) fn try_begin_install() -> bool {
    !INSTALL_BUSY.swap(true, std::sync::atomic::Ordering::AcqRel)
}

/// Release the single install slot once the task has ended, whatever its outcome.
pub(crate) fn end_install() {
    INSTALL_BUSY.store(false, std::sync::atomic::Ordering::Release);
}

/// The RAII claim of [`INSTALL_BUSY`]: the slot releases itself when the guard drops, whatever the
/// outcome - a clean return, an error, an early return, or a panic unwinding through the task. The
/// manual [`try_begin_install`] / [`end_install`] pair stays for tests and readers; the install and
/// delete routes hold one of these guards so the lock can never stick after a panic.
pub(crate) struct InstallBusyGuard;

impl InstallBusyGuard {
    /// Claim the single install slot. `None` when one is already running, so the caller refuses the
    /// request with its conflict instead of racing a second extract into the same staging folder.
    pub(crate) fn claim() -> Option<InstallBusyGuard> {
        try_begin_install().then_some(InstallBusyGuard)
    }
}

impl Drop for InstallBusyGuard {
    fn drop(&mut self) {
        end_install();
    }
}

/// Record one step of the in-flight install. The lock is never held across I/O, so a slow download
/// never blocks the reader that polls the progress door.
pub(crate) fn note_install_progress(channel: &str, phase: &str, asset: &str, received: u64, total: u64) {
    if let Ok(mut slot) = INSTALL_PROGRESS.lock() {
        *slot = Some(InstallProgress {
            channel: channel.to_string(),
            phase: phase.to_string(),
            asset: asset.to_string(),
            received,
            total,
            error: String::new(),
        });
    }
}

/// Record a failed install: the phase turns `failed` and the exact reason rides with it, so the
/// screen's poll can restore the button AND print the host's own words beneath it. Every failure
/// path in the updater ends here, which is what keeps the button from ever sticking on a phase
/// the machine has already left.
pub(crate) fn note_install_error(channel: &str, reason: &str) {
    if let Ok(mut slot) = INSTALL_PROGRESS.lock() {
        *slot = Some(InstallProgress {
            channel: channel.to_string(),
            phase: String::from("failed"),
            asset: String::new(),
            received: 0,
            total: 0,
            error: reason.to_string(),
        });
    }
}

/// The progress body the UI reads: the phase, the asset in flight, the bytes received against the
/// declared total and the percent to one decimal. `None` before the first install of this boot.
pub(crate) fn install_progress() -> Option<Value> {
    INSTALL_PROGRESS.lock().ok().and_then(|slot| slot.as_ref().map(|p| {
        let percent = if p.total > 0 {
            serde_json::json!(((p.received as f64 / p.total as f64) * 1000.0).round() / 10.0)
        } else {
            Value::Null
        };
        serde_json::json!({
            "channel": p.channel,
            "phase": p.phase,
            "asset": p.asset,
            "received": p.received,
            "total": p.total,
            "percent": percent,
            "error": String::from(p.error.as_str()),
        })
    }))
}

/// The install-generation counter: every install stamps itself with a fresh number before it
/// touches the network, and the delete door stamps the generation in effect when it lands. Two
/// numbers on one axis are what let a delete cancel an install that started before it without
/// ever cancelling a reinstall that started after it.
static INSTALL_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The delete-during-install marks: the channels a delete removed, each with the install generation
/// the delete landed in. An install reads the marks after its download and stands down when its
/// own channel carries a mark at or after its own generation - a folder deleted on purpose is
/// never re-created by an archive that was already in flight when the delete landed. The list is
/// bounded; the oldest mark falls off, and a mark is inert the moment no install at or below its
/// generation is alive.
static DELETE_MARKS: std::sync::Mutex<Vec<(String, u64)>> = std::sync::Mutex::new(Vec::new());

/// The guard's whole decision in one pure place, pinned by its own test below: `true` means the
/// channel was deleted at or after this install's generation, so the install must not extract.
/// A mark from an earlier generation never stops a later install - the person installed again on
/// purpose - and a mark naming another channel never stops this one.
fn deleted_after_install(marks: &[(String, u64)], channel: &str, my_gen: u64) -> bool {
    marks.iter().any(|(ch, g)| ch == channel && *g >= my_gen)
}

/// The delete door's stamp: record that `channel` was removed in the install generation now in
/// effect. Bounded to the four newest marks; a long boot never grows the list.
fn note_channel_deleted(channel: &str) {
    if let Ok(mut marks) = DELETE_MARKS.lock() {
        marks.push((channel.to_string(), INSTALL_GENERATION.load(std::sync::atomic::Ordering::Relaxed)));
        if marks.len() > 4 {
            let overflow = marks.len() - 4;
            marks.drain(0..overflow);
        }
    }
}

/// The install side of the guard: the generation this install stamps itself with before the
/// network is touched.
#[cfg(test)]
#[allow(dead_code)]
fn next_install_generation() -> u64 {
    INSTALL_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// Whether this install must stand down: the channel it carries was deleted at or after the
/// generation this install began in.
#[cfg(test)]
#[allow(dead_code)]
fn install_deleted_under_it(channel: &str, my_gen: u64) -> bool {
    let marks = DELETE_MARKS.lock().unwrap_or_else(|p| p.into_inner());
    deleted_after_install(&marks, channel, my_gen)
}

/// The blocking HTTP client the updater uses from its `spawn_blocking` thread. A generous timeout so a
/// large archive download can finish without hanging the install, and a clear failure when it cannot.
fn http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(900))
        .redirect(crate::net_guards::SafeUrl::https_redirect_policy(5))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|e| format!("could not construct HTTP client: {e}"))
}

/// The User-Agent every GitHub call carries. The API refuses a request that names no client, and
/// the default reqwest agent is one such refusal: a 403 here is what used to strand the install
/// button on "Installing..." with zero bytes moving.
pub(crate) const USER_AGENT: &str = "UnStrata-V2.1";

/// The GitHub source for one channel: the repository it ships from and how to recognize its asset in
/// a release. The CUDA channel carries a separate, much larger `cudart-` archive that is fetched
/// beside the main archive whenever it is published; the others carry a single archive.
pub(crate) struct ChannelSource {
    pub channel: &'static str,
    pub repo: &'static str,
    /// The substring that must appear in the main archive's name. Empty means "the first zip asset".
    pub asset_marker: &'static str,
    pub has_cudart: bool,
}

/// The channels and where their binaries come from. `custom` is not a cloud source: it is the
/// person's own folder and has no release to update.
pub(crate) const CHANNEL_SOURCES: &[ChannelSource] = &[
    ChannelSource { channel: "upstream-cuda", repo: "ggml-org/llama.cpp", asset_marker: "bin-win-cuda", has_cudart: true },
    ChannelSource { channel: "upstream-vulkan", repo: "ggml-org/llama.cpp", asset_marker: "bin-win-vulkan", has_cudart: false },
    ChannelSource { channel: "upstream-cpu", repo: "ggml-org/llama.cpp", asset_marker: "bin-win-cpu", has_cudart: false },
    ChannelSource { channel: "prism-ml", repo: "PrismML", asset_marker: "", has_cudart: false },
];

/// One downloadable asset as GitHub reports it in a release body.
#[derive(Clone)]
pub(crate) struct Asset {
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
    pub url: String,
}

/// The source that owns a channel, or None for `custom` (which has no cloud release).
pub(crate) fn channel_source(channel: &str) -> Option<&ChannelSource> {
    CHANNEL_SOURCES.iter().find(|s| s.channel == channel)
}

/// Stage 3B: what the GitHub side holds right now, per cloud channel - the newest release the API
/// serves for it and how many assets that release carries. One fetch per distinct repository (the
/// upstream channels share one), each channel's row answered with the error when the API refuses.
/// This is the read half of the updater: `install_channel` stays the write half.
pub(crate) fn latest_channel_state() -> Value {
    let mut cache: std::collections::HashMap<String, Result<Vec<Value>, String>> = std::collections::HashMap::new();
    let mut rows: Vec<Value> = Vec::new();
    for source in CHANNEL_SOURCES {
        let releases = cache.entry(source.repo.to_string()).or_insert_with(|| fetch_release_list(source.repo));
        match releases {
            Ok(list) => {
                let pick = pick_release(list, source.channel);
                let (tag, assets) = match &pick {
                    Some((rel, picks)) => (
                        rel.get("tag_name").and_then(Value::as_str).unwrap_or("unknown").to_string(),
                        picks.len(),
                    ),
                    None => (String::from("none"), 0usize),
                };
                rows.push(serde_json::json!({ "channel": source.channel, "latest": tag, "assets": assets, "error": Value::Null }));
            }
            Err(reason) => rows.push(serde_json::json!({ "channel": source.channel, "latest": Value::Null, "assets": 0, "error": reason })),
        }
    }
    serde_json::json!({ "ok": true, "channels": rows })
}

/// The asset this updater installs for a channel, picked from a parsed release body. The main archive
/// is the one that holds `llama-server.exe`; for the CUDA channel the `cudart-` archive is excluded
/// here and handled separately. For PrismML the first zip asset is the payload. This release raises
/// the Windows x64 build, so a candidate that names `x64` wins over one that does not; the first
/// candidate stands in only when no name carries the marker (an older release).
pub(crate) fn pick_asset(assets: &[Asset], channel: &str) -> Option<Asset> {
    let source = channel_source(channel)?;
    let candidates: Vec<&Asset> = if source.asset_marker.is_empty() {
        assets.iter().filter(|a| a.name.ends_with(".zip")).collect()
    } else {
        assets
            .iter()
            .filter(|a| a.name.contains(source.asset_marker) && a.name.ends_with(".zip") && !a.name.starts_with("cudart-"))
            .collect()
    };
    candidates
        .iter()
        .find(|a| a.name.contains("x64"))
        .or_else(|| candidates.first())
        .map(|a| (*a).clone())
}

/// Whether the large cudart archive may be skipped: only when BOTH its SHA-256 and its CUDA SDK
/// version are published and match the target. A missing digest on either side is NOT a match - the
/// skip needs positive evidence that this exact archive was verified, and a response that publishes no
/// digests at all can never earn one, so the cudart bundle is always fetched. That is the whole point: the CUDA runtime
/// DLLs must sit beside llama-server.exe or the smoke check dies on a missing DLL.
pub(crate) fn cudart_should_skip(
    cudart_sha: &str,
    cudart_cuda: &str,
    target_sha: &str,
    target_cuda: &str,
) -> bool {
    !cudart_sha.is_empty()
        && !target_sha.is_empty()
        && cudart_sha == target_sha
        && !cudart_cuda.is_empty()
        && cudart_cuda == target_cuda
}

/// Double validation of a downloaded archive before any byte may reach `Release/engine/`. The file on
/// disk must be exactly the declared size (a truncated CDN stream is rejected) and its SHA-256 must
/// match the release digest. The file is hashed in 1 MiB chunks instead of being read whole, so even a
/// several-hundred-megabyte archive verifies inside a constant memory budget. Both checks are
/// independent, so a download that is the right length but corrupted - or the right hash but wrong
/// length - is refused.
pub(crate) fn validate_download_file(path: &Path, expected_size: u64, expected_sha256: &str) -> Result<(), String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let len = file
        .metadata()
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    if len != expected_size {
        return Err(format!(
            "truncated or oversized download: received {} bytes, expected {}",
            len, expected_size
        ));
    }
    let mut hasher = Sha256Stream::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finish_hex();
    if digest != expected_sha256.to_ascii_lowercase() {
        return Err(format!(
            "SHA-256 mismatch: computed {}, expected {}",
            digest, expected_sha256
        ));
    }
    Ok(())
}

/// Tracks only files and directories created by this extraction. The guard never recursively deletes
/// a pre-existing tree, and create_new prevents an archive from overwriting another process's file.
struct ExtractionCleanup {
    root: PathBuf,
    root_existed: bool,
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
    armed: bool,
}

impl ExtractionCleanup {
    fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            root_existed: root.exists(),
            files: Vec::new(),
            dirs: Vec::new(),
            armed: true,
        }
    }

    fn track_file(&mut self, path: &Path) {
        self.files.push(path.to_path_buf());
    }

    fn track_dirs(&mut self, path: &Path) {
        self.dirs.extend(path.ancestors().take_while(|part| !part.exists()).map(|part| part.to_path_buf()));
    }

    fn finish(mut self) {
        self.armed = false;
    }
}

impl Drop for ExtractionCleanup {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for path in self.files.iter().rev() {
            if crate::download::reject_download_reparse_components(path).is_ok() {
                let _ = std::fs::remove_file(path);
            }
        }
        // ancestors() is deepest-first, so remove directories in that order, never recursively.
        for path in &self.dirs {
            if crate::download::reject_download_reparse_components(path).is_ok() {
                let _ = std::fs::remove_dir(path);
            }
        }
        if !self.root_existed && crate::download::reject_download_reparse_components(&self.root).is_ok() {
            let _ = std::fs::remove_dir(&self.root);
        }
    }
}

fn create_archive_dir(path: &Path, cleanup: &mut ExtractionCleanup) -> Result<(), String> {
    crate::download::reject_download_reparse_components(path)?;
    cleanup.track_dirs(path);
    std::fs::create_dir_all(path).map_err(|e| format!("cannot create dir {}: {e}", path.display()))?;
    crate::download::reject_download_reparse_components(path)?;
    Ok(())
}

fn validate_archive_target(root: &Path, target: &Path) -> Result<(), String> {
    crate::download::reject_download_reparse_components(target)?;
    if std::fs::symlink_metadata(target).is_ok() {
        let canonical = target.canonicalize().map_err(|e| format!("cannot canonicalize {}: {e}", target.display()))?;
        if !canonical.starts_with(root) {
            return Err(format!("archive target escapes the staging folder: {}", target.display()));
        }
    }
    if let Some(parent) = target.parent() {
        let canonical_parent = parent.canonicalize().map_err(|e| format!("cannot canonicalize {}: {e}", parent.display()))?;
        if !canonical_parent.starts_with(root) {
            return Err(format!("archive parent escapes the staging folder: {}", parent.display()));
        }
    }
    Ok(())
}

fn archive_entry_name_ok(name: &str) -> bool {
    if name.is_empty() || name.contains('\0') || !zip_entry_name_ok(name) {
        return false;
    }
    let normalized = name.replace('\\', "/");
    let trimmed = normalized.strip_suffix('/').unwrap_or(&normalized);
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.contains("//") || trimmed.contains(':') {
        return false;
    }
    !trimmed.split('/').any(|segment| segment.is_empty() || segment == "." || segment == "..")
}

fn archive_entry_is_special(external: u32) -> bool {
    let mode = (external >> 16) & 0xFFFF;
    let kind = mode & 0o170000;
    kind == 0o120000 // Unix symlink
        || (kind != 0 && kind != 0o100000 && kind != 0o040000) // device/fifo/socket/other special file
        || external & 0x0000_0400 != 0 // Windows reparse-point attribute
}

/// Extract every entry of the ZIP archive at `zip_path` into `dir`, streaming each entry from the
/// file straight to disk. Entry names, file types and canonical containment are checked before a
/// target is created. Decompressed reads are bounded by both remaining ceilings, and any error
/// removes everything created by this call. Returns forward-slash relative paths on success.
pub(crate) fn extract_zip_to_dir(zip_path: &Path, dir: &Path) -> Result<Vec<String>, String> {
    extract_zip_to_dir_with_limits(
        zip_path,
        dir,
        UPDATER_MAX_ENTRY_BYTES as u64,
        UPDATER_MAX_TOTAL_BYTES,
        UPDATER_MAX_ENTRIES,
    )
}

/// The limit-aware form used by managed runtimes, which have a smaller expanded-byte budget than the
/// engine updater. The limits are per entry, cumulative, and central-directory entry count.
pub(crate) fn extract_zip_to_dir_with_limits(
    zip_path: &Path,
    dir: &Path,
    max_entry_bytes: u64,
    max_total_bytes: u64,
    max_entries: usize,
) -> Result<Vec<String>, String> {
    let mut file = std::fs::File::open(zip_path).map_err(|e| format!("cannot open {}: {e}", zip_path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("cannot stat {}: {e}", zip_path.display()))?
        .len();
    let tail_len = std::cmp::min(file_len, 65_557) as usize;
    file.seek(SeekFrom::End(-(tail_len as i64)))
        .map_err(|e| format!("cannot seek {}: {e}", zip_path.display()))?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail)
        .map_err(|e| format!("cannot read the tail of {}: {e}", zip_path.display()))?;
    let eocd_at = tail
        .windows(4)
        .rposition(|w| w == [0x50, 0x4b, 0x05, 0x06])
        .ok_or("not a ZIP archive: no central directory found")?;
    let read_u32 = |bytes: &[u8], at: usize| -> Result<u32, String> {
        let slice = bytes
            .get(at..at + 4)
            .ok_or("bad central directory: truncated record")?;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    let read_u16 = |bytes: &[u8], at: usize| -> Result<u16, String> {
        let slice = bytes
            .get(at..at + 2)
            .ok_or("bad central directory: truncated record")?;
        Ok(u16::from_le_bytes([slice[0], slice[1]]))
    };
    let declared_entries = read_u16(&tail, eocd_at + 10)? as usize;
    if declared_entries > max_entries {
        return Err(format!("archive has too many entries: {}", max_entries));
    }
    let cd_size = read_u32(&tail, eocd_at + 12)? as u64;
    let cd_offset = read_u32(&tail, eocd_at + 16)? as u64;
    if cd_size > 64 * 1024 * 1024 {
        return Err("not a ZIP archive: the central directory is implausibly large".into());
    }
    file.seek(SeekFrom::Start(cd_offset))
        .map_err(|e| format!("cannot seek {}: {e}", zip_path.display()))?;
    let mut directory = vec![0u8; cd_size as usize];
    file.read_exact(&mut directory)
        .map_err(|e| format!("cannot read the central directory of {}: {e}", zip_path.display()))?;

    let mut cleanup = ExtractionCleanup::new(dir);
    create_archive_dir(dir, &mut cleanup)?;
    let root_canonical = dir.canonicalize().map_err(|e| format!("cannot canonicalize {}: {e}", dir.display()))?;
    let mut extracted = Vec::new();
    let mut total_out: u64 = 0;
    let mut entries_seen = 0usize;
    let mut cursor = 0usize;
    while cursor + 46 <= directory.len() && u32::from_le_bytes(directory[cursor..cursor + 4].try_into().unwrap_or([0; 4])) == 0x0201_4b50 {
        entries_seen += 1;
        if entries_seen > max_entries {
            return Err(format!("archive has too many entries: {}", max_entries));
        }
        let method = read_u16(&directory, cursor + 10)?;
        let compressed = read_u32(&directory, cursor + 20)? as u64;
        let expected_size = read_u32(&directory, cursor + 24)? as u64;
        let name_len = read_u16(&directory, cursor + 28)? as usize;
        let extra_len = read_u16(&directory, cursor + 30)? as usize;
        let comment_len = read_u16(&directory, cursor + 32)? as usize;
        let external = read_u32(&directory, cursor + 38)?;
        let local = read_u32(&directory, cursor + 42)? as u64;
        let name_bytes = directory
            .get(cursor + 46..cursor + 46 + name_len)
            .ok_or("bad central directory: truncated name")?;
        let name = String::from_utf8_lossy(name_bytes).replace('\\', "/");
        if !archive_entry_name_ok(&name) || archive_entry_is_special(external) {
            return Err(format!("refusing unsafe or special archive entry: {name}"));
        }
        let target = dir.join(&name);
        if name.ends_with('/') {
            create_archive_dir(&target, &mut cleanup)?;
            validate_archive_target(&root_canonical, &target)?;
            cursor += 46 + name_len + extra_len + comment_len;
            continue;
        }
        if std::fs::symlink_metadata(&target).is_ok() {
            return Err(format!("refusing to overwrite archive target: {name}"));
        }
        if let Some(parent) = target.parent() {
            create_archive_dir(parent, &mut cleanup)?;
        }
        validate_archive_target(&root_canonical, &target)?;

        file.seek(SeekFrom::Start(local))
            .map_err(|e| format!("cannot seek {}: {e}", zip_path.display()))?;
        let mut local_header = [0u8; 30];
        file.read_exact(&mut local_header)
            .map_err(|e| format!("cannot read the local header of {}: {e}", zip_path.display()))?;
        if &local_header[0..4] != b"PK\x03\x04" {
            return Err(format!("bad local header for archive entry: {name}"));
        }
        let local_name_len = u16::from_le_bytes([local_header[26], local_header[27]]) as usize;
        let local_extra_len = u16::from_le_bytes([local_header[28], local_header[29]]) as usize;
        let data_at = local + 30 + local_name_len as u64 + local_extra_len as u64;
        file.seek(SeekFrom::Start(data_at))
            .map_err(|e| format!("cannot seek {}: {e}", zip_path.display()))?;

        let source_reader = file.try_clone().map_err(|e| format!("cannot clone the archive handle: {e}"))?;
        // Stored entries stop at their record boundary. Deflated entries may read to the real archive
        // end; the decompressed Take below, not the header's compressed size, stops a bomb.
        let bound = if method == 8 {
            file_len.saturating_sub(data_at).saturating_add(1)
        } else {
            compressed
        };
        let mut input = Box::new(source_reader.take(bound)) as Box<dyn Read>;
        if method == 8 {
            input = Box::new(flate2::read::DeflateDecoder::new(input));
        } else if method != 0 {
            return Err(format!("unsupported compression method {} for archive entry: {}", method, name));
        }
        let mut output = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .map_err(|e| format!("cannot create {}: {e}", target.display()))?;
        cleanup.track_file(&target);
        let mut buf = [0u8; 65536];
        let mut written: u64 = 0;
        let mut copy_outcome: Result<(), String> = loop {
            let allowed = max_entry_bytes.saturating_sub(written).min(max_total_bytes.saturating_sub(total_out));
            let mut bounded = input.by_ref().take(allowed.saturating_add(1));
            match bounded.read(&mut buf) {
                Ok(0) => break Ok(()),
                Ok(n) => {
                    let next_written = written.saturating_add(n as u64);
                    let next_total = total_out.saturating_add(n as u64);
                    if next_written > max_entry_bytes {
                        break Err(format!("archive entry {} exceeds the {} byte ceiling", name, max_entry_bytes));
                    }
                    if next_total > max_total_bytes {
                        break Err(format!("archive expands past the {} byte total ceiling", max_total_bytes));
                    }
                    if let Err(e) = output.write_all(&buf[..n]) {
                        break Err(format!("cannot write {}: {e}", target.display()));
                    }
                    written = next_written;
                    total_out = next_total;
                }
                Err(e) => break Err(format!("failed to decompress archive entry {name}: {e}")),
            }
        };
        if copy_outcome.is_ok() && (written != expected_size || (method == 0 && written != compressed)) {
            copy_outcome = Err(format!("archive entry {name} has a truncated or inconsistent stream"));
        }
        drop(output);
        if let Err(reason) = copy_outcome {
            return Err(reason);
        }
        extracted.push(name);
        cursor += 46 + name_len + extra_len + comment_len;
    }
    cleanup.finish();
    Ok(extracted)
}

/// Parse the assets out of a GitHub release body (the `/releases/latest` response). Only the fields
/// this updater needs are kept: the name, the declared size, the optional SHA-256 and the download URL.
pub(crate) fn parse_release_assets(body: &Value) -> Vec<Asset> {
    let mut assets = Vec::new();
    if let Some(list) = body.get("assets").and_then(Value::as_array) {
        for item in list {
            let name = item.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            let size = item.get("size").and_then(Value::as_u64).unwrap_or(0);
            let sha256 = item.get("digest").and_then(Value::as_str)
                .or_else(|| item.get("sha256").and_then(Value::as_str))
                .map(|value| {
                    let value = value.trim();
                    value.strip_prefix("sha256:").unwrap_or(value).to_ascii_lowercase()
                });
            let url = item.get("browser_download_url").and_then(Value::as_str).unwrap_or("").to_string();
            assets.push(Asset { name, size, sha256, url });
        }
    }
    assets
}

/// The CUDA SDK version named in an asset filename, if it carries one (`...-win-cuda-12.4.zip` ->
/// `12.4`). None for the non-CUDA channels and for names that do not name a version.
pub(crate) fn cuda_version_of(name: &str) -> Option<String> {
    // The CUDA version is the trailing number pair after "win-cuda-".
    if let Some(after) = name.split("win-cuda-").last() {
        let rest = after.strip_suffix(".zip").unwrap_or(after);
        if rest.contains('.') {
            return Some(rest.to_string());
        }
    }
    None
}

/// The full update for one channel: resolve the release, download and validate the archive (and the
/// paired cudart bundle for the CUDA channel), stop the active engine (so its binary can be swapped
/// while it is not running), then stage, swap, smoke-check and roll back. Returns a status body the UI
/// can render. This is the entry point the API calls inside a `spawn_blocking` task.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn install_channel(
    exe_dir: &Path,
    channel: &str,
    running: Option<Running>,
    test_model: Option<&Path>,
) -> Result<Value, String> {
    // The progress slot resets to a clean `starting` state before any network call: a stale
    // `downloading` phase from an earlier boot must never be read as live traffic. Any failure
    // ends in `note_install_error`, so the phase and the exact reason always describe the run that
    // just happened - the button on the other end of the poll can always tell the truth.
    note_install_progress(channel, "starting", "", 0, 0);
    match install_channel_inner(exe_dir, channel, running, test_model) {
        Ok(value) => {
            note_install_progress(channel, "done", "", 0, 0);
            Ok(value)
        }
        Err(reason) => {
            note_install_error(channel, &reason);
            Err(reason)
        }
    }
}

#[cfg(test)]
#[allow(dead_code)]
fn install_channel_inner(
    exe_dir: &Path,
    channel: &str,
    running: Option<Running>,
    test_model: Option<&Path>,
) -> Result<Value, String> {
    if channel_source(channel).is_none() {
        return Err(format!("{} is not a cloud channel; it cannot be updated from GitHub", channel));
    }
    // The install generation this run stamps itself with, before the network is touched: the
    // delete door reads this axis to cancel an install whose delete landed mid-download.
    let my_gen = next_install_generation();
    // Download and validate first, while the engine may still be serving: a failed download should not
    // leave a running engine stopped for nothing. The archives stream to disk as `.part` files in the
    // engine folder, never into memory.
    let engine_root = crate::resolve_engine_dir(exe_dir);
    std::fs::create_dir_all(&engine_root).map_err(|e| format!("cannot create {}: {e}", engine_root.display()))?;
    let (main_zip, cudart_zip, digest_published) = download_channel_assets(channel, &engine_root)?;
    // The delete-during-install guard: the delete door may have landed while this download was
    // crossing the wire. A channel deleted on purpose is not re-created by an archive already in
    // flight - the download is discarded, the engine is never stopped for nothing, and the honest
    // reason reaches the progress slot through the failure path below.
    if install_deleted_under_it(channel, my_gen) {
        let _ = std::fs::remove_file(&main_zip);
        if let Some(path) = &cudart_zip {
            let _ = std::fs::remove_file(path);
        }
        return Err(format!(
            "the channel {channel} was deleted while this install was downloading; the download was discarded and nothing was extracted"
        ));
    }
    // Now stop the active engine, if any, via its Job Object so the binary can be swapped. The job
    // handle is closed, which ends the whole tree in one kernel call.
    let stopped = match running {
        Some(mut r) => {
            super::stop(&mut r);
            true
        }
        None => false,
    };
    note_install_progress(channel, "extracting", "", 0, 0);
    let outcome = apply_channel_zip(exe_dir, channel, &main_zip, cudart_zip.as_deref(), test_model)
        .map(|mut result| {
            result["stoppedEngine"] = serde_json::json!(stopped);
            // Stage 5A: the install says which guard carried the verification. A published SHA-256
            // was enforced; without one the byte count, the extraction and the smoke check did.
            result["digestVerified"] = serde_json::json!(digest_published);
            result
        });
    // The phase turns `done` or `failed` once, in the outer wrapper, so the failure it records
    // always carries the exact reason.
    // The staged archives are single-use: the install either promoted them or failed, and either way
    // their bytes must not linger next to the engine.
    let _ = std::fs::remove_file(&main_zip);
    if let Some(path) = &cudart_zip {
        let _ = std::fs::remove_file(path);
    }
    super::packs::invalidate_binary_identity_cache();
    outcome
}

/// A link, not a folder: a symlink or a junction (Windows reparse points, which `is_symlink` also
/// reports) carries its own identity, and `canonicalize` would follow it into whatever the link
/// names. Deleting through such a link would remove ANOTHER folder's contents while reporting the
/// channel as deleted, so the delete door refuses the link itself and the folder behind it stays
/// untouched. The check uses `symlink_metadata` - the one stat that does not follow the link - and
/// must run BEFORE any canonicalization.
fn is_link_at(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => meta.file_type().is_symlink(),
        // A path that cannot even be stat'ed is not a folder this door may delete; the caller's
        // own existence checks answer it.
        Err(_) => false,
    }
}

/// The one folder a delete may name: strictly the channel's OWN folder inside the resolved engine
/// root, one level down. Containment is checked, never assumed: the channel must be a known cloud
/// channel with a plain folder name (no separator, no dot-dot), the folder must exist, and its
/// resolved path must sit directly inside the engine root. The models tree, the engine root itself
/// and anything outside are unreachable through this door - a delete can never name them. A
/// symlink or junction standing where the channel folder should be is refused before it is ever
/// resolved: the link names somebody else's folder, and that folder is not this door's to remove.
pub(crate) fn channel_delete_root(exe_dir: &Path, channel: &str) -> Result<PathBuf, String> {
    if channel.is_empty() || channel.contains("..") || channel.contains('/') || channel.contains('\\') {
        return Err(format!("\"{channel}\" is not a plain channel folder name"));
    }
    if channel_source(channel).is_none() {
        return Err(format!("{channel} is not a cloud channel; only the updater's own channels can be deleted"));
    }
    let engine_root = crate::resolve_engine_dir(exe_dir);
    let root = engine_root.canonicalize().unwrap_or_else(|_| engine_root.clone());
    let raw = engine_root.join(channel);
    if is_link_at(&raw) {
        return Err(format!("the channel folder {channel} is a link to another folder; refusing to delete through a link - the folder behind it is not this door's to remove"));
    }
    let target = raw.canonicalize().map_err(|_| {
        format!("the channel folder {} does not exist on this disk; there is nothing to delete", raw.display())
    })?;
    // Strictly inside the engine root, exactly one level down: never the root itself, never a
    // sibling of the root, never a path that climbed out of it.
    if target == root || !target.starts_with(&root) || target.parent() != Some(root.as_path()) {
        return Err("refusing to delete a path that is not a direct channel folder inside the engine folder".into());
    }
    Ok(target)
}

/// A bounded retry around one operation: the operation runs again after a short pause while it
/// still fails, and the last failure is the answer when every attempt has spent itself. WHY: a
/// handle still in flight - this release's own engine-root scan, the shell indexer, an antivirus
/// sweep, or the teardown of a process just stopped - makes a single `remove_dir_all` fail with
/// ACCESS_DENIED (os error 5) on Windows even though the same call succeeds a few hundred
/// milliseconds later (measured 2026-12-19: the delete door failed at once after health and
/// succeeded after a settle). The delete flow runs right after the engine stops, exactly the
/// moment those handles exist, so one attempt turned a transient lock into a permanent refusal.
/// A persistent lock still fails honestly once the attempts are spent.
pub(crate) fn bounded_retry<F>(attempts: u32, mut op: F) -> std::io::Result<()>
where
    F: FnMut() -> std::io::Result<()>,
{
    let mut last = op();
    for _ in 1..attempts.max(1) {
        if last.is_ok() {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(400));
        last = op();
    }
    last
}

/// Delete one installed cloud channel: its own folder plus the updater's leftovers beside it
/// (`<channel>_prev` and `<channel>.staging`). Every path goes through `channel_delete_root`'s
/// containment check first; the engine tree is the only place a delete can ever land. The caller
/// stops the running engine BEFORE calling this, so no file is in use; the removal itself rides
/// the bounded retry above, because the stopped process's handles can still be closing.
pub(crate) fn delete_channel(exe_dir: &Path, channel: &str) -> Result<Value, String> {
    let target = channel_delete_root(exe_dir, channel)?;
    let engine_root = target.parent().ok_or_else(|| "the engine root could not be resolved".to_string())?;
    let mut removed: Vec<String> = Vec::new();
    bounded_retry(4, || std::fs::remove_dir_all(&target))
        .map_err(|e| format!("the channel folder could not be removed: {e}"))?;
    removed.push(target.display().to_string());
    // The updater's own leftovers beside the channel: the rollback copy and a crashed staging run.
    // Same containment discipline: one level down, plain names only, and the same link law as the
    // channel itself - a leftover that is a link is left alone, never resolved and removed.
    for sibling in [format!("{channel}_prev"), format!("{channel}.staging")] {
        let candidate = engine_root.join(sibling);
        if is_link_at(&candidate) {
            continue;
        }
        if let Ok(resolved) = candidate.canonicalize() {
            if resolved.starts_with(engine_root) && resolved.parent() == Some(engine_root) {
                if bounded_retry(4, || std::fs::remove_dir_all(&resolved)).is_ok() {
                    removed.push(resolved.display().to_string());
                }
            }
        }
    }
    // The delete stamp: any install whose download was still crossing the wire when this delete
    // landed stands down at its next checkpoint instead of re-extracting the folder that was just
    // removed on purpose. A reinstall started AFTER this delete is a later generation and is not
    // touched by the mark.
    note_channel_deleted(channel);
    super::packs::invalidate_binary_identity_cache();
    Ok(serde_json::json!({
        "ok": true,
        "channel": channel,
        "removed": removed,
        "note": "the channel folder and the updater's leftovers beside it were removed; the Models screen re-reads the channel census on its next paint",
    }))
}

/// The local part of an update: given already-downloaded-and-validated archive paths, stage them into
/// `<channel>/`, move the old tree to `<channel>_prev/`, run a smoke check and roll back on any
/// failure. This is the part that touches the disk and is pinned by the offline tests. The optional
/// cudart bundle is extracted on top of the main archive so its DLLs sit beside `llama-server.exe`.
pub(crate) fn apply_channel_zip(
    exe_dir: &Path,
    channel: &str,
    main_zip: &Path,
    cudart_zip: Option<&Path>,
    test_model: Option<&Path>,
) -> Result<Value, String> {
    // Channels live in the resolved engine folder: portable beside the executable when it is
    // writable, LOCALAPPDATA otherwise, so a read-only Release install can still update.
    let engine_root = crate::resolve_engine_dir(exe_dir);
    let channel_dir = engine_root.join(channel);
    let prev_dir = engine_root.join(format!("{channel}_prev"));
    let staging_dir = engine_root.join(format!("{channel}.staging"));
    // Any install, promotion, or rollback can replace the active executable.
    super::packs::invalidate_binary_identity_cache();

    // Stage into a scratch directory first: if extraction fails, nothing in the live channel is touched.
    crate::download::reject_download_reparse_components(&staging_dir)?;
    std::fs::create_dir_all(&staging_dir).map_err(|e| format!("cannot create staging {}: {e}", staging_dir.display()))?;
    let extracted = (|| -> Result<Vec<String>, String> {
        let mut entries = extract_zip_to_dir(main_zip, &staging_dir).map_err(|e| format!("extract failed: {e}"))?;
        if !entries.iter().any(|name| name == "llama-server.exe") {
            return Err("the archive does not contain llama-server.exe".into());
        }
        // Overlay the cudart DLLs onto the same folder so the runtime sits beside the server binary.
        if let Some(cudart) = cudart_zip {
            let extra = extract_zip_to_dir(cudart, &staging_dir).map_err(|e| format!("cudart extract failed: {e}"))?;
            entries.extend(extra);
            // RISK-001: the runtime must sit beside llama-server.exe whatever nesting the archive
            // carries. A cudart bundle that nests its payload under a subfolder would otherwise leave
            // the DLLs beside themselves while the server dies on a missing DLL at the smoke check.
            hoist_nested_dlls(&staging_dir);
        }
        Ok(entries)
    })();
    let entries = match extracted {
        Ok(entries) => entries,
        Err(reason) => {
            if crate::download::reject_download_reparse_components(&staging_dir).is_ok() {
                let _ = std::fs::remove_dir_all(&staging_dir);
            }
            return Err(reason);
        }
    };

    // Move the old tree aside so it can be restored if the smoke check fails.
    let had_previous = channel_dir.exists();
    if had_previous {
        std::fs::remove_dir_all(&prev_dir).ok();
        std::fs::rename(&channel_dir, &prev_dir).map_err(|e| format!("cannot move old channel to prev: {e}"))?;
    }
    // Promote the staged tree into the live channel. A failure here must never strand the person
    // without a channel: the old tree sits in prev, so it goes back before the error is answered.
    promote_staged(&staging_dir, &channel_dir, &prev_dir, had_previous)?;

    // Smoke check the freshly installed binary. Any failure rolls back to the previous tree.
    let smoke = smoke_check(&channel_dir, test_model);
    if let Err(reason) = smoke {
        // Roll back: restore the previous tree and drop the failed one.
        std::fs::remove_dir_all(&channel_dir).ok();
        if had_previous {
            std::fs::rename(&prev_dir, &channel_dir).map_err(|e| format!("rollback failed: {e}"))?;
        }
        return Err(format!("smoke check failed, rolled back to previous channel: {reason}"));
    }

    // The new channel verified: drop the previous tree so it does not linger.
    if had_previous {
        std::fs::remove_dir_all(&prev_dir).ok();
    }
    Ok(serde_json::json!({
        "ok": true,
        "channel": channel,
        "entries": entries,
        "note": "the channel was updated and its smoke check passed"
    }))
}

/// Move the staged tree into the live channel path, restoring the previous tree when the move
/// fails. WHY the restore exists: the swap above already moved the old channel to prev, so a bare
/// rename failure would leave the person with no channel folder at all and the only good copy
/// sitting in prev where no reader looks. A rollback that fails on its own reports both failures,
/// so the sentence names the whole chain instead of hiding the second half.
fn promote_staged(staging: &Path, channel: &Path, prev: &Path, had_previous: bool) -> Result<(), String> {
    if let Err(e) = std::fs::rename(staging, channel) {
        if had_previous {
            if let Err(rb) = std::fs::rename(prev, channel) {
                return Err(format!(
                    "cannot promote the staged channel: {e}; the rollback of the previous tree to the channel folder also failed: {rb}"
                ));
            }
        }
        return Err(format!("cannot promote the staged channel: {e}"));
    }
    Ok(())
}

/// Lift DLLs out of nested folders after a cudart overlay, so the runtime always sits beside
/// llama-server.exe. Files already at the root are never moved; a nested name that collides with a
/// root file keeps the root copy, which is the one the server binary loads anyway. Only DLLs ride
/// the lift, and a symlinked folder is never descended into: the tree under it belongs to whoever
/// linked it, not to this channel.
pub(crate) fn hoist_nested_dlls(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut nested: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let is_link = entry.file_type().map(|t| t.is_symlink()).unwrap_or(false);
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        if is_dir && !is_link {
            collect_dlls(&entry.path(), &mut nested);
        }
    }
    for source in nested {
        let Some(name) = source.file_name() else { continue };
        let target = dir.join(name);
        if target.exists() {
            let _ = std::fs::remove_file(&source);
            continue;
        }
        let _ = std::fs::rename(&source, &target);
    }
}

/// Every DLL under one folder at any depth, in directory order.
fn collect_dlls(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let is_link = entry.file_type().map(|t| t.is_symlink()).unwrap_or(false);
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        if is_dir && !is_link {
            collect_dlls(&entry.path(), out);
            continue;
        }
        if is_link {
            continue;
        }
        let is_dll = entry
            .path()
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("dll"))
            .unwrap_or(false);
        if is_dll {
            out.push(entry.path());
        }
    }
}

/// The smoke check for a freshly installed channel. With a test model it starts the server, waits for
/// `/health` and generates one token; without one it runs the binary's `--help` page as a startup
/// check. Either way, a binary that does not come up is a failure.
pub(crate) fn smoke_check(channel_dir: &Path, test_model: Option<&Path>) -> Result<(), String> {
    let exe = channel_dir.join("llama-server.exe");
    if !exe.is_file() {
        return Err(format!("{} is missing after install", exe.display()));
    }
    match test_model {
        Some(model) => smoke_check_with_model(&exe, &model),
        None => smoke_check_help(&exe),
    }
}

/// The startup check: the binary must print its help page, or - when it prints none - its version.
/// Either page proves the binary runs on this machine with the DLLs beside it, which is exactly what
/// the check is for; a dummy or broken binary prints neither and fails here, triggering the rollback.
fn smoke_check_help(exe: &Path) -> Result<(), String> {
    let help = moe_plan::probe_help(exe);
    if !help.trim().is_empty() {
        return Ok(());
    }
    let version = version_output(exe);
    if !version.trim().is_empty() {
        return Ok(());
    }
    Err(format!("{} did not print its help page or its version", exe.display()))
}

/// The version page a binary prints for `--version`, read with the same care as the help probe: the
/// output is redirected to a temp file (a full pipe buffer would deadlock the child while this thread
/// waits for it), the wait is bounded, and a child that hangs is ended rather than allowed to park
/// the updater. An empty answer means the binary printed no page at all.
pub(crate) fn version_output(exe: &Path) -> String {
    let (_guard, out) = match moe_plan::TempProbePath::create("version") {
        Ok(pair) => pair,
        Err(_) => return String::new(),
    };
    #[cfg(windows)]
    {
        let parent: Vec<(String, String)> = std::env::vars().collect();
        let env = match crate::win::build_filtered_env_for_command(&parent, &[], &exe.to_string_lossy()) {
            Ok(env) => env,
            Err(_) => {
                drop(out);
                return String::new();
            }
        };
        let args = vec![String::from("--version")];
        let mut child = match crate::win::spawn_job_child(
            exe,
            &args,
            None,
            &env,
            crate::win::JobStdio::Null,
            crate::win::JobStdio::File(out),
            crate::win::JobStdio::Null,
        ) {
            Ok(child) => child,
            Err(_) => return String::new(),
        };
        let wait = moe_plan::wait_for_probe(&mut child, std::time::Duration::from_secs(5));
        drop(child);
        let bytes = if wait == moe_plan::ProbeWait::Exited {
            std::fs::read(_guard.path()).unwrap_or_default()
        } else {
            Vec::new()
        };
        return moe_plan::probe_output(wait, bytes);
    }
    #[cfg(not(windows))]
    {
        let mut command = std::process::Command::new(exe);
        command
            .arg("--version")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(out))
            .stderr(std::process::Stdio::null());
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(_) => {
                drop(command);
                return String::new();
            }
        };
        let wait = moe_plan::wait_for_probe(&mut child, std::time::Duration::from_secs(5));
        drop(command);
        drop(child);
        let bytes = if wait == moe_plan::ProbeWait::Exited {
            std::fs::read(_guard.path()).unwrap_or_default()
        } else {
            Vec::new()
        };
        moe_plan::probe_output(wait, bytes)
    }
}

/// The live check: start the server on a free port with the test model, wait for `/health`, generate
/// one token, then end the process. A timeout at every step keeps a hung binary from parking the
/// updater forever.
#[cfg(target_os = "windows")]
fn open_smoke_null_sink() -> Result<std::fs::File, String> {
    std::fs::OpenOptions::new()
        .write(true)
        .open("NUL")
        .map_err(|e| format!("could not open NUL sink for the smoke check: {e}"))
}

#[cfg(not(target_os = "windows"))]
struct SmokeChildGuard(std::process::Child);

#[cfg(not(target_os = "windows"))]
impl SmokeChildGuard {
    fn try_wait(&mut self) -> Result<Option<i32>, String> {
        self.0
            .try_wait()
            .map(|opt| opt.map(|status| status.code().unwrap_or(-1)))
            .map_err(|e| e.to_string())
    }

    fn kill(&mut self) -> Result<(), String> {
        let _ = self.0.kill();
        let _ = self.0.wait();
        Ok(())
    }
}

#[cfg(not(target_os = "windows"))]
impl Drop for SmokeChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn smoke_check_with_model(exe: &Path, model: &Path) -> Result<(), String> {
    let port = claim_engine_port();
    let args = vec![
        String::from("--port"),
        port.to_string(),
        String::from("--host"),
        String::from("127.0.0.1"),
        String::from("--model"),
        model.display().to_string(),
        String::from("--no-api-key"),
    ];
    #[cfg(target_os = "windows")]
    let mut child = {
        let parent: Vec<(String, String)> = std::env::vars().collect();
        let env = crate::win::build_engine_env_for_command(&parent, &exe.to_string_lossy())
            .map_err(|e| format!("could not build environment for the smoke check: {e}"))?;
        let out_sink = open_smoke_null_sink()?;
        let err_sink = open_smoke_null_sink()?;
        crate::win::spawn_job_child(
            exe,
            &args,
            None,
            &env,
            crate::win::JobStdio::Null,
            crate::win::JobStdio::File(out_sink),
            crate::win::JobStdio::File(err_sink),
        )
        .map_err(|e| format!("could not start the engine for the smoke check: {e}"))?
    };
    #[cfg(not(target_os = "windows"))]
    let mut child = SmokeChildGuard(
        std::process::Command::new(exe)
            .args(&args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("could not start the engine for the smoke check: {e}"))?,
    );
    let base = format!("http://127.0.0.1:{port}/");
    let client = match reqwest::blocking::Client::builder()
        .no_proxy()
        .connect_timeout(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(900))
        .build()
    {
        Ok(client) => client,
        Err(e) => {
            let _ = child.kill();
            return Err(format!("could not construct smoke-check HTTP client: {e}"));
        }
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let mut healthy = false;
    while std::time::Instant::now() < deadline {
        if let Ok(Some(code)) = child.try_wait() {
            let _ = child.kill();
            return Err(format!("the engine exited during the smoke check (exit code {code})"));
        }
        match client.get(format!("{base}health")).send() {
            Ok(resp) if resp.status().as_u16() == 200 => {
                healthy = true;
                break;
            }
            _ => std::thread::sleep(std::time::Duration::from_millis(250)),
        }
    }
    if !healthy {
        let _ = child.kill();
        return Err("the engine did not become healthy within 30 s".into());
    }
    // One token, to prove the model actually loaded and can generate.
    let body = serde_json::json!({
        "model": "smoke",
        "messages": [{"role": "user", "content": "one"}],
        "max_tokens": 1
    });
    match client.post(format!("{base}v1/chat/completions")).json(&body).send() {
        Ok(resp) if resp.status().as_u16() == 200 => {}
        _ => {
            let _ = child.kill();
            return Err("the one-token generation failed".into());
        }
    }
    let _ = child.kill();
    Ok(())
}

#[cfg(all(test, target_os = "windows"))]
mod smoke_job_isolation_tests {
    use super::*;

    #[test]
    fn nul_sink_works_with_spawn_job_child() {
        let parent: Vec<(String, String)> = std::env::vars().collect();
        let env = crate::win::build_engine_env_for_command(&parent, "cmd.exe").expect("env");
        let cmd_exe = crate::process_runner::resolve_windows_program(Path::new("cmd.exe"), &env);
        let out_sink = open_smoke_null_sink().expect("stdout NUL sink");
        let err_sink = open_smoke_null_sink().expect("stderr NUL sink");
        let mut child = crate::win::spawn_job_child(
            &cmd_exe,
            &[String::from("/c"), String::from("echo smoke-ok")],
            None,
            &env,
            crate::win::JobStdio::Null,
            crate::win::JobStdio::File(out_sink),
            crate::win::JobStdio::File(err_sink),
        )
        .expect("spawn_job_child with NUL sinks");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut exit_code = None;
        while std::time::Instant::now() < deadline {
            if let Some(code) = child.try_wait().expect("try_wait") {
                exit_code = Some(code);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        let _ = child.kill();
        assert_eq!(exit_code, Some(0));
    }
}

/// The cudart bundle that pairs with a main CUDA archive: it carries the same CUDA version and arch,
/// so it is matched on the `win-cuda-<version>-<arch>` tail that both names share. None when the release
/// has no such bundle (the non-CUDA channels never do).
pub(crate) fn paired_cudart<'a>(assets: &'a [Asset], main_name: &str) -> Option<&'a Asset> {
    // The shared tail is everything after "win-cuda-" in the main name, e.g. "12.4-x64.zip".
    let tail = main_name.split("win-cuda-").last()?;
    assets.iter().find(|a| a.name.starts_with("cudart-") && a.name.ends_with(tail))
}

/// The SHA-256 to enforce for one asset: the release's own digest when published, otherwise a
/// `.sha256` sidecar asset when one is published beside it, otherwise `None`. Current GitHub responses
/// use `digest: "sha256:..."`; parse_release_assets normalizes that field and accepts the older
/// `sha256` spelling too. A response with neither form returns None, and callers that require an
/// authenticated download refuse it rather than weakening the verification boundary.
pub(crate) fn resolve_digest(assets: &[Asset], asset: &Asset) -> Result<Option<String>, String> {
    if let Some(digest) = asset.sha256.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(Some(digest.to_ascii_lowercase()));
    }
    let sidecar_name = format!("{}.sha256", asset.name);
    if let Some(sidecar) = assets.iter().find(|a| a.name == sidecar_name) {
        return fetch_sidecar_digest(sidecar).map(Some);
    }
    Ok(None)
}

/// Read the digest out of a `.sha256` sidecar asset. The sidecar is a tiny text file; the first
/// whitespace-delimited token is taken as the digest, in the usual "hash  filename" format.
fn fetch_sidecar_digest(sidecar: &Asset) -> Result<String, String> {
    let safe_url = crate::net_guards::SafeUrl::parse_https(&sidecar.url)?;
    let resp = http_client()?
        .get(safe_url.as_str())
        .send()
        .map_err(|e| format!("could not download {}: {e}", sidecar.name))?;
    if !resp.status().is_success() {
        return Err(format!("sidecar {} failed with {}", sidecar.name, resp.status()));
    }
    let raw = crate::net_guards::bounded_io::read_to_vec_capped(resp, 64 * 1024)
        .map_err(|e| format!("could not read {}: {e}", sidecar.name))?;
    let text = String::from_utf8(raw)
        .map_err(|e| format!("sidecar {} is not UTF-8: {e}", sidecar.name))?;
    let token = text
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if token.len() != 64 || !token.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("sidecar {} does not name a SHA-256", sidecar.name));
    }
    Ok(token)
}

/// Download the archives for a channel from GitHub into `dest_dir`, streaming each one to a `.part`
/// file and validating the byte count and SHA-256 before returning. Returns the main archive path,
/// the paired cudart bundle path for the CUDA channel, and whether the release published a SHA-256
/// for the main archive (the install response reports which guard carried the verification). The
/// cudart is skipped only when both its hash and CUDA SDK version are published and match the
/// target; when a response publishes no digest it is always fetched, so the CUDA runtime DLLs land
/// beside the server binary.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn download_channel_assets(channel: &str, dest_dir: &Path) -> Result<(std::path::PathBuf, Option<std::path::PathBuf>, bool), String> {
    let source = channel_source(channel).ok_or(format!("{} is not a cloud channel", channel))?;
    note_install_progress(channel, "resolving", "", 0, 0);
    // The release list, newest first, prereleases included: the Windows nightlies of ggml-org/
    // llama.cpp live in prereleases, and `/releases/latest` skips them.
    let releases = fetch_release_list(source.repo)?;
    let (release, assets) = pick_release(&releases, channel)
        .ok_or_else(|| format!("none of the newest 15 {} releases ships an installable Windows x64 archive for {}", source.repo, channel))?;
    let tag = release.get("tag_name").and_then(Value::as_str).unwrap_or("").to_string();
    note_install_progress(channel, "resolving", &tag, 0, 0);
    let main = pick_asset(&assets, channel)
        .ok_or_else(|| format!("no installable archive found in the {} release for {}", source.repo, channel))?;
    let main_digest = resolve_digest(&assets, &main)?;
    let digest_published = main_digest.is_some();
    note_install_progress(channel, "downloading", &main.name, 0, main.size);
    let main_path = download_asset(channel, &main, dest_dir, main_digest.as_deref())?;
    // The cudart archive is a separate, much larger download. The CUDA channel needs the matching
    // pair (the same CUDA version tag on both names, e.g. `...-win-cuda-12.4-x64.zip` beside
    // `cudart-llama-bin-win-cuda-12.4-x64.zip`): without the pair's DLLs the smoke check dies on a
    // missing DLL, so a release whose main archive has no pair is a named failure, not a silent
    // install of a binary that cannot start. The bundle is skipped only when it is already
    // verified (hash and CUDA SDK version both published and matching); otherwise it is fetched.
    let cudart_path = if source.has_cudart {
        match paired_cudart(&assets, &main.name) {
            Some(cudart) => {
                let target_sha = main_digest.clone().unwrap_or_default();
                let target_cuda = cuda_version_of(&main.name).unwrap_or_default();
                if cudart_should_skip(cudart.sha256.as_deref().unwrap_or(""), &cuda_version_of(&cudart.name).unwrap_or_default(), &target_sha, &target_cuda) {
                    None
                } else {
                    note_install_progress(channel, "downloading", &cudart.name, 0, cudart.size);
                    let cudart_digest = resolve_digest(&assets, &cudart)?;
                    Some(download_asset(channel, &cudart, dest_dir, cudart_digest.as_deref())?)
                }
            }
            None => {
                let _ = std::fs::remove_file(&main_path);
                return Err(format!(
                    "the {} release names {} but no paired cudart archive with the same CUDA version tag; the CUDA runtime DLLs cannot be placed beside llama-server.exe",
                    if tag.is_empty() { "newest".to_string() } else { tag.clone() },
                    main.name
                ));
            }
        }
    } else {
        None
    };
    Ok((main_path, cudart_path, digest_published))
}

/// Fetch the newest release bodies for a repository from GitHub. WHY the list door and not
/// `/releases/latest`: that endpoint skips prereleases, and ggml-org/llama.cpp publishes its
/// Windows nightly binaries (`llama-bNNNNN-bin-win-*.zip`) as prereleases - so the "latest"
/// endpoint answers a release this channel cannot install from, the asset pick comes up empty and
/// the install dies on "no installable archive found". The list carries prereleases too, newest
/// first, and `pick_release` walks it for the first release that really ships a Windows x64 build.
pub(crate) fn fetch_release_list(repo: &str) -> Result<Vec<Value>, String> {
    let url = format!("https://api.github.com/repos/{repo}/releases?per_page=15");
    let safe_url = crate::net_guards::SafeUrl::parse_https(&url)?;
    let client = http_client()?;
    let resp = client
        .get(safe_url.as_str())
        .header("user-agent", USER_AGENT)
        .send()
        .map_err(|e| format!("could not reach GitHub for {repo}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GitHub returned {} for {repo}", resp.status()));
    }
    let raw = crate::net_guards::bounded_io::read_to_vec_capped(resp, 16 * 1024 * 1024)
        .map_err(|e| format!("the release list for {repo} could not be read: {e}"))?;
    let body: Value = serde_json::from_slice(&raw)
        .map_err(|e| format!("the release list for {repo} is not JSON: {e}"))?;
    match body.as_array() {
        Some(list) => Ok(list.clone()),
        None => Err(format!("the release list for {repo} is not a JSON array")),
    }
}

/// Whether one release body can supply this channel: not a draft, and it carries an asset the
/// channel can install. For the Windows channels the asset must name the channel's own marker and
/// the `x64` architecture, which is exactly the shape ggml-org/llama.cpp gives its nightly
/// Windows binaries.
fn release_serves_channel(release: &Value, channel: &str) -> Option<Vec<Asset>> {
    if release.get("draft").and_then(Value::as_bool).unwrap_or(false) {
        return None;
    }
    let assets = parse_release_assets(release);
    let source = channel_source(channel)?;
    if source.asset_marker.is_empty() {
        return pick_asset(&assets, channel).map(|_| assets);
    }
    let serves = assets.iter().any(|a| {
        a.name.contains(source.asset_marker)
            && a.name.ends_with(".zip")
            && !a.name.starts_with("cudart-")
            && a.name.contains("x64")
    });
    if serves { Some(assets) } else { None }
}

/// The newest release in the list (GitHub answers newest first) that ships this channel's Windows
/// x64 binaries, with its parsed assets. Prereleases are welcome: the llama.cpp nightlies are all
/// prereleases, and skipping them was the bug this resolution retires.
pub(crate) fn pick_release(releases: &[Value], channel: &str) -> Option<(Value, Vec<Asset>)> {
    for release in releases {
        if let Some(assets) = release_serves_channel(release, channel) {
            return Some((release.clone(), assets));
        }
    }
    None
}

/// Download one asset, streaming the body straight to a `.part` file while the SHA-256 is computed
/// incrementally - the archive is never buffered in memory. The download is cut the moment more bytes
/// arrive than the declared size (or the Content-Length when GitHub reports no size), the received
/// count is then compared against the declared size exactly, and the digest is enforced when one is
/// known. The `.part` file is removed on any error; on success it is renamed to the asset name and
/// that path is returned.
pub(crate) fn download_asset(channel: &str, asset: &Asset, dest_dir: &Path, expected_sha256: Option<&str>) -> Result<std::path::PathBuf, String> {
    if asset.name.contains('/') || asset.name.contains('\\') || !crate::download::download_file_name_ok(&asset.name) {
        return Err(format!("refusing unsafe release asset name: {}", asset.name));
    }
    let final_path = dest_dir.join(&asset.name);
    crate::download::prepare_download_target(dest_dir, &final_path, true)?;
    let (part, file) = crate::compat::create_unique_temp_file(dest_dir, &format!("{}.part", asset.name))
        .map_err(|e| format!("cannot create a unique download fragment for {}: {e}", asset.name))?;
    match download_asset_inner(channel, asset, &part, expected_sha256, file) {
        Ok(()) => {
            if let Err(e) = crate::download::prepare_download_target(dest_dir, &final_path, true) {
                let _ = std::fs::remove_file(&part);
                return Err(e);
            }
            let (rename_result, _) = crate::compat::rename_over(&part, &final_path);
            if let Err(err) = rename_result {
                let _ = std::fs::remove_file(&part);
                return Err(format!("cannot stage {}: {err}", final_path.display()));
            }
            Ok(final_path)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            Err(e)
        }
    }
}

fn download_asset_inner(channel: &str, asset: &Asset, part: &Path, expected_sha256: Option<&str>, mut file: std::fs::File) -> Result<(), String> {
    let expected = expected_sha256
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("{} has no published SHA-256; refusing an unverified update", asset.name))?;
    let safe_url = crate::net_guards::SafeUrl::parse_https(&asset.url)?;
    let client = http_client()?;
    let mut resp = client
        .get(safe_url.as_str())
        .send()
        .map_err(|e| format!("could not download {}: {e}", asset.name))?;
    if !resp.status().is_success() {
        return Err(format!("download of {} failed with {}", asset.name, resp.status()));
    }
    // The ceiling: the declared size when GitHub reports one, otherwise the Content-Length header.
    // A stream that grows past it is cut immediately instead of filling the disk.
    let ceiling = if asset.size > 0 { Some(asset.size) } else { resp.content_length() };
    let total = ceiling.unwrap_or(0);
    note_install_progress(channel, "downloading", &asset.name, 0, total);
    let mut hasher = Sha256Stream::new();
    let mut received: u64 = 0;
    let mut buf = [0u8; 65536];
    // The blocking response is an io::Read; the loop reads bounded chunks so a stream that grows
    // past the ceiling is cut after one chunk instead of filling the disk.
    let effective_ceiling = ceiling.unwrap_or(4 * 1024 * 1024 * 1024);
    loop {
        let n = Read::read(&mut resp, &mut buf)
            .map_err(|e| format!("could not read the body of {}: {e}", asset.name))?;
        if n == 0 {
            break;
        }
        received = received
            .checked_add(n as u64)
            .ok_or_else(|| format!("{} size counter overflowed; the download is aborted", asset.name))?;
        if received > effective_ceiling {
            return Err(format!(
                "{} exceeded its declared {} bytes; the download is aborted",
                asset.name, effective_ceiling
            ));
        }
        // The progress the Models screen paints: the bytes this asset has on disk against its
        // declared total. One lock per 64 KiB chunk costs nothing beside the write itself.
        note_install_progress(channel, "downloading", &asset.name, received, total);
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n]).map_err(|e| format!("cannot write {}: {e}", part.display()))?;
    }
    drop(file);
    if asset.size > 0 && received != asset.size {
        return Err(format!(
            "truncated or oversized download: received {} bytes, expected {}",
            received, asset.size
        ));
    }
    {
        let digest = hasher.finish_hex();
        if digest != expected.to_ascii_lowercase() {
            return Err(format!(
                "SHA-256 mismatch for {}: computed {}, expected {}",
                asset.name, digest, expected
            ));
        }
    }
    Ok(())
}

/// The status body for the Models screen: which channels are installed, the routing mode, the manual
/// channel, and whether the legacy binary is present. This is read-only and never touches the network.
pub(crate) fn channel_status(exe_dir: &Path, data_dir: &Path) -> Value {
    serde_json::json!({
        "channels": ENGINE_CHANNELS.iter().map(|ch| serde_json::json!({
            "channel": ch,
            "installed": channel_exe(exe_dir, ch).is_some()
        })).collect::<Vec<_>>(),
        "legacyInstalled": legacy_engine_exe(exe_dir).is_some(),
        // Release recovery: the broad disk scan answers true whenever ANY valid llama-server.exe sits
        // under an engine root this release may read - a staged subfolder, the data folder, the
        // UnStrata folders - even with no channel layout and no install manifest. The Models screen
        // reads this so the download banner never stands over a disk that already carries the binary.
        "diskInstalled": super::any_llama_server_on_disk(exe_dir, data_dir).is_some(),
        "routeMode": engine_route_mode(data_dir),
        "manualChannel": manual_engine_channel(data_dir),
        // Stage 8: the custom channel's binary path. `customPath` is the stored string (empty when
        // none), `customInstalled` says whether it names a file this launch could really raise.
        "customPath": read_json(&data_dir.join("ui_prefs.json"))["customEnginePath"].as_str().unwrap_or(""),
        "customInstalled": super::custom_engine_path(data_dir).is_some(),
        "cudaAvailable": hardware::cuda_available(),
        "vramMib": hardware::gpu_vram_mib(),
        // The channel the auto router would pick for a standard model on this machine, so the screen can
        // offer to install it before any model is loaded.
        "defaultChannel": super::default_channel_with_presence(
            hardware::cuda_available(),
            hardware::gpu_vram_mib(),
            hardware::gpu_present(),
        )
    })
}

#[cfg(test)]
/// Build a minimal one-entry stored ZIP (method 0) around `name` -> `payload`, mirroring the
/// fixture shape in api/extract so the updater's extractor and that reader agree on the layout.
/// Shared by the updater's own tests and the bootstrap tests, so both sides exercise the same
/// archive layout.
pub(crate) fn one_entry_zip(name: &str, payload: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let label = name.as_bytes();
    out.extend_from_slice(b"PK\x03\x04");
    out.extend_from_slice(&[20, 0]);
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&[0, 0]); // method 0 = stored
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(label.len() as u16).to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(label);
    out.extend_from_slice(payload);

    let central_at = out.len() as u32;
    out.extend_from_slice(b"PK\x01\x02");
    out.extend_from_slice(&[20, 0]);
    out.extend_from_slice(&[20, 0]);
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&[0, 0]); // method 0 = stored
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(label.len() as u16).to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&[0, 0]); // internal file attributes (2 bytes)
    out.extend_from_slice(&[0, 0, 0, 0]); // external file attributes (4 bytes)
    out.extend_from_slice(&0u32.to_le_bytes()); // local header offset (4 bytes)
    out.extend_from_slice(label);

    let central_len = (out.len() as u32) - central_at;
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&[1, 0, 1, 0]);
    out.extend_from_slice(&central_len.to_le_bytes());
    out.extend_from_slice(&central_at.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A temp root that is unique per test. cargo test runs the tests on parallel threads, so a
    /// shared directory would let one test wipe another's files mid-flight. Each call gets its own
    /// subdirectory (process id + a monotonically increasing counter) and only that directory is
    /// wiped, never the shared base.
    static TEST_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    fn temp_root() -> PathBuf {
        let base = std::env::temp_dir().join("unstrata-updater");
        let n = TEST_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = base.join(format!("{}-{}", std::process::id(), n));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn two_entry_zip(first_name: &str, first_payload: &[u8], second_name: &str, second_payload: &[u8]) -> Vec<u8> {
        let first = one_entry_zip(first_name, first_payload);
        let second = one_entry_zip(second_name, second_payload);
        let first_central = first.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        let second_central = second.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        let first_eocd = first.len() - 22;
        let second_eocd = second.len() - 22;
        let mut out = first[..first_central].to_vec();
        let second_local_offset = out.len() as u32;
        out.extend_from_slice(&second[..second_central]);
        let central_offset = out.len() as u32;
        let first_directory = &first[first_central..first_eocd];
        let mut second_directory = second[second_central..second_eocd].to_vec();
        second_directory[42..46].copy_from_slice(&second_local_offset.to_le_bytes());
        let directory_size = (first_directory.len() + second_directory.len()) as u32;
        out.extend_from_slice(first_directory);
        out.extend_from_slice(&second_directory);
        let mut eocd = first[first_eocd..].to_vec();
        eocd[8..10].copy_from_slice(&2u16.to_le_bytes());
        eocd[10..12].copy_from_slice(&2u16.to_le_bytes());
        eocd[12..16].copy_from_slice(&directory_size.to_le_bytes());
        eocd[16..20].copy_from_slice(&central_offset.to_le_bytes());
        out.extend_from_slice(&eocd);
        out
    }

    fn set_archive_entry_count(zip: &mut [u8], count: u16) {
        let eocd = zip.len() - 22;
        zip[eocd + 8..eocd + 10].copy_from_slice(&count.to_le_bytes());
        zip[eocd + 10..eocd + 12].copy_from_slice(&count.to_le_bytes());
    }

    /// A routing profile with the planner fields left at their neutral defaults: the channel router
    /// only reads the architecture, quant, and MTP/PLE flags, so the rest is irrelevant to these checks.
    fn test_profile(arch: &str, quant: &str, has_mtp: bool, has_ple: bool) -> ModelProfile {
        ModelProfile {
            arch: arch.into(),
            quant: quant.into(),
            has_mtp,
            has_ple,
            has_experts: false,
            family: String::new(),
            thinking_kind: "none".into(),
            thinking_levels: Vec::new(),
            loop_kind: "none".into(),
            loop_fixed: None,
            loop_passes_max: 0,
            total_layers: 0,
            loop_start: 0,
            loop_end: 0,
            parameter_count: 0,
            size_class: "large".into(),
        }
    }

    #[test]
    fn the_smart_router_pins_the_channel_choice() {
        // PrismML: a PTQ1_0 quant goes to prism-ml regardless of the GPU.
        let profile = test_profile("qwen4exp", "PTQ1_0", false, false);
        assert_eq!(target_channel(&profile, true, 8192), "prism-ml", "a PTQ1_0 model routes to prism-ml even with CUDA");
        // A PQ2_0 quant also goes to prism-ml.
        let profile = test_profile("inkling", "PQ2_0", false, false);
        assert_eq!(target_channel(&profile, true, 8192), "prism-ml", "a PQ2_0 model routes to prism-ml");
        // An MTP head routes to prism-ml.
        let profile = test_profile("dory", "Q4_0", true, false);
        assert_eq!(target_channel(&profile, true, 8192), "prism-ml", "an MTP model routes to prism-ml");
        // A standard model with CUDA goes to upstream-cuda.
        let profile = test_profile("qwen4exp", "Q4_0", false, false);
        assert_eq!(target_channel(&profile, true, 8192), "upstream-cuda", "a standard model with CUDA routes to upstream-cuda");
        // A standard model without CUDA but with a GPU goes to upstream-vulkan.
        assert_eq!(target_channel(&profile, false, 8192), "upstream-vulkan", "no CUDA but a GPU routes to upstream-vulkan");
        // A standard model with no GPU at all goes to upstream-cpu.
        assert_eq!(target_channel(&profile, false, 0), "upstream-cpu", "no GPU at all routes to upstream-cpu");
        // Presence is independent of free room: a real adapter with no measured room still routes
        // to Vulkan, while a proven absence of adapters routes to CPU.
        assert_eq!(default_channel_with_presence(false, 0, true), "upstream-vulkan");
        assert_eq!(default_channel_with_presence(false, 0, false), "upstream-cpu");
    }

    #[test]
    fn the_cuda_sdk_mismatch_is_not_skipped() {
        // Both the hash and the CUDA SDK version match: skip the large cudart archive.
        assert!(cudart_should_skip("aa", "12.4", "aa", "12.4"), "matching hash and version skips cudart");
        // A hash mismatch: do not skip, even if the version matches.
        assert!(!cudart_should_skip("bb", "12.4", "aa", "12.4"), "a hash mismatch forces a re-download");
        // A CUDA SDK version mismatch: do not skip, even if the hash matches.
        assert!(!cudart_should_skip("aa", "11.8", "aa", "12.4"), "a version mismatch forces a re-download");
        // Both mismatch: do not skip.
        assert!(!cudart_should_skip("bb", "11.8", "aa", "12.4"), "both mismatch forces a re-download");
        // Stage 5A: a release that publishes no digests at all - every GitHub release, since the API
        // names none for release assets - can never earn a skip. The legacy branch compared two empty
        // strings, matched, and skipped the cudart bundle, which left the CUDA channel without its
        // runtime DLLs and died on the smoke check.
        assert!(!cudart_should_skip("", "12.4", "", "12.4"), "an unpublished digest is not a match");
        assert!(!cudart_should_skip("aa", "", "", "12.4"), "an unpublished version is not a match");
        assert!(!cudart_should_skip("", "", "", ""), "nothing published at all never skips");
    }

    /// An older or synthetic response with no digest and no sidecar answers `None`; current GitHub
    /// responses instead carry the `digest` field covered by the parser regression above.
    #[test]
    fn an_unpublished_digest_is_none_not_a_refusal() {
        let assets = vec![
            Asset { name: "llama-b6098-bin-win-cuda-12.4-x64.zip".into(), size: 100, sha256: None, url: "u1".into() },
        ];
        let main = pick_asset(&assets, "upstream-cuda").expect("the asset is picked");
        let digest = resolve_digest(&assets, &main).expect("an unpublished digest is none, not an error");
        assert!(digest.is_none(), "a release with no digest and no sidecar answers None");
        // A published digest is still enforced, lower-cased.
        let published = vec![Asset { name: "x.zip".into(), size: 10, sha256: Some("ABCDEF0123".into()), url: "u".into() }];
        let picked = pick_asset(&published, "prism-ml").expect("prism-ml takes the first zip");
        let got = resolve_digest(&published, &picked).expect("a published digest resolves");
        assert_eq!(got.as_deref(), Some("abcdef0123"), "the published digest is the enforced one");
    }

    /// Stage 5A: the installer raises the Windows x64 build. When a release lists both an x64 and a
    /// non-x64 candidate, the x64 archive wins; with no marker in any name the first candidate stands
    /// in, exactly as before.
    #[test]
    fn pick_asset_prefers_the_x64_archive() {
        let assets = vec![
            Asset { name: "llama-b6098-bin-win-cuda-12.4-arm64.zip".into(), size: 100, sha256: None, url: "u1".into() },
            Asset { name: "llama-b6098-bin-win-cuda-12.4-x64.zip".into(), size: 120, sha256: None, url: "u2".into() },
        ];
        assert_eq!(
            pick_asset(&assets, "upstream-cuda").map(|a| a.name),
            Some("llama-b6098-bin-win-cuda-12.4-x64.zip".into()),
            "the x64 candidate wins over a first-listed non-x64 one"
        );
        let plain = vec![Asset { name: "llama-bin-win-vulkan.zip".into(), size: 50, sha256: None, url: "p".into() }];
        assert_eq!(
            pick_asset(&plain, "upstream-vulkan").map(|a| a.name),
            Some("llama-bin-win-vulkan.zip".into()),
            "with no marker anywhere the first candidate stands in"
        );
    }

    #[test]
    fn a_truncated_stream_is_rejected() {
        use super::super::moe_plan::sha256_hex;
        let dir = temp_root();
        let payload = b"hello world";
        let digest = sha256_hex(payload);
        let path = dir.join("payload.bin");
        // The right hash but the wrong (shorter) length is rejected.
        fs::write(&path, &payload[..5]).unwrap();
        assert!(validate_download_file(&path, payload.len() as u64, &digest).is_err(), "a truncated stream is rejected by the byte count");
        // The right length but a wrong hash is rejected.
        fs::write(&path, payload).unwrap();
        assert!(validate_download_file(&path, payload.len() as u64, "0000000000000000000000000000000000000000000000000000000000000000").is_err(), "a wrong hash is rejected");
        // The right length and the right hash pass.
        assert!(validate_download_file(&path, payload.len() as u64, &digest).is_ok(), "a matching size and hash passes");
    }

    #[test]
    fn a_zip_slip_entry_is_rejected_before_any_write() {
        let dir = temp_root().join("zipslip");
        // Build an archive whose only entry has a name that escapes the target.
        let zip = one_entry_zip("../evil.txt", b"pwn");
        let zip_path = temp_root().join("evil.zip");
        fs::write(&zip_path, &zip).unwrap();
        let result = extract_zip_to_dir(&zip_path, &dir);
        assert!(result.is_err(), "a .. segment is refused");
        assert!(!dir.join("evil.txt").exists(), "nothing was written for a zip-slip entry");
        // A safe relative name extracts cleanly.
        let dir2 = temp_root().join("zipok");
        let zip2 = one_entry_zip("llama-server.exe", b"fake-binary");
        let zip2_path = temp_root().join("ok.zip");
        fs::write(&zip2_path, &zip2).unwrap();
        let entries = extract_zip_to_dir(&zip2_path, &dir2).expect("a safe entry extracts");
        assert_eq!(entries, vec!["llama-server.exe".to_string()]);
        assert_eq!(fs::read(dir2.join("llama-server.exe")).unwrap(), b"fake-binary");
    }

    #[test]
    fn archive_byte_caps_reject_bombs_and_clean_partial_files() {
        let root = temp_root();
        let zip = two_entry_zip("a.bin", b"1234", "b.bin", b"5678");
        let zip_path = root.join("caps.zip");
        fs::write(&zip_path, &zip).unwrap();
        let dir = root.join("caps-out");
        let result = extract_zip_to_dir_with_limits(&zip_path, &dir, 100, 7, 10);
        assert!(result.is_err(), "the cumulative decompressed ceiling must reject the second entry");
        assert!(!dir.exists() || fs::read_dir(&dir).unwrap().count() == 0, "partial entries are cleaned");

        let single = one_entry_zip("a.bin", b"12345");
        let single_path = root.join("entry-cap.zip");
        fs::write(&single_path, &single).unwrap();
        let single_dir = root.join("entry-cap-out");
        let result = extract_zip_to_dir_with_limits(&single_path, &single_dir, 4, 100, 10);
        assert!(result.is_err(), "the per-entry streaming ceiling must reject a bomb");
        assert!(!single_dir.exists() || fs::read_dir(&single_dir).unwrap().count() == 0);

        let valid_dir = root.join("valid-out");
        let entries = extract_zip_to_dir_with_limits(&zip_path, &valid_dir, 100, 100, 10).expect("valid archive");
        assert_eq!(entries, vec!["a.bin".to_string(), "b.bin".to_string()]);
        assert_eq!(fs::read(valid_dir.join("a.bin")).unwrap(), b"1234");
        assert_eq!(fs::read(valid_dir.join("b.bin")).unwrap(), b"5678");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn archive_entry_cap_and_symlink_are_rejected_without_files() {
        let root = temp_root();
        let mut zip = two_entry_zip("a.bin", b"a", "b.bin", b"b");
        set_archive_entry_count(&mut zip, 1);
        let zip_path = root.join("entry-count.zip");
        fs::write(&zip_path, &zip).unwrap();
        let dir = root.join("entry-count-out");
        let result = extract_zip_to_dir_with_limits(&zip_path, &dir, 100, 100, 1);
        assert!(result.is_err(), "the entry cap is checked during extraction, not only afterward");
        assert!(!dir.exists() || fs::read_dir(&dir).unwrap().count() == 0, "the first entry is cleaned on the cap error");

        let mut link = one_entry_zip("link", b"target");
        let central = link.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        let symlink_mode = 0o120777u32 << 16;
        link[central + 38..central + 42].copy_from_slice(&symlink_mode.to_le_bytes());
        let link_path = root.join("symlink.zip");
        fs::write(&link_path, &link).unwrap();
        let link_dir = root.join("symlink-out");
        assert!(extract_zip_to_dir(&link_path, &link_dir).is_err(), "Unix symlink entries are special files");
        assert!(!link_dir.join("link").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn archive_path_tricks_are_rejected_before_writing() {
        let root = temp_root();
        for (index, name) in ["..\\evil.txt", "C:\\evil.txt", "\\\\server\\share\\evil.txt", "safe//evil.txt", "safe/./evil.txt"]
            .iter()
            .enumerate()
        {
            let zip = one_entry_zip(name, b"x");
            let zip_path = root.join(format!("path-{index}.zip"));
            fs::write(&zip_path, &zip).unwrap();
            let dir = root.join(format!("path-out-{index}"));
            assert!(extract_zip_to_dir(&zip_path, &dir).is_err(), "unsafe name was accepted: {name}");
            assert!(!dir.join("evil.txt").exists());
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_failed_smoke_check_rolls_back_to_the_previous_channel() {
        let root = temp_root().join("rollback");
        let channel_dir = root.join("engine").join("upstream-cuda");
        fs::create_dir_all(&channel_dir).unwrap();
        // The previously installed binary.
        fs::write(channel_dir.join("llama-server.exe"), b"OLD-BINARY").unwrap();

        // A fresh archive that extracts to a dummy (non-executable) llama-server.exe. The smoke check
        // will fail on it, which must trigger the rollback.
        let zip = one_entry_zip("llama-server.exe", b"NEW-BINARY");
        let zip_path = temp_root().join("update.zip");
        fs::write(&zip_path, &zip).unwrap();

        let result = apply_channel_zip(&root, "upstream-cuda", &zip_path, None, None);
        assert!(result.is_err(), "the smoke check fails on a dummy binary, so the update fails");
        // The old binary must be restored.
        assert_eq!(fs::read(channel_dir.join("llama-server.exe")).unwrap(), b"OLD-BINARY", "the previous binary is restored after rollback");
        // The staging and prev directories must not linger.
        assert!(!root.join("engine").join("upstream-cuda.staging").exists(), "staging is cleaned up");
        assert!(!root.join("engine").join("upstream-cuda_prev").exists(), "the prev directory is cleaned up after rollback");
    }

    /// BUG-004 regression: a promote rename that fails after the old tree moved to prev must put
    /// the previous tree back, so a failed update never leaves the person without a channel. The
    /// lock is a directory handle opened with zero sharing: the kernel refuses to move a folder
    /// such a handle points at, which is exactly the transient lock the real swap meets.
    #[cfg(target_os = "windows")]
    #[test]
    fn a_failed_promote_restores_the_previous_tree() {
        let root = temp_root().join("promote-rollback");
        let engine = root.join("engine");
        let channel = engine.join("upstream-cuda");
        let prev = engine.join("upstream-cuda_prev");
        let staging = engine.join("upstream-cuda.staging");
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("llama-server.exe"), b"NEW-BINARY").unwrap();
        fs::create_dir_all(&prev).unwrap();
        fs::write(prev.join("llama-server.exe"), b"OLD-BINARY").unwrap();
        unsafe {
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            const GENERIC_READ: u32 = 0x8000_0000;
            const OPEN_EXISTING: u32 = 3;
            let wide = crate::win_ffi::wide(&staging.to_string_lossy());
            let handle = crate::win_ffi::CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                0,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS,
                std::ptr::null_mut(),
            );
            assert!(!handle.is_null(), "the lock handle opens on the staging folder");
            let outcome = promote_staged(&staging, &channel, &prev, true);
            crate::win_ffi::CloseHandle(handle);
            assert!(outcome.is_err(), "the locked promote fails: {outcome:?}");
            let reason = outcome.unwrap_err();
            assert!(reason.contains("cannot promote"), "the error names the promote: {reason}");
            assert_eq!(
                fs::read(channel.join("llama-server.exe")).unwrap(),
                b"OLD-BINARY",
                "the previous tree is back in the channel folder"
            );
            assert!(!prev.exists(), "prev was consumed by the restore");
        }
    }

    /// BUG-004 regression, second half: when the channel path is also blocked, the rollback fails
    /// too, and the refusal names BOTH failures instead of hiding the second half. The prev tree
    /// must survive that answer, because it is still the only good copy on disk.
    #[cfg(target_os = "windows")]
    #[test]
    fn a_promote_and_its_rollback_both_failing_names_both_and_keeps_prev() {
        let root = temp_root().join("promote-double-fail");
        let engine = root.join("engine");
        let channel = engine.join("upstream-cuda");
        let prev = engine.join("upstream-cuda_prev");
        let staging = engine.join("upstream-cuda.staging");
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("llama-server.exe"), b"NEW-BINARY").unwrap();
        fs::create_dir_all(&prev).unwrap();
        fs::write(prev.join("llama-server.exe"), b"OLD-BINARY").unwrap();
        // The live path exists as a non-empty folder: the kernel refuses to replace it, so the
        // rollback rename fails beside the locked promote.
        fs::create_dir_all(&channel).unwrap();
        fs::write(channel.join("keep.txt"), b"blocker").unwrap();
        unsafe {
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            const GENERIC_READ: u32 = 0x8000_0000;
            const OPEN_EXISTING: u32 = 3;
            let wide = crate::win_ffi::wide(&staging.to_string_lossy());
            let handle = crate::win_ffi::CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                0,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS,
                std::ptr::null_mut(),
            );
            assert!(!handle.is_null(), "the lock handle opens");
            let outcome = promote_staged(&staging, &channel, &prev, true);
            crate::win_ffi::CloseHandle(handle);
            let reason = outcome.expect_err("both renames fail");
            assert!(reason.contains("cannot promote the staged channel"), "the promote failure is named: {reason}");
            assert!(reason.contains("also failed"), "the rollback failure is named beside it: {reason}");
            assert!(prev.join("llama-server.exe").exists(), "the only good copy survives the double failure");
        }
    }

    /// RISK-001 regression: a cudart payload nested under subfolders is lifted beside the server
    /// binary, and nothing but DLLs rides the lift.
    #[test]
    fn nested_cudart_dlls_are_lifted_beside_the_server() {
        let dir = temp_root().join("hoist");
        let bin = dir.join("cudart").join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(bin.join("cudart64_12.dll"), b"runtime").unwrap();
        fs::write(bin.join("notes.txt"), b"not a dll").unwrap();
        fs::write(dir.join("llama-server.exe"), b"server").unwrap();
        hoist_nested_dlls(&dir);
        assert!(dir.join("cudart64_12.dll").exists(), "the nested DLL sits beside the server");
        assert!(!bin.join("cudart64_12.dll").exists(), "the nested copy was moved, not copied");
        assert!(bin.join("notes.txt").exists(), "only DLLs ride the lift");
        // A root DLL keeps its place: the lift never displaces what already sits beside the server.
        let dir2 = temp_root().join("hoist-root");
        let sub = dir2.join("sub");
        fs::create_dir_all(&sub).unwrap();
        fs::write(dir2.join("same.dll"), b"root copy").unwrap();
        fs::write(sub.join("same.dll"), b"nested copy").unwrap();
        hoist_nested_dlls(&dir2);
        assert_eq!(fs::read(dir2.join("same.dll")).unwrap(), b"root copy", "the root copy wins the collision");
    }

    /// The bounded retry rides out a transient lock and still refuses a persistent one: the
    /// Pass C delete door failed with os error 5 on a first attempt and succeeded after a settle
    /// (measured 2026-12-19), so one attempt turned a transient handle into a permanent refusal.
    /// The retry is pure logic here - no Win32, no disk - so the attempt contract is testable.
    #[test]
    fn the_bounded_retry_rides_out_a_transient_lock_and_refuses_a_persistent_one() {
        let err = || Err(std::io::Error::new(std::io::ErrorKind::Other, "access is denied"));
        // A lock that clears on the third attempt: the retry succeeds and stops calling.
        let mut calls = 0u32;
        let cleared = bounded_retry(4, || {
            calls += 1;
            if calls < 3 { err() } else { Ok(()) }
        });
        assert!(cleared.is_ok(), "a transient lock clears: {cleared:?}");
        assert_eq!(calls, 3, "the retry stops as soon as the operation succeeds");
        // A first-try success never sleeps and never retries.
        let mut calls = 0u32;
        let immediate = bounded_retry(4, || {
            calls += 1;
            Ok(())
        });
        assert!(immediate.is_ok());
        assert_eq!(calls, 1, "a clean run is one call");
        // A persistent lock fails honestly after every attempt is spent.
        let mut calls = 0u32;
        let refused = bounded_retry(3, || {
            calls += 1;
            err()
        });
        assert!(refused.is_err(), "a persistent lock still refuses");
        assert_eq!(calls, 3, "every attempt is spent before the refusal");
    }

    /// Pass C defect 3: a delete landing while an install download is in flight must not be undone
    /// by that install - the folder deleted on purpose would otherwise reappear the moment the
    /// detached download finished extracting. The guard's whole decision is pure logic, pinned
    /// here: a mark at or after the install's generation stops it, a mark from an earlier
    /// generation never does (the person installed again on purpose), and a mark naming another
    /// channel never does.
    #[test]
    fn the_delete_during_install_guard_stops_a_resurrect_and_never_a_reinstall() {
        // A delete that landed at or after this install's generation: the install stands down.
        assert!(deleted_after_install(&[(String::from("upstream-cuda"), 7)], "upstream-cuda", 7), "a delete at the install's generation stops it");
        assert!(deleted_after_install(&[(String::from("upstream-cuda"), 9)], "upstream-cuda", 7), "a delete after the install's generation stops it");
        // Two installs of one channel alive while one delete lands: both stand down.
        let marks = vec![(String::from("upstream-cuda"), 2u64)];
        assert!(deleted_after_install(&marks, "upstream-cuda", 1), "the older install stands down too");
        assert!(deleted_after_install(&marks, "upstream-cuda", 2), "the newer install stands down as well");
        // A delete that landed before this install began: the reinstall proceeds.
        assert!(!deleted_after_install(&[(String::from("upstream-cuda"), 6)], "upstream-cuda", 7), "an earlier delete never stops a later install");
        // Another channel's delete never stops this install.
        assert!(!deleted_after_install(&[(String::from("upstream-vulkan"), 9)], "upstream-cuda", 7), "another channel's delete is none of this install's business");
        // No marks at all: the install proceeds.
        assert!(!deleted_after_install(&[], "upstream-cuda", 7), "an untouched disk installs freely");
    }

    /// The delete door's path containment: strictly the channel's own folder inside the engine
    /// root, the updater's leftovers beside it, and NEVER the models tree, the root itself or
    /// anything outside. The person's own custom channel is never deletable.
    #[test]
    fn the_channel_delete_names_strictly_the_channels_own_folder() {
        let root = temp_root().join("delete-containment");
        let engine = root.join("engine");
        fs::create_dir_all(engine.join("upstream-cuda")).unwrap();
        fs::create_dir_all(engine.join("upstream-cuda_prev")).unwrap();
        fs::create_dir_all(engine.join("upstream-cuda.staging")).unwrap();
        // A models folder beside the engine: a delete can never name it.
        fs::create_dir_all(root.join("models")).unwrap();
        fs::write(root.join("models").join("weight.gguf"), b"x").unwrap();

        // The happy path: the channel's own folder, one level down inside the engine root.
        let target = channel_delete_root(&root, "upstream-cuda").expect("the channel folder resolves");
        assert_eq!(target, engine.join("upstream-cuda").canonicalize().unwrap(), "the target is the channel's own folder");

        // A non-cloud channel is refused: the person's own custom folder is never deleted.
        assert!(channel_delete_root(&root, "custom").is_err(), "the custom channel is not the updater's to delete");
        // Path escapes are refused by name, before anything is resolved.
        assert!(channel_delete_root(&root, "../models").is_err(), "a parent escape is refused");
        assert!(channel_delete_root(&root, "..\\models").is_err(), "and the backslash spelling too");
        assert!(channel_delete_root(&root, "sub/dir").is_err(), "a separator is not a channel name");
        assert!(channel_delete_root(&root, "").is_err(), "an empty name names nothing");
        // A cloud channel that is not on disk is refused: nothing to delete.
        assert!(channel_delete_root(&root, "upstream-vulkan").is_err(), "a channel that is not installed has no folder");

        // The delete itself removes the channel and the updater's leftovers beside it, and never
        // the models folder.
        let result = delete_channel(&root, "upstream-cuda").expect("the delete lands");
        assert_eq!(result["ok"], serde_json::json!(true));
        assert!(!engine.join("upstream-cuda").exists(), "the channel folder is gone");
        assert!(!engine.join("upstream-cuda_prev").exists(), "the rollback copy is gone");
        assert!(!engine.join("upstream-cuda.staging").exists(), "the staging leftovers are gone");
        assert!(root.join("models").join("weight.gguf").exists(), "the models tree is untouched");
        // A second delete finds nothing: the channel is gone.
        assert!(channel_delete_root(&root, "upstream-cuda").is_err(), "a deleted channel resolves to nothing");
    }

    /// The delete door's link law: a symlink or junction standing where the channel folder (or an
    /// updater leftover) should be is refused BEFORE it is ever resolved, and the folder behind the
    /// link is never touched - `canonicalize` would otherwise follow the link into somebody else's
    /// directory and the delete would remove THAT folder's contents. A junction is created with
    /// `mklink /J` (no admin right needed); cleanup removes the junction with `cmd /c rmdir`, never
    /// `remove_dir_all`, which on a junction path would follow it into the target.
    #[cfg(target_os = "windows")]
    #[test]
    fn the_channel_delete_refuses_a_link_and_never_touches_the_folder_behind_it() {
        let root = temp_root().join("delete-links");
        let engine = root.join("engine");
        fs::create_dir_all(&engine).unwrap();
        let elsewhere = root.join("elsewhere");
        fs::create_dir_all(&elsewhere).unwrap();
        fs::write(elsewhere.join("marker.txt"), b"not this door's to delete").unwrap();

        // A junction where the channel folder should be.
        let link = engine.join("upstream-cuda");
        let status = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J", &link.to_string_lossy(), &elsewhere.to_string_lossy()])
            .status()
            .expect("cmd runs");
        assert!(status.success(), "mklink /J creates the junction");

        // The door refuses the link before resolving it: the channel names nothing deletable.
        let refused = channel_delete_root(&root, "upstream-cuda");
        assert!(refused.is_err(), "a link is refused before it is resolved: {refused:?}");
        assert!(elsewhere.join("marker.txt").exists(), "the folder behind the link is untouched");

        // Clean part one: rmdir removes the junction itself, never the folder behind it.
        let status = std::process::Command::new("cmd")
            .args(["/C", "rmdir", &link.to_string_lossy()])
            .status()
            .expect("cmd runs");
        assert!(status.success());
        assert!(elsewhere.join("marker.txt").exists(), "rmdir left the target alone");

        // Part two: a real channel beside a `_prev` leftover that is a link. The real channel
        // deletes; the leftover link is left alone, never resolved and removed.
        let real = engine.join("upstream-cuda");
        fs::create_dir_all(&real).unwrap();
        fs::write(real.join("llama-server.exe"), b"stub").unwrap();
        let elsewhere_prev = root.join("elsewhere-prev");
        fs::create_dir_all(&elsewhere_prev).unwrap();
        fs::write(elsewhere_prev.join("keep.txt"), b"still not this door's").unwrap();
        let prev_link = engine.join("upstream-cuda_prev");
        let status = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J", &prev_link.to_string_lossy(), &elsewhere_prev.to_string_lossy()])
            .status()
            .expect("cmd runs");
        assert!(status.success());

        let result = delete_channel(&root, "upstream-cuda").expect("the real channel deletes");
        assert_eq!(result["ok"], serde_json::json!(true));
        assert!(!real.exists(), "the real channel folder is gone");
        assert!(prev_link.symlink_metadata().is_ok(), "the `_prev` link is left alone, never resolved");
        assert!(elsewhere_prev.join("keep.txt").exists(), "the folder behind the `_prev` link is untouched");

        // Cleanup: the junction goes by rmdir; the temp root is wiped by the harness.
        let _ = std::process::Command::new("cmd")
            .args(["/C", "rmdir", &prev_link.to_string_lossy()])
            .status();
        assert!(elsewhere_prev.join("keep.txt").exists(), "even the cleanup never follows the link");
    }

    #[test]
    fn pick_asset_chooses_the_right_archive_per_channel() {
        let assets = vec![
            Asset { name: "llama-b0.9.0-bin-win-cuda-12.4.zip".into(), size: 100, sha256: Some("aa".into()), url: "u1".into() },
            Asset { name: "cudart-llama-bin-win-cuda-12.4.zip".into(), size: 380_000_000, sha256: Some("bb".into()), url: "u2".into() },
            Asset { name: "llama-b0.9.0-bin-win-vulkan.zip".into(), size: 120, sha256: Some("cc".into()), url: "u3".into() },
            Asset { name: "llama-b0.9.0-bin-win-cpu.zip".into(), size: 130, sha256: Some("dd".into()), url: "u4".into() },
        ];
        // The CUDA channel picks the main archive, not the cudart one.
        assert_eq!(pick_asset(&assets, "upstream-cuda").map(|a| a.name), Some("llama-b0.9.0-bin-win-cuda-12.4.zip".into()));
        // The Vulkan channel picks its own.
        assert_eq!(pick_asset(&assets, "upstream-vulkan").map(|a| a.name), Some("llama-b0.9.0-bin-win-vulkan.zip".into()));
        // The CPU channel picks its own.
        assert_eq!(pick_asset(&assets, "upstream-cpu").map(|a| a.name), Some("llama-b0.9.0-bin-win-cpu.zip".into()));
        // PrismML has no marker, so it takes the first zip asset.
        let prism = vec![Asset { name: "prism-ml-1.0.zip".into(), size: 50, sha256: None, url: "p".into() }];
        assert_eq!(pick_asset(&prism, "prism-ml").map(|a| a.name), Some("prism-ml-1.0.zip".into()));
        // A channel with no source (custom) has no asset.
        assert!(pick_asset(&assets, "custom").is_none());
    }

    /// The release-list resolution: `/releases/latest` skips prereleases, and ggml-org/llama.cpp
    /// publishes its Windows nightlies (bNNNNN) as prereleases, so the resolution must walk the
    /// list and pick the newest release that really ships a Windows x64 build for the channel.
    /// A draft never serves, a stable release without the x64 binaries never serves, and the
    /// prerelease behind them wins.
    #[test]
    fn the_release_list_picks_the_newest_release_with_win_x64_binaries() {
        let nightly = |tag: &str, cuda: &str| serde_json::json!({
            "tag_name": tag,
            "draft": false,
            "prerelease": true,
            "assets": [
                { "name": format!("llama-{tag}-bin-win-cuda-{cuda}-x64.zip"), "size": 100, "browser_download_url": "u-main" },
                { "name": format!("cudart-llama-bin-win-cuda-{cuda}-x64.zip"), "size": 380_000_000, "browser_download_url": "u-cudart" }
            ]
        });
        let releases = vec![
            // The newest stable release: no Windows assets at all, so it cannot serve.
            serde_json::json!({ "tag_name": "b6100", "draft": false, "prerelease": false, "assets": [] }),
            // A draft that does carry the binaries: drafts are never installable.
            {
                let mut draft = nightly("b6099", "12.4");
                draft["draft"] = serde_json::json!(true);
                draft
            },
            // The nightly prerelease the Windows binaries really live in.
            nightly("b6098", "12.4"),
            // An older nightly: it serves too, but the newer one wins.
            nightly("b6090", "13.5"),
        ];
        let (release, assets) = pick_release(&releases, "upstream-cuda").expect("the list serves a release");
        assert_eq!(release["tag_name"].as_str(), Some("b6098"), "the newest non-draft release with win x64 binaries wins");
        // The CUDA pair is matched on the shared version tag: main archive beside cudart bundle.
        let main = pick_asset(&assets, "upstream-cuda").expect("the main archive is picked");
        assert_eq!(main.name, "llama-b6098-bin-win-cuda-12.4-x64.zip");
        let cudart = paired_cudart(&assets, &main.name).expect("the cudart pair is found");
        assert_eq!(cudart.name, "cudart-llama-bin-win-cuda-12.4-x64.zip", "the pair carries the same CUDA tag");
        assert_eq!(cuda_version_of(&main.name), cuda_version_of(&cudart.name), "both halves name the same CUDA version");
        // A list with no serving release answers None, and the caller names that failure.
        let nothing = vec![serde_json::json!({ "tag_name": "b1", "assets": [] })];
        assert!(pick_release(&nothing, "upstream-cuda").is_none(), "a list with no win x64 assets serves nothing");
    }

    /// The progress slot resets cleanly: a failed install turns the phase to `failed` with the
    /// exact reason, and the next install starts from a clean `starting` state with no stale
    /// error text. The button on the other end reads both, so it can never stick.
    #[test]
    fn the_progress_slot_resets_cleanly_after_a_failure() {
        note_install_progress("reset-channel", "downloading", "big.zip", 500, 1000);
        note_install_error("reset-channel", "the release names no paired cudart archive");
        let failed = install_progress().expect("the slot carries the failure");
        assert_eq!(failed["phase"].as_str(), Some("failed"));
        assert_eq!(failed["error"].as_str(), Some("the release names no paired cudart archive"), "the exact reason rides with the failed phase");
        // The next install resets: a fresh start carries no error and no stale byte counts.
        note_install_progress("reset-channel", "starting", "", 0, 0);
        let fresh = install_progress().expect("the slot answers");
        assert_eq!(fresh["phase"].as_str(), Some("starting"));
        assert_eq!(fresh["error"].as_str(), Some(""), "a clean start carries no error text");
        assert_eq!(fresh["received"].as_u64(), Some(0));
    }

    #[test]
    fn parse_release_assets_reads_github_digest_field() {
        let body = serde_json::json!({
            "assets": [{
                "name": "llama.zip",
                "size": 100,
                "digest": "sha256:0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef",
                "browser_download_url": "https://x/1"
            }]
        });
        let assets = parse_release_assets(&body);
        assert_eq!(assets[0].sha256.as_deref(), Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"));
    }

    #[test]
    fn parse_release_assets_keeps_only_the_fields_the_updater_needs() {
        let body = serde_json::json!({
            "assets": [
                { "name": "llama-b0.9.0-bin-win-cuda-12.4.zip", "size": 100, "sha256": "aa", "browser_download_url": "https://x/1" },
                { "name": "notes.txt", "size": 10, "sha256": null, "browser_download_url": "https://x/2" }
            ]
        });
        let assets = parse_release_assets(&body);
        assert_eq!(assets.len(), 2);
        assert_eq!(assets[0].name, "llama-b0.9.0-bin-win-cuda-12.4.zip");
        assert_eq!(assets[0].size, 100);
        assert_eq!(assets[0].sha256.as_deref(), Some("aa"));
        assert_eq!(assets[0].url, "https://x/1");
        // The cuda version is parsed from the name.
        assert_eq!(cuda_version_of(&assets[0].name), Some("12.4".into()));
    }
}

#[cfg(test)]
mod asset_name_guard_tests {
    use super::*;

    #[test]
    fn release_asset_names_cannot_escape_the_download_folder() {
        let root = std::env::temp_dir().join(format!("unstrata-asset-name-guard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("download root");
        let escaped_name = format!("../escape-{}.zip", std::process::id());
        let escaped = root.parent().unwrap().join(format!("escape-{}.zip", std::process::id()));
        for name in [escaped_name.as_str(), "nested/escape.zip", "C:\\escape.zip"] {
            let asset = Asset {
                name: name.to_string(),
                size: 0,
                sha256: None,
                url: String::from("https://example.invalid/asset.zip"),
            };
            let error = download_asset("test", &asset, &root, None).expect_err("unsafe asset names are refused");
            assert!(error.contains("unsafe release asset name"), "the refusal is explicit: {error}");
        }
        assert!(!escaped.exists(), "no parent-directory asset was written");
        let _ = std::fs::remove_dir_all(&root);
    }
}