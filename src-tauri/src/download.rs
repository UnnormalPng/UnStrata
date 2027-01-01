//! Weight downloads, run by this release's own native stream.
//!
//! One download is one resumable `.part` fragment written by this process: a Range-206 ask that
//! appends to the fragment, a sidecar that ties the fragment to the exact repository, file, revision,
//! size and LFS hash it belongs to, and a completion gate (size, hash, GGUF end) that runs before the
//! fragment is renamed into place. The progress bar rides `download_runtime.log` in the same spelling
//! the old launcher's child printed, so every reader of that log keeps reading it. The cancel hand
//! ends a fetch between chunks and leaves the fragment on disk, resumable next time.

use serde_json::Value;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The log a download writes. Named beside the engine's own runtime log so one folder holds both.
pub const DOWNLOAD_LOG: &str = "download_runtime.log";

// ---------- the native resumable fetch: .part fragment, sidecar, completion gate ----------

/// The sidecar that ties a `.part` fragment to the file it is a fragment of. WHY it exists: a
/// fragment that outlives its repository revision is a stale tail waiting to be glued onto a
/// different file, and a fragment with no provenance at all cannot be told from one. The sidecar
/// names the exact repository, file and revision, the expected size and the LFS SHA-256, so a
/// fragment continues only while every one of those still matches what the repository says today.
/// The `etag` is the validator the server last answered for this exact file - the ETag of the final
/// response, because reqwest follows redirects and hands back only the final response's headers. It
/// is NOT part of the provenance identity (a re-pushed file keeps the same repo/file/revision and
/// answers a new validator), so equality deliberately ignores it. It is stored so a later resume can
/// compare the server's fresh validator against the one the fragment was started under: a mismatch
/// means the repository re-pushed this file, and the fragment resets cleanly from byte 0 BEFORE any
/// byte is appended. Weak (`W/`) validators are not sufficient to authorize a resume without a
/// repository SHA-256; a pinned SHA instead relies on the final whole-fragment hash. A missing
/// validator is handled cleanly - nothing stored, nothing compared.
#[derive(Debug, Clone, Default)]
pub struct PartSidecar {
    pub repo: String,
    pub file: String,
    pub revision: String,
    pub expected_size: u64,
    pub sha256: String,
    pub etag: String,
}

impl PartialEq for PartSidecar {
    fn eq(&self, other: &Self) -> bool {
        self.repo == other.repo
            && self.file == other.file
            && self.revision == other.revision
            && self.expected_size == other.expected_size
            && self.sha256 == other.sha256
    }
}

impl Eq for PartSidecar {}

/// The fragment and its sidecar for one destination file. The sidecar rides beside the fragment
/// with the same name plus `.json`, so the two can never be moved apart by accident.
pub fn part_paths(dest_dir: &Path, file: &str) -> (PathBuf, PathBuf) {
    (
        dest_dir.join(format!("{file}.part")),
        dest_dir.join(format!("{file}.part.json")),
    )
}

pub(crate) fn download_file_name_ok(file: &str) -> bool {
    if file.is_empty() || file.contains("..") || file.starts_with('/') || file.ends_with('/') || file.contains("//") {
        return false;
    }
    if file.chars().any(|c| c.is_control() || matches!(c, '?' | '#' | '%' | ':' | '\\')) {
        return false;
    }
    let path = Path::new(file);
    !path.is_absolute()
        && !path.components().any(|c| matches!(
            c,
            std::path::Component::Prefix(_)
                | std::path::Component::RootDir
                | std::path::Component::ParentDir
                | std::path::Component::CurDir
        ))
}

#[cfg(target_os = "windows")]
fn reparse_metadata(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    meta.file_type().is_symlink() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(not(target_os = "windows"))]
fn reparse_metadata(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

/// Refuse a symlink or Windows reparse point in every existing component of a path.
pub fn reject_download_reparse_components(path: &Path) -> Result<(), String> {
    let mut current = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            std::path::Component::RootDir => current.push(std::path::MAIN_SEPARATOR.to_string()),
            std::path::Component::CurDir => {},
            std::path::Component::ParentDir => current.push(".."),
            std::path::Component::Normal(part) => current.push(part),
        }
        if let Ok(meta) = std::fs::symlink_metadata(&current) {
            if reparse_metadata(&meta) {
                return Err(format!("download path contains a symlink or reparse point at {}", current.display()));
            }
        }
    }
    Ok(())
}

fn canonical_download_root(dest_dir: &Path, create: bool) -> Result<PathBuf, String> {
    reject_download_reparse_components(dest_dir)?;
    if !dest_dir.exists() {
        if !create {
            return Err(format!("download folder does not exist: {}", dest_dir.display()));
        }
        std::fs::create_dir_all(dest_dir)
            .map_err(|e| format!("the download folder could not be created: {e}"))?;
    }
    let meta = std::fs::symlink_metadata(dest_dir)
        .map_err(|e| format!("the download folder could not be inspected: {e}"))?;
    if !meta.is_dir() || reparse_metadata(&meta) {
        return Err(format!("the download folder is not a regular directory: {}", dest_dir.display()));
    }
    let root = std::fs::canonicalize(dest_dir)
        .map_err(|e| format!("the download folder could not be canonicalized: {e}"))?;
    reject_download_reparse_components(&root)?;
    Ok(root)
}

/// Validate an existing regular file and prove that its canonical path remains below `root`.
pub fn validate_existing_download_file(root: &Path, path: &Path) -> Result<PathBuf, String> {
    let root = canonical_download_root(root, false)?;
    reject_download_reparse_components(path)?;
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("the download file could not be inspected: {e}"))?;
    if !meta.is_file() || reparse_metadata(&meta) {
        return Err(format!("download target is not a regular file: {}", path.display()));
    }
    let canonical = std::fs::canonicalize(path)
        .map_err(|e| format!("the download file could not be canonicalized: {e}"))?;
    if !canonical.starts_with(&root) {
        return Err(format!("download file escapes the download root: {}", path.display()));
    }
    reject_download_reparse_components(&canonical)?;
    Ok(canonical)
}

/// Prepare a destination without following a junction or symlink in any existing component.
/// An existing final file is inspected but never removed or overwritten by this helper.
pub fn prepare_download_target(dest_dir: &Path, final_path: &Path, create: bool) -> Result<PathBuf, String> {
    let root = canonical_download_root(dest_dir, create)?;
    reject_download_reparse_components(final_path)?;
    let parent = final_path.parent().ok_or_else(|| String::from("download target has no parent folder"))?;
    if create {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("the download parent folder could not be created: {e}"))?;
    }
    reject_download_reparse_components(parent)?;
    let parent = std::fs::canonicalize(parent)
        .map_err(|e| format!("the download parent folder could not be canonicalized: {e}"))?;
    if !parent.starts_with(&root) {
        return Err(format!("download parent escapes the download root: {}", parent.display()));
    }
    reject_download_reparse_components(&parent)?;
    if let Ok(meta) = std::fs::symlink_metadata(final_path) {
        if !meta.is_file() || reparse_metadata(&meta) {
            return Err(format!("download target is not a regular file: {}", final_path.display()));
        }
        let canonical = std::fs::canonicalize(final_path)
            .map_err(|e| format!("the download target could not be canonicalized: {e}"))?;
        if !canonical.starts_with(&root) {
            return Err(format!("download target escapes the download root: {}", final_path.display()));
        }
        reject_download_reparse_components(&canonical)?;
    }
    Ok(final_path.to_path_buf())
}

/// Validate the relative name and return final, fragment and sidecar paths as one guarded set.
pub fn download_paths(dest_dir: &Path, file: &str, create: bool) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    if !download_file_name_ok(file) {
        return Err(String::from("download file must be a safe relative repository path"));
    }
    let final_path = dest_dir.join(file);
    prepare_download_target(dest_dir, &final_path, create)?;
    let (part, meta) = part_paths(dest_dir, file);
    prepare_download_target(dest_dir, &part, create)?;
    prepare_download_target(dest_dir, &meta, create)?;
    Ok((final_path, part, meta))
}

pub fn sidecar_write(path: &Path, sc: &PartSidecar) -> std::io::Result<()> {
    if crate::path_gate::path_has_reparse_point(path, true) {
        return Err(std::io::Error::new(std::io::ErrorKind::Other, "the sidecar path is a reparse point"));
    }
    let payload = serde_json::json!({
        "repo": sc.repo,
        "file": sc.file,
        "revision": sc.revision,
        "expectedSize": sc.expected_size,
        "sha256": sc.sha256,
        "etag": sc.etag,
    });
    let bytes = serde_json::to_vec_pretty(&payload).unwrap_or_default();
    crate::compat::atomic_write_bytes(path, &bytes)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::Other, err))
}

pub fn sidecar_read(path: &Path) -> Option<PartSidecar> {
    if crate::path_gate::path_has_reparse_point(path, true) {
        return None;
    }
    let parsed: Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    Some(PartSidecar {
        repo: parsed["repo"].as_str().unwrap_or("").to_string(),
        file: parsed["file"].as_str().unwrap_or("").to_string(),
        revision: parsed["revision"].as_str().unwrap_or("").to_string(),
        expected_size: parsed["expectedSize"].as_u64().unwrap_or(0),
        sha256: parsed["sha256"].as_str().unwrap_or("").to_string(),
        etag: parsed["etag"].as_str().unwrap_or("").to_string(),
    })
}

/// The verified facts cached beside a completed file. The base sidecar keeps the repository
/// provenance; these fields describe the bytes that actually landed, so a status read never has to
/// hash a multi-gigabyte weight again.
#[derive(Debug, Clone)]
pub struct VerifiedProvenance {
    pub base: PartSidecar,
    pub verified_size: u64,
    pub verified_mtime_ms: u64,
    pub verified_sha256: String,
}

pub fn verified_sidecar_write(
    path: &Path,
    sc: &PartSidecar,
    verified_size: u64,
    verified_mtime_ms: u64,
    verified_sha256: &str,
) -> std::io::Result<()> {
    if crate::path_gate::path_has_reparse_point(path, true) {
        return Err(std::io::Error::new(std::io::ErrorKind::Other, "the verified sidecar path is a reparse point"));
    }
    let payload = serde_json::json!({
        "repo": sc.repo,
        "file": sc.file,
        "revision": sc.revision,
        "expectedSize": sc.expected_size,
        "sha256": sc.sha256,
        "etag": sc.etag,
        "verified": true,
        "verifiedSize": verified_size,
        "verifiedMtimeMs": verified_mtime_ms,
        "verifiedSha256": verified_sha256,
    });
    let bytes = serde_json::to_vec_pretty(&payload).unwrap_or_default();
    crate::compat::atomic_write_bytes(path, &bytes)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::Other, err))
}

pub fn verified_sidecar_read(path: &Path) -> Option<VerifiedProvenance> {
    if crate::path_gate::path_has_reparse_point(path, true) {
        return None;
    }
    let raw = std::fs::read(path).ok()?;
    let parsed: Value = serde_json::from_slice(&raw).ok()?;
    if parsed["verified"].as_bool() != Some(true) {
        return None;
    }
    let base = sidecar_read(path)?;
    let verified_size = parsed["verifiedSize"].as_u64()?;
    let verified_mtime_ms = parsed["verifiedMtimeMs"].as_u64()?;
    let verified_sha256 = parsed["verifiedSha256"].as_str()?.to_string();
    if verified_size == 0 || verified_sha256.len() != 64 || !verified_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(VerifiedProvenance { base, verified_size, verified_mtime_ms, verified_sha256 })
}

/// The resume decision, pure and tested: a fragment continues only when its sidecar names the same
/// repository, file and revision AND some of it is actually there. Everything else - a missing
/// sidecar, a changed revision, a changed expected size, an empty fragment - starts from zero.
pub fn resume_plan(part_len: u64, have: Option<&PartSidecar>, want: &PartSidecar) -> (u64, bool) {
    match have {
        Some(sc) if sc == want && part_len > 0 => (part_len, true),
        _ => (0, false),
    }
}

fn fragment_len(path: &Path) -> Result<u64, String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(meta.len()),
        Ok(_) => Err(String::from("the download fragment is not a regular file")),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(err) => Err(format!("the fragment could not be measured: {err}")),
    }
}

fn strong_etag(value: &str) -> bool {
    let value = value.trim();
    !value.is_empty() && !value.starts_with("W/") && !value.starts_with("w/")
}

fn resume_reuse_allowed(have: Option<&PartSidecar>, want: &PartSidecar) -> bool {
    // A pinned repository SHA is the stronger integrity boundary: the completion gate hashes the
    // complete fragment, so a weak or missing HTTP validator cannot silently land bad bytes.
    // Without that SHA, only a strong matching validator may authorize an append.
    !want.sha256.is_empty() || have.is_some_and(|sc| strong_etag(&sc.etag))
}

/// What a Range answer means for the fragment. `Append` is the only continuation. `Restart` is the
/// server IGNORING a Range ask (offset above zero) and answering it with the whole body (a 200):
/// the fragment is truncated to zero and THAT 200 body is streamed directly from byte 0 - never
/// appended to a tail that is not this file's tail. At offset zero no Range header was sent at all,
/// so a 200 is the normal valid stream response of a fresh download and never a restart.
/// `AlreadyWhole` is a 416 when the fragment already reaches the named size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeOutcome {
    Append,
    Restart,
    AlreadyWhole,
    Refused,
}

pub fn range_outcome(status: u16, part_len: u64, expected: u64) -> RangeOutcome {
    match status {
        206 => RangeOutcome::Append,
        // A fresh GET at offset zero sends no Range header; the 200 that answers it IS the
        // download. Only a 200 that ignores an actual Range ask (offset above zero) is a restart.
        200 if part_len == 0 => RangeOutcome::Append,
        200 => RangeOutcome::Restart,
        416 => {
            if expected > 0 && part_len >= expected {
                RangeOutcome::AlreadyWhole
            } else {
                RangeOutcome::Restart
            }
        }
        _ => RangeOutcome::Refused,
    }
}

/// The `(first_byte, last_byte, total_size)` a 206 answer's `Content-Range` header names, or None
/// when the header is absent or not the `bytes first-last/total` shape. Parsed before a single byte
/// is appended: a 206 whose range does not start where the fragment sits is not this file's tail.
pub fn content_range_facts(header: &str) -> Option<(u64, u64, Option<u64>)> {
    // RFC 9110 spells the unit with a space (`bytes 5000-9999/10000`); the `bytes=` spelling is
    // tolerated for servers that mix the two up.
    let spec = header.strip_prefix("bytes ").or_else(|| header.strip_prefix("bytes="))?.trim();
    let (range, total) = spec.split_once('/')?;
    let total = match total.trim() {
        "*" => None,
        t => Some(t.trim().parse::<u64>().ok()?),
    };
    let (first, last) = range.split_once('-')?;
    let first = first.trim().parse::<u64>().ok()?;
    let last = last.trim().parse::<u64>().ok()?;
    Some((first, last, total))
}

fn partial_range_error(offset: u64, expected: u64, header: Option<&str>) -> Option<String> {
    let Some(header) = header else {
        return Some(String::from("the server answered 206 without a Content-Range; the fragment was left untouched"));
    };
    let Some((first, last, total)) = content_range_facts(header) else {
        return Some(String::from("the server answered 206 with an invalid Content-Range; the fragment was left untouched"));
    };
    if first != offset {
        return Some(format!("the server answered the Range ask with a Content-Range that starts at {first} instead of {offset}; the fragment was left untouched so the next attempt can retry"));
    }
    if last < first {
        return Some(String::from("the server answered 206 with a reversed Content-Range; the fragment was left untouched"));
    }
    if expected > 0 {
        // A wildcard total is valid HTTP and is checked again by the final size/hash gate. Only a
        // contradictory numeric total is refused here; rejecting `*` would break valid CDNs.
        if let Some(total) = total {
            if total != expected {
                return Some(format!("the answer's Content-Range totals {total} bytes but the repository names {expected}; the fragment was left untouched"));
            }
        }
        if last >= expected {
            return Some(String::from("the answer's Content-Range extends past the repository size; the fragment was left untouched"));
        }
    }
    None
}

/// The ceiling a fetch with NO named size may grow the fragment to. The repository names the size of
/// every LFS weight it serves, so the normal ceiling is that exact size; this fallback exists only
/// for the size-less case, where an unbounded stream would let a hostile or buggy server fill the
/// disk before any gate runs. It is set far above the largest single GGUF file any hub serves (a
/// 36 GB shard rides well under it), so a legitimate file is never capped by it.
pub const UNKNOWN_SIZE_FALLBACK_CAP: u64 = 128 * 1024 * 1024 * 1024;

/// Stream one file from `url` into `part`, resuming when the sidecar allows it. The progress line
/// rides the same `download_runtime.log` the launcher's child writes, in the same bar spelling, so
/// every reader of that log keeps reading it. `cancel` is the session-end sweep's hand: once it is
/// raised the fetch stops between chunks and the fragment stays on disk, resumable next time.
///
/// Five guards keep the fragment honest, all BEFORE a byte is appended:
/// - identity encoding: every ask carries `Accept-Encoding: identity`, so no decompression layer can
///   ever alter byte counts or hide a Content-Length behind a gzip stream;
/// - the validator gate: when the sidecar already carries an ETag and a RESUMED ask (offset above
///   zero, a real Range header) is answered with a different one, the repository re-pushed this
///   file - the fragment resets cleanly from byte 0 and the sidecar is updated with the new
///   validator. The gate stands down at offset zero, where no Range ask went out: a fresh GET is
///   the whole file whatever validator it carries, so a CDN that alternates validators between
///   nodes resets once and completes instead of looping or being trapped in an error;
/// - the Content-Range gate: a 206 whose range does not start where the fragment sits (or whose
///   total contradicts the named size) is refused before a single byte is appended, so a bad slice
///   can never double or corrupt the fragment;
/// - the in-stream ceiling: the fragment may never grow past the size the repository names (or the
///   generous fallback when it names none), so a hostile stream cannot fill the disk;
/// - a 200 on a resume ask truncates the fragment to zero and streams THAT body directly from byte
///   0 - no retry loop, no doubling.
/// The completion gate in `finish_part` still runs after the stream and removes the fragment and its
/// sidecar together when size, hash or the GGUF end do not match.
pub async fn stream_resume(
    client: &reqwest::Client,
    url: &str,
    part: &Path,
    meta: &Path,
    want: &PartSidecar,
    log: &Path,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<u64, String> {
    use futures::StreamExt;
    use std::io::Write;
    use std::sync::atomic::Ordering;
    if crate::path_gate::path_has_reparse_point(part, true)
        || crate::path_gate::path_has_reparse_point(meta, true)
        || crate::path_gate::path_has_reparse_point(log, true)
    {
        return Err(String::from("the download fragment, sidecar or log path is a reparse point"));
    }
    let part_len = fragment_len(part)?;
    let have = sidecar_read(meta);
    let (mut start, mut reuse) = resume_plan(part_len, have.as_ref(), want);
    if reuse && !resume_reuse_allowed(have.as_ref(), want) {
        start = 0;
        reuse = false;
    }
    let stored_etag = have.as_ref().map(|h| h.etag.clone()).unwrap_or_default();
    let mut out = if reuse && start > 0 {
        std::fs::OpenOptions::new().append(true).open(part)
            .map_err(|e| format!("the fragment could not be opened for append: {e}"))?
    } else {
        if part.exists() {
            let _ = std::fs::remove_file(part);
        }
        std::fs::File::create(part).map_err(|e| format!("the fragment could not be created: {e}"))?
    };
    let mut offset = start;
    // The validator the fragment was started under: stored in the sidecar, empty when none is known.
    let mut etag_stored = stored_etag;
    // A server that changes its validator on every answer is refused after one reset, never looped.
    let mut etag_resets = 0u32;
    // The in-stream ceiling: the repository's named size when it has one, the generous fallback
    // only when it has none. A legitimate shard is never capped below its own named size.
    let cap = if want.expected_size > 0 { want.expected_size } else { UNKNOWN_SIZE_FALLBACK_CAP };
    let mut last_report = std::time::Instant::now();
    loop {
        let mut req = client.get(url).header(reqwest::header::ACCEPT_ENCODING, "identity");
        if offset > 0 {
            req = req.header("Range", format!("bytes={offset}-"));
            if want.sha256.is_empty() && strong_etag(&etag_stored) {
                req = req.header(reqwest::header::IF_RANGE, etag_stored.clone());
            }
        }
        let response = req.send().await.map_err(|e| format!("the repository could not be reached: {e}"))?;
        let status = response.status().as_u16();
        let resp_etag = response
            .headers()
            .get("x-linked-etag")
            .or_else(|| response.headers().get(reqwest::header::ETAG))
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        // A weak or missing validator is never used to authorize an append when the repository
        // has no SHA-256. With a pinned SHA, the final hash is the integrity boundary; only a
        // strong, different validator triggers the existing clean reset. HF's X-Linked-Etag is
        // preferred because it identifies the repository blob rather than a CDN representation.
        if status == 206 && offset > 0 {
            let fresh_strong = resp_etag.as_deref().map(strong_etag).unwrap_or(false);
            let mismatch = if want.sha256.is_empty() {
                !fresh_strong || resp_etag.as_deref() != Some(etag_stored.as_str())
            } else {
                !etag_stored.is_empty() && fresh_strong && resp_etag.as_deref() != Some(etag_stored.as_str())
            };
            if mismatch {
                if etag_resets >= 1 {
                    return Err("the repository changed the weight file between attempts; the fetch is stopped".to_string());
                }
                etag_resets += 1;
                drop(out);
                let _ = std::fs::remove_file(part);
                out = std::fs::File::create(part).map_err(|e| format!("the fragment could not be recreated: {e}"))?;
                offset = 0;
                etag_stored = resp_etag.clone().unwrap_or_default();
                let _ = sidecar_write(meta, &PartSidecar { etag: etag_stored.clone(), ..want.clone() });
                continue;
            }
        }
        // A freshly observed validator is recorded in the sidecar for later resumes, when none is
        // stored yet. A missing ETag is handled cleanly: nothing is stored, nothing is compared.
        // (The sidecar file IS the record here: this call returns after the stream, so no in-memory
        // copy of the validator is kept past the write.)
        if let Some(fresh) = &resp_etag {
            if etag_stored.is_empty() {
                let _ = sidecar_write(meta, &PartSidecar { etag: fresh.clone(), ..want.clone() });
            }
        }
        // The Content-Range gate, BEFORE a single 206 byte is appended. RFC 9110 requires this
        // header on a partial response; refusing a missing or malformed one prevents an unverified
        // slice from being glued onto the fragment before the final size/hash gate runs.
        if status == 206 {
            let header = response.headers().get(reqwest::header::CONTENT_RANGE).and_then(|v| v.to_str().ok());
            if let Some(reason) = partial_range_error(offset, want.expected_size, header) {
                return Err(reason);
            }
        }
        match range_outcome(status, offset, want.expected_size) {
            RangeOutcome::AlreadyWhole => {
                drop(out);
                let len = fragment_len(part)?;
                return Ok(len);
            }
            RangeOutcome::Refused => {
                return Err(format!("the repository answered {status} for the weight file"));
            }
            RangeOutcome::Restart => {
                // The server ignored the Range ask and answered with the whole body: the fragment
                // is truncated to zero and THAT 200 body is streamed directly from byte 0 below -
                // no retry loop, and the old tail is never appended to. The sidecar is updated to
                // the validator this answer carries (cleared when it carries none: the old
                // validator no longer describes a fragment that no longer exists).
                drop(out);
                let _ = std::fs::remove_file(part);
                out = std::fs::File::create(part).map_err(|e| format!("the fragment could not be recreated: {e}"))?;
                offset = 0;
                etag_stored = resp_etag.clone().unwrap_or_default();
                let _ = sidecar_write(meta, &PartSidecar { etag: etag_stored.clone(), ..want.clone() });
            }
            RangeOutcome::Append => {}
        }
        // Stream the answer body: either the 206 continuation or the 200 that restarted from zero.
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".to_string());
            }
            let chunk = chunk.map_err(|e| format!("the stream stopped mid-download: {e}"))?;
            if chunk.is_empty() {
                continue;
            }
            // The in-stream ceiling: a stream that runs past the named size is stopped HERE,
            // in-stream, and the fragment is removed with its sidecar so the next attempt starts
            // clean. The disk never fills past the ceiling, and the post-download gate never has
            // to clean up after a hostile server.
            if offset.saturating_add(chunk.len() as u64) > cap {
                drop(out);
                let _ = std::fs::remove_file(part);
                let _ = std::fs::remove_file(meta);
                return Err(format!(
                    "the stream passed the {cap} byte ceiling before the file ended; the fragment was removed so the next attempt starts clean"
                ));
            }
            out.write_all(&chunk).map_err(|e| format!("the fragment could not be written: {e}"))?;
            offset += chunk.len() as u64;
            if last_report.elapsed() >= std::time::Duration::from_secs(1) {
                last_report = std::time::Instant::now();
                let line = if want.expected_size > 0 {
                    let pct = (offset as f64 / want.expected_size as f64 * 100.0).min(100.0);
                    format!("Downloading {}: {:.2}%| | {}/{}\n", want.file, pct, offset, want.expected_size)
                } else {
                    format!("Downloading {}: {} bytes\n", want.file, offset)
                };
                let _ = std::fs::OpenOptions::new().create(true).append(true).open(log)
                    .and_then(|mut f| f.write_all(line.as_bytes()));
            }
        }
        let _ = out.flush();
        return Ok(offset);
    }
}

/// The completion gate, run BEFORE the fragment is renamed into place: the size the repository
/// names, the LFS SHA-256 when it names one, and - for a GGUF target - the same end-of-file check
/// the Models screen runs on every file it reads. A fragment that fails any of them is removed
/// together with its sidecar, so the next attempt starts from zero instead of resuming a tail
/// that just proved it cannot be trusted.
fn strict_sha256_required(want: &PartSidecar, final_path: &Path) -> bool {
    if !want.sha256.is_empty() {
        return true;
    }
    let extension = final_path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    matches!(
        extension.as_str(),
        "gguf" | "bin" | "safetensors" | "pt" | "pth" | "onnx" | "exe" | "dll" | "so" | "dylib"
    )
}

fn download_root_for_final(final_path: &Path, file: &str) -> Option<PathBuf> {
    if !download_file_name_ok(file) {
        return None;
    }
    let count = Path::new(file).components().count();
    let mut root = final_path.to_path_buf();
    for _ in 0..count {
        root = root.parent()?.to_path_buf();
    }
    Some(root)
}

pub fn finish_part(part: &Path, meta: &Path, want: &PartSidecar, final_path: &Path) -> Result<u64, String> {
    // Path failures are returned without deleting anything. In particular, a pre-existing final
    // file or its provenance is never removed by a fragment completion attempt.
    let root = download_root_for_final(final_path, &want.file)
        .ok_or_else(|| String::from("the download file name is not a safe relative path"))?;
    prepare_download_target(&root, final_path, true)?;
    if std::fs::symlink_metadata(final_path).is_ok() {
        return Err(format!("the final file already exists and was left untouched: {}", final_path.display()));
    }
    validate_existing_download_file(&root, part)?;
    let preserve_meta = verified_sidecar_read(meta).is_some();
    let fail = |reason: String| -> Result<u64, String> {
        let _ = std::fs::remove_file(part);
        if !preserve_meta {
            let _ = std::fs::remove_file(meta);
        }
        Err(reason)
    };
    if std::fs::symlink_metadata(meta).is_err() {
        return fail(String::from("the fragment has no provenance sidecar; it was not renamed"));
    }
    validate_existing_download_file(&root, meta)?;
    let recorded = match sidecar_read(meta) {
        Some(recorded) => recorded,
        None => return fail(String::from("the provenance sidecar is not readable")),
    };
    if recorded != *want {
        return fail(String::from("the fragment sidecar does not match the requested repository provenance"));
    }
    if preserve_meta {
        return Err(String::from("the completed file already has verified provenance; it was left untouched"));
    }
    if want.expected_size == 0 {
        return fail(String::from("the download has no verified size; it was not renamed or loaded"));
    }
    if strict_sha256_required(want, final_path) && want.sha256.is_empty() {
        return fail(String::from("a weight or engine binary has no repository SHA-256; it was not renamed or loaded"));
    }
    let len = std::fs::metadata(part)
        .map(|m| m.len())
        .map_err(|e| format!("the fragment could not be measured: {e}"))?;
    if len != want.expected_size {
        return fail(format!(
            "the download ended at {len} bytes but the repository names {}; the fragment was removed so the next attempt starts clean",
            want.expected_size
        ));
    }
    let digest = match sha256_file(part) {
        Ok(digest) => digest,
        Err(reason) => return fail(reason),
    };
    if !want.sha256.is_empty() && !digest.eq_ignore_ascii_case(&want.sha256) {
        return fail(format!(
            "the fragment hashes to {digest} but the repository names {}; the fragment was removed so the next attempt starts clean",
            want.sha256
        ));
    }
    let is_gguf = final_path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false);
    if is_gguf {
        let check = crate::hf_repo::gguf_size_check(part);
        if check["ok"].as_bool() != Some(true) {
            return fail(format!(
                "the GGUF check refused the download: {}; the fragment was removed so the next attempt starts clean",
                check["reason"].as_str().unwrap_or("no reason was given")
            ));
        }
    }
    let (rename_result, _) = crate::compat::rename_over(part, final_path);
    if let Err(err) = rename_result {
        return Err(format!("the fragment could not be renamed into place: {err}"));
    }
    let final_meta = match std::fs::symlink_metadata(final_path) {
        Ok(meta) if meta.is_file() && !reparse_metadata(&meta) => meta,
        _ => return Err(String::from("the renamed file is not a regular file; it is present but unverified")),
    };
    validate_existing_download_file(&root, final_path)?;
    let mtime_ms = final_meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|span| span.as_millis() as u64)
        .unwrap_or(0);
    let mut verified_want = want.clone();
    verified_want.etag = recorded.etag;
    if let Err(err) = verified_sidecar_write(meta, &verified_want, len, mtime_ms, &digest) {
        return Err(format!("the final file is present but its provenance could not be cached: {err}"));
    }
    Ok(len)
}

/// The SHA-256 of one file, streamed through the same schedule the rest of this release uses.
fn sha256_file(path: &Path) -> Result<String, String> {
    use crate::engine::moe_plan::Sha256Stream;
    let mut stream = Sha256Stream::new();
    let mut file = std::fs::File::open(path).map_err(|e| format!("the file could not be opened: {e}"))?;
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buf).map_err(|e| format!("the file could not be read: {e}"))?;
        if read == 0 {
            break;
        }
        stream.update(&buf[..read]);
    }
    Ok(stream.finish_hex())
}

/// The native fetches that are running right now, so the session-end sweep can end them with the
/// window and a second press of Download on the same file never races the first.
static NATIVE_FETCHES: Mutex<Vec<(String, std::sync::Arc<std::sync::atomic::AtomicBool>)>> = Mutex::new(Vec::new());

/// Register one running fetch under its fragment path. Returns None when a fetch for the same
/// fragment is already running - the second press is answered with that fact, never with a race.
pub fn register_native_fetch(part_key: String, cancel: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Option<()> {
    let mut slot = NATIVE_FETCHES.lock().unwrap_or_else(|held| held.into_inner());
    if slot.iter().any(|(key, _)| *key == part_key) {
        return None;
    }
    slot.push((part_key, cancel));
    Some(())
}

pub fn unregister_native_fetch(part_key: &str) {
    let mut slot = NATIVE_FETCHES.lock().unwrap_or_else(|held| held.into_inner());
    slot.retain(|(key, _)| key != part_key);
}

/// The settled state of one native fetch: what the fragment's journey ended as, and the host's own
/// sentence when it failed. The download door answers 202 "started" and runs the bytes detached, so
/// this is what the status door reads back: a gated repository's 401/403, a dead CDN or a torn
/// stream used to land only in the runtime log while the screen sat frozen on "Fetching...".
#[derive(Clone, Debug)]
pub struct FetchOutcome {
    /// "running", "done", "failed" or "cancelled".
    pub phase: String,
    /// The failure's sentence, empty unless the phase is "failed".
    pub reason: String,
    /// When the phase was recorded, milliseconds since the Unix epoch.
    pub at_ms: u64,
}

/// The outcomes of every fetch this process raised, oldest first, capped so a long session never
/// grows the map without bound. Keyed by the fragment path, the same key the cancel registry uses.
static FETCH_OUTCOMES: Mutex<Vec<(String, FetchOutcome)>> = Mutex::new(Vec::new());
/// The cap on the outcome map: the Models screen polls one file at a time, so a full shelf of
/// simultaneous fetches plus headroom for the recent past is all a session ever needs.
const FETCH_OUTCOME_CAP: usize = 128;

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Record a fetch starting: the settled outcome of any earlier attempt is dropped, so a retry is
/// never read back as the attempt before it.
pub fn note_fetch_started(part_key: &str) {
    let mut slot = FETCH_OUTCOMES.lock().unwrap_or_else(|held| held.into_inner());
    slot.retain(|(key, _)| key != part_key);
    slot.push((
        part_key.to_string(),
        FetchOutcome { phase: String::from("running"), reason: String::new(), at_ms: now_millis() },
    ));
    if slot.len() > FETCH_OUTCOME_CAP {
        let overflow = slot.len() - FETCH_OUTCOME_CAP;
        slot.drain(0..overflow);
    }
}

/// Record how a fetch settled: "done", "failed" with the reason, or "cancelled" by the window close.
pub fn note_fetch_settled(part_key: &str, phase: &str, reason: &str) {
    let mut slot = FETCH_OUTCOMES.lock().unwrap_or_else(|held| held.into_inner());
    if let Some((_, outcome)) = slot.iter_mut().find(|(key, _)| key == part_key) {
        outcome.phase = phase.to_string();
        outcome.reason = reason.to_string();
        outcome.at_ms = now_millis();
    } else {
        slot.push((
            part_key.to_string(),
            FetchOutcome { phase: phase.to_string(), reason: reason.to_string(), at_ms: now_millis() },
        ));
        if slot.len() > FETCH_OUTCOME_CAP {
            let overflow = slot.len() - FETCH_OUTCOME_CAP;
            slot.drain(0..overflow);
        }
    }
}

/// The last recorded outcome for one fragment, or None when this process never raised it.
pub fn fetch_outcome(part_key: &str) -> Option<FetchOutcome> {
    let slot = FETCH_OUTCOMES.lock().unwrap_or_else(|held| held.into_inner());
    slot.iter().find(|(key, _)| key == part_key).map(|(_, outcome)| outcome.clone())
}

/// Raise the cancel hand of every running native fetch. The session-end sweep calls this beside
/// the launcher job's own stop, so closing the window ends a native fetch the same way it ends a
/// child: the fragment stays on disk, resumable, and nothing keeps writing after the window dies.
pub fn cancel_native_fetches() {
    let slot = NATIVE_FETCHES.lock().unwrap_or_else(|held| held.into_inner());
    for (_, cancel) in slot.iter() {
        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Test-only builders for REAL GGUF v3 files: the tensor-info layout the on-disk reader must parse
/// (name, n_dims u32, dimensions u64, ggml_type u32, data-relative offset u64 - no wrapper, no
/// trailing size field), offsets measured from the start of the data section, and the data section
/// itself padded to `general.alignment`. Shared by the download tests and the hf_repo tests so one
/// layout is built one way.
#[cfg(test)]
pub(crate) mod gguf_fixture {
    use std::path::PathBuf;

    /// A temp folder under %TEMP% named `unstrata-full-*` or `unstrata-b3-*`, removed on drop even
    /// when a test panics.
    pub(crate) struct TmpDir(pub PathBuf);
    static TMP_COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    impl TmpDir {
        pub(crate) fn new(tag: &str) -> Self {
            let n = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("unstrata-b3-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            TmpDir(dir)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn u32_le(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn u64_le(out: &mut Vec<u8>, v: u64) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn align_up(v: u64, a: u64) -> u64 {
        if a == 0 { v } else { (v + a - 1) / a * a }
    }

    /// One metadata entry: a string value.
    pub(crate) fn kv_str(key: &str, val: &str) -> Vec<u8> {
        let mut out = Vec::new();
        u64_le(&mut out, key.len() as u64);
        out.extend_from_slice(key.as_bytes());
        u32_le(&mut out, 8);
        u64_le(&mut out, val.len() as u64);
        out.extend_from_slice(val.as_bytes());
        out
    }

    /// One metadata entry: a u32 value.
    pub(crate) fn kv_u32(key: &str, val: u32) -> Vec<u8> {
        let mut out = Vec::new();
        u64_le(&mut out, key.len() as u64);
        out.extend_from_slice(key.as_bytes());
        u32_le(&mut out, 4);
        u32_le(&mut out, val);
        out
    }

    /// One metadata entry: a flat array of strings, the shape the tokenizer vocabulary rides in.
    pub(crate) fn kv_str_array(key: &str, vals: &[String]) -> Vec<u8> {
        let mut out = Vec::new();
        u64_le(&mut out, key.len() as u64);
        out.extend_from_slice(key.as_bytes());
        u32_le(&mut out, 9);
        u32_le(&mut out, 8);
        u64_le(&mut out, vals.len() as u64);
        for v in vals {
            u64_le(&mut out, v.len() as u64);
            out.extend_from_slice(v.as_bytes());
        }
        out
    }

    /// One tensor of the fixture: name, dimensions and ggml type.
    pub(crate) struct TensorSpec<'a> {
        pub name: &'a str,
        pub dims: &'a [u64],
        pub ggml_type: u32,
    }

    /// Builds a real GGUF v3 file: magic, version 3, counts, the metadata entries, the tensor-info
    /// table with DATA-RELATIVE offsets (the first tensor sits at offset 0), zero padding to the
    /// alignment, then the data section with every tensor placed at its offset. Offsets are assigned
    /// sequentially, each aligned to the file's alignment, exactly as gguf-split and llama.cpp write.
    /// With `reverse_info_order` the tensor-info ENTRIES are written in reverse order while each
    /// keeps its own offset: a real file may list its tensors in any order, and the reader must take
    /// the furthest end over ALL of them, never assume sorted offsets.
    pub(crate) fn gguf_v3(kv: &[Vec<u8>], tensors: &[TensorSpec], alignment: u64, reverse_info_order: bool) -> Vec<u8> {
        let mut header: Vec<u8> = Vec::new();
        header.extend_from_slice(b"GGUF");
        u32_le(&mut header, 3);
        u64_le(&mut header, tensors.len() as u64);
        u64_le(&mut header, kv.len() as u64);
        for entry in kv {
            header.extend_from_slice(entry);
        }
        let mut offsets: Vec<u64> = Vec::new();
        let mut sizes: Vec<u64> = Vec::new();
        let mut next: u64 = 0;
        for t in tensors {
            offsets.push(next);
            let size = crate::engine::gguf::tensor_byte_size(t.ggml_type, t.dims)
                .expect("the fixture only uses ggml types this release knows");
            sizes.push(size);
            next = align_up(next + size, alignment);
        }
        let order: Vec<usize> = if reverse_info_order { (0..tensors.len()).rev().collect() } else { (0..tensors.len()).collect() };
        for i in order {
            let t = &tensors[i];
            u64_le(&mut header, t.name.len() as u64);
            header.extend_from_slice(t.name.as_bytes());
            u32_le(&mut header, t.dims.len() as u32);
            for d in t.dims {
                u64_le(&mut header, *d);
            }
            u32_le(&mut header, t.ggml_type);
            u64_le(&mut header, offsets[i]);
        }
        // The data section starts at the aligned end of the tensor-info table, but ONLY when there
        // are tensors: the official reader skips the data-section padding when tensor_count is 0,
        // and a 0-tensor file must not declare an end past its own bytes.
        let header_len = header.len() as u64;
        let data_start = if tensors.is_empty() { header_len } else { align_up(header_len, alignment) };
        let data_len = offsets.iter().zip(sizes.iter()).map(|(o, s)| o + s).max().unwrap_or(0);
        let mut file = header;
        file.extend(std::iter::repeat(0u8).take((data_start - header_len) as usize));
        let base = file.len();
        file.resize(base + data_len as usize, 0);
        for (i, t) in tensors.iter().enumerate() {
            let size = crate::engine::gguf::tensor_byte_size(t.ggml_type, t.dims).unwrap() as usize;
            let start = data_start as usize + offsets[i] as usize;
            for pos in 0..size {
                file[start + pos] = ((i as u64 * 31 + pos as u64) % 251) as u8;
            }
        }
        file
    }
}

/// The in-test mock CDN: one loopback `TcpListener` answering pre-programmed steps, the REAL Rust
/// download path driven against it over real HTTP. It records the Range header and the
/// Accept-Encoding header of every request so a test can pin what the client actually asked for,
/// and a step may cut its body short to simulate an interrupted transfer.
#[cfg(test)]
pub(crate) mod mock_cdn {
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// One programmed answer. `cut_after` sends only that many body bytes and then drops the
    /// connection - the shape an interrupted transfer leaves on the wire.
    pub(crate) struct CdnStep {
        pub status: u16,
        pub etag: Option<String>,
        pub content_range: Option<String>,
        pub body: Vec<u8>,
        pub cut_after: Option<usize>,
    }

    pub(crate) struct MockCdn {
        pub url: String,
        range_log: Arc<Mutex<Vec<Option<String>>>>,
        encoding_log: Arc<Mutex<Vec<Option<String>>>>,
        // The accept loop's handle: kept so the loop outlives the test body, never read.
        _accept: tokio::task::JoinHandle<()>,
    }

    impl MockCdn {
        /// The Range header of every request that arrived, in order; None when the request carried
        /// no Range header at all.
        pub(crate) fn range_log(&self) -> Vec<Option<String>> {
            self.range_log.lock().unwrap_or_else(|held| held.into_inner()).clone()
        }

        /// The Accept-Encoding header of every request that arrived, in order.
        pub(crate) fn encoding_log(&self) -> Vec<Option<String>> {
            self.encoding_log.lock().unwrap_or_else(|held| held.into_inner()).clone()
        }
    }

    fn reason(status: u16) -> &'static str {
        match status {
            200 => "OK",
            206 => "Partial Content",
            416 => "Range Not Satisfiable",
            _ => "Error",
        }
    }

    /// Binds 127.0.0.1 on an ephemeral port (never 8080) and serves the steps, one answer per
    /// request, closing each connection after its answer like a server that honours Connection: close.
    pub(crate) async fn spawn(steps: Vec<CdnStep>) -> MockCdn {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let steps = Arc::new(Mutex::new(std::collections::VecDeque::from(steps)));
        let range_log: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let encoding_log: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let log = range_log.clone();
        let enc = encoding_log.clone();
        let accept = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let steps = steps.clone();
                let log = log.clone();
                let enc = enc.clone();
                tokio::spawn(async move {
                    let mut stream = stream;
                    let mut head: Vec<u8> = Vec::new();
                    let mut scratch = [0u8; 4096];
                    let served = loop {
                        let n = match stream.read(&mut scratch).await {
                            Ok(0) => break None,
                            Ok(n) => n,
                            Err(_) => break None,
                        };
                        head.extend_from_slice(&scratch[..n]);
                        if head.windows(4).any(|w| w == b"\r\n\r\n") || head.len() > 65536 {
                            break Some(head);
                        }
                    };
                    let Some(head) = served else { return };
                    let text = String::from_utf8_lossy(&head).to_string();
                    let header_value = |name: &str| {
                        text.lines()
                            .find(|l| l.to_ascii_lowercase().starts_with(name))
                            .and_then(|l| l.split_once(':').map(|(_, v)| v.trim().to_string()))
                    };
                    {
                        let mut l = log.lock().unwrap_or_else(|held| held.into_inner());
                        l.push(header_value("range:"));
                    }
                    {
                        let mut l = enc.lock().unwrap_or_else(|held| held.into_inner());
                        l.push(header_value("accept-encoding:"));
                    }
                    let step = { steps.lock().unwrap_or_else(|held| held.into_inner()).pop_front() };
                    let Some(step) = step else { return };
                    let mut resp: Vec<u8> = Vec::new();
                    resp.extend_from_slice(format!("HTTP/1.1 {} {}\r\n", step.status, reason(step.status)).as_bytes());
                    if let Some(etag) = &step.etag {
                        resp.extend_from_slice(format!("ETag: {etag}\r\n").as_bytes());
                    }
                    if let Some(cr) = &step.content_range {
                        resp.extend_from_slice(format!("Content-Range: {cr}\r\n").as_bytes());
                    }
                    resp.extend_from_slice(format!("Content-Length: {}\r\n", step.body.len()).as_bytes());
                    resp.extend_from_slice(b"Connection: close\r\n\r\n");
                    let sent = step.cut_after.unwrap_or(step.body.len());
                    resp.extend_from_slice(&step.body[..sent.min(step.body.len())]);
                    let _ = stream.write_all(&resp).await;
                    let _ = stream.shutdown().await;
                });
            }
        });
        MockCdn {
            url: format!("http://127.0.0.1:{port}/weights/model.gguf"),
            range_log,
            encoding_log,
            _accept: accept,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::gguf_fixture::{gguf_v3, kv_str, kv_u32, TensorSpec, TmpDir};
    use super::mock_cdn::{spawn, CdnStep};
    use super::*;

    fn want_for(body: &[u8], sha: &str) -> PartSidecar {
        PartSidecar {
            repo: String::from("org/t"),
            file: String::from("m.gguf"),
            revision: String::from("abc123"),
            expected_size: body.len() as u64,
            sha256: sha.to_string(),
            etag: String::new(),
        }
    }

    /// The resume decision: a fragment continues only while its sidecar names the same repository,
    /// file, revision, size and hash AND some of it is there. A changed revision, a changed size, a
    /// missing sidecar or an empty fragment all start from zero - a stale tail is never glued onto
    /// an updated file.
    #[test]
    fn a_fragment_resumes_only_while_its_sidecar_still_names_the_same_file() {
        let want = PartSidecar {
            repo: String::from("unsloth/Qwen4-35B-A3B-GGUF"),
            file: String::from("Q4_K_M/model.gguf"),
            revision: String::from("abc123"),
            expected_size: 20_000_000_000,
            sha256: String::from("deadbeef"),
            etag: String::new(),
        };
        // A matching sidecar with bytes on disk: resume from the fragment's own length.
        assert_eq!(resume_plan(4096, Some(&want), &want), (4096, true));
        // The same file under a new revision: the fragment is stale, start from zero.
        let moved = PartSidecar { revision: String::from("fed321"), ..want.clone() };
        assert_eq!(resume_plan(4096, Some(&moved), &want), (0, false));
        // A repository that re-pushed the file at a different size: start from zero.
        let resized = PartSidecar { expected_size: 19_999_999_999, ..want.clone() };
        assert_eq!(resume_plan(4096, Some(&resized), &want), (0, false));
        // No sidecar at all: start from zero.
        assert_eq!(resume_plan(4096, None, &want), (0, false));
        // An empty fragment: there is nothing to resume, even with a matching sidecar.
        assert_eq!(resume_plan(0, Some(&want), &want), (0, false));
        // The validator is not provenance: a sidecar that merely learned its ETag still resumes.
        let learned = PartSidecar { etag: String::from("\"v1\""), ..want.clone() };
        assert_eq!(resume_plan(4096, Some(&learned), &want), (4096, true));
    }

    #[test]
    fn fragment_measurement_distinguishes_missing_from_invalid_targets() {
        let tmp = TmpDir::new("fragment-length");
        assert_eq!(fragment_len(&tmp.0.join("missing.part")).expect("missing fragment"), 0);
        let directory = tmp.0.join("directory.part");
        std::fs::create_dir(&directory).expect("directory fixture");
        assert!(fragment_len(&directory).is_err(), "a directory is not a download fragment");
    }

    #[test]
    fn weak_validators_only_resume_without_a_pinned_sha_when_they_are_strong() {
        let want = PartSidecar {
            repo: String::from("org/name"),
            file: String::from("w.gguf"),
            revision: String::from("sha"),
            expected_size: 123,
            sha256: String::new(),
            etag: String::new(),
        };
        let weak = PartSidecar { etag: String::from("W/\"etag-1\""), ..want.clone() };
        let strong = PartSidecar { etag: String::from("\"etag-1\""), ..want.clone() };
        assert!(!strong_etag(&weak.etag));
        assert!(strong_etag(&strong.etag));
        assert!(!resume_reuse_allowed(Some(&weak), &want));
        assert!(resume_reuse_allowed(Some(&strong), &want));
        let pinned = PartSidecar { sha256: String::from("abc"), ..want.clone() };
        assert!(resume_reuse_allowed(Some(&weak), &pinned), "the final SHA-256 gate covers a pinned download");
    }

    /// The sidecar round-trips through the file the fragment sits beside, the stored validator
    /// included.
    #[test]
    fn the_sidecar_round_trips_through_its_file() {
        let tmp = TmpDir::new("sidecar");
        let meta = tmp.0.join("model.gguf.part.json");
        let want = PartSidecar {
            repo: String::from("org/name"),
            file: String::from("w.gguf"),
            revision: String::from("sha"),
            expected_size: 123,
            sha256: String::from("abc"),
            etag: String::from("W/\"etag-1\""),
        };
        sidecar_write(&meta, &want).unwrap();
        let read = sidecar_read(&meta).expect("the sidecar reads back");
        assert_eq!(read.repo, want.repo);
        assert_eq!(read.file, want.file);
        assert_eq!(read.revision, want.revision);
        assert_eq!(read.expected_size, want.expected_size);
        assert_eq!(read.sha256, want.sha256);
        assert_eq!(read.etag, want.etag, "the stored validator rides the round trip, weak spelling included");
    }

    /// The Range answer decides the fragment's fate: 206 appends, a 200 that IGNORES a Range ask
    /// restarts from zero, a 200 to a plain GET at offset zero IS the fresh download, 416 means the
    /// fragment already reaches the named size, anything else is refused.
    #[test]
    fn the_range_answer_decides_the_fragments_fate() {
        assert_eq!(range_outcome(206, 100, 500), RangeOutcome::Append);
        assert_eq!(range_outcome(200, 100, 500), RangeOutcome::Restart, "a 200 to a Range ask never appends");
        assert_eq!(range_outcome(200, 0, 500), RangeOutcome::Append, "a fresh GET with no Range header answers 200: that IS the download");
        assert_eq!(range_outcome(200, 0, 0), RangeOutcome::Append, "and so it is at offset zero with no named size");
        assert_eq!(range_outcome(416, 500, 500), RangeOutcome::AlreadyWhole);
        assert_eq!(range_outcome(416, 100, 0), RangeOutcome::Restart, "with no named size a 416 restarts");
        assert_eq!(range_outcome(404, 100, 500), RangeOutcome::Refused);
        assert_eq!(range_outcome(500, 100, 500), RangeOutcome::Refused);
    }

    /// The Content-Range parser reads the `bytes first-last/total` shape and refuses anything else.
    #[test]
    fn the_content_range_parser_reads_only_the_byte_range_shape() {
        assert_eq!(content_range_facts("bytes 5000-9999/10000"), Some((5000, 9999, Some(10000))));
        assert_eq!(content_range_facts("bytes 0-65535/*"), Some((0, 65535, None)));
        assert_eq!(content_range_facts("bytes=100-200/300"), Some((100, 200, Some(300))), "the mixed spelling is tolerated");
        assert_eq!(content_range_facts("items 0-9/10"), None, "a non-byte unit is not this shape");
        assert_eq!(content_range_facts("bytes abc/10"), None, "a non-numeric range is not this shape");
        assert_eq!(content_range_facts("garbage"), None);
        assert_eq!(content_range_facts("bytes 0-9/abc"), None, "a malformed numeric total is not a wildcard");
        assert_eq!(content_range_facts("bytes 0-9/"), None, "an empty total is not a wildcard");
    }

    #[test]
    fn partial_range_gate_rejects_missing_or_contradictory_metadata() {
        assert!(partial_range_error(5000, 10000, None).is_some(), "a 206 without Content-Range is refused");
        assert!(partial_range_error(5000, 10000, Some("garbage")).is_some());
        assert!(partial_range_error(5000, 10000, Some("bytes 0-9999/10000")).is_some());
        assert!(partial_range_error(5000, 10000, Some("bytes 5000-9999/*")).is_none(), "a wildcard total remains compatible and is checked at completion");
        assert!(partial_range_error(5000, 10000, Some("bytes 5000-10000/10000")).is_some(), "the range cannot extend past the file");
        assert!(partial_range_error(5000, 10000, Some("bytes 5000-9999/10001")).is_some(), "a contradictory numeric total is refused");
        assert!(partial_range_error(5000, 10000, Some("bytes 5000-9999/abc")).is_some(), "a malformed total is not treated as a wildcard");
        assert!(partial_range_error(5000, 10000, Some("bytes 5000-9999/10000")).is_none());
        assert!(partial_range_error(5000, 0, Some("bytes 5000-9999/*")).is_none(), "unknown total sizes remain supported");
    }

    /// The completion gate runs before the rename: size, then hash, then the GGUF end. A fragment
    /// that fails any of them is removed together with its sidecar - the sidecar still matches the
    /// repository, so a kept fragment would be resumed tail-first and fail the same check forever -
    /// and the next attempt therefore starts from zero.
    #[test]
    fn the_completion_gate_checks_size_hash_and_gguf_end_before_the_rename() {
        let tmp = TmpDir::new("gate");
        let dir = &tmp.0;
        let (part, meta) = part_paths(dir, "w.bin");
        let body = b"the whole truth and nothing but".to_vec();
        std::fs::write(&part, &body).unwrap();
        sidecar_write(&meta, &PartSidecar { repo: String::from("r"), file: String::from("w.bin"), revision: String::from("s"), expected_size: 0, sha256: String::new(), etag: String::new() }).unwrap();
        let final_path = dir.join("w.bin");

        // The size the repository names does not match: refused, and the fragment is removed with
        // its sidecar so the next press cannot resume the tail that just failed.
        let wrong_size = PartSidecar { repo: String::from("r"), file: String::from("w.bin"), revision: String::from("s"), expected_size: body.len() as u64 + 1, sha256: String::new(), etag: String::new() };
        sidecar_write(&meta, &wrong_size).unwrap();
        let refused = finish_part(&part, &meta, &wrong_size, &final_path);
        assert!(refused.is_err(), "a size mismatch is refused");
        assert!(!part.exists(), "the refused fragment is removed, not kept for a doomed resume");
        assert!(!meta.exists(), "the sidecar goes with the fragment it describes");

        // The hash the repository names does not match: refused, fragment removed.
        std::fs::write(&part, &body).unwrap();
        let wrong_hash = PartSidecar { expected_size: body.len() as u64, sha256: String::from("0".repeat(64)), ..wrong_size.clone() };
        sidecar_write(&meta, &wrong_hash).unwrap();
        assert!(finish_part(&part, &meta, &wrong_hash, &final_path).is_err(), "a hash mismatch is refused");
        assert!(!part.exists(), "a fragment that fails its hash is removed too");

        // The right size and the right hash: the fragment lands and its verified sidecar remains.
        std::fs::write(&part, &body).unwrap();
        let digest = crate::engine::moe_plan::sha256_hex(&body);
        let whole = PartSidecar { expected_size: body.len() as u64, sha256: digest, ..wrong_size.clone() };
        sidecar_write(&meta, &whole).unwrap();
        assert!(finish_part(&part, &meta, &whole, &final_path).is_ok(), "the verified fragment lands");
        assert!(final_path.exists(), "the verified fragment is renamed into place");
        assert!(!part.exists(), "the fragment name is gone after the rename");
        assert!(verified_sidecar_read(&meta).is_some(), "the completed file keeps cached verified provenance");
        assert_eq!(std::fs::read(&final_path).unwrap(), body, "the bytes that landed are the bytes that were checked");

        // A REAL GGUF v3 file whose data section runs past the file's end is refused by the GGUF
        // check too: the header declares the end, the file stops short, the fragment is removed.
        let mut full = gguf_v3(
            &[kv_str("general.architecture", "llama")],
            &[TensorSpec { name: "t", dims: &[64, 64], ggml_type: 2 }],
            32,
            false,
        );
        full.truncate(full.len() - 16);
        let gguf_part = dir.join("m.gguf.part");
        let gguf_meta = dir.join("m.gguf.part.json");
        std::fs::write(&gguf_part, &full).unwrap();
        let gguf_want = PartSidecar { expected_size: full.len() as u64, sha256: crate::engine::moe_plan::sha256_hex(&full), repo: String::from("r"), file: String::from("m.gguf"), revision: String::from("s"), etag: String::new() };
        sidecar_write(&gguf_meta, &gguf_want).unwrap();
        let gguf_final = dir.join("m.gguf");
        let refused = finish_part(&gguf_part, &gguf_meta, &gguf_want, &gguf_final);
        assert!(refused.is_err(), "a GGUF that runs past its own end is refused: {refused:?}");
        assert!(!gguf_part.exists(), "the refused GGUF fragment is removed like any other failure");
        assert!(!gguf_final.exists(), "the refused GGUF is never renamed into place");
    }

    // ---------- the real runtime path against the in-test mock CDN ----------

    #[test]
    fn an_unverified_download_is_refused_before_the_rename() {
        let tmp = TmpDir::new("unverified");
        let (part, meta) = part_paths(&tmp.0, "w.bin");
        let body = b"verified bytes only".to_vec();
        std::fs::write(&part, &body).unwrap();
        sidecar_write(&meta, &PartSidecar {
            repo: String::from("r"),
            file: String::from("w.bin"),
            revision: String::from("s"),
            expected_size: body.len() as u64,
            sha256: String::new(),
            etag: String::new(),
        })
        .unwrap();
        let final_path = tmp.0.join("w.bin");
        assert!(finish_part(&part, &meta, &PartSidecar {
            repo: String::from("r"),
            file: String::from("w.bin"),
            revision: String::from("s"),
            expected_size: body.len() as u64,
            sha256: String::new(),
            etag: String::new(),
        }, &final_path).is_err());
        assert!(!final_path.exists(), "an unverified file never lands");
    }

    #[test]
    fn non_lfs_json_gets_cached_verification_but_engine_binaries_need_sha256() {
        let tmp = TmpDir::new("non-lfs");
        let body = b"{\"architecture\":\"test\"}".to_vec();
        let (part, meta) = part_paths(&tmp.0, "config.json");
        std::fs::write(&part, &body).unwrap();
        let want = PartSidecar {
            repo: String::from("org/name"),
            file: String::from("config.json"),
            revision: String::from("abc123"),
            expected_size: body.len() as u64,
            sha256: String::new(),
            etag: String::new(),
        };
        sidecar_write(&meta, &want).unwrap();
        let final_path = tmp.0.join("config.json");
        finish_part(&part, &meta, &want, &final_path).expect("a small non-LFS JSON file can land");
        let proven = verified_sidecar_read(&meta).expect("the JSON digest is cached");
        assert_eq!(proven.verified_size, body.len() as u64);
        assert_eq!(proven.verified_sha256, crate::engine::moe_plan::sha256_hex(&body));

        let (part, meta) = part_paths(&tmp.0, "llama-server.exe");
        std::fs::write(&part, b"not a verified executable").unwrap();
        let want = PartSidecar {
            repo: String::from("org/name"),
            file: String::from("llama-server.exe"),
            revision: String::from("abc123"),
            expected_size: 25,
            sha256: String::new(),
            etag: String::new(),
        };
        sidecar_write(&meta, &want).unwrap();
        let final_path = tmp.0.join("llama-server.exe");
        assert!(finish_part(&part, &meta, &want, &final_path).is_err(), "an engine binary without SHA-256 is refused");
        assert!(!final_path.exists(), "the refused executable is never renamed");
    }

    #[test]
    fn download_paths_reject_traversal_and_non_regular_targets() {
        let tmp = TmpDir::new("paths");
        assert!(download_paths(&tmp.0, "../outside.bin", true).is_err(), "dot-dot is refused");
        assert!(download_paths(&tmp.0, "/absolute.bin", true).is_err(), "an absolute name is refused");
        let directory = tmp.0.join("config.json");
        std::fs::create_dir(&directory).unwrap();
        assert!(prepare_download_target(&tmp.0, &directory, true).is_err(), "a directory is not a regular download file");
    }

    /// (a) A fresh download (offset zero, no Range header, a plain 200) completes cleanly against
    /// the real Rust stream: real GGUF v3 layout, data-relative offsets, SHA-256 verified by the
    /// completion gate, identity encoding on the wire, and the response ETag stored for resumes.
    #[tokio::test]
    async fn a_fresh_download_completes_the_real_gguf_v3_stream_and_lands() {
        let tmp = TmpDir::new("fresh");
        let tensors = [
            TensorSpec { name: "blk.0.weight", dims: &[64, 64], ggml_type: 2 },
            TensorSpec { name: "output.weight", dims: &[512, 256], ggml_type: 30 },
        ];
        let kv = vec![kv_str("general.architecture", "llama"), kv_u32("general.alignment", 32)];
        let body = gguf_v3(&kv, &tensors, 32, false);
        let sha = crate::engine::moe_plan::sha256_hex(&body);
        let cdn = spawn(vec![CdnStep { status: 200, etag: Some(String::from("\"fresh-v1\"")), content_range: None, body: body.clone(), cut_after: None }]).await;
        let (part, meta) = part_paths(&tmp.0, "m.gguf");
        let want = want_for(&body, &sha);
        sidecar_write(&meta, &want).unwrap();
        let log = tmp.0.join(DOWNLOAD_LOG);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let client = reqwest::Client::new();
        let got = stream_resume(&client, &cdn.url, &part, &meta, &want, &log, &cancel).await.expect("the fresh stream completes");
        assert_eq!(got, body.len() as u64);
        assert_eq!(std::fs::read(&part).unwrap(), body, "the fragment holds exactly the bytes the repository served");
        assert_eq!(cdn.range_log(), vec![None], "a fresh GET carries no Range header");
        assert_eq!(cdn.encoding_log(), vec![Some(String::from("identity"))], "the ask carries Accept-Encoding: identity");
        assert_eq!(sidecar_read(&meta).unwrap().etag, "\"fresh-v1\"", "the response validator is stored for later resumes");
        let final_path = tmp.0.join("m.gguf");
        assert!(finish_part(&part, &meta, &want, &final_path).is_ok(), "the gate lands the verified fragment");
        assert_eq!(std::fs::read(&final_path).unwrap(), body);
        assert!(!part.exists(), "the fragment name is consumed by the rename");
        let proven = verified_sidecar_read(&meta).expect("the completed file keeps verified provenance");
        assert_eq!(proven.verified_sha256, sha, "the cached digest is the verified SHA-256");
        assert_eq!(proven.base.etag, "\"fresh-v1\"", "the response validator survives completion");
        let check = crate::hf_repo::gguf_size_check(&final_path);
        assert_eq!(check["ok"], serde_json::json!(true), "the real GGUF v3 layout passes the EOF gate: {}", check["reason"]);
    }

    /// (b) An interrupted download leaves the `.part` plus its sidecar; a Range ask answered with a
    /// 206 whose Content-Range matches resumes from the fragment's own length and lands byte-identical.
    #[tokio::test]
    async fn an_interrupted_download_resumes_over_206_and_completes() {
        let tmp = TmpDir::new("resume");
        // No general.alignment in the header: the reader must default to 32 like the spec says.
        let tensors = [TensorSpec { name: "blk.0.weight", dims: &[256, 256], ggml_type: 2 }];
        let body = gguf_v3(&[kv_str("general.architecture", "llama")], &tensors, 32, false);
        let split = 5000;
        assert!(body.len() > split + 1000, "the fixture is larger than the cut point");
        let sha = crate::engine::moe_plan::sha256_hex(&body);
        let last_byte = body.len() - 1;
        let total_bytes = body.len();
        let resume_cr = format!("bytes {split}-{last_byte}/{total_bytes}");
        let cdn = spawn(vec![
            CdnStep { status: 200, etag: Some(String::from("\"r1\"")), content_range: None, body: body.clone(), cut_after: Some(split) },
            CdnStep {
                status: 206,
                etag: Some(String::from("\"r1\"")),
                content_range: Some(resume_cr),
                body: body[split..].to_vec(),
                cut_after: None,
            },
        ]).await;
        let (part, meta) = part_paths(&tmp.0, "m.gguf");
        let want = want_for(&body, &sha);
        sidecar_write(&meta, &want).unwrap();
        let log = tmp.0.join(DOWNLOAD_LOG);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let client = reqwest::Client::new();
        let first = stream_resume(&client, &cdn.url, &part, &meta, &want, &log, &cancel).await;
        assert!(first.is_err(), "the cut stream stops with an error, not a silent completion");
        let part_len = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        assert_eq!(part_len, split as u64, "the interrupted fragment keeps exactly the prefix it received");
        assert!(meta.exists(), "the sidecar stays beside the fragment: it is resumable");
        let got = stream_resume(&client, &cdn.url, &part, &meta, &want, &log, &cancel).await.expect("the resume completes");
        assert_eq!(got, body.len() as u64);
        assert_eq!(std::fs::read(&part).unwrap(), body, "the resumed fragment is byte-identical, no doubling");
        assert_eq!(cdn.range_log(), vec![None, Some(format!("bytes={split}-"))], "the resume asks for exactly the prefix it holds");
        let final_path = tmp.0.join("m.gguf");
        assert!(finish_part(&part, &meta, &want, &final_path).is_ok());
        assert_eq!(std::fs::read(&final_path).unwrap(), body);
    }

    /// (c) A server answering 200 instead of 206 on a RESUME ask (offset above zero) truncates the
    /// fragment to zero and streams THAT body directly: one request, no retry loop, no doubling.
    #[tokio::test]
    async fn a_200_on_a_resume_ask_truncates_and_streams_directly_without_doubling() {
        let tmp = TmpDir::new("restart");
        let tensors = [TensorSpec { name: "blk.0.weight", dims: &[256, 256], ggml_type: 2 }];
        let body = gguf_v3(&[kv_str("general.architecture", "llama")], &tensors, 32, false);
        let split = 5000;
        let sha = crate::engine::moe_plan::sha256_hex(&body);
        // The server ignores the Range ask and answers with the whole body - exactly once.
        let cdn = spawn(vec![CdnStep { status: 200, etag: None, content_range: None, body: body.clone(), cut_after: None }]).await;
        let (part, meta) = part_paths(&tmp.0, "m.gguf");
        let want = want_for(&body, &sha);
        sidecar_write(&meta, &want).unwrap();
        std::fs::write(&part, &body[..split]).unwrap();
        let log = tmp.0.join(DOWNLOAD_LOG);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let client = reqwest::Client::new();
        let got = stream_resume(&client, &cdn.url, &part, &meta, &want, &log, &cancel).await.expect("the restart completes");
        assert_eq!(got, body.len() as u64);
        assert_eq!(std::fs::read(&part).unwrap(), body, "the fragment restarts from zero: the old tail is not appended, nothing doubles");
        assert_eq!(cdn.range_log(), vec![Some(format!("bytes={split}-"))], "the direct stream needs exactly ONE request: no retry loop");
        let final_path = tmp.0.join("m.gguf");
        assert!(finish_part(&part, &meta, &want, &final_path).is_ok());
        assert_eq!(std::fs::read(&final_path).unwrap(), body);
    }

    /// (d) A bad 206 whose Content-Range does not start where the fragment sits is refused BEFORE
    /// any byte is appended: the fragment is left untouched, never doubled, never corrupted.
    #[tokio::test]
    async fn a_bad_content_range_start_is_refused_before_any_byte_is_appended() {
        let tmp = TmpDir::new("crange");
        let tensors = [TensorSpec { name: "blk.0.weight", dims: &[256, 256], ggml_type: 2 }];
        let body = gguf_v3(&[kv_str("general.architecture", "llama")], &tensors, 32, false);
        let split = 5000;
        let sha = crate::engine::moe_plan::sha256_hex(&body);
        // The 206 claims a range that starts at byte 0 even though the ask was for bytes 5000-.
        let cdn = spawn(vec![CdnStep {
            status: 206,
            etag: None,
            content_range: Some(format!("bytes 0-{}/{})", body.len() - 1, body.len())),
            body: body[split..].to_vec(),
            cut_after: None,
        }]).await;
        let (part, meta) = part_paths(&tmp.0, "m.gguf");
        let want = want_for(&body, &sha);
        let seeded = PartSidecar { etag: String::new(), ..want.clone() };
        sidecar_write(&meta, &seeded).unwrap();
        std::fs::write(&part, &body[..split]).unwrap();
        let log = tmp.0.join(DOWNLOAD_LOG);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let client = reqwest::Client::new();
        let err = stream_resume(&client, &cdn.url, &part, &meta, &want, &log, &cancel).await.expect_err("the bad slice is refused");
        assert!(err.contains("Content-Range"), "the refusal names the Content-Range: {err}");
        assert_eq!(std::fs::metadata(&part).unwrap().len(), split as u64, "the fragment is untouched: no appended slice, no doubling");
        assert_eq!(std::fs::read(&part).unwrap(), body[..split], "the fragment still holds exactly the prefix it held");

        // The same guard on the total: a Content-Range whose start matches but whose total
        // contradicts the named size is refused before any byte is appended.
        let tmp = TmpDir::new("crange-total");
        let last_byte = body.len() - 1;
        let wrong_total = body.len() + 1000;
        let cdn = spawn(vec![CdnStep {
            status: 206,
            etag: None,
            content_range: Some(format!("bytes {split}-{last_byte}/{wrong_total}")),
            body: body[split..].to_vec(),
            cut_after: None,
        }]).await;
        let (part, meta) = part_paths(&tmp.0, "m.gguf");
        sidecar_write(&meta, &seeded).unwrap();
        std::fs::write(&part, &body[..split]).unwrap();
        let err = stream_resume(&client, &cdn.url, &part, &meta, &want, &tmp.0.join(DOWNLOAD_LOG), &cancel).await.expect_err("the contradictory total is refused");
        assert!(err.contains("totals"), "the refusal names the total: {err}");
        assert_eq!(std::fs::metadata(&part).unwrap().len(), split as u64, "the fragment is untouched");
    }

    /// (e) An ETag mismatch during resume resets the `.part` cleanly from byte 0 BEFORE any 206 byte
    /// is appended, overwrites the sidecar with the new validator, and an alternating CDN never
    /// traps the fetcher: the validator gate guards a fragment that is RESUMED (a real Range ask),
    /// and a fresh GET at offset zero is answered with the whole file whatever validator it carries.
    #[tokio::test]
    async fn an_etag_mismatch_resets_the_fragment_and_updates_the_sidecar_bounded() {
        let tmp = TmpDir::new("etag");
        let tensors = [TensorSpec { name: "blk.0.weight", dims: &[256, 256], ggml_type: 2 }];
        let body = gguf_v3(&[kv_str("general.architecture", "llama")], &tensors, 32, false);
        let split = 5000;
        let sha = crate::engine::moe_plan::sha256_hex(&body);
        let last_byte = body.len() - 1;
        let total_bytes = body.len();
        let repush_cr = format!("bytes {split}-{last_byte}/{total_bytes}");
        let cdn = spawn(vec![
            // The 206 answers with a NEW validator: the repository re-pushed this file.
            CdnStep {
                status: 206,
                etag: Some(String::from("\"new\"")),
                content_range: Some(repush_cr),
                body: body[split..].to_vec(),
                cut_after: None,
            },
            // After the clean reset the fragment re-asks as a fresh GET and gets the whole file.
            CdnStep { status: 200, etag: Some(String::from("\"new\"")), content_range: None, body: body.clone(), cut_after: None },
        ]).await;
        let (part, meta) = part_paths(&tmp.0, "m.gguf");
        let want = want_for(&body, &sha);
        let seeded = PartSidecar { etag: String::from("\"old\""), ..want.clone() };
        sidecar_write(&meta, &seeded).unwrap();
        // A stale fragment whose first bytes no longer match the file the repository serves now.
        let mut stale = body[..split].to_vec();
        stale[0] ^= 0xFF;
        std::fs::write(&part, &stale).unwrap();
        let log = tmp.0.join(DOWNLOAD_LOG);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let client = reqwest::Client::new();
        let got = stream_resume(&client, &cdn.url, &part, &meta, &want, &log, &cancel).await.expect("the reset stream completes");
        assert_eq!(got, body.len() as u64);
        assert_eq!(std::fs::read(&part).unwrap(), body, "the stale tail is dropped, not stitched: the fragment is the served file, byte for byte");
        assert_eq!(sidecar_read(&meta).unwrap().etag, "\"new\"", "the sidecar carries the new validator after the reset");
        assert_eq!(cdn.range_log(), vec![Some(format!("bytes={split}-")), None]);
        let final_path = tmp.0.join("m.gguf");
        assert!(finish_part(&part, &meta, &want, &final_path).is_ok());
        assert_eq!(std::fs::read(&final_path).unwrap(), body);

        // The alternating-CDN regression: a server that answers the resume ask with a NEW validator
        // resets the fragment cleanly once, and the fresh GET that follows is answered with yet
        // another validator (CDN nodes alternate). The offset-zero gate stands down - no Range ask
        // went out, so the validator says nothing about a fragment starting from scratch - and the
        // fetch completes instead of being trapped in an unrecoverable error loop.
        let tmp = TmpDir::new("etag-alt");
        let loop_last = body.len() - 1;
        let loop_total = body.len();
        let loop_cr = format!("bytes {split}-{loop_last}/{loop_total}");
        let cdn = spawn(vec![
            CdnStep {
                status: 206,
                etag: Some(String::from("\"v2\"")),
                content_range: Some(loop_cr),
                body: body[split..].to_vec(),
                cut_after: None,
            },
            // Even the fresh GET (no Range) is answered with a 206 carrying yet another validator:
            // the gate stands down at offset zero and the whole file streams in.
            CdnStep {
                status: 206,
                etag: Some(String::from("\"v3\"")),
                content_range: Some(format!("bytes 0-{}/{}", body.len() - 1, body.len())),
                body: body.clone(),
                cut_after: None,
            },
        ]).await;
        let (part, meta) = part_paths(&tmp.0, "m.gguf");
        let seeded = PartSidecar { etag: String::from("\"v1\""), ..want.clone() };
        sidecar_write(&meta, &seeded).unwrap();
        std::fs::write(&part, &body[..split]).unwrap();
        let got = stream_resume(&client, &cdn.url, &part, &meta, &want, &tmp.0.join(DOWNLOAD_LOG), &cancel).await
            .expect("the alternating CDN no longer traps the fetch");
        assert_eq!(got, body.len() as u64, "the fetch completes instead of being stopped");
        assert_eq!(std::fs::read(&part).unwrap(), body, "the fragment is the served file, byte for byte");
        assert_eq!(cdn.range_log(), vec![Some(format!("bytes={split}-")), None], "one resume ask and one fresh GET: no error loop");
        let final_path = tmp.0.join("m.gguf");
        assert!(finish_part(&part, &meta, &want, &final_path).is_ok(), "the completion gate still passes");
    }

    /// (f) The completion gate refuses a corrupted SHA-256, a truncated GGUF and an appended payload
    /// - each served by the mock CDN - and in every case the `.part` AND its sidecar are cleaned up.
    #[tokio::test]
    async fn the_gate_refuses_a_corrupted_hash_a_truncated_gguf_and_an_appended_payload() {
        let tensors = [TensorSpec { name: "blk.0.weight", dims: &[64, 64], ggml_type: 2 }];
        let kv = vec![kv_str("general.architecture", "llama")];
        let client = reqwest::Client::new();
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let full = gguf_v3(&kv, &tensors, 32, false);

        // One: the served bytes hash to something other than the LFS sha the repository names.
        {
            let tmp = TmpDir::new("gate-sha");
            let body = full.clone();
            let cdn = spawn(vec![CdnStep { status: 200, etag: None, content_range: None, body: body.clone(), cut_after: None }]).await;
            let (part, meta) = part_paths(&tmp.0, "m.gguf");
            let want = want_for(&body, &"0".repeat(64));
            sidecar_write(&meta, &want).unwrap();
            stream_resume(&client, &cdn.url, &part, &meta, &want, &tmp.0.join(DOWNLOAD_LOG), &cancel).await.expect("the stream itself completes");
            let refused = finish_part(&part, &meta, &want, &tmp.0.join("m.gguf"));
            assert!(refused.is_err(), "a corrupted SHA-256 is refused");
            assert!(!part.exists() && !meta.exists(), "the fragment and its sidecar are cleaned up");
            assert!(!tmp.0.join("m.gguf").exists(), "the refused file never lands");
        }

        // Two: a GGUF whose data section runs past the file's end is truncated.
        {
            let tmp = TmpDir::new("gate-trunc");
            let mut truncated = full.clone();
            truncated.truncate(full.len() - 40);
            let sha = crate::engine::moe_plan::sha256_hex(&truncated);
            let cdn = spawn(vec![CdnStep { status: 200, etag: None, content_range: None, body: truncated.clone(), cut_after: None }]).await;
            let (part, meta) = part_paths(&tmp.0, "m.gguf");
            let want = want_for(&truncated, &sha);
            sidecar_write(&meta, &want).unwrap();
            stream_resume(&client, &cdn.url, &part, &meta, &want, &tmp.0.join(DOWNLOAD_LOG), &cancel).await.expect("the stream itself completes");
            let refused = finish_part(&part, &meta, &want, &tmp.0.join("m.gguf"));
            assert!(refused.is_err(), "a truncated GGUF is refused: {refused:?}");
            assert!(refused.as_ref().unwrap_err().contains("truncated"), "the refusal says so");
            assert!(!part.exists() && !meta.exists(), "the fragment and its sidecar are cleaned up");
        }

        // Three: sixty-four bytes of payload appended past the header's declared end.
        {
            let tmp = TmpDir::new("gate-payload");
            let mut appended = full.clone();
            appended.extend_from_slice(&[0x5Au8; 64]);
            let sha = crate::engine::moe_plan::sha256_hex(&appended);
            let cdn = spawn(vec![CdnStep { status: 200, etag: None, content_range: None, body: appended.clone(), cut_after: None }]).await;
            let (part, meta) = part_paths(&tmp.0, "m.gguf");
            let want = want_for(&appended, &sha);
            sidecar_write(&meta, &want).unwrap();
            stream_resume(&client, &cdn.url, &part, &meta, &want, &tmp.0.join(DOWNLOAD_LOG), &cancel).await.expect("the stream itself completes");
            let refused = finish_part(&part, &meta, &want, &tmp.0.join("m.gguf"));
            assert!(refused.is_err(), "an appended payload is refused: {refused:?}");
            assert!(refused.as_ref().unwrap_err().contains("appended payload"), "the refusal says so");
            assert!(!part.exists() && !meta.exists(), "the fragment and its sidecar are cleaned up");
        }
    }

    /// (g) An over-length hostile stream is stopped IN-STREAM at the ceiling: the fragment never
    /// grows past the size the repository names, and it is removed with its sidecar so the next
    /// attempt starts clean. The disk never fills before a gate runs.
    #[tokio::test]
    async fn an_over_length_stream_is_stopped_in_stream_at_the_cap() {
        let tmp = TmpDir::new("cap");
        let body = vec![0x42u8; 5000];
        let cdn = spawn(vec![CdnStep { status: 200, etag: None, content_range: None, body, cut_after: None }]).await;
        let (part, meta) = part_paths(&tmp.0, "w.bin");
        let want = PartSidecar {
            repo: String::from("org/t"),
            file: String::from("w.bin"),
            revision: String::from("abc"),
            expected_size: 1000,
            sha256: String::new(),
            etag: String::new(),
        };
        sidecar_write(&meta, &want).unwrap();
        let log = tmp.0.join(DOWNLOAD_LOG);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let client = reqwest::Client::new();
        let err = stream_resume(&client, &cdn.url, &part, &meta, &want, &log, &cancel).await.expect_err("the over-length stream is stopped in-stream");
        assert!(err.contains("ceiling"), "the refusal names the ceiling: {err}");
        assert!(!part.exists(), "the fragment is removed: it never grows past the cap");
        assert!(!meta.exists(), "the sidecar goes with it");
        assert!(UNKNOWN_SIZE_FALLBACK_CAP > 64 * 1024 * 1024 * 1024, "the size-less fallback ceiling sits far above any real shard");
    }
}
