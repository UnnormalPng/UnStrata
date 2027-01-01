//! The staged-attachment folder. A picture dragged out of Explorer onto the composer, or one pasted
//! out of the clipboard, arrives as bytes with no path this process may read: a browser hands over a
//! File object and the clipboard hands over pixels, neither of which is a file on disk. This route
//! writes those bytes once into a folder under the machine's temp dir and answers with the real path,
//! so every later reader - the extractor, the pixel decoder, the prompt builder - works on a path that
//! exists and can be quoted back to the person.
//!
//! Nothing here is written inside the release root: the staged folder lives under `%TEMP%`, it carries
//! its own sweep for files older than a day, and the only reads it grants are the ones that name a
//! file already inside it. A path that claims to be inside the staged folder but walks out of it -
//! through `..` or through a junction the kernel resolved - is refused, because the containment check
//! compares the real path the kernel walked, not the one that was typed.

use super::*;

pub(crate) const STAGED_FOLDER: &'static str = "unstrata_staged";
/// The body ceiling for this one route. A stage request carries base64, which costs four bytes per
/// three stored, so a 25 MB body holds an 18 MB file - the largest attachment this release reads whole.
pub(crate) const STAGE_BODY_MAX_BYTES: usize = 25 * 1024 * 1024;
/// One megabyte, named once so the caps below read as counts of megabytes rather than as digits.
const MEGABYTE: usize = 1024 * 1024;
pub(crate) const STAGE_FILE_MAX_BYTES: u64 = 18u64 * (MEGABYTE as u64);
/// The longest bare name this route accepts; a longer one is refused rather than cut, so two
/// attachments that differ only past the cut cannot be merged into one staged file.
pub(crate) const STAGE_NAME_MAX_BYTES: usize = 240;
/// How long a staged file may sit untouched before its own sweep reaps it. The composer keeps the
/// path on screen for one conversation, so anything older than a day belongs to a run that ended.
pub(crate) const STAGE_STALE_SECONDS: u64 = 24 * 60 * 60;
/// Every staged file carries this prefix, so the sweep and the containment check can tell their own
/// work apart from anything else sharing the temp folder.
pub(crate) const STAGE_PREFIX: &'static str = "unstrata-stage-";
/// The ceiling for the whole staged folder. Attachments are scratch for one conversation, but a person
/// who drags two hundred pictures into one chat must not be able to fill the disk with them; past this
/// total the oldest staged files are evicted, oldest first, and nothing else in the temp folder is touched.
pub(crate) const STAGE_TOTAL_QUOTA_BYTES: u64 = 200u64 * (MEGABYTE as u64);

/// The extensions each reader walks. A card is labelled from this answer, and the same lists decide
/// which reader a path is handed to, so a label and a reader can never disagree about one file.
pub(crate) const IMAGE_EXT: &[&str] = &["png", "jpg", "jpeg", "gif", "webp", "bmp", "tif", "tiff", "ico"];
pub(crate) const VIDEO_EXT: &[&str] = &["mp4", "mov", "avi", "mkv", "webm", "wmv", "flv", "m4v"];
pub(crate) const AUDIO_EXT: &[&str] = &["mp3", "wav", "m4a", "flac", "ogg", "oga", "aac", "opus"];
pub(crate) const DOCUMENT_EXT: &[&str] = &["pdf", "docx", "xlsx", "ods", "pptx", "odp", "epub", "odt", "fb2", "rtf", "txt", "md", "csv", "tsv", "json", "jsonl"];
pub(crate) const ARCHIVE_EXT: &[&str] = &["zip", "tar", "gz", "tgz", "7z", "rar"];
pub(crate) const CODE_EXT: &[&str] = &["js", "mjs", "ts", "py", "rs", "go", "c", "h", "cpp", "cs", "java", "rb", "php", "css", "html", "htm", "svg", "ipynb", "ps1", "sql"];

/// The six bits one base64 character stands for, as the alphabet's own ranges. A byte outside every
/// range is not a base64 character at all, and the caller says so rather than guessing a payload.
fn sextet_of(byte: u8) -> Option<u8> {
    if byte >= b'A' && byte <= b'Z' { return Some(byte - b'A'); }
    if byte >= b'a' && byte <= b'z' { return Some(byte - b'a' + 26); }
    if byte >= b'0' && byte <= b'9' { return Some(byte - b'0' + 52); }
    if byte == b'+' { return Some(62); }
    if byte == b'/' { return Some(63); }
    None
}

/// The base64 a clipboard or a browser hands over, decoded back to the bytes it carried. Line breaks
/// and spaces are layout, not data; a payload whose length is not a multiple of four, or that hides a
/// character outside the alphabet, is refused rather than guessed at.
pub(crate) fn b64_decode(text: &str) -> Option<Vec<u8>> {
    let mut kept: Vec<u8> = Vec::with_capacity(text.len());
    for byte in text.bytes() {
        if byte == b'\r' || byte == b'\n' || byte == b' ' || byte == b'\t' { continue; }
        kept.push(byte);
    }
    if kept.len() % 4 != 0 { return None; }
    let mut padding: usize = 0;
    while padding < kept.len() && kept[kept.len() - 1 - padding] == b'=' { padding += 1; }
    if padding > 2 { return None; }
    let body = &kept[..kept.len() - padding];
    for byte in body {
        if sextet_of(*byte).is_none() { return None; }
    }
    let mut out: Vec<u8> = Vec::with_capacity(body.len() / 4 * 3 + 3);
    let mut buffer: u32 = 0;
    let mut bits: u32 = 0;
    for byte in body {
        let value = sextet_of(*byte).unwrap_or(0);
        buffer = (buffer << 6) | (value as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xFF) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// The kind an attachment is read as. The extension decides first, then the few bytes that open the
/// file correct an extension that lies: a card is labelled from this answer and the same answer picks
/// the reader, so the two can never disagree about one staged file.
pub(crate) fn kind_of(name: &str, bytes: &[u8]) -> String {
    let lowered = name.to_lowercase();
    let ext = if let Some(at) = lowered.rfind('.') { &lowered[at + 1..] } else { "" };
    if IMAGE_EXT.contains(&ext) { return String::from("image"); }
    if VIDEO_EXT.contains(&ext) { return String::from("video"); }
    if AUDIO_EXT.contains(&ext) { return String::from("audio"); }
    if ARCHIVE_EXT.contains(&ext) { return String::from("archive"); }
    if CODE_EXT.contains(&ext) { return String::from("code"); }
    if DOCUMENT_EXT.contains(&ext) { return String::from("document"); }
    if bytes.starts_with(b"\x89PNG") || bytes.starts_with(&[0xFF, 0xD8]) || bytes.starts_with(b"GIF8") {
        return String::from("image");
    }
    if bytes.starts_with(b"%PDF") { return String::from("document"); }
    if bytes.starts_with(b"ID3") || bytes.starts_with(&[0xFF, 0xFB]) || bytes.starts_with(&[0xFF, 0xF3]) {
        return String::from("audio");
    }
    if bytes.len() >= 12 && bytes[4..].starts_with(b"ftyp") { return String::from("video"); }
    if bytes.starts_with(b"RIFF") {
        if bytes[8..].starts_with(b"WEBP") { return String::from("image"); }
        if bytes[8..].starts_with(b"WAVE") { return String::from("audio"); }
        if bytes[8..].starts_with(b"AVI ") { return String::from("video"); }
    }
    String::from("other")
}

/// The folder staged attachments live in: the machine's temp dir, never the release root. A staged
/// file is scratch for one conversation, so it belongs to the machine's own temp area and nothing a
/// person keeps.
pub(crate) fn staged_root() -> PathBuf {
    std::env::temp_dir().join(STAGED_FOLDER)
}

fn staged_gate() -> Result<crate::path_gate::PathGate, String> {
    let root = staged_root();
    if crate::path_gate::path_has_reparse_point(&root, true) {
        return Err(String::from("the staging folder or one of its ancestors is a reparse point"));
    }
    let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Staged);
    let canonical = gate.canonical_root()?;
    if crate::path_gate::path_has_reparse_point(&canonical, true) {
        return Err(String::from("the canonical staging folder is a reparse point"));
    }
    Ok(gate)
}

fn staged_resolve(raw: &str, mode: crate::path_gate::AccessMode) -> Result<PathBuf, String> {
    let gate = staged_gate()?;
    let resolved = gate.resolve(raw, mode)?;
    let root = gate.canonical_root()?;
    if !crate::path_gate::paths_contained(&root, &resolved)
        || crate::path_gate::path_has_reparse_point(&staged_root(), true)
    {
        return Err(String::from("the staged path escaped its folder"));
    }
    Ok(resolved)
}

fn staged_remove(path: &Path) -> Result<(), String> {
    let raw = path.to_string_lossy().to_string();
    let resolved = staged_resolve(&raw, crate::path_gate::AccessMode::Delete)?;
    std::fs::remove_file(resolved).map_err(|err| format!("the staged file could not be removed: {err}"))
}

/// Why a name is not a bare file name this route may write. Each rule answers with the reason it
/// tripped, so the composer can say which part of the drag was refused rather than shrugging at the
/// whole card: separators would move the write out of the staged folder, a drive prefix would name a
/// volume, and the reserved device names are entries the filesystem will not create.
pub(crate) fn stage_name_refusal(name: &str) -> Option<&str> {
    if name.is_empty() { return Some("a staged file needs a bare name"); }
    if name.len() > STAGE_NAME_MAX_BYTES { return Some("the name is longer than the staging ceiling allows"); }
    if crate::path_gate::validate_shape(name).is_err() {
        return Some("the name was refused by the centralized PathGate");
    }
    let trimmed = name.trim();
    if trimmed != name { return Some("the name starts or ends with a space, which the filesystem drops"); }
    if name.chars().any(|ch| ch < ' ') { return Some("the name carries a control character"); }
    if name.contains('/') || name.contains('\\') {
        return Some("the name carries a path separator; only a bare file name is staged");
    }
    if name.contains(':') { return Some("the name carries a drive or stream prefix"); }
    if name.contains("..") { return Some("the name walks out of the folder it sits in"); }
    if name.starts_with('.') || name.ends_with('.') {
        return Some("the filesystem drops a leading or trailing dot from a name");
    }
    let lowered = name.to_lowercase();
    let head = lowered.as_str();
    let stem: &str = if let Some(at) = head.find('.') { &head[..at] } else { head };
    if stem == "con" || stem == "prn" || stem == "aux" || stem == "nul" || stem == "clock$" {
        return Some("the name is a device the filesystem reserves");
    }
    for family in ["com", "lpt"] {
        if stem.starts_with(family) && stem.len() == family.len() + 1 {
            let tail = &stem[family.len()..];
            if tail.as_bytes()[0].is_ascii_digit() {
                return Some("the name is a device the filesystem reserves");
            }
        }
    }
    None
}

/// Whether a path may be read back as a staged attachment. The claim is refused before the kernel is
/// asked if it names `..`, and then the real path the kernel resolved - with any junction or link
/// walked out - has to sit under the staged folder. A file outside that folder keeps whatever rule its
/// own reader already applies; this door only ever widens access to the staged scratch.
pub(crate) fn staged_read_ok(candidate: &Path) -> bool {
    if !candidate.is_absolute() {
        return false;
    }
    let raw = candidate.to_string_lossy().to_string();
    let Ok(gate) = staged_gate() else { return false };
    let Ok(real) = gate.resolve(&raw, crate::path_gate::AccessMode::Read) else { return false };
    let Ok(root) = gate.canonical_root() else { return false };
    crate::path_gate::paths_contained(&root, &real)
        && !crate::path_gate::path_has_reparse_point(&staged_root(), true)
}

/// Reap staged files nobody is using any more, and answer with how many were taken so the boot log
/// can say what the sweep did. Only entries carrying this route's own prefix are touched, so a folder
/// shared with another program keeps whatever else it holds.
pub(crate) fn sweep_staged() -> usize {
    let Ok(gate) = staged_gate() else { return 0 };
    let Ok(root) = gate.canonical_root() else { return 0 };
    let cutoff = std::time::SystemTime::now() - Duration::from_secs(STAGE_STALE_SECONDS);
    let Ok(entries) = std::fs::read_dir(root) else { return 0 };
    let mut reaped: usize = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with(STAGE_PREFIX) { continue; }
        let path = entry.path();
        if crate::path_gate::path_has_reparse_point(&path, false) { continue; }
        let Ok(real) = staged_resolve(&path.to_string_lossy(), crate::path_gate::AccessMode::Delete) else { continue };
        let Ok(meta) = std::fs::symlink_metadata(&real) else { continue };
        if let Ok(modified) = meta.modified() {
            if modified < cutoff && staged_remove(&real).is_ok() { reaped += 1; }
        }
    }
    reaped
}

/// Keep the staged folder inside its total quota, oldest files first, and answer with how many were
/// evicted. Only entries carrying this route's own prefix are candidates, so a folder shared with
/// another program keeps whatever else it holds; the newest write is never the one removed.
pub(crate) fn evict_over_quota() -> usize {
    let Ok(gate) = staged_gate() else { return 0 };
    let Ok(root) = gate.canonical_root() else { return 0 };
    let Ok(entries) = std::fs::read_dir(root) else { return 0 };
    let mut owned: Vec<(std::time::SystemTime, PathBuf, u64)> = Vec::new();
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with(STAGE_PREFIX) { continue; }
        let path = entry.path();
        if crate::path_gate::path_has_reparse_point(&path, false) { continue; }
        let Ok(real) = staged_resolve(&path.to_string_lossy(), crate::path_gate::AccessMode::Read) else { continue };
        let Ok(meta) = std::fs::symlink_metadata(&real) else { continue };
        if !meta.is_file() { continue; }
        let Ok(modified) = meta.modified() else { continue };
        let size: u64 = match std::fs::File::open(&real) {
            Err(_) => 0,
            Ok(handle) => match handle.metadata() { Err(_) => 0, Ok(info) => info.len() },
        };
        total += size;
        owned.push((modified, real, size));
    }
    if total <= STAGE_TOTAL_QUOTA_BYTES { return 0 }
    owned.sort();
    let mut evicted: usize = 0;
    for (_modified, path, size) in owned {
        if total <= STAGE_TOTAL_QUOTA_BYTES { break; }
        if staged_remove(&path).is_ok() {
            total -= size.min(total);
            evicted += 1;
        }
    }
    evicted
}

/// The shape every refusal on this route carries, so the composer reads one field either way.
pub(crate) fn stage_error(reason: impl AsRef<str>) -> Value {
    serde_json::json!({
        "status": "error",
        "ok": false,
        "reason": reason.as_ref(),
        "route": "/api/attachments/stage"
    })
}

/// Whether a decoded payload is past the ceiling this route stores. Split out so the ceiling can be
/// tested without parking twenty megabytes in a test binary.
pub(crate) fn stage_size_over(size: u64) -> bool { size > STAGE_FILE_MAX_BYTES }

/// POST /api/attachments/stage `{"name", "b64"}`: write one attachment's bytes into the staged folder
/// under a unique name and answer with the real path, so the composer can show a card whose tooltip
/// names a file that exists on disk. The body ceiling belongs to this route alone - other routes keep
/// their own tighter caps - and the decoded payload is held to 18 MB, the largest attachment any reader
/// here walks whole. A name that is not a bare file name is refused with the rule it tripped.
pub(crate) fn stage_file(body: &[u8]) -> (Value, StatusCode) {
    if body.len() > STAGE_BODY_MAX_BYTES {
        return (
            serde_json::json!({
                "status": "error",
                "ok": false,
                "reason": format!("the staged data is larger than {} MB", STAGE_BODY_MAX_BYTES / MEGABYTE),
                "max_bytes": STAGE_BODY_MAX_BYTES,
                "route": "/api/attachments/stage"
            }),
            StatusCode::PAYLOAD_TOO_LARGE,
        );
    }
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => return (stage_error(format!("body is not json: {e}")), StatusCode::BAD_REQUEST),
    };
    let Some(name) = parsed["name"].as_str() else {
        return (stage_error("a staged file needs a name"), StatusCode::BAD_REQUEST);
    };
    let Some(packed) = parsed["b64"].as_str() else {
        return (stage_error("the body carries no base64 data under \"b64\""), StatusCode::BAD_REQUEST);
    };
    if let Some(reason) = stage_name_refusal(name) {
        return (stage_error(reason), StatusCode::BAD_REQUEST);
    }
    let Some(bytes) = b64_decode(packed) else {
        return (stage_error("the data is not base64"), StatusCode::BAD_REQUEST);
    };
    if stage_size_over(bytes.len() as u64) {
        return (
            serde_json::json!({
                "status": "error",
                "ok": false,
                "reason": format!("the staged file is larger than {} MB", STAGE_FILE_MAX_BYTES / (MEGABYTE as u64)),
                "max_bytes": STAGE_FILE_MAX_BYTES,
                "route": "/api/attachments/stage"
            }),
            StatusCode::PAYLOAD_TOO_LARGE,
        );
    }
    return park_bytes(name, &bytes[..]);
}

/// The name a raw upload carries, put back the way it was escaped: Explorer and the clipboard both URL-
/// escape the file name they hand over in a header, so `%20` is a space and not a literal five
/// characters. A sequence that is not a hex pair is kept as typed rather than guessed at, and bytes
/// that do not form valid UTF-8 fall back to the header exactly as it came.
pub(crate) fn percent_name(raw: &str) -> String {
    let mut out: Vec<u8> = Vec::with_capacity(raw.len());
    let source: &[u8] = raw.as_bytes();
    let hex_value = |nibble| match nibble {
        b'0'..=b'9' => Some(nibble - b'0'),
        b'a'..=b'f' => Some(nibble - b'a' + 10),
        b'A'..=b'F' => Some(nibble - b'A' + 10),
        _ => None,
    };
    let mut at = 0;
    while at < source.len() {
        if source[at] == b'%' && at + 2 < source.len() {
            let pair: Option<u8> = match (hex_value(source[at + 1]), hex_value(source[at + 2])) {
                (Some(high), Some(low)) => Some((high << 4) | low),
                _ => None,
            };
            if let Some(byte) = pair {
                out.push(byte);
                at += 3;
                continue;
            }
        }
        out.push(source[at]);
        at += 1;
    }
    let Ok(decoded) = String::from_utf8(out) else { return String::from(raw) };
    decoded
}

/// Write one attachment's bytes into the staged folder under a unique name and answer with the real
/// path. Both doors reach this writer: the JSON body carries base64, a raw upload carries the bytes
/// themselves. The name is already sanitized by the caller's rule; a name that collides gets a numeric
/// tag rather than overwriting what is already staged. After the write the folder is swept for stale
/// files and then held inside its total quota.
pub(crate) fn park_bytes(name: &str, bytes: &[u8]) -> (Value, StatusCode) {
    sweep_staged();
    let root = staged_root();
    if crate::path_gate::path_has_reparse_point(&root, true) {
        return (stage_error("the staging folder is a reparse point"), StatusCode::FORBIDDEN);
    }
    if std::fs::create_dir_all(&root).is_err() || crate::path_gate::path_has_reparse_point(&root, false) {
        return (stage_error(format!("the staging folder {} could not be opened safely", root.display())), StatusCode::INTERNAL_SERVER_ERROR);
    }
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|span| span.as_nanos())
        .unwrap_or(0);
    let kind = kind_of(name, &bytes[..]);
    for attempt in 0..=7 {
        let tag: String = if attempt == 0 { String::from("") } else { format!("-{attempt}") };
        let target_name = format!("{STAGE_PREFIX}{nonce}-{name}{tag}");
        let part_name = format!("{target_name}.part");
        let target = match staged_resolve(&target_name, crate::path_gate::AccessMode::Write) {
            Ok(path) => path,
            Err(reason) => return (stage_error(reason), StatusCode::FORBIDDEN),
        };
        if target.exists() { continue; }
        let (part, mut part_file) = match crate::compat::create_unique_temp_file(&root, &part_name) {
            Ok(pair) => pair,
            Err(_) => {
                return (stage_error(format!("the staging folder {} refused the write", root.display())), StatusCode::INTERNAL_SERVER_ERROR);
            }
        };
        let write_result = std::io::Write::write_all(&mut part_file, &bytes[..]).and_then(|_| part_file.sync_all());
        drop(part_file);
        if write_result.is_err() {
            let _ = std::fs::remove_file(&part);
            return (stage_error(format!("the staging folder {} refused the write", root.display())), StatusCode::INTERNAL_SERVER_ERROR);
        }
        if target.exists() {
            let _ = std::fs::remove_file(&part);
            continue;
        }
        match std::fs::rename(&part, &target) {
            Ok(()) => {
                // The verbatim prefix the kernel sometimes prepends is stripped from what the card shows,
                // so a path quoted back to the composer is one the shell and every reader can use.
                let shown = target.display().to_string();
                let shown = if shown.starts_with(r"\\?\") { shown[4..].to_string() } else { shown };
                let evicted = evict_over_quota();
                return (
                    serde_json::json!({
                        "ok": true,
                        "path": shown,
                        "name": name,
                        "size": bytes.len() as u64,
                        "kind": kind,
                        "evictedOverQuota": evicted
                    }),
                    StatusCode::OK,
                );
            }
            Err(e) => {
                let _ = staged_remove(&part);
                return (stage_error(format!("the staged file could not be put in place: {e}")), StatusCode::INTERNAL_SERVER_ERROR);
            }
        }
    }
    (stage_error("every name this stage asked for already exists; the attachment is already staged"), StatusCode::CONFLICT)
}

/// The staging door itself. A raw upload (`application/octet-stream` with the file name in `X-File-Name`)
/// carries the bytes as they are, so its decoded payload is held to the same 18 MiB ceiling a staged
/// file gets; anything else is the JSON body shape this release shipped, which carries base64. Both
/// doors end at the same writer, so a card can never tell which one carried its bytes.
pub(crate) fn stage_request(headers: &hyper::HeaderMap, body: &[u8]) -> (Value, StatusCode) {
    let content_type = headers.get("content-type").and_then(|value| value.to_str().ok()).unwrap_or("");
    if content_type.to_lowercase().starts_with("application/octet-stream") {
        let shown = headers.get("x-file-name").and_then(|value| value.to_str().ok()).unwrap_or("");
        let name = percent_name(shown);
        if let Some(reason) = stage_name_refusal(&name) {
            return (stage_error(reason), StatusCode::BAD_REQUEST);
        }
        if body.len() > STAGE_BODY_MAX_BYTES {
            return (
                serde_json::json!({
                    "status": "error",
                    "ok": false,
                    "reason": format!("the staged data is larger than {} MB", STAGE_BODY_MAX_BYTES / MEGABYTE),
                    "max_bytes": STAGE_BODY_MAX_BYTES,
                    "route": "/api/attachments/stage"
                }),
                StatusCode::PAYLOAD_TOO_LARGE,
            );
        }
        if stage_size_over(body.len() as u64) {
            return (
                serde_json::json!({
                    "status": "error",
                    "ok": false,
                    "reason": format!("the staged file is larger than {} MB", STAGE_FILE_MAX_BYTES / (MEGABYTE as u64)),
                    "max_bytes": STAGE_FILE_MAX_BYTES,
                    "route": "/api/attachments/stage"
                }),
                StatusCode::PAYLOAD_TOO_LARGE,
            );
        }
        return park_bytes(&name, &body[..]);
    }
    stage_file(&body[..])
}

#[cfg(test)]
mod staging_guards {
    use super::{b64_decode, kind_of, stage_file, stage_name_refusal, stage_size_over, staged_read_ok, staged_root, sweep_staged, STAGE_BODY_MAX_BYTES, STAGE_FILE_MAX_BYTES};
    use super::StatusCode;
    use std::path::PathBuf;

    /// A name that could move the write outside the staged folder is refused with the rule it tripped,
    /// and a body past this route's own ceiling is refused before its bytes are parsed: the ceiling
    /// belongs to the staging door, not to whatever reader eventually walks the file.
    #[test]
    fn a_stage_request_refuses_a_name_that_walks_and_an_oversize_body() {
        assert!(stage_name_refusal("..\\evil.png").is_some(), "a separator in the name is refused");
        assert!(stage_name_refusal("../../outside").is_some(), "so is a walk out of the folder");
        assert!(stage_name_refusal("C:\\Users\\x\\shot.png").is_some(), "a drive prefix is refused");
        assert!(stage_name_refusal("NUL.txt").is_some(), "a reserved device name is refused");
        assert!(stage_name_refusal("com3").is_some(), "so is a console handle");
        assert!(stage_name_refusal(".hidden").is_some(), "and a leading dot the filesystem would drop");
        assert!(stage_name_refusal("").is_some(), "an empty name has nothing to write");
        assert!(stage_name_refusal("photo.png").is_none(), "a bare name passes");
        assert!(stage_name_refusal("screenshot 2026-11-20 (2).png").is_none(), "spaces and parentheses are a real screenshot name");
        let mut over_body: Vec<u8> = Vec::new();
        over_body.resize(STAGE_BODY_MAX_BYTES + 1, b'x');
        let (value, status) = stage_file(&over_body[..]);
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "the body ceiling is this route's own");
        assert!(value["reason"].as_str().map(|text| text.contains("25 MB")).unwrap_or(false), "and the refusal names the ceiling it hit");
        assert!(!stage_size_over(STAGE_FILE_MAX_BYTES), "a file at the ceiling is stored");
        assert!(stage_size_over(STAGE_FILE_MAX_BYTES + 1), "one byte past it is refused");
    }

    /// The kind a card is labelled with comes from the extension first and the bytes that open the file
    /// second, so a clipboard payload named without an extension still reaches the right reader.
    #[test]
    fn the_kind_labels_a_card_from_the_extension_and_the_bytes_that_open_it() {
        assert_eq!(kind_of("shot.PNG", b"\x89PNG\r\n\x1a\n"), "image", "an extension in any case is the same kind");
        assert_eq!(kind_of("clip", &[0xFF, 0xD8, 0xFF]), "image", "a name with no extension is still read by what opens the file");
        assert_eq!(kind_of("voice.mp3", b"ID3"), "audio", "so is a recording the clipboard carried");
        assert_eq!(kind_of("clip.mp4", &[0x00, 0x00, 0x00, 0x18, b'f', b't', b'y', b'p']), "video", "and a container this release samples keyframes from");
        assert_eq!(kind_of("notes.txt", b"just words"), "document", "a plain note is a document");
        assert_eq!(kind_of("mystery.bin", b"just words"), "other", "an unknown extension with no magic is honestly other");
    }

    /// The staged file really lands on disk under the temp folder and answers with its real path, so a
    /// later reader can walk what the card showed. A claim that names the staged folder but sits outside
    /// it - by walking `..` or by sitting in a sibling folder - is refused by the containment check.
    #[test]
    fn a_staged_attachment_lands_under_the_temp_folder_and_answers_its_real_path() {
        use crate::pixel::base64;
        use std::fs::{read, remove_file};

        let payload = b"not really a png but bytes all the same";
        let packed = base64(&payload[..]);
        let body = serde_json::json!({ "name": "clipboard shot.png", "b64": packed }).to_string();
        let (value, status) = stage_file(body.as_bytes());
        assert_eq!(status, StatusCode::OK, "a small bare-named payload is staged");
        assert_eq!(value["ok"].as_bool(), Some(true), "the reply says so");
        let shown = value["path"].as_str().unwrap_or("");
        assert!(!shown.is_empty(), "and carries the path back");
        assert_eq!(value["size"].as_u64(), Some(payload.len() as u64), "with the byte count it wrote");
        assert_eq!(value["kind"].as_str(), Some("image"), "and the kind the extension decided");
        let landed = PathBuf::from(shown);
        let back = read(&landed).unwrap_or(Vec::new());
        assert_eq!(&back[..], &payload[..], "the bytes on disk are the bytes that were sent");
        assert!(staged_read_ok(&landed), "a staged path is readable through this folder's own door");
        let claim = staged_root().join("..").join("escape.txt");
        assert!(!staged_read_ok(&claim), "a claim that walks out of the folder is refused before the kernel is asked");
        let outside = std::env::temp_dir().join("unstrata-stage-outside.txt");
        let _ = std::fs::write(&outside, b"x");
        assert!(!staged_read_ok(&outside), "a file that only looks like a staged one is refused too");
        let _ = remove_file(&outside);
        let _ = remove_file(&landed);
    }

    /// The sweep reaps only its own stale work: a fresh attachment survives it, and an entry another
    /// program left in the same temp folder is never touched.
    #[test]
    fn the_staged_sweep_leaves_a_fresh_attachment_and_a_foreign_file_alone() {
        use crate::pixel::base64;
        use std::fs::{remove_file};

        let body = serde_json::json!({ "name": "fresh.txt", "b64": base64(b"still in use") }).to_string();
        let (value, status) = stage_file(body.as_bytes());
        assert_eq!(status, StatusCode::OK, "the attachment is staged");
        let landed = PathBuf::from(value["path"].as_str().unwrap_or(""));
        assert_eq!(sweep_staged(), 0usize, "a fresh attachment is not reaped");
        assert!(landed.exists(), "a file written moments ago survives the sweep");
        let foreign = staged_root().join("other-program.txt");
        let _ = std::fs::write(&foreign, b"x");
        sweep_staged();
        assert!(foreign.exists(), "an entry without this route's prefix is left alone");
        let _ = remove_file(&foreign);
        let _ = remove_file(&landed);
    }

    /// The base64 decoder the stage route reads: line breaks are layout, a character outside the
    /// alphabet or a length that is not a multiple of four is refused rather than guessed at.
    #[test]
    fn the_base64_a_clipboard_hands_over_decodes_or_is_refused() {
        assert_eq!(b64_decode("YQ=="), Some(vec![97]), "one byte with its padding decodes");
        assert_eq!(b64_decode("YWgv"), Some(vec![97, 104, 47]), "four sextets decode to three bytes");
        assert!(b64_decode("aGV").is_none(), "a length that is not a multiple of four is refused");
        assert!(b64_decode("a!V=").is_none(), "a character outside the alphabet makes it not base64 at all");
        use crate::pixel::base64;

        let payload = vec![1, 2, 3, 250];
        let packed_back = base64(&payload[..]);
        assert_eq!(b64_decode(&packed_back[..]), Some(payload), "the encoder this route answers with round-trips back");
    }

    /// The raw door carries the bytes as they are and takes the name from a header that arrived
    /// percent-escaped, so a screenshot named with spaces reaches the same writer the JSON body does.
    #[test]
    fn a_raw_upload_takes_its_name_from_an_escaped_header_and_lands_staged() {
        use super::{percent_name, stage_request, HeaderValue};
        use hyper::HeaderMap;
        use std::fs::{remove_file};

        assert_eq!(percent_name("shot%20of%2Athe%2Awindow.png"), "shot of*the*window.png", "an escaped pair is put back the way it was typed");
        assert_eq!(percent_name("keep%ZZtyped"), "keep%ZZtyped", "a sequence that is not a hex pair is kept as typed");

        let mut headers = HeaderMap::new();
        if let Ok(typed) = HeaderValue::from_str("application/octet-stream") { headers.insert("content-type", typed); }        if let Ok(typed) = HeaderValue::from_str("screenshot%20late.png") { headers.insert("x-file-name", typed); }
        let payload = b"\x89PNG\r\n\x1a\n raw clipboard bytes";
        let (value, status) = stage_request(&headers, &payload[..]);
        assert_eq!(status, StatusCode::OK, "the raw door stages a small upload");
        assert_eq!(value["ok"].as_bool(), Some(true), "and answers the same shape as the json door");
        assert_eq!(value["name"].as_str(), Some("screenshot late.png"), "the escaped name is put back the way it was typed");
        assert_eq!(value["kind"].as_str(), Some("image"), "the magic bytes that open the file decide the kind");
        let shown = value["path"].as_str().unwrap_or("");
        assert!(!shown.starts_with(r"\\?\"), "the verbatim prefix the kernel prepends is stripped from what the card shows");
        let landed = PathBuf::from(shown);
        assert!(landed.exists(), "and the file really sits under the staged folder");
        let _ = remove_file(&landed);

        let mut heavy: Vec<u8> = Vec::new();
        heavy.resize(STAGE_FILE_MAX_BYTES as usize + 1, b'x');
        if let Ok(typed) = HeaderValue::from_str("application/octet-stream") { headers.insert("content-type", typed); }
        if let Ok(typed) = HeaderValue::from_str("huge.png") { headers.insert("x-file-name", typed); }
        let (value, status) = stage_request(&headers, &heavy[..]);
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "a raw payload past the staged ceiling is refused");
        assert!(value["reason"].as_str().map(|text| text.contains("18 MB")).unwrap_or(false), "and the refusal names the ceiling it hit");
    }

    /// The quota keeps the folder bounded without touching foreign entries: with nothing over the limit
    /// it removes nothing, and an entry another program left is never a candidate for eviction.
    #[test]
    fn the_staging_quota_removes_nothing_under_the_limit_and_never_a_foreign_entry() {
        use super::{evict_over_quota, STAGE_TOTAL_QUOTA_BYTES, MEGABYTE};
        use std::fs::{remove_file, write};

        assert_eq!(STAGE_TOTAL_QUOTA_BYTES, 200u64 * (MEGABYTE as u64), "the ceiling is the one the mission names");
        let foreign = staged_root().join("foreign-holder.txt");
        let _ = write(&foreign, b"another program's file");
        assert_eq!(evict_over_quota(), 0usize, "under the limit nothing is evicted");
        assert!(foreign.exists(), "and a foreign entry is not a candidate for eviction");
        let _ = remove_file(&foreign);
    }

    #[test]
    fn percent_name_decodes_boundary_hex_digits() {
        use super::percent_name;
        assert_eq!(percent_name("a%29b%39c"), "a)b9c");
        assert_eq!(percent_name("x%2fy%2Fz%3fw%5fv"), "x/y/z?w_v");
        assert_eq!(percent_name("%D0%9F%D1%80%D0%B8%D0%B2%D0%B5%D1%82"), "\u{041F}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442}");
        assert_eq!(percent_name("%D0%90%D0%AF%D0%B9%D1%8F%D1%91%D1%96%D1%97%D1%94"), "\u{0410}\u{042F}\u{0439}\u{044F}\u{0451}\u{0456}\u{0457}\u{0454}");
        assert_eq!(percent_name("%2e%2e%2fsecret.txt"), "../secret.txt");
        assert_eq!(percent_name("COM%39.txt"), "COM9.txt");
    }

    #[test]
    fn stage_request_refuses_encoded_traversal_and_separator() {
        use super::{stage_request, HeaderValue};
        use hyper::HeaderMap;
        for raw in ["%2e%2e%2fsecret.txt", "foo%2fbar.txt", "foo%2Fbar.txt"] {
            let mut headers = HeaderMap::new();
            if let Ok(typed) = HeaderValue::from_str("application/octet-stream") { headers.insert("content-type", typed); }
            if let Ok(typed) = HeaderValue::from_str(raw) { headers.insert("x-file-name", typed); }
            let (_body, status) = stage_request(&headers, b"hello");
            assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for {raw}");
        }
    }
}
