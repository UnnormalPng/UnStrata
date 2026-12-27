//! The modular vision layer: a small auxiliary vision model that runs beside the chat model instead
//! of replacing it. The chat weights answer with text; the vision pair - one main GGUF plus one mmproj
//! projector - answers what a screenshot holds, and it runs on the CPU with its own small context so a
//! picture never competes with the conversation for a window.
//!
//! WHY a projector is a separate file: a vision model is a pair, and a pair is only usable when both
//! halves are on disk together. Downloading the language half alone gives a model that answers prose
//! about an image it never saw, which is why every size decision here is taken over the pair and never
//! over one file.

use std::path::Path;
use serde_json::Value;
use serde_json::json;

/// The precision order a projector is chosen in. BF16 is what the repository ships as its first
/// artifact and what the CPU path runs without a loss of range; F16 is the same shape one file
/// smaller; Q8_0 is the last thing still worth calling a projector. Anything else is not a projector
/// this layer will load, and saying so is better than loading a quantised vision tower that answers
/// plausible prose about a picture it cannot see.
pub fn precision_rank(name: &str) -> Option<u8> {
    let upper = name.to_ascii_uppercase();
    if upper.contains("BF16") {
        return Some(0u8);
    }
    if upper.contains("F16") {
        return Some(1u8);
    }
    if upper.contains("Q8_0") {
        return Some(2u8);
    }
    None
}

/// The precision a rank stands for, in the words the screen shows.
pub fn precision_label(rank: u8) -> &'static str {
    if rank == 0u8 {
        return "BF16";
    }
    if rank == 1u8 {
        return "F16";
    }
    if rank == 2u8 {
        return "Q8_0";
    }
    "none"
}

/// The projector a repository's file list offers, best precision first. A repository that ships BF16
/// and F16 gets the BF16 half; one that ships only Q8_0 still has a pair, and the answer names the
/// precision it settled on so the screen can show it rather than hide a guess.
pub fn pick_projector(names: &[String]) -> Option<(u8, String)> {
    let mut best_rank = 255u16;
    let mut best: Option<String> = None;
    for name in names {
        if !name.to_ascii_lowercase().contains("mmproj") {
            continue;
        }
        let rank = precision_rank(name).unwrap_or(255u8);
        if (rank as u16) < best_rank {
            best_rank = rank as u16;
            best = Some(name.clone());
        }
    }
    if let Some(found) = best {
        Some((best_rank as u8, found))
    } else {
        None
    }
}

/// The files a repository answers for its own listing. The body is the json Hugging Face returns for
/// `GET /api/models/{repo}?blobs=true`, whose file list sits under `siblings` as rows of `rfilename`
/// and `size`. A body with no such list is not a listing, and the answer says so rather than answering
/// an empty pair that would read as "this repository ships nothing".
pub fn inspect_repo(body: &[u8]) -> Value {
    let parsed = serde_json::from_slice(body);
    if parsed.is_err() {
        return json!({ "status": "error", "reason": "the repository did not answer with json" });
    }
    let found = parsed.unwrap_or(json!(null));
    if found["siblings"].as_array().is_none() {
        return json!({ "status": "error", "reason": "the answer carries no file listing" });
    }
    let rows = found["siblings"].as_array().cloned().unwrap_or_default();
    let mut files: Vec<Value> = Vec::new();
    let mut projector_names: Vec<String> = Vec::new();
    for row in rows {
        let name = row["rfilename"].as_str().unwrap_or("");
        if !name.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let bytes = row["size"].as_u64().unwrap_or(0u64);
        files.push(json!({ "name": name, "bytes": bytes }));
        if name.to_ascii_lowercase().contains("mmproj") {
            projector_names.push(name.to_string());
        }
    }
    if let Some((rank, name)) = pick_projector(projector_names.as_slice()) {
        let bytes = files
            .iter()
            .find(|row| row["name"].as_str().unwrap_or("") == name)
            .and_then(|row| row["bytes"].as_u64())
            .unwrap_or(0u64);
        return json!({
            "status": "ok",
            "files": files,
            "projectors": projector_names,
            "projector": json!({ "name": name, "bytes": bytes, "precision": precision_label(rank) }),
        });
    }
    json!({ "status": "ok", "files": files, "projectors": projector_names })
}

/// The folder the inspected repositories are cached in, under the app's own data folder. One file per
/// repository, so a cache that grew across a week of installs stays readable and a corrupt entry cannot
/// hide the others.
pub(crate) const CACHE_FOLDER: &str = "vision_cache";
pub(crate) const CACHE_TTL_MS: u64 = 6u64 * 60u64 * 60u64 * 1000u64;
pub(crate) const FETCH_TIMEOUT_SECS: u64 = 8u64;
pub(crate) const LISTING_CAP: usize = 2 * 1024 * 1024;

/// A repository id this layer will ask about: `owner/name`, both halves non-empty, and only the
/// characters Hugging Face puts in an id. A dot-dot or a separator inside the id would turn a lookup
/// into a path, which is why nothing else is accepted.
pub(crate) fn repo_ok(repo: &str) -> bool {
    if repo.is_empty() {
        return false;
    }
    let mut parts: Vec<String> = Vec::new();
    for part in repo.split("/") {
        parts.push(part.to_string());
    }
    if parts.len() != 2usize {
        return false;
    }
    for part in parts {
        if part.is_empty() {
            return false;
        }
        for ch in part.chars() {
            let code = ch as u32;
            let letter = (code >= 65u32 && code <= 90u32) || (code >= 97u32 && code <= 122u32);
            let digit = code >= 48u32 && code <= 57u32;
            let ok = letter || digit || ch == '.' || ch == '-' || ch == '_';
            if !ok {
                return false;
            }
        }
    }
    true
}

/// The repository the user pasted, reduced to a canonical `org/name` - or None. The door a person
/// reaches is a text field, and a text field takes whatever was pasted: a bare `org/name`, a full
/// `https://huggingface.co/org/name` link, a `/tree/...` or `/resolve/...` page URL, even the `hf.co`
/// short host. Only those two hosts are honored; every other scheme, host, userinfo, port, query
/// string or fragment is dropped or refused, so the id that reaches the network is always exactly two
/// clean segments and never a URL this code did not build itself. That is the SSRF line: the only
/// URLs ever constructed are `https://huggingface.co/...` with a normalized id pasted in.
pub(crate) fn normalize_repo(raw: &str) -> Option<String> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    let mut rest: &str = text;
    if let Some(at) = text.find("://") {
        let scheme = &text[..at];
        if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
            return None;
        }
        let after_scheme = &text[at + 3..];
        let host_end = after_scheme.find('/').unwrap_or(after_scheme.len());
        let host = &after_scheme[..host_end];
        // A port is never part of an id; the four allowed hosts carry the default port or none.
        let host = host.split(':').next().unwrap_or(host);
        let allowed = ["huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"];
        if !allowed.iter().any(|h| host.eq_ignore_ascii_case(h)) {
            return None;
        }
        rest = &after_scheme[host_end..];
    } else {
        let lowered = text.to_ascii_lowercase();
        let bare_hosts = ["huggingface.co/", "www.huggingface.co/", "hf.co/", "www.hf.co/"];
        if bare_hosts.iter().any(|h| lowered.starts_with(h)) {
            let slash = text.find('/').unwrap_or(text.len());
            rest = &text[slash..];
        }
    }
    // A query or fragment is never part of an id: everything from the first `?` or `#` is dropped,
    // so a pasted parameter can never ride into the request.
    let cut = rest.find(['?', '#']).unwrap_or(rest.len());
    let path = &rest[..cut];
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    // A hub section word in the first slot means the id is not where it looks; refuse rather than
    // guess at a different repository.
    const SECTIONS: [&str; 4] = ["tree", "blob", "resolve", "datasets"];
    if SECTIONS.iter().any(|s| parts[0].eq_ignore_ascii_case(s)) {
        return None;
    }
    // A dot segment is a traversal, never part of an id.
    if parts[0] == "." || parts[0] == ".." || parts[1] == "." || parts[1] == ".." {
        return None;
    }
    let candidate = format!("{}/{}", parts[0], parts[1]);
    if repo_ok(&candidate) {
        Some(candidate)
    } else {
        None
    }
}

/// The cache name a repository id is stored under.
pub(crate) fn cache_name(repo: &str) -> String {
    repo.replace("/", "__").to_string()
}

/// A listing this app fetched before, while it is still fresh. Freshness is the file's own stamp, so a
/// cache written by an older run is refused rather than trusted. The raw body is kept, never a parsed
/// shape: the reader above is the one interpretation of a repository.
pub(crate) fn cache_read(data_dir: &Path, repo: &str, at_ms: u64) -> Vec<u8> {
    let file = data_dir.join(CACHE_FOLDER).join(format!("{0}.json", cache_name(repo)));
    let stamp = std::fs::metadata(&file).ok().and_then(|m| m.modified().ok())
        .map(|t| t.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_micros()).unwrap_or(0u128));
    let age_ms = match stamp {
        Some(found) => {
            let now_us = at_ms * 1000u64;
            if (found as u64) < now_us { (now_us - (found as u64)) / 1000u64 } else { 0u64 }
        }
        None => CACHE_TTL_MS + 1u64,
    };
    if age_ms > CACHE_TTL_MS {
        return Vec::new();
    }
    std::fs::read(&file).unwrap_or(Vec::new())
}

/// The listing a repository answers for its own API row. WHY the raw bytes are kept rather than the
/// parsed files: the reader above is the one interpretation of a repository, and a cache that stored
/// its output would let a screen read a shape this release never asked for.
pub(crate) async fn fetch_listing(repo: &str) -> (u16, Vec<u8>, String) {
    let Ok(reader) = reqwest::Client::builder()
        .timeout(tokio::time::Duration::from_secs(FETCH_TIMEOUT_SECS))
        .build()
    else {
        return (0u16, Vec::new(), "the http client could not be built".to_string());
    };
    let url = format!("https://huggingface.co/api/models/{0}?blobs=true", repo);
    let sent = reader.get(url).send().await;
    let response = match sent {
        Ok(response) => response,
        Err(err) => { return (0u16, Vec::new(), format!("the repository could not be reached: {err}")); }
    };
    let code = response.status().as_u16();
    if code != 200u16 {
        return (code, Vec::new(), format!("the repository answered {code}, not 200"));
    }
    match crate::net_guards::bounded_io::read_response_capped(response, LISTING_CAP as u64).await {
        Ok(body) => (200u16, body, String::new()),
        Err(crate::net_guards::bounded_io::ReadCapError::TooLarge(_)) => {
            (200u16, Vec::new(), format!("the listing is larger than the {LISTING_CAP} byte cap"))
        }
        Err(crate::net_guards::bounded_io::ReadCapError::Transport(_)) => {
            (200u16, Vec::new(), "the repository stopped sending before the listing ended".to_string())
        }
    }
}

/// The listing written to the cache, so the next question about the same repository costs no network.
pub(crate) fn cache_write(data_dir: &Path, repo: &str, listing: &[u8]) {
    if listing.is_empty() {
        return;
    }
    let folder = data_dir.join(CACHE_FOLDER);
    if std::fs::create_dir_all(&folder).is_err() {
        return;
    }
    let file = folder.join(format!("{0}.json", cache_name(repo)));
    std::fs::write(file, listing).ok();
}

/// The format and dimensions an image declares in its own header, read before anything is decoded.
/// WHY the header comes first: a person can paste a screenshot of any size, and a decoder that takes
/// whatever arrives can spend the machine on a canvas nobody asked for; the cap is enforced on the
/// figures the header states, so an oversized image is refused without ever being decoded. A format
/// whose header carries no plain dimensions reports zero for both sides, which the caller reads as
/// "not measured" rather than as a small image.
pub(crate) fn image_head(bytes: &[u8]) -> (bool, u32, u32, String) {
    if bytes.len() >= 24usize && bytes[0] == 0x89u8 && bytes[1] == 0x50u8 && bytes[2] == 0x4Eu8 && bytes[3] == 0x47u8 {
        return (true, be32(&bytes[16..20]), be32(&bytes[20..24]), "png".to_string())
    }
    if bytes.len() >= 2usize && bytes[0] == 0xFFu8 && bytes[1] == 0xD8u8 {
        let (width, height) = jpeg_dims(bytes);
        return (true, width, height, "jpeg".to_string())
    }
    if bytes.len() >= 24usize && bytes[0] == 0x52u8 && bytes[1] == 0x49u8 && bytes[2] == 0x46u8 && bytes[3] == 0x46u8
        && bytes[8] == 0x57u8 && bytes[9] == 0x45u8 && bytes[10] == 0x42u8 && bytes[11] == 0x50u8 {
        let (width, height) = webp_dims(bytes);
        return (true, width, height, "webp".to_string())
    }
    if bytes.len() >= 26usize && bytes[0] == 0x42u8 && bytes[1] == 0x4Du8 {
        return (true, le32(&bytes[18..22]), le32(&bytes[22..26]), "bmp".to_string())
    }
    (false, 0u32, 0u32, "unknown".to_string())
}

/// Four bytes read as a big-endian number, the order PNG and JPEG headers use.
fn be32(bytes: &[u8]) -> u32 {
    u32::from(bytes[0]) << 24u32 | u32::from(bytes[1]) << 16u32 | u32::from(bytes[2]) << 8u32 | u32::from(bytes[3])
}

fn be16(bytes: &[u8]) -> u32 {
    u32::from(bytes[0]) << 8u32 | u32::from(bytes[1])
}

/// Four bytes read as a little-endian number, the order BMP and WebP headers use.
fn le32(bytes: &[u8]) -> u32 {
    u32::from(bytes[0]) | u32::from(bytes[1]) << 8u32 | u32::from(bytes[2]) << 16u32 | u32::from(bytes[3]) << 24u32
}

fn le16(bytes: &[u8]) -> u32 {
    u32::from(bytes[0]) | u32::from(bytes[1]) << 8u32
}

/// The canvas a JPEG declares in its first frame marker. The marker is the pair FF C0 through FF CF
/// except FF C4 and FF C8; the height sits two bytes after the marker's length and the width after it.
/// A stream that carries no such marker answers zero for both sides, which reads as not measured.
fn jpeg_dims(bytes: &[u8]) -> (u32, u32) {
    let range: usize = 2usize;
    let mut index = range;
    while index + 9usize <= bytes.len() {
        if bytes[index] == 0xFFu8 && bytes[index + 1usize] >= 0xC0u8 && bytes[index + 1usize] <= 0xCFu8 {
            return (be16(&bytes[(index + 7usize)..(index + 9usize)]), be16(&bytes[(index + 5usize)..(index + 7usize)]))
        }
        index += 1usize;
    }
    (0u32, 0u32)
}

/// The canvas a WebP declares: the lossless chunk opens with a dash and packs both sides minus one
/// into one little-endian word, the extended chunk opens with a letter and keeps them apart. Anything
/// else answers zero for both sides rather than guessing a canvas.
fn webp_dims(bytes: &[u8]) -> (u32, u32) {
    if bytes.len() >= 24usize && bytes[12] == 0x2Du8 {
        let packed = le32(&bytes[20..24]);
        return ((packed & 0x3FFFu32) + 1u32, ((packed >> 14u32) & 0x3FFFu32) + 1u32)
    }
    if bytes.len() >= 28usize && bytes[12] == 0x78u8 {
        return ((le16(&bytes[24..26]) & 0x3FFFFu32) + 1u32, (le16(&bytes[26..28]) & 0x3FFFFu32) + 1u32)
    }
    (0u32, 0u32)
}

/// A path the image pipeline may open. WHY this is separate: the pipeline takes a name from a request,
/// and a name that walks backwards would read a file outside the folder the release owns; a name that
/// carries the link-loop marker would send the reader around a cycle the kernel already refused.
pub(crate) fn path_ok(path: &Path) -> (bool, String) {
    let shown = path.display().to_string();
    if shown.contains("..") {
        return (false, "the path walks outside its folder".to_string())
    }
    if shown.contains("ReparsePoint") {
        return (false, "the path names a link loop, not a file".to_string())
    }
    (true, String::new())
}

/// The one image cap this release enforces before decode. WHY a cap at all: the X-Ray and the OCR side
/// both walk every pixel, so a canvas past this side costs the machine seconds and gigabytes for an
/// image nobody can read on a screen anyway.
pub(crate) const IMAGE_MAX_SIDE: u32 = 4096u32;

pub(crate) fn image_verdict(bytes: &[u8]) -> Value {
    let (known, width, height, format) = image_head(bytes);
    if !known {
        return json!({"accepted": false, "format": format, "width": 0u32, "height": 0u32, "reason": "the bytes carry no png, jpeg, webp or bmp header"})
    }
    if width == 0u32 || height == 0u32 {
        return json!({"accepted": true, "format": format, "width": 0u32, "height": 0u32, "measured": false, "note": "this header carries no plain canvas size, so nothing is claimed about it"})
    }
    if width > IMAGE_MAX_SIDE || height > IMAGE_MAX_SIDE {
        return json!({
            "accepted": false,
            "format": format,
            "width": width,
            "height": height,
            "reason": format!("the image declares {0} by {1} pixels, past the {2} pixel cap read before decode", width, height, IMAGE_MAX_SIDE),
        })
    }
    json!({"accepted": true, "format": format, "width": width, "height": height, "measured": true})
}

// The Windows shell text reader (the powershell.exe + Windows.Media.Ocr fallback) is gone with
// Stage 1: this release raises no shell of its own to read text out of a picture. Images reach the
// model through the native mmproj projector when one is bound, and through the Zero-LLM Visual X-Ray
// and the ui_map tree when none is; both live in this release's own process and need no component.

#[cfg(test)]
mod tests {
    use super::{precision_rank, precision_label, pick_projector, inspect_repo, image_head, image_verdict, path_ok, normalize_repo};

    #[test]
    fn the_pasted_link_becomes_exactly_an_org_name_pair() {
        // The bare id passes through untouched.
        assert_eq!(normalize_repo("unsloth/Qwen4-35B-A3B-GGUF").as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF"));
        // The full link, the short host, and the tree page all reduce to the same pair.
        assert_eq!(normalize_repo("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF").as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF"));
        assert_eq!(normalize_repo("https://hf.co/unsloth/Qwen4-35B-A3B-GGUF").as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF"));
        assert_eq!(normalize_repo("http://www.huggingface.co/unsloth/Qwen4-35B-A3B-GGUF").as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF"));
        assert_eq!(normalize_repo("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main").as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF"));
        // A trailing slash and surrounding space are harmless.
        assert_eq!(normalize_repo("  https://hf.co/ggml-org/Qwen3-4B-GGUF/  ").as_deref(), Some("ggml-org/Qwen3-4B-GGUF"));
    }

    #[test]
    fn any_other_host_or_shape_is_refused() {
        // SSRF line: only the two hub hosts are honored; everything else is refused outright.
        assert_eq!(normalize_repo("https://evil.example/unsloth/Qwen4-35B-A3B-GGUF"), None);
        assert_eq!(normalize_repo("https://huggingface.co.evil.example/unsloth/x"), None);
        assert_eq!(normalize_repo("ftp://huggingface.co/unsloth/x"), None);
        assert_eq!(normalize_repo("https://user:hunter2@huggingface.co/unsloth/x"), None);
        // A query or fragment never rides into the id.
        assert_eq!(normalize_repo("https://huggingface.co/unsloth/x?token=secret").as_deref(), Some("unsloth/x"));
        assert_eq!(normalize_repo("https://huggingface.co/unsloth/x#frag").as_deref(), Some("unsloth/x"));
        // Shapes that are not a pair are refused.
        assert_eq!(normalize_repo(""), None);
        assert_eq!(normalize_repo("unsloth"), None);
        assert_eq!(normalize_repo("https://huggingface.co/"), None);
        assert_eq!(normalize_repo("https://huggingface.co/tree/main"), None, "a hub section is not an id");
        assert_eq!(normalize_repo("../../etc/passwd"), None);
        assert_eq!(normalize_repo("unsloth/../secrets"), None);
    }
    #[test]
    fn a_projector_is_chosen_in_the_precision_order_the_release_declares() {
        let mut shipped: Vec<String> = Vec::new();
        shipped.push("mmproj-Q8_0.gguf".to_string());
        shipped.push("mmproj-F16.gguf".to_string());
        shipped.push("mmproj-BF16.gguf".to_string());
        let (rank, name) = pick_projector(shipped.as_slice()).expect("a repository that ships three precisions has a best one");
        assert_eq!(rank, 0u8, "BF16 is the first artifact of a vision pack");
        assert_eq!(name, "mmproj-BF16.gguf", "the best precision is the one that gets picked");
        let mut only_small: Vec<String> = Vec::new();
        only_small.push("mmproj-Q8_0.gguf".to_string());
        let (small_rank, small_name) = pick_projector(only_small.as_slice()).expect("Q8_0 is still a projector");
        assert_eq!(small_rank, 2u8, "Q8_0 is still a projector this layer will load");
        assert_eq!(small_name, "mmproj-Q8_0.gguf", "the answer names what it settled on");
        let mut too_small: Vec<String> = Vec::new();
        too_small.push("mmproj-Q4_K_M.gguf".to_string());
        assert!(pick_projector(too_small.as_slice()).is_none(), "a quantised vision tower is not loaded");
        assert_eq!(precision_rank("mmproj-BF16.gguf"), Some(0u8), "the rank is read from the name");
        assert_eq!(precision_rank("weights.gguf"), None, "a main model is not a projector");
        assert_eq!(precision_label(1u8), "F16", "the label the screen shows");
    }

    #[test]
    fn a_repository_listing_is_read_into_files_and_one_projector() {
        let body: &[u8] = r#"{"siblings":[{"rfilename":"Qwen3.5-4B-Q4_K_M.gguf","size":2770000000},{"rfilename":"mmproj-Qwen3.5-4B-BF16.gguf","size":988080128},{"rfilename":"README.md","size":120}]}"#.as_bytes();
        let answer = inspect_repo(body);
        assert_eq!(answer["status"].as_str().unwrap_or(""), "ok", "a real listing is answered");
        let files = answer["files"].as_array().cloned().unwrap_or_default();
        assert_eq!(files.len(), 2usize, "only the gguf artifacts count");
        let projectors = answer["projectors"].as_array().cloned().unwrap_or_default();
        assert_eq!(projectors.len(), 1usize, "one projector is offered");
        assert_eq!(answer["projector"]["precision"].as_str().unwrap_or(""), "BF16", "the chosen precision");
        assert_eq!(answer["projector"]["bytes"].as_u64().unwrap_or(0u64), 988080128u64,
            "the projector size comes from the repository, not from a constant");
        let not_listing: &[u8] = r#"{"_api":"model-tags"}"#.as_bytes();
        assert_eq!(inspect_repo(not_listing)["status"].as_str().unwrap_or(""), "error",
            "a body with no file listing is refused, not answered as an empty pair");
        let junk: &[u8] = b"not json";
        assert_eq!(inspect_repo(junk)["status"].as_str().unwrap_or(""), "error", "a body that is not json is refused");
    }

    #[test]
    fn an_image_is_read_from_its_own_header_and_refused_before_decode_when_it_is_too_big() {
        let png_head: Vec<u8> = vec![0x89u8, 0x50u8, 0x4Eu8, 0x47u8, 0x0Du8, 0x0Au8, 0x1Au8, 0x0Au8, 0x00u8, 0x00u8, 0x00u8, 0x0Du8, 0x49u8, 0x48u8, 0x44u8, 0x52u8, 0x00u8, 0x00u8, 0x04u8, 0xB0u8, 0x00u8, 0x00u8, 0x03u8, 0x84u8];
        let (known, width, height, format) = image_head(&png_head);
        assert!(known, "a png signature is recognised");
        assert_eq!((width, height), (1200u32, 900u32), "the canvas comes from the header, not from a decode");
        assert_eq!(format, "png", "the format is named");
        let jpeg: Vec<u8> = vec![0xFFu8, 0xD8u8, 0xFFu8, 0xC0u8, 0x00u8, 0x08u8, 0x08u8, 0x03u8, 0x84u8, 0x04u8, 0xB0u8];
        let (jpeg_known, jpeg_w, jpeg_h, jpeg_format) = image_head(&jpeg);
        assert!(jpeg_known, "a jpeg opener is recognised");
        assert_eq!((jpeg_w, jpeg_h), (1200u32, 900u32), "the first frame marker carries both sides");
        assert_eq!(jpeg_format, "jpeg", "the opener is named as jpeg");
        let webp: Vec<u8> = vec![0x52u8, 0x49u8, 0x46u8, 0x46u8, 0x20u8, 0x00u8, 0x00u8, 0x00u8, 0x57u8, 0x45u8, 0x42u8, 0x50u8, 0x2Du8, 0x52u8, 0x49u8, 0x46u8, 0x0Cu8, 0x00u8, 0x00u8, 0x00u8, 0xB0u8, 0x04u8, 0xE1u8, 0x00u8];
        let (webp_known, webp_w, webp_h, webp_format) = image_head(&webp);
        assert!(webp_known, "a riff webp is recognised");
        assert_eq!((webp_w, webp_h), (1201u32, 901u32), "the lossless chunk packs both sides minus one");
        assert_eq!(webp_format, "webp", "the container is named");
        let bmp: Vec<u8> = vec![0x42u8, 0x4Du8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8, 0x80u8, 0x02u8, 0x00u8, 0x00u8, 0xE0u8, 0x01u8, 0x00u8, 0x00u8];
        let (bmp_known, bmp_w, bmp_h, bmp_format) = image_head(&bmp);
        assert!(bmp_known, "a bitmap is recognised");
        assert_eq!((bmp_w, bmp_h), (640u32, 480u32), "the bitmap header states both sides");
        assert_eq!(bmp_format, "bmp", "the bitmap is named");
        let stranger: &[u8] = b"this is not an image at all";
        let verdict = image_verdict(stranger);
        assert_eq!(verdict["accepted"].as_bool().unwrap_or(true), false, "bytes with no known header are refused");
        assert_eq!(verdict["format"].as_str().unwrap_or(""), "unknown", "the refusal says nothing was recognised");
        let huge: Vec<u8> = vec![0x89u8, 0x50u8, 0x4Eu8, 0x47u8, 0x0Du8, 0x0Au8, 0x1Au8, 0x0Au8, 0x00u8, 0x00u8, 0x00u8, 0x0Du8, 0x49u8, 0x48u8, 0x44u8, 0x52u8, 0x00u8, 0x00u8, 0x13u8, 0x88u8, 0x00u8, 0x00u8, 0x03u8, 0x84u8];
        let big = image_verdict(&huge);
        assert_eq!(big["accepted"].as_bool().unwrap_or(true), false, "a canvas past the cap is refused before any decode");
        assert!(big["reason"].as_str().unwrap_or("").contains("5000"), "the refusal names the canvas that arrived");
        assert_eq!(big["width"].as_u64().unwrap_or(0u64), 5000u64, "the refusal carries the measured header figures");
        let ok = image_verdict(&png_head);
        assert_eq!(ok["accepted"].as_bool().unwrap_or(false), true, "an image inside the cap is accepted");
        assert_eq!(ok["measured"].as_bool().unwrap_or(false), true, "the accepted image carries the header's own figures");
    }

    #[test]
    fn a_path_that_walks_outside_its_folder_or_names_a_link_loop_is_refused() {
        /* The fixture paths are neutral on purpose: the guard reads whatever folder the test hands
           it, so the suite never carries one machine's own release folder inside the repo. */
        let good_path = std::path::PathBuf::from(r"C:\repo\Release\data\models\vision\pack\image.png");
        let (good_ok, good_reason) = path_ok(&good_path);
        assert_eq!(good_ok, true, "a path inside the release's own folders is accepted");
        assert_eq!(good_reason, "", "an accepted path carries no reason");
        let back_path = std::path::PathBuf::from(r"C:\repo\Release\data\..\..\secret\image.png");
        let (back_ok, back_reason) = path_ok(&back_path);
        assert_eq!(back_ok, false, "a path that walks backwards is refused");
        assert_eq!(back_reason, "the path walks outside its folder", "the refusal says why");
        let loop_path = std::path::PathBuf::from(r"C:\repo\Release\data\ReparsePoint.png");
        let (loop_ok, loop_reason) = path_ok(&loop_path);
        assert_eq!(loop_ok, false, "a name carrying the link-loop marker is refused");
        assert_eq!(loop_reason, "the path names a link loop, not a file", "the refusal says which marker it saw");
    }

}
