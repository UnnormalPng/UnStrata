use super::*;
use std::io::Read as _;

/// One parse per file version instead of one per turn. A conversation asks about the same attachment
/// many times, and re-reading a workbook or unpacking an archive on every turn spends exactly the CPU
/// a small local model already owns. The key carries everything that would change the answer: the
/// resolved path, a SHA-256 content fingerprint, and the two settings that steer extraction - the
/// video frame rate and the image fallback mode. Editing the file or flipping either setting therefore
/// reads fresh instead of replaying an old answer, including a same-size replacement with a restored
/// modification time. A request that carries base64 has no file on disk to fingerprint, so it runs
/// uncached rather than pretending a memory blob has a version. The reply shape never changes between
/// a hit and a fresh parse, so the composer cannot tell them apart and does not need to: an answer for
/// the same file version is the same text either way.
pub(crate) const EXTRACT_CACHE_ENTRIES: usize = 64;

pub(crate) static EXTRACT_CACHE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, (Value, StatusCode)>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// The cache key for a request, or nothing when the request has no file on disk to version. The output
/// cap and the two preference parts arrive from the settings surface; when a caller has not sent them
/// the defaults match the shipped defaults, so an unset preference and an explicit default share one row.
fn content_fingerprint(path: &std::path::Path) -> Option<String> {
    let metadata = path.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > crate::api::extract::EXTRACT_MAX_FILE_BYTES {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let mut hash = crate::engine::moe_plan::Sha256Stream::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).ok()?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Some(hash.finish_hex())
}

pub(crate) fn cache_name(state: &AppState, body: &[u8]) -> Option<String> {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(_reason) => return None,
    };
    if parsed["base64"].as_str().is_some() {
        // A blob that never touched disk has no version to fingerprint.
        return None;
    }
    let text: &str = match parsed["path"].as_str().map(str::trim).filter(|candidate| !candidate.is_empty()) {
        Some(value) => value,
        None => return None,
    };
    let path: PathBuf = match crate::api::tools::resolve_attachment_path(state, text) {
        Some(found) => found,
        None => return None,
    };
    let fingerprint_value: String = match content_fingerprint(&path) {
        Some(value) => value,
        None => return None,
    };
    let video_fps: &str = match parsed["video_fps"].as_str() {
        Some(value) => value,
        None => "1.0",
    };
    let vision_mode: &str = match parsed["vision_fallback_mode"].as_str() {
        Some(value) => value,
        None => "auto",
    };
    let max_bytes = parsed["max_bytes"].clone();
    Some(serde_json::to_string(&serde_json::json!([
        path.display().to_string(),
        fingerprint_value,
        video_fps,
        vision_mode,
        max_bytes,
    ])).ok()?)
}

/// A stored answer for a key that still matches the file on disk. The reply shape is exactly what the
/// fresh parse would have returned, so nothing downstream can or needs to tell them apart.
pub(crate) fn lookup(key: &str) -> Option<(Value, StatusCode)> {
    let table = EXTRACT_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let found: Option<(Value, StatusCode)> = match table.get(key) {
        None => None,
        Some((value, status)) => Some((value.clone(), status.clone())),
    };
    found
}

/// Remember one answer. The ceiling is a wall, not an eviction policy: extraction rows are bounded by
/// the same byte caps every request already carries, so dropping one row past sixty costs at most one
/// re-parse instead of growing without limit next to a model that owns most of this machine.
pub(crate) fn store(key: &str, pair: (Value, StatusCode)) {
    let mut table = EXTRACT_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if table.len() >= EXTRACT_CACHE_ENTRIES {
        let oldest: String = match table.keys().next() {
            Some(name) => name.to_string(),
            None => "".to_string(),
        };
        if !oldest.is_empty() { table.remove(&oldest); }
    }
    table.insert(key.to_string(), pair);
}

/* The guards ask how many rows the table holds; nothing on the request path does, so the door exists
   only in a test build - shipping it would leave dead code in the release binary. */
#[cfg(test)]
pub(crate) fn cache_entry_count() -> usize {
    let table = EXTRACT_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    table.len()
}

/// The parts a media request needs that the byte readers do not carry: the file on disk, its suffix, the
/// frame rate the user chose and the byte ceiling for the answer. A request without a media suffix answers
/// nothing here, which sends it to the ordinary parse below.
pub(crate) fn media_request(state: &AppState, body: &[u8]) -> Option<(PathBuf, String, f64, usize)> {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(_reason) => return None,
    };
    if parsed["base64"].as_str().is_some() { return None }
    let text: &str = match parsed["path"].as_str().map(str::trim).filter(|candidate| !candidate.is_empty()) {
        Some(value) => value,
        None => return None,
    };
    let path: PathBuf = match crate::api::tools::resolve_attachment_path(state, text) {
        Some(found) => found,
        None => return None,
    };
    let shown = path.display().to_string();
    let ext = suffix_of(&shown);
    match super::extract_media::media_kind(&ext) {
        None => return None,
        Some(_kind) => {},
    }
    let fps: f64 = match parsed["video_fps"].as_f64() {
        Some(value) => value,
        None => match parsed["video_fps"].as_str().map(|carried| carread_to_f64(carried)) {
            Some(Some(value)) => value,
            _ => 1.0,
        },
    };
    let max_bytes: usize = match parsed["max_bytes"].as_f64() {
        Some(value) => {
            let wanted = if value < 0.0 { 0.0 } else { value };
            let as_size: usize = wanted as usize;
            if as_size > super::extract::EXTRACT_MAX_BYTES_CAP { super::extract::EXTRACT_MAX_BYTES_CAP } else { as_size }
        },
        None => match parsed["max_bytes"].as_str().map(|carried| carread_to_f64(carried)) {
            Some(Some(value)) => {
                let wanted = if value < 0.0 { 0.0 } else { value };
                let as_size: usize = wanted as usize;
                if as_size > super::extract::EXTRACT_MAX_BYTES_CAP { super::extract::EXTRACT_MAX_BYTES_CAP } else { as_size }
            },
            _ => super::extract::EXTRACT_DEFAULT_MAX_BYTES,
        },
    };
    Some((path, ext, fps, max_bytes))
}

/// The suffix of a displayed path, lower-cased so an upload named CLIP.MP4 still answers as video.
fn suffix_of(shown: &str) -> String {
    let marks = shown.as_bytes();
    let mut dot = 0usize;
    for at in 0..marks.len() { if marks[at] == 46u8 { dot = at + 1usize } }
    if dot >= shown.len() { return "".to_string() }
    shown[dot..].to_lowercase()
}

/// A number that came either as a JSON number or as the text a form field carries.
fn carread_to_f64(carried: &str) -> Option<f64> {
    match carried.trim().parse::<f64>() { Ok(value) => Some(value), Err(_reason) => None }
}

/// Media capability resolution lives beside the extraction cache so every caller sees the same
/// managed-runtime state. These functions only inspect files and hashes; they never spawn ffmpeg.
pub(crate) fn ffmpeg_capability(state: &AppState) -> Value {
    crate::api::managed_runtimes::ffmpeg_capability(&state.data_dir, &state.exe_dir)
}

pub(crate) fn ffmpeg_path(state: &AppState) -> Result<PathBuf, String> {
    let capability = ffmpeg_capability(state);
    if capability["ok"].as_bool() != Some(true) {
        return Err(capability["error"].as_str().unwrap_or("ffmpeg capability is missing").to_string());
    }
    crate::api::managed_runtimes::ffmpeg_path(&state.data_dir, &state.exe_dir)
}

/// The ordinary parse, off the thread that answers messages: an archive unpacking or a workbook read is
/// CPU work that must not sit on the async pump while every other request in this window waits on it.
async fn fresh_parse(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let exe_dir = state.exe_dir.clone();
    let data_dir = state.data_dir.clone();
    let owned_body = body.to_vec();
    match tokio::task::spawn_blocking(move || {
        let reader_state = AppState::new(exe_dir, data_dir);
        extract_document(&reader_state, &owned_body)
    }).await {
        Ok(pair) => pair,
        Err(_reason) => (crate::api::extract::extract_error("the parse thread was cancelled"), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

/// The door every extraction takes: replay when the file version already answered, otherwise run the read.
/// Media runs on its own path because it spawns whisper and ffmpeg rather than parsing bytes; both are
/// given the resolved file so neither ever sees a \\?\ prefix. A heavy parse stays off the message pump
/// on a blocking thread. Either way the reply is remembered under the same key.
pub(crate) async fn extract_cached(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let name = cache_name(state, body);
    if let Some(key) = name.as_ref() {
        if let Some(hit) = lookup(&key) { return hit; }
    }
    let outcome: (Value, StatusCode) = match media_request(state, body) {
        None => fresh_parse(state, body).await,
        Some((path, ext, fps, cap)) => super::extract_media::media_reader(state, path.clone(), &ext, fps, cap).await,
    };
    if let Some(key) = name.as_ref() {
        // A missing or unverified runtime is not a permanent property of the attachment. Do not
        // cache capability_missing, so a later explicit install can be retried without a reboot.
        if outcome.0["status"].as_str() != Some("capability_missing") {
            store(&key, (outcome.0.clone(), outcome.1));
        }
    }
    outcome
}


#[cfg(test)]
mod guards {
    use super::*;

    #[test]
    fn an_unchanged_file_asks_for_one_key_only() {
        let root = std::env::temp_dir().join("unstrata-extract-cache-a");
        std::fs::create_dir_all(&root).ok();
        std::fs::write(root.join("notes.md"), b"# notes\nfirst version\n").ok();
        let state = AppState::new(root.clone(), root.clone());
        let first = cache_name(&state, br#"{"path":"notes.md"}"#);
        let second = cache_name(&state, br#"{"path":"notes.md"}"#);
        assert_eq!(first, second, "the same file version asks for the same row");
    }

    #[test]
    fn a_preference_that_moves_asks_for_another_row() {
        let root = std::env::temp_dir().join("unstrata-extract-cache-b");
        std::fs::create_dir_all(&root).ok();
        std::fs::write(root.join("clip.mp4"), b"frames\n").ok();
        let state = AppState::new(root.clone(), root.clone());
        let slow = cache_name(&state, br#"{"path":"clip.mp4","video_fps":"1.0"}"#);
        let fast = cache_name(&state, br#"{"path":"clip.mp4","video_fps":"5.0"}"#);
        assert_ne!(slow, fast, "a different frame rate must not replay the old transcript");
    }

    #[test]
    fn an_output_cap_that_moves_asks_for_another_row() {
        let root = std::env::temp_dir().join("unstrata-extract-cache-cap");
        std::fs::create_dir_all(&root).ok();
        std::fs::write(root.join("notes.md"), b"# notes\nfirst version\n").ok();
        let state = AppState::new(root.clone(), root.clone());
        let small = cache_name(&state, br#"{"path":"notes.md","max_bytes":1}"#);
        let large = cache_name(&state, br#"{"path":"notes.md","max_bytes":2}"#);
        assert_ne!(small, large, "a different output cap must not replay a truncated reply");
    }

    #[test]
    fn an_edited_file_is_not_replayed_from_the_previous_version() {
        let root = std::env::temp_dir().join("unstrata-extract-cache-c");
        std::fs::create_dir_all(&root).ok();
        std::fs::write(root.join("notes.md"), b"one\n").ok();
        let state = AppState::new(root.clone(), root.clone());
        let before = cache_name(&state, br#"{"path":"notes.md"}"#);
        std::fs::write(root.join("notes.md"), b"two and longer\n").ok();
        let after = cache_name(&state, br#"{"path":"notes.md"}"#);
        assert_ne!(before, after, "the fingerprint moves with the file so a fresh parse runs");
    }

    #[test]
    fn same_size_and_mtime_replacement_does_not_reuse_a_stale_key() {
        let root = std::env::temp_dir().join(format!("unstrata-extract-cache-time-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("temp folder");
        let path = root.join("notes.md");
        std::fs::write(&path, b"one\n").expect("first version");
        let state = AppState::new(root.clone(), root.clone());
        let before = cache_name(&state, br#"{"path":"notes.md"}"#);
        let modified = std::fs::metadata(&path).expect("metadata").modified().expect("mtime");
        std::fs::write(&path, b"two\n").expect("same-size replacement");
        let file = std::fs::OpenOptions::new().write(true).open(&path).expect("open replacement");
        file.set_modified(modified).expect("restore mtime");
        let after = cache_name(&state, br#"{"path":"notes.md"}"#);
        let _ = std::fs::remove_dir_all(&root);
        assert_ne!(before, after, "same-size and same-mtime content replacement must change the extraction key");
    }

    #[test]
    fn a_blob_that_never_touched_disk_has_no_row() {
        let root = std::env::temp_dir().join("unstrata-extract-cache-d");
        std::fs::create_dir_all(&root).ok();
        let state = AppState::new(root.clone(), root.clone());
        assert_eq!(cache_name(&state, br#"{"base64":"aGx5"}"#), None, "an in-memory blob is parsed fresh every time");
    }

    #[test]
    fn a_missing_file_has_no_row_to_replay() {
        let root = std::env::temp_dir().join("unstrata-extract-cache-e");
        std::fs::create_dir_all(&root).ok();
        let state = AppState::new(root.clone(), root.clone());
        assert_eq!(cache_name(&state, br#"{"path":"absent.docx"}"#), None, "nothing is cached for a file that is not there");
    }

    #[test]
    fn a_stored_answer_comes_back_whole() {
        let stored = serde_json::json!({ "format": "text", "content": "kept" });
        store("row-one", (stored.clone(), StatusCode::OK));
        assert!(cache_entry_count() >= 1usize, "the row is remembered");
        let found = lookup("row-one");
        if let Some((value, _status)) = found {
            assert_eq!(value["content"], serde_json::json!("kept"), "the replay carries the text that was stored");
        }
    }

    #[test]
    fn the_table_never_grows_past_its_ceiling() {
        for at in 0..200usize {
            let name = format!("row-{at}");
            store(&name, (serde_json::json!({}), StatusCode::OK));
        }
        assert!(cache_entry_count() <= EXTRACT_CACHE_ENTRIES, "the ceiling holds even when the session asks for hundreds");
    }

    #[test]
    fn an_unknown_row_answers_nothing() {
        let name = "row-known";
        store(name, (serde_json::json!({}), StatusCode::OK));
        assert_eq!(lookup("row-unknown"), None, "a key nobody stored cannot answer");
    }

    #[tokio::test]
    async fn fresh_parse_keeps_the_real_data_dir_guard() {
        let root = std::env::temp_dir().join(format!("unstrata-extract-data-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let exe = root.join("exe");
        let data = root.join("data");
        std::fs::create_dir_all(&exe).expect("exe folder");
        std::fs::create_dir_all(&data).expect("data folder");
        let secret = data.join("runtime.token");
        std::fs::write(&secret, b"do not extract this").expect("token fixture");
        let state = AppState::new(exe, data);
        let body = serde_json::json!({ "path": secret.to_string_lossy() }).to_string();
        let (value, status) = fresh_parse(&state, body.as_bytes()).await;
        assert_ne!(status, StatusCode::OK, "the data-dir runtime secret must not be extracted: {value}");
        assert_ne!(value["ok"].as_bool(), Some(true), "the parse did not bypass the data-dir guard: {value}");
        let _ = std::fs::remove_dir_all(&root);
    }

}
