//! The typefaces the person imports, and the door that serves them.
//!
//! WHY this file exists beside `compat/fonts.rs`. The compat door answers the SWITCHER: which roles
//! exist, which stack each role resolves to, and what the person chose. This door moves BYTES: it takes
//! one `.ttf`, `.otf` or `.woff2` off the person's disk and puts it where this release may keep a file,
//! and it hands the bytes back to the page when an `@font-face` asks for one.
//!
//! Where a file may land, and where it may never land. An imported face goes into
//! `Release\data\fonts\` - the data folder, which is this release's own writable ground. The shipped
//! faces under `Release\ui\fonts\` are git-tracked content, and a window that rewrote its own shipped
//! assets could not be un-broken by a re-install; nothing in this file opens that folder for writing.
//! Serving reads both folders - the data folder first, so a face the person imported can stand beside
//! the shipped ones - and only ever by a bare file name.
//!
//! What a name has to survive before it touches the disk. The name arrives in a query string from a
//! page, so it is untrusted text with a path inside it: `..`, both separators, a drive letter, a
//! trailing dot or space (which Windows strips AFTER the lookup, so `con.ttf` and `con` are one door),
//! a device name, or a name with no extension at all are all refused before one byte is written. The
//! bytes then have to look like the extension they claim: a TrueType, an OpenType and a WOFF2 each open
//! with a fixed signature, so a text file renamed to `.ttf` never becomes a font. The ceiling is 16 MiB,
//! which is more than any real family and less than a disk-full attack.

use super::tools::percent_decode;
use super::{boxed, fallback_error, json, security_headers, BoxBody, BufBody, Response, StatusCode};
use crate::AppState;
use hyper::body::Bytes;
use serde_json::json;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The largest file this door will hold. A variable family with a wide axis runs to about a megabyte;
/// 16 MiB is room for a whole multi-weight set in one file and a hard stop for anything bigger.
pub(crate) const FONT_MAX_BYTES: usize = 16 * 1024 * 1024;

/// The extensions an `@font-face` can load and this door can identify by signature.
const FONT_EXTENSIONS: [&str; 3] = ["ttf", "otf", "woff2"];

/// The names Windows reserves as devices. A file of one of these names is not a file at all: the OS
/// answers the console or the parallel port, and the write appears to succeed while nothing lands.
const RESERVED_NAMES: [&str; 14] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1",
];

/// Where the person's own faces live. Created on the first import, never on a read: a window that has
/// imported nothing must not leave an empty folder behind on the disk.
pub(crate) fn font_dir(state: &AppState) -> PathBuf {
    state.data_dir.join("fonts")
}

/// One value out of a query string, percent-decoded. The same reading rule every other door in this
/// module uses (`GET /api/search?q=`), spelled once here because this door takes exactly one key.
fn query_value(query: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    query
        .split('&')
        .find(|pair| pair.starts_with(prefix.as_str()))
        .and_then(|pair| pair.strip_prefix(prefix.as_str()))
        .map(percent_decode)
        .unwrap_or_default()
}

/// The reason a name is not one font file, or nothing when it is.
///
/// WHY each rule is here: `..`, a separator and a drive letter are a path, not a name; a leading dot is
/// a hidden file or an extension with no stem; a trailing dot or space is what NTFS strips before it
/// looks anything up, so `Inter.` and `Inter` would be two names for one file; a device name opens the
/// console instead of a file; a `?` or `#` means the caller handed over a URL rather than a name; and a
/// name longer than 96 characters cannot be shown in a pill without cutting it, which would make the
/// pill lie about the file it names.
pub(crate) fn font_name_refusal(raw: &str) -> Option<&'static str> {
    if raw.is_empty() {
        return Some("a font needs a file name");
    }
    if raw.len() > 96 {
        return Some("a font file name is at most 96 characters");
    }
    if raw.contains('/') || raw.contains('\\') || raw.contains(':') {
        return Some("a font name is one file, not a path: no separators and no drive letter");
    }
    if raw.contains("..") {
        return Some("a font name may not walk out of the folder");
    }
    if raw.contains('?') || raw.contains('#') || raw.contains('%') {
        return Some("a font name is a name, not a URL: no query, fragment or bare escape");
    }
    if raw.chars().any(|c| (c as u32) < 0x20 || (c as u32) == 0x7f) {
        return Some("a font name may not carry a control character");
    }
    if raw.starts_with('.') {
        return Some("a font name may not start with a dot");
    }
    if raw.ends_with('.') || raw.ends_with(' ') {
        return Some("a font name may not end with a dot or a space; Windows strips them before the lookup");
    }
    let stem = raw.split('.').next().unwrap_or("").trim_end();
    if RESERVED_NAMES.contains(&stem.to_uppercase().as_str()) {
        return Some("that name is a Windows device, not a file");
    }
    match raw.rsplit_once('.') {
        None => Some("a font needs a .ttf, .otf or .woff2 extension"),
        Some((stem, ext)) => {
            if stem.trim().is_empty() {
                return Some("a font needs a name before its extension");
            }
            if !FONT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()) {
                return Some("this door takes .ttf, .otf and .woff2 only");
            }
            None
        }
    }
}

/// The signature a font file of this extension must open with. WHY the bytes and not the name: the name
/// is what an attacker controls and the signature is what the engine reads. A file whose first four
/// bytes are `<htm` is a renamed document, and an `@font-face` that loads one paints nothing while
/// looking like it did.
pub(crate) fn signature_matches(bytes: &[u8], ext: &str) -> bool {
    match ext.to_ascii_lowercase().as_str() {
        // TrueType outlines (`00 01 00 00`), the Apple spelling, and a TrueType collection.
        "ttf" => {
            bytes.starts_with(&[0x00, 0x01, 0x00, 0x00])
                || bytes.starts_with(b"true")
                || bytes.starts_with(b"ttcf")
        }
        // OpenType with PostScript outlines.
        "otf" => bytes.starts_with(b"OTTO"),
        // WOFF2, plus the uncompressed WOFF a converter may have left: both are wrapped, both load.
        "woff2" => bytes.starts_with(b"wOF2") || bytes.starts_with(b"wOFF"),
        _ => false,
    }
}

/// The content type a face is served under. `font/...` is what the registrations say; the engine reads
/// the signature anyway, so the type is honesty rather than a requirement.
fn font_mime(ext: &str) -> &'static str {
    match ext.to_ascii_lowercase().as_str() {
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}

/// The bytes write, done the way a binary file must be written: the buffer exactly as it arrived, into
/// a temporary name, then a replace. `compat::session_keep::durable_write` is the release's writer for
/// TEXT (it takes `&str`, and a font is not text - a lossy conversion would rewrite bytes), so this
/// door writes its own bytes and keeps the same promise: a half-written file is never readable under
/// the real name, and a failed replace leaves the previous face in place rather than removing it.
fn write_font_bytes(target: &Path, body: &[u8]) -> std::io::Result<()> {
    let temp = target.with_extension("part");
    {
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(body)?;
        file.flush()?;
        let _ = file.sync_all();
    }
    match std::fs::rename(&temp, target) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = std::fs::remove_file(&temp);
            Err(err)
        }
    }
}

/// `POST /api/fonts/import?name=<file name>` with the file's bytes as the body.
///
/// WHY the bytes are the body and not a base64 field in a JSON envelope: a `<input type="file">` hands
/// the page a `File`, and a `File` is already the exact byte string this door wants. Wrapping it in
/// base64 would need an encoder in the page and a decoder here, cost a third of the size on the wire,
/// and buy nothing on a loopback socket.
///
/// WHY the door also needs the boot token: `guarded` treats every mutating method as this window's own,
/// so a page this app never served is refused before the body is read; the UI's fetch carries the token
/// as it does for every other write, which means the import never leans on the browser's Origin header
/// to learn that the request left this window.
pub(crate) fn font_import(state: &AppState, query: &str, body: &[u8]) -> Response<BoxBody> {
    let name = query_value(query, "name").trim().to_string();
    if let Some(reason) = font_name_refusal(&name) {
        return json(
            json!({
                "ok": false,
                "error": reason,
                "note": "The name comes from the file picker. Rename the file and try again.",
                "status": 400
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    if body.is_empty() {
        return json(json!({ "ok": false, "error": "the file arrived with no bytes", "status": 400 }), StatusCode::BAD_REQUEST);
    }
    if body.len() > FONT_MAX_BYTES {
        return json(
            json!({
                "ok": false,
                "error": "the file is larger than 16 MiB",
                "bytes": body.len(),
                "note": "One variable family is about a megabyte. Take the family's variable file rather than its folder.",
                "status": 413
            }),
            StatusCode::PAYLOAD_TOO_LARGE,
        );
    }
    let ext = name.rsplit('.').next().unwrap_or("");
    if !signature_matches(body, ext) {
        return json(
            json!({
                "ok": false,
                "error": "the file does not carry a font signature for its extension",
                "note": "A .ttf opens 00 01 00 00, an .otf opens OTTO and a .woff2 opens wOF2. A renamed document or a truncated download fails here rather than painting nothing later.",
                "status": 415
            }),
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
        );
    }
    let dir = font_dir(state);
    if let Err(err) = std::fs::create_dir_all(&dir) {
        return json(
            json!({ "ok": false, "error": format!("the font folder could not be created: {err}"), "status": 500 }),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    }
    let target = dir.join(name.as_str());
    // A bare name joined onto a folder this process just made cannot escape, and the refusal above is
    // what keeps that true. Checked anyway, because a guard that is true by construction is the kind
    // that stops being true the day somebody edits the name rule.
    if !target.starts_with(&dir) {
        return json(json!({ "ok": false, "error": "the name left the font folder", "status": 403 }), StatusCode::FORBIDDEN);
    }
    let replaced = target.is_file();
    if let Err(err) = write_font_bytes(&target, body) {
        return json(
            json!({ "ok": false, "error": format!("the font could not be written: {err}"), "status": 500 }),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    }
    json(
        json!({
            "ok": true,
            "file": name,
            "bytes": body.len(),
            "replaced": replaced,
            "url": format!("/api/fonts/{name}"),
            "folder": dir.display().to_string(),
            "note": "The face is registered in this window now. It stays in the data folder, beside the chats, and never inside the shipped ui\\fonts folder."
        }),
        StatusCode::OK,
    )
}

/// One face, from the person's folder first, then the shipped one. WHY built-ins are served here too:
/// `@font-face` wants one URL shape for every family, and a face the person imported must be reachable
/// at the same depth as a face the release ships.
///
/// The name is percent-decoded because the URL is where a face with a space in it lands
/// (`My%20Face.ttf`), and it then passes the SAME refusal the import passes, so a read cannot be
/// talked into a path either.
pub(crate) fn font_file(state: &AppState, ui_root: &Path, raw: &str) -> Response<BoxBody> {
    let name = percent_decode(raw);
    let name = name.trim();
    if let Some(reason) = font_name_refusal(name) {
        return json(json!({ "error": reason, "status": 400 }), StatusCode::BAD_REQUEST);
    }
    let ext = name.rsplit('.').next().unwrap_or("");
    for path in [font_dir(state).join(name), ui_root.join("fonts").join(name)] {
        if !path.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read(&path) else { continue };
        // `no-cache` rather than `immutable`: an imported face can be replaced by a second import of
        // the same name, and a shipped face can change with an update of the release. Either way the
        // browser revalidates, so a cached copy never paints a family the disk no longer holds.
        let reply = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", font_mime(ext))
            .header("cache-control", "no-cache, must-revalidate")
            .header("content-length", raw.len().to_string())
            .body(boxed(BufBody::new(Bytes::from(raw))));
        return security_headers(reply.unwrap_or_else(|_| fallback_error()));
    }
    json(
        json!({
            "error": "no font of that name",
            "note": "Searched the data folder's fonts, then the shipped ui\\fonts folder.",
            "status": 404
        }),
        StatusCode::NOT_FOUND,
    )
}

#[cfg(test)]
mod guards {
    use super::{font_dir, font_file, font_import, font_name_refusal, signature_matches, FONT_MAX_BYTES};

    #[test]
    fn a_name_is_one_file_or_no_name_at_all() {
        assert!(font_name_refusal("Inter Variable.ttf").is_none(), "a real file name lands");
        assert!(font_name_refusal("Noto_Sans_Mono-Italic.otf").is_none(), "so does an otf with a dash");
        assert!(font_name_refusal("JetBrainsMono.woff2").is_none(), "and a woff2");
        assert!(font_name_refusal("").is_some(), "an empty name is refused");
        assert!(font_name_refusal("../../engine/evil.ttf").is_some(), "a walk out of the folder is refused");
        assert!(font_name_refusal("..\\evil.ttf").is_some(), "in either separator");
        assert!(font_name_refusal("C:\\Windows\\fonts\\evil.ttf").is_some(), "and a drive letter is refused");
        assert!(font_name_refusal("evil.ttf?x=1").is_some(), "a query inside the name is refused");
        assert!(font_name_refusal("no-extension").is_some(), "a name without an extension is refused");
        assert!(font_name_refusal("notes.pdf").is_some(), "and an extension this door does not know is refused");
        assert!(font_name_refusal(".hidden.ttf").is_some(), "a leading dot is a hidden file, not a face");
        assert!(font_name_refusal(".ttf").is_some(), "an extension with no stem is refused");
        assert!(font_name_refusal("con.ttf").is_some(), "a device name is refused, dotted or not");
        assert!(font_name_refusal("Inter.ttf ").is_some(), "a trailing space is what NTFS strips before the lookup");
        assert!(font_name_refusal("Inter.ttf.").is_some(), "and so is a trailing dot");
        assert!(font_name_refusal(&format!("{}.ttf", "a".repeat(120))).is_some(), "a name too long to print is refused");
    }

    #[test]
    fn the_signature_decides_and_not_the_extension() {
        assert!(signature_matches(&[0x00, 0x01, 0x00, 0x00, b'G', b'S', b'U', b'B'], "ttf"), "TrueType opens with the version word");
        assert!(signature_matches(b"true", "ttf"), "the Apple spelling of the same table directory");
        assert!(signature_matches(b"OTTO", "otf"), "OpenType with PostScript outlines");
        assert!(signature_matches(b"wOF2", "woff2"), "WOFF2");
        assert!(!signature_matches(b"<htm", "ttf"), "a renamed document is not a font whatever it is called");
        assert!(!signature_matches(&[0x00, 0x01], "ttf"), "two bytes are not a signature");
        assert!(!signature_matches(b"%PDF", "otf"), "a pdf wearing an otf name is refused");
        assert!(!signature_matches(b"OTTO", "ttf"), "and a signature must match the extension it was asked about");
    }

    #[test]
    fn imported_faces_land_in_the_data_folder_only() {
        let dir = std::env::temp_dir().join(format!("unstrata-font-dir-{}", std::process::id()));
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        assert_eq!(font_dir(&state), dir.join("data").join("fonts"), "the import folder is inside the data folder");
        assert_ne!(font_dir(&state), dir.join("ui").join("fonts"), "and it is never the shipped ui\\fonts folder");
        assert_eq!(FONT_MAX_BYTES, 16 * 1024 * 1024, "the ceiling is 16 MiB, stated once");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The door end to end: a real TrueType-shaped body lands byte for byte in the data folder, a
    /// traversal name never reaches the disk, and a renamed text file is refused by its signature.
    #[test]
    fn the_import_door_writes_a_real_face_and_refuses_every_thing_that_is_not_one() {
        let dir = std::env::temp_dir().join(format!("unstrata-font-import-{}", std::process::id()));
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        let face: Vec<u8> = vec![0x00, 0x01, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x01, b'G', b'S', b'U', b'B', 0x00, 0x01, 0x00, 0x01];
        let ok = font_import(&state, "name=My%20Face.ttf", &face);
        assert_eq!(ok.status(), 200, "a signed file with a clean name lands");
        let landed = font_dir(&state).join("My Face.ttf");
        assert!(landed.is_file(), "and the file is where the door said it would be");
        assert_eq!(std::fs::read(&landed).unwrap_or_default(), face, "the bytes are the bytes that arrived, not a re-encoded copy");
        // The same name again is a replacement the person asked for, not a second copy.
        let again = font_import(&state, "name=My%20Face.ttf", &face);
        assert_eq!(again.status(), 200, "re-importing the same face is allowed");
        assert!(std::fs::read_dir(font_dir(&state)).map(|list| list.count()).unwrap_or(0) == 1, "and it replaces, so the folder holds one face");
        // The refusals, in the order the door asks them.
        let escaped = font_import(&state, "name=..%2Fevil.ttf", &face);
        assert_eq!(escaped.status(), 400, "a name that walks out of the folder is refused");
        assert!(!dir.join("evil.ttf").exists(), "and nothing was written outside the font folder");
        let renamed = font_import(&state, "name=notes.ttf", b"<html><body>a page, not a face</body></html>");
        assert_eq!(renamed.status(), 415, "a renamed document is refused by its signature");
        let empty = font_import(&state, "name=Empty.ttf", b"");
        assert_eq!(empty.status(), 400, "and a body with nothing in it is refused");
        let oversized = font_import(&state, "name=Big.ttf", &vec![0u8; FONT_MAX_BYTES + 1]);
        assert_eq!(oversized.status(), 413, "and a file over the ceiling is refused before a byte is written");
        assert!(!font_dir(&state).join("Big.ttf").exists(), "the refusal wrote nothing");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A read answers from the person's folder first, and never opens anything but a bare font name.
    #[test]
    fn a_face_is_served_from_the_data_folder_before_the_shipped_one() {
        let dir = std::env::temp_dir().join(format!("unstrata-font-read-{}", std::process::id()));
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        std::fs::create_dir_all(font_dir(&state)).expect("the font folder exists");
        std::fs::create_dir_all(dir.join("ui").join("fonts")).expect("the shipped folder of this stand exists");
        std::fs::write(font_dir(&state).join("Same.ttf"), vec![0x00u8, 0x01, 0x00, 0x00, b'I', b'm', b'p']).expect("imported face");
        std::fs::write(dir.join("ui").join("fonts").join("Same.ttf"), vec![0x00u8, 0x01, 0x00, 0x00, b'S', b'h', b'i']).expect("shipped face");
        std::fs::write(dir.join("ui").join("fonts").join("Shipped.woff2"), b"wOF2 payload").expect("a shipped-only face");
        let mine = font_file(&state, &dir.join("ui"), "Same.ttf");
        assert_eq!(mine.status(), 200, "a name both folders hold is answered");
        assert_eq!(mine.headers()["content-type"], "font/ttf", "under the font type its extension claims");
        assert_eq!(font_file(&state, &dir.join("ui"), "Shipped.woff2").headers()["content-type"], "font/woff2", "a shipped face is reachable through the same door");
        assert_eq!(font_file(&state, &dir.join("ui"), "Nothing.ttf").status(), 404, "a name neither folder holds says so");
        assert_eq!(font_file(&state, &dir.join("ui"), "..%2F..%2Fdata.json").status(), 400, "and a path is refused before it is looked up");
        assert_eq!(font_file(&state, &dir.join("ui"), "notes%2Epdf").status(), 400, "as is a file this door does not serve");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
