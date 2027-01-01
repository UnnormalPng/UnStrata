use super::*;

/// Native document extraction. The caps below bound one request: the file read, the entry unpacked
/// out of the archive and the text handed back to the model.
pub(crate) const EXTRACT_DEFAULT_MAX_BYTES: usize = 256 * 1024;
pub(crate) const EXTRACT_MAX_BYTES_CAP: usize = 1024 * 1024;
pub(crate) const EXTRACT_MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;
pub(crate) const EXTRACT_MAX_ENTRY_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const EXTRACT_TEXT_EXT: &[&str] = &[
    "txt", "md", "markdown", "json", "csv", "py", "rs", "log", "toml", "yaml", "yml", "xml",
    "html", "htm", "js", "ts", "css", "ini", "cfg", "ps1", "bat", "c", "h", "cpp", "go", "sql",
];

/// The shape every refusal carries, so the composer and the tool layer read one field either way.
pub(crate) fn extract_error(reason: impl AsRef<str>) -> Value {
    let reason = reason.as_ref();
    serde_json::json!({
        "status": "error",
        "ok": false,
        "format": "error",
        "kind": "error",
        "reason": reason,
        "note": reason,
        "extracted_chars": 0,
        "truncated": false,
        "content": "",
        "text": ""
    })
}

/// Cut text to `max` bytes on a char boundary. Returns the text and whether anything was dropped.
pub(crate) fn cut_to_bytes(text: &str, max: usize) -> (String, bool) {
    if text.len() <= max {
        return (text.to_string(), false);
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (text[..end].to_string(), true)
}

/// A UTF-8 byte order mark is a file marker, not content: Office parts and Windows text files carry
/// one, and a model reading the extraction should not see it as the first character.
pub(crate) fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

/// Standard base64 with the alphabet the browser sends: padding and whitespace are ignored, so a
/// body that arrived wrapped or padded decodes the same.
pub(crate) fn base64_decode(text: &str) -> Option<Vec<u8>> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    let mut out: Vec<u8> = Vec::new();
    for byte in text.bytes() {
        if matches!(byte, b'\n' | b'\r' | b' ' | b'\t') {
            continue;
        }
        if byte == b'=' {
            continue;
        }
        let value = ALPHABET.iter().position(|c| *c == byte)? as u32;
        acc = (acc << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

pub(crate) fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

pub(crate) fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// The names inside a ZIP archive, read from the central directory. Only the directory is walked,
/// so a 20 MB archive costs a few hundred byte reads, not a decompression pass.
///
/// The listing has an entry ceiling: a malformed central directory can declare hundreds of thousands
/// of names, and each one would be kept. A package this app reads carries hundreds at most, so the walk
/// stops at the cap and answers with what it read instead of parking megabytes in the reply.
const ZIP_NAME_CAP: usize = 4096;

pub(crate) fn zip_names(zip: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    let Some(at) = zip_central_directory(zip) else { return names };
    let mut cursor = at;
    while names.len() < ZIP_NAME_CAP && cursor + 46 <= zip.len() && u32_at(zip, cursor) == Some(0x0201_4b50) {
        let name_len = u16_at(zip, cursor + 28).unwrap_or(0) as usize;
        let extra_len = u16_at(zip, cursor + 30).unwrap_or(0) as usize;
        let comment_len = u16_at(zip, cursor + 32).unwrap_or(0) as usize;
        let Some(name) = zip.get(cursor + 46..cursor + 46 + name_len) else { break };
        // OOXML names use forward slashes; a zip written by a Windows tool may carry backslashes.
        // Both spellings are read as the same entry.
        names.push(String::from_utf8_lossy(name).replace('\\', "/"));
        cursor += 46 + name_len + extra_len + comment_len;
    }
    names
}

/// Where the central directory starts. The end-of-directory record sits at the tail of the file, so
/// the last 64 KiB is scanned backwards: a forward scan can hit the same four bytes inside a
/// deflated entry and read a directory that does not exist.
pub(crate) fn zip_central_directory(zip: &[u8]) -> Option<usize> {
    let tail = zip.len().min(64 * 1024);
    let start = zip.len().checked_sub(tail)?;
    let at = (start..zip.len()).rev().find(|at| zip[*at..].starts_with(b"PK\x05\x06"))?;
    usize::try_from(u32_at(zip, at + 16)?).ok()
}

/// Whether an archive entry name is safe to use as a path inside the extraction target. A zip-slip
/// archive tries to make an entry resolve outside the directory it was meant to land in, with a `..`
/// segment, a drive prefix or a leading slash. Every reader in this process unpacks an entry into
/// memory rather than writing it to disk, so there is no escape path today; the guard sits at the
/// entry-reading boundary so that if an entry were ever written to disk it would already be refused.
/// Legitimate OOXML parts are relative names (word/document.xml, xl/worksheets/sheet1.xml) and pass
/// through untouched.
pub(crate) fn zip_entry_name_ok(name: &str) -> bool {
    // The reader normalizes backslashes to forward slashes, so both spellings are checked the same way.
    let name = name.replace('\\', "/");
    // A leading slash is an absolute path and would escape the target directory.
    if name.starts_with('/') {
        return false;
    }
    // A drive prefix (a single letter followed by a colon) is an absolute Windows path.
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    // Any `..` segment walks up out of the target directory.
    for segment in name.split('/') {
        if segment == ".." {
            return false;
        }
    }
    true
}

pub(crate) struct ZipReadBudget {
    remaining: usize,
    exceeded: bool,
}

impl ZipReadBudget {
    pub(crate) fn new(cap: usize) -> Self {
        Self { remaining: cap, exceeded: false }
    }

    pub(crate) fn exceeded(&self) -> bool {
        self.exceeded
    }

    fn charge(&mut self, amount: usize) -> bool {
        if self.exceeded || amount > self.remaining {
            self.exceeded = true;
            return false;
        }
        self.remaining -= amount;
        true
    }
}

/// Read only the central-directory declaration; this never inflates an entry.
pub(crate) fn zip_entry_declared_size(zip: &[u8], wanted: &str) -> Option<usize> {
    if !zip_entry_name_ok(wanted) {
        return None;
    }
    let directory = zip_central_directory(zip)?;
    let mut cursor = directory;
    let mut entries_seen = 0usize;
    while cursor + 46 <= zip.len() && u32_at(zip, cursor) == Some(0x0201_4b50) {
        entries_seen += 1;
        if entries_seen > ZIP_NAME_CAP {
            return None;
        }
        let name_len = u16_at(zip, cursor + 28)? as usize;
        let extra_len = u16_at(zip, cursor + 30)? as usize;
        let comment_len = u16_at(zip, cursor + 32)? as usize;
        let name = zip.get(cursor + 46..cursor + 46 + name_len)?;
        if String::from_utf8_lossy(name).replace('\\', "/") == wanted {
            return usize::try_from(u32_at(zip, cursor + 24)?).ok();
        }
        cursor += 46 + name_len + extra_len + comment_len;
    }
    None
}

/// Inflate one entry while charging its actual output to a per-archive budget. The declaration is
/// checked first to stop obvious bombs; the actual size is charged again to catch lying headers.
pub(crate) fn zip_entry_with_budget(
    zip: &[u8],
    wanted: &str,
    budget: &mut ZipReadBudget,
) -> Option<Vec<u8>> {
    if budget.exceeded {
        return None;
    }
    let declared = zip_entry_declared_size(zip, wanted)?;
    if declared > budget.remaining {
        budget.exceeded = true;
        return None;
    }
    let raw = zip_entry(zip, wanted)?;
    if !budget.charge(raw.len()) {
        return None;
    }
    Some(raw)
}

/// One entry from the archive, unpacked. Stored entries are read as they are; deflated entries are
/// unpacked by flate2's pure-Rust backend. A malformed or oversized entry is refused, not guessed.
pub(crate) fn zip_entry(zip: &[u8], wanted: &str) -> Option<Vec<u8>> {
    // A zip-slip entry name is refused before it is matched against the central directory: even though
    // this process only reads entries into memory, the guard pins the contract so a future disk write
    // cannot inherit an unsafe name.
    if !zip_entry_name_ok(wanted) {
        return None;
    }
    let directory = zip_central_directory(zip)?;
    let mut cursor = directory;
    let mut entries_seen = 0usize;
    while cursor + 46 <= zip.len() && u32_at(zip, cursor) == Some(0x0201_4b50) {
        entries_seen += 1;
        if entries_seen > ZIP_NAME_CAP {
            return None;
        }
        let method = u16_at(zip, cursor + 10)?;
        let compressed = u32_at(zip, cursor + 20)? as usize;
        let name_len = u16_at(zip, cursor + 28)? as usize;
        let extra_len = u16_at(zip, cursor + 30)? as usize;
        let comment_len = u16_at(zip, cursor + 32)? as usize;
        let local = u32_at(zip, cursor + 42)? as usize;
        let name = zip.get(cursor + 46..cursor + 46 + name_len)?;
        if String::from_utf8_lossy(name).replace('\\', "/") == wanted {
            // The local header carries the real data offset; its name and extra fields can differ
            // from the central directory, so the offset is taken from the header itself.
            let local_name_len = u16_at(zip, local + 26)? as usize;
            let local_extra_len = u16_at(zip, local + 28)? as usize;
            let data_at = local + 30 + local_name_len + local_extra_len;
            let data = zip.get(data_at..data_at + compressed)?;
            // The ceiling is on what an entry can hand over, not only on its stored size: a deflated
            // entry that claims to unpack past the cap is refused before this process spends memory on
            // it. A header that lies about its own size is caught by the check after the unpack below.
            let declared = u32_at(zip, cursor + 24).unwrap_or(0) as usize;
            if compressed > EXTRACT_MAX_ENTRY_BYTES || declared > EXTRACT_MAX_ENTRY_BYTES {
                return None;
            }
            return Some(match method {
                0 => data.to_vec(),
                8 => {
                    let mut out = Vec::new();
                    use std::io::Read;
                    let mut decoder = flate2::read::DeflateDecoder::new(data);
                    // AUDIT3-009: the ceiling has to bite while the bytes are being produced.
                    // `read_to_end` inflated the whole stream first, so an entry whose header lies about
                    // its own size - a few kilobytes of deflate promising gigabytes - filled this
                    // process's memory before the check below ever ran. One byte past the cap is asked
                    // for: that is what proves the entry would have gone past it, and the buffer never
                    // grows beyond the ceiling.
                    let mut capped = (&mut decoder).take((EXTRACT_MAX_ENTRY_BYTES + 1usize) as u64);
                    if capped.read_to_end(&mut out).is_err() {
                        return None;
                    }
                    if out.len() > EXTRACT_MAX_ENTRY_BYTES {
                        return None;
                    }
                    out
                }
                _ => return None,
            });
        }
        cursor += 46 + name_len + extra_len + comment_len;
    }
    None
}

/// Contents of every `<tag>` element. The tag name is matched exactly: `<w:t>` and
/// `<w:t xml:space="preserve">` count, `<w:tbl>` does not. Entities are decoded back to characters.
pub(crate) fn tag_contents(xml: &str, tag: &str) -> Vec<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(at) = rest.find(&open) {
        let after = &rest[at + open.len()..];
        if !after.starts_with('>') && !after.starts_with(' ') && !after.starts_with('/') {
            rest = after;
            continue;
        }
        // An empty element carries no content of its own: reading on from its slash would hand the next
        // element's markup to the model as text.
        if after.starts_with("/>") {
            rest = &after[2..];
            continue;
        }
        let Some(gt) = after.find('>') else { break };
        let body = &after[gt + 1..];
        let Some(end) = body.find(&close) else { break };
        out.push(decode_xml_entities(&body[..end]));
        rest = &body[end + close.len()..];
    }
    out
}

/// The five entities an Office XML part actually uses, plus a decimal numeric reference. Anything
/// else is left as written: a stray ampersand is not a bug worth guessing at.
pub(crate) fn decode_xml_entities(text: &str) -> String {
    const NAMED: &[(&str, &str)] = &[
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&apos;", "'"),
        ("&amp;", "&"),
    ];
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        if let Some((literal, ch)) = NAMED.iter().find(|(literal, _)| tail.starts_with(literal)) {
            out.push_str(ch);
            rest = &tail[literal.len()..];
            continue;
        }
        if tail.starts_with("&#") {
            // A numeric reference is only one when its semicolon is there: without it the digits run to
            // the end of the text, and cutting past that end is a panic rather than a left-behind ampersand.
            let Some(semi) = tail.find(';') else {
                out.push('&');
                rest = &tail[1..];
                continue;
            };
            let digits = &tail[2..semi];
            if let Some(ch) = digits.parse::<u32>().ok().and_then(char::from_u32) {
                out.push(ch);
                rest = &tail[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = &tail[1..];
    }
    out.push_str(rest);
    out
}

/// DOCX: every paragraph of `word/document.xml` becomes one line. Runs inside a paragraph are
/// joined, empty paragraphs are dropped, so the model gets prose rather than markup.
pub(crate) fn docx_text(xml: &str) -> String {
    let mut paragraphs: Vec<String> = Vec::new();
    for chunk in xml.split("</w:p>") {
        let paragraph = tag_contents(chunk, "w:t").join("");
        let paragraph = paragraph.trim();
        if !paragraph.is_empty() {
            paragraphs.push(paragraph.to_string());
        }
    }
    paragraphs.join("\n")
}

/// The worksheet part to read. sheet1 is the documented answer; a workbook that names its first
/// sheet differently is still read, because the entry list is cheap to look at.
pub(crate) fn pick_sheet(zip: &[u8]) -> String {
    let names = zip_names(zip);
    if names.iter().any(|n| n == "xl/worksheets/sheet1.xml") {
        return String::from("xl/worksheets/sheet1.xml");
    }
    names
        .iter()
        .filter(|n| n.starts_with("xl/worksheets/") && n.ends_with(".xml"))
        .min()
        .cloned()
        .unwrap_or_else(|| String::from("xl/worksheets/sheet1.xml"))
}

/// XLSX: `xl/sharedStrings.xml` is the string table, the worksheet holds cell references into it.
/// Cells are joined by tabs, rows by newlines, so the sheet keeps its shape without a spreadsheet.
pub(crate) fn xlsx_text(shared: Option<&str>, sheet: &str) -> String {
    let strings = shared.map(|xml| tag_contents(xml, "t")).unwrap_or_default();
    let mut rows: Vec<String> = Vec::new();
    for row in sheet.split("</row>") {
        let mut cells: Vec<String> = Vec::new();
        for cell in row.split("</c>") {
            if !cell.contains("<c") {
                continue;
            }
            let value = if cell.contains("t=\"s\"") {
                tag_contents(cell, "v")
                    .first()
                    .and_then(|index| index.trim().parse::<usize>().ok())
                    .and_then(|index| strings.get(index).cloned())
                    .unwrap_or_default()
            } else if cell.contains("t=\"inlineStr\"") || cell.contains("<is>") {
                tag_contents(cell, "t").join("")
            } else {
                tag_contents(cell, "v").first().cloned().unwrap_or_default()
            };
            let value = value.trim();
            if !value.is_empty() {
                cells.push(value.to_string());
            }
        }
        if !cells.is_empty() {
            rows.push(cells.join("\t"));
        }
    }
    rows.join("\n")
}

/// Task 4.1, PASS 43: local text extraction for DOCX and XLSX is native. The Python document
/// scripts this release used to raise - the one under Release\serve and the tool-layer one under
/// Release\data\tools - are no longer called: no subprocess, no interpreter, no 10 s budget. The
/// archive is unpacked in this process by the code below, which reads the XML parts directly. The
/// scripts are gone with the retired worker layer, and this route never calls them.
/// The success shape every reader answers with, shared so a media read and a text read carry the same
/// keys: the browser's composer reads `text`, the documented contract is `content`, and both are filled.
pub(crate) fn success_shape(path_text: &str, resolved_text: &str, format: &str, text: &str, note: &str, max_bytes: usize, bytes_read: usize) -> (Value, StatusCode) {
    let (content, truncated) = cut_to_bytes(&text, max_bytes);
    let extracted_chars = content.chars().count();
    (
        serde_json::json!({
            "status": "ok",
            "ok": true,
            "format": format,
            "kind": format,
            "path": path_text,
            "resolved": resolved_text,
            "extracted_chars": extracted_chars,
            "chars": extracted_chars,
            "truncated": truncated,
            "max_bytes": max_bytes,
            "bytes_read": bytes_read,
            "content": content,
            // The browser's composer reads `text`; the native shape is `content`. Both are filled,
            // so the UI keeps working while the new contract is the one documented in the routes.
            "text": content,
            "note": note
        }),
        StatusCode::OK,
    )
}

fn has_binary_control(bytes: &[u8]) -> bool {
    bytes.iter().take(4096).any(|byte| {
        *byte == 0 || (*byte < 32 && !matches!(*byte, 9 | 10 | 13))
    })
}

fn binary_fallback_error(ext: &str, bytes: &[u8]) -> Option<(Value, StatusCode)> {
    let binary_shape = matches!(
        ext,
        "zip" | "tar" | "gz" | "tgz" | "pdf" | "pptx" | "odp" | "odt" | "ods" | "epub" | "sqlite" | "sqlite3" | "db"
    ) || bytes.starts_with(b"PK\x03\x04")
        || bytes.starts_with(b"%PDF")
        || has_binary_control(bytes);
    if !binary_shape {
        return None;
    }
    Some((
        extract_error(format!("native reader declined for .{ext}; refusing lossy text fallback for a binary file")),
        StatusCode::from_u16(422).unwrap_or(StatusCode::BAD_REQUEST),
    ))
}

fn text_binary_error(ext: &str, bytes: &[u8]) -> Option<(Value, StatusCode)> {
    let text_format = matches!(ext, "csv" | "tsv" | "jsonl" | "html" | "htm" | "svg" | "rtf" | "ipynb" | "fb2");
    if !text_format || !has_binary_control(bytes) {
        return None;
    }
    binary_fallback_error(ext, bytes)
}

pub(crate) fn extract_document(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                extract_error(format!("body is not json: {e}")),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let max_bytes = match parsed["max_bytes"].as_u64() {
        Some(n) => (n as usize).min(EXTRACT_MAX_BYTES_CAP).max(1),
        None => EXTRACT_DEFAULT_MAX_BYTES,
    };
    let raw = parsed["path"].as_str().filter(|text| !text.trim().is_empty());
    let resolved: Option<PathBuf> = match raw {
        Some(text) => resolve_attachment_path(state, text),
        None => None,
    };
    let bytes: Vec<u8> = if let Some(b64) = parsed["base64"].as_str() {
        match base64_decode(b64) {
            Some(data) => data,
            None => return (extract_error("base64 is not valid base64"), StatusCode::BAD_REQUEST),
        }
    } else if let Some(text) = raw {
        let Some(path) = resolved.clone() else {
            return (
                extract_error(format!("no file at {text} (tried {} and its parent)", state.exe_dir.display())),
                StatusCode::NOT_FOUND,
            );
        };
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if size > EXTRACT_MAX_FILE_BYTES {
            return (
                extract_error(format!(
                    "{} is {size} bytes; extraction is capped at {EXTRACT_MAX_FILE_BYTES} bytes",
                    path.display()
                )),
                StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST),
            );
        }
        match std::fs::read(&path) {
            Ok(data) => data,
            Err(e) => return (extract_error(format!("cannot read {}: {e}", path.display())), StatusCode::NOT_FOUND),
        }
    } else {
        return (
            extract_error("path or base64 is required"),
            StatusCode::BAD_REQUEST,
        );
    };

    let name = raw.unwrap_or("");
    let ext = std::path::Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if let Some(refusal) = text_binary_error(&ext, &bytes) {
        return refusal;
    }
    let zipped = bytes.starts_with(b"PK\x03\x04");
    let mut zip_budget = ZipReadBudget::new(EXTRACT_MAX_FILE_BYTES as usize);

    let (format, text, note) = if ext == "docx" || (zipped && zip_entry_declared_size(&bytes, "word/document.xml").is_some()) {
        let Some(xml) = zip_entry_with_budget(&bytes, "word/document.xml", &mut zip_budget).and_then(|raw| String::from_utf8(raw).ok()) else {
            return (
                extract_error("word/document.xml is not in this archive; it is not a DOCX"),
                StatusCode::from_u16(422).unwrap_or(StatusCode::BAD_REQUEST),
            );
        };
        ("docx", docx_text(strip_bom(&xml)), String::from("paragraphs joined by newlines"))
    } else if ext == "xlsx" || (zipped && zip_entry_declared_size(&bytes, "xl/worksheets/sheet1.xml").is_some()) {
        let sheet_name = pick_sheet(&bytes);
        let Some(sheet) = zip_entry_with_budget(&bytes, &sheet_name, &mut zip_budget).and_then(|raw| String::from_utf8(raw).ok()) else {
            return (
                extract_error(format!("{} is not in this archive; it is not a XLSX", sheet_name)),
                StatusCode::from_u16(422).unwrap_or(StatusCode::BAD_REQUEST),
            );
        };
        let shared = zip_entry_with_budget(&bytes, "xl/sharedStrings.xml", &mut zip_budget)
            .and_then(|raw| String::from_utf8(raw).ok());
        let rows = xlsx_text(shared.as_deref().map(strip_bom), strip_bom(&sheet));
        let sheets = zip_names(&bytes)
            .iter()
            .filter(|n| n.starts_with("xl/worksheets/"))
            .count();
        (
            "xlsx",
            rows,
            format!("{sheets} sheet(s) in the workbook; {sheet_name} read"),
        )
    } else if ext == "pptx" || ext == "odp" || ext == "odt" || ext == "ods" || ext == "epub" || ext == "fb2" {
        // These shapes ship as zipped XML or one XML document: the office reader next door names the parts
        // each format keeps its words in, so a deck answers headings plus speaker notes and a sheet answers
        // its rows with the total counted. A declined binary shape is refused; only genuine text
        // fallback remains for textual formats such as FB2.
        match super::extract_office::office_reader(&bytes, &ext) {
            Some((_shape, body, note)) => (ext.as_str(), body, note),
            None => {
                if let Some(refusal) = binary_fallback_error(&ext, &bytes) {
                    return refusal;
                }
                ("text", strip_bom(&String::from_utf8_lossy(&bytes)).to_string(), format!("read as text ({ext})"))
            }
        }
    } else if ext == "zip" || ext == "tar" || ext == "gz" || ext == "tgz" {
        // An archive answers with its shape: the names it carries and their sizes, up to a ceiling, with
        // version-control data, installed dependencies, build output and minified assets skipped. Listing
        // the folder beats dumping its payload into the prompt.
        match super::extract_archive::archive_listing(&bytes, &ext) {
            Some((_shape, body, note)) => (ext.as_str(), body, note),
            None => {
                if let Some(refusal) = binary_fallback_error(&ext, &bytes) {
                    return refusal;
                }
                ("text", strip_bom(&String::from_utf8_lossy(&bytes)).to_string(), format!("read as text ({ext})"))
            }
        }
    } else if ext == "pdf" {
        // A PDF answers as its words, not its bytes: the reader next door inflates the streams that
        // carry the drawing commands and keeps only the strings inside a text block. A page with no
        // text operators at all answers as scanned_pdf, which says what reading it would need instead
        // of pushing binary into the prompt.
        match super::extract_pdf::pdf_reader(&bytes) {
            Some((shape, body_text, note)) => (match shape.as_str() { "scanned_pdf" => "scanned_pdf", _ => ext.as_str() }, body_text, note),
            None => {
                if let Some(refusal) = binary_fallback_error(&ext, &bytes) {
                    return refusal;
                }
                ("text", strip_bom(&String::from_utf8_lossy(&bytes)).to_string(), format!("read as text ({ext})"))
            }
        }
    } else if ext == "csv" || ext == "tsv" || ext == "jsonl" || ext == "html" || ext == "htm" || ext == "svg" || ext == "rtf" || ext == "ipynb" || ext == "sqlite" || ext == "sqlite3" || ext == "db" {
        // The wider readers own these shapes: a table keeps its header, its first rows and its last
        // rows with the total counted, which beats dumping ten thousand lines into the prompt.
        let parts = super::extract_more::wider_reader(&bytes, &ext);
        // A database on disk can have a journal and a shared-memory sidecar next to it; those hold
        // words that are not in the file this read opened, so their presence is named rather than
        // pretending the schema read is the whole truth.
        let journal_next_door = match ext == "sqlite" || ext == "sqlite3" || ext == "db" {
            false => false,
            true => match resolved.clone() {
                Some(found) => {
                    let journal = PathBuf::from(format!("{}-wal", found.display()));
                    let shared = PathBuf::from(format!("{}-shm", found.display()));
                    journal.exists() || shared.exists()
                },
                None => false,
            },
        };
        let wal_note: String = match journal_next_door {
            true => "; a -wal journal sits next to it and can hold newer words".to_string(),
            false => "".to_string(),
        };
        match parts {
            Some((_wider_format, wider_text, wider_note)) => (ext.as_str(), wider_text, format!("{}{}", wider_note, wal_note)),
            None => {
                if let Some(refusal) = binary_fallback_error(&ext, &bytes) {
                    return refusal;
                }
                ("text", strip_bom(&String::from_utf8_lossy(&bytes)).to_string(), format!("read as text ({ext}){wal_note}"))
            }
        }
    } else if EXTRACT_TEXT_EXT.contains(&ext.as_str()) || !bytes.iter().take(4096).any(|byte| *byte == 0) {
        (
            "text",
            strip_bom(&String::from_utf8_lossy(&bytes)).to_string(),
            if ext.is_empty() { String::from("read as text") } else { format!("read as text ({ext})") },
        )
    } else {
        return (
            extract_error(format!(
                "no native reader for this file{}; it is binary and not a DOCX or XLSX archive",
                if ext.is_empty() { String::new() } else { format!(" (.{ext})") }
            )),
            StatusCode::from_u16(422).unwrap_or(StatusCode::BAD_REQUEST),
        );
    };

    if zip_budget.exceeded() {
        return (
            extract_error("archive decompression exceeded the total byte ceiling"),
            StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_REQUEST),
        );
    }
    let resolved_text = resolved.map(|p| p.display().to_string()).unwrap_or_default();
    success_shape(raw.unwrap_or(""), &resolved_text, format, &text, &note, max_bytes, bytes.len())
}

#[cfg(test)]
mod tests {
    use super::{zip_entry, zip_entry_declared_size, zip_entry_name_ok, zip_entry_with_budget, ZipReadBudget};

    /// A one-entry stored ZIP this release's reader can walk: a local header, one central-directory
    /// record and the end-of-directory record. The payload is stored (method 0), so the reader returns
    /// it unchanged and the test does not depend on deflate.
    fn one_entry_zip(name: &str, payload: &[u8]) -> Vec<u8> {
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
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&0u32.to_le_bytes());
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

    #[test]
    fn the_zip_slip_guard_rejects_names_that_escape_the_target() {
        // Legitimate OOXML parts are relative names and pass through untouched.
        assert!(zip_entry_name_ok("word/document.xml"), "a relative OOXML part is safe");
        assert!(zip_entry_name_ok("xl/worksheets/sheet1.xml"), "a relative OOXML part is safe");
        assert!(zip_entry_name_ok("xl/sharedStrings.xml"), "a relative OOXML part is safe");
        assert!(zip_entry_name_ok("mimetype"), "a bare entry name is safe");
        assert!(zip_entry_name_ok("content.xml"), "a bare entry name is safe");
        assert!(zip_entry_name_ok("src/app.rs"), "a relative path is safe");
        assert!(zip_entry_name_ok("a.txt"), "a bare file name is safe");
        // A leading slash is an absolute path.
        assert!(!zip_entry_name_ok("/etc/passwd"), "a leading forward slash is absolute");
        assert!(!zip_entry_name_ok("\\etc\\passwd"), "a leading backslash is absolute");
        // A drive prefix is an absolute Windows path.
        assert!(!zip_entry_name_ok("C:/etc/passwd"), "a drive prefix with a slash is absolute");
        assert!(!zip_entry_name_ok("C:\\etc\\passwd"), "a drive prefix with backslashes is absolute");
        assert!(!zip_entry_name_ok("D:/x"), "a drive prefix is absolute");
        // Any `..` segment walks up out of the target directory.
        assert!(!zip_entry_name_ok("../etc/passwd"), "a leading .. segment escapes");
        assert!(!zip_entry_name_ok("a/../../b"), "a nested .. segment escapes");
        assert!(!zip_entry_name_ok(".."), "a lone .. segment escapes");
    }

    #[test]
    fn zip_entry_refuses_a_zip_slip_name_but_reads_a_safe_one() {
        let zip = one_entry_zip("word/document.xml", b"<w:t>hello</w:t>");
        // The safe, relative name reads the entry as usual.
        assert_eq!(
            zip_entry(&zip, "word/document.xml").unwrap_or_default(),
            b"<w:t>hello</w:t>",
            "a relative entry name is read into memory"
        );
        // A zip-slip name is refused before it touches the central directory.
        assert!(zip_entry(&zip, "../word/document.xml").is_none(), "a .. segment is refused");
        assert!(zip_entry(&zip, "/word/document.xml").is_none(), "a leading slash is refused");
        assert!(zip_entry(&zip, "C:/word/document.xml").is_none(), "a drive prefix is refused");
    }

    #[test]
    fn zip_budget_rejects_declared_overflow_and_charges_actual_bytes() {
        let zip = one_entry_zip("word/document.xml", b"hello");
        assert_eq!(zip_entry_declared_size(&zip, "word/document.xml"), Some(5));
        let mut exact = ZipReadBudget::new(5);
        assert!(zip_entry_with_budget(&zip, "word/document.xml", &mut exact).is_some());
        assert!(!exact.exceeded());
        let mut tiny = ZipReadBudget::new(4);
        assert!(zip_entry_with_budget(&zip, "word/document.xml", &mut tiny).is_none());
        assert!(tiny.exceeded());
    }
}
