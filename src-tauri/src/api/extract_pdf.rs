//! A PDF read as its words, not its bytes. The file is a script of drawing commands: the text a page
//! shows sits inside parentheses between BT (begin text) and ET (end text), and the streams that carry
//! those commands are usually compressed under the name FlateDecode. This walk stays on bytes until a
//! stream is whole, so a compressed chunk never passes through a lossy conversion; it is inflated with
//! the same flate2 code every other reader here reaches for, and only the strings inside a text block
//! are kept - a metadata title outside one cannot leak into the page's words. A file whose streams hold
//! no text operators is almost certainly a scan: it answers with its own compact status instead of a
//! wall of binary, because reading the pixels would need an image model and this route never raises one.

const PDF_LINE_CAP: usize = 300usize;
const PDF_LINES_CAP: usize = 400usize;
const PDF_TOTAL_CAP: usize = 24_000usize;
// The decompressed size of a single FlateDecode stream, in bytes. The text caps above bound what is
// shown, but the raw stream is inflated before any of that happens, so this is the ceiling on how much
// one stream may expand into before it is rejected as a bomb.
const PDF_STREAM_CAP: usize = 1_048_576usize;
const PDF_TOTAL_STREAM_CAP: usize = 8 * 1024 * 1024usize;

/// Find a byte needle from an offset on. Byte-level because a compressed stream is not text yet, and
/// decoding the whole file first would have mangled it already.
fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from >= haystack.len() { return None; }
    if needle.len() > haystack.len() { return None; }
    let last_start = haystack.len() - needle.len();
    let mut at = from;
    loop {
        if at > last_start { return None; }
        let mut same = true;
        for step in 0..needle.len() {
            if haystack[at + step] != needle[step] { same = false; break; }
        }
        if same { return Some(at); }
        at += 1;
    }
}

fn find_text(text: &str, needle: &str, from: usize) -> Option<usize> {
    if from >= text.len() { return None; }
    match text[from..].find(needle) {
        Some(at) => Some(from + at),
        None => None,
    }
}

fn count_occurrences(haystack: &[u8], needle: &[u8]) -> usize {
    let mut seen = 0usize;
    let mut cursor = 0usize;
    loop {
        if let Some(at) = find_bytes(haystack, needle, cursor) {
            seen += 1;
            cursor = at + needle.len();
        } else {
            break;
        }
    }
    seen
}

/// The parenthesized strings inside one block of drawing commands. Depth is tracked so a nested pair
/// stays with its owner; an escaped parenthesis is rare in real writers and shifts one string only.
fn strings_in_text(text: &str) -> Vec<String> {
    let mut found: Vec<String> = vec![];
    let mut current: String = String::from("");
    let mut depth = 0usize;
    for character in text.chars() {
        if character == '(' {
            if depth == 0 { current = String::from(""); }
            depth += 1;
            continue;
        }
        if character == ')' {
            if depth > 0 {
                depth -= 1;
                if depth == 0 { found.push(current.to_string()); current = String::from(""); }
            }
            continue;
        }
        if depth > 0 { current.push(character); }
    }
    found
}

/// One line of a rendered page, cut to a width that keeps a long banner from filling the prompt.
fn cut_line(text: &str) -> String {
    let characters = text.chars().count();
    if characters <= PDF_LINE_CAP { return text.to_string(); }
    let head: String = text.chars().take(PDF_LINE_CAP).collect();
    format!("{}...", head)
}

/// Inflate a deflate stream, the same shape every other reader here reaches for. The inflated size is
/// capped while the bytes are being produced, so a bomb-shaped stream cannot grow past the ceiling before
/// the check runs; a stream that would exceed it is rejected and the caller falls back to an empty page.
fn inflate(data: &[u8]) -> Option<String> {
    use std::io::Read;
    let mut out: Vec<u8> = vec![];
    let mut decoder = flate2::read::DeflateDecoder::new(data);
    // The ceiling has to bite while the bytes are being produced: one byte past the cap is asked for,
    // which proves the stream would have gone past it, and the buffer never grows beyond the ceiling.
    let mut capped = (&mut decoder).take((PDF_STREAM_CAP + 1usize) as u64);
    if capped.read_to_end(&mut out).is_err() {
        return None;
    }
    if out.len() > PDF_STREAM_CAP {
        return None;
    }
    Some(String::from_utf8_lossy(&out).to_string())
}

/// Keep the shape of a long page: its first lines and its last ones, with the cut named.
fn cap_lines(lines: &[String]) -> Vec<String> {
    if lines.len() <= PDF_LINES_CAP { return lines.to_vec(); }
    let mut kept: Vec<String> = vec![];
    for at in 0..10usize { kept.push(lines[at].clone()); }
    kept.push("... middle lines cut ...".to_string());
    let tail_from = lines.len() - 5usize;
    for at in tail_from..lines.len() { kept.push(lines[at].clone()); }
    kept
}

/// A stream body is wrapped in an EOL by most writers; the inflate needs the bytes themselves, so
/// one wrapping LF, CR or CRLF at each edge is removed before it is decoded. Only the line ending is
/// cut: a payload byte that happens to be small must survive, which an all-whitespace trim would have
/// destroyed.
fn unwrap_stream(data: &[u8]) -> &[u8] {
    let mut head = 0usize;
    if data.starts_with(b"\r\n") {
        head = 2;
    } else if data.starts_with(b"\n") || data.starts_with(b"\r") {
        head = 1;
    }
    let mut tail = data.len();
    if tail >= head + 2 && data[tail - 2..tail] == *b"\r\n" {
        tail -= 2;
    } else if tail > head && (data[tail - 1] == 10u8 || data[tail - 1] == 13u8) {
        tail -= 1;
    }
    &data[head..tail]
}

/// Decode a hex string of UTF-16BE code units (the form a ToUnicode CMap uses for its target side) into
/// a Rust string. Odd-length input is padded with a zero so a trailing high byte is not dropped, and an
/// invalid pair becomes one replacement character instead of aborting the whole mapping.
fn decode_utf16be_hex(hex: &str) -> String {
    let clean: String = hex.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    let bytes: Vec<u8> = clean
        .as_bytes()
        .chunks(2)
        .filter_map(|pair| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok())
        .collect();
    let mut out = String::new();
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        let hi = bytes[i] as u32;
        let lo = bytes[i + 1] as u32;
        let code = (hi << 8) | lo;
        out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
        i += 2;
    }
    if i < bytes.len() {
        out.push(char::from_u32(bytes[i] as u32).unwrap_or('\u{fffd}'));
    }
    out
}

/// The CID-to-Unicode mappings in a ToUnicode CMap block. Both `beginbfchar` and `beginbfcid` forms are
/// read; each line pairs the source CID with the UTF-16BE string it maps to. A CMap is how a PDF says
/// which characters its hex text strings actually are, so without it a page written in Cyrillic or
/// CJK is nothing but unreadable hex.
fn parse_tounicode_cmap(decoded: &str) -> std::collections::HashMap<u16, String> {
    let mut map: std::collections::HashMap<u16, String> = std::collections::HashMap::new();
    for block in ["beginbfchar", "beginbfcid"] {
        let end_marker = format!("end{}", &block[5..]);
        let mut cursor = 0usize;
        while let Some(begin) = find_text(decoded, block, cursor) {
            let region_end = find_text(decoded, &end_marker, begin).unwrap_or(decoded.len());
            let region = &decoded[begin..region_end];
            for line in region.lines() {
                let line = line.trim();
                if line.is_empty() { continue; }
                let hexes: Vec<&str> = line
                    .split_whitespace()
                    .filter(|s| s.starts_with('<') && s.ends_with('>'))
                    .collect();
                if hexes.len() < 2 { continue; }
                let cid_hex = hexes[0].trim_start_matches('<').trim_end_matches('>');
                let uni_hex = hexes[1].trim_start_matches('<').trim_end_matches('>');
                let cid = match u16::from_str_radix(cid_hex, 16) {
                    Ok(value) => value,
                    Err(_) => continue,
                };
                map.insert(cid, decode_utf16be_hex(uni_hex));
            }
            cursor = region_end;
        }
    }
    map
}

/// The text inside one hex string of a text block. A PDF that uses a CID encoding writes its text as
/// `<0041 0050>`: space-separated CIDs that must be looked up in the ToUnicode CMap. Without a mapping
/// for a CID the character is left as a replacement mark so the page reads as "unreadable here" rather
/// than silently dropping the whole line.
fn hex_string_to_text(hex: &str, cmap: &std::collections::HashMap<u16, String>) -> String {
    let mut out = String::new();
    // CIDs in a hex string are whitespace-separated tokens (each a 16-bit value); the boundaries must
    // be kept, so the string is split on whitespace before any lookups.
    for token in hex.split_whitespace() {
        let clean: String = token.chars().filter(|c| c.is_ascii_hexdigit()).collect();
        let value = match u16::from_str_radix(&clean, 16) {
            Ok(value) => value,
            Err(_) => continue,
        };
        match cmap.get(&value) {
            Some(unicode) => out.push_str(unicode),
            None => out.push('\u{fffd}'),
        }
    }
    out
}

/// The lines of text inside BT and ET blocks of one decoded chunk. Both parenthesized strings and CID
/// hex strings are read; the hex strings are decoded through the ToUnicode CMap so a page written in
/// another script comes back as words, not as a scanned page.
fn text_blocks(chunk: &str, cmap: &std::collections::HashMap<u16, String>) -> Vec<String> {
    let mut lines: Vec<String> = vec![];
    let mut cursor = 0usize;
    loop {
        if let Some(begin) = find_text(chunk, "BT", cursor) {
            cursor = begin + 2;
        } else {
            break;
        }
        let stop = match find_text(chunk, "ET", cursor) {
            Some(found) => found,
            None => chunk.len(),
        };
        let region = &chunk[cursor..stop];
        for piece in strings_in_text(region) {
            if piece.is_empty() { continue; }
            lines.push(cut_line(&piece));
        }
        for piece in hex_strings_in_text(region) {
            let decoded = hex_string_to_text(&piece, cmap);
            if decoded.is_empty() { continue; }
            lines.push(cut_line(&decoded));
        }
        cursor = stop + 2;
    }
    lines
}

/// The hex strings inside one block of drawing commands. Like the parenthesized strings, depth is
/// tracked so a nested pair stays with its owner.
fn hex_strings_in_text(text: &str) -> Vec<String> {
    let mut found: Vec<String> = vec![];
    let mut current: String = String::from("");
    let mut depth = 0usize;
    for character in text.chars() {
        if character == '<' {
            if depth == 0 { current = String::from(""); }
            depth += 1;
            continue;
        }
        if character == '>' {
            if depth > 0 {
                depth -= 1;
                if depth == 0 { found.push(current.to_string()); current = String::from(""); }
            }
            continue;
        }
        if depth > 0 { current.push(character); }
    }
    found
}

/// Decode every stream in the file into its text form, in document order. A FlateDecode stream is
/// inflated (and rejected if it would exceed the ceiling); any other stream is read as lossy UTF-8. The
/// dictionary that opens a stream names its filter just before the word `stream`.
fn decode_streams(bytes: &[u8]) -> (Vec<String>, bool) {
    let mut decoded: Vec<String> = vec![];
    let mut total = 0usize;
    let mut exceeded = false;
    let mut cursor = 0usize;
    while let Some(found) = find_bytes(bytes, b"stream", cursor) {
        if found >= 3 && &bytes[found - 3..found] == b"end" {
            cursor = found + 6;
            continue;
        }
        cursor = found + 6;
        let stop = match find_bytes(bytes, b"endstream", cursor) {
            Some(found) => found,
            None => bytes.len(),
        };
        let segment = &bytes[cursor..stop];
        let dict_from = if cursor >= 160usize { cursor - 160usize } else { 0usize };
        let dict_text = String::from_utf8_lossy(&bytes[dict_from..cursor]).to_string();
        let body: String = match dict_text.contains("FlateDecode") {
            true => match inflate(unwrap_stream(segment)) {
                Some(words) => words,
                None => match inflate(segment) { Some(other) => other, None => "".to_string() },
            },
            false => String::from_utf8_lossy(segment).to_string(),
        };
        if total.saturating_add(body.len()) > PDF_TOTAL_STREAM_CAP {
            exceeded = true;
            break;
        }
        total += body.len();
        decoded.push(body);
        cursor = stop;
    }
    (decoded, exceeded)
}

/// The words a PDF shows, or nothing when the file is not a PDF at all. A scan answers with its own
/// format so the composer can say why there is no text to read.
pub(crate) fn pdf_reader(bytes: &[u8]) -> Option<(String, String, String)> {
    if !bytes.starts_with(b"%PDF") { return None; }
    let pages = count_occurrences(bytes, b"/Type/Page");
    let (streams, stream_budget_exceeded) = decode_streams(bytes);
    // Collect every ToUnicode CMap before reading text, so a page written in another script is decoded
    // through its own mapping no matter which stream carries the CMap.
    let mut cmap: std::collections::HashMap<u16, String> = std::collections::HashMap::new();
    for decoded in &streams {
        for (cid, unicode) in parse_tounicode_cmap(decoded) {
            cmap.insert(cid, unicode);
        }
    }
    let mut lines: Vec<String> = vec![];
    for decoded in &streams {
        for line in text_blocks(decoded, &cmap) { lines.push(line); }
    }

    if lines.is_empty() {
        let note = if stream_budget_exceeded {
            String::from("the archive stream budget was exceeded before any text operators were read")
        } else {
            String::from("no text operators in this file; it looks like a scanned page, and reading its pixels would need an image model this route never raises")
        };
        return Some(("scanned_pdf".to_string(), "".to_string(), note));
    }
    let kept = cap_lines(&lines[..]);
    let joined = kept.join("\n");
    let body: String = match joined.chars().count() > PDF_TOTAL_CAP {
        true => {
            let head: String = joined.chars().take(PDF_TOTAL_CAP).collect();
            format!("{}...", head)
        },
        false => joined,
    };
    let note = if stream_budget_exceeded {
        format!("{} page(s) declared, {} line(s) of text read; the archive stream budget was exceeded and later streams were not read", pages, kept.len())
    } else {
        format!("{} page(s) declared, {} line(s) of text read; streams inflated under the name FlateDecode", pages, kept.len())
    };
    Some(("pdf".to_string(), body, note))
}

#[cfg(test)]
mod guards {
    use super::*;

    fn pdf_document(dict: &str, payload: &[u8]) -> Vec<u8> {
        let mut out: Vec<u8> = vec![];
        out.extend_from_slice(b"%PDF-1.4\n1 0 obj\n");
        out.extend_from_slice(dict.to_string().as_bytes());
        out.extend_from_slice(b"\nstream\n");
        out.extend_from_slice(payload);
        out.extend_from_slice(b"\nendstream\nendobj\n%%EOF");
        out
    }

    fn read_pdf(bytes: &[u8]) -> (String, String, String) {
        let answer = pdf_reader(&bytes[..]);
        if let Some((kind, body, note)) = answer { return (kind, body, note); }
        panic!("a file this build can write as a pdf must answer");
    }

    #[test]
    fn a_file_that_is_not_a_pdf_answers_nothing() {
        let bytes = b"just words";
        assert_eq!(pdf_reader(&bytes[..]), None, "a shape this reader does not own is passed along");
    }

    #[test]
    fn a_plain_text_page_shows_its_words() {
        let page = pdf_document("<< /Length 34 >>", b"BT\n(Hello from the page) Tj\nET");
        let (kind, body, note) = read_pdf(&page[..]);
        assert_eq!(kind, "pdf", "a page with words answers as text");
        assert!(body.contains("Hello from the page"), "the words inside the text block are read");
        assert!(note.contains("1 line(s) of text read"), "and the count is honest");
    }

    #[test]
    fn a_flate_compressed_page_is_inflated_before_it_is_read() {
        use std::io::Write;
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(b"BT\n(Compressed words) Tj\nET").expect("deflate the text block");
        let payload = encoder.finish().expect("the deflate stream must close");
        let page = pdf_document("<< /Filter/FlateDecode >>", &payload);
        let (_kind, body, _note) = read_pdf(&page[..]);
        assert!(body.contains("Compressed words"), "the inflate happens before the strings are read");
    }

    #[test]
    fn an_image_only_page_says_it_was_scanned() {
        let page = pdf_document("<< /Type /Image /Filter/FlateDecode >>", b"\x00\x01\x02pixels");
        let (kind, body, note) = read_pdf(&page[..]);
        assert_eq!(kind, "scanned_pdf", "the file answers as a scan, not as empty text");
        assert_eq!(body, "", "no words are invented for a page that has none");
        assert!(note.contains("scanned page"), "and the reason names what would be needed to read it");
    }

    #[test]
    fn a_metadata_title_outside_a_text_block_stays_out() {
        let payload = b"/Title (Secret label)\nBT\n(Visible words) Tj\nET";
        let page = pdf_document("<< /Length 40 >>", payload);
        let (_kind, body, _note) = read_pdf(&page[..]);
        assert!(body.contains("Visible words"), "the text block is read");
        assert_eq!(body.contains("Secret label"), false, "metadata outside a text block does not join the page");
    }

    #[test]
    fn a_page_that_repeats_one_line_forever_is_cut_not_dumped() {
        let mut payload: Vec<u8> = vec![];
        for at in 0..900usize {
            payload.extend_from_slice(format!("BT\n(line {at}) Tj\nET\n").to_string().as_bytes());
        }
        let page = pdf_document("<< /Length 9999 >>", &payload);
        let (_kind, body, _note) = read_pdf(&page[..]);
        assert!(body.contains("middle lines cut"), "the middle is named as cut, not silently dropped");
        let mut shown = 0usize;
        for character in body.chars() { if character == '\n' { shown += 1; } }
        assert!(shown <= PDF_LINES_CAP + 2usize, "the line ceiling holds against a page that repeats forever");
    }

    #[test]
    fn a_stream_that_inflates_past_the_cap_is_rejected() {
        use std::io::Write;
        // A stream that inflates just past PDF_STREAM_CAP: compress it so the payload is tiny but the
        // inflated size exceeds the ceiling, then confirm the reader rejects it instead of allocating.
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        let big = vec![0u8; PDF_STREAM_CAP + 1024usize];
        encoder.write_all(&big).expect("deflate the oversized stream");
        let payload = encoder.finish().expect("the deflate stream must close");
        assert!(inflate(&payload).is_none(), "a stream past the ceiling is rejected, not truncated");
    }

    #[test]
    fn a_stream_at_or_under_the_cap_is_inflated() {
        use std::io::Write;
        // A stream that inflates to exactly the ceiling is kept whole; the cap is a ceiling, not a floor.
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        let body = vec![0u8; PDF_STREAM_CAP];
        encoder.write_all(&body).expect("deflate the stream");
        let payload = encoder.finish().expect("the deflate stream must close");
        assert_eq!(inflate(&payload).map(|s| s.len()), Some(PDF_STREAM_CAP), "a stream at the ceiling is accepted");
    }

    fn pdf_two_streams(dict_a: &str, payload_a: &[u8], dict_b: &str, payload_b: &[u8]) -> Vec<u8> {
        let mut out: Vec<u8> = vec![];
        out.extend_from_slice(b"%PDF-1.4\n1 0 obj\n");
        out.extend_from_slice(dict_a.as_bytes());
        out.extend_from_slice(b"\nstream\n");
        out.extend_from_slice(payload_a);
        out.extend_from_slice(b"\nendstream\nendobj\n2 0 obj\n");
        out.extend_from_slice(dict_b.as_bytes());
        out.extend_from_slice(b"\nstream\n");
        out.extend_from_slice(payload_b);
        out.extend_from_slice(b"\nendstream\nendobj\n%%EOF");
        out
    }

    #[test]
    fn a_cyrillic_page_is_decoded_through_its_tounicode_cmap() {
        // The CMap maps three CIDs to Cyrillic letters (P, r, v); the page writes them as hex CIDs.
        let cmap = b"beginbfchar\n<0041> <041F>\n<0042> <0440>\n<0043> <0438>\nendbfchar\n";
        let content = b"BT\n<0041 0042 0043> Tj\nET";
        let page = pdf_two_streams("<< /Type /ToUnicode >>", cmap, "<< /Type /Page >>", content);
        let (kind, body, _note) = read_pdf(&page[..]);
        assert_eq!(kind, "pdf", "a page with CID text answers as text, not a scan");
        assert!(body.contains("\u{041F}\u{0440}\u{0438}"), "the CIDs are decoded through the ToUnicode CMap");
    }

    #[test]
    fn a_cmap_without_a_mapping_leaves_a_replacement_mark_not_silence() {
        // The CMap only knows CID 0041; the page also writes CID 0099, which has no mapping.
        let cmap = b"beginbfchar\n<0041> <041F>\nendbfchar\n";
        let content = b"BT\n<0041 0099> Tj\nET";
        let page = pdf_two_streams("<< /Type /ToUnicode >>", cmap, "<< /Type /Page >>", content);
        let (_kind, body, _note) = read_pdf(&page[..]);
        assert!(body.contains("\u{041F}"), "the mapped CID is decoded");
        assert!(body.contains('\u{fffd}'), "the unmapped CID becomes a replacement mark, not dropped text");
    }

    #[test]
    fn an_empty_stream_is_ignored_without_panic() {
        let page = pdf_two_streams("<< /Length 0 >>", b"", "<< /Type /Page >>", b"BT\n(Only words) Tj\nET");
        let (kind, body, _note) = read_pdf(&page[..]);
        assert_eq!(kind, "pdf", "an empty stream does not break the page");
        assert!(body.contains("Only words"), "the other stream's text is still read");
    }

    #[test]
    fn a_stream_without_an_endstream_is_not_a_loop() {
        // A stream with no endstream marker: the reader must stop at the file end, not spin.
        let mut out: Vec<u8> = vec![];
        out.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Length 10 >>\nstream\n");
        out.extend_from_slice(b"BT\n(No close) Tj\nET");
        out.extend_from_slice(b"\nendobj\n%%EOF");
        let (kind, body, _note) = read_pdf(&out[..]);
        assert_eq!(kind, "pdf", "an unterminated stream is still read");
        assert!(body.contains("No close"), "the text before the missing endstream is kept");
    }

    #[test]
    fn a_malformed_cmap_line_is_skipped_not_fatal() {
        // A CMap with a garbage line and a real mapping: the good mapping survives, the bad line is skipped.
        let cmap = b"beginbfchar\n<ZZ> <041F>\n<0041> <041F>\nendbfchar\n";
        let content = b"BT\n<0041> Tj\nET";
        let page = pdf_two_streams("<< /Type /ToUnicode >>", cmap, "<< /Type /Page >>", content);
        let (_kind, body, _note) = read_pdf(&page[..]);
        assert!(body.contains("\u{041F}"), "the valid mapping is still applied");
    }

    #[test]
    fn pdf_total_stream_budget_stops_later_streams() {
        let first = vec![b'x'; PDF_TOTAL_STREAM_CAP / 2];
        let second = vec![b'y'; PDF_TOTAL_STREAM_CAP];
        let page = pdf_two_streams("<< /Type /Page >>", &first, "<< /Type /Page >>", &second);
        let (streams, exceeded) = decode_streams(&page);
        assert!(exceeded, "the cumulative stream ceiling must bite");
        assert_eq!(streams.len(), 1, "the stream past the budget is not decoded");
    }

    #[test]
    fn endstream_is_not_mistaken_for_a_new_stream() {
        let page = pdf_two_streams(
            "<< /Type /Page >>",
            b"BT\n(First) Tj\nET",
            "<< /Type /Page >>",
            b"BT\n(Second) Tj\nET",
        );
        let (streams, exceeded) = decode_streams(&page);
        assert!(!exceeded, "two small streams stay within the budget");
        assert_eq!(streams.len(), 2, "endstream must not start a phantom stream");
        let (_kind, body, _note) = read_pdf(&page);
        assert_eq!(body.matches("First").count(), 1, "the first page text is not duplicated");
        assert_eq!(body.matches("Second").count(), 1, "the second page text is not duplicated");
    }

    #[test]
    fn crlf_wrapped_flate_stream_is_inflated() {
        use std::io::Write;
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(b"BT\n(CRLF words) Tj\nET").expect("deflate the text block");
        let payload = encoder.finish().expect("the deflate stream must close");
        let mut page = Vec::new();
        page.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Filter/FlateDecode >>\r\nstream\r\n");
        page.extend_from_slice(&payload);
        page.extend_from_slice(b"\r\nendstream\nendobj\n%%EOF");
        let (_kind, body, _note) = read_pdf(&page);
        assert!(body.contains("CRLF words"), "CRLF wrapping must not hide compressed page text");
    }
}
