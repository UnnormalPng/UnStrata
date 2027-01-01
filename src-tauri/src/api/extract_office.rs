//! Office and ebook shapes that ship as zipped XML: a deck answers one heading per slide plus its speaker
//! notes, an OpenDocument sheet answers its rows with the total counted, an epub answers chapter prose. The
//! inflate step already lives in the zip reader next door (./extract.rs), so this file only names the parts
//! each format keeps its words in and turns them into dense Markdown for the prompt. Nothing here raises a
//! subprocess or an interpreter: an office file is read in this process, which is what lets the answer stay
//! small enough to sit beside a model instead of pushing a whole document through the context window.

use super::extract::{decode_xml_entities, zip_entry_with_budget, zip_names, ZipReadBudget};

const SLIDE_CAP: usize = 40;
const CHAPTER_CAP: usize = 12;
const ROW_CAP: usize = 40;
const PARAGRAPH_CAP: usize = 60;
const PART_CHAR_CAP: usize = 6000;
const LINE_CHAR_CAP: usize = 300;

// Byte offsets are used everywhere below because these documents can carry any character and a slice that
// lands in the middle of a glyph would panic instead of answering. Every cut steps one byte at a time until
// the boundary is legal, so a truncated read still ends on a whole character.
fn find_from(text: &str, needle: &str, from: usize) -> Option<usize> {
    let mut start = from;
    while start < text.len() && !text.is_char_boundary(start) {
        start = start + 1;
    }
    if start >= text.len() { return None; }
    match text[start..].find(needle) {
        Some(offset) => Some(from + offset),
        None => None,
    }
}

// The tag walk is local on purpose: the helper in ./extract.rs was written for DOCX paragraphs, and these
// formats hide their words inside namespaced tags whose names carry colons. Keeping this walk here means a
// change to that file cannot silently change what a slide deck answers.
fn texts_inside(xml: &str, tag: &str) -> Vec<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut found: Vec<String> = vec![];
    let mut cursor = 0usize;
    loop {
        let Some(tag_at) = find_from(xml, open.as_str(), cursor) else { break; };
        let after_name = tag_at + open.len();
        // A tag name must end at whitespace, a slash or the bracket: "<p" also opens "<paragraph", which is
        // a different element and must not be read as this one.
        if after_name < xml.len() {
            let next = xml.as_bytes()[after_name];
            if next != 32u8 && next != 62u8 && next != 47u8 {
                cursor = tag_at + open.len();
                continue;
            }
        }
        let Some(bracket) = find_from(xml, ">", after_name) else { break; };
        if xml.as_bytes()[bracket - 1] == 47u8 {
            // A self-closing element holds no words of its own.
            cursor = bracket + 1;
            continue;
        }
        let body_start = bracket + 1;
        let Some(end) = find_from(xml, close.as_str(), body_start) else { break; };
        found.push(decode_xml_entities(&xml[body_start..end]));
        cursor = end + close.len();
    }
    found
}

fn strip_tags(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut parts: Vec<String> = vec![];
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at] == 60u8 {
            let Some(close) = find_from(text, ">", at) else { break; };
            at = close + 1;
        } else {
            let mut next = at;
            while next < bytes.len() && bytes[next] != 60u8 {
                next = next + 1;
            }
            parts.push(text[at..next].to_string());
            at = next;
        }
    }
    parts.join("").trim().to_string()
}

fn cut_line(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes { return text.to_string(); }
    let mut end = max_bytes;
    while end > 0usize && !text.is_char_boundary(end) {
        end = end - 1;
    }
    text[..end].to_string()
}

fn cap_lines(lines: &[String], cap_chars: usize) -> Vec<String> {
    let mut kept: Vec<String> = vec![];
    let mut used = 0usize;
    for line in lines {
        if used + line.len() > cap_chars { break; }
        used = used + line.len();
        kept.push(line.to_string());
    }
    kept
}

// Digits are read out of a part name so slide twelve sorts after slide two instead of before it: the archive
// stores whatever order the writer chose, and a deck read out of order reads as the wrong story.
fn digit_run(name: &str, head: &str) -> usize {
    if !name.starts_with(head) || !name.ends_with(".xml") { return 0; }
    let middle = text_between(name, head.len(), name.len() - ".xml".len());
    let mut value = 0usize;
    for ch in middle.chars() {
        if ch < '0' || ch > '9' { return 0; }
        value = value * 10usize + (ch as u32 - 48u32) as usize;
    }
    value
}

fn text_between(name: &str, from: usize, to: usize) -> String {
    if from >= to || to > name.len() { return "".to_string(); }
    let mut start = from;
    while start < name.len() && !name.is_char_boundary(start) { start = start + 1; }
    let mut end = to;
    while end > start && !name.is_char_boundary(end) { end = end - 1; }
    name[start..end].to_string()
}

fn part_names_sorted(names: &[String], head: &str) -> Vec<String> {
    let mut pairs: Vec<(usize, String)> = vec![];
    for name in names {
        let key = digit_run(name, head);
        if key > 0usize { pairs.push((key, name.to_string())); }
    }
    pairs.sort();
    let mut out: Vec<String> = vec![];
    for at in 0..pairs.len() {
        out.push(pairs[at].1.to_string());
    }
    out
}

pub(crate) fn office_reader(bytes: &[u8], ext: &str) -> Option<(String, String, String)> {
    office_reader_with_budget(bytes, ext, super::extract::EXTRACT_MAX_FILE_BYTES as usize)
}

pub(crate) fn office_reader_with_budget(
    bytes: &[u8],
    ext: &str,
    max_total_bytes: usize,
) -> Option<(String, String, String)> {
    let mut budget = ZipReadBudget::new(max_total_bytes);
    let found = match ext {
        "pptx" => pptx_shape(bytes, &mut budget),
        "odp" => odp_shape(bytes, &mut budget),
        "odt" => odt_shape(bytes, &mut budget),
        "ods" => ods_shape(bytes, &mut budget),
        "epub" => epub_shape(bytes, &mut budget),
        "fb2" => fb2_shape(bytes),
        _ => None,
    };
    if budget.exceeded() {
        return Some((
            ext.to_string(),
            String::new(),
            String::from("archive decompression budget exceeded"),
        ));
    }
    match found {
        Some((kind, body, note)) => Some((kind.to_string(), body, note)),
        None => None,
    }
}

fn pptx_shape<'a>(zip: &'a [u8], budget: &mut ZipReadBudget) -> Option<(&'a str, String, String)> {
    let names = zip_names(zip);
    let slides = part_names_sorted(&names, "ppt/slides/slide");
    if slides.len() == 0usize { return None; }
    let mut lines: Vec<String> = vec![];
    let mut notes_seen = 0usize;
    for at in 0..slides.len() {
        if at >= SLIDE_CAP { continue; }
        let Some(raw) = zip_entry_with_budget(zip, &slides[at], budget) else { continue; };
        let xml = String::from_utf8_lossy(&raw[..]).to_string();
        let body = texts_inside(&xml, "a:t").join(" ").trim().to_string();
        lines.push(format!("## Slide {}", at + 1));
        if body.len() > 0usize { lines.push(cut_line(&body, LINE_CHAR_CAP)); }
        let note_name = format!("ppt/notesSlides/notesSlide{}.xml", at + 1);
        if let Some(raw_note) = zip_entry_with_budget(zip, &note_name, budget) {
            let notes_xml = String::from_utf8_lossy(&raw_note[..]).to_string();
            let notes = texts_inside(&notes_xml, "a:t").join(" ").trim().to_string();
            if notes.len() > 0usize {
                lines.push(format!("notes: {}", cut_line(&notes, LINE_CHAR_CAP)));
                notes_seen = notes_seen + 1;
            }
        }
    }
    let kept = cap_lines(&lines, PART_CHAR_CAP);
    Some(("pptx", kept.join("\n").to_string(), format!("{} slide(s), {} carrying speaker notes", slides.len(), notes_seen)))
}

// OpenDocument keeps one content.xml for every shape of document it ships, so the mimetype entry decides
// which questions are worth asking rather than trusting a file name that could say anything.
fn odf_kind<'a>(zip: &'a [u8], budget: &mut ZipReadBudget) -> &'a str {
    let Some(raw) = zip_entry_with_budget(zip, "mimetype", budget) else { return ""; };
    let text = String::from_utf8_lossy(&raw[..]).to_string();
    if text.contains("presentation") { return "odp"; }
    if text.contains("spreadsheet") { return "ods"; }
    if text.contains("text") { return "odt"; }
    ""
}

fn odp_shape<'a>(zip: &'a [u8], budget: &mut ZipReadBudget) -> Option<(&'a str, String, String)> {
    let Some(raw) = zip_entry_with_budget(zip, "content.xml", budget) else { return None; };
    let kind = odf_kind(zip, budget);
    if kind.len() > 0usize && kind != "odp" { return None; }
    let xml = String::from_utf8_lossy(&raw[..]).to_string();
    let breaks = slide_breaks(&xml);
    if breaks.len() == 0usize { return None; }
    let mut lines: Vec<String> = vec![];
    for at in 0..breaks.len() {
        if at >= SLIDE_CAP { continue; }
        let from = breaks[at];
        let to = if at + 1 < breaks.len() { breaks[at + 1] } else { xml.len() };
        let chunk = xml[from..to].to_string();
        lines.push(format!("## Slide {}", at + 1));
        let paragraphs = texts_inside(&chunk, "text:p");
        for at_inner in 0..paragraphs.len() {
            if at_inner >= PARAGRAPH_CAP { break; }
            let body = strip_tags(&paragraphs[at_inner]);
            if body.len() > 0usize { lines.push(cut_line(&body, LINE_CHAR_CAP)); }
        }
    }
    let kept = cap_lines(&lines, PART_CHAR_CAP);
    Some(("odp", kept.join("\n").to_string(), format!("{} slide(s) in content.xml", breaks.len())))
}

fn odt_shape<'a>(zip: &'a [u8], budget: &mut ZipReadBudget) -> Option<(&'a str, String, String)> {
    let Some(raw) = zip_entry_with_budget(zip, "content.xml", budget) else { return None; };
    let kind = odf_kind(zip, budget);
    if kind != "" && kind != "odt" { return None; }
    let xml = String::from_utf8_lossy(&raw[..]).to_string();
    let paragraphs = texts_inside(&xml, "text:p");
    if paragraphs.len() == 0usize { return None; }
    let mut lines: Vec<String> = vec![];
    for at in 0..paragraphs.len() {
        if at >= PARAGRAPH_CAP { break; }
        let body = strip_tags(&paragraphs[at]);
        if body.len() > 0usize { lines.push(cut_line(&body, LINE_CHAR_CAP)); }
    }
    let kept = cap_lines(&lines, PART_CHAR_CAP);
    Some(("odt", kept.join("\n").to_string(), format!("{} paragraph(s) in content.xml", paragraphs.len())))
}

fn ods_shape<'a>(zip: &'a [u8], budget: &mut ZipReadBudget) -> Option<(&'a str, String, String)> {
    let Some(raw) = zip_entry_with_budget(zip, "content.xml", budget) else { return None; };
    let kind = odf_kind(zip, budget);
    if kind != "" && kind != "ods" { return None; }
    let xml = String::from_utf8_lossy(&raw[..]).to_string();
    if !xml.contains("<table:row") { return None; }
    let rows = row_breaks(&xml);
    let mut lines: Vec<String> = vec![];
    for at in 0..rows.len() {
        if at >= ROW_CAP { continue; }
        let from = rows[at];
        let to = if at + 1 < rows.len() { rows[at + 1] } else { xml.len() };
        let cells = texts_inside(&xml[from..to], "text:p");
        lines.push(cells.join(" | ").trim().to_string());
    }
    while lines.len() > 0usize && lines[lines.len() - 1].len() == 0usize {
        lines.pop();
    }
    let kept = cap_lines(&lines, PART_CHAR_CAP);
    Some(("ods", kept.join("\n").to_string(), format!("{} row(s) read, first {} shown in full", rows.len(), kept.len())))
}

// A slide boundary in OpenDocument is a tag, not a page break: the deck is one XML tree and each slide opens
// its own element. Both spellings are scanned because older writers use the svg name and newer ones draw.
fn slide_breaks(xml: &str) -> Vec<usize> {
    let mut found: Vec<usize> = vec![];
    for needle in ["<draw:slide", "<svg:slide"] {
        let Some(first) = find_from(xml, needle, 0usize) else { continue; };
        found.push(first);
        let mut cursor = first + needle.len();
        loop {
            let Some(next) = find_from(xml, needle, cursor) else { break; };
            found.push(next);
            cursor = next + needle.len();
        }
    }
    found.sort();
    found
}

fn row_breaks(xml: &str) -> Vec<usize> {
    let mut found: Vec<usize> = vec![];
    let mut cursor = 0usize;
    loop {
        let Some(next) = find_from(xml, "<table:row", cursor) else { break; };
        found.push(next);
        cursor = next + 10usize;
    }
    found
}

fn epub_shape<'a>(zip: &'a [u8], budget: &mut ZipReadBudget) -> Option<(&'a str, String, String)> {
    let names = zip_names(zip);
    let chapters = names.iter().filter(|name| name.ends_with(".xhtml") || name.ends_with(".htm") || name.ends_with(".html")).count();
    if chapters == 0usize { return None; }
    let mut lines: Vec<String> = vec![];
    let mut shown = 0usize;
    for at in 0..names.len() {
        if shown >= CHAPTER_CAP { break; }
        let name = &names[at];
        if !(name.ends_with(".xhtml") || name.ends_with(".htm") || name.ends_with(".html")) { continue; }
        shown = shown + 1;
        let Some(raw) = zip_entry_with_budget(zip, &name, budget) else { continue; };
        let xml = String::from_utf8_lossy(&raw[..]).to_string();
        let title = texts_inside(&xml, "title");
        let heading = if title.len() > 0usize { cut_line(&title[0], LINE_CHAR_CAP) } else { name.to_string() };
        lines.push(format!("## {}", heading));
        let paragraphs = texts_inside(&xml, "p");
        for at_inner in 0..paragraphs.len() {
            if at_inner >= PARAGRAPH_CAP { break; }
            let body = strip_tags(&paragraphs[at_inner]);
            if body.len() > 0usize { lines.push(cut_line(&body, LINE_CHAR_CAP)); }
        }
    }
    let kept = cap_lines(&lines, PART_CHAR_CAP);
    Some(("epub", kept.join("\n").to_string(), format!("{} chapter file(s), {} shown in full", chapters, shown)))
}

// FictionBook is a single XML document, not an archive: its body paragraphs are plain p elements and the
// book's own title sits in book-title, which is what keeps the header line short.
fn fb2_shape(bytes: &[u8]) -> Option<(&str, String, String)> {
    if !bytes.starts_with(b"<") && !bytes.starts_with(b"\xef\xbb\xbf<") { return None; }
    let xml = String::from_utf8_lossy(&bytes[..]).to_string();
    if !xml.contains("<fb2") { return None; }
    let titles = texts_inside(&xml, "book-title");
    let paragraphs = texts_inside(&xml, "p");
    if paragraphs.len() == 0usize { return None; }
    let mut lines: Vec<String> = vec![];
    if titles.len() > 0usize { lines.push(format!("# {}", cut_line(&titles[0], LINE_CHAR_CAP))); }
    for at in 0..paragraphs.len() {
        if at >= PARAGRAPH_CAP { break; }
        let body = strip_tags(&paragraphs[at]);
        if body.len() > 0usize { lines.push(cut_line(&body, LINE_CHAR_CAP)); }
    }
    let kept = cap_lines(&lines, PART_CHAR_CAP);
    Some(("fb2", kept.join("\n").to_string(), format!("{} paragraph(s) in the book", paragraphs.len())))
}

#[cfg(test)]
mod guards {
    use super::{office_reader, office_reader_with_budget, texts_inside, strip_tags, digit_run, part_names_sorted, slide_breaks, cut_line};
    use std::io::Write;

    // The archive builder mirrors the one in ./tests.rs: a stored or deflated entry with a real checksum, so
    // these guards exercise the same zip reader the route uses instead of a pretend archive shape.
    fn zip_pack(entries: &[(&str, &[u8])], deflate: bool) -> Vec<u8> {
        let mut file: Vec<u8> = vec![];
        let mut directory: Vec<u8> = vec![];
        for (name, raw) in entries {
            let data = if deflate {
                let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
                encoder.write_all(raw).expect("deflate the entry");
                encoder.finish().expect("close the deflate stream")
            } else {
                raw.to_vec()
            };
            let method: u16 = if deflate { 8 } else { 0 };
            let offset = file.len() as u32;
            file.extend_from_slice(b"PK\x03\x04");
            file.extend_from_slice(&20u16.to_le_bytes());
            file.extend_from_slice(&0u16.to_le_bytes());
            file.extend_from_slice(&method.to_le_bytes());
            file.extend_from_slice(&0u16.to_le_bytes());
            file.extend_from_slice(&0u16.to_le_bytes());
            file.extend_from_slice(&crc32_of(raw).to_le_bytes());
            file.extend_from_slice(&(data.len() as u32).to_le_bytes());
            file.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            file.extend_from_slice(&(name.len() as u16).to_le_bytes());
            file.extend_from_slice(&0u16.to_le_bytes());
            file.extend_from_slice(name.as_bytes());
            file.extend_from_slice(&data);

            directory.extend_from_slice(b"PK\x01\x02");
            directory.extend_from_slice(&20u16.to_le_bytes());
            directory.extend_from_slice(&20u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&method.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&crc32_of(raw).to_le_bytes());
            directory.extend_from_slice(&(data.len() as u32).to_le_bytes());
            directory.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            directory.extend_from_slice(&(name.len() as u16).to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u32.to_le_bytes());
            directory.extend_from_slice(&offset.to_le_bytes());
            directory.extend_from_slice(name.as_bytes());
        }
        let cd_offset = file.len() as u32;
        let cd_size = directory.len() as u32;
        file.extend_from_slice(&directory);
        file.extend_from_slice(b"PK\x05\x06");
        file.extend_from_slice(&0u16.to_le_bytes());
        file.extend_from_slice(&0u16.to_le_bytes());
        file.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        file.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        file.extend_from_slice(&cd_size.to_le_bytes());
        file.extend_from_slice(&cd_offset.to_le_bytes());
        file.extend_from_slice(&0u16.to_le_bytes());
        file
    }

    fn crc32_of(raw: &[u8]) -> u32 {
        let mut value = 4294967295u32;
        for byte in raw {
            value = value ^ (*byte as u32);
            for _bit in 0..8 {
                if value & 1u32 == 1u32 {
                    value = (value >> 1) ^ 3994464522u32;
                } else {
                    value = value >> 1;
                }
            }
        }
        value ^ 4294967295u32
    }

    #[test]
    fn a_deck_answers_one_heading_per_slide_with_its_notes() {
        let slide_one = b"<a:t>quarter results</a:t><a:t>up twelve percent</a:t>";
        let slide_two = b"<a:t>the next quarter is planned</a:t>";
        let notes = b"<a:t>read the chart slowly</a:t>";
        let archive = zip_pack(&[
            ("ppt/slides/slide2.xml", slide_two),
            ("ppt/slides/slide1.xml", slide_one),
            ("ppt/notesSlides/notesSlide1.xml", notes),
        ], true);
        let Some((format, text, note)) = office_reader(&archive, "pptx") else {
            panic!("a deck this build can pack must answer");
        };
        assert_eq!(format, "pptx", "the reader names the shape it read");
        assert!(text.contains("## Slide 1"), "the first slide carries its own heading");
        assert!(text.contains("quarter results up twelve percent"), "both runs land on one line");
        assert!(text.contains("notes: read the chart slowly"), "the speaker notes ride along under their slide");
        assert_eq!(note, "2 slide(s), 1 carrying speaker notes", "the count names what was found, not what was shown");
    }

    #[test]
    fn an_archive_without_slide_parts_answers_nothing() {
        let archive = zip_pack(&[("readme.txt", b"just text")], false);
        assert_eq!(office_reader(&archive, "pptx"), None, "an archive without slide parts is not a deck");
    }

    #[test]
    fn an_open_document_sheet_keeps_its_rows_and_counts_the_ones_it_cut() {
        let content = b"<table:row><table:cell><text:p>region</text:p></table:cell><table:cell><text:p>sales</text:p></table:cell></table:row><table:row><table:cell><text:p>north</text:p></table:cell><table:cell><text:p>14</text:p></table:cell></table:row>";
        let archive = zip_pack(&[("mimetype", b"application/vnd.oasis.opendocument.spreadsheet"), ("content.xml", content)], false);
        let Some((_format, text, note)) = office_reader(&archive, "ods") else {
            panic!("a packed sheet must answer");
        };
        assert!(text.contains("region | sales"), "the header row keeps its cells apart");
        assert_eq!(note, "2 row(s) read, first 2 shown in full", "the note counts rows, it does not guess a limit");
    }

    #[test]
    fn an_open_document_budget_charges_its_mimetype_once() {
        let content = b"<text:p>ok</text:p>";
        let mimetype = b"application/vnd.oasis.opendocument.text";
        let archive = zip_pack(&[("mimetype", mimetype), ("content.xml", content)], false);
        let exact = content.len() + mimetype.len();
        let Some((_format, _text, note)) = office_reader_with_budget(&archive, "odt", exact) else {
            panic!("an exact aggregate budget must fit one read of each part");
        };
        assert_ne!(note, "archive decompression budget exceeded", "the mimetype is inspected once, not charged twice");
    }

    #[test]
    fn the_tag_walk_refuses_a_name_that_only_looks_alike() {
        let xml = "<para>not a paragraph tag</para><p>the real line</p>";
        let found = texts_inside(&xml, "p");
        assert_eq!(found.len(), 1usize, "only the exact element is read");
        assert_eq!(found[0], "the real line", "and its words land whole");
    }

    #[test]
    fn slide_twelve_sorts_after_slide_two() {
        let names: Vec<String> = vec!["ppt/slides/slide12.xml".to_string(), "ppt/slides/slide2.xml".to_string(), "notes.txt".to_string()];
        let ordered = part_names_sorted(&names[..], "ppt/slides/slide");
        assert_eq!(ordered.len(), 2usize, "only slide parts are kept");
        assert_eq!(ordered[0], "ppt/slides/slide2.xml", "the smaller number comes first");
        assert_eq!(digit_run("ppt/slides/slide12.xml", "ppt/slides/slide"), 12usize, "the digits are read as a number");
    }

    #[test]
    fn a_long_line_is_cut_on_a_whole_character() {
        let wide = "one two three four five six seven eight nine ten eleven twelve thirteen";
        assert_eq!(cut_line(&wide, 13usize), "one two three", "the cut lands on a byte budget");
        let glyphy = "abc\u{e9}\u{e9}def";
        let cut = cut_line(&glyphy, 5usize);
        assert!(cut.len() <= 5usize && glyphy.starts_with(cut.as_str()), "a cut never splits a multi-byte character");
    }

    #[test]
    fn slide_breaks_are_found_in_both_spellings() {
        let xml = "<svg:slide one><text:p>a</text:p></svg:slide><draw:slide two><text:p>b</text:p></draw:slide>";
        let breaks = slide_breaks(&xml);
        assert_eq!(breaks.len(), 2usize, "both writers are recognised");
    }

    #[test]
    fn stripped_markup_keeps_words_and_drops_the_tree() {
        let noisy = "<text:p>kept <text:span>also kept</text:span></text:p>";
        assert_eq!(strip_tags(&noisy), "kept also kept", "the markup is gone, the words are not");
    }

    #[test]
    fn an_epub_answers_its_chapters_and_says_how_many_it_showed() {
        let first = b"<title>Chapter One</title><p>the door opened</p><p>nobody moved</p>";
        let second = b"<title>Chapter Two</title><p>the lamp went out</p>";
        let archive = zip_pack(&[("book.opf", b"<xml/>"), ("OEBPS/chap1.xhtml", first), ("OEBPS/chap2.xhtml", second)], false);
        let Some((_format, text, note)) = office_reader(&archive, "epub") else {
            panic!("an epub this build can pack must answer");
        };
        assert!(text.contains("## Chapter One"), "the chapter title becomes the heading");
        assert_eq!(note, "2 chapter file(s), 2 shown in full", "the note counts what was read and shown");
    }

    #[test]
    fn a_fictionbook_answers_its_title_and_its_paragraphs() {
        let book = b"<fb2><title-info><book-title>A Winter Desk</book-title></title-info><body><p>first light</p><p>the kettle rang</p></body></fb2>";
        let Some((_format, text, note)) = office_reader(&book[..], "fb2") else {
            panic!("a fictionbook must answer");
        };
        assert!(text.contains("# A Winter Desk"), "the book names itself once");
        assert_eq!(note, "2 paragraph(s) in the book", "the note counts what was read");
    }

    #[test]
    fn a_plain_text_file_is_left_to_the_older_chain() {
        let bytes = b"just words, no markup at all";
        assert_eq!(office_reader(&bytes[..], "txt"), None, "a shape this reader does not own is passed along");
    }
}
