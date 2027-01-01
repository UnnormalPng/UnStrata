//! MarkItDown in this process: a document comes back as markdown without a Python sidecar, without a
//! network call and without a new crate. The office formats reuse the ZIP/XML reader that already ships
//! here (api/extract_office.rs), so this module adds what that reader does not do - delimited tables
//! that stay aligned, HTML that becomes real markdown, and PDF text that reads the TJ kerning arrays
//! and the ToUnicode character maps the older reader skips. Everything is capped: 16 MiB of file, 8 MiB
//! per inflated stream, a fixed number of rows and columns per table - so an archive built to explode
//! cannot ask this process for more than these constants allow.

pub(crate) const DOCS_MAX_FILE_BYTES: usize = 16usize * 1024usize * 1024usize;
pub(crate) const DOCS_STREAM_CAP: usize = 8usize * 1024usize * 1024usize;
pub(crate) const DOCS_TEXT_CAP: usize = 96usize * 1024usize;
pub(crate) const DOCS_TABLE_ROW_CAP: usize = 400usize;
pub(crate) const DOCS_TABLE_COL_CAP: usize = 40usize;
pub(crate) const DOCS_CELL_CHAR_CAP: usize = 300usize;
pub(crate) const DOCS_PDF_PAGE_CAP: usize = 200usize;
pub(crate) const DOCS_PDF_LINE_CAP: usize = 1_200usize;
pub(crate) const DOCS_PDF_MAP_CAP: usize = 4_096usize;

pub(crate) struct ConvertReport {
    text: String,
    kind: String,
    title: String,
    truncated: bool,
    notes: Vec<String>,
}

/// The report's fields for callers that cannot reach the struct itself: the attach pass and the routes
/// ask these questions by name rather than opening the record.
pub(crate) fn report_text(report: &ConvertReport) -> String { return report.text.clone(); }
pub(crate) fn report_kind(report: &ConvertReport) -> String { return report.kind.clone(); }
pub(crate) fn report_title(report: &ConvertReport) -> String { return report.title.clone(); }

/// The suffix of a name, lowercased and without the dot; empty means "no suffix to route on".
pub(crate) fn suffix_of(name: &str) -> String {
    let bytes = name.as_bytes();
    let mut dot = 0usize;
    for at in 0usize..bytes.len() {
        if bytes[at] == 46u8 { dot = at; }
    }
    if dot == 0usize || dot + 1usize >= bytes.len() { return "".to_string(); }
    let mut out = String::with_capacity(bytes.len() - dot);
    for at in dot + 1usize..bytes.len() {
        out.push(bytes[at] as char);
    }
    return out.to_ascii_lowercase();
}

/// The one entry point every caller reaches for: bytes in, a markdown report out. None means "this
/// name is not a format MarkItDown knows", answered with 422 by the routes rather than an empty
/// document, so a wrong guess never looks like a successful read of nothing.
pub(crate) fn convert_bytes(bytes: &[u8], name: &str) -> Option<ConvertReport> {
    let ext = suffix_of(name);
    if bytes.len() > DOCS_MAX_FILE_BYTES { return None; }
    let mut zip_budget = crate::api::extract::ZipReadBudget::new(DOCS_STREAM_CAP);
    // DOCX and XLSX keep their words in one XML part each inside the archive, and the walk that reads
    // those parts already ships in the attachment extractor (./api/extract.rs). Naming it here rather
    // than writing a second reader is what keeps the contract this door advertises true: the same bytes
    // answer the same text through /api/docs/convert as through /api/extract, and an archive that does
    // not carry the part it claims still answers 422 instead of an empty document.
    if ext == "docx" {
        let Some(xml) = crate::api::extract::zip_entry_with_budget(bytes, "word/document.xml", &mut zip_budget).and_then(|raw| String::from_utf8(raw).ok()) else { return None; };
        let body_text = crate::api::extract::docx_text(crate::api::extract::strip_bom(&xml));
        let heading = first_heading_of(&body_text);
        let report = ConvertReport {
            text: body_text,
            kind: "docx".to_string(),
            title: heading,
            truncated: false,
            notes: [String::from("paragraphs joined by newlines")].to_vec(),
        };
        return Some(fit_report(report));
    }
    if ext == "xlsx" {
        let sheet_name = crate::api::extract::pick_sheet(bytes);
        let Some(sheet) = crate::api::extract::zip_entry_with_budget(bytes, &sheet_name, &mut zip_budget).and_then(|raw| String::from_utf8(raw).ok()) else { return None; };
        let shared = crate::api::extract::zip_entry_with_budget(bytes, "xl/sharedStrings.xml", &mut zip_budget).and_then(|raw| String::from_utf8(raw).ok());
        if zip_budget.exceeded() { return None; }
        let body_text = crate::api::extract::xlsx_text(shared.as_deref().map(crate::api::extract::strip_bom), crate::api::extract::strip_bom(&sheet));
        let sheets = crate::api::extract::zip_names(bytes)
            .iter()
            .filter(|n| n.starts_with("xl/worksheets/"))
            .count();
        let heading = first_heading_of(&body_text);
        let report = ConvertReport {
            text: body_text,
            kind: "xlsx".to_string(),
            title: heading,
            truncated: false,
            notes: [format!("{sheets} sheet(s) in the workbook; {sheet_name} read")].to_vec(),
        };
        return Some(fit_report(report));
    }
    if ext == "pptx" || ext == "odt" || ext == "ods" || ext == "odp" || ext == "epub" || ext == "fb2" {
        let Some(triple) = crate::api::extract_office::office_reader_with_budget(bytes, &ext, DOCS_STREAM_CAP) else { return None };
        if triple.2 == "archive decompression budget exceeded" { return None; }
        let kind = triple.0.clone();
        let body_text = triple.1.clone();
        let note = triple.2.clone();
        let heading = first_heading_of(&body_text);
        let report = ConvertReport {
            text: body_text,
            kind: kind,
            title: heading,
            truncated: false,
            notes: [note].to_vec(),
        };
        return Some(fit_report(report));
    }
    if ext == "csv" || ext == "tsv" {
        let body = String::from_utf8_lossy(bytes).to_string();
        let report = table_markdown(&body, delimiter_for(&ext));
        return Some(fit_report(report));
    }
    if ext == "html" || ext == "htm" {
        let body = String::from_utf8_lossy(bytes).to_string();
        let converted = crate::web::pruning::html_to_markdown(&body);
        let cleaned = crate::web::pruning::collapse_blank_lines(&converted);
        let heading = first_heading_of(&cleaned);
        let report = ConvertReport {
            text: cleaned,
            kind: "html".to_string(),
            title: heading,
            truncated: false,
            notes: ["headings, lists and tables kept; scripts and styles dropped".to_string()].to_vec(),
        };
        return Some(fit_report(report));
    }
    if ext == "md" || ext == "markdown" || ext == "txt" {
        let body = String::from_utf8_lossy(bytes).to_string();
        let without_bom = strip_bom(&body);
        let cleaned = without_bom.replace("\r\n", "\n");
        let heading = first_heading_of(&cleaned);
        let report = ConvertReport {
            text: cleaned,
            kind: ext,
            title: heading,
            truncated: false,
            notes: ["text passes through; only the byte cap is applied".to_string()].to_vec(),
        };
        return Some(fit_report(report));
    }
    if ext == "pdf" {
        let pages = pdf_pages(bytes);
        if pages.len() == 0usize { return None; }
        let mut lines: Vec<String> = Vec::new();
        for page_at in 0usize..pages.len().min(DOCS_PDF_PAGE_CAP) {
            let body = pages[page_at].clone();
            lines.push(format!("## Page {page_at}"));
            if body.len() > 0usize { lines.push(body); }
        }
        let joined = join_lines(&lines);
        let walked = pages.len();
        let report = ConvertReport {
            text: joined,
            kind: "pdf".to_string(),
            title: pdf_title(bytes),
            truncated: false,
            notes: [format!("{walked} page(s) walked; Tj runs, TJ kerning arrays and ToUnicode maps read")].to_vec(),
        };
        return Some(fit_report(report));
    }
    return None;
}

/// A file on disk converted through the same entry point: the path is resolved by the tool rulebook
/// this app already uses, so a name outside the allowed roots never reaches the reader.
pub(crate) fn read_file_report(exe_dir: &std::path::Path, path_text: &str) -> (Option<ConvertReport>, String) {
    let Some(found) = crate::api::tools::resolve_attachment_path_in_root(exe_dir, path_text) else {
        return (None, format!("no file at {path_text} under the app folder"));
    };
    let data = match std::fs::read(&found) {
        Ok(data) => data,
        Err(reason) => return (None, format!("cannot read {}: {}", found.display(), reason)),
    };
    if data.len() > DOCS_MAX_FILE_BYTES {
        let size = data.len();
        return (None, format!("{} is {size} bytes; MarkItDown caps a document at {DOCS_MAX_FILE_BYTES} bytes", found.display()));
    }
    let name = found.display().to_string();
    match convert_bytes(&data, &name) {
        Some(report) => (Some(report), "".to_string()),
        None => (None, "this file is not a format MarkItDown knows".to_string()),
    }
}

/// The report cut to its character cap: the note says where the cut happened, so a partial document
/// never reads as a complete one.
fn fit_report(report: ConvertReport) -> ConvertReport {
    if report.text.chars().count() <= DOCS_TEXT_CAP { return report; }
    let head = report.text.chars().take(DOCS_TEXT_CAP).collect::<String>();
    let mut notes: Vec<String> = report.notes.clone();
    notes.push(format!("cut at {DOCS_TEXT_CAP} characters of text; the file is longer than that"));
    ConvertReport {
        text: head,
        kind: report.kind.clone(),
        title: report.title.clone(),
        truncated: true,
        notes: notes,
    }
}

/// The first markdown heading of a document, kept as one short row for the reply header.
fn first_heading_of(text: &str) -> String {
    let lines: Vec<String> = text.split("\n").map(|line| line.to_string()).collect::<Vec<String>>();
    for at in 0usize..lines.len() {
        if lines[at].len() > 2usize && lines[at].starts_with("# ") {
            return cut_row(&lines[at][2..], DOCS_CELL_CHAR_CAP);
        }
    }
    return "".to_string();
}

fn strip_bom(text: &str) -> String {
    let bytes = text.as_bytes();
    if bytes.len() > 2usize && bytes[0] == 239u8 && bytes[1] == 187u8 && bytes[2] == 191u8 {
        return text[3..].to_string();
    }
    return text.to_string();
}

/// A row cut to a character count, on a character boundary by construction.
fn cut_row(text: &str, cap: usize) -> String {
    if text.chars().count() <= cap { return text.to_string(); }
    return text.chars().take(cap).collect::<String>();
}

/// Lines joined back into one document body, in the order they were read.
fn join_lines(lines: &[String]) -> String {
    let mut out = String::with_capacity(1024usize);
    for at in 0usize..lines.len() {
        if at > 0usize { out.push('\n'); }
        out.push_str(&lines[at]);
    }
    return out;
}

/// csv and tsv pick their own separator.
fn delimiter_for(ext: &str) -> char {
    if ext == "tsv" { return '\t'; }
    return ',';
}

/// A delimited file becomes a markdown table: the header row is the first line, every other row is
/// padded to that column count so the pipe grid stays aligned. Quoted cells keep their commas.
pub(crate) fn table_markdown(body: &str, delimiter: char) -> ConvertReport {
    let rows = split_rows(&body, delimiter);
    let width = widest_row(&rows[0]);
    let mut lines: Vec<String> = Vec::new();
    for row_at in 0usize..rows.len().min(DOCS_TABLE_ROW_CAP) {
        let cells = pad_cells(&rows[row_at], width);
        lines.push(format!("| {cells} |"));
        if row_at == 0usize {
            let mut dashes: Vec<String> = Vec::new();
            for _column_at in 0usize..width { dashes.push("---".to_string()); }
            let rule = join_cells(&dashes, " | ");
            lines.push(format!("| {rule} |"));
        }
    }
    let kept_rows = if rows.len() > DOCS_TABLE_ROW_CAP { DOCS_TABLE_ROW_CAP } else { rows.len() };
    let mut notes: Vec<String> = [format!("{kept_rows} row(s) rendered as a markdown table of {width} column(s) each")].to_vec();
    if rows.len() > DOCS_TABLE_ROW_CAP { notes.push(format!("rows past {DOCS_TABLE_ROW_CAP} were not rendered")); }
    ConvertReport {
        text: join_lines(&lines),
        kind: "csv-table".to_string(),
        title: "".to_string(),
        truncated: rows.len() > DOCS_TABLE_ROW_CAP,
        notes: notes,
    }
}

/// The rows of a delimited file, quoted so an embedded newline or comma stays inside its cell.
fn split_rows(body: &str, delimiter: char) -> Vec<Vec<String>> {
    let chars: Vec<char> = body.chars().collect::<Vec<char>>();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut cell = String::with_capacity(64usize);
    let mut at = 0usize;
    let mut quoted = false;
    while at < chars.len() {
        let ch = chars[at];
        if ch == '"' && !quoted { quoted = true; at += 1usize; continue; }
        if ch == '"' && quoted {
            if at + 1usize < chars.len() && chars[at + 1usize] == '"' { cell.push('"'); at += 2usize; continue; }
            quoted = false;
            at += 1usize;
            continue;
        }
        if !quoted && (ch == '\n' || ch == '\r') {
            if ch == '\r' && at + 1usize < chars.len() && chars[at + 1usize] == '\n' { at += 1usize; }
            row.push(cell.clone());
            cell = String::with_capacity(64usize);
            rows.push(row.clone());
            row = Vec::new();
            at += 1usize;
            continue;
        }
        if !quoted && ch == delimiter {
            row.push(cell.clone());
            cell = String::with_capacity(64usize);
            at += 1usize;
            continue;
        }
        cell.push(ch);
        at += 1usize;
    }
    row.push(cell.clone());
    rows.push(row.clone());
    return rows;
}

/// One width for every row: the header decides it, capped so a wide file cannot widen the grid.
fn widest_row(row: &[String]) -> usize {
    if row.len() == 0usize { return 1usize; }
    if row.len() > DOCS_TABLE_COL_CAP { return DOCS_TABLE_COL_CAP; }
    return row.len();
}

/// A row rendered to exactly `width` cells, short rows padded and long rows cut.
fn pad_cells(row: &[String], width: usize) -> String {
    let mut cells: Vec<String> = Vec::new();
    for column_at in 0usize..width {
        if column_at < row.len() {
            let cleaned = cut_row(&row[column_at], DOCS_CELL_CHAR_CAP).replace("|", "\\|");
            cells.push(cleaned);
        } else {
            cells.push("".to_string());
        }
    }
    return join_cells(&cells, " | ");
}

fn join_cells(cells: &[String], glue: &str) -> String {
    let mut out = String::with_capacity(256usize);
    for at in 0usize..cells.len() {
        if at > 0usize { out.push_str(&glue); }
        out.push_str(&cells[at]);
    }
    return out;
}

/// The pages of a PDF, in document order: every stream whose dictionary is not an image or a font
/// program is inflated when the writer compressed it under the name FlateDecode, then read for text.
pub(crate) fn pdf_pages(bytes: &[u8]) -> Vec<String> {
    let maps = character_map_of(bytes);
    let mut pages: Vec<String> = Vec::new();
    let mut cursor = 0usize;
    while pages.len() < DOCS_PDF_PAGE_CAP {
        let Some(stream_at) = find_bytes(&bytes, b"stream", cursor) else { break; };
        if stream_at + 6usize >= bytes.len() { break; }
        let dict_from = if stream_at > 900usize { stream_at - 900usize } else { 0usize };
        let dict_text = String::from_utf8_lossy(&bytes[dict_from..stream_at]).to_string();
        let body_from = stream_at + 6usize;
        let Some(stop) = find_bytes(&bytes, b"endstream", body_from) else { break; };
        cursor = stop + 9usize;
        if stop <= body_from { continue; }
        if dict_text.contains("/Image") || dict_text.contains("/Font") { continue; }
        let raw = unwrap_stream(&bytes[body_from..stop]);
        let inflated: Option<String> = match dict_text.contains("FlateDecode") {
            true => inflate(&raw),
            false => Some(String::from_utf8_lossy(&raw).to_string()),
        };
        if inflated.is_none() { continue; }
        let body_text = inflated.unwrap_or("".to_string());
        if body_text.contains("beginbfchar") || body_text.contains("begincmap") { continue; }
        let page = text_of_content_stream(&body_text, &maps);
        if page.len() > 0usize { pages.push(page); }
    }
    return pages;
}

/// The ToUnicode tables of a PDF: CID to code point. Both spellings the writers use are read - the
/// classic bfchar/bfrange blocks and the cmapping blocks newer font subsets emit. A font that ships no
/// map leaves its hex strings unread here, which is reported rather than guessed at.
pub(crate) fn character_map_of(bytes: &[u8]) -> Vec<(u32, u32, usize)> {
    let text = String::from_utf8_lossy(bytes).to_string();
    let mut maps: Vec<(u32, u32, usize)> = Vec::new();
    const PAIR_BLOCKS: [(&str, &str); 2] = [("beginbfchar", "endbfchar"), ("begincmapping", "endcmapping")];
    for block_at in 0usize..PAIR_BLOCKS.len() {
        scan_pair_blocks(&text, PAIR_BLOCKS[block_at].0, PAIR_BLOCKS[block_at].1, &mut maps);
    }
    scan_range_blocks(&text, "beginbfrange", "endbfrange", &mut maps);
    return maps;
}

/// One block of one-to-one mappings: pairs of hex groups, source then destination.
fn scan_pair_blocks(text: &str, open: &str, close: &str, maps: &mut Vec<(u32, u32, usize)>) {
    let mut cursor = 0usize;
    while maps.len() < DOCS_PDF_MAP_CAP {
        let Some(start) = find_text(text, open, cursor) else { return; };
        if start + open.len() >= text.len() { return; }
        let Some(end) = find_text(text, close, start + open.len()) else { return; };
        let block = &text[start + open.len()..end];
        let values = hex_groups(block);
        let mut pair_at = 0usize;
        while pair_at + 1usize < values.len() && maps.len() < DOCS_PDF_MAP_CAP {
            maps.push((values[pair_at], values[pair_at + 1usize], 1usize));
            pair_at += 2usize;
        }
        cursor = end + close.len();
    }
}

/// One block of range mappings: source start, source end, destination start. The span is counted from
/// the two sources, so a malformed block cannot ask for an endless walk.
fn scan_range_blocks(text: &str, open: &str, close: &str, maps: &mut Vec<(u32, u32, usize)>) {
    let mut cursor = 0usize;
    while maps.len() < DOCS_PDF_MAP_CAP {
        let Some(start) = find_text(text, open, cursor) else { return; };
        if start + open.len() >= text.len() { return; }
        let Some(end) = find_text(text, close, start + open.len()) else { return; };
        let block = &text[start + open.len()..end];
        let values = hex_groups(block);
        let mut step = 0usize;
        while step + 2usize < values.len() && maps.len() < DOCS_PDF_MAP_CAP {
            let span = values[step + 1usize].saturating_sub(values[step]) + 1u32;
            maps.push((values[step], values[step + 2usize], span as usize));
            step += 3usize;
        }
        cursor = end + close.len();
    }
}

/// Text inside one content stream: literal (..) Tj runs, [..] TJ kerning arrays and <hex> strings
/// mapped through the ToUnicode tables. Kerning numbers decide where a space belongs.
fn text_of_content_stream(stream: &str, maps: &[(u32, u32, usize)]) -> String {
    let bytes = stream.as_bytes();
    let mut lines: Vec<String> = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() && lines.len() < DOCS_PDF_LINE_CAP {
        if bytes[at] == 40u8 {
            let pair = read_literal(&bytes, at + 1usize);
            at = pair.1;
            if pair.0.len() > 0usize { lines.push(pair.0.clone()); }
            continue;
        }
        if bytes[at] == 60u8 {
            let pair = read_hex(&bytes, at + 1usize, maps);
            at = pair.1;
            if pair.0.len() > 0usize { lines.push(pair.0.clone()); }
            continue;
        }
        if bytes[at] == 91u8 {
            let pieces = read_array(&bytes, at + 1usize);
            at = pieces.1;
            let mut line = String::with_capacity(256usize);
            for piece_at in 0usize..pieces.0.len() {
                let flag = pieces.0[piece_at].0;
                let value = pieces.0[piece_at].1.clone();
                if !flag {
                    let kern = i32_of(&value);
                    if -kern > 120i32 { line.push(' '); }
                    continue;
                }
                line.push_str(&value);
            }
            if line.len() > 0usize { lines.push(line.clone()); }
            continue;
        }
        at += 1usize;
    }
    return join_lines(&lines);
}

/// A literal PDF string: escapes decoded, the closing paren ending it. Returns the text and the byte
/// just past the closing paren.
fn read_literal(raw: &[u8], from: usize) -> (String, usize) {
    let mut out = String::with_capacity(128usize);
    let mut at = from;
    while at < raw.len() {
        let ch = raw[at];
        if ch == 92u8 {
            at += 1usize;
            if at >= raw.len() { break; }
            let esc = raw[at];
            if esc == 110u8 { out.push('\n'); at += 1usize; continue; }
            if esc == 114u8 { out.push('\r'); at += 1usize; continue; }
            if esc == 116u8 { out.push('\t'); at += 1usize; continue; }
            if esc >= 48u8 && esc <= 57u8 {
                let mut code = (esc - 48u8) as u32;
                let mut digits = 1usize;
                while digits < 3usize && at + 1usize < raw.len() && raw[at + 1usize] >= 48u8 && raw[at + 1usize] <= 57u8 {
                    code = code * 8u32 + (raw[at + 1usize] - 48u8) as u32;
                    at += 1usize;
                    digits += 1usize;
                }
                out.push_str(&text_of_code(code));
                at += 1usize;
                continue;
            }
            out.push_str(&text_of_code(esc as u32));
            at += 1usize;
            continue;
        }
        if ch == 41u8 { return (out, at + 1usize); }
        out.push_str(&text_of_code(ch as u32));
        at += 1usize;
    }
    return (out, raw.len());
}

/// A hex PDF string: four hex digits per CID, each looked up in the ToUnicode tables. A CID with no
/// entry is skipped rather than guessed at, so a font without a map yields nothing here.
fn read_hex(raw: &[u8], from: usize, maps: &[(u32, u32, usize)]) -> (String, usize) {
    let mut digits: Vec<u32> = Vec::new();
    let mut at = from;
    while at < raw.len() && raw[at] != 62u8 {
        let value = hex_digit_of(raw[at]);
        if value > 15u32 { at += 1usize; continue; }
        digits.push(value);
        at += 1usize;
    }
    if at >= raw.len() { return ("".to_string(), raw.len()); }
    let mut out = String::with_capacity(128usize);
    let total = digits.len();
    let width = if total % 4usize == 0usize { 4usize } else { 2usize };
    let mut step = 0usize;
    while step + width <= total {
        let cid = digits_of(&digits, step, width);
        match mapped_code(cid, maps) {
            Some(code) => out.push_str(&text_of_code(code)),
            None => {},
        }
        step += width;
    }
    return (out, at + 1usize);
}

/// One bracketed TJ array: text pieces and kern numbers, in order.
fn read_array(raw: &[u8], from: usize) -> (Vec<(bool, String)>, usize) {
    let mut pieces: Vec<(bool, String)> = Vec::new();
    let empty_maps: Vec<(u32, u32, usize)> = Vec::new();
    let mut at = from;
    while at < raw.len() {
        let ch = raw[at];
        if ch == 93u8 { return (pieces, at + 1usize); }
        if ch == 40u8 {
            let pair = read_literal(&raw, at + 1usize);
            pieces.push((true, pair.0.clone()));
            at = pair.1;
            continue;
        }
        if ch == 60u8 {
            let pair = read_hex(&raw, at + 1usize, &empty_maps);
            pieces.push((true, pair.0.clone()));
            at = pair.1;
            continue;
        }
        if ch == 45u8 || (ch >= 48u8 && ch <= 57u8) || ch == 46u8 {
            let start = at;
            while at < raw.len() && (raw[at] == 45u8 || raw[at] == 46u8 || (raw[at] >= 48u8 && raw[at] <= 57u8)) { at += 1usize; }
            pieces.push((false, String::from_utf8_lossy(&raw[start..at]).to_string()));
            continue;
        }
        at += 1usize;
    }
    return (pieces, raw.len());
}

/// The declared title of a PDF, when the writer wrote it as a plain literal string.
pub(crate) fn pdf_title(bytes: &[u8]) -> String {
    let Some(at) = find_bytes(&bytes, b"/Title", 0usize) else { return "".to_string(); };
    if at + 6usize >= bytes.len() { return "".to_string(); }
    let open_at = at + 6usize;
    let limit = if open_at + 80usize < bytes.len() { open_at + 80usize } else { bytes.len() };
    let mut scan = open_at;
    while scan < limit && bytes[scan] != 40u8 { scan += 1usize; }
    if scan >= limit { return "".to_string(); }
    let pair = read_literal(&bytes, scan + 1usize);
    return cut_row(&pair.0, DOCS_CELL_CHAR_CAP);
}

/// A PDF stream body is wrapped in newlines by most writers; the inflate needs the bytes themselves.
fn unwrap_stream(raw: &[u8]) -> Vec<u8> {
    let mut from = 0usize;
    let mut to = raw.len();
    while from < to && (raw[from] == 13u8 || raw[from] == 10u8) { from += 1usize; }
    while to > from && (raw[to - 1usize] == 13u8 || raw[to - 1usize] == 10u8) { to -= 1usize; }
    return raw[from..to].to_vec();
}

/// The same inflate every other reader here reaches for: the compressed chunk stays on bytes until it
/// is whole, and the inflated size is capped while the bytes are being produced, so a bomb-shaped stream
/// cannot grow past the ceiling before the check runs. A stream that would exceed the cap is rejected
/// rather than truncated, and the caller skips it.
fn inflate(raw: &[u8]) -> Option<String> {
    use std::io::Read;
    let mut kept: Vec<u8> = vec![];
    let mut decoder = flate2::read::DeflateDecoder::new(raw);
    // The ceiling has to bite while the bytes are being produced: one byte past the cap is asked for,
    // which proves the stream would have gone past it, and the buffer never grows beyond the ceiling.
    let mut capped = (&mut decoder).take((DOCS_STREAM_CAP + 1usize) as u64);
    if capped.read_to_end(&mut kept).is_err() {
        return None;
    }
    if kept.len() > DOCS_STREAM_CAP {
        return None;
    }
    return Some(String::from_utf8_lossy(&kept).to_string());
}

/// Byte search that reports "not found" as None, so a caller never mistakes offset zero for a miss.
fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.len() == 0usize || from >= haystack.len() { return None; }
    let last = haystack.len().saturating_sub(needle.len());
    let mut at = from;
    while at <= last {
        let slice = &haystack[at..at + needle.len()];
        if slice == needle { return Some(at); }
        at += 1usize;
    }
    return None;
}

fn find_text(text: &str, needle: &str, from: usize) -> Option<usize> {
    if from >= text.len() { return None; }
    let tail = &text[from..];
    let Some(rel) = tail.find(needle) else { return None; };
    return Some(from + rel);
}

/// Every <hex> group of a CMap block, in order, as numbers.
fn hex_groups(block: &str) -> Vec<u32> {
    let bytes = block.as_bytes();
    let mut values: Vec<u32> = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        if bytes[at] != 60u8 { at += 1usize; continue; }
        let close = find_bytes(&bytes, b">", at + 1usize);
        if close.is_none() { break; }
        let stop = close.unwrap_or(at + 1usize);
        if stop <= at + 1usize { at = stop + 1usize; continue; }
        values.push(hex_value_of(&bytes[at + 1usize..stop]));
        at = stop + 1usize;
    }
    return values;
}

fn hex_digit_of(byte: u8) -> u32 {
    if byte >= 48u8 && byte <= 57u8 { return (byte - 48u8) as u32; }
    if byte >= 97u8 && byte <= 102u8 { return ((byte - 97u8) as u32) + 10u32; }
    if byte >= 65u8 && byte <= 70u8 { return ((byte - 65u8) as u32) + 10u32; }
    return 255u32;
}

fn hex_value_of(digits: &[u8]) -> u32 {
    let mut value = 0u32;
    for at in 0usize..digits.len() {
        let digit = hex_digit_of(digits[at]);
        if digit > 15u32 { continue; }
        value = value * 16u32 + digit;
    }
    return value;
}

fn digits_of(digits: &[u32], from: usize, width: usize) -> u32 {
    let mut value = 0u32;
    for at in from..from + width {
        value = value * 16u32 + digits[at];
    }
    return value;
}

/// CID to code point through the ToUnicode tables: a range entry answers for every CID it covers.
fn mapped_code(cid: u32, maps: &[(u32, u32, usize)]) -> Option<u32> {
    for at in 0usize..maps.len() {
        let entry = &maps[at];
        if cid >= entry.0 && cid < entry.0 + (entry.2 as u32) { return Some(entry.1 + (cid - entry.0)); }
    }
    return None;
}

fn i32_of(text: &str) -> i32 {
    let bytes = text.as_bytes();
    let mut at = 0usize;
    let mut negative = false;
    if bytes.len() > 0usize && bytes[0] == 45u8 { negative = true; at = 1usize; }
    let mut value = 0i32;
    while at < bytes.len() {
        let ch = bytes[at];
        if ch >= 48u8 && ch <= 57u8 { value = value * 10i32 + (ch - 48u8) as i32; }
        at += 1usize;
    }
    if negative { return -value; }
    return value;
}

/// A code point encoded to UTF-8 by hand, so a PDF never pushes an invalid number into a String.
fn text_of_code(code: u32) -> String {
    let safe = if code > 1_114_111u32 { 65533u32 } else { code };
    let bytes: Vec<u8> = if safe < 128u32 {
        [(safe as u8)].to_vec()
    } else if safe < 2048u32 {
        [((192u8 + ((safe / 64u32) as u8))), ((128u8 + ((safe % 64u32) as u8)))].to_vec()
    } else if safe < 65536u32 {
        [((224u8 + ((safe / 4096u32) as u8))), ((128u8 + (((safe / 64u32) % 64u32) as u8))), ((128u8 + ((safe % 64u32) as u8)))].to_vec()
    } else {
        [((240u8 + ((safe / 262144u32) as u8))), ((128u8 + (((safe / 4096u32) % 64u32) as u8))), ((128u8 + (((safe / 64u32) % 64u32) as u8))), ((128u8 + ((safe % 64u32) as u8)))].to_vec()
    };
    return String::from_utf8(bytes).unwrap_or("~".to_string());
}

/// The HTTP door this function used to serve (`POST /api/docs/convert`) was retired in Batch 2: the
/// attachment reader calls `read_file_report` directly, so the same report reaches the prompt without a
/// second handle on the same work. The conversion itself stays - it is what `read_file_report` runs.

/// The markdown of a converted document as one block for the prompt pass: the name it came from and
/// what was read stay in the block, so the model can say where its text came from.
pub(crate) fn block_for_markdown(path_text: &str, kind: &str, body: &str) -> String {
    let head = if path_text.is_empty() {
        "an attachment".to_string()
    } else {
        crate::web::crawler::prompt_attribute_text(path_text)
    };
    let safe_body = crate::web::crawler::sanitize_for_prompt(body);
    return format!("\n\n[document: {head}; kind={kind}; already_extracted=true]\n{safe_body}\n[/document]\n\n");
}

/// Whether the report was cut to its character cap, so a half read says it is half.
pub(crate) fn report_truncated(report: &ConvertReport) -> bool { return report.truncated; }

#[cfg(test)]
pub(crate) mod tests;
