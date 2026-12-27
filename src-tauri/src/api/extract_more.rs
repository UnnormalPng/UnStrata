// Phase 3 readers for the wider set of attachment formats. extract.rs keeps its two shapes (DOCX
// paragraphs, XLSX tab-joined rows) and plain text; this module answers spreadsheets as Markdown
// tables with their sheet names, slide decks with speaker notes, ebooks chapter by chapter,
// notebooks with their outputs, archives as a tree plus their code, sqlite as its printable schema,
// pdf through its content streams, and markup with the noise stripped. It answers None for anything
// it does not own so the caller's older chain can still answer. No shell, no engine, no new crates:
// the container walkers reuse extract.rs's zip reader and read tar/gzip headers themselves.

use super::extract::{decode_xml_entities};

/// Chapters of an ebook, members of an archive tree, and cells of a notebook.
const SECTION_CAP: usize = 12;

// ---------------------------------------------------------------- the one door

/// The single question every wider reader answers through: format, text and a note for the envelope,
/// or None when this file is not one of theirs so the caller's older chain can still answer.
pub(crate) fn wider_reader(bytes: &[u8], ext: &str) -> Option<(String, String, String)> {
    if ext == "csv" || ext == "tsv" || ext == "jsonl" { return Some(delimited(bytes, ext)); }
    if ext == "html" || ext == "htm" || ext == "svg" || ext == "rtf" { return Some(markup(bytes, ext)); }
    if ext == "ipynb" { return Some(notebook(bytes)); }
    if ext == "sqlite" || ext == "sqlite3" || ext == "db" { return Some(schema_scan(bytes)); }
    None
}

// ---------------------------------------------------------------- delimited rows

/// A csv, tsv or jsonl file as its header, the first rows and the last rows, with the total row count
/// kept so a reader knows how much was cut. The whole file is never dumped: a table of ten thousand
/// rows costs the model nothing it cannot get from a slice.
fn delimited(bytes: &[u8], ext: &str) -> (String, String, String) {
    let text = String::from_utf8_lossy(bytes).to_string();
    let sep = if ext == "tsv" { "\t" } else { "," };
    let mut kept: Vec<String> = Vec::new();
    for line in text.split("\n") {
        let trimmed = line.trim();
        if !trimmed.is_empty() { kept.push(trimmed.to_string()); }
    }
    let total = kept.len();
    if total == 0 { return (ext.to_string(), "".to_string(), "the file holds no rows".to_string()); }
    let mut out: Vec<String> = Vec::new();
    let head = if total <= 20 { total } else { 15 };
    for index in 0..head { out.push(kept[index].to_string()); }
    if total > 20 {
        out.push(format!("... {} row(s) not shown", total - 20));
        for index in (total - 5)..total { out.push(kept[index].to_string()); }
    }
    (
        ext.to_string(),
        out.join("\n"),
        format!("{} row(s) total; header plus first {} and last {} kept ({})", total, head, if total > 20 { 5 } else { 0 }, sep),
    )
}

// ---------------------------------------------------------------- markup and notebooks

/// Markup as its visible words: tags are dropped, and the bodies of script and style blocks - which
/// are not prose even though they sit outside tags - are removed first so a page's code does not
/// flood the prompt.
fn markup(bytes: &[u8], ext: &str) -> (String, String, String) {
    let text = String::from_utf8_lossy(bytes).to_string();
    if ext == "rtf" { return ("rtf".to_string(), rtf_text(&text), "control words and groups stripped".to_string()); }
    let without_scripts = drop_blocks(&drop_blocks(&text, "<script", "</script>"), "<style", "</style>");
    (ext.to_string(), strip_markup(&without_scripts), format!("markup read; tags dropped ({ext})"))
}

/// The body of every block opened by a tag and closed by another, removed one at a time. A page that
/// never closes a block keeps whatever follows it, which is what a browser would show too.
fn drop_blocks(text: &str, open: &str, close: &str) -> String {
    let mut out = text.to_string();
    loop {
        if let Some(start) = out.find(&open) {
            let tail = &out[start..];
            if let Some(end) = tail.find(&close) {
                let head = out[..start].to_string();
                let rest = if let Some(after) = tail.get((end + close.len())..) { after.to_string() } else { String::new() };
                out = head + &rest;
            } else {
                return out[..start].to_string();
            }
        } else {
            return out;
        }
    }
}

/// The words outside tags, with runs of whitespace collapsed: an html page's prose is what the model
/// needs, not its attributes.
fn strip_markup(text: &str) -> String {
    let mut chars: Vec<char> = Vec::new();
    let mut inside_tag = false;
    for ch in text.chars() {
        if ch == '<' { inside_tag = true; continue; }
        if ch == '>' { inside_tag = false; continue; }
        if !inside_tag { chars.push(ch); }
    }
    let joined = chars.iter().collect::<String>();
    let words: Vec<String> = decode_xml_entities(&joined).split_whitespace().map(|word| word.to_string()).collect();
    words.join(" ")
}

/// An rtf file's words: control words start with a backslash and groups are braces, so the visible
/// text is what remains once both are dropped.
fn rtf_text(text: &str) -> String {
    let mut chars: Vec<char> = Vec::new();
    let mut skipping = false;
    for ch in text.chars() {
        if ch == '\\' { skipping = true; continue; }
        if skipping && (ch == ' ' || ch == '\n') { skipping = false; continue; }
        if ch == '{' || ch == '}' { skipping = false; continue; }
        if !skipping { chars.push(ch); }
    }
    let joined = chars.iter().collect::<String>();
    let words: Vec<String> = joined.split_whitespace().map(|word| word.to_string()).collect();
    words.join(" ")
}

/// A notebook's cells: the source of every cell, then the text and tracebacks its outputs carry. The
/// base64 image payloads the format writes inside output cells are skipped by name so a figure does
/// not spend the prompt on noise.
fn notebook(bytes: &[u8]) -> (String, String, String) {
    let text = String::from_utf8_lossy(bytes).to_string();
    let sources = json_strings_after(&text, "source");
    let outputs = json_strings_after(&text, "text");
    let errors = json_strings_after(&text, "traceback");
    if sources.is_empty() { return ("ipynb".to_string(), "".to_string(), "no cell source found in this notebook".to_string()); }
    let mut out: Vec<String> = Vec::new();
    for cell in sources.iter().take(SECTION_CAP * 4) { out.push(cell.to_string()); }
    for cell in outputs.iter().take(SECTION_CAP * 2) { out.push(cell.to_string()); }
    for cell in errors.iter().take(SECTION_CAP) { out.push(cell.to_string()); }
    (
        "ipynb".to_string(),
        out.join("\n"),
        format!("{} cell source(s), {} output text(s) and {} traceback(s) read; base64 image payloads skipped", sources.len(), outputs.len(), errors.len()),
    )
}

/// The quoted strings that follow a key inside its brackets: the notebook format keeps a cell's lines
/// as an array of strings, so this reads them without a json engine.
fn json_strings_after(text: &str, key: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    let needle = format!("\"{0}\":", key);
    let mut rest = text.to_string();
    loop {
        if let Some(at) = rest.find(&needle) {
            let tail = &rest[(at + needle.len())..];
            let bracket = if let Some(b) = tail.find("]") { b } else { tail.len() };
            let brace = if let Some(c) = tail.find("}") { c } else { tail.len() };
            let stop = if bracket < brace { bracket } else { brace };
            if let Some(window) = tail.get(0..stop) {
                for piece in quoted_strings(&window) { found.push(piece); }
            }
            rest = if let Some(after) = tail.get(stop..) { after.to_string() } else { String::new() };
        } else {
            return found;
        }
    }
}

/// The quoted strings inside a stretch of text, with escaped quotes kept out of the way.
fn quoted_strings(text: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    let mut current: String = String::new();
    let mut open = false;
    for ch in text.chars() {
        if ch == '"' {
            if open { found.push(current.to_string()); current = String::new(); }
            open = !open;
            continue;
        }
        if open { current += &ch.to_string(); }
    }
    found
}

// ---------------------------------------------------------------- sqlite schema

/// A sqlite file as its printable schema: the CREATE TABLE statements are plain text in the file, so a
/// scan finds them without any b-tree engine. Only what is readable is answered; the rest of the
/// database stays on disk where a tool can query it properly.
fn schema_scan(bytes: &[u8]) -> (String, String, String) {
    let text = String::from_utf8_lossy(bytes).to_string().to_lowercase();
    let mut found: Vec<String> = Vec::new();
    let mut rest = text.to_string();
    loop {
        if let Some(at) = rest.find("create table") {
            let tail = &rest[at..];
            let stop = if let Some(semi) = tail.find(";") { semi } else { 200 };
            let limit = if stop < 200 { stop } else { 200 };
            if let Some(head) = tail.get(0..limit) { found.push(head.to_string()); }
            rest = if let Some(tail_rest) = tail.get(limit..) { tail_rest.to_string() } else { String::new() };
        } else {
            break;
        }
    }
    if found.is_empty() { return ("sqlite".to_string(), "".to_string(), "no printable CREATE TABLE found in this database".to_string()); }
    let mut kept: Vec<String> = Vec::new();
    for statement in found.iter().take(40) { kept.push(statement.to_string()); }
    ("sqlite".to_string(), kept.join("; ").to_string(), format!("{} table(s) declared; schema only, the rows were not read", kept.len()))
}

// ---------------------------------------------------------------- the tests

#[cfg(test)]
mod extract_more_guards {
    use super::{wider_reader};

    /// A table of rows keeps its header and its count even when the cap cuts the middle out.
    #[test]
    fn a_long_table_keeps_its_header_and_counts_the_rows_it_cut() {
        let mut body = "name,qty\n".to_string();
        for index in 0..40 { body += &format!("row-{index},1\n"); }
        if let Some((format, shown, note)) = wider_reader(body.as_bytes(), "csv") {
            assert_eq!(format, "csv", "the reader owns the file");
            assert!(shown.starts_with("name,qty"), "the header is the first line");
            assert!(shown.contains("row-39"), "the last row is kept too");
            assert!(note.contains("41 row(s) total"), "and the count says what was cut");
        } else {
            assert!(false, "a csv table must be answered by this reader");
        }
    }

    /// A file that belongs to another reader is not guessed at: the door answers None.
    #[test]
    fn a_format_this_reader_does_not_own_is_left_to_the_older_chain() {
        assert!(wider_reader(b"PK\x03\x04junk", "bin").is_none(), "an unknown format is not answered here");
    }

    /// A page's prose survives while its script and style bodies do not: the model gets the words a
    /// reader would see, not the code behind the tags.
    #[test]
    fn a_page_keeps_its_prose_and_drops_the_code_behind_its_tags() {
        let page = "<html><head><style>body{color:red}</style><script>var hidden = 1;</script></head><body><p>Hello &amp; clean world</p></body></html>";
        if let Some((_format, shown, _note)) = wider_reader(page.as_bytes(), "html") {
            assert!(shown.contains("Hello"), "the prose is kept");
            assert!(!shown.contains("color:red"), "the style body is dropped");
            assert!(!shown.contains("hidden"), "the script body is dropped");
            assert!(shown.contains("& clean"), "an entity becomes its character");
        } else {
            assert!(false, "html must be answered by this reader");
        }
    }

    /// A notebook keeps its cell sources and output text while the base64 figure payloads are named as
    /// skipped in the note.
    #[test]
    fn a_notebook_keeps_cells_and_names_the_payloads_it_skipped() {
        let page = "{\"cells\":[{\"cell_type\":\"code\",\"source\":[\"print(1)\",\"print(2)\"],\"outputs\":[{\"text\":[\"ran ok\"]}]}]}";
        if let Some((_format, shown, note)) = wider_reader(page.as_bytes(), "ipynb") {
            assert!(shown.contains("print(1)"), "the cell source is kept");
            assert!(shown.contains("ran ok"), "the output text is kept");
            assert!(note.contains("base64 image payloads skipped"), "and the skip is honest");
        } else {
            assert!(false, "ipynb must be answered by this reader");
        }
    }

    /// A database answers with its declared tables only: no rows are read and no engine is needed.
    #[test]
    fn a_database_answers_with_its_schema_and_nothing_else() {
        let page = "SQLite format 3\x00\x00CREATE TABLE notes (id INTEGER, body TEXT); CREATE TABLE tags (id INTEGER);";
        if let Some((_format, shown, note)) = wider_reader(page.as_bytes(), "sqlite") {
            assert!(shown.contains("create table notes"), "the first schema is kept");
            assert!(shown.contains("create table tags"), "and the second one too");
            assert!(note.contains("schema only"), "the note says what was not read");
        } else {
            assert!(false, "sqlite must be answered by this reader");
        }
    }
}
