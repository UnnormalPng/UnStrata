//! The document reader's own tests: the formats MarkItDown would have answered with a sidecar, checked
//! against fixtures built here rather than against a file on disk, so the suite stays green on a machine
//! that has no documents next to it.

use super::*;

#[test]
fn a_delimited_file_becomes_an_aligned_markdown_table() {
    let body = "name,score\nAda,11\n\"Grace, L\",9\n";
    let report = convert_bytes(&body.as_bytes(), &"ledger.csv");
    match report {
        Some(found) => {
            assert!(found.text.contains("| name | score |"), "the header row is rendered as a pipe grid");
            assert!(found.text.contains("| --- | --- |"), "the separator row carries one dash group per column");
            assert!(found.text.contains("| Grace, L | 9 |"), "the quoting rule eats the quotes and the comma stays inside one cell");
            assert!(!found.truncated, "a short table is not cut");
        },
        None => assert!(false, "csv is a format this reader knows"),
    };
}

#[test]
fn a_short_row_is_padded_to_the_width_the_header_set() {
    let body = "a\tb\nc\td\ne";
    let report = convert_bytes(&body.as_bytes(), &"grid.tsv");
    match report {
        Some(found) => {
            assert!(found.text.contains("| c | d |"), "a full row renders whole");
            assert!(found.text.contains("| e |"), "the short row is rendered too");
            let lines: Vec<String> = found.text.split("\n").map(|line| line.to_string()).collect::<Vec<String>>();
            assert!(lines[3].contains("e"), "the last row keeps its cell");
        },
        None => assert!(false, "tsv is a format this reader knows"),
    };
}

#[test]
fn an_html_page_keeps_its_headings_and_tables_as_markdown() {
    let body = "<html><head><title>Ledger</title></head><body><nav><a href=\"/one\">One</a></nav><h2>References</h2><table><tr><td>Doe, A. (2024)</td></tr></table></body></html>";
    let report = convert_bytes(&body.as_bytes(), &"page.html");
    match report {
        Some(found) => {
            assert!(found.text.contains("## References"), "a heading stays a heading");
            assert!(found.text.contains("| Doe, A. (2024) |"), "a table row stays a pipe row");
            assert!(!found.text.contains("<table"), "no raw tag survives the conversion");
        },
        None => assert!(false, "html is a format this reader knows"),
    };
}

#[test]
fn a_plain_text_file_loses_only_its_bom_and_carriage_returns() {
    let mut bytes: Vec<u8> = [239u8, 187u8, 191u8].to_vec();
    let head = "# Title\r\nbody\r\n";
    for ch in head.as_bytes() { bytes.push(*ch); }
    let report = convert_bytes(&bytes, &"notes.md");
    match report {
        Some(found) => {
            assert!(found.text.starts_with("# Title"), "the byte-order mark is dropped");
            assert!(!found.text.contains("\r"), "line ends are normalised");
        },
        None => assert!(false, "markdown is a format this reader knows"),
    };
}

#[test]
fn an_unknown_format_is_refused_rather_than_answered_empty() {
    let body = "whatever bytes at all".to_string();
    let report = convert_bytes(&body.as_bytes(), &"notes.bin");
    assert!(report.is_none(), "a name with no known format gets no report, so the route can answer 422");
}

#[test]
fn a_file_named_like_an_office_document_that_is_not_one_gets_no_report() {
    let body = "this is not a zip archive at all".to_string();
    let report = convert_bytes(&body.as_bytes(), &"report.docx");
    assert!(report.is_none(), "the office walk refuses bytes that are not an archive");
}

#[test]
fn a_document_longer_than_the_character_cap_says_it_was_cut() {
    let mut letters: String = "".to_string();
    for _at in 0usize..(DOCS_TEXT_CAP + 4_000usize) { letters += "a"; }
    let report = convert_bytes(&letters.as_bytes(), &"long.txt");
    match report {
        Some(found) => {
            assert!(found.truncated, "the cut is reported, not hidden");
            assert!(found.text.chars().count() == DOCS_TEXT_CAP, "the body stops exactly at the cap");
            let notes = found.notes.join(", ");
            assert!(notes.contains("cut"), "a note names where the cut happened");
        },
        None => assert!(false, "text is a format this reader knows"),
    };
}

#[test]
fn a_stream_that_inflates_past_the_cap_is_rejected_not_truncated() {
    use std::io::Write;
    // A stream that inflates just past DOCS_STREAM_CAP: compress it so the payload is tiny but the
    // inflated size exceeds the ceiling, then confirm the reader rejects it instead of allocating.
    let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    let big = vec![0u8; DOCS_STREAM_CAP + 1024usize];
    encoder.write_all(&big).expect("deflate the oversized stream");
    let payload = encoder.finish().expect("the deflate stream must close");
    assert!(inflate(&payload).is_none(), "a stream past the ceiling is rejected, not truncated");
}

#[test]
fn a_stream_at_or_under_the_cap_is_inflated() {
    use std::io::Write;
    // A stream that inflates to exactly the ceiling is kept whole; the cap is a ceiling, not a floor.
    let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    let body = vec![0u8; DOCS_STREAM_CAP];
    encoder.write_all(&body).expect("deflate the stream");
    let payload = encoder.finish().expect("the deflate stream must close");
    assert_eq!(inflate(&payload).map(|s| s.len()), Some(DOCS_STREAM_CAP), "a stream at the ceiling is accepted");
}

#[test]
fn a_pdf_page_is_read_from_its_tj_runs_and_its_kerning_arrays() {
    let fixture = pdf_fixture();
    let report = convert_bytes(&fixture, &"quarterly.pdf");
    match report {
        Some(found) => {
            assert!(found.text.contains("Quarterly"), "a literal Tj run is read");
            assert!(found.text.contains("Sales"), "the first piece of a TJ array is read");
            assert!(found.text.contains("up"), "the second piece of the same array is read too");
            assert!(found.title.contains("Quarterly report"), "the declared title is carried out");
        },
        None => assert!(false, "this pdf has text on its pages, so it must answer with a report"),
    };
}

#[test]
fn hex_text_is_mapped_through_the_tounicode_table_before_it_is_emitted() {
    let fixture = pdf_fixture();
    let report = convert_bytes(&fixture, &"quarterly.pdf");
    match report {
        Some(found) => {
            assert!(found.text.contains("QR"), "the two CIDs come out as the code points their map names");
        },
        None => assert!(false, "this pdf has text on its pages, so it must answer with a report"),
    };
}

#[test]
fn a_cmap_stream_is_not_walked_as_if_it_were_a_page() {
    let fixture = pdf_fixture();
    let pages = pdf_pages(&fixture);
    assert!(pages.len() == 1usize, "one content stream and one map stream leave exactly one page");
    for at in 0usize..pages.len() {
        assert!(!pages[at].contains("begincmapping"), "a character map is read as a map, never as text");
    }
}

#[test]
fn a_pdf_with_no_text_at_all_gets_no_report() {
    let body = "%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n".to_string();
    let report = convert_bytes(&body.as_bytes(), &"empty.pdf");
    assert!(report.is_none(), "a page with no text is refused rather than answered as an empty document");
}

/// One uncompressed PDF: a content stream with a literal run, a TJ kerning array and hex CIDs, plus a
/// ToUnicode map that names two of them. Nothing here needs a font program to be valid for this reader.
fn pdf_fixture() -> Vec<u8> {
    let lines: Vec<String> = [
        "%PDF-1.4".to_string(),
        "1 0 obj << /Type /Catalog >> endobj".to_string(),
        "2 0 obj << /Title (Quarterly report) >> endobj".to_string(),
        "3 0 obj << /Length 96 >>".to_string(),
        "stream".to_string(),
        "BT".to_string(),
        "/F1 10 Tf".to_string(),
        "(Quarterly ) Tj".to_string(),
        "[ (Sales) -200 ( up) ] TJ".to_string(),
        "<0042 0043> Tj".to_string(),
        "ET".to_string(),
        "endstream".to_string(),
        "endobj".to_string(),
        "4 0 obj << /ToUnicode 5 0 obj >> endobj".to_string(),
        "5 0 obj << /Length 80 >>".to_string(),
        "stream".to_string(),
        "begincmap".to_string(),
        "begincmapping".to_string(),
        "<0042> <0051>".to_string(),
        "<0043> <0052>".to_string(),
        "endcmapping".to_string(),
        "endcmap".to_string(),
        "endstream".to_string(),
        "endobj".to_string(),
    ].to_vec();
    return join_lines(&lines).as_bytes().to_vec();
}

/// A store-only archive: the walk this door shares with the attachment extractor reads names, lengths
/// and offsets, not the checksum, so a fixture can carry the bytes it claims without a deflate pass.
fn office_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut file: Vec<u8> = Vec::new();
    let mut directory: Vec<u8> = Vec::new();
    for (name, raw) in entries {
        let offset = file.len() as u32;
        file.extend_from_slice(b"PK\x03\x04");
        file.extend_from_slice(&20u16.to_le_bytes());
        file.extend_from_slice(&0u16.to_le_bytes());
        file.extend_from_slice(&0u16.to_le_bytes());
        file.extend_from_slice(&0u16.to_le_bytes());
        file.extend_from_slice(&0u16.to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        file.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        file.extend_from_slice(&(name.len() as u16).to_le_bytes());
        file.extend_from_slice(&0u16.to_le_bytes());
        file.extend_from_slice(name.as_bytes());
        file.extend_from_slice(raw);

        directory.extend_from_slice(b"PK\x01\x02");
        directory.extend_from_slice(&20u16.to_le_bytes());
        directory.extend_from_slice(&20u16.to_le_bytes());
        directory.extend_from_slice(&0u16.to_le_bytes());
        directory.extend_from_slice(&0u16.to_le_bytes());
        directory.extend_from_slice(&0u16.to_le_bytes());
        directory.extend_from_slice(&0u16.to_le_bytes());
        directory.extend_from_slice(&0u32.to_le_bytes());
        directory.extend_from_slice(&(raw.len() as u32).to_le_bytes());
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
    return file;
}

#[test]
fn a_real_docx_converts_through_this_door_and_not_only_through_the_attachment_route() {
    let document = "<w:document><w:body><w:p><w:r><w:t>Gate F live stand</w:t></w:r></w:p><w:p><w:r><w:t>DOCX text read by the native converter</w:t></w:r></w:p></w:body></w:document>".to_string();
    let bytes = office_zip(&[
        ("word/document.xml", document.as_bytes()),
    ]);
    let report = convert_bytes(&bytes, &"report.docx");
    match report {
        Some(found) => {
            assert_eq!("docx".to_string(), found.kind, "the archive answers as the format its name claims");
            assert!(found.text.contains("Gate F live stand"), "the first paragraph is read");
            assert!(found.text.contains("DOCX text read by the native converter"), "the second paragraph follows on its own line");
            // WHY the title stays empty: first_heading_of answers a markdown body, whose first line is
            // "# Title"; a DOCX paragraph carries no such marker, so the route reports no heading rather
            // than inventing one from a sentence.
            assert_eq!("", found.title, "a paragraph is not a heading, so nothing is invented");
            let notes = found.notes.join(", ");
            assert!(notes.contains("paragraphs joined by newlines"), "the note names how the body was rebuilt");
        },
        None => assert!(false, "a docx archive that carries its document part is a format this door knows"),
    };
}

#[test]
fn a_real_xlsx_converts_through_this_door_with_its_cells_still_aligned() {
    let shared = "<sharedStrings><si><t>Gate</t></si><si><t>F live</t></si><si><t>XLSX</t></si><si><t>cells read</t></si></sharedStrings>".to_string();
    let sheet = "<worksheet><row><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"B1\" t=\"s\"><v>1</v></c></row><row><c r=\"A2\" t=\"s\"><v>2</v></c><c r=\"B2\" t=\"s\"><v>3</v></c></row></worksheet>".to_string();
    let bytes = office_zip(&[
        ("xl/sharedStrings.xml", shared.as_bytes()),
        ("xl/worksheets/sheet1.xml", sheet.as_bytes()),
    ]);
    let report = convert_bytes(&bytes, &"table.xlsx");
    match report {
        Some(found) => {
            assert_eq!("xlsx".to_string(), found.kind, "the workbook answers as the format its name claims");
            assert!(found.text.contains("Gate\tF live"), "the shared strings resolve into one tab-separated row");
            assert!(found.text.contains("XLSX\tcells read"), "the second row keeps its two cells apart");
            let notes = found.notes.join(", ");
            assert!(notes.contains("sheet1.xml read"), "the note names the part that was opened");
        },
        None => assert!(false, "a workbook that carries a worksheet is a format this door knows"),
    };
}
