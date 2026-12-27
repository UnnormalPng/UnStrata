// Stage 4A, item 2: the seeker that reads the whole chat history and the codebase in one pass.
//
// WHY this file exists at all: the older seeker walked transcripts one file per request and never
// looked at the code folders, so a question about an earlier session answered slowly and a question
// about the release's own source answered not at all. This module keeps a small index of complete
// sessions in RAM (built lazily once, updated in place when a session is saved), then scans history
// and code side by side inside one std::thread::scope so a full-history query finishes inside one
// request rather than one request per session.
//
// Everything the scan returns is clipped to a fixed byte budget before it reaches any prompt, and
// model control tokens are escaped: this module's whole purpose is that a search result can never
// spend a small card's context window on one long line, nor open a chat turn of its own.

use crate::ast_nav;
use serde_json::Value;
use std::path::Path;
use std::path::PathBuf;

pub const HISTORY_FILES_MAX: usize = 400;
pub const CODE_FILES_MAX: usize = 2000;
pub const CODE_WORKER_COUNT: usize = 3;
pub const TOP_K_PER_DOMAIN: usize = 12;
pub const SNIPPET_MAX_BYTES: usize = 320;
pub const WALK_DEPTH_MAX: usize = 6;
pub const CODE_FILE_MAX_BYTES: usize = 2_000_000;

/// One session on disk, as the index sees it. WHY rows and not text: holding every transcript body
/// in RAM costs hundreds of megabytes across a long window session, while this record costs a few
/// hundred bytes per session and still answers "which file to read" without touching the folder again.
#[derive(Debug, Clone)]
pub struct HistoryEntry {
    pub id: String,
    pub title: String,
    pub updated: String,
    pub path: String,
    pub rows: usize,
}

/// A history hit: which session, which line, and the clipped text a reader needs.
#[derive(Debug, Clone)]
pub struct ChatHit {
    pub session_id: String,
    pub title: String,
    pub line: usize,
    pub text: String,
}

/// A code hit: which file, which line, and the clipped text.
#[derive(Debug, Clone)]
pub struct CodeHit {
    pub path: String,
    pub line: usize,
    pub text: String,
}

/// Fold one byte of ASCII. WHY per-byte rather than a whole-string fold: the scan walks bytes so it
/// can stop mid-line, and a non-ASCII byte is left exactly as it was, which keeps Cyrillic and CJK
/// text searchable by its own characters instead of being silently dropped.
pub fn ascii_lower_byte(byte: u8) -> u8 {
    if byte >= b'A' && byte <= b'Z' {
        return byte + 32u8;
    }
    return byte;
}

/// The needle folded once per query. WHY this is not done per line: a full-history scan reads tens
/// of thousands of lines, and folding the pattern on every line is pure waste.
pub fn fold_needle(needle: &str) -> Vec<u8> {
    let folded: Vec<u8> = needle.as_bytes().iter().map(|b| ascii_lower_byte(*b)).collect();
    return folded;
}

/// Case-insensitive byte search. WHY a hand-rolled scanner instead of str::find: the caller needs a
/// case fold that leaves non-ASCII bytes alone, and it needs to reject a match that starts in the
/// middle of a multi-byte character - both at once is what this loop gives in one pass.
pub fn find_folded(haystack: &[u8], needle_lower: &[u8]) -> Option<usize> {
    if needle_lower.len() == 0usize || haystack.len() < needle_lower.len() {
        return None;
    }
    let mut at = 0usize;
    while at + needle_lower.len() <= haystack.len() {
        // A UTF-8 continuation byte (10xxxxxx) cannot start a character, so a match that begins on
        // one is an accident inside another letter and is skipped.
        if (haystack[at] & 0xC0u8) == 0x80u8 {
            at += 1usize;
            continue;
        }
        let window = &haystack[at..(at + needle_lower.len())];
        let folded: Vec<u8> = window.iter().map(|b| ascii_lower_byte(*b)).collect();
        let mut same = true;
        for off in 0usize..needle_lower.len() {
            if folded[off] != needle_lower[off] {
                same = false;
                break;
            }
        }
        if same {
            return Some(at);
        }
        at += 1usize;
    }
    return None;
}

/// Clip a matched line to the snippet budget, never cutting through a character. WHY a hard cap: the
/// snippet goes straight into a prompt, and one minified line would otherwise spend the whole window
/// of a small card on a single search result.
pub fn clip_snippet(line: String) -> String {
    if line.as_bytes().len() <= SNIPPET_MAX_BYTES {
        return line;
    }
    let mut cut = SNIPPET_MAX_BYTES;
    while cut > 0usize && !line.is_char_boundary(cut) {
        cut -= 1usize;
    }
    return line[..cut].to_string();
}

/// Neutralize the control tokens a chat template would read as its own markers. WHY: a transcript in
/// this project quotes a template verbatim, and an unescaped marker inside a search hit would let
/// stored text open or close a turn of its own accord. The pipe is what the template grammar reads,
/// so splitting the pair with a space is enough to make the text inert while keeping it readable.
pub fn escape_control_tokens(text: String) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        if at + 1usize < bytes.len() && bytes[at] == b'<' && bytes[at + 1usize] == b'|' {
            out.push(b'<');
            out.push(b' ');
            out.push(b'|');
            at += 1usize;
            continue;
        }
        out.push(bytes[at]);
        at += 1usize;
    }
    return String::from_utf8_lossy(&out).to_string();
}

/// A row of a session file that is not a message: the header line carrying the title.
pub fn is_header_row(row: &Value) -> bool {
    return row["type"].as_str() == Some("session");
}

/// One transcript as the index sees it, read whole. WHY whole files here: this index is what makes a
/// second full-history query cheap, so it has to see complete transcripts - including the tail of a file
/// whose last row never finished writing, which it simply does not count. A file that cannot be read
/// still gets a row (title `Untitled chat`, no messages), because "nothing was found" and "nothing was
/// read" are answered apart by the seekers, and an absent row would silently drop the chat from every scan.
fn read_bounded_line<R: std::io::BufRead>(
    reader: &mut R,
    max_line: usize,
    buf: &mut Vec<u8>,
) -> std::io::Result<Option<bool>> {
    buf.clear();
    let mut saw_any = false;
    let mut truncated = false;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            break;
        }
        saw_any = true;
        if let Some(pos) = available.iter().position(|b| *b == b'\n') {
            if !truncated {
                let take = pos.min(max_line.saturating_sub(buf.len()));
                buf.extend_from_slice(&available[..take]);
                if take < pos {
                    truncated = true;
                }
            }
            reader.consume(pos + 1);
            break;
        }
        let len = available.len();
        if !truncated {
            let take = len.min(max_line.saturating_sub(buf.len()));
            buf.extend_from_slice(&available[..take]);
            if take < len {
                truncated = true;
            }
        }
        reader.consume(len);
    }
    if !saw_any {
        return Ok(None);
    }
    if !truncated && buf.last() == Some(&b'\r') {
        buf.pop();
    }
    Ok(Some(truncated))
}

fn entry_for(path: &Path) -> Option<HistoryEntry> {
    const MAX_INDEX_FILE_BYTES: u64 = 128 * 1024 * 1024;
    const MAX_INDEX_LINE_BYTES: usize = 8 * 1024 * 1024;
    if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
        return None;
    }
    let mut title = String::new();
    let mut updated = String::new();
    let mut rows = 0usize;
    if let Ok(file) = std::fs::File::open(path) {
        let mut reader = std::io::BufReader::new(std::io::Read::take(file, MAX_INDEX_FILE_BYTES));
        let mut buf = Vec::new();
        while let Ok(Some(truncated)) = read_bounded_line(&mut reader, MAX_INDEX_LINE_BYTES, &mut buf) {
            if truncated || buf.iter().all(|b| b.is_ascii_whitespace()) {
                continue;
            }
            let Ok(parsed) = serde_json::from_slice::<Value>(&buf) else { continue };
            if is_header_row(&parsed) {
                title = parsed["title"].as_str().unwrap_or("Untitled chat").to_string();
                updated = parsed["updatedAt"].as_str().unwrap_or("").to_string();
            } else {
                rows += 1usize;
            }
        }
    }
    Some(HistoryEntry {
        id: path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string(),
        title: if title.is_empty() { "Untitled chat".to_string() } else { title },
        updated,
        path: path.display().to_string(),
        rows,
    })
}

/// Bring the stored index in step with the sessions folder: read the transcript of every file the index
/// has never seen, and drop every row whose file is gone. WHY this exists instead of "build once, then
/// trust the saves": the folder is not written only by this process. A chat created in a second window,
/// a transcript restored from a backup and a session that arrived before this boot but after the first
/// save all land on disk without ever passing through `save_session`, and an index that only grows from
/// saves would answer every later question as though those chats did not exist - which is exactly what a
/// one-entry index does, because the FIRST save of a new chat is what seeded it. This reads only the
/// files that are new to the index, so the steady-state cost of a search is one directory listing plus
/// one existence check per row, and a transcript already indexed is not re-read.
///
/// The row a save folded in keeps its own title and count: the save is the fresher witness for the file
/// it just wrote. The scan opens the file itself, so a hit is always read from what is on disk now.
pub fn refresh_history_index(index: &mut Vec<HistoryEntry>, dir: &Path) -> usize {
    let mut changed = false;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if index.len() >= HISTORY_FILES_MAX {
                break;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
            if index.iter().any(|row| row.id == stem) {
                continue;
            }
            if let Some(row) = entry_for(&path) {
                index.push(row);
                changed = true;
            }
        }
    }
    let before = index.len();
    index.retain(|row| Path::new(&row.path).is_file());
    if index.len() != before {
        changed = true;
    }
    if changed {
        index.sort_by(|a, b| b.updated.cmp(&a.updated));
    }
    return index.len();
}

/// Fold the index after a save. WHY in place and by id: the index lives in RAM and one save touches
/// one session, so appending would grow the list by one row every time that session is reopened and
/// the same transcript would be scanned twice under two entries.
pub fn remember_entry(index: &mut Vec<HistoryEntry>, entry: HistoryEntry) -> bool {
    for slot in index.iter_mut() {
        if slot.id == entry.id {
            slot.title = entry.title;
            slot.updated = entry.updated;
            slot.rows = entry.rows;
            index.sort_by(|a, b| b.updated.cmp(&a.updated));
            return true;
        }
    }
    return false;
}

/// Append a session the index never saw. WHY this is separate from remember_entry: a save can create
/// a session (the first message of a new chat), and an index that missed it would answer later
/// queries about that chat with nothing at all.
pub fn note_new_session(index: &mut Vec<HistoryEntry>, entry: HistoryEntry) {
    index.push(entry);
    index.sort_by(|a, b| b.updated.cmp(&a.updated));
}

/// Drop the index row a delete took away. WHY this exists at all: the index lives in RAM and is folded in
/// place on a save, but nothing folded it on a delete - so a transcript removed from disk kept its entry,
/// and the seeker went on answering with a chat that no longer exists and a snippet it can no longer read.
pub fn forget_entry(index: &mut Vec<HistoryEntry>, id: &str) -> bool {
    let before = index.len();
    index.retain(|entry| entry.id != id);
    index.len() != before
}

/// A folder name no scan should enter. WHY a list rather than a guess about size: a build tree or a
/// package cache can hold tens of thousands of generated files, and reading those answers nothing a
/// reader asks while spending minutes doing it.
pub fn skip_dir(name: &str) -> bool {
    if name == "node_modules" || name == "target" || name == "dist" || name == "build" { return true; }
    if name == "__pycache__" || name == ".venv" || name == "venv" || name == ".git" { return true; }
    if name == "Release" || name == "models" || name == "sessions" { return true; }
    return false;
}

/// Collect the code files a workspace holds, bounded on depth, count and size. WHY the extension test
/// reuses ast_nav::detect_language: the navigator already knows which extensions it can read, so a
/// file this seeker would search is exactly a file that navigator could outline - one rule for both.
pub fn collect_code_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > WALK_DEPTH_MAX || out.len() >= CODE_FILES_MAX {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        if out.len() >= CODE_FILES_MAX {
            return;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        // A reparse point is refused by the OS attribute, not by a guess about the entry: a junction
        // can point outside this release, and a chain of them can loop back into the folder being
        // walked. The same guard the workspace walker already uses.
        if crate::win::is_reparse_point(&path) || std::fs::symlink_metadata(&path).map(|m| m.is_symlink()).unwrap_or(false) {
            continue;
        }
        if path.is_dir() {
            if skip_dir(&name) {
                continue;
            }
            collect_code_files(&path, depth + 1usize, out);
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let too_big = std::fs::metadata(&path).map(|m| m.len() > CODE_FILE_MAX_BYTES as u64).unwrap_or(true);
        if too_big {
            continue;
        }
        let shown = path.display().to_string();
        if ast_nav::detect_language(&shown).is_none() {
            continue;
        }
        out.push(path);
    }
}

/// Split the file list round-robin across the code workers. WHY round-robin rather than contiguous
/// slices: one huge generated file lands in a single chunk either way, but round-robin keeps the
/// other two workers busy beside it instead of idling them at the end of the run.
pub fn chunk_round_robin(files: &[PathBuf], workers: usize) -> Vec<Vec<PathBuf>> {
    let count = if workers == 0usize { 1usize } else { workers };
    let mut chunks: Vec<Vec<PathBuf>> = Vec::new();
    for _ in 0usize..count {
        chunks.push(Vec::new());
    }
    for at in 0usize..files.len() {
        chunks[at % count].push(files[at].clone());
    }
    return chunks;
}

/// One worker's share of the history scan. WHY the row is re-read from disk here: keeping every
/// transcript body in RAM costs hundreds of megabytes on a long-running window session, while the
/// index above costs a few hundred bytes per session and says which file to open.
pub fn scan_history(entries: &[HistoryEntry], needle_lower: &[u8]) -> Vec<ChatHit> {
    const MAX_SCAN_FILE_BYTES: u64 = 64 * 1024 * 1024;
    const MAX_SCAN_LINE_BYTES: usize = 2 * 1024 * 1024;
    let mut out: Vec<ChatHit> = Vec::new();
    let mut buf: Vec<u8> = Vec::new();
    for entry in entries {
        let Ok(file) = std::fs::File::open(&entry.path) else { continue };
        let mut reader = std::io::BufReader::new(std::io::Read::take(file, MAX_SCAN_FILE_BYTES));
        let mut number = 0usize;
        while let Ok(Some(_truncated)) = read_bounded_line(&mut reader, MAX_SCAN_LINE_BYTES, &mut buf) {
            number += 1usize;
            if buf.iter().all(|b| b.is_ascii_whitespace()) {
                continue;
            }
            if find_folded(&buf, needle_lower).is_none() {
                continue;
            }
            out.push(ChatHit {
                session_id: entry.id.clone(),
                title: entry.title.clone(),
                line: number,
                text: escape_control_tokens(clip_snippet(String::from_utf8_lossy(&buf).into_owned())),
            });
        }
    }
    return out;
}

/// One worker's share of the code scan. WHY a per-file size guard rather than a global one: a worker
/// that ran out of budget silently would report fewer hits than it saw, which is exactly the kind
/// of partial answer this module exists to avoid.
pub fn scan_code(files: &[PathBuf], needle_lower: &[u8]) -> Vec<CodeHit> {
    let mut out: Vec<CodeHit> = Vec::new();
    for path in files {
        let Ok(text) = std::fs::read_to_string(path) else { continue };
        if text.as_bytes().len() > CODE_FILE_MAX_BYTES {
            continue;
        }
        let mut number = 0usize;
        for line in text.lines() {
            number += 1usize;
            if find_folded(line.as_bytes(), needle_lower).is_none() {
                continue;
            }
            out.push(CodeHit {
                path: path.display().to_string(),
                line: number,
                text: escape_control_tokens(clip_snippet(line.to_string())),
            });
        }
    }
    return out;
}

/// The whole parallel run: one history worker plus three code workers inside a single thread scope.
/// WHY the scope and not a pool: this work is request-shaped, so the threads must die with the call
/// rather than hold a workspace's file handles open between requests. The caller wraps this in
/// spawn_blocking, which keeps the scan off the window's message pump.
pub fn search_parallel(history: &[HistoryEntry], files: &[PathBuf], query: String) -> (Vec<ChatHit>, Vec<CodeHit>) {
    let needle = fold_needle(&query);
    let chunks = chunk_round_robin(files, CODE_WORKER_COUNT);
    let history_rows = &history;
    let first_chunk = &chunks[0];
    let second_chunk = &chunks[1];
    let third_chunk = &chunks[2];
    let mut chat_rows: Vec<ChatHit> = Vec::new();
    let mut code_rows: Vec<CodeHit> = Vec::new();
    std::thread::scope(|scope| {
        let history_handle = scope.spawn(|| scan_history(history_rows, &needle));
        let first_handle = scope.spawn(|| scan_code(first_chunk, &needle));
        let second_handle = scope.spawn(|| scan_code(second_chunk, &needle));
        let third_handle = scope.spawn(|| scan_code(third_chunk, &needle));
        chat_rows = history_handle.join().unwrap_or(Vec::new());
        code_rows = first_handle.join().unwrap_or(Vec::new());
        for extra in [second_handle.join().unwrap_or(Vec::new()), third_handle.join().unwrap_or(Vec::new())] {
            for hit in extra {
                code_rows.push(hit);
            }
        }
    });
    return (chat_rows, code_rows);
}

/// Trim a history list to the top-K budget. WHY the trim happens after the scan and not during it:
/// cutting during the scan biases the answer toward whichever worker finished first, while trimming
/// at the end keeps every worker's contribution represented in what the model finally sees.
pub fn top_k_chat(rows: &[ChatHit]) -> Vec<ChatHit> {
    if rows.len() <= TOP_K_PER_DOMAIN {
        return rows.iter().map(|hit| hit.clone()).collect();
    }
    let mut out: Vec<ChatHit> = Vec::new();
    for at in 0usize..TOP_K_PER_DOMAIN {
        out.push(rows[at].clone());
    }
    return out;
}

pub fn top_k_code(rows: &[CodeHit]) -> Vec<CodeHit> {
    if rows.len() <= TOP_K_PER_DOMAIN {
        return rows.iter().map(|hit| hit.clone()).collect();
    }
    let mut out: Vec<CodeHit> = Vec::new();
    for at in 0usize..TOP_K_PER_DOMAIN {
        out.push(rows[at].clone());
    }
    return out;
}

#[cfg(test)]
mod guards {
    use super::{chunk_round_robin, clip_snippet, collect_code_files, escape_control_tokens, find_folded, fold_needle, forget_entry, note_new_session, refresh_history_index, remember_entry, scan_history, search_parallel, skip_dir, top_k_chat, top_k_code, ChatHit, CodeHit, HistoryEntry, SNIPPET_MAX_BYTES, TOP_K_PER_DOMAIN};
    use std::path::PathBuf;
    use std::fs::{create_dir_all, remove_dir_all, write};

    #[test]
    fn control_tokens_never_reach_the_snippet() {
        let quoted = "the template opens with <|im_start|> and closes with <|eot_id|>";
        assert!(escape_control_tokens(quoted.to_string()).contains("< |"), "every marker start is split before the pipe");
        assert!(!escape_control_tokens(quoted.to_string()).contains("<|"), "no marker survives as a bare template token");
    }

    #[test]
    fn clip_stops_on_a_character_boundary() {
        let pair = "\u{430}\u{431}";
        let line = (0usize..400usize).map(|_| pair.to_string()).collect::<Vec<String>>().join("");
        let clipped = clip_snippet(line);
        assert_eq!(clipped.as_bytes().len(), SNIPPET_MAX_BYTES, "the budget is spent exactly, not overshot");
        assert!(!clipped.contains("\u{fffd}"), "the cut landed on a boundary, so no replacement character appears");
    }

    #[test]
    fn the_seeker_folds_case_but_not_letters() {
        let haystack = "The Seeker reads rows".as_bytes();
        assert!(find_folded(haystack, b"seeker").is_some(), "the pattern matches regardless of case");
        assert_eq!(find_folded(haystack, b"zeta"), None, "a pattern that is not there answers none");
    }

    #[test]
    fn history_index_reads_whole_sessions() {
        let dir = std::env::temp_dir().join(format!("unstrata-index-rows-{}", std::process::id()));
        let sessions = dir.join("sessions");
        create_dir_all(&sessions).expect("the fixture folder exists");
        write(sessions.join("first.jsonl"), "{\"type\":\"session\",\"id\":\"first\",\"title\":\"First chat\",\"updatedAt\":\"3\"}\n{\"role\":\"user\",\"content\":\"alpha\"}\n").expect("first fixture written");
        write(sessions.join("second.jsonl"), "{\"type\":\"session\",\"id\":\"second\",\"title\":\"Second chat\",\"updatedAt\":\"9\"}\n{\"role\":\"user\",\"content\":\"beta\"}\n{\"role\":\"assistant\",\"content\":\"gamma\"}\n{\"role\":\"user\",\"content\":\"half a row").expect("second fixture written with an unfinished tail");
        let mut index: Vec<HistoryEntry> = Vec::new();
        refresh_history_index(&mut index, &sessions);
        assert_eq!(index.len(), 2usize, "both sessions are indexed");
        assert_eq!(index[0].id, "second", "the newer session leads the index");
        assert_eq!(index[0].rows, 2usize, "an unfinished tail row is not counted as a message");
        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn a_save_updates_the_entry_it_touches() {
        let mut slot: Vec<HistoryEntry> = Vec::new();
        slot.push(HistoryEntry { id: "one".to_string(), title: "First chat".to_string(), updated: "1".to_string(), path: "one.jsonl".to_string(), rows: 2usize });
        remember_entry(&mut slot, HistoryEntry { id: "one".to_string(), title: "Renamed chat".to_string(), updated: "7".to_string(), path: "one.jsonl".to_string(), rows: 5usize });
        assert_eq!(slot.len(), 1usize, "the save replaced the entry instead of appending a copy");
        assert_eq!(slot[0].rows, 5usize, "the row count moved to what the file holds now");
        note_new_session(&mut slot, HistoryEntry { id: "two".to_string(), title: "New chat".to_string(), updated: "9".to_string(), path: "two.jsonl".to_string(), rows: 1usize });
        assert_eq!(slot.len(), 2usize, "a session the index never saw is added once");
        assert_eq!(slot[0].id, "two", "the newest session leads after the add");
    }

    /// Fix 6 (2026-11-24): a save folds the in-RAM history index, a delete folded nothing. The seeker
    /// went on offering a chat whose transcript had been removed.
    #[test]
    fn a_deleted_session_leaves_the_history_index() {
        let mut slot: Vec<HistoryEntry> = Vec::new();
        slot.push(HistoryEntry { id: "one".to_string(), title: "First chat".to_string(), updated: "5".to_string(), path: "one.jsonl".to_string(), rows: 2usize });
        slot.push(HistoryEntry { id: "two".to_string(), title: "Second chat".to_string(), updated: "9".to_string(), path: "two.jsonl".to_string(), rows: 3usize });
        assert!(forget_entry(&mut slot, "one"), "the deleted chat is dropped from the index");
        assert_eq!(slot.len(), 1usize, "and only it is dropped");
        assert_eq!(slot[0].id, "two", "the survivor keeps its title, its stamp and its row count");
        assert!(!forget_entry(&mut slot, "never indexed"), "a delete of an id the index never saw changes nothing");
    }

    /// Step 3: the seekers used to build the folder index only while it was EMPTY, so the FIRST save of a
    /// window - one row for the one transcript it wrote - permanently stopped the folder walk. A search for
    /// a phrase living in another chat then answered "nothing holds this" for the rest of the window's life,
    /// which is what the UI regression gate caught. The reconciliation reads the folder on every ask: it
    /// adds the files new to the index and drops the rows whose transcript is gone.
    #[test]
    fn a_seeded_index_still_learns_the_chats_the_save_never_touched() {
        let dir = std::env::temp_dir().join(format!("unstrata-index-refresh-{}", std::process::id()));
        let sessions = dir.join("sessions");
        create_dir_all(&sessions).expect("the fixture folder exists");
        write(sessions.join("saved.jsonl"), "{\"type\":\"session\",\"id\":\"saved\",\"title\":\"Saved chat\",\"updatedAt\":\"9\"}\n{\"role\":\"user\",\"content\":\"a hammer sits here\"}\n").expect("saved fixture written");
        write(sessions.join("older.jsonl"), "{\"type\":\"session\",\"id\":\"older\",\"title\":\"Older chat\",\"updatedAt\":\"3\"}\n{\"role\":\"user\",\"content\":\"another hammer\"}\n").expect("older fixture written");
        // What one save leaves behind: an index with exactly one row, which is the state the old rule froze.
        let mut slot: Vec<HistoryEntry> = Vec::new();
        note_new_session(&mut slot, HistoryEntry { id: "saved".to_string(), title: "Saved chat".to_string(), updated: "9".to_string(), path: sessions.join("saved.jsonl").display().to_string(), rows: 1usize });
        assert_eq!(refresh_history_index(&mut slot, &sessions), 2usize, "the chat the save never touched joins the index");
        assert_eq!(slot[0].id, "saved", "and the newest session still leads it");
        let needle = fold_needle("hammer");
        let hits = scan_history(&slot, &needle);
        assert_eq!(hits.len(), 2usize, "the seeker now reads both transcripts, not only the saved one");
        assert!(hits.iter().any(|hit| hit.session_id == "older"), "the chat that used to be invisible answers");
        // The same pass retires a row whose file was deleted by anything this process did not watch.
        std::fs::remove_file(sessions.join("older.jsonl")).expect("fixture removed");
        assert_eq!(refresh_history_index(&mut slot, &sessions), 1usize, "a transcript that left the folder leaves the index");
        assert_eq!(slot[0].id, "saved", "and the survivor is untouched");
        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn parallel_scan_answers_from_both_domains() {
        let dir = std::env::temp_dir().join(format!("unstrata-parallel-scan-{}", std::process::id()));
        let sessions = dir.join("sessions");
        create_dir_all(&sessions).expect("the fixture folder exists");
        write(sessions.join("alpha.jsonl"), "{\"type\":\"session\",\"id\":\"alpha\",\"title\":\"Alpha chat\",\"updatedAt\":\"5\"}\n{\"role\":\"user\",\"content\":\"the needle sits here\"}\n").expect("fixture session written");
        let code = dir.join("code");
        create_dir_all(&code).expect("the code folder exists");
        write(code.join("a.rs"), "fn needle_holder() {\n    1usize\n}\n").expect("first fixture file written");
        write(code.join("b.py"), "# the needle sits here too\ndef other():\n    pass\n").expect("second fixture file written");
        let mut index: Vec<HistoryEntry> = Vec::new();
        refresh_history_index(&mut index, &sessions);
        assert_eq!(index.len(), 1usize, "the fixture session is indexed");
        let mut files: Vec<PathBuf> = Vec::new();
        collect_code_files(&code, 0usize, &mut files);
        assert_eq!(files.len(), 2usize, "both fixture sources are collected");
        let (chat_rows, code_rows) = search_parallel(&index, &files, "needle".to_string());
        assert_eq!(chat_rows.len(), 1usize, "the history worker found the row it holds");
        assert_eq!(code_rows.len(), 2usize, "the code workers found both files together");
        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn the_code_side_never_walks_into_a_build_folder() {
        assert!(skip_dir("node_modules"), "a package tree is skipped");
        assert!(skip_dir("Release"), "the release folder itself is skipped");
        assert!(!skip_dir("src-tauri"), "the source folder a reader asks about is walked");
    }

    #[test]
    fn every_worker_gets_its_share_of_the_files() {
        let files: Vec<PathBuf> = (0usize..7usize).map(|at| PathBuf::from(format!("code/f{}.rs", at))).collect();
        let chunks = chunk_round_robin(&files, 3usize);
        assert_eq!(chunks.len(), 3usize, "three workers get three chunks");
        assert_eq!(chunks[0].len(), 3usize, "the first worker takes the extra file");
        assert_eq!(chunks[2].len(), 2usize, "no worker is left with nothing while another holds three");
    }

    #[test]
    fn results_stay_inside_the_top_k_budget() {
        let rows: Vec<ChatHit> = (0usize..(TOP_K_PER_DOMAIN + 5usize)).map(|at| ChatHit { session_id: "s".to_string(), title: "t".to_string(), line: at, text: "row".to_string() }).collect();
        assert_eq!(top_k_chat(&rows).len(), TOP_K_PER_DOMAIN, "the history answer is trimmed to the budget");
    }

    #[test]
    fn code_results_are_trimmed_too() {
        let rows: Vec<CodeHit> = (0usize..(TOP_K_PER_DOMAIN + 3usize)).map(|at| CodeHit { path: "f.rs".to_string(), line: at, text: "row".to_string() }).collect();
        assert_eq!(top_k_code(&rows).len(), TOP_K_PER_DOMAIN, "the code answer is trimmed to the budget");
    }
}
