use super::*;
use std::path::{Path, PathBuf};

// The Knowledge Vault: notes as plain Markdown files under `data/vault/<category>/<note>.md`.
//
// WHY plain files and no ledger: the person opens the same folder in Obsidian or VS Code, so the vault
// has to stay a tree of text files they can move, rename or delete outside this app. The app therefore
// never watches that tree - a watcher would fight their own edits - and every door re-reads what is on
// disk against one snapshot kept in the hidden `.vault_history` folder beside the notes.
//
// Frame 0 stays static: no note list and no task list is ever pasted into the system prompt. The agent
// gets four compact tools (manifest, read, write, verify) and asks them only when the turn needs them.

pub(crate) const VAULT_FOLDER: &str = "vault";
pub(crate) const HISTORY_FOLDER: &str = ".vault_history";
pub(crate) const INDEX_FILE: &str = "index.json";
pub(crate) const MAX_LABEL_BYTES: usize = 96;
pub(crate) const MAX_BODY_BYTES: usize = 256 * 1024;
pub(crate) const MAX_NOTES: usize = 400;
pub(crate) const MAX_CATEGORIES: usize = 8;
pub(crate) const PREV_TEXT_CAP: usize = 64 * 1024;
pub(crate) const SUMMARY_MAX_CHARS: usize = 120;
pub(crate) const SEARCH_DEFAULT_MATCHES: usize = 5;
pub(crate) const SEARCH_MAX_MATCHES: usize = 50;
pub(crate) const SEARCH_DEFAULT_CONTEXT: usize = 3;
pub(crate) const SEARCH_MAX_CONTEXT: usize = 10;

/// A name the vault will accept, for a category folder or a note file. Square brackets are refused on
/// the way in because they are the link syntax of every Markdown editor: a name carrying them renders
/// as a broken link and can smuggle a path. Reading a file that some other editor made with brackets
/// in its name is still allowed - the rule guards this app's writes, not the person's own folder.
pub(crate) fn safe_label(raw: &str) -> Result<String, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err(String::from("expected a name, not an empty label"));
    }
    if text.len() > MAX_LABEL_BYTES {
        return Err(format!("a name longer than {0} bytes is refused", MAX_LABEL_BYTES));
    }
    for ch in text.chars() {
        if ch == '/' || ch == '\\' || ch == '[' || ch == ']' || ch == ':' || ch == '*'
            || ch == '?' || ch == '"' || ch == '<' || ch == '>' || ch == '|' {
            return Err(String::from("a name may not hold a separator, a square bracket or a shell metacharacter"));
        }
        if (ch as u32) < 32u32 || (ch as u32) == 127u32 {
            return Err(String::from("a name may not hold a control character"));
        }
    }
    if text.starts_with(".") || text.ends_with(" ") || text.ends_with(":") {
        return Err(String::from("a name may not start with a dot or end in a separator"));
    }
    if reserved_name(text) {
        return Err(String::from("that name is reserved by Windows and cannot be a folder or a file"));
    }
    Ok(text.to_string())
}

/// The names DOS keeps for its devices. They are refused case-insensitively because NTFS is
/// case-insensitive: `con.md` is as unopenable as `CON.md`.
pub(crate) fn reserved_name(raw: &str) -> bool {
    let up = raw.to_uppercase();
    if up == "CON" || up == "PRN" || up == "AUX" || up == "NUL" {
        return true;
    }
    let bytes = up.as_bytes();
    if bytes.len() == 4 && bytes[3] >= b'1' && bytes[3] <= b'9' {
        let head = [bytes[0], bytes[1], bytes[2]];
        return head == [b'C', b'O', b'M'] || head == [b'L', b'P', b'T'];
    }
    false
}

/// The name a read may address: `safe_label` with the square brackets allowed. WHY the split exists:
/// the bracket rule guards this app's writes so it never creates a name that renders as a broken link,
/// but a file some other editor made with brackets in its name is still the person's note and has to
/// stay readable. Separators, control characters and the DOS device names are refused on both paths.
pub(crate) fn read_label(raw: &str) -> Result<String, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err(String::from("expected a name, not an empty label"));
    }
    if text.len() > MAX_LABEL_BYTES {
        return Err(format!("a name longer than {0} bytes is refused", MAX_LABEL_BYTES));
    }
    for ch in text.chars() {
        if ch == '/' || ch == '\\' || ch == ':' || ch == '*' || ch == '?' || ch == '"'
            || ch == '<' || ch == '>' || ch == '|' {
            return Err(String::from("a name may not hold a separator or a shell metacharacter"));
        }
        if (ch as u32) < 32u32 || (ch as u32) == 127u32 {
            return Err(String::from("a name may not hold a control character"));
        }
    }
    if text.starts_with(".") || text.ends_with(" ") || text.ends_with(":") {
        return Err(String::from("a name may not start with a dot or end in a separator"));
    }
    if reserved_name(text) {
        return Err(String::from("that name is reserved by Windows and cannot be a folder or a file"));
    }
    Ok(text.to_string())
}

/// The full path a note would live at, built only from validated labels and always under the vault.
/// The containment check is a belt: the labels cannot name a separator, so nothing should reach it,
/// and a door that ever grew looser would still never write outside `data/vault`.
pub(crate) fn note_path(root: &Path, category: &str, name: &str) -> Result<PathBuf, String> {
    let safe_category = safe_label(category)?;
    let safe_name = safe_label(name)?;
    let file = safe_name.clone() + ".md";
    if reserved_name(&file) {
        return Err(String::from("that name is reserved by Windows and cannot be a note file"));
    }
    let vault = root.join(VAULT_FOLDER);
    let gate = crate::path_gate::PathGate::new(&vault, crate::path_gate::Scope::Vault).with_data_dir(root);
    gate.resolve_vault(&safe_category, &safe_name, crate::path_gate::AccessMode::Write)
        .map_err(|reason| format!("the note resolves outside the vault: {reason}"))
}

/// The same path for a door that only reads, where the lenient label is allowed.
pub(crate) fn read_path(root: &Path, category: &str, name: &str) -> Result<PathBuf, String> {
    let safe_category = read_label(category)?;
    let safe_name = read_label(name)?;
    let file = safe_name.clone() + ".md";
    if reserved_name(&file) {
        return Err(String::from("that name is reserved by Windows and cannot be a note file"));
    }
    let vault = root.join(VAULT_FOLDER);
    let gate = crate::path_gate::PathGate::new(&vault, crate::path_gate::Scope::Vault).with_data_dir(root);
    gate.resolve_vault(&safe_category, &safe_name, crate::path_gate::AccessMode::Read)
        .map_err(|reason| format!("the note resolves outside the vault: {reason}"))
}

/// The category a write lands in. An existing branch is reused when the name matches it
/// case-insensitively - NTFS treats those names as one folder, and a vault that grew a `Notes` branch
/// next to a `notes` branch is a mess the person never asked for. Once MAX_CATEGORIES branches exist a
/// brand-new one is refused with the list of what is already there, so the agent reuses a branch rather
/// than scattering one per note.
pub(crate) fn delete_path(root: &Path, category: &str, name: &str) -> Result<PathBuf, String> {
    let target = read_path(root, category, name)?;
    let vault = root.join(VAULT_FOLDER);
    let gate = crate::path_gate::PathGate::new(&vault, crate::path_gate::Scope::Vault).with_data_dir(root);
    gate.resolve(&target.to_string_lossy(), crate::path_gate::AccessMode::Delete)
}

pub(crate) fn category_choice(root: &Path, wanted: &str) -> Result<String, String> {
    let wanted_clean = safe_label(wanted)?;
    let vault = root.join(VAULT_FOLDER);
    let Ok(entries) = std::fs::read_dir(&vault) else {
        return Ok(wanted_clean.to_string());
    };
    let mut branches: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(".") || crate::win::is_reparse_point(&path) || !path.is_dir() {
            continue;
        }
        if name.to_lowercase() == wanted_clean.to_lowercase() {
            return Ok(name.to_string());
        }
        branches.push(name);
    }
    if branches.len() >= MAX_CATEGORIES {
        return Err(format!(
            "the vault already holds {0} categories; reuse one of {1}",
            branches.len(),
            branches.join(", "),
        ));
    }
    Ok(wanted_clean.to_string())
}

/// The frontmatter block of a note: the lines between a leading `---` and the next `---`. Parsed with
/// std only - the crate list carries no YAML reader, and the vault needs six fields, not a parser.
/// Lines this app never reads are kept exactly as they came, so an Obsidian field survives an update.
/// The second value is the byte offset just past the block, which is where the body starts.
pub(crate) fn frontmatter(text: &str) -> (Vec<String>, usize) {
    let mut block: Vec<String> = Vec::new();
    let mut at = 0usize;
    let mut open = false;
    for line in text.lines() {
        let bare = if line == "---\r" { "---" } else { line };
        if !open {
            if bare == "---" {
                open = true;
                at += line.len() + 1;
            }
            continue;
        }
        if bare == "---" {
            return (block, at + line.len() + 1);
        }
        block.push(bare.to_string());
        at += line.len() + 1;
    }
    (Vec::new(), 0)
}

pub(crate) fn field_of(block: &[String], key: &str) -> Option<String> {
    for line in block {
        if let Some((head, tail)) = line.split_once(":") {
            if head.trim() == key {
                return Some(tail.trim().to_string());
            }
        }
    }
    None
}

pub(crate) fn set_field(block: &[String], key: &str, value: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut placed = false;
    for line in block {
        let head = if let Some((k, _v)) = line.split_once(":") { k.trim() } else { "" };
        if !placed && head == key {
            out.push([key, ": ", value].join(""));
            placed = true;
            continue;
        }
        out.push(line.to_string());
    }
    if !placed {
        out.push([key, ": ", value].join(""));
    }
    out
}

/// A body that arrives carrying its own frontmatter block loses that block: the host writes the header,
/// so a note on disk holds exactly one. Without this, a pasted header would sit inside the body and the
/// reader would show two headers for one note.
pub(crate) fn without_frontmatter(body: &str) -> String {
    let rows: Vec<&str> = body.lines().collect();
    if rows.is_empty() {
        return String::new();
    }
    if rows[0].trim_end() != "---" {
        return body.to_string();
    }
    let mut index = 1;
    while index < rows.len() && rows[index].trim_end() != "---" {
        index += 1;
    }
    /* A body that opens a header and never closes it is kept as it is: nothing here is a header. */
    if index >= rows.len() {
        return body.to_string();
    }
    rows[(index + 1)..].join("\n")
}

pub(crate) fn render_note(block: &[String], body: &str) -> String {
    if block.is_empty() {
        return body.to_string();
    }
    let head = [String::from("---"), block.join("\n"), String::from("---")].join("\n");
    let stripped = without_frontmatter(body);
    let mut clean: &str = &stripped;
    while clean.starts_with("\n") {
        clean = &clean[1..];
    }
    [head, clean.to_string()].join("\n\n")
}

pub(crate) fn fields_of(block: &[String]) -> Value {
    let mut built = serde_json::Map::<String, Value>::new();
    for key in ["title", "category", "summary", "last_author", "verified", "chat_id"] {
        if let Some(found) = field_of(block, key) {
            built.insert(key.to_string(), Value::from(found));
        }
    }
    Value::from(built)
}

/// The first plain line of a note, which is what the manifest shows beside its name. A heading is not
/// a summary: it repeats the title the file already carries.
pub(crate) fn summary_of(body: &str) -> String {
    for line in body.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with("#") || trimmed.starts_with("```") {
            continue;
        }
        return trimmed.chars().take(SUMMARY_MAX_CHARS).collect();
    }
    String::new()
}

/// A token estimate for a note. WHY an estimate and not a count: the vault carries no tokenizer, and
/// the number only ever feeds a UI digest and a cache key, so bytes over four is honest enough - it is
/// never written into the .md file, which would change the file the person is editing.
pub(crate) fn token_estimate(text: &str) -> u64 {
    (text.chars().count() as u64) / 4u64 + 1u64
}

/// The open tasks of a note: `- [ ]` lines outside a fenced code block. A task inside a fence is code
/// the person is quoting, not work they are asking for, and the UI counts tasks to show them - so the
/// same rule has to hold in the counter and in the toggle or the two would disagree.
pub(crate) fn open_tasks(text: &str) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    let mut fenced = false;
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim_end();
        if line.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with("- [ ]") || trimmed.starts_with("* [ ]") {
            out.push((index + 1usize, trimmed.to_string()));
        }
    }
    out
}

/// A rolling hash over the characters of a line. WHY wrapping arithmetic: a plain multiply over u64 is
/// defined modulo 2^64 and would trap in a debug build, which is where these tests run.
pub(crate) fn hash64(text: &str) -> u64 {
    let mut running = 0u64;
    for ch in text.chars() {
        running = running.wrapping_mul(131u64).wrapping_add((ch as u64) + 1u64);
    }
    running
}

/// Toggle one checkbox line of a note by its exact 1-based line number in the file as it is on disk -
/// frontmatter included, because that is how the preview counts. The door re-reads that line and refuses
/// when the text or the hash it was shown no longer matches: the person clicked a checkbox a background
/// edit had already moved, and answering that click would toggle a different task. A checkbox inside a
/// code fence is refused too, for the same reason the task counter skips it.
pub(crate) fn toggle_line(text: &str, line: usize, expect: &str, expect_hash: Option<u64>) -> Result<(String, bool), String> {
    let mut rows: Vec<String> = Vec::new();
    for raw in text.lines() {
        rows.push(raw.to_string());
    }
    if line == 0usize || line > rows.len() {
        return Err(String::from("that line is past the end of the note"));
    }
    let at = line - 1usize;
    let current = rows[at].trim_start();
    if !current.starts_with("- [") && !current.starts_with("* [") {
        return Err(String::from("that line is not a checkbox"));
    }
    let mut fenced = false;
    let mut walk = 0usize;
    while walk < at {
        if rows[walk].trim_end().starts_with("```") {
            fenced = !fenced;
        }
        walk += 1usize;
    }
    if fenced {
        return Err(String::from("a checkbox inside a code fence is quoted code, not a task"));
    }
    if let Some(wanted) = expect_hash {
        if hash64(&rows[at]) != wanted {
            return Err(String::from("that line changed since the preview showed it"));
        }
    }
    if !expect.is_empty() && rows[at].trim_end() != expect.trim_end() {
        return Err(String::from("that line no longer holds the text the preview showed"));
    }
    let was_open = current.starts_with("- [ ]") || current.starts_with("* [ ]");
    let edited = if was_open { rows[at].replace("[ ]", "[x]") } else { rows[at].replace("[x]", "[ ]") };
    rows[at] = edited;
    /* The file keeps the ending it had: a note that shipped without a trailing newline is rewritten
       without one, so a tick moves one line and nothing else about the bytes on disk. */
    let joined = rows.join("\n");
    let finished = if text.ends_with("\n") { [joined, String::from("\n")].join("") } else { joined };
    Ok((finished, !was_open))
}

/// The lines a note gained and lost since the snapshot was last notified. WHY a multiset difference and
/// not a full diff: the UI only shows `+X / -Y`, so a line that appears on both sides is not counted -
/// reordering a list costs nothing, while a rewritten line costs one of each.
pub(crate) fn delta_counts(previous: &str, current: &str) -> (u64, u64) {
    let mut rest: Vec<String> = Vec::new();
    for line in previous.lines() {
        rest.push(line.to_string());
    }
    let mut added = 0u64;
    for line in current.lines() {
        let text = line.to_string();
        let mut at = 0usize;
        while at < rest.len() && rest[at] != text {
            at += 1usize;
        }
        if at < rest.len() {
            rest.remove(at);
        } else {
            added += 1u64;
        }
    }
    /* What is left of the previous text after every line of the current text claimed a match is what
       the note lost; the matched count is not a loss and would answer 11 for a single ticked box. */
    (added, rest.len() as u64)
}

/// The hidden folder beside the notes. It holds one snapshot of the vault - sizes, modification times,
/// hashes and the previous text of a note while it is small - so a delta can be computed without a
/// watcher and without re-reading the whole tree every turn. Every search door skips it by name: the
/// snapshot is this app's own record, and reading it back would show the agent its own copies as notes.
pub(crate) fn history_dir(root: &Path) -> PathBuf {
    root.join(HISTORY_FOLDER)
}

/// A file's modification time spelled as whole microseconds since the epoch, which is the only form a
/// row and a log line can both print without a locale. WHY the chain of ok()s: a stat that fails, or a
/// stamp that sits before the epoch on some clock, is not an error for the vault - the row simply
/// carries no stamp, and the note itself is still there and still readable.
pub(crate) fn modified_us(path: &Path) -> u64 {
    let stamp = std::fs::metadata(path).ok().and_then(|m| m.modified().ok())
        .map(|t| t.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_micros()).unwrap_or(0u128));
    match stamp {
        Some(found) => found as u64,
        None => 0u64,
    }
}

pub(crate) fn bytes_of(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0u64)
}

pub(crate) fn snapshot_read(root: &Path) -> Value {
    let file = history_dir(root).join(INDEX_FILE);
    let Ok(text) = std::fs::read_to_string(&file) else {
        return serde_json::json!({ "notes": [] });
    };
    let parsed: Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(_reason) => serde_json::json!({ "notes": [] }),
    };
    if parsed["notes"].as_array().is_none() {
        return serde_json::json!({ "notes": [] });
    }
    parsed
}

pub(crate) fn snapshot_write(root: &Path, index: &Value) -> Result<(), String> {
    let folder = history_dir(root);
    std::fs::create_dir_all(&folder).map_err(|e| format!("cannot create the history folder: {0}", e))?;
    let text = serde_json::to_string(index).map_err(|e| format!("the snapshot cannot be written: {0}", e))?;
    atomic_write_file(&folder.join(INDEX_FILE), &text)
}

/// Write a note so a reader never sees half of it. AUDIT3-001: this used to be a second, weaker copy
/// of the durable writer - a temp name fixed at `.unstrata-vault-write-<pid>`, no `sync_all`, and one
/// rename attempt. Two vault saves in the same process therefore staged their bytes into the SAME
/// sibling file, and whichever renamed first moved the other note's bytes into place; a power loss
/// could also drop a note that had been answered as written. It now goes through the one writer every
/// other durable write in this release uses: a temp name unique per call, flushed to the disk, then
/// renamed with the lock-retry policy. WHY no lock is taken: these doors are synchronous, so nothing
/// is held across an await point, and the rename is the atomic step - a crash leaves either the old
/// note or the new one, never a truncated pair of lines.
pub(crate) fn atomic_write_file(path: &Path, text: &str) -> Result<(), String> {
    crate::compat::atomic_write_file(path, text)
}

/// Put one note's row into the snapshot, or drop it when the file is gone. WHY a flat array keyed by
/// `category/name`: the snapshot is read and rewritten whole every time, and an array needs no map
/// reader in this crate's dialect - a vault of a few hundred notes is a walk of a few hundred rows.
pub(crate) fn snapshot_touch(index: &mut Value, root: &Path, category: &str, name: &str) -> Value {
    let target = match note_path(root, category, name) {
        Ok(found) => found,
        Err(_reason) => return serde_json::json!({ "status": "error", "reason": "the note name is refused" }),
    };
    let key = [category, name].join("/");
    let rows = index["notes"].as_array().cloned().unwrap_or_default();
    let mut kept: Vec<Value> = Vec::new();
    let mut previous = serde_json::json!({});
    for row in rows {
        if row["key"].as_str().unwrap_or("") == key {
            previous = row.clone();
        } else {
            kept.push(row.clone());
        }
    }
    let Ok(text) = std::fs::read_to_string(&target) else {
        // The note was deleted outside this app. Its row is pruned here, so a search and a delta can
        // never answer from a note that is no longer on disk.
        index["notes"] = Value::from(kept);
        return serde_json::json!({ "status": "gone", "key": key });
    };
    let mut entry = previous.clone();
    entry["key"] = Value::from(key);
    entry["bytes"] = Value::from(bytes_of(&target));
    entry["modifiedUs"] = Value::from(modified_us(&target));
    entry["tokens"] = Value::from(token_estimate(&text));
    entry["hash"] = Value::from(hash64(&text));
    if text.len() <= PREV_TEXT_CAP {
        entry["previous"] = Value::from(text);
    }
    kept.push(entry.clone());
    index["notes"] = Value::from(kept);
    entry
}

/// A capped plain-text digest of the vault for prompt injection: every category's notes concatenated
/// in tree order, each under a one-line header, bounded to `cap` bytes so a huge vault never blows the
/// context. Read-only: it never writes. Backs the "Include notes" run-settings switch, which unifies
/// notes, knowledge and project directives behind the single Notes store.
pub(crate) fn notes_digest(root: &Path, cap: usize) -> String {
    let vault = root.join(VAULT_FOLDER);
    let Ok(entries) = std::fs::read_dir(&vault) else { return String::new(); };
    let mut named: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || crate::win::is_reparse_point(&path) || !path.is_dir() {
            continue;
        }
        named.push((name, path));
    }
    named.sort();
    let mut out = String::new();
    'cats: for (cat, dir) in named {
        let Ok(files) = std::fs::read_dir(&dir) else { continue };
        let mut rows: Vec<PathBuf> = Vec::new();
        for file in files.flatten() {
            let fp = file.path();
            let is_md = fp.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("md")).unwrap_or(false);
            if is_md { rows.push(fp); }
        }
        rows.sort();
        for fp in rows {
            let Ok(text) = std::fs::read_to_string(&fp) else { continue };
            let head = fp.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let chunk = format!("[note {cat}/{head}]\n{}\n", text.trim());
            if out.len() + chunk.len() > cap { break 'cats; }
            out.push_str(&chunk);
        }
    }
    out
}

/// The vault as the UI sees it: every category with its notes, each note carrying its size, its
/// modification time, a token estimate and its open tasks. The estimate is computed here and cached in
/// the snapshot; it is never written into the .md file, which would change the file the person edits.
pub(crate) fn manifest(root: &Path) -> Value {
    let vault = root.join(VAULT_FOLDER);
    // The folder the walk is reporting, in the spelling a person can paste into Explorer. The Notes plate's
    // foot pill names this folder and opens it, so the sentence on screen and the folder on disk cannot
    // drift apart.
    let folder = crate::api::tools::display_path(&vault);
    let Ok(entries) = std::fs::read_dir(&vault) else {
        return serde_json::json!({ "status": "ok", "categories": [], "notes": 0, "tokens": 0, "openTasks": 0, "tasks": [], "folder": folder });
    };
    let mut named: Vec<(String, Vec<Value>)> = Vec::new();
    let mut task_rows: Vec<Value> = Vec::new();
    let mut notes = 0usize;
    let mut tokens = 0u64;
    let mut open = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(".") || crate::win::is_reparse_point(&path) || !path.is_dir() {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&path) else { continue; };
        let mut rows: Vec<Value> = Vec::new();
        for file in files.flatten() {
            if notes >= MAX_NOTES {
                break;
            }
            let file_path = file.path();
            if !file_path.is_file() {
                continue;
            }
            let label = file.file_name().to_string_lossy().to_string();
            if !label.ends_with(".md") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&file_path) else { continue; };
            let size = bytes_of(&file_path);
            let stamp = modified_us(&file_path);
            let estimate = token_estimate(&text);
            let tasks = open_tasks(&text);
            notes += 1usize;
            tokens += estimate;
            open += tasks.len() as u64;
            for task in &tasks {
                task_rows.push(serde_json::json!({
                    "category": name,
                    "note": label,
                    "line": task.0,
                    "text": task.1,
                }));
            }
            let short: &str = if label.len() > 3usize { &label[..label.len() - 3] } else { &label };
            /* UI Overhaul 3: the Keep card reads its snippet from the note's own summary line - the
               same sentence the write door stamps into the frontmatter - so the card never invents
               a preview the file does not carry. */
            rows.push(serde_json::json!({
                "name": short,
                "file": label,
                "bytes": size,
                "modifiedUs": stamp,
                "tokens": estimate,
                "openTasks": tasks.len(),
                "summary": summary_of(&without_frontmatter(&text)),
            }));
        }
        rows.sort_by(|a, b| a["name"].as_str().unwrap_or("").cmp(b["name"].as_str().unwrap_or("")));
        named.push((name.to_string(), rows));
    }
    named.sort_by(|a, b| a.0.cmp(&b.0));
    let mut categories: Vec<Value> = Vec::new();
    for row in named {
        categories.push(serde_json::json!({ "name": row.0, "notes": row.1.len(), "files": Value::from(row.1) }));
    }
    serde_json::json!({
        "status": "ok",
        "categories": Value::from(categories),
        "notes": notes,
        "tokens": tokens,
        "openTasks": open,
        "tasks": Value::from(task_rows),
        "folder": folder,
    })
}

/// The note as the agent reads it: its fields, its text with the chat control tokens defanged, and the
/// line count. WHY the sanitizer is applied here: a note is the one place where text the person wrote
/// earlier re-enters a prompt, and a saved `<|im_start|>` would otherwise open a turn of its own.
pub(crate) fn read_note(root: &Path, category: &str, name: &str) -> Result<Value, String> {
    let target = read_path(root, category, name)?;
    let Ok(text) = std::fs::read_to_string(&target) else {
        return Err(String::from("that note is not on disk; the manifest names what is"));
    };
    let block = frontmatter(&text).0;
    let lines = text.lines().count();
    Ok(serde_json::json!({
        "status": "ok",
        "category": category,
        "name": name,
        "fields": fields_of(&block),
        "text": crate::web::crawler::sanitize_for_prompt(&text),
        "lines": lines,
        "hash": hash64(&text),
        "tokens": token_estimate(&text),
    }))
}

/// Create or update a note. An existing note keeps the frontmatter it shipped with: the six vault
/// fields are rewritten in place and every other line - an Obsidian alias, a tag list - stays where it
/// was. A heading carrying square brackets is refused on the way in, so a note can never smuggle a
/// link that some editor would resolve as a path.
pub(crate) fn write_note(root: &Path, category: &str, name: &str, body: &str, author: Option<String>, chat_id: Option<String>, title: Option<String>) -> Result<Value, String> {
    if body.len() > MAX_BODY_BYTES {
        return Err(format!("a note above {0} bytes is refused", MAX_BODY_BYTES));
    }
    /* The host owns the header, so a body that arrives with its own frontmatter block loses it before
       anything reads it: the heading scan, the summary and the render all see one body. */
    let clean_body = without_frontmatter(body);
    for line in clean_body.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("#") && (trimmed.contains("[") || trimmed.contains("]")) {
            return Err(String::from("a heading may not hold square brackets"));
        }
    }
    let safe_category = category_choice(root, category)?;
    let target = note_path(root, &safe_category, name)?;
    let existed = target.is_file();
    let mut block: Vec<String> = Vec::new();
    if existed {
        let Ok(previous) = std::fs::read_to_string(&target) else {
            return Err(String::from("the note on disk cannot be read; its folder holds what is there"));
        };
        block = frontmatter(&previous).0;
    }
    let who = if let Some(found) = author { found } else { "ai".to_string() };
    let digest = summary_of(&clean_body);
    /* UI Overhaul 3: the editor's Title input is the note's display name - the frontmatter title the
       Keep cards and the outline read. The folder keeps its own name (the file on disk never moves
       under a rename), so the title travels separately and lands in the header field. */
    let display = title.map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).unwrap_or_else(|| name.to_string());
    block = set_field(&block, "title", &display);
    block = set_field(&block, "category", &safe_category);
    block = set_field(&block, "summary", &digest);
    block = set_field(&block, "last_author", &who);
    block = set_field(&block, "verified", "false");
    if let Some(id) = chat_id {
        block = set_field(&block, "chat_id", id.as_str());
    }
    let text = render_note(&block, &clean_body);
    atomic_write_file(&target, &text)?;
    Ok(serde_json::json!({
        "status": "ok",
        "category": safe_category,
        "name": name,
        "created": !existed,
        "fields": fields_of(&block),
        "lines": text.lines().count(),
        "tokens": token_estimate(&text),
        "openTasks": open_tasks(&text).len(),
    }))
}

/// Rename one note inside its category. The old file is updated with the new display title first,
/// then renamed atomically within the same vault folder; an existing destination is never overwritten.
pub(crate) fn rename_note(root: &Path, category: &str, name: &str, new_name: &str) -> Result<Value, String> {
    let requested_target = note_path(root, category, name)?;
    let requested_destination = note_path(root, category, new_name)?;
    let vault = root.join(VAULT_FOLDER);
    let gate = crate::path_gate::PathGate::new(&vault, crate::path_gate::Scope::Vault).with_data_dir(root);
    let (target, destination) = gate
        .resolve_pair(&requested_target.to_string_lossy(), &requested_destination.to_string_lossy(), crate::path_gate::AccessMode::Delete)
        .map_err(|reason| format!("the note rename was refused: {reason}"))?;
    let target = gate
        .resolve(&target.to_string_lossy(), crate::path_gate::AccessMode::Write)
        .map_err(|reason| format!("the note source cannot be updated: {reason}"))?;
    if target == destination {
        return Err(String::from("the new note name is the same as the old one"));
    }
    if destination.exists() {
        return Err(String::from("a note with that name already exists"));
    }
    let text = std::fs::read_to_string(&target).map_err(|_| String::from("that note is not on disk"))?;
    let found = frontmatter(&text);
    let block = set_field(&found.0, "title", new_name.trim());
    let body = if found.1 <= text.len() { text[found.1..].to_string() } else { String::new() };
    let updated = render_note(&block, &body);
    atomic_write_file(&target, &updated)?;
    std::fs::rename(&target, &destination).map_err(|err| format!("the note could not be renamed: {err}"))?;
    Ok(serde_json::json!({
        "status": "ok",
        "category": category,
        "name": new_name,
        "previousName": name,
    }))
}

/// Delete one note file. The caller supplies the in-app confirmation; this door only performs the
/// validated file operation and never falls back to a native dialog.
pub(crate) fn delete_note(root: &Path, category: &str, name: &str) -> Result<Value, String> {
    let target = delete_path(root, category, name)?;
    if !target.is_file() {
        return Err(String::from("that note is not on disk"));
    }
    std::fs::remove_file(&target).map_err(|err| format!("the note could not be deleted: {err}"))?;
    Ok(serde_json::json!({ "status": "ok", "category": category, "name": name, "deleted": true }))
}

/// Mark a note verified: the note says so with `verified: true` and `last_author: ai`, and the answer
/// carries the new bytes, modification time and hash so the row the UI holds moves with the file. WHY
/// the hash is returned: the delta the UI sends is counted against the last thing the agent was told,
/// and a verification is exactly that moment.
pub(crate) fn verify_note(root: &Path, category: &str, name: &str) -> Result<Value, String> {
    let target = note_path(root, category, name)?;
    let Ok(text) = std::fs::read_to_string(&target) else {
        return Err(String::from("that note is not on disk"));
    };
    let found = frontmatter(&text);
    let block = found.0;
    if block.is_empty() {
        return Err(String::from("a note without frontmatter cannot be marked verified; it carries no fields to set"));
    }
    let mut updated = set_field(&block, "verified", "true");
    updated = set_field(&updated, "last_author", "ai");
    let body_start = found.1;
    let body = if body_start <= text.len() { text[body_start..].to_string() } else { String::new() };
    let text_next = render_note(&updated, &body);
    atomic_write_file(&target, &text_next)?;
    Ok(serde_json::json!({
        "status": "ok",
        "category": category,
        "name": name,
        "verified": true,
        "lastAuthor": "ai",
        "bytes": bytes_of(&target),
        "modifiedUs": modified_us(&target),
        "hash": hash64(&text_next),
        "tokens": token_estimate(&text_next),
    }))
}

/// The `+X / -Y` a note owes the session, once. WHY a stored `lastNotifiedHash`: the delta is
/// transmitted once per change, so a second call about the same content answers zeros and the agent is
/// never told the same edit twice - which is what stops a ping-pong of notes between turns.
pub(crate) fn delta(root: &Path, category: &str, name: &str) -> Result<Value, String> {
    let index = snapshot_read(root);
    let target = read_path(root, category, name)?;
    let key = [category, name].join("/");
    let rows = index["notes"].as_array().cloned().unwrap_or_default();
    let mut kept: Vec<Value> = Vec::new();
    let mut previous = serde_json::json!({});
    for row in rows {
        if row["key"].as_str().unwrap_or("") == key {
            previous = row.clone();
        } else {
            kept.push(row.clone());
        }
    }
    let Ok(text) = std::fs::read_to_string(&target) else {
        return Err(String::from("that note is not on disk"));
    };
    let current = hash64(&text);
    let notified = previous["lastNotifiedHash"].as_u64().unwrap_or(0u64);
    if notified == current {
        return Ok(serde_json::json!({ "status": "ok", "key": key, "fresh": false, "added": 0, "removed": 0, "hash": current }));
    }
    let counts = delta_counts(&previous["previous"].as_str().unwrap_or(""), &text);
    let mut entry = previous.clone();
    entry["key"] = Value::from(key.to_string());
    entry["lastNotifiedHash"] = Value::from(current);
    kept.push(entry);
    let mut next = index.clone();
    next["notes"] = Value::from(kept);
    snapshot_write(root, &next)?;
    Ok(serde_json::json!({
        "status": "ok",
        "key": key,
        "fresh": true,
        "added": counts.0,
        "removed": counts.1,
        "hash": current,
    }))
}

/// Toggle one checkbox of a note on disk. The reason carries its own status: a line that moved after
/// the preview showed it is a conflict, which is what the UI answers with a fresh preview rather than
/// a silent wrong tick; every other refusal is a plain bad request.
pub(crate) fn toggle_at(root: &Path, category: &str, name: &str, line: usize, expect: &str, expect_hash: Option<u64>) -> Result<Value, (String, StatusCode)> {
    let target = match note_path(root, category, name) {
        Ok(found) => found,
        Err(reason) => return Err((reason, StatusCode::BAD_REQUEST)),
    };
    let Ok(text) = std::fs::read_to_string(&target) else {
        return Err((String::from("that note is not on disk"), StatusCode::BAD_REQUEST));
    };
    let outcome = match toggle_line(&text, line, expect, expect_hash) {
        Ok(pair) => pair,
        Err(reason) => return Err((reason, StatusCode::CONFLICT)),
    };
    atomic_write_file(&target, &outcome.0).map_err(|reason| (reason, StatusCode::BAD_REQUEST))?;
    let counts = delta_counts(&text, &outcome.0);
    Ok(serde_json::json!({
        "status": "ok",
        "category": category,
        "name": name,
        "line": line,
        /* The helper reports whether the line stayed open after the click; the wire answers the other
           question, the state a reader paints: a box that was open before this click is checked now. */
        "checked": !outcome.1,
        "added": counts.0,
        "removed": counts.1,
    }))
}

/// A search over the notes only. The hidden history folder is never walked - it is this app's own record
/// of the notes, and a hit inside it would read the agent its own copies as if they were notes.
pub(crate) fn search(root: &Path, query: &str, context: usize, max: usize) -> Value {
    let vault = root.join(VAULT_FOLDER);
    let needle = query.to_lowercase();
    let Ok(entries) = std::fs::read_dir(&vault) else {
        return serde_json::json!({ "status": "ok", "matches": [], "truncated": false });
    };
    let mut matches: Vec<Value> = Vec::new();
    let mut truncated = false;
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(".") || crate::win::is_reparse_point(&path) || !path.is_dir() {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&path) else { continue; };
        for file in files.flatten() {
            let file_path = file.path();
            if !file_path.is_file() {
                continue;
            }
            let label = file.file_name().to_string_lossy().to_string();
            if !label.ends_with(".md") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&file_path) else { continue; };
            let rows: Vec<&str> = text.lines().collect();
            for (at, line) in rows.iter().enumerate() {
                if matches.len() >= max {
                    truncated = true;
                    break;
                }
                if !line.to_lowercase().contains(&needle) {
                    continue;
                }
                let head = if at >= context { at - context } else { 0usize };
                let tail = if at + context < rows.len() { at + context } else { rows.len() - 1usize };
                let mut slice: Vec<Value> = Vec::new();
                for walk in head..=tail {
                    slice.push(serde_json::json!({ "line": walk + 1usize, "text": rows[walk] }));
                }
                matches.push(serde_json::json!({
                    "category": name,
                    "file": label,
                    "line": at + 1usize,
                    "text": line,
                    "context": Value::from(slice),
                }));
            }
        }
    }
    serde_json::json!({
        "status": "ok",
        "matches": Value::from(matches),
        "truncated": truncated,
    })
}

/// The JSON body every vault door reads. A body that is not an object is refused with the reason
/// rather than answered as an empty request, so a typo cannot read as "the vault holds nothing".
pub(crate) fn read_body(body: &[u8]) -> (Value, StatusCode) {
    match serde_json::from_slice(body) {
        Ok(value) => (value, StatusCode::OK),
        Err(e) => (serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}"), "error": format!("body is not json: {e}") }), StatusCode::BAD_REQUEST),
    }
}

pub(crate) fn finish(found: Result<Value, String>) -> (Value, StatusCode) {
    match found {
        Ok(value) => (value, StatusCode::OK),
        // WHY both spellings: `reason` is the sentence an agent reads, `error` is the same sentence the
        // shipped transport reads to paint a pill. A refusal that carries only one of them shows the
        // other half of the app a bare status code.
        Err(reason) => (serde_json::json!({ "status": "error", "reason": reason, "error": reason }), StatusCode::BAD_REQUEST),
    }
}

/// The doors the live routes use. Every one of them runs its file work on a blocking thread, so the
/// async pump stays free while the rest of this window answers, and no lock is ever held across an
/// await point - the write itself is atomic through a rename in the note's own folder.
pub(crate) async fn manifest_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || manifest(&data_dir)).await {
        Ok(answer) => (answer, StatusCode::OK),
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault walk could not run", "error": "the vault walk could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) async fn read_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let category = parsed["category"].as_str().unwrap_or("").to_string();
    let name = parsed["name"].as_str().unwrap_or("").to_string();
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || finish(read_note(&data_dir, &category, &name))).await {
        Ok(answer) => answer,
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault read could not run", "error": "the vault read could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) async fn write_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let category = parsed["category"].as_str().unwrap_or("").to_string();
    let name = parsed["name"].as_str().unwrap_or("").to_string();
    let body_text = parsed["body"].as_str().unwrap_or("").to_string();
    if body_text.is_empty() {
        return (serde_json::json!({ "status": "error", "reason": "body: expected the text of the note", "error": "body: expected the text of the note" }), StatusCode::BAD_REQUEST);
    }
    let author = parsed["author"].as_str().map(|s| s.to_string());
    let chat_id = parsed["chat_id"].as_str().map(|s| s.to_string());
    /* UI Overhaul 3: the editor's Title input travels as `title` - an empty or missing field keeps the
       folder's own name as the display title, exactly as before. */
    let title = parsed["title"].as_str().map(|s| s.to_string());
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || finish(write_note(&data_dir, &category, &name, &body_text, author, chat_id, title))).await {
        Ok(answer) => answer,
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault write could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) async fn rename_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let category = parsed["category"].as_str().unwrap_or("").to_string();
    let name = parsed["name"].as_str().unwrap_or("").to_string();
    let new_name = parsed["newName"].as_str().unwrap_or("").to_string();
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || finish(rename_note(&data_dir, &category, &name, &new_name))).await {
        Ok(answer) => answer,
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault rename could not run", "error": "the vault rename could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) async fn delete_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let category = parsed["category"].as_str().unwrap_or("").to_string();
    let name = parsed["name"].as_str().unwrap_or("").to_string();
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || finish(delete_note(&data_dir, &category, &name))).await {
        Ok(answer) => answer,
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault delete could not run", "error": "the vault delete could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

/// UI Overhaul 3: the notes' link index. Outgoing `[[Note Title]]` and `[[Note Title#Heading]]`
/// references per note, plus the backlink map that lets a target note show who links to it. The walk
/// reads the same folder the manifest reads and the scan is a plain bracket pair walk - no regex
/// crate, no markup, and a file that cannot be read simply contributes nothing. The backlink key is
/// the lowercased target name, so a link written in any case resolves to the note it names.
pub(crate) fn links_index(root: &Path) -> Value {
    let vault = root.join(VAULT_FOLDER);
    let Ok(entries) = std::fs::read_dir(&vault) else {
        return serde_json::json!({ "status": "ok", "links": [], "backlinks": {} });
    };
    let mut links: Vec<Value> = Vec::new();
    let mut back: serde_json::Map<String, Value> = serde_json::Map::new();
    for entry in entries.flatten() {
        let cat_path = entry.path();
        let category = entry.file_name().to_string_lossy().to_string();
        if category.starts_with('.') || !cat_path.is_dir() {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&cat_path) else { continue };
        for file in files.flatten() {
            let path = file.path();
            let label = file.file_name().to_string_lossy().to_string();
            if !path.is_file() || !label.ends_with(".md") || label.starts_with('.') {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            let short = label.strip_suffix(".md").unwrap_or(&label);
            let bytes = text.as_bytes();
            let mut outgoing: Vec<Value> = Vec::new();
            let mut i = 0usize;
            while i + 1 < bytes.len() {
                if bytes[i] == b'[' && bytes[i + 1] == b'[' {
                    let mut j = i + 2;
                    while j + 1 < bytes.len() && !(bytes[j] == b']' && bytes[j + 1] == b']') {
                        j += 1;
                    }
                    if j + 1 < bytes.len() {
                        let raw = &text[i + 2..j];
                        let split = raw.find('#');
                        let target = match split {
                            Some(at) => raw[..at].trim().to_string(),
                            None => raw.trim().to_string(),
                        };
                        let section = match split {
                            Some(at) => raw[at + 1..].trim().to_string(),
                            None => String::new(),
                        };
                        if !target.is_empty() {
                            outgoing.push(serde_json::json!({
                                "raw": format!("[[{raw}]]"),
                                "target": target,
                                "section": section,
                            }));
                            let slot = back.entry(target.to_lowercase()).or_insert_with(|| Value::Array(Vec::new()));
                            if let Some(list) = slot.as_array_mut() {
                                list.push(serde_json::json!({
                                    "category": category,
                                    "name": short,
                                    "section": section,
                                }));
                            }
                        }
                        i = j + 2;
                        continue;
                    }
                }
                i += 1;
            }
            links.push(serde_json::json!({
                "category": category,
                "name": short,
                "outgoing": outgoing,
            }));
        }
    }
    serde_json::json!({ "status": "ok", "links": Value::from(links), "backlinks": Value::Object(back) })
}

pub(crate) async fn links_door(state: &AppState, _body: &[u8]) -> (Value, StatusCode) {
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || links_index(&data_dir)).await {
        Ok(value) => (value, StatusCode::OK),
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault links walk could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) async fn verify_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let category = parsed["category"].as_str().unwrap_or("").to_string();
    let name = parsed["name"].as_str().unwrap_or("").to_string();
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || finish(verify_note(&data_dir, &category, &name))).await {
        Ok(answer) => answer,
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault verify could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) async fn search_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let query = parsed["query"].as_str().unwrap_or("").trim().to_string();
    if query.is_empty() {
        return (serde_json::json!({ "status": "error", "reason": "query: expected a plain string", "error": "query: expected a plain string" }), StatusCode::BAD_REQUEST);
    }
    let context = match parsed["context_lines"].as_u64() {
        Some(n) => (n as usize).min(SEARCH_MAX_CONTEXT),
        None => SEARCH_DEFAULT_CONTEXT,
    };
    let max = match parsed["max_matches"].as_u64() {
        Some(n) => (n as usize).min(SEARCH_MAX_MATCHES).max(1),
        None => SEARCH_DEFAULT_MATCHES,
    };
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || search(&data_dir, &query, context, max)).await {
        Ok(answer) => (answer, StatusCode::OK),
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault search could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) async fn toggle_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let category = parsed["category"].as_str().unwrap_or("").to_string();
    let name = parsed["name"].as_str().unwrap_or("").to_string();
    let line = parsed["line"].as_u64().unwrap_or(0u64) as usize;
    let expect = parsed["expect"].as_str().unwrap_or("").to_string();
    let expect_hash = parsed["hash"].as_u64();
    let data_dir = state.data_dir.clone();
    let outcome = match tokio::task::spawn_blocking(move || toggle_at(&data_dir, &category, &name, line, &expect, expect_hash)).await {
        Ok(found) => found,
        Err(_reason) => return (serde_json::json!({ "status": "error", "reason": "the vault toggle could not run", "error": "the vault toggle could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    };
    match outcome {
        Ok(value) => (value, StatusCode::OK),
        Err((reason, code)) => (serde_json::json!({ "status": "error", "reason": reason, "error": reason }), code),
    }
}

pub(crate) async fn delta_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let category = parsed["category"].as_str().unwrap_or("").to_string();
    let name = parsed["name"].as_str().unwrap_or("").to_string();
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || finish(delta(&data_dir, &category, &name))).await {
        Ok(answer) => answer,
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault delta could not run", "error": "the vault delta could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

pub(crate) async fn touch_door(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let (parsed, status) = read_body(body);
    if status != StatusCode::OK {
        return (parsed, status);
    }
    let category = parsed["category"].as_str().unwrap_or("").to_string();
    let name = parsed["name"].as_str().unwrap_or("").to_string();
    let data_dir = state.data_dir.clone();
    match tokio::task::spawn_blocking(move || {
        let index = snapshot_read(&data_dir);
        let mut next = index.clone();
        snapshot_touch(&mut next, &data_dir, &category, &name);
        let label = [category, name].join("/");
        match snapshot_write(&data_dir, &next) {
            Ok(()) => finish(Ok(serde_json::json!({ "status": "ok", "key": label }))),
            Err(reason) => finish(Err(reason)),
        }
    }).await {
        Ok(answer) => answer,
        Err(_reason) => (serde_json::json!({ "status": "error", "reason": "the vault snapshot could not run", "error": "the vault snapshot could not run" }), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RAII guard for a test vault folder: the folder is removed when the guard leaves scope, whether
    /// the test passed, failed or panicked. WHY RAII and not a cleanup line at the end of each test: a
    /// test that panics never reaches its own cleanup line, and folders once accumulated in %TEMP% that
    /// way by the thousand. The guard derefs to the path, so every `root.join(...)` and `&root` call
    /// site reads exactly as it did before.
    struct VaultRoot(PathBuf);

    impl std::ops::Deref for VaultRoot {
        type Target = PathBuf;
        fn deref(&self) -> &PathBuf {
            &self.0
        }
    }

    impl Drop for VaultRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A vault under this process's temp folder. WHY not the data folder: a test writes notes, and the
    /// data folder is where the person's real notes live - a test must never open that tree. WHY the
    /// process id sits in the name: a run must never read a folder an earlier run left behind, which
    /// would make a delta look like it had already been reported. The folder is emptied here so every
    /// test starts on a disk that really has no snapshot in it, and the returned guard removes it when
    /// the test is over.
    fn vault_root(tag: &str) -> VaultRoot {
        let base = std::env::temp_dir().join(format!("unstrata-vault-test-{0}-{1}", tag, std::process::id()));
        // The pid in the name is not enough on its own: a test that leaves its folder behind is read
        // whole by the next run that happens to be given the same pid, and a delta then answers as if
        // it had already been reported. The folder is emptied here so every test starts on a disk that
        // really has no snapshot in it.
        let _ = std::fs::remove_dir_all(&base);
        let _ = std::fs::create_dir_all(base.join(VAULT_FOLDER));
        VaultRoot(base)
    }

    /// AUDIT3-001: the vault writer used to stage every note into one sibling named after the process
    /// (`.unstrata-vault-write-<pid>`), so two saves in the same process wrote over each other's
    /// staged bytes and whichever renamed first put the other note's text in place. The durable writer
    /// names its temp per call; this drives the old collision on purpose - eight notes at once, each
    /// with its own payload - and reads every one back.
    #[test]
    fn notes_written_at_the_same_moment_never_share_a_staging_file() {
        let root = vault_root("staging");
        let folder = root.join(VAULT_FOLDER).join("race");
        let _ = std::fs::create_dir_all(&folder);
        let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::new();
        for n in 0usize..8usize {
            let dir = folder.clone();
            handles.push(std::thread::spawn(move || {
                let body = format!("note {n} payload {0}", n.to_string().repeat(2048));
                atomic_write_file(&dir.join(format!("note-{n}.md")), &body).expect("the note lands");
            }));
        }
        for handle in handles {
            let _ = handle.join();
        }
        for n in 0usize..8usize {
            let want = format!("note {n} payload {0}", n.to_string().repeat(2048));
            let got = std::fs::read_to_string(folder.join(format!("note-{n}.md"))).expect("every note is on disk");
            assert_eq!(got, want, "note {n} holds its own bytes");
        }
        let leftovers: Vec<String> = std::fs::read_dir(&folder)
            .expect("the folder reads")
            .filter_map(|entry| entry.ok().map(|e| e.file_name().to_string_lossy().to_string()))
            .filter(|name| name.contains(".tmp.") || name.contains("unstrata-vault-write"))
            .collect();
        assert!(leftovers.is_empty(), "no staging file survived: {leftovers:?}");
        // The guard removes the folder when this test leaves scope; no manual cleanup line is needed,
        // and a panic on the way here no longer strands the folder in %TEMP%.
    }

    #[test]
    fn a_note_keeps_the_fields_it_shipped_with() {
        let root = vault_root("keep");
        let seed = [
            "---",
            "title: seed",
            "alias: keep me",
            "tags: [vault, paper]",
            "---",
            "",
            "The body the person wrote first.",
        ].join("\n");
        let _ = std::fs::create_dir_all(root.join(VAULT_FOLDER).join("notes"));
        let _ = std::fs::write(root.join(VAULT_FOLDER).join("notes").join("seed.md"), seed);
        let found = write_note(&root, "notes", "seed", "A body the app wrote later.", None, None, None);
        assert!(found.is_ok(), "an update of a note that exists is not a refusal");
        let raw = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("seed.md")).unwrap_or(String::new());
        assert!(raw.contains("alias: keep me"), "a field this app never reads stays where it was");
        assert!(raw.contains("tags: [vault, paper]"), "a tag list survives an update untouched");
        assert!(raw.contains("last_author: ai"), "the vault fields the app owns are rewritten in place");
        assert!(raw.contains("A body the app wrote later."), "the new body replaced the old one");
    }

    #[test]
    fn a_name_with_brackets_is_refused_on_write_and_read_when_it_exists() {
        let root = vault_root("brackets");
        let found = write_note(&root, "notes", "bad[name]", "Some body", None, None, None);
        assert!(found.is_err(), "a name carrying the link syntax of every editor is refused on the way in");
        let _ = std::fs::create_dir_all(root.join(VAULT_FOLDER).join("notes"));
        let _ = std::fs::write(root.join(VAULT_FOLDER).join("notes").join("weird[name].md"), "---\ntitle: weird\n---\n\nA note another editor made.");
        let read = read_note(&root, "notes", "weird[name]");
        assert!(read.is_ok(), "a file some other editor created is still readable - the rule guards writes");
    }

    #[test]
    fn a_dos_device_name_never_becomes_a_note() {
        let root = vault_root("reserved");
        let found = write_note(&root, "notes", "con", "Some body", None, None, None);
        assert!(found.is_err(), "CON is a device, not a note");
        let upper = write_note(&root, "notes", "CON", "Some body", None, None, None);
        assert!(upper.is_err(), "NTFS is case-insensitive, so the refusal holds for both spellings");
        let folder = category_choice(&root, "prn");
        assert!(folder.is_err(), "a category folder is guarded by the same list");
    }

    #[test]
    fn the_ninth_category_is_refused_and_names_the_branches() {
        let root = vault_root("branches");
        let vault = root.join(VAULT_FOLDER);
        for name in ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"] {
            let _ = std::fs::create_dir_all(vault.join(name));
        }
        let reuse = category_choice(&root, "Bravo");
        let reuse_name = reuse.unwrap_or(String::new());
        assert_eq!("bravo", reuse_name, "a branch is reused when the name matches case-insensitively");
        let ninth = category_choice(&root, "india");
        let reason = match ninth {
            Ok(value) => {
                assert_ne!("india", value, "a ninth brand-new category is refused, so nothing answers with it");
                value
            }
            Err(text) => text,
        };
        assert!(reason.contains("alpha"), "the reason names what is already there so the agent reuses a branch");
        assert!(!reason.contains("india"), "the refused name is not offered as a branch that exists");
    }

    #[test]
    fn the_token_estimate_never_lands_in_the_file() {
        let root = vault_root("estimate");
        let found = write_note(&root, "notes", "meter", "A body long enough to make an estimate worth showing.", None, None, None);
        assert!(found.is_ok(), "a plain note is written");
        let raw = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("meter.md")).unwrap_or(String::new());
        assert!(!raw.contains("tokens"), "an estimate is this app's number, never a line in the file the person edits");
        let seen = manifest(&root);
        let categories = seen["categories"].as_array().cloned().unwrap_or_default();
        assert_eq!(1usize, categories.len(), "one branch holds one note");
        let files = categories[0]["files"].as_array().cloned().unwrap_or_default();
        assert!(files[0]["tokens"].as_u64().unwrap_or(0u64) > 0u64, "the estimate is reported where the UI reads it");
    }

    #[test]
    fn the_walk_names_the_folder_it_walked() {
        // The Notes plate's foot pill opens the folder this answer names, so the field must be there both
        // when the vault holds notes and when it holds none - an empty shelf is still a place to open.
        let root = vault_root("folder_line");
        let _ = write_note(&root, "notes", "one", "One line.", None, None, None);
        let seen = manifest(&root);
        let named = seen["folder"].as_str().unwrap_or_default().to_string();
        assert!(named.ends_with("vault"), "the answer says which folder it walked: {named}");
        assert!(std::path::Path::new(&named).is_dir(), "the folder it names is on disk");
        let empty = manifest(&vault_root("folder_empty"));
        let bare = empty["folder"].as_str().unwrap_or_default().to_string();
        assert!(bare.ends_with("vault"), "a vault with nothing in it still names itself: {bare}");
    }

    #[test]
    fn the_hidden_history_folder_is_never_a_note_or_a_hit() {
        let root = vault_root("history");
        let _ = std::fs::create_dir_all(history_dir(&root));
        let _ = std::fs::write(history_dir(&root).join(INDEX_FILE), "{\"notes\":[{\"key\":\"notes/needle\",\"previous\":\"quicksilver fox\"}]}");
        let seen = manifest(&root);
        assert_eq!(0u64, seen["notes"].as_u64().unwrap_or(0u64), "the snapshot is not a note the vault holds");
        assert_eq!(0usize, seen["categories"].as_array().cloned().unwrap_or_default().len(), "a hidden folder is not a category");
        let hits = search(&root, "quicksilver", 1usize, 5usize);
        assert_eq!(0usize, hits["matches"].as_array().cloned().unwrap_or_default().len(), "a search never reads the app's own copies back");
    }

    #[test]
    fn a_delta_is_reported_once() {
        let root = vault_root("delta");
        let found = write_note(&root, "notes", "ping", "first line\nsecond line", None, None, None);
        assert!(found.is_ok(), "the note exists before its delta is asked for");
        let first = delta(&root, "notes", "ping");
        assert!(first.is_ok(), "a note the snapshot has never reported answers");
        let body = first.unwrap_or(serde_json::json!({}));
        assert_eq!(true, body["fresh"].as_bool().unwrap_or(false), "the first report is fresh");
        assert!(body["added"].as_u64().unwrap_or(0u64) > 0u64, "the lines the note gained are counted");
        let second = delta(&root, "notes", "ping");
        let again = second.unwrap_or(serde_json::json!({}));
        assert_eq!(false, again["fresh"].as_bool().unwrap_or(true), "the same content is never reported twice");
        assert_eq!(0u64, again["added"].as_u64().unwrap_or(9u64), "a second call about the same note owes nothing");
    }

    #[test]
    fn a_toggle_refuses_a_line_that_moved_and_a_line_inside_code() {
        let root = vault_root("toggle");
        let body = [
            "# Plan",
            "",
            "- [ ] first task",
            "```",
            "- [ ] quoted command",
            "```",
        ].join("\n");
        let found = write_note(&root, "notes", "plan", &body, None, None, None);
        assert!(found.is_ok(), "a plan is a note like any other");
        let raw = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("plan.md")).unwrap_or(String::new());
        let lines = raw.lines().count();
        let mut checkbox_line = 0usize;
        for (at, line) in raw.lines().enumerate() {
            if line.trim_start().starts_with("- [ ] first") {
                checkbox_line = at + 1usize;
            }
        }
        assert!(checkbox_line > 0usize, "the frontmatter moved the checkbox down, and the test found it where it is");
        let moved = toggle_at(&root, "notes", "plan", checkbox_line, "something else entirely", None);
        let code = match moved {
            Ok(value) => {
                assert_ne!("ok", value["status"].as_str().unwrap_or(""), "a moved line has to be refused, not answered");
                StatusCode::OK
            }
            Err((_reason, status)) => status,
        };
        assert_eq!(StatusCode::CONFLICT, code, "a click on a line that no longer holds that text is a conflict, not a silent wrong tick");
        let fenced = toggle_at(&root, "notes", "plan", checkbox_line + 2usize, "- [ ] quoted command", None);
        assert!(fenced.is_err(), "a checkbox inside a code fence is quoted code, never a task");
        let after = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("plan.md")).unwrap_or(String::new());
        assert_eq!(lines, after.lines().count(), "a refused toggle left the file as it was");
    }

    #[test]
    fn a_cyrillic_note_never_panics_on_a_line_cut() {
        let root = vault_root("cyrillic");
        // The note is written in Cyrillic on purpose: a line cut by bytes would land inside a
        // multi-byte character and panic, which is exactly what the char-based walk avoids.
        let body = "- [ ] \u{0412}\u{043e}\u{0432}\u{043b}\u{043e}\u{043d}\u{043e}\u{043c} \u{041c}\u{0435}\u{043d}\u{0432}\u{0435}\u{043b}\u{0435}\u{043e}";
        let found = write_note(&root, "notes", "cyr", body, None, None, None);
        assert!(found.is_ok(), "a note in any alphabet is written");
        let raw = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("cyr.md")).unwrap_or(String::new());
        let mut target = 0usize;
        for (at, line) in raw.lines().enumerate() {
            if line.contains("[ ]") {
                target = at + 1usize;
            }
        }
        assert!(target > 0usize, "the checkbox line was found");
        let flipped = toggle_at(&root, "notes", "cyr", target, "", None);
        assert!(flipped.is_ok(), "the tick moved without cutting a character");
        let after = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("cyr.md")).unwrap_or(String::new());
        assert!(after.contains("[x]"), "the checkbox moved to done");
        let hits = search(&root, "\u{0412}\u{043e}\u{0432}", 1usize, 5usize);
        assert!(hits["matches"].as_array().cloned().unwrap_or_default().len() > 0usize, "a search finds a word in another alphabet");
    }

    #[test]
    fn a_body_that_carries_its_own_header_keeps_only_the_one_the_host_wrote() {
        let root = vault_root("header");
        let body = [
            "---",
            "title: pasted",
            "category: elsewhere",
            "---",
            "",
            "- [ ] the real first task",
        ].join("\n");
        let written = write_note(&root, "notes", "pasted", &body, None, None, None);
        assert!(written.is_ok(), "a body that opens with a header is still a note");
        let raw = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("pasted.md")).unwrap_or(String::new());
        let mut dashes = 0usize;
        for line in raw.lines() {
            if line.trim_end() == "---" {
                dashes += 1usize;
            }
        }
        /* One header per note: the host writes it, so a header that arrived inside the body is dropped
           rather than kept as text that some editor would read as a second block. */
        assert_eq!(2usize, dashes, "the note on disk holds one header, the pair this host wrote");
        assert!(raw.contains("the real first task"), "the text under the pasted header survived the strip");
        let read_back = read_note(&root, "notes", "pasted").unwrap_or(serde_json::json!({}));
        assert_eq!("pasted", read_back["fields"]["title"].as_str().unwrap_or(""), "the title is the name the door got, not the pasted one");
    }

    #[test]
    fn rename_and_delete_move_the_note_without_touching_another_file() {
        let root = vault_root("rename-delete");
        let written = write_note(&root, "notes", "before", "Body text\n", None, None, None);
        assert!(written.is_ok(), "the source note exists");
        let renamed = rename_note(&root, "notes", "before", "after");
        assert!(renamed.is_ok(), "the note can be renamed inside its category");
        assert!(!root.join(VAULT_FOLDER).join("notes").join("before.md").exists());
        assert!(root.join(VAULT_FOLDER).join("notes").join("after.md").is_file());
        let deleted = delete_note(&root, "notes", "after");
        assert!(deleted.is_ok(), "the renamed note can be deleted");
        assert!(!root.join(VAULT_FOLDER).join("notes").join("after.md").exists());
    }

    #[test]
    fn a_checked_box_answers_with_the_state_a_reader_paints() {
        let root = vault_root("checked");
        let body = [
            "# Ticks",
            "",
            "- [ ] open before the click",
        ].join("\n");
        let written = write_note(&root, "notes", "tick", &body, None, None, None);
        assert!(written.is_ok(), "a note with one open box is written");
        let raw = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("tick.md")).unwrap_or(String::new());
        let mut line = 0usize;
        for (at, row) in raw.lines().enumerate() {
            if row.trim_start().starts_with("- [ ] open") {
                line = at + 1usize;
            }
        }
        assert!(line > 0usize, "the open box was found where the preview counts it");
        let Ok(answer) = toggle_at(&root, "notes", "tick", line, "- [ ] open before the click", None) else {
            panic!("a click on a line that still holds exactly that text is answered, not refused");
        };
        assert_eq!(true, answer["checked"].as_bool().unwrap_or(false), "the answer carries the state the row paints after the click");
        assert_eq!(1u64, answer["added"].as_u64().unwrap_or(0u64), "one line moved in");
        assert_eq!(1u64, answer["removed"].as_u64().unwrap_or(0u64), "the same line moved out, not the whole note");
        let after = std::fs::read_to_string(root.join(VAULT_FOLDER).join("notes").join("tick.md")).unwrap_or(String::new());
        assert!(after.contains("[x] open before the click"), "the file holds the tick the click made");
        assert_eq!(raw.len(), after.len(), "a tick rewrote one line and nothing else about the bytes");
    }
}
