//! Package 2, upgrade 1 (second half): the blast radius a signature change leaves behind.
//!
//! The file tools rewrite spans; a span that renames or reshapes a `pub fn`, a `pub struct`, a
//! `pub enum`, a `pub trait` or an HTTP route string does not stop at the file it touched - every
//! call site in the workspace now names something that no longer exists in that shape. This module
//! answers one question after a write: did a public signature move, and where is it referenced?
//!
//! It is a lexical reader, not a parser - the same school as `ast_nav.rs` and the outline scanner:
//! no new crate, nothing that can panic on malformed source, and a verdict that is honest about
//! being a hint. The report rides inside the tool response so the model sees the call sites in the
//! same step it made the change, instead of discovering them one compiler error at a time.

use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

/// How many changed signatures one report names, and how many reference hits one signature may
/// print. The point is the pointer, not the census: a model that must open the file anyway learns
/// the name and the first few places, and `fast_search` owns the rest.
pub const MAX_CHANGED_NAMES: usize = 8;
pub const MAX_HITS_PER_NAME: usize = 12;
/// The walk budget for one reference sweep: files visited and depth. A workspace the size of this
/// repository fits well inside it; a tree that does not gets a report that says it stopped.
const WALK_FILE_CAP: usize = 4000;
const WALK_DEPTH: usize = 8;
/// A source file bigger than this is skipped by the reference sweep, like the outline reader:
/// generated bundles are not call sites, and reading them is how a fast door turns slow.
const SCAN_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Extensions the reference sweep reads. Documents and vendored trees are not call sites; the
/// languages here are the ones this workspace actually wires together.
fn is_source(ext: &str) -> bool {
    matches!(ext, "rs" | "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "py" | "ps1")
}

/// Folders the sweep never enters: build output, dependency caches, the shipped Python runtime,
/// model weights and version-control internals. None of them can hold a call site this report
/// would act on, and all of them are large enough to hide the budget in.
fn is_skipped_dir(name: &str) -> bool {
    matches!(
        name,
        "target" | ".git" | "node_modules" | "models" | "assets" | "dist" | "__pycache__" | "python" | ".venv" | "venv"
    )
}

/// The public items one file's text declares, as (kind, name, the declaration line folded to one
/// space run). `route` names an HTTP path string this file serves or calls. The reader is line
/// based on purpose: a signature that spans lines is folded by its first line, which is the half
/// the model edits and the half the report has to compare.
pub(crate) fn signature_lines(text: &str) -> Vec<(String, String, String)> {
    let mut out: Vec<(String, String, String)> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim_start();
        let folded: String = line.split_whitespace().collect::<Vec<&str>>().join(" ");
        if let Some(rest) = strip_pub(line) {
            let rest = strip_async_unsafe(rest);
            for (keyword, kind) in [("fn", "fn"), ("struct", "struct"), ("enum", "enum"), ("trait", "trait")] {
                if let Some(after) = strip_keyword(rest, keyword) {
                    if let Some(name) = take_ident(after) {
                        out.push((String::from(kind), name, folded.clone()));
                    }
                    break;
                }
            }
        }
        // HTTP route strings: the `("/POST", "/api/tools/x")` arms and the UI's route tables.
        let mut cursor = 0usize;
        while let Some(found) = folded[cursor..].find("\"/api/") {
            let start = cursor + found + 1;
            if let Some(end) = folded[start..].find('"') {
                let route = &folded[start..start + end];
                if route.len() > 5 && route.len() < 120 && !route.contains(' ') {
                    out.push((String::from("route"), route.to_string(), folded.clone()));
                }
                cursor = start + end + 1;
            } else {
                break;
            }
        }
    }
    out
}

fn strip_keyword<'a>(line: &'a str, keyword: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(keyword)?;
    let mut chars = rest.chars();
    match chars.next() {
        Some(' ') | Some('\t') => Some(rest.trim_start()),
        _ => None,
    }
}

/// Strip a leading `pub`, including the parenthesized forms `pub(crate)`, `pub(super)` and
/// `pub(in some::path)`. A bare `pub` with no following keyword or visibility parens is not public
/// surface on its own, so it returns None; `publish`/`public` are not keywords and are skipped too.
fn strip_pub(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("pub")?;
    let after = match rest.chars().next() {
        Some('(') => {
            let close = rest.find(')')?;
            &rest[close + 1..]
        }
        Some(' ') | Some('\t') => rest,
        _ => return None,
    };
    Some(after.trim_start())
}

fn strip_async_unsafe(line: &str) -> &str {
    let line = strip_keyword(line, "async").unwrap_or(line);
    strip_keyword(line, "unsafe").unwrap_or(line)
}

/// The identifier that starts this text, if one does. Generics (`<T>`) and where-clauses stop it.
fn take_ident(text: &str) -> Option<String> {
    let mut name = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            name.push(ch);
        } else {
            break;
        }
    }
    if name.is_empty() {
        return None;
    }
    Some(name)
}

/// What the edit did to the public surface: (kind, name, note) where note is `changed` (the
/// declaration line moved) or `removed` (the item is gone). An added item answers with nothing -
/// a brand-new name has no call site to warn about yet.
pub(crate) fn changed_public_signatures(before: &str, after: &str) -> Vec<(String, String, String)> {
    let mut out: Vec<(String, String, String)> = Vec::new();
    let before_items = signature_lines(before);
    let after_items = signature_lines(after);
    for (kind, name, line) in before_items.iter() {
        if out.len() >= MAX_CHANGED_NAMES {
            break;
        }
        match after_items.iter().find(|(k, n, _)| k == kind && n == name) {
            Some((_, _, now)) => {
                if now != line {
                    out.push((kind.clone(), name.clone(), String::from("changed")));
                }
            }
            None => out.push((kind.clone(), name.clone(), String::from("removed"))),
        }
    }
    out
}

/// Every source file under this root the sweep may read, bounded by depth, folder skips and the
/// file cap. Lexical only: no symlink is followed twice because none is followed at all.
pub(crate) fn source_files(root: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if depth > WALK_DEPTH || out.len() >= WALK_FILE_CAP {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_lowercase();
            let Ok(file_type) = entry.file_type() else { continue };
            if file_type.is_dir() {
                if is_skipped_dir(&name) {
                    continue;
                }
                stack.push((path, depth + 1));
                continue;
            }
            if !file_type.is_file() || out.len() >= WALK_FILE_CAP {
                continue;
            }
            let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            if is_source(&ext) {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// Whether the name appears in this line as a whole word. Route strings contain `/` and `-`, so a
/// name with either character is matched as a plain substring instead - its own slashes are the
/// word boundary a scanner would need anyway.
fn line_hits(line: &str, name: &str) -> bool {
    if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return line.contains(name);
    }
    let mut from = 0usize;
    while let Some(found) = line[from..].find(name) {
        let start = from + found;
        let end = start + name.len();
        let before_ok = !line[..start].chars().next_back().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let after_ok = line[end..].chars().next().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if before_ok && after_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

/// Where this name is referenced across the workspace, as (display path, 1-based line). The file
/// that just changed is skipped - its own declarations are not the blast radius.
pub(crate) fn find_references(root: &Path, name: &str, skip: &Path, cap: usize) -> Vec<(String, usize)> {
    let mut out: Vec<(String, usize)> = Vec::new();
    let skip_key = crate::win::path_key(skip);
    for file in source_files(root) {
        if out.len() >= cap {
            break;
        }
        if crate::win::path_key(&file) == skip_key {
            continue;
        }
        if std::fs::metadata(&file).map(|m| m.len() > SCAN_MAX_FILE_BYTES).unwrap_or(true) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&file) else { continue };
        for (index, line) in text.lines().enumerate() {
            if line_hits(line, name) {
                let shown = match file.strip_prefix(root) {
                    Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
                    Err(_) => file.to_string_lossy().replace('\\', "/"),
                };
                out.push((shown, index + 1));
                if out.len() >= cap {
                    break;
                }
            }
        }
    }
    out
}

/// The comment and string syntax a language uses. C-family languages share `//` and `/* */`; Python
/// and PowerShell mark line comments with `#`. This is what the reference sweep needs to decide which
/// characters are code and which are text to skip.
#[derive(PartialEq, Clone, Copy)]
enum Lang {
    CFamily,
    Python,
    PowerShell,
}

fn lang_of(ext: &str) -> Lang {
    match ext {
        "rs" | "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" => Lang::CFamily,
        "py" => Lang::Python,
        "ps1" => Lang::PowerShell,
        _ => Lang::CFamily,
    }
}

/// Strip comments and string literals from source text, preserving newlines so line numbers stay
/// intact. Every non-newline byte inside a comment or a literal is replaced with a space, so a
/// symbol never matches inside a comment or a string, and word boundaries do not merge across the
/// stripped region. This is a lexical pass - it knows nothing about syntax beyond the literal and
/// comment delimiters, which is all the reference sweep needs to avoid false hits.
pub(crate) fn strip_comments(text: &str, ext: &str) -> String {
    let lang = lang_of(ext);
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        // Line comment: C-family uses `//`, Python and PowerShell use `#`.
        if (lang == Lang::CFamily && b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/')
            || (lang != Lang::CFamily && b == b'#')
        {
            while i < bytes.len() && bytes[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        // Block comment: C-family only. Rust nests them, so a depth counter keeps the close honest.
        if lang == Lang::CFamily && b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                    continue;
                }
                if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                    continue;
                }
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                    continue;
                }
                out.push(' ');
                i += 1;
            }
            continue;
        }
        // Double-quoted string. Python triple-quotes (`"""`) run until the matching close; the
        // ordinary form ends at the next unescaped quote.
        if b == b'"' {
            if lang == Lang::Python && i + 2 < bytes.len() && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
                i += 3;
                while i < bytes.len() {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    if i + 2 < bytes.len() && bytes[i] == b'"' && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
                        i += 3;
                        break;
                    }
                    out.push(' ');
                    i += 1;
                }
                continue;
            }
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    out.push(' ');
                    if i + 1 < bytes.len() {
                        out.push(' ');
                        i += 1;
                    }
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += 1;
            }
            continue;
        }
        // Single-quoted string (Python, PowerShell, JS) or a Rust char literal. Python triple-quotes
        // (`'''`) are handled first; otherwise the literal ends at the next unescaped quote.
        if b == b'\'' {
            if lang == Lang::Python && i + 2 < bytes.len() && bytes[i + 1] == b'\'' && bytes[i + 2] == b'\'' {
                i += 3;
                while i < bytes.len() {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    if i + 2 < bytes.len() && bytes[i] == b'\'' && bytes[i + 1] == b'\'' && bytes[i + 2] == b'\'' {
                        i += 3;
                        break;
                    }
                    out.push(' ');
                    i += 1;
                }
                continue;
            }
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    out.push(' ');
                    if i + 1 < bytes.len() {
                        out.push(' ');
                        i += 1;
                    }
                    continue;
                }
                if bytes[i] == b'\'' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += 1;
            }
            continue;
        }
        // Backtick template literal: JS and TypeScript only.
        if lang == Lang::CFamily && b == b'`' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    out.push(' ');
                    if i + 1 < bytes.len() {
                        out.push(' ');
                        i += 1;
                    }
                    continue;
                }
                if bytes[i] == b'`' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += 1;
            }
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

/// Whether a line declares the named symbol. The declaration keyword for the language sits directly
/// before the name (allowing for `pub`, visibility parens, `async` and `unsafe` in Rust), so `fn
/// alpha()` is a definition but `alpha()` is not. A name that is not preceded by a declaration
/// keyword is a use, whatever the line otherwise says.
pub(crate) fn is_definition_line(line: &str, name: &str, ext: &str) -> bool {
    let lang = lang_of(ext);
    let keywords: &[&str] = match lang {
        Lang::CFamily => {
            if ext == "rs" {
                &["fn", "struct", "enum", "trait", "impl", "const", "let", "static", "type"]
            } else {
                &["function", "class", "const", "let", "var"]
            }
        }
        Lang::Python => &["def", "class"],
        Lang::PowerShell => &["function"],
    };
    for keyword in keywords {
        // Find the keyword as a whole word, then require the name to follow it (with only
        // whitespace and Rust's visibility/qualifier tokens in between).
        if let Some(start) = find_word(line, keyword) {
            let rest = &line[start + keyword.len()..];
            let trimmed = rest.trim_start();
            // In Rust, `pub`, `pub(crate)`, `async` and `unsafe` may sit between the keyword and the
            // name; in other languages only whitespace is allowed.
            let after_keyword = if ext == "rs" {
                trim_rust_qualifiers(trimmed)
            } else {
                trimmed
            };
            if !after_keyword.starts_with(name) {
                continue;
            }
            // The character after the name must not be an identifier character, so `fn alpha`
            // matches but `fn alphabeta` does not.
            let rest = &after_keyword[name.len()..];
            if rest.is_empty() || !is_ident_char(rest.chars().next().unwrap()) {
                return true;
            }
        }
    }
    false
}

/// Whether a byte is an identifier character (ASCII letter, digit or underscore). Used to confirm a
/// word boundary after a name.
fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Consume Rust visibility and modifier tokens that may sit between a declaration keyword and the
/// name: `pub`, `pub(crate)`, `pub(super)`, `pub(in path)`, `async`, `unsafe`, `static`, `const`.
fn trim_rust_qualifiers(text: &str) -> &str {
    let mut rest = text;
    loop {
        let t = rest.trim_start();
        if t.starts_with("pub") {
            let after = &t[3..];
            if let Some(c) = after.chars().next() {
                if c == '(' {
                    if let Some(close) = after.find(')') {
                        rest = &after[close + 1..];
                        continue;
                    }
                } else if c.is_ascii_whitespace() {
                    rest = after;
                    continue;
                }
            }
        }
        for kw in ["async", "unsafe", "static", "const"] {
            if let Some(rest2) = t.strip_prefix(kw) {
                if rest2.is_empty() || rest2.starts_with(' ') || rest2.starts_with('\t') {
                    rest = rest2;
                    continue;
                }
            }
        }
        break;
    }
    rest.trim_start()
}

/// Find a whole-word occurrence of `word` in `line`, returning its byte offset or None. A word
/// boundary is an identifier character (ASCII letter, digit, underscore), so `alpha` does not match
/// inside `alphabeta` or `_alpha`.
fn find_word(line: &str, word: &str) -> Option<usize> {
    let mut from = 0usize;
    while let Some(found) = line[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before_ok = line[..start].chars().next_back().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        let after_ok = line[end..].chars().next().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if before_ok && after_ok {
            return Some(start);
        }
        from = start + 1;
    }
    None
}

/// Whether a file is a test file. A test lives in a file whose name carries `test` or `spec`, or in
/// a folder named `tests`, so the reference sweep can group those hits apart from implementation.
pub(crate) fn is_test_file(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.contains("test") || name.contains("spec") {
        return true;
    }
    for component in path.components() {
        if let std::path::Component::Normal(c) = component {
            if c.to_string_lossy().eq_ignore_ascii_case("tests") {
                return true;
            }
        }
    }
    false
}

/// The reference sweep grouped by role: `definitions` (where the name is declared), `implementation`
/// (uses in ordinary code) and `tests` (uses in test files). Each hit carries the display path, the
/// 1-based line and the trimmed source line. Matching is word-boundary and comment-aware, so a name
/// inside a comment or a string literal is never counted. The file that just changed is skipped, as
/// with the flat sweep, because its own declaration is not the blast radius.
pub(crate) fn find_references_grouped(root: &Path, name: &str, skip: &Path, cap: usize) -> Value {
    let mut definitions: Vec<Value> = Vec::new();
    let mut implementation: Vec<Value> = Vec::new();
    let mut tests: Vec<Value> = Vec::new();
    let skip_key = crate::win::path_key(skip);
    for file in source_files(root) {
        if definitions.len() + implementation.len() + tests.len() >= cap {
            break;
        }
        if crate::win::path_key(&file) == skip_key {
            continue;
        }
        if std::fs::metadata(&file).map(|m| m.len() > SCAN_MAX_FILE_BYTES).unwrap_or(true) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&file) else { continue };
        let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("");
        let stripped = strip_comments(&text, ext);
        let original_lines: Vec<&str> = text.lines().collect();
        let test_file = is_test_file(&file);
        for (index, line) in stripped.lines().enumerate() {
            if !line_hits(line, name) {
                continue;
            }
            let shown = match file.strip_prefix(root) {
                Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
                Err(_) => file.to_string_lossy().replace('\\', "/"),
            };
            // The line the model sees keeps its comments and literals; matching happened on the
            // stripped copy so a name in a comment or string never counts.
            let display = original_lines.get(index).copied().unwrap_or("").trim();
            let entry = serde_json::json!({
                "file": shown,
                "line": index + 1,
                "text": display.to_string()
            });
            if is_definition_line(line, name, ext) {
                definitions.push(entry);
            } else if test_file {
                tests.push(entry);
            } else {
                implementation.push(entry);
            }
            if definitions.len() + implementation.len() + tests.len() >= cap {
                break;
            }
        }
    }
    serde_json::json!({
        "definitions": definitions,
        "implementation": implementation,
        "tests": tests,
        "total": definitions.len() + implementation.len() + tests.len()
    })
}

/// The report a write door attaches when the edit moved public surface: the changed names, their
/// reference sites, and the one sentence the task names - `Signature changed; references found
/// at: ...`. `None` when the public surface did not move, which is every ordinary edit.
pub(crate) fn signature_impact(root: &Path, before: &str, after: &str, edited: &Path) -> Option<Value> {
    let changes = changed_public_signatures(before, after);
    if changes.is_empty() {
        return None;
    }
    let mut changed: Vec<Value> = Vec::new();
    let mut references: Vec<Value> = Vec::new();
    let mut sentence: Vec<String> = Vec::new();
    for (kind, name, note) in changes.iter() {
        changed.push(serde_json::json!({ "kind": kind, "name": name, "note": note }));
        let hits = find_references(root, name, edited, MAX_HITS_PER_NAME);
        let rows: Vec<Value> = hits.iter().map(|(file, line)| serde_json::json!({ "file": file, "line": line })).collect();
        for (file, line) in hits.iter().take(6) {
            sentence.push(format!("{file}:{line}"));
        }
        references.push(serde_json::json!({ "name": name, "hits": rows, "more": hits.len() >= MAX_HITS_PER_NAME }));
    }
    let note = if sentence.is_empty() {
        format!(
            "Signature changed ({}); no reference found in the workspace sources - the name may be reached through a macro, a generated file or another language",
            changes.iter().map(|(k, n, _)| format!("{k} {n}")).collect::<Vec<String>>().join(", ")
        )
    } else {
        format!(
            "Signature changed; references found at: {}. Re-check these call sites before finishing.",
            sentence.join(", ")
        )
    };
    let mut map = Map::new();
    map.insert(String::from("changed"), Value::Array(changed));
    map.insert(String::from("references"), Value::Array(references));
    map.insert(String::from("note"), Value::String(note));
    Some(Value::Object(map))
}

#[cfg(test)]
mod guards {
    use super::*;

    const RUST_SAMPLE: &str = "\
pub struct Gate { pub open: bool }

pub fn check_gate(g: &Gate) -> bool {
    g.open
}

pub(crate) fn hidden() {}

trait Private { fn no(&self); }

fn main() {
    let _ = check_gate(&Gate { open: true });
}
";

    #[test]
    fn the_reader_names_the_public_items_and_skips_the_private_ones() {
        let items = signature_lines(RUST_SAMPLE);
        let names: Vec<&str> = items.iter().map(|(_, n, _)| n.as_str()).collect();
        assert!(names.contains(&"Gate"), "a pub struct is public surface: {names:?}");
        assert!(names.contains(&"check_gate"), "a pub fn is public surface: {names:?}");
        assert!(names.contains(&"hidden"), "pub(crate) is workspace-visible surface: {names:?}");
        assert!(!names.contains(&"Private"), "a bare trait is not public surface: {names:?}");
        assert!(!names.contains(&"main"), "a bare fn is not public surface: {names:?}");
    }

    #[test]
    fn a_route_string_is_public_surface_too() {
        let items = signature_lines(r#"("POST", "/api/tools/multi_edit") => { run() }"#);
        assert!(items.iter().any(|(k, n, _)| k == "route" && n == "/api/tools/multi_edit"), "the route is named: {items:?}");
    }

    #[test]
    fn a_changed_signature_and_a_removed_item_are_both_reported() {
        let after = RUST_SAMPLE.replace("pub fn check_gate(g: &Gate) -> bool {", "pub fn check_gate(g: &Gate, strict: bool) -> bool {");
        let changes = changed_public_signatures(RUST_SAMPLE, &after);
        assert!(changes.iter().any(|(k, n, note)| k == "fn" && n == "check_gate" && note == "changed"), "{changes:?}");
        let shrunk = RUST_SAMPLE.replace("pub struct Gate { pub open: bool }", "// gone");
        let changes = changed_public_signatures(RUST_SAMPLE, &shrunk);
        assert!(changes.iter().any(|(k, n, note)| k == "struct" && n == "Gate" && note == "removed"), "{changes:?}");
        let same = changed_public_signatures(RUST_SAMPLE, RUST_SAMPLE);
        assert!(same.is_empty(), "an untouched file moves no surface: {same:?}");
    }

    #[test]
    fn references_land_on_the_line_that_holds_the_name() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-ast-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).expect("the sample tree is made");
        std::fs::write(dir.join("src/lib.rs"), "pub fn alpha() {}\n").expect("the declaration");
        std::fs::write(dir.join("src/use.rs"), "fn run() {\n    alpha();\n}\n").expect("the call site");
        std::fs::write(dir.join("src/skipme.rs"), "fn other() { alphabeta(); } // not this name\n").expect("the decoy");
        let hits = find_references(&dir, "alpha", &dir.join("src/lib.rs"), 12);
        assert_eq!(hits.len(), 1, "one call site, word-boundary matched: {hits:?}");
        assert_eq!(hits[0].0, "src/use.rs", "the path is shown against the root");
        assert_eq!(hits[0].1, 2, "the line is 1-based where the call sits");
        let impact = signature_impact(
            &dir,
            "pub fn alpha() {}\n",
            "pub fn alpha(flag: bool) {}\n",
            &dir.join("src/lib.rs"),
        );
        let report = impact.expect("a changed signature reports");
        assert!(report["note"].as_str().unwrap_or("").starts_with("Signature changed; references found at:"), "{}", report["note"]);
        assert_eq!(report["changed"][0]["name"].as_str(), Some("alpha"));
        assert_eq!(report["references"][0]["hits"][0]["line"].as_u64(), Some(2));
        assert!(signature_impact(&dir, "pub fn alpha() {}\n", "pub fn alpha() {}\n", &dir.join("src/lib.rs")).is_none(), "no change, no report");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
