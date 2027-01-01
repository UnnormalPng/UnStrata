use crate::cli::term::{clip_visible_pub, term_width_pub, visible_len_pub};
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

const MAX_HISTORY: usize = 500;

pub enum ReadResult {
    Line(String),
    Interrupted,
    Eof,
}

pub struct LineEditor {
    history: Vec<String>,
    history_path: Option<PathBuf>,
}

pub fn default_history_path(data_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(d) = data_dir {
        return Some(d.join("cli_history.txt"));
    }
    if let Ok(d) = std::env::var("UNSTRATA_DATA_DIR") {
        let t = d.trim();
        if !t.is_empty() {
            return Some(PathBuf::from(t).join("cli_history.txt"));
        }
    }
    if let Ok(la) = std::env::var("LOCALAPPDATA") {
        let t = la.trim();
        if !t.is_empty() {
            return Some(PathBuf::from(t).join("UnStrata_V2").join("cli_history.txt"));
        }
    }
    None
}

impl LineEditor {
    pub fn new(history_path: Option<PathBuf>) -> Self {
        let mut history = Vec::new();
        if let Some(ref p) = history_path {
            if let Ok(text) = fs::read_to_string(p) {
                for line in text.lines() {
                    let unescaped = unescape_history_line(line);
                    if !unescaped.trim().is_empty() && !is_sensitive_line(&unescaped) {
                        history.push(unescaped);
                    }
                }
                if history.len() > MAX_HISTORY {
                    let drop_n = history.len() - MAX_HISTORY;
                    history.drain(..drop_n);
                }
            }
        }
        Self { history, history_path }
    }

    pub fn push_history(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() || is_sensitive_line(trimmed) {
            return;
        }
        if self.history.last().map(String::as_str) == Some(trimmed) {
            return;
        }
        self.history.push(trimmed.to_string());
        if self.history.len() > MAX_HISTORY {
            let drop_n = self.history.len() - MAX_HISTORY;
            self.history.drain(..drop_n);
        }
        self.save_history();
    }

    fn save_history(&self) {
        let Some(ref p) = self.history_path else { return; };
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut out = String::new();
        for item in &self.history {
            out.push_str(&escape_history_line(item));
            out.push('\n');
        }
        let _ = fs::write(p, out);
    }

    pub fn read_line(&mut self, prompt: &str) -> ReadResult {
        if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
            return read_line_fallback(prompt);
        }
        #[cfg(windows)]
        {
            match read_line_win32(prompt, &self.history) {
                Some(res) => {
                    if let ReadResult::Line(ref s) = res {
                        self.push_history(s);
                    }
                    res
                }
                None => read_line_fallback(prompt),
            }
        }
        #[cfg(not(windows))]
        {
            read_line_fallback(prompt)
        }
    }
}

pub fn read_secret(prompt: &str) -> Option<String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        print!("{prompt}");
        let _ = io::stdout().flush();
        let mut line = String::new();
        match io::stdin().lock().read_line(&mut line) {
            Ok(0) | Err(_) => return None,
            Ok(_) => return Some(line.trim().to_string()),
        }
    }
    #[cfg(windows)]
    {
        read_secret_win32(prompt)
    }
    #[cfg(not(windows))]
    {
        print!("{prompt}");
        let _ = io::stdout().flush();
        let mut line = String::new();
        match io::stdin().lock().read_line(&mut line) {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(line.trim().to_string()),
        }
    }
}

fn read_line_fallback(prompt: &str) -> ReadResult {
    print!("{prompt}");
    let _ = io::stdout().flush();
    let mut line = String::new();
    match io::stdin().lock().read_line(&mut line) {
        Ok(0) => ReadResult::Eof,
        Ok(_) => ReadResult::Line(line.trim_end_matches(['\r', '\n']).to_string()),
        Err(_) => ReadResult::Eof,
    }
}

fn escape_history_line(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n").replace('\r', "")
}

fn unescape_history_line(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn is_sensitive_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    if lower.starts_with("/keys ") || lower == "/keys" {
        return true;
    }
    if lower.starts_with("/cloud ") && line.split_whitespace().count() >= 4 {
        return true;
    }
    for marker in [
        "sk-",
        "tvly-",
        "bsa",
        "apikey",
        "api_key",
        "bearer ",
        "ghp_",
        "hf_",
    ] {
        if lower.contains(marker) {
            return true;
        }
    }
    false
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    if i == 0 {
        return 0;
    }
    i -= 1;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    if i >= s.len() {
        return s.len();
    }
    i += 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn prev_word_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 {
        let p = prev_char_boundary(s, i);
        let ch = s[p..i].chars().next().unwrap_or(' ');
        if !ch.is_whitespace() {
            break;
        }
        i = p;
    }
    while i > 0 {
        let p = prev_char_boundary(s, i);
        let ch = s[p..i].chars().next().unwrap_or(' ');
        if ch.is_whitespace() {
            break;
        }
        i = p;
    }
    i
}

fn next_word_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() {
        let n = next_char_boundary(s, i);
        let ch = s[i..n].chars().next().unwrap_or(' ');
        if ch.is_whitespace() {
            break;
        }
        i = n;
    }
    while i < s.len() {
        let n = next_char_boundary(s, i);
        let ch = s[i..n].chars().next().unwrap_or(' ');
        if !ch.is_whitespace() {
            break;
        }
        i = n;
    }
    i
}

fn line_bounds_at(s: &str, idx: usize) -> (usize, usize) {
    let idx = idx.min(s.len());
    let start = s[..idx].rfind('\n').map(|p| p + 1).unwrap_or(0);
    let end = s[idx..].find('\n').map(|p| idx + p).unwrap_or(s.len());
    (start, end)
}

// ===========================================================================
// Tab Autocomplete (slash commands, subcommands, @mentions & workspace files)
// ===========================================================================

const SLASH_COMMANDS: &[&str] = &[
    "/auto", "/bridge", "/cd", "/checkpoint", "/clear", "/cloud",
    "/config", "/copy", "/delete-session", "/desktop", "/directive", "/engine",
    "/exit", "/ext-help", "/extract", "/help", "/instructions", "/jobs",
    "/keys", "/local", "/manual", "/mcp", "/memory", "/mentions",
    "/model", "/models", "/modular", "/modules", "/native", "/new",
    "/note", "/notes", "/plan", "/project", "/quit", "/research",
    "/resume", "/rewind", "/role", "/save", "/schema", "/search",
    "/serving", "/sessions", "/skill", "/skills", "/static-check", "/sys",
    "/tasks", "/think", "/turn-versions", "/undo", "/updates", "/usage",
    "/vision", "/voice", "/web", "/workspace",
];

fn longest_common_prefix(items: &[String]) -> String {
    let Some(first) = items.first() else {
        return String::new();
    };
    let mut prefix: Vec<char> = first.chars().collect();
    for item in &items[1..] {
        let mut keep = 0usize;
        for (a, b) in prefix.iter().zip(item.chars()) {
            if *a == b {
                keep += 1;
            } else {
                break;
            }
        }
        prefix.truncate(keep);
        if prefix.is_empty() {
            break;
        }
    }
    prefix.into_iter().collect()
}

fn compute_completions(buf: &str, cursor: usize) -> Option<(usize, usize, Vec<String>)> {
    let before = &buf[..cursor.min(buf.len())];
    if before.contains('\n') {
        return None;
    }
    let tok_start = before
        .rfind(char::is_whitespace)
        .map(|p| p + before[p..].chars().next().map(char::len_utf8).unwrap_or(1))
        .unwrap_or(0);
    let tok = &before[tok_start..];

    // 1. Top-level slash command
    if tok_start == 0 && tok.starts_with('/') {
        let matches: Vec<String> = SLASH_COMMANDS
            .iter()
            .filter(|c| c.starts_with(tok))
            .map(|c| (*c).to_string())
            .collect();
        if !matches.is_empty() {
            return Some((tok_start, cursor, matches));
        }
        return None;
    }

    // 2. Subcommands for key slash commands
    if before.starts_with('/') {
        let parts: Vec<&str> = before.split_whitespace().collect();
        let trailing_space = before.ends_with(char::is_whitespace);
        let cmd = parts.first().copied().unwrap_or("");
        let sub_list: Option<&[&str]> = match (cmd, parts.len(), trailing_space) {
            ("/config", 1, true) | ("/config", 2, false) => Some(&[
                "app-settings", "chat", "desktop", "directive", "help", "idle-timeout", "lang", "loop", "max-steps",
                "min-p", "mode", "mtp", "output", "presence-penalty", "profile", "repeat-penalty",
                "strict-openai", "subagents", "system", "temp", "thinking", "timeout", "top-k", "top-p",
                "vision-fallback",
            ]),
            ("/config", 2, true) | ("/config", 3, false)
                if matches!(parts.get(1).copied(), Some("timeout" | "idle-timeout")) =>
            {
                Some(&["off", "60", "120", "300", "600"])
            }
            ("/config", 2, true) | ("/config", 3, false) if parts.get(1).copied() == Some("lang") => {
                Some(&["block_cjk", "off", "strict_english"])
            }
            ("/config", 2, true) | ("/config", 3, false) if parts.get(1).copied() == Some("vision-fallback") => {
                Some(&["auto", "mmproj", "xray"])
            }
            ("/config", 2, true) | ("/config", 3, false) if parts.get(1).copied() == Some("mtp") => {
                Some(&["auto", "off", "on"])
            }
            ("/config", 2, true) | ("/config", 3, false) if parts.get(1).copied() == Some("subagents") => {
                Some(&["off", "on"])
            }
            ("/config", 2, true) | ("/config", 3, false) if parts.get(1).copied() == Some("directive") => {
                Some(&["clear", "set", "show"])
            }
            ("/config", 2, true) | ("/config", 3, false) if parts.get(1).copied() == Some("app-settings") => {
                Some(&["json", "show"])
            }
            ("/keys", 1, true) | ("/keys", 2, false) => Some(&["clear", "help", "set", "show"]),
            ("/keys", 2, true) | ("/keys", 3, false)
                if matches!(parts.get(1).copied(), Some("set" | "clear")) =>
            {
                Some(&["brave", "cloud", "exa", "tavily"])
            }
            ("/web", 1, true) | ("/web", 2, false) => Some(&[
                "allow", "crawl", "deny", "help", "open", "provider", "proxy", "read", "reader",
                "results", "search", "searxng", "show",
            ]),
            ("/web", 2, true) | ("/web", 3, false) if parts.get(1).copied() == Some("provider") => {
                Some(&["auto", "brave", "ddg", "exa", "searxng", "tavily"])
            }
            ("/web", 2, true) | ("/web", 3, false) if parts.get(1).copied() == Some("reader") => {
                Some(&["direct", "jina"])
            }
            ("/research", 1, true) | ("/research", 2, false) => {
                Some(&["cancel", "resume", "start", "status"])
            }
            ("/engine", 1, true) | ("/engine", 2, false) => Some(&[
                "bridge", "channels", "config", "ctx-refusals", "fetch-models", "help", "kind",
                "ladder", "load", "logs", "model-preset", "moe-plan", "packs", "presets",
                "profile", "reap-strays", "reset", "restart", "route", "self-test", "start",
                "status", "stop", "unload", "updater", "updates",
            ]),
            ("/bridge", 1, true) | ("/bridge", 2, false) => {
                Some(&["claude-code", "cline", "opencode"])
            }
            ("/updates", 1, true) | ("/updates", 2, false) => Some(&["apply", "check", "progress"]),
            ("/directive", 1, true) | ("/directive", 2, false) => Some(&["clear", "set", "show"]),
            ("/models", 1, true) | ("/models", 2, false) => Some(&[
                "add", "catalog", "check", "dir", "dirs", "list", "local", "preset", "pull",
                "remote", "remove", "scan", "search", "settings", "status", "unload",
            ]),
            ("/sys", 1, true) | ("/sys", 2, false) => Some(&[
                "bench-disk", "bug-report", "compaction", "diag", "drives", "hw", "metrics", "watch",
            ]),
            ("/workspace", 1, true) | ("/workspace", 2, false) | ("/cd", 1, true) | ("/cd", 2, false) => {
                Some(&["clear", "list", "pick", "set", "show"])
            }
            ("/project", 1, true) | ("/project", 2, false) => Some(&["list", "save"]),
            ("/checkpoint", 1, true) | ("/checkpoint", 2, false) => {
                Some(&["diff", "list", "prune", "restore"])
            }
            ("/memory", 1, true) | ("/memory", 2, false) => Some(&["list", "save"]),
            ("/instructions", 1, true) | ("/instructions", 2, false) => {
                Some(&["delete", "list", "save", "save-json"])
            }
            ("/schema", 1, true) | ("/schema", 2, false) => {
                Some(&["delete", "list", "save", "save-json"])
            }
            ("/tasks", 1, true) | ("/tasks", 2, false) => Some(&["list", "save"]),
            ("/turn-versions", 1, true) | ("/turn-versions", 2, false) => Some(&["list", "save"]),
            ("/note", 1, true) | ("/note", 2, false) => Some(&[
                "delete", "delta", "links", "manifest", "read", "rename", "toggle", "touch",
                "verify", "write",
            ]),
            ("/mcp", 1, true) | ("/mcp", 2, false) => {
                Some(&["add", "list", "probe", "remove", "toggle", "update"])
            }
            ("/modules", 1, true) | ("/modules", 2, false) => {
                Some(&["install", "list", "remove", "state", "verify"])
            }
            ("/modular", 1, true) | ("/modular", 2, false) => {
                Some(&["grant", "list", "reload", "run", "run-json", "toggle"])
            }
            ("/role", 1, true) | ("/role", 2, false) => Some(&["ask", "ask-json", "list", "run"]),
            ("/voice", 1, true) | ("/voice", 2, false) => Some(&["status", "transcribe"]),
            ("/vision", 1, true) | ("/vision", 2, false) => {
                Some(&["ask", "config", "inspect", "ui-map", "zoom"])
            }
            ("/desktop", 1, true) | ("/desktop", 2, false) => {
                Some(&["act", "action", "inspect", "observe", "status"])
            }
            ("/serving", 1, true) | ("/serving", 2, false) => {
                Some(&["agent-tools", "control", "pending", "providers", "runtime", "status"])
            }
            ("/jobs", 1, true) | ("/jobs", 2, false) => Some(&["kill", "poll"]),
            ("/native", 1, true) | ("/native", 2, false) => Some(&[
                "diff", "engine-export", "local", "local-add", "local-browse", "local-inspect",
                "local-preview", "logs", "models-settings", "settings", "tune", "window",
            ]),
            ("/think", 1, true) | ("/think", 2, false) => {
                Some(&["auto", "default", "high", "low", "max", "medium", "off", "show", "view"])
            }
            _ => None,
        };
        if let Some(cands) = sub_list {
            let prefix = if trailing_space { "" } else { tok };
            let start = if trailing_space { cursor } else { tok_start };
            let matches: Vec<String> = cands
                .iter()
                .filter(|s| s.starts_with(prefix))
                .map(|s| (*s).to_string())
                .collect();
            if !matches.is_empty() {
                return Some((start, cursor, matches));
            }
        }
    }

    // 3. @mentions & workspace path completion
    if let Some(at_tail) = tok.strip_prefix('@') {
        let mut matches: Vec<String> = Vec::new();
        for kw in ["@clip", "@git", "@note:", "@notes", "@skill:"] {
            if kw.starts_with(tok) {
                matches.push(kw.to_string());
            }
        }
        let norm = at_tail.replace('\\', "/");
        let (dir_part, name_prefix) = match norm.rfind('/') {
            Some(pos) => (&norm[..=pos], &norm[pos + 1..]),
            None => ("", norm.as_str()),
        };
        let search_dir = if dir_part.is_empty() {
            PathBuf::from(".")
        } else {
            PathBuf::from(dir_part)
        };
        if let Ok(rd) = fs::read_dir(&search_dir) {
            let mut file_hits: Vec<String> = Vec::new();
            for entry in rd.flatten() {
                let fname = entry.file_name().to_string_lossy().to_string();
                if !name_prefix.is_empty() && !fname.to_ascii_lowercase().starts_with(&name_prefix.to_ascii_lowercase()) {
                    continue;
                }
                if name_prefix.is_empty() && fname.starts_with('.') {
                    continue;
                }
                let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
                let mut cand = format!("@{dir_part}{fname}");
                if is_dir {
                    cand.push('/');
                }
                file_hits.push(cand);
                if file_hits.len() >= 40 {
                    break;
                }
            }
            file_hits.sort();
            matches.extend(file_hits);
        }
        if !matches.is_empty() {
            return Some((tok_start, cursor, matches));
        }
    }

    None
}

// ===========================================================================
// Viewport Renderer (zero-wrap guarantee across narrow terminals & Unicode)
// ===========================================================================

fn slice_for_viewport(line: &str, cursor_byte: Option<usize>, max_cols: usize) -> (String, usize) {
    let max_cols = max_cols.max(4);
    let total_cols = visible_len_pub(line);
    if total_cols <= max_cols {
        let cur_col = cursor_byte
            .map(|b| visible_len_pub(&line[..b.min(line.len())]))
            .unwrap_or(total_cols);
        return (line.to_string(), cur_col);
    }

    let c_byte = cursor_byte.unwrap_or(0).min(line.len());
    let mut char_bounds: Vec<(usize, usize, usize)> = Vec::new();
    let mut acc_col = 0usize;
    let mut cur_char_idx = 0usize;
    for (idx, (b_idx, ch)) in line.char_indices().enumerate() {
        if b_idx < c_byte {
            cur_char_idx = idx + 1;
        }
        let mut tmp = [0u8; 4];
        let w = visible_len_pub(ch.encode_utf8(&mut tmp));
        char_bounds.push((b_idx, b_idx + ch.len_utf8(), w));
        acc_col += w;
    }
    let _ = acc_col;

    // Choose a window [start_idx..end_idx) that includes cur_char_idx
    let mut start_idx = 0usize;
    let col_of = |ci: usize| -> usize {
        char_bounds[..ci].iter().map(|x| x.2).sum()
    };
    let cur_abs_col = col_of(cur_char_idx);
    let inner_budget = max_cols.saturating_sub(2).max(2);

    if cur_abs_col > inner_budget {
        let want_start_col = cur_abs_col.saturating_sub(inner_budget);
        let mut c = 0usize;
        for (i, item) in char_bounds.iter().enumerate() {
            if c >= want_start_col {
                start_idx = i;
                break;
            }
            c += item.2;
        }
    }
    let left_ellip = start_idx > 0;
    let mut used = if left_ellip { 1 } else { 0 };
    let mut end_idx = start_idx;
    for item in &char_bounds[start_idx..] {
        if used + item.2 > max_cols.saturating_sub(1) {
            break;
        }
        used += item.2;
        end_idx += 1;
    }
    let right_ellip = end_idx < char_bounds.len();

    let byte_start = char_bounds.get(start_idx).map(|x| x.0).unwrap_or(line.len());
    let byte_end = if end_idx == 0 {
        0
    } else {
        char_bounds[end_idx - 1].1
    };

    let mut out = String::new();
    let mut cur_vis_col = 0usize;
    if left_ellip {
        out.push('<');
        cur_vis_col += 1;
    }
    let seg = &line[byte_start..byte_end];
    out.push_str(seg);
    if c_byte >= byte_start && c_byte <= byte_end {
        cur_vis_col += visible_len_pub(&line[byte_start..c_byte]);
    } else if c_byte > byte_end {
        cur_vis_col += visible_len_pub(seg);
    }
    if right_ellip {
        out.push('>');
    }
    (out, cur_vis_col)
}

fn editor_frame(
    prompt: &str,
    buf: &str,
    cursor: usize,
    prev_cursor_row: usize,
    term_w: usize,
) -> (String, usize) {
    let term_w = term_w.max(20);
    // Clip prompt rows before painting so terminal wrapping cannot invalidate row math.
    // The last row keeps enough room for the continuation and input viewport.
    let normalized_prompt = prompt.replace("\r\n", "\n").replace('\r', "");
    let prompt_line_count = normalized_prompt.split('\n').count();
    let last_prompt_row = prompt_line_count.saturating_sub(1);
    let prompt_lines: Vec<String> = normalized_prompt
        .split('\n')
        .enumerate()
        .map(|(index, row)| {
            let width = if index == last_prompt_row {
                term_w.saturating_sub(7).max(1)
            } else {
                term_w.saturating_sub(1)
            };
            clip_visible_pub(row, width, false)
        })
        .collect();
    let normalized_prompt = prompt_lines.join("\n");
    let prompt_rows = prompt_lines.len().saturating_sub(1);
    let prompt_last_w = prompt_lines.last().map(|row| visible_len_pub(row)).unwrap_or(0);
    let cont_prompt = "  .. ";
    let cont_w = cont_prompt.len();

    let mut lines: Vec<&str> = buf.split('\n').collect();
    if lines.is_empty() {
        lines.push("");
    }

    // Locate cursor (row, byte offset within row).
    let mut rem = cursor.min(buf.len());
    let mut cur_row = 0usize;
    let mut cur_in_row = 0usize;
    for (r, l) in lines.iter().enumerate() {
        if rem <= l.len() {
            cur_row = r;
            cur_in_row = rem;
            break;
        }
        rem = rem.saturating_sub(l.len() + 1);
    }

    let mut frame = String::with_capacity(buf.len() + prompt.len() + 64);
    // prev_cursor_row is an absolute row, including the prompt rows. Move to
    // the first prompt row before clearing the previous frame.
    if prev_cursor_row > 0 {
        frame.push_str(&format!("\x1b[{}A", prev_cursor_row));
    }
    frame.push_str("\r\x1b[J");

    let mut target_col = 0usize;
    for (r, l) in lines.iter().enumerate() {
        if r > 0 {
            frame.push_str("\r\n");
        }
        let (p_str, p_w) = if r == 0 {
            (normalized_prompt.as_str(), prompt_last_w)
        } else {
            (cont_prompt, cont_w)
        };
        let avail = term_w.saturating_sub(p_w + 1).max(6);
        let c_opt = if r == cur_row { Some(cur_in_row) } else { None };
        let (vis_text, vis_cur) = slice_for_viewport(l, c_opt, avail);
        if r == 0 {
            frame.push_str(&p_str.replace('\n', "\r\n"));
        } else {
            frame.push_str(p_str);
        }
        frame.push_str(&vis_text);
        if r == cur_row {
            target_col = p_w + vis_cur;
        }
    }

    let down_rows = lines.len().saturating_sub(1).saturating_sub(cur_row);
    if down_rows > 0 {
        frame.push_str(&format!("\x1b[{}A", down_rows));
    }
    frame.push('\r');
    if target_col > 0 {
        frame.push_str(&format!("\x1b[{}C", target_col));
    }

    (frame, prompt_rows + cur_row)
}

#[cfg(windows)]
fn render_editor(
    prompt: &str,
    buf: &str,
    cursor: usize,
    prev_cursor_row: &mut usize,
) {
    let (frame, cursor_row) = editor_frame(
        prompt,
        buf,
        cursor,
        *prev_cursor_row,
        term_width_pub(),
    );
    let mut out = io::stdout().lock();
    let _ = out.write_all(frame.as_bytes());
    let _ = out.flush();
    *prev_cursor_row = cursor_row;
}

fn finish_editor_sequence(buf: &str, prev_cursor_row: usize, prompt: &str) -> String {
    let prompt_rows = prompt.replace("\r\n", "\n").replace('\r', "")
        .split('\n').count().saturating_sub(1);
    let cur_row = prev_cursor_row.saturating_sub(prompt_rows);
    let total_rows = buf.split('\n').count().max(1);
    let down = total_rows.saturating_sub(1).saturating_sub(cur_row);
    let mut sequence = String::new();
    if down > 0 {
        sequence.push_str(&format!("\x1b[{}B", down));
    }
    sequence.push_str("\r\n");
    sequence
}

#[cfg(windows)]
fn finish_editor_frame(buf: &str, prev_cursor_row: usize, prompt: &str) {
    let sequence = finish_editor_sequence(buf, prev_cursor_row, prompt);
    let mut out = io::stdout().lock();
    let _ = out.write_all(sequence.as_bytes());
    let _ = out.flush();
}

// ===========================================================================
// Win32 Raw Console Input (ReadConsoleInputW with RAII mode restoration)
// ===========================================================================

#[cfg(windows)]
mod win_console {
    use std::ffi::c_void;

    pub const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
    pub const ENABLE_PROCESSED_INPUT: u32 = 0x0001;
    pub const ENABLE_LINE_INPUT: u32 = 0x0002;
    pub const ENABLE_ECHO_INPUT: u32 = 0x0004;
    pub const ENABLE_VIRTUAL_TERMINAL_INPUT: u32 = 0x0200;

    pub const KEY_EVENT: u16 = 0x0001;

    pub const RIGHT_ALT_PRESSED: u32 = 0x0001;
    pub const LEFT_ALT_PRESSED: u32 = 0x0002;
    pub const RIGHT_CTRL_PRESSED: u32 = 0x0004;
    pub const LEFT_CTRL_PRESSED: u32 = 0x0008;
    pub const SHIFT_PRESSED: u32 = 0x0010;

    pub const VK_BACK: u16 = 0x08;
    pub const VK_TAB: u16 = 0x09;
    pub const VK_RETURN: u16 = 0x0D;
    pub const VK_ESCAPE: u16 = 0x1B;
    pub const VK_END: u16 = 0x23;
    pub const VK_HOME: u16 = 0x24;
    pub const VK_LEFT: u16 = 0x25;
    pub const VK_UP: u16 = 0x26;
    pub const VK_RIGHT: u16 = 0x27;
    pub const VK_DOWN: u16 = 0x28;
    pub const VK_DELETE: u16 = 0x2E;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct KeyEventRecord {
        pub b_key_down: i32,
        pub w_repeat_count: u16,
        pub w_virtual_key_code: u16,
        pub w_virtual_scan_code: u16,
        pub u_char: u16,
        pub dw_control_key_state: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct InputRecord {
        pub event_type: u16,
        pub _pad: u16,
        pub key_event: KeyEventRecord,
    }

    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        fn GetConsoleMode(h_console_handle: *mut c_void, lp_mode: *mut u32) -> i32;
        fn SetConsoleMode(h_console_handle: *mut c_void, dw_mode: u32) -> i32;
        fn ReadConsoleInputW(
            h_console_input: *mut c_void,
            lp_buffer: *mut InputRecord,
            n_length: u32,
            lp_number_of_events_read: *mut u32,
        ) -> i32;
        fn GetNumberOfConsoleInputEvents(
            h_console_input: *mut c_void,
            lpc_number_of_events: *mut u32,
        ) -> i32;
    }

    pub struct RawInputGuard {
        pub handle: *mut c_void,
        orig_mode: u32,
    }

    impl RawInputGuard {
        pub fn enter() -> Option<Self> {
            unsafe {
                let handle = GetStdHandle(STD_INPUT_HANDLE);
                if handle.is_null() || handle as isize == -1 {
                    return None;
                }
                let mut orig_mode: u32 = 0;
                if GetConsoleMode(handle, &mut orig_mode) == 0 {
                    return None;
                }
                let raw_mode = orig_mode
                    & !(ENABLE_PROCESSED_INPUT
                        | ENABLE_LINE_INPUT
                        | ENABLE_ECHO_INPUT
                        | ENABLE_VIRTUAL_TERMINAL_INPUT);
                if SetConsoleMode(handle, raw_mode) == 0 {
                    return None;
                }
                Some(Self { handle, orig_mode })
            }
        }

        pub fn read_key(&self) -> Option<KeyEventRecord> {
            let mut rec = InputRecord {
                event_type: 0,
                _pad: 0,
                key_event: KeyEventRecord {
                    b_key_down: 0,
                    w_repeat_count: 0,
                    w_virtual_key_code: 0,
                    w_virtual_scan_code: 0,
                    u_char: 0,
                    dw_control_key_state: 0,
                },
            };
            let mut count: u32 = 0;
            loop {
                let ok = unsafe { ReadConsoleInputW(self.handle, &mut rec, 1, &mut count) };
                if ok == 0 || count == 0 {
                    return None;
                }
                if rec.event_type == KEY_EVENT && rec.key_event.b_key_down != 0 {
                    return Some(rec.key_event);
                }
            }
        }

        pub fn has_queued_events(&self) -> bool {
            let mut n: u32 = 0;
            unsafe { GetNumberOfConsoleInputEvents(self.handle, &mut n) != 0 && n > 0 }
        }
    }

    impl Drop for RawInputGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = SetConsoleMode(self.handle, self.orig_mode);
            }
        }
    }
}

#[cfg(windows)]
fn read_line_win32(prompt: &str, history: &[String]) -> Option<ReadResult> {
    use win_console::*;
    if term_width_pub() < 20 {
        return None;
    }
    if !crate::cli::term::enable_vt_mode() {
        return None;
    }
    let guard = RawInputGuard::enter()?;
    let mut buf = String::new();
    let mut cursor: usize = 0;
    let mut hist_idx: Option<usize> = None;
    let mut draft_before_hist = String::new();
    let mut prev_cursor_row: usize = 0;
    let mut high_surrogate: Option<u16> = None;

    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);

    loop {
        let Some(ev) = guard.read_key() else {
            finish_editor_frame(&buf, prev_cursor_row, prompt);
            return Some(ReadResult::Eof);
        };

        let mods = ev.dw_control_key_state;
        let alt_gr = (mods & LEFT_CTRL_PRESSED) != 0 && (mods & RIGHT_ALT_PRESSED) != 0;
        let ctrl = !alt_gr && (mods & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0;
        let alt = !alt_gr && (mods & (LEFT_ALT_PRESSED | RIGHT_ALT_PRESSED)) != 0;
        let shift = (mods & SHIFT_PRESSED) != 0;
        let vk = ev.w_virtual_key_code;
        let ch_u16 = ev.u_char;

        // Handle UTF-16 surrogate pairs (emojis / astral plane)
        if (0xD800..=0xDBFF).contains(&ch_u16) {
            high_surrogate = Some(ch_u16);
            continue;
        }
        if let Some(hi) = high_surrogate.take() {
            if (0xDC00..=0xDFFF).contains(&ch_u16) {
                if let Some(Ok(c)) = char::decode_utf16([hi, ch_u16]).next() {
                    buf.insert(cursor, c);
                    cursor += c.len_utf8();
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                }
                continue;
            }
        }

        if ctrl {
            match vk {
                0x43 => {
                    // Ctrl+C
                    if !buf.is_empty() {
                        buf.clear();
                        cursor = 0;
                        hist_idx = None;
                        render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    } else {
                        finish_editor_frame(&buf, prev_cursor_row, prompt);
                        println!("  (empty line — type /quit or press Ctrl+D to exit)");
                        return Some(ReadResult::Interrupted);
                    }
                    continue;
                }
                0x44 => {
                    // Ctrl+D
                    if buf.is_empty() {
                        finish_editor_frame(&buf, prev_cursor_row, prompt);
                        return Some(ReadResult::Eof);
                    }
                    if cursor < buf.len() {
                        let next = next_char_boundary(&buf, cursor);
                        buf.drain(cursor..next);
                        render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    }
                    continue;
                }
                0x4A => {
                    // Ctrl+J -> newline
                    buf.insert(cursor, '\n');
                    cursor += 1;
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    continue;
                }
                0x41 => {
                    // Ctrl+A -> start of current line
                    let (ls, _) = line_bounds_at(&buf, cursor);
                    cursor = ls;
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    continue;
                }
                0x45 => {
                    // Ctrl+E -> end of current line
                    let (_, le) = line_bounds_at(&buf, cursor);
                    cursor = le;
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    continue;
                }
                0x55 => {
                    // Ctrl+U -> kill to start of buffer
                    buf.drain(..cursor);
                    cursor = 0;
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    continue;
                }
                0x4B => {
                    // Ctrl+K -> kill to end of buffer
                    buf.truncate(cursor);
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    continue;
                }
                0x57 => {
                    // Ctrl+W -> delete previous word
                    let target = prev_word_boundary(&buf, cursor);
                    if target < cursor {
                        buf.drain(target..cursor);
                        cursor = target;
                        render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    }
                    continue;
                }
                0x4C => {
                    // Ctrl+L -> clear screen and redraw
                    print!("\x1b[2J\x1b[H");
                    let _ = io::stdout().flush();
                    prev_cursor_row = 0;
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    continue;
                }
                VK_LEFT => {
                    cursor = prev_word_boundary(&buf, cursor);
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    continue;
                }
                VK_RIGHT => {
                    cursor = next_word_boundary(&buf, cursor);
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    continue;
                }
                _ => {}
            }
        }

        match vk {
            VK_RETURN => {
                // Shift+Enter / Alt+Enter or queued multiline paste inserts a newline
                if shift || alt || ctrl || guard.has_queued_events() {
                    buf.insert(cursor, '\n');
                    cursor += 1;
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                } else {
                    finish_editor_frame(&buf, prev_cursor_row, prompt);
                    return Some(ReadResult::Line(buf));
                }
            }
            VK_BACK => {
                if cursor > 0 {
                    let prev = prev_char_boundary(&buf, cursor);
                    buf.drain(prev..cursor);
                    cursor = prev;
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                }
            }
            VK_DELETE => {
                if cursor < buf.len() {
                    let next = next_char_boundary(&buf, cursor);
                    buf.drain(cursor..next);
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                }
            }
            VK_LEFT => {
                if cursor > 0 {
                    cursor = prev_char_boundary(&buf, cursor);
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                }
            }
            VK_RIGHT => {
                if cursor < buf.len() {
                    cursor = next_char_boundary(&buf, cursor);
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                }
            }
            VK_HOME => {
                let (ls, _) = line_bounds_at(&buf, cursor);
                cursor = ls;
                render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
            }
            VK_END => {
                let (_, le) = line_bounds_at(&buf, cursor);
                cursor = le;
                render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
            }
            VK_UP => {
                if !history.is_empty() {
                    let next_idx = match hist_idx {
                        None => {
                            draft_before_hist = buf.clone();
                            Some(history.len() - 1)
                        }
                        Some(0) => Some(0),
                        Some(i) => Some(i - 1),
                    };
                    if let Some(i) = next_idx {
                        hist_idx = Some(i);
                        buf = history[i].clone();
                        cursor = buf.len();
                        render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    }
                }
            }
            VK_DOWN => {
                if let Some(i) = hist_idx {
                    if i + 1 < history.len() {
                        hist_idx = Some(i + 1);
                        buf = history[i + 1].clone();
                    } else {
                        hist_idx = None;
                        buf = draft_before_hist.clone();
                    }
                    cursor = buf.len();
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                }
            }
            VK_ESCAPE => {
                if !buf.is_empty() {
                    buf.clear();
                    cursor = 0;
                    hist_idx = None;
                    render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                }
            }
            VK_TAB => {
                if let Some((start, end, matches)) = compute_completions(&buf, cursor) {
                    if matches.len() == 1 {
                        let mut repl = matches[0].clone();
                        if !repl.ends_with('/') && !repl.ends_with(':') {
                            repl.push(' ');
                        }
                        buf.replace_range(start..end, &repl);
                        cursor = start + repl.len();
                        render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    } else {
                        let lcp = longest_common_prefix(&matches);
                        let cur_tok = &buf[start..end];
                        if lcp.len() > cur_tok.len() {
                            buf.replace_range(start..end, &lcp);
                            cursor = start + lcp.len();
                            render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                        } else {
                            finish_editor_frame(&buf, prev_cursor_row, prompt);
                            let preview: Vec<&str> = matches.iter().take(24).map(String::as_str).collect();
                            let more = if matches.len() > 24 {
                                format!(" (+{} more)", matches.len() - 24)
                            } else {
                                String::new()
                            };
                            println!("  {}{more}", preview.join("  "));
                            prev_cursor_row = 0;
                            render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                        }
                    }
                }
            }
            _ => {
                if ch_u16 >= 0x20 && ch_u16 != 0x7F {
                    if let Some(c) = char::from_u32(ch_u16 as u32) {
                        let rep = ev.w_repeat_count.max(1) as usize;
                        for _ in 0..rep {
                            buf.insert(cursor, c);
                            cursor += c.len_utf8();
                        }
                        render_editor(prompt, &buf, cursor, &mut prev_cursor_row);
                    }
                }
            }
        }
    }
}

#[cfg(windows)]
fn read_secret_win32(prompt: &str) -> Option<String> {
    use win_console::*;
    if !crate::cli::term::enable_vt_mode() {
        return None;
    }
    let guard = RawInputGuard::enter()?;
    let mut secret = String::new();
    let mut high_surrogate: Option<u16> = None;

    let redraw = |prompt: &str, len_chars: usize| {
        let stars = "*".repeat(len_chars.min(48));
        let mut out = io::stdout().lock();
        let _ = write!(out, "\r{prompt}{stars}\x1b[K");
        let _ = out.flush();
    };
    redraw(prompt, 0);

    loop {
        let Some(ev) = guard.read_key() else {
            println!();
            return None;
        };
        let mods = ev.dw_control_key_state;
        let alt_gr = (mods & LEFT_CTRL_PRESSED) != 0 && (mods & RIGHT_ALT_PRESSED) != 0;
        let ctrl = !alt_gr && (mods & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0;
        let vk = ev.w_virtual_key_code;
        let ch_u16 = ev.u_char;

        if (0xD800..=0xDBFF).contains(&ch_u16) {
            high_surrogate = Some(ch_u16);
            continue;
        }
        if let Some(hi) = high_surrogate.take() {
            if (0xDC00..=0xDFFF).contains(&ch_u16) {
                if let Some(Ok(c)) = char::decode_utf16([hi, ch_u16]).next() {
                    secret.push(c);
                    redraw(prompt, secret.chars().count());
                }
                continue;
            }
        }

        if ctrl {
            match vk {
                0x43 | 0x44 => {
                    println!();
                    return None;
                }
                0x55 => {
                    secret.clear();
                    redraw(prompt, 0);
                    continue;
                }
                _ => {}
            }
        }

        match vk {
            VK_RETURN => {
                println!();
                return Some(secret.trim().to_string());
            }
            VK_ESCAPE => {
                println!();
                return None;
            }
            VK_BACK => {
                secret.pop();
                redraw(prompt, secret.chars().count());
            }
            _ => {
                if ch_u16 >= 0x20 && ch_u16 != 0x7F {
                    if let Some(c) = char::from_u32(ch_u16 as u32) {
                        let rep = ev.w_repeat_count.max(1) as usize;
                        for _ in 0..rep {
                            secret.push(c);
                        }
                        redraw(prompt, secret.chars().count());
                    }
                }
            }
        }
    }
}
// ===========================================================================
// Step 77: Native Win32 UTF-16 Clipboard (for @clip and /copy)
// ===========================================================================

pub fn clipboard_get() -> Result<String, String> {
    #[cfg(windows)]
    {
        clipboard_get_win32()
    }
    #[cfg(not(windows))]
    {
        Err(String::from("clipboard is only implemented on Windows"))
    }
}

pub fn clipboard_set(text: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        clipboard_set_win32(text)
    }
    #[cfg(not(windows))]
    {
        let _ = text;
        Err(String::from("clipboard is only implemented on Windows"))
    }
}

#[cfg(windows)]
mod win_clip {
    use std::ffi::c_void;
    use std::ptr;
    use std::thread;
    use std::time::Duration;

    pub const CF_UNICODETEXT: u32 = 13;
    pub const GMEM_MOVEABLE: usize = 0x0002;

    #[link(name = "user32")]
    extern "system" {
        pub fn OpenClipboard(h_wnd_new_owner: *mut c_void) -> i32;
        pub fn CloseClipboard() -> i32;
        pub fn EmptyClipboard() -> i32;
        pub fn GetClipboardData(u_format: u32) -> *mut c_void;
        pub fn SetClipboardData(u_format: u32, h_mem: *mut c_void) -> *mut c_void;
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GlobalAlloc(u_flags: usize, dw_bytes: usize) -> *mut c_void;
        pub fn GlobalFree(h_mem: *mut c_void) -> *mut c_void;
        pub fn GlobalLock(h_mem: *mut c_void) -> *mut c_void;
        pub fn GlobalUnlock(h_mem: *mut c_void) -> i32;
        pub fn GlobalSize(h_mem: *mut c_void) -> usize;
    }

    pub struct ClipboardGuard;

    impl ClipboardGuard {
        pub fn open() -> Result<Self, String> {
            for _ in 0..6 {
                if unsafe { OpenClipboard(ptr::null_mut()) } != 0 {
                    return Ok(Self);
                }
                thread::sleep(Duration::from_millis(15));
            }
            Err(String::from("could not open Windows clipboard (busy)"))
        }
    }

    impl Drop for ClipboardGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseClipboard();
            }
        }
    }
}

#[cfg(windows)]
fn clipboard_get_win32() -> Result<String, String> {
    use win_clip::*;
    let _guard = ClipboardGuard::open()?;
    unsafe {
        let handle = GetClipboardData(CF_UNICODETEXT);
        if handle.is_null() {
            return Err(String::from("clipboard has no text"));
        }
        let max_units = GlobalSize(handle) / 2;
        if max_units == 0 {
            return Ok(String::new());
        }
        let ptr_u16 = GlobalLock(handle) as *const u16;
        if ptr_u16.is_null() {
            return Err(String::from("GlobalLock failed on clipboard data"));
        }
        let slice = std::slice::from_raw_parts(ptr_u16, max_units);
        let len = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
        let text = String::from_utf16_lossy(&slice[..len]);
        let _ = GlobalUnlock(handle);
        Ok(text.replace("\r\n", "\n"))
    }
}

#[cfg(windows)]
fn clipboard_set_win32(text: &str) -> Result<(), String> {
    use win_clip::*;
    let _guard = ClipboardGuard::open()?;
    let normalized = text.replace("\r\n", "\n").replace('\n', "\r\n");
    let mut wide: Vec<u16> = normalized.encode_utf16().collect();
    wide.push(0);
    let bytes = wide.len().checked_mul(2).ok_or_else(|| String::from("clipboard text too large"))?;
    unsafe {
        if EmptyClipboard() == 0 {
            return Err(String::from("EmptyClipboard failed"));
        }
        let hmem = GlobalAlloc(GMEM_MOVEABLE, bytes);
        if hmem.is_null() {
            return Err(String::from("GlobalAlloc failed"));
        }
        let dst = GlobalLock(hmem) as *mut u16;
        if dst.is_null() {
            let _ = GlobalFree(hmem);
            return Err(String::from("GlobalLock failed"));
        }
        std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
        let _ = GlobalUnlock(hmem);
        if SetClipboardData(CF_UNICODETEXT, hmem).is_null() {
            let _ = GlobalFree(hmem);
            return Err(String::from("SetClipboardData failed"));
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_lines_excluded_from_history() {
        assert!(is_sensitive_line("/keys set cloud"));
        assert!(is_sensitive_line("/keys"));
        assert!(is_sensitive_line("/cloud https://api.openai.com/v1 gpt-4o sk-secret123"));
        assert!(is_sensitive_line("use tvly-abc123 for search"));
        assert!(!is_sensitive_line("/cloud https://api.openai.com/v1 gpt-4o"));
        assert!(!is_sensitive_line("explain rust borrow checker"));
    }

    #[test]
    fn history_multiline_roundtrip() {
        let orig = "line 1\nline 2\\path\\file\nline 3";
        let esc = escape_history_line(orig);
        assert!(!esc.contains('\n'));
        assert_eq!(unescape_history_line(&esc), orig);
    }

    #[test]
    fn tab_completions_cover_keys_web_config() {
        let (_, _, m1) = compute_completions("/ke", 3).expect("slash match");
        assert_eq!(m1, vec!["/keys"]);

        let (_, _, m2) = compute_completions("/web prov", 9).expect("web sub match");
        assert_eq!(m2, vec!["provider"]);

        let (_, _, m3) = compute_completions("/config lang bl", 15).expect("lang val match");
        assert_eq!(m3, vec!["block_cjk"]);
    }

    #[test]
    fn tab_completions_cover_timeout_commands_and_values() {
        let (_, _, commands) = compute_completions("/config time", 12).expect("timeout command match");
        assert_eq!(commands, vec!["timeout"]);
        let (_, _, idle) = compute_completions("/config idle-t", 14).expect("idle command match");
        assert_eq!(idle, vec!["idle-timeout"]);
        let (_, _, values) = compute_completions("/config timeout ", 16).expect("timeout value match");
        assert_eq!(values, vec!["off", "60", "120", "300", "600"]);
        let (_, _, off) = compute_completions("/config idle-timeout o", 22).expect("idle value match");
        assert_eq!(off, vec!["off"]);
    }

    #[test]
    fn viewport_slice_bounds_cyrillic_width() {
        let line = "Привет мир, это достаточно длинная строка для проверки горизонтальной прокрутки редактора";
        let (vis, cur_col) = slice_for_viewport(line, Some(line.len()), 24);
        assert!(visible_len_pub(&vis) <= 24, "visible width exceeded: {}", visible_len_pub(&vis));
        assert!(cur_col <= 24);
        assert!(vis.starts_with('<'));
    }

    #[test]
    fn tab_completions_cover_wave23() {
        let (_, _, m1) = compute_completions("/bridge clau", 12).expect("bridge match");
        assert_eq!(m1, vec!["claude-code"]);

        let (_, _, m2) = compute_completions("/config vision-fallback xr", 26).expect("vision fb match");
        assert_eq!(m2, vec!["xray"]);

        let (_, _, m3) = compute_completions("/mcp pr", 7).expect("mcp match");
        assert_eq!(m3, vec!["probe"]);

        let (_, _, m4) = compute_completions("/sys bug", 8).expect("sys match");
        assert_eq!(m4, vec!["bug-report"]);
    }

    #[test]
    fn ansi_multiline_prompt_uses_last_row_width() {
        let prompt = "\x1b[31mdecorative\x1b[0m\n\x1b[32m> \x1b[0m";
        let (frame, cursor_row) = editor_frame(prompt, "abc", 3, 0, 80);
        assert_eq!(cursor_row, 1);
        assert!(frame.contains("decorative\x1b[0m\r\n"));
        assert!(frame.ends_with("\r\x1b[5C"));
        assert!(!frame.replace("\r\n", "").contains('\n'));
    }

    #[test]
    fn editor_redraw_moves_to_prompt_origin_and_restores_column() {
        let prompt = "top\n> ";
        let (first, cursor_row) = editor_frame(prompt, "abc", 3, 0, 80);
        assert_eq!(cursor_row, 1);
        assert!(first.ends_with("\r\x1b[5C"));

        let (second, next_row) = editor_frame(prompt, "abcd", 4, cursor_row, 80);
        assert_eq!(next_row, 1);
        assert!(second.starts_with("\x1b[1A\r\x1b[J"));
        assert!(second.ends_with("\r\x1b[6C"));
    }

    #[test]
    fn editor_multiline_cursor_and_finish_sequences_are_row_aware() {
        let prompt = "top\n> ";
        let (frame, cursor_row) = editor_frame(prompt, "one\ntwo\nthree", 4, 0, 80);
        assert_eq!(cursor_row, 2);
        assert!(frame.ends_with("\x1b[1A\r\x1b[5C"));
        assert_eq!(finish_editor_sequence("one\ntwo", 1, prompt), "\x1b[1B\r\n");
        assert_eq!(finish_editor_sequence("one\ntwo", 2, prompt), "\r\n");
    }

    #[test]
    fn ansi_prompt_width_ignores_csi_and_osc_sequences() {
        let prompt = "\x1b]0;editor\x07\x1b[32m> \x1b[0m";
        assert_eq!(visible_len_pub(prompt), 2);
        let (frame, cursor_row) = editor_frame(prompt, "abc", 3, 0, 80);
        assert_eq!(cursor_row, 0);
        assert!(frame.starts_with("\r\x1b[J"));
        assert!(frame.ends_with("\r\x1b[5C"));
    }

    #[test]
    fn cursor_column_math_counts_wide_characters() {
        let wide = "\u{754c}";
        let buf = format!("a{wide}b");
        let cursor = 1 + wide.len();
        let (frame, _) = editor_frame("> ", &buf, cursor, 0, 80);
        assert!(frame.ends_with("\r\x1b[5C"));
        let (frame, _) = editor_frame("> ", &buf, buf.len(), 0, 80);
        assert!(frame.ends_with("\r\x1b[6C"));
    }

    #[test]
    fn redraw_clears_from_the_prompt_origin() {
        let (frame, cursor_row) = editor_frame("> ", "abc", 3, 1, 80);
        assert_eq!(cursor_row, 0);
        assert!(frame.starts_with("\x1b[1A\r\x1b[J"));
        assert!(frame.ends_with("\r\x1b[5C"));
    }

    #[test]
    fn default_themed_prompt_typing_sequence_is_exact() {
        let decorative = "\u{2500}".repeat(4);
        let prompt = format!("\x1b[90m{decorative}\x1b[0m\n\x1b[1m\u{203a}\x1b[0m ");
        let check = |buf: &str, cursor: usize, previous_row: usize| {
            let (frame, row) = editor_frame(&prompt, buf, cursor, previous_row, 80);
            assert_eq!(row, 1);
            let prefix = if previous_row == 0 {
                String::from("\r\x1b[J")
            } else {
                format!("\x1b[{previous_row}A\r\x1b[J")
            };
            let expected = format!(
                "{prefix}\x1b[90m{decorative}\x1b[0m\r\n\x1b[1m\u{203a}\x1b[0m {buf}\r\x1b[{}C",
                2 + cursor
            );
            assert_eq!(frame, expected);
            assert_eq!(frame.matches('\n').count(), 1);
            assert!(!frame.replace("\r\n", "").contains('\n'));
        };
        check("", 0, 0);
        check("a", 1, 1);
        check("ab", 2, 1);
        check("abc", 3, 1);
        check("ab", 2, 1);
        check("ab", 1, 1);
        check("ab", 2, 1);
    }

    #[test]
    fn multiline_buffer_redraw_has_no_bare_newlines() {
        let prompt = "top\n> ";
        let (frame, row) = editor_frame(prompt, "a\nb\nc", 2, 0, 80);
        assert_eq!(row, 2);
        assert!(frame.ends_with("\x1b[1A\r\x1b[5C"));
        assert_eq!(frame.matches('\n').count(), 3);
        assert!(!frame.replace("\r\n", "").contains('\n'));
        let (redraw, next_row) = editor_frame(prompt, "a\nb\nc", 2, row, 80);
        assert_eq!(next_row, 2);
        assert!(redraw.starts_with("\x1b[2A\r\x1b[J"));
        assert!(redraw.ends_with("\x1b[1A\r\x1b[5C"));
    }

    #[test]
    fn narrow_prompt_is_clipped_without_adding_rows() {
        let prompt = format!("{}\n{}", "x".repeat(100), "y".repeat(100));
        let (frame, row) = editor_frame(&prompt, "abc", 3, 0, 20);
        assert_eq!(row, 1);
        assert_eq!(frame.matches('\n').count(), 1);
        assert!(frame.ends_with("\r\x1b[16C"));
        assert!(!frame.replace("\r\n", "").contains('\n'));
    }

    #[test]
    fn zero_target_column_emits_carriage_return_without_csi_c() {
        let (frame, row) = editor_frame("", "", 0, 0, 80);
        assert_eq!(row, 0);
        assert_eq!(frame, "\r\x1b[J\r");
        assert!(!frame.contains("\x1b[0C"));
    }
}