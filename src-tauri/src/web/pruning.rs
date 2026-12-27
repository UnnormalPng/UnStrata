//! What a fetched page becomes before it is handed to the model.
//!
//! A page read from the network carries three kinds of junk that all look like prose to a token
//! counter: link farms (the nav strip, the sidebar, the footer), boilerplate sections that repeat on
//! every page of a site, and a body that can be several times larger than the free context window.
//! This file answers all three in one pass over a Markdown rendering of the page, because the shape
//! pruning needs - headings, lists, tables, fenced code, links with their text - is exactly what a
//! plain text dump throws away. `api/web.rs` keeps its own `html_to_text` for the search snippets it
//! already serves; this converter is a second one on purpose, and the reason is written here: pruning
//! has to know which characters are link text and which are prose, so it needs the Markdown shape.
//!
//! The rules the spec fixes, in the order they run:
//! 1. drop blocks whose link-text ratio passes 0.55 (a farm), but never a reference table, a table of
//!    contents, or a fenced code block;
//! 2. rank sections with BM25 against the focus query (or the prompt keywords the caller already
//!    extracted) and keep the strongest ones - while emitting what survives in original document order,
//!    so a reader can still quote line numbers against the page it fetched;
//! 3. fit the result inside the free context budget, cutting at a block boundary and closing any fence
//!    the cut would otherwise leave open.
//!
//! Nothing here talks to the network and nothing here decides whether a URL may be fetched: that stays
//! in `api/web.rs` (`ssrf_blocked_host`, `read_page_target`) so one policy answers for both readers.


/// A farm is a block where link text carries more than this share of the characters. The value is kept
/// as an integer percent so the comparison stays exact: 55/100 rather than a float that rounds.
pub(crate) const LINK_DENSITY_PERCENT: u32 = 55;
/// BM25 length normalization, the standard pair for a short-document corpus.
pub(crate) const BM25_K1: f64 = 1.5;
pub(crate) const BM25_B: f64 = 0.75;
/// Words shorter than this are noise for ranking; they still count toward document length.
pub(crate) const MIN_TOKEN_CHARS: usize = 3;
/// A query longer than this is truncated before scoring, so a pasted page cannot become the query.
pub(crate) const MAX_QUERY_TOKENS: usize = 24;
/// Characters per token, the same convention `api/attach.rs` and `pixel/xray.rs` already use. The
/// engine's tokenizer is not reachable from this layer, so every budget here is an estimate.
pub(crate) const CHARS_PER_TOKEN: usize = 4;
/// Sections at the top of a page are kept even with zero overlap: they carry the introduction, and a
/// query that matches nothing on the page still deserves a readable answer rather than an empty one.
pub(crate) const KEEP_HEAD_SECTIONS: usize = 2;

const STOPWORDS: [&str; 26] = [
    &"the", &"and", &"for", &"with", &"from", &"into", &"that", &"this", &"your", &"you",
    &"are", &"was", &"has", &"have", &"been", &"about", &"which", &"what", &"when", &"where",
    &"how", &"why", &"not", &"can", &"will", &"should",
];

/// Headings that name a block worth keeping even though it is a link farm: a reference list, a
/// citation index and a table of contents are information, not navigation.
const KEEP_HEADING_MARKERS: [&str; 6] = [
    &"table of contents", &"contents", &"references", &"citations", &"see also", &"bibliography",
];

pub(crate) struct Block {
    pub(crate) kind: String,
    pub(crate) text: String,
    pub(crate) chars: usize,
    pub(crate) link_chars: usize,
}

/// A heading plus the blocks under it. The blocks are indexes into the page's block vector rather than
/// copies: a section never rewrites what it contains, and copying every string of a large page to group
/// it would double the memory a fetched page already pays for.
pub(crate) struct Section {
    pub(crate) heading: String,
    pub(crate) block_indexes: Vec<usize>,
}

/// The answer this layer hands back: the text, what was removed and why, and the honest flags a caller
/// must report rather than guess.
pub(crate) struct PrunedPage {
    pub(crate) text: String,
    pub(crate) removed: Vec<String>,
    pub(crate) scores: Vec<(String, f64)>,
    pub(crate) truncated: bool,
    pub(crate) fence_closed: bool,
}

/// Does a heading name one of the keep-anyway sections? Compared against the trimmed heading text so
/// "References" and "## 3. References" both land on the same rule.
pub(crate) fn heading_is_reference(heading: &str) -> bool {
    let lowered = heading.trim().to_ascii_lowercase();
    for marker in KEEP_HEADING_MARKERS {
        if lowered.contains(marker) {
            return true;
        }
    }
    return false;
}

/// Drop the opening brackets a Markdown token may start with, so a URL wrapped in "(https://...)" is
/// still recognized as a bare link. The copy is cheap: this runs per whitespace token of one block.
pub(crate) fn strip_leading_brackets(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    let mut skipping = true;
    for ch in word.chars() {
        if skipping && (ch == '(' || ch == '[' || ch == '<') {
            continue;
        }
        skipping = false;
        out.push(ch);
    }
    return out;
}

/// Characters that sit inside link markup: a `[text](url)` span contributes all of its characters, and a
/// bare `http(s)://` token contributes itself. Density is measured over the whole span rather than only the
/// label because the thing this rule hunts for is a run of anchors - a nav strip where nearly every
/// character belongs to some link - while prose with one inline citation stays near zero either way.
pub(crate) fn measure_link_chars(text: &str) -> usize {
    let text_bytes = text.as_bytes();
    let mut used = 0usize;
    // Walk anchors by byte offset so the character count of each span can be taken from the original text.
    let mut base = 0usize;
    loop {
        let rel_open = (&text[base..]).find("[");
        if rel_open.is_none() {
            break;
        }
        let open = clamp_to_boundary(text, base + rel_open.unwrap_or(0usize));
        let after_open = clamp_to_boundary(text, open + 1usize);
        let rel_close = (&text[after_open..]).find("]");
        if rel_close.is_none() {
            break;
        }
        let close = clamp_to_boundary(text, after_open + rel_close.unwrap_or(0usize));
        let after_close = clamp_to_boundary(text, close + 1usize);
        // A bracket that is not followed by '(' is prose punctuation, not an anchor.
        if !bytes_start_at(&text_bytes, after_close, b"(") {
            base = after_close;
            continue;
        }
        let rel_paren = (&text[after_close..]).find(")");
        if rel_paren.is_none() {
            break;
        }
        let end = clamp_to_boundary(text, after_close + rel_paren.unwrap_or(0usize) + 1usize);
        used += text[open..end].chars().count();
        base = end;
    }
    // Bare URLs are counted per whitespace token so the counter never slices a string mid-character.
    for word in text.split_whitespace() {
        let cleaned = strip_leading_brackets(&word.trim());
        if cleaned.starts_with("http://") || cleaned.starts_with("https://") {
            used += cleaned.chars().count();
        }
    }
    return used;
}

/// Link text as a whole-number percentage of the block. An empty block reads zero rather than dividing
/// by nothing, and the multiplication happens in u64 so a large page cannot overflow.
pub(crate) fn link_percent(chars: usize, link_chars: usize) -> u32 {
    if chars == 0usize {
        return 0u32;
    }
    let scaled = (link_chars as u64) * 100u64 / (chars as u64);
    return scaled as u32;
}

/// Is the byte run at `at` equal to `needle`? Only ASCII needles are used, and a UTF-8 continuation byte
/// is always above 0x7F, so comparing bytes here can never match in the middle of a character.
pub(crate) fn bytes_start_at(bytes: &[u8], at: usize, needle: &[u8]) -> bool {
    if at + needle.len() > bytes.len() {
        return false;
    }
    for step in 0usize..needle.len() {
        if bytes[at + step] != needle[step] {
            return false;
        }
    }
    return true;
}

/// Advance an index until it lands on a character boundary, so a malformed tag name that swallows part
/// of a multi-byte character cannot make the slices below panic.
pub(crate) fn clamp_to_boundary(text: &str, at: usize) -> usize {
    let mut walk = at;
    while walk < text.len() && !text.is_char_boundary(walk) {
        walk += 1usize;
    }
    return walk.min(text.len());
}

/// The `href` of an anchor tag, read from its attribute text. Quoted and unquoted forms are both
/// accepted; a missing href yields an empty target rather than a guess about what the author meant.
pub(crate) fn read_href(attrs: &str) -> String {
    let lowered = attrs.to_ascii_lowercase();
    let found = lowered.find("href");
    if found.is_none() {
        return "".to_string();
    }
    let after = clamp_to_boundary(attrs, found.unwrap_or(0usize) + 4usize);
    let rest = &attrs[after..];
    let eq = rest.find("=");
    if eq.is_none() {
        return "".to_string();
    }
    let mut tail = &rest[eq.unwrap_or(0usize) + 1usize..];
    let trimmed = tail.trim_start();
    let skip = tail.len() - trimmed.len();
    tail = &tail[skip..];
    if trimmed.len() == 0usize {
        return "".to_string();
    }
    if tail.starts_with("\"") || tail.starts_with("'") {
        let quote = &tail[..1usize];
        let body = &tail[1usize..];
        let close = body.find(quote);
        if close.is_none() {
            return "".to_string();
        }
        return body[..close.unwrap_or(0usize)].to_string();
    }
    // Unquoted: the value runs to the first space or the end of the tag.
    let mut out = String::with_capacity(tail.len());
    for ch in tail.chars() {
        if ch == ' ' || ch == '>' {
            break;
        }
        out.push(ch);
    }
    return out;
}

/// Decode the entities a page writer would have written and a reader should see. Anything unrecognized
/// stays as written, because guessing at an unknown ampersand invents text that was never on the page.
pub(crate) fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let at = rest.find("&");
        if at.is_none() {
            break;
        }
        let index = at.unwrap_or(0usize);
        out.push_str(&rest[..index]);
        let tail = &rest[index..];
        let mut matched = false;
        if tail.starts_with("&lt;") {
            out.push('<');
            rest = &tail[4usize..];
            matched = true;
        } else if tail.starts_with("&gt;") {
            out.push('>');
            rest = &tail[4usize..];
            matched = true;
        } else if tail.starts_with("&quot;") {
            out.push('"');
            rest = &tail[6usize..];
            matched = true;
        } else if tail.starts_with("&apos;") {
            out.push('\'');
            rest = &tail[6usize..];
            matched = true;
        } else if tail.starts_with("&nbsp;") {
            out.push(' ');
            rest = &tail[6usize..];
            matched = true;
        } else if tail.starts_with("&mdash;") {
            out.push('-');
            rest = &tail[7usize..];
            matched = true;
        } else if tail.starts_with("&amp;") {
            out.push('&');
            rest = &tail[5usize..];
            matched = true;
        }
        if matched {
            continue;
        }
        if tail.starts_with("&#") {
            let semi = tail.find(";");
            if semi.is_some() {
                let stop = semi.unwrap_or(0usize);
                let digits = &tail[2usize..stop];
                let value = digits.parse::<u32>();
                if value.is_ok() {
                    let code = value.unwrap_or(0u32);
                    if code < 0x110000u32 {
                        out.push(char::from_u32(code).unwrap_or(' '));
                        rest = &tail[stop + 1usize..];
                        continue;
                    }
                }
            }
        }
        out.push('&');
        rest = &tail[1usize..];
    }
    out.push_str(rest);
    return out;
}

/// Squeeze runs of blank lines to one and drop the leading and trailing ones, so the block splitter
/// below sees real separations rather than the whitespace a pretty-printed page leaves behind.
pub(crate) fn collapse_blank_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blanks = 0usize;
    for line in text.split('\n') {
        if line.trim() == "" {
            blanks += 1usize;
            continue;
        }
        if blanks > 1usize {
            out.push_str("\n\n");
        } else if blanks == 1usize {
            out.push('\n');
        }
        blanks = 0usize;
        out.push_str(line.trim());
        out.push('\n');
    }
    return out.trim().to_string();
}

/// Structural HTML to Markdown. This is a converter, not an HTML parser: it walks tags in order, keeps
/// the text of the ones that carry meaning (headings, list items, table cells, links, preformatted
/// blocks) and drops the containers, which is enough for the pruning rules because none of them needs
/// the tree - they need to know which runs are links, which lines are a table and where code starts.
pub(crate) fn html_to_markdown(source: &str) -> String {
    let lowered = source.to_ascii_lowercase();
    let low_bytes = lowered.as_bytes();
    let total = source.len();
    let mut out = String::with_capacity(source.len());
    let mut at = 0usize;
    let mut in_link = false;
    let mut link_href = String::with_capacity(64usize);
    let mut link_text = String::with_capacity(256usize);
    while at < total {
        let rest = &lowered[at..];
        let rel_opt = rest.find("<");
        if rel_opt.is_none() {
            let tail = &source[at..];
            if in_link {
                link_text.push_str(tail);
            } else {
                out.push_str(tail);
            }
            break;
        }
        let text_end = at + rel_opt.unwrap_or(0usize);
        let chunk = &source[at..text_end];
        if in_link {
            link_text.push_str(chunk);
        } else {
            out.push_str(chunk);
        }
        let p = text_end;
        // A comment, a doctype or a CDATA section carries no page prose: step past it.
        if bytes_start_at(&low_bytes, p + 1usize, b"!--") || bytes_start_at(&low_bytes, p + 1usize, b"!doctype") || bytes_start_at(&low_bytes, p + 1usize, b"[cdata") {
            let close = (&lowered[p..]).find(">");
            if close.is_none() {
                break;
            }
            at = clamp_to_boundary(source, p + close.unwrap_or(0usize) + 1usize);
            continue;
        }
        let closing = p + 1usize < total && low_bytes[p + 1usize] == 47u8;
        let name_start = if closing { p + 2usize } else { p + 1usize };
        let mut name_end = name_start;
        while name_end < total && low_bytes[name_end] != 32u8 && low_bytes[name_end] != 62u8 && low_bytes[name_end] != 47u8 {
            name_end += 1usize;
        }
        name_end = clamp_to_boundary(source, name_end);
        let tag = source[name_start..name_end].to_ascii_lowercase();
        let attr_raw = (&lowered[name_end..]).find(">");
        if attr_raw.is_none() {
            break;
        }
        let attr_end = clamp_to_boundary(source, name_end + attr_raw.unwrap_or(0usize));
        if !closing && (tag == "script" || tag == "style") {
            // The code inside these tags is not prose the model should read: skip its whole region.
            let mut needle = String::with_capacity(tag.len() + 2usize);
            needle.push_str("</");
            needle.push_str(&tag);
            let found = (&lowered[p..]).find(&needle);
            if found.is_none() {
                break;
            }
            at = clamp_to_boundary(source, p + found.unwrap_or(0usize) + needle.len());
            continue;
        }
        if tag == "a" && !closing {
            link_href = read_href(&source[name_end..attr_end]);
            in_link = true;
            link_text.clear();
        } else if tag == "a" && closing && in_link {
            out.push('[');
            out.push_str(&link_text.trim());
            out.push_str("](");
            out.push_str(&link_href);
            out.push(')');
            in_link = false;
            link_href.clear();
            link_text.clear();
        } else if (tag == "h1" || tag == "h2" || tag == "h3" || tag == "h4" || tag == "h5" || tag == "h6") && !closing {
            let mut depth: usize = 6usize;
            if tag == "h1" {
                depth = 1usize;
            } else if tag == "h2" {
                depth = 2usize;
            } else if tag == "h3" {
                depth = 3usize;
            } else if tag == "h4" {
                depth = 4usize;
            } else if tag == "h5" {
                depth = 5usize;
            }
            out.push_str("\n\n");
            for _ in 0usize..depth {
                out.push('#');
            }
            out.push(' ');
        } else if tag == "pre" && !closing {
            out.push_str("\n\n```\n");
        } else if tag == "pre" && closing {
            out.push_str("\n```\n\n");
        } else if tag == "li" {
            out.push_str("\n- ");
        } else if tag == "td" || tag == "th" {
            out.push_str(" | ");
        } else if tag == "tr" {
            out.push('\n');
        } else if tag == "p" || tag == "div" || tag == "section" || tag == "article" || tag == "ul" || tag == "ol" || tag == "table" || tag == "blockquote" || tag == "header" || tag == "footer" || tag == "nav" || tag == "h1" || tag == "h2" || tag == "h3" || tag == "h4" || tag == "h5" || tag == "h6" {
            out.push_str("\n\n");
        }
        at = clamp_to_boundary(source, attr_end + 1usize);
    }
    return collapse_blank_lines(&decode_entities(&out));
}

/// A Markdown line that opens a list item: a dash, an asterisk, a plus or a numbered marker. The check is
/// deliberately shallow because the splitter below only needs to know where one list run ends.
pub(crate) fn list_marker(line: &str) -> bool {
    if line.starts_with("- ") || line.starts_with("* ") || line.starts_with("+ ") {
        return true;
    }
    let mut digits = 0usize;
    for ch in line.chars() {
        if ch >= '0' && ch <= '9' {
            digits += 1usize;
            continue;
        }
        break;
    }
    if digits == 0usize {
        return false;
    }
    // The digits are ASCII, so slicing past them cannot land inside a multi-byte character.
    let tail = &line[digits..];
    return tail.starts_with(". ") || tail.starts_with(") ");
}

/// Join a half-open line range back into text with single newlines. Used by the splitter below so a block
/// keeps the line structure a table or a code sample was written with.
pub(crate) fn join_lines(lines: &[String], from: usize, to: usize) -> String {
    let mut out = String::with_capacity(1024usize);
    let mut index = from;
    while index < to && index < lines.len() {
        if out.len() > 0usize {
            out.push('\n');
        }
        out.push_str(&lines[index]);
        index += 1usize;
    }
    return out;
}

/// A block with its shape already decided: fenced code, a heading line, a table run, a list run or a
/// paragraph. The link count is taken here so the rules downstream never re-scan the same text twice.
pub(crate) fn make_block(kind: &str, text: String) -> Block {
    let trimmed = text.trim().to_string();
    // The measured fields are filled first so `trimmed` is only moved into the struct at the end.
    return Block {
        kind: kind.to_string(),
        chars: trimmed.chars().count(),
        link_chars: measure_link_chars(&trimmed),
        text: trimmed,
    };
}

/// Split a Markdown page into blocks. A fence is taken whole and never split, which is what lets the
/// budget cut below close it honestly instead of leaving an unterminated code sample on the wire.
pub(crate) fn split_blocks(markdown: &str) -> Vec<Block> {
    let mut lines: Vec<String> = Vec::new();
    for line in markdown.split('\n') {
        lines.push(line.to_string());
    }
    let total = lines.len();
    let mut blocks: Vec<Block> = Vec::new();
    let mut at = 0usize;
    while at < total {
        if lines[at].trim().len() == 0usize {
            at += 1usize;
            continue;
        }
        let head = lines[at].trim_start();
        if head.starts_with("```") {
            let start = at;
            at += 1usize;
            while at < total && !lines[at].trim_start().starts_with("```") {
                at += 1usize;
            }
            let stop = (at + 1usize).min(total);
            blocks.push(make_block("code", join_lines(&lines, start, stop)));
            continue;
        }
        if head.starts_with("#") {
            blocks.push(make_block("heading", lines[at].clone()));
            at += 1usize;
            continue;
        }
        if head.starts_with("|") {
            let start = at;
            while at < total && lines[at].trim_start().starts_with("|") {
                at += 1usize;
            }
            blocks.push(make_block("table", join_lines(&lines, start, at)));
            continue;
        }
        if list_marker(head) {
            let start = at;
            while at < total && list_marker(lines[at].trim_start()) {
                at += 1usize;
            }
            blocks.push(make_block("list", join_lines(&lines, start, at)));
            continue;
        }
        let start = at;
        while at < total && lines[at].trim().len() > 0usize {
            let probe = lines[at].trim_start();
            if probe.starts_with("#") || probe.starts_with("```") || probe.starts_with("|") || list_marker(probe) {
                break;
            }
            at += 1usize;
        }
        blocks.push(make_block("text", join_lines(&lines, start, at)));
    }
    return blocks;
}

/// Group blocks under the heading that precedes them. A page with no headings at all becomes one section,
/// so a caller can still ask for its best parts rather than getting an empty answer.
pub(crate) fn sections_of(blocks: &[Block]) -> Vec<Section> {
    let mut out: Vec<Section> = Vec::new();
    for index in 0usize..blocks.len() {
        if blocks[index].kind == "heading" {
            out.push(Section { heading: blocks[index].text.clone(), block_indexes: Vec::new() });
            continue;
        }
        if out.len() == 0usize {
            out.push(Section { heading: "".to_string(), block_indexes: Vec::new() });
        }
        let last = out.len() - 1usize;
        out[last].block_indexes.push(index);
    }
    return out;
}

/// Words that carry ranking meaning. Punctuation is dropped, ASCII is folded to lower case and anything
/// outside ASCII (Cyrillic, CJK) is kept whole, because a prompt in Russian must still match a page in
/// Russian and folding only the Latin half would silently break that.
pub(crate) fn tokenize(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        let lowered = word.to_ascii_lowercase();
        let mut cleaned = String::with_capacity(word.len());
        for ch in lowered.chars() {
            if (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') {
                cleaned.push(ch);
                continue;
            }
            // Printable ASCII that is not a letter or a digit is punctuation: drop it, keep the rest.
            if ch < '!' || ch > '~' {
                cleaned.push(ch);
            }
        }
        if cleaned.chars().count() >= MIN_TOKEN_CHARS {
            out.push(cleaned.trim().to_string());
        }
    }
    return out;
}

/// The query a section is ranked against: the caller's focus string or the keywords it already pulled from
/// the prompt. Stopwords are dropped, duplicates collapsed and the head is capped, so pasting a whole page
/// as the query cannot turn every term into a signal.
pub(crate) fn take_query_terms(query_text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in tokenize(&query_text) {
        if is_stopword(&word) {
            continue;
        }
        if contains_str(&out, &word) {
            continue;
        }
        out.push(word);
        if out.len() >= MAX_QUERY_TOKENS {
            break;
        }
    }
    return out;
}

pub(crate) fn is_stopword(word: &str) -> bool {
    for stop in STOPWORDS {
        if word == stop {
            return true;
        }
    }
    return false;
}

/// Linear membership test. The lists here are capped by MAX_QUERY_TOKENS and the section count of one page,
/// so a hash map would only add a dependency without changing the work.
pub(crate) fn contains_str(list: &[String], needle: &str) -> bool {
    for item in list {
        if item == needle {
            return true;
        }
    }
    return false;
}

/// BM25 over sections, treating each section as a document. Blocks the farm rule already removed are left
/// out of the statistics too, so a nav strip cannot inflate the average length and mute real prose.
pub(crate) fn bm25_scores(query: &[String], sections: &[Section], blocks: &[Block], keep_block: &[bool]) -> Vec<f64> {
    let count = sections.len();
    if count == 0usize {
        return Vec::new();
    }
    let mut lengths: Vec<usize> = Vec::new();
    for section in sections {
        let merged = merge_section_blocks(&section, &blocks, &keep_block);
        lengths.push(tokenize(&merged).len());
    }
    let mut total_len = 0usize;
    for at in 0usize..lengths.len() {
        total_len += lengths[at];
    }
    let avg = (total_len as f64) / ((count as f64) + 1.0);
    // Document frequency per query term, counted once per section.
    let mut dfs: Vec<usize> = Vec::new();
    for term in query {
        let mut df = 0usize;
        for section in sections {
            let words = tokenize(&merge_section_blocks(&section, &blocks, &keep_block));
            if contains_str(&words, &term) {
                df += 1usize;
            }
        }
        dfs.push(df);
    }
    let mut out: Vec<f64> = Vec::new();
    for s in 0usize..count {
        let section = &sections[s];
        let words = tokenize(&merge_section_blocks(&section, &blocks, &keep_block));
        let doc_len = lengths[s];
        let mut score = 0.0;
        for i in 0usize..query.len() {
            let term = &query[i];
            let tf = count_term(&words, &term);
            if tf == 0usize {
                continue;
            }
            let df = dfs[i];
            let ratio = (((count - df) as f64) + 0.5) / (((df as f64)) + 0.5);
            let idf = (1.0 + ratio).ln();
            let norm = BM25_K1 * ((1.0 - BM25_B) + BM25_B * ((doc_len as f64) / (if avg > 0.0 { avg } else { 1.0 })));
            let tf_f = tf as f64;
            score += idf * (tf_f / (tf_f + norm));
        }
        out.push(score);
    }
    return out;
}

pub(crate) fn merge_section_blocks(section: &Section, blocks: &[Block], keep_block: &[bool]) -> String {
    let mut merged = String::with_capacity(1024usize);
    for index in section.block_indexes.clone() {
        if index < blocks.len() && index < keep_block.len() && keep_block[index] {
            merged.push_str(&blocks[index].text);
            merged.push('\n');
        }
    }
    return merged;
}

pub(crate) fn count_term(words: &[String], needle: &str) -> usize {
    let mut used = 0usize;
    for word in words {
        if word == needle {
            used += 1usize;
        }
    }
    return used;
}

/// Emit the surviving sections in original document order. Re-sorting by score would be tempting and wrong:
/// a model quoting line numbers back to a page it fetched has to see the same order the page has.
pub(crate) fn render_sections(sections: &[Section], blocks: &[Block], keep_block: &[bool], wanted: &[bool]) -> String {
    let mut out = String::with_capacity(4096usize);
    for s in 0usize..sections.len() {
        if s >= wanted.len() || !wanted[s] {
            continue;
        }
        let section = &sections[s];
        if section.heading.len() > 0usize {
            out.push_str(&section.heading);
            out.push('\n');
        }
        for index in section.block_indexes.clone() {
            if index < blocks.len() && index < keep_block.len() && keep_block[index] {
                out.push_str(&blocks[index].text);
                out.push_str("\n\n");
            }
        }
    }
    return out.trim().to_string();
}

/// Cut a rendered page to a character budget at a paragraph boundary. The caller compares the length
/// before and after to learn whether a cut happened, and counts fences afterwards to close one honestly.
pub(crate) fn budget_cut(text: &str, free_chars: usize) -> String {
    let total = text.chars().count();
    if total <= free_chars {
        return text.to_string();
    }
    let text_bytes = text.as_bytes();
    let mut used = 0usize;
    let mut last_boundary = 0usize;
    let mut stop_at = 0usize;
    for (index, ch) in text.chars().enumerate() {
        if used >= free_chars {
            break;
        }
        used += 1usize;
        // A blank line is a block boundary: cutting there keeps whole blocks on both sides.
        if ch == '\n' && bytes_start_at(&text_bytes, index + 1usize, b"\n") {
            last_boundary = index;
        }
        stop_at = index;
    }
    let hard_end = clamp_to_boundary(text, stop_at + 1usize);
    let cut = if last_boundary > free_chars / 2usize { last_boundary } else { hard_end };
    return text[..cut].trim().to_string();
}

/// How many code fences a text opens. Fences are counted, not parsed: an odd count means the last block was
/// cut through the middle of a sample.
pub(crate) fn count_fences(text: &str) -> usize {
    let mut used = 0usize;
    let mut rest = text;
    loop {
        let at = rest.find("```");
        if at.is_none() {
            break;
        }
        used += 1usize;
        rest = &rest[at.unwrap_or(0usize) + 3usize..];
    }
    return used;
}

/// The whole pass: shape, farm rule, ranking, budget. `already_markdown` is set by callers that feed their
/// own Markdown (a converted document), so the converter runs once and never over an output it produced.
pub(crate) fn prune_page(source: &str, already_markdown: bool, query_text: &str, free_tokens: usize) -> PrunedPage {
    let markdown = if already_markdown { source.to_string() } else { html_to_markdown(&source) };
    let blocks = split_blocks(&markdown);
    let sections = sections_of(&blocks);
    // Which section owns each block, so the keep-anyway rule can read the heading it sits under.
    let mut owner: Vec<usize> = Vec::new();
    for _ in 0usize..blocks.len() {
        owner.push(0usize);
    }
    for s in 0usize..sections.len() {
        for index in sections[s].block_indexes.clone() {
            if index < blocks.len() {
                owner[index] = s;
            }
        }
    }
    let mut keep_block: Vec<bool> = Vec::new();
    let mut removed: Vec<String> = Vec::new();
    for i in 0usize..blocks.len() {
        let block = &blocks[i];
        if block.kind == "code" || block.kind == "table" {
            keep_block.push(true);
            continue;
        }
        let heading = if owner[i] < sections.len() { sections[owner[i]].heading.clone() } else { "".to_string() };
        if heading_is_reference(&heading) {
            keep_block.push(true);
            continue;
        }
        let pct = link_percent(block.chars, block.link_chars);
        if pct > LINK_DENSITY_PERCENT {
            keep_block.push(false);
            let mut note = String::with_capacity(64usize);
            note.push_str("block ");
            note.push_str(&i.to_string());
            note.push_str(": link text is ");
            note.push_str(&pct.to_string());
            note.push_str("% of the characters, dropped as a link farm");
            removed.push(note);
        } else {
            keep_block.push(true);
        }
    }
    let query = take_query_terms(&query_text);
    let scores = bm25_scores(&query, &sections, &blocks, &keep_block);
    let mut any_positive = false;
    for at in 0usize..scores.len() {
        if scores[at] > 0.0 {
            any_positive = true;
            break;
        }
    }
    let mut wanted: Vec<bool> = Vec::new();
    let mut recorded: Vec<(String, f64)> = Vec::new();
    for s in 0usize..sections.len() {
        let heading = sections[s].heading.clone();
        let score = if s < scores.len() { scores[s] } else { 0.0 };
        recorded.push((heading, score));
        let mut has_content = false;
        for index in sections[s].block_indexes.clone() {
            if index < keep_block.len() && keep_block[index] {
                has_content = true;
                break;
            }
        }
        let keep_it: bool;
        if any_positive {
            keep_it = score > 0.0 || s < KEEP_HEAD_SECTIONS;
        } else {
            keep_it = true;
        }
        wanted.push(keep_it && has_content);
    }
    let rendered = render_sections(&sections, &blocks, &keep_block, &wanted);
    // The budget is given in tokens because that is what the engine charges for; characters are the estimate
    // this layer can actually measure. A caller with no ceiling still gets a bounded page.
    let free_chars = if free_tokens > 0usize { free_tokens * CHARS_PER_TOKEN } else { 4096usize };
    let cut = budget_cut(&rendered, free_chars);
    let truncated = cut.chars().count() < rendered.chars().count();
    let mut body = cut;
    // A cut that lands inside a code sample would leave the model reading the rest of the page as code.
    let fence_closed = truncated && count_fences(&body) % 2usize == 1usize;
    if fence_closed {
        body.push_str("\n```");
    }
    return PrunedPage {
        text: body,
        removed: removed,
        scores: recorded,
        truncated: truncated,
        fence_closed: fence_closed,
    };
}

