//! The extension table the code search reads to decide which files it can parse at all.
//!
//! WHY this is all that remains: this file used to carry the whole block navigator - declarations
//! masked, grouped and stamped into `path:start-end | signature` records - because the `ast/block`
//! and `ast/outline` doors served it. Batch 2 retired those handlers for good, and the navigator
//! went with them rather than staying compiled and uncalled: dead code is deleted here, not parked.
//! What the search still asks of this module is one question - does this extension name a language
//! our own lexical rules can read - so a file in an unread language is skipped instead of parsed
//! with borrowed rules: CSS braces are not Rust braces, and an invented shape is worse than silence.

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lang { Rust, Js, Python, CCpp, Css }

/// The language a file's extension selects. Unknown extensions answer None so the caller can skip the
/// file rather than parse it with borrowed rules - CSS braces are not Rust braces, and an invented
/// shape is worse than silence.
pub fn detect_language(path: &str) -> Option<Lang> {
    let base = match path.rfind('/') { Some(slash) => &path[slash + 1usize..], None => path };
    let dot = match base.rfind('.') { None => return None, Some(found) => found };
    if dot + 1usize >= base.len() { return None; }
    let ext = base[dot + 1usize..].to_lowercase();
    if ext == "rs" { return Some(Lang::Rust); }
    if ext == "js" || ext == "mjs" || ext == "cjs" || ext == "ts" || ext == "tsx" || ext == "jsx" { return Some(Lang::Js); }
    if ext == "py" || ext == "pyw" { return Some(Lang::Python); }
    if ext == "css" || ext == "scss" { return Some(Lang::Css); }
    if ext == "c" || ext == "h" || ext == "cpp" || ext == "cc" || ext == "cxx" || ext == "hpp" || ext == "hxx" { return Some(Lang::CCpp); }
    None
}

#[cfg(test)]
mod guards {
    use super::{detect_language, Lang};

    #[test]
    fn an_extension_selects_the_language_and_an_unknown_one_gets_nothing() {
        assert_eq!(detect_language("src-tauri/src/api/extract.rs"), Some(Lang::Rust), "the app's own source is Rust");
        assert_eq!(detect_language("Release/ui/unstrata-v2.js"), Some(Lang::Js), "the UI bundle is JS");
        assert_eq!(detect_language("Release/tools/word_counter/count_words.py"), Some(Lang::Python), "a python path detects as Python");
        assert_eq!(detect_language("Release/ui/unstrata-ui.css"), Some(Lang::Css), "the stylesheet is CSS");
        assert_eq!(detect_language("README.md"), None, "a document is not parsed with borrowed rules");
    }
}
