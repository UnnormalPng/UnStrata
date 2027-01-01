//! Vocabulary-level reply-language mask (Step 1 of the anti-CJK pass).
//!
//! Why this file exists: a prompt that SAYS "English only" is a request, not a constraint. A dense
//! pack fine-tuned on a CJK-dominant corpus answers in Chinese anyway, and the person reads
//! characters they cannot paste back into a tool. A prompt can ask; only a `logit_bias` of -100 on
//! the token IDs that WRITE those characters can stop it.
//!
//! The mask is built from the artifact the engine actually loaded: the GGUF header's
//! `tokenizer.ggml.model`, `tokenizer.ggml.tokens` and `tokenizer.ggml.token_type`. Token IDs mean
//! something only inside one vocabulary, so the weights file is the ONE honest source of them.
//! Nothing here opens a tensor: the header is walked, the vocabulary array is read once, the two
//! ban lists are derived, and the strings are dropped. A 248 320-entry vocabulary costs a few
//! transient megabytes once, and the result lives in a process cache keyed by
//! `(path, mtime_nanos, file_size)` - an unchanged pack is read never again, a swapped pack is read
//! again on its new stamp.
//!
//! Decoding a piece is tokenizer-specific, and getting it wrong censors the wrong tokens:
//! - `tokenizer.ggml.model == "gpt2"` is byte-level BPE (Qwen, Llama 3). The vocabulary holds no
//!   bytes: each character of a piece is a CODE POINT of the `bytes_to_unicode` map, so `U+0120`
//!   means the byte `0x20` and `U+010A` means `0x0A`. The inverse map must run BEFORE any UTF-8
//!   inspection, or a piece that spells one Cyrillic letter is read as two Latin ones.
//! - `tokenizer.ggml.model == "llama"` is SentencePiece (Gemma, Llama 1/2). There `U+2581` is the
//!   word marker and stands for a space, and every other character is native UTF-8. Running the
//!   GPT-2 inverse over those pieces turns real Cyrillic into garbage and bans nothing.
//! - anything else, and a missing key, decodes natively. That direction is safe: the byte-level
//!   alphabet sits in `U+0021..U+007E`, `U+00A1..U+00AC`, `U+00AE..U+00FF` and `U+0100..U+0143`, and
//!   none of those ranges is a CJK code point, so a native reading of a byte-level piece can never
//!   invent a false CJK ban.
//!
//! What is never banned: any token whose `token_type != 1`. `1` is NORMAL in the enum this artifact
//! family writes (2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte), so the end-of-turn token,
//! the think-block tags and every `<|im_start|>`-style marker keep their logits exactly as the
//! weights trained them. A mask that silenced a control token would break the chat template and the
//! tool-call protocol to save one character class.
//!
//! The two modes:
//! - `block_cjk` keeps Russian and English. It bans only tokens whose decoded bytes form VALID UTF-8
//!   containing an ideograph of the four CJK ranges. Raw single-byte pieces (`0x80..0xFF`) are never
//!   banned, because they are the byte fallback a byte-level model uses to spell Cyrillic.
//! - `strict_english` bans every token with any byte `>= 0x80`, and relaxes to `block_cjk` while the
//!   active workspace is not ASCII-only: a path or a file name the tools must write can itself be
//!   Cyrillic, and an ASCII ceiling would make those edits impossible. See [`resolve_mode`].

use super::gguf::{gguf_skip, gguf_u32, gguf_u64};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The bias a banned token gets. llama.cpp clamps this at -100, which is the strongest suppression
/// the sampler accepts: it is not infinity, so a model that has nothing else to say can still speak.
pub const BIAS: f64 = -100.0;

/// The wire key the map rides on.
pub const MASK_KEY: &str = "logit_bias";

/// `token_type == 1`: an ordinary piece of text. The only kind this module may ever ban.
pub const TOKEN_NORMAL: u32 = 1;

/// The ceiling on a vocabulary this reader will accept. The largest real artifact here is under
/// 250 000 entries; a header that claims 50 million is a corrupt block or an attack, and refusing
/// it beats allocating against the claim.
const MAX_VOCAB_ENTRIES: u64 = 1_048_576;

/// The longest single token string worth reading. A vocabulary entry is a few bytes; anything past
/// this is a length field that was not a length field.
const MAX_TOKEN_BYTES: u64 = 4096;

/// How a vocabulary spells its pieces, taken from `tokenizer.ggml.model`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceCodec {
    /// Byte-level BPE: each character is a `bytes_to_unicode` code point standing for ONE byte.
    ByteLevel,
    /// SentencePiece: `U+2581` is a space, everything else is native UTF-8.
    SentencePiece,
    /// Read the piece as the UTF-8 bytes the header holds. Also the fallback for a model key this
    /// file does not know, which is the safe direction (see the module note).
    Native,
}

/// The mode the reader names, and the tokenizer's own name for it.
pub fn codec_of(model: &str) -> PieceCodec {
    match model.trim().to_ascii_lowercase().as_str() {
        "gpt2" | "byte-level" | "bytelevel" => PieceCodec::ByteLevel,
        "llama" | "spm" | "sentencepiece" => PieceCodec::SentencePiece,
        _ => PieceCodec::Native,
    }
}

/// What the person asked the answer to be written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyMode {
    /// Nothing is banned and nothing is sent.
    Off,
    /// Keep Russian and English; ban CJK ideographs only.
    BlockCjk,
    /// ASCII only.
    StrictEnglish,
}

impl ReplyMode {
    pub fn parse(word: &str) -> ReplyMode {
        match word.trim().to_ascii_lowercase().as_str() {
            "strict_english" | "strict-english" | "strict" | "ascii" | "ascii_only" => {
                ReplyMode::StrictEnglish
            }
            "block_cjk" | "block-cjk" | "cjk" | "no_cjk" => ReplyMode::BlockCjk,
            // A word this file does not know is `off`. A typo in a setting must not silently censor a
            // 250 000-entry vocabulary.
            _ => ReplyMode::Off,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ReplyMode::Off => "off",
            ReplyMode::BlockCjk => "block_cjk",
            ReplyMode::StrictEnglish => "strict_english",
        }
    }

    pub fn is_masking(self) -> bool {
        self != ReplyMode::Off
    }
}

/// The mode a request envelope asks for.
///
/// Two spellings exist and they do NOT mean the same thing, which is a fact about the interface
/// rather than about this function:
/// - `reply_language` is the explicit word: `"block_cjk"` or `"strict_english"`. It arms exactly what
///   it names, including the ASCII ceiling.
/// - `strict_english` is the boolean the Settings switch has written since Phase 9, and it defaults to
///   TRUE (`Release/ui/src/state.js` reads `uiPref('strictEnglishOn', true)`). That switch has only
///   ever driven a sentence in frame 0. Mapping its `true` to the ASCII ceiling would take every
///   Russian answer this product supports and ban its tokens on a person who never asked for that -
///   a silent behavior change behind a caption, which is the class of bug this repo keeps calling a
///   lie. So the legacy boolean arms `block_cjk`: it bans the CJK ideographs the sentence complains
///   about and leaves Cyrillic alone, exactly as the turn behaves today.
///
/// The strict ceiling is armed by the explicit string. Step 7A split the old single switch into the
/// three-state Reply Language control the run column paints now (`block_cjk`, `strict_english`,
/// `off`), and its envelope names the word directly; the legacy boolean keeps its weaker meaning -
/// CJK banned, Cyrillic untouched - for every older caller that still sends only the flag.
/// A body that names neither is `off`.
pub fn mode_of(obj: &Map<String, Value>) -> ReplyMode {
    for key in ["reply_language", "reply_lang", "replyLanguage"] {
        if let Some(word) = obj.get(key).and_then(|v| v.as_str()) {
            // An explicit value, including "off", is authoritative. Legacy booleans are consulted
            // only when no explicit word was supplied.
            return ReplyMode::parse(word);
        }
    }
    if obj.get("strict_english").and_then(|v| v.as_bool()) == Some(true) {
        return ReplyMode::BlockCjk;
    }
    if obj.get("block_cjk").and_then(|v| v.as_bool()) == Some(true) {
        return ReplyMode::BlockCjk;
    }
    ReplyMode::Off
}

/// True when every byte of the text is ASCII. A workspace path, or a file name the tools were told
/// to open, that fails this is what forces `strict_english` to relax.
pub fn is_ascii_text(text: &str) -> bool {
    text.is_ascii()
}

/// The sentence the UI shows when the strict mode is relaxed. It says what relaxed, what did not,
/// and why - a silent downgrade of a setting the person can see is the failure this repo keeps
/// calling a lie.
pub const NOTE_RELAXED: &str = "Reply Language 'strict_english' was applied as 'block_cjk': the active workspace path is not ASCII-only, and a ban on every byte >= 0x80 would also cut the paths and file names the coding tools must write. CJK characters are still banned.";

/// The mode to actually run, and the note that explains a downgrade.
pub fn resolve_mode(requested: ReplyMode, non_ascii_workspace: bool) -> (ReplyMode, Option<&'static str>) {
    if requested == ReplyMode::StrictEnglish && non_ascii_workspace {
        (ReplyMode::BlockCjk, Some(NOTE_RELAXED))
    } else {
        (requested, None)
    }
}

/// The four CJK ranges the mask bans: the Unified Ideographs block, extension A, the compatibility
/// ideographs, and the two supplementary planes. Kana (`U+3040..U+30FF`) and Hangul
/// (`U+AC00..U+D7AF`) are deliberately NOT in this list: the mode is named for CJK ideographs, and a
/// Russian answer must survive a model that knows its Japanese. Widen it here, in one place, if the
/// complaint ever changes.
pub fn is_cjk(cp: char) -> bool {
    let v = cp as u32;
    (0x4e00..=0x9fff).contains(&v)
        || (0x3400..=0x4dbf).contains(&v)
        || (0xf900..=0xfaff).contains(&v)
        || (0x20000..=0x2fa1f).contains(&v)
}

/// The three visible spans of the byte-level alphabet. Anything else in 0..256 is one of the 68
/// bytes GPT-2 pushed up from `U+0100`.
fn byte_level_visible(b: u32) -> bool {
    (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b)
}

/// The inverse of `bytes_to_unicode`, built from the encoder's own rule rather than hardcoded: the
/// visible spans map to themselves, and the remaining 68 bytes were numbered upward from `U+0100` in
/// byte order, so `U+010A` is `0x0A` and `U+0120` is `0x20`. `u16::MAX` marks a code point the map
/// does not hold, which is a piece this reader cannot decode byte-wise.
const GPT2_SHIFT_BASE: u32 = 0x100;
const GPT2_TABLE_LEN: usize = 0x144; // U+0100 + 68 remapped bytes = U+0143, plus one.

static GPT2_INVERSE: std::sync::LazyLock<[u16; GPT2_TABLE_LEN]> = std::sync::LazyLock::new(|| {
    let mut table = [u16::MAX; GPT2_TABLE_LEN];
    for b in 0..0x100u32 {
        if byte_level_visible(b) {
            table[b as usize] = b as u16;
        }
    }
    let mut shifted = 0u32;
    for b in 0..0x100u32 {
        if !byte_level_visible(b) {
            table[(GPT2_SHIFT_BASE + shifted) as usize] = b as u16;
            shifted += 1;
        }
    }
    table
});

/// The byte a byte-level character stands for, or None outside the map.
pub fn byte_level_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    if cp >= GPT2_TABLE_LEN as u32 {
        return None;
    }
    let v = GPT2_INVERSE[cp as usize];
    if v == u16::MAX {
        None
    } else {
        Some(v as u8)
    }
}

/// `<0xNN>` - the byte-fallback spelling a SentencePiece vocabulary uses for a byte it has no piece
/// for. It NAMES a byte outright, so it must be read as that byte and not as the six characters it
/// is written with.
pub fn fallback_byte(piece: &str) -> Option<u8> {
    let inner = piece.strip_prefix("<0x")?.strip_suffix(">")?;
    if inner.len() != 2 {
        return None;
    }
    u8::from_str_radix(inner, 16).ok()
}

/// The raw bytes a vocabulary piece stands for, under its tokenizer's spelling, or None when the
/// piece cannot be read byte-wise (a byte-level piece holding a character outside the alphabet).
pub fn decode_piece(piece: &str, codec: PieceCodec) -> Option<Vec<u8>> {
    if let Some(byte) = fallback_byte(piece) {
        return Some(vec![byte]);
    }
    match codec {
        PieceCodec::ByteLevel => {
            let mut out = Vec::with_capacity(piece.len());
            for ch in piece.chars() {
                out.push(byte_level_byte(ch)?);
            }
            Some(out)
        }
        PieceCodec::SentencePiece => {
            let mut out = Vec::with_capacity(piece.len());
            for ch in piece.chars() {
                if ch == '\u{2581}' {
                    out.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            Some(out)
        }
        PieceCodec::Native => Some(piece.as_bytes().to_vec()),
    }
}

/// Whether one decoded piece is banned by a mode. `bytes` are the piece's raw bytes as
/// [`decode_piece`] yields them.
pub fn banned_by(mode: ReplyMode, bytes: &[u8]) -> bool {
    match mode {
        ReplyMode::Off => false,
        ReplyMode::BlockCjk => {
            // A piece of ONE raw byte is the byte fallback. Banning `0x80..0xFF` would cut the only
            // road a Cyrillic character has out of a byte-level model, which is exactly what this
            // mode promises to keep open.
            if bytes.len() == 1 && bytes[0] >= 0x80 {
                return false;
            }
            // Half a character is not a character: an incomplete UTF-8 sequence is a piece whose
            // partner arrives in the next token, so it is not a CJK character this mode may censor.
            let Ok(text) = std::str::from_utf8(bytes) else {
                return false;
            };
            text.chars().any(is_cjk)
        }
        // ASCII only: any byte over 0x7F writes a non-ASCII character, complete or not.
        ReplyMode::StrictEnglish => bytes.iter().any(|b| *b >= 0x80),
    }
}

/// Which of the two wire shapes an endpoint wants. `logit_bias` is an OBJECT keyed by token id on
/// `/v1/chat/completions` and an ARRAY of `[id, bias]` pairs on `/completion`; handing either the
/// other's shape is a 400, so the endpoint decides and nothing guesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wire {
    Chat,
    Completion,
}

/// The endpoint of an outbound path, or None when the path is not one this mask may touch. A query
/// string is stripped first, because the forwarded path carries one.
pub fn wire_for_path(path: &str) -> Option<Wire> {
    let bare = path.split(['?', '#']).next().unwrap_or(path);
    let bare = bare.trim_end_matches('/');
    if bare.ends_with("/chat/completions") {
        Some(Wire::Chat)
    } else if bare.ends_with("/completions") || bare.ends_with("/completion") {
        Some(Wire::Completion)
    } else {
        None
    }
}

/// The object form: `{"<id>": -100}`.
#[cfg(test)]
pub fn bias_object(ids: &[u32]) -> Value {
    let mut map = Map::with_capacity(ids.len());
    for id in ids {
        map.insert(id.to_string(), Value::from(BIAS));
    }
    Value::Object(map)
}

/// The array form: `[[id, -100], ...]`.
#[cfg(test)]
pub fn bias_array(ids: &[u32]) -> Value {
    Value::Array(
        ids.iter()
            .map(|id| Value::Array(vec![Value::from(*id), Value::from(BIAS)]))
            .collect(),
    )
}

/// The token ids an existing `logit_bias` already carries, in either wire shape, WITH the bias value
/// each id holds. Read so a ban the caller wrote (the refusal clamp) and the reply-language ban share
/// ONE key instead of one overwriting the other - and so a value the caller chose (a boost, say) is
/// kept verbatim instead of being rewritten to the ban. A malformed pair keeps the ban value as its
/// fallback.
pub(crate) fn existing_pairs(current: &Value) -> Vec<(u32, f64)> {
    let mut out = Vec::new();
    match current {
        Value::Object(map) => {
            for (key, value) in map {
                if let Ok(id) = key.parse::<u32>() {
                    let bias = value.as_f64().unwrap_or(BIAS);
                    out.push((id, bias));
                }
            }
        }
        Value::Array(list) => {
            for entry in list {
                match entry {
                    Value::Array(pair) => {
                        if let Some(id) = pair.first().and_then(|v| v.as_u64()) {
                            if let Ok(id) = u32::try_from(id) {
                                let bias = pair.get(1).and_then(|v| v.as_f64()).unwrap_or(BIAS);
                                out.push((id, bias));
                            }
                        }
                    }
                    Value::Number(n) => {
                        if let Ok(id) = n.as_u64().unwrap_or(u64::MAX).try_into() {
                            out.push((id, BIAS));
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    out
}

/// The object form of a merged pair list: `{"<id>": <bias>}`, caller values kept as they arrived.
pub(crate) fn bias_object_pairs(pairs: &[(u32, f64)]) -> Value {
    let mut map = Map::with_capacity(pairs.len());
    for (id, bias) in pairs {
        map.insert(id.to_string(), Value::from(*bias));
    }
    Value::Object(map)
}

/// The array form of a merged pair list: `[[id, bias], ...]`, caller values kept as they arrived.
fn bias_array_pairs(pairs: &[(u32, f64)]) -> Value {
    Value::Array(
        pairs
            .iter()
            .map(|(id, bias)| Value::Array(vec![Value::from(*id), Value::from(*bias)]))
            .collect(),
    )
}

/// Attach the mask to a JSON object already in hand, unioning with any `logit_bias` it carries: the
/// caller's ids keep the bias values they arrived with, and only the new banned ids are written with
/// BIAS. Returns how many ids this call added: 0 means the body is unchanged, which callers log
/// nothing about and never fail on.
pub fn inject(payload: &mut Value, ids: &[u32], wire: Wire) -> usize {
    if ids.is_empty() {
        return 0;
    }
    let Some(obj) = payload.as_object_mut() else {
        return 0;
    };
    let mut merged: Vec<(u32, f64)> = match obj.get(MASK_KEY) {
        Some(current) => existing_pairs(current),
        None => Vec::new(),
    };
    let before = merged.len();
    for id in ids {
        if !merged.iter().any(|(existing, _)| existing == id) {
            merged.push((*id, BIAS));
        }
    }
    if merged.len() == before {
        return 0;
    }
    merged.sort_by_key(|(id, _)| *id);
    obj.insert(
        MASK_KEY.to_string(),
        match wire {
            Wire::Chat => bias_object_pairs(&merged),
            Wire::Completion => bias_array_pairs(&merged),
        },
    );
    merged.len() - before
}

/// The identity of the file a mask was built from. A pack replaced on disk changes both numbers, so
/// a stale mask cannot outlive the weights it named.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FileStamp {
    pub mtime_nanos: u128,
    pub size: u64,
}

pub fn file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    Some(FileStamp {
        mtime_nanos: mtime.as_nanos(),
        size: meta.len(),
    })
}

/// One vocabulary, reduced to the two ban lists. The token strings are gone by the time this exists:
/// a mask is two `Vec<u32>` plus the facts about where they came from.
#[derive(Clone)]
pub struct VocabMask {
    /// `tokenizer.ggml.model` verbatim: "gpt2", "llama", ... An absent key is the empty string.
    pub model: String,
    pub codec: PieceCodec,
    /// Entries the header named.
    pub vocab_len: usize,
    /// Entries of type NORMAL, which is every entry this module may consider.
    pub normal_tokens: usize,
    /// Entries kept OUT of the mask because their type is not NORMAL: the control and template
    /// tokens, counted so a screen can say the number honestly.
    pub special_kept: usize,
    /// Ascending ids `block_cjk` bans.
    pub cjk_ids: Arc<Vec<u32>>,
    /// Ascending ids `strict_english` bans. Always a superset of `cjk_ids`.
    pub ascii_ids: Arc<Vec<u32>>,
    pub path: PathBuf,
    pub stamp: FileStamp,
}

impl VocabMask {
    /// The ban list a mode asks for.
    pub fn ids_for(&self, mode: ReplyMode) -> Arc<Vec<u32>> {
        match mode {
            ReplyMode::Off => Arc::new(Vec::new()),
            ReplyMode::BlockCjk => self.cjk_ids.clone(),
            ReplyMode::StrictEnglish => self.ascii_ids.clone(),
        }
    }

    /// What a screen shows. Names only - the numbers are derived here, so a screen cannot disagree
    /// with the mask it was built from.
    pub fn report(&self) -> Value {
        serde_json::json!({
            "model_tokenizer": self.model,
            "codec": format!("{:?}", self.codec),
            "vocab_len": self.vocab_len,
            "normal_tokens": self.normal_tokens,
            "special_kept": self.special_kept,
            "cjk_banned": self.cjk_ids.len(),
            "ascii_banned": self.ascii_ids.len(),
            "file": self.path.display().to_string(),
        })
    }
}

/// Walk a GGUF v3 header and build the mask. Reads three keys and skips everything else without
/// touching it, and stops as soon as all three are in hand. `None` on anything malformed: a mask
/// that is not there is a feature that is off, which beats a mask built on guessed ids.
pub fn read_vocab_mask(path: &Path, stamp: FileStamp) -> Option<VocabMask> {
    let disk = std::fs::File::open(path).ok()?;
    // A 64 KiB buffer, because this walk issues roughly two reads per vocabulary entry: against a
    // bare `File` a 250 000-entry header costs a second of first-request latency in syscalls alone,
    // and the walk is on the request path until the mask is cached.
    let mut file = std::io::BufReader::with_capacity(1 << 16, disk);
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_err() || magic != *b"GGUF" {
        return None;
    }
    // v3 is the only layout this release ships; v1/v2 count keys in 32-bit fields, and mis-reading
    // one would name token ids that do not exist.
    if gguf_u32(&mut file)? != 3 {
        return None;
    }
    let _tensors = gguf_u64(&mut file)?;
    let n_kv = gguf_u64(&mut file)?;
    if n_kv > 1_000_000 {
        return None;
    }
    let file_len = stamp.size;
    let mut model: Option<String> = None;
    let mut tokens: Option<Vec<String>> = None;
    let mut types: Option<Vec<u32>> = None;
    for _ in 0..n_kv {
        let key = read_str(&mut file, 512)?;
        let kind = gguf_u32(&mut file)?;
        match key.as_str() {
            "tokenizer.ggml.model" if kind == 8 => model = Some(read_str(&mut file, 512)?),
            "tokenizer.ggml.tokens" if kind == 9 => tokens = Some(read_str_array(&mut file)?),
            "tokenizer.ggml.token_type" if kind == 9 => types = Some(read_u32_array(&mut file)?),
            _ => gguf_skip(&mut file, kind, file_len, 0)?,
        }
        if model.is_some() && tokens.is_some() && types.is_some() {
            break;
        }
    }
    let tokens = tokens?;
    let types = types.unwrap_or_default();
    let model = model.unwrap_or_default();
    let codec = codec_of(&model);

    let mut cjk: Vec<u32> = Vec::new();
    let mut ascii: Vec<u32> = Vec::new();
    let mut normal = 0usize;
    let mut kept = 0usize;
    for (index, piece) in tokens.iter().enumerate() {
        // A header that names no types at all is read the way llama.cpp reads it: NORMAL.
        let ty = types.get(index).copied().unwrap_or(TOKEN_NORMAL);
        if ty != TOKEN_NORMAL {
            kept += 1;
            continue;
        }
        normal += 1;
        let Some(bytes) = decode_piece(piece, codec) else {
            continue;
        };
        if banned_by(ReplyMode::BlockCjk, &bytes) {
            cjk.push(index as u32);
        }
        if banned_by(ReplyMode::StrictEnglish, &bytes) {
            ascii.push(index as u32);
        }
    }
    Some(VocabMask {
        model,
        codec,
        vocab_len: tokens.len(),
        normal_tokens: normal,
        special_kept: kept,
        cjk_ids: Arc::new(cjk),
        ascii_ids: Arc::new(ascii),
        path: path.to_path_buf(),
        stamp,
    })
}

/// One length-prefixed string, capped so a corrupt length cannot allocate. The lossy conversion is
/// deliberate at the vocabulary: an entry whose bytes are not UTF-8 still occupies its token id, and
/// a shifted index would ban the token AFTER the one the mask meant.
fn read_str<R: Read>(file: &mut R, max_len: u64) -> Option<String> {
    let len = gguf_u64(file)?;
    if len > max_len {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    // `read_exact`, never `read`: a buffered reader may hand back part of a request when its own
    // buffer boundary falls inside it, and a half-read field crooks the whole rest of the walk.
    file.read_exact(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// A string array: element type 8, then length + bytes per entry. The index of each entry IS its
/// token id, so an unreadable entry becomes the replacement character rather than being dropped.
/// A length over `MAX_TOKEN_BYTES` is refused BEFORE any allocation, and a read that comes up short
/// is a truncated header - so a bogus count can cost one loop, never a reservation.
fn read_str_array<R: Read>(file: &mut R) -> Option<Vec<String>> {
    let element = gguf_u32(file)?;
    if element != 8 {
        return None;
    }
    let count = gguf_u64(file)?;
    if count > MAX_VOCAB_ENTRIES {
        return None;
    }
    let mut out: Vec<String> = Vec::new();
    for _ in 0..count {
        let len = gguf_u64(file)?;
        if len > MAX_TOKEN_BYTES {
            return None;
        }
        let mut buf = vec![0u8; len as usize];
        file.read_exact(&mut buf).ok()?;
        out.push(String::from_utf8_lossy(&buf).into_owned());
    }
    Some(out)
}

/// An integer array read as u32. `tokenizer.ggml.token_type` is written as u32; the narrower and
/// wider element types of this family are accepted and widened, because the only fact asked of a
/// type is "is it 1". A short read ends the walk, so a header that claims more entries than it holds
/// yields no mask rather than a half one.
fn read_u32_array<R: Read>(file: &mut R) -> Option<Vec<u32>> {
    let element = gguf_u32(file)?;
    let width = match element {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    };
    let count = gguf_u64(file)?;
    if count > MAX_VOCAB_ENTRIES {
        return None;
    }
    let mut out: Vec<u32> = Vec::new();
    for _ in 0..count {
        let mut buf = [0u8; 8];
        file.read_exact(&mut buf[..width as usize]).ok()?;
        out.push(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]));
    }
    Some(out)
}

/// The masks this process has built, keyed by path and validated against the file's stamp. A few
/// packs live on this machine and a person points at them one at a time; past eight entries the map
/// is cleared rather than grown, because a mask is worth megabytes and a session is worth more.
static MASK_CACHE: std::sync::LazyLock<Mutex<HashMap<PathBuf, Arc<VocabMask>>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// The mask for one weights file, read once per `(path, mtime_nanos, file_size)`.
pub fn mask_for(path: &Path) -> Option<Arc<VocabMask>> {
    let stamp = file_stamp(path)?;
    let mut cache = MASK_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(hit) = cache.get(path) {
        if hit.stamp == stamp {
            return Some(hit.clone());
        }
    }
    let built = Arc::new(read_vocab_mask(path, stamp)?);
    if cache.len() >= 8 {
        cache.clear();
    }
    cache.insert(path.to_path_buf(), built.clone());
    Some(built)
}

/// The mode this process last sent, per vocabulary file. A map rather than one slot, so two files -
/// and, in the test suite, two tests that each stage their own pack - never inherit each other's
/// mode, and a turn that goes back to a second pack is judged against what THAT pack last ran.
static ACTIVE_MODE: std::sync::LazyLock<Mutex<HashMap<PathBuf, ReplyMode>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// Whether the mode just moved for this file. The FIRST request against a vocabulary reports
/// `changed`, so its prefix is not built on whatever mode the previous run sent.
pub fn note_mode(path: &Path, mode: ReplyMode) -> bool {
    let mut slot = ACTIVE_MODE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let changed = match slot.get(path) {
        Some(seen) => *seen != mode,
        None => true,
    };
    slot.insert(path.to_path_buf(), mode);
    changed
}

/// What one masking pass did, so the caller can log it and a test can assert on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskOutcome {
    /// The mode that actually ran, after any relaxation.
    pub mode: ReplyMode,
    /// The mode the caller asked for, before relaxation.
    pub requested: ReplyMode,
    /// Ids this call added to the body. 0 with a reason of "already there" is normal.
    pub added: usize,
    /// Total ids the banned list holds for this mode.
    pub banned: usize,
    /// Whether this request is the first under a new mode. See [`apply`].
    pub mode_switched: bool,
    /// Why nothing was injected, or why the mode was downgraded. None means the mask rode clean.
    pub note: Option<&'static str>,
}

/// The sentence sent when a body cannot be masked. One string so the log of a broken client is
/// greppable.
const NOTE_NOT_LOCAL: &str = "reply-language mask skipped: the backend is an external API, and this machine's token ids mean nothing to someone else's vocabulary.";
const NOTE_NOT_ENDPOINT: &str = "reply-language mask skipped: the path is not /v1/chat/completions or /completion, so its logit_bias shape is unknown.";
const NOTE_NO_MODEL: &str = "reply-language mask skipped: no weights file on this machine names a vocabulary.";
const NOTE_NO_MASK: &str = "reply-language mask skipped: the vocabulary header could not be read.";
const NOTE_TOO_MANY: &str = "reply-language mask skipped: this vocabulary's banned list is larger than one request body should carry; the prompt override still applies and the mask needs a sampler, not a bigger payload.";

/// The largest banned list this release will put on one request body. The number is a wire decision,
/// not a guess at a vocabulary: at about fifteen bytes per id (`"12345":-100,`), 65 536 ids is roughly
/// a megabyte the engine has to parse before it answers the first token, on every turn. A pack whose
/// CJK ban list is bigger than that is a pack that wants a sampler slot or a banned-token file, and
/// the honest move is to say so and leave the body alone - not to ship a 5 MB request and hope.
pub const BIAS_ID_CAP: usize = 65_536;

/// Mask one outbound body for one endpoint.
///
/// The gate is the caller's `local` flag, and it is not decorative: the ids come from THIS machine's
/// weights file, and an external backend is a different model whose vocabulary assigns unrelated
/// numbers. Sending them there would bias arbitrary tokens of someone else's model, so on an
/// external endpoint nothing is added.
///
/// `cache_prompt` is handled here because the mode and the prompt prefix move together. Frame 0
/// carries the `strict_english` sentence, so switching modes rewrites the pinned directive and
/// therefore the token prefix the engine's prompt cache is keyed on; the `logit_bias` map itself is
/// applied at sampling time and is not part of that cache, so it cannot ride into the next turn. The
/// one request that switches goes out with `cache_prompt: false`, which is the belt-and-braces half:
/// it guarantees no half-built prefix from the previous mode is reused on the turn that changes the
/// rules.
pub fn apply(
    payload: &mut Value,
    endpoint: &str,
    model_path: Option<&Path>,
    requested: ReplyMode,
    local: bool,
    non_ascii_workspace: bool,
) -> MaskOutcome {
    let (mode, relax_note) = resolve_mode(requested, non_ascii_workspace);
    let mut outcome = MaskOutcome {
        mode,
        requested,
        added: 0,
        banned: 0,
        mode_switched: false,
        note: relax_note,
    };
    if mode == ReplyMode::Off {
        return outcome;
    }
    if !local {
        outcome.note = Some(NOTE_NOT_LOCAL);
        return outcome;
    }
    let Some(wire) = wire_for_path(endpoint) else {
        outcome.note = Some(NOTE_NOT_ENDPOINT);
        return outcome;
    };
    let Some(path) = model_path else {
        outcome.note = Some(NOTE_NO_MODEL);
        return outcome;
    };
    let Some(mask) = mask_for(path) else {
        outcome.note = Some(NOTE_NO_MASK);
        return outcome;
    };
    let ids = mask.ids_for(mode);
    outcome.banned = ids.len();
    if ids.len() > BIAS_ID_CAP {
        // Nothing is sent, so nothing about the prefix changed either: the mode is not recorded as
        // switched, because the engine saw exactly the request it would have seen anyway.
        outcome.note = Some(NOTE_TOO_MANY);
        return outcome;
    }
    outcome.mode_switched = note_mode(path, mode);
    if outcome.mode_switched {
        payload
            .as_object_mut()
            .map(|obj| obj.insert("cache_prompt".to_string(), Value::Bool(false)));
    }
    outcome.added = inject(payload, &ids, wire);
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The forward half of `bytes_to_unicode`, written out independently of the table above, so a
    /// passing round-trip proves the inverse really is an inverse and not the same mistake twice.
    fn gpt2_forward_byte(b: u8) -> char {
        let v = u32::from(b);
        if byte_level_visible(v) {
            return char::from_u32(v).expect("a visible byte is a scalar value");
        }
        let mut shifted = 0u32;
        for candidate in 0..0x100u32 {
            if byte_level_visible(candidate) {
                continue;
            }
            if candidate == v {
                return char::from_u32(GPT2_SHIFT_BASE + shifted).expect("the shift stays in range");
            }
            shifted += 1;
        }
        unreachable!("every byte is either visible or shifted");
    }

    fn gpt2_piece(text: &str) -> String {
        text.as_bytes().iter().map(|b| gpt2_forward_byte(*b)).collect()
    }

    fn key(buf: &mut Vec<u8>, name: &str) {
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
    }

    fn string_value(buf: &mut Vec<u8>, text: &str) {
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
        buf.extend_from_slice(text.as_bytes());
    }

    /// A whole GGUF v3 header carrying the three vocabulary keys, built from the pieces a test names.
    /// NOT ONE weight byte follows: the mask reader must not need one, and this is the proof.
    fn vocab_file(name: &str, model: &str, tokens: &[String], types: &[u32]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-vocab-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp folder for a staged header");
        let path = dir.join(format!("{name}.gguf"));
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        key(&mut buf, "general.architecture");
        string_value(&mut buf, "testarch");
        key(&mut buf, "tokenizer.ggml.model");
        string_value(&mut buf, model);
        key(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for token in tokens {
            buf.extend_from_slice(&(token.len() as u64).to_le_bytes());
            buf.extend_from_slice(token.as_bytes());
        }
        key(&mut buf, "tokenizer.ggml.token_type");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&(types.len() as u64).to_le_bytes());
        for ty in types {
            buf.extend_from_slice(&ty.to_le_bytes());
        }
        std::fs::write(&path, &buf).expect("the staged header is written");
        path
    }

    fn cleanup(path: &Path) {
        let _ = std::fs::remove_dir_all(path.parent().expect("a staged file sits in a folder"));
    }

    #[test]
    fn the_gpt2_inverse_names_the_space_the_newline_and_every_byte_between() {
        // The two mappings the brief names, by name, before the sweep.
        assert_eq!(byte_level_byte('\u{0120}'), Some(b' '), "U+0120 is the space");
        assert_eq!(byte_level_byte('\u{010A}'), Some(b'\n'), "U+010A is the newline");
        assert_eq!(byte_level_byte('a'), Some(b'a'), "a visible character is itself");
        assert_eq!(byte_level_byte('\u{00A1}'), Some(0xa1), "first byte of the second span");
        assert_eq!(byte_level_byte('\u{00E9}'), Some(0xe9), "last byte of the third span");
        assert_eq!(byte_level_byte('\u{0143}'), Some(0xad), "the 68th shifted byte is U+00AD");
        assert_eq!(byte_level_byte('\u{4e2d}'), None, "an ideograph is outside the map");
        // And the sweep: all 256 bytes round-trip through the piece spelling.
        for value in 0u16..=255u16 {
            let byte = value as u8;
            let piece = gpt2_forward_byte(byte).to_string();
            assert_eq!(
                decode_piece(&piece, PieceCodec::ByteLevel),
                Some(vec![byte]),
                "byte {value} must round-trip"
            );
        }
    }

    #[test]
    fn a_byte_level_piece_is_remapped_before_any_utf8_is_read() {
        // The bug this test keeps out: read natively, the piece for one ideograph is three Latin
        // letters and NOTHING gets banned; remapped first, it is the ideograph.
        let piece = gpt2_piece("\u{4e2d}");
        assert_ne!(piece, "\u{4e2d}", "a byte-level piece never looks like the character it spells");
        let bytes = decode_piece(&piece, PieceCodec::ByteLevel).unwrap();
        assert_eq!(bytes, "\u{4e2d}".as_bytes());
        assert!(banned_by(ReplyMode::BlockCjk, &bytes), "remapped, it is banned");
        assert!(
            !banned_by(ReplyMode::BlockCjk, piece.as_bytes()),
            "the native reading is the wrong answer this tokenizer must not use"
        );
    }

    #[test]
    fn a_sentencepiece_vocabulary_keeps_its_native_bytes_and_its_word_marker() {
        // U+2581 is a space here and NOTHING else. Running the byte-level inverse over a SentencePiece
        // piece - what a reader that guesses "gpt2" does - turns Russian into garbage and bans nothing.
        let hello = "\u{041f}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442}";
        let bytes = decode_piece(&format!("\u{2581}{hello}"), PieceCodec::SentencePiece).unwrap();
        assert_eq!(bytes.first(), Some(&b' '), "the marker became a space");
        assert_eq!(std::str::from_utf8(&bytes[1..]).unwrap(), hello, "the letters are their own bytes");
        assert!(!banned_by(ReplyMode::BlockCjk, &bytes), "Russian survives the CJK mode");
        assert!(banned_by(ReplyMode::StrictEnglish, &bytes), "and the strict mode is the one that bans it");
        // The marker is not part of the byte-level alphabet, so a byte-level reader refuses it.
        assert_eq!(decode_piece("\u{2581}", PieceCodec::SentencePiece), Some(vec![b' ']));
        assert_eq!(decode_piece("\u{2581}", PieceCodec::ByteLevel), None);
    }

    #[test]
    fn the_byte_fallback_spelling_names_one_byte_and_is_read_as_one_byte() {
        assert_eq!(fallback_byte("<0x90>"), Some(0x90));
        assert_eq!(decode_piece("<0xD0>", PieceCodec::SentencePiece), Some(vec![0xd0]));
        assert_eq!(decode_piece("<0x41>", PieceCodec::ByteLevel), Some(vec![b'A']));
        assert_eq!(fallback_byte("<0xZZ>"), None);
        assert_eq!(fallback_byte("<0x123>"), None);
        assert_eq!(fallback_byte("A"), None);
    }

    #[test]
    fn block_cjk_bans_ideographs_and_keeps_russian_and_the_byte_fallback() {
        for cp in [0x4e00u32, 0x9fff, 0x3400, 0x4dbf, 0xf900, 0xfaff, 0x20000, 0x2fa1f] {
            let text = char::from_u32(cp).unwrap().to_string();
            assert!(banned_by(ReplyMode::BlockCjk, text.as_bytes()), "U+{cp:04X} is CJK");
        }
        // Kana and Hangul sit outside the four ranges this mode names, by design.
        assert!(!banned_by(ReplyMode::BlockCjk, "\u{3042}".as_bytes()));
        assert!(!banned_by(ReplyMode::BlockCjk, "\u{ac00}".as_bytes()));
        // Russian, English, digits, punctuation.
        for piece in ["\u{041f}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442}", "Hello", "1234", " ```"] {
            assert!(!banned_by(ReplyMode::BlockCjk, piece.as_bytes()), "{piece:?} is not CJK");
        }
        // The raw fallback byte, and half of a multi-byte character: never banned, because this is
        // the road a Cyrillic answer takes out of a byte-level model.
        for byte in [0x80u8, 0x90, 0xd0, 0xff] {
            assert!(!banned_by(ReplyMode::BlockCjk, &[byte]), "raw byte {byte:#04X} stays legal");
        }
        assert!(!banned_by(ReplyMode::BlockCjk, &[0xd0, 0x9f]), "half a character stays legal");
        assert!(!banned_by(ReplyMode::Off, "\u{4e2d}".as_bytes()), "off bans nothing at all");
    }

    #[test]
    fn strict_english_bans_every_byte_over_0x7f() {
        assert!(banned_by(ReplyMode::StrictEnglish, "\u{041f}".as_bytes()));
        assert!(banned_by(ReplyMode::StrictEnglish, "\u{4e2d}".as_bytes()));
        assert!(banned_by(ReplyMode::StrictEnglish, &[0x80]));
        assert!(banned_by(ReplyMode::StrictEnglish, &[0xd0, 0x9f]), "half a character too");
        assert!(!banned_by(ReplyMode::StrictEnglish, b"Hello"));
        assert!(!banned_by(ReplyMode::StrictEnglish, b"\n\t ```"));
        // The strict list is always a superset of the CJK list: an ideograph is written in bytes.
        for piece in ["\u{4e2d}", "\u{3400}"] {
            assert!(banned_by(ReplyMode::BlockCjk, piece.as_bytes()));
            assert!(banned_by(ReplyMode::StrictEnglish, piece.as_bytes()));
        }
    }

    #[test]
    fn control_and_user_defined_tokens_are_never_banned() {
        // An end-of-turn marker, a think-block tag and a user-defined token, three of them SPELLED
        // with an ideograph. That is the trap: the TYPE is the law, not the text.
        let ideograph = "\u{4e2d}".to_string();
        let tokens = vec![
            "<|im_end|>".to_string(),
            ideograph.clone(),
            ideograph.clone(),
            ideograph.clone(),
            ideograph.clone(),
        ];
        let types = vec![3u32, 3, 4, 6, 1];
        let path = vocab_file("specials", "llama", &tokens, &types);
        let mask = mask_for(&path).expect("a staged header is readable");
        assert_eq!(mask.vocab_len, 5);
        assert_eq!(mask.special_kept, 4, "four entries are not type 1");
        assert_eq!(mask.normal_tokens, 1);
        assert_eq!(mask.cjk_ids.as_slice(), &[4u32], "only the NORMAL one is banned");
        assert_eq!(mask.ascii_ids.as_slice(), &[4u32]);
        cleanup(&path);
    }

    #[test]
    fn the_tokenizer_key_decides_how_a_piece_is_read() {
        // The same four characters in two vocabularies, and only the vocabulary whose spelling says
        // "this is an ideograph" gets banned. That is the dispatch, proven on files rather than on
        // the decode helper.
        let native = "\u{4e2d}".to_string();
        let spelled = gpt2_piece("\u{4e2d}");
        let gpt2 = vocab_file(
            "gpt2-dispatch",
            "gpt2",
            &[spelled.clone(), "Hello".to_string()],
            &[1u32, 1],
        );
        let spm = vocab_file(
            "spm-dispatch",
            "llama",
            &[native.clone(), spelled.clone(), "\u{2581}\u{041f}".to_string()],
            &[1u32, 1, 1],
        );
        let gpt2_mask = mask_for(&gpt2).expect("the gpt2 header is readable");
        assert_eq!(gpt2_mask.codec, PieceCodec::ByteLevel);
        assert_eq!(gpt2_mask.cjk_ids.as_slice(), &[0u32], "the remapped piece is the ideograph");
        assert_eq!(gpt2_mask.ascii_ids.len(), 1, "ASCII text is untouched by the strict mode");
        let spm_mask = mask_for(&spm).expect("the sentencepiece header is readable");
        assert_eq!(spm_mask.codec, PieceCodec::SentencePiece);
        assert_eq!(spm_mask.cjk_ids.as_slice(), &[0u32], "only the native ideograph is CJK here");
        assert_eq!(
            spm_mask.ascii_ids.as_slice(),
            &[0u32, 1, 2],
            "the ideograph, the byte-level spelling read as Latin mojibake, and the marker are all non-ASCII"
        );
        cleanup(&gpt2);
        cleanup(&spm);
    }

    #[test]
    fn a_mask_is_read_once_and_rebuilt_when_the_file_moves() {
        let first = vocab_file("stamp", "llama", &["\u{4e2d}".to_string()], &[1u32]);
        let before = mask_for(&first).expect("the first read works");
        assert_eq!(before.vocab_len, 1);
        assert_eq!(before.cjk_ids.len(), 1);
        // The same bytes: the cache answers, and the mask is the SAME allocation, so a turn pays for
        // the header walk once however many messages it sends.
        let again = mask_for(&first).expect("the cached read works");
        assert!(Arc::ptr_eq(&before.cjk_ids, &again.cjk_ids), "an unchanged file is not re-read");
        // A pack swapped under the same name changes the size, and the stamp says so.
        let swapped = vocab_file(
            "stamp",
            "llama",
            &["\u{4e2d}".to_string(), "\u{4e8c}".to_string(), "Hello".to_string()],
            &[1u32, 1, 1],
        );
        let after = mask_for(&swapped).expect("the rebuilt read works");
        assert_eq!(after.vocab_len, 3, "a moved file is re-read, not inherited");
        assert_eq!(after.cjk_ids.len(), 2);
        assert!(!Arc::ptr_eq(&before.cjk_ids, &after.cjk_ids));
        cleanup(&swapped);
    }

    #[test]
    fn a_truncated_or_foreign_header_is_refused_not_guessed() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-vocab-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let not_gguf = dir.join("safetensors");
        std::fs::write(&not_gguf, b"not a gguf file at all").unwrap();
        assert!(mask_for(&not_gguf).is_none(), "a foreign file yields no mask");
        let whole = vocab_file("cut", "gpt2", &["a".to_string()], &[1u32]);
        let bytes = std::fs::read(&whole).unwrap();
        let cut = dir.join("cut.gguf");
        std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
        assert!(mask_for(&cut).is_none(), "a header that stops mid-vocabulary yields no mask");
        // A path that is not a file at all.
        assert!(mask_for(&dir).is_none(), "a folder is not a vocabulary");
        cleanup(&whole);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_endpoint_decides_the_wire_shape() {
        assert_eq!(wire_for_path("/v1/chat/completions"), Some(Wire::Chat));
        assert_eq!(wire_for_path("/chat/completions"), Some(Wire::Chat));
        assert_eq!(wire_for_path("/completion"), Some(Wire::Completion));
        assert_eq!(wire_for_path("/v1/completions"), Some(Wire::Completion));
        assert_eq!(wire_for_path("/completion/"), Some(Wire::Completion));
        assert_eq!(wire_for_path("/v1/chat/completions?alt=text"), Some(Wire::Chat));
        assert_eq!(wire_for_path("/api/chat/stop"), None, "a door with no logit_bias shape");

        let ids: Vec<u32> = vec![7, 42];
        let mut chat = serde_json::json!({"model": "pack", "messages": []});
        assert_eq!(inject(&mut chat, &ids, Wire::Chat), 2);
        assert_eq!(chat["logit_bias"]["7"], Value::from(-100.0));
        assert_eq!(chat["logit_bias"]["42"], Value::from(-100.0));
        assert!(chat["logit_bias"].is_object(), "chat completions takes an object");

        let mut completion = serde_json::json!({"model": "pack", "prompt": "hi"});
        assert_eq!(inject(&mut completion, &ids, Wire::Completion), 2);
        assert!(completion["logit_bias"].is_array(), "the completion route takes an array");
        assert_eq!(completion["logit_bias"][0][0], Value::from(7u32));
        assert_eq!(completion["logit_bias"][1][1], Value::from(-100.0));

        // An id list already on the body is UNIONED, never overwritten: the refusal clamp and the
        // reply-language ban are two features, one wire key.
        let mut shared = serde_json::json!({"logit_bias": {"42": -100.0, "9": -100.0}});
        assert_eq!(inject(&mut shared, &ids, Wire::Chat), 1, "42 was already banned");
        assert_eq!(shared["logit_bias"].as_object().map(|m| m.len()), Some(3));
        assert!(shared["logit_bias"]["9"].is_number(), "the caller's own ban survives");
        // The union keeps VALUES, not only ids: a boost the caller wrote is never inverted into a ban.
        let mut boosted = serde_json::json!({"logit_bias": {"7": 1.0}});
        assert_eq!(inject(&mut boosted, &ids, Wire::Chat), 1, "42 is new, 7 was already carried");
        assert_eq!(boosted["logit_bias"]["7"], Value::from(1.0), "a client boost keeps its value");
        assert_eq!(boosted["logit_bias"]["42"], Value::from(-100.0), "the banned id rides with BIAS");
        // The same union across shapes: an array in, an object out, nothing lost.
        let mut crossed = serde_json::json!({"logit_bias": [[9, -100.0]]});
        assert_eq!(inject(&mut crossed, &ids, Wire::Chat), 2);
        assert!(crossed["logit_bias"]["9"].is_number());
        // Re-applying the same mask adds nothing, so a retried request never grows a body.
        assert_eq!(inject(&mut crossed, &ids, Wire::Chat), 0);
        // And a body that is not an object is left alone.
        let mut scalar = Value::from("text");
        assert_eq!(inject(&mut scalar, &ids, Wire::Chat), 0);
    }

    #[test]
    fn an_external_backend_gets_no_bias_at_all() {
        let path = vocab_file("external", "llama", &["\u{4e2d}".to_string()], &[1u32]);
        let mut payload = serde_json::json!({"model": "someone-elses-api", "messages": []});
        let outcome = apply(&mut payload, "/v1/chat/completions", Some(&path), ReplyMode::StrictEnglish, false, false);
        assert!(payload.get("logit_bias").is_none(), "no token id of ours leaves this machine");
        assert_eq!(outcome.added, 0);
        assert!(outcome.note.is_some(), "and the reason is said out loud");
        cleanup(&path);
    }

    #[test]
    fn a_mode_change_skips_the_prompt_cache_once() {
        let path = vocab_file(
            "cache",
            "gpt2",
            &[gpt2_piece("\u{4e2d}"), "Hello".to_string()],
            &[1u32, 1],
        );
        let mut first = serde_json::json!({"messages": [], "cache_prompt": true});
        let one = apply(&mut first, "/chat/completions", Some(&path), ReplyMode::BlockCjk, true, false);
        assert!(one.mode_switched, "the first turn against a vocabulary has no previous mode");
        assert_eq!(first["cache_prompt"], Value::Bool(false), "so its prefix is not trusted");
        assert_eq!(one.added, 1);
        assert_eq!(one.banned, 1);

        let mut second = serde_json::json!({"messages": [], "cache_prompt": true});
        let two = apply(&mut second, "/chat/completions", Some(&path), ReplyMode::BlockCjk, true, false);
        assert!(!two.mode_switched, "the same mode again is not a switch");
        assert_eq!(second["cache_prompt"], Value::Bool(true), "and the warm prefix is asked for again");
        assert!(two.note.is_none());

        let mut third = serde_json::json!({"messages": [], "cache_prompt": true});
        let three = apply(&mut third, "/chat/completions", Some(&path), ReplyMode::StrictEnglish, true, false);
        assert!(three.mode_switched, "the strict mode is a different mask");
        assert_eq!(third["cache_prompt"], Value::Bool(false), "so the turn that changes rules reprefills");
        assert_eq!(three.banned, 1, "ASCII text is still the only unbanned piece here");
        cleanup(&path);
    }

    #[test]
    fn strict_english_relaxes_when_the_workspace_is_not_ascii() {
        let (mode, note) = resolve_mode(ReplyMode::StrictEnglish, true);
        assert_eq!(mode, ReplyMode::BlockCjk, "a Cyrillic path and an ASCII ceiling cannot coexist");
        let note = note.expect("and the downgrade is named, not silent");
        assert!(note.contains("block_cjk") && note.contains("CJK characters are still banned"));
        assert_eq!(resolve_mode(ReplyMode::StrictEnglish, false), (ReplyMode::StrictEnglish, None));
        assert_eq!(resolve_mode(ReplyMode::BlockCjk, true), (ReplyMode::BlockCjk, None));
        assert_eq!(resolve_mode(ReplyMode::Off, true), (ReplyMode::Off, None));
        assert!(!is_ascii_text("C:\\Users\\\u{0410}\u{043d}\u{043d}\u{0430}\\proj"));
        assert!(is_ascii_text("C:\\repo\\Release"));

        // Through the door itself: the body that asked for strict gets the CJK list instead, and says why.
        let path = vocab_file(
            "relax",
            "gpt2",
            &[gpt2_piece("\u{4e2d}"), gpt2_piece("\u{041f}")],
            &[1u32, 1],
        );
        let mut payload = serde_json::json!({"messages": []});
        let outcome = apply(&mut payload, "/chat/completions", Some(&path), ReplyMode::StrictEnglish, true, true);
        assert_eq!(outcome.requested, ReplyMode::StrictEnglish);
        assert_eq!(outcome.mode, ReplyMode::BlockCjk);
        assert_eq!(outcome.banned, 1, "the ideograph only - the Cyrillic piece stays legal");
        assert_eq!(outcome.note, Some(NOTE_RELAXED));
        cleanup(&path);
    }

    #[test]
    fn the_envelope_is_read_in_both_spellings() {
        let named: Value = serde_json::from_str(r#"{"reply_language":"strict_english"}"#).unwrap();
        assert_eq!(mode_of(named.as_object().unwrap()), ReplyMode::StrictEnglish);
        let dashed: Value = serde_json::from_str(r#"{"reply_language":"Block-CJK"}"#).unwrap();
        assert_eq!(mode_of(dashed.as_object().unwrap()), ReplyMode::BlockCjk);
        let legacy: Value = serde_json::from_str(r#"{"strict_english":true}"#).unwrap();
        assert_eq!(
            mode_of(legacy.as_object().unwrap()),
            ReplyMode::BlockCjk,
            "the switch that defaults on may not arm a ceiling nobody chose: Cyrillic stays legal"
        );
        let off: Value = serde_json::from_str(r#"{"strict_english":false}"#).unwrap();
        assert_eq!(mode_of(off.as_object().unwrap()), ReplyMode::Off);
        let empty: Value = serde_json::from_str("{}").unwrap();
        assert_eq!(mode_of(empty.as_object().unwrap()), ReplyMode::Off);
        // An unknown word is off, never a guess: a typo must not censor a vocabulary.
        let typo: Value = serde_json::from_str(r#"{"reply_language":"strict_englis"}"#).unwrap();
        assert_eq!(mode_of(typo.as_object().unwrap()), ReplyMode::Off);
        assert_eq!(ReplyMode::parse("  STRICT "), ReplyMode::StrictEnglish);
        assert_eq!(ReplyMode::BlockCjk.as_str(), "block_cjk");
        assert!(ReplyMode::StrictEnglish.is_masking() && !ReplyMode::Off.is_masking());
    }

    #[test]
    fn explicit_reply_language_off_overrides_legacy_booleans() {
        let value: Value = serde_json::from_str(
            r#"{"reply_language":"off","strict_english":true,"block_cjk":true}"#,
        )
        .expect("explicit off envelope");
        assert_eq!(mode_of(value.as_object().expect("object")), ReplyMode::Off);
        let null: Value = serde_json::from_str(
            r#"{"reply_language":null,"strict_english":true,"block_cjk":true}"#,
        )
        .expect("null legacy envelope");
        assert_eq!(mode_of(null.as_object().expect("object")), ReplyMode::BlockCjk);
        let absent: Value = serde_json::from_str(
            r#"{"strict_english":true,"block_cjk":true}"#,
        )
        .expect("absent legacy envelope");
        assert_eq!(mode_of(absent.as_object().expect("object")), ReplyMode::BlockCjk);
    }

    #[test]
    fn forty_thousand_entries_are_read_and_serialized_without_a_weight_byte() {
        // The shape of a real vocabulary at a tenth of the installed pack's size, in a file under a
        // megabyte: this is where a mask is measured, and no 111 GB artifact is opened to do it.
        // This test is not decoration - it is the only one whose header crosses a 64 KiB read
        // boundary, and it was written against the reader that assumed `Read::read` always fills the
        // buffer it is handed. It failed on entry 4 459 and pinned the fix to `read_exact`.
        const ENTRIES: usize = 40_000;
        let mut tokens: Vec<String> = Vec::with_capacity(ENTRIES);
        let mut types: Vec<u32> = Vec::with_capacity(ENTRIES);
        for index in 0..ENTRIES {
            if index % 10 == 0 {
                let cp = 0x4e00 + (index % 1000) as u32;
                let mut encoded = [0u8; 4];
                let text = char::from_u32(cp).unwrap().encode_utf8(&mut encoded);
                tokens.push(gpt2_piece(text));
                // Every 500th ideograph entry is marked CONTROL by the header, which is what a real
                // file does with a special token that happens to spell an ideograph: never bannable.
                types.push(if index % 500 == 0 { 3 } else { 1 });
            } else {
                tokens.push(format!("tok{index}"));
                types.push(1);
            }
        }
        let path = vocab_file("big", "gpt2", &tokens, &types);
        let size = std::fs::metadata(&path).expect("the staged file exists").len();
        assert!(size < 1_500_000, "a header of {size} bytes is not a weights file");

        let started = std::time::Instant::now();
        let mask = mask_for(&path).expect("a header of this size is read");
        let read_in = started.elapsed();
        assert_eq!(mask.vocab_len, ENTRIES);
        let control_ideographs = ENTRIES / 500;
        assert_eq!(
            mask.cjk_ids.len(),
            ENTRIES / 10 - control_ideographs,
            "every ideograph piece is banned except the ones the header marked control"
        );
        assert_eq!(mask.ascii_ids.len(), mask.cjk_ids.len(), "the byte-level pieces are the only non-ASCII ones");
        assert_eq!(mask.special_kept, control_ideographs);
        // Cached: a second call answers from the map, same ids, same allocation.
        assert!(Arc::ptr_eq(&mask.cjk_ids, &mask_for(&path).unwrap().cjk_ids));

        let started = std::time::Instant::now();
        let object = serde_json::to_string(&bias_object(mask.cjk_ids.as_slice())).expect("the object form writes");
        let object_in = started.elapsed();
        let parsed: Value = serde_json::from_str(&object).expect("and reads back as JSON");
        assert_eq!(parsed.as_object().map(|m| m.len()), Some(mask.cjk_ids.len()));
        let array = serde_json::to_string(&bias_array(mask.cjk_ids.as_slice())).expect("the array form writes");
        assert!(array.starts_with("[[") && array.contains(",-100.0]"));
        // Bounds, not flapping: a 40 000-id map is tens of kilobytes of JSON and a fraction of a
        // second. A regression that rebuilt the mask per turn would show up here first. The size
        // bound is DERIVED (about ten bytes of `"12345":-100,` per id), because the same number is
        // what a request body costs on the wire - see the scaling note in the feature audit.
        assert!(
            object.len() > mask.cjk_ids.len() * 10,
            "the map really carries the ids: {} bytes for {} ids",
            object.len(),
            mask.cjk_ids.len()
        );
        assert!(read_in.as_secs() < 10, "reading 40 000 entries took {read_in:?}");
        assert!(object_in.as_secs() < 10, "serializing 40 000 biases took {object_in:?}");
        println!("vocab_mask bench: read {ENTRIES} entries in {read_in:?}, serialized {} ids in {object_in:?} ({} bytes)", mask.cjk_ids.len(), object.len());
        cleanup(&path);
    }

    #[test]
    fn a_banned_list_too_big_for_one_body_is_refused_rather_than_sent() {
        // One more ideograph entry than the cap allows, which is what a CJK-heavy vocabulary really
        // looks like. The mask refuses, says why, and leaves the body exactly as the caller wrote it:
        // an oversized payload on every turn is not a feature that works, it is a slower broken one.
        const ENTRIES: usize = BIAS_ID_CAP + 1;
        let tokens: Vec<String> = (0..ENTRIES)
            .map(|index| {
                let mut encoded = [0u8; 4];
                let text = char::from_u32(0x4e00 + (index % 1000) as u32).unwrap().encode_utf8(&mut encoded);
                gpt2_piece(text)
            })
            .collect();
        let types: Vec<u32> = vec![1u32; ENTRIES];
        let path = vocab_file("capped", "gpt2", &tokens, &types);
        let mut payload = serde_json::json!({"messages": [], "cache_prompt": true});
        let outcome = apply(&mut payload, "/chat/completions", Some(&path), ReplyMode::BlockCjk, true, false);
        assert_eq!(outcome.banned, ENTRIES, "the mask counted them honestly");
        assert_eq!(outcome.added, 0, "and sent none of them");
        assert!(payload.get("logit_bias").is_none());
        assert_eq!(payload["cache_prompt"], Value::Bool(true), "a refused mask does not flush the prefix");
        assert_eq!(outcome.note, Some(NOTE_TOO_MANY));
        cleanup(&path);
    }
}
