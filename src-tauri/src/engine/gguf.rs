//! Reading a GGUF file: the byte-level reader, the KV shape its metadata yields, the architecture
//! numbers behind that shape and the rope scale a YaRN window needs. Moved out of `engine.rs`
//! verbatim.

use super::*;

/// Bytes ONE element of a KV cache costs in the format the launch asked for. The rates are the GGUF
/// block rates, not a guess: a `q4_0` block holds 32 values in 18 bytes (0.5625 per value), a `q8_0`
/// block holds 32 values in 34 bytes (1.0625), an `fp16` element is 2 bytes. A format this app does
/// not recognise is charged at the fp16 rate - the most expensive one - so a config it cannot read
/// never under-reserves the RAM the experts are about to ask for.
pub fn kv_bytes_per_element(kv: &str) -> f64 {
    match kv {
        "fp16" => 2.0,
        "int8" | "q8_0" => 34.0 / 32.0,
        "q4_0" => 18.0 / 32.0,
        // `k8v4` is not one rate: the key side is Q8_0 and the value side Q4_0. The single-element
        // figure is the mean of the two, which is what a caller that cannot tell K from V should pay.
        "k8v4" => (34.0 / 32.0 + 18.0 / 32.0) / 2.0,
        _ => 2.0,
    }
}

/// The rate of the KEY side and of the VALUE side, separately. Keys and values are quantised apart in
/// `k8v4`, so charging them as one number is what made a 512 288-token window look cheaper than it is.
pub fn kv_element_rates(kv: &str) -> (f64, f64) {
    match kv {
        "fp16" => (2.0, 2.0),
        "int8" | "q8_0" => (34.0 / 32.0, 34.0 / 32.0),
        "q4_0" => (18.0 / 32.0, 18.0 / 32.0),
        "k8v4" => (34.0 / 32.0, 18.0 / 32.0),
        _ => (2.0, 2.0),
    }
}

/// The KV shape read out of the weights file's own metadata, in ONE streaming pass. Nothing is
/// buffered: the header is walked key by key and every value the shape does not need is skipped by
/// seeking, so a metadata block that holds 248 320 token strings costs no memory and no copy. The walk
/// covers every declared key because later metadata can still change the cache shape.
/// A file that cannot be parsed yields `None`: the launch then charges no KV and says so, instead
/// of inventing a shape.
///
/// No architecture is hardcoded. `general.architecture` is read as a string wherever it sits in the
/// block - before the shape keys, after them, or never - and the numbers are resolved against the
/// architecture that was found, so a file whose keys arrive in any order still yields a real shape.
///
/// The metadata type ids are the ones this artifact family uses, confirmed against the bytes of the
/// weights on disk: `general.architecture` is followed by id 8, an 8-byte length and the architecture
/// name. They are NOT llama.cpp's ids, where 8 is f64 and 10 is string - reading this file with the
/// standard table takes the string itself as the next key's length, which is what made the previous
/// reader return `None` on the real weights.
pub fn gguf_meta(path: &Path) -> Option<KvShape> {
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    gguf_meta_walk(&mut file, file_len)
}

/// The shape of a header already held in memory, walked through the very same reader the file form
/// uses. The remote door hands it the bytes a Range fetch collected; a truncated buffer answers
/// None exactly like a truncated file.
pub fn gguf_meta_from_bytes(bytes: &[u8]) -> Option<KvShape> {
    let mut cursor = std::io::Cursor::new(bytes);
    gguf_meta_walk(&mut cursor, bytes.len() as u64)
}

/// The same walk over any readable, seekable source. WHY this exists beside the file form: the
/// repository door reads a remote GGUF header through HTTP Range chunks into a buffer, and the shape
/// walk must be ONE reader of the bytes - a second parser would drift from this one on the value
/// widths, and that is exactly where a metadata read goes wrong quietly.
pub fn gguf_meta_walk<R: std::io::Read + std::io::Seek>(mut file: &mut R, file_len: u64) -> Option<KvShape> {
    let mut magic = [0u8; 4];
    gguf_fill(&mut file, &mut magic)?;
    if magic != *b"GGUF" {
        return None;
    }
    // GGUF v1 and v2 count tensors and keys in 32-bit fields; this reader walks v3 only, the one
    // every artifact in this release carries, and says so by returning None rather than mis-reading.
    if gguf_u32(&mut file)? != 3 {
        return None;
    }
    let _tensors = gguf_u64(&mut file)?;
    let n_kv = gguf_u64(&mut file)?;
    // A metadata block of a million keys is not a weights file; it is a corrupt header. The real
    // ceiling here is a few hundred keys, so this bound only rejects junk.
    if n_kv > 1_000_000 {
        return None;
    }
    let mut numbers: HashMap<String, u64> = HashMap::new();
    let mut arch = String::new();
    // Do not stop at the first apparently complete shape: a later stride or draft key can change it.
    for _ in 0..n_kv {
        let key = gguf_string(&mut file)?;
        let kind = gguf_u32(&mut file)?;
        match kind {
            8 => {
                // Only the architecture name is ever copied. Every other string value is advanced
                // past by its own length, never read: a modern artifact (a 151 000-token vocabulary
                // among them) carries metadata that runs past a megabyte before the tensor section,
                // and a reader that copies those strings through a small cap would reject a perfectly
                // readable header - the failure this arm exists to retire.
                let len = gguf_u64(&mut file)?;
                if key == "general.architecture" {
                    if len > 256 {
                        return None;
                    }
                    let mut b = vec![0u8; len as usize];
                    gguf_fill(&mut file, &mut b)?;
                    arch = String::from_utf8(b).ok()?;
                } else {
                    gguf_advance(&mut file, len, file_len)?;
                }
            }
            4 | 5 => {
                numbers.insert(key, u64::from(gguf_u32(&mut file)?));
            }
            10 | 11 => {
                numbers.insert(key, gguf_u64(&mut file)?);
            }
            _ => {
                gguf_skip(&mut file, kind, file_len, 0)?;
            }
        }
    }
    let shape = resolve_kv_shape(&numbers, &arch);
    if shape.kv_layers() > 0 && shape.width_per_token_layer() > 0 {
        Some(shape)
    } else {
        None
    }
}

/// How the weights of the launch this release is running are held: read through the file (`mmap`),
/// kept resident in RAM (`resident`), or copied in by the loader (`ram`). It is derived from the
/// arguments the worker was handed, so a screen can never claim a mode the engine was not given.
pub fn weights_mode(args: &[String]) -> &'static str {
    if args.iter().any(|f| f == "--mmap-experts") {
        "mmap"
    } else if args.iter().any(|f| f == "--resident-experts") {
        "resident"
    } else {
        "ram"
    }
}

/// The same reading for a launch config, for callers that only hold the config.
pub fn weights_mode_of(cfg: &Value) -> &'static str {
    let args = cfg["args"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect::<Vec<String>>()).unwrap_or_default();
    weights_mode(&args)
}

/// Fill the buffer completely or fail. NOT `Read::read`, which is allowed to hand back fewer bytes
/// than asked for whenever its own buffer boundary falls inside the request - a `BufReader` does
/// exactly that, and treating a 7-of-8 read as a field value would read the header crooked from that
/// point on. A short read here therefore means the file really ended: a truncated header, which is
/// `None`.
fn gguf_fill<R: std::io::Read>(file: &mut R, buf: &mut [u8]) -> Option<()> {
    file.read_exact(buf).ok()
}

/// One little-endian field read straight from the header. A short read is a truncated header: `None`.
/// `pub(crate)` because `vocab_mask` walks the same header for the vocabulary and must not grow a
/// second, subtly different reader of the same bytes. Generic over the source, because the vocabulary
/// walk reads a quarter of a million length-prefixed strings and does it through a `BufReader`: the
/// same walk against a bare `File` costs one syscall per field and a second of first-request latency.
pub(crate) fn gguf_u32<R: std::io::Read>(file: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    gguf_fill(file, &mut b)?;
    Some(u32::from_le_bytes(b))
}

pub(crate) fn gguf_u64<R: std::io::Read>(file: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    gguf_fill(file, &mut b)?;
    Some(u64::from_le_bytes(b))
}

/// A metadata key or string value: length(8) + bytes. Copied, because the shape keys are compared by
/// suffix and the architecture name is kept. A key longer than a kilobyte is not a metadata key.
fn gguf_string<R: std::io::Read>(file: &mut R) -> Option<String> {
    gguf_string_capped(file, 1024)
}

/// The same reader with the length cap named by the caller. The default one kilobyte fits every key,
/// every architecture name and every mode word this walk keeps, but NOT the chat template: a real
/// template runs to tens of kilobytes, and rejecting the whole header on that one value is how a
/// perfectly readable GGUF turned into "the host could not price this plan".
fn gguf_string_capped<R: std::io::Read>(file: &mut R, cap: u64) -> Option<String> {
    let len = gguf_u64(file)?;
    if len > cap {
        return None;
    }
    let mut b = vec![0u8; len as usize];
    gguf_fill(file, &mut b)?;
    String::from_utf8(b).ok()
}

/// Move the read head forward without touching the bytes. The bound is absolute: the position after
/// the move must still sit inside the file, so a header that claims a string of 4 GB is rejected
/// instead of seeking past the end and reading junk as the next key.
fn gguf_advance<R: std::io::Seek>(file: &mut R, bytes: u64, file_len: u64) -> Option<()> {
    if bytes == 0 {
        return Some(());
    }
    let pos = file.stream_position().ok()?;
    let next = pos.checked_add(bytes)?;
    if next > file_len {
        return None;
    }
    file.seek(std::io::SeekFrom::Start(next)).ok()?;
    Some(())
}

/// The byte width of one scalar metadata element, in this artifact family's ids:
/// 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64.
fn gguf_scalar_width(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1), // u8, i8, bool
        2 | 3 => Some(2), // u16, i16
        4 | 5 | 6 => Some(4), // u32, i32, f32
        10 | 11 | 12 => Some(8), // u64, i64, f64
        _ => None,
    }
}

/// Skip one GGUF metadata value of the given type without reading it. Strings are advanced, not
/// copied - a vocabulary array holds hundreds of thousands of them. An unknown type, a count that
/// cannot be bounded, or nesting deeper than eight levels is a malformed block: the caller gets
/// `None` rather than a half-read shape.
pub(crate) fn gguf_skip<R: std::io::Read + std::io::Seek>(
    file: &mut R,
    kind: u32,
    file_len: u64,
    depth: u32,
) -> Option<()> {
    if let Some(width) = gguf_scalar_width(kind) {
        return gguf_advance(file, width, file_len);
    }
    match kind {
        8 => {
            let len = gguf_u64(file)?;
            gguf_advance(file, len, file_len)
        }
        9 => gguf_skip_array(file, file_len, depth),
        _ => None,
    }
}

/// Skip an array without materialising it. A scalar array is one seek: `count * width`, bounded by
/// `checked_mul` so a header that claims 2^64 elements cannot overflow into a small number. A string
/// array is walked entry by entry - length, then past the bytes - because its lengths differ; nothing
/// is allocated. A nested array (element type 9) recurses with its own element type and count, and
/// nesting deeper than eight levels is a malformed block, not a real metadata value.
fn gguf_skip_array<R: std::io::Read + std::io::Seek>(
    file: &mut R,
    file_len: u64,
    depth: u32,
) -> Option<()> {
    if depth > 8 {
        return None;
    }
    let element = gguf_u32(file)?;
    let count = gguf_u64(file)?;
    match element {
        8 => {
            for _ in 0..count {
                let len = gguf_u64(file)?;
                gguf_advance(file, len, file_len)?;
            }
            Some(())
        }
        9 => {
            for _ in 0..count {
                gguf_skip_array(file, file_len, depth + 1)?;
            }
            Some(())
        }
        _ => {
            let width = gguf_scalar_width(element)?;
            let bytes = count.checked_mul(width)?;
            gguf_advance(file, bytes, file_len)
        }
    }
}

/// The metadata numbers a KV cache is sized from. Nothing here names an architecture: every field is
/// resolved against the architecture the file itself declared. `interval` is the hybrid stride - the
/// number of layers between two full-attention layers, so 4 means only a quarter of the layers hold a
/// cache - and 0 means the file declared none, which is treated as 1. `trained_ctx` is the window the
/// weights were trained on; a launch above it needs rope scaling, and that is a decision the launch
/// makes from this number rather than from a hardcoded model.
#[derive(Default, Clone)]
pub struct KvShape {
    pub arch: String,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub key_len: u64,
    pub value_len: u64,
    pub embed: u64,
    pub interval: u64,
    pub trained_ctx: u64,
    pub kv_lora_rank: u64,
    pub qk_rope_head_dim: u64,
    pub draft_layers: u64,
}

impl KvShape {
    /// Multi-head latent attention: the cache stores ONE latent vector per token per layer - the
    /// compressed rank plus the rotary tail - instead of a key and a value per head. Charging K and V
    /// separately here would double the reservation.
    pub fn mla(&self) -> bool {
        self.kv_lora_rank > 0
    }

    /// The width of one head. This architecture declares it as `attention.key_length`; a file that
    /// declares only `head_dim` or the embedding width still yields a usable number.
    pub fn head_width(&self) -> u64 {
        if self.key_len > 0 {
            self.key_len
        } else if self.head_dim > 0 {
            self.head_dim
        } else if self.embed > 0 && self.heads > 0 {
            self.embed / self.heads
        } else {
            0
        }
    }

    /// The layers that actually hold a cache. A hybrid model keeps one only on its full-attention
    /// layers, so the stride divides the block count; a draft (MTP) layer the file declares adds one
    /// cache layer more, and a file that declares none adds nothing.
    pub fn kv_layers(&self) -> u64 {
        let stride = if self.interval > 1 { self.interval } else { 1 };
        if self.layers == 0 {
            return 0;
        }
        (self.layers / stride).max(1).saturating_add(self.draft_layers)
    }

    /// The elements one token costs on one cache layer. MLA counts the latent once; an ordinary
    /// layout counts the key side and the value side of every KV head. A file that declares a head
    /// width but no head count is charged ONE head - the honest floor, not a guessed number: a
    /// shape that cannot be sized must not report a cache at all, and one head is what the file
    /// actually says.
    pub fn width_per_token_layer(&self) -> u64 {
        if self.mla() {
            self.kv_lora_rank.saturating_add(self.qk_rope_head_dim)
        } else if self.head_width() > 0 {
            let width = self.head_width();
            let pair = width.saturating_add(self.value_len.max(width));
            self.kv_heads.max(1).saturating_mul(pair)
        } else {
            0
        }
    }

    /// The bytes one token costs on one cache layer, with the key and value sides charged at their
    /// own quantisation rate - which is what `k8v4` is: Q8_0 keys, Q4_0 values.
    pub fn bytes_per_token_layer(&self, kv: &str) -> f64 {
        if self.mla() {
            return self.kv_lora_rank.saturating_add(self.qk_rope_head_dim) as f64 * kv_bytes_per_element(kv);
        }
        let width = self.head_width();
        if width == 0 {
            return 0.0;
        }
        let (key_rate, value_rate) = kv_element_rates(kv);
        self.kv_heads.max(1) as f64 * (width as f64 * key_rate + self.value_len.max(width) as f64 * value_rate)
    }

    /// The bytes one token costs across the whole cache.
    pub fn bytes_per_token(&self, kv: &str) -> f64 {
        self.kv_layers() as f64 * self.bytes_per_token_layer(kv)
    }

    /// The rope scale a launch needs when it asks for more context than the weights were trained on.
    /// `None` when the file declared no trained window or the ask stays inside it - scaling a context
    /// that does not need it is what makes a model answer nonsense.
    pub fn rope_scale(&self, context: u64) -> Option<f64> {
        if self.trained_ctx == 0 || context <= self.trained_ctx {
            return None;
        }
        Some(context as f64 / self.trained_ctx as f64)
    }
}

/// A rope scale written the way the engine parses it: `1.5`, `2.0`, never `1.5000000` and never a
/// bare `2` where the value really is 2.0. Stage 2C-3: the rope flags rode the worker's budget
/// argv; the direct raise's budget layer is the tests' now, so this reader stays for them only.
#[cfg(test)]
pub fn rope_scale_arg(scale: f64) -> String {
    let s = format!("{scale:.3}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.contains('.') {
        trimmed.to_string()
    } else {
        format!("{trimmed}.0")
    }
}

/// One metadata number of the architecture the file declared: `<arch><suffix>`, exactly. Keys in a
/// sub-namespace of the architecture are not part of the main shape, so a draft layer's
/// `block_count` never overwrites the model's own layer count.
fn arch_number(numbers: &HashMap<String, u64>, arch: &str, suffix: &str) -> u64 {
    if arch.is_empty() {
        return 0;
    }
    numbers.get(&format!("{arch}{suffix}")).copied().unwrap_or(0)
}

/// The same number inside a draft namespace: `<arch>.mtp<suffix>`, `<arch>.next_predict<suffix>` or
/// `<arch>.draft<suffix>`. These are the names the draft head's metadata carries in this family.
fn draft_number(numbers: &HashMap<String, u64>, arch: &str, suffix: &str) -> u64 {
    for head in [".mtp", ".next_predict", ".draft"] {
        if let Some(v) = numbers.get(&format!("{arch}{head}{suffix}")).copied() {
            return v;
        }
    }
    0
}

/// The shape resolved from the numbers the walk collected. The architecture decides which keys count,
/// so it does not matter whether `general.architecture` arrived before or after the shape keys.
pub fn resolve_kv_shape(numbers: &HashMap<String, u64>, arch: &str) -> KvShape {
    let mut shape = KvShape::default();
    shape.arch = arch.to_string();
    // The layer count is `block_count`, not `attention.layer_count`: no GGUF in this release declares
    // the latter, which is why the previous reader found nothing.
    shape.layers = arch_number(numbers, arch, ".block_count");
    shape.draft_layers = draft_number(numbers, arch, ".block_count");
    shape.heads = arch_number(numbers, arch, ".attention.head_count");
    // The cache rides the KV heads, never the query heads: a grouped-query file declares
    // `head_count_kv` well below `head_count` (Qwen4-35B-A3B: 2 KV against 16 query), and taking
    // the larger of the two charged the cache eight times its real width. A file that declares no
    // KV count is plain multi-head attention, where the two counts are equal, so `head_count` is
    // the honest fallback - and only then.
    let kv_head_count = arch_number(numbers, arch, ".attention.head_count_kv");
    shape.kv_heads = if kv_head_count > 0 { kv_head_count } else { shape.heads };
    shape.head_dim = arch_number(numbers, arch, ".attention.head_dim");
    shape.key_len = arch_number(numbers, arch, ".attention.key_length");
    shape.value_len = arch_number(numbers, arch, ".attention.value_length").max(shape.key_len);
    shape.embed = arch_number(numbers, arch, ".embedding_length");
    // The stride key exists in two spellings across this family: `<arch>.attention.full_attention_interval`
    // and the bare `<arch>.full_attention_interval` (the real Qwen4-35B-A3B/qwen4exp header carries
    // the bare one). Reading only the prefixed spelling silently priced every hybrid at full depth.
    shape.interval = arch_number(numbers, arch, ".attention.full_attention_interval");
    if shape.interval == 0 {
        shape.interval = arch_number(numbers, arch, ".full_attention_interval");
    }
    shape.trained_ctx = arch_number(numbers, arch, ".context_length");
    shape.kv_lora_rank = arch_number(numbers, arch, ".attention.kv_lora_rank");
    shape.qk_rope_head_dim = arch_number(numbers, arch, ".attention.qk_rope_head_dim");
    shape
}

/* ============================================================================
   Package 3: the whole shard set, and the tensor names inside every one of it.

   A split artifact (`model-00001-of-00004.gguf` .. `model-00004-of-00004.gguf`) is ONE model spread
   over N files, and llama.cpp scatters the tensor table across the parts: the big embedding tables -
   `per_layer_token_embd.weight` above all - routinely land in a later shard, so a reader that opens
   only part 1 sees a model that has no PLE and prices it as one. That mispricing is what sent an
   oversized hybrid to the card instead of to RAM. The scan below walks the metadata AND the tensor
   name table of EVERY part, sums the bytes of every part, and never reads one weight byte - the same
   discipline the single-file readers keep.
   ============================================================================ */

/// The largest tensor count one part may claim before the walk calls it a corrupt header. Real files
/// sit in the low tens of thousands; a f64 read as a count lands far above this.
const MAX_TENSOR_INFOS: u64 = 10_000_000;

/// The split-shard name grammar: `prefix` + zero-padded index + `-of-` + zero-padded total + `.gguf`.
/// Returns (prefix, index width, declared total) or None for a plain single-file name.
fn split_shard_name(name: &str) -> Option<(String, usize, u32)> {
    let lower = name.to_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let stem = &name[..name.len() - 5];
    let of_at = stem.rfind("-of-")?;
    let total: u32 = stem[of_at + 4..].parse().ok()?;
    if total < 1 || total > 99_999 {
        return None;
    }
    let index_span = &stem[..of_at];
    let digits: String = index_span.chars().rev().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let width = digits.len();
    let prefix = index_span[..index_span.len() - width].to_string();
    Some((prefix, width, total))
}

/// The whole shard set a weights file belongs to. A name shaped `*-NNNNN-of-MMMMM.gguf` expands to
/// every declared part that exists on disk, zero-padded to the width the file itself chose; any other
/// name is its own set of one. The parts are returned in file order, which is the order llama.cpp
/// reads them.
pub fn shard_group(path: &Path) -> Vec<PathBuf> {
    let name = match path.file_name().map(|n| n.to_string_lossy().to_string()) {
        Some(n) => n,
        None => return vec![path.to_path_buf()],
    };
    let (prefix, width, total) = match split_shard_name(name.as_str()) {
        Some(parsed) => parsed,
        None => return vec![path.to_path_buf()],
    };
    let mut out: Vec<PathBuf> = Vec::new();
    for part in 1..=total {
        let candidate = path.with_file_name(format!("{}{:0width$}-of-{:05}.gguf", prefix, part, total, width = width));
        if candidate.is_file() {
            out.push(candidate);
        }
    }
    if out.is_empty() {
        return vec![path.to_path_buf()];
    }
    out
}

/// What the whole shard set says about itself: the bytes to price, and the tensor families the
/// offload decision turns on. `has_ple` is a `per_layer_token_embd` tensor anywhere in any part -
/// the table that made naive VRAM fits page for hours; `has_experts` is a routed-expert tensor
/// (`blk.N.ffn_gate_exps.weight` and its siblings), the family that `-ot \.ffn_.*_exps\.=CPU`
/// moves to RAM in one line. `full_attention_interval` above 1 marks the hybrid (DeltaNet/next)
/// layouts whose checkpoints flag exists to bound.
#[derive(Debug, Clone, Default)]
pub struct ModelScan {
    pub shards_found: usize,
    pub shards_declared: u32,
    pub total_bytes: u64,
    pub tensors: u64,
    pub has_ple: bool,
    // Whether the metadata declares per-layer embeddings (any `*.ple.*` key). A model that declares
    // PLE but carries no `per_layer_token_embd` tensor is an incomplete or mis-merged export: the
    // engine's loader refuses it at load time, so `ple_inconsistency` names the mismatch before the
    // raise instead of letting the child die mid-load.
    pub declares_ple: bool,
    pub has_experts: bool,
    pub arch: String,
    pub full_attention_interval: u64,
    // The dominant tensor type (by count, embedding tensors excluded) and whether the model carries
    // MTP (draft) tensors. Both feed the engine-channel router, which sends PrismML custom models to
    // the prism-ml channel and everything else to the upstream channels.
    pub quant_type: u32,
    pub has_mtp: bool,
    // The number of next-token prediction (MTP) heads the weights declare through the
    // `*.nextn_predict_layers` metadata key. A model with at least one such head can run
    // `--spec-type draft-mtp` from its own weights; the planner reads this beside `has_mtp`,
    // because the metadata key is the authoritative declaration and tensor names are the fallback.
    pub nextn_predict_layers: u64,
    // The parameter count the weights declare through the `*.parameter_count` metadata key (the
    // `general.parameter_count` spelling and the per-architecture ones alike). Frame 0 reads it
    // through the size class: a tiny dense model (the 0.5B-3B family) cannot carry the agent
    // payload, and the declared count is the one fact that tells the scan so without a name guess.
    // Zero when the pack declares no count; the file name is the fallback there.
    pub parameter_count: u64,
    // The tokenizer chat template, read whole so the thinking-mode parser can inspect it. It is the
    // one large metadata value this scan keeps; everything else is still skipped by seek.
    pub chat_template: String,
    // Loop metadata: the number of looped layers and the span they occupy. A model that declares any
    // of these (or carries a known recurrent architecture) is a loop model for the planner.
    pub num_loops: u64,
    pub loop_count: u64,
    pub loop_start: u64,
    pub loop_end: u64,
    pub recurrent_kv_cache_mode: String,
    // The highest block index seen in the tensor names, plus one: the total number of blocks in the
    // stack. It is the denominator the loop planner needs to price the outer (non-looped) layers, and
    // it is zero for a model whose tensors do not use the `blk.N` naming convention.
    pub total_layers: u64,
    /// On-disk bytes in PLE tensors. The planner's PLE CPU override can use this to price the
    /// remaining VRAM slice without guessing a model-family percentage.
    pub ple_bytes: u64,
    /// On-disk bytes in routed-expert tensors, for the same CPU-override accounting.
    pub expert_bytes: u64,
}

/// Whether one tensor name is a routed-expert tensor. llama.cpp spells the family
/// `blk.N.ffn_{gate,up,down}_exps.weight`; matching on the two fixed fragments rather than a regex
/// keeps the walk allocation-free and cannot catch the shared expert (`ffn_{gate,up,down}.weight`),
/// which stays on the card with the attention weights.
fn is_expert_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains(".ffn_") && lower.contains("_exps.")
}

/// Whether one tensor name is the per-layer token embedding table (the PLE). The name is the Qwen3-Next
/// family's own; the match is on the whole stem so no ordinary embedding or projection reads as one.
fn is_ple_tensor(name: &str) -> bool {
    name.to_ascii_lowercase().contains("per_layer_token_embd")
}

/// The PLE declaration versus the PLE tensor. A model whose metadata declares per-layer embeddings
/// (any `*.ple.*` key) but whose tensor table carries no `per_layer_token_embd` tensor is an
/// incomplete or mis-merged export: the engine's loader refuses it at load time with a bare
/// "tensor not found", after the raise has already been charged and the child spawned. This names
/// the mismatch before the raise. `None` when the two agree - both present (a healthy PLE pack) or
/// both absent (a model with no PLE at all) - which is every file that loads.
pub fn ple_inconsistency(scan: &ModelScan) -> Option<String> {
    if scan.declares_ple && !scan.has_ple {
        Some(format!(
            "the weights declare per-layer embeddings in their metadata but carry no per_layer_token_embd tensor: this {} pack is an incomplete or mis-merged export, and the engine would refuse it at load; re-export or re-merge it so the PLE table is present",
            scan.arch
        ))
    } else {
        None
    }
}

/// The block index a tensor name carries, from its `blk.N` prefix. A name without the prefix (an
/// embedding, a head, a PLE table) returns None, so only the per-block tensors count toward the total.
const MAX_GGUF_BLOCK_INDEX: u64 = 65_535;

fn block_index(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("blk.")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let idx = digits.parse::<u64>().ok()?;
    if idx > MAX_GGUF_BLOCK_INDEX {
        return None;
    }
    Some(idx)
}

#[cfg(test)]
mod gguf_checked_math_tests {
    use super::*;

    #[test]
    fn block_index_rejects_overflow_and_absurd_indices() {
        assert_eq!(block_index("blk.31.attn_q.weight"), Some(31));
        assert_eq!(block_index("blk.65535.attn_q.weight"), Some(65_535));
        assert_eq!(block_index("blk.65536.attn_q.weight"), None);
        assert_eq!(block_index("blk.18446744073709551615.attn_q.weight"), None);
    }

    #[test]
    fn kv_shape_u64_max_does_not_overflow() {
        let mut mla = KvShape::default();
        mla.layers = u64::MAX;
        mla.draft_layers = u64::MAX;
        mla.kv_lora_rank = u64::MAX;
        mla.qk_rope_head_dim = u64::MAX;
        assert_eq!(mla.kv_layers(), u64::MAX);
        assert_eq!(mla.width_per_token_layer(), u64::MAX);
        assert!(mla.bytes_per_token_layer("f16").is_finite());

        let mut std_shape = KvShape::default();
        std_shape.layers = 64;
        std_shape.kv_heads = u64::MAX;
        std_shape.value_len = u64::MAX;
        std_shape.embed = u64::MAX;
        std_shape.heads = 1;
        assert_eq!(std_shape.width_per_token_layer(), u64::MAX);
    }
}

/// Walk every part of a weights file: its metadata (architecture, hybrid stride) and its tensor NAME
/// table, summing the file sizes of the set. No tensor byte is read - the walk stops at each name
/// entry's offset field, which is metadata, not data. A part that fails to parse ends the scan with
/// `None`, because pricing half a model and calling it whole is exactly the mistake this scan exists
/// to fix.
pub fn scan_model(path: &Path) -> Option<ModelScan> {
    scan_model_parts(path, &shard_group(path))
}

fn scan_model_parts(path: &Path, parts: &[PathBuf]) -> Option<ModelScan> {
    let mut scan = ModelScan::default();
    scan.shards_declared = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .and_then(|n| split_shard_name(n.as_str()).map(|(_, _, total)| total))
        .unwrap_or(1);
    // The tensor types by count, embeddings excluded: the token embedding and the per-layer token
    // embedding table are held in full precision and would drown out the quantisation the weights
    // actually use. The dominant entry is the model's quant, which the channel router reads.
    let mut quant_counts: HashMap<u32, u64> = HashMap::new();
    for part in parts {
        let mut file = std::fs::File::open(part).ok()?;
        let file_len = file.metadata().ok()?.len();
        scan.total_bytes = scan.total_bytes.checked_add(file_len)?;
        let mut magic = [0u8; 4];
        gguf_fill(&mut file, &mut magic)?;
        if magic != *b"GGUF" {
            return None;
        }
        if gguf_u32(&mut file)? != 3 {
            return None;
        }
        let tensor_count = gguf_u64(&mut file)?;
        let kv_count = gguf_u64(&mut file)?;
        if tensor_count > MAX_TENSOR_INFOS || kv_count > 1_000_000 {
            return None;
        }
        // The metadata block: only the two keys the offload decision reads; every other value is
        // skipped whole so the walk never loses its place.
        for _ in 0..kv_count {
            let key = gguf_string(&mut file)?;
            let kind = gguf_u32(&mut file)?;
            if key.contains(".ple.") {
                scan.declares_ple = true;
            }
            if kind == 8 && key == "general.architecture" {
                scan.arch = gguf_string(&mut file)?;
                continue;
            }
            if (kind == 4 || kind == 5) && key.ends_with(".full_attention_interval") {
                let mut b = [0u8; 4];
                gguf_fill(&mut file, &mut b)?;
                scan.full_attention_interval = u32::from_le_bytes(b) as u64;
                continue;
            }
            if kind == 10 && key.ends_with(".full_attention_interval") {
                scan.full_attention_interval = gguf_u64(&mut file)?;
                continue;
            }
            // The MTP declaration: `*.nextn_predict_layers` names how many next-token prediction
            // heads the weights carry. It is the authoritative signal for `--spec-type draft-mtp`;
            // the tensor-name scan below is the fallback for packs that name no metadata key.
            if (kind == 4 || kind == 5 || kind == 10 || kind == 11) && key.ends_with(".nextn_predict_layers") {
                let value = if kind == 4 || kind == 5 {
                    u64::from(gguf_u32(&mut file)?)
                } else {
                    gguf_u64(&mut file)?
                };
                scan.nextn_predict_layers = scan.nextn_predict_layers.max(value);
                continue;
            }
            // The declared parameter count: the size-class signal Frame 0 reads. Every architecture
            // spells it `<arch>.parameter_count` or `general.parameter_count`, so the suffix match
            // catches both; the max keeps the largest declaration when a split pack repeats it.
            if (kind == 4 || kind == 5 || kind == 10 || kind == 11) && key.ends_with(".parameter_count") {
                let value = if kind == 4 || kind == 5 {
                    u64::from(gguf_u32(&mut file)?)
                } else {
                    gguf_u64(&mut file)?
                };
                scan.parameter_count = scan.parameter_count.max(value);
                continue;
            }
            // The tokenizer chat template: the one large string the thinking-mode parser reads. It is
            // kept whole (not skipped) because the levels it names decide the reasoning ladder a model
            // can be set to. The cap is a megabyte, not the default kilobyte: real templates run to
            // tens of kilobytes, and one that outgrew the old cap made the whole header unreadable.
            if kind == 8 && key == "tokenizer.chat_template" {
                scan.chat_template = gguf_string_capped(&mut file, 1_048_576)?;
                continue;
            }
            // The loop metadata: a recurrent model declares how many looped layers it has and the span
            // they occupy. These are the numbers the memory planner prices the KV for.
            if kind == 4 || kind == 5 || kind == 10 || kind == 11 {
                let value = if kind == 4 || kind == 5 {
                    u64::from(gguf_u32(&mut file)?)
                } else {
                    gguf_u64(&mut file)?
                };
                match key.as_str() {
                    "num_loops" => scan.num_loops = value,
                    "loop_count" => scan.loop_count = value,
                    "loop_start" => scan.loop_start = value,
                    "loop_end" => scan.loop_end = value,
                    _ => {}
                }
                continue;
            }
            if kind == 8 && key.ends_with("recurrent_kv_cache_mode") {
                scan.recurrent_kv_cache_mode = gguf_string(&mut file)?;
                continue;
            }
            gguf_skip(&mut file, kind, file_len, 0)?;
        }
        // The tensor name table: name, dims, type, offset. The names decide the flags; the bytes
        // after the last offset (the data section) are never entered.
        for _ in 0..tensor_count {
            let name = gguf_string(&mut file)?;
            let n_dims = gguf_u32(&mut file)?;
            if n_dims > 16 {
                return None;
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(gguf_u64(&mut file)?);
            }
            let kind = gguf_u32(&mut file)?;
            let _offset = gguf_u64(&mut file)?;
            let tensor_bytes = tensor_byte_size(kind, &dims).unwrap_or(0);
            scan.tensors = scan.tensors.saturating_add(1);
            if let Some(idx) = block_index(name.as_str()) {
                if let Some(next) = idx.checked_add(1) {
                    scan.total_layers = scan.total_layers.max(next);
                }
            }
            if is_ple_tensor(name.as_str()) {
                scan.has_ple = true;
                scan.ple_bytes = scan.ple_bytes.saturating_add(tensor_bytes);
            }
            if is_expert_tensor(name.as_str()) {
                scan.has_experts = true;
                scan.expert_bytes = scan.expert_bytes.saturating_add(tensor_bytes);
            }
            // MTP (draft) models carry their speculative head in tensors that name it, so the router
            // can send them to the prism-ml channel by the same evidence it uses for the custom quants.
            let lower = name.to_ascii_lowercase();
            if lower.contains("mtp") || lower.contains("draft") {
                scan.has_mtp = true;
            }
            if !name.as_str().contains("embd") {
                *quant_counts.entry(kind).or_insert(0) += 1;
            }
        }
    }
    scan.shards_found = parts.len();
    // The dominant quant type: the most common non-embedding tensor type, or 0 when the model has no
    // non-embedding tensors at all (an empty scan). The router maps it to a name for display.
    if let Some((&t, _)) = quant_counts.iter().max_by_key(|(_, c)| *c) {
        scan.quant_type = t;
    }
    Some(scan)
}

// Confined readers bound the work before they inspect a crafted shard name. The general scanner
// above deliberately keeps its existing 99,999-part grammar for planners and direct commit callers.
const MAX_CONFINED_SHARDS: u32 = 1_024;

enum ConfinedShardName {
    Single,
    Group { prefix: String, width: usize, total: u32 },
}

/// Parse the confined grammar strictly. Unlike the general planner grammar, a shard-shaped name
/// with an invalid index or total is rejected instead of becoming a single-file model.
fn confined_shard_name(name: &str) -> Option<ConfinedShardName> {
    let lower = name.to_lowercase();
    if !lower.ends_with(".gguf") {
        return Some(ConfinedShardName::Single);
    }
    let stem = &name[..name.len() - 5];
    let Some(of_at) = stem.rfind("-of-") else {
        return Some(ConfinedShardName::Single);
    };
    let index_span = &stem[..of_at];
    let digits: String = index_span.chars().rev().take_while(|ch| ch.is_ascii_digit()).collect();
    if digits.is_empty() {
        // A plain name such as model-of-2024.gguf is not a shard group.
        return Some(ConfinedShardName::Single);
    }
    let total_text = &stem[of_at + 4..];
    if total_text.is_empty() || !total_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Some(ConfinedShardName::Single);
    }
    let total: u32 = match total_text.parse() {
        Ok(total) => total,
        Err(_) => return None,
    };
    if total == 0 || total > 99_999 {
        return None;
    }
    let index: u32 = digits.chars().rev().collect::<String>().parse().ok()?;
    if index == 0 || index > total {
        return None;
    }
    let width = digits.len();
    let prefix = index_span[..index_span.len() - width].to_string();
    Some(ConfinedShardName::Group { prefix, width, total })
}

/// Enumerate and validate a whole shard group without opening any part. The validator receives each
/// existing candidate only after `symlink_metadata` has succeeded; missing parts are skipped, while
/// any other inspection error or a failed validation rejects the entire group.
pub fn shard_group_with_validator<F>(path: &Path, mut validate: F) -> Option<Vec<PathBuf>>
where
    F: FnMut(&Path) -> Option<PathBuf>,
{
    let name = path.file_name().map(|n| n.to_string_lossy().to_string());
    let candidates: Vec<PathBuf> = match name.as_deref().and_then(confined_shard_name) {
        Some(ConfinedShardName::Group { prefix, width, total }) => {
            if total > MAX_CONFINED_SHARDS {
                return None;
            }
            (1..=total)
                .map(|part| path.with_file_name(format!("{}{:0width$}-of-{:05}.gguf", prefix, part, total, width = width)))
                .collect()
        }
        Some(ConfinedShardName::Single) => vec![path.to_path_buf()],
        None => return None,
    };
    let mut out = Vec::new();
    for candidate in candidates {
        match std::fs::symlink_metadata(&candidate) {
            Ok(_) => out.push(validate(&candidate)?),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return None,
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Scan only a group whose every existing part passed the caller's confinement validator.
pub fn scan_model_with_validator<F>(path: &Path, validate: F) -> Option<ModelScan>
where
    F: FnMut(&Path) -> Option<PathBuf>,
{
    let parts = shard_group_with_validator(path, validate)?;
    scan_model_parts(path, &parts)
}

/// The name a tensor type carries, for the standard llama.cpp quantisations. A type this release does
/// not recognise maps to the empty string, which the router treats as "standard" and never as a PrismML
/// custom quant - an unknown type must not be mistaken for a reason to route to prism-ml.
pub fn quant_name_for_type(t: u32) -> &'static str {
    match t {
        1 => "Q1_0",
        2 => "Q2_0",
        3 => "Q2_1",
        4 => "Q4_0",
        5 => "Q4_1",
        6 => "Q4_2",
        7 => "Q4_3",
        8 => "Q4_4",
        9 => "Q4_5",
        10 => "Q4_6",
        11 => "Q4_8",
        12 => "Q5_0",
        13 => "Q5_1",
        14 => "Q5_2",
        15 => "Q5_3",
        16 => "Q5_4",
        17 => "Q5_5",
        18 => "Q5_6",
        19 => "Q5_8",
        20 => "Q6_0",
        21 => "Q6_1",
        22 => "Q8_0",
        23 => "Q8_1",
        24 => "F16",
        25 => "F32",
        26 => "BF16",
        _ => "",
    }
}

/// The block layout of the standard ggml tensor types: `(type id, elements per block, bytes per block)`.
/// This is the ONE table this release keeps for "how many bytes does one tensor of this type hold" -
/// the EOF gate in `hf_repo.rs` and any future size arithmetic read through the two functions below,
/// so no second, subtly different table can drift beside it. The numbers mirror the upstream ggml
/// block structs and their own static_asserts (ggml-common.h) and the `type_traits` table of ggml.c,
/// with the `enum ggml_type` numbering of the current spec. Types that are retired (the removed
/// Q4_2 / Q4_3 and the removed `_4_4` / `_4_8` repacks), or types this release has not met, answer
/// `None`: a size that cannot be trusted is never guessed, and the callers stand their strict checks
/// down rather than refuse a valid file over a type they do not know.
const GGML_BLOCK_LAYOUT: &[(u32, u64, u64)] = &[
    (0, 1, 4),      // F32
    (1, 1, 2),      // F16
    (2, 32, 18),    // Q4_0
    (3, 32, 20),    // Q4_1
    (6, 32, 22),    // Q5_0
    (7, 32, 24),    // Q5_1
    (8, 32, 34),    // Q8_0
    (9, 32, 36),    // Q8_1
    (10, 256, 84),  // Q2_K
    (11, 256, 110), // Q3_K
    (12, 256, 144), // Q4_K
    (13, 256, 176), // Q5_K
    (14, 256, 210), // Q6_K
    (15, 256, 292), // Q8_K
    (16, 256, 66),  // IQ2_XXS
    (17, 256, 74),  // IQ2_XS
    (18, 256, 98),  // IQ3_XXS
    (19, 256, 50),  // IQ1_S
    (20, 32, 18),   // IQ4_NL
    (21, 256, 110), // IQ3_S
    (22, 256, 82),  // IQ2_S
    (23, 256, 136), // IQ4_XS
    (24, 1, 1),     // I8
    (25, 1, 2),     // I16
    (26, 1, 4),     // I32
    (27, 1, 8),     // I64
    (28, 1, 8),     // F64
    (29, 256, 56),  // IQ1_M
    (30, 1, 2),     // BF16
    (34, 256, 54),  // TQ1_0
    (35, 256, 66),  // TQ2_0
    (39, 32, 17),   // MXFP4
    (40, 64, 36),   // NVFP4
    (41, 128, 18),  // Q1_0
    (42, 64, 18),   // Q2_0
    (43, 1, 1),     // F8_E4M3
];

fn ggml_block_layout(ggml_type: u32) -> Option<(u64, u64)> {
    GGML_BLOCK_LAYOUT
        .iter()
        .find(|(t, _, _)| *t == ggml_type)
        .map(|(_, elements, bytes)| (*elements, *bytes))
}

/// The number of elements one block of this ggml type holds, or None for a type this release does not
/// know. Block types hold 32, 64, 128 or 256 elements per block; scalar types hold one.
pub fn block_elements(ggml_type: u32) -> Option<u64> {
    ggml_block_layout(ggml_type).map(|(elements, _)| elements)
}

/// The number of bytes one block of this ggml type occupies on disk, or None for a type this release
/// does not know. These are the `sizeof` values of the matching upstream block structs.
pub fn block_bytes(ggml_type: u32) -> Option<u64> {
    ggml_block_layout(ggml_type).map(|(_, bytes)| bytes)
}

/// The on-disk byte size of one tensor: its element count (the product of its dimensions, a scalar
/// tensor counting one) rounded UP to whole blocks, times the block width. None when the type is
/// unknown to this release - the caller then stands its strict size checks down instead of guessing.
/// Every step is checked: a header that claims dimensions past u64 is refused, never wrapped.
pub fn tensor_byte_size(ggml_type: u32, dims: &[u64]) -> Option<u64> {
    let elements_per_block = block_elements(ggml_type)?;
    let bytes_per_block = block_bytes(ggml_type)?;
    let mut elements: u64 = 1;
    for dim in dims {
        elements = elements.checked_mul(*dim)?;
    }
    if elements == 0 {
        return Some(0);
    }
    let blocks = elements.checked_add(elements_per_block - 1)?.checked_div(elements_per_block)?;
    blocks.checked_mul(bytes_per_block)
}

/// The architectures that are recurrent/loop models by name, even when they do not declare loop
/// metadata in the header (some builds ship the span only as an architecture convention).
const LOOP_ARCHITECTURES: [&str; 5] = ["dory", "inkling", "ouro", "orbitlm", "huginn"];

/// Whether a model is recurrent/looped, from its architecture name and its loop metadata. A model is
/// a loop model when it declares any loop number, carries a recurrent KV cache mode, or names one of
/// the known loop architectures.
pub fn is_loop_model(
    arch: &str,
    num_loops: u64,
    loop_count: u64,
    loop_start: u64,
    loop_end: u64,
    kv_mode: &str,
) -> bool {
    if num_loops > 0 || loop_count > 0 || loop_start > 0 || loop_end > 0 {
        return true;
    }
    if !kv_mode.is_empty() {
        return true;
    }
    let lower = arch.to_lowercase();
    LOOP_ARCHITECTURES.iter().any(|a| lower == *a || lower.contains(a))
}

/// The model family, from the architecture name, the tensor families present, and whether the model is
/// a loop model. The priority is deliberate: a recurrent model is reported as one even if it also has
/// experts (the planner prices its KV differently); a PLE model is reported as hybrid before the MoE
/// check (the PLE table is what makes the fit hard); then MoE, then vision, then the ternary/hadamard
/// marker, and finally dense.
pub fn detect_family(arch: &str, has_experts: bool, has_ple: bool, loop_model: bool) -> String {
    let lower = arch.to_lowercase();
    if loop_model {
        return "RecurrentLoop".to_string();
    }
    if has_ple {
        return "HybridPLE".to_string();
    }
    if has_experts {
        return "MoE".to_string();
    }
    if lower.contains("vision") || lower.contains("image") || lower.contains("vl") || lower.contains("mm") {
        return "Vision".to_string();
    }
    if lower.contains("ternary") || lower.contains("hadamard") {
        return "TernaryHadamard".to_string();
    }
    "Dense".to_string()
}

/// The thinking kind and supported levels, parsed from the tokenizer chat template. An `enable_thinking`
/// template is a toggle (off/on); a `reasoning_effort` template is a level ladder with the exact level
/// words the template names; a template that only names thinking tags (`<think>`, `<thinking>`,
/// `<reasoning>`, `<reasoning_content>`) is tag-based - the model thinks inside markers the template
/// places itself, so the ladder's low and high rungs plus off are the honest set; anything else has no
/// reasoning support.
pub fn thinking_from_template(template: &str) -> (String, Vec<String>) {
    if template.contains("enable_thinking") {
        return ("toggle".to_string(), vec!["off".to_string(), "on".to_string()]);
    }
    if template.contains("reasoning_effort") {
        let levels = extract_thinking_levels(template);
        return ("levels".to_string(), levels);
    }
    let lower = template.to_lowercase();
    if lower.contains("<think") || lower.contains("<reasoning") {
        return ("tags".to_string(), vec!["off".to_string(), "low".to_string(), "high".to_string()]);
    }
    ("none".to_string(), Vec::new())
}

/// The level words that appear in the template as whole words, sorted by ladder rank. Whole-word
/// matching keeps `high` from matching inside `xhigh` and `low` from matching inside `allow`.
fn extract_thinking_levels(template: &str) -> Vec<String> {
    let lower = template.to_lowercase();
    let mut found: Vec<String> = Vec::new();
    for word in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
        if contains_word(&lower, word) {
            found.push(word.to_string());
        }
    }
    found.sort_by_key(|l| crate::engine::matcher::thinking_level_rank(l).unwrap_or(99));
    found
}

/// The reasoning-effort ladder words the template itself declares, whatever the thinking kind is.
/// WHY this exists beside [`thinking_from_template`]: a template can carry BOTH an `enable_thinking`
/// toggle AND a `reasoning_effort` ladder (the Qwen4 family does), and the kind reads as a toggle -
/// yet the wire word still has to clamp against that ladder, because the engine validates
/// `reasoning_effort` against the template's own declaration and refuses a word it never named with
/// a 400. An empty answer means the template names no ladder word at all.
pub fn effort_levels(template: &str) -> Vec<String> {
    extract_thinking_levels(template)
}

/// Whether `needle` appears in `haystack` as a whole word (bounded by a non-alphanumeric character or
/// the end of the string), so a level word never matches inside a longer token.
fn contains_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let n = needle.len();
    if n > bytes.len() {
        return false;
    }
    for i in 0..=bytes.len() - n {
        if &bytes[i..i + n] == needle.as_bytes() {
            let before_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let after = i + n;
            let after_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
            if before_ok && after_ok {
                return true;
            }
        }
    }
    false
}

/// The loop kind, fixed count and supported max passes for one model. A fixed architecture (Inkling,
/// Ouro) carries a fixed loop count the preference cannot change; a dory-style model takes per-request
/// `--loop-passes` / `--override-kv`; everything else has no loops. The max passes is the declared
/// loop count when present (the planner clamps the preference to it), else 0.
pub fn loop_capabilities(
    arch: &str,
    num_loops: u64,
    loop_count: u64,
    loop_start: u64,
    loop_end: u64,
    kv_mode: &str,
) -> (String, Option<u64>, u64) {
    if !is_loop_model(arch, num_loops, loop_count, loop_start, loop_end, kv_mode) {
        return ("none".to_string(), None, 0);
    }
    let lower = arch.to_lowercase();
    // Fixed architectures: Inkling and Ouro have a fixed number of looped layers that cannot be changed
    // per request. The loop count (or the span width) is the fixed value.
    if lower.contains("inkling") || lower.contains("ouro") {
        let fixed = if loop_count > 0 { loop_count } else if num_loops > 0 { num_loops } else { 0 };
        return ("fixed".to_string(), Some(fixed), fixed);
    }
    // dory and the other loop architectures take per-request pass counts and, for dory, an override-kv
    // to change the KV per loop. The max is the declared count when present.
    if lower.contains("dory") || !kv_mode.is_empty() {
        let max = if loop_count > 0 { loop_count } else if num_loops > 0 { num_loops } else { 0 };
        return ("variable_kv_override".to_string(), None, max);
    }
    // The remaining loop architectures (orbitlm, huginn) take per-request pass counts.
    let max = if loop_count > 0 { loop_count } else if num_loops > 0 { num_loops } else { 0 };
    ("fork_flags".to_string(), None, max)
}

/// The facts the engine-channel router reads from one weights file: its architecture, its quantisation
/// (a PrismML custom quant when the name carries one, otherwise the dominant tensor type), and whether
/// it is an MTP model. This is the whole of the routing decision - the channel is a pure function of
/// these facts plus the GPU the machine has, so it can be pinned by a unit test without a model on disk.
#[derive(Debug, Clone)]
pub struct ModelProfile {
    pub arch: String,
    pub quant: String,
    pub has_mtp: bool,
    pub has_ple: bool,
    // Whether the weights carry routed-expert tensors: the Expert-settings MoE cache fields read
    // this, and a dense model hides them instead of showing controls the launch would ignore.
    pub has_experts: bool,
    // Phase 3.2: the model family and the thinking + loop capabilities the memory planner and the
    // RUN SETTINGS screen read. These are derived from the scan (architecture, tensor families, loop
    // metadata) and the tokenizer chat template, so they can be pinned by a unit test against a
    // synthetic header.
    pub family: String,
    pub thinking_kind: String,
    pub thinking_levels: Vec<String>,
    pub loop_kind: String,
    pub loop_fixed: Option<u64>,
    pub loop_passes_max: u64,
    // The loop span and the full layer count, so the memory planner can price the effective KV layers
    // a recurrent model actually holds in cache. Zero for a dense or MoE model with no loop range.
    pub total_layers: u64,
    pub loop_start: u64,
    pub loop_end: u64,
    // Batch 3: the size class Frame 0 adapts to. "small" marks the tiny models (the declared
    // parameter count at or below SMALL_MODEL_MAX_PARAMS, the 0.5B-3B dense family, or a file name
    // carrying such a tag) whose context cannot carry the agent payload; everything else - mid and
    // large models, unreadable headers, external providers - reads "large" and keeps the full frame.
    pub parameter_count: u64,
    pub size_class: String,
}

/// The declared-parameter ceiling of the "small" Frame 0 class: a model at or below this many
/// parameters loses the tool schemas, the skill ladder and the modular block from its frame. Four
/// billion keeps the whole 0.5B-3B dense family small and every 7B-and-up model whole.
pub const SMALL_MODEL_MAX_PARAMS: u64 = 4_000_000_000;

/// The size class one weights file belongs to: the declared parameter count decides when the pack
/// carries one; a digit-dot-b tag in the file name ("0.5b", "3b", "35b") is the fallback for packs
/// that declare none; nothing readable answers "large", so an unknown model never loses its frame.
pub fn size_class_for(parameter_count: u64, file_name: &str) -> &'static str {
    let declared = if parameter_count > 0 { parameter_count } else { params_from_name(file_name) };
    if declared > 0 && declared <= SMALL_MODEL_MAX_PARAMS {
        "small"
    } else {
        "large"
    }
}

/// The parameter count a file name carries as a digit-dot-b tag ("qwen2.5-0.5b-instruct" reads
/// 500 million, "mixtral-8x7b" reads the 7b tag). The first tag that parses wins; a name without
/// one answers zero and the declared count (or "large") stands.
fn params_from_name(file_name: &str) -> u64 {
    let lower = file_name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'b' {
                let token = &lower[start..i + 1];
                if let Ok(num) = token.trim_end_matches('b').parse::<f64>() {
                    if num > 0.0 && num < 10_000.0 {
                        return (num * 1e9) as u64;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    0
}

/// Build the routing profile for one weights file. The PrismML custom quantisations (PTQ1_0, PQ2_0) and
/// the MTP marker are read from the filename first - they are the signals that send a model to the
/// prism-ml channel - and the GGUF scan supplies the architecture and the standard quant for anything
fn model_profile_from_stem(stem: &str) -> ModelProfile {
    let mut quant = String::new();
    if stem.contains("ptq1_0") {
        quant = "PTQ1_0".to_string();
    } else if stem.contains("pq2_0") {
        quant = "PQ2_0".to_string();
    }
    ModelProfile {
        arch: String::new(),
        quant,
        has_mtp: stem.contains("-mtp"),
        has_ple: false,
        has_experts: false,
        family: "Dense".to_string(),
        thinking_kind: "none".to_string(),
        thinking_levels: Vec::new(),
        loop_kind: "none".to_string(),
        loop_fixed: None,
        loop_passes_max: 0,
        total_layers: 0,
        loop_start: 0,
        loop_end: 0,
        parameter_count: 0,
        size_class: size_class_for(0, stem).to_string(),
    }
}

/// Build a profile only from the model filename. This function performs no filesystem access.
pub fn model_profile_from_filename_only(model: &str) -> Option<ModelProfile> {
    let stem = Path::new(model).file_name()?.to_string_lossy().to_ascii_lowercase();
    Some(model_profile_from_stem(&stem))
}

/// else. A file that fails to parse still routes by its name, so the router never refuses a model it
/// cannot fully read.
fn model_profile_from_scan(scan: ModelScan, stem: &str) -> ModelProfile {
    let mut quant = String::new();
    if stem.contains("ptq1_0") {
        quant = "PTQ1_0".to_string();
    } else if stem.contains("pq2_0") {
        quant = "PQ2_0".to_string();
    }
    let has_mtp = stem.contains("-mtp");
    let loop_model = is_loop_model(
        &scan.arch,
        scan.num_loops,
        scan.loop_count,
        scan.loop_start,
        scan.loop_end,
        &scan.recurrent_kv_cache_mode,
    );
    let (thinking_kind, thinking_levels) = thinking_from_template(&scan.chat_template);
    let (loop_kind, loop_fixed, loop_passes_max) = loop_capabilities(
        &scan.arch,
        scan.num_loops,
        scan.loop_count,
        scan.loop_start,
        scan.loop_end,
        &scan.recurrent_kv_cache_mode,
    );
    let family = detect_family(&scan.arch, scan.has_experts, scan.has_ple, loop_model);
    ModelProfile {
        arch: scan.arch,
        quant: if quant.is_empty() {
            quant_name_for_type(scan.quant_type).to_string()
        } else {
            quant
        },
        has_mtp: has_mtp || scan.has_mtp,
        has_ple: scan.has_ple,
        has_experts: scan.has_experts,
        family,
        thinking_kind,
        thinking_levels,
        loop_kind,
        loop_fixed,
        loop_passes_max,
        total_layers: scan.total_layers,
        loop_start: scan.loop_start,
        loop_end: scan.loop_end,
        parameter_count: scan.parameter_count,
        size_class: size_class_for(scan.parameter_count, stem).to_string(),
    }
}

/// Build a profile from a scan whose every shard passed the supplied validator.
pub fn model_profile_with_validator<F>(path: &Path, mut validate: F) -> Option<ModelProfile>
where
    F: FnMut(&Path) -> Option<PathBuf>,
{
    let stem = path.file_name()?.to_string_lossy().to_ascii_lowercase();
    match scan_model_with_validator(path, &mut validate) {
        Some(scan) => Some(model_profile_from_scan(scan, &stem)),
        None => {
            if shard_group_with_validator(path, &mut validate).is_none() {
                return None;
            }
            Some(model_profile_from_stem(&stem))
        }
    }
}

/// else. A file that fails to parse still routes by its name, so the router never refuses a model it
/// cannot fully read.
#[allow(dead_code)]
pub fn model_profile(path: &Path) -> Option<ModelProfile> {
    let stem = path.file_name()?.to_string_lossy().to_ascii_lowercase();
    match scan_model(path) {
        Some(scan) => Some(model_profile_from_scan(scan, &stem)),
        None => Some(model_profile_from_stem(&stem)),
    }
}

#[cfg(test)]
mod short_read_tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};

    struct ShortReader {
        inner: std::io::Cursor<Vec<u8>>,
    }

    impl Read for ShortReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let amount = buf.len().min(1);
            self.inner.read(&mut buf[..amount])
        }
    }

    impl Seek for ShortReader {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    fn key(out: &mut Vec<u8>, name: &str) {
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }

    fn fixture() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        key(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(b"test");
        key(&mut out, "test.block_count");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        key(&mut out, "test.attention.key_length");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out
    }

    #[test]
    fn short_reads_are_retried_for_the_magic_and_fields() {
        let bytes = fixture();
        let mut reader = ShortReader { inner: std::io::Cursor::new(bytes.clone()) };
        let shape = gguf_meta_walk(&mut reader, bytes.len() as u64).expect("short reads must be completed");
        assert_eq!(shape.arch, "test");
        assert_eq!(shape.layers, 2);
        assert_eq!(shape.head_width(), 8);
    }

    #[test]
    fn a_late_hybrid_interval_is_not_hidden_by_early_shape_resolution() {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&5u64.to_le_bytes());
        key(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        key(&mut out, "test.block_count");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        key(&mut out, "test.attention.key_length");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        key(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(b"test");
        key(&mut out, "test.full_attention_interval");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        let shape = gguf_meta_from_bytes(&out).expect("the complete header must be walked");
        assert_eq!(shape.interval, 4, "a later interval key must not be skipped");
        assert_eq!(shape.kv_layers(), 2, "eight blocks on a stride of four are two cache layers");
    }
}
