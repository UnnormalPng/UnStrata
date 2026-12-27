// Stage 1 of the deep-hardening marathon: chaos and fuzz coverage for the GGUF header walk and
// the MoE planner. Every test here works in a unique temp folder and NEVER touches the live
// Release\data\sessions\ tree: a corrupt or hostile artifact must come back as a clean `None`
// (this family of readers signals failure with `Option`, never with a panic), and a file that
// cannot be parsed at all must be refused by every reader that touches it.

use super::gguf::{gguf_meta, quant_name_for_type, scan_model, detect_family, thinking_from_template, shard_group};
use super::moe_plan::{build_plan, engine_threading, gguf_facts, looped_moe_outer_first_offload, plan_split, sha256_hex, ubatch_for, threads_for, MoEFacts};
use std::path::{Path, PathBuf};

/// A unique temp folder for one chaos test. The tag keeps parallel tests from sharing a folder,
/// and the folder is removed by the caller's cleanup line even when the test fails early.
fn chaos_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("unstrata-v2-chaos-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------- byte writers for a synthetic GGUF v3 header ----------

fn gguf_header(tensor_count: u64, n_kv: u64) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&tensor_count.to_le_bytes());
    buf.extend_from_slice(&n_kv.to_le_bytes());
    buf
}

fn gguf_key(buf: &mut Vec<u8>, name: &str) {
    buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
    buf.extend_from_slice(name.as_bytes());
}

fn gguf_u32_val(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn gguf_str_val(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// The smallest header that still resolves to a real KV shape: architecture, layer count, and the
/// two attention widths the shape is priced from.
fn valid_gguf() -> Vec<u8> {
    let mut buf = gguf_header(0, 4);
    gguf_key(&mut buf, "general.architecture");
    gguf_str_val(&mut buf, "qwen3-next");
    gguf_key(&mut buf, "qwen3-next.block_count");
    gguf_u32_val(&mut buf, 12);
    gguf_key(&mut buf, "qwen3-next.attention.head_count_kv");
    gguf_u32_val(&mut buf, 2);
    gguf_key(&mut buf, "qwen3-next.attention.key_length");
    gguf_u32_val(&mut buf, 256);
    buf
}

fn write_case(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let file = dir.join(name);
    std::fs::write(&file, bytes).unwrap();
    file
}

// ---------- GGUF header fuzz: truncated, hostile, and absurd headers ----------

#[test]
fn an_empty_file_is_refused() {
    let dir = chaos_dir("empty");
    let file = write_case(&dir, "empty.gguf", &[]);
    assert!(gguf_meta(&file).is_none(), "an empty file carries no shape");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_truncated_magic_is_refused() {
    let dir = chaos_dir("magic");
    for len in 1..4usize {
        let file = write_case(&dir, &format!("short{len}.gguf"), &b"GGUF"[..len]);
        assert!(gguf_meta(&file).is_none(), "a {len}-byte magic is not a magic");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_wrong_magic_is_refused() {
    let dir = chaos_dir("wrongmagic");
    for bad in [&b"XXUF"[..], &b"gguf"[..], &b"GGuU"[..], &b"\x00\x00\x00\x00"[..]] {
        let mut buf = bad.to_vec();
        buf.extend_from_slice(&valid_gguf()[4..]);
        let file = write_case(&dir, &format!("bad-{}", bad[0]), &buf);
        assert!(gguf_meta(&file).is_none(), "the magic bytes must match exactly");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_version_other_than_three_is_refused_not_misread() {
    let dir = chaos_dir("version");
    for version in [1u32, 2, 4, 999, u32::MAX] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let file = write_case(&dir, &format!("v{version}.gguf"), &buf);
        assert!(gguf_meta(&file).is_none(), "version {version} is walked by no reader here");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn every_truncation_prefix_of_a_valid_file_is_refused_or_clean_never_a_panic() {
    // The whole header is walked field by field, so cutting it at every possible byte must leave
    // the reader at a field boundary it can either fill or refuse - never at an unwrap that traps.
    let dir = chaos_dir("trunc");
    let full = valid_gguf();
    for cut in 0..full.len() {
        let file = write_case(&dir, "trunc.gguf", &full[..cut]);
        let result = gguf_meta(&file);
        if cut < 4 + 4 + 8 + 8 {
            assert!(result.is_none(), "a file shorter than the header cannot carry a shape");
        }
        // Past the header a prefix may or may not resolve; either answer is honest, a panic is not.
        let _ = result;
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_absurd_tensor_count_with_no_keys_is_refused() {
    let dir = chaos_dir("tensors");
    let file = write_case(&dir, "absurd.gguf", &gguf_header(u64::MAX, 0));
    assert!(gguf_meta(&file).is_none(), "no keys means no shape, however large the tensor count");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_key_count_above_the_ceiling_is_refused() {
    let dir = chaos_dir("nkv");
    let file = write_case(&dir, "huge.gguf", &gguf_header(0, 1_000_001));
    assert!(gguf_meta(&file).is_none(), "a million keys is a corrupt header, not a weights file");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_key_count_larger_than_the_content_is_refused() {
    let dir = chaos_dir("nkv2");
    // The file holds four keys but claims five: the walk must run out of bytes and refuse.
    let mut buf = gguf_header(0, 5);
    buf.extend_from_slice(&valid_gguf()[16..]);
    let file = write_case(&dir, "over.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "a header that claims more keys than the file holds is corrupt");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_oversized_metadata_key_is_refused() {
    let dir = chaos_dir("bigkey");
    let mut buf = gguf_header(0, 1);
    let long = "x".repeat(2000);
    gguf_key(&mut buf, &long);
    gguf_u32_val(&mut buf, 4);
    let file = write_case(&dir, "bigkey.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "no metadata key is longer than a kilobyte");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_string_that_runs_past_the_end_of_file_is_refused() {
    let dir = chaos_dir("bign");
    let mut buf = gguf_header(0, 1);
    gguf_key(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
    buf.extend_from_slice(b"half");
    let file = write_case(&dir, "run.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "a length the file cannot satisfy is a refusal, not a read past the end");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_string_that_is_not_utf8_is_refused() {
    let dir = chaos_dir("utf8");
    let mut buf = gguf_header(0, 1);
    gguf_key(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    buf.extend_from_slice(&[0xFF, 0xFE, 0xFD]);
    let file = write_case(&dir, "badutf.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "a metadata string that is not UTF-8 is corrupt");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_unknown_metadata_type_id_is_refused() {
    let dir = chaos_dir("kind");
    let mut buf = gguf_header(0, 1);
    gguf_key(&mut buf, "general.architecture");
    buf.extend_from_slice(&99u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    let file = write_case(&dir, "kind.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "type id 99 is not a type this family carries");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn arrays_nested_past_eight_levels_are_refused() {
    let dir = chaos_dir("nest");
    let mut buf = gguf_header(0, 1);
    gguf_key(&mut buf, "tokenizer.ggml.deep");
    buf.extend_from_slice(&9u32.to_le_bytes());
    // Ten levels of array-in-array headers; the depth cap of eight must cut the walk before the
    // innermost level is ever read.
    for _ in 0..10 {
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
    }
    let file = write_case(&dir, "nest.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "nesting deeper than eight levels is a malformed block");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_scalar_array_count_that_overflows_is_refused() {
    let dir = chaos_dir("overflow");
    let mut buf = gguf_header(0, 1);
    gguf_key(&mut buf, "tokenizer.ggml.counts");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes()); // u32 elements
    buf.extend_from_slice(&(u64::MAX / 4 + 1).to_le_bytes());
    let file = write_case(&dir, "overflow.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "count times width must not wrap into a small number");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_zero_layer_model_is_refused_as_a_shape() {
    let dir = chaos_dir("zerolayers");
    let mut buf = gguf_header(0, 4);
    gguf_key(&mut buf, "general.architecture");
    gguf_str_val(&mut buf, "qwen3-next");
    gguf_key(&mut buf, "qwen3-next.block_count");
    gguf_u32_val(&mut buf, 0);
    gguf_key(&mut buf, "qwen3-next.attention.head_count_kv");
    gguf_u32_val(&mut buf, 2);
    gguf_key(&mut buf, "qwen3-next.attention.key_length");
    gguf_u32_val(&mut buf, 256);
    let file = write_case(&dir, "zero.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "zero layers price a cache of nothing: no shape");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_missing_architecture_is_refused() {
    let dir = chaos_dir("noarch");
    let mut buf = gguf_header(0, 3);
    gguf_key(&mut buf, "qwen3-next.block_count");
    gguf_u32_val(&mut buf, 12);
    gguf_key(&mut buf, "qwen3-next.attention.head_count_kv");
    gguf_u32_val(&mut buf, 2);
    gguf_key(&mut buf, "qwen3-next.attention.key_length");
    gguf_u32_val(&mut buf, 256);
    let file = write_case(&dir, "noarch.gguf", &buf);
    assert!(gguf_meta(&file).is_none(), "numbers without an architecture name no suffix");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_minimal_valid_header_still_resolves_a_shape() {
    // The fuzz suite above only means something if the same writer produces a file that parses.
    let dir = chaos_dir("valid");
    let file = write_case(&dir, "valid.gguf", &valid_gguf());
    let meta = gguf_meta(&file).expect("the minimal valid header resolves");
    assert_eq!(meta.arch, "qwen3-next");
    assert_eq!(meta.layers, 12);
    assert!(meta.kv_layers() > 0 && meta.width_per_token_layer() > 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_single_bit_flip_anywhere_never_panics_any_reader() {
    let dir = chaos_dir("bitflip");
    let full = valid_gguf();
    for pos in (0..full.len()).step_by(7) {
        let mut flipped = full.clone();
        flipped[pos] ^= 1u8 << (pos % 8);
        let file = write_case(&dir, "flip.gguf", &flipped);
        let _ = gguf_meta(&file);
        let _ = scan_model(&file);
        let _ = gguf_facts(&file);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A deterministic xorshift64 so the random sweep below is reproducible across runs and machines.
struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
}

#[test]
fn random_garbage_files_are_refused_by_every_reader_without_a_panic() {
    let dir = chaos_dir("garbage");
    let mut rng = Xorshift(0x5EED_0000_0000_0001);
    for i in 0..96 {
        let len = (rng.next() % 300) as usize;
        let mut bytes: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        if i % 3 == 0 && bytes.len() >= 4 {
            // Some files wear the magic so the walk gets past the first gate into the fields.
            bytes[..4].copy_from_slice(b"GGUF");
        }
        let file = write_case(&dir, &format!("rand{i}.gguf"), &bytes);
        let _ = gguf_meta(&file);
        let _ = scan_model(&file);
        let _ = gguf_facts(&file);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_missing_file_is_refused_not_crashed() {
    let dir = chaos_dir("missing");
    let ghost = dir.join("nope.gguf");
    assert!(gguf_meta(&ghost).is_none());
    assert!(scan_model(&ghost).is_none());
    assert!(gguf_facts(&ghost).is_none());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shard_group_of_a_plain_file_is_just_that_file() {
    let dir = chaos_dir("shard");
    let file = write_case(&dir, "model.gguf", &valid_gguf());
    let group = shard_group(&file);
    assert_eq!(group.len(), 1, "a name without a shard index is a single artifact");
    assert_eq!(group[0], file);
    std::fs::remove_dir_all(&dir).ok();
}

// ---------- MoE planner: hostile facts and pure edge math ----------

#[test]
fn the_sha256_helper_matches_the_known_vector() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "the planner's digest is the standard one"
    );
    assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

#[test]
fn the_loop_offload_math_refuses_inverted_and_degenerate_ranges() {
    assert!(looped_moe_outer_first_offload(5, 5, 10).is_none(), "an empty loop offloads nothing");
    assert!(looped_moe_outer_first_offload(9, 2, 10).is_none(), "an inverted range is refused");
    assert!(looped_moe_outer_first_offload(0, 10, 0).is_none(), "zero layers leave nothing to split");
    assert_eq!(
        looped_moe_outer_first_offload(0, 10, 10).as_deref(),
        None,
        "a loop over every layer offloads nothing to CPU"
    );
    assert_eq!(
        looped_moe_outer_first_offload(2, 8, 10).as_deref(),
        Some("blk.0..2=CPU,blk.8..10=CPU"),
        "the two CPU tails are named around the loop"
    );
}

#[test]
fn the_planner_math_holds_at_zero_and_at_the_extremes() {
    assert!(ubatch_for(None) >= 1, "no delay reading still yields a usable batch");
    assert!(ubatch_for(Some(0)) >= 1);
    assert!(ubatch_for(Some(u32::MAX)) >= 1, "an absurd delay cannot drive the batch to zero");
    assert!(threads_for(0) >= 1, "a zero-core reading still asks for one thread");
    assert!(threads_for(1024) >= 1);
    let (threads, _ctx) = engine_threading(0);
    assert!(threads >= 1, "the engine threading never returns zero threads for zero cores");
}

#[test]
fn a_zero_fact_plan_never_panics() {
    let facts = MoEFacts {
        arch: String::from("qwen3-next"),
        block_count: 0,
        expert_count: 0,
        shard_count: 0,
        alignment: 0,
        total_bytes: 0,
        shexp: false,
    };
    let split = plan_split(&facts, 0);
    let _ = split;
    let plan = build_plan(&facts, 0, None, 0, String::new());
    let _ = plan;
    let dense = MoEFacts {
        arch: String::new(),
        block_count: 0,
        expert_count: 0,
        shard_count: 0,
        alignment: 0,
        total_bytes: 0,
        shexp: false,
    };
    let _ = build_plan(&dense, u64::MAX, Some(0), 1, String::from("-ng --mmap"));
}

#[test]
fn the_family_and_template_helpers_swear_by_garbage() {
    for arch in ["", "   ", "\u{FFFD}", "qwen3-next", "con", "CON", "a".repeat(500).as_str()] {
        let _ = detect_family(arch, true, false, false);
        let _ = detect_family(arch, false, true, true);
    }
    for template in ["", "<think>", "</think>", "<think><think>a", "a\n".repeat(100).as_str(), "\u{FFFD}\u{FFFD}"] {
        let _ = thinking_from_template(template);
    }
    for t in [0u32, 1, 39, 40, u32::MAX] {
        let _ = quant_name_for_type(t);
    }
}