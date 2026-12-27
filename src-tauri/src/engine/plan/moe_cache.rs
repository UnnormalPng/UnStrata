//! The device-side expert cache: a conservative LRU for the MoE experts that live in host RAM, plus
//! the CPU share for the misses, armed only when the parsed shard set spills experts past the card.
use super::{push_gated, LaunchOverrides};
use crate::engine::ModelScan;

/// Stage 1 (llama.cpp v1.x): the device-side expert cache. When the parsed shard set spills experts
/// past the live card, a binary that names the switches gets a conservative device LRU cache for the
/// experts that live in host RAM, plus a CPU share for the misses so a miss never parks the whole GPU
/// waiting for one expert. A binary that never printed either switch gets neither: an unknown
/// argument is a launch that dies at argument parsing, and the stand-down stays on the record.
///
/// Stage 9.7b: each key stands alone. The run config's own number rides when it names one - an
/// explicit ask is not gated on the shard scan, because the person asked for the number, not for the
/// auto rule - and the auto-tuned value rides only when the config is silent AND the parsed shards
/// spill experts past the card.
/// Defensive VRAM floor for enabling the GPU expert cache (heuristic inside the unmeasured
/// 1859-6187 MiB corridor; below this a tiny LRU thrashes over PCIe and drops decode below
/// --moe-cache-mib 0).
pub const MOE_CACHE_MIN_HEADROOM_MIB: u64 = 3072;

pub fn expert_cache_flags(
    args: &mut Vec<String>,
    notes: &mut Vec<String>,
    help: &str,
    scan: Option<&ModelScan>,
    over_vram: bool,
    vram_room_mib: u64,
    overrides: &LaunchOverrides,
) {
    let auto = scan.is_some_and(|s| s.has_experts && over_vram);
    match overrides.moe_cache_mib {
        Some(v) => push_gated(args, notes, help, "--moe-cache-mib", Some(v.to_string())),
        None => {
            if auto {
                if vram_room_mib < MOE_CACHE_MIN_HEADROOM_MIB {
                    push_gated(args, notes, help, "--moe-cache-mib", Some(String::from("0")));
                    notes.push(format!(
                        "auto MoE cache disabled (--moe-cache-mib 0): estimated post-KV/compute VRAM headroom ({vram_room_mib} MiB) is below the {MOE_CACHE_MIN_HEADROOM_MIB} MiB thrashing floor"
                    ));
                } else if super::moe_plan::help_supports(help.to_string(), "--moe-cache-fit".to_string()) {
                    // Pass 8C: prefer upstream --moe-cache-fit when the binary declares it so the
                    // engine sizes the expert cache from live free VRAM instead of capping at 8 GiB.
                    push_gated(args, notes, help, "--moe-cache-fit", None);
                    notes.push(format!(
                        "auto MoE cache uses --moe-cache-fit: estimated post-KV/compute VRAM headroom ({vram_room_mib} MiB) clears the {MOE_CACHE_MIN_HEADROOM_MIB} MiB floor"
                    ));
                } else {
                    let cache_mib = (vram_room_mib / 2).clamp(512, 8192);
                    push_gated(args, notes, help, "--moe-cache-mib", Some(cache_mib.to_string()));
                }
            }
        }
    }
    match overrides.moe_cache_cpu_share {
        Some(v) => push_gated(args, notes, help, "--moe-cache-cpu-share", Some(v.to_string())),
        None => {
            /* The shipped page declares this switch `F, from 0 to 1` - a fraction, never a percentage.
               The worker-era spelling handed the parser "50" and the real llama-server answered
               "error while handling argument --moe-cache-cpu-share: invalid value" and died before a
               single weight was read. The fraction form is the one the binary's own page names, so the
               auto value rides as 0.0 (GPU-only expert cache; commit c518f56). */
            if auto {
                push_gated(args, notes, help, "--moe-cache-cpu-share", Some(String::from("0.0")));
            }
        }
    }
}