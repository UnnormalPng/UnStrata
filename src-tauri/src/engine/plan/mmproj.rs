//! The vision projector pairing: `--mmproj <path>` when a projector sits beside the weights, and the
//! guard that keeps the projector in system RAM when VRAM is tight.
use super::push_gated;
use crate::engine::budget;
use std::path::Path;

/// The argv one vision pair contributes to a raise: `--mmproj <path>` when a projector sits beside
/// the weights and this binary's own help page names the switch. Pure, so the pair's spelling is
/// pinned without a binary or a disk; the notes carry the stand-down reason when the page never
/// named the flag, exactly like every other gated switch in the plan builder.
pub fn mmproj_argv(help: &str, mmproj: Option<&Path>) -> (Vec<String>, Vec<String>) {
    let mut args = Vec::new();
    let mut notes = Vec::new();
    if let Some(path) = mmproj {
        push_gated(&mut args, &mut notes, help, "--mmproj", Some(path.display().to_string()));
    }
    (args, notes)
}

/// The vision mmproj guard: if keeping the mmproj in VRAM would breach the safety reserve, emit
/// --no-mmproj-offload so it stays in system RAM. This is a separate decision from the family flags
/// because it depends on the live card budget and the mmproj's own size, not the family alone. The
/// mmproj's weight bytes plus its compute scratch are charged against the VRAM room (already the
/// card minus the 1.60 GiB reserve) on top of what the model itself holds in VRAM.
pub fn no_mmproj_offload(
    args: &mut Vec<String>,
    notes: &mut Vec<String>,
    help: &str,
    has_vision: bool,
    mmproj_bytes: u64,
    vram_room_mib: u64,
    footprint_bytes: u64,
) {
    no_mmproj_offload_for_mode(args, notes, help, has_vision, mmproj_bytes, vram_room_mib, footprint_bytes, "auto");
}

/// Apply the per-model vision device choice. CPU always asks the projector to stay in system RAM;
/// GPU never asks for that flag; Auto keeps the existing headroom calculation. The binary's own
/// help page remains the final gate, so an unsupported switch is never emitted.
pub fn no_mmproj_offload_for_mode(
    args: &mut Vec<String>,
    notes: &mut Vec<String>,
    help: &str,
    has_vision: bool,
    mmproj_bytes: u64,
    vram_room_mib: u64,
    footprint_bytes: u64,
    mode: &str,
) {
    let keep_cpu = mode == "cpu"
        || (mode == "auto" && budget::mmproj_stays_in_ram(
            mmproj_bytes,
            vram_room_mib,
            footprint_bytes.min(vram_room_mib as u64 * 1024 * 1024),
        ));
    if has_vision && keep_cpu {
        push_gated(args, notes, help, "--no-mmproj-offload", None);
    }
}