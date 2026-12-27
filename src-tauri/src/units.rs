//! The arithmetic and text utilities this crate keeps repeating. Every helper here was written two to
//! four times across `compat.rs`, `engine.rs`, `hardware.rs`, `desktop_vision.rs`, `pixel.rs` and
//! `api/verify_tools.rs`; the copies below are the originals, unchanged, so a number a screen prints
//! and a number a launch applies are computed by the same line of code.
//!
//! Nothing here invents a policy. `os_reserve_gib` is the ONE source of the RAM Windows keeps before
//! the engine may page-lock anything: its input is the installed RAM this PC reports, and its curve is
//! the measured anchor table `OS_RESERVE_ANCHORS`. The launch budget and the hardware snapshot both
//! read this function, so the argv and the screen can never disagree about what the OS holds.

/// GiB from bytes. The kernel reports bytes; every screen in this app speaks GiB.
pub fn gib(bytes: f64) -> f64 {
    bytes / (1024.0 * 1024.0 * 1024.0)
}

/// One decimal, for gigabytes a card prints.
pub fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Two decimals, as a number: a screen that reads `kvFullGiB` wants a number, not a formatted string.
pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// The measured points of the Windows reserve, as (installed GiB, GiB the OS and this app hold). Each
/// pair is a machine this release was actually run on; nothing between two pairs is measured, so the
/// curve between them is interpolated rather than guessed at a tier boundary.
pub const OS_RESERVE_ANCHORS: &[(f64, f64)] = &[(0.0, 4.0), (16.0, 4.0), (24.0, 7.5), (32.0, 10.0)];

/// RAM the OS, its services, WebView2 and the display driver need before the engine may pin anything.
/// This is the ONE source of that reserve: the launch budget in `engine.rs` and the hardware snapshot
/// in `hardware.rs` both ask for it instead of carrying their own constant. The INPUT is measured -
/// `GlobalMemoryStatusEx` reports the RAM of this PC - and the curve over it is the policy this release
/// ships, so one build answers on a 12 GB, a 20 GB or an 80 GB host without a step boundary deciding
/// its budget. Interpolating instead of stepping is the portability fix: a 20 GB PC used to be charged
/// the 16 GB reserve (4.0 GiB) while its neighbour at 24 GB was charged 7.5, so the launch gate on the
/// 20 GB machine was 3.5 GiB looser for no reason the machine itself explains. Above the last anchor the
/// reserve stays flat: what Windows itself holds does not grow with memory a person adds, and asking an
/// 80 GB host for more would only shrink the expert budget of the machine that has the most room.
pub fn os_reserve_gib(total_gib: f64) -> f64 {
    if !total_gib.is_finite() || total_gib <= OS_RESERVE_ANCHORS[0].0 {
        return OS_RESERVE_ANCHORS[0].1;
    }
    let mut prev = OS_RESERVE_ANCHORS[0];
    for &(x, y) in OS_RESERVE_ANCHORS.iter().skip(1) {
        if total_gib <= x {
            let step = (total_gib - prev.0) / (x - prev.0);
            return prev.1 + step * (y - prev.1);
        }
        prev = (x, y);
    }
    prev.1
}

/// The last `n` non-empty lines of a log, oldest first: what a failure note shows when the child wrote
/// nothing else. A tail is never cut mid-line, so the last line stays readable.
pub fn log_tail(text: &str, n: usize) -> String {
    let kept: Vec<&str> = text.lines().filter(|line| !line.trim().is_empty()).rev().take(n).collect();
    kept.iter().rev().map(|line| *line).collect::<Vec<&str>>().join("\n")
}

/// CRC-32 as the PNG spec defines it, built here so the encoder needs no crate. The same routine packs
/// the ZIP central directory in the archive tests, so both checksums come from one implementation.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for byte in bytes {
        crc ^= *byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 == 1 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}
