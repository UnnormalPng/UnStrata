//! What the machine and the engine actually did: installed RAM, the processes holding the most of
//! it, how far a weights load got, how a process died and the words both the Engine log and the UI
//! show. Moved out of `engine.rs` verbatim.

use super::*;

/// Physical RAM of THIS machine, in GiB, read straight from the Win32 kernel through
/// `GlobalMemoryStatusEx`. `dwLength` must be written before the call or the API returns FALSE,
/// which is the classic way this reading silently reports nothing. A machine whose RAM cannot be
/// measured answers 32.0, and every formula below still clamps to its floor.
///
/// The struct and the import come from `win_ffi`, which declares the documented MEMORYSTATUSEX layout
/// once for the whole crate - field for field, the same layout `hardware.rs` reads. This crate carries
/// no windows-sys dependency, and adding one would mean touching Cargo.toml, which is outside this
/// task's edit scope.
pub fn detect_system_ram_gb() -> f64 {
    #[cfg(windows)]
    unsafe {
        let mut status: crate::win_ffi::MemoryStatusEx = std::mem::zeroed();
        status.dw_length = std::mem::size_of::<crate::win_ffi::MemoryStatusEx>() as u32;
        if crate::win_ffi::GlobalMemoryStatusEx(&mut status) != 0 && status.ull_total_phys > 0 {
            return crate::units::gib(status.ull_total_phys as f64);
        }
    }
    32.0 // fallback
}

/// The documented Win32 PROCESS_MEMORY_COUNTERS layout from psapi.h, field for field: a DWORD cb
/// word, a DWORD PageFaultCount, then eight SIZE_T fields - 72 bytes on x64, with no implicit gap
/// between the two DWORDs. WHY the exact layout matters twice over: GetProcessMemoryInfo checks cb
/// against the kernel's own struct size, and reading a shifted field reads a DIFFERENT fact - a
/// struct that inserts four bytes after cb prices WorkingSetSize off QuotaPeakPagedPoolUsage, a
/// number that sits near zero on most processes, so the census answers empty on a machine where a
/// 59 GB process stands in the list.
#[cfg(target_os = "windows")]
#[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set: usize,
    working_set: usize,
    quota_peak_paged_pool: usize,
    quota_paged_pool: usize,
    quota_peak_non_paged_pool: usize,
    quota_non_paged_pool: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

/// The exact sizes and field offsets the kernel's struct carries: 72 bytes on x64 (two DWORDs plus
/// eight SIZE_T fields), 40 on x86, page_fault_count at 4, peak_working_set at 8 and working_set
/// at 16. A drift fails the build here instead of silently pricing the wrong field at runtime.
#[cfg(target_os = "windows")]
const _: () = {
    assert!(
        std::mem::size_of::<ProcessMemoryCounters>() == if cfg!(target_pointer_width = "64") { 72 } else { 40 },
        "the PROCESS_MEMORY_COUNTERS layout must match the kernel's own struct size"
    );
    assert!(
        std::mem::offset_of!(ProcessMemoryCounters, page_fault_count) == 4,
        "PageFaultCount is the second DWORD, at offset 4"
    );
    assert!(
        std::mem::offset_of!(ProcessMemoryCounters, peak_working_set) == 8,
        "the first SIZE_T field starts at offset 8"
    );
    assert!(
        std::mem::offset_of!(ProcessMemoryCounters, working_set) == if cfg!(target_pointer_width = "64") { 16 } else { 12 },
        "WorkingSetSize is the second SIZE_T field"
    );
};

// GetProcessMemoryInfo lives in psapi.dll, not kernel32; the library has to be named here.
#[cfg(target_os = "windows")]
#[link(name = "psapi")]
extern "system" {
    fn GetProcessMemoryInfo(process: *mut std::ffi::c_void, counters: *mut ProcessMemoryCounters) -> i32;
}

/// The processes holding the most memory, so a refused start names the real cause instead of
/// guessing. Names and megabytes only; nothing is killed here. The process list comes from `win`,
/// which declares the kernel's snapshot once for the whole crate.
#[cfg(windows)]
pub fn top_memory_processes(limit: usize) -> Vec<(String, u64)> {
    use crate::win_ffi::{CloseHandle, OpenProcess};

    const INVALID_HANDLE: *mut std::ffi::c_void = -1isize as *mut std::ffi::c_void;
    // psapi's GetProcessMemoryInfo refuses a handle opened with only PROCESS_QUERY_LIMITED_INFORMATION
    // (0x1000), so every OpenProcess succeeded, every memory read failed, and the census came back
    // empty - which is how a refusal ended up blaming "something else" while a 59 GB process sat in
    // the list nobody could read. The pair the kernel wants for a memory read is QUERY_INFORMATION
    // plus VM_READ, exactly what ./win.rs uses for the same job.
    const PROCESS_QUERY_INFORMATION: u32 = 0x0000_0400;
    const PROCESS_VM_READ: u32 = 0x0000_0010;

    let mut rows: Vec<(String, u64)> = Vec::new();
    // A census the kernel refused lists nothing here; the monitor shows an empty table rather than a
    // guess about processes nobody enumerated.
    for (pid, _, name) in crate::win::process_rows().unwrap_or_default() {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, pid) };
        if handle.is_null() || handle == INVALID_HANDLE {
            continue;
        }
        let mut counters = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set: 0,
            working_set: 0,
            quota_peak_paged_pool: 0,
            quota_paged_pool: 0,
            quota_peak_non_paged_pool: 0,
            quota_non_paged_pool: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        if unsafe { GetProcessMemoryInfo(handle, &mut counters) } != 0 {
            let mb = counters.working_set as f64 / (1024.0 * 1024.0);
            if mb >= BIG_PROCESS_MB as f64 {
                rows.push((name, mb.round() as u64));
            }
        }
        unsafe {
            CloseHandle(handle);
        }
    }
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    rows.truncate(limit);
    rows
}

#[cfg(not(windows))]
pub fn top_memory_processes(_limit: usize) -> Vec<(String, u64)> {
    Vec::new()
}

/// How far the weights load has gotten, read from the worker's own log. The ladder is the real
/// sequence the worker prints, in order; a log that names no stage reports 0 rather than a number
/// this app invented. `ready:` is the last line the worker writes before the port opens.
///
/// `weights_gib` is the file's own size, never a constant: 0.0 means "the file was not measured", and
/// then only the stage words move the bar. When the bytes ARE measured, the byte share replaces the
/// read-phase stage word rather than maxing with it: `experts loaded:` is one coarse word for a
/// minute-long phase, and a log that names 24 GiB of a 58 GiB file must show a third of the read, not
/// the flat 48 the word implies. The phases after the read - the GPU cache fill, the prefill,
/// readiness - always count.
///
/// The old ladder had six rungs and stuck at 85 for minutes, because the long part of a load - the
/// experts being read and page-locked - is one stage word in the log. This version adds the worker's
/// own arena and mmap words, and measures the read against the weights file's real size, so the bar
/// moves with the bytes that actually arrived instead of sitting on a word.
pub fn load_percent_of(log_text: &str, weights_gib: f64) -> u8 {
    const READ_STAGES: [(&str, u8); 6] = [
        ("starting the engine", 8),
        // The arena is mapped, or the experts are being read through mmap: the machine may be slow
        // for minutes here, and the screen has to say so rather than look frozen.
        ("ple on", 20),
        ("expert arena:", 20),
        ("experts via mmap", 20),
        ("loading the experts", 30),
        ("experts loaded:", 48),
    ];
    const LATER_STAGES: [(&str, u8); 5] = [
        ("filling the gpu's expert cache", 60),
        ("pre-filled", 72),
        ("session is up", 80),
        ("almost ready", 88),
        ("ready:", 100),
    ];
    let lower = log_text.to_lowercase();
    let mut best = 0;
    for (marker, pct) in LATER_STAGES {
        if lower.contains(marker) && pct > best {
            best = pct;
        }
    }
    // The worker names how much it locked: "[legacy] experts loaded: 24.0 GiB at 6.1 GB/s". Against
    // the weights file's own size that is a real fraction of the read, so the pinned phase shows
    // progress layer by layer instead of one stage word for the whole minute.
    let arrived = if weights_gib > 0.0 { loaded_gib(log_text) } else { None };
    match arrived {
        Some(got) => {
            let share = (got / weights_gib).clamp(0.0, 1.0);
            let pct = (20.0 + share * 28.0).round() as u8;
            if pct > best {
                best = pct;
            }
        }
        // The file's size is known, so the read is priced by bytes. A line that names no number means the
        // read is underway but unmeasured: it shows the read floor, never the flat 48 the completion word
        // alone would claim. The floor waits for a stage word: a log that says nothing about a read yet
        // must not start the bar at a fifth of a file nobody opened.
        None if weights_gib > 0.0 => {
            let started = READ_STAGES.iter().any(|(marker, pct)| *pct >= 20 && lower.contains(marker));
            if started && best < 20 {
                best = 20;
            }
        }
        None => {
            for (marker, pct) in READ_STAGES {
                if lower.contains(marker) && pct > best {
                    best = pct;
                }
            }
        }
    }
    best
}

/// The GiB figure the worker named when the experts arrived, if the log has one. Two shapes exist:
/// the engine's own line reads "... loaded 24.0 GiB at 6.1 GB/s", and the worker's narrated line
/// reads "[legacy] experts loaded: 24.0 GiB at ...". A line that names no number yields None, so a
/// bar never moves on a guess.
fn loaded_gib(log_text: &str) -> Option<f64> {
    for line in log_text.lines().rev() {
        let lower = line.to_lowercase();
        let rest = match lower.find(" loaded ") {
            Some(at) => &lower[at + 8..],
            None => match lower.find("loaded:") {
                Some(at) => &lower[at + 7..],
                None => continue,
            },
        };
        let head: String = rest.trim_start().chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
        if let Ok(v) = head.parse::<f64>() {
            if v > 0.0 {
                return Some(v);
            }
        }
    }
    None
}

/// Whether a pid this app spawned is still alive. PROCESS_QUERY_LIMITED_INFORMATION is enough to open
/// it, and `win_ffi::process_alive` is the one place in the crate that opens and closes that handle.
pub fn process_alive(pid: u32) -> bool {
    crate::win_ffi::process_alive(pid)
}

/// The exit status a process this app spawned ended with, as the kernel reports it. `None` while it is
/// still running or when the pid can no longer be opened. A live process answers `STILL_ACTIVE`, which
/// is also a legal exit code, so liveness is checked with [`process_alive`] before this is read.
pub fn process_exit_code(pid: u32) -> Option<u32> {
    #[cfg(windows)]
    {
        let handle = unsafe {
            crate::win_ffi::OpenProcess(crate::win_ffi::PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
        };
        if handle.is_null() {
            return None;
        }
        let mut code: u32 = 0;
        let ok = unsafe { crate::win_ffi::GetExitCodeProcess(handle, &mut code) };
        unsafe {
            crate::win_ffi::CloseHandle(handle);
        }
        if ok == 0 {
            None
        } else {
            Some(code)
        }
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
        None
    }
}

/// An exit status in the two numbers a crash report needs: `exit code -1073740791 (0xC0000409)`. Windows
/// ends a process with an NTSTATUS, whose decimal form is negative while a debugger shows the hex one;
/// showing only the decimal leaves a user reading a number that matches nothing in any documentation.
pub fn exit_words(code: u32) -> String {
    format!("exit code {} (0x{:08X})", code as i32, code)
}

/// The two NTSTATUS values that end an engine launch before a single weight byte is read, and what a
/// person can DO about each. A raw hex number matches nothing in any manual a user can open, so these
/// two are translated; everything else is left alone rather than guessed at.
///
/// * `0xC0000135 STATUS_DLL_NOT_FOUND` - the process image opened and a DLL it imports did not. For an
///   engine binary that is almost always the Microsoft Visual C++ runtime, or the CUDA/cuDNN runtime a
///   GPU build was linked against.
/// * `0xC000001D STATUS_ILLEGAL_INSTRUCTION` - the binary executed an instruction this CPU does not
///   implement: a build compiled for AVX/AVX2/AVX512 running on a processor without it.
/// * `0xC0000142 STATUS_DLL_INIT_FAILED` - the DLL was found and failed to start, the broken-runtime
///   sibling of the missing one.
/// * `0xC000012D STATUS_COMMITMENT_LIMIT` and `0xC0000017 STATUS_NO_MEMORY` - the memory envelope,
///   which is the failure the pre-spawn commit gate exists to refuse in words first.
pub fn crash_words(code: u32) -> Option<&'static str> {
    match code {
        0xC000_0135 => Some(
            "a DLL the engine needs is missing: install the Microsoft Visual C++ redistributable, and for a GPU \
             build the CUDA and cuDNN runtimes it was linked against - or choose a CPU build of the engine",
        ),
        0xC000_001D => Some(
            "this CPU cannot run this engine binary: it executed an instruction set (AVX, AVX2 or AVX512) this \
             processor does not implement, so choose a build of the engine without those instructions",
        ),
        0xC000_0142 => Some(
            "a DLL the engine found failed its own initialisation: the runtime is present but broken, so \
             reinstall the Microsoft Visual C++ redistributable and the CUDA runtimes",
        ),
        0xC000_012D => Some(
            "Windows refused this process its memory commitment: the page file cannot hold the launch, so grow \
             pagefile.sys or lower the resident and context budgets",
        ),
        0xC000_0017 => Some(
            "Windows could not map the engine into memory: the address space this launch asked for is not \
             available, so close what is holding it or lower the budgets",
        ),
        _ => None,
    }
}

/// The exit number written in a crash line: `0xC0000409` reads as 0xC0000409, a bare decimal reads as
/// itself, and a negative decimal is read as the unsigned NTSTATUS it really is. `None` when the text
/// names no number, so a caller never invents one.
pub fn parse_exit_code(text: &str) -> Option<u32> {
    let hex = |chars: &str| -> Option<u32> {
        if chars.is_empty() || chars.len() > 8 {
            return None;
        }
        u32::from_str_radix(chars, 16).ok()
    };
    if let Some(at) = text.find("0x") {
        let rest = &text[at + 2..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
        if let Some(code) = hex(&digits) {
            return Some(code);
        }
    }
    // No hex: the decimal form. A negative one is the NTSTATUS reinterpreted as unsigned. The digits are
    // read whole rather than cut at ten, and a number that does not fit an exit status names nothing:
    // wrapping one into range would put a code in front of a crash report that the machine never wrote.
    let at = text.find("exit code")?;
    let rest = text[at + "exit code".len()..].trim_start();
    let negative = rest.starts_with('-');
    let digits: String = rest.strip_prefix('-').unwrap_or(rest)
        .chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let value: u64 = digits.parse().ok()?;
    if negative {
        // A signed NTSTATUS keeps its magnitude inside the top half of an unsigned word, so a negative
        // number outside that range names nothing.
        if value > (1_i64 << 31) as u64 {
            return None;
        }
        return Some((-(value as i64) as i32) as u32);
    }
    if value > u32::MAX as u64 {
        return None;
    }
    Some(value as u32)
}

/// The line server.py writes the moment the engine child ends: "the engine process ended: exit code ...".
/// The marker stops at the colon, so a record that names no number ("no exit status was recorded") is still
/// found and quoted; only its caller decides there is nothing to read out of it. `None` when the log carries
/// no such line, which is the one case where the child really left no record of its own.
pub fn engine_death_line(log_text: &str) -> Option<String> {
    log_text
        .lines()
        .rev()
        .find(|line| line.contains("the engine process ended:"))
        .map(|line| line.trim().to_string())
}

/// The last `n` non-empty lines of a log, oldest first: what a failure note shows when the child wrote
/// nothing else. A tail is never cut mid-line, so the last line stays readable. The routine itself
/// lives in `units::log_tail`, the one text tail this crate uses.
pub fn log_tail(text: &str, n: usize) -> String {
    crate::units::log_tail(text, n)
}

/// Why a raise ended, in the words the Engine log and the chat plate both show: the worker's own exit
/// number, the engine child's record when it left one, and the last lines it wrote. Never "Stopped".
pub fn death_note(log_text: &str, worker_code: Option<u32>, pid: u32) -> String {
    let mut parts: Vec<String> = Vec::new();
    let record = engine_death_line(log_text);
    // The child's own line carries its number; when the worker left no status of its own, that number
    // is the only one the machine has, and it is read from the log instead of being invented.
    let child_code = record.as_deref().and_then(parse_exit_code);
    match worker_code {
        Some(code) => parts.push(format!("the engine worker (pid {pid}) exited: {}", exit_words(code))),
        None => parts.push(match child_code {
            // The pid this note carries is the worker's, never the child's: the child's number came from
            // its own record in the log, and naming it against a pid nobody owns would blame one process for
            // another's crash.
            Some(code) => format!("the engine worker (pid {pid}) is gone; its child left a record: {}", exit_words(code)),
            None => format!("the engine worker (pid {pid}) is gone"),
        }),
    }
    // A Windows crash status is a cause with a fix attached, not a number to copy into a search box.
    // The two that end a launch before a weight byte is read are a runtime DLL that is not installed
    // (0xC0000135) and an instruction set this CPU does not implement (0xC000001D); a direct
    // llama-server raise has no wrapper and no log line of its own, so its kernel status is often the
    // ONLY evidence the machine left.
    if let Some(words) = worker_code.or(child_code).and_then(crash_words) {
        parts.push(format!("what that number means: {words}"));
    }
    // TDR is read-only diagnostics: a driver reset and an ordinary OOM have different Windows
    // signatures, and a missing registry key must never turn crash reporting into a failure.
    let tdr = crate::win::read_windows_tdr_status();
    parts.push(format!("windows TDR diagnostics: {}", tdr.summary()));
    match record {
        Some(line) => parts.push(format!("the engine's own record: {line}")),
        None => {
            parts.push("the engine wrote no exit record of its own: the system ended it mid-load".to_string());
            // A kill with no record is almost always the machine running out of room while the weights
            // were being read. The stderr tail names the symptom ("0.7 GiB available"); this names the
            // situation and who is standing in it, measured at the moment of the report, so the person
            // reads a cause instead of a wall of engine narration.
            let free = crate::hardware::free_ram_mb();
            let holders = top_memory_processes(3);
            let named = if holders.is_empty() {
                "no single process stands out, so the room is held by the system cache or by a process \
                 this app is not allowed to open"
                    .to_string()
            } else {
                holders
                    .iter()
                    .map(|(n, mb)| format!("{n} {mb} MB"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            parts.push(format!(
                "memory right now: {free} MB free; the largest holders are {named}"
            ));
        }
    }
    let tail = log_tail(log_text, 8);
    if !tail.is_empty() {
        parts.push(format!("the engine log's last lines:\n{tail}"));
    }
    parts.join("\n")
}

/// Append the death record to the Engine log itself, so the terminal and the UI read the same number.
/// Written by the host, not the worker: the worker may be the process that died.
pub fn record_death_in_log(log_path: &Path, note: &str) {
    use std::io::Write;
    let line = format!("[unstrata] {note}\n");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = f.write_all(line.as_bytes());
        let _ = f.flush();
    }
}

/// The engine's own health answer, on 127.0.0.1 and never through a proxy: a system VPN or a proxy
/// entry must not decide whether this machine's own engine is up. `Some((code, words, reason))` when the
/// wrapper answers and its engine child is gone (HTTP 503 saying `engine died`, or naming an exit
/// number), `None` when the port is silent, when the engine is healthy, or when the 503 is warm-up.
pub async fn health_death_on_port(port: u16) -> Option<(u32, String, String)> {
    // A request timeout is not a death: send/JSON errors return None, and only an explicit
    // 503 death body below can classify a crash. Keep this guard independent of UI/metrics polls.
    let _probe_guard = crate::api::try_health_death_probe_guard()?;
    let response = with_local_engine_auth(
        crate::api::loopback_probe_client()
            .get(engine_health_url(port))
            .timeout(Duration::from_millis(1500)),
    )
    .send()
    .await
    .ok()?;
    if response.status().as_u16() != 503 {
        return None;
    }
    let raw = crate::net_guards::bounded_io::read_response_capped(response, 1024 * 1024).await.ok()?;
    let body: Value = serde_json::from_slice(&raw).ok()?;
    death_from_health_body(&body)
}

pub async fn health_death() -> Option<(u32, String, String)> {
    health_death_on_port(engine_port()).await
}

fn engine_health_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/health")
}

/// The worker's 503 body read as a death, or as warm-up. A death is only a death when the worker names
/// one: `status: "engine died"` or an exit number in either form. Every other 503 is the facade
/// answering while the expert cache is still being filled, and reading that as death would mark a
/// loading engine `Failed`. A body naming neither is refused rather than guessed at: a failure note
/// with an invented code is worse than a failure note with no code.
pub(crate) fn death_from_health_body(body: &Value) -> Option<(u32, String, String)> {
    let died_status = body["status"].as_str() == Some("engine died");
    // An exit number the JSON cannot hold in an exit status is not a number this worker wrote, so it does
    // not count as naming one and never gets wrapped into range; the words are read instead.
    let named = body["exitCode"].as_u64().filter(|v| *v <= u32::MAX as u64);
    let words_text = body["exitWords"].as_str().unwrap_or("");
    let named_exit = named.is_some() || parse_exit_code(words_text).is_some();
    if !died_status && !named_exit {
        return None;
    }
    let code = match named {
        Some(v) => v as u32,
        None => parse_exit_code(words_text)?,
    };
    let words = match body["exitWords"].as_str() {
        Some(w) if !w.is_empty() => w.to_string(),
        _ => exit_words(code),
    };
    // The kernel's own crash status gets its sentence, so the plate a person reads names a fix and not
    // only a number they cannot look up.
    let words = match crash_words(code) {
        Some(extra) => format!("{words} - {extra}"),
        None => words,
    };
    let reason = body["reason"].as_str().unwrap_or("").to_string();
    Some((code, words, reason))
}

/// The Engine log the UI's curtain reads: `legacy.exe`'s own stderr, always under this release. A
/// failure note is written here, and read back from here, because this is the file a user is shown.
pub fn engine_log_path(data_dir: &Path) -> PathBuf {
    data_dir.join("sidecar").join("worker.out.log")
}

/// The log the engine of THIS raise writes its own words to. The worker path keeps `legacy.exe`'s
/// stderr in `sidecar\worker.out.log`; a direct `llama-server` raise has no worker and was handed
/// `engine_runtime.log` when it was spawned. A failure note read from the wrong one quotes a file that
/// is empty, or worse the previous engine's, for a crash whose every word is in the other.
pub fn launch_log_path(data_dir: &Path, launcher: &str) -> PathBuf {
    if launcher == "llama-server" {
        data_dir.join("engine_runtime.log")
    } else {
        engine_log_path(data_dir)
    }
}

/// Poll 8080 until the engine accepts, then report Running, with the reason a failure carries. A worker
/// that is gone is a `Failed` with the child's exit number and the tail of its log, recorded in the
/// Engine log before anything is reported; a deadline that expires while the worker is still alive is
/// NOT a failure - the expert cache is still being filled, so the phase stays "Starting".
/// The deadline scales with the shard set (`startup_ready_timeout_secs`): a 111.2 GiB multi-shard
/// load reading from NVMe gets minutes, not a fixed short ceiling that declares a healthy load dead.
/// The poll is 500 ms, and a child that has already exited is reported in the same turn - so an
/// early death is still named in under a second, whatever the ceiling says.
fn record_crash(pid: u32, log_path: &Path) -> String {
    let code = process_exit_code(pid);
    let text = std::fs::read_to_string(log_path).unwrap_or_default();
    let note = death_note(&text, code, pid);
    record_death_in_log(log_path, &note);
    note
}

fn launch_stopped(generation: u64, token: &std::sync::Arc<std::sync::atomic::AtomicBool>) -> bool {
    token.load(Ordering::Acquire) || !super::launch_generation_is_current(generation)
}

pub async fn watch_ready_reason(
    pid: u32,
    port: u16,
    log_path: &Path,
    model_gib: f64,
    launch_generation: u64,
    intentional_stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> (&'static str, String) {
    const POLL: Duration = Duration::from_millis(500);
    // The deadline is a clock, not a count of turns: every turn costs more than the sleep it ends with (the
    // port probe can wait 120 ms and the health probe up to its own timeout), so counting turns would
    // stretch this ceiling by however slow the machine's probes happen to be.
    let deadline = crate::api::now_ms().saturating_add(startup_ready_timeout_secs(model_gib) * 1000);
    while crate::api::now_ms() < deadline {
        if launch_stopped(launch_generation, &intentional_stop) {
            return ("Stopped", String::new());
        }
        if !process_alive(pid) {
            return ("Failed", record_crash(pid, log_path));
        }
        if port_open_async(port).await {
            // Re-check after the await: Stop may have landed while the socket probe was in flight.
            if launch_stopped(launch_generation, &intentional_stop) {
                return ("Stopped", String::new());
            }
            if !process_alive(pid) {
                return ("Failed", record_crash(pid, log_path));
            }
            if super::port_owned_by_pid(pid, port) {
                return ("Running", String::new());
            }
            return (
                "Failed",
                format!("unowned-port: the engine port is occupied by another process; tracked pid {pid} is not the listener"),
            );
        }
        // The wrapper is up but its engine child may already be dead and answering 503: record the
        // child's death before the wrapper is stopped, so the reason survives the wrapper going away.
        let health_death = health_death_on_port(port).await;
        if launch_stopped(launch_generation, &intentional_stop) {
            return ("Stopped", String::new());
        }
        if let Some((_code, words, reason)) = health_death {
            let text = std::fs::read_to_string(log_path).unwrap_or_default();
            let tail = log_tail(&text, 8);
            let mut note = format!("the engine child died while its wrapper still answers 8080: {words}\n{reason}");
            if !tail.is_empty() {
                note.push_str(&format!("\nthe engine log's last lines:\n{tail}"));
            }
            record_death_in_log(log_path, &note);
            return ("Failed", note);
        }
        tokio::time::sleep(POLL).await;
        if launch_stopped(launch_generation, &intentional_stop) {
            return ("Stopped", String::new());
        }
    }
    if launch_stopped(launch_generation, &intentional_stop) {
        return ("Stopped", String::new());
    }
    let port_open = port_open_async(port).await;
    if launch_stopped(launch_generation, &intentional_stop) {
        return ("Stopped", String::new());
    }
    if !process_alive(pid) {
        return ("Failed", record_crash(pid, log_path));
    }
    if port_open && !super::port_owned_by_pid(pid, port) {
        return (
            "Failed",
            format!("unowned-port: the engine port is occupied by another process; tracked pid {pid} is not the listener"),
        );
    }
    if process_alive(pid) {
        ("Starting", String::new())
    } else {
        ("Failed", record_crash(pid, log_path))
    }
}

#[cfg(test)]
mod tests {
    use super::{death_from_health_body, death_note, engine_death_line, exit_words, load_percent_of, parse_exit_code};
    #[cfg(windows)]
    use super::{GetProcessMemoryInfo, ProcessMemoryCounters};

    /// The two numbers a crash report needs are checked through the real pair: what the app writes must
    /// read back as the same status, and a number that cannot be an exit status must name nothing rather
    /// than wrap into one.
    #[test]
    fn an_exit_status_survives_the_trip_through_its_two_numbers() {
        let access_violation = 0xC000_0005u32;
        let written = exit_words(access_violation);
        assert_eq!(parse_exit_code(&written).unwrap_or(0), access_violation,
            "the words this app writes read back as the same status");
        let decimal_form = format!("exit code {} (0x{:08X})", access_violation as i32, access_violation);
        assert_eq!(parse_exit_code(&decimal_form), Some(access_violation),
            "the pair the engine log writes reads as its hex half");
        let too_big = format!("exit code {}", (u32::MAX as u64) + 1);
        assert_eq!(parse_exit_code(&too_big), None, "a number that is not an exit status names nothing");
        let far_negative = format!("exit code -{}", (1_i64 << 31) + 1);
        assert_eq!(parse_exit_code(&far_negative), None, "a negative outside the signed half of a word names nothing");
    }

    /// The child's own record is quoted even when it names no number, and the pid in the note stays with
    /// the process that pid actually belongs to.
    #[test]
    fn a_child_record_that_names_no_number_is_still_quoted() {
        let log = "[legacy] 2026-11-20 07:00:00 the engine process ended: no exit status was recorded\n[legacy] why: the pipe closed";
        assert!(engine_death_line(&log).is_some(), "a record that names no number is still a record");
        let note = death_note(&log, None, 4321u32);
        assert!(note.contains("the engine worker (pid 4321) is gone"), "the pid stays with the worker it belongs to");
        assert!(!note.contains("child (pid "), "no exit number is attributed to a pid nobody owns");
        assert!(note.contains("the engine's own record:"), "the child's line is quoted, not dismissed");
        assert!(!note.contains("wrote no exit record"), "a record that exists is never called missing");
    }

    /// The worker's 503 body is read through the real function: warm-up says nothing about death, and an
    /// exit number too large to be one is refused rather than wrapped.
    #[test]
    fn a_warm_up_503_is_not_a_death_and_an_unreadable_code_is_refused() {
        let warm = serde_json::json!({"status": "loading", "reason": "the expert cache is still being filled"});
        assert!(death_from_health_body(&warm).is_none(), "a 503 while the cache fills says nothing about death");
        let broken = serde_json::json!({"status": "engine died", "exitCode": (u32::MAX as u64) + 1});
        assert!(death_from_health_body(&broken).is_none(), "a code that cannot be an exit status is refused, not wrapped");
        let named = serde_json::json!({"status": "engine died", "exitWords": "exit code -1073741819 (0xC0000005)", "reason": "access violation"});
        let read = death_from_health_body(&named).expect("a body that names a number in words is a death");
        assert_eq!(parse_exit_code(read.1.as_str()), Some(read.0), "the number and the words agree on one status");
    }

    /// The load plate is checked through the real bar: it moves with the bytes the worker named, never
    /// claims a finished read on a stage word alone, and stays at zero before the read has begun.
    #[test]
    fn the_load_bar_moves_on_the_bytes_and_never_starts_before_the_read_does() {
        let weights = 58.0;
        assert_eq!(load_percent_of("", weights), 0u8, "a log that names nothing about a read shows no progress");
        assert_eq!(load_percent_of("[legacy] starting the engine", weights), 0u8,
            "an engine that has only started shows no part of the file read");
        let underway = "[legacy] loading the experts";
        let bar = load_percent_of(underway, weights);
        assert!(bar >= 20 && bar < 48, "an unmeasured read sits on the floor, not on the finished read");
        let third = load_percent_of("[legacy] experts loaded: 19.0 GiB at 6.1 GB/s", weights);
        let whole = load_percent_of("[legacy] experts loaded: 58.0 GiB at 6.1 GB/s", weights);
        assert!(third < whole, "more bytes named is never a lower bar");
        assert_eq!(whole, 48u8, "the file priced against itself ends the read");
    }

    /// BUG-005 regression: the full kernel struct reads a real working set where the four-field
    /// stand-in was refused. The census opens this very process and must come back with bytes -
    /// and the field offsets are pinned here beside the build-time assert, so a future edit that
    /// shifts the layout fails this test with the exact offset that moved.
    #[cfg(target_os = "windows")]
    #[test]
    fn the_kernel_memory_struct_reads_a_real_working_set() {
        // The documented psapi.h offsets, in x64 bytes: cb at 0, PageFaultCount at 4, the first
        // SIZE_T at 8, WorkingSetSize at 16. On x86 the SIZE_T block starts two bytes earlier.
        let x64 = cfg!(target_pointer_width = "64");
        assert_eq!(std::mem::offset_of!(ProcessMemoryCounters, page_fault_count), 4, "PageFaultCount is the second DWORD");
        assert_eq!(std::mem::offset_of!(ProcessMemoryCounters, peak_working_set), 8, "the first SIZE_T field starts at 8");
        assert_eq!(std::mem::offset_of!(ProcessMemoryCounters, working_set), if x64 { 16 } else { 12 }, "WorkingSetSize is the second SIZE_T field");
        assert_eq!(std::mem::size_of::<ProcessMemoryCounters>(), if x64 { 72 } else { 40 }, "the struct is the kernel's own size");
        const PROCESS_QUERY_INFORMATION: u32 = 0x0000_0400;
        const PROCESS_VM_READ: u32 = 0x0000_0010;
        unsafe {
            let handle = crate::win_ffi::OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, std::process::id());
            assert!(!handle.is_null(), "this process opens its own handle");
            let mut counters = ProcessMemoryCounters {
                cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
                page_fault_count: 0,
                peak_working_set: 0,
                working_set: 0,
                quota_peak_paged_pool: 0,
                quota_paged_pool: 0,
                quota_peak_non_paged_pool: 0,
                quota_non_paged_pool: 0,
                pagefile_usage: 0,
                peak_pagefile_usage: 0,
            };
            let ok = GetProcessMemoryInfo(handle, &mut counters);
            crate::win_ffi::CloseHandle(handle);
            assert_ne!(ok, 0, "the full struct is accepted where the short one was refused");
            // A running test process carries real resident bytes - megabytes, never kilobytes. The
            // old shifted layout read QuotaPeakPagedPoolUsage here, a number near zero on most
            // processes; this is the assertion that names the difference.
            assert!(
                counters.working_set >= 1024 * 1024,
                "a live process working set is at least 1 MiB: {} bytes read",
                counters.working_set
            );
            assert!(counters.peak_working_set >= counters.working_set || counters.peak_working_set > 0, "the peak sits beside the current set");
        }
    }

    #[tokio::test]
    async fn w1_2_intentional_stop_generations_and_crash_are_distinguished() {
        let _port_slot = crate::engine::PortSlotGuard::acquire();
        let log_path = std::env::temp_dir().join(format!("unstrata-w1-watch-{}.log", std::process::id()));
        let generation = crate::engine::next_launch_generation();
        let stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let (phase, _) = super::watch_ready_reason(
            u32::MAX,
            0,
            &log_path,
            0.0,
            generation,
            stopped,
        )
        .await;
        assert_eq!(phase, "Stopped", "an intentional Stop never becomes a crash");

        crate::engine::next_launch_generation();
        let old_token = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (phase, _) = super::watch_ready_reason(
            u32::MAX,
            0,
            &log_path,
            0.0,
            generation,
            old_token,
        )
        .await;
        assert_eq!(phase, "Stopped", "an old launch generation stands down without rollback");

        let current = crate::engine::next_launch_generation();
        let crash_token = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (phase, _) = super::watch_ready_reason(
            u32::MAX,
            0,
            &log_path,
            0.0,
            current,
            crash_token,
        )
        .await;
        assert_eq!(phase, "Failed", "a genuine dead child is still a crash");
        let _ = std::fs::remove_file(&log_path);
    }

    #[tokio::test]
    async fn watcher_uses_the_pinned_port_after_global_port_changes() {
        let _port_slot = crate::engine::PortSlotGuard::acquire();
        let pinned = std::net::TcpListener::bind("127.0.0.1:0").expect("pinned listener");
        let pinned_port = pinned.local_addr().expect("pinned address").port();
        let unused = std::net::TcpListener::bind("127.0.0.1:0").expect("unused listener");
        let unused_port = unused.local_addr().expect("unused address").port();
        drop(unused);
        crate::engine::set_engine_port_for_tests(unused_port);
        let generation = crate::engine::next_launch_generation();
        let token = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let log_path = std::env::temp_dir().join(format!("unstrata-pinned-watch-{}.log", std::process::id()));
        let (phase, reason) = super::watch_ready_reason(
            std::process::id(),
            pinned_port,
            &log_path,
            0.0,
            generation,
            token,
        )
        .await;
        assert_eq!(phase, "Running", "the old watcher must probe its pinned port: {reason}");
        drop(pinned);
        let _ = std::fs::remove_file(&log_path);
    }
}

#[cfg(test)]
mod health_url_tests {
    #[test]
    fn health_url_includes_port_colon() {
        assert_eq!(super::engine_health_url(18080), "http://127.0.0.1:18080/health");
    }
}
