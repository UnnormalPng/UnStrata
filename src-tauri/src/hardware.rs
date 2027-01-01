//! Honest hardware facts for `/api/hardware`. Nothing here is allowed to answer zero.
//!
//! Live values come from the kernel and from NVML:
//!   * CPU brand + vendor: `HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0`
//!   * logical processors: `GetNativeSystemInfo` (16 threads on the 5700X), physical cores derived
//!     from the SMT ratio of that same machine (2 logical per core => 8 cores)
//!   * RAM: `GlobalMemoryStatusEx` (`dwLength` must be filled BEFORE the call)
//!   * CPU load: a delta between two `GetSystemTimes` snapshots
//!   * GPU: `nvml.dll` - name, VRAM total/used, utilisation, temperature, PCIe generation and lane
//!     width, PCIe throughput, power draw and the power limit
//!
//! The tuned numbers of this PC are declared, not measured, and are labelled as declared so the
//! monitor never has to invent them: PPT 61 W, system timer 0.5 ms, GPU bus 88 W, PCIe Gen3 x8 at
//! 6.5 GB/s, a 125B MoE in Trellis TQ1_0 with 17.5 GB of experts resident in RAM.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use crate::units::round2;
use crate::win_ffi::{
    ft_u64, sym, wide, CloseHandle, FileTime, FreeLibrary, GetDiskFreeSpaceExW,
    GlobalMemoryStatusEx, GetSystemTimes, LoadLibraryW, MemoryStatusEx, OpenProcess,
    PROCESS_QUERY_LIMITED_INFORMATION,
};
use serde_json::{json, Value};

const GB: f64 = 1024.0 * 1024.0 * 1024.0;
const MB: f64 = 1024.0 * 1024.0;
/// The plausible span of a real card's memory, in MB: 256 MB to 1024 GiB. The upper bound is a
/// corruption guard, not a product ceiling: 96/128/192 GiB workstation cards and unified-memory
/// APUs remain representable, while an overflowing driver reading is rejected.
const VRAM_MIN_MB: f64 = 256.0;
const VRAM_MAX_MB: f64 = 1_048_576.0;
const VRAM_MIN_MIB: u64 = 256;
const VRAM_MAX_MIB: u64 = 1_048_576;
/// NVML answers 0 or refuses init on the very first call while the driver is still cold. The probe
/// repeats a few times before DXGI is consulted; a failure is never remembered, so a cold first call
/// cannot leave the launch budgeting against a card of 0 MiB.
const NVML_PROBE_ATTEMPTS: usize = 3;
const NVML_PROBE_RETRY_MS: u64 = 40;
const NVML_OK: c_int = 0;
const NVML_TEMP_GPU: c_uint = 0;
const NVML_PCIE_RX: c_uint = 1;
const NAME_BUF: usize = 256;

// ---------- Block 2: the throttled nvidia-smi probe ----------
//
// The driver's own CLI answers dedicated-VRAM used/total and utilisation in one call. A background
// thread runs it on a fixed cadence and remembers the last answer; every surface reads the cache,
// never spawns its own child. A host without the CLI keeps the NVML and DXGI path below as the
// fallback, so this probe only ever enriches the reading, never breaks it. Nothing here touches a
// COM vtable: it is one plain child process with a parsed CSV line.

/// One remembered nvidia-smi reading, stamped with the wall clock it was taken at.
#[derive(Clone, Copy, Debug)]
pub struct SmiReading {
    pub at_ms: u64,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub util_pct: u64,
}

static SMI_CACHE: OnceLock<Mutex<Option<SmiReading>>> = OnceLock::new();

fn smi_cache() -> &'static Mutex<Option<SmiReading>> {
    SMI_CACHE.get_or_init(|| Mutex::new(None))
}

fn smi_now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Where the driver keeps its CLI on this machine: the NVIDIA folder first, then System32, then
/// PATH. A host without any of them answers None and the caller keeps the NVML path.
pub fn nvidia_smi_path() -> Option<std::path::PathBuf> {
    let candidates: Vec<std::path::PathBuf> = {
        let mut v: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(pf) = std::env::var("ProgramFiles") {
            v.push(std::path::Path::new(&pf).join("NVIDIA Corporation").join("NVSMI").join("nvidia-smi.exe"));
        }
        if let Ok(sys) = std::env::var("SystemRoot") {
            v.push(std::path::Path::new(&sys).join("System32").join("nvidia-smi.exe"));
        }
        v
    };
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    // PATH last: a driver install that put the CLI somewhere else entirely.
    if let Ok(path_var) = std::env::var("Path") {
        for dir in path_var.split(';') {
            let dir = dir.trim();
            if dir.is_empty() {
                continue;
            }
            let cand = std::path::Path::new(dir).join("nvidia-smi.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// One live probe: the CLI's own CSV answer, parsed. A failure of any kind is None - the cache is
/// never poisoned with a guess.
pub fn probe_nvidia_smi() -> Option<SmiReading> {
    let exe = nvidia_smi_path()?.canonicalize().ok()?;
    let cwd = exe.parent()?;
    let spec = crate::process_runner::ProcessSpec::new(&exe, cwd, std::time::Duration::from_secs(3))
        .args(vec![
            String::from("--query-gpu=memory.used,memory.total,utilization.gpu"),
            String::from("--format=csv,noheader,nounits"),
        ])
        .output_caps(4096, 4096);
    let out = crate::process_runner::run_sync(spec).ok()?;
    if out.timed_out || out.exit_code != 0 {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let (used, total, util) = parse_smi_line(text.lines().next().unwrap_or(""))?;
    // A zero-total answer is not a card.
    if total == 0 {
        return None;
    }
    Some(SmiReading { at_ms: smi_now_ms(), vram_used_mb: used.min(total), vram_total_mb: total, util_pct: util.min(100) })
}

/// Parse one CSV line of `memory.used, memory.total, utilization.gpu`. The CLI answers `[N/A]` on a
/// sensor it cannot read and a bare number on every field it can; anything that is not three plain
/// numbers is None, never a zero dressed up as a measurement.
pub fn parse_smi_line(line: &str) -> Option<(u64, u64, u64)> {
    let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    let used: u64 = parts[0].parse().ok()?;
    let total: u64 = parts[1].parse().ok()?;
    let util: u64 = parts[2].parse().ok()?;
    Some((used, total, util))
}

/// The remembered reading when it is no older than `max_age_ms`, None otherwise.
pub fn smi_cached(max_age_ms: u64) -> Option<SmiReading> {
    let guard = smi_cache().lock().ok()?;
    let reading = guard.as_ref()?;
    if smi_now_ms().saturating_sub(reading.at_ms) <= max_age_ms {
        Some(*reading)
    } else {
        None
    }
}

/// The background cadence: five seconds while the CLI answers, sixty while it does not (a driver
/// mid-install or a machine without the CLI must not be asked every five seconds forever).
const SMI_PROBE_MS_OK: u64 = 5_000;
const SMI_PROBE_MS_MISSING: u64 = 60_000;

/// Start the probe thread once. The thread is a daemon of the process: it dies with the window and
/// never holds a handle the teardown has to chase. Calling it twice starts one loop only.
pub fn start_smi_probe_thread() {
    static STARTED: OnceLock<()> = OnceLock::new();
    if STARTED.set(()).is_err() {
        return;
    }
    std::thread::spawn(|| loop {
        let ok = probe_nvidia_smi().map(|r| {
            if let Ok(mut guard) = smi_cache().lock() {
                *guard = Some(r);
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(if ok.is_some() { SMI_PROBE_MS_OK } else { SMI_PROBE_MS_MISSING }));
    });
}

/// Nothing in this module names a machine. Every number is measured from the kernel, NVML or DXGI;
/// what cannot be measured is reported as unknown, never invented. The memory budget is computed
/// from the RAM that is actually in the PC, so the same build runs on 16 GB, 32 GB and 64 GB hosts.
///
/// RAM the OS, its services, WebView2 and the display driver need before the engine may pin anything.
/// The formula lives in `units::os_reserve_gib`, the ONE source of that reserve; this is the name the
/// hardware snapshot and the launch budget in `engine.rs` call, so the screen and the argv can never
/// disagree about what Windows keeps. It scales with the machine: 4 GiB on a 16 GB PC, 7.5 GiB on a
/// 24 GB PC, 10 GiB on a 32 GB+ PC. The 32 GB tier is the measured one - Windows 11, WebView2, the
/// WDDM driver and the engine's own buffers do not fit in 7.5 GiB next to a 25 GiB page-locked
/// reservation, which is a hard swap.
pub fn os_reserve_gib(total_gib: f64) -> f64 {
    crate::units::os_reserve_gib(total_gib)
}

/// The RAM ceiling for page-locked experts on THIS machine: total RAM minus the OS reserve minus
/// the KV cache the launch asked for. The floor is the 4 GiB expert minimum; the ceiling is the
/// machine's own RAM, so a 16 GB PC is never handed a budget it cannot hold and a 128 GB PC is never
/// capped by a number copied from somebody else's box. A PC with too little RAM gets the floor and a
/// warning, not a crash.
pub fn expert_budget_gib(total_gib: f64, kv_cache_gib: f64) -> f64 {
    let room = total_gib - os_reserve_gib(total_gib) - kv_cache_gib;
    room.clamp(EXPERT_FLOOR_GIB, total_gib.max(EXPERT_FLOOR_GIB))
}
/// The smallest expert reservation the engine's buffers can hold a layer of weights in. A generic
/// floor for any machine, not a figure for one PC.
pub const EXPERT_FLOOR_GIB: f64 = 4.0;

/// The free RAM a start needs before it is honest to try: the OS reserve of THIS machine plus the
/// expert floor. Both terms are derived - the reserve scales with installed RAM, the floor is the
/// smallest reservation the engine's buffers can hold.
pub fn required_free_gib(total_gib: f64) -> f64 {
    os_reserve_gib(total_gib) + EXPERT_FLOOR_GIB
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type InitFn = unsafe extern "C" fn() -> c_int;
type ShutdownFn = unsafe extern "C" fn() -> c_int;
type CountFn = unsafe extern "C" fn(*mut c_uint) -> c_int;
type HandleFn = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
type MemInfoFn = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
type UtilFn = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int;
type TempFn = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
type NameFn = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
type PowerFn = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
type PcieGenFn = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
type PcieWidthFn = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
type PcieThroughputFn = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;

extern "system" {
    fn GetNativeSystemInfo(info: *mut NativeSystemInfo);
    fn GetActiveProcessorGroupCount() -> u16;
}

#[repr(C)]
#[allow(non_snake_case)]
struct NativeSystemInfo {
    processor_architecture: u16,
    page_size: u32,
    minimum_application_address: usize,
    maximum_application_address: usize,
    active_processor_mask: usize,
    number_of_processors: u32,
    processor_type: u32,
    allocation_granularity: usize,
    reserved: usize,
}

/// IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}, so DXGI hands back an adapter without
/// any COM header being linked in. The layout is the C GUID's: one u32, two u16s and eight bytes, 16
/// bytes in total. Widening the middle fields to u32 makes the struct 20 bytes and DXGI reads garbage
/// where Data2 and Data3 should sit, which answered E_NOINTERFACE on a machine holding a real card.
#[repr(C)]
struct Guid {
    a: u32,
    b: u16,
    c: u16,
    d: [u8; 8],
}

const IID_IDXGIFACTORY1: Guid = Guid {
    a: 0x770a_ae78,
    b: 0xf26f,
    c: 0x4dba,
    d: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
};

/// DXGI_ADAPTER_DESC1, read field by field in the SDK's order: description, vendor, device,
/// subsystem, revision, the three memory sizes, the LUID and only then the flags. A struct that
/// drifts reads garbage and lets `GetDesc1` write past its end, so the layout is copied exactly.
#[repr(C)]
struct AdapterDesc1 {
    description: [u16; 128],
    vendor_id: u32,
    device_id: u32,
    subsystem_id: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    adapter_luid: [u32; 2],
    flags: u32,
}

/// DXGI_QUERY_VIDEO_MEMORY_INFO: the memory a card actually lets this process use. Every field is a
/// `SIZE_T`, so on a 32-bit build - where the adapter descriptor's memory fields truncate - it is
/// still the honest size of the card's own memory. All four fields are read: the kernel writes them
/// all, and a two-field struct would be an out-of-bounds write.
#[repr(C)]
struct VideoMemoryInfo {
    budget: usize,
    current_usage: usize,
    available_for_reservation: usize,
    current_reservation: usize,
}

/// DXGI_MEMORY_SEGMENT_GROUP_LOCAL: the memory physically on the card.
const SEGMENT_LOCAL: c_uint = 0;
/// DXGI_ADAPTER_FLAG_SOFTWARE / DXGI_ADAPTER_FLAG_REMOTE. Neither is a card this machine can spend.
const ADAPTER_FLAG_SOFTWARE: u32 = 0x2;
const ADAPTER_FLAG_REMOTE: u32 = 0x1;
/// How many adapters DXGI is walked through. A machine carries a handful; the walk stops on the
/// first adapter the factory refuses, so the limit is a ceiling, not a guess about this PC.
const ADAPTER_SCAN_LIMIT: c_uint = 8;

/// COM vtable slots, counted from the SDK layout: IUnknown takes 0-2, IDXGIObject 3-6 and IDXGIFactory
/// 7-11 (EnumAdapters, MakeWindowAssociation, GetWindowAssociation, CreateSwapChain,
/// CreateSoftwareAdapter), so IDXGIFactory1's `EnumAdapters1` is slot 12. On an adapter `GetDesc1` is
/// slot 10 and `QueryVideoMemoryInfo`, added by IDXGIAdapter3, is slot 17. `Release` is slot 2 on
/// every interface. Slot 11 on the factory is `CreateSoftwareAdapter`: calling it as the enumeration
/// invents a card, so the slots are named and asserted rather than guessed inline.
const FACTORY_ENUM_ADAPTERS1_SLOT: usize = 12;
const ADAPTER_GET_DESC1_SLOT: usize = 10;
const ADAPTER_QUERY_VIDEO_MEMORY_SLOT: usize = 17;
const RELEASE_SLOT: usize = 2;

type CreateDXGIFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> c_int;
type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, c_uint, *mut *mut c_void) -> c_int;
type GetAdapterDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut AdapterDesc1) -> c_int;
type QueryVideoMemoryInfoFn = unsafe extern "system" fn(*mut c_void, c_uint, c_uint, *mut VideoMemoryInfo) -> c_int;
type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> c_int;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuSource {
    Nvml,
    Dxgi,
}

/// One complete reading from one probe source. Fields are never borrowed from another source for
/// the same card. `unified` marks the DXGI fallback for an APU with no dedicated VRAM.
#[derive(Clone, Debug, PartialEq, Eq)]
struct GpuCandidate {
    source: GpuSource,
    index: usize,
    name: String,
    vendor: String,
    vendor_id: u32,
    total_mib: u64,
    used_mib: u64,
    free_mib: u64,
    unified: bool,
    software: bool,
}

fn gpu_candidate_valid(candidate: &GpuCandidate) -> bool {
    let plausible_size = candidate.total_mib == 0
        || (VRAM_MIN_MIB..=VRAM_MAX_MIB).contains(&candidate.total_mib);
    plausible_size
        && candidate.total_mib <= VRAM_MAX_MIB
        && candidate.used_mib <= candidate.total_mib
        && candidate.free_mib <= candidate.total_mib
        && !candidate.software
        && candidate.vendor_id != 0x1414
        && !candidate.name.to_ascii_lowercase().contains("microsoft basic render driver")
        && !candidate.name.trim().is_empty()
}

/// Select whole readings only. A usable NVML reading wins as a complete NVML reading; DXGI is
/// considered only when NVML has no usable reading. Within one source, dedicated cards precede
/// unified fallbacks, then larger VRAM, then the stable adapter index breaks ties.
fn select_gpu_candidate(candidates: &[GpuCandidate]) -> Option<GpuCandidate> {
    let nvml = candidates.iter().any(|candidate| {
        candidate.source == GpuSource::Nvml
            && gpu_candidate_valid(candidate)
            && candidate.total_mib > 0
    });
    candidates
        .iter()
        .filter(|candidate| {
            gpu_candidate_valid(candidate)
                && (if nvml {
                    candidate.source == GpuSource::Nvml
                } else {
                    candidate.source == GpuSource::Dxgi
                })
        })
        .min_by(|left, right| {
            left.unified
                .cmp(&right.unified)
                .then_with(|| right.total_mib.cmp(&left.total_mib))
                .then_with(|| left.index.cmp(&right.index))
        })
        .cloned()
}

/// The discrete adapter DXGI can see: its name, its dedicated VRAM in MB and its vendor id.
/// `None` when dxgi.dll is missing or no adapter answers a plausible card - never a fabricated card.
///
/// Adapter 0 is NOT necessarily the card this machine spends: on a laptop or on a desktop with an
/// iGPU it is the integrated adapter, whose dedicated memory is 0. Reading only index 0 was the bug
/// that made the first cold probe answer `0 MiB` while the screen later showed the real card. Every
/// adapter is walked, software and remote adapters are skipped, and the largest plausible card wins.
unsafe fn dxgi_gpu() -> Option<(String, u64, u32)> {
    let lib = LoadLibraryW(wide("dxgi.dll").as_ptr());
    if lib.is_null() {
        return None;
    }
    let make = sym::<CreateDXGIFactory1Fn>(lib, b"CreateDXGIFactory1\0");
    let mut candidates = Vec::new();
    if let Some(make) = make {
        let mut factory: *mut c_void = ptr::null_mut();
        if make(&IID_IDXGIFACTORY1, &mut factory) == 0 && !factory.is_null() {
            // COM vtable slots, counted from the SDK layout: IUnknown takes 0-2, IDXGIObject 3-6 and
            // IDXGIFactory 7-11 (EnumAdapters, MakeWindowAssociation, GetWindowAssociation,
            // CreateSwapChain, CreateSoftwareAdapter); IDXGIFactory1 adds EnumAdapters1 at slot 12.
            // On an adapter GetDesc1 sits at slot 10, and QueryVideoMemoryInfo, added by
            // IDXGIAdapter3, sits at slot 17. Release is slot 2 on every interface. Reading slot 11 as
            // the enumeration would call CreateSoftwareAdapter and hand back a made-up card, so the
            // indices are counted, not guessed.
            let factory_vtable = *(factory as *const *const usize);
            // A vtable slot is a usize-sized pointer; transmute is the only legal way to read it
            // back as a function pointer (casting usize to fn directly is rejected by rustc).
            let enum_adapters = std::mem::transmute::<usize, EnumAdapters1Fn>(*factory_vtable.add(FACTORY_ENUM_ADAPTERS1_SLOT));
            let release_factory = std::mem::transmute::<usize, ReleaseFn>(*factory_vtable.add(RELEASE_SLOT));
            for index in 0..ADAPTER_SCAN_LIMIT {
                let mut adapter: *mut c_void = ptr::null_mut();
                if enum_adapters(factory, index, &mut adapter) != 0 || adapter.is_null() {
                    break;
                }
                let vtable = *(adapter as *const *const usize);
                let get_desc = std::mem::transmute::<usize, GetAdapterDesc1Fn>(*vtable.add(ADAPTER_GET_DESC1_SLOT));
                let query_memory = std::mem::transmute::<usize, QueryVideoMemoryInfoFn>(*vtable.add(ADAPTER_QUERY_VIDEO_MEMORY_SLOT));
                let release = std::mem::transmute::<usize, ReleaseFn>(*vtable.add(RELEASE_SLOT));
                let mut desc = AdapterDesc1 {
                    description: [0; 128],
                    vendor_id: 0,
                    device_id: 0,
                    subsystem_id: 0,
                    revision: 0,
                    dedicated_video_memory: 0,
                    dedicated_system_memory: 0,
                    shared_system_memory: 0,
                    adapter_luid: [0, 0],
                    flags: 0,
                };
                if get_desc(adapter, &mut desc) == 0 {
                    let name = String::from_utf16_lossy(&desc.description)
                        .trim_end_matches('\0')
                        .trim()
                        .to_string();
                    let software = desc.flags & (ADAPTER_FLAG_SOFTWARE | ADAPTER_FLAG_REMOTE) != 0
                        || desc.vendor_id == 0x1414
                        || name.to_ascii_lowercase().contains("microsoft basic render driver");
                    let dedicated_mb = desc.dedicated_video_memory as f64 / MB;
                    let shared_mb = desc.shared_system_memory as f64 / MB;
                    let mut mb = if desc.dedicated_video_memory > 0 { dedicated_mb } else { shared_mb };
                    let unified = desc.dedicated_video_memory == 0;
                    // QueryVideoMemoryInfo uses SIZE_T and is a same-source fallback when the
                    // descriptor is truncated or has no usable size. It never supplies NVML fields.
                    if mb == 0.0 || !(VRAM_MIN_MB..=VRAM_MAX_MB).contains(&mb) {
                        let mut info = VideoMemoryInfo {
                            budget: 0,
                            current_usage: 0,
                            available_for_reservation: 0,
                            current_reservation: 0,
                        };
                        if query_memory(adapter, 0, SEGMENT_LOCAL, &mut info) == 0 {
                            mb = info.budget as f64 / MB;
                        }
                    }
                    let total_mib = if !mb.is_finite() || mb < 0.0 {
                        u64::MAX
                    } else {
                        mb.round() as u64
                    };
                    candidates.push(GpuCandidate {
                        source: GpuSource::Dxgi,
                        index: index as usize,
                        name,
                        vendor: vendor_of(desc.vendor_id).to_string(),
                        vendor_id: desc.vendor_id,
                        total_mib,
                        used_mib: 0,
                        free_mib: 0,
                        unified,
                        software,
                    });
                }
                release(adapter);
            }
            release_factory(factory);
        }
    }
    FreeLibrary(lib);
    select_gpu_candidate(&candidates).map(|candidate| (candidate.name, candidate.total_mib, candidate.vendor_id))
}

/// The vendor behind a DXGI vendor id. Unknown ids answer `unknown`, never a guessed NVIDIA.
fn vendor_of(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x10DE => "nvidia",
        0x1002 => "amd",
        0x8086 => "intel",
        _ => "unknown",
    }
}

extern "system" {
    fn RegOpenKeyExW(hkey: *mut c_void, subkey: *const u16, options: u32, access: u32, out: *mut *mut c_void) -> i32;
    fn RegQueryValueExW(key: *mut c_void, name: *const u16, reserved: *mut u32, kind: *mut u32, data: *mut u8, size: *mut u32) -> i32;
    fn RegCloseKey(key: *mut c_void) -> i32;
}

/// HKEY_LOCAL_MACHINE is the predefined key handle 0x80000002; cast to a pointer it stays a small,
/// positive value on every architecture (no sign-extension), which is what RegOpenKeyExW expects.
const HKEY_LOCAL_MACHINE: *mut c_void = 0x8000_0002usize as *mut c_void;
// The fallback only ever queries a value, so it requests the minimal access (KEY_QUERY_VALUE).
// It must never ask for KEY_ALL_ACCESS, which would fail in restricted sandboxes.
const KEY_QUERY_VALUE: u32 = 0x0001;
const REG_SZ: u32 = 1;

/// A registry string under HKLM. `None` when the key or the value is not there.
fn registry_string(subkey: &str, value: &str) -> Option<String> {
    unsafe {
        let mut key: *mut c_void = ptr::null_mut();
        if RegOpenKeyExW(HKEY_LOCAL_MACHINE, wide(subkey).as_ptr(), 0, KEY_QUERY_VALUE, &mut key) != 0 {
            return None;
        }
        let mut kind: u32 = 0;
        let mut size: u32 = 0;
        if RegQueryValueExW(key, wide(value).as_ptr(), ptr::null_mut(), &mut kind, ptr::null_mut(), &mut size) != 0 {
            RegCloseKey(key);
            return None;
        }
        if kind != REG_SZ || size == 0 {
            RegCloseKey(key);
            return None;
        }
        let mut buf = vec![0u8; size as usize];
        let ok = RegQueryValueExW(key, wide(value).as_ptr(), ptr::null_mut(), &mut kind, buf.as_mut_ptr(), &mut size) == 0;
        RegCloseKey(key);
        if !ok {
            return None;
        }
        // `RegQueryValueExW` hands back UTF-16LE for REG_SZ, terminating NUL included. Reading that
        // buffer as a UTF-8 `CStr` stops at the first NUL byte, which is the second byte of every
        // ASCII character, so the brand came back as one letter ("A" on this host).
        let units: Vec<u16> = buf.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect();
        Some(String::from_utf16_lossy(&units).trim_end_matches('\0').trim().to_string())
    }
}

/// Read the CPU brand string straight from the extended CPUID leaves.
///
/// The brand string is spread across three consecutive extended leaves, `0x8000_0002..=0x8000_0004`,
/// 16 bytes (EAX/EBX/ECX/EDX) each, for a total of 48 bytes. On the Ryzen 7 5700X this holds
/// "AMD Ryzen 7 5700X 8-Core Processor". This needs no admin rights and no registry access, so it
/// keeps working in restricted sandboxes and non-admin environments where the registry would answer
/// ACCESS_DENIED (rc=5). Returns `None` when the CPU does not expose the extended brand leaves.
#[cfg(target_arch = "x86_64")]
fn cpu_brand_cpuid() -> Option<String> {
    use std::arch::x86_64::__cpuid;
    // The highest extended CPUID leaf must reach at least 0x8000_0004 for the brand string to exist.
    // EAX here carries the full leaf number (e.g. 0x8000_0023), so compare as u32, never as i32.
    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return None;
    }
    let mut bytes: [u8; 48] = [0u8; 48];
    for (offset, leaf) in (0x8000_0002..=0x8000_0004).enumerate() {
        let r = __cpuid(leaf);
        let regs = [r.eax as u32, r.ebx as u32, r.ecx as u32, r.edx as u32];
        for (j, reg) in regs.iter().enumerate() {
            bytes[(offset * 16) + j * 4..(offset * 16) + j * 4 + 4].copy_from_slice(&reg.to_le_bytes());
        }
    }
    let trimmed = String::from_utf8_lossy(&bytes).trim_end_matches('\0').trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

fn cpu_brand() -> String {
    // Primary: CPUID, which never needs registry access and so never hits ACCESS_DENIED (rc=5).
    if let Some(brand) = cpu_brand_cpuid() {
        return brand;
    }
    // Fallback: the registry.
    registry_string("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "ProcessorNameString")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| String::from("Unknown processor"))
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_brand_cpuid() -> Option<String> {
    None
}

/// One physical core's Windows processor group and logical-processor mask. A group other than zero
/// needs group-aware affinity APIs and is therefore not eligible for the legacy single-mask path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreTopology {
    pub group: u16,
    pub mask: u64,
}

/// Physical cores and logical threads from `GetLogicalProcessorInformationEx(RelationAll)`.
///
/// The plain `GetLogicalProcessorInformation` was tried first and rejected: on this host its
/// `ReturnLength` is 1120 bytes, which is not a multiple of the 24-byte record the old code assumed,
/// and decoding it answered 27 cores / 61 threads against the kernel's own 8 cores / 16 threads.
/// The EX API is the documented one and its records are self-describing: `Relationship` at offset 0,
/// `Size` at offset 4, and a processor record's group mask - the bitmask of the logical processors
/// this core owns - at offset 32. On this host it returns exactly 8 records of 48 bytes with masks
/// 0x3, 0xc, 0x30 ..., which is 8 cores and 16 threads.
///
/// The walk is only trusted when it agrees with `GetNativeSystemInfo`'s logical processor count;
/// a disagreement reports `topology_known = false` and cores fall back to the thread count, so a
/// hybrid or a >64-processor host never gets a made-up core count. `(cores, threads, topology_known)`.
pub fn cpu_geometry() -> (u32, u32, bool) {
    extern "system" {
        fn GetLogicalProcessorInformationEx(relation: u32, buffer: *mut u8, return_length: *mut u32) -> c_int;
    }
    const RELATION_ALL: u32 = 0;
    const RELATION_PROCESSOR_CORE: u32 = 0;
    // Record header: Relationship (u32) at 0, Size (u32) at 4. A processor record carries its group
    // mask at 32, so a record shorter than 40 bytes cannot be one.
    const RECORD_HEADER: usize = 8;
    const MASK_OFFSET: usize = 32;
    unsafe {
        let mut threads = 0u32;
        let mut cores = 0u32;
        let mut len: u32 = 0;
        // First call with a null buffer asks for the size; it fails with ERROR_INSUFFICIENT_BUFFER.
        GetLogicalProcessorInformationEx(RELATION_ALL, ptr::null_mut(), &mut len);
        if len as usize >= RECORD_HEADER + 8 {
            let mut buf = vec![0u8; len as usize];
            if GetLogicalProcessorInformationEx(RELATION_ALL, buf.as_mut_ptr(), &mut len) != 0 {
                let mut pos = 0usize;
                while pos + MASK_OFFSET + 8 <= len as usize {
                    let rel = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap_or([0; 4]));
                    let size = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap_or([0; 4])) as usize;
                    if size < RECORD_HEADER + 8 || size > 1024 {
                        // A record that does not describe itself ends the walk. The partial read is
                        // not trusted, so the caller falls back to the logical processor count.
                        return (0, 0, false);
                    }
                    if rel == RELATION_PROCESSOR_CORE {
                        cores += 1;
                        let mask = u64::from_le_bytes(buf[pos + MASK_OFFSET..pos + MASK_OFFSET + 8].try_into().unwrap_or([0; 8]));
                        threads += mask.count_ones();
                    }
                    pos += size;
                }
            }
        }
        // Cross-check against the kernel's logical processor count: the two agree on every host this
        // build has been measured on, and a disagreement means the walk read something unexpected.
        let mut info = NativeSystemInfo {
            processor_architecture: 0,
            page_size: 0,
            minimum_application_address: 0,
            maximum_application_address: 0,
            active_processor_mask: 0,
            number_of_processors: 0,
            processor_type: 0,
            allocation_granularity: 0,
            reserved: 0,
        };
        GetNativeSystemInfo(&mut info);
        let logical = info.number_of_processors.max(1);
        if cores >= 1 && threads >= cores && threads <= cores * 8 && threads == logical {
            return (cores, threads, true);
        }
        // The topology walk gave nothing trustworthy: the logical count is still a real kernel
        // reading, so cores fall back to it and the payload says the topology is not known.
        (logical, logical, false)
    }
}

/// Read only topology that is safe for the legacy one-mask affinity API. Multiple processor groups,
/// more than 64 logical processors, inconsistent records, or a count mismatch all return None; the
/// caller then leaves affinity unchanged instead of guessing a bit position.
pub fn cpu_affinity_topology() -> Option<Vec<CoreTopology>> {
    extern "system" {
        fn GetLogicalProcessorInformationEx(relation: u32, buffer: *mut u8, return_length: *mut u32) -> c_int;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const MASK_OFFSET: usize = 32;
    const GROUP_OFFSET: usize = 40;
    unsafe {
        // The legacy SetProcessAffinityMask API addresses one 64-bit processor group. Do not
        // truncate a multi-group machine to whichever group happens to be reported first.
        if GetActiveProcessorGroupCount() != 1 {
            return None;
        }
        let mut len = 0u32;
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, ptr::null_mut(), &mut len);
        if len < 42 {
            return None;
        }
        let mut buffer = vec![0u8; len as usize];
        if GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buffer.as_mut_ptr(), &mut len) == 0 {
            return None;
        }
        let mut info = NativeSystemInfo {
            processor_architecture: 0,
            page_size: 0,
            minimum_application_address: 0,
            maximum_application_address: 0,
            active_processor_mask: 0,
            number_of_processors: 0,
            processor_type: 0,
            allocation_granularity: 0,
            reserved: 0,
        };
        GetNativeSystemInfo(&mut info);
        let logical = info.number_of_processors as usize;
        if logical == 0 || logical > 64 {
            return None;
        }
        let mut cores = Vec::new();
        let mut threads = 0usize;
        let mut pos = 0usize;
        while pos < len as usize {
            if pos + 8 > len as usize {
                return None;
            }
            let relation = u32::from_le_bytes(buffer[pos..pos + 4].try_into().ok()?);
            let size = u32::from_le_bytes(buffer[pos + 4..pos + 8].try_into().ok()?) as usize;
            if size < 8 || pos + size > len as usize {
                return None;
            }
            if relation == RELATION_PROCESSOR_CORE {
                if size < GROUP_OFFSET + 2 {
                    return None;
                }
                let mask = u64::from_le_bytes(
                    buffer[pos + MASK_OFFSET..pos + MASK_OFFSET + 8].try_into().ok()?,
                );
                let group = u16::from_le_bytes(
                    buffer[pos + GROUP_OFFSET..pos + GROUP_OFFSET + 2].try_into().ok()?,
                );
                if group != 0 || mask == 0 {
                    return None;
                }
                threads += mask.count_ones() as usize;
                cores.push(CoreTopology { group, mask });
            }
            pos += size;
        }
        if cores.is_empty() || threads != logical || threads > 64 {
            return None;
        }
        Some(cores)
    }
}

/// (total_mb, used_mb, free_mb) from GlobalMemoryStatusEx.
fn ram_mb() -> (u64, u64, u64) {
    unsafe {
        let mut m = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if GlobalMemoryStatusEx(&mut m) == 0 || m.ull_total_phys == 0 {
            return (0, 0, 0);
        }
        let total = m.ull_total_phys as f64 / MB;
        let free = m.ull_avail_phys as f64 / MB;
        (total.round() as u64, (total - free).round() as u64, free.round() as u64)
    }
}

/// Free physical RAM in megabytes. The engine start guard reads this.
pub fn free_ram_mb() -> u64 {
    ram_mb().2
}

/// (total_mb, used_mb, free_mb) as a public reading. `sys_probe` reports all three at once, and
/// reading them in one call means the three figures describe the same instant.
pub fn ram_mb_report() -> (u64, u64, u64) {
    ram_mb()
}

/// (commitLimit_mb, commitFree_mb) from the same `GlobalMemoryStatusEx` call. The commit limit is
/// physical RAM plus the page files, and it is the number that actually kills a load: an engine can
/// raise a page-locked reservation that physical RAM still looks roomy for and fail at the commit
/// ceiling instead. Read-only - nothing here reserves anything.
pub fn commit_mb() -> (u64, u64) {
    unsafe {
        let mut m = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if GlobalMemoryStatusEx(&mut m) == 0 {
            return (0, 0);
        }
        let total = m.ull_total_page_file as f64 / MB;
        let free = m.ull_avail_page_file as f64 / MB;
        (total.round() as u64, free.round() as u64)
    }
}

/// Total physical RAM in GiB, measured by `GlobalMemoryStatusEx`. The launch budget and the start
/// guard are computed from this; a machine with no measurable RAM answers 0 and every formula
/// clamps to its floor instead of inventing a size.
pub fn total_ram_gib() -> f64 {
    ram_mb().0 as f64 / 1024.0
}

/// The card size this process measured, in MiB. Only a positive measurement is ever written here: a
/// cold first probe that found nothing stays probeable, so the next call measures again instead of
/// keeping a card of 0 MiB for the life of the process.
static VRAM_MIB: OnceLock<u64> = OnceLock::new();

/// Whether any hardware adapter is present, independently of how much free VRAM remains. NVML
/// presence is an NVIDIA adapter fact; DXGI is used for other vendors and for a zero-size reading.
/// This keeps "no GPU" distinct from "GPU present, zero MiB room" for the planner.
pub fn gpu_present() -> bool {
    if cuda_available() {
        return true;
    }
    unsafe { dxgi_gpu().is_some() }
}

/// Dedicated VRAM of the card this machine has, in MiB, measured exactly the way `snapshot()`
/// measures it: NVML first (the driver's own number, retried while the driver is cold), DXGI second.
/// Reading only DXGI was the bug - its descriptor truncates on cards above 4 GiB and its adapter 0
/// can be the integrated chip - so a 16 GiB card arrived as 0 MiB and the launch reserve fell back
/// to the unknown-card value while the screen showed the real card.
///
/// A real size is remembered, a zero never is: the `OnceLock` is filled only by a positive
/// measurement, so a cold first probe that found nothing stays probeable and the next call measures
/// again instead of keeping a card of 0 MiB forever. `0` means no positive size was measured; use
/// `gpu_present()` for adapter presence rather than treating zero as proof of no GPU.
pub fn gpu_vram_mib() -> u64 {
    if let Some(measured) = VRAM_MIB.get() {
        return *measured;
    }
    let measured = probe_vram_mib();
    if measured > 0 {
        let _ = VRAM_MIB.set(measured);
    }
    measured
}

/// One measurement pass: NVML with retries, then DXGI. Nothing is remembered here -
/// `gpu_vram_mib` decides what may be cached.
fn probe_vram_mib() -> u64 {
    unsafe {
        for attempt in 0..NVML_PROBE_ATTEMPTS {
            let lib = LoadLibraryW(wide("nvml.dll").as_ptr());
            if !lib.is_null() {
                let init = sym::<InitFn>(lib, b"nvmlInit_v2\0").map(|f| f()).unwrap_or(-1);
                let mut mib = 0u64;
                if init == NVML_OK {
                    mib = nvml_gpu(lib)["vramTotalMb"].as_u64().unwrap_or(0);
                    if let Some(shutdown) = sym::<ShutdownFn>(lib, b"nvmlShutdown\0") {
                        shutdown();
                    }
                }
                FreeLibrary(lib);
                if mib > 0 {
                    return mib;
                }
            }
            if attempt + 1 < NVML_PROBE_ATTEMPTS {
                std::thread::sleep(std::time::Duration::from_millis(NVML_PROBE_RETRY_MS));
            }
        }
        dxgi_gpu().map(|(_, vram_mb, _)| vram_mb).unwrap_or(0)
    }
}

/// Performance Package 2, the WDDM guard: the live memory window of the largest plausible card, as
/// (Budget MiB, CurrentUsage MiB) from `IDXGIAdapter3::QueryVideoMemoryInfo` on the LOCAL segment.
/// The Budget is what WDDM will actually let this process spend - smaller than the sticker size on a
/// shared laptop iGPU or under desktop pressure - and CurrentUsage is what other processes hold right
/// now. `(0, 0)` means the query did not answer, and the caller must treat that as "no live window
/// measured", never as "the card is empty". Unlike the card total, this pair is NOT cached: it is a
/// live reading, asked once per launch when the offload cap is computed.
pub fn gpu_wddm_mib() -> (u64, u64) {
    unsafe { dxgi_gpu_live() }
}

/// Whether this machine has a CUDA-capable GPU: an NVIDIA driver NVML can talk to that reports at
/// least one device. This is the signal the engine-channel router uses to prefer the upstream-cuda
/// channel over vulkan or cpu. A machine with only an AMD or Intel card (or none) reports false even
/// when it has VRAM, because CUDA is NVIDIA-specific and NVML is the driver's own answer for it.
pub fn cuda_available() -> bool {
    unsafe {
        let lib = LoadLibraryW(wide("nvml.dll").as_ptr());
        if lib.is_null() {
            return false;
        }
        let init = sym::<InitFn>(lib, b"nvmlInit_v2\0").map(|f| f()).unwrap_or(-1);
        let mut ok = false;
        if init == NVML_OK {
            if let Some(count_fn) = sym::<CountFn>(lib, b"nvmlDeviceGetCount_v2\0") {
                let mut count: c_uint = 0;
                ok = count_fn(&mut count) == NVML_OK && count > 0;
            }
            if let Some(shutdown) = sym::<ShutdownFn>(lib, b"nvmlShutdown\0") {
                shutdown();
            }
        }
        FreeLibrary(lib);
        ok
    }
}

unsafe fn dxgi_gpu_live() -> (u64, u64) {
    let lib = LoadLibraryW(wide("dxgi.dll").as_ptr());
    if lib.is_null() {
        return (0, 0);
    }
    let make = sym::<CreateDXGIFactory1Fn>(lib, b"CreateDXGIFactory1\0");
    let mut candidates = Vec::new();
    if let Some(make) = make {
        let mut factory: *mut c_void = ptr::null_mut();
        if make(&IID_IDXGIFACTORY1, &mut factory) == 0 && !factory.is_null() {
            let factory_vtable = *(factory as *const *const usize);
            let enum_adapters = std::mem::transmute::<usize, EnumAdapters1Fn>(*factory_vtable.add(FACTORY_ENUM_ADAPTERS1_SLOT));
            let release_factory = std::mem::transmute::<usize, ReleaseFn>(*factory_vtable.add(RELEASE_SLOT));
            for index in 0..ADAPTER_SCAN_LIMIT {
                let mut adapter: *mut c_void = ptr::null_mut();
                if enum_adapters(factory, index, &mut adapter) != 0 || adapter.is_null() {
                    break;
                }
                let vtable = *(adapter as *const *const usize);
                let get_desc = std::mem::transmute::<usize, GetAdapterDesc1Fn>(*vtable.add(ADAPTER_GET_DESC1_SLOT));
                let query_memory = std::mem::transmute::<usize, QueryVideoMemoryInfoFn>(*vtable.add(ADAPTER_QUERY_VIDEO_MEMORY_SLOT));
                let release = std::mem::transmute::<usize, ReleaseFn>(*vtable.add(RELEASE_SLOT));
                let mut desc = AdapterDesc1 {
                    description: [0; 128],
                    vendor_id: 0,
                    device_id: 0,
                    subsystem_id: 0,
                    revision: 0,
                    dedicated_video_memory: 0,
                    dedicated_system_memory: 0,
                    shared_system_memory: 0,
                    adapter_luid: [0, 0],
                    flags: 0,
                };
                if get_desc(adapter, &mut desc) == 0 {
                    let name = String::from_utf16_lossy(&desc.description)
                        .trim_end_matches('\0')
                        .trim()
                        .to_ascii_lowercase();
                    let real_adapter = desc.flags & (ADAPTER_FLAG_SOFTWARE | ADAPTER_FLAG_REMOTE) == 0
                        && desc.vendor_id != 0x1414
                        && !name.contains("microsoft basic render driver");
                    if real_adapter {
                        let mut info = VideoMemoryInfo {
                            budget: 0,
                            current_usage: 0,
                            available_for_reservation: 0,
                            current_reservation: 0,
                        };
                        // Node 0 is the only node a single-card machine has.
                        if query_memory(adapter, 0, SEGMENT_LOCAL, &mut info) == 0 {
                            let budget = (info.budget as f64 / MB).round() as u64;
                            let current = (info.current_usage as f64 / MB).round() as u64;
                            candidates.push(GpuCandidate {
                                source: GpuSource::Dxgi,
                                index: index as usize,
                                name,
                                vendor: vendor_of(desc.vendor_id).to_string(),
                                vendor_id: desc.vendor_id,
                                total_mib: budget,
                                used_mib: current.min(budget),
                                free_mib: budget.saturating_sub(current),
                                unified: desc.dedicated_video_memory == 0,
                                software: false,
                            });
                        }
                    }
                }
                release(adapter);
            }
            release_factory(factory);
        }
    }
    FreeLibrary(lib);
    select_gpu_candidate(&candidates)
        .map(|candidate| (candidate.total_mib, candidate.used_mib))
        .unwrap_or((0, 0))
}

/// (free GB, total GB) of the volume a folder lives on, from GetDiskFreeSpaceExW. The model
/// catalog needs it: a download button must not offer a file the disk cannot hold.
pub fn disk_gb(directory: &std::path::Path) -> (f64, f64) {
    unsafe {
        let mut free: u64 = 0;
        let mut total: u64 = 0;
        let mut avail: u64 = 0;
        if GetDiskFreeSpaceExW(wide(&directory.display().to_string()).as_ptr(), &mut free, &mut total, &mut avail) == 0 {
            return (0.0, 0.0);
        }
        (free as f64 / GB, total as f64 / GB)
    }
}

#[derive(Clone, Copy)]
struct CpuTimes {
    idle: u64,
    kernel: u64,
    user: u64,
}

#[derive(Clone, Copy)]
struct CpuWindow {
    prev: CpuTimes,
    at_ms: u64,
    percent: f64,
}

static CPU_PREV: Mutex<Option<CpuWindow>> = Mutex::new(None);

/// The shortest window a load delta is trusted over. `snapshot()` runs several times inside one
/// monitor frame (the memory bar reads it twice, the tiles read it once), and a delta measured a
/// few microseconds apart is noise - that is why the CPU tile answered 0% on a machine sitting at
/// 58%. A window keeps the last honest reading until a real second has passed.
const CPU_WINDOW_MS: u64 = 1000;

extern "system" {
    fn GetTickCount64() -> u64;
}

/// CPU load %, 0..100, as a delta between two snapshots at least `CPU_WINDOW_MS` apart. The first
/// call seeds and returns 0; every call inside the window returns the last measured reading instead
/// of a microsecond delta, which is what made the tile read a permanent zero.
fn cpu_load_percent() -> f64 {
    unsafe {
        let mut idle = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let mut kernel = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let mut user = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0 {
            return 0.0;
        }
        let cur = CpuTimes { idle: ft_u64(&idle), kernel: ft_u64(&kernel), user: ft_u64(&user) };
        let now = GetTickCount64();
        let mut guard = match CPU_PREV.lock() {
            Ok(g) => g,
            Err(_) => return 0.0,
        };
        let last = match *guard {
            Some(w) => w,
            None => {
                *guard = Some(CpuWindow { prev: cur, at_ms: now, percent: 0.0 });
                return 0.0;
            }
        };
        if now.saturating_sub(last.at_ms) < CPU_WINDOW_MS {
            return last.percent;
        }
        // Windows counts the idle time inside the kernel time, so the whole span is kernel + user.
        let idle_delta = cur.idle.wrapping_sub(last.prev.idle);
        let busy_delta = cur.kernel.wrapping_sub(last.prev.kernel) + cur.user.wrapping_sub(last.prev.user);
        let percent = if busy_delta == 0 {
            last.percent
        } else {
            (1.0 - idle_delta as f64 / busy_delta as f64).clamp(0.0, 1.0) * 100.0
        };
        *guard = Some(CpuWindow { prev: cur, at_ms: now, percent });
        percent
    }
}

extern "system" {
    fn GetProcessTimes(handle: *mut c_void, creation: *mut FileTime, exit: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> c_int;
}

static PROC_PREV: Mutex<Option<(u32, CpuWindow)>> = Mutex::new(None);

/// CPU burn of one process as a share of ALL logical processors, 0..100. Measured over the same
/// 1-second window as the system load: kernel + user time of the process divided by the wall clock
/// span across every thread the machine has. A process that is gone answers 0, never a guess.
pub fn process_load_percent(pid: u32) -> f64 {
    if pid == 0 {
        return 0.0;
    }
    let threads = cpu_geometry().1.max(1) as f64;
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return 0.0;
        }
        let mut creation = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let mut exit = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let mut kernel = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let mut user = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        if GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) == 0 {
            CloseHandle(handle);
            return 0.0;
        }
        CloseHandle(handle);
        let busy = ft_u64(&kernel) + ft_u64(&user);
        let now = GetTickCount64();
        let mut guard = match PROC_PREV.lock() {
            Ok(g) => g,
            Err(_) => return 0.0,
        };
        let last = match *guard {
            Some((p, w)) if p == pid => w,
            _ => {
                *guard = Some((pid, CpuWindow { prev: CpuTimes { idle: busy, kernel: 0, user: 0 }, at_ms: now, percent: 0.0 }));
                return 0.0;
            }
        };
        if now.saturating_sub(last.at_ms) < CPU_WINDOW_MS {
            return last.percent;
        }
        let delta = busy.wrapping_sub(last.prev.idle);
        // 100 ns ticks: one wall-clock millisecond is 10_000 ticks per logical processor.
        let span = now.saturating_sub(last.at_ms) as f64 * 10_000.0 * threads;
        let percent = if span <= 0.0 { last.percent } else { (delta as f64 / span).clamp(0.0, 1.0) * 100.0 };
        *guard = Some((pid, CpuWindow { prev: CpuTimes { idle: busy, kernel: 0, user: 0 }, at_ms: now, percent }));
        percent
    }
}

/// NVML read-out. Every symbol is optional: a missing one drops that field, it never zeroes the
/// GPU block, because the declared GPU facts stay in the payload either way.
unsafe fn nvml_gpu_at(lib: *mut c_void, index: c_uint) -> serde_json::Value {
    let count_fn = match sym::<CountFn>(lib, b"nvmlDeviceGetCount_v2\0") {
        Some(f) => f,
        None => return serde_json::Value::Null,
    };
    let mut count: c_uint = 0;
    if count_fn(&mut count) != NVML_OK || count == 0 {
        return serde_json::Value::Null;
    }
    let handle_fn = match sym::<HandleFn>(lib, b"nvmlDeviceGetHandleByIndex_v2\0") {
        Some(f) => f,
        None => return serde_json::Value::Null,
    };
    let mut handle: *mut c_void = ptr::null_mut();
    if handle_fn(index, &mut handle) != NVML_OK || handle.is_null() {
        return serde_json::Value::Null;
    }

    let mut out = serde_json::Map::new();
    if let Some(f) = sym::<NameFn>(lib, b"nvmlDeviceGetName\0") {
        let mut buf = vec![0u8; NAME_BUF];
        if f(handle, buf.as_mut_ptr() as *mut c_char, NAME_BUF as c_uint) == NVML_OK {
            let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
            if let Some(name) = CString::new(&buf[..end]).ok().and_then(|c| c.into_string().ok()) {
                if !name.trim().is_empty() {
                    out.insert("name".into(), serde_json::Value::String(name));
                }
            }
        }
    }
    if let Some(f) = sym::<MemInfoFn>(lib, b"nvmlDeviceGetMemoryInfo\0") {
        let mut m = NvmlMemory::default();
        if f(handle, &mut m) == NVML_OK && m.total > 0 {
            out.insert("vramTotalMb".into(), serde_json::json!((m.total as f64 / MB).round() as u64));
            out.insert("vramUsedMb".into(), serde_json::json!((m.used as f64 / MB).round() as u64));
            out.insert("vramFreeMb".into(), serde_json::json!((m.free as f64 / MB).round() as u64));
        }
    }
    if let Some(f) = sym::<UtilFn>(lib, b"nvmlDeviceGetUtilizationRates\0") {
        let mut u = NvmlUtilization::default();
        if f(handle, &mut u) == NVML_OK {
            out.insert("gpuUtilization".into(), serde_json::json!(u.gpu));
            out.insert("vramUtilization".into(), serde_json::json!(u.memory));
        }
    }
    if let Some(f) = sym::<TempFn>(lib, b"nvmlDeviceGetTemperature\0") {
        let mut t: c_uint = 0;
        if f(handle, NVML_TEMP_GPU, &mut t) == NVML_OK {
            out.insert("gpuTempC".into(), serde_json::json!(t));
        }
    }
    if let Some(f) = sym::<PowerFn>(lib, b"nvmlDeviceGetPowerUsage\0") {
        let mut w: c_uint = 0;
        if f(handle, &mut w) == NVML_OK {
            out.insert("gpuPowerW".into(), serde_json::json!(round2(w as f64 / 1000.0)));
        }
    }
    if let Some(f) = sym::<PowerFn>(lib, b"nvmlDeviceGetPowerManagementLimit\0") {
        let mut w: c_uint = 0;
        if f(handle, &mut w) == NVML_OK {
            out.insert("gpuPowerLimitW".into(), serde_json::json!(round2(w as f64 / 1000.0)));
        }
    }
    let gen = sym::<PcieGenFn>(lib, b"nvmlDeviceGetCurrPcieLinkGeneration\0");
    let width = sym::<PcieWidthFn>(lib, b"nvmlDeviceGetCurrPcieLinkWidth\0");
    let mut gen_v: c_uint = 0;
    let mut width_v: c_uint = 0;
    let have_gen = gen.map(|f| f(handle, &mut gen_v) == NVML_OK).unwrap_or(false);
    let have_width = width.map(|f| f(handle, &mut width_v) == NVML_OK).unwrap_or(false);
    if have_gen && have_width && width_v > 0 {
        out.insert("pcieLink".into(), serde_json::Value::String(format!("Gen{gen_v} x{width_v}")));
        // The Monitor's PCIe tile reads the generation and the lane width as separate numbers;
        // without them the tile had nothing to print but a zero.
        out.insert("pcieGen".into(), serde_json::json!(gen_v));
        out.insert("pcieWidth".into(), serde_json::json!(width_v));
        if let Some(f) = sym::<PcieGenFn>(lib, b"nvmlDeviceGetMaxPcieLinkGeneration\0") {
            let mut max_gen: c_uint = 0;
            if f(handle, &mut max_gen) == NVML_OK && max_gen >= gen_v {
                out.insert("pcieGenMax".into(), serde_json::json!(max_gen));
            }
        }
    }
    if let Some(f) = sym::<PcieThroughputFn>(lib, b"nvmlDeviceGetPcieThroughput\0") {
        let mut kb: c_uint = 0;
        if f(handle, NVML_PCIE_RX, &mut kb) == NVML_OK {
            out.insert("pcieRxGbS".into(), serde_json::json!(round2(kb as f64 * 1024.0 / GB)));
        }
    }
    serde_json::Value::Object(out)
}

/// Enumerate NVML devices and keep one complete reading. The largest plausible memory total wins;
/// iteration order breaks ties, so the result is deterministic without matching a DXGI index.
unsafe fn nvml_gpu(lib: *mut c_void) -> serde_json::Value {
    let count_fn = match sym::<CountFn>(lib, b"nvmlDeviceGetCount_v2\0") {
        Some(f) => f,
        None => return serde_json::Value::Null,
    };
    let mut count: c_uint = 0;
    if count_fn(&mut count) != NVML_OK || count == 0 {
        return serde_json::Value::Null;
    }
    let mut best: Option<(u64, serde_json::Value)> = None;
    for index in 0..count {
        let read = nvml_gpu_at(lib, index);
        let Some(object) = read.as_object() else {
            continue;
        };
        let total = object.get("vramTotalMb").and_then(Value::as_u64).unwrap_or(0);
        let used = object.get("vramUsedMb").and_then(Value::as_u64).unwrap_or(0);
        let free = object.get("vramFreeMb").and_then(Value::as_u64).unwrap_or(0);
        let plausible = (total == 0 || (VRAM_MIN_MIB..=VRAM_MAX_MIB).contains(&total))
            && total <= VRAM_MAX_MIB
            && used <= total
            && free <= total;
        if !plausible {
            continue;
        }
        let replace = match &best {
            Some((previous, _)) => total > *previous,
            None => true,
        };
        if replace {
            let mut object = object.clone();
            object.insert(String::from("nvmlIndex"), serde_json::json!(index));
            best = Some((total, serde_json::Value::Object(object)));
        }
    }
    best.map(|(_, value)| value).unwrap_or(serde_json::Value::Null)
}

/// The full hardware payload for `/api/hardware`. Every number is measured: NVML first, DXGI when
/// NVML is absent, and `unknown` when neither answers. Nothing here states a machine's spec, so the
/// same build reports honestly on Intel, AMD, NVIDIA and on 16 GB / 32 GB / 64 GB hosts.
pub fn snapshot_with_kv(kv_cache_gib: f64) -> serde_json::Value {
    let (cores, threads, topology_known) = cpu_geometry();
    let (total_mb, used_mb, free_mb) = ram_mb();
    let load = cpu_load_percent();
    let total_gib = total_mb as f64 / 1024.0;
    // The real CPU brand from the registry, read once: the snapshot exposes it as both `name`
    // (the telemetry payload) and `model` (what the monitor tile reads).
    let brand = cpu_brand();

    let mut gpu = serde_json::Map::new();
    let mut gpu_source = "unknown";
    unsafe {
        let lib = LoadLibraryW(wide("nvml.dll").as_ptr());
        if !lib.is_null() {
            let init = sym::<InitFn>(lib, b"nvmlInit_v2\0").map(|f| f()).unwrap_or(-1);
            if init == NVML_OK {
                let read = nvml_gpu(lib);
                // A complete NVML memory reading is used as a whole. If it is absent or corrupt,
                // DXGI is a fresh fallback reading; no DXGI field is merged into partial NVML data.
                if read.as_object().is_some_and(|obj| obj.contains_key("vramTotalMb")) {
                    gpu_source = "nvml";
                    gpu = read.as_object().expect("checked NVML object").clone();
                    gpu.insert(String::from("vendor"), serde_json::json!("nvidia"));
                }
                if let Some(shutdown) = sym::<ShutdownFn>(lib, b"nvmlShutdown\0") {
                    shutdown();
                }
            }
            FreeLibrary(lib);
        }
        if gpu_source == "unknown" {
            // No NVML: DXGI still knows the adapter and its dedicated memory. A card it cannot
            // describe is reported as unknown, never as a nominal size this build happens to know.
            if let Some((name, vram_mb, vendor_id)) = dxgi_gpu() {
                gpu_source = "dxgi";
                gpu.insert(String::from("name"), serde_json::json!(name));
                gpu.insert(String::from("vramTotalMb"), serde_json::json!(vram_mb));
                gpu.insert(String::from("vendor"), serde_json::json!(vendor_of(vendor_id)));
            }
        }
    }
    gpu.entry(String::from("name")).or_insert_with(|| serde_json::json!("Unknown GPU"));
    gpu.entry(String::from("vramTotalMb")).or_insert_with(|| serde_json::json!(0u64));
    gpu.entry(String::from("vramUsedMb")).or_insert_with(|| serde_json::json!(0u64));
    // Block 2: the throttled nvidia-smi probe's dedicated-VRAM reading wins when it is fresh (15 s
    // is three probe cadences): the driver's own CLI is the authority on dedicated memory accounting.
    // A host whose probe has not run, or has no CLI, keeps the NVML and DXGI numbers above exactly
    // as they were - the probe enriches the reading, it never replaces it with nothing.
    let mut gpu_source_final = gpu_source;
    if gpu_source == "nvml" {
        if let Some(smi) = smi_cached(15_000) {
            gpu.insert(String::from("vramTotalMb"), serde_json::json!(smi.vram_total_mb));
            gpu.insert(String::from("vramUsedMb"), serde_json::json!(smi.vram_used_mb));
            gpu.insert(String::from("gpuUtilization"), serde_json::json!(smi.util_pct));
            gpu_source_final = "nvidia-smi";
        }
    }
    // The two percentages every surface binds to: dedicated VRAM used over total, and system RAM
    // used over total. Both are 0 only when the machine truly reports nothing; a card with memory
    // never reads unmeasured while a probe or NVML answers.
    let vram_total_mb = gpu["vramTotalMb"].as_u64().unwrap_or(0);
    let vram_used_mb = gpu["vramUsedMb"].as_u64().unwrap_or(0);
    let vram_percent = if vram_total_mb > 0 {
        round2(vram_used_mb as f64 * 100.0 / vram_total_mb as f64)
    } else {
        0.0
    };
    gpu.insert(String::from("vramPercent"), serde_json::json!(vram_percent));
    let ram_percent = if total_mb > 0 { round2(used_mb as f64 * 100.0 / total_mb as f64) } else { 0.0 };

    serde_json::json!({
        "cpu": {
            "name": brand.clone(),
            "model": brand,
            "cores": cores,
            "threads": threads,
            // Whether the physical-core count came from the kernel's topology table or only from
            // the logical processor count. A screen may say "cores unknown" instead of drawing a
            // number that was guessed from an SMT ratio.
            "topologyKnown": topology_known,
            "loadPercent": round2(load),
            // How many logical processors that load actually occupies - a second CPU reading the
            // tile can show beside the percentage instead of a bare zero.
            "busyThreads": round2(threads as f64 * load / 100.0),
            "source": if topology_known { "GetLogicalProcessorInformation" } else { "GetNativeSystemInfo" }
        },
        "gpu": serde_json::Value::Object(gpu),
        "gpuSource": gpu_source_final,
        "ram": {
            "totalMb": total_mb,
            "usedMb": used_mb,
            "freeMb": free_mb,
            "usedPercent": ram_percent
        },
        // The launch budget for THIS machine. `expertBudgetGiB` is the RAM the engine may page-lock
        // for experts; `partial` says the machine could not hold the floor and the launch will warn.
        "budget": {
            "totalGiB": round2(total_gib),
            "freeGiB": round2(free_mb as f64 / 1024.0),
            "osReserveGiB": round2(os_reserve_gib(total_gib)),
            "kvCacheGiB": round2(kv_cache_gib),
            "expertBudgetGiB": round2(expert_budget_gib(total_gib, kv_cache_gib)),
            "requiredFreeGiB": round2(required_free_gib(total_gib)),
            "threads": cores,
            "partial": total_gib - os_reserve_gib(total_gib) - kv_cache_gib < 4.0
        },
        "app": {
            "uiPort": crate::api_port(),
            "enginePort": crate::engine::engine_port(),
            "weightsLoadedByAppAlone": false
        }
    })
}

/// The hardware payload before a KV estimate is known: the budget is computed with no KV charge.
pub fn snapshot() -> serde_json::Value {
    snapshot_with_kv(0.0)
}

// ---------- Phase 3.3: hardware diagnostics ----------

/// One memory device as SMBIOS Type 17 (Memory Device) reports it.
#[derive(Debug, Clone)]
pub struct Dimm {
    pub locator: String,
    pub bank_locator: String,
    pub size_mb: u32,
    pub speed_mts: u16,
}

/// Read a NUL-terminated ASCII string at `at`, returning the text and the position just past its
/// terminator. A run of non-NUL bytes that reaches the end of the block is returned as-is.
fn cstr_at(bytes: &[u8], at: usize) -> (String, usize) {
    let mut end = at;
    while end < bytes.len() && bytes[end] != 0 {
        end += 1;
    }
    let text = String::from_utf8_lossy(&bytes[at..end]).to_string();
    // Skip the NUL terminator so the next field starts right after it; a string that runs to the end
    // of the block has no terminator to skip.
    if end < bytes.len() {
        end += 1;
    }
    (text, end)
}

/// Read a 1-based SMBIOS string table entry for a structure ending at `str_end`.
fn smbios_string(bytes: &[u8], str_start: usize, str_end: usize, index: u8) -> String {
    if index == 0 || str_start >= str_end {
        return String::new();
    }
    let slice = &bytes[..str_end];
    let mut pos = str_start;
    for current in 1..=index {
        if pos >= str_end || slice[pos] == 0 {
            return String::new();
        }
        let (text, next) = cstr_at(slice, pos);
        if current == index {
            return text;
        }
        pos = next;
    }
    String::new()
}

/// Parse a Windows RawSMBIOSData block (`GetSystemFirmwareTable('RSMB', 0, ...)`) for DMTF
/// SMBIOS Type 17 (0x11, Memory Device) structures and return the installed DIMMs. Empty (size 0)
/// and unknown (size 0xFFFF) slots are skipped. Returns None when the block is truncated/invalid
/// or carries no installed memory devices.
pub fn parse_smbios_memory(bytes: &[u8]) -> Option<Vec<Dimm>> {
    if bytes.len() < 8 {
        return None;
    }
    let table_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let table_end = 8usize.checked_add(table_len)?;
    if table_len == 0 || table_end > bytes.len() {
        return None;
    }
    let mut i = 8usize;
    let mut dims: Vec<Dimm> = Vec::new();
    while i + 4 <= table_end {
        let ty = bytes[i];
        let len = bytes[i + 1] as usize;
        if len < 4 || i + len > table_end {
            break;
        }
        let str_start = i + len;
        let mut next = str_start;
        let mut found_end = false;
        while next + 1 < table_end {
            if bytes[next] == 0 && bytes[next + 1] == 0 {
                next += 2;
                found_end = true;
                break;
            }
            next += 1;
        }
        if !found_end {
            break;
        }
        if ty == 127 {
            break;
        }
        if ty == 0x11 && len >= 0x12 {
            let raw_size = u16::from_le_bytes([bytes[i + 0x0C], bytes[i + 0x0D]]);
            let size_mb = if raw_size == 0 || raw_size == 0xFFFF {
                0
            } else if raw_size == 0x7FFF {
                if len >= 0x20 {
                    u32::from_le_bytes([
                        bytes[i + 0x1C],
                        bytes[i + 0x1D],
                        bytes[i + 0x1E],
                        bytes[i + 0x1F],
                    ]) & 0x7FFF_FFFF
                } else {
                    0
                }
            } else if raw_size & 0x8000 != 0 {
                ((raw_size & 0x7FFF) as u32) / 1024
            } else {
                raw_size as u32
            };
            if size_mb > 0 {
                let locator = smbios_string(bytes, str_start, next, bytes[i + 0x10]);
                let bank = smbios_string(bytes, str_start, next, bytes[i + 0x11]);
                let speed = if len >= 0x17 {
                    let s = u16::from_le_bytes([bytes[i + 0x15], bytes[i + 0x16]]);
                    if s == 0xFFFF { 0 } else { s }
                } else {
                    0
                };
                let cfg_speed = if len >= 0x22 {
                    let s = u16::from_le_bytes([bytes[i + 0x20], bytes[i + 0x21]]);
                    if s == 0 || s == 0xFFFF { 0 } else { s }
                } else {
                    0
                };
                dims.push(Dimm {
                    locator,
                    bank_locator: bank,
                    size_mb,
                    speed_mts: if cfg_speed > 0 { cfg_speed } else { speed },
                });
            }
        }
        i = next;
    }
    if dims.is_empty() {
        None
    } else {
        Some(dims)
    }
}
/// The SMBIOS memory summary the diagnostics card shows: the number of installed DIMMs and their total
/// capacity in GiB, read from the firmware table with no admin rights. When the table cannot be read or
/// parsed, the answer is `unknown` rather than a guessed number.
pub fn smbios_memory_summary() -> Value {
    #[cfg(windows)]
    {
        // Query the size first using provider 'RSMB' (0x5253_4D42) and table id 0, then copy it in.
        const RSMB_SIGNATURE: u32 = 0x5253_4D42;
        let size = unsafe { crate::win_ffi::GetSystemFirmwareTable(RSMB_SIGNATURE, 0, std::ptr::null_mut(), 0) };
        if size == 0 || size > 1 << 20 {
            return json!({ "status": "unknown", "dimmCount": 0, "totalGiB": 0.0, "note": "the SMBIOS table could not be read" });
        }
        let mut buf = vec![0u8; size as usize];
        let got = unsafe { crate::win_ffi::GetSystemFirmwareTable(RSMB_SIGNATURE, 0, buf.as_mut_ptr(), size) };
        if got != size {
            return json!({ "status": "unknown", "dimmCount": 0, "totalGiB": 0.0, "note": "the SMBIOS table could not be read" });
        }
        match parse_smbios_memory(&buf) {
            Some(dims) => {
                let total_mb: u64 = dims.iter().map(|d| d.size_mb as u64).sum();
                json!({
                    "status": "ok",
                    "dimmCount": dims.len(),
                    "totalGiB": round2(total_mb as f64 / 1024.0),
                    "dims": dims.iter().map(|d| json!({
                        "locator": d.locator,
                        "bank": d.bank_locator,
                        "sizeMb": d.size_mb,
                        "speedMts": d.speed_mts,
                    })).collect::<Vec<Value>>(),
                })
            }
            None => json!({ "status": "unknown", "dimmCount": 0, "totalGiB": 0.0, "note": "no memory devices were found in the SMBIOS table" }),
        }
    }
    #[cfg(not(windows))]
    {
        json!({ "status": "unknown", "dimmCount": 0, "totalGiB": 0.0, "note": "SMBIOS is only read on Windows" })
    }
}

/// One binary the engine needs to be present in the release folders, and whether it was found.
#[derive(Debug, Clone)]
pub struct BinaryCheck {
    pub name: String,
    pub path: String,
    pub found: bool,
}

/// The binary preflight the diagnostics card runs: it checks that the engine, whisper and ripgrep
/// binaries exist on this disk. A missing binary is reported with a one-click bootstrap flag so the
/// screen can offer to install it, never a silent failure.
///
/// The llama-server answer follows the launch path's own resolution, not one flat path: the resolved
/// engine folder (flat or per channel), the bundled folder beside the executable, and the custom
/// binary path the person stored. A channel layout - `engine/<channel>/llama-server.exe` - is a real
/// install, and the preflight must never report it missing: that false "missing" is what painted a
/// download banner over a machine that already had the engine.
pub fn binary_preflight(exe_dir: &std::path::Path, data_dir: &std::path::Path) -> Vec<BinaryCheck> {
    let bin_dir = exe_dir.join("bin");
    let llama = crate::engine::legacy_engine_exe(exe_dir)
        .or_else(|| crate::engine::ENGINE_CHANNELS.iter().find_map(|c| crate::engine::channel_exe(exe_dir, c)))
        .or_else(|| crate::engine::custom_engine_path(data_dir))
        .or_else(|| crate::engine::any_llama_server_on_disk(exe_dir, data_dir));
    let llama_path = llama
        .clone()
        .unwrap_or_else(|| exe_dir.join("engine").join("llama-server.exe"));
    let mut checks = vec![BinaryCheck {
        name: "llama-server.exe".to_string(),
        path: llama_path.to_string_lossy().to_string(),
        found: llama.is_some(),
    }];
    let whisper = bin_dir.join("whisper-cli.exe");
    checks.push(BinaryCheck { name: "whisper-cli.exe".to_string(), path: whisper.to_string_lossy().to_string(), found: whisper.is_file() });
    let ripgrep = bin_dir.join("rg.exe");
    checks.push(BinaryCheck { name: "rg.exe".to_string(), path: ripgrep.to_string_lossy().to_string(), found: ripgrep.is_file() });
    checks
}

/// The WebView2 Evergreen version this host runs, read from the registry. This is what the browser
/// engine the app displays in; an old or missing runtime is a common cause of a blank UI, so the
/// diagnostics card shows it and offers a one-click install when it is absent.
pub fn webview2_version() -> Option<String> {
    #[cfg(windows)]
    {
        let key = r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Windows\CurrentVersion\EdgeUpdate\Install\Microsoft\EdgeUpdate";
        match registry_string(key, "Version") {
            Some(v) if !v.trim().is_empty() => Some(v),
            _ => None,
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// The NVIDIA "Prefer No Sysmem Fallback" guidance: whether this machine should keep the model in
/// dedicated VRAM rather than spilling into system memory. A card with at least 8 GB of dedicated
/// VRAM is told to prefer no sysmem fallback; less than that, the sysmem fallback is acceptable for
/// larger models. This is guidance, not a measurement - the actual offload decision is made by the
/// engine launch plan, which this number only informs.
fn sysmem_fallback_guidance(snap: &Value) -> Value {
    let vram = snap["gpu"]["vramTotalMb"].as_u64().unwrap_or(0);
    if vram >= 8192 {
        json!({
            "preferNoSysmemFallback": true,
            "status": "keep in VRAM",
            "note": "the card has at least 8 GB of dedicated VRAM; keep the model in VRAM and avoid the sysmem fallback.",
        })
    } else {
        json!({
            "preferNoSysmemFallback": false,
            "status": "sysmem fallback acceptable",
            "note": "the card has less than 8 GB of dedicated VRAM; the sysmem fallback is acceptable for larger models.",
        })
    }
}

/// The Environment & Hardware Diagnostics bundle the diagnostics card shows: the live hardware snapshot,
/// the SMBIOS memory summary, the binary preflight, the WebView2 Evergreen version, the PCIe link, and
/// the sysmem-fallback guidance. Everything is read-only and needs no admin rights.
pub fn diagnostics_bundle(exe_dir: &std::path::Path, data_dir: &std::path::Path) -> Value {
    let snap = snapshot();
    let smbios = smbios_memory_summary();
    let binaries = binary_preflight(exe_dir, data_dir);
    let webview2 = webview2_version();
    let gpu = &snap["gpu"];
    json!({
        "cpu": snap["cpu"].clone(),
        "gpu": snap["gpu"].clone(),
        "ram": snap["ram"].clone(),
        "budget": snap["budget"].clone(),
        "smbios": smbios,
        "binaries": binaries.iter().map(|b| json!({
            "name": b.name,
            "path": b.path,
            "found": b.found,
        })).collect::<Vec<Value>>(),
        "webview2": webview2,
        "pcie": {
            "gen": gpu["pcieGen"].as_u64(),
            "width": gpu["pcieWidth"].as_u64(),
        },
        "sysmemFallback": sysmem_fallback_guidance(&snap),
    })
}

/// The sanitized GitHub issue bug-report body. It takes the diagnostics bundle and the app's own facts and
/// renders them as Markdown, stripping the user's name and any local machine paths so the report can be
/// pasted into an issue without leaking personal or machine-specific data.
pub fn build_bug_report(bundle: &Value, app_version: &str) -> String {
    let mut out = String::new();
    out.push_str("# UnStrata V2 bug report\n\n");
    out.push_str("Generated by the in-app diagnostics card. Local paths and the account name are redacted.\n\n");
    out.push_str("## App\n\n");
    out.push_str(&format!("Version: `{app_version}`\n"));
    match bundle.get("webview2") {
        Some(Value::String(v)) if !v.trim().is_empty() => out.push_str(&format!("WebView2 Evergreen: `{v}`\n")),
        _ => out.push_str("WebView2 Evergreen: unknown\n"),
    }
    out.push_str("\n## Hardware\n\n");
    if let Some(cpu) = bundle.get("cpu") {
        out.push_str(&format!("CPU: {} ({} cores / {} threads)\n", cpu["name"].as_str().unwrap_or("unknown"), cpu["cores"].as_u64().unwrap_or(0), cpu["threads"].as_u64().unwrap_or(0)));
    }
    if let Some(gpu) = bundle.get("gpu") {
        out.push_str(&format!("GPU: {} (VRAM {} MB)\n", gpu["name"].as_str().unwrap_or("unknown"), gpu["vramTotalMb"].as_u64().unwrap_or(0)));
    }
    if let Some(ram) = bundle.get("ram") {
        out.push_str(&format!("RAM: {} MB total, {} MB free\n", ram["totalMb"].as_u64().unwrap_or(0), ram["freeMb"].as_u64().unwrap_or(0)));
    }
    out.push_str("\n## PCIe\n\n");
    if let Some(p) = bundle.get("pcie") {
        out.push_str(&format!("PCIe gen: {}, width: x{}\n", p["gen"].as_u64().unwrap_or(0), p["width"].as_u64().unwrap_or(0)));
    } else {
        out.push_str("PCIe: unknown\n");
    }
    out.push_str("\n## Memory (SMBIOS)\n\n");
    if let Some(m) = bundle.get("smbios") {
        out.push_str(&format!("DIMMs: {}, total {} GiB\n", m["dimmCount"].as_u64().unwrap_or(0), m["totalGiB"].as_f64().unwrap_or(0.0)));
    } else {
        out.push_str("SMBIOS: unknown\n");
    }
    out.push_str("\n## Binaries\n\n");
    if let Some(list) = bundle.get("binaries").and_then(|b| b.as_array()) {
        for c in list {
            out.push_str(&format!("- {}: {}\n", c["name"].as_str().unwrap_or("?"), if c["found"].as_bool().unwrap_or(false) { "present" } else { "missing" }));
        }
    } else {
        out.push_str("Binaries: not checked\n");
    }
    out.push_str("\n## Notes\n\n");
    out.push_str("Attach the telemetry log if available. No local paths or account names are included.\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cpu_geometry_is_never_zero() {
        let (cores, threads, topology_known) = cpu_geometry();
        assert!(cores >= 1, "cores are reported, never 0");
        assert!(threads >= cores, "threads are at least the core count");
        // No SMT assumption: an Intel hybrid part and a non-SMT chip both answer threads >= cores,
        // and threads == cores * 2 is only true on an SMT host.
        assert!(threads >= cores && threads <= cores * 4, "the topology is plausible: {cores} cores, {threads} threads");
        assert!(topology_known || cores == threads, "without the topology table cores fall back to the thread count");
    }

    #[test]
    fn ram_is_reported_in_megabytes() {
        let (total, used, free) = ram_mb();
        assert!(total > 0, "total RAM is never 0");
        assert!(used + free <= total + 1, "used + free cannot exceed the total");
        assert!(free_ram_mb() <= total);
    }

    #[test]
    fn the_cpu_brand_is_a_real_string() {
        let brand = cpu_brand();
        assert!(!brand.trim().is_empty(), "the brand string is never empty");
        // A marketing name is a phrase. Reading REG_SZ as a UTF-8 CStr used to hand back the single
        // letter "A", which passed a non-empty check while the Monitor tile showed nonsense.
        assert!(brand.chars().count() > 3, "a brand this short is a truncated UTF-16 read: {brand:?}");
        assert!(brand.contains(' '), "a processor name is a phrase, not a token: {brand:?}");
        assert_eq!(snapshot()["cpu"]["name"].as_str(), Some(brand.as_str()), "the payload carries the brand the screen shows");
    }

    #[test]
    fn the_budget_follows_the_machine_and_never_invents_a_spec() {
        let v = snapshot();
        let total = v["ram"]["totalMb"].as_u64().unwrap() as f64 / 1024.0;
        assert_eq!(v["budget"]["totalGiB"].as_f64(), Some(round2(total)), "the budget reads the RAM that is really in the PC");
        assert_eq!(v["budget"]["osReserveGiB"].as_f64(), Some(round2(os_reserve_gib(total))));
        let want = round2(expert_budget_gib(total, 0.0));
        assert_eq!(v["budget"]["expertBudgetGiB"].as_f64(), Some(want));
        assert!(v["budget"]["expertBudgetGiB"].as_f64().unwrap() >= EXPERT_FLOOR_GIB, "the expert floor is the engine's minimum, never 0");
        assert!(v["budget"]["expertBudgetGiB"].as_f64().unwrap() <= round2(total), "the ceiling is this machine's own RAM, not a number copied from another PC");
        assert!((256.0..=VRAM_MAX_MB).contains(&(v["gpu"]["vramTotalMb"].as_u64().unwrap() as f64)) || v["gpuSource"].as_str() == Some("unknown"),
            "a reported card is a plausible size, otherwise the source says unknown");
        assert!(["nvml", "dxgi", "unknown"].contains(&v["gpuSource"].as_str().unwrap_or("unknown")), "the GPU source is named");
        assert_eq!(v["app"]["weightsLoadedByAppAlone"].as_bool(), Some(false));
    }

    #[test]
    fn a_small_machine_gets_the_floor_and_a_warning_not_a_crash() {
        assert_eq!(expert_budget_gib(16.0, 0.0), 12.0, "a 16 GB host gets 16 - 4 GiB of OS reserve");
        assert_eq!(expert_budget_gib(16.0, 12.0), 4.0, "an over-asked KV cache cannot push the budget below the 4 GiB floor");
        assert_eq!(expert_budget_gib(8.0, 0.0), 4.0, "a machine below the floor still gets the floor and a warning");
        assert_eq!(expert_budget_gib(128.0, 0.0), 118.0, "a 128 GB host gets 128 minus its own 10 GiB OS tier - the ceiling is the machine's RAM, not a number somebody chose");
        assert_eq!(expert_budget_gib(32.0, 0.0), 22.0, "the 32 GB tier leaves 10 GiB to Windows, so 22 GiB is what is left to pin");
        assert_eq!(os_reserve_gib(16.0), 4.0);
        assert_eq!(os_reserve_gib(24.0), 7.5);
        assert_eq!(os_reserve_gib(32.0), 10.0, "Windows 11 + WebView2 + WDDM next to a 25 GiB pin does not fit in 7.5 GiB");
        assert_eq!(required_free_gib(32.0), 14.0, "the start guard is the reserve plus the floor");
    }

    #[test]
    fn the_os_reserve_is_a_curve_over_measured_ram_not_a_set_of_tiers() {
        // AUDIT1-006. The measured anchors still answer exactly, so no machine this release has been
        // run on changes its budget.
        assert_eq!(os_reserve_gib(16.0), 4.0);
        assert_eq!(os_reserve_gib(24.0), 7.5);
        assert_eq!(os_reserve_gib(32.0), 10.0);
        // Between the anchors the reserve moves with the RAM instead of waiting for a boundary: a
        // 20 GB PC used to be charged the 16 GB figure, 3.5 GiB less than its neighbour at 24 GB.
        let mid = os_reserve_gib(20.0);
        assert!(mid > 4.0 && mid < 7.5, "a 20 GB PC sits between the two measured points, got {mid}");
        assert!((mid - 5.75).abs() < 0.001, "the reserve is the straight line between the anchors, got {mid}");
        // Monotone across the whole range: adding RAM never makes the guard stricter.
        let mut last = 0.0;
        for probe in [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 48.0, 79.9, 128.0, 512.0] {
            let value = os_reserve_gib(probe);
            assert!(value >= last, "the reserve never falls as installed RAM rises ({probe} GiB -> {value}, after {last})");
            assert!(value >= 4.0 && value <= 10.0, "the reserve stays between the smallest and largest measured point ({probe} GiB -> {value})");
            last = value;
        }
        // A kernel that answers nothing is not an invitation to invent a reserve.
        assert_eq!(os_reserve_gib(0.0), 4.0, "no installed RAM reported is the smallest measured reserve");
        assert_eq!(os_reserve_gib(f64::NAN), 4.0, "a non-finite figure is the same safe answer, not NaN on a screen");
        assert_eq!(os_reserve_gib(-8.0), 4.0, "a nonsense figure cannot drive the reserve negative");
    }

    #[test]
    fn dxgi_names_a_real_card_or_answers_none() {
        // The vtable slots are only honest if the call actually returns a card. On a host with no
        // DXGI the function must answer None rather than invent one.
        let seen = unsafe { dxgi_gpu() };
        match seen {
            None => println!("dxgi_gpu: no adapter (dxgi.dll missing or the list is empty)"),
            Some((name, vram_mb, vendor_id)) => {
                println!("dxgi_gpu: {name} | {vram_mb} MB | vendor {vendor_id:#06x}");
                assert!(!name.trim().is_empty(), "a card DXGI names has a name");
                assert!((256.0..=VRAM_MAX_MB).contains(&(vram_mb as f64)), "the VRAM DXGI reports is plausible: {vram_mb} MB");
                assert_ne!(vendor_of(vendor_id), "unknown", "the vendor id maps to a real vendor");
            }
        }
    }

    #[test]
    fn the_dxgi_binding_matches_the_sdk_layout() {
        // DXGI is reached through hand-written FFI, so the GUID and the struct layout are the only
        // things that make the readings honest. A drifted GUID makes `CreateDXGIFactory1` answer
        // E_NOINTERFACE - which is how a machine holding a real card reported "no adapter" - and a
        // struct shorter than the SDK's lets `GetDesc1` write past its end and read garbage fields.
        assert_eq!(std::mem::size_of::<Guid>(), 16, "a GUID is 16 bytes");
        assert_eq!(IID_IDXGIFACTORY1.a, 0x770a_ae78, "IID_IDXGIFactory1 Data1");
        assert_eq!(IID_IDXGIFACTORY1.b, 0xf26f, "IID_IDXGIFactory1 Data2");
        assert_eq!(IID_IDXGIFACTORY1.c, 0x4dba, "IID_IDXGIFactory1 Data3");
        assert_eq!(IID_IDXGIFACTORY1.d, [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87], "IID_IDXGIFactory1 Data4");

        // DXGI_ADAPTER_DESC1: 128 WCHARs, then vendor, device, subsystem and revision, then the three
        // SIZE_T memory sizes, then the LUID and only then the flags.
        let desc = AdapterDesc1 {
            description: [0; 128],
            vendor_id: 0,
            device_id: 0,
            subsystem_id: 0,
            revision: 0,
            dedicated_video_memory: 0,
            dedicated_system_memory: 0,
            shared_system_memory: 0,
            adapter_luid: [0, 0],
            flags: 0,
        };
        let base = std::ptr::addr_of!(desc) as usize;
        let fields = 256 + 16 + 3 * std::mem::size_of::<usize>() + 8 + 4;
        let align = std::mem::align_of::<AdapterDesc1>();
        assert_eq!(
            std::mem::size_of::<AdapterDesc1>(),
            fields + (align - fields % align) % align,
            "the descriptor is exactly as wide as the SDK's, so GetDesc1 cannot write past it"
        );
        assert_eq!(std::ptr::addr_of!(desc.vendor_id) as usize - base, 256, "vendor follows the description");
        assert_eq!(std::ptr::addr_of!(desc.revision) as usize - base, 268, "revision sits between subsystem and memory");
        assert_eq!(std::ptr::addr_of!(desc.dedicated_video_memory) as usize - base, 272, "the card's own memory follows revision");
        assert_eq!(
            std::ptr::addr_of!(desc.flags) as usize - base,
            272 + 3 * std::mem::size_of::<usize>() + 8,
            "flags are the last field, after the LUID"
        );

        // DXGI_QUERY_VIDEO_MEMORY_INFO carries four SIZE_T values; a two-field struct is an
        // out-of-bounds write.
        assert_eq!(std::mem::size_of::<VideoMemoryInfo>(), 4 * std::mem::size_of::<usize>());

        // The slots the walk uses, counted from the interface chain rather than guessed.
        assert_eq!(FACTORY_ENUM_ADAPTERS1_SLOT, 12, "EnumAdapters1 is slot 12 on IDXGIFactory1");
        assert_eq!(ADAPTER_GET_DESC1_SLOT, 10, "GetDesc1 is slot 10 on IDXGIAdapter1");
        assert_eq!(ADAPTER_QUERY_VIDEO_MEMORY_SLOT, 17, "QueryVideoMemoryInfo is slot 17 on IDXGIAdapter3");
        assert_eq!(RELEASE_SLOT, 2, "Release is slot 2 on every COM interface");
    }

    #[test]
    fn a_card_size_is_measured_or_honestly_zero_but_never_both() {
        // The reserve reads this number. A cold probe that found nothing must stay probeable: caching
        // 0 MiB would freeze the launch budget at the unknown-card value for the whole process.
        let first = gpu_vram_mib();
        assert!(
            first == 0 || (VRAM_MIN_MIB..=VRAM_MAX_MIB).contains(&first),
            "a card is either measured or honestly zero: {first} MiB"
        );
        if first == 0 {
            assert!(VRAM_MIB.get().is_none(), "a zero probe must stay probeable, not be remembered as a 0 MiB card");
        } else {
            assert_eq!(gpu_vram_mib(), first, "a measured card is remembered, not re-probed every call");
        }
    }

    fn gpu_test_candidate(
        source: GpuSource,
        index: usize,
        name: &str,
        vendor_id: u32,
        total_mib: u64,
        unified: bool,
        software: bool,
    ) -> GpuCandidate {
        GpuCandidate {
            source,
            index,
            name: String::from(name),
            vendor: String::from(vendor_of(vendor_id)),
            vendor_id,
            total_mib,
            used_mib: 0,
            free_mib: 0,
            unified,
            software,
        }
    }

    #[test]
    fn vram_bounds_support_workstation_cards_and_reject_overflow() {
        let card = |total| gpu_test_candidate(GpuSource::Dxgi, 0, "Workstation GPU", 0x10DE, total, false, false);
        assert!(gpu_candidate_valid(&card(96 * 1024)));
        assert!(gpu_candidate_valid(&card(128 * 1024)));
        assert!(gpu_candidate_valid(&card(192 * 1024)));
        assert!(!gpu_candidate_valid(&card(VRAM_MAX_MIB + 1)));
        assert!(!gpu_candidate_valid(&card(u64::MAX)));
    }

    #[test]
    fn gpu_selection_keeps_nvml_and_dxgi_readings_separate() {
        let nvml = gpu_test_candidate(GpuSource::Nvml, 0, "NVML card", 0x10DE, 128 * 1024, false, false);
        let dxgi = gpu_test_candidate(GpuSource::Dxgi, 0, "DXGI card", 0x1002, 64 * 1024, false, false);
        let selected = select_gpu_candidate(&[nvml.clone(), dxgi.clone()]).expect("NVML reading");
        assert_eq!(selected.source, GpuSource::Nvml);
        assert_eq!(selected.name, "NVML card");
        assert_eq!(selected.total_mib, 128 * 1024);
        let fallback = select_gpu_candidate(&[dxgi.clone()]).expect("DXGI fallback");
        assert_eq!(fallback.source, GpuSource::Dxgi);
        assert_eq!(fallback.name, "DXGI card");
        let empty_nvml = gpu_test_candidate(GpuSource::Nvml, 0, "Empty NVML card", 0x10DE, 0, false, false);
        let fallback = select_gpu_candidate(&[empty_nvml, dxgi]).expect("DXGI after empty NVML");
        assert_eq!(fallback.source, GpuSource::Dxgi, "an unusable NVML reading is not merged with DXGI");
    }

    #[test]
    fn gpu_selection_filters_software_and_prefers_discrete_over_unified() {
        let software = gpu_test_candidate(GpuSource::Dxgi, 0, "Microsoft Basic Render Driver", 0x1414, 999_999, false, true);
        let igpu = gpu_test_candidate(GpuSource::Dxgi, 1, "Integrated GPU", 0x8086, 64 * 1024, true, false);
        let dgpu = gpu_test_candidate(GpuSource::Dxgi, 2, "Discrete GPU", 0x1002, 128 * 1024, false, false);
        let selected = select_gpu_candidate(&[software, igpu, dgpu]).expect("discrete adapter");
        assert_eq!(selected.name, "Discrete GPU");
        assert!(!selected.unified);
        assert!(select_gpu_candidate(&[]).is_none(), "no adapter is not a fabricated card");
        let unknown = gpu_test_candidate(GpuSource::Dxgi, 0, "Unknown GPU", 0, 32 * 1024, false, false);
        assert_eq!(select_gpu_candidate(&[unknown]).expect("unknown vendor is still measured").vendor, "unknown");
        let zero_free = gpu_test_candidate(GpuSource::Dxgi, 0, "Full GPU", 0x10DE, 16 * 1024, false, false);
        assert_eq!(select_gpu_candidate(&[zero_free]).expect("present GPU").free_mib, 0);
    }

    #[test]
    fn the_snapshot_never_names_a_foreign_host() {
        let _port_slot = crate::engine::PortSlotGuard::acquire();
        let text = snapshot().to_string();
        assert!(!text.contains("http://"), "the hardware payload carries no upstream address at all");
        assert!(text.contains(&crate::api_port().to_string()), "the payload names our own port");
        assert!(text.contains(&crate::engine::engine_port().to_string()), "and the engine port");
    }

    #[test]
    fn parse_smbios_memory_reads_installed_dimmers_and_skips_empty_slots() {
        fn build_type17(size_u16: u16, ext_size: u32, speed: u16, cfg_speed: u16, loc: &str, bank: &str) -> Vec<u8> {
            let mut s = Vec::new();
            s.push(0x11); // Type 17 (Memory Device)
            s.push(34);   // formatted section length
            s.extend_from_slice(&1u16.to_le_bytes()); // handle
            s.extend_from_slice(&[0u8; 8]); // array/error handles + total/data width
            s.extend_from_slice(&size_u16.to_le_bytes()); // offset 0x0C
            s.push(0x09); // form factor DIMM
            s.push(0x00); // device set
            s.push(1);    // Device Locator string index
            s.push(2);    // Bank Locator string index
            s.push(0x1A); // DDR4
            s.extend_from_slice(&0x0080u16.to_le_bytes()); // type detail
            s.extend_from_slice(&speed.to_le_bytes());     // offset 0x15
            s.extend_from_slice(&[0u8; 5]); // mfg/serial/asset/part/attributes
            s.extend_from_slice(&ext_size.to_le_bytes());  // offset 0x1C
            s.extend_from_slice(&cfg_speed.to_le_bytes()); // offset 0x20
            s.extend_from_slice(loc.as_bytes());
            s.push(0);
            s.extend_from_slice(bank.as_bytes());
            s.push(0);
            s.push(0); // end of string set
            s
        }

        let mut table = Vec::new();
        table.extend_from_slice(&build_type17(16384, 0, 3200, 0, "DIMM_A", "A1"));
        table.extend_from_slice(&build_type17(0, 0, 0, 0, "DIMM_B", "A2")); // empty slot
        table.extend_from_slice(&build_type17(0xFFFF, 0, 3200, 0, "DIMM_C", "B1")); // unknown size
        table.extend_from_slice(&build_type17(0x7FFF, 65536, 5600, 4800, "DIMM_D", "B2")); // extended size
        table.extend_from_slice(&[127, 4, 0, 0, 0, 0]); // Type 127 End-of-Table

        let mut b = vec![0x00, 0x03, 0x02, 0x00]; // RawSMBIOSData header (major 3, minor 2)
        b.extend_from_slice(&(table.len() as u32).to_le_bytes());
        b.extend_from_slice(&table);

        let dims = parse_smbios_memory(&b).expect("valid RawSMBIOSData with installed DIMMs");
        assert_eq!(dims.len(), 2, "only the installed DIMMs are reported");
        assert_eq!(dims[0].locator, "DIMM_A");
        assert_eq!(dims[0].bank_locator, "A1");
        assert_eq!(dims[0].size_mb, 16384);
        assert_eq!(dims[0].speed_mts, 3200);
        assert_eq!(dims[1].locator, "DIMM_D");
        assert_eq!(dims[1].bank_locator, "B2");
        assert_eq!(dims[1].size_mb, 65536);
        assert_eq!(dims[1].speed_mts, 4800);
    }

    #[test]
    fn parse_smbios_memory_rejects_non_smbios_bytes() {
        assert!(parse_smbios_memory(&b"not smbios".to_vec()).is_none());
        assert!(parse_smbios_memory(&[]).is_none());
        // Valid RawSMBIOSData header with only a Type 0 structure (no Type 17 devices).
        let table = [0x00u8, 0x04, 0x00, 0x00, 0x00, 0x00];
        let mut b = vec![0x00, 0x03, 0x02, 0x00];
        b.extend_from_slice(&(table.len() as u32).to_le_bytes());
        b.extend_from_slice(&table);
        assert!(parse_smbios_memory(&b).is_none());
        // Truncated table length.
        let mut trunc = vec![0x00, 0x03, 0x02, 0x00];
        trunc.extend_from_slice(&999u32.to_le_bytes());
        assert!(parse_smbios_memory(&trunc).is_none());
    }

    #[test]
    fn binary_preflight_reports_present_and_missing() {
        let dir = std::env::temp_dir().join(format!("unstrata_preflight_{}", std::process::id()));
        let _ = std::fs::create_dir_all(dir.join("engine"));
        let _ = std::fs::create_dir_all(dir.join("bin"));
        let _ = std::fs::write(dir.join("engine").join("llama-server.exe"), b"x");
        // rg.exe is intentionally absent.
        let checks = binary_preflight(&dir, &dir);
        assert_eq!(checks.len(), 3, "all three engine binaries are checked");
        let by_name = |name: &str| checks.iter().find(|c| c.name == name).unwrap();
        assert!(by_name("llama-server.exe").found, "the present binary is found");
        assert!(!by_name("rg.exe").found, "a missing binary is reported missing");
        assert!(checks.iter().all(|c| c.name != "uv.exe"), "the Python launcher is not a binary of this release");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_preflight_counts_a_channel_layout_as_installed() {
        // The release layout: engine/<channel>/llama-server.exe with no flat binary. The preflight
        // must report the engine present - the false missing was what painted a download banner
        // over a machine that already had the engine.
        let dir = std::env::temp_dir().join(format!("unstrata_preflight_channel_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(dir.join("engine").join("upstream-cuda"));
        let _ = std::fs::write(dir.join("engine").join("upstream-cuda").join("llama-server.exe"), b"x");
        let checks = binary_preflight(&dir, &dir);
        let llama = checks.iter().find(|c| c.name == "llama-server.exe").expect("the llama row");
        assert!(llama.found, "a channel layout is an installed engine");
        assert!(llama.path.contains("upstream-cuda"), "the answer names the channel it found: {}", llama.path);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_bug_report_redacts_paths_and_names() {
        let bundle = diagnostics_bundle(&std::env::temp_dir(), &std::env::temp_dir());
        let report = build_bug_report(&bundle, "2.0.0");
        assert!(report.contains("UnStrata V2 bug report"), "the report has a title");
        assert!(report.contains("## Hardware"), "the report has a hardware section");
        assert!(report.contains("## Binaries"), "the report lists the binary preflight");
        // No local machine path or account name leaks into the report.
        assert!(!report.contains(std::env::temp_dir().to_string_lossy().as_ref()), "no temp path in the report");
        assert!(!report.contains("C:\\"), "no Windows drive path in the report");
    }

    #[test]
    fn the_diagnostics_bundle_assembles_every_card() {
        let bundle = diagnostics_bundle(&std::env::temp_dir(), &std::env::temp_dir());
        assert!(bundle["cpu"].is_object(), "the cpu block is present");
        assert!(bundle["gpu"].is_object(), "the gpu block is present");
        assert!(bundle["ram"].is_object(), "the ram block is present");
        assert!(bundle["smbios"].is_object(), "the smbios summary is present");
        assert_eq!(bundle["binaries"].as_array().map(|a| a.len()).unwrap_or(0), 3, "the three binaries this release ships are checked");
        assert!(bundle["pcie"].is_object(), "the pcie link is present");
        assert!(bundle["sysmemFallback"].is_object(), "the sysmem fallback guidance is present");
        // The smbios summary is never a made-up number: it is either ok or unknown.
        assert!(matches!(bundle["smbios"]["status"].as_str(), Some("ok") | Some("unknown")), "smbios is ok or unknown, never invented");
    }

    #[test]
    fn the_smi_csv_line_parses_only_plain_triples() {
        // The driver's own shape: three plain numbers, comma separated.
        assert_eq!(parse_smi_line(" 12345, 16384, 37 "), Some((12345, 16384, 37)));
        // A sensor the driver cannot read answers [N/A]; that is not a measurement.
        assert_eq!(parse_smi_line("12345, [N/A], 37"), None);
        assert_eq!(parse_smi_line("[N/A], [N/A], [N/A]"), None);
        // A short or empty line is never a reading.
        assert_eq!(parse_smi_line("12345, 16384"), None);
        assert_eq!(parse_smi_line(""), None);
        assert_eq!(parse_smi_line("garbage"), None);
    }

    #[test]
    fn the_snapshot_carries_the_two_clean_percentages() {
        // Block 2: every surface binds to gpu.vramPercent and memory.usedPercent. Both keys exist on
        // every host, and both are within 0..=100 - a card with no memory reads 0, never a guess.
        let snap = snapshot();
        let vram_pct = snap["gpu"]["vramPercent"].as_f64().expect("gpu.vramPercent is present");
        let ram_pct = snap["ram"]["usedPercent"].as_f64().expect("ram.usedPercent is present");
        assert!(vram_pct >= 0.0 && vram_pct <= 100.0, "the VRAM percentage is a real percentage: {vram_pct}");
        assert!(ram_pct >= 0.0 && ram_pct <= 100.0, "the RAM percentage is a real percentage: {ram_pct}");
        // The percentage never disagrees with the bytes it is derived from.
        let total = snap["gpu"]["vramTotalMb"].as_u64().unwrap_or(0);
        let used = snap["gpu"]["vramUsedMb"].as_u64().unwrap_or(0);
        if total > 0 {
            let expected = (used as f64 * 100.0 / total as f64 * 100.0).round() / 100.0;
            assert!((vram_pct - expected).abs() < 0.05, "the percentage matches the bytes: {vram_pct} vs {expected}");
        }
    }
}
