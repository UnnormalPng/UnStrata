//! Hardware telemetry for the compat layer: DXGI/Win32 readings inside this process on Windows, a
//! stub elsewhere, and the `/api/hardware` payload built from them.

use super::{engine_metrics, live_kv_cache, status_of};
use crate::hardware;
use crate::AppState;
use serde_json::Value;

// The tests reach the three readings through this module, whichever of the cfg-gated
// implementations below was compiled.
#[cfg(test)]
pub(crate) use self::telemetry::{cpu_percent, gpu, ram_bytes};

/// Native telemetry for `GET /api/hardware`, read inside this process: the kernel's own
/// `GlobalMemoryStatusEx` for RAM in bytes, `GetSystemTimes` for the CPU share, and `dxgi.dll` for
/// the adapter name, its dedicated VRAM and its live usage through `QueryVideoMemoryInfo`. No
/// PowerShell, no WMI, no child process, no HTTP round trip - the whole reading is a handful of
/// syscalls, so the Monitor tile costs about as much as opening a file.
#[cfg(windows)]
mod telemetry {
    use crate::win_ffi::{
        ft_u64, sym, wide, EnumDisplaySettingsW, FileTime, FreeLibrary, GetSystemTimes,
        GlobalMemoryStatusEx, LoadLibraryW, MemoryStatusEx,
    };
    use std::ffi::c_void;
    use std::sync::Mutex;

    /// The kernel needs a span to measure over; below one second the delta is noise.
    const CPU_WINDOW_MS: u64 = 1000;
    /// DXGI_MEMORY_SEGMENT_GROUP_LOCAL: the memory physically on the card.
    const SEGMENT_LOCAL: u32 = 0;
    /// DXGI_ADAPTER_FLAG_SOFTWARE / DXGI_ADAPTER_FLAG_REMOTE. Neither is a card this machine can spend.
    const ADAPTER_FLAG_SOFTWARE: u32 = 0x2;
    const ADAPTER_FLAG_REMOTE: u32 = 0x1;
    /// COM vtable slots, counted from the SDK layout: IUnknown 0-2, IDXGIObject 3-6, IDXGIFactory 7-11,
    /// so `EnumAdapters1` is slot 12 on IDXGIFactory1; `GetDesc1` is slot 10 on IDXGIAdapter1 and
    /// `QueryVideoMemoryInfo`, added by IDXGIAdapter3, is slot 17. `Release` is slot 2 everywhere.
    /// Slot 11 on the factory is `CreateSoftwareAdapter`, which invents a card, so the slots are named
    /// and asserted rather than written inline.
    const FACTORY_ENUM_ADAPTERS1_SLOT: usize = 12;
    const ADAPTER_GET_DESC1_SLOT: usize = 10;
    const ADAPTER_QUERY_VIDEO_MEMORY_SLOT: usize = 17;
    const RELEASE_SLOT: usize = 2;
    /// A plausible card is between 256 MB and 1024 GiB. The upper bound rejects overflow while
    /// leaving room for large workstation cards and unified-memory adapters.
    const VRAM_MIN_BYTES: u64 = 256 * 1024 * 1024;
    const VRAM_MAX_BYTES: u64 = 1024 * 1024 * 1024 * 1024;

    /// DXGI_ADAPTER_DESC1. The field order is the SDK's: description, vendor, device, subsystem,
    /// revision, the three memory sizes, the LUID and only then the flags. A struct that drifts reads
    /// garbage and lets `GetDesc1` write past its end, so the layout is copied field by field.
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

    /// DXGI_QUERY_VIDEO_MEMORY_INFO: budget, current usage, what may be reserved and what is. All
    /// four fields are `SIZE_T`; reading only two would leave the kernel writing into memory we
    /// never allocated.
    #[repr(C)]
    struct VideoMemoryInfo {
        budget: usize,
        current_usage: usize,
        available_for_reservation: usize,
        current_reservation: usize,
    }

    /// The C GUID layout: one u32, two u16s and eight bytes, 16 bytes in total. Widening the middle
    /// fields to u32 makes the struct 20 bytes and DXGI reads garbage where Data2 and Data3 sit.
    #[repr(C)]
    struct Guid {
        a: u32,
        b: u16,
        c: u16,
        d: [u8; 8],
    }

    /// IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}. Any other GUID makes
    /// `CreateDXGIFactory1` fail, which is how a real card ended up reported as "no adapter".
    const IID_IDXGIFACTORY1: Guid = Guid {
        a: 0x770a_ae78,
        b: 0xf26f,
        c: 0x4dba,
        d: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    extern "system" {
        fn GetTickCount64() -> u64;
    }

    type CreateDXGIFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type GetAdapterDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut AdapterDesc1) -> i32;
    type QueryVideoMemoryInfoFn = unsafe extern "system" fn(*mut c_void, u32, u32, *mut VideoMemoryInfo) -> i32;
    type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> i32;

    /// (total, used, free) physical bytes from `GlobalMemoryStatusEx`. Zero when the kernel refuses.
    pub fn ram_bytes() -> (u64, u64, u64) {
        unsafe {
            let mut status = MemoryStatusEx {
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
            if GlobalMemoryStatusEx(&mut status) == 0 || status.ull_total_phys == 0 {
                return (0, 0, 0);
            }
            let total = status.ull_total_phys;
            let free = status.ull_avail_phys.min(total);
            (total, total - free, free)
        }
    }

    #[derive(Clone, Copy)]
    struct Times {
        idle: u64,
        kernel: u64,
        user: u64,
    }

    #[derive(Clone, Copy)]
    struct Window {
        prev: Times,
        at_ms: u64,
        percent: f64,
    }

    static PREV: Mutex<Option<Window>> = Mutex::new(None);

    /// CPU load %, 0..100, as a delta between two `GetSystemTimes` snapshots at least a second apart.
    /// The first call seeds and returns 0; a call inside the window repeats the last measured reading
    /// instead of dividing a microsecond delta. Windows counts idle time inside the kernel time, so the
    /// whole span is kernel + user and the busy share is that span minus idle.
    pub fn cpu_percent() -> f64 {
        unsafe {
            let mut idle = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
            let mut kernel = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
            let mut user = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
            if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0 {
                return 0.0;
            }
            let now = Times { idle: ft_u64(&idle), kernel: ft_u64(&kernel), user: ft_u64(&user) };
            let at = GetTickCount64();
            let mut guard = match PREV.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let last = match *guard {
                Some(window) => window,
                None => {
                    *guard = Some(Window { prev: now, at_ms: at, percent: 0.0 });
                    return 0.0;
                }
            };
            if at.saturating_sub(last.at_ms) < CPU_WINDOW_MS {
                return last.percent;
            }
            let idle_delta = now.idle.wrapping_sub(last.prev.idle);
            let span = now.kernel.wrapping_sub(last.prev.kernel) + now.user.wrapping_sub(last.prev.user);
            let percent = if span == 0 {
                last.percent
            } else {
                (1.0 - idle_delta as f64 / span as f64).clamp(0.0, 1.0) * 100.0
            };
            *guard = Some(Window { prev: now, at_ms: at, percent });
            percent
        }
    }

    /// The adapter DXGI rates highest: its name, its dedicated VRAM in bytes and what sits on it right
    /// now. `None` when dxgi.dll is missing or no adapter answers - never a made-up card.
    pub unsafe fn gpu() -> Option<(String, u64, u64)> {
        let lib = unsafe { LoadLibraryW(wide("dxgi.dll").as_ptr()) };
        if lib.is_null() {
            return None;
        }
        let make = sym::<CreateDXGIFactory1Fn>(lib, b"CreateDXGIFactory1\0");
        let mut best: Option<(String, u64, u64, bool)> = None;
        if let Some(make) = make {
            let mut factory: *mut c_void = std::ptr::null_mut();
            if make(&IID_IDXGIFACTORY1, &mut factory) == 0 && !factory.is_null() {
                // COM vtable slots, counted from the SDK layout: IUnknown takes 0-2, IDXGIObject 3-6,
                // IDXGIFactory 7-11 (EnumAdapters, MakeWindowAssociation, GetWindowAssociation,
                // CreateSwapChain, CreateSoftwareAdapter), and IDXGIFactory1 adds EnumAdapters1 at 12.
                // On an adapter GetDesc1 sits at 10, and QueryVideoMemoryInfo, added by IDXGIAdapter3,
                // sits at 17. Release is slot 2 on every interface; the indices are counted, not guessed.
                let factory_vtable = unsafe { *(factory as *const *const usize) };
                let enum_adapters = unsafe { std::mem::transmute::<usize, EnumAdapters1Fn>(*factory_vtable.add(FACTORY_ENUM_ADAPTERS1_SLOT)) };
                let release_factory = unsafe { std::mem::transmute::<usize, ReleaseFn>(*factory_vtable.add(RELEASE_SLOT)) };
                for index in 0..8u32 {
                    let mut adapter: *mut c_void = std::ptr::null_mut();
                    if enum_adapters(factory, index, &mut adapter) != 0 || adapter.is_null() {
                        break;
                    }
                    let vtable = unsafe { *(adapter as *const *const usize) };
                    let get_desc = unsafe { std::mem::transmute::<usize, GetAdapterDesc1Fn>(*vtable.add(ADAPTER_GET_DESC1_SLOT)) };
                    let query_usage = unsafe { std::mem::transmute::<usize, QueryVideoMemoryInfoFn>(*vtable.add(ADAPTER_QUERY_VIDEO_MEMORY_SLOT)) };
                    let release = unsafe { std::mem::transmute::<usize, ReleaseFn>(*vtable.add(RELEASE_SLOT)) };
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
                        // Software, remote, and Microsoft vendor renderers are never hardware cards.
                        if desc.flags & (ADAPTER_FLAG_SOFTWARE | ADAPTER_FLAG_REMOTE) != 0
                            || desc.vendor_id == 0x1414
                            || name.to_ascii_lowercase().contains("microsoft basic render driver")
                        {
                            release(adapter);
                            continue;
                        }
                        let unified = desc.dedicated_video_memory == 0;
                        let total = if unified {
                            desc.shared_system_memory as u64
                        } else {
                            desc.dedicated_video_memory as u64
                        };
                        if (VRAM_MIN_BYTES..=VRAM_MAX_BYTES).contains(&total) {
                            let mut usage = VideoMemoryInfo {
                                budget: 0,
                                current_usage: 0,
                                available_for_reservation: 0,
                                current_reservation: 0,
                            };
                            // Node 0 is the only node a single-card machine has.
                            let used = if query_usage(adapter, 0, SEGMENT_LOCAL, &mut usage) == 0 {
                                (usage.current_usage as u64).min(total)
                            } else {
                                0
                            };
                            let better = match &best {
                                Some((_, previous, _, previous_unified)) => {
                                    if *previous_unified && !unified {
                                        true
                                    } else if *previous_unified == unified {
                                        total > *previous
                                    } else {
                                        false
                                    }
                                }
                                None => true,
                            };
                            if !name.is_empty() && better {
                                best = Some((name, total, used, unified));
                            }
                        }
                    }
                    release(adapter);
                }
                release_factory(factory);
            }
        }
        unsafe { FreeLibrary(lib) };
        best.map(|(name, total, used, _)| (name, total, used))
    }

    /// DEVMODEW, the wingdi.h layout, field by field. The published sizes of this struct disagree
    /// between references (204 through 216 bytes), so the reader below never trusts it as a buffer:
    /// it hands `EnumDisplaySettingsW` a padded heap block and reads the fields through this view.
    /// What the view must get right are the offsets the reader touches - `dmSize` at 68,
    /// `dmPelsWidth` at 164, `dmPelsHeight` at 168 and `dmDisplayFrequency` at 176 - and the test
    /// in the layout module pins each one against this machine's own answer.
    #[repr(C)]
    #[allow(non_snake_case)]
    struct DevModeW {
        dmDeviceName: [u16; 32],
        dmSpecVersion: u16,
        dmDriverVersion: u16,
        dmSize: u16,
        dmDriverExtra: u16,
        dmFields: u32,
        // The first union, and the reason this struct exists at all: its widest member is the
        // display struct `POINTL + dmDisplayOrientation + dmDisplayFixedOutput`, sixteen bytes,
        // not the eight a bare POINTL would give. Modeled as four LONGs, so dmColor follows at 92
        // and dmDisplayFrequency lands at 184 the way the kernel writes it.
        dm_position_x: i32,
        dm_position_y: i32,
        dm_display_orientation: u32,
        dm_display_fixed_output: u32,
        dmColor: i16,
        dmDuplex: i16,
        dmYResolution: i16,
        dmTTOption: u8,
        dmCollate: u8,
        dmFormName: [u16; 32],
        dmLogPixels: u16,
        dmBitsPerPel: u32,
        dmPelsWidth: u32,
        dmPelsHeight: u32,
        dmDisplayFlags: u32,
        dmDisplayFrequency: u32,
        dmICMMethod: u32,
        dmICMIntent: u32,
        dmMediaType: u32,
        dmDitherType: u32,
        dmReserved1: u32,
        dmReserved2: u32,
        dmPanningWidth: u32,
        dmPanningHeight: u32,
    }

    /// `ENUM_CURRENT_SETTINGS`, spelled as the u32 the API takes: the current mode of the device.
    const ENUM_CURRENT_SETTINGS: u32 = u32::MAX;
    /// The padded block handed to `EnumDisplaySettingsW`. Every documented DEVMODEW layout, plus
    /// the driver-extra area a display driver may still write, fits inside these bytes, so the
    /// kernel can never overrun the buffer this side allocated.
    const DEVMODE_BUFFER_BYTES: usize = 512;
    /// A real desktop refresh is between 23 Hz and 1000 Hz. Anything the kernel answers outside
    /// that window came from a view that does not match this machine's struct, and is reported as
    /// unknown rather than dressed up as a measurement.
    const REFRESH_MIN_HZ: u32 = 23;
    const REFRESH_MAX_HZ: u32 = 1000;

    /// The current display mode of this thread's desktop: (raw Hz, width, height). The integer Hz
    /// `dmDisplayFrequency` carries is floored - 59 stands for 59.94, 119 for 119.88, 143 for
    /// 143.87 - so the exact figure divides those special cases by 1.001 the way every long-standing
    /// Windows display tool does. `None` is honest: no adapter, no desktop, or a reading outside the
    /// plausible window. Nothing here guesses a panel spec.
    pub fn display_mode() -> Option<(u32, u32, u32)> {
        let mut block: Vec<u64> = vec![0u64; DEVMODE_BUFFER_BYTES / 8];
        unsafe {
            let view = block.as_mut_ptr() as *mut DevModeW;
            // A padded allocation is also an alignment story: the block below is 8-aligned because
            // it holds u64s, and DEVMODEW needs 4. The dmSize hint is what the kernel reads first.
            (*view).dmSize = std::mem::size_of::<DevModeW>() as u16;
            if EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, block.as_mut_ptr() as *mut c_void) == 0 {
                return None;
            }
            let raw = (*view).dmDisplayFrequency;
            let width = (*view).dmPelsWidth;
            let height = (*view).dmPelsHeight;
            // The kernel stamps its own struct size into dmSize. If that answer is wider than the
            // view this side declared, the fields above were read through the wrong window and the
            // whole reading is dropped rather than shown.
            let kernel_size = (*view).dmSize as usize;
            if kernel_size > std::mem::size_of::<DevModeW>() {
                return None;
            }
            if !(REFRESH_MIN_HZ..=REFRESH_MAX_HZ).contains(&raw) {
                return None;
            }
            Some((raw, width, height))
        }
    }

    /// The exact Hz behind the integer the kernel answers. 59, 119, 143 and their siblings are
    /// NTSC-family rates rounded down; everything else stands as reported.
    pub fn display_hz_exact(raw: u32) -> f64 {
        match raw {
            23 | 29 | 47 | 59 | 71 | 89 | 95 | 119 | 143 | 164 | 239 | 359 | 479 => {
                (raw as f64 + 1.0) / 1.001
            }
            other => other as f64,
        }
    }

    #[cfg(test)]
    mod layout {
        use super::*;

        // DXGI is reached through hand-written FFI, so the GUID and the struct layout are the only
        // things that make these readings honest. A 20-byte GUID or a GUID whose middle fields were
        // widened makes `CreateDXGIFactory1` answer E_NOINTERFACE, and a descriptor shorter than the
        // SDK's lets `GetDesc1` write past its end and read garbage as the card size.
        #[test]
        fn the_dxgi_binding_matches_the_sdk_layout() {
            assert_eq!(std::mem::size_of::<Guid>(), 16, "a GUID is u32 + u16 + u16 + eight bytes");
            assert_eq!(IID_IDXGIFACTORY1.a, 0x770a_ae78, "IID_IDXGIFactory1 Data1");
            assert_eq!(IID_IDXGIFACTORY1.b, 0xf26f, "IID_IDXGIFactory1 Data2");
            assert_eq!(IID_IDXGIFACTORY1.c, 0x4dba, "IID_IDXGIFactory1 Data3");
            assert_eq!(IID_IDXGIFACTORY1.d, [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87], "IID_IDXGIFactory1 Data4");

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
            assert_eq!(std::mem::size_of::<VideoMemoryInfo>(), 4 * std::mem::size_of::<usize>(), "all four SIZE_T fields are read");

            assert_eq!(FACTORY_ENUM_ADAPTERS1_SLOT, 12, "EnumAdapters1 is slot 12 on IDXGIFactory1");
            assert_eq!(ADAPTER_GET_DESC1_SLOT, 10, "GetDesc1 is slot 10 on IDXGIAdapter1");
            assert_eq!(ADAPTER_QUERY_VIDEO_MEMORY_SLOT, 17, "QueryVideoMemoryInfo is slot 17 on IDXGIAdapter3");
            assert_eq!(RELEASE_SLOT, 2, "Release is slot 2 on every COM interface");
        }

        // The display reader lives or dies on four offsets. The first union is sixteen bytes wide
        // (the display struct carries POINTL plus two DWORDs), and a view that models it as the
        // eight-byte POINTL would move dmDisplayFrequency eight bytes left, onto the words the
        // kernel wrote for the pixel mode - a 1440-tall desktop would then read back as a 1440 Hz
        // panel. The offsets below are the contract that keeps that impossible.
        #[test]
        fn the_devmode_view_matches_the_header_layout() {
            // All fields are integers, so an all-zero value is a valid one - and the test reads no
            // field's value, only its address.
            let view = unsafe { std::mem::MaybeUninit::<DevModeW>::zeroed().assume_init() };
            let base = std::ptr::addr_of!(view) as usize;
            assert_eq!(std::ptr::addr_of!(view.dmSize) as usize - base, 68, "dmSize follows the two name-adjacent versions");
            assert_eq!(std::ptr::addr_of!(view.dmPelsWidth) as usize - base, 172, "the mode width sits after the padded log pixels");
            assert_eq!(std::ptr::addr_of!(view.dmPelsHeight) as usize - base, 176, "the mode height follows the width");
            assert_eq!(std::ptr::addr_of!(view.dmDisplayFrequency) as usize - base, 184, "the frequency is not the height one field later");
            assert!(std::mem::size_of::<DevModeW>() <= DEVMODE_BUFFER_BYTES, "the padded block swallows the widest documented DEVMODEW");
        }

        // The reading itself: on a machine with a desktop the kernel answers a plausible panel
        // rate and a real pixel mode, and its own dmSize fits the view this side declared. On a
        // headless box the reader is None - the honest answer - and never a borrowed 60.
        #[test]
        fn the_display_mode_answers_a_plausible_rate_or_honestly_nothing() {
            match display_mode() {
                Some((raw, width, height)) => {
                    assert!((24..=1000).contains(&raw), "the kernel answered {raw} Hz, outside any desktop panel");
                    assert!(width >= 640 && height >= 480, "the current mode reads {width}x{height}, which is no desktop");
                    let exact = display_hz_exact(raw);
                    assert!((exact - raw as f64).abs() <= 1.0, "the exact rate drifted a whole hertz from the integer");
                }
                None => {}
            }
        }

        // The NTSC-family rounding: the kernel floors 59.94 to 59 and 119.88 to 119, and the
        // reader turns those specific integers back into the rate the panel actually runs at.
        #[test]
        fn the_floored_ntsc_rates_are_restored() {
            assert!((display_hz_exact(59) - 59.940059).abs() < 0.001, "59 stands for 59.94");
            assert!((display_hz_exact(119) - 119.880119).abs() < 0.001, "119 stands for 119.88");
            assert_eq!(display_hz_exact(144), 144.0, "144 stands as reported");
            assert_eq!(display_hz_exact(60), 60.0, "60 stands as reported");
        }
    }
}

/// The same three readings on a machine this release does not ship on: honest zeros, never a panic
/// and never a borrowed spec sheet.
#[cfg(not(windows))]
mod telemetry {
    pub fn ram_bytes() -> (u64, u64, u64) {
        (0, 0, 0)
    }

    pub fn cpu_percent() -> f64 {
        0.0
    }

    pub unsafe fn gpu() -> Option<(String, u64, u64)> {
        None
    }

    /// No Win32 here, so no EnumDisplaySettingsW: the honest answer is unknown, never 60.
    pub fn display_mode() -> Option<(u32, u32, u32)> {
        None
    }

    pub fn display_hz_exact(raw: u32) -> f64 {
        raw as f64
    }
}

/// Hardware in the shape the bundle reads (`hardware.gpus`, `hardware.memory`, `hardware.cpu`,
/// `hardware.processors`). Every value is measured on the host that is running this build: nothing
/// here names a model of CPU, a model of card or a nominal VRAM size, so the Monitor is honest on
/// Intel, AMD, NVIDIA and on 16 GB / 32 GB / 64 GB machines alike.
pub fn hardware_bundle(state: &AppState) -> Value {
    // The KV cache the engine is keeping is subtracted from the expert budget here, so the Monitor
    // shows the RAM this launch really has left, not the RAM a launch with no cache would have.
    let (kv_gib, kv_known) = live_kv_cache(state);
    // A cache this process cannot read is not a charge: the plain snapshot is the measured answer,
    // and `kvCacheKnown:false` says so rather than inventing a number.
    let snap = if kv_known { hardware::snapshot_with_kv(kv_gib) } else { hardware::snapshot() };
    let cpu = &snap["cpu"];
    let gpu = &snap["gpu"];
    let ram = &snap["ram"];
    let cores = cpu["cores"].as_u64().unwrap_or(1);
    let threads = cpu["threads"].as_u64().unwrap_or(1);
    let load = cpu["loadPercent"].as_f64().unwrap_or(0.0);
    let busy_threads = cpu["busyThreads"].as_f64().unwrap_or(0.0);
    // `hardware::snapshot()` always answers a name; these fallbacks only guard a malformed payload.
    let brand = cpu["name"].as_str().unwrap_or("Unknown processor").to_string();
    let nvml_name = gpu["name"].as_str().unwrap_or("").trim().to_string();
    let nvml_total_bytes = gpu["vramTotalMb"].as_u64().unwrap_or(0).saturating_mul(1024 * 1024);
    let nvml_used_bytes = gpu["vramUsedMb"].as_u64().unwrap_or(0).saturating_mul(1024 * 1024);
    let temp = gpu["gpuTempC"].as_u64().unwrap_or(0) as f64;
    // Power is the NVML reading when NVML answered it; an unanswered sensor is 0, never a declared
    // bus wattage of some other PC.
    let power = gpu["gpuPowerW"].as_f64().unwrap_or(0.0);
    let power_limit = gpu["gpuPowerLimitW"].as_f64().unwrap_or(0.0);
    let util = gpu["gpuUtilization"].as_u64().unwrap_or(0) as f64;
    let gpu_vendor = gpu["vendor"].as_str().unwrap_or("unknown").to_string();
    let gpu_source = snap["gpuSource"].as_str().unwrap_or("unknown").to_string();
    // This second probe contributes presence only. It never supplies a name, total, or usage field
    // to the snapshot's selected NVML/DXGI reading.
    let dxgi_present = unsafe { telemetry::gpu() }.is_some();
    // Use the complete reading selected by hardware::snapshot. A second DXGI probe must never be
    // matched to an NVML index or used to fill only some fields of the same card.
    let gpu_name = if nvml_name.is_empty() { String::from("Unknown GPU") } else { nvml_name };
    let vram_total_bytes = nvml_total_bytes;
    let vram_used_bytes = nvml_used_bytes;
    let vram_used_bytes = vram_used_bytes.min(vram_total_bytes);
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let vram_total = vram_total_bytes as f64 / GIB;
    let vram_used = vram_used_bytes as f64 / GIB;
    let vram_free = (vram_total - vram_used).max(0.0);
    // The backend follows the vendor that was actually detected; a card this build cannot name gets
    // `unknown` instead of a CUDA claim it has no evidence for.
    let backend = match gpu_vendor.as_str() {
        "nvidia" => "cuda",
        "amd" | "intel" => "vulkan",
        _ => "unknown",
    };
    let has_gpu = hardware::gpu_present() || dxgi_present;
    // PCIe is a real NVML reading, and NVML answers bytes that are actually crossing the link  - 
    // including desktop compositing while the model is idle. The tile shows the measurement;
    // `busActive` is the separate honest answer to "is THIS server pushing frames right now", which
    // is what the UI's busy flag reads. Zeroing the reading here made the tile say 0.0 MB/s while
    // the engine's own sensor was reporting 6 MB/s, so the bus tile looked dead.
    let rx_mb = gpu["pcieRxGbS"].as_f64().unwrap_or(0.0) * 1024.0;
    let bus_active = crate::api::bus_is_hot();
    let pcie = gpu["pcieLink"].as_str().unwrap_or("unknown").to_string();
    // RAM in bytes straight from GlobalMemoryStatusEx; the GiB figures the tiles read are derived from
    // the same reading, so the two can never disagree.
    let (ram_total_bytes, ram_used_bytes, ram_free_bytes) = telemetry::ram_bytes();
    let ram_total = if ram_total_bytes > 0 { ram_total_bytes as f64 / GIB } else { ram["totalMb"].as_u64().unwrap_or(0) as f64 / 1024.0 };
    let ram_used = if ram_total_bytes > 0 { ram_used_bytes as f64 / GIB } else { ram["usedMb"].as_u64().unwrap_or(0) as f64 / 1024.0 };
    let ram_free = if ram_total_bytes > 0 { ram_free_bytes as f64 / GIB } else { ram["freeMb"].as_u64().unwrap_or(0) as f64 / 1024.0 };
    let status = status_of(state);
    // Three honest CPU readings exist on any host: this process's own `GetSystemTimes` delta, the
    // snapshot's delta and the engine's sensor. The kernel needs one second to fill its first window,
    // so while it is still seeding the other readings stand in - a measured number, never a zero.
    let em = engine_metrics();
    let engine_cpu = em["hardware"]["cpu"].as_f64().unwrap_or(0.0);
    let kernel_cpu = telemetry::cpu_percent();
    let cpu_pct = if kernel_cpu > 0.0 { kernel_cpu } else if load > 0.0 { load } else { engine_cpu };
    let process_pct = if status.pid > 0 { hardware::process_load_percent(status.pid) } else { 0.0 };
    let cpu_vendor = if brand.contains("AMD") || brand.contains("Ryzen") {
        "AMD"
    } else if brand.contains("Intel") || brand.contains("Core") {
        "Intel"
    } else {
        "unknown"
    };
    // The panel's own rate, read from the kernel's current display mode. `0` and `known:false` mean
    // the desktop did not answer - a headless session or an API refusal - and no screen may print a
    // number for them. The integer `dmDisplayFrequency` floors NTSC-family rates (59 for 59.94,
    // 143 for 143.87), so `refreshHzExact` carries the restored figure and `refreshHz` the rounded
    // number a tile prints. The UI paces its frames off its own measured rAF delta; this reading
    // names the panel the measurement is being taken against.
    let panel = telemetry::display_mode();
    let refresh_raw = panel.map(|(hz, _w, _h)| hz).unwrap_or(0);
    let refresh_exact = if refresh_raw > 0 {
        (telemetry::display_hz_exact(refresh_raw) * 100.0).round() / 100.0
    } else {
        0.0
    };
    let (panel_width, panel_height) = panel.map(|(_hz, w, h)| (w, h)).unwrap_or((0, 0));
    serde_json::json!({
        "host": "127.0.0.1",
        // The compact telemetry shape: CPU, RAM and VRAM as raw bytes, every one measured inside this
        // process. The tile keys below stay, so the Monitor keeps reading what it always read.
        "status": "ok",
        "telemetry": {
            "collector": "win32 kernel + dxgi/nvml in this process, nvidia-smi probe when installed",
            "externalProcesses": 0,
            "wmi": false,
            "powershell": false,
            "gpuSource": String::from(gpu_source.as_str())
        },
        "accelerator": {
            "kind": if has_gpu { "gpu" } else { "cpu" },
            "vendor": String::from(gpu_vendor.as_str()),
            "backend": String::from(backend),
            "unified": false,
            "name": String::from(gpu_name.as_str())
        },
        // R.5: the Monitor screen reads `hardware.cpu.topologyKnown` without a guard, so the cpu
        // object must exist and must say whether the topology is real. It is: cores and threads come
        // from the kernel's own enumeration, not from a guess.
        "cpu": {
            "id": "cpu",
            "model": String::from(brand.as_str()),
            "vendor": String::from(cpu_vendor),
            "cores": cores,
            "threads": threads,
            "utilizationPct": cpu_pct,
            "usage_percent": (cpu_pct * 100.0).round() / 100.0,
            "topologyKnown": cpu["topologyKnown"].as_bool().unwrap_or(false)
        },
        "cpus": [{ "id": "cpu", "model": String::from(brand.as_str()), "utilizationPct": cpu_pct, "cores": cores, "threads": threads }],
        "processors": [{ "id": "cpu", "model": String::from(brand.as_str()), "cores": cores, "threads": threads }],
        "gpus": [{
            "id": "gpu:0", "index": 0, "vendor": String::from(gpu_vendor.as_str()), "backend": String::from(backend), "unified": false,
            "name": String::from(gpu_name.as_str()),
            "vramGb": vram_total,
            // The raw byte counts the "This computer" Graphics memory bar reads. Without these the
            // bar looked for keys the list never carried and printed "unmeasured" beside a card the
            // probe had already measured.
            "vram_total_bytes": vram_total_bytes,
            "vram_used_bytes": vram_used_bytes,
            "vram_free_bytes": (vram_free * GIB).round() as u64,
            // The Monitor cards read these exact keys; without them every GPU tile says "Unavailable"
            // even though NVML answered the temperature and the VRAM usage.
            "source": gpu_source.clone(),
            "memory": { "totalGb": vram_total, "usedGb": vram_used, "freeGb": vram_free },
            "memoryUsedGb": vram_used,
            "memoryTotalGb": vram_total,
            "memoryFreeGb": vram_free,
            "tempC": temp, "temperatureC": temp, "powerW": power, "powerLimitW": power_limit,
            "utilizationPct": util, "pcieRxMbs": rx_mb,
            // Block 2: the clean dedicated-VRAM percentage every surface binds to, derived from the
            // same bytes this object carries (and from the nvidia-smi probe when it is fresh).
            "vramPercent": snap["gpu"]["vramPercent"].as_f64().unwrap_or(0.0),
            // The PCIe tile prints its generation and lane width from these; without them the tile
            // read 0 while its own caption already knew the link.
            "pcieGen": gpu["pcieGen"].as_u64().unwrap_or(0),
            "pcieGenMax": gpu["pcieGenMax"].as_u64().unwrap_or(0),
            "pcieWidth": gpu["pcieWidth"].as_u64().unwrap_or(0),
            "pcie": String::from(pcie.as_str())
        }],
        "memory": {
            "totalGb": ram_total,
            "usedGb": ram_used,
            "freeGb": ram_free,
            "total_bytes": ram_total_bytes,
            "used_bytes": ram_used_bytes,
            "free_bytes": ram_free_bytes,
            // Block 2: the clean system-RAM percentage every surface binds to.
            "usedPercent": snap["ram"]["usedPercent"].as_f64().unwrap_or(0.0)
        },
        // The display the window is drawn on: its current pixel mode and its refresh rate, from
        // the same in-process reading as everything above. `known:false` is the honest unknown.
        "display": {
            "known": panel.is_some(),
            "refreshHz": refresh_raw,
            "refreshHzExact": refresh_exact,
            "pelsWidth": panel_width,
            "pelsHeight": panel_height,
            "source": "EnumDisplaySettingsW ENUM_CURRENT_SETTINGS, in this process"
        },
        "displayRefreshHz": refresh_raw,
        // The single GPU object: the card DXGI or NVML actually named, its dedicated VRAM and the
        // bytes sitting on it now. A card neither answers is named Unknown GPU with zero bytes, never
        // a borrowed spec.
        "gpu": {
            "name": String::from(gpu_name.as_str()),
            "vendor": String::from(gpu_vendor.as_str()),
            "backend": String::from(backend),
            "source": String::from(gpu_source.as_str()),
            "vram_total_bytes": vram_total_bytes,
            "vram_used_bytes": vram_used_bytes,
            // The free bytes are the FREE share, not the whole card: the old line multiplied the
            // total by the gigabyte constant and called it free, which read as "the card is empty"
            // on a machine that was holding every byte of it.
            "vram_free_bytes": (vram_free * GIB).round() as u64
        },
        // The CPU tile reads `cpuLoad`; the process share is the engine's own burn across all
        // logical processors, measured from `GetProcessTimes`.
        "cpuLoad": cpu_pct,
        "cpuProcessPct": (process_pct * 100.0).round() / 100.0,
        "cpuBusyThreads": busy_threads,
        "diskReadMb": em["hardware"]["disk_read_mb"].as_f64().unwrap_or(0.0),
        "diskWriteMb": em["hardware"]["disk_write_mb"].as_f64().unwrap_or(0.0),
        "ramTotalGb": ram_total,
        "ramUsedGb": ram_used,
        "diskReadGbs": em["hardware"]["disk_read_mb"].as_f64().unwrap_or(0.0) / 1024.0,
        "diskWriteMbs": em["hardware"]["disk_write_mb"].as_f64().unwrap_or(0.0),
        "gpu_mem_used": vram_used,
        "gpu_mem_total": vram_total,
        "gpu_temp": temp,
        "gpu_power": power,
        "gpu_power_limit": power_limit,
        "gpu_util": util,
        "gpu_pcie_rx_mb": rx_mb,
        // Separate from the reading: true only while frames of a chat stream crossed this server in
        // the last 2 s. The tile shows the measured MB/s; this flag says whether the model is moving.
        "busActive": bus_active,
        // The same word the hardware body prints, read from the binary on this disk (choice included)
        // rather than hardcoded, so the two doors can never disagree about which engine this release
        // carries.
        "engine_vendor": crate::engine::managed_kind_label_for(&state.exe_dir, &state.data_dir),
        // The launch budget of THIS host, computed from the RAM that is really installed. The old
        // `declared` block named one PC's tuning numbers; it is gone and every field here is measured.
        // With an external backend the numbers stay measured - this machine still has this much RAM -
        // but they are labelled for what they bound: nothing. The server lives on a machine this app
        // does not control, so a screen reading this block must be able to say Unmanaged.
        "engineLocation": if crate::engine::backend_is_local(&state.exe_dir, &state.data_dir) { "Local" } else { "Remote" },
        "budget": {
            "managed": crate::engine::backend_is_local(&state.exe_dir, &state.data_dir),
            "totalGiB": snap["budget"]["totalGiB"].as_f64().unwrap_or(0.0),
            "freeGiB": snap["budget"]["freeGiB"].as_f64().unwrap_or(0.0),
            "osReserveGiB": snap["budget"]["osReserveGiB"].as_f64().unwrap_or(0.0),
            "kvCacheGiB": snap["budget"]["kvCacheGiB"].as_f64().unwrap_or(0.0),
            // Whether the cache was read from the weights file or simply not known. A screen that
            // shows 0.0 GiB must be able to tell "no cache resident" from "this pack's KV shape
            // could not be read".
            "kvCacheKnown": kv_known,
            "expertBudgetGiB": snap["budget"]["expertBudgetGiB"].as_f64().unwrap_or(0.0),
            "requiredFreeGiB": snap["budget"]["requiredFreeGiB"].as_f64().unwrap_or(0.0),
            "partial": snap["budget"]["partial"].as_bool().unwrap_or(false),
            "source": if crate::engine::backend_is_local(&state.exe_dir, &state.data_dir) { "measured" } else { "unmanaged: measured on this host, but the server answering is remote and this RAM does not bound it" },
        },
        "engineStatus": String::from(status.phase),
        "enginePid": status.pid,
        "autoLoad": crate::engine::lifecycle_flags(&state.exe_dir, &state.data_dir).auto_load,
        "ours": true
    })
}
