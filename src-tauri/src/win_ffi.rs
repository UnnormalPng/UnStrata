//! One home for the Win32 FFI this crate links against, and the small helpers that read it.
//!
//! Before this module existed the same `extern "system"` declarations were written again in
//! `main.rs`, `engine.rs`, `hardware.rs`, `pixel.rs`, `desktop_vision.rs` and `win.rs`. The signatures
//! below are the ones those modules already agreed on, field for field and ABI for ABI: `EnumWindows`
//! keeps the WNDENUMPROC shape (`unsafe extern "system" fn(hwnd, lparam) -> BOOL`) and `GetProcAddress`
//! keeps the byte-pointer name, so a callback declared in one module is the same type the kernel sees.
//!
//! The structs are declared once here too. `MEMORYSTATUSEX`, `FILETIME` and `RECT` are layout
//! contracts, not per-module copies: a struct that drifts by one field reads garbage, so there is
//! exactly one definition of each and every caller uses it.
//!
//! Nothing here decides policy. A handle is opened, read and closed. Whether a pid counts as alive is
//! answered by the two helpers at the bottom, which keep the two questions the app asks apart: "can I
//! open it" (`process_alive`) and "is it still running rather than exited" (`process_still_active`).
//! Off Windows every entry is a stub that reports failure, so the crate still compiles and the
//! callers keep taking the paths they take on a machine with no kernel here.

use std::ffi::c_void;
use std::ffi::OsStr;
#[cfg(target_os = "windows")]
use std::os::windows::ffi::OsStrExt;

/// `PROCESS_QUERY_LIMITED_INFORMATION`: enough to read a pid's image name and exit code.
pub const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
/// `SYNCHRONIZE`: a wait on a process handle needs this right, so a query handle carries both.
pub const SYNCHRONIZE: u32 = 0x0010_0000;
/// `WAIT_TIMEOUT`: returned by `WaitForSingleObject` with timeout 0 while the process is still running.
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;

/// `DRIVE_FIXED`: a local hard disk, as opposed to removable or network. The only drive type the
/// disk benchmark enumerates, so a card reader or a network share never gets a read benchmark.
pub const DRIVE_FIXED: u32 = 0x3;
/// `FILE_FLAG_NO_BUFFERING`: bypass the I/O buffer. The kernel then requires both the buffer and the
/// transfer size to be a multiple of the sector size (4096), or `ReadFile`/`WriteFile` answer
/// `ERROR_INVALID_PARAMETER` (87). The benchmark allocates its buffer with that alignment.
pub const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
/// `CREATE_NEW`: create the file only if it does not exist; refused when it already is.
pub const CREATE_NEW: u32 = 1;
/// `OPEN_EXISTING`: open a file that must already exist.
pub const OPEN_EXISTING: u32 = 3;
/// `GENERIC_READ` / `GENERIC_WRITE`: the access rights for a read or write handle.
pub const GENERIC_READ: u32 = 0x8000_0000;
pub const GENERIC_WRITE: u32 = 0x4000_0000;
/// `FILE_SHARE_READ` / `FILE_SHARE_WRITE`: the share mode for a file opened for reading or writing.
pub const FILE_SHARE_READ: u32 = 1;
pub const FILE_SHARE_WRITE: u32 = 2;

/// `MEMORYSTATUSEX`, the documented layout, field for field. `dwLength` must be written before the
/// call or the API returns FALSE, which is the classic way this reading silently reports nothing.
#[repr(C)]
#[allow(non_snake_case)]
pub struct MemoryStatusEx {
    pub dw_length: u32,
    pub dw_memory_load: u32,
    pub ull_total_phys: u64,
    pub ull_avail_phys: u64,
    pub ull_total_page_file: u64,
    pub ull_avail_page_file: u64,
    pub ull_total_virtual: u64,
    pub ull_avail_virtual: u64,
    pub ull_avail_extended_virtual: u64,
}

/// `FILETIME`: two 32-bit halves of a 64-bit count of 100-nanosecond ticks.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
pub struct FileTime {
    pub dw_low_date_time: u32,
    pub dw_high_date_time: u32,
}

/// `RECT`, the shape `GetWindowRect` and `GetClientRect` write.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WinRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

const _: () = assert!(std::mem::size_of::<MemoryStatusEx>() == 64, "MEMORYSTATUSEX is 64 bytes on x64");
const _: () = assert!(std::mem::offset_of!(MemoryStatusEx, ull_total_phys) == 8, "ullTotalPhys is at offset 8");
const _: () = assert!(std::mem::offset_of!(MemoryStatusEx, ull_avail_extended_virtual) == 56, "ullAvailExtendedVirtual is at offset 56");
const _: () = assert!(std::mem::size_of::<FileTime>() == 8, "FILETIME is 8 bytes");
const _: () = assert!(std::mem::offset_of!(FileTime, dw_high_date_time) == 4, "dwHighDateTime is at offset 4");
const _: () = assert!(std::mem::size_of::<WinRect>() == 16, "RECT is 16 bytes");
const _: () = assert!(std::mem::offset_of!(WinRect, right) == 8, "RECT.right is at offset 8");
const _: () = assert!(std::mem::offset_of!(WinRect, bottom) == 12, "RECT.bottom is at offset 12");

/// `WNDENUMPROC`, declared once. `EnumWindows` and every callback this crate passes to it are the
/// same type, so the linker sees one signature for one symbol.
pub type EnumProc = unsafe extern "system" fn(hwnd: *mut c_void, extra: isize) -> i32;

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
extern "system" {
    pub fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
    pub fn CloseHandle(handle: *mut c_void) -> i32;
    pub fn GetExitCodeProcess(process: *mut c_void, code: *mut u32) -> i32;
    pub fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    pub fn ReleaseMutex(handle: *mut c_void) -> i32;
    pub fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    pub fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
    pub fn GetDiskFreeSpaceExW(directory: *const u16, free: *mut u64, total: *mut u64, avail: *mut u64) -> i32;
    // The disk census the monitor's Storage card walks: `GetLogicalDrives` returns the bitmask of the
    // letters that exist (bit N set means drive letter A+N is present), and `GetDriveTypeW` says what
    // kind of volume each letter is. Both are read-only and need no admin rights, so the card can list
    // every fixed drive the user can see.
    pub fn GetLogicalDrives() -> u32;
    pub fn GetDriveTypeW(path: *const u16) -> u32;
    // The unbuffered read benchmark opens a temp file with these. `CreateFileW` takes the full
    // create word (name, access, share, security descriptor, mode, flags, template); `ReadFile` and
    // `WriteFile` are the synchronous, non-overlapped forms (the overlapped pointer is NULL).
    pub fn CreateFileW(
        name: *const u16,
        access: u32,
        share_mode: u32,
        security: *const u8,
        mode: u32,
        flags: u32,
        template: *mut c_void,
    ) -> *mut c_void;
    pub fn WriteFile(
        handle: *mut c_void,
        buffer: *const u8,
        size: u32,
        written: *mut u32,
        overlapped: *mut u8,
    ) -> i32;
    pub fn ReadFile(
        handle: *mut c_void,
        buffer: *mut u8,
        size: u32,
        read: *mut u32,
        overlapped: *mut u8,
    ) -> i32;
    // The 8.3 short form of one long path. A child binary that reads its own command line through the
    // ANSI code page - which upstream llama.cpp builds may do - mangles a Cyrillic or CJK parent
    // folder; the short form is pure ASCII and survives both spellings. A volume with 8.3 generation
    // disabled answers 0, which is an answer rather than a crash.
    pub fn GetShortPathNameW(long_path: *const u16, short_path: *mut u16, buffer_chars: u32) -> u32;
    pub fn CreateMutexW(attributes: *const u8, inherit: i32, name: *const u16) -> *mut c_void;
    pub fn GetLastError() -> u32;
    // The SMBIOS table reader. `GetSystemFirmwareTable` with provider `'RSMB'` (0x5253_4D42) and
    // table id 0 returns the RawSMBIOSData block; a NULL buffer queries its size and a sized buffer
    // copies it in. It is read-only and needs no admin rights.
    pub fn GetSystemFirmwareTable(
        provider_signature: u32,
        table_id: u32,
        buffer: *mut u8,
        buffer_size: u32,
    ) -> u32;
    pub fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    pub fn LoadLibraryW(name: *const u16) -> *mut c_void;
    pub fn FreeLibrary(module: *mut c_void) -> i32;
    pub fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    // The clipboard owns its memory through the global heap: `SetClipboardData` takes ownership of a
    // `GMEM_MOVEABLE` block, and `GetClipboardData` hands back a block the clipboard still owns - so
    // this crate locks it, reads it, unlocks it and never frees it.
    pub fn GlobalAlloc(flags: usize, bytes: usize) -> *mut c_void;
    pub fn GlobalFree(mem: *mut c_void) -> *mut c_void;
    pub fn GlobalLock(mem: *mut c_void) -> *mut c_void;
    pub fn GlobalUnlock(mem: *mut c_void) -> i32;
    pub fn GlobalSize(mem: *mut c_void) -> usize;
}

#[cfg(target_os = "windows")]
#[link(name = "user32")]
extern "system" {
    pub fn EnumWindows(callback: EnumProc, extra: isize) -> i32;
    pub fn GetWindowThreadProcessId(hwnd: *mut c_void, pid: *mut u32) -> u32;
    pub fn GetWindowRect(hwnd: *mut c_void, rect: *mut WinRect) -> i32;
    pub fn GetForegroundWindow() -> *mut c_void;
    pub fn GetWindowTextLengthW(hwnd: *mut c_void) -> i32;
    pub fn GetWindowTextW(hwnd: *mut c_void, buffer: *mut u16, max: i32) -> i32;
    // The display device reader: `EnumDisplaySettingsW` with `ENUM_CURRENT_SETTINGS` answers the
    // mode this desktop actually runs in, including `dmDisplayFrequency`. The DEVMODEW buffer is
    // passed as a void pointer because the caller owns a padded allocation, not a stack copy: the
    // SDK's DEVMODEW size is quoted differently across documented layouts (204 through 216 bytes),
    // and a stack struct that is narrower than what the kernel writes is a stack overwrite.
    pub fn EnumDisplaySettingsW(device_name: *const u16, mode: u32, dev_mode: *mut c_void) -> i32;
    pub fn OpenClipboard(owner: *mut c_void) -> i32;
    pub fn EmptyClipboard() -> i32;
    pub fn CloseClipboard() -> i32;
    pub fn IsClipboardFormatAvailable(format: u32) -> i32;
    pub fn GetClipboardData(format: u32) -> *mut c_void;
    pub fn SetClipboardData(format: u32, mem: *mut c_void) -> *mut c_void;
    // A modal dialog. `hwnd` is NULL for a top-level box, which is all this app ever needs: the one
    // message it shows (missing WebView2 runtime) appears before any window exists.
    pub fn MessageBoxW(hwnd: *mut c_void, text: *const u16, caption: *const u16, flags: u32) -> u32;
}

#[cfg(target_os = "windows")]
#[link(name = "gdi32")]
extern "system" {
    pub fn DeleteDC(dc: *mut c_void) -> i32;
}

/// A UTF-16, NUL-terminated string, which is what every `W`-suffixed kernel call wants.
pub fn wide(text: &str) -> Vec<u16> {
    #[cfg(target_os = "windows")]
    {
        OsStr::new(text).encode_wide().chain(std::iter::once(0)).collect()
    }
    #[cfg(not(target_os = "windows"))]
    {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }
}

/// A `FILETIME` as one 64-bit number of 100-nanosecond ticks.
pub fn ft_u64(time: &FileTime) -> u64 {
    ((time.dw_high_date_time as u64) << 32) | time.dw_low_date_time as u64
}

/// The 8.3 short form of one path, when this volume is willing to give one. The kernel answers with
/// the number of characters it wrote (no NUL counted) on success, and with the buffer size it would
/// have needed when the buffer was too small; 0 means it refused - 8.3 generation disabled on that
/// volume, a path that does not exist, or a root it will not shorten. `None` in every refused case, so
/// a caller keeps the path's own spelling instead of inventing one that points nowhere.
pub fn short_path(text: &str) -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        let input = wide(text);
        // MAX_PATH first, then whatever the kernel asks for. The retry loop is bounded: a kernel that
        // keeps enlarging its own demand is not a path, and a caller must not hang on one.
        let mut size: usize = 260;
        for _ in 0..4 {
            let mut buffer = vec![0u16; size];
            let written = unsafe { GetShortPathNameW(input.as_ptr(), buffer.as_mut_ptr(), size as u32) };
            if written == 0 {
                return None;
            }
            let need = written as usize;
            if need < size {
                buffer.truncate(need);
                return String::from_utf16(&buffer).ok();
            }
            size = need + 1;
        }
        None
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = text;
        None
    }
}

/// A function pointer out of a loaded DLL. `name` MUST end with a NUL byte, otherwise NULL is
/// returned silently and the whole symbol table looks empty. `transmute_copy` is how a loaded address
/// becomes callable; casting an integer straight to a function pointer is rejected by rustc.
pub unsafe fn sym<F>(module: *mut c_void, name: &[u8]) -> Option<F> {
    if name.last() != Some(&0) {
        return None;
    }
    let address = GetProcAddress(module, name.as_ptr());
    if address.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy(&address))
}

/// Whether a pid can still be opened at all. This is the engine's question: a child this app spawned
/// is alive while its handle opens, and `PROCESS_QUERY_LIMITED_INFORMATION` is enough to open it.
pub fn process_alive(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        unsafe {
            CloseHandle(handle);
        }
        true
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        false
    }
}

/// Whether a process is still running rather than exited: `GetExitCodeProcess` answers
/// `STILL_ACTIVE` while the child lives. The stop path uses this to confirm the engine tree really
/// went away, and `SYNCHRONIZE` is included because a wait without that right fails outright.
pub fn process_still_active(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        let handle = open_query_handle(pid);
        if handle.is_null() {
            return false;
        }
        let waited = unsafe { WaitForSingleObject(handle, 0) };
        unsafe {
            CloseHandle(handle);
        }
        waited == WAIT_TIMEOUT
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        false
    }
}

/// A handle that can query a process's exit code and wait on it. The caller closes it.
/// `process_still_active` opens one itself, and `win::kernel::open_query_handle` hands one to the
/// census.
pub fn open_query_handle(pid: u32) -> *mut c_void {
    #[cfg(target_os = "windows")]
    {
        unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, 0, pid) }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        std::ptr::null_mut()
    }
}
